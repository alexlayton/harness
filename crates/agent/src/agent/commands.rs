use super::persistence::{ui_snapshot_entries, usage_event};
use super::{
    Agent, AgentEvent, AgentSessionState, CompactionReason, ContextWindow, InputMessage,
    ModelMetadata, SessionListItem, TurnControl, TurnError, send,
};
use llm::Provider;
use session::{ExportOptions, Session, SessionCreateOptions, export_jsonl, snapshot_entries};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tools::SkillEntry;

/// Who requested a model change. A prewalk handoff announces the model and
/// reasoning together, so hosts do not persist it as the user's selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelChangeSource {
    User,
    Prewalk,
    /// A config reload: the selection is real but not a user choice, so it
    /// neither announces `ModelChanged` nor is persisted by the host.
    Reload,
}

struct PendingModelChange {
    provider: Arc<dyn Provider>,
    canonical: String,
    model: String,
    staged_session: Option<Session>,
}

impl Agent {
    pub(crate) fn handle_new_session(&mut self, events: &mpsc::UnboundedSender<AgentEvent>) {
        let Some(store) = self.session.as_ref().map(|state| state.store.clone()) else {
            self.history.clear();
            self.ephemeral_notes.clear();
            self.last_context_tokens = None;
            send(
                events,
                AgentEvent::SessionSnapshot {
                    entries: Vec::new(),
                },
            );
            send(events, self.context_usage_event());
            send(
                events,
                AgentEvent::Notice("Started a new conversation".into()),
            );
            return;
        };
        let session = match store.create(SessionCreateOptions {
            provider: Some(self.secret_masker.mask_text(self.provider.name())),
            model: Some(self.model.clone()),
            ..SessionCreateOptions::default()
        }) {
            Ok(session) => session,
            Err(error) => {
                send(
                    events,
                    AgentEvent::Error(format!("could not create session: {error}")),
                );
                return;
            }
        };
        let active_lease = match store.acquire_active(&session) {
            Ok(lease) => lease,
            Err(error) => {
                send(
                    events,
                    AgentEvent::Error(format!("could not activate session: {error}")),
                );
                return;
            }
        };
        let id = session.id().to_string();
        let parent_session_id = session.id();
        let title = session
            .metadata
            .title
            .as_deref()
            .map(|title| self.secret_masker.mask_text(title));
        self.history.clear();
        self.ephemeral_notes.clear();
        self.last_context_tokens = None;
        self.session = Some(AgentSessionState {
            store,
            session,
            active_lease: Some(active_lease),
        });
        if let Some(runner) = &self.subagent_runner {
            runner.update_parent_session(Some(parent_session_id));
        }
        send(
            events,
            AgentEvent::SessionChanged {
                id,
                title,
                loaded: false,
            },
        );
        send(
            events,
            AgentEvent::SessionSnapshot {
                entries: Vec::new(),
            },
        );
        if let Some(state) = self.session.as_ref() {
            send(events, usage_event(&state.session.metadata.usage));
        }
        send(events, self.context_usage_event());
        send(
            events,
            AgentEvent::Notice("Started a new conversation".into()),
        );
    }

    pub(crate) fn handle_load_session(
        &mut self,
        selector: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        let Some(store) = self.session.as_ref().map(|state| state.store.clone()) else {
            send(events, AgentEvent::Error("sessions are not enabled".into()));
            return;
        };
        let mut session = match crate::blocking::blocking_io(|| store.load(&selector)) {
            Ok(session) => session,
            Err(error) => {
                send(
                    events,
                    AgentEvent::Error(format!("could not load session: {error}")),
                );
                return;
            }
        };
        if !session
            .file_path()
            .is_some_and(|path| store.is_path_in_store(path))
        {
            match crate::blocking::blocking_io(|| store.adopt(&session)) {
                Ok(adopted) => session = adopted,
                Err(error) => {
                    send(
                        events,
                        AgentEvent::Error(format!("could not adopt loaded session: {error}")),
                    );
                    return;
                }
            }
        }
        let reuses_active_lease = self.session.as_ref().is_some_and(|state| {
            state.session.id() == session.id() && state.active_lease.is_some()
        });
        let new_active_lease = if reuses_active_lease {
            None
        } else {
            // Reload under the lease: the previous owner may have appended
            // after `load` read the file.
            match crate::blocking::blocking_io(|| store.acquire_active_and_reload(&mut session)) {
                Ok(lease) => Some(lease),
                Err(error) => {
                    send(
                        events,
                        AgentEvent::Error(format!("could not load session: {error}")),
                    );
                    return;
                }
            }
        };
        if let Err(error) =
            crate::blocking::blocking_io(|| store.repair_incomplete_tool_calls(&mut session))
        {
            send(
                events,
                AgentEvent::Error(format!("could not repair loaded session: {error}")),
            );
            return;
        }
        let active_lease = if reuses_active_lease {
            self.session.take().and_then(|state| state.active_lease)
        } else {
            new_active_lease
        };
        let id = session.id().to_string();
        let parent_session_id = session.id();
        let title = session
            .metadata
            .title
            .as_deref()
            .map(|title| self.secret_masker.mask_text(title));
        self.history = session
            .context_messages()
            .iter()
            .map(|message| self.secret_masker.mask_message(message))
            .collect();
        self.ephemeral_notes.clear();
        self.last_context_tokens = None;
        let snapshot = ui_snapshot_entries(snapshot_entries(&session), &self.secret_masker);
        self.session = Some(AgentSessionState {
            store,
            session,
            active_lease,
        });
        if let Some(runner) = &self.subagent_runner {
            runner.update_parent_session(Some(parent_session_id));
        }
        send(
            events,
            AgentEvent::SessionChanged {
                id,
                title,
                loaded: true,
            },
        );
        send(events, AgentEvent::SessionSnapshot { entries: snapshot });
        if let Some(state) = self.session.as_ref() {
            send(events, usage_event(&state.session.metadata.usage));
        }
        send(events, self.context_usage_event());
        send(
            events,
            AgentEvent::Notice(format!(
                "Loaded session; active model remains {} · {}",
                self.secret_masker.mask_text(self.provider.name()),
                self.model
            )),
        );
    }

    pub(crate) fn handle_list_sessions(&self, events: &mpsc::UnboundedSender<AgentEvent>) {
        let Some(store) = self.session.as_ref().map(|state| state.store.clone()) else {
            send(events, AgentEvent::Error("sessions are not enabled".into()));
            return;
        };
        match store.list() {
            Ok(entries) => send(
                events,
                AgentEvent::SessionList {
                    sessions: entries
                        .into_iter()
                        .filter(|entry| entry.has_conversation)
                        .map(|entry| SessionListItem {
                            id: entry.id.to_string(),
                            short_id: entry.short_id,
                            title: entry
                                .title
                                .as_deref()
                                .map(|title| self.secret_masker.mask_text(title)),
                            updated_at: entry.updated_at,
                            workspace: self
                                .secret_masker
                                .mask_text(&entry.workspace_root.display().to_string()),
                            provider: entry
                                .provider
                                .as_deref()
                                .map(|provider| self.secret_masker.mask_text(provider)),
                            model: entry
                                .model
                                .as_deref()
                                .map(|model| self.secret_masker.mask_text(model)),
                        })
                        .collect(),
                },
            ),
            Err(error) => send(
                events,
                AgentEvent::Error(format!("could not list sessions: {error}")),
            ),
        }
    }

    pub(crate) fn handle_export_session(
        &self,
        destination: Option<String>,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        let Some(session) = self.session.as_ref().map(|state| state.session.clone()) else {
            send(events, AgentEvent::Error("sessions are not enabled".into()));
            return;
        };
        // Resolve against the agent's explicit workspace rather than the
        // process cwd, so embedded frontends use the correct session root.
        let destination = destination
            .map(PathBuf::from)
            .map(|path| {
                if path.is_absolute() {
                    path
                } else {
                    self.tools.workspace_root().join(path)
                }
            })
            .unwrap_or_else(|| {
                self.tools
                    .workspace_root()
                    .join(format!("harness-session-{}.jsonl", session.id()))
            });
        match export_jsonl(&session, Some(&destination), &ExportOptions::default()) {
            Ok(path) => {
                let path = path.display().to_string();
                send(events, AgentEvent::SessionExported { path });
            }
            Err(error) => send(
                events,
                AgentEvent::Error(format!("could not export session: {error}")),
            ),
        }
    }

    pub(crate) async fn handle_compact_session(
        &mut self,
        events: &mpsc::UnboundedSender<AgentEvent>,
        cancel: &CancellationToken,
    ) -> Result<(), TurnError> {
        if self.session.is_none() {
            send(
                events,
                AgentEvent::Notice("compaction is unavailable without a session".into()),
            );
            return Ok(());
        }
        self.compact_and_reload(events, cancel, CompactionReason::Manual, 0, None)
            .await
            .map(|_| ())
    }

    /// Boundary wrapper for manual compaction: the same deferred-sync flush
    /// and quarantine policy as turns. `CompactionFinished` remains the
    /// operation event; prompt `TurnFinished` is owned only by `execute_turn`.
    pub(crate) async fn handle_compact_session_boundary(
        &mut self,
        events: &mpsc::UnboundedSender<AgentEvent>,
        input: &mut mpsc::UnboundedReceiver<InputMessage>,
    ) -> TurnControl {
        let cancel = self.cancel.child_token();
        let application = self.cancel.clone();
        let mut fork = self.input.fork();
        let mut interrupted = false;
        let outcome = {
            let mut application_open = true;
            let operation = self.handle_compact_session(events, &cancel);
            tokio::pin!(operation);
            loop {
                tokio::select! {
                    biased;
                    result = &mut operation => break result,
                    _ = application.cancelled(), if application_open => {
                        application_open = false;
                        cancel.cancel();
                    }
                    message = input.recv(), if fork.open => match message {
                        Some(InputMessage::Interrupt) => {
                            interrupted = true;
                            cancel.cancel();
                        }
                        Some(message) => fork.buffer(message),
                        None => fork.close(),
                    },
                }
            }
        };
        self.input.absorb(fork);
        if self.flush_deferred_sync(events).is_err() {
            return TurnControl::Quarantine;
        }
        compact_boundary_control(outcome, interrupted, application.is_cancelled())
    }

    /// Boundary wrapper for model changes. The append is staged on a cloned
    /// session, and deferred sync runs against that clone before any live
    /// provider/model, subagent, context, metadata, or frontend state moves.
    /// Model command events remain separate from prompt `TurnFinished`.
    pub(crate) async fn handle_set_model_boundary(
        &mut self,
        provider: Option<String>,
        model: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> TurnControl {
        self.set_model_boundary(provider, model, ModelChangeSource::User, events)
            .await
            .0
    }

    /// Reload configuration from the host and apply provider, model, and
    /// reasoning. A failed reload leaves every live setting unchanged.
    pub(crate) async fn handle_reload_boundary(
        &mut self,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> TurnControl {
        let Some(reloader) = self.reloader.clone() else {
            send(events, AgentEvent::Error("reload is unavailable".into()));
            return TurnControl::Continue;
        };
        let settings = match crate::blocking::blocking_io(|| reloader()) {
            Ok(settings) => settings,
            Err(error) => {
                send(
                    events,
                    AgentEvent::Error(format!(
                        "reload failed: {}",
                        self.secret_masker.mask_text(&error)
                    )),
                );
                return TurnControl::Continue;
            }
        };
        let reasoning = match settings.reasoning.parse::<llm::ReasoningPolicy>() {
            Ok(reasoning) => reasoning,
            Err(error) => {
                send(events, AgentEvent::Error(format!("reload failed: {error}")));
                return TurnControl::Continue;
            }
        };
        let unchanged = self
            .provider
            .name()
            .eq_ignore_ascii_case(&settings.provider)
            && self.model == settings.model;
        if !unchanged {
            let (control, switched) = self
                .set_model_boundary(
                    Some(settings.provider.clone()),
                    settings.model.clone(),
                    ModelChangeSource::Reload,
                    events,
                )
                .await;
            if control != TurnControl::Continue {
                return control;
            }
            if !switched {
                // The switch was rejected and its reason already reported, for
                // example a custom provider whose API key is unset. Stop here:
                // continuing would announce success with the old model and
                // apply reasoning, skills and MCP changes the user was told
                // had failed.
                send(
                    events,
                    AgentEvent::Error(
                        "reload failed: the provider/model switch was rejected; \
                         nothing was changed"
                            .into(),
                    ),
                );
                return TurnControl::Continue;
            }
        }
        self.prewalk.forget_restore();
        self.set_reasoning_policy(reasoning);
        self.announce_reasoning_fit(events);
        let notes = self.reload_external(&settings).await;
        let notice = settings.notice.into_iter().chain(notes).collect::<Vec<_>>();
        send(
            events,
            AgentEvent::Reloaded {
                provider: self.provider.name().to_owned(),
                model: self.model.clone(),
                reasoning: self.reasoning.to_string(),
                // The notice carries resolved MCP arguments, so apply the
                // configured masker to everything in it.
                notice: (!notice.is_empty())
                    .then(|| self.secret_masker.mask_text(&notice.join("\n"))),
                workspace_config: settings.workspace_config,
                context_files: settings.context_files,
                mcp_servers: settings
                    .mcp_servers
                    .iter()
                    .map(|server| server.name.clone())
                    .collect(),
                skills: settings.skills.entries(),
            },
        );
        TurnControl::Continue
    }

    async fn set_model_boundary(
        &mut self,
        provider: Option<String>,
        model: String,
        source: ModelChangeSource,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> (TurnControl, bool) {
        let outcome = self.handle_set_model(provider, model, events).await;
        let pending = match outcome {
            Ok(Some(pending)) => pending,
            Ok(None) => {
                // Rejected (and already reported): nothing was committed.
                return if self.flush_deferred_sync(events).is_err() {
                    (TurnControl::Quarantine, false)
                } else {
                    (TurnControl::Continue, false)
                };
            }
            Err(error) => {
                // Preserve the boundary flush for an append/provider error;
                // no model-change state has been committed in this branch.
                if self.flush_deferred_sync(events).is_err() {
                    return (TurnControl::Quarantine, false);
                }
                return match error {
                    TurnError::Shutdown => (TurnControl::Shutdown, false),
                    TurnError::Persist(_) => (TurnControl::Quarantine, false),
                };
            }
        };

        // The append has already reached the OS, but the session clone is not
        // installed until its deferred durability boundary succeeds. A
        // failed fsync therefore cannot leak a model switch into live state.
        if let Some(staged) = pending.staged_session.as_ref() {
            let Some(state) = self.session.as_ref() else {
                return (TurnControl::Quarantine, false);
            };
            if self
                .flush_deferred_sync_session(&state.store, staged, events)
                .is_err()
            {
                return (TurnControl::Quarantine, false);
            }
        }

        self.commit_model_change(pending, source, events);
        (TurnControl::Continue, true)
    }

    /// Switch models inside a turn for a prewalk handoff. Returns `false`
    /// when the switch was rejected and already reported; persistence
    /// failures abort the turn like other durable appends.
    pub(crate) async fn switch_model_for_prewalk(
        &mut self,
        provider: Option<String>,
        model: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<bool, TurnError> {
        let Some(pending) = self.handle_set_model(provider, model, events).await? else {
            return Ok(false);
        };
        if let (Some(staged), Some(state)) =
            (pending.staged_session.as_ref(), self.session.as_ref())
        {
            self.flush_deferred_sync_session(&state.store, staged, events)?;
        }
        self.commit_model_change(pending, ModelChangeSource::Prewalk, events);
        Ok(true)
    }

    async fn handle_set_model(
        &mut self,
        provider: Option<String>,
        model: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<Option<PendingModelChange>, TurnError> {
        // Resolve the candidate provider and canonical model name without
        // mutating live state. The session append is also staged so a
        // deferred-sync failure leaves every live model-related field alone.
        let requested = provider.unwrap_or_else(|| self.provider.name().to_owned());
        if self.secret_masker.mask_text(&requested) != requested
            || self.secret_masker.mask_text(&model) != model
        {
            send(
                events,
                AgentEvent::Error(
                    "provider and model names cannot contain a configured secret".into(),
                ),
            );
            return Ok(None);
        }
        let current = self.provider.name().to_owned();
        let next_provider = if requested.eq_ignore_ascii_case(&current) {
            None
        } else {
            let Some(factory) = &self.provider_factory else {
                send(
                    events,
                    AgentEvent::Error("provider switching is unavailable".into()),
                );
                return Ok(None);
            };
            match factory(&requested) {
                Ok(provider) => Some(provider),
                Err(error) => {
                    send(events, AgentEvent::Error(error.to_string()));
                    return Ok(None);
                }
            }
        };
        let candidate = next_provider.unwrap_or_else(|| self.provider.clone());
        let canonical = candidate.name().to_owned();
        if self.secret_masker.mask_text(&canonical) != canonical {
            send(
                events,
                AgentEvent::Error("the selected provider name contains a configured secret".into()),
            );
            return Ok(None);
        }
        let staged_session = self.stage_model_change(canonical.clone(), model.clone(), events)?;
        Ok(Some(PendingModelChange {
            provider: candidate,
            canonical,
            model,
            staged_session,
        }))
    }

    fn commit_model_change(
        &mut self,
        pending: PendingModelChange,
        source: ModelChangeSource,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        let PendingModelChange {
            provider,
            canonical,
            model,
            staged_session,
        } = pending;
        if let Some(staged) = staged_session {
            // The staged session was synced before this replacement. No live
            // session mutation is observable if that boundary failed.
            self.session
                .as_mut()
                .expect("staged model change requires a session")
                .session = staged;
        }
        // A window learned from overflow belongs to the selection that
        // produced it; re-selecting the identical provider/model keeps it.
        let same_selection = self.provider.name() == provider.name() && self.model == model;
        self.model_generation += 1;
        self.provider = provider;
        self.model = model.clone();
        // Future subagents must follow the parent's active selection; running
        // children keep the provider/model snapshot they started with.
        if let Some(runner) = &self.subagent_runner {
            runner.update_model(self.provider.clone(), self.model.clone());
        }
        if source != ModelChangeSource::Prewalk {
            // A committed selection replaces the planning model the restore
            // point would return to. Rejected commands must not reach here,
            // so they keep it.
            self.prewalk.forget_restore();
        }
        if source == ModelChangeSource::User {
            send(
                events,
                AgentEvent::ModelChanged {
                    provider: canonical.clone(),
                    model,
                },
            );
            // Reload and prewalk announce once their reasoning is applied.
            self.announce_reasoning_fit(events);
        }
        // A different model may have a different context window and stale
        // token counts; reset both so the next trigger re-baselines. Metadata
        // is fetched in the background so a slow catalogue cannot block the
        // command loop, and one response supplies both UI models and context.
        self.last_context_tokens = None;
        if !(same_selection && matches!(self.context_window, ContextWindow::Learned(_))) {
            self.context_window = ContextWindow::Metadata(
                self.compaction
                    .resolved_window(self.provider.context_window_hint().unwrap_or(0)),
            );
        }
        self.publish_context_window();
        send(events, self.context_usage_event());
        if let Some(metadata_tx) = &self.model_metadata_tx {
            spawn_model_metadata(
                metadata_tx.clone(),
                self.provider.clone(),
                self.model_generation,
                canonical,
                self.model.clone(),
                self.cancel.clone(),
            );
        }
    }

    pub(crate) fn handle_set_reasoning(
        &mut self,
        level: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        let reasoning = match level.parse::<llm::ReasoningPolicy>() {
            Ok(reasoning) => reasoning,
            Err(error) => {
                send(events, AgentEvent::Error(error));
                return;
            }
        };
        // An explicit choice is held to the active model's real levels: a
        // silently snapped level would charge for effort nobody asked for.
        // Inherited levels (model switches, config) are fitted instead.
        if let llm::ReasoningPolicy::Effort(effort) = reasoning
            && let Some(levels) = self.provider.reasoning_efforts(&self.model)
            && !levels.contains(&effort)
        {
            send(
                events,
                AgentEvent::Error(unsupported_effort(&self.model, effort, &levels)),
            );
            return;
        }
        self.apply_reasoning(reasoning, events);
    }

    /// Tell frontends which levels the active model offers and, when the
    /// active policy is not one of them, which level requests now use.
    /// Call once the model and reasoning for a change are both in place.
    pub(crate) fn announce_reasoning_fit(&self, events: &mpsc::UnboundedSender<AgentEvent>) {
        let levels = self.provider.reasoning_efforts(&self.model);
        send(
            events,
            AgentEvent::ReasoningOptions {
                levels: levels.as_ref().map(|levels| effort_names(levels)),
            },
        );
        if let Some(notice) = fit_notice(&self.model, self.reasoning, levels.as_deref()) {
            send(events, AgentEvent::Notice(notice));
        }
    }

    /// Set and announce a user reasoning selection.
    pub(crate) fn apply_reasoning(
        &mut self,
        reasoning: llm::ReasoningPolicy,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        self.prewalk.forget_restore();
        self.set_reasoning_policy(reasoning);
        send(
            events,
            AgentEvent::ReasoningChanged {
                level: reasoning.to_string(),
            },
        );
    }

    /// Set reasoning for the parent and future subagents without an event.
    pub(crate) fn set_reasoning_policy(&mut self, reasoning: llm::ReasoningPolicy) {
        self.reasoning = reasoning;
        if let Some(runner) = &self.subagent_runner {
            runner.update_reasoning(reasoning);
        }
    }

    /// Fetch subscription allowance usage from the provider active when the
    /// command was submitted. The request runs in the background so a slow
    /// account endpoint cannot block subsequent input processing.
    pub(crate) fn handle_subscription_usage(&self, events: &mpsc::UnboundedSender<AgentEvent>) {
        let provider = self.provider.clone();
        let provider_name = self.secret_masker.mask_text(provider.name());
        let events = events.clone();
        let cancel = self.cancel.clone();
        let id = start_background_operation(
            &events,
            format!("Fetching {provider_name} subscription usage..."),
        );
        tokio::spawn(async move {
            let result = tokio::select! {
                biased;
                _ = cancel.cancelled() => return,
                result = tokio::time::timeout(USAGE_FETCH_TIMEOUT, provider.subscription_usage()) => result,
            };
            let error = match result {
                Ok(Ok(Some(usage))) => {
                    send(
                        &events,
                        AgentEvent::SubscriptionUsageLoaded {
                            provider: provider_name,
                            usage,
                        },
                    );
                    None
                }
                Ok(Ok(None)) => {
                    send(
                        &events,
                        AgentEvent::Notice(format!(
                            "subscription usage is not available for {provider_name}"
                        )),
                    );
                    None
                }
                Ok(Err(error)) => Some(format!(
                    "could not fetch {provider_name} subscription usage: {error}"
                )),
                Err(_) => Some(format!(
                    "{provider_name} subscription usage request timed out"
                )),
            };
            send(
                &events,
                AgentEvent::BackgroundOperationFinished { id, error },
            );
        });
    }

    pub(crate) fn handle_list_models(
        &self,
        provider: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) {
        let Some(factory) = &self.provider_factory else {
            send(
                events,
                AgentEvent::Notice(
                    "could not fetch model list: provider construction is unavailable".into(),
                ),
            );
            return;
        };
        let provider = match factory(&provider) {
            Ok(provider) => provider,
            Err(error) => {
                send(
                    events,
                    AgentEvent::Notice(format!("could not fetch model list: {error}")),
                );
                return;
            }
        };
        spawn_model_list_with_cancel(
            self.secret_masker.mask_text(provider.name()),
            provider,
            events.clone(),
            self.cancel.clone(),
        );
    }

    /// Reply to `/skills` with the discovered-skill view: invocable skills
    /// first, then discovery diagnostics so broken skills are visible to the
    /// user (they never reach the model prompt).
    pub(crate) fn handle_list_skills(&self, events: &mpsc::UnboundedSender<AgentEvent>) {
        let Some(catalog) = self.tools.skills() else {
            send(
                events,
                AgentEvent::SkillsLoaded {
                    skills: Vec::new(),
                    diagnostics: Vec::new(),
                    empty: true,
                },
            );
            return;
        };
        let empty = catalog.is_empty();
        send(
            events,
            AgentEvent::SkillsLoaded {
                skills: catalog
                    .skills
                    .iter()
                    .map(|skill| SkillEntry {
                        name: skill.name.clone(),
                        description: skill.description.clone(),
                    })
                    .collect(),
                diagnostics: catalog
                    .diagnostics
                    .iter()
                    .map(|diagnostic| match &diagnostic.path {
                        Some(path) => format!("{}: {}", path.display(), diagnostic.message),
                        None => diagnostic.message.clone(),
                    })
                    .collect(),
                empty,
            },
        );
    }

    /// Start a turn from a skill's instructions: the `SKILL.md` body without
    /// frontmatter, prefixed with a line naming the skill so both the model
    /// and the session transcript show what was invoked. Runs through the
    /// single shared turn executor, so shutdown propagates, persistence
    /// failures quarantine, deferred writes flush, and exactly one terminal
    /// event is emitted — identical to a normal user message.
    pub(crate) async fn handle_invoke_skill(
        &mut self,
        name: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
        input: &mut mpsc::UnboundedReceiver<InputMessage>,
    ) -> TurnControl {
        let found = self.tools.skills().and_then(|catalog| {
            catalog
                .invocable()
                .into_iter()
                .find(|skill| skill.name.eq_ignore_ascii_case(&name))
                .map(|skill| (skill.instructions.clone(), skill.name.clone()))
        });
        let Some((body, name)) = found else {
            send(events, AgentEvent::Error(format!("unknown skill: {name}")));
            return TurnControl::Continue;
        };
        // Discovery captured the body through a retained filesystem handle.
        // Never reopen the catalogued pathname here: it may have been swapped
        // to an external symlink since startup.
        if body.is_empty() {
            send(events, AgentEvent::Error(format!("skill {name} is empty")));
            return TurnControl::Continue;
        }
        self.execute_turn(format!("/{name}\n\n{body}"), events, input)
            .await
    }
}

// Separate identities prevent overlapping lookups from clearing each other
// or the frontend's active model turn.
fn start_background_operation(events: &mpsc::UnboundedSender<AgentEvent>, label: String) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    send(events, AgentEvent::BackgroundOperationStarted { id, label });
    id
}

const USAGE_FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// What a host resolved from freshly read configuration for `/reload`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ReloadSettings {
    pub provider: String,
    pub model: String,
    /// Portable reasoning policy, as accepted by `/reasoning`.
    pub reasoning: String,
    /// Extra detail for the user, such as settings that need a restart.
    pub notice: Option<String>,
    /// Opaque header text about workspace config, refreshed with the rest of
    /// the startup header.
    pub workspace_config: Option<String>,
    /// The MCP servers the session should be running. When they differ from
    /// the running set, every server is reconnected; a failed reconnect keeps
    /// the previous tools.
    pub mcp_servers: Vec<mcp::McpServerConfig>,
    /// The codemode tool selection (`Some(vec![])` means all eligible tools),
    /// or `None` when codemode is off.
    pub codemode: Option<Vec<String>>,
    /// Rendered project instructions for the system prompt.
    pub project_context: String,
    /// Display paths of the files behind `project_context`.
    pub context_files: Vec<String>,
    /// Freshly discovered skills.
    pub skills: tools::SkillCatalog,
}

/// Host-owned configuration reload used by `/reload`. It runs on a blocking
/// thread and must not mutate persisted configuration.
pub type Reloader = Arc<dyn Fn() -> Result<ReloadSettings, String> + Send + Sync + 'static>;

/// Host-owned provider construction used for model selection commands.
pub type ProviderFactory =
    Arc<dyn Fn(&str) -> anyhow::Result<Arc<dyn Provider>> + Send + Sync + 'static>;

// Bound both startup metadata and `/model` completion lookups so a slow
// catalogue cannot keep either task alive indefinitely.
const MODEL_FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Run one bounded, cancellable model-catalogue fetch for startup and
/// model-change metadata. These requests use a silent failure path. Returns
/// `None` on timeout, cancellation, or provider error.
async fn fetch_model_catalogue(
    provider: Arc<dyn Provider>,
    cancel: &CancellationToken,
) -> Option<Vec<llm::ModelInfo>> {
    tokio::select! {
        result = tokio::time::timeout(MODEL_FETCH_TIMEOUT, provider.list_models())
            => result.ok().and_then(Result::ok),
        _ = cancel.cancelled() => None,
    }
}

pub(crate) fn spawn_model_metadata(
    sender: mpsc::UnboundedSender<ModelMetadata>,
    provider: Arc<dyn Provider>,
    generation: u64,
    provider_name: String,
    model: String,
    cancel: CancellationToken,
) {
    tokio::spawn(async move {
        if let Some(models) = fetch_model_catalogue(provider, &cancel).await {
            let _ = sender.send((generation, provider_name, model, models));
        }
    });
}

/// Fetch a provider's model list on a background task, reporting
/// `AgentEvent::ModelList` on success. Progress and failures use background
/// operation events so they cannot terminate an unrelated model turn.
pub fn spawn_model_list(
    provider_name: String,
    provider: Arc<dyn Provider>,
    events: mpsc::UnboundedSender<AgentEvent>,
) {
    spawn_model_list_with_cancel(provider_name, provider, events, CancellationToken::new());
}

fn spawn_model_list_with_cancel(
    provider_name: String,
    provider: Arc<dyn Provider>,
    events: mpsc::UnboundedSender<AgentEvent>,
    cancel: CancellationToken,
) {
    let id = start_background_operation(&events, format!("Fetching {provider_name} models..."));
    tokio::spawn(async move {
        let result = tokio::select! {
            biased;
            _ = cancel.cancelled() => return,
            result = tokio::time::timeout(MODEL_FETCH_TIMEOUT, provider.list_models()) => result,
        };
        let error = match result {
            Ok(Ok(models)) => {
                send(
                    &events,
                    AgentEvent::ModelList {
                        provider: provider_name,
                        models,
                    },
                );
                None
            }
            Ok(Err(error)) => Some(format!(
                "could not fetch {provider_name} model list: {error}"
            )),
            Err(_) => Some(format!("{provider_name} model list request timed out")),
        };
        send(
            &events,
            AgentEvent::BackgroundOperationFinished { id, error },
        );
    });
}

/// Map a manual-compaction outcome to the boundary decision. Persistence
/// failures are matched first: a user interrupt must not swallow an error
/// that requires quarantine (the log may be unwritable). Only then does a
/// plain interrupt, which deliberately persisted no summary, continue.
fn compact_boundary_control(
    outcome: Result<(), TurnError>,
    interrupted: bool,
    application_cancelled: bool,
) -> TurnControl {
    match outcome {
        Err(TurnError::Persist(_)) => TurnControl::Quarantine,
        _ if interrupted && !application_cancelled => TurnControl::Continue,
        Ok(()) => TurnControl::Continue,
        Err(TurnError::Shutdown) => TurnControl::Shutdown,
    }
}

/// Canonical names of effort levels, weakest first.
fn effort_names(levels: &[llm::ReasoningEffort]) -> Vec<String> {
    levels
        .iter()
        .map(|level| level.as_str().to_owned())
        .collect()
}

/// Why `/reasoning <effort>` is refused for `model`, naming what it offers.
fn unsupported_effort(
    model: &str,
    effort: llm::ReasoningEffort,
    levels: &[llm::ReasoningEffort],
) -> String {
    if levels.is_empty() {
        format!("{model} has no adjustable reasoning effort; use auto or off")
    } else {
        format!(
            "{model} does not offer reasoning {effort}; choose {}, auto, or off",
            effort_names(levels).join(", ")
        )
    }
}

/// Notice for an inherited policy that `model` does not offer, naming the
/// level requests are fitted to. `None` when the policy is used as is.
fn fit_notice(
    model: &str,
    reasoning: llm::ReasoningPolicy,
    levels: Option<&[llm::ReasoningEffort]>,
) -> Option<String> {
    let fitted = reasoning.fit(levels);
    if fitted == reasoning {
        return None;
    }
    let levels = levels.unwrap_or_default();
    Some(if levels.is_empty() {
        format!("Reasoning {reasoning} → model default: {model} has no adjustable effort")
    } else {
        format!(
            "Reasoning {reasoning} → {fitted}: {model} offers {}",
            effort_names(levels).join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offers only `high` and `max`, like DeepSeek V4 Pro on OpenCode Go.
    struct TwoLevels;

    #[async_trait::async_trait]
    impl llm::Provider for TwoLevels {
        fn name(&self) -> &str {
            "mock"
        }

        fn reasoning_efforts(&self, _model: &str) -> Option<Vec<llm::ReasoningEffort>> {
            Some(vec![
                llm::ReasoningEffort::High,
                llm::ReasoningEffort::Maximum,
            ])
        }

        async fn stream(
            &self,
            _request: &llm::CompletionRequest,
        ) -> Result<llm::EventStream, llm::LlmError> {
            unreachable!("no turns run")
        }

        async fn list_models(&self) -> Result<Vec<llm::ModelInfo>, llm::LlmError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn explicit_reasoning_must_be_a_level_the_model_offers() {
        let (events, mut rx) = mpsc::unbounded_channel();
        let mut agent = Agent::new(
            std::sync::Arc::new(TwoLevels),
            tools::ToolRegistry::empty(),
            "deepseek-v4-pro",
            tokio_util::sync::CancellationToken::new(),
        );
        agent.handle_set_reasoning("low".into(), &events);
        assert!(matches!(
            rx.try_recv(),
            Ok(AgentEvent::Error(message)) if message.contains("choose high, max")
        ));
        assert_eq!(agent.reasoning, llm::ReasoningPolicy::Auto);

        agent.handle_set_reasoning("maximum".into(), &events);
        assert!(matches!(
            rx.try_recv(),
            Ok(AgentEvent::ReasoningChanged { level }) if level == "max"
        ));
        // `auto` and `off` are always accepted.
        agent.handle_set_reasoning("off".into(), &events);
        assert_eq!(agent.reasoning, llm::ReasoningPolicy::Off);

        // An inherited level is fitted and announced rather than refused.
        agent.reasoning = llm::ReasoningPolicy::Effort(llm::ReasoningEffort::Low);
        while rx.try_recv().is_ok() {}
        agent.announce_reasoning_fit(&events);
        assert!(matches!(
            rx.try_recv(),
            Ok(AgentEvent::ReasoningOptions { levels: Some(levels) }) if levels == ["high", "max"]
        ));
        assert!(matches!(
            rx.try_recv(),
            Ok(AgentEvent::Notice(notice)) if notice.starts_with("Reasoning low → high")
        ));
    }

    #[test]
    fn reasoning_messages_name_the_models_real_levels() {
        use llm::ReasoningEffort::*;
        use llm::ReasoningPolicy;
        let pro = [High, Maximum];
        assert_eq!(
            unsupported_effort("deepseek-v4-pro", Low, &pro),
            "deepseek-v4-pro does not offer reasoning low; choose high, max, auto, or off"
        );
        assert_eq!(
            unsupported_effort("mimo", High, &[]),
            "mimo has no adjustable reasoning effort; use auto or off"
        );
        assert_eq!(
            fit_notice("deepseek-v4-pro", ReasoningPolicy::Effort(Low), Some(&pro)).as_deref(),
            Some("Reasoning low → high: deepseek-v4-pro offers high, max")
        );
        assert_eq!(
            fit_notice("mimo", ReasoningPolicy::Effort(High), Some(&[])).as_deref(),
            Some("Reasoning high → model default: mimo has no adjustable effort")
        );
        assert_eq!(
            fit_notice(
                "deepseek-v4-pro",
                ReasoningPolicy::Effort(Maximum),
                Some(&pro)
            ),
            None
        );
        assert_eq!(
            fit_notice("unknown", ReasoningPolicy::Effort(Low), None),
            None
        );
    }

    /// A persistence failure must quarantine even when the user also
    /// interrupted; the old ordering returned `Continue` here.
    #[test]
    fn interrupt_does_not_swallow_compaction_persist_error() {
        let persist = || Err(TurnError::Persist("disk full".into()));
        assert!(matches!(
            compact_boundary_control(persist(), true, false),
            TurnControl::Quarantine
        ));
        assert!(matches!(
            compact_boundary_control(persist(), false, false),
            TurnControl::Quarantine
        ));
        assert!(matches!(
            compact_boundary_control(Ok(()), true, false),
            TurnControl::Continue
        ));
        assert!(matches!(
            compact_boundary_control(Err(TurnError::Shutdown), true, true),
            TurnControl::Shutdown
        ));
    }
}
