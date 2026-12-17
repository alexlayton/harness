use super::InputMessage;
use super::persistence::usage_event;
use super::prewalk::RestoreOutcome;
use super::{
    Agent, AgentEvent, CompactionReason, MAX_TOOL_ROUNDS_PER_TURN, MAX_TURN_RECOVERIES,
    StreamRecovery, TurnError, send,
};
use crate::images::PromptImages;
use crate::prompt::system_prompt_with_workspace_context;
use futures_util::stream::StreamExt;
use llm::{CompletionRequest, Content, LlmError, Message, RetryCallback, Role, StreamEvent};
use session::{SessionEvent, usage_summary};
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Which recoverable failure a re-stream is answering. Each kind has its own
/// budget so a burst of one (say, flaky streams) cannot leave the others
/// (an empty response, a parse error) with no recovery at all.
#[derive(Clone, Copy)]
enum RecoveryKind {
    Parse,
    Retryable,
    Empty,
}

/// Per-kind counts of recoveries spent this turn, each bounded by
/// `MAX_TURN_RECOVERIES`.
#[derive(Default)]
struct Recoveries {
    parse: usize,
    retryable: usize,
    empty: usize,
}

impl Recoveries {
    /// Spend one recovery of `kind`; `false` once that kind's budget is gone.
    fn take(&mut self, kind: RecoveryKind) -> bool {
        let used = match kind {
            RecoveryKind::Parse => &mut self.parse,
            RecoveryKind::Retryable => &mut self.retryable,
            RecoveryKind::Empty => &mut self.empty,
        };
        if *used < MAX_TURN_RECOVERIES {
            *used += 1;
            true
        } else {
            false
        }
    }
}

impl Agent {
    /// Persist a cancellation marker whose text reflects *why* the turn
    /// stopped: "application shutdown" when the application token fired
    /// (even if the turn token was cancelled as a consequence), otherwise
    /// `interrupted`. One chooser keeps the durable record consistent at
    /// every cancellation site.
    pub(crate) fn persist_cancelled_for(
        &mut self,
        interrupted: &str,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> Result<(), TurnError> {
        let reason = if self.cancel.is_cancelled() {
            "application shutdown"
        } else {
            interrupted
        };
        self.persist_cancelled(reason, events)
    }
}

impl Agent {
    /// The single shared turn executor used by normal user messages and
    /// skill-invoked messages alike. It owns the whole operation boundary:
    ///
    /// - builds a turn-scoped child token of the application token;
    /// - propagates shutdown (`TurnControl::Shutdown`);
    /// - quarantines/stops after persistence failure
    ///   (`TurnControl::Quarantine`, mirroring the run-loop quarantine);
    /// - flushes deferred session writes exactly once at the boundary;
    /// - emits the one terminal event for the operation, after both the body
    ///   and its durability boundary have finished.
    ///
    /// Keeping `TurnFinished` here is important: a body can complete and emit
    /// all of its durable records before the deferred sync fails. The failure
    /// still quarantines the agent, but it must not create a second terminal
    /// event in the run loop.
    pub(crate) async fn execute_turn(
        &mut self,
        user_text: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
        input: &mut mpsc::UnboundedReceiver<InputMessage>,
    ) -> TurnControl {
        let turn_cancel = self.cancel.child_token();
        let outcome = self
            .run_turn_body(user_text, events, input, &turn_cancel)
            .await;
        // Deferred-sync boundary: one durable flush per operation, for both
        // normal and skill-invoked turns. A failed fsync quarantines even if
        // the turn body otherwise completed successfully.
        let flush_failed = self.flush_deferred_sync(events).is_err();
        let control = if flush_failed {
            TurnControl::Quarantine
        } else {
            match outcome {
                Ok(()) => TurnControl::Continue,
                Err(TurnError::Shutdown) => TurnControl::Shutdown,
                Err(TurnError::Persist(_)) => TurnControl::Quarantine,
            }
        };
        // This is the sole owner of the normal/skill turn terminal event.
        // Command operations such as `/compact` and `/model` have their own
        // frontend events and intentionally do not use TurnFinished.
        send(events, AgentEvent::TurnFinished);
        control
    }

    /// Append a non-durable note to history and remember it so a compaction
    /// rebuild can replay it ([`Self::replay_ephemeral_notes`]).
    pub(crate) fn push_ephemeral_note(&mut self, note: String) {
        push_recovery_note(&mut self.history, note.clone());
        self.ephemeral_notes.push(note);
    }

    /// Re-append the in-memory notes after `history` was rebuilt from the
    /// session. Without this a mid-turn compaction would drop a recovery
    /// instruction (or prewalk handoff note) the model still needs while the
    /// turn's recovery budget stays spent.
    pub(crate) fn replay_ephemeral_notes(&mut self) {
        for note in &self.ephemeral_notes {
            push_recovery_note(&mut self.history, note.clone());
        }
    }

    /// Turn body: everything `run_turn` historically did, minus token
    /// construction and the deferred-sync flush (both owned by
    /// [`Self::execute_turn`]).
    #[tracing::instrument(
        name = "turn",
        skip(self, user_text, events, input, cancel),
        fields(user_bytes = user_text.len())
    )]
    async fn run_turn_body(
        &mut self,
        user_text: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
        input: &mut mpsc::UnboundedReceiver<InputMessage>,
        cancel: &CancellationToken,
    ) -> Result<(), TurnError> {
        let user_text = self.secret_masker.mask_text(&user_text);
        // A new task starts its own prewalk cycle on the planning model, so
        // its images are validated against that model, before anything is
        // persisted: a rejected prompt leaves the session untouched, with no
        // restore `ModelChange` appended.
        let planning = self.next_task_planning_model();
        let found = {
            let (text, root) = (user_text.clone(), self.tools.workspace_root().to_path_buf());
            tokio::task::spawn_blocking(move || crate::images::extract_prompt_images(&text, &root))
                .await
                .unwrap_or_default()
        };
        // Kept only when the restore may fall back to the active model.
        let retry = (planning.is_some() && !found.images.is_empty()).then(|| PromptImages {
            warnings: Vec::new(),
            ..found.clone()
        });
        let (reader, model) =
            planning.unwrap_or_else(|| (self.provider.clone(), self.model.clone()));
        let Some(mut image_content) = self
            .attach_prompt_images(&reader, &model, &user_text, found, events, cancel)
            .await?
        else {
            return Ok(());
        };
        // Return to the planning model and arm again before the first
        // request, so the next task is planned on the strong model instead of
        // staying on the previous target.
        match self.restart_prewalk_for_next_task(events).await {
            RestoreOutcome::Ready => {}
            // The refusal is already reported, and dropping the message would
            // lose the task: run it on the current model, still disarmed. Its
            // images were prepared for the planning model, so prepare them
            // again for the model that will actually read them.
            RestoreOutcome::Rejected => {
                if let Some(found) = retry {
                    let (reader, model) = (self.provider.clone(), self.model.clone());
                    let Some(content) = self
                        .attach_prompt_images(&reader, &model, &user_text, found, events, cancel)
                        .await?
                    else {
                        return Ok(());
                    };
                    image_content = content;
                }
            }
            RestoreOutcome::Stop(TurnControl::Shutdown) => return Err(TurnError::Shutdown),
            // The switch was reported but its durability is uncertain.
            RestoreOutcome::Stop(TurnControl::Quarantine) => {
                return Err(TurnError::Persist(
                    "prewalk restore could not be persisted".into(),
                ));
            }
            // `RestoreOutcome::Stop` only carries the two stops above.
            RestoreOutcome::Stop(TurnControl::Continue) => {}
        }
        // Pre-turn auto-compaction trigger: run *before* the request is built
        // (never mid-stream), so provider-history validity is trivial. Exact
        // context from the last request when available, plus the new message
        // this turn is about to add. The estimate is computed once and
        // threaded through the percent notice and `compact_and_reload` so
        // one pre-turn scans the live range a single time (PERF-1).
        if let Some(context) = self.should_auto_compact(&user_text) {
            let percent = if self.context_window.tokens() > 0 {
                ((context as f64 / self.context_window.tokens() as f64) * 100.0) as u32
            } else {
                0
            };
            let Some(compacted) = self
                .compact_with_turn_input(
                    events,
                    input,
                    cancel,
                    CompactionReason::Auto,
                    user_text.len(),
                    Some(context),
                )
                .await?
            else {
                return Ok(());
            };
            if compacted {
                send(
                    events,
                    AgentEvent::Notice(format!("auto-compacted: context at {percent}% of window")),
                );
            }
        }

        // Notes from the previous turn survived the pre-turn rebuild above;
        // from here on they are ordinary history until the next rebuild.
        self.ephemeral_notes.clear();
        let mut user_message = Message::user(user_text);
        user_message.content.extend(image_content);
        self.persist_user_message(&user_message, events)?;
        self.history.push(user_message.clone());
        let mut recoveries = Recoveries::default();
        let mut overflow_recoveries = 0;
        let mut tool_rounds = 0usize;
        loop {
            // A server that died mid-turn (crash, dropped HTTP session) is
            // reconnected here, before the next model request, so its tools
            // do not stay permanently "unavailable" until harness restarts.
            self.reconnect_dead_mcp(events, cancel).await;
            let tool_snapshot = self.tools.snapshot();
            let mut system = system_prompt_with_workspace_context(
                &self.tools.workspace_root().display().to_string(),
                &tool_snapshot.prompt_context,
                self.tools.skills(),
                &self.project_context,
            );
            system.push_str(self.prewalk_prompt_suffix());
            let request = CompletionRequest {
                model: self.model.clone(),
                system: Some(system),
                // Stored history keeps real images; a text-only model sees
                // their descriptions or placeholders instead.
                messages: if self.provider.supports_images(&self.model) {
                    self.history.clone()
                } else {
                    llm::downgrade_images(&self.history)
                },
                tools: tool_snapshot.definitions,
                max_tokens: None,
                temperature: None,
                reasoning: self.reasoning,
                session_id: self.session_id(),
                reasoning_summary: self.reasoning_summary,
            };

            let retry_events = events.clone();
            let on_retry: RetryCallback = Arc::new(move |attempt, error| {
                let _ = retry_events.send(AgentEvent::Retrying {
                    attempt,
                    message: error.to_string(),
                });
            });
            // Clone the provider handle before constructing the future so
            // the future does not hold an immutable borrow of `self`
            // while durable events are appended below.
            let provider = self.provider.clone();
            let request_started = std::time::Instant::now();
            let provider_future = provider.stream_with_retry(&request, on_retry);
            tokio::pin!(provider_future);
            let stream_result = loop {
                tokio::select! {
                    // Once an interrupt is queued it must win over a provider
                    // result that becomes ready at the same time. Otherwise a
                    // failed request can enter its retry path after Esc.
                    biased;
                    _ = self.cancel.cancelled() => {
                        self.persist_cancelled_for("turn interrupted", events)?;
                        return Err(TurnError::Shutdown);
                    }
                    _ = cancel.cancelled() => break None,
                    message = input.recv(), if self.input.open => match message {
                        Some(InputMessage::Interrupt) => {
                            cancel.cancel();
                            break None;
                        }
                        Some(message) => self.input.queued.push_back(message),
                        None => self.input.open = false,
                    },
                    result = &mut provider_future => break Some(result),
                }
            };
            let Some(stream_result) = stream_result else {
                self.persist_cancelled_for("turn interrupted before response", events)?;
                return Ok(());
            };
            let connect_ms = request_started.elapsed().as_millis();
            let mut first_event_ms: Option<u128> = None;
            let mut stream = match stream_result {
                Ok(stream) => stream,
                Err(error) => {
                    // A tool-heavy turn can grow past the window mid-turn: the
                    // *next* request is rejected with a context-exceeded 400.
                    // Compact the older material (keeping this turn's tail) and
                    // retry before surfacing the provider error.
                    if self
                        .try_overflow_recovery(
                            &error,
                            events,
                            input,
                            cancel,
                            &mut overflow_recoveries,
                        )
                        .await?
                    {
                        continue;
                    }
                    if cancel.is_cancelled() {
                        return Ok(());
                    }
                    let message = error.to_string();
                    self.persist_event(
                        SessionEvent::Error {
                            message: message.clone(),
                        },
                        events,
                    )?;
                    send(events, AgentEvent::Error(message));
                    return Ok(());
                }
            };

            let mut text = String::new();
            let mut reasoning = String::new();
            // Preserve the wire order of opaque provider state and function
            // calls. Codex requires encrypted reasoning to remain interleaved
            // with calls when the next request is rebuilt.
            let mut assistant_items = Vec::<Content>::new();
            let mut cancelled = false;
            let mut stream_error = None;

            loop {
                tokio::select! {
                    // Prefer cancellation/input when the stream completes or
                    // errors in the same scheduler tick as an Esc interrupt.
                    // Recovery decisions below must never outrun manual stop.
                    biased;
                    _ = self.cancel.cancelled() => {
                        cancelled = true;
                        break;
                    }
                    _ = cancel.cancelled() => {
                        cancelled = true;
                        break;
                    }
                    message = input.recv(), if self.input.open => match message {
                        Some(InputMessage::Interrupt) => {
                            cancel.cancel();
                            cancelled = true;
                            break;
                        }
                        Some(message) => self.input.queued.push_back(message),
                        None => self.input.open = false,
                    },
                    next = stream.next() => {
                        let Some(next) = next else {
                            break;
                        };
                        first_event_ms.get_or_insert_with(|| request_started.elapsed().as_millis());
                        match next {
                            Ok(StreamEvent::TextDelta(delta)) => {
                                text.push_str(&delta);
                                send(events, AgentEvent::TextDelta(delta));
                            }
                            Ok(StreamEvent::ReasoningDelta(delta)) => {
                                reasoning.push_str(&delta);
                                send(events, AgentEvent::ReasoningDelta(delta));
                            }
                            Ok(StreamEvent::OpaqueState { provider, data }) => assistant_items.push(Content::Opaque { provider, data }),
                            Ok(StreamEvent::ToolCallComplete(call)) => assistant_items.push(Content::ToolCall(call)),
                            Ok(StreamEvent::Done { usage: done_usage, .. }) => {
                                if let Some(done_usage) = done_usage {
                                    // Exact context occupancy of the request
                                    // just completed; the next request starts
                                    // from (approximately) this size, so it
                                    // drives the pre-turn trigger.
                                    self.last_context_tokens = Some(
                                        done_usage
                                            .input_tokens
                                            .saturating_add(done_usage.output_tokens),
                                    );
                                    // Latency breakdown for diagnosing slow
                                    // requests from the log: request sent ->
                                    // response accepted -> first stream event
                                    // -> terminal event.
                                    tracing::info!(
                                        connect_ms,
                                        first_event_ms = first_event_ms.unwrap_or_default(),
                                        total_ms = request_started.elapsed().as_millis(),
                                        output_tokens = done_usage.output_tokens,
                                        "model request timing"
                                    );
                                    self.usage_requests = self.usage_requests.saturating_add(1);
                                    if cache_miss_is_suspicious(
                                        self.usage_requests,
                                        done_usage.cached_tokens,
                                    ) {
                                        tracing::warn!(
                                            request = self.usage_requests,
                                            input_tokens = done_usage.input_tokens,
                                            "provider reported zero cached tokens on a reused session; prompt caching may be broken"
                                        );
                                    }
                                    let summary = usage_summary(&done_usage);
                                    self.persist_usage_best_effort(summary.clone(), events);
                                    if let Some(state) = self.session.as_ref() {
                                        send(events, usage_event(&state.session.metadata.usage));
                                    } else {
                                        send(events, usage_event(&summary));
                                    }
                                    send(events, self.context_usage_event());
                                } else {
                                    // A provider may omit usage on a valid
                                    // terminal event. Do not keep using an
                                    // older exact count; fall back to the
                                    // current full-request estimator.
                                    self.last_context_tokens = None;
                                    send(events, self.context_usage_event());
                                }
                            }
                            Err(error) => {
                                stream_error = Some(error);
                                break;
                            }
                        }
                    }
                }
            }

            let tool_calls = assistant_items
                .iter()
                .filter_map(|item| match item {
                    Content::ToolCall(call) => Some(call.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>();

            if cancelled {
                self.persist_assistant(&reasoning, &text, &assistant_items, events)?;
                append_assistant(&mut self.history, &reasoning, &text, &assistant_items);
                for call in &tool_calls {
                    let cancelled_result = "cancelled before tool execution";
                    self.persist_tool_result(call, cancelled_result, true, events)?;
                    self.history.push(Message::tool_result(
                        call.id.clone(),
                        cancelled_result,
                        true,
                    ));
                }
                self.persist_cancelled_for("turn interrupted", events)?;
                if self.cancel.is_cancelled() {
                    return Err(TurnError::Shutdown);
                }
                return Ok(());
            }

            self.persist_assistant(&reasoning, &text, &assistant_items, events)?;
            append_assistant(&mut self.history, &reasoning, &text, &assistant_items);
            if stream_error.is_some() || !tool_calls.is_empty() {
                // A stream may have emitted partial assistant content or tool
                // calls before its next request. The old Done count no longer
                // covers that newly appended history.
                self.last_context_tokens = None;
            }

            if let Some(error) = stream_error {
                let message = error.to_string();
                // Calls emitted before a broken stream must be closed before any
                // compaction/reload. Otherwise the compactor observes an invalid
                // assistant tail containing dangling provider tool calls.
                for call in &tool_calls {
                    let error_result = format!("provider stream interrupted: {message}");
                    self.persist_tool_result(call, &error_result, true, events)?;
                    self.history.push(Message::tool_result(
                        call.id.clone(),
                        error_result.clone(),
                        true,
                    ));
                }
                // A mid-stream context overflow (provider tears down an SSE
                // request that outgrew the window) can now compact valid history.
                if self
                    .try_overflow_recovery(&error, events, input, cancel, &mut overflow_recoveries)
                    .await?
                {
                    continue;
                }
                if cancel.is_cancelled() {
                    return Ok(());
                }
                self.persist_event(
                    SessionEvent::Error {
                        message: message.clone(),
                    },
                    events,
                )?;
                send(events, AgentEvent::Error(message.clone()));
                let mut retried = false;
                if let LlmError::Parse(parse_message) = &error {
                    // Parse errors also include provider protocol and content
                    // validation failures, not only malformed tool arguments.
                    // Calls from this interrupted round were closed above;
                    // do not blame or repeat calls from completed rounds.
                    if recoveries.take(RecoveryKind::Parse) {
                        // Final-answer-only frontends discard the failed
                        // round, so its text must be given again in full.
                        let answer = match self.stream_recovery {
                            StreamRecovery::Continue => "",
                            StreamRecovery::Replace => {
                                " Give the complete final answer from the beginning, not \
                                 only the missing part."
                            }
                        };
                        self.push_ephemeral_note(format!(
                            "[system note: the provider response could not be parsed \
                                 ({parse_message}). Continue the task. Check the tool results \
                                 already in the conversation and do not repeat actions that \
                                 completed. If a tool call is still needed, issue it with \
                                 valid arguments.{answer}]"
                        ));
                        retried = true;
                    }
                } else if error.is_retryable() {
                    // Incremental frontends keep the prefix; final-answer-only
                    // frontends discard failed rounds. Match the recovery note
                    // to that contract so retries neither truncate one-shot
                    // answers nor duplicate already-streamed TUI/ACP text.
                    if recoveries.take(RecoveryKind::Retryable) {
                        let instruction = match self.stream_recovery {
                            StreamRecovery::Continue => "continue from where you left off.",
                            StreamRecovery::Replace => {
                                "Continue the task, but provide the complete final answer from \
                                 the beginning, not only the missing suffix. Do not repeat tool \
                                 actions that already completed."
                            }
                        };
                        self.push_ephemeral_note(format!(
                            "[system note: your response stream was interrupted \
                                 ({message}); {instruction}]"
                        ));
                        retried = true;
                    }
                }
                if retried {
                    continue;
                }
                return Ok(());
            }

            if tool_calls.is_empty() {
                // A turn that produced no text and no tool calls is almost
                // always a provider stall (reasoning emitted, then nothing).
                // Nudge (up to the empty-response budget) instead of
                // silently ending the turn.
                if text.trim().is_empty() && recoveries.take(RecoveryKind::Empty) {
                    self.push_ephemeral_note(
                        "[system note: your previous response produced no output; continue \
                         and complete the task.]"
                            .into(),
                    );
                    continue;
                }
                return Ok(());
            }

            let handoff = self
                .dispatch_tool_batches(tool_calls, events, input, cancel)
                .await?;
            // The dispatcher marks the turn-scoped token when tool
            // execution is interrupted. Do not issue another provider
            // request; the shared turn boundary owns TurnFinished.
            //
            // The round is durable even when interrupted, so hand off first:
            // otherwise an interrupted `edit` leaves prewalk armed and the
            // next prompt plans again on the planning model.
            if handoff {
                // Provider switching persists a model-change event; never
                // start that once the application is shutting down.
                if self.cancel.is_cancelled() {
                    return Err(TurnError::Shutdown);
                }
                self.prewalk_handoff(events).await?;
            }
            if cancel.is_cancelled() {
                return Ok(());
            }
            // Tool results are appended after the provider's Done usage was
            // observed. That exact snapshot no longer describes the next
            // request, so use the complete-history estimator instead.
            self.last_context_tokens = None;
            // Headless, Python, and ACP runs have no Esc key: a model that
            // keeps calling tools must not run (and spend) without bound.
            // The round is complete, so stopping here leaves valid history;
            // a new message continues the task.
            tool_rounds += 1;
            if tool_rounds >= MAX_TOOL_ROUNDS_PER_TURN {
                let message = format!(
                    "stopped after {MAX_TOOL_ROUNDS_PER_TURN} tool rounds in one turn; \
                     send a message to continue"
                );
                self.persist_event(
                    SessionEvent::Error {
                        message: message.clone(),
                    },
                    events,
                )?;
                send(events, AgentEvent::Error(message));
                return Ok(());
            }
        }
    }
}

/// Explicit control flow for command handlers and turn execution.
/// Replaces the old pattern of swallowing `TurnError::Shutdown` and
/// `TurnError::Persist` at skill-invocation sites: every handler returns
/// how the run loop must proceed, and the loop acts on it in one place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TurnControl {
    /// Operation completed; keep draining queued input.
    Continue,
    /// Application shutdown fired: stop the run loop immediately.
    Shutdown,
    /// Persistence failed mid-operation: stop like the run-loop quarantine
    /// so no queued work runs on divergent history.
    Quarantine,
}

/// Push a non-durable recovery note into history, preserving provider role
/// alternation: append into a trailing user message when present, otherwise
/// push a new user message. The note lives only in memory; durable events
/// stay clean.
pub(crate) fn push_recovery_note(history: &mut Vec<Message>, note: String) {
    let tail_is_user = matches!(
        history.last(),
        Some(Message {
            role: Role::User,
            ..
        })
    );
    if tail_is_user
        && let Some(Message {
            role: Role::User,
            content,
        }) = history.last_mut()
    {
        content.push(Content::Text(note));
        return;
    }
    history.push(Message::user(note));
}

pub(crate) fn append_assistant(
    history: &mut Vec<Message>,
    reasoning: &str,
    text: &str,
    items: &[Content],
) {
    if reasoning.is_empty() && text.is_empty() && items.is_empty() {
        return;
    }
    let mut content = Vec::new();
    if !reasoning.is_empty() {
        content.push(Content::Reasoning(reasoning.to_owned()));
    }
    if !text.is_empty() {
        content.push(Content::Text(text.to_owned()));
    }
    let has_opaque = items
        .iter()
        .any(|item| matches!(item, Content::Opaque { .. }));
    if has_opaque {
        content.extend(items.iter().cloned());
    } else {
        content.extend(items.iter().filter_map(|item| match item {
            Content::Opaque { .. } => None,
            Content::ToolCall(call) => Some(Content::ToolCall(call.clone())),
            _ => None,
        }));
    }
    history.push(Message {
        role: Role::Assistant,
        content,
    });
}

/// Requests after which a reused session should have some cache hits.
const CACHE_WARN_AFTER_REQUESTS: u32 = 3;

/// True when the `request_number`th request of a session (1-based) reported
/// `cached_tokens == 0` despite earlier requests having warmed the prefix.
/// Providers that omit the field (`None`) never trigger it.
fn cache_miss_is_suspicious(request_number: u32, cached_tokens: Option<u64>) -> bool {
    request_number > CACHE_WARN_AFTER_REQUESTS && cached_tokens == Some(0)
}

#[cfg(test)]
mod cache_warning_tests {
    use super::cache_miss_is_suspicious;

    #[test]
    fn warns_only_for_explicit_zero_after_warmup() {
        assert!(!cache_miss_is_suspicious(3, Some(0)));
        assert!(cache_miss_is_suspicious(4, Some(0)));
        assert!(!cache_miss_is_suspicious(4, Some(10)));
        assert!(!cache_miss_is_suspicious(9, None));
    }
}
