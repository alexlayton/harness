//! The subagent runner: a nested, bounded agent loop behind the
//! [`SubagentRunner`] trait that `crates/tools` injects into its `subagent`
//! tool.
//!
//! Design notes:
//!
//! - **Fresh context every run.** The child sees only its own system prompt
//!   plus the delegating `prompt`; parent history never crosses over. Token
//!   isolation is the point of delegation.
//! - **No recursion by construction.** The child registry is built by
//!   `default_registry`, which does not include the subagent tool; there is
//!   no code path that could register a runner inside a runner.
//! - **Provider/model snapshot per run.** Each child takes one snapshot of
//!   its provider/model and uses it consistently for every request, the
//!   child-session header, and retry logging. By default that is the
//!   parent's active selection (a parent `/model` switch retargets only
//!   future runs, via `update_model`); a delegation's `model` argument or
//!   `[subagents].model` selects another one through
//!   [`crate::subagent_models`], which refuses ambiguous requests. Child
//!   usage is persisted to the child session only, so parent `/usage` totals
//!   are not double-counted.
//! - **Durable when possible.** With a session store available each run
//!   creates a child session linked via `parent_session` and titled with the
//!   task description; without one (`--no-session`) runs stay ephemeral.
//!
//! The loop itself is deliberately a lean copy of the parent turn shape
//! (stream → dispatch → repeat until a text-only reply) rather than a reuse
//! of `Agent`: it needs none of the frontends' input handling, compaction
//! triggers, or slash commands, and sharing those would couple the child to
//! UI concerns it must not have.

use crate::agent::{
    CancellationControl, DispatchCancellation, MAX_CONCURRENT_PARALLEL_TOOLS,
    MAX_CONCURRENT_READ_ONLY_TOOLS, NoopToolDispatchHooks, ProviderFactory,
    execute_tool_batch_with_secrets, plan_tool_batches,
};
use crate::assembly::SubagentPolicy;
use crate::prompt::subagent_system_prompt;
use crate::secrets::{SecretMasker, mask_provider};
use crate::subagent_models::{CurrentModel, ModelDirectory, ResolvedModel, SubagentModelSettings};
use async_trait::async_trait;
use compact::estimate_provider_context_tokens;
use futures_util::stream::StreamExt;
use llm::{
    CompletionRequest, Content, Message, Provider, ReasoningPolicy, RetryCallback, Role,
    StreamEvent, truncate_utf8,
};
use session::{SessionCreateOptions, SessionStore, usage_summary};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::RwLock;
use std::time::Instant;
use tokio_util::sync::CancellationToken;
use tools::{
    FileSearchIndex, ModelCatalog, SkillCatalog, SubagentMode, SubagentRequest, SubagentRunner,
    ToolConfig, ToolExecutionGate, ToolRegistry, default_registry_with_index,
    read_only_registry_with_index,
};

/// Upper bound on the final report handed back to the parent conversation:
/// large enough for a thorough audit, small enough not to blow the parent's
/// context when several reports land in one turn.
const REPORT_MAX_BYTES: usize = 20_000;
/// Child requests are bounded independently of the parent's context window so
/// repeated large reads cannot consume the entire parent turn.
const CHILD_CONTEXT_MAX_TOKENS: u64 = 100_000;
/// Reserve room for the final report request while exploration tools are used.
const CHILD_FINAL_REPORT_RESERVE_TOKENS: u64 = 8_000;
const CHILD_TOOL_EVIDENCE_MAX_BYTES: usize = 8_000;

/// Exploration budget for child requests: the fixed child cap, lowered to
/// three quarters of the model's window when that is known and smaller, with
/// room reserved for the final report. A child on a small-window model would
/// otherwise overflow before the cap ever applied.
fn child_context_budget(context_window: u64) -> u64 {
    let cap = if context_window > 0 {
        CHILD_CONTEXT_MAX_TOKENS.min(context_window / 4 * 3)
    } else {
        CHILD_CONTEXT_MAX_TOKENS
    };
    cap.saturating_sub(CHILD_FINAL_REPORT_RESERVE_TOKENS.min(cap / 4))
}

/// Bytes reserved for the truncation marker so a cut result stays within
/// [`CHILD_TOOL_EVIDENCE_MAX_BYTES`] and is not cut (and re-marked) again.
const TRUNCATION_MARKER_RESERVE_BYTES: usize = 200;

/// Cut `text` to at most `max_bytes` including an explicit marker telling the
/// child how much was dropped, so it can re-read a narrower range instead of
/// silently reasoning over partial evidence. Text already within the bound
/// yields `None`, which makes the cut idempotent across turns.
fn truncate_with_marker(text: &str, max_bytes: usize) -> Option<String> {
    if text.len() <= max_bytes {
        return None;
    }
    let kept = llm::truncate_utf8_prefix(
        text,
        max_bytes.saturating_sub(TRUNCATION_MARKER_RESERVE_BYTES),
    );
    Some(format!(
        "{kept}\n[truncated {} of {} bytes to fit the subagent context budget; \
         re-read a narrower range if you need the rest]",
        text.len() - kept.len(),
        text.len()
    ))
}

/// Bound a child's live provider history without rewriting its durable
/// transcript. Nothing changes while the history fits: full tool output is
/// the point of delegation. Over budget, the bound degrades in stages:
/// oversized tool evidence is cut oldest first, then complete old exchanges
/// are removed, and finally the original prompt is trimmed. The original user
/// request and the newest exchange are preserved for synthesis.
fn bound_child_history(
    history: &mut Vec<Message>,
    system: &str,
    registry: &ToolRegistry,
    max_tokens: u64,
) {
    let definitions = registry.definitions();
    let estimate =
        |history: &[Message]| estimate_provider_context_tokens(Some(system), &definitions, history);
    if estimate(history) <= max_tokens {
        return;
    }

    // Stage 1: cut oversized tool evidence, oldest first, stopping as soon
    // as the history fits. The newest exchange is therefore cut last.
    for index in 0..history.len() {
        let mut changed = false;
        for content in &mut history[index].content {
            if let Content::ToolResult { content, .. } = content
                && let Some(cut) = truncate_with_marker(content, CHILD_TOOL_EVIDENCE_MAX_BYTES)
            {
                *content = cut;
                changed = true;
            }
        }
        if changed && estimate(history) <= max_tokens {
            return;
        }
    }

    // Stage 2: drop whole units: an assistant message plus its tool results
    // and any interstitial request notes, up to the next assistant message.
    // That keeps `history[1]` an assistant (never two adjacent user messages)
    // and never removes the newest assistant exchange.
    while estimate(history) > max_tokens {
        let Some(newest) = history.iter().rposition(|m| m.role == Role::Assistant) else {
            break;
        };
        if newest <= 1 {
            break;
        }
        let mut end = 2;
        while end < newest && history[end].role != Role::Assistant {
            end += 1;
        }
        history.drain(1..end);
    }

    // Stage 3: a very large initial prompt can exceed the bound by itself.
    // Preserve its role and trim only its text rather than send nothing.
    if estimate(history) > max_tokens
        && let Some(message) = history.first_mut()
    {
        for content in &mut message.content {
            if let Content::Text(text) = content
                && let Some(cut) = truncate_with_marker(text, CHILD_TOOL_EVIDENCE_MAX_BYTES)
            {
                *text = cut;
            }
        }
    }
}

/// One delegated subagent run.
pub(crate) struct SubagentRun {
    pub description: String,
    pub prompt: String,
}

/// The active provider/model/reasoning selection used by future child runs. Held behind a
/// short-held synchronous lock so a parent `/model` switch can retarget
/// subagents without rebuilding the runner; never held across `.await`.
struct SubagentModelState {
    provider: Arc<dyn Provider>,
    model: String,
    reasoning: ReasoningPolicy,
    secret_masker: Arc<SecretMasker>,
    /// The parent's resolved context window for this model; `0` = unknown.
    context_window: u64,
}

/// Everything a nested loop needs from the host process. One instance is
/// shared by every subagent invocation from an agent frontend.
pub struct SubagentRunnerImpl {
    model_state: RwLock<SubagentModelState>,
    workspace_root: PathBuf,
    search_index: Arc<FileSearchIndex>,
    /// Gate shared with the parent registry and sibling agents targeting this
    /// workspace. A workspace-mode run holds it for the entire delegated
    /// workflow; its child registry therefore must not reacquire it.
    execution_gate: Option<ToolExecutionGate>,
    rtk: bool,
    /// Parent-selected skill snapshot; an empty catalog must not rediscover defaults.
    skills: Option<SkillCatalog>,
    project_context: String,
    /// Resolved delegation bounds (`max_turns`; `0` disables subagents).
    config: SubagentPolicy,
    /// Providers and models a delegation may request by name.
    models: ModelDirectory,
    /// Store shared with the parent session (same workspace scope); `None`
    /// under `--no-session`, making runs ephemeral.
    store: Option<SessionStore>,
    /// Parent session id recorded on future child sessions for lineage. This
    /// changes when the interactive host starts or loads a conversation, so
    /// it cannot be a startup-only snapshot like the store itself. Shared
    /// through an `Arc` so a child run can snapshot it at launch.
    parent_session_id: Arc<RwLock<Option<session::SessionId>>>,
    /// Built lazily on first use, one cache per [`SubagentMode`]: the FFF
    /// index walk should not cost anything when the model never delegates.
    /// The fallible result is cached too — repeatedly re-building a registry
    /// that deterministically failed helps no one. `get_or_init` guarantees
    /// exactly one constructor run even when two first-use delegations race.
    child_registries: [OnceLock<Result<Arc<ToolRegistry>, String>>; 2],
    /// Test-only counter of registry constructor runs, for the single-init
    /// concurrency test.
    #[cfg(test)]
    test_registry_builds: std::sync::atomic::AtomicUsize,
}

/// Cache slot for a mode's child registry.
fn registry_slot(mode: SubagentMode) -> usize {
    match mode {
        SubagentMode::ReadOnly => 0,
        SubagentMode::Workspace => 1,
    }
}

impl SubagentRunnerImpl {
    /// Assemble the runner host state. Registration order matters: build this
    /// *before* registering the subagent tool on the parent registry, since
    /// the tool consumes an `Arc<dyn SubagentRunner>` pointing back here.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        provider: Arc<dyn Provider>,
        model: impl Into<String>,
        workspace_root: impl Into<PathBuf>,
        rtk: bool,
        project_context: impl Into<String>,
        config: SubagentPolicy,
        store: Option<SessionStore>,
        parent_session_id: Option<session::SessionId>,
    ) -> Self {
        let workspace_root = workspace_root.into();
        let search_index = Arc::new(
            FileSearchIndex::new(&workspace_root)
                .expect("subagent workspace was already validated by assembly"),
        );
        Self {
            model_state: RwLock::new(SubagentModelState {
                provider,
                model: model.into(),
                reasoning: ReasoningPolicy::Auto,
                secret_masker: Arc::new(SecretMasker::default()),
                context_window: 0,
            }),
            workspace_root,
            search_index,
            execution_gate: None,
            rtk,
            skills: None,
            project_context: project_context.into(),
            config,
            models: ModelDirectory::new(SubagentModelSettings::default(), None),
            store,
            parent_session_id: Arc::new(RwLock::new(parent_session_id)),
            child_registries: [OnceLock::new(), OnceLock::new()],
            #[cfg(test)]
            test_registry_builds: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Set the initial reasoning policy before the runner is shared.
    pub fn with_reasoning(self, reasoning: ReasoningPolicy) -> Self {
        self.update_reasoning(reasoning);
        self
    }

    /// Replace the compatibility constructor's index with the assembly-owned
    /// parent index before the runner can be shared or used.
    pub fn with_file_search_index(mut self, index: Arc<FileSearchIndex>) -> Self {
        self.search_index = index;
        self
    }

    /// Share the parent's selected skills with both child registry modes.
    pub fn with_skills(mut self, skills: SkillCatalog) -> Self {
        self.skills = Some(skills);
        self
    }

    /// Mask child provider traffic and tool evidence without giving child
    /// prompts restoration authority.
    pub fn with_secret_masker(self, secret_masker: Arc<SecretMasker>) -> Self {
        self.update_secret_masker(secret_masker);
        self
    }

    /// Apply a new masking policy to future child runs.
    pub(crate) fn update_secret_masker(&self, secret_masker: Arc<SecretMasker>) {
        let mut state = self
            .model_state
            .write()
            .expect("subagent model state lock poisoned");
        state.provider = mask_provider(state.provider.clone(), secret_masker.clone());
        state.model = secret_masker.mask_text(&state.model);
        state.secret_masker = secret_masker;
    }

    /// Let delegations run on models other than the parent's. `factory`
    /// builds the providers `settings` lists; without it only the parent's
    /// provider can serve a requested model.
    pub fn with_model_settings(
        mut self,
        settings: SubagentModelSettings,
        factory: Option<ProviderFactory>,
    ) -> Self {
        self.models = ModelDirectory::new(settings, factory);
        self
    }

    /// Coordinate child tool mutations with the parent and sibling registries.
    pub fn with_execution_gate(mut self, gate: ToolExecutionGate) -> Self {
        self.execution_gate = Some(gate);
        self
    }

    /// Retarget future child runs after the parent switched provider/model.
    /// Host-side hook (called by `Agent` after a successful `/model`);
    /// already-running children keep the snapshot they started with.
    pub fn update_model(&self, provider: Arc<dyn Provider>, model: impl Into<String>) {
        let mut state = self
            .model_state
            .write()
            .expect("subagent model state lock poisoned");
        state.provider = mask_provider(provider, state.secret_masker.clone());
        let model = model.into();
        state.model = state.secret_masker.mask_text(&model);
        // A new model has its own window; the parent publishes it again.
        state.context_window = 0;
    }

    /// Context window the parent resolved for the current model. Child
    /// requests are bounded below it, not only by the fixed child cap.
    pub fn update_context_window(&self, context_window: u64) {
        self.model_state
            .write()
            .expect("subagent model state lock poisoned")
            .context_window = context_window;
    }

    /// Current child-target model (test seam for AGENT-4 atomicity: proves
    /// a failed parent persist leaves future children on the old model).
    #[cfg(test)]
    pub fn model_for_test(&self) -> String {
        self.model_state
            .read()
            .expect("subagent model state lock poisoned")
            .model
            .clone()
    }

    /// Retarget future child runs after `/reasoning` changes.
    pub fn update_reasoning(&self, reasoning: ReasoningPolicy) {
        self.model_state
            .write()
            .expect("subagent model state lock poisoned")
            .reasoning = reasoning;
    }

    /// Retarget child-session lineage after the host starts or loads another
    /// parent conversation. Already-running children have created their own
    /// headers before control can return to the host command loop.
    pub fn update_parent_session(&self, parent_session_id: Option<session::SessionId>) {
        *self
            .parent_session_id
            .write()
            .expect("subagent parent session lock poisoned") = parent_session_id;
    }

    /// Build each mode's child tool set exactly once. The read-only registry
    /// deliberately exposes no mutating tools and no shell (the scheduler
    /// class is not a sandbox — exclusion is the enforcement); the workspace
    /// registry is the normal built-in set. Neither contains a subagent tool,
    /// which is what makes recursion structurally impossible.
    fn registry(&self, mode: SubagentMode) -> Result<Arc<ToolRegistry>, String> {
        let cache = &self.child_registries[registry_slot(mode)];
        let workspace_root = self.workspace_root.clone();
        let rtk = self.rtk;
        let search_index = self.search_index.clone();
        #[cfg(test)]
        let builds = &self.test_registry_builds;
        let built = cache.get_or_init(move || {
            tracing::debug!(mode = mode.as_str(), "building child tool registry");
            #[cfg(test)]
            builds.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut config = ToolConfig::new(&workspace_root, rtk).without_repeat_read_notes();
            if let Some(skills) = &self.skills {
                config = config.with_skills(skills.clone());
            }
            let result = match mode {
                SubagentMode::Workspace => default_registry_with_index(config, search_index),
                SubagentMode::ReadOnly => read_only_registry_with_index(config, search_index),
            };
            result
                .map(Arc::new)
                .map_err(|error| format!("could not build subagent tools: {error}"))
        });
        match built {
            Ok(registry) => Ok(registry.clone()),
            Err(error) => Err(error.clone()),
        }
    }

    /// Persist the child session header up front so even a hard crash leaves
    /// a resumable trace of the delegation. The header records the provider
    /// /model snapshot this run started with, not whatever the parent uses now.
    fn create_child_session(
        store: &Option<SessionStore>,
        provider: &str,
        model: &str,
        description: &str,
        parent_session: Option<session::SessionId>,
    ) -> Option<session::Session> {
        let store = store.as_ref()?;
        // A session title is one line in listings; the model-written
        // description can contain newlines and other control characters.
        let title = description
            .chars()
            .map(|character| {
                if character.is_control() {
                    ' '
                } else {
                    character
                }
            })
            .collect::<String>()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        match store.create(SessionCreateOptions {
            title: Some(title),
            provider: Some(provider.to_owned()),
            model: Some(model.to_owned()),
            parent_session,
        }) {
            Ok(session) => Some(session),
            Err(error) => {
                // A failed child header degrades to an ephemeral run rather
                // than failing the delegation.
                tracing::warn!(error = %error, "could not create subagent session");
                None
            }
        }
    }

    /// Run the nested loop. Returns the final report or a human-readable
    /// failure. Cancellation aborts promptly with an error mentioning it, so
    /// the parent's interrupt path can synthesize its cancelled tool result.
    async fn execute(
        &self,
        run: &SubagentRun,
        mode: SubagentMode,
        target: Option<ResolvedModel>,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        if self.config.max_turns == 0 {
            return Err("subagents are disabled".into());
        }
        let started = Instant::now();
        // One snapshot per child run: every request, the child-session
        // header/lineage, and retry logging use the selection that existed
        // when this child was launched, even if the parent changes while
        // registry initialization or provider work is in flight.
        let parent_session = *self
            .parent_session_id
            .read()
            .expect("subagent parent session lock poisoned");
        let (mut provider, mut model, reasoning, secret_masker, mut context_window) = {
            let state = self
                .model_state
                .read()
                .expect("subagent model state lock poisoned");
            (
                state.provider.clone(),
                state.model.clone(),
                state.reasoning,
                state.secret_masker.clone(),
                state.context_window,
            )
        };
        // A requested model replaces the parent selection; its window comes
        // from its own catalogue entry, never from the parent's model.
        let requested = target.is_some();
        if let Some(target) = target {
            context_window = target
                .context_length
                .or_else(|| target.provider.context_window_hint())
                .unwrap_or(0);
            provider = mask_provider(target.provider, secret_masker.clone());
            model = secret_masker.mask_text(&target.model);
        }
        let registry = self.registry(mode)?;
        let registry_snapshot = registry.snapshot();
        let provider_name = secret_masker.mask_text(provider.name());
        let description = secret_masker.mask_text(&run.description);
        let mut history = vec![Message::user(secret_masker.mask_text(&run.prompt))];
        let system = subagent_system_prompt(
            &self.workspace_root.display().to_string(),
            &registry_snapshot.prompt_context,
            registry.skills(),
            &self.project_context,
            mode,
        );
        let mut session = Self::create_child_session(
            &self.store,
            &provider_name,
            &model,
            &description,
            parent_session,
        );
        let _active_lease = match (self.store.as_ref(), session.as_ref()) {
            (Some(store), Some(child)) => match store.acquire_active(child) {
                Ok(lease) => Some(lease),
                Err(error) => {
                    // A freshly generated child ID should never contend, but
                    // do not append to a conversation whose ownership cannot
                    // be proven. The delegation can still run ephemerally.
                    tracing::warn!(error = %error, "could not activate subagent session");
                    session = None;
                    None
                }
            },
            _ => None,
        };
        Self::persist(
            &self.store,
            &mut session,
            session::SessionEvent::UserMessage {
                message: session::StoredMessage::from_llm(&history[0]),
            },
        );
        let outcome = self
            .loop_turns(
                &provider,
                &model,
                &registry,
                &system,
                reasoning,
                &secret_masker,
                context_window,
                &description,
                &mut history,
                &mut session,
                cancel,
            )
            .await;
        tracing::info!(
            description = %description,
            mode = mode.as_str(),
            provider = %provider_name,
            model = %model,
            child_session = ?session.as_ref().map(|child| child.id().to_string()),
            duration_ms = started.elapsed().as_millis() as u64,
            ok = outcome.is_ok(),
            "subagent finished"
        );
        if let Some(child) = session.as_ref()
            && let Some(store) = self.store.as_ref()
            && let Err(error) = crate::blocking::blocking_io(|| store.sync_session(child))
        {
            // Deferred-sync stores flush at the parent's turn boundary
            // anyway; a failed explicit sync here only loses durability of
            // the tail, which is not worth failing the delegation over.
            tracing::warn!(error = %error, "subagent session sync failed");
        }
        // Tell the parent which model answered: a family name may have
        // resolved to a version or provider it did not spell out.
        if requested {
            outcome.map(|report| format!("[model: {provider_name}:{model}]\n{report}"))
        } else {
            outcome
        }
    }

    /// Persist one event to the child session when both a store and a child
    /// exist. Failures are logged, never fatal: an unpersisted delegation
    /// still completed its real work. After the first failure the child
    /// session is detached and nothing more is recorded: later events (a
    /// result whose call was not written, for example) would make the
    /// durable transcript invalid.
    fn persist(
        store: &Option<SessionStore>,
        session: &mut Option<session::Session>,
        event: session::SessionEvent,
    ) {
        if let (Some(store), Some(child)) = (store, session.as_mut())
            && let Err(error) = crate::blocking::blocking_io(|| store.append_event(child, event))
        {
            tracing::warn!(
                error = %error,
                "subagent session persist failed; recording stopped for this run"
            );
            *session = None;
        }
    }

    /// Stream → dispatch → repeat until the model answers with text only.
    #[allow(clippy::too_many_arguments)]
    async fn loop_turns(
        &self,
        provider: &Arc<dyn Provider>,
        model: &str,
        registry: &ToolRegistry,
        system: &str,
        reasoning: ReasoningPolicy,
        secret_masker: &Arc<SecretMasker>,
        context_window: u64,
        description: &str,
        history: &mut Vec<Message>,
        session: &mut Option<session::Session>,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        let run_description = description.to_owned();
        let model_for_log = model.to_owned();
        let mut turns = 0usize;
        loop {
            if turns >= self.config.max_turns {
                // Budget exhaustion is a degraded success: hand back whatever
                // the subagent produced instead of dead-ending the parent's
                // tool result with an error.
                tracing::warn!(turns, "subagent hit its turn budget");
                // Same byte cap as a normal report: the last output can be
                // arbitrarily long.
                let report = format!(
                    "[subagent stopped after {} turns without a final report] Last output: {}",
                    self.config.max_turns,
                    last_assistant_text(history).unwrap_or_else(|| "(none)".into())
                );
                return Ok(truncate_utf8(&report, REPORT_MAX_BYTES).to_owned());
            }
            turns += 1;

            // Reserve the final logical turn for synthesis. In real use a
            // broad audit can otherwise spend every allowed turn issuing
            // another read and hit the budget with no assistant text at all.
            // The note is request-local (not durable child history), and an
            // empty tool list makes the expected terminal action unambiguous.
            let final_report_turn = turns == self.config.max_turns;
            let context_budget = child_context_budget(context_window);
            bound_child_history(history, system, registry, context_budget);
            let mut request_messages = history.clone();
            if final_report_turn {
                push_request_note(
                    &mut request_messages,
                    "[system note: this is your final turn. Do not call tools. Return the best \
                     final report you can from the evidence already gathered.]",
                );
            }
            let request = CompletionRequest {
                model: model.to_owned(),
                system: Some(system.to_owned()),
                messages: request_messages,
                tools: if final_report_turn {
                    Vec::new()
                } else {
                    registry.definitions()
                },
                max_tokens: None,
                temperature: None,
                reasoning,
                session_id: session.as_ref().map(|child| child.id().to_string()),
                reasoning_summary: llm::ReasoningSummary::None,
            };
            // Standard initial-request retry policy, same as the parent: a
            // transient 429/5xx while *obtaining* the stream must not
            // immediately fail an otherwise valid delegation just because
            // several delegations fan out at once. Retries consume no extra
            // logical turn. The callback only logs — there is no child UI
            // event stream to notify.
            let on_retry: RetryCallback = Arc::new({
                let run_description = run_description.clone();
                let model_for_log = model_for_log.clone();
                move |attempt, error| {
                    tracing::warn!(
                        description = %run_description,
                        model = %model_for_log,
                        attempt,
                        error = %error,
                        "retrying subagent provider request"
                    );
                }
            });
            let mut stream = tokio::select! {
                result = provider.stream_with_retry(&request, on_retry) => result
                    .map_err(|error| format!("provider error: {error}"))?,
                _ = cancel.cancelled() => return Err("cancelled by user".into()),
            };

            let mut text = String::new();
            // Opaque provider state and tool calls in stream order: Codex
            // requires encrypted reasoning to stay interleaved with calls
            // when the next request is rebuilt.
            let mut items = Vec::<Content>::new();
            let mut stream_error = None;
            let mut saw_done = false;
            loop {
                tokio::select! {
                    next = stream.next() => match next {
                        Some(Ok(StreamEvent::TextDelta(delta))) => text.push_str(&delta),
                        Some(Ok(StreamEvent::ReasoningDelta(_))) => {}
                        Some(Ok(StreamEvent::OpaqueState { provider, data })) => {
                            items.push(Content::Opaque { provider, data });
                        }
                        Some(Ok(StreamEvent::ToolCallComplete(call))) => {
                            items.push(Content::ToolCall(call));
                        }
                        // Child usage lands in the child session only, so
                        // parent totals never double-count delegated work.
                        Some(Ok(StreamEvent::Done {
                            usage: Some(usage),..
                        })) => {
                            saw_done = true;
                            Self::persist(
                                &self.store,
                                session,
                                session::SessionEvent::Usage {
                                    usage: usage_summary(&usage),
                                },
                            );
                        }
                        Some(Ok(StreamEvent::Done { .. })) => saw_done = true,
                        Some(Err(error)) => {
                            stream_error = Some(error);
                            break;
                        }
                        None => {
                            // A stream that ends without its terminal event
                            // is truncated: its text is not a complete report.
                            if !saw_done {
                                stream_error = Some(llm::LlmError::StreamInterrupted(
                                    "subagent stream ended without a terminal event".into(),
                                ));
                            }
                            break;
                        }
                    },
                    _ = cancel.cancelled() => return Err("cancelled by user".into()),
                }
            }

            let tool_calls = items
                .iter()
                .filter_map(|item| match item {
                    Content::ToolCall(call) => Some(call.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            crate::agent::append_assistant(history, "", &text, &items);
            for event in crate::agent::assistant_session_events("", &text, &items) {
                Self::persist(&self.store, session, event);
            }

            if let Some(error) = stream_error {
                mark_calls_failed(
                    history,
                    &self.store,
                    session,
                    &tool_calls,
                    &format!("provider stream interrupted: {error}"),
                );
                // No retry ladder here: the parent turn already has recovery
                // machinery, and a failed subagent surfaces as an errored
                // tool result the parent can choose to re-delegate.
                let partial = text.trim();
                if partial.is_empty() {
                    return Err(format!("provider stream interrupted: {error}"));
                }
                // Hand back what arrived so the parent can use or re-delegate
                // the partial findings instead of losing them.
                return Err(format!(
                    "provider stream interrupted: {error}. Partial output before the \
                     interruption: {}",
                    truncate_utf8(partial, REPORT_MAX_BYTES)
                ));
            }

            if tool_calls.is_empty() {
                if text.trim().is_empty() {
                    // Treat an empty reply like any other stall: nudge and
                    // continue within budget. An empty reply adds no
                    // assistant message, so fold the note into a trailing
                    // user message instead of creating two adjacent ones.
                    const NUDGE: &str = "[system note: your previous response produced no output; \
                                         continue and complete the task.]";
                    push_request_note(history, NUDGE);
                    // Record what the model actually saw, so the durable
                    // transcript explains the retried turn.
                    Self::persist(
                        &self.store,
                        session,
                        session::SessionEvent::UserMessage {
                            message: session::StoredMessage::from_llm(&Message::user(NUDGE)),
                        },
                    );
                    continue;
                }
                // Text-only reply: this *is* the report.
                return Ok(truncate_utf8(text.trim(), REPORT_MAX_BYTES).to_owned());
            }

            // The final turn offers no tools, but a model can still emit
            // calls. Never execute them (workspace mode would run edits after
            // the budget is spent): answer each with an error so history stays
            // valid, and return whatever text came with them as the report.
            if final_report_turn {
                mark_calls_failed(
                    history,
                    &self.store,
                    session,
                    &tool_calls,
                    "tool calls are not allowed on the final report turn; the call was not executed",
                );
                let report = format!(
                    "[subagent requested tools on its final turn; no tools were executed] {}",
                    if text.trim().is_empty() {
                        "(no report text)"
                    } else {
                        text.trim()
                    }
                );
                return Ok(truncate_utf8(&report, REPORT_MAX_BYTES).to_owned());
            }

            self.dispatch_tool_batches(
                registry,
                secret_masker,
                history,
                session,
                tool_calls,
                &cancel,
            )
            .await?;
        }
    }

    /// Program-order dispatch mirroring the parent agent through the shared
    /// batch executor. Results are persisted in provider call order even when
    /// independent tools complete in another order. A launched non-read-only
    /// call that is interrupted is reported as having unknown execution
    /// status, never as a confirmed ordinary cancellation.
    async fn dispatch_tool_batches(
        &self,
        registry: &ToolRegistry,
        secret_masker: &Arc<SecretMasker>,
        history: &mut Vec<Message>,
        session: &mut Option<session::Session>,
        tool_calls: Vec<llm::ToolCall>,
        cancel: &CancellationToken,
    ) -> Result<(), String> {
        let batches = plan_tool_batches(tool_calls, registry);
        for (index, batch) in batches.iter().enumerate() {
            let launch_limit = if batch.concurrent() {
                match batch.class {
                    tools::Concurrency::ReadOnly => MAX_CONCURRENT_READ_ONLY_TOOLS,
                    tools::Concurrency::Parallel => MAX_CONCURRENT_PARALLEL_TOOLS,
                    tools::Concurrency::Exclusive => 1,
                }
            } else {
                1
            };
            let mut control = CancellationControl::new(cancel, DispatchCancellation::Explicit);
            let mut hooks = NoopToolDispatchHooks;
            let outcome = execute_tool_batch_with_secrets(
                registry,
                batch,
                launch_limit,
                &mut control,
                &mut hooks,
                Some(secret_masker.as_ref()),
                false,
            )
            .await;

            for (call, call_outcome) in batch.calls.iter().zip(outcome.outcomes) {
                let content = call_outcome.output.content;
                let is_error = call_outcome.output.is_error;
                history.push(Message {
                    role: Role::Tool,
                    content: vec![Content::ToolResult {
                        tool_call_id: call.id.clone(),
                        content: content.clone(),
                        is_error,
                    }],
                });
                Self::persist(
                    &self.store,
                    session,
                    session::SessionEvent::ToolResult {
                        tool_call_id: call.id.clone(),
                        content,
                        is_error,
                        tool_name: Some(call.name.clone()),
                    },
                );
            }
            if outcome.cancellation.is_some() {
                // Calls in later batches never ran. Give each a result so the
                // child history and its durable session stay valid.
                let skipped = batches[index + 1..]
                    .iter()
                    .flat_map(|batch| batch.calls.iter().cloned())
                    .collect::<Vec<_>>();
                mark_calls_failed(
                    history,
                    &self.store,
                    session,
                    &skipped,
                    "cancelled before tool execution",
                );
                return Err("cancelled by user".into());
            }
        }
        Ok(())
    }
}

impl SubagentRunnerImpl {
    /// The parent's current provider and model.
    fn current_selection(&self) -> (Arc<dyn Provider>, String, Arc<SecretMasker>) {
        let state = self
            .model_state
            .read()
            .expect("subagent model state lock poisoned");
        (
            state.provider.clone(),
            state.model.clone(),
            state.secret_masker.clone(),
        )
    }

    /// Resolve the delegation's model, or `[subagents].model` when it names
    /// none. `None` keeps the parent's selection. Runs before the workspace
    /// gate is taken, so a slow model list never blocks other mutations.
    async fn resolve_target(
        &self,
        requested: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<Option<ResolvedModel>, String> {
        let (request, configured) = match (requested, self.models.default_model()) {
            (Some(request), _) => (request, false),
            (None, Some(default)) => (default, true),
            (None, None) => return Ok(None),
        };
        let (provider, model, secret_masker) = self.current_selection();
        let current = CurrentModel {
            provider: &provider,
            model: &model,
        };
        let resolved = self.models.resolve(request, &current, cancel).await;
        resolved.map(Some).map_err(|error| {
            let error = if configured {
                format!("[subagents].model `{request}`: {error}")
            } else {
                error
            };
            secret_masker.mask_text(&error)
        })
    }
}

#[async_trait]
impl ModelCatalog for SubagentRunnerImpl {
    async fn describe(
        &self,
        provider: Option<&str>,
        query: Option<&str>,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        let (current_provider, model, secret_masker) = self.current_selection();
        let current = CurrentModel {
            provider: &current_provider,
            model: &model,
        };
        self.models
            .describe(provider, query, &current, &cancel)
            .await
            .map(|text| secret_masker.mask_text(&text))
            .map_err(|error| secret_masker.mask_text(&error))
    }
}

#[async_trait]
impl SubagentRunner for SubagentRunnerImpl {
    async fn run(
        &self,
        request: SubagentRequest<'_>,
        cancel: CancellationToken,
    ) -> Result<String, String> {
        let SubagentRequest {
            description,
            prompt,
            mode,
            model,
        } = request;
        if self.config.max_turns == 0 {
            return Err("subagents are disabled".into());
        }
        let target = self.resolve_target(model, &cancel).await?;
        let _workspace_permit = if mode == SubagentMode::Workspace {
            match self.execution_gate.as_ref() {
                Some(gate) => {
                    if cancel.is_cancelled() {
                        return Err("cancelled by user".into());
                    }
                    let permit = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => return Err("cancelled by user".into()),
                        permit = gate.lock() => permit,
                    };
                    if cancel.is_cancelled() {
                        return Err("cancelled by user".into());
                    }
                    Some(permit)
                }
                None => None,
            }
        } else {
            None
        };
        self.execute(
            &SubagentRun {
                description: description.to_owned(),
                prompt: prompt.to_owned(),
            },
            mode,
            target,
            cancel,
        )
        .await
    }
}

/// Add a request-local instruction while preserving provider role
/// alternation. In particular, a one-turn child already ends in its initial
/// user prompt, so the final-report note must fold into that message rather
/// than create two adjacent user messages.
fn push_request_note(history: &mut Vec<Message>, note: &str) {
    if let Some(Message {
        role: Role::User,
        content,
    }) = history.last_mut()
    {
        content.push(Content::Text(note.to_owned()));
    } else {
        history.push(Message::user(note));
    }
}

/// Give every streamed-but-unexecuted tool call a failed result so history
/// stays provider-valid, then record the same durably.
fn mark_calls_failed(
    history: &mut Vec<Message>,
    store: &Option<SessionStore>,
    session: &mut Option<session::Session>,
    calls: &[llm::ToolCall],
    reason: &str,
) {
    for call in calls {
        history.push(Message::tool_result(
            call.id.clone(),
            reason.to_owned(),
            true,
        ));
        SubagentRunnerImpl::persist(
            store,
            session,
            session::SessionEvent::ToolResult {
                tool_call_id: call.id.clone(),
                content: reason.to_owned(),
                is_error: true,
                tool_name: Some(call.name.clone()),
            },
        );
    }
}

/// Last assistant text in history, for budget-exhaustion hand-backs.
fn last_assistant_text(history: &[Message]) -> Option<String> {
    history
        .iter()
        .rev()
        .find_map(|message| {
            (message.role == Role::Assistant).then(|| {
                message
                    .content
                    .iter()
                    .filter_map(|content| match content {
                        Content::Text(text) => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
        })
        .filter(|text| !text.trim().is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;
    use llm::{EventStream, LlmError, ModelInfo};
    use serde_json::json;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    /// A default-model request, for tests that do not exercise selection.
    fn request<'a>(
        description: &'a str,
        prompt: &'a str,
        mode: SubagentMode,
    ) -> SubagentRequest<'a> {
        SubagentRequest {
            description,
            prompt,
            mode,
            model: None,
        }
    }

    type SeenRequest = (Option<String>, Vec<String>, Vec<Message>);

    /// Provider that answers each request from a scripted list, recording
    /// every system prompt, tool set, and message list it was handed.
    struct ScriptProvider {
        scripts: Vec<Vec<Result<StreamEvent, String>>>,
        seen: Mutex<Vec<SeenRequest>>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl ScriptProvider {
        fn new(scripts: Vec<Vec<ScriptStep>>) -> Self {
            Self {
                scripts,
                seen: Mutex::new(Vec::new()),
                calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn done(stop: &str) -> ScriptStep {
            Ok(StreamEvent::Done {
                stop_reason: Some(stop.to_owned()),
                usage: None,
            })
        }
    }

    type ScriptStep = Result<StreamEvent, String>;

    #[async_trait]
    impl Provider for ScriptProvider {
        fn name(&self) -> &str {
            "script"
        }

        async fn stream(&self, request: &CompletionRequest) -> Result<EventStream, LlmError> {
            let index = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.seen.lock().unwrap().push((
                request.system.clone(),
                request.tools.iter().map(|t| t.name.clone()).collect(),
                request.messages.clone(),
            ));
            let script = self.scripts.get(index).cloned().unwrap_or_default();
            Ok(Box::pin(stream::iter(
                script
                    .into_iter()
                    .map(|step| step.map_err(LlmError::Stream)),
            )))
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    fn runner_with(provider: Arc<ScriptProvider>) -> SubagentRunnerImpl {
        let workspace = tempfile::tempdir().unwrap();
        // Leak the tempdir so the canonicalized workspace root outlives the
        // test; these tests never clean up /tmp otherwise.
        let root = std::mem::ManuallyDrop::new(workspace);
        SubagentRunnerImpl::new(
            provider,
            "demo",
            root.path().canonicalize().unwrap(),
            false,
            "",
            SubagentPolicy::default(),
            None,
            None,
        )
    }

    #[tokio::test]
    async fn opaque_state_stays_interleaved_with_tool_calls() {
        // Codex continuation state must keep its position between calls.
        let call = |id: &str| {
            Ok(StreamEvent::ToolCallComplete(llm::ToolCall {
                id: id.into(),
                name: "missing".into(),
                arguments: serde_json::json!({}),
            }))
        };
        let opaque = |n: u64| {
            Ok(StreamEvent::OpaqueState {
                provider: "openai-codex".into(),
                data: serde_json::json!({ "n": n }),
            })
        };
        let provider = Arc::new(ScriptProvider::new(vec![
            vec![
                opaque(1),
                call("a"),
                opaque(2),
                call("b"),
                ScriptProvider::done("tool_calls"),
            ],
            vec![
                Ok(StreamEvent::TextDelta("report".into())),
                ScriptProvider::done("stop"),
            ],
        ]));
        let runner = runner_with(provider.clone());
        runner
            .run(
                SubagentRequest {
                    description: "audit",
                    prompt: "go",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let (_, _, messages) = &provider.seen.lock().unwrap()[1];
        let assistant = messages
            .iter()
            .find(|message| message.role == Role::Assistant)
            .unwrap();
        let order = assistant
            .content
            .iter()
            .map(|content| match content {
                Content::Opaque { data, .. } => format!("o{}", data["n"]),
                Content::ToolCall(call) => format!("c{}", call.id),
                other => format!("{other:?}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(order, ["o1", "ca", "o2", "cb"]);
    }

    #[tokio::test]
    async fn truncated_stream_is_not_a_successful_report() {
        let provider = Arc::new(ScriptProvider::new(vec![vec![Ok(StreamEvent::TextDelta(
            "partial fin".into(),
        ))]]));
        let runner = runner_with(provider);
        let error = runner
            .run(
                SubagentRequest {
                    description: "audit",
                    prompt: "go",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(error.contains("without a terminal event"), "{error}");
    }

    #[test]
    fn child_budget_follows_a_smaller_model_window() {
        let unknown = child_context_budget(0);
        assert_eq!(
            unknown,
            CHILD_CONTEXT_MAX_TOKENS - CHILD_FINAL_REPORT_RESERVE_TOKENS
        );
        assert_eq!(child_context_budget(1_000_000), unknown);
        let small = child_context_budget(32_000);
        assert!(small > 0 && small < 24_000, "{small}");
    }

    #[tokio::test]
    async fn empty_reply_nudge_keeps_roles_alternating() {
        let provider = Arc::new(ScriptProvider::new(vec![
            vec![ScriptProvider::done("stop")],
            vec![
                Ok(StreamEvent::TextDelta("report".into())),
                ScriptProvider::done("stop"),
            ],
        ]));
        let runner = runner_with(provider.clone());
        runner
            .run(
                SubagentRequest {
                    description: "audit",
                    prompt: "go",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let (_, _, messages) = &provider.seen.lock().unwrap()[1];
        assert!(
            messages
                .windows(2)
                .all(|pair| !(pair[0].role == Role::User && pair[1].role == Role::User)),
            "{messages:?}"
        );
    }

    #[tokio::test]
    async fn interrupted_stream_returns_partial_output() {
        let provider = Arc::new(ScriptProvider::new(vec![vec![
            Ok(StreamEvent::TextDelta("found 2 issues so far".into())),
            Err("connection reset".into()),
        ]]));
        let error = runner_with(provider)
            .run(
                SubagentRequest {
                    description: "audit",
                    prompt: "scan the crate",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(error.contains("provider stream interrupted"), "{error}");
        assert!(error.contains("connection reset"), "{error}");
        assert!(
            error.contains("Partial output before the interruption: found 2 issues so far"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn interrupted_stream_without_text_has_no_partial_suffix() {
        let provider = Arc::new(ScriptProvider::new(vec![vec![Err(
            "connection reset".into()
        )]]));
        let error = runner_with(provider)
            .run(
                SubagentRequest {
                    description: "audit",
                    prompt: "scan the crate",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(error.contains("provider stream interrupted"), "{error}");
        assert!(!error.contains("Partial output"), "{error}");
    }

    #[tokio::test]
    async fn text_only_reply_is_the_report() {
        let provider = Arc::new(ScriptProvider::new(vec![vec![
            Ok(StreamEvent::TextDelta("found 3 issues".into())),
            ScriptProvider::done("stop"),
        ]]));
        let runner = runner_with(provider.clone());
        let report = runner
            .run(
                SubagentRequest {
                    description: "audit",
                    prompt: "scan the crate",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(report, "found 3 issues");
        // The child saw a fresh one-message context with the subagent prompt.
        let (system, tools, _) = &provider.seen.lock().unwrap()[0];
        // The read-only preamble is mode-aware and states the enforced
        // restriction.
        assert!(system.as_deref().unwrap().contains("read-only subagent"));
        assert!(
            system
                .as_deref()
                .unwrap()
                .contains("mutation and command tools are unavailable")
        );
        assert!(!tools.iter().any(|name| name == "subagent"), "{tools:?}");
    }

    #[tokio::test]
    async fn direct_runner_masks_provider_requests_and_responses() {
        let provider = Arc::new(ScriptProvider::new(vec![vec![
            Ok(StreamEvent::TextDelta("secret-value".into())),
            ScriptProvider::done("stop"),
        ]]));
        let masker =
            Arc::new(SecretMasker::new([("TOKEN".into(), "secret-value".into())]).unwrap());
        let runner = runner_with(provider.clone()).with_secret_masker(masker);

        let report = runner
            .run(
                SubagentRequest {
                    description: "audit secret-value",
                    prompt: "inspect secret-value",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();

        assert_eq!(report, "{{harness-secret:TOKEN}}");
        let seen = format!("{:?}", provider.seen.lock().unwrap());
        assert!(!seen.contains("secret-value"), "{seen}");
        assert!(seen.contains("{{harness-secret:TOKEN}}"), "{seen}");
    }

    #[tokio::test]
    async fn workspace_mode_uses_the_workspace_preamble() {
        let provider = Arc::new(ScriptProvider::new(vec![vec![
            Ok(StreamEvent::TextDelta("done".into())),
            ScriptProvider::done("stop"),
        ]]));
        let runner = runner_with(provider.clone());
        runner
            .run(
                SubagentRequest {
                    description: "fix it",
                    prompt: "edit the file",
                    mode: SubagentMode::Workspace,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let (system, _, _) = &provider.seen.lock().unwrap()[0];
        assert!(
            system
                .as_deref()
                .unwrap()
                .contains("autonomous workspace subagent")
        );
        assert!(
            system
                .as_deref()
                .unwrap()
                .contains("Complete the task with the available tools")
        );
    }

    #[test]
    fn child_history_budget_discards_old_tool_evidence() {
        let registry = ToolRegistry::empty();
        let mut history = vec![Message::user("original task")];
        for index in 0..6 {
            history.push(Message::assistant(vec![Content::Text(format!(
                "analysis {index}"
            ))]));
            history.push(Message::tool_result(
                format!("call-{index}"),
                "x".repeat(20_000),
                false,
            ));
        }
        bound_child_history(&mut history, "system", &registry, 100);
        // The newest exchange is always kept for synthesis, even when it
        // alone exceeds the budget; everything older is discarded.
        assert_eq!(history.len(), 3);
        assert!(matches!(
            history[2].content.as_slice(),
            [Content::ToolResult { tool_call_id, .. }] if tool_call_id == "call-5"
        ));
        assert_eq!(history[0].content.len(), 1);
        assert!(history.len() < 13);
    }

    #[test]
    fn history_within_budget_keeps_full_tool_output() {
        let registry = ToolRegistry::empty();
        let big = "x".repeat(20_000);
        let mut history = vec![
            Message::user("task"),
            assistant_call(0),
            Message::tool_result("call-0", big.clone(), false),
        ];
        bound_child_history(&mut history, "system", &registry, 100_000);
        assert!(matches!(
            history[2].content.as_slice(),
            [Content::ToolResult { content, .. }] if *content == big
        ));
    }

    #[test]
    fn over_budget_cuts_oldest_evidence_first_with_a_marker() {
        let registry = ToolRegistry::empty();
        let mut history = vec![Message::user("task")];
        for index in 0..2 {
            history.push(assistant_call(index));
            history.push(Message::tool_result(
                format!("call-{index}"),
                "x".repeat(20_000),
                false,
            ));
        }
        // Fits only once the oldest result is cut.
        bound_child_history(&mut history, "system", &registry, 7_000);
        let text = |i: usize| match history[i].content.as_slice() {
            [Content::ToolResult { content, .. }] => content.clone(),
            other => panic!("{other:?}"),
        };
        assert!(text(2).contains("[truncated"), "{}", text(2));
        assert!(text(2).len() <= CHILD_TOOL_EVIDENCE_MAX_BYTES);
        assert_eq!(text(4).len(), 20_000);
    }

    fn assistant_call(index: usize) -> Message {
        Message::assistant(vec![Content::ToolCall(llm::ToolCall {
            id: format!("call-{index}"),
            name: "missing".into(),
            arguments: json!({}),
        })])
    }

    #[test]
    fn trimmed_history_never_has_adjacent_user_messages() {
        let registry = ToolRegistry::empty();
        let mut history = vec![
            Message::user("task"),
            assistant_call(0),
            Message::tool_result("call-0", "x".repeat(20_000), false),
            Message::user("[system note: no output]"),
            assistant_call(1),
            Message::tool_result("call-1", "x".repeat(20_000), false),
            assistant_call(2),
            Message::tool_result("call-2", "small", false),
        ];
        bound_child_history(&mut history, "system", &registry, 100);
        assert!(
            history
                .windows(2)
                .all(|pair| !(pair[0].role == Role::User && pair[1].role == Role::User)),
            "{history:?}"
        );
        assert_ne!(history[1].role, Role::User);
    }

    #[test]
    fn trimmed_history_never_orphans_a_tool_result() {
        let registry = ToolRegistry::empty();
        for budget in [1, 2_000, 6_000, 12_000] {
            let mut history = vec![Message::user("task")];
            for index in 0..6 {
                // Two parallel calls per exchange, plus a request note.
                history.push(Message::assistant(vec![
                    Content::ToolCall(llm::ToolCall {
                        id: format!("a{index}"),
                        name: "missing".into(),
                        arguments: json!({}),
                    }),
                    Content::ToolCall(llm::ToolCall {
                        id: format!("b{index}"),
                        name: "missing".into(),
                        arguments: json!({}),
                    }),
                ]));
                history.push(Message::tool_result(
                    format!("a{index}"),
                    "x".repeat(8_000),
                    false,
                ));
                history.push(Message::tool_result(
                    format!("b{index}"),
                    "y".repeat(8_000),
                    false,
                ));
                if index % 2 == 0 {
                    history.push(Message::user("[system note: continue]"));
                }
            }
            bound_child_history(&mut history, "system", &registry, budget);
            assert_eq!(history[0].role, Role::User);
            assert_eq!(history[1].role, Role::Assistant, "budget {budget}");
            let mut open_calls: Vec<String> = Vec::new();
            for message in &history[1..] {
                match message.role {
                    Role::Assistant => {
                        open_calls = message
                            .content
                            .iter()
                            .filter_map(|content| match content {
                                Content::ToolCall(call) => Some(call.id.clone()),
                                _ => None,
                            })
                            .collect();
                    }
                    Role::Tool => {
                        for content in &message.content {
                            if let Content::ToolResult { tool_call_id, .. } = content {
                                assert!(
                                    open_calls.contains(tool_call_id),
                                    "orphan {tool_call_id} at budget {budget}"
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    #[test]
    fn trimming_keeps_the_newest_exchange() {
        let registry = ToolRegistry::empty();
        let mut history = vec![Message::user("task")];
        for index in 0..6 {
            history.push(assistant_call(index));
            history.push(Message::tool_result(
                format!("call-{index}"),
                format!("evidence-{index}"),
                false,
            ));
        }
        bound_child_history(&mut history, "system", &registry, 1);
        assert!(history.len() >= 3);
        let last = history.last().unwrap();
        assert!(matches!(
            last.content.as_slice(),
            [Content::ToolResult { content, .. }] if content == "evidence-5"
        ));
    }

    #[tokio::test]
    async fn final_turn_tool_calls_are_not_dispatched() {
        let max_turns = SubagentPolicy::default().max_turns;
        let call = || {
            Ok(StreamEvent::ToolCallComplete(llm::ToolCall {
                id: format!("c{}", rand_suffix()),
                name: "missing".into(),
                arguments: json!({}),
            }))
        };
        let mut scripts = Vec::new();
        for _ in 0..max_turns - 1 {
            scripts.push(vec![call(), ScriptProvider::done("tool_calls")]);
        }
        scripts.push(vec![
            Ok(StreamEvent::TextDelta("partial findings".into())),
            call(),
            ScriptProvider::done("tool_calls"),
        ]);
        let provider = Arc::new(ScriptProvider::new(scripts));
        let runner = runner_with(provider.clone());
        let report = runner
            .run(
                SubagentRequest {
                    description: "loop",
                    prompt: "keep exploring",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(report.contains("no tools were executed"), "{report}");
        assert!(report.contains("partial findings"), "{report}");
        assert_eq!(provider.seen.lock().unwrap().len(), max_turns);
    }

    #[test]
    fn request_note_preserves_a_trailing_user_role() {
        let mut history = vec![Message::user("task")];
        push_request_note(&mut history, "final report now");
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].role, Role::User);
        assert_eq!(history[0].content.len(), 2);
    }

    #[tokio::test]
    async fn final_budget_turn_disables_tools_and_requests_a_report() {
        // The model keeps asking for a tool until the final reserved turn,
        // where the request must expose no tools and explicitly demand the
        // best report from evidence already gathered.
        let max_turns = SubagentPolicy::default().max_turns;
        let mut scripts = Vec::new();
        for _ in 0..max_turns - 1 {
            scripts.push(vec![
                Ok(StreamEvent::ToolCallComplete(llm::ToolCall {
                    id: format!("c{}", rand_suffix()),
                    name: "missing".into(),
                    arguments: json!({}),
                })),
                ScriptProvider::done("tool_calls"),
            ]);
        }
        scripts.push(vec![
            Ok(StreamEvent::TextDelta("best available report".into())),
            ScriptProvider::done("stop"),
        ]);
        let provider = Arc::new(ScriptProvider::new(scripts));
        let runner = runner_with(provider.clone());
        let report = runner
            .run(
                SubagentRequest {
                    description: "loop",
                    prompt: "keep exploring",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(report, "best available report");
        let seen = provider.seen.lock().unwrap();
        assert_eq!(seen.len(), max_turns);
        assert!(seen.last().unwrap().1.is_empty(), "final request has tools");
    }

    fn rand_suffix() -> usize {
        use std::sync::atomic::Ordering;
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        COUNTER.fetch_add(1, Ordering::SeqCst)
    }

    /// A provider whose stream never yields; cancellation must break the
    /// hang.
    struct HangingProvider;

    #[async_trait]
    impl Provider for HangingProvider {
        fn name(&self) -> &str {
            "hang"
        }
        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            Ok(Box::pin(stream::unfold((), |state| async move {
                let _ = state;
                futures_util::future::pending::<()>().await;
                None::<(Result<StreamEvent, LlmError>, ())>
            })))
        }
        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    #[tokio::test]
    async fn cancellation_surfaces_as_an_error() {
        let runner: SubagentRunnerImpl = runner_with_hanging();
        let cancel = CancellationToken::new();
        cancel.cancel();
        let outcome = runner
            .run(request("x", "y", SubagentMode::ReadOnly), cancel)
            .await;
        assert_eq!(outcome.unwrap_err(), "cancelled by user");
    }

    /// Like [`runner_with`] but for any provider double.
    fn runner_with_dyn(provider: Arc<dyn Provider>) -> SubagentRunnerImpl {
        let workspace = tempfile::tempdir().unwrap();
        let root = std::mem::ManuallyDrop::new(workspace);
        SubagentRunnerImpl::new(
            provider,
            "demo",
            root.path().canonicalize().unwrap(),
            false,
            "",
            SubagentPolicy::default(),
            None,
            None,
        )
    }

    fn runner_with_hanging() -> SubagentRunnerImpl {
        let workspace = tempfile::tempdir().unwrap();
        let root = std::mem::ManuallyDrop::new(workspace);
        SubagentRunnerImpl::new(
            Arc::new(HangingProvider),
            "demo",
            root.path().canonicalize().unwrap(),
            false,
            "",
            SubagentPolicy::default(),
            None,
            None,
        )
    }

    #[test]
    fn child_registries_inherit_selected_skills_including_empty_catalogs() {
        let workspace = tempfile::tempdir().unwrap();
        let defaults = workspace.path().join(".harness/skills");
        std::fs::create_dir_all(&defaults).unwrap();
        std::fs::write(
            defaults.join("default.md"),
            "---\nname: default\ndescription: Default skill\n---\nDefault instructions\n",
        )
        .unwrap();
        let selected = tempfile::tempdir().unwrap();
        std::fs::write(
            selected.path().join("custom.md"),
            "---\nname: custom\ndescription: Selected skill\n---\nSelected instructions\n",
        )
        .unwrap();
        let catalog =
            tools::discover(&[(selected.path().to_path_buf(), tools::SkillMode::Harness)]);
        assert_eq!(catalog.skills.len(), 1);
        for catalog in [catalog, tools::discover(&[])] {
            let runner = SubagentRunnerImpl::new(
                Arc::new(ScriptProvider::new(Vec::new())),
                "demo",
                workspace.path(),
                false,
                "",
                SubagentPolicy::default(),
                None,
                None,
            )
            .with_skills(catalog.clone());
            for mode in [SubagentMode::ReadOnly, SubagentMode::Workspace] {
                let registry = runner.registry(mode).unwrap();
                assert_eq!(registry.skills(), Some(&catalog));
            }
        }
    }

    #[test]
    fn workspace_child_registry_does_not_reacquire_the_outer_gate() {
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let runner =
            runner_with_dyn(Arc::new(ScriptProvider::new(Vec::new()))).with_execution_gate(gate);

        let registry = runner.registry(SubagentMode::Workspace).unwrap();
        assert!(registry.execution_gate().is_none());
    }

    #[tokio::test]
    async fn workspace_subagent_cancels_while_waiting_for_the_outer_gate() {
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let owner = gate.lock().await;
        let runner = runner_with_dyn(Arc::new(ScriptProvider::new(Vec::new())))
            .with_execution_gate(gate.clone());
        let cancel = CancellationToken::new();
        cancel.cancel();

        let result = runner
            .run(
                request("blocked", "prompt", SubagentMode::Workspace),
                cancel,
            )
            .await;

        assert_eq!(result.unwrap_err(), "cancelled by user");
        drop(owner);
    }

    #[tokio::test]
    async fn disabled_runner_refuses_to_run() {
        let workspace = tempfile::tempdir().unwrap();
        let runner = SubagentRunnerImpl::new(
            Arc::new(ScriptProvider::new(Vec::new())),
            "demo",
            workspace.path(),
            false,
            "",
            SubagentPolicy {
                max_turns: 0,
                ..SubagentPolicy::default()
            },
            None,
            None,
        );
        let outcome = runner
            .run(
                request("x", "y", SubagentMode::ReadOnly),
                CancellationToken::new(),
            )
            .await;
        assert_eq!(outcome.unwrap_err(), "subagents are disabled");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn cancel_gives_every_later_batch_a_result() {
        let root = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let workspace = std::fs::canonicalize(workspace.path()).unwrap();
        let store = session::SessionStore::new(root.path(), &workspace).unwrap();
        let bash = |id: &str| {
            Ok(StreamEvent::ToolCallComplete(llm::ToolCall {
                id: id.into(),
                name: "bash".into(),
                arguments: serde_json::json!({"command": "sleep 5"}),
            }))
        };
        // Two exclusive calls run as two batches; cancel during the first.
        let provider = Arc::new(ScriptProvider::new(vec![vec![
            bash("first"),
            bash("second"),
            ScriptProvider::done("tool_calls"),
        ]]));
        let runner = SubagentRunnerImpl::new(
            provider,
            "demo",
            workspace,
            false,
            "",
            SubagentPolicy::default(),
            Some(store.clone()),
            None,
        );
        let cancel = CancellationToken::new();
        let canceller = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
            canceller.cancel();
        });
        let error = runner
            .run(request("work", "go", SubagentMode::Workspace), cancel)
            .await
            .unwrap_err();
        assert!(error.contains("cancelled"), "{error}");
        let child = store.open(&store.list().unwrap()[0].id).unwrap();
        let count = |tool_result: bool| {
            child
                .events
                .iter()
                .filter(|record| {
                    if tool_result {
                        matches!(record.event, session::SessionEvent::ToolResult { .. })
                    } else {
                        matches!(record.event, session::SessionEvent::ToolCall { .. })
                    }
                })
                .count()
        };
        assert_eq!(count(false), 2);
        assert_eq!(count(true), 2, "every call needs a result");
    }

    #[tokio::test]
    async fn requested_models_run_on_their_resolved_provider_and_are_reported() {
        let root = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let workspace = std::fs::canonicalize(workspace.path()).unwrap();
        let store = session::SessionStore::new(root.path(), workspace.clone()).unwrap();
        let parent = Arc::new(CatalogProvider::new("parent", &["demo"], Vec::new()));
        let other = Arc::new(CatalogProvider::new(
            "opencode-go",
            &["deepseek-v4", "deepseek-v3.2", "deepseek-v4-flash"],
            vec![
                vec![
                    Ok(StreamEvent::TextDelta("deep report".into())),
                    ScriptProvider::done("stop"),
                ];
                2
            ],
        ));
        let factory: ProviderFactory = Arc::new({
            let other = other.clone();
            move |name: &str| match name {
                "opencode-go" => Ok(other.clone() as Arc<dyn Provider>),
                _ => Err(anyhow::anyhow!("unknown provider {name}")),
            }
        });
        let directory: crate::ProviderDirectory = Arc::new(|| {
            vec![crate::ProviderEntry {
                name: "opencode-go".into(),
                aliases: vec!["go".into()],
                available: true,
                setup_hint: None,
            }]
        });
        let settings = SubagentModelSettings {
            providers: Some(directory),
            ..SubagentModelSettings::default()
        };
        let runner = SubagentRunnerImpl::new(
            parent.clone(),
            "demo",
            workspace.clone(),
            false,
            "",
            SubagentPolicy::default(),
            Some(store.clone()),
            None,
        )
        .with_model_settings(settings.clone(), Some(factory.clone()));
        let report = runner
            .run(
                SubagentRequest {
                    model: Some("deepseek"),
                    ..request("audit", "scan it", SubagentMode::ReadOnly)
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(report, "[model: opencode-go:deepseek-v4]\ndeep report");
        assert_eq!(*other.models_requested.lock().unwrap(), ["deepseek-v4"]);
        assert_eq!(parent.inner.calls.load(Ordering::SeqCst), 0);
        // The child session header records what actually ran.
        let child = store.list().unwrap().pop().expect("child session");
        assert_eq!(child.provider.as_deref(), Some("opencode-go"));
        assert_eq!(child.model.as_deref(), Some("deepseek-v4"));

        // `[subagents].model` applies to delegations that name no model.
        let configured = SubagentRunnerImpl::new(
            parent.clone(),
            "demo",
            workspace.clone(),
            false,
            "",
            SubagentPolicy::default(),
            None,
            None,
        )
        .with_model_settings(
            SubagentModelSettings {
                default_model: Some("go:deepseek flash".into()),
                ..settings.clone()
            },
            Some(factory.clone()),
        );
        let report = configured
            .run(
                request("audit", "scan it", SubagentMode::ReadOnly),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert!(report.starts_with("[model: opencode-go:deepseek-v4-flash]"));
        assert_eq!(parent.inner.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn ambiguous_models_fail_before_any_request_or_workspace_gate() {
        let parent = Arc::new(CatalogProvider::new(
            "parent",
            &["claude-opus-5-5", "claude-sonnet-5-5"],
            Vec::new(),
        ));
        let gate = ToolExecutionGate::default();
        // Holding the gate proves resolution fails before waiting on it.
        let _held = gate.lock().await;
        let runner = runner_with_dyn(parent.clone())
            .with_execution_gate(gate.clone())
            .with_model_settings(SubagentModelSettings::default(), None);
        let error = runner
            .run(
                SubagentRequest {
                    model: Some("claude"),
                    ..request("audit", "scan it", SubagentMode::Workspace)
                },
                CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(error.contains("ambiguous"), "{error}");
        assert!(error.contains("parent:claude-opus-5-5"), "{error}");
        assert!(error.contains("Ask the user"), "{error}");
        assert_eq!(parent.inner.calls.load(Ordering::SeqCst), 0);

        // A bad configured default names its config key.
        let runner = runner_with_dyn(parent.clone()).with_model_settings(
            SubagentModelSettings {
                default_model: Some("gemini".into()),
                ..SubagentModelSettings::default()
            },
            None,
        );
        let error = runner
            .run(
                request("audit", "scan it", SubagentMode::ReadOnly),
                CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(error.starts_with("[subagents].model `gemini`:"), "{error}");
    }

    #[tokio::test]
    async fn models_tool_answers_through_the_runner_with_secrets_masked() {
        let parent = Arc::new(CatalogProvider::new(
            "parent",
            &["claude-opus-5-5", "model-sk-secret-1"],
            Vec::new(),
        ));
        let runner = runner_with_dyn(parent).with_secret_masker(Arc::new(
            SecretMasker::new(vec![("KEY".into(), "sk-secret-1".into())]).unwrap(),
        ));
        let listing = runner
            .describe(None, None, CancellationToken::new())
            .await
            .unwrap();
        assert!(listing.contains("claude-opus-5-5"), "{listing}");
        assert!(!listing.contains("sk-secret-1"), "{listing}");
        let answer = runner
            .describe(None, Some("opus"), CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(answer, "`opus` resolves to parent:claude-opus-5-5.");
    }

    /// A named provider with a model list that answers from a script and
    /// records the model each request targeted.
    struct CatalogProvider {
        name: String,
        models: Vec<String>,
        inner: ScriptProvider,
        models_requested: Mutex<Vec<String>>,
    }

    impl CatalogProvider {
        fn new(name: &str, models: &[&str], scripts: Vec<Vec<ScriptStep>>) -> Self {
            Self {
                name: name.to_owned(),
                models: models.iter().map(|id| (*id).to_owned()).collect(),
                inner: ScriptProvider::new(scripts),
                models_requested: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl Provider for CatalogProvider {
        fn name(&self) -> &str {
            &self.name
        }

        async fn stream(&self, request: &CompletionRequest) -> Result<EventStream, LlmError> {
            self.models_requested
                .lock()
                .unwrap()
                .push(request.model.clone());
            self.inner.stream(request).await
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(self
                .models
                .iter()
                .map(|id| ModelInfo {
                    id: id.clone(),
                    name: None,
                    context_length: None,
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn durable_child_session_links_to_parent_and_persists_transcript() {
        let root = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let store = session::SessionStore::new(
            root.path(),
            std::fs::canonicalize(workspace.path()).unwrap(),
        )
        .unwrap();
        let parent = store
            .create(session::SessionCreateOptions::default())
            .unwrap();

        let provider = Arc::new(ScriptProvider::new(vec![vec![
            Ok(StreamEvent::TextDelta("the audit found nothing".into())),
            ScriptProvider::done("stop"),
        ]]));
        let runner = SubagentRunnerImpl::new(
            provider,
            "demo",
            std::fs::canonicalize(workspace.path()).unwrap(),
            false,
            "",
            SubagentPolicy::default(),
            Some(store.clone()),
            Some(parent.id()),
        );
        let report = runner
            .run(
                SubagentRequest {
                    description: "audit tui",
                    prompt: "scan it",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(report, "the audit found nothing");

        // The child session exists in the same store, carries the task title
        // and parent link, and holds the transcript.
        let sessions = store.list().unwrap();
        assert_eq!(sessions.len(), 2, "parent plus one child");
        let child_entry = sessions
            .iter()
            .find(|entry| entry.id != parent.id())
            .expect("child session listed");
        assert_eq!(child_entry.title.as_deref(), Some("audit tui"));
        assert_eq!(child_entry.parent_session, Some(parent.id()));
        let child = store.open(&child_entry.id).unwrap();
        let texts: Vec<String> = child
            .events
            .iter()
            .filter_map(|record| match &record.event {
                session::SessionEvent::UserMessage { message } => {
                    message.content.first().and_then(|content| match content {
                        session::StoredContent::Text { text } => Some(text.clone()),
                        _ => None,
                    })
                }
                _ => None,
            })
            .collect();
        assert!(texts.iter().any(|text| text.contains("scan it")));
    }

    #[tokio::test]
    async fn end_to_end_parent_agent_delegates_and_receives_report() {
        use crate::agent::InputMessage;
        use tools::{ToolConfig, default_registry};
        // Child script: one text-only reply (the report).
        let child_provider = Arc::new(ScriptProvider::new(vec![vec![
            Ok(StreamEvent::TextDelta("crate tui: 0 issues".into())),
            ScriptProvider::done("stop"),
        ]]));

        let workspace = tempfile::tempdir().unwrap();
        let root_canon = std::fs::canonicalize(workspace.path()).unwrap();
        let mut tools = default_registry(ToolConfig::new(&root_canon, false)).unwrap();
        tools
            .register_subagent(Arc::new(SubagentRunnerImpl::new(
                child_provider.clone(),
                "demo",
                root_canon.clone(),
                false,
                "",
                SubagentPolicy::default(),
                None,
                None,
            )))
            .unwrap();

        // Parent script: delegate, then finish after the tool result.
        let parent_provider = Arc::new(ScriptProvider::new(vec![
            vec![
                Ok(StreamEvent::ToolCallComplete(llm::ToolCall {
                    id: "t1".into(),
                    name: tools::SUBAGENT_TOOL_NAME.into(),
                    arguments: json!({
                        "description": "audit tui",
                        "prompt": "count issues in crates/tui"
                    }),
                })),
                ScriptProvider::done("tool_calls"),
            ],
            vec![
                Ok(StreamEvent::TextDelta("delegation done".into())),
                ScriptProvider::done("stop"),
            ],
        ]));

        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = tokio::sync::mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel();
        input_tx.send(InputMessage::Message("go".into())).unwrap();
        drop(input_tx);
        crate::agent::Agent::new(parent_provider.clone(), tools, "demo", cancel)
            .run(input_rx, event_tx)
            .await;

        // Drain events; the run must complete without hanging.
        let mut finished = false;
        while let Ok(event) = event_rx.try_recv() {
            if matches!(event, crate::agent::AgentEvent::TurnFinished) {
                finished = true;
            }
        }
        assert!(finished, "parent turn never finished");

        // The child provider served exactly one request (the delegation).
        assert_eq!(
            child_provider
                .calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
    }

    // -------------------------------------------------------------- retries

    /// Provider double that records whether the child used the retrying
    /// entry point and serves one scripted result per *attempt*.
    struct RetryProbeProvider {
        /// Per-attempt outcomes: an `Err` simulates a transient failure that
        /// `stream_with_retry` should absorb.
        attempts: Mutex<Vec<Result<Vec<StreamEvent>, String>>>,
        attempt_count: std::sync::atomic::AtomicUsize,
        direct_stream_calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl Provider for RetryProbeProvider {
        fn name(&self) -> &str {
            "retry-probe"
        }

        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            self.direct_stream_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(LlmError::Stream("direct stream must not be used".into()))
        }

        async fn stream_with_retry(
            &self,
            _request: &CompletionRequest,
            _on_retry: RetryCallback,
        ) -> Result<EventStream, LlmError> {
            // Deterministic stand-in for the shared backoff: walk the
            // scripted attempts, absorbing transient failures exactly as the
            // real helper would, but with no wall-clock wait.
            loop {
                let index = self
                    .attempt_count
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let outcome = self
                    .attempts
                    .lock()
                    .unwrap()
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| Err("script exhausted".into()));
                match outcome {
                    Ok(events) => return Ok(Box::pin(stream::iter(events.into_iter().map(Ok)))),
                    Err(message) if index + 1 < self.attempts.lock().unwrap().len() => {
                        let _ = message;
                        continue;
                    }
                    Err(message) => {
                        return Err(LlmError::Http {
                            status: 500,
                            body: message,
                            retry_after_secs: None,
                        });
                    }
                }
            }
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    fn report_done() -> StreamEvent {
        StreamEvent::Done {
            stop_reason: Some("stop".into()),
            usage: None,
        }
    }

    #[tokio::test]
    async fn child_uses_stream_with_retry_and_survives_a_transient_failure() {
        let provider = Arc::new(RetryProbeProvider {
            attempts: Mutex::new(vec![
                Err("transient 503".into()),
                Ok(vec![
                    StreamEvent::TextDelta("recovered report".into()),
                    report_done(),
                ]),
            ]),
            attempt_count: std::sync::atomic::AtomicUsize::new(0),
            direct_stream_calls: std::sync::atomic::AtomicUsize::new(0),
        });
        let runner = runner_with_dyn(provider.clone());
        let report = runner
            .run(
                request("x", "y", SubagentMode::ReadOnly),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(report, "recovered report");
        assert_eq!(provider.attempt_count.load(Ordering::SeqCst), 2);
        assert_eq!(
            provider.direct_stream_calls.load(Ordering::SeqCst),
            0,
            "the child must go through stream_with_retry, never direct stream"
        );
    }

    /// A provider whose first `stream_with_retry` attempt never resolves,
    /// so cancellation must break the wait while the stream is being
    /// obtained (e.g. mid-backoff).
    struct HangOnFirstAttemptProvider {
        cancel_probe: CancellationToken,
    }

    #[async_trait]
    impl Provider for HangOnFirstAttemptProvider {
        fn name(&self) -> &str {
            "hang-retry"
        }

        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            unreachable!("direct stream must not be used")
        }

        async fn stream_with_retry(
            &self,
            _request: &CompletionRequest,
            _on_retry: RetryCallback,
        ) -> Result<EventStream, LlmError> {
            // Pend forever once cancelled so the *only* way this future can
            // resolve is the loop's cancel branch — no completion-order race.
            self.cancel_probe.cancelled().await;
            std::future::pending::<Result<EventStream, LlmError>>().await
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    #[tokio::test]
    async fn cancellation_while_obtaining_the_stream_returns_promptly() {
        let cancel = CancellationToken::new();
        let provider = Arc::new(HangOnFirstAttemptProvider {
            cancel_probe: cancel.clone(),
        });
        let runner = runner_with_dyn(provider);
        // Cancel shortly after the run starts, while the provider future is
        // still pending.
        let cancel_task = tokio::spawn({
            let cancel = cancel.clone();
            async move {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                cancel.cancel();
            }
        });
        let outcome = runner
            .run(request("x", "y", SubagentMode::ReadOnly), cancel)
            .await;
        cancel_task.await.unwrap();
        assert_eq!(outcome.unwrap_err(), "cancelled by user");
    }

    // --------------------------------------------- registry single-shot init

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_first_use_builds_each_registry_exactly_once() {
        let runner = Arc::new(runner_with(Arc::new(ScriptProvider::new(Vec::new()))));
        runner.test_registry_builds.store(0, Ordering::SeqCst);

        // Race eight first uses of each mode through get_or_init.
        let mut handles = Vec::new();
        for mode in [SubagentMode::ReadOnly, SubagentMode::Workspace] {
            for _ in 0..8 {
                let runner = runner.clone();
                handles.push(tokio::spawn(async move {
                    runner
                        .registry(mode)
                        .map(|registry| Arc::as_ptr(&registry) as usize)
                }));
            }
        }
        let mut pointers = Vec::new();
        for handle in handles {
            pointers.push(handle.await.unwrap().unwrap());
        }

        // All read-only callers got one Arc, all workspace callers got a
        // different single Arc, and only two constructions ever ran.
        let unique: std::collections::HashSet<usize> = pointers.into_iter().collect();
        assert_eq!(unique.len(), 2, "one distinct registry per mode");
        assert_eq!(
            runner.test_registry_builds.load(Ordering::SeqCst),
            2,
            "each mode's registry must be constructed exactly once"
        );
    }

    // ------------------------------------------------- model snapshot (T8)

    #[tokio::test]
    async fn update_model_retargests_future_children_without_touching_running_snapshots() {
        let root = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let store = session::SessionStore::new(
            root.path(),
            std::fs::canonicalize(workspace.path()).unwrap(),
        )
        .unwrap();
        let parent = store
            .create(session::SessionCreateOptions::default())
            .unwrap();

        let report_a = || {
            vec![
                Ok(StreamEvent::TextDelta("report from a".into())),
                ScriptProvider::done("stop"),
            ]
        };
        let provider_a = Arc::new(ScriptProvider::new(vec![report_a()]));
        let provider_b = Arc::new(ScriptProvider::new(vec![vec![
            Ok(StreamEvent::TextDelta("report from b".into())),
            ScriptProvider::done("stop"),
        ]]));
        let runner = Arc::new(SubagentRunnerImpl::new(
            provider_a.clone(),
            "model-a",
            std::fs::canonicalize(workspace.path()).unwrap(),
            false,
            "",
            SubagentPolicy::default(),
            Some(store.clone()),
            Some(parent.id()),
        ));

        // Child one runs on provider/model A.
        let first = runner
            .run(
                SubagentRequest {
                    description: "child one",
                    prompt: "p",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(first, "report from a");

        // Parent switches to B; future children must follow.
        runner.update_model(provider_b.clone() as Arc<dyn Provider>, "model-b");
        let second = runner
            .run(
                SubagentRequest {
                    description: "child two",
                    prompt: "p",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(second, "report from b");

        assert_eq!(provider_a.calls.load(Ordering::SeqCst), 1);
        assert_eq!(provider_b.calls.load(Ordering::SeqCst), 1);

        // Each child session header recorded the snapshot it ran with.
        let entries = store.list().unwrap();
        let header_model = |title: &str| {
            entries
                .iter()
                .find(|entry| entry.title.as_deref() == Some(title))
                .and_then(|entry| entry.model.clone())
                .unwrap()
        };
        assert_eq!(header_model("child one"), "model-a");
        assert_eq!(header_model("child two"), "model-b");
    }

    #[tokio::test]
    async fn update_parent_session_retargets_future_child_lineage() {
        let root = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let store = session::SessionStore::new(
            root.path(),
            std::fs::canonicalize(workspace.path()).unwrap(),
        )
        .unwrap();
        let parent_a = store
            .create(session::SessionCreateOptions::default())
            .unwrap();
        let parent_b = store
            .create(session::SessionCreateOptions::default())
            .unwrap();
        let provider = Arc::new(ScriptProvider::new(vec![
            vec![
                Ok(StreamEvent::TextDelta("first".into())),
                ScriptProvider::done("stop"),
            ],
            vec![
                Ok(StreamEvent::TextDelta("second".into())),
                ScriptProvider::done("stop"),
            ],
        ]));
        let runner = SubagentRunnerImpl::new(
            provider,
            "demo",
            std::fs::canonicalize(workspace.path()).unwrap(),
            false,
            "",
            SubagentPolicy::default(),
            Some(store.clone()),
            Some(parent_a.id()),
        );

        runner
            .run(
                SubagentRequest {
                    description: "child a",
                    prompt: "p",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        runner.update_parent_session(Some(parent_b.id()));
        runner
            .run(
                SubagentRequest {
                    description: "child b",
                    prompt: "p",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();

        let entries = store.list().unwrap();
        let parent_for = |title: &str| {
            entries
                .iter()
                .find(|entry| entry.title.as_deref() == Some(title))
                .and_then(|entry| entry.parent_session)
        };
        assert_eq!(parent_for("child a"), Some(parent_a.id()));
        assert_eq!(parent_for("child b"), Some(parent_b.id()));
    }

    // ------------------------------------- durable child transcript + usage

    /// Full durability round trip: real tool call in the child, usage-bearing
    /// `Done` events on both rounds, then reload/export assertions covering
    /// exact-once call persistence, call/result pairing, usage totals, and
    /// structural validity.
    #[tokio::test]
    async fn durable_child_persists_one_call_per_id_usage_and_valid_history() {
        use session::{ExportOptions, StoredContent, export_jsonl, snapshot_entries};

        let root = tempfile::tempdir().unwrap();
        let workspace = tempfile::tempdir().unwrap();
        let ws_root = std::fs::canonicalize(workspace.path()).unwrap();
        std::fs::write(ws_root.join("lib.rs"), "fn main() {}\n").unwrap();
        let store = session::SessionStore::new(root.path(), ws_root.clone()).unwrap();
        let parent = store
            .create(session::SessionCreateOptions::default())
            .unwrap();

        let provider = Arc::new(ScriptProvider::new(vec![
            vec![
                Ok(StreamEvent::ToolCallComplete(llm::ToolCall {
                    id: "c1".into(),
                    name: "read".into(),
                    arguments: json!({"path": "lib.rs"}),
                })),
                Ok(StreamEvent::Done {
                    stop_reason: Some("tool_calls".into()),
                    usage: Some(llm::Usage {
                        input_tokens: 10,
                        output_tokens: 5,
                        cached_tokens: None,
                        reasoning_tokens: None,
                        cost: Some(0.01),
                    }),
                }),
            ],
            vec![
                Ok(StreamEvent::TextDelta("final report".into())),
                Ok(StreamEvent::Done {
                    stop_reason: Some("stop".into()),
                    usage: Some(llm::Usage {
                        input_tokens: 20,
                        output_tokens: 8,
                        cached_tokens: None,
                        reasoning_tokens: None,
                        cost: Some(0.02),
                    }),
                }),
            ],
        ]));
        let runner = SubagentRunnerImpl::new(
            provider,
            "demo",
            ws_root,
            false,
            "",
            SubagentPolicy::default(),
            Some(store.clone()),
            Some(parent.id()),
        );
        let report = runner
            .run(
                SubagentRequest {
                    description: "durable task",
                    prompt: "read lib.rs and report",
                    mode: SubagentMode::ReadOnly,
                    model: None,
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(report, "final report");

        let sessions = store.list().unwrap();
        let child_entry = sessions
            .iter()
            .find(|entry| entry.title.as_deref() == Some("durable task"))
            .expect("child session listed");
        // Reload validates the stored history without warnings or errors.
        let child = store.open(&child_entry.id).unwrap();

        // Exactly one logical ToolCall exists for c1, retaining name/args.
        let calls: Vec<&session::StoredToolCall> = child
            .events
            .iter()
            .filter_map(|record| match &record.event {
                session::SessionEvent::ToolCall { call } => Some(call),
                _ => None,
            })
            .collect();
        assert_eq!(calls.len(), 1, "call must be persisted exactly once");
        assert_eq!(calls[0].id, "c1");
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments, json!({"path": "lib.rs"}));

        // No AssistantMessage carries embedded tool calls anymore.
        assert!(child.events.iter().all(|record| {
            match &record.event {
                session::SessionEvent::AssistantMessage { message } => message
                    .content
                    .iter()
                    .all(|content| !matches!(content, StoredContent::ToolCall { .. })),
                _ => true,
            }
        }));

        // Context reconstruction pairs one call with exactly one result.
        let messages = child.context_messages();
        let call_count = messages
            .iter()
            .flat_map(|message| &message.content)
            .filter(|content| matches!(content, Content::ToolCall(call) if call.id == "c1"))
            .count();
        let result_count = messages
            .iter()
            .flat_map(|message| &message.content)
            .filter(|content| {
                matches!(content, Content::ToolResult { tool_call_id, .. } if tool_call_id == "c1")
            })
            .count();
        assert_eq!(call_count, 1);
        assert_eq!(result_count, 1);

        // Snapshot pairs the same way and names the actual tool.
        let tools: Vec<String> = snapshot_entries(&child)
            .into_iter()
            .filter_map(|entry| match entry {
                session::SessionSnapshotEntry::Tool { name, .. } => Some(name),
                _ => None,
            })
            .collect::<Vec<String>>();
        assert_eq!(tools, vec!["read"]);

        // Usage from both rounds aggregates into the child metadata only.
        assert_eq!(child.metadata.usage.input_tokens, 30);
        assert_eq!(child.metadata.usage.output_tokens, 13);
        assert!((child.metadata.usage.cost - 0.03).abs() < 1e-9);

        // Export names the actual tool instead of an orphan generic `tool`.
        let destination = root.path().join("child-export.jsonl");
        let exported = export_jsonl(&child, Some(&destination), &ExportOptions::default()).unwrap();
        let text = std::fs::read_to_string(exported).unwrap();
        assert!(text.contains("\"read\""), "export lost the tool name");
        assert!(text.contains("\"c1\""));
    }
}
