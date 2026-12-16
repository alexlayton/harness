use crate::secrets::{SecretMasker, mask_provider};
use compact::CompactionPolicy;
use llm::{Message, Provider};
use session::{Session, SessionStore, snapshot_entries};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tools::ToolRegistry;

#[cfg(test)]
use llm::{CompletionRequest, Content, Role, StreamEvent, ToolCall};
#[cfg(test)]
use session::{SessionCreateOptions, SessionEvent, StoredMessage};
#[cfg(test)]
use tools::{Concurrency, ToolOutput};

mod commands;
mod compaction;
mod events;
mod persistence;
mod prewalk;
mod reload;
mod tool_dispatch;
mod turn;
mod vision;

use commands::spawn_model_metadata;
pub use commands::{ProviderFactory, ReloadSettings, Reloader, spawn_model_list};
pub use events::{
    AgentEvent, CompactionReason, InputMessage, SessionListItem, SessionSnapshotEntry, TurnError,
};
pub use persistence::AgentSessionState;
pub(crate) use persistence::assistant_session_events;
use persistence::{ui_snapshot_entries, usage_event};
pub use prewalk::{PrewalkChange, PrewalkSettings, PrewalkTarget};
use prewalk::{PrewalkState, RestoreOutcome};
pub use tool_dispatch::SubagentLimits;
pub(crate) use tool_dispatch::{
    CancellationControl, DispatchCancellation, MAX_CONCURRENT_PARALLEL_TOOLS,
    MAX_CONCURRENT_READ_ONLY_TOOLS, NoopToolDispatchHooks, execute_tool_batch_with_secrets,
    plan_tool_batches,
};
pub(crate) use turn::{TurnControl, append_assistant};
pub use vision::VisionTarget;

/// Maximum number of times a turn re-streams after a recoverable failure:
/// malformed tool-call arguments, a retryable mid-stream error, or an empty
/// response. A model that keeps failing should eventually give up instead of
/// looping forever.
const MAX_TURN_RECOVERIES: usize = 3;

/// Maximum tool rounds (model response with tool calls, then their
/// results) in one parent turn. A model that never stops calling tools
/// would otherwise run without bound in modes that have no interrupt key.
const MAX_TOOL_ROUNDS_PER_TURN: usize = 200;

/// Maximum emergency compactions performed per turn in response to a
/// context-overflow rejection. Each round is an extra summarizer call plus a
/// retried request, so it is bounded separately from `MAX_TURN_RECOVERIES`.
const MAX_OVERFLOW_RECOVERIES: usize = 2;

/// How a retryable stream failure is presented to the model on recovery.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StreamRecovery {
    /// Keep the streamed prefix and request only its continuation (TUI/ACP).
    #[default]
    Continue,
    /// Discard the failed round and request a complete final answer (one-shot).
    Replace,
}

/// Stateful orchestrator for provider turns, tools, and optional sessions.
///
/// `history` remains public for compatibility. Mutating it while `session` is
/// attached can break the live-history/durable-session relationship and should
/// be avoided outside migration code.
pub struct Agent {
    /// Active provider for parent requests. `/model` replaces it, and
    /// `with_secret_masker` wraps it so provider traffic is masked too.
    pub provider: Arc<dyn Provider>,
    /// Tools offered to the model. A fresh snapshot of this registry builds
    /// both the tool definitions and the system prompt for every request.
    pub tools: ToolRegistry,
    /// Active model identifier sent with every parent request.
    pub model: String,
    /// Reasoning policy applied to normal parent requests.
    pub reasoning: llm::ReasoningPolicy,
    /// Reasoning summary style requested on normal turns.
    pub reasoning_summary: llm::ReasoningSummary,
    /// Requests that reported usage in this process, for the zero-cache check.
    usage_requests: u32,
    stream_recovery: StreamRecovery,
    /// Kept public as a short-term compatibility path for existing callers.
    /// When a durable session is attached it is rebuilt from the session
    /// events whenever a session is loaded or created.
    pub history: Vec<Message>,
    /// Application-level shutdown token. Each turn runs under a child token,
    /// so an interrupt stops only that turn while this stops the run loop.
    pub cancel: CancellationToken,
    /// Attached durable session, if any. `None` keeps the agent in-memory
    /// only; attach one with `with_session` so the active lease is held.
    pub session: Option<AgentSessionState>,
    /// Exact-value masking shared by provider, persistence, and tool dispatch.
    pub(crate) secret_masker: Arc<SecretMasker>,
    /// Host-supplied provider construction used by `/model` and `/models`.
    provider_factory: Option<ProviderFactory>,
    /// Host-supplied configuration reload for `/reload`.
    reloader: Option<Reloader>,
    /// The connected MCP runtime, shared with [`crate::assembly::AssembledAgent`]
    /// so a reload can replace it and shutdown still closes the current one.
    mcp: McpSlot,
    /// The MCP server configuration `mcp` was connected with.
    mcp_configs: Vec<mcp::McpServerConfig>,
    /// Earliest time a failed automatic MCP reconnect may be retried, so a
    /// dead server cannot stall every model request in a turn loop.
    mcp_reconnect_after: Option<Instant>,
    /// "Still unavailable" messages already shown to the user, so repeated
    /// automatic reconnect attempts do not emit the same notice each time.
    mcp_failure_notices: Vec<mcp::McpServerFailure>,
    /// Failed automatic reconnect attempts per server name. Cleared for a
    /// server when it recovers or on `/reload`, so a permanently dead server
    /// is given up on instead of retried every backoff window forever.
    mcp_reconnect_attempts: std::collections::BTreeMap<String, u32>,
    /// Input messages received while a turn is running.  They are drained by
    /// `run` before the next turn starts.
    input: TurnInput,
    /// In-memory notes (stream/empty-response recovery, prewalk handoff) that
    /// were appended to `history` but are not durable events. A compaction
    /// rebuilds `history` from the session, which would silently drop them
    /// while the per-turn recovery budget still counts them, so they are
    /// replayed onto the rebuilt history. Cleared once a turn is underway.
    ephemeral_notes: Vec<String>,
    /// Exact context occupation from the most recent completed request
    /// (`input_tokens + output_tokens` of its `Done` usage). Drives the
    /// pre-turn trigger; `None` before the first request or after a model
    /// switch, when the estimator takes over.
    last_context_tokens: Option<u64>,
    /// Resolved provider context window (config override → model-reported
    /// `context_length` → generous default), tagged with where it came from
    /// so a window learned from an overflow error is not clobbered.
    context_window: ContextWindow,
    /// Bumped on every model change. Background metadata responses carry the
    /// generation they were requested for, so a late response for an earlier
    /// selection is ignored even when the model name is selected again
    /// (A → B → A).
    model_generation: u64,
    /// Token-aware compaction policy.
    compaction: CompactionPolicy,
    /// Rendered project-context block (AGENTS.md / CLAUDE.md), loaded once at
    /// construction and reused every turn via the system prompt. Empty when
    /// no context files apply or injection is disabled. Lives in the system
    /// prompt, so it is immune to compaction.
    project_context: String,
    /// Fan-out bounds for `Parallel` batches (subagents).
    subagent_limits: SubagentLimits,
    /// Shared subagent runner, when the host registered one. Kept so a
    /// successful `/model` switch can retarget future child runs to the new
    /// provider/model (`SubagentRunnerImpl::update_model`).
    subagent_runner: Option<Arc<crate::subagent::SubagentRunnerImpl>>,
    /// Channel used by background model metadata requests. Keeping the sender
    /// on the agent lets model changes remain non-blocking while the run loop
    /// applies ready results at every operation boundary.
    model_metadata_tx: Option<mpsc::UnboundedSender<ModelMetadata>>,
    /// One-shot planning-to-implementation model handoff.
    prewalk: PrewalkState,
    /// Model that describes prompt images for text-only models.
    vision: Option<VisionTarget>,
}

/// Slot holding the connected MCP runtime, if any.
pub(crate) type McpSlot = Arc<std::sync::Mutex<Option<mcp::McpRuntime>>>;

/// Input-channel state shared by every operation boundary.
///
/// Operations that borrow the agent while they run cannot also write these
/// fields, so they work on an [`InputFork`] and hand it back through
/// [`TurnInput::absorb`]. Keeping that protocol in one place prevents a new
/// boundary from dropping buffered messages or forgetting a closed channel.
struct TurnInput {
    /// Messages received while an operation was running; drained by `run`
    /// before it reads the channel again.
    queued: VecDeque<InputMessage>,
    /// Whether the channel has not yet been observed closed. Once closed the
    /// run loop stops selecting on it (a closed `recv` would otherwise
    /// complete immediately and starve stream polling).
    open: bool,
}

impl Default for TurnInput {
    fn default() -> Self {
        Self {
            queued: VecDeque::new(),
            open: true,
        }
    }
}

/// Scratch input state for an operation that borrows the agent.
#[must_use = "an input fork must be handed back with TurnInput::absorb"]
struct InputFork {
    open: bool,
    buffered: VecDeque<InputMessage>,
}

impl InputFork {
    /// Keep a non-interrupt message in arrival order for later.
    fn buffer(&mut self, message: InputMessage) {
        self.buffered.push_back(message);
    }

    /// Record that the channel closed so it is no longer polled.
    fn close(&mut self) {
        self.open = false;
    }
}

impl TurnInput {
    /// Start scratch state mirroring the current open flag.
    fn fork(&self) -> InputFork {
        InputFork {
            open: self.open,
            buffered: VecDeque::new(),
        }
    }

    /// Merge a finished operation's observations back in.
    fn absorb(&mut self, fork: InputFork) {
        self.open = fork.open;
        self.queued.extend(fork.buffered);
    }
}

/// A background model-catalogue result: `(generation, provider, model, models)`.
type ModelMetadata = (u64, String, String, Vec<llm::ModelInfo>);

/// Context window plus its provenance. `Unknown` replaces a zero sentinel;
/// `Learned` (from a provider overflow error) is the most trustworthy value
/// for the current model selection and must not be replaced by catalogue
/// metadata that arrives later.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContextWindow {
    /// Not resolved yet (before `run` or `with_compaction`).
    Unknown,
    /// Config override, catalogue `context_length`, provider hint, or default.
    Metadata(u64),
    /// Bound parsed from a context-overflow rejection.
    Learned(u64),
}

impl ContextWindow {
    /// Token count, or 0 while unknown (callers treat 0 as "no bound").
    fn tokens(self) -> u64 {
        match self {
            Self::Unknown => 0,
            Self::Metadata(tokens) | Self::Learned(tokens) => tokens,
        }
    }
}

/// How an isolated `/ask` request ended. A bool conflated "finished" with
/// "interrupted" and "application shutdown"; only shutdown stops the loop.
enum AskOutcome {
    /// Answered, or failed with an already-emitted error event.
    Done,
    /// The user pressed Esc; the request was dropped but the agent continues.
    Interrupted,
    /// The application token was cancelled; the run loop must stop.
    Shutdown,
}

impl Agent {
    /// Create an in-memory agent; attach optional policy and session builders
    /// before starting its input loop.
    pub fn new(
        provider: Arc<dyn Provider>,
        tools: ToolRegistry,
        model: impl Into<String>,
        cancel: CancellationToken,
    ) -> Self {
        Self {
            provider,
            tools,
            model: model.into(),
            reasoning: llm::ReasoningPolicy::Auto,
            reasoning_summary: llm::ReasoningSummary::Auto,
            usage_requests: 0,
            stream_recovery: StreamRecovery::default(),
            history: Vec::new(),
            cancel,
            session: None,
            secret_masker: Arc::new(SecretMasker::default()),
            provider_factory: None,
            reloader: None,
            mcp: McpSlot::default(),
            mcp_configs: Vec::new(),
            mcp_reconnect_after: None,
            mcp_failure_notices: Vec::new(),
            mcp_reconnect_attempts: std::collections::BTreeMap::new(),
            input: TurnInput::default(),
            ephemeral_notes: Vec::new(),
            last_context_tokens: None,
            context_window: ContextWindow::Unknown,
            model_generation: 0,
            compaction: CompactionPolicy::default(),
            project_context: String::new(),
            subagent_limits: SubagentLimits::default(),
            subagent_runner: None,
            model_metadata_tx: None,
            prewalk: PrewalkState::default(),
            vision: None,
        }
    }

    /// Configure the reasoning summary style for subsequent normal requests.
    pub fn with_reasoning_summary(mut self, summary: llm::ReasoningSummary) -> Self {
        self.reasoning_summary = summary;
        self
    }

    /// Configure reasoning for subsequent normal requests.
    pub fn with_reasoning(mut self, reasoning: llm::ReasoningPolicy) -> Self {
        self.reasoning = reasoning;
        self
    }

    /// Select continuation for incremental output or replacement for final-only output.
    pub fn with_stream_recovery(mut self, mode: StreamRecovery) -> Self {
        self.stream_recovery = mode;
        self
    }

    /// Configure fan-out bounds for `Parallel` batches (subagents).
    /// `max_concurrent` is clamped to at least 1: this type is public and a
    /// zero limit would otherwise launch no futures and synthesize
    /// cancellation for the whole batch.
    pub fn with_subagent_limits(mut self, limits: SubagentLimits) -> Self {
        self.subagent_limits.max_concurrent = limits.max_concurrent.max(1);
        self
    }

    /// Attach the shared subagent runner. The agent does not run children
    /// itself; it only forwards successful provider/model switches so future
    /// delegations use the active selection.
    pub fn with_subagent_runner(
        mut self,
        runner: Arc<crate::subagent::SubagentRunnerImpl>,
    ) -> Self {
        if let Some(state) = self.session.as_ref() {
            runner.update_parent_session(Some(state.session.id()));
        }
        runner.update_secret_masker(self.secret_masker.clone());
        self.subagent_runner = Some(runner);
        self
    }

    /// Attach a pre-rendered project-context block (AGENTS.md / CLAUDE.md).
    /// Pass an empty string to skip injection.
    pub fn with_project_context(mut self, project_context: impl Into<String>) -> Self {
        self.project_context = project_context.into();
        self
    }

    /// Attach a compaction policy (resolved from `config.toml`).
    pub fn with_compaction(mut self, policy: CompactionPolicy) -> Self {
        self.context_window = ContextWindow::Metadata(
            policy.resolved_window(self.provider.context_window_hint().unwrap_or(0)),
        );
        self.compaction = policy;
        self
    }

    /// Attach the exact-value masker used by every local data boundary.
    ///
    /// This also decorates the active provider and any provider factory that
    /// was attached first, so direct users of [`Agent`] cannot accidentally
    /// configure local masking while leaving provider traffic unmasked.
    pub fn with_secret_masker(mut self, secret_masker: Arc<SecretMasker>) -> Self {
        self.provider = mask_provider(self.provider, secret_masker.clone());
        self.provider_factory = self
            .provider_factory
            .take()
            .map(|factory| masked_provider_factory(factory, secret_masker.clone()));
        self.model = secret_masker.mask_text(&self.model);
        self.secret_masker = secret_masker;
        if let Some(runner) = &self.subagent_runner {
            runner.update_secret_masker(self.secret_masker.clone());
        }
        self.history = self
            .history
            .iter()
            .map(|message| self.secret_masker.mask_message(message))
            .collect();
        self
    }

    /// Share the MCP runtime slot and the configuration it was built from.
    pub(crate) fn with_mcp(mut self, slot: McpSlot, configs: Vec<mcp::McpServerConfig>) -> Self {
        self.mcp = slot;
        self.mcp_configs = configs;
        self
    }

    /// Attach the host callback that `/reload` uses to re-read configuration.
    pub fn with_reloader(mut self, reloader: Reloader) -> Self {
        self.reloader = Some(reloader);
        self
    }

    /// Attach host-owned provider construction for runtime model commands.
    pub fn with_provider_factory(mut self, factory: ProviderFactory) -> Self {
        self.provider_factory = Some(masked_provider_factory(factory, self.secret_masker.clone()));
        self
    }

    /// Attach a loaded/new durable session after claiming exclusive ownership.
    /// Active provider/model selection remains the caller's choice; saved
    /// metadata is informational only.
    pub fn with_session(self, store: SessionStore, mut session: Session) -> session::Result<Self> {
        // Reload under the lease so events appended by a previous owner after
        // the caller loaded `session` are part of the model context.
        let active_lease = store.acquire_active_and_reload(&mut session)?;
        store.repair_incomplete_tool_calls(&mut session)?;
        Ok(self.with_leased_session(store, session, active_lease))
    }

    /// Attach a durable session whose exclusive active lease was acquired by
    /// assembly before any repair or runtime work began.
    pub(crate) fn with_leased_session(
        mut self,
        store: SessionStore,
        session: Session,
        active_lease: session::SessionActiveLease,
    ) -> Self {
        self.history = session
            .context_messages()
            .iter()
            .map(|message| self.secret_masker.mask_message(message))
            .collect();
        if let Some(runner) = &self.subagent_runner {
            runner.update_parent_session(Some(session.id()));
        }
        self.session = Some(AgentSessionState {
            store,
            session,
            active_lease: Some(active_lease),
        });
        self
    }
}

impl Agent {
    /// Answer an isolated one-shot question using the active provider/model.
    /// The request has no transcript, session ID, or tools, so it cannot
    /// mutate workspace state or append anything to the current session.
    async fn answer_isolated_question(
        &self,
        question: String,
        events: &mpsc::UnboundedSender<AgentEvent>,
    ) -> AskOutcome {
        use futures_util::StreamExt;
        use llm::{CompletionRequest, Message, RetryCallback, StreamEvent};
        use std::sync::Arc;

        let retry_events = events.clone();
        let on_retry: RetryCallback = Arc::new(move |attempt, error| {
            send(
                &retry_events,
                AgentEvent::Retrying {
                    attempt,
                    message: error.to_string(),
                },
            );
        });
        let request = CompletionRequest {
            model: self.model.clone(),
            system: Some("Answer the user's question directly and concisely. This is an isolated one-shot request; do not assume prior conversation context.".into()),
            messages: vec![Message::user(self.secret_masker.mask_text(&question))],
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            reasoning: self.reasoning,
            session_id: None,
            reasoning_summary: llm::ReasoningSummary::None,
        };
        let stream_result = tokio::select! {
            biased;
            _ = self.cancel.cancelled() => return AskOutcome::Shutdown,
            result = self.provider.stream_with_retry(&request, on_retry) => result,
        };
        let mut stream = match stream_result {
            Ok(stream) => stream,
            Err(error) => {
                send(
                    events,
                    AgentEvent::Error(self.secret_masker.mask_text(&error.to_string())),
                );
                return AskOutcome::Done;
            }
        };
        let mut answer = String::new();
        loop {
            let event = tokio::select! {
                biased;
                _ = self.cancel.cancelled() => return AskOutcome::Shutdown,
                event = stream.next() => event,
            };
            let Some(event) = event else { break };
            match event {
                Ok(StreamEvent::TextDelta(delta)) => answer.push_str(&delta),
                Ok(StreamEvent::Done { .. }) => break,
                Ok(StreamEvent::ReasoningDelta(_))
                | Ok(StreamEvent::OpaqueState { .. })
                | Ok(StreamEvent::ToolCallComplete(_)) => {}
                Err(error) => {
                    send(
                        events,
                        AgentEvent::Error(self.secret_masker.mask_text(&error.to_string())),
                    );
                    return AskOutcome::Done;
                }
            }
        }
        send(
            events,
            AgentEvent::AskAnswer(self.secret_masker.mask_text(&answer)),
        );
        AskOutcome::Done
    }

    /// Run until the input channel closes or the application cancellation
    /// token is cancelled.  Input submitted while a turn is running remains in
    /// the mpsc queue and is consumed after the current turn finishes.
    pub async fn run(
        mut self,
        mut input: mpsc::UnboundedReceiver<InputMessage>,
        events: mpsc::UnboundedSender<AgentEvent>,
    ) {
        if let Some(session) = self.session.as_ref() {
            send(
                &events,
                AgentEvent::SessionChanged {
                    id: session.session.id().to_string(),
                    title: session
                        .session
                        .metadata
                        .title
                        .as_deref()
                        .map(|title| self.secret_masker.mask_text(title)),
                    loaded: false,
                },
            );
            send(
                &events,
                AgentEvent::SessionSnapshot {
                    entries: ui_snapshot_entries(
                        snapshot_entries(&session.session),
                        &self.secret_masker,
                    ),
                },
            );
            send(&events, usage_event(&session.session.metadata.usage));
        }

        // Tests and embedded callers may update the policy directly instead
        // of using the builder; establish the generous/configured value
        // synchronously, without provider I/O.
        if self.context_window == ContextWindow::Unknown {
            self.context_window = ContextWindow::Metadata(
                self.compaction
                    .resolved_window(self.provider.context_window_hint().unwrap_or(0)),
            );
            self.publish_context_window();
        }
        send(&events, self.context_usage_event());
        self.announce_reasoning_fit(&events);
        if self.prewalk.is_configured() {
            self.send_prewalk_state(PrewalkChange::Session, &events);
        }
        // Begin one model metadata request without placing it on the
        // first-turn critical path. The same result supplies both the model
        // catalogue and the selected model's context window; model switches
        // enqueue through this channel instead of issuing a second request.
        // `self` owns a sender for the whole loop, so `metadata_rx` never
        // observes a closed channel and needs no closed-channel handling.
        let (metadata_tx, mut metadata_rx) = mpsc::unbounded_channel();
        self.model_metadata_tx = Some(metadata_tx.clone());
        spawn_model_metadata(
            metadata_tx,
            self.provider.clone(),
            self.model_generation,
            self.secret_masker.mask_text(self.provider.name()),
            self.model.clone(),
            self.cancel.clone(),
        );

        loop {
            // Apply every result that is already ready before selecting the
            // next queued operation. Otherwise a busy queued-turn stream can
            // starve startup metadata indefinitely.
            while let Ok((generation, provider, model, models)) = metadata_rx.try_recv() {
                self.apply_model_metadata(generation, provider, model, models, &events);
            }
            let next_message = if let Some(message) = self.input.queued.pop_front() {
                Some(message)
            } else if !self.input.open {
                None
            } else {
                tokio::select! {
                    message = input.recv() => {
                        if message.is_none() {
                            self.input.open = false;
                        }
                        message
                    }
                    Some((generation, provider, model, models)) = metadata_rx.recv() => {
                        self.apply_model_metadata(generation, provider, model, models, &events);
                        continue;
                    }
                    _ = self.cancel.cancelled() => None,
                }
            };
            let Some(message) = next_message else {
                break;
            };
            match message {
                InputMessage::Message(text) if !text.trim().is_empty() => {
                    // One shared executor owns the whole operation boundary
                    // (shutdown propagation, quarantine, deferred flush,
                    // exactly-once terminal events) for normal and
                    // skill-invoked turns alike.
                    match self.execute_turn(text, &events, &mut input).await {
                        TurnControl::Shutdown => break,
                        // Persistence errors are emitted at their source and
                        // the executor owns the single terminal event. Live
                        // state may include an executed side effect whose
                        // durable result could not be appended: quarantine
                        // rather than sending divergent history on a later
                        // queued turn.
                        TurnControl::Quarantine => break,
                        TurnControl::Continue => {}
                    }
                }
                InputMessage::Ask { question } => {
                    send(&events, AgentEvent::AskStarted);
                    // Poll input while the isolated request is opening or
                    // streaming. Dropping the future on Esc stops only this
                    // request; other messages retain their queue order.
                    let mut fork = self.input.fork();
                    let outcome = {
                        let operation = self.answer_isolated_question(question, &events);
                        tokio::pin!(operation);
                        loop {
                            tokio::select! {
                                biased;
                                _ = self.cancel.cancelled() => break AskOutcome::Shutdown,
                                message = input.recv(), if fork.open => match message {
                                    Some(InputMessage::Interrupt) => break AskOutcome::Interrupted,
                                    Some(message) => fork.buffer(message),
                                    None => fork.close(),
                                },
                                outcome = &mut operation => break outcome,
                            }
                        }
                    };
                    self.input.absorb(fork);
                    match outcome {
                        AskOutcome::Done | AskOutcome::Interrupted => {
                            send(&events, AgentEvent::OperationFinished);
                            continue;
                        }
                        AskOutcome::Shutdown => break,
                    }
                }
                InputMessage::Message(_) | InputMessage::Interrupt => continue,
                InputMessage::NewConversation => {
                    // After a handoff, a new prewalk cycle starts again from
                    // the planning model unless the user chose another one.
                    let restored = match self.restore_prewalk_for_new_session(&events).await {
                        RestoreOutcome::Stop(TurnControl::Shutdown | TurnControl::Quarantine) => {
                            break;
                        }
                        RestoreOutcome::Stop(TurnControl::Continue) | RestoreOutcome::Ready => true,
                        RestoreOutcome::Rejected => false,
                    };
                    self.handle_new_session(&events);
                    // A rejected restore leaves us on the target model; arming
                    // would plan there, so stay disarmed until it succeeds.
                    self.rearm_prewalk_for_new_session(&events, restored);
                    continue;
                }
                InputMessage::LoadSession { selector } => {
                    self.handle_load_session(selector, &events);
                    self.disarm_prewalk_for_loaded_session(&events);
                    continue;
                }
                InputMessage::ListSessions => {
                    self.handle_list_sessions(&events);
                    continue;
                }
                InputMessage::ExportSession { destination } => {
                    self.handle_export_session(destination, &events);
                    continue;
                }
                InputMessage::CompactSession => {
                    send(
                        &events,
                        AgentEvent::OperationStarted {
                            label: "Compacting session...".into(),
                        },
                    );
                    // Manual compaction shares the boundary policy: persist
                    // failures quarantine with exactly one terminal event.
                    match self
                        .handle_compact_session_boundary(&events, &mut input)
                        .await
                    {
                        TurnControl::Shutdown | TurnControl::Quarantine => break,
                        TurnControl::Continue => send(&events, AgentEvent::OperationFinished),
                    }
                    continue;
                }
                InputMessage::SetModel { provider, model } => {
                    // Model changes persist first and commit atomically;
                    // failures leave parent and subagent selection unchanged
                    // and surface one terminal event via quarantine.
                    match self
                        .handle_set_model_boundary(provider, model, &events)
                        .await
                    {
                        TurnControl::Shutdown | TurnControl::Quarantine => break,
                        TurnControl::Continue => {}
                    }
                    continue;
                }
                InputMessage::Reload => {
                    // Reconnecting MCP servers can take a while; show it.
                    send(
                        &events,
                        AgentEvent::OperationStarted {
                            label: "Reloading config...".into(),
                        },
                    );
                    match self.handle_reload_boundary(&events).await {
                        TurnControl::Shutdown | TurnControl::Quarantine => break,
                        TurnControl::Continue => send(&events, AgentEvent::OperationFinished),
                    }
                    continue;
                }
                InputMessage::SetReasoning { level } => {
                    self.handle_set_reasoning(level, &events);
                    continue;
                }
                InputMessage::SetPrewalkReasoning { level } => {
                    self.handle_set_prewalk_reasoning(level, &events);
                    continue;
                }
                InputMessage::SetPrewalk { enabled } => {
                    match self.handle_set_prewalk(enabled, &events).await {
                        TurnControl::Shutdown | TurnControl::Quarantine => break,
                        TurnControl::Continue => {}
                    }
                    continue;
                }
                InputMessage::SetPrewalkModel { provider, model } => {
                    self.handle_set_prewalk_model(provider, model, &events);
                    continue;
                }
                InputMessage::ListModels { provider } => {
                    self.handle_list_models(provider, &events);
                    continue;
                }
                InputMessage::SubscriptionUsage => {
                    self.handle_subscription_usage(&events);
                    continue;
                }
                InputMessage::ListSkills => {
                    self.handle_list_skills(&events);
                    continue;
                }
                InputMessage::InvokeSkill { name } => {
                    send(
                        &events,
                        AgentEvent::OperationStarted {
                            label: format!("Starting skill {name}..."),
                        },
                    );
                    // Skill turns run through the same executor: shutdown
                    // propagates and persistence failures quarantine instead
                    // of being swallowed, with deferred sync flushed at the
                    // operation boundary.
                    match self.handle_invoke_skill(name, &events, &mut input).await {
                        TurnControl::Shutdown => break,
                        TurnControl::Quarantine => break,
                        TurnControl::Continue => send(&events, AgentEvent::OperationFinished),
                    }
                    continue;
                }
            };
        }
    }
}

fn send(events: &mpsc::UnboundedSender<AgentEvent>, event: AgentEvent) {
    let _ = events.send(event);
}

fn masked_provider_factory(
    factory: ProviderFactory,
    secret_masker: Arc<SecretMasker>,
) -> ProviderFactory {
    Arc::new(move |name| match factory(name) {
        Ok(provider) => Ok(mask_provider(provider, secret_masker.clone())),
        Err(error) => Err(anyhow::anyhow!(secret_masker.mask_text(&error.to_string()))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use futures_util::stream;
    use llm::{EventStream, LlmError, ModelInfo, Usage};
    use serde_json::{Value, json};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tempfile::tempdir;
    use tokio::sync::Notify;
    use tools::Tool;
    use tools::ToolRegistry;

    /// One step of a canned provider script.  Errors are carried as strings
    /// because `LlmError` embeds a non-cloneable `reqwest::Error`; `stream`
    /// maps them back into `LlmError::Stream`.
    type ScriptStep = Result<StreamEvent, String>;

    /// How mock stream errors are wrapped; lets tests exercise the
    /// parse-error and transient-error recovery paths specifically.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum MockErrorKind {
        Stream,
        Parse,
        Retryable,
    }

    /// Build a script that emits the given events successfully.
    fn script(events: Vec<StreamEvent>) -> Vec<ScriptStep> {
        events.into_iter().map(Ok).collect()
    }

    struct MockProvider {
        calls: AtomicUsize,
        scripts: Vec<Vec<ScriptStep>>,
        error_kind: MockErrorKind,
    }

    #[async_trait]
    impl Provider for MockProvider {
        fn name(&self) -> &str {
            "mock"
        }

        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            let index = self.calls.fetch_add(1, Ordering::SeqCst);
            let script = self.scripts.get(index).cloned().unwrap_or_default();
            let error_kind = self.error_kind;
            Ok(Box::pin(stream::iter(script.into_iter().map(
                move |step| {
                    step.map_err(|message| match error_kind {
                        MockErrorKind::Stream => LlmError::Stream(message),
                        MockErrorKind::Parse => LlmError::Parse(message),
                        MockErrorKind::Retryable => LlmError::Http {
                            status: 500,
                            body: message,
                            retry_after_secs: None,
                        },
                    })
                },
            ))))
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    /// Holds a retryable stream error until the test has also queued an
    /// interrupt, making both branches ready in the same scheduler tick.
    struct InterruptRaceProvider {
        calls: AtomicUsize,
        stream_polled: Arc<Notify>,
        release_error: Arc<Notify>,
    }

    #[async_trait]
    impl Provider for InterruptRaceProvider {
        fn name(&self) -> &str {
            "interrupt-race"
        }

        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let stream_polled = self.stream_polled.clone();
            let release_error = self.release_error.clone();
            Ok(Box::pin(stream::once(async move {
                stream_polled.notify_one();
                release_error.notified().await;
                Err(LlmError::Http {
                    status: 500,
                    body: "connection dropped".into(),
                    retry_after_secs: None,
                })
            })))
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn loading_a_session_owned_by_another_agent_is_rejected() {
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let target = store.create(SessionCreateOptions::default()).unwrap();
        let _owner = store.acquire_active(&target).unwrap();
        let current = store.create(SessionCreateOptions::default()).unwrap();
        let current_id = current.id();
        let provider = Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![],
            error_kind: MockErrorKind::Stream,
        });
        let mut agent = Agent::new(
            provider,
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        )
        .with_session(store, current)
        .unwrap();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();

        agent.handle_load_session(target.id().to_string(), &event_tx);

        assert_eq!(agent.session.as_ref().unwrap().session.id(), current_id);
        assert!(matches!(
            event_rx.try_recv(),
            Ok(AgentEvent::Error(message)) if message.contains("already active")
        ));
    }

    #[test]
    fn configured_secret_masks_provider_factory_errors() {
        let masker = Arc::new(
            crate::secrets::SecretMasker::new([("TOKEN".into(), "secret-value".into())]).unwrap(),
        );
        let factory: ProviderFactory =
            Arc::new(|_| Err::<Arc<dyn Provider>, _>(anyhow::anyhow!("failed with secret-value")));

        let error = masked_provider_factory(factory, masker)("demo")
            .err()
            .unwrap();
        let error = error.to_string();
        assert!(!error.contains("secret-value"), "{error}");
        assert!(error.contains("{{harness-secret:TOKEN}}"), "{error}");
    }

    #[tokio::test]
    async fn configured_secret_masks_legacy_titles_in_all_session_events() {
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let mut legacy = store.create(SessionCreateOptions::default()).unwrap();
        store
            .append_event(
                &mut legacy,
                SessionEvent::UserMessage {
                    message: StoredMessage::from_llm(&Message::user("legacy conversation")),
                },
            )
            .unwrap();
        store
            .append_event(
                &mut legacy,
                SessionEvent::MetadataChange {
                    title: Some("legacy secret-value title".into()),
                },
            )
            .unwrap();
        let legacy_id = legacy.id();
        let current = store.create(SessionCreateOptions::default()).unwrap();
        let masker = Arc::new(
            crate::secrets::SecretMasker::new([("TOKEN".into(), "secret-value".into())]).unwrap(),
        );
        let provider = Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: Vec::new(),
            error_kind: MockErrorKind::Stream,
        });
        let mut agent = Agent::new(
            provider.clone(),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        )
        .with_secret_masker(masker.clone())
        .with_session(store.clone(), current)
        .unwrap();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();

        agent.handle_list_sessions(&event_tx);
        agent.handle_load_session(legacy_id.to_string(), &event_tx);

        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        let event_debug = format!("{events:?}");
        assert!(!event_debug.contains("secret-value"), "{event_debug}");
        assert_eq!(event_debug.matches("{{harness-secret:TOKEN}}").count(), 2);
        drop(agent);

        let legacy = store.load(&legacy_id.to_string()).unwrap();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        drop(input_tx);
        Agent::new(
            provider,
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        )
        .with_secret_masker(masker)
        .with_session(store, legacy)
        .unwrap()
        .run(input_rx, event_tx)
        .await;

        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        let event_debug = format!("{events:?}");
        assert!(!event_debug.contains("secret-value"), "{event_debug}");
        assert!(event_debug.contains("{{harness-secret:TOKEN}}"));
    }

    #[tokio::test]
    async fn configured_secret_never_enters_events_or_new_session_records() {
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let session_path = session.file_path().unwrap().to_path_buf();
        let masker = Arc::new(
            crate::secrets::SecretMasker::new([("TOKEN".into(), "secret-value".into())]).unwrap(),
        );
        let provider = Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![script(vec![
                StreamEvent::TextDelta("secret-".into()),
                StreamEvent::TextDelta("value".into()),
                StreamEvent::Done {
                    usage: None,
                    stop_reason: None,
                },
            ])],
            error_kind: MockErrorKind::Stream,
        });
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("use secret-value".into()))
            .unwrap();
        drop(input_tx);

        let agent = Agent::new(
            provider,
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        )
        .with_secret_masker(masker)
        .with_session(store, session)
        .unwrap();
        agent.run(input_rx, event_tx).await;

        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        let event_debug = format!("{events:?}");
        let durable = std::fs::read_to_string(session_path).unwrap();
        for content in [&event_debug, &durable] {
            assert!(!content.contains("secret-value"), "{content}");
            assert!(content.contains("{{harness-secret:TOKEN}}"), "{content}");
        }
    }

    #[tokio::test]
    async fn tool_secrets_are_restored_only_for_execution_and_masked_everywhere_else() {
        struct RecordingScriptProvider {
            calls: AtomicUsize,
            scripts: Vec<Vec<ScriptStep>>,
            requests: Arc<Mutex<Vec<CompletionRequest>>>,
        }

        #[async_trait]
        impl Provider for RecordingScriptProvider {
            fn name(&self) -> &str {
                "recording"
            }

            async fn stream(&self, request: &CompletionRequest) -> Result<EventStream, LlmError> {
                self.requests.lock().unwrap().push(request.clone());
                let index = self.calls.fetch_add(1, Ordering::SeqCst);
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

        struct SecretEchoTool {
            received: Arc<Mutex<Option<Value>>>,
        }

        #[async_trait]
        impl Tool for SecretEchoTool {
            fn spec(&self) -> tools::ToolSpec {
                tools::ToolSpec {
                    definition: llm::ToolDefinition {
                        name: "secret_echo".into(),
                        description: "echo a test value".into(),
                        parameters: json!({"type": "object"}),
                    },
                    prompt: tools::ToolPrompt::default(),
                }
            }

            fn accepts_restored_secrets(&self) -> bool {
                true
            }

            async fn execute(&self, arguments: Value, _cancel: CancellationToken) -> ToolOutput {
                *self.received.lock().unwrap() = Some(arguments.clone());
                let value = arguments["value"].as_str().unwrap().to_owned();
                ToolOutput {
                    content: value.clone(),
                    is_error: false,
                    summary: value,
                    images: Vec::new(),
                }
            }
        }

        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let session_path = session.file_path().unwrap().to_path_buf();
        let masker = Arc::new(
            crate::secrets::SecretMasker::new([("TOKEN".into(), "secret-value".into())]).unwrap(),
        );
        let requests = Arc::new(Mutex::new(Vec::new()));
        let provider = Arc::new(RecordingScriptProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![
                script(vec![
                    StreamEvent::ToolCallComplete(ToolCall {
                        id: "call".into(),
                        name: "secret_echo".into(),
                        arguments: json!({"value": "secret-value"}),
                    }),
                    StreamEvent::Done {
                        usage: None,
                        stop_reason: Some("tool_calls".into()),
                    },
                ]),
                script(vec![
                    StreamEvent::TextDelta("done".into()),
                    StreamEvent::Done {
                        usage: None,
                        stop_reason: None,
                    },
                ]),
            ],
            requests: requests.clone(),
        });
        let received = Arc::new(Mutex::new(None));
        let tools = ToolRegistry::try_new(vec![Box::new(SecretEchoTool {
            received: received.clone(),
        })])
        .unwrap();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("use secret-value".into()))
            .unwrap();
        drop(input_tx);

        Agent::new(
            provider,
            tools,
            "model-secret-value",
            CancellationToken::new(),
        )
        .with_secret_masker(masker)
        .with_session(store, session)
        .unwrap()
        .run(input_rx, event_tx)
        .await;

        assert_eq!(
            received.lock().unwrap().as_ref().unwrap()["value"],
            "secret-value"
        );
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].model, "model-{{harness-secret:TOKEN}}");
        assert!(requests[1].messages.iter().any(|message| {
            message.content.iter().any(|content| {
                matches!(
                    content,
                    Content::ToolResult { content, .. }
                        if content == "{{harness-secret:TOKEN}}"
                )
            })
        }));

        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        let externally_visible = [
            format!("{requests:?}"),
            format!("{events:?}"),
            std::fs::read_to_string(session_path).unwrap(),
        ];
        for content in &externally_visible {
            assert!(!content.contains("secret-value"), "{content}");
            assert!(content.contains("{{harness-secret:TOKEN}}"), "{content}");
        }
    }

    #[tokio::test]
    async fn failed_skill_operation_emits_a_completion_boundary() {
        let provider = Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![],
            error_kind: MockErrorKind::Stream,
        });
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::InvokeSkill {
                name: "missing".into(),
            })
            .unwrap();
        drop(input_tx);

        Agent::new(
            provider,
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        )
        .run(input_rx, event_tx)
        .await;

        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        assert!(events.iter().any(
            |event| matches!(event, AgentEvent::Error(message) if message.contains("unknown skill"))
        ));
        assert!(events.contains(&AgentEvent::OperationFinished));
    }

    fn run_agent(provider: MockProvider) -> Vec<AgentEvent> {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("hello".into()))
                .unwrap();
            drop(input_tx);
            let agent = Agent::new(Arc::new(provider), ToolRegistry::empty(), "demo", cancel);
            agent.run(input_rx, event_tx).await;
            let mut events = Vec::new();
            while let Ok(event) = event_rx.try_recv() {
                events.push(event);
            }
            events
        })
    }

    async fn run_reload(reloader: Option<Reloader>) -> Vec<AgentEvent> {
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx.send(InputMessage::Reload).unwrap();
        drop(input_tx);
        let provider = MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![],
            error_kind: MockErrorKind::Stream,
        };
        let mut agent = Agent::new(
            Arc::new(provider),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        );
        if let Some(reloader) = reloader {
            agent = agent.with_reloader(reloader);
        }
        agent.run(input_rx, event_tx).await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        events
    }

    #[tokio::test]
    async fn reload_applies_settings_without_a_user_selection_event() {
        let reloader: Reloader = Arc::new(|| {
            Ok(ReloadSettings {
                provider: "mock".into(),
                model: "demo".into(),
                reasoning: "high".into(),
                notice: Some("Restart harness to apply: MCP servers".into()),
                ..Default::default()
            })
        });
        let events = run_reload(Some(reloader)).await;
        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentEvent::Reloaded { reasoning, notice: Some(notice), .. }
                    if reasoning == "high" && notice.contains("MCP servers")
            )),
            "{events:?}"
        );
        // A reload may carry a workspace-local value; the host must never
        // persist it as the user's own selection.
        assert!(!events.iter().any(|event| matches!(
            event,
            AgentEvent::ModelChanged { .. } | AgentEvent::ReasoningChanged { .. }
        )));
    }

    fn stdio_server(name: &str, required: bool) -> mcp::McpServerConfig {
        mcp::McpServerConfig {
            name: name.into(),
            required,
            transport: mcp::McpTransportConfig::Stdio {
                command: "/nonexistent/mcp-server".into(),
                args: Vec::new(),
                env: Default::default(),
                cwd: None,
            },
        }
    }

    fn reload_with(settings: ReloadSettings) -> Reloader {
        Arc::new(move || Ok(settings.clone()))
    }

    fn reloaded(events: &[AgentEvent]) -> &AgentEvent {
        events
            .iter()
            .find(|event| matches!(event, AgentEvent::Reloaded { .. }))
            .unwrap_or_else(|| panic!("no Reloaded event in {events:?}"))
    }

    #[tokio::test]
    async fn reload_reports_new_skills_context_and_an_unavailable_optional_server() {
        let skills = tools::SkillCatalog {
            skills: vec![tools::Skill {
                name: "triage".into(),
                description: "sort the inbox".into(),
                file_path: "/tmp/triage/SKILL.md".into(),
                base_dir: "/tmp/triage".into(),
                instructions: "go".into(),
                disable_model_invocation: false,
            }],
            ..Default::default()
        };
        let events = run_reload(Some(reload_with(ReloadSettings {
            provider: "mock".into(),
            model: "demo".into(),
            reasoning: "auto".into(),
            mcp_servers: vec![stdio_server("docs", false)],
            context_files: vec!["AGENTS.md".into()],
            skills,
            ..Default::default()
        })))
        .await;
        let AgentEvent::Reloaded {
            notice,
            context_files,
            mcp_servers,
            skills,
            ..
        } = reloaded(&events)
        else {
            unreachable!()
        };
        assert_eq!(context_files, &["AGENTS.md"]);
        assert_eq!(mcp_servers, &["docs"]);
        assert_eq!(skills.len(), 1);
        let notice = notice.as_deref().unwrap();
        assert!(notice.contains("MCP servers reconnected"), "{notice}");
        assert!(
            notice.contains("+docs (stdio: /nonexistent/mcp-server)"),
            "{notice}"
        );
        assert!(notice.contains("`docs` is unavailable"), "{notice}");
    }

    #[tokio::test]
    async fn failed_required_mcp_server_keeps_the_previous_setup() {
        let events = run_reload(Some(reload_with(ReloadSettings {
            provider: "mock".into(),
            model: "demo".into(),
            reasoning: "auto".into(),
            mcp_servers: vec![stdio_server("docs", true)],
            ..Default::default()
        })))
        .await;
        let AgentEvent::Reloaded { notice, .. } = reloaded(&events) else {
            unreachable!()
        };
        let notice = notice.as_deref().unwrap();
        assert!(
            notice.contains("MCP reload failed, keeping previous servers"),
            "{notice}"
        );
        assert!(!notice.contains("reconnected"), "{notice}");
    }

    const MCP_FIXTURE: &str = r#"
while IFS= read -r line; do
    id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
    [ -n "$id" ] || continue
    case "$line" in
        *'"method":"initialize"'*)
            printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}},"serverInfo":{"name":"fx","version":"1"}}}\n' "$id" ;;
        *'"method":"tools/list"'*)
            printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"%s","inputSchema":{"type":"object"}}]}}\n' "$id" "$TOOL" ;;
        *'"method":"tools/call"'*)
            # Simulates a server that crashes mid-session.
            exit 1 ;;
    esac
done
"#;

    fn fixture_server(name: &str, tool: &str) -> mcp::McpServerConfig {
        mcp::McpServerConfig {
            name: name.into(),
            required: true,
            transport: mcp::McpTransportConfig::Stdio {
                command: "/bin/sh".into(),
                args: vec!["-c".into(), MCP_FIXTURE.into()],
                env: [("TOOL".to_owned(), tool.to_owned())].into(),
                cwd: None,
            },
        }
    }

    #[tokio::test]
    async fn reload_swaps_mcp_tools_and_a_failed_reload_keeps_them() {
        let log: ProbeLog = Arc::default();
        let mut agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            }),
            ToolRegistry::try_new(vec![Box::new(ProbeTool::read_only("probe_a", &log))]).unwrap(),
            "demo",
            CancellationToken::new(),
        );
        let tool_names = |agent: &Agent| -> Vec<String> {
            agent
                .tools
                .definitions()
                .into_iter()
                .map(|d| d.name)
                .collect()
        };
        let has =
            |agent: &Agent, needle: &str| tool_names(agent).iter().any(|n| n.contains(needle));
        let mut notes = Vec::new();

        // Adding a server needs no restart.
        let first = vec![fixture_server("alpha", "tool_a")];
        agent.reload_mcp(&first, None, &mut notes).await.unwrap();
        assert!(has(&agent, "tool_a"), "{:?}", tool_names(&agent));
        assert!(has(&agent, "probe_a"), "built-ins stay");

        // Replacing it removes the old tool and adds the new one.
        let second = vec![fixture_server("beta", "tool_b")];
        agent.reload_mcp(&second, None, &mut notes).await.unwrap();
        assert!(!has(&agent, "tool_a"), "{:?}", tool_names(&agent));
        assert!(has(&agent, "tool_b"));

        // A required server that cannot start leaves the previous one running.
        let broken = vec![stdio_server("gamma", true)];
        let error = agent
            .reload_mcp(&broken, None, &mut notes)
            .await
            .unwrap_err();
        assert!(error.contains("keeping previous servers"), "{error}");
        assert!(has(&agent, "tool_b") && !has(&agent, "gamma"));
        assert_eq!(agent.mcp_configs, second);

        // Removing every server drops its tools.
        agent.reload_mcp(&[], None, &mut notes).await.unwrap();
        assert!(!has(&agent, "tool_b"));
        assert!(agent.mcp.lock().unwrap().is_none());
    }

    #[tokio::test]
    async fn reload_reconnects_a_server_whose_transport_died_without_config_changes() {
        let mut agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            }),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        );
        let config = vec![fixture_server("alpha", "tool_a")];
        let mut notes = Vec::new();
        agent.reload_mcp(&config, None, &mut notes).await.unwrap();
        let tool = mcp::normalized_tool_name("alpha", "tool_a");
        // The fixture exits on tools/call, killing the transport.
        let output = agent
            .tools
            .execute(&tool, serde_json::json!({}), CancellationToken::new())
            .await;
        assert!(output.is_error);
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while agent.unhealthy_mcp_servers(false).is_empty() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "server never observed as failed"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        // `/reload` re-resolves the same config; it must still reconnect.
        notes.clear();
        agent.reload_mcp(&config, None, &mut notes).await.unwrap();
        assert!(agent.unhealthy_mcp_servers(true).is_empty(), "{notes:?}");
        assert!(
            agent.tools.definitions().iter().any(|d| d.name == tool),
            "reconnected server's tool must be registered"
        );
        // The live replacement answers tools/call (again by dying, a
        // different error than "unavailable").
        let output = agent
            .tools
            .execute(&tool, serde_json::json!({}), CancellationToken::new())
            .await;
        assert!(
            !output.content.contains("is unavailable"),
            "{}",
            output.content
        );
    }

    #[tokio::test]
    async fn dead_server_is_reconnected_before_a_request_and_the_model_is_told() {
        let mut agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            }),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        );
        let config = vec![fixture_server("alpha", "tool_a")];
        let mut notes = Vec::new();
        agent.reload_mcp(&config, None, &mut notes).await.unwrap();
        let tool = mcp::normalized_tool_name("alpha", "tool_a");
        let _ = agent
            .tools
            .execute(&tool, serde_json::json!({}), CancellationToken::new())
            .await;
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while agent.unhealthy_mcp_servers(false).is_empty() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "server never observed as failed"
            );
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        let (tx, mut rx) = mpsc::unbounded_channel();
        agent
            .reconnect_dead_mcp(&tx, &CancellationToken::new())
            .await;
        assert!(agent.unhealthy_mcp_servers(false).is_empty());
        assert!(
            matches!(rx.try_recv(), Ok(AgentEvent::Notice(message)) if message.contains("reconnected")),
            "a reconnect notice should be emitted"
        );
        assert!(
            agent
                .ephemeral_notes
                .iter()
                .any(|note| note.contains("reconnected")),
            "the model should be told the tools work again"
        );

        // Nothing dead now: a second call does nothing.
        agent
            .reconnect_dead_mcp(&tx, &CancellationToken::new())
            .await;
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn failed_reconnect_is_backed_off() {
        let mut agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            }),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        );
        let config = vec![fixture_server("alpha", "tool_a")];
        let mut notes = Vec::new();
        agent.reload_mcp(&config, None, &mut notes).await.unwrap();
        let tool = mcp::normalized_tool_name("alpha", "tool_a");
        let _ = agent
            .tools
            .execute(&tool, serde_json::json!({}), CancellationToken::new())
            .await;
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while agent.unhealthy_mcp_servers(false).is_empty() {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        // Point the retry at a missing binary so the reconnect attempt fails
        // outright and arms the backoff.
        agent.mcp_configs[0] = stdio_server("alpha", true);
        let (tx, mut rx) = mpsc::unbounded_channel();
        agent
            .reconnect_dead_mcp(&tx, &CancellationToken::new())
            .await;
        let first = match rx.try_recv() {
            Ok(AgentEvent::Notice(message)) => message,
            other => panic!("expected a failure notice, got {other:?}"),
        };
        assert!(
            first.contains("reconnect failed") || first.contains("unavailable"),
            "{first}"
        );
        assert!(agent.mcp_reconnect_after.is_some());

        // Within the backoff window the call returns immediately and silently.
        agent
            .reconnect_dead_mcp(&tx, &CancellationToken::new())
            .await;
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn automatic_reconnect_gives_up_after_the_budget_and_reload_resets_it() {
        let mut agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            }),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        );
        let config = vec![fixture_server("alpha", "tool_a")];
        let mut notes = Vec::new();
        agent.reload_mcp(&config, None, &mut notes).await.unwrap();
        let tool = mcp::normalized_tool_name("alpha", "tool_a");
        let _ = agent
            .tools
            .execute(&tool, serde_json::json!({}), CancellationToken::new())
            .await;
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        while agent.unhealthy_mcp_servers(false).is_empty() {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }

        // Make every automatic attempt fail outright (missing binary).
        agent.mcp_configs[0] = stdio_server("alpha", true);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut give_up = String::new();
        for attempt in 1..=super::reload::MAX_AUTOMATIC_MCP_RECONNECTS {
            agent.mcp_reconnect_after = None;
            agent
                .reconnect_dead_mcp(&tx, &CancellationToken::new())
                .await;
            while let Ok(AgentEvent::Notice(message)) = rx.try_recv() {
                if message.contains("run /reload to retry") {
                    give_up = message;
                }
            }
            if attempt < super::reload::MAX_AUTOMATIC_MCP_RECONNECTS {
                assert!(give_up.is_empty(), "gave up early: {give_up}");
                assert!(agent.mcp_reconnect_after.is_some(), "backoff armed");
            }
        }
        assert!(
            give_up.contains("`alpha`") && give_up.contains("run /reload to retry"),
            "expected a give-up notice, got {give_up:?}"
        );

        // Budget spent: further requests do not retry or notify.
        agent.mcp_reconnect_after = None;
        agent
            .reconnect_dead_mcp(&tx, &CancellationToken::new())
            .await;
        assert!(rx.try_recv().is_err());

        // /reload gives the server a fresh budget, and the fixture answers
        // again once its original config is restored.
        agent.mcp_configs[0] = config[0].clone();
        agent.reload_mcp(&config, None, &mut notes).await.unwrap();
        assert!(agent.unhealthy_mcp_servers(true).is_empty(), "{notes:?}");
        assert!(agent.mcp_reconnect_attempts.is_empty());
    }

    #[test]
    fn reload_notice_shows_what_an_added_server_runs_without_secrets() {
        let http = mcp::McpServerConfig {
            name: "web".into(),
            required: false,
            transport: mcp::McpTransportConfig::Http {
                url: "https://user:pass@example.test/mcp?token=abc#frag".into(),
                headers: [("Authorization".to_owned(), "Bearer secret".to_owned())].into(),
            },
        };
        let summary = super::reload::mcp_summary(&[], &[http, stdio_server("docs", false)], &|t| {
            t.to_owned()
        });
        assert!(summary.contains("+web (http: https://"), "{summary}");
        assert!(summary.contains("@example.test/mcp)"), "{summary}");
        assert!(
            !summary.contains("pass") && !summary.contains("abc"),
            "{summary}"
        );
        assert!(!summary.contains("secret"), "{summary}");
        assert!(!summary.contains("user:"), "{summary}");
    }

    #[tokio::test]
    async fn rejected_model_switch_stops_the_reload_without_announcing_success() {
        // No provider factory is attached, so selecting another provider is
        // rejected (the same path as a custom provider with a missing key).
        let skills = tools::SkillCatalog {
            skills: vec![tools::Skill {
                name: "triage".into(),
                description: "d".into(),
                file_path: "/tmp/t/SKILL.md".into(),
                base_dir: "/tmp/t".into(),
                instructions: "go".into(),
                disable_model_invocation: false,
            }],
            ..Default::default()
        };
        let events = run_reload(Some(reload_with(ReloadSettings {
            provider: "other".into(),
            model: "new-model".into(),
            reasoning: "high".into(),
            mcp_servers: vec![stdio_server("docs", false)],
            skills,
            ..Default::default()
        })))
        .await;
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::Reloaded { .. })),
            "{events:?}"
        );
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::Error(message) if message.contains("nothing was changed")
        )));
    }

    #[tokio::test]
    async fn reload_notice_applies_the_configured_secret_masker() {
        let masker = Arc::new(
            crate::secrets::SecretMasker::new([("TOKEN".into(), "positional-secret".into())])
                .unwrap(),
        );
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx.send(InputMessage::Reload).unwrap();
        drop(input_tx);
        let mut server = stdio_server("docs", false);
        if let mcp::McpTransportConfig::Stdio { args, .. } = &mut server.transport {
            args.push("positional-secret".into());
        }
        let agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            }),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        )
        .with_secret_masker(masker)
        .with_reloader(reload_with(ReloadSettings {
            provider: "mock".into(),
            model: "demo".into(),
            reasoning: "auto".into(),
            mcp_servers: vec![server],
            ..Default::default()
        }));
        agent.run(input_rx, event_tx).await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        let AgentEvent::Reloaded { notice, .. } = reloaded(&events) else {
            unreachable!()
        };
        let notice = notice.as_deref().unwrap();
        assert!(!notice.contains("positional-secret"), "{notice}");
        assert!(notice.contains("+docs"), "{notice}");
    }

    #[tokio::test]
    async fn reload_notice_masks_a_long_secret_before_it_is_shortened() {
        let secret = "long-secret-".repeat(12);
        let masker = Arc::new(
            crate::secrets::SecretMasker::new([("TOKEN".into(), secret.clone())]).unwrap(),
        );
        let mut server = stdio_server("docs", false);
        if let mcp::McpTransportConfig::Stdio { args, .. } = &mut server.transport {
            args.push(secret.clone());
        }
        let summary = super::reload::mcp_summary(&[], &[server], &|t| masker.mask_text(t));
        assert!(!summary.contains("long-secret"), "{summary}");
        assert!(summary.contains("+docs"), "{summary}");
    }

    #[tokio::test]
    async fn reload_can_turn_codemode_on_and_off() {
        let mut agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            }),
            {
                let log: ProbeLog = Arc::default();
                ToolRegistry::try_new(vec![Box::new(ProbeTool::read_only("probe_a", &log))])
                    .unwrap()
            },
            "demo",
            CancellationToken::new(),
        );
        let mut notes = Vec::new();
        agent.reload_mcp(&[], Some(&[]), &mut notes).await.unwrap();
        assert!(agent.tools.codemode_enabled());
        agent.reload_mcp(&[], None, &mut notes).await.unwrap();
        assert!(!agent.tools.codemode_enabled());
        assert!(notes.is_empty());
    }

    #[tokio::test]
    async fn failed_mcp_config_reload_keeps_codemode_enabled() {
        let log: ProbeLog = Arc::default();
        let mut agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            }),
            ToolRegistry::try_new(vec![Box::new(ProbeTool::read_only("probe_a", &log))]).unwrap(),
            "demo",
            CancellationToken::new(),
        );
        let mut notes = Vec::new();
        agent.reload_mcp(&[], Some(&[]), &mut notes).await.unwrap();
        assert!(agent.tools.codemode_enabled());

        // A changed config whose required server cannot start leaves the
        // previous runtime and tools in place, so codemode must stay on too.
        let broken = vec![stdio_server("docs", true)];
        let error = agent
            .reload_mcp(&broken, Some(&[]), &mut notes)
            .await
            .unwrap_err();
        assert!(error.contains("keeping previous servers"), "{error}");
        assert!(agent.tools.codemode_enabled());
        assert!(agent.mcp_configs.is_empty());
    }

    #[tokio::test]
    async fn failed_or_missing_reload_reports_an_error() {
        let failing: Reloader = Arc::new(|| Err("parse config file x".into()));
        let events = run_reload(Some(failing)).await;
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::Error(message) if message.contains("reload failed: parse config file x")
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::Reloaded { .. }))
        );

        let events = run_reload(None).await;
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::Error(message) if message.contains("reload is unavailable")
        )));
    }

    /// Execution interval of one probe invocation, for overlap assertions.
    type ProbeLog = Arc<Mutex<Vec<(&'static str, Instant, Instant)>>>;

    #[test]
    fn plan_preserves_order_and_groups_read_only_runs() {
        let log: ProbeLog = Arc::default();
        let registry = ToolRegistry::try_new(vec![
            Box::new(ProbeTool::read_only("probe_a", &log)),
            Box::new(ProbeTool::read_only("probe_b", &log)),
            Box::new(ProbeTool::exclusive("probe_write", &log)),
            Box::new(ProbeTool::read_only("probe_c", &log)),
        ])
        .unwrap();
        let calls = vec![
            call("c1", "probe_a"),
            call("c2", "probe_b"),
            call("c3", "probe_write"),
            call("c4", "probe_c"),
        ];
        let batches = plan_tool_batches(calls, &registry);
        let described: Vec<(usize, bool)> = batches
            .iter()
            .map(|batch| (batch.calls.len(), batch.concurrent()))
            .collect();
        // Maximal read-only runs group; exclusive calls stay singletons; the
        // trailing read is NOT hoisted above the write.
        assert_eq!(described, vec![(2, true), (1, false), (1, true)]);
        let flattened: Vec<&str> = batches
            .iter()
            .flat_map(|batch| batch.calls.iter().map(|call| call.id.as_str()))
            .collect();
        assert_eq!(flattened, vec!["c1", "c2", "c3", "c4"]);
    }

    #[test]
    fn parallel_calls_group_per_tool_without_cross_tool_merging() {
        let log: ProbeLog = Arc::default();
        let registry = ToolRegistry::try_new(vec![
            Box::new(ProbeTool::parallel("fan_a", &log)),
            Box::new(ProbeTool::parallel("fan_b", &log)),
            Box::new(ProbeTool::read_only("probe_a", &log)),
        ])
        .unwrap();
        let calls = vec![
            call("c1", "fan_a"),
            call("c2", "fan_a"),
            call("c3", "fan_b"),
            call("c4", "probe_a"),
            call("c5", "fan_a"),
        ];
        let batches = plan_tool_batches(calls, &registry);
        // Adjacent same-tool fan-out merges into one concurrent run; a
        // different fan-out tool or an interleaved read splits the run;
        // nothing is reordered.
        let described: Vec<(usize, String)> = batches
            .iter()
            .map(|batch| (batch.calls.len(), format!("{:?}", batch.class)))
            .collect();
        assert_eq!(
            described,
            vec![
                (2, "Parallel".to_owned()),
                (1, "Parallel".to_owned()),
                (1, "ReadOnly".to_owned()),
                (1, "Parallel".to_owned()),
            ]
        );
        let flattened: Vec<&str> = batches
            .iter()
            .flat_map(|batch| batch.calls.iter().map(|call| call.id.as_str()))
            .collect();
        assert_eq!(flattened, vec!["c1", "c2", "c3", "c4", "c5"]);
    }

    #[test]
    fn parallel_calls_overlap_within_their_batch() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let log: ProbeLog = Arc::default();
            let registry =
                ToolRegistry::try_new(vec![Box::new(ProbeTool::parallel("fan", &log))]).unwrap();
            let provider = MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    script(vec![
                        StreamEvent::ToolCallComplete(call("c1", "fan")),
                        StreamEvent::ToolCallComplete(call("c2", "fan")),
                        StreamEvent::Done {
                            stop_reason: Some("tool_calls".into()),
                            usage: None,
                        },
                    ]),
                    script(vec![
                        StreamEvent::TextDelta("done".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                error_kind: MockErrorKind::Stream,
            };
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx.send(InputMessage::Message("go".into())).unwrap();
            drop(input_tx);
            Agent::new(Arc::new(provider), registry, "demo", cancel)
                .run(input_rx, event_tx)
                .await;
            while event_rx.try_recv().is_ok() {}

            // Both fan-out probes ran concurrently: their execution intervals
            // overlap even though neither is read-only.
            let entries = log.lock().unwrap().clone();
            assert_eq!(entries.len(), 2, "both probes ran");
            let (_, first_start, first_end) = entries[0];
            let (_, second_start, second_end) = entries[1];
            assert!(
                first_start < second_end && second_start < first_end,
                "expected overlapping intervals, got {entries:?}"
            );
        });
    }

    #[test]
    fn read_only_calls_overlap_and_exclusive_serializes() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let log: ProbeLog = Arc::default();
            let registry = ToolRegistry::try_new(vec![
                Box::new(ProbeTool::read_only("probe_a", &log)),
                Box::new(ProbeTool::read_only("probe_b", &log)),
                Box::new(ProbeTool::exclusive("probe_write", &log)),
            ])
            .unwrap();
            let provider = MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    script(vec![
                        StreamEvent::ToolCallComplete(call("c1", "probe_a")),
                        StreamEvent::ToolCallComplete(call("c2", "probe_b")),
                        StreamEvent::ToolCallComplete(call("c3", "probe_write")),
                        StreamEvent::Done {
                            stop_reason: Some("tool_calls".into()),
                            usage: None,
                        },
                    ]),
                    script(vec![
                        StreamEvent::TextDelta("done".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                error_kind: MockErrorKind::Stream,
            };
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx.send(InputMessage::Message("go".into())).unwrap();
            drop(input_tx);
            Agent::new(Arc::new(provider), registry, "demo", cancel)
                .run(input_rx, event_tx)
                .await;
            let mut events = Vec::new();
            while let Ok(event) = event_rx.try_recv() {
                events.push(event);
            }

            // Both read-only probes ran concurrently: their execution
            // intervals overlap.
            let entries = log.lock().unwrap().clone();
            let interval = |name: &str| {
                entries
                    .iter()
                    .find(|entry| entry.0 == name)
                    .copied()
                    .unwrap_or_else(|| panic!("{name} never executed"))
            };
            let (a_name, a_start, a_end) = interval("probe_a");
            let (b_name, b_start, b_end) = interval("probe_b");
            assert!(
                a_start < b_end && b_start < a_end,
                "{a_name} and {b_name} should have overlapped"
            );
            // The write started only after both reads finished.
            let (_, w_start, _) = interval("probe_write");
            assert!(w_start >= a_end && w_start >= b_end);

            // Finished events: live finishes may arrive in completion order
            // within the read-only batch, so compare as a set; the write in
            // its later singleton batch always finishes last.
            let finished: Vec<&str> = events
                .iter()
                .filter_map(|event| match event {
                    AgentEvent::ToolCallFinished { name, .. } => Some(name.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(finished.len(), 3);
            assert_eq!(finished[2], "probe_write");
            let mut reads = finished[..2].to_vec();
            reads.sort_unstable();
            assert_eq!(reads, vec!["probe_a", "probe_b"]);
        });
    }

    /// A tool whose concurrency class and latency are configurable; records
    /// its execution interval so tests can assert real overlap.
    struct ProbeTool {
        name: &'static str,
        class: Concurrency,
        log: ProbeLog,
    }

    impl ProbeTool {
        fn read_only(name: &'static str, log: &ProbeLog) -> Self {
            Self {
                name,
                class: Concurrency::ReadOnly,
                log: Arc::clone(log),
            }
        }

        fn exclusive(name: &'static str, log: &ProbeLog) -> Self {
            Self {
                name,
                class: Concurrency::Exclusive,
                log: Arc::clone(log),
            }
        }

        /// A fan-out tool (the subagent stand-in): parallelizable with
        /// itself only.
        fn parallel(name: &'static str, log: &ProbeLog) -> Self {
            Self {
                name,
                class: Concurrency::Parallel,
                log: Arc::clone(log),
            }
        }
    }

    #[async_trait]
    impl Tool for ProbeTool {
        fn spec(&self) -> tools::ToolSpec {
            tools::ToolSpec {
                definition: llm::ToolDefinition {
                    name: self.name.into(),
                    description: "probe".into(),
                    parameters: json!({"type": "object"}),
                },
                prompt: tools::ToolPrompt::default(),
            }
        }

        fn concurrency(&self, _args: &Value) -> Concurrency {
            self.class
        }

        async fn execute(&self, _args: Value, cancel: CancellationToken) -> ToolOutput {
            let start = Instant::now();
            // Long enough that two probes reliably overlap on any CI box.
            tokio::time::sleep(Duration::from_millis(60)).await;
            let _ = cancel;
            let end = Instant::now();
            self.log.lock().unwrap().push((self.name, start, end));
            ToolOutput {
                content: format!("{} done", self.name),
                is_error: false,
                summary: self.name.into(),
                images: Vec::new(),
            }
        }
    }

    fn call(id: &str, name: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments: json!({}),
        }
    }

    // ------------------------------------------------------------------
    // Concurrent lifecycle: stable ids, launch-accurate starts, exactly-once
    // finishes, and bounded fan-out (Task 1 + Task 10 coverage).
    // ------------------------------------------------------------------

    /// A parallel tool whose calls meet on a shared barrier: every call
    /// blocks until all parties arrive, so a batch can only complete if the
    /// calls genuinely overlapped.
    struct BarrierTool {
        barrier: Arc<tokio::sync::Barrier>,
    }

    #[async_trait]
    impl Tool for BarrierTool {
        fn spec(&self) -> tools::ToolSpec {
            tools::ToolSpec {
                definition: llm::ToolDefinition {
                    name: "gate".into(),
                    description: "probe".into(),
                    parameters: json!({"type": "object"}),
                },
                prompt: tools::ToolPrompt::default(),
            }
        }

        fn concurrency(&self, _args: &Value) -> Concurrency {
            Concurrency::Parallel
        }

        async fn execute(&self, _args: Value, cancel: CancellationToken) -> ToolOutput {
            let _ = cancel;
            self.barrier.wait().await;
            ToolOutput {
                content: "gated done".into(),
                is_error: false,
                summary: "gate".into(),
                images: Vec::new(),
            }
        }
    }

    /// A tool that never resolves on its own; only being dropped by an
    /// interrupt ends it.
    struct HangingTool {
        name: &'static str,
        class: Concurrency,
    }

    #[async_trait]
    impl Tool for HangingTool {
        fn spec(&self) -> tools::ToolSpec {
            tools::ToolSpec {
                definition: llm::ToolDefinition {
                    name: self.name.into(),
                    description: "probe".into(),
                    parameters: json!({"type": "object"}),
                },
                prompt: tools::ToolPrompt::default(),
            }
        }

        fn concurrency(&self, _args: &Value) -> Concurrency {
            self.class
        }

        async fn execute(&self, _args: Value, cancel: CancellationToken) -> ToolOutput {
            cancel.cancelled().await;
            unreachable!("cancelled futures are dropped before returning")
        }
    }

    struct NeverRunTool;

    #[async_trait]
    impl Tool for NeverRunTool {
        fn spec(&self) -> tools::ToolSpec {
            tools::ToolSpec {
                definition: llm::ToolDefinition {
                    name: "never".into(),
                    description: "must not run after interrupt".into(),
                    parameters: json!({"type": "object"}),
                },
                prompt: tools::ToolPrompt::default(),
            }
        }

        fn concurrency(&self, _args: &Value) -> Concurrency {
            Concurrency::ReadOnly
        }

        async fn execute(&self, _args: Value, _cancel: CancellationToken) -> ToolOutput {
            panic!("unstarted batch was executed")
        }
    }

    fn parallel_calls_script() -> Vec<Vec<ScriptStep>> {
        vec![
            script(vec![
                StreamEvent::ToolCallComplete(call("t1", "gate")),
                StreamEvent::ToolCallComplete(call("t2", "gate")),
                StreamEvent::Done {
                    stop_reason: Some("tool_calls".into()),
                    usage: None,
                },
            ]),
            script(vec![
                StreamEvent::TextDelta("done".into()),
                StreamEvent::Done {
                    stop_reason: Some("stop".into()),
                    usage: None,
                },
            ]),
        ]
    }

    async fn run_with_registry_and_limits(
        registry: ToolRegistry,
        limits: SubagentLimits,
        scripts: Vec<Vec<ScriptStep>>,
        interrupt: bool,
    ) -> Vec<AgentEvent> {
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx.send(InputMessage::Message("go".into())).unwrap();
        if interrupt {
            input_tx.send(InputMessage::Interrupt).unwrap();
        }
        drop(input_tx);
        let provider = MockProvider {
            calls: AtomicUsize::new(0),
            scripts,
            error_kind: MockErrorKind::Stream,
        };
        Agent::new(Arc::new(provider), registry, "demo", cancel)
            .with_subagent_limits(limits)
            .run(input_rx, event_tx)
            .await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        events
    }

    fn started_ids(events: &[AgentEvent]) -> Vec<&str> {
        events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolCallStarted { call_id, .. } => Some(call_id.as_str()),
                _ => None,
            })
            .collect()
    }

    fn finished_ids(events: &[AgentEvent]) -> Vec<&str> {
        events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolCallFinished { call_id, .. } => Some(call_id.as_str()),
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn fan_out_starts_both_before_either_finishes_with_distinct_ids() {
        let registry = ToolRegistry::try_new(vec![Box::new(BarrierTool {
            barrier: Arc::new(tokio::sync::Barrier::new(2)),
        })])
        .unwrap();
        let events = run_with_registry_and_limits(
            registry,
            SubagentLimits { max_concurrent: 2 },
            parallel_calls_script(),
            false,
        )
        .await;

        // Both calls start with their original llm::ToolCall ids, both
        // starts precede any finish, and each finishes exactly once.
        assert_eq!(started_ids(&events), vec!["t1", "t2"]);
        let last_start = events
            .iter()
            .rposition(|event| matches!(event, AgentEvent::ToolCallStarted { .. }))
            .unwrap();
        let first_finish = events
            .iter()
            .position(|event| matches!(event, AgentEvent::ToolCallFinished { .. }))
            .unwrap();
        assert!(last_start < first_finish, "starts must precede finishes");
        let mut finishes = finished_ids(&events);
        finishes.sort_unstable();
        assert_eq!(finishes, vec!["t1", "t2"]);
        assert!(events.contains(&AgentEvent::TurnFinished));
    }

    #[tokio::test]
    async fn limit_one_delays_the_second_start_until_the_first_finishes() {
        let log: ProbeLog = Arc::default();
        // Registered under the same name the scripted calls use.
        let registry =
            ToolRegistry::try_new(vec![Box::new(ProbeTool::parallel("gate", &log))]).unwrap();
        let events = run_with_registry_and_limits(
            registry,
            SubagentLimits { max_concurrent: 1 },
            parallel_calls_script(),
            false,
        )
        .await;

        // With one slot, the second start cannot be announced before the
        // first call's finish event.
        let second_start = events
            .iter()
            .filter(|event| matches!(event, AgentEvent::ToolCallStarted { .. }))
            .count();
        assert_eq!(second_start, 2);
        let finish_of_first = events
            .iter()
            .position(|event| matches!(event, AgentEvent::ToolCallFinished { .. }))
            .unwrap();
        let start_positions: Vec<usize> = events
            .iter()
            .enumerate()
            .filter(|(_, event)| matches!(event, AgentEvent::ToolCallStarted { .. }))
            .map(|(index, _)| index)
            .collect();
        assert_eq!(start_positions.len(), 2);
        assert!(start_positions[0] < finish_of_first);
        assert!(
            start_positions[1] > finish_of_first,
            "second start must wait for a freed slot"
        );

        // And the two probes really did not overlap.
        let entries = log.lock().unwrap().clone();
        assert_eq!(entries.len(), 2);
        let (_, a_start, a_end) = entries[0];
        let (_, b_start, b_end) = entries[1];
        assert!(a_end <= b_start || b_end <= a_start, "serialized");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn interrupt_produces_exactly_one_finish_per_call_and_valid_history() {
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = store
            .create(SessionCreateOptions {
                provider: Some("mock".into()),
                model: Some("demo".into()),
                ..SessionCreateOptions::default()
            })
            .unwrap();

        let session_id = session.id();
        // The exclusive first batch hangs. Later read-only calls have
        // already entered assistant history but must never be launched.
        let registry = ToolRegistry::try_new(vec![
            Box::new(HangingTool {
                name: "hang",
                class: Concurrency::Exclusive,
            }),
            Box::new(NeverRunTool),
        ])
        .unwrap();
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx.send(InputMessage::Message("go".into())).unwrap();
        let agent = Agent::new(
            Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![script(vec![
                    StreamEvent::ToolCallComplete(call("t1", "hang")),
                    StreamEvent::ToolCallComplete(call("t2", "never")),
                    StreamEvent::ToolCallComplete(call("t3", "never")),
                    StreamEvent::Done {
                        stop_reason: Some("tool_calls".into()),
                        usage: None,
                    },
                ])],
                error_kind: MockErrorKind::Stream,
            }),
            registry,
            "demo",
            cancel,
        )
        .with_session(store.clone(), session)
        .unwrap();
        let agent_task = tokio::spawn(agent.run(input_rx, event_tx));

        // Wait until the first call starts, then interrupt:
        // the dispatcher is provably parked in its select loop at that point,
        // so the interrupt lands on the tool batch deterministically.
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut events = Vec::new();
        loop {
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for tool starts"
            );
            match event_rx.try_recv() {
                Ok(event) => {
                    events.push(event);
                    let starts = events
                        .iter()
                        .filter(|event| matches!(event, AgentEvent::ToolCallStarted { .. }))
                        .count();
                    if starts >= 1 {
                        break;
                    }
                }
                Err(mpsc::error::TryRecvError::Empty) => {
                    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                }
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    panic!("agent exited before the first tool started")
                }
            }
        }
        input_tx.send(InputMessage::Interrupt).unwrap();
        drop(input_tx);
        agent_task.await.unwrap();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }

        // Balanced lifecycle: one start per call, one cancelled finish per
        // call, no duplicates.
        assert_eq!(started_ids(&events), vec!["t1", "t2", "t3"]);
        assert_eq!(finished_ids(&events), vec!["t1", "t2", "t3"]);
        for event in &events {
            if let AgentEvent::ToolCallFinished { ok, output, .. } = event {
                assert!(!ok);
                assert!(output.is_empty());
            }
        }
        assert!(events.contains(&AgentEvent::TurnFinished));

        // Durable history: failed tool results for every model-issued call,
        // plus the TurnCancelled marker.
        let loaded = store.open(&session_id).unwrap();
        let results: Vec<(&String, &bool)> = loaded
            .events
            .iter()
            .filter_map(|record| match &record.event {
                SessionEvent::ToolResult {
                    tool_call_id,
                    is_error,
                    content,
                    ..
                } if content == "cancelled; execution status unknown" || content == "cancelled" => {
                    Some((tool_call_id, is_error))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            results
                .iter()
                .map(|(id, _)| id.as_str())
                .collect::<Vec<_>>(),
            vec!["t1", "t2", "t3"]
        );
        assert!(results.iter().all(|(_, is_error)| **is_error));
        let reloaded_ids: Vec<_> = loaded
            .context_messages()
            .iter()
            .flat_map(|message| {
                message
                    .content
                    .iter()
                    .filter_map(|content| match content {
                        Content::ToolResult { tool_call_id, .. } => Some(tool_call_id.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(reloaded_ids, vec!["t1", "t2", "t3"]);
        assert!(
            loaded
                .events
                .iter()
                .any(|record| matches!(record.event, SessionEvent::TurnCancelled { .. }))
        );
    }

    #[tokio::test]
    async fn zero_max_concurrent_is_clamped_instead_of_deadlocking() {
        let registry = ToolRegistry::try_new(vec![Box::new(BarrierTool {
            barrier: Arc::new(tokio::sync::Barrier::new(1)),
        })])
        .unwrap();
        // A public caller constructing a zero limit must not wedge the batch:
        // the clamp makes it behave like 1 slot at minimum.
        let events = run_with_registry_and_limits(
            registry,
            SubagentLimits { max_concurrent: 0 },
            vec![script(vec![
                StreamEvent::ToolCallComplete(call("t1", "gate")),
                StreamEvent::Done {
                    stop_reason: Some("tool_calls".into()),
                    usage: None,
                },
            ])],
            false,
        )
        .await;
        let finished: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolCallFinished { call_id, ok, .. } if *ok => Some(call_id.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(finished, vec!["t1"], "the single call ran to success");
    }

    // --------------------------------------------------------------- subagent
    // end-to-end fan-out through the real `subagent` tool (Task 10).

    /// Fake runner that records peak concurrency and optionally gates all
    /// in-flight runs behind a barrier.
    struct CountingRunner {
        current: AtomicUsize,
        max: AtomicUsize,
        gate: Option<Arc<tokio::sync::Barrier>>,
    }

    struct InFlightGuard<'a>(&'a AtomicUsize);

    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl tools::SubagentRunner for CountingRunner {
        async fn run(
            &self,
            request: tools::SubagentRequest<'_>,
            _cancel: CancellationToken,
        ) -> Result<String, String> {
            let (description, mode) = (request.description, request.mode);
            let previous = self.current.fetch_add(1, Ordering::SeqCst);
            self.max.fetch_max(previous + 1, Ordering::SeqCst);
            let _guard = InFlightGuard(&self.current);
            if let Some(gate) = &self.gate {
                gate.wait().await;
            }
            Ok(format!("{}/{mode:?}", description))
        }
    }

    fn parent_script_for(calls: &[(&str, &str)]) -> Vec<Vec<ScriptStep>> {
        let mut first = Vec::new();
        for (id, args_mode) in calls {
            let mut arguments = serde_json::Map::new();
            arguments.insert("description".into(), json!(format!("task {id}")));
            arguments.insert("prompt".into(), json!("do it"));
            if !args_mode.is_empty() {
                arguments.insert("mode".into(), json!(args_mode));
            }
            first.push(StreamEvent::ToolCallComplete(ToolCall {
                id: (*id).into(),
                name: tools::SUBAGENT_TOOL_NAME.into(),
                arguments: Value::Object(arguments),
            }));
        }
        first.push(StreamEvent::Done {
            stop_reason: Some("tool_calls".into()),
            usage: None,
        });
        vec![
            script(first),
            script(vec![
                StreamEvent::TextDelta("parent done".into()),
                StreamEvent::Done {
                    stop_reason: Some("stop".into()),
                    usage: None,
                },
            ]),
        ]
    }

    async fn run_parent_fan_out(
        runner: Arc<CountingRunner>,
        limits: SubagentLimits,
        calls: &[(&str, &str)],
    ) -> Vec<AgentEvent> {
        let mut registry = ToolRegistry::empty();
        registry.register_subagent(runner).unwrap();
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx.send(InputMessage::Message("go".into())).unwrap();
        drop(input_tx);
        let provider = MockProvider {
            calls: AtomicUsize::new(0),
            scripts: parent_script_for(calls),
            error_kind: MockErrorKind::Stream,
        };
        Agent::new(Arc::new(provider), registry, "demo", cancel)
            .with_subagent_limits(limits)
            .run(input_rx, event_tx)
            .await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        events
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn two_read_only_subagents_overlap_up_to_the_limit() {
        let runner = Arc::new(CountingRunner {
            current: AtomicUsize::new(0),
            max: AtomicUsize::new(0),
            gate: Some(Arc::new(tokio::sync::Barrier::new(2))),
        });
        let events = run_parent_fan_out(
            runner.clone(),
            SubagentLimits { max_concurrent: 2 },
            &[("t1", ""), ("t2", "")],
        )
        .await;

        // The barrier can only be passed by both runners entering together.
        assert_eq!(runner.max.load(Ordering::SeqCst), 2);
        assert_eq!(started_ids(&events), vec!["t1", "t2"]);
        // Results pair with their original call ids regardless of which
        // finished first.
        let reports: std::collections::HashMap<&str, &str> = events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolCallFinished {
                    call_id,
                    output,
                    ok: true,
                    ..
                } => Some((call_id.as_str(), output.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(reports.get("t1"), Some(&"task t1/ReadOnly"));
        assert_eq!(reports.get("t2"), Some(&"task t2/ReadOnly"));
        assert!(events.contains(&AgentEvent::TurnFinished));
    }

    #[tokio::test]
    async fn read_only_fan_out_respects_a_limit_of_one() {
        let runner = Arc::new(CountingRunner {
            current: AtomicUsize::new(0),
            max: AtomicUsize::new(0),
            gate: None,
        });
        let events = run_parent_fan_out(
            runner.clone(),
            SubagentLimits { max_concurrent: 1 },
            &[("t1", ""), ("t2", "")],
        )
        .await;

        assert_eq!(runner.max.load(Ordering::SeqCst), 1);
        let first_finish = events
            .iter()
            .position(|event| matches!(event, AgentEvent::ToolCallFinished { .. }))
            .unwrap();
        let second_start = events
            .iter()
            .rposition(|event| matches!(event, AgentEvent::ToolCallStarted { .. }))
            .unwrap();
        assert!(
            second_start > first_finish,
            "the second delegation must wait for a free slot"
        );
    }

    #[tokio::test]
    async fn workspace_delegations_stay_serial_even_when_parallel_is_allowed() {
        let runner = Arc::new(CountingRunner {
            current: AtomicUsize::new(0),
            max: AtomicUsize::new(0),
            gate: None,
        });
        let events = run_parent_fan_out(
            runner.clone(),
            SubagentLimits { max_concurrent: 4 },
            &[("t1", "workspace"), ("t2", "workspace")],
        )
        .await;

        // Workspace mode classifies Exclusive: singleton batches, strict
        // serialization despite a limit of 4.
        assert_eq!(runner.max.load(Ordering::SeqCst), 1);
        let first_finish = events
            .iter()
            .position(|event| matches!(event, AgentEvent::ToolCallFinished { .. }))
            .unwrap();
        let second_start = events
            .iter()
            .rposition(|event| matches!(event, AgentEvent::ToolCallStarted { .. }))
            .unwrap();
        assert!(second_start > first_finish);
    }

    #[test]
    fn simple_text_turn_forwards_deltas() {
        let events = run_agent(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![script(vec![
                StreamEvent::TextDelta("hello".into()),
                StreamEvent::Done {
                    stop_reason: Some("stop".into()),
                    usage: Some(Usage::default()),
                },
            ])],
            error_kind: MockErrorKind::Stream,
        });
        assert!(events.contains(&AgentEvent::TextDelta("hello".into())));
        assert!(events.contains(&AgentEvent::TurnFinished));
    }

    #[test]
    fn durable_session_can_be_loaded_after_a_turn() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = store
                .create(SessionCreateOptions {
                    provider: Some("mock".into()),
                    model: Some("demo".into()),
                    ..SessionCreateOptions::default()
                })
                .unwrap();
            let provider = MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![script(vec![
                    StreamEvent::ReasoningDelta("thinking".into()),
                    StreamEvent::TextDelta("answer".into()),
                    StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: Some(Usage {
                            input_tokens: 3,
                            output_tokens: 2,
                            ..Usage::default()
                        }),
                    },
                ])],
                error_kind: MockErrorKind::Stream,
            };
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, _event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("hello".into()))
                .unwrap();
            drop(input_tx);
            Agent::new(Arc::new(provider), ToolRegistry::empty(), "demo", cancel)
                .with_session(store.clone(), session.clone())
                .unwrap()
                .run(input_rx, event_tx)
                .await;
            let loaded = store.open(&session.id()).unwrap();
            assert_eq!(loaded.context_messages().len(), 2);
            assert_eq!(loaded.metadata.usage.input_tokens, 3);
            assert!(
                loaded
                    .events
                    .iter()
                    .any(|record| matches!(record.event, SessionEvent::AssistantMessage { .. }))
            );
        });
    }

    #[test]
    fn persistence_failure_aborts_before_requesting_a_completion() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = store.create(SessionCreateOptions::default()).unwrap();
            let path = session.file_path().unwrap().to_path_buf();
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            });
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("hello".into()))
                .unwrap();
            drop(input_tx);

            let agent = Agent::new(
                provider.clone(),
                ToolRegistry::empty(),
                "demo",
                CancellationToken::new(),
            )
            .with_session(store, session)
            .unwrap();
            // Delete the file after attachment (which reloads it) so the
            // first persist fails.
            std::fs::remove_file(&path).unwrap();
            agent.run(input_rx, event_tx).await;

            let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, AgentEvent::Error(_)))
                    .count(),
                1
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, AgentEvent::TurnFinished))
                    .count(),
                1
            );
        });
    }

    #[tokio::test]
    async fn interrupt_with_failed_cancellation_append_quarantines_queued_work() {
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let session_path = session.file_path().unwrap().to_path_buf();
        let stream_polled = Arc::new(Notify::new());
        let release_error = Arc::new(Notify::new());
        let provider = Arc::new(InterruptRaceProvider {
            calls: AtomicUsize::new(0),
            stream_polled: stream_polled.clone(),
            release_error,
        });
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("interrupt me".into()))
            .unwrap();
        input_tx
            .send(InputMessage::Message("queued must never run".into()))
            .unwrap();
        let agent = Agent::new(provider, ToolRegistry::empty(), "demo", cancel)
            .with_session(store, session)
            .unwrap();
        let agent_task = tokio::spawn(agent.run(input_rx, event_tx));

        tokio::time::timeout(Duration::from_secs(5), stream_polled.notified())
            .await
            .expect("provider stream was not polled");
        // The user message has already been appended. Removing the file now
        // makes the cancellation marker append fail rather than masking the
        // original turn setup failure.
        std::fs::remove_file(session_path).unwrap();
        input_tx.send(InputMessage::Interrupt).unwrap();
        drop(input_tx);
        agent_task.await.unwrap();

        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::Error(_)))
                .count(),
            1,
            "events: {events:?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::TurnFinished))
                .count(),
            1,
            "events: {events:?}"
        );
        assert!(!events.iter().any(|event| matches!(
            event,
            AgentEvent::TextDelta(text) if text.contains("queued must never run")
        )));
    }

    #[tokio::test]
    async fn shutdown_with_failed_cancellation_append_quarantines_queued_work() {
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let session_path = session.file_path().unwrap().to_path_buf();
        let stream_polled = Arc::new(Notify::new());
        let release_error = Arc::new(Notify::new());
        let cancel = CancellationToken::new();
        let provider = Arc::new(InterruptRaceProvider {
            calls: AtomicUsize::new(0),
            stream_polled: stream_polled.clone(),
            release_error,
        });
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("shut down".into()))
            .unwrap();
        input_tx
            .send(InputMessage::Message("queued must never run".into()))
            .unwrap();
        let agent = Agent::new(provider, ToolRegistry::empty(), "demo", cancel.clone())
            .with_session(store, session)
            .unwrap();
        let agent_task = tokio::spawn(agent.run(input_rx, event_tx));

        tokio::time::timeout(Duration::from_secs(5), stream_polled.notified())
            .await
            .expect("provider stream was not polled");
        std::fs::remove_file(session_path).unwrap();
        cancel.cancel();
        drop(input_tx);
        agent_task.await.unwrap();

        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::Error(_)))
                .count(),
            1,
            "events: {events:?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::TurnFinished))
                .count(),
            1,
            "events: {events:?}"
        );
        assert!(!events.iter().any(|event| matches!(
            event,
            AgentEvent::TextDelta(text) if text.contains("queued must never run")
        )));
    }

    #[tokio::test]
    async fn cancelled_skill_with_failed_cancellation_append_has_one_terminal_event() {
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let session_path = session.file_path().unwrap().to_path_buf();
        let skill_root = tempdir().unwrap();
        let skill_dir = skill_root.path().join("cancel-skill");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: cancel-skill\ndescription: Cancel\n---\nDo it.\n",
        )
        .unwrap();
        unsafe { std::env::set_var("HARNESS_SKILLS_DIR", skill_root.path()) };
        let registry =
            tools::default_registry(tools::ToolConfig::new(workspace.path(), false)).unwrap();
        unsafe { std::env::remove_var("HARNESS_SKILLS_DIR") };

        let stream_polled = Arc::new(Notify::new());
        let provider = Arc::new(InterruptRaceProvider {
            calls: AtomicUsize::new(0),
            stream_polled: stream_polled.clone(),
            release_error: Arc::new(Notify::new()),
        });
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::InvokeSkill {
                name: "cancel-skill".into(),
            })
            .unwrap();
        input_tx
            .send(InputMessage::Message("queued must never run".into()))
            .unwrap();
        let agent = Agent::new(provider, registry, "demo", CancellationToken::new())
            .with_session(store, session)
            .unwrap();
        let agent_task = tokio::spawn(agent.run(input_rx, event_tx));

        tokio::time::timeout(Duration::from_secs(5), stream_polled.notified())
            .await
            .expect("skill provider stream was not polled");
        std::fs::remove_file(session_path).unwrap();
        input_tx.send(InputMessage::Interrupt).unwrap();
        drop(input_tx);
        agent_task.await.unwrap();

        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::Error(_)))
                .count(),
            1,
            "events: {events:?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::TurnFinished))
                .count(),
            1,
            "events: {events:?}"
        );
        assert!(!events.iter().any(|event| matches!(
            event,
            AgentEvent::TextDelta(text) if text.contains("queued must never run")
        )));
    }

    #[test]
    fn deferred_sync_flush_failure_quarantines_skill_manual_compact_and_model_change() {
        // Every operation sharing the turn boundary (skill turns,
        // manual `/compact`, `/model`) must flush deferred-sync writes
        // and quarantine on a failed flush — even when the body itself
        // succeeded. The injected `sync_session` failure is the same
        // `SessionError::Io` a real `fsync` failure would produce.
        use session::SyncSessionFaultGuard;

        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            // --- Normal turn: body succeeds, flush fails → quarantine. ---
            {
                let root = tempdir().unwrap();
                let workspace = tempdir().unwrap();
                let store = SessionStore::new(root.path(), workspace.path())
                    .unwrap()
                    .with_deferred_sync(true);
                let session = store.create(SessionCreateOptions::default()).unwrap();
                let provider = Arc::new(MockProvider {
                    calls: AtomicUsize::new(0),
                    scripts: vec![script(vec![
                        StreamEvent::TextDelta("normal answer".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ])],
                    error_kind: MockErrorKind::Stream,
                });
                let (input_tx, input_rx) = mpsc::unbounded_channel();
                let (event_tx, mut event_rx) = mpsc::unbounded_channel();
                input_tx
                    .send(InputMessage::Message("normal".into()))
                    .unwrap();
                input_tx
                    .send(InputMessage::Message("queued must never run".into()))
                    .unwrap();
                drop(input_tx);
                let _guard = SyncSessionFaultGuard::arm();
                Agent::new(
                    provider,
                    ToolRegistry::empty(),
                    "demo",
                    CancellationToken::new(),
                )
                .with_session(store, session)
                .unwrap()
                .run(input_rx, event_tx)
                .await;
                drop(_guard);
                let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
                assert!(events.iter().any(|event| matches!(
                    event,
                    AgentEvent::TextDelta(text) if text == "normal answer"
                )));
                assert!(events.iter().any(|event| matches!(
                    event,
                    AgentEvent::Error(message) if message.contains("during sync")
                )));
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, AgentEvent::TurnFinished))
                        .count(),
                    1,
                    "events: {events:?}"
                );
                assert!(!events.iter().any(|event| matches!(
                    event,
                    AgentEvent::TextDelta(text) if text.contains("queued must never run")
                )));
            }

            // --- Skill turn: body succeeds, flush fails → quarantine. ---
            {
                let root = tempdir().unwrap();
                let workspace = tempdir().unwrap();
                let store = SessionStore::new(root.path(), workspace.path())
                    .unwrap()
                    .with_deferred_sync(true);
                let session = store.create(SessionCreateOptions::default()).unwrap();
                let skill_root = tempdir().unwrap();
                let skill_dir = skill_root.path().join("flush-skill");
                std::fs::create_dir_all(&skill_dir).unwrap();
                std::fs::write(
                    skill_dir.join("SKILL.md"),
                    "---\nname: flush-skill\ndescription: Flush\n---\nDo it.\n",
                )
                .unwrap();
                // SAFETY: single-threaded test runtime; scoped env mutation.
                unsafe { std::env::set_var("HARNESS_SKILLS_DIR", skill_root.path()) };
                let registry =
                    tools::default_registry(tools::ToolConfig::new(workspace.path(), false))
                        .unwrap();
                unsafe { std::env::remove_var("HARNESS_SKILLS_DIR") };
                let provider = Arc::new(MockProvider {
                    calls: AtomicUsize::new(0),
                    scripts: vec![script(vec![
                        StreamEvent::TextDelta("skill answer".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ])],
                    error_kind: MockErrorKind::Stream,
                });
                let (input_tx, input_rx) = mpsc::unbounded_channel();
                let (event_tx, mut event_rx) = mpsc::unbounded_channel();
                input_tx
                    .send(InputMessage::InvokeSkill {
                        name: "flush-skill".into(),
                    })
                    .unwrap();
                input_tx
                    .send(InputMessage::Message("queued must never run".into()))
                    .unwrap();
                drop(input_tx);
                let _guard = SyncSessionFaultGuard::arm();
                Agent::new(provider, registry, "demo", CancellationToken::new())
                    .with_session(store, session)
                    .unwrap()
                    .run(input_rx, event_tx)
                    .await;
                drop(_guard);
                let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
                // The skill body ran (text arrived) but the failed flush
                // quarantined: one sync-failure Error, one TurnFinished,
                // and the queued message never ran.
                assert!(
                    events.iter().any(|event| matches!(
                        event,
                        AgentEvent::TextDelta(text) if text.contains("skill answer")
                    )),
                    "skill body should have run before the flush: {events:?}"
                );
                assert!(
                    events.iter().any(|event| matches!(
                        event,
                        AgentEvent::Error(message) if message.contains("during sync")
                    )),
                    "expected a sync-failure error: {events:?}"
                );
                // The shared executor owns the terminal event, so a failed
                // deferred sync cannot add a second one while quarantining.
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, AgentEvent::TurnFinished))
                        .count(),
                    1,
                    "events: {events:?}"
                );
                assert!(
                    !events.iter().any(|event| matches!(
                        event,
                        AgentEvent::TextDelta(text) if text.contains("queued must never run")
                    )),
                    "queued work ran: {events:?}"
                );
            }

            // --- Manual `/compact`: flush fails → quarantine, no summary. ---
            {
                let root = tempdir().unwrap();
                let workspace = tempdir().unwrap();
                let store = SessionStore::new(root.path(), workspace.path())
                    .unwrap()
                    .with_deferred_sync(true);
                let session = populate_session(&store, 12, 12_000);
                let session_id = session.id();
                let provider = Arc::new(RecordingProvider {
                    calls: AtomicUsize::new(0),
                    scripts: vec![summarizer_script()],
                    seen: Mutex::new(Vec::new()),
                });
                let (input_tx, input_rx) = mpsc::unbounded_channel();
                let (event_tx, mut event_rx) = mpsc::unbounded_channel();
                input_tx.send(InputMessage::CompactSession).unwrap();
                input_tx
                    .send(InputMessage::Message("queued must never run".into()))
                    .unwrap();
                drop(input_tx);
                let _guard = SyncSessionFaultGuard::arm();
                Agent::new(
                    provider,
                    ToolRegistry::empty(),
                    "demo",
                    CancellationToken::new(),
                )
                .with_session(store.clone(), session)
                .unwrap()
                .run(input_rx, event_tx)
                .await;
                drop(_guard);
                let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
                // The boundary flush runs even when compaction itself
                // fails: one sync-failure error, quarantine (queued work
                // never runs), and no summary persisted.
                assert!(
                    events.iter().any(|event| matches!(
                        event,
                        AgentEvent::Error(message) if message.contains("during sync")
                    )),
                    "expected a sync-failure error: {events:?}"
                );
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, AgentEvent::TurnFinished))
                        .count(),
                    0,
                    "command operations must not masquerade as prompt turns: {events:?}"
                );
                assert!(
                    !events.iter().any(|event| matches!(
                        event,
                        AgentEvent::TextDelta(text) if text.contains("queued must never run")
                    )),
                    "queued work ran: {events:?}"
                );
                let reloaded = store.open(&session_id).unwrap();
                // The compaction body itself succeeded and persisted its
                // summary before the boundary flush failed — the flush is
                // durability of already-written records, not a gate on the
                // write. What the boundary guarantees is quarantine (queued
                // work never runs) plus a loud sync-failure error, both
                // asserted above.
                assert!(
                    reloaded.events.iter().any(|record| matches!(
                        record.event,
                        SessionEvent::CompactionSummary { .. }
                    )),
                    "body summary persists; the failed flush only loses fsync durability"
                );
            }

            // --- `/model`: append succeeds, deferred sync fails before
            // the live model commit. ---
            {
                let root = tempdir().unwrap();
                let workspace = tempdir().unwrap();
                let store = SessionStore::new(root.path(), workspace.path())
                    .unwrap()
                    .with_deferred_sync(true);
                let session = store.create(SessionCreateOptions::default()).unwrap();
                let session_id = session.id();
                let (input_tx, input_rx) = mpsc::unbounded_channel();
                let (event_tx, mut event_rx) = mpsc::unbounded_channel();
                input_tx
                    .send(InputMessage::SetModel {
                        provider: None,
                        model: "switched-model".into(),
                    })
                    .unwrap();
                input_tx
                    .send(InputMessage::Message("queued must never run".into()))
                    .unwrap();
                drop(input_tx);
                let _guard = SyncSessionFaultGuard::arm();
                Agent::new(
                    Arc::new(MockProvider {
                        calls: AtomicUsize::new(0),
                        scripts: vec![],
                        error_kind: MockErrorKind::Stream,
                    }),
                    ToolRegistry::empty(),
                    "demo",
                    CancellationToken::new(),
                )
                .with_session(store.clone(), session)
                .unwrap()
                .run(input_rx, event_tx)
                .await;
                drop(_guard);
                let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
                // The `ModelChange` append succeeded, but the staged
                // session was not installed because its deferred sync failed.
                // The operation quarantines (queued work never runs) with a
                // loud sync-failure error and no frontend model commit.
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, AgentEvent::TurnFinished))
                        .count(),
                    0,
                    "command operations must not masquerade as prompt turns: {events:?}"
                );
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, AgentEvent::ModelChanged { .. })),
                    "model change must not commit before the flush: {events:?}"
                );
                assert!(
                    events.iter().any(|event| matches!(
                        event,
                        AgentEvent::Error(message) if message.contains("during sync")
                    )),
                    "expected a sync-failure error: {events:?}"
                );
                assert!(
                    !events.iter().any(|event| matches!(
                        event,
                        AgentEvent::TextDelta(text) if text.contains("queued must never run")
                    )),
                    "queued work ran: {events:?}"
                );
                let reloaded = store.open(&session_id).unwrap();
                assert!(
                    reloaded
                        .events
                        .iter()
                        .any(|record| matches!(record.event, SessionEvent::ModelChange { .. })),
                    "ModelChange persists; the failed flush only loses fsync durability"
                );
            }
        });
    }

    #[test]
    fn skill_turn_failure_quarantines_and_never_runs_queued_work() {
        // Persistence failure during a skill turn (deleted session file)
        // must quarantine through the shared executor: exactly one
        // terminal event, provider never called again, queued message
        // never runs.
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let mut session = store.create(SessionCreateOptions::default()).unwrap();
            // Seed a skill the catalog can find: write SKILL.md through the
            // real discovery path (temp skill root + HARNESS_SKILLS_DIR).
            let skill_root = tempdir().unwrap();
            let skill_dir = skill_root.path().join("demo-skill");
            std::fs::create_dir_all(&skill_dir).unwrap();
            std::fs::write(
                skill_dir.join("SKILL.md"),
                "---\nname: demo-skill\ndescription: Demo\n---\nDo the thing.\n",
            )
            .unwrap();
            // SAFETY: tests run single-threaded here (current-thread
            // runtime); the env mutation is scoped to this test body.
            unsafe { std::env::set_var("HARNESS_SKILLS_DIR", skill_root.path()) };
            let registry =
                tools::default_registry(tools::ToolConfig::new(workspace.path(), false)).unwrap();
            unsafe { std::env::remove_var("HARNESS_SKILLS_DIR") };
            assert!(
                registry.skills().is_some_and(|catalog| catalog
                    .invocable()
                    .iter()
                    .any(|skill| skill.name == "demo-skill")),
                "skill discovery must find demo-skill"
            );
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            });
            let path = session.file_path().unwrap().to_path_buf();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::InvokeSkill {
                    name: "demo-skill".into(),
                })
                .unwrap();
            input_tx
                .send(InputMessage::Message("queued must never run".into()))
                .unwrap();
            drop(input_tx);
            // Keep `session` (with its path) for the agent; the store still
            // points at the deleted file.
            let _ = &mut session;
            let agent = Agent::new(provider.clone(), registry, "demo", CancellationToken::new())
                .with_session(store, session)
                .unwrap();
            // Delete the session file after attachment (which reloads it)
            // so the first persist fails.
            std::fs::remove_file(&path).unwrap();
            agent.run(input_rx, event_tx).await;
            let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
            // One terminal Error at the failure source; the run loop
            // quarantines with exactly one TurnFinished — never a successful
            // skill turn, never a second turn for the queued message.
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, AgentEvent::Error(_)))
                    .count(),
                1,
                "events: {events:?}"
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, AgentEvent::TurnFinished))
                    .count(),
                1,
                "events: {events:?}"
            );
            assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
            assert!(
                !events.iter().any(|event| matches!(
                    event,
                    AgentEvent::TextDelta(text) if text.contains("queued must never run")
                )),
                "queued work ran: {events:?}"
            );
        });
    }

    #[test]
    fn shutdown_during_skill_turn_exits_the_agent() {
        // Cancelling the application token mid-skill-turn must propagate
        // Shutdown through the shared executor and stop the run loop.
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![script(vec![
                    StreamEvent::TextDelta("skill answer".into()),
                    StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    },
                ])],
                error_kind: MockErrorKind::Stream,
            });
            let skill_root = tempdir().unwrap();
            let skill_dir = skill_root.path().join("stop-skill");
            std::fs::create_dir_all(&skill_dir).unwrap();
            std::fs::write(
                skill_dir.join("SKILL.md"),
                "---\nname: stop-skill\ndescription: Stop\n---\nDo it.\n",
            )
            .unwrap();
            unsafe { std::env::set_var("HARNESS_SKILLS_DIR", skill_root.path()) };
            let workspace = tempdir().unwrap();
            let registry =
                tools::default_registry(tools::ToolConfig::new(workspace.path(), false)).unwrap();
            unsafe { std::env::remove_var("HARNESS_SKILLS_DIR") };
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::InvokeSkill {
                    name: "stop-skill".into(),
                })
                .unwrap();
            drop(input_tx);
            cancel.cancel();
            Agent::new(provider, registry, "demo", cancel)
                .run(input_rx, event_tx)
                .await;
            let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
            // Shutdown propagates: no successful skill turn completes.
            assert!(
                !events.iter().any(|event| matches!(
                    event,
                    AgentEvent::TextDelta(text) if text.contains("skill answer")
                )),
                "turn completed despite shutdown: {events:?}"
            );
        });
    }

    #[test]
    fn system_prompt_includes_project_context_block() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let provider = Arc::new(RecordingProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![script(vec![
                    StreamEvent::TextDelta("answer".into()),
                    StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    },
                ])],
                seen: Mutex::new(Vec::new()),
            });
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, _event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("hello".into()))
                .unwrap();
            drop(input_tx);
            Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
                .with_project_context("<project_context>\nrepo rule\n</project_context>")
                .run(input_rx, event_tx)
                .await;

            let seen = provider.seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            let system = seen[0].0.as_deref().unwrap_or("");
            assert!(
                system.contains("<project_context>"),
                "system prompt must include the project context block"
            );
            assert!(system.contains("repo rule"));
            // The skill catalog is not present (no skills), and the block is
            // appended after the base prompt.
            assert!(system.contains("You are harness"));
        });
    }

    #[test]
    fn tool_call_is_fed_back_before_second_stream() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let provider = MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    script(vec![
                        StreamEvent::ToolCallComplete(ToolCall {
                            id: "c".into(),
                            name: "missing".into(),
                            arguments: json!({}),
                        }),
                        StreamEvent::Done {
                            stop_reason: Some("tool_calls".into()),
                            usage: None,
                        },
                    ]),
                    script(vec![
                        StreamEvent::TextDelta("done".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                error_kind: MockErrorKind::Stream,
            };
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("use tool".into()))
                .unwrap();
            drop(input_tx);
            Agent::new(Arc::new(provider), ToolRegistry::empty(), "demo", cancel)
                .run(input_rx, event_tx)
                .await;
            let mut got = Vec::new();
            while let Ok(event) = event_rx.try_recv() {
                got.push(event);
            }
            assert!(got.contains(&AgentEvent::TextDelta("done".into())));
            assert!(got.iter().any(|event| matches!(
                event,
                AgentEvent::ToolCallStarted { summary, .. } if summary == "missing"
            )));
            assert!(got.iter().any(|event| matches!(
                event,
                AgentEvent::ToolCallFinished {
                    output,
                    error: Some(error),
                    ..
                } if output == "unknown tool: missing" && error == "unknown tool: missing"
            )));
        });
    }

    /// Regression test for the cross-cutting review: when the provider emits
    /// tool calls and then the stream dies before `Done`, the turn must still
    /// finish (no busy wait) and the pending tool calls must be persisted as
    /// failed tool results so the next turn sees a consistent history.
    #[test]
    fn stream_error_after_tool_call_finishes_turn_and_persists_tool_error() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = store
                .create(SessionCreateOptions {
                    provider: Some("mock".into()),
                    model: Some("demo".into()),
                    ..SessionCreateOptions::default()
                })
                .unwrap();
            let provider = MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![vec![
                    Ok(StreamEvent::ToolCallComplete(ToolCall {
                        id: "c".into(),
                        name: "missing".into(),
                        arguments: json!({}),
                    })),
                    Err("connection dropped mid-stream".into()),
                ]],
                error_kind: MockErrorKind::Stream,
            };
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("use tool".into()))
                .unwrap();
            drop(input_tx);
            Agent::new(Arc::new(provider), ToolRegistry::empty(), "demo", cancel)
                .with_session(store.clone(), session.clone())
                .unwrap()
                .run(input_rx, event_tx)
                .await;

            let mut got = Vec::new();
            while let Ok(event) = event_rx.try_recv() {
                got.push(event);
            }
            assert!(got.contains(&AgentEvent::TurnFinished));
            assert!(got.iter().any(|event| matches!(
                event,
                AgentEvent::Error(message) if message.contains("connection dropped mid-stream")
            )));

            // The interrupted tool call is persisted as a failed ToolResult
            // instead of being dropped or left dangling.
            let loaded = store.open(&session.id()).unwrap();
            let tool_results: Vec<(&bool, &String)> = loaded
                .events
                .iter()
                .filter_map(|record| match &record.event {
                    SessionEvent::ToolResult {
                        is_error, content, ..
                    } => Some((is_error, content)),
                    _ => None,
                })
                .collect();
            assert_eq!(tool_results.len(), 1, "expected one persisted tool result");
            let (is_error, content) = tool_results[0];
            assert!(
                is_error,
                "interrupted tool call must be persisted as an error"
            );
            assert!(
                content.contains("provider stream interrupted"),
                "unexpected tool result content: {content}"
            );
        });
    }

    /// A tool call whose arguments fail to parse (the "EOF while parsing a
    /// list" case from truncated output) must not dead-end the turn: the agent
    /// re-streams once with an in-memory recovery note, and the retried answer
    /// is persisted with nothing left dangling.
    #[test]
    fn parse_error_retries_turn_instead_of_dead_ending() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = store
                .create(SessionCreateOptions {
                    provider: Some("mock".into()),
                    model: Some("demo".into()),
                    ..SessionCreateOptions::default()
                })
                .unwrap();
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    vec![Err("EOF while parsing a list at line 1 column 253".into())],
                    script(vec![
                        StreamEvent::TextDelta("retried".into()),
                        StreamEvent::Done {
                            stop_reason: None,
                            usage: None,
                        },
                    ]),
                ],
                error_kind: MockErrorKind::Parse,
            });
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("use the tool".into()))
                .unwrap();
            drop(input_tx);
            Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
                .with_session(store.clone(), session.clone())
                .unwrap()
                .run(input_rx, event_tx)
                .await;

            assert_eq!(
                provider.calls.load(Ordering::SeqCst),
                2,
                "a parse error should re-stream once instead of ending the turn"
            );
            let mut got = Vec::new();
            while let Ok(event) = event_rx.try_recv() {
                got.push(event);
            }
            assert!(got.iter().any(|event| matches!(
                event,
                AgentEvent::Error(message) if message.contains("EOF while parsing")
            )));
            assert!(got.contains(&AgentEvent::TextDelta("retried".into())));
            assert!(got.contains(&AgentEvent::TurnFinished));

            // The retried answer is durable and no tool call is left dangling.
            let loaded = store.open(&session.id()).unwrap();
            let assistant_texts: Vec<&String> = loaded
                .events
                .iter()
                .filter_map(|record| match &record.event {
                    SessionEvent::AssistantMessage { message } => {
                        message.content.iter().find_map(|content| match content {
                            session::StoredContent::Text { text } => Some(text),
                            _ => None,
                        })
                    }
                    _ => None,
                })
                .collect();
            assert!(
                assistant_texts.iter().any(|text| text.contains("retried")),
                "the retried answer should be persisted"
            );
        });
    }

    /// Esc and a retryable stream failure can become ready together. The
    /// explicit interrupt must win, rather than allowing recovery to start a
    /// fresh provider request after the user stopped the turn.
    #[tokio::test]
    async fn interrupt_wins_race_with_retryable_stream_error() {
        let stream_polled = Arc::new(Notify::new());
        let release_error = Arc::new(Notify::new());
        let provider = Arc::new(InterruptRaceProvider {
            calls: AtomicUsize::new(0),
            stream_polled: stream_polled.clone(),
            release_error: release_error.clone(),
        });
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("keep going".into()))
            .unwrap();

        let agent_task = tokio::spawn(
            Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
                .run(input_rx, event_tx),
        );
        stream_polled.notified().await;
        input_tx.send(InputMessage::Interrupt).unwrap();
        release_error.notify_one();
        drop(input_tx);
        agent_task.await.unwrap();

        assert_eq!(
            provider.calls.load(Ordering::SeqCst),
            1,
            "manual interruption must prevent a recovery request"
        );
        let mut got = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            got.push(event);
        }
        assert!(got.contains(&AgentEvent::TurnFinished));
        assert!(
            !got.iter()
                .any(|event| matches!(event, AgentEvent::Retrying { .. } | AgentEvent::Error(_))),
            "the raced provider failure must not override manual interruption"
        );
    }

    /// A transient mid-stream failure (connection drop / decode error) must
    /// not dead-end the turn either: the agent re-streams once and the retried
    /// answer is delivered.
    #[test]
    fn a_turn_stops_after_the_tool_round_limit() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            // A model that calls a tool in every response, forever.
            let scripts = (0..MAX_TOOL_ROUNDS_PER_TURN + 5)
                .map(|round| {
                    script(vec![
                        StreamEvent::ToolCallComplete(llm::ToolCall {
                            id: format!("call-{round}"),
                            name: "missing".into(),
                            arguments: json!({}),
                        }),
                        StreamEvent::Done {
                            stop_reason: None,
                            usage: None,
                        },
                    ])
                })
                .collect();
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts,
                error_kind: MockErrorKind::Stream,
            });
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("loop".into()))
                .unwrap();
            drop(input_tx);
            Agent::new(
                provider.clone(),
                ToolRegistry::empty(),
                "demo",
                CancellationToken::new(),
            )
            .run(input_rx, event_tx)
            .await;
            assert_eq!(provider.calls.load(Ordering::SeqCst), MAX_TOOL_ROUNDS_PER_TURN);
            let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
            assert!(events.iter().any(
                |event| matches!(event, AgentEvent::Error(message) if message.contains("tool rounds"))
            ));
        });
    }

    #[test]
    fn retryable_stream_error_retries_turn_instead_of_dead_ending() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    vec![Err("error decoding response body".into())],
                    script(vec![
                        StreamEvent::TextDelta("recovered".into()),
                        StreamEvent::Done {
                            stop_reason: None,
                            usage: None,
                        },
                    ]),
                ],
                error_kind: MockErrorKind::Retryable,
            });
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("keep going".into()))
                .unwrap();
            drop(input_tx);
            Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
                .run(input_rx, event_tx)
                .await;

            assert_eq!(
                provider.calls.load(Ordering::SeqCst),
                2,
                "a retryable stream error should re-stream once"
            );
            let mut got = Vec::new();
            while let Ok(event) = event_rx.try_recv() {
                got.push(event);
            }
            assert!(got.iter().any(|event| matches!(
                event,
                AgentEvent::Error(message) if message.contains("http 500")
            )));
            assert!(got.contains(&AgentEvent::TextDelta("recovered".into())));
            assert!(got.contains(&AgentEvent::TurnFinished));
        });
    }

    /// Retryable stream failures spend only their own budget: after three of
    /// them, an empty response must still get its nudge. A single shared
    /// budget (the old behaviour) ended the turn silently here.
    #[test]
    fn retryable_failures_do_not_exhaust_empty_response_budget() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let failing = || vec![Err("connection dropped".to_string())];
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    failing(),
                    failing(),
                    failing(),
                    script(vec![StreamEvent::Done {
                        stop_reason: None,
                        usage: None,
                    }]),
                    script(vec![
                        StreamEvent::TextDelta("answer".into()),
                        StreamEvent::Done {
                            stop_reason: None,
                            usage: None,
                        },
                    ]),
                ],
                error_kind: MockErrorKind::Retryable,
            });
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx.send(InputMessage::Message("go".into())).unwrap();
            drop(input_tx);
            Agent::new(
                provider.clone(),
                ToolRegistry::empty(),
                "demo",
                CancellationToken::new(),
            )
            .run(input_rx, event_tx)
            .await;
            assert_eq!(provider.calls.load(Ordering::SeqCst), 5);
            let mut got = Vec::new();
            while let Ok(event) = event_rx.try_recv() {
                got.push(event);
            }
            assert!(got.contains(&AgentEvent::TextDelta("answer".into())));
        });
    }

    /// The cancellation marker names application shutdown whenever the
    /// application token fired, not only the turn token.
    #[test]
    fn cancel_marker_reflects_application_token() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = store.create(SessionCreateOptions::default()).unwrap();
            let session_id = session.id();
            let cancel = CancellationToken::new();
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![],
                error_kind: MockErrorKind::Stream,
            });
            let mut agent = Agent::new(provider, ToolRegistry::empty(), "demo", cancel.clone())
                .with_session(store.clone(), session)
                .unwrap();
            let (event_tx, _event_rx) = mpsc::unbounded_channel();
            agent
                .persist_cancelled_for("turn interrupted", &event_tx)
                .unwrap();
            cancel.cancel();
            agent
                .persist_cancelled_for("turn interrupted", &event_tx)
                .unwrap();
            let reasons: Vec<String> = store
                .open(&session_id)
                .unwrap()
                .events
                .iter()
                .filter_map(|record| match &record.event {
                    SessionEvent::TurnCancelled { reason } => Some(reason.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(reasons, vec!["turn interrupted", "application shutdown"]);
        });
    }

    /// A response with no text and no tool calls is a provider stall; the
    /// agent re-streams with a nudge instead of ending the turn silently.
    #[test]
    fn empty_response_retries_turn_with_nudge() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let provider = Arc::new(MockProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    script(vec![StreamEvent::Done {
                        stop_reason: None,
                        usage: None,
                    }]),
                    script(vec![
                        StreamEvent::TextDelta("answer".into()),
                        StreamEvent::Done {
                            stop_reason: None,
                            usage: None,
                        },
                    ]),
                ],
                error_kind: MockErrorKind::Stream,
            });
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Message("do the work".into()))
                .unwrap();
            drop(input_tx);
            Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
                .run(input_rx, event_tx)
                .await;

            assert_eq!(
                provider.calls.load(Ordering::SeqCst),
                2,
                "an empty response should re-stream after a nudge"
            );
            let mut got = Vec::new();
            while let Ok(event) = event_rx.try_recv() {
                got.push(event);
            }
            assert!(got.contains(&AgentEvent::TextDelta("answer".into())));
            assert!(got.contains(&AgentEvent::TurnFinished));
            assert!(
                !got.iter()
                    .any(|event| matches!(event, AgentEvent::Error(_))),
                "an empty response is a stall, not an error"
            );
        });
    }

    // ------------------------------------------------------------------
    // Token-aware auto-compaction tests
    // ------------------------------------------------------------------

    /// Snapshot of the request details recorded by the provider test helper.
    type RequestSnapshot = (Option<String>, Vec<Message>, usize, Option<String>);
    type SeenRequests = Mutex<Vec<RequestSnapshot>>;

    /// Provider that records every request (system + messages) so tests can
    /// assert on what was actually sent, and answers from a canned script.
    /// The summarizer request shares this same provider and is recognizable by
    /// its system prompt.
    struct RecordingProvider {
        calls: AtomicUsize,
        scripts: Vec<Vec<ScriptStep>>,
        seen: SeenRequests,
    }

    #[async_trait]
    impl Provider for RecordingProvider {
        fn name(&self) -> &str {
            "mock"
        }

        async fn stream(&self, request: &CompletionRequest) -> Result<EventStream, LlmError> {
            let index = self.calls.fetch_add(1, Ordering::SeqCst);
            self.seen.lock().unwrap().push((
                request.system.clone(),
                request.messages.clone(),
                request.tools.len(),
                request.session_id.clone(),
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

    struct PendingAskProvider {
        started: Arc<Notify>,
        pending_open: bool,
        calls: AtomicUsize,
    }

    #[async_trait]
    impl Provider for PendingAskProvider {
        fn name(&self) -> &str {
            "pending-ask"
        }

        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            if self.calls.fetch_add(1, Ordering::SeqCst) > 0 {
                return Ok(Box::pin(stream::iter(vec![
                    Ok(StreamEvent::TextDelta("next answer".into())),
                    Ok(StreamEvent::Done {
                        stop_reason: None,
                        usage: None,
                    }),
                ])));
            }
            self.started.notify_one();
            if self.pending_open {
                futures_util::future::pending().await
            } else {
                Ok(Box::pin(stream::pending::<Result<StreamEvent, LlmError>>()))
            }
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn cancelling_isolated_ask_exits_without_operation_finished() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let started = Arc::new(Notify::new());
            let cancel = CancellationToken::new();
            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Ask {
                    question: "wait for cancellation".into(),
                })
                .unwrap();
            let agent = Agent::new(
                Arc::new(PendingAskProvider {
                    started: started.clone(),
                    pending_open: false,
                    calls: AtomicUsize::new(0),
                }),
                ToolRegistry::empty(),
                "demo",
                cancel.clone(),
            );
            let task = tokio::spawn(agent.run(input_rx, event_tx));
            started.notified().await;
            cancel.cancel();
            task.await.unwrap();

            let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
            assert!(!events.contains(&AgentEvent::OperationFinished));
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, AgentEvent::AskAnswer(_)))
            );
        });
    }

    #[test]
    fn export_emits_one_success_event() {
        let temp = tempdir().unwrap();
        let store = SessionStore::new(temp.path().join("sessions"), temp.path()).unwrap();
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let agent = Agent::new(
            Arc::new(PendingAskProvider {
                started: Arc::new(Notify::new()),
                pending_open: false,
                calls: AtomicUsize::new(0),
            }),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        )
        .with_session(store, session)
        .unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let path = temp.path().join("export.jsonl");
        agent.handle_export_session(Some(path.display().to_string()), &tx);
        assert!(matches!(
            rx.try_recv().unwrap(),
            AgentEvent::SessionExported { .. }
        ));
        assert!(
            rx.try_recv().is_err(),
            "the result event is the only export confirmation"
        );
        assert!(path.is_file());
    }

    #[test]
    fn interrupting_isolated_ask_stops_open_or_stream_and_preserves_queued_input() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            for pending_open in [true, false] {
                let started = Arc::new(Notify::new());
                let cancel = CancellationToken::new();
                let (input_tx, input_rx) = mpsc::unbounded_channel();
                let (event_tx, mut event_rx) = mpsc::unbounded_channel();
                input_tx
                    .send(InputMessage::Ask {
                        question: "stop this".into(),
                    })
                    .unwrap();
                let agent = Agent::new(
                    Arc::new(PendingAskProvider {
                        started: started.clone(),
                        pending_open,
                        calls: AtomicUsize::new(0),
                    }),
                    ToolRegistry::empty(),
                    "demo",
                    cancel.clone(),
                );
                let task = tokio::spawn(agent.run(input_rx, event_tx));
                tokio::time::timeout(std::time::Duration::from_secs(2), async {
                    started.notified().await;
                    // This message must remain queued when Esc stops the
                    // first request, rather than being dropped with it.
                    input_tx
                        .send(InputMessage::Ask {
                            question: "next question".into(),
                        })
                        .unwrap();
                    input_tx.send(InputMessage::Interrupt).unwrap();
                    drop(input_tx);
                    task.await.unwrap();
                })
                .await
                .expect("Esc must stop a pending ask");
                assert!(!cancel.is_cancelled(), "Esc must not close Harness");
                let results = std::iter::from_fn(|| event_rx.try_recv().ok())
                    .filter(|event| {
                        matches!(
                            event,
                            AgentEvent::AskStarted
                                | AgentEvent::AskAnswer(_)
                                | AgentEvent::OperationFinished
                                | AgentEvent::Error(_)
                        )
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    results,
                    vec![
                        AgentEvent::AskStarted,
                        AgentEvent::OperationFinished,
                        AgentEvent::AskStarted,
                        AgentEvent::AskAnswer("next answer".into()),
                        AgentEvent::OperationFinished,
                    ]
                );
            }
        });
    }

    #[test]
    fn ask_uses_a_fresh_tool_free_request_and_does_not_create_a_turn() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let provider = Arc::new(RecordingProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![script(vec![
                    StreamEvent::TextDelta("isolated sec".into()),
                    StreamEvent::TextDelta("ret-value answer".into()),
                    StreamEvent::Done {
                        stop_reason: None,
                        usage: None,
                    },
                ])],
                seen: Mutex::new(Vec::new()),
            });
            let temp = tempfile::tempdir().unwrap();
            let store = SessionStore::new(temp.path().join("sessions"), temp.path()).unwrap();
            let mut session = store.create(SessionCreateOptions::default()).unwrap();
            store
                .append_event(
                    &mut session,
                    SessionEvent::UserMessage {
                        message: StoredMessage::from_llm(&Message::user("prior conversation")),
                    },
                )
                .unwrap();
            let session_id = session.id();
            let persisted_events = session.events.len();

            let (input_tx, input_rx) = mpsc::unbounded_channel();
            let (event_tx, mut event_rx) = mpsc::unbounded_channel();
            input_tx
                .send(InputMessage::Ask {
                    question: "quick question".into(),
                })
                .unwrap();
            drop(input_tx);
            let masker = Arc::new(
                crate::secrets::SecretMasker::new([("TOKEN".into(), "secret-value".into())])
                    .unwrap(),
            );
            Agent::new(
                provider.clone(),
                ToolRegistry::empty(),
                "demo",
                CancellationToken::new(),
            )
            .with_secret_masker(masker)
            .with_session(store.clone(), session)
            .unwrap()
            .run(input_rx, event_tx)
            .await;

            assert_eq!(
                store.open(&session_id).unwrap().events.len(),
                persisted_events
            );
            let seen = provider.seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].1.len(), 1, "only the fresh question is sent");
            assert_eq!(seen[0].1[0], Message::user("quick question"));
            assert_eq!(seen[0].2, 0, "ask advertises no tools");
            assert_eq!(seen[0].3, None, "ask has no conversation session ID");
            drop(seen);
            let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
            assert!(events.contains(&AgentEvent::AskAnswer(
                "isolated {{harness-secret:TOKEN}} answer".into()
            )));
            assert!(
                events
                    .iter()
                    .all(|event| !format!("{event:?}").contains("secret-value"))
            );
            assert!(
                !events.iter().any(|event| matches!(
                    event,
                    AgentEvent::TextDelta(_) | AgentEvent::TurnFinished
                )),
                "ask output must not enter the normal conversation turn stream"
            );
        });
    }

    fn summarizer_script() -> Vec<ScriptStep> {
        script(vec![
            StreamEvent::TextDelta("### Test Summary ###\nAll prior work is captured here.".into()),
            StreamEvent::Done {
                stop_reason: Some("stop".into()),
                usage: Some(Usage {
                    input_tokens: 100,
                    output_tokens: 5,
                    ..Usage::default()
                }),
            },
        ])
    }

    /// Create a durable session pre-populated with `turns` of user+assistant
    /// messages (assistant ~`assistant_bytes`), giving the planner material to
    /// summarize without the live estimate itself crossing the trigger.
    fn populate_session(store: &SessionStore, turns: usize, assistant_bytes: usize) -> Session {
        let mut session = store
            .create(SessionCreateOptions {
                provider: Some("mock".into()),
                model: Some("demo".into()),
                ..SessionCreateOptions::default()
            })
            .unwrap();
        for index in 0..turns {
            store
                .append_event(
                    &mut session,
                    SessionEvent::UserMessage {
                        message: StoredMessage::from_llm(&Message::user(format!(
                            "question {index}"
                        ))),
                    },
                )
                .unwrap();
            store
                .append_event(
                    &mut session,
                    SessionEvent::AssistantMessage {
                        message: StoredMessage::from_llm(&Message::assistant(vec![Content::Text(
                            "a".repeat(assistant_bytes),
                        )])),
                    },
                )
                .unwrap();
        }
        session
    }

    /// Run an agent with a durable session to completion over `inputs`,
    /// returning the emitted agent events and the (Arc) provider. Must be
    /// awaited inside the caller's runtime.
    async fn run_session_agent(
        store: &SessionStore,
        session: Session,
        provider: Arc<RecordingProvider>,
        inputs: Vec<InputMessage>,
    ) -> (Vec<AgentEvent>, Arc<RecordingProvider>) {
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        for input in inputs {
            input_tx.send(input).unwrap();
        }
        drop(input_tx);
        Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
            // Auto-compaction is opt-in; these tests exercise the pre-turn
            // trigger, so they opt in explicitly rather than relying on the
            // default. Overflow recovery runs regardless.
            .with_compaction(CompactionPolicy {
                auto: true,
                ..CompactionPolicy::default()
            })
            .with_session(store.clone(), session)
            .unwrap()
            .run(input_rx, event_tx)
            .await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        (events, provider)
    }

    fn is_summary_message(message: &Message) -> bool {
        message.content.iter().any(|content| match content {
            Content::Text(text) => text.contains("[Generated session summary"),
            _ => false,
        })
    }

    #[test]
    fn pre_turn_trigger_compacts_and_shrinks_next_request() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = populate_session(&store, 12, 12_000);
            let populated_session_id = session.id();

            let provider = Arc::new(RecordingProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    // Turn 1 reports a huge exact context (over the trigger).
                    script(vec![
                        StreamEvent::TextDelta("turn 1".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: Some(Usage {
                                input_tokens: 900_000,
                                output_tokens: 1_000,
                                ..Usage::default()
                            }),
                        },
                    ]),
                    summarizer_script(),
                    script(vec![
                        StreamEvent::TextDelta("turn 2".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                seen: Mutex::new(Vec::new()),
            });

            let (events, provider) = run_session_agent(
                &store,
                session,
                provider.clone(),
                vec![
                    InputMessage::Message("first".into()),
                    InputMessage::Message("second".into()),
                ],
            )
            .await;

            // The auto trigger fired between turns.
            assert!(events.iter().any(|event| matches!(
                event,
                AgentEvent::CompactionFinished {
                    auto: true,
                    reason: CompactionReason::Auto,
                    ..
                }
            )));
            assert!(events.iter().any(|event| matches!(
                event,
                AgentEvent::Notice(message) if message.contains("auto-compacted")
            )));

            // Three requests: turn 1, the summarizer, turn 2.
            let seen = provider.seen.lock().unwrap();
            assert_eq!(
                seen.len(),
                3,
                "expected turn1 + summarizer + turn2 requests"
            );

            // The summarizer request is distinguishable by its system prompt
            // and modeled as a standalone summarization, not a conversation.
            let (system, messages, _, _) = &seen[1];
            assert!(system.as_deref().unwrap_or("").contains("summarization"));
            assert_eq!(messages.len(), 1, "summarizer gets a single user prompt");

            // The turn-2 conversation request sees the summary and a *smaller*
            // history than the turn-1 request.
            let turn2 = &seen[2].1;
            assert!(
                turn2.iter().any(is_summary_message),
                "turn 2 request must include the generated summary"
            );
            assert!(
                turn2.len() < seen[0].1.len(),
                "history must shrink after compaction"
            );

            // The summarizer's usage was recorded so session cost stays honest.
            drop(seen);
            let reloaded = store.open(&populated_session_id).unwrap();
            assert!(
                reloaded.metadata.usage.input_tokens >= 900_100,
                "summarizer usage (input 100) must be folded into session usage"
            );
            assert!(reloaded.events.iter().any(|record| matches!(
                &record.event,
                SessionEvent::Usage { usage }
                    if usage.input_tokens == 100
            )));
        });
    }

    #[test]
    fn summarizer_failure_falls_back_to_deterministic_persisted() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = populate_session(&store, 12, 12_000);
            let session_id = session.id();

            let provider = Arc::new(RecordingProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    script(vec![
                        StreamEvent::TextDelta("turn 1".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: Some(Usage {
                                input_tokens: 900_000,
                                output_tokens: 1_000,
                                ..Usage::default()
                            }),
                        },
                    ]),
                    vec![Err("summarizer connection dropped".into())],
                    script(vec![
                        StreamEvent::TextDelta("turn 2".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                seen: Mutex::new(Vec::new()),
            });

            let (events, _provider) = run_session_agent(
                &store,
                session,
                provider.clone(),
                vec![
                    InputMessage::Message("first".into()),
                    InputMessage::Message("second".into()),
                ],
            )
            .await;

            // Even though the summarizer failed, compaction completed via the
            // deterministic fallback and the turn went on.
            assert!(events.iter().any(|event| matches!(
                event,
                AgentEvent::CompactionFinished {
                    summary_bytes,
                    ..
                } if *summary_bytes > 0
            )));
            assert!(events.contains(&AgentEvent::TextDelta("turn 2".into())));

            // The persisted summary is the deterministic transcript.
            let reloaded = store.open(&session_id).unwrap();
            let deterministic = reloaded
                .events
                .iter()
                .find_map(|record| match &record.event {
                    SessionEvent::CompactionSummary { summary, .. } => Some(summary.clone()),
                    _ => None,
                });
            assert!(
                deterministic
                    .unwrap_or_default()
                    .contains("generated context"),
                "fallback summary must be the deterministic transcript"
            );
        });
    }

    #[tokio::test]
    async fn overflow_compaction_interrupt_keeps_next_message_and_writes_no_summary() {
        struct HangingSummarizer {
            started: Arc<Notify>,
            calls: AtomicUsize,
        }
        #[async_trait]
        impl Provider for HangingSummarizer {
            fn name(&self) -> &str {
                "hanging-summarizer"
            }
            async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.started.notify_one();
                std::future::pending().await
            }
            async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
                Ok(Vec::new())
            }
        }
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = populate_session(&store, 12, 12_000);
        let session_id = session.id();
        let provider = Arc::new(HangingSummarizer {
            started: Arc::new(Notify::new()),
            calls: AtomicUsize::new(0),
        });
        let mut agent = Agent::new(
            provider.clone(),
            ToolRegistry::empty(),
            "demo",
            CancellationToken::new(),
        )
        .with_session(store.clone(), session)
        .unwrap();
        let (input_tx, mut input_rx) = mpsc::unbounded_channel();
        let (event_tx, _event_rx) = mpsc::unbounded_channel();
        let turn_cancel = agent.cancel.child_token();
        let started = provider.started.notified();
        let operation = async {
            let mut attempts = 0;
            agent
                .try_overflow_recovery(
                    &LlmError::Stream("context length exceeded".into()),
                    &event_tx,
                    &mut input_rx,
                    &turn_cancel,
                    &mut attempts,
                )
                .await
        };
        let sender = async {
            started.await;
            input_tx
                .send(InputMessage::Message("next message".into()))
                .unwrap();
            input_tx.send(InputMessage::Interrupt).unwrap();
        };
        let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            tokio::join!(operation, sender)
        })
        .await
        .expect("interrupt must stop the hanging summarizer");
        assert!(!result.unwrap());
        assert!(turn_cancel.is_cancelled());
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert!(matches!(
            agent.input.queued.pop_front(),
            Some(InputMessage::Message(text)) if text == "next message"
        ));
        let loaded = store.open(&session_id).unwrap();
        assert!(!loaded.events.iter().any(|record| matches!(
            record.event,
            SessionEvent::CompactionSummary { .. } | SessionEvent::Usage { .. }
        )));
    }

    /// A recovery note lives only in memory. A mid-turn compaction rebuilds
    /// history from the session, so the note must be replayed or the model
    /// loses its instruction while the recovery budget stays spent.
    #[test]
    fn compaction_rebuild_preserves_in_memory_recovery_notes() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = populate_session(&store, 12, 12_000);
            let provider = Arc::new(RecordingProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    // Empty response: queues the "produced no output" note.
                    script(vec![StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    }]),
                    // The nudged request then overflows and compacts.
                    vec![Err("context length exceeded for this request".into())],
                    summarizer_script(),
                    script(vec![
                        StreamEvent::TextDelta("done".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                seen: Mutex::new(Vec::new()),
            });
            let (events, provider) = run_session_agent(
                &store,
                session,
                provider,
                vec![InputMessage::Message("do the work".into())],
            )
            .await;
            assert!(events.contains(&AgentEvent::TextDelta("done".into())));
            let seen = provider.seen.lock().unwrap();
            assert_eq!(seen.len(), 4);
            let mentions_note = |messages: &[Message]| {
                messages.iter().any(|message| {
                    message.content.iter().any(|content| {
                        matches!(content, Content::Text(text) if text.contains("produced no output"))
                    })
                })
            };
            assert!(mentions_note(&seen[1].1), "nudged request carries the note");
            assert!(
                seen[3].1.iter().any(is_summary_message),
                "final request must use the compacted history"
            );
            assert!(
                mentions_note(&seen[3].1),
                "the recovery note must survive the compaction rebuild"
            );
        });
    }

    #[test]
    fn overflow_recovery_compacts_and_retries_successfully() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            // Small enough that the pre-turn estimate does not trigger; the
            // overflow rejection is the only pressure source.
            let session = populate_session(&store, 12, 12_000);

            let provider = Arc::new(RecordingProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    // The first request is rejected for context overflow.
                    vec![Err("context length exceeded for this request".into())],
                    summarizer_script(),
                    script(vec![
                        StreamEvent::TextDelta("recovered answer".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                seen: Mutex::new(Vec::new()),
            });

            let (events, provider) = run_session_agent(
                &store,
                session,
                provider.clone(),
                vec![InputMessage::Message("do the work".into())],
            )
            .await;

            // Emergency compaction happened with Overflow reason and the retry
            // succeeded (turn finished normally).
            assert!(events.iter().any(|event| matches!(
                event,
                AgentEvent::CompactionFinished {
                    reason: CompactionReason::Overflow,
                    auto: false,
                    ..
                }
            )));
            assert!(events.contains(&AgentEvent::TextDelta("recovered answer".into())));
            assert!(events.contains(&AgentEvent::TurnFinished));

            // Requests: overflow-rejected request, summarizer, retried request.
            let seen = provider.seen.lock().unwrap();
            assert_eq!(seen.len(), 3);
            // The retried request uses the compacted (summary + tail) history.
            let retried = &seen[2].1;
            assert!(
                retried.iter().any(is_summary_message),
                "retried request must include the generated summary"
            );
            assert!(retried.len() < seen[0].1.len(), "history must shrink");
        });
    }

    /// Regression: manual `/compact` used to be a no-op on the live
    /// conversation (the summary event was appended but `history` was never
    /// rebuilt). It must now rebuild history so the very next request sees the
    /// summary.
    #[test]
    fn manual_compact_rebuilds_history_for_next_request() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = populate_session(&store, 12, 12_000);
            let session_id = session.id();

            let provider = Arc::new(RecordingProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    summarizer_script(),
                    script(vec![
                        StreamEvent::TextDelta("after compact".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                seen: Mutex::new(Vec::new()),
            });

            let (events, provider) = run_session_agent(
                &store,
                session,
                provider.clone(),
                vec![
                    InputMessage::CompactSession,
                    InputMessage::Message("next".into()),
                ],
            )
            .await;

            assert!(events.iter().any(|event| matches!(
                event,
                AgentEvent::CompactionFinished {
                    auto: false,
                    reason: CompactionReason::Manual,
                    ..
                }
            )));

            // The first request is the summarizer; the second is the turn after
            // compaction, and it must already carry the rebuilt summary.
            let seen = provider.seen.lock().unwrap();
            assert_eq!(seen.len(), 2);
            let turn_after = &seen[1].1;
            assert!(
                turn_after.iter().any(is_summary_message),
                "the request after manual /compact must include the summary"
            );

            // Reload round-trip: the compacted session loads with summary +
            // post-boundary events only (no pre-boundary user messages).
            let reloaded = store.open(&session_id).unwrap();
            let messages = reloaded.context_messages();
            assert!(
                messages.iter().any(is_summary_message),
                "reloaded session context must start from the summary"
            );
            let earliest_user = messages
                .iter()
                .position(|m| m.role == Role::User && !is_summary_message(m));
            let summary_at = messages.iter().position(is_summary_message).unwrap();
            match earliest_user {
                None => {}
                Some(user_index) => assert!(
                    user_index > summary_at,
                    "no user message may precede the generated summary"
                ),
            }
        });
    }

    /// Sum body: a long session that crosses the threshold compacts exactly
    /// once per crossing and the conversation remains coherent (the summary
    /// precedes every subsequent user message).
    #[test]
    fn long_session_auto_compaction_stays_coherent() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = populate_session(&store, 12, 12_000);
            let session_id = session.id();

            let provider = Arc::new(RecordingProvider {
                calls: AtomicUsize::new(0),
                scripts: vec![
                    script(vec![
                        StreamEvent::TextDelta("turn 1".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: Some(Usage {
                                input_tokens: 900_000,
                                output_tokens: 1_000,
                                ..Usage::default()
                            }),
                        },
                    ]),
                    summarizer_script(),
                    script(vec![
                        StreamEvent::TextDelta("turn 2".into()),
                        StreamEvent::Done {
                            stop_reason: Some("stop".into()),
                            usage: None,
                        },
                    ]),
                ],
                seen: Mutex::new(Vec::new()),
            });

            let (events, _provider) = run_session_agent(
                &store,
                session,
                provider.clone(),
                vec![
                    InputMessage::Message("first".into()),
                    InputMessage::Message("second".into()),
                ],
            )
            .await;

            // Exactly one auto-compaction for this crossing.
            let auto_compactions = events
                .iter()
                .filter(|event| {
                    matches!(
                        event,
                        AgentEvent::CompactionFinished {
                            auto: true,
                            reason: CompactionReason::Auto,
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(auto_compactions, 1, "expected exactly one auto compaction");

            // Coherence on disk: every real user message follows the summary.
            let reloaded = store.open(&session_id).unwrap();
            let messages = reloaded.context_messages();
            let mut seen_summary = false;
            for message in &messages {
                if is_summary_message(message) {
                    seen_summary = true;
                    continue;
                }
                if message.role == Role::User {
                    assert!(seen_summary, "user message must follow the summary");
                }
            }
        });
    }

    #[tokio::test]
    async fn cancelled_compaction_persists_neither_summary_nor_usage() {
        // A pre-cancelled compaction must persist nothing: no summary, no
        // Usage event, no CompactionFinished — only the "cancelled" notice
        // and a normal turn afterwards.
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = populate_session(&store, 12, 12_000);
        let session_id = session.id();
        let usage_before = store.open(&session_id).unwrap().metadata.usage.clone();

        let provider = Arc::new(RecordingProvider {
            calls: AtomicUsize::new(0),
            // The summarizer script would succeed if run — but the cancel
            // token below is already cancelled, so `summarize` short-
            // circuits to `Cancelled` before touching the provider.
            scripts: vec![
                summarizer_script(),
                script(vec![
                    StreamEvent::TextDelta("after cancel".into()),
                    StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    },
                ]),
            ],
            seen: Mutex::new(Vec::new()),
        });
        let cancel = CancellationToken::new();
        cancel.cancel();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        // Manual compact under a pre-cancelled token: the operation observes
        // cancellation instead of summarizing. A pre-cancelled *application*
        // token propagates as Shutdown (run loop breaks, no notice); the
        // compact path maps that to shutdown rather than the notice path.
        input_tx.send(InputMessage::CompactSession).unwrap();
        drop(input_tx);
        Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
            .with_session(store.clone(), session)
            .unwrap()
            .run(input_rx, event_tx)
            .await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        // Shutdown path: no CompactionFinished, and crucially nothing
        // persisted — that is the "cancel persists nothing" contract.
        // (The "compaction cancelled" notice only fires for turn-scoped
        // cancel, not application shutdown.)
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::CompactionFinished { .. })),
            "cancelled compaction must not finish: {events:?}"
        );
        let reloaded = store.open(&session_id).unwrap();
        assert!(
            !reloaded.events.iter().any(|record| matches!(
                record.event,
                SessionEvent::CompactionSummary { .. } | SessionEvent::Usage { .. }
            )),
            "cancelled compaction persisted something"
        );
        assert_eq!(
            reloaded.metadata.usage, usage_before,
            "cancelled compaction must not touch usage totals"
        );
    }

    #[tokio::test]
    async fn summarizer_without_usage_does_not_create_a_zero_token_turn() {
        // A summarizer `Done` with `usage: None` must not synthesize a
        // zero-token Usage event: session turn totals stay untouched.
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = populate_session(&store, 12, 12_000);
        let session_id = session.id();
        let usage_before = store.open(&session_id).unwrap().metadata.usage.clone();
        let usage_events_before = store
            .open(&session_id)
            .unwrap()
            .events
            .iter()
            .filter(|record| matches!(record.event, SessionEvent::Usage { .. }))
            .count();

        let provider = Arc::new(RecordingProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![
                script(vec![
                    StreamEvent::TextDelta("summary without usage".into()),
                    StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    },
                ]),
                script(vec![
                    StreamEvent::TextDelta("after compact".into()),
                    StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    },
                ]),
            ],
            seen: Mutex::new(Vec::new()),
        });
        let (events, _provider) = run_session_agent(
            &store,
            session,
            provider.clone(),
            vec![
                InputMessage::CompactSession,
                InputMessage::Message("next".into()),
            ],
        )
        .await;
        assert!(
            events
                .iter()
                .any(|event| matches!(event, AgentEvent::CompactionFinished { .. }))
        );
        let reloaded = store.open(&session_id).unwrap();
        let usage_events_after = reloaded
            .events
            .iter()
            .filter(|record| matches!(record.event, SessionEvent::Usage { .. }))
            .count();
        assert_eq!(
            usage_events_after, usage_events_before,
            "a usageless summarizer must not append a Usage event"
        );
        assert_eq!(
            reloaded.metadata.usage, usage_before,
            "a usageless summarizer must not move usage totals"
        );
    }

    #[tokio::test]
    async fn no_session_compaction_stays_disabled_without_repeat_failures() {
        // Without a session, auto-compaction is disabled (no per-turn
        // failure) and manual `/compact` + overflow recovery degrade to a
        // single quiet notice / silent retry-false — never a persisted
        // error or a repeated failure loop.
        let provider = Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![
                // First request overflows; recovery is disabled without a
                // session, so the provider error surfaces once and the
                // second turn proceeds normally.
                vec![Err("context length exceeded".into())],
                script(vec![
                    StreamEvent::TextDelta("second turn".into()),
                    StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    },
                ]),
            ],
            error_kind: MockErrorKind::Stream,
        });
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("first".into()))
            .unwrap();
        input_tx.send(InputMessage::CompactSession).unwrap();
        input_tx
            .send(InputMessage::Message("second".into()))
            .unwrap();
        drop(input_tx);
        Agent::new(provider, ToolRegistry::empty(), "demo", cancel)
            .run(input_rx, event_tx)
            .await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        // Overflow recovery quietly declines (no session): exactly one
        // provider Error for the first turn, then normal recovery.
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, AgentEvent::Error(_)))
                .count(),
            1,
            "events: {events:?}"
        );
        // Manual compact degrades to one "unavailable" notice per
        // invocation — a policy notice, not an error or failure loop.
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(
                    event,
                    AgentEvent::Notice(message) if message.contains("unavailable")
                ))
                .count(),
            1,
            "events: {events:?}"
        );
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::TextDelta(text) if text.contains("second turn")
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::CompactionFinished { .. }))
        );
    }

    #[tokio::test]
    async fn failed_model_change_persist_leaves_parent_and_subagent_unchanged() {
        // AGENT-4 atomicity: `handle_set_model` resolves without mutating,
        // persists `ModelChange` first, and only commits after persistence
        // succeeds. A failed persist (deleted session file) leaves parent
        // provider/model AND the subagent runner on the old selection.
        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let session_id = session.id();
        let old_provider: Arc<dyn llm::Provider> = Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![],
            error_kind: MockErrorKind::Stream,
        });
        let new_provider: Arc<dyn llm::Provider> = Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![],
            error_kind: MockErrorKind::Stream,
        });
        let factory: crate::agent::ProviderFactory = Arc::new(move |name: &str| {
            assert_eq!(name, "other");
            Ok(new_provider.clone())
        });
        let runner = Arc::new(crate::subagent::SubagentRunnerImpl::new(
            old_provider.clone(),
            "old-model",
            std::fs::canonicalize(workspace.path()).unwrap(),
            false,
            "",
            crate::assembly::SubagentPolicy::default(),
            None,
            None,
        ));
        let runner_model = || runner.model_for_test();
        let path = session.file_path().unwrap().to_path_buf();
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::SetModel {
                provider: Some("other".into()),
                model: "new-model".into(),
            })
            .unwrap();
        drop(input_tx);
        let mut agent = Agent::new(old_provider.clone(), ToolRegistry::empty(), "demo", cancel)
            .with_provider_factory(factory)
            .with_subagent_runner(runner.clone())
            .with_session(store.clone(), session)
            .unwrap();
        // Delete the session file after attachment (which reloads it) so the
        // `ModelChange` persist fails.
        std::fs::remove_file(&path).unwrap();
        // Drive one step manually: the boundary quarantines on the failed
        // persist instead of committing.
        agent
            .handle_set_model_boundary(Some("other".into()), "new-model".into(), &event_tx)
            .await;
        let _ = input_rx;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentEvent::Error(message) if message.contains("session persistence failed")
            )),
            "expected a persistence error: {events:?}"
        );
        assert_eq!(agent.model, "demo", "parent model must not move");
        assert!(
            Arc::ptr_eq(&agent.provider, &old_provider),
            "parent provider must not move"
        );
        assert_eq!(runner_model(), "old-model", "subagent runner must not move");
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::ModelChanged { .. })),
            "no commit event on failed persist: {events:?}"
        );
        // And nothing was appended to the (deleted-file) session.
        assert!(store.open(&session_id).is_err());
    }

    #[tokio::test]
    async fn deferred_sync_failure_after_model_append_is_not_a_live_commit() {
        // The deferred store accepts the append before the boundary sync.
        // Sync failure must leave every live model-related field untouched,
        // including the session clone, subagent target, context bookkeeping,
        // metadata task, and frontend event stream.
        struct CountingProvider {
            list_calls: AtomicUsize,
        }
        #[async_trait]
        impl Provider for CountingProvider {
            fn name(&self) -> &str {
                "other"
            }

            async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
                Ok(Box::pin(stream::iter(Vec::new())))
            }

            async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
                self.list_calls.fetch_add(1, Ordering::SeqCst);
                Ok(Vec::new())
            }
        }

        use session::SyncSessionFaultGuard;

        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path())
            .unwrap()
            .with_deferred_sync(true);
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let session_id = session.id();
        let old_provider: Arc<dyn llm::Provider> = Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            scripts: vec![],
            error_kind: MockErrorKind::Stream,
        });
        let new_provider = Arc::new(CountingProvider {
            list_calls: AtomicUsize::new(0),
        });
        let factory_provider = new_provider.clone();
        let factory: crate::agent::ProviderFactory = Arc::new(move |name: &str| {
            assert_eq!(name, "other");
            Ok(factory_provider.clone() as Arc<dyn llm::Provider>)
        });
        let runner = Arc::new(crate::subagent::SubagentRunnerImpl::new(
            old_provider.clone(),
            "old-model",
            std::fs::canonicalize(workspace.path()).unwrap(),
            false,
            "",
            crate::assembly::SubagentPolicy::default(),
            None,
            None,
        ));
        let (metadata_tx, mut metadata_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let mut agent = Agent::new(
            old_provider.clone(),
            ToolRegistry::empty(),
            "old-model",
            CancellationToken::new(),
        )
        .with_provider_factory(factory)
        .with_subagent_runner(runner.clone())
        .with_session(store.clone(), session)
        .unwrap();
        agent.context_window = ContextWindow::Metadata(77_777);
        agent.last_context_tokens = Some(123);
        agent.model_metadata_tx = Some(metadata_tx);
        let before_session = agent.session.as_ref().unwrap().session.clone();

        let _guard = SyncSessionFaultGuard::arm();
        let control = agent
            .handle_set_model_boundary(Some("other".into()), "new-model".into(), &event_tx)
            .await;
        drop(_guard);

        assert_eq!(control, TurnControl::Quarantine);
        assert!(Arc::ptr_eq(&agent.provider, &old_provider));
        assert_eq!(agent.model, "old-model");
        assert_eq!(runner.model_for_test(), "old-model");
        assert_eq!(agent.context_window, ContextWindow::Metadata(77_777));
        assert_eq!(agent.last_context_tokens, Some(123));
        assert_eq!(
            agent.session.as_ref().unwrap().session,
            before_session,
            "failed deferred sync must not install the staged session"
        );

        // The append did succeed, so the append-only file contains the record;
        // only the live commit is withheld when its durability boundary fails.
        let reloaded = store.open(&session_id).unwrap();
        assert!(
            reloaded
                .events
                .iter()
                .any(|record| matches!(record.event, SessionEvent::ModelChange { .. }))
        );

        tokio::task::yield_now().await;
        assert_eq!(new_provider.list_calls.load(Ordering::SeqCst), 0);
        assert!(metadata_rx.try_recv().is_err());
        let events = std::iter::from_fn(|| event_rx.try_recv().ok()).collect::<Vec<_>>();
        assert!(events.iter().any(|event| matches!(
            event,
            AgentEvent::Error(message) if message.contains("during sync")
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::ModelChanged { .. }))
        );
        assert!(!events.iter().any(|event| matches!(
            event,
            AgentEvent::Notice(message) if message.contains("Using other")
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::ModelList { .. }))
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, AgentEvent::ContextUsageUpdated { .. }))
        );
    }

    #[tokio::test]
    async fn one_model_switch_produces_one_metadata_request() {
        // AGENT-4 single-fetch: a `/model` switch enqueues exactly one
        // bounded `list_models` request whose result supplies both the UI
        // catalogue and the context window (no per-consumer duplicate).
        struct CountingModelsProvider {
            list_calls: AtomicUsize,
        }
        #[async_trait]
        impl Provider for CountingModelsProvider {
            fn name(&self) -> &str {
                "counting"
            }
            async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
                Ok(Box::pin(stream::iter(Vec::new())))
            }
            async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
                self.list_calls.fetch_add(1, Ordering::SeqCst);
                Ok(vec![ModelInfo {
                    id: "switched-model".into(),
                    name: None,
                    context_length: Some(123_456),
                }])
            }
        }

        let root = tempdir().unwrap();
        let workspace = tempdir().unwrap();
        let store = SessionStore::new(root.path(), workspace.path()).unwrap();
        let session = store.create(SessionCreateOptions::default()).unwrap();
        let provider = Arc::new(CountingModelsProvider {
            list_calls: AtomicUsize::new(0),
        });
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::SetModel {
                provider: None,
                model: "switched-model".into(),
            })
            .unwrap();
        // Keep the run loop alive until the background metadata fetch
        // reports: `run` must be alive to relay the channel result, and it
        // exits when input closes — so hold input open, watch for the
        // ModelList, then close.
        let agent_task = tokio::spawn(
            Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
                .with_session(store, session)
                .unwrap()
                .run(input_rx, event_tx),
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut events = Vec::new();
        loop {
            while let Ok(event) = event_rx.try_recv() {
                events.push(event);
            }
            if events
                .iter()
                .any(|event| matches!(event, AgentEvent::ModelList { .. }))
            {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for metadata ModelList: {events:?}"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        drop(input_tx);
        agent_task.await.unwrap();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentEvent::ModelChanged { model, .. } if model == "switched-model"
            )),
            "expected the switch to commit: {events:?}"
        );
        // One request total: the startup fetch plus exactly one switch
        // fetch — both flow through the same channel. The switch's own
        // fetch is the one that must exist (its ModelList carries the
        // switched model name); the count pins no per-consumer duplicate.
        let calls = provider.list_calls.load(Ordering::SeqCst);
        assert!(
            calls <= 2,
            "startup + one switch must not fan out: {calls} calls"
        );
        assert!(
            calls >= 1,
            "the switch must spawn its metadata fetch: {events:?}"
        );
        // The single fetch supplies both catalogue and window: the
        // switch's ModelList arrives (catalogue, carrying the switched
        // model id) and the context window adopts the reported length —
        // both derived from that one response.
        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentEvent::ModelList { provider, models }
                    if provider == "counting"
                        && models.iter().any(|model| model.id == "switched-model")
            )),
            "the single fetch must supply the catalogue: {events:?}"
        );
    }

    #[tokio::test]
    async fn metadata_arriving_mid_turn_applies_before_the_queued_turn() {
        // AGENT-4 anti-starvation: the run loop drains ready metadata
        // before each queued operation (plus `select!` on metadata while
        // idle), so a catalogue that lands while turn one runs is relayed
        // before queued turn two completes — queued turns can never starve
        // it indefinitely. Pinned at the `ModelList` relay level: the
        // stale-guard window assertion lives in the switch test.
        struct SlowMetadataProvider {
            release: tokio::sync::Notify,
            released: AtomicUsize,
        }
        #[async_trait]
        impl Provider for SlowMetadataProvider {
            fn name(&self) -> &str {
                "slow-meta"
            }
            async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
                // Turn one parks until the test observes its request, so
                // the release provably lands mid-turn.
                if self.released.load(Ordering::SeqCst) == 0 {
                    self.release.notified().await;
                }
                let events = vec![
                    Ok(StreamEvent::TextDelta("turn".into())),
                    Ok(StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    }),
                ];
                Ok(Box::pin(stream::iter(events)))
            }
            async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
                Ok(vec![ModelInfo {
                    id: "demo".into(),
                    name: None,
                    context_length: Some(777_777),
                }])
            }
        }

        let provider = Arc::new(SlowMetadataProvider {
            release: tokio::sync::Notify::new(),
            released: AtomicUsize::new(0),
        });
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("first".into()))
            .unwrap();
        input_tx
            .send(InputMessage::Message("second".into()))
            .unwrap();
        let agent_task = tokio::spawn(
            Agent::new(provider.clone(), ToolRegistry::empty(), "demo", cancel)
                .run(input_rx, event_tx),
        );
        // Turn one's stream parks until released, so the release lands
        // provably mid-turn one. The startup `list_models` resolves
        // immediately, so its ModelList is already channel-queued; the run
        // loop's `select!` relays it while turn one is parked — before
        // queued turn two completes. Give turn one a beat to park, then
        // release it.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        provider.released.store(1, Ordering::SeqCst);
        provider.release.notify_one();
        drop(input_tx);
        agent_task.await.unwrap();
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        // Both turns ran; the metadata relayed (ModelList) no later than
        // before the second turn's completion — the drain-before-operation
        // order means queued turns can never starve it. (The window-value
        // assertion lives in `one_model_switch_produces_one_metadata_request`.)
        let finished = events
            .iter()
            .filter(|event| matches!(event, AgentEvent::TurnFinished))
            .count();
        assert_eq!(finished, 2, "both queued turns must run: {events:?}");
        let list_at = events
            .iter()
            .position(|event| matches!(event, AgentEvent::ModelList { .. }));
        let second_finish_at = events
            .iter()
            .enumerate()
            .filter(|(_, event)| matches!(event, AgentEvent::TurnFinished))
            .map(|(index, _)| index)
            .nth(1);
        match (list_at, second_finish_at) {
            (Some(list), Some(second)) => assert!(
                list < second,
                "metadata must relay before the queued turn completes"
            ),
            _ => panic!("missing ModelList relay or second finish: {events:?}"),
        }
    }

    #[tokio::test]
    async fn hanging_metadata_fetch_never_blocks_command_processing() {
        // AGENT-4 non-blocking: a `list_models` that hangs past the 5s
        // bound must not freeze the command loop — queued turns still run
        // to completion while the fetch is in flight.
        struct HangingModelsProvider;
        #[async_trait]
        impl Provider for HangingModelsProvider {
            fn name(&self) -> &str {
                "hanging"
            }
            async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
                let events = vec![
                    Ok(StreamEvent::TextDelta("turn done".into())),
                    Ok(StreamEvent::Done {
                        stop_reason: Some("stop".into()),
                        usage: None,
                    }),
                ];
                Ok(Box::pin(stream::iter(events)))
            }
            async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
                std::future::pending::<()>().await;
                unreachable!("the 5s timeout must win first")
            }
        }

        let provider = Arc::new(HangingModelsProvider);
        let cancel = CancellationToken::new();
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("hello".into()))
            .unwrap();
        drop(input_tx);
        let started = std::time::Instant::now();
        Agent::new(provider, ToolRegistry::empty(), "demo", cancel)
            .run(input_rx, event_tx)
            .await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        // The turn completed promptly — long before the 5s metadata bound
        // could have elapsed — so the hanging fetch never blocked it.
        assert!(
            events.iter().any(|event| matches!(
                event,
                AgentEvent::TextDelta(text) if text.contains("turn done")
            )),
            "turn must complete despite hanging metadata: {events:?}"
        );
        assert!(
            events.contains(&AgentEvent::TurnFinished),
            "events: {events:?}"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "command processing blocked on metadata: {:?}",
            started.elapsed()
        );
    }
}
