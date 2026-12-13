//! A direct-crossterm terminal UI for Harness: plain rows committed into the
//! terminal's native scrollback, a small live region at the bottom, and a
//! `›` input line. The host adapts runtime events into this crate's independent
//! protocol, avoiding a library dependency cycle.

mod app;
mod commands;
mod commit;
mod environment;
mod input;
mod paths;
pub mod program_status;
mod render;
mod state;

pub use app::CrossTerm;
pub use state::{ToolRecord, ToolStatus};

/// Messages sent from the terminal UI to the agent. Keeping this protocol in
/// the serde-free TUI crate avoids a dependency cycle while allowing commands
/// to travel through the same queue as ordinary user input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputMessage {
    /// Normal user text for the model.
    Message(String),
    /// Ask a fresh one-shot question without adding it to conversation history.
    Ask { question: String },
    /// Turn-local interrupt.
    Interrupt,
    /// Start and persist a new conversation without deleting the old one.
    NewConversation,
    /// Load a session by ID, unique prefix, `latest`, or path.
    LoadSession { selector: String },
    /// Ask the agent to list sessions for the current workspace.
    ListSessions,
    /// Export the current session to JSONL. `None` means the current directory
    /// and a generated filename.
    ExportSession { destination: Option<String> },
    /// Compact session context with model assistance and a local fallback.
    CompactSession,
    /// Switch model, and provider when `provider` is present.
    SetModel {
        provider: Option<String>,
        model: String,
    },
    /// Set reasoning effort for subsequent requests.
    SetReasoning { level: String },
    /// Arm or cancel the prewalk handoff and set its preference.
    SetPrewalk { enabled: bool },
    /// Set the prewalk target, and provider when `provider` is present.
    SetPrewalkModel {
        provider: Option<String>,
        model: String,
    },
    /// Set the prewalk target reasoning; `None` keeps the active level.
    SetPrewalkReasoning { level: Option<String> },
    /// Ask the agent to fetch a provider's model list for completion.
    ListModels { provider: String },
    /// Start a turn from a discovered skill's instructions.
    InvokeSkill { name: String },
    /// Ask the active provider for current subscription allowance usage.
    SubscriptionUsage,
    /// Ask the agent for the discovered-skill view (see [`UiEvent::SkillsLoaded`]).
    ListSkills,
    /// Re-read configuration and apply provider, model, and reasoning.
    Reload,
}

/// What a [`UiEvent::PrewalkChanged`] reports, for its confirmation notice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrewalkChange {
    /// Startup or a session boundary changed the live arm state.
    Session,
    /// `/prewalk on|off` was applied.
    Enabled,
    /// `/prewalk-model` was applied.
    Target,
    /// `/prewalk-reasoning` was applied.
    Reasoning,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelEntry {
    pub id: String,
    pub name: Option<String>,
    pub context_length: Option<u64>,
}

/// A skill as seen by the UI: name plus a short description. The TUI never
/// touches the filesystem or the frontmatter parser; main passes this list
/// straight from the discovered [`tools::skills`] catalog at startup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
}

/// A project-context file (AGENTS.md / CLAUDE.md) injected into the system
/// prompt. Only the display path is needed; the TUI shows which files are
/// loaded, not their contents.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextFileEntry {
    /// Display path with `$HOME` abbreviated to `~` where applicable.
    pub path: String,
}

/// Startup catalogues displayed in the launch header and used for completion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StartupEntries {
    /// Discovered skills available for invocation and completion.
    pub skills: Vec<SkillEntry>,
    /// Project instruction files loaded into agent context.
    pub context_files: Vec<ContextFileEntry>,
    /// Configured MCP server names.
    pub mcp_servers: Vec<String>,
    /// Header text about a workspace `.harness/config.toml`, when one exists.
    pub workspace_config: Option<String>,
    /// Optional non-blocking GitHub release update notice.
    pub update_notice: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionSnapshotEntry {
    User {
        text: String,
    },
    Assistant {
        markdown: String,
        reasoning: String,
    },
    Tool {
        name: String,
        summary: String,
        ok: bool,
        duration_ms: u64,
        output: String,
        error: Option<String>,
    },
}

/// Provider-neutral subscription usage rendered by `/usage`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubscriptionUsage {
    /// Provider plan name, when available.
    pub plan: Option<String>,
    /// Independently resetting allowance windows.
    pub windows: Vec<SubscriptionUsageWindow>,
}

/// One display-ready subscription allowance window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubscriptionUsageWindow {
    /// Human-readable window name.
    pub label: String,
    /// Percentage of the allowance consumed.
    pub used_percent: u16,
    /// Provider status, when available.
    pub status: Option<String>,
    /// Provider-formatted absolute reset time.
    pub resets_at: Option<String>,
    /// Seconds until reset, when available.
    pub resets_after_seconds: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UiEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallStarted {
        /// Stable harness call id; the key that correlates start/finish of
        /// concurrent calls in the keyed running-tool state.
        call_id: String,
        name: String,
        summary: String,
    },
    ToolCallFinished {
        call_id: String,
        name: String,
        summary: String,
        ok: bool,
        duration_ms: u64,
        /// Tool output is retained for optional expansion.
        output: String,
        /// Full error text. The compact renderer displays only a small preview.
        error: Option<String>,
    },
    Retrying {
        attempt: u32,
        message: String,
    },
    TurnFinished,
    /// An isolated ask request has started, including one from queued input.
    AskStarted,
    /// Completed isolated answer; it is displayed but is not conversation history.
    AskAnswer(String),
    /// A foreground command is executing, even if it was queued during a turn.
    OperationStarted {
        label: String,
    },
    /// A host-visible non-turn operation returned to the input loop.
    OperationFinished,
    /// A background lookup started, independently of the active model turn.
    BackgroundOperationStarted {
        id: u64,
        label: String,
    },
    /// Remove only the matching lookup and display any failure.
    BackgroundOperationFinished {
        id: u64,
        error: Option<String>,
    },
    Error(String),
    /// Informational command feedback committed to the retained transcript.
    Notice(String),
    /// Confirmed provider/model labels for the metadata line.
    ModelChanged {
        provider: String,
        model: String,
    },
    /// Confirmed portable reasoning policy.
    ReasoningChanged {
        level: String,
    },
    /// Reasoning levels the active model offers, weakest first; `None` when
    /// the provider cannot tell. `/reasoning` completion offers only these
    /// (plus `auto` and `off`).
    ReasoningOptions {
        levels: Option<Vec<String>>,
    },
    /// A `/reload` finished. Unlike `ModelChanged`, one notice reports the
    /// active selections and any `notice` detail from the host.
    Reloaded {
        provider: String,
        model: String,
        reasoning: String,
        notice: Option<String>,
        workspace_config: Option<String>,
        /// Project-instruction files now loaded (display paths).
        context_files: Vec<String>,
        /// Configured MCP server names.
        mcp_servers: Vec<String>,
        /// Skills now available.
        skills: Vec<SkillEntry>,
    },
    /// Prewalk arm state and `[<provider>:]<model>` target.
    PrewalkChanged {
        armed: bool,
        target: Option<String>,
        /// Target reasoning; `None` keeps the active level.
        reasoning: Option<String>,
        change: PrewalkChange,
    },
    /// Prewalk switched the active model, and reasoning when present; this
    /// also consumes the arm.
    PrewalkHandoff {
        provider: String,
        model: String,
        reasoning: Option<String>,
    },
    /// Prewalk returned to the planning model, and reasoning when present.
    PrewalkRestored {
        provider: String,
        model: String,
        reasoning: Option<String>,
    },
    /// Cached completion models for a provider.
    ModelList {
        provider: String,
        models: Vec<ModelEntry>,
    },
    SessionChanged {
        id: String,
        title: Option<String>,
        loaded: bool,
    },
    /// The session received its first title. The terminal UI does not show it.
    SessionTitleChanged {
        title: String,
    },
    SessionSnapshot {
        entries: Vec<SessionSnapshotEntry>,
    },
    SessionList {
        sessions: Vec<SessionListEntry>,
    },
    SessionExported {
        path: String,
    },
    /// The full discovered-skill view for `/skills`, delivered once per
    /// request. Includes diagnostics so broken skills surface to the user;
    /// they are never placed in the model prompt.
    SkillsLoaded {
        skills: Vec<SkillEntry>,
        diagnostics: Vec<String>,
        /// True when no skills were discovered at all.
        empty: bool,
    },
    UsageUpdated {
        input_tokens: u64,
        output_tokens: u64,
        cached_tokens: u64,
        reasoning_tokens: u64,
        cost: String,
    },
    /// Current context occupation and the effective configured/model window.
    ContextUsageUpdated {
        used_tokens: u64,
        max_tokens: u64,
    },
    /// Current allowance returned by the active subscription provider.
    SubscriptionUsageLoaded {
        provider: String,
        usage: SubscriptionUsage,
    },
    CompactionFinished {
        compacted_through: u64,
        summary_bytes: usize,
        auto: bool,
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionListEntry {
    pub id: String,
    pub short_id: String,
    pub title: Option<String>,
    pub updated_at: String,
    pub workspace: String,
    pub provider: Option<String>,
    pub model: Option<String>,
}
