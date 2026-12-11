//! The `subagent` tool: delegates a self-contained task to a nested agent
//! loop and returns its final report.
//!
//! This module only defines the *tool surface* (spec, prompt metadata,
//! concurrency class). The actual runner lives behind [`SubagentRunner`] and
//! is injected by the host — `crates/tools` deliberately cannot depend on the
//! agent loop, mirroring how `ReadTool` receives its allowlist instead of
//! discovering skills itself. A registry without an injected runner still
//! advertises nothing: the tool is only registered when a runner exists, so
//! the model never sees a `subagent` schema it cannot call.

use super::{Concurrency, Tool, ToolOutput, ToolPrompt, ToolSpec};
use async_trait::async_trait;
use llm::ToolDefinition;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

/// Name under which the subagent tool registers.
pub const SUBAGENT_TOOL_NAME: &str = "subagent";

/// Which capability set one delegation asks for. The mode decides both the
/// child's tool set and the scheduler class: read-only children inspect and
/// report (and fan out concurrently), workspace children get the normal tool
/// set but serialize with other mutating work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubagentMode {
    /// Inspect-and-report only. The child registry exposes no mutating tools
    /// and no shell; adjacent read-only delegations run concurrently.
    ReadOnly,
    /// The normal built-in tool set including edit/write/bash. Because these
    /// children may mutate the shared workspace, each runs exclusively.
    Workspace,
}

impl SubagentMode {
    /// Strict parsing of the optional `mode` argument. Missing defaults to
    /// [`SubagentMode::ReadOnly`] (conservative compatibility: existing
    /// callers keep the parallel, non-mutating behavior); anything present
    /// must match exactly, so empty strings and typos fail closed at the call
    /// site.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value {
            None => Ok(Self::ReadOnly),
            Some("read_only") => Ok(Self::ReadOnly),
            Some("workspace") => Ok(Self::Workspace),
            Some(other) => Err(format!(
                "unknown subagent mode `{other}`: expected \"read_only\" or \"workspace\""
            )),
        }
    }

    /// Canonical wire spelling, also used in logs and titles.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::Workspace => "workspace",
        }
    }
}

/// One validated delegation, as handed to a [`SubagentRunner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubagentRequest<'a> {
    /// One-line display label (already trimmed, never empty).
    pub description: &'a str,
    /// Complete task instructions (already trimmed, never empty).
    pub prompt: &'a str,
    /// Capability set, which also decided the scheduler class.
    pub mode: SubagentMode,
    /// Requested model as `[<provider>:]<model or family>`; `None` uses the
    /// runner's default. The runner resolves it and must refuse an
    /// ambiguous request instead of guessing.
    pub model: Option<&'a str>,
}

/// Spawns and drives a nested agent loop for one delegated task. Implemented
/// by the agent crate; kept here as a trait so the tool crate stays
/// dependency-free.
#[async_trait]
pub trait SubagentRunner: Send + Sync {
    /// Run one subagent to completion with a fresh context seeded only by
    /// `request.prompt`. `request.mode` selects the child's capability set
    /// (and thereby its scheduler class). Returns the subagent's final report
    /// text on success, or a human-readable error message (the caller turns
    /// it into an errored tool result).
    ///
    /// Implementations must treat `cancel` as authoritative: cancellation
    /// should stop the nested loop promptly and return an error mentioning
    /// it, so the parent's interrupt path synthesizes its usual cancelled
    /// tool result.
    async fn run(
        &self,
        request: SubagentRequest<'_>,
        cancel: CancellationToken,
    ) -> Result<String, String>;
}

/// The raw arguments of one call. Shared by `execute`, `concurrency`, and
/// `call_summary` so previews, scheduling, and execution never diverge on
/// what a call means. Malformed `mode`/`model` values are kept as errors so
/// scheduling can fail closed and execution can report them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SubagentArgs<'a> {
    pub description: Option<&'a str>,
    pub prompt: Option<&'a str>,
    pub mode: Result<SubagentMode, String>,
    pub model: Result<Option<&'a str>, String>,
}

pub(crate) fn parse_args(args: &Value) -> Result<SubagentArgs<'_>, String> {
    let object = args.as_object().ok_or("arguments must be an object")?;
    if let Some(unknown) = object
        .keys()
        .find(|key| !matches!(key.as_str(), "description" | "prompt" | "mode" | "model"))
    {
        return Err(format!("unknown subagent argument `{unknown}`"));
    }
    let description = object.get("description").and_then(Value::as_str);
    let prompt = object.get("prompt").and_then(Value::as_str);
    // A present-but-non-string mode is malformed (not merely absent): it
    // must fail closed rather than silently default.
    let mode = match object.get("mode") {
        None => Ok(SubagentMode::ReadOnly),
        Some(Value::String(raw)) => SubagentMode::parse(Some(raw)),
        Some(_) => Err("subagent `mode` must be a string".to_owned()),
    };
    // Likewise a non-string or blank model must not silently fall back to
    // the default model: the user asked for a specific one.
    let model = match object.get("model") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) if !raw.trim().is_empty() => Ok(Some(raw.trim())),
        Some(Value::String(_)) => Err("subagent `model` must not be blank".to_owned()),
        Some(_) => Err("subagent `model` must be a string".to_owned()),
    };
    Ok(SubagentArgs {
        description,
        prompt,
        mode,
        model,
    })
}

/// Build the concise preview used before/while a subagent runs: the
/// description when present, else a capped first line of the prompt.
pub(crate) fn preview(description: Option<&str>, prompt: Option<&str>) -> String {
    if let Some(description) = description.map(str::trim).filter(|d| !d.is_empty()) {
        return description.to_owned();
    }
    prompt_preview(prompt)
}

/// [`preview`] plus the requested model, so a fan-out of the same task to
/// different models stays distinguishable in the UI.
pub(crate) fn preview_with_model(args: &SubagentArgs<'_>) -> String {
    let preview = preview(args.description, args.prompt);
    match &args.model {
        Ok(Some(model)) => format!("{preview} ({model})"),
        _ => preview,
    }
}

fn prompt_preview(prompt: Option<&str>) -> String {
    const MAX_CHARS: usize = 80;
    let Some(prompt) = prompt.map(str::trim).filter(|p| !p.is_empty()) else {
        return "subagent".to_owned();
    };
    let line = prompt.lines().next().unwrap_or(prompt);
    let mut out: String = line.chars().take(MAX_CHARS).collect();
    if line.chars().count() > MAX_CHARS {
        out.push('…');
    }
    out
}

/// The `subagent` tool. Wraps an injected [`SubagentRunner`]; classification
/// is argument-sensitive: `read_only` (the default) fans out concurrently,
/// `workspace` serializes because it may mutate the shared workspace, and a
/// malformed mode fails closed as exclusive (execute then reports the
/// validation error).
pub struct SubagentTool {
    runner: std::sync::Arc<dyn SubagentRunner>,
}

impl SubagentTool {
    pub fn new(runner: std::sync::Arc<dyn SubagentRunner>) -> Self {
        Self { runner }
    }
}

#[async_trait]
impl Tool for SubagentTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            definition: ToolDefinition {
                name: SUBAGENT_TOOL_NAME.to_owned(),
                description: "Delegate a self-contained task to a fresh subagent that works \
                              autonomously with its own tools and context window, then returns \
                              its final report. Use for broad, parallelizable work across \
                              independent scopes (per-crate sweeps, multi-file research) or to \
                              isolate a large exploratory detour from this conversation. The \
                              subagent cannot see your context and re-reads everything it needs, \
                              so do not delegate work you can finish in one or two direct tool \
                              calls or that covers files already in your context."
                    .to_owned(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "description": {
                            "type": "string",
                            "description": "One-line label for the task (shown in the UI and session list), e.g. \"audit crates/tui error paths\"."
                        },
                        "prompt": {
                            "type": "string",
                            "description": "Complete, self-contained instructions for the task. The subagent starts with an empty context and cannot see this conversation, so include every path, constraint, and expected outcome it needs."
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["read_only", "workspace"],
                            "description": "Capability set for this delegation; defaults to read_only. read_only subagents can inspect the repo and report but cannot modify files or run arbitrary commands — they run CONCURRENTLY, so batch independent ones in one response. workspace subagents have the normal tool set including edit/write/bash but run ONE AT A TIME (serialized), so reserve them for delegations that genuinely need to modify or execute."
                        },
                        "model": {
                            "type": "string",
                            "description": "Model to run this subagent on, only when the user asked for one: `[<provider>:]<model>`. A family name such as \"opus\" or \"deepseek\" picks its newest version; an exact id is used as-is. Omit to use the default subagent model. An ambiguous name fails with the candidates: then ask the user which one they meant instead of picking one yourself."
                        }
                    },
                    "required": ["description", "prompt"],
                    "additionalProperties": false
                }),
            },
            prompt: ToolPrompt::new(
                "Delegate a self-contained task",
                vec![
                    "Delegated prompts must include all relevant context, paths, constraints, and the expected result.",
                    "Prefer read_only subagents for independent breadth; use workspace only for delegated commands or mutations.",
                    "Do not delegate what one or two direct calls can do or files already in your context; the parent waits while a subagent re-reads them.",
                    "Set a subagent `model` only when the user names one; \"spin up 3 deepseeks\" means three subagent calls with model \"deepseek\" in one response.",
                    "If a subagent model is ambiguous or unknown, ask the user which one they meant; never substitute another model.",
                ],
            ),
        }
    }

    /// Argument-sensitive scheduling: read-only delegations fan out;
    /// workspace delegations (and malformed modes) serialize. A malformed
    /// mode classifies as Exclusive so an invalid call can never join a
    /// concurrent batch; `execute` turns it into an errored result.
    fn concurrency(&self, args: &Value) -> Concurrency {
        // Anything `execute` would reject (unknown keys, non-object args,
        // a malformed model) must not join a concurrent batch.
        if !parse_args(args).is_ok_and(|parsed| parsed.model.is_ok()) {
            return Concurrency::Exclusive;
        }
        match args.get("mode") {
            None => Concurrency::Parallel,
            Some(Value::String(raw)) => match SubagentMode::parse(Some(raw)) {
                Ok(SubagentMode::ReadOnly) => Concurrency::Parallel,
                Ok(SubagentMode::Workspace) | Err(_) => Concurrency::Exclusive,
            },
            // Malformed (non-string) mode fails closed.
            Some(_) => Concurrency::Exclusive,
        }
    }

    async fn execute(&self, args: Value, cancel: CancellationToken) -> ToolOutput {
        let invalid = |content: String| ToolOutput {
            content,
            is_error: true,
            summary: SUBAGENT_TOOL_NAME.to_owned(),
            images: Vec::new(),
        };
        let parsed = match parse_args(&args) {
            Ok(parsed) => parsed,
            Err(message) => return invalid(message),
        };
        // A malformed mode or model failed closed at classification time;
        // here it becomes an explicit validation error instead of running.
        let mode = match parsed.mode.clone() {
            Ok(mode) => mode,
            Err(message) => return invalid(message),
        };
        let model = match parsed.model.clone() {
            Ok(model) => model,
            Err(message) => return invalid(message),
        };
        let description = parsed.description;
        let Some(prompt) = parsed.prompt.map(str::trim).filter(|p| !p.is_empty()) else {
            return ToolOutput {
                content: "`prompt` must be a non-empty string".to_owned(),
                is_error: true,
                summary: SUBAGENT_TOOL_NAME.to_owned(),
                images: Vec::new(),
            };
        };
        let label = preview(description, Some(prompt));
        let summary = preview_with_model(&parsed);
        // The description is display metadata; trim it defensively so odd
        // model output cannot smuggle newlines into titles/previews.
        let description = description
            .map(str::trim)
            .filter(|d| !d.is_empty())
            .unwrap_or(label.trim_end_matches('…'))
            .to_owned();
        let request = SubagentRequest {
            description: &description,
            prompt,
            mode,
            model,
        };
        match self.runner.run(request, cancel).await {
            Ok(report) => ToolOutput {
                content: report,
                is_error: false,
                summary,
                images: Vec::new(),
            },
            Err(error) => ToolOutput {
                content: format!("subagent failed: {error}"),
                is_error: true,
                summary,
                images: Vec::new(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Recorded call: description, prompt, mode, model.
    type RecordedCall = (String, String, SubagentMode, Option<String>);

    #[derive(Default)]
    struct RecordingRunner {
        calls: Mutex<Vec<RecordedCall>>,
        reply: Mutex<Option<Result<String, String>>>,
    }

    #[async_trait]
    impl SubagentRunner for RecordingRunner {
        async fn run(
            &self,
            request: SubagentRequest<'_>,
            cancel: CancellationToken,
        ) -> Result<String, String> {
            let _ = cancel;
            self.calls.lock().unwrap().push((
                request.description.to_owned(),
                request.prompt.to_owned(),
                request.mode,
                request.model.map(str::to_owned),
            ));
            self.reply
                .lock()
                .unwrap()
                .clone()
                .unwrap_or_else(|| Ok("report body".to_owned()))
        }
    }

    fn tool() -> SubagentTool {
        SubagentTool::new(std::sync::Arc::new(RecordingRunner::default()))
    }

    #[test]
    fn spec_has_schema_prompt_and_mode_sensitive_class() {
        let spec = tool().spec();
        assert_eq!(spec.definition.name, "subagent");
        assert_eq!(
            spec.definition.parameters["required"],
            json!(["description", "prompt"])
        );
        // The schema advertises both modes and documents the default.
        assert_eq!(
            spec.definition.parameters["properties"]["mode"]["enum"],
            json!(["read_only", "workspace"])
        );
        assert!(
            spec.definition.parameters["properties"]["mode"]["description"]
                .as_str()
                .unwrap()
                .contains("defaults to read_only")
        );
        assert!(!spec.prompt.guidelines.is_empty());
        assert!(spec.prompt.snippet.is_some());
        // Missing mode defaults to read_only → parallel; workspace and any
        // malformed mode fail closed to exclusive.
        assert_eq!(tool().concurrency(&json!({})), Concurrency::Parallel);
        assert_eq!(
            tool().concurrency(&json!({"mode": "read_only"})),
            Concurrency::Parallel
        );
        assert_eq!(
            tool().concurrency(&json!({"mode": "workspace"})),
            Concurrency::Exclusive
        );
        assert_eq!(
            tool().concurrency(&json!({"mode": "sudo"})),
            Concurrency::Exclusive
        );
        assert_eq!(
            tool().concurrency(&json!({"mode": 3})),
            Concurrency::Exclusive
        );
        assert_eq!(
            tool().concurrency(&json!({"prompt": "p", "bogus": 1})),
            Concurrency::Exclusive
        );
    }

    #[test]
    fn mode_parses_strictly_and_defaults_to_read_only() {
        assert_eq!(SubagentMode::parse(None), Ok(SubagentMode::ReadOnly));
        assert!(SubagentMode::parse(Some("")).is_err());
        assert_eq!(
            SubagentMode::parse(Some("read_only")),
            Ok(SubagentMode::ReadOnly)
        );
        assert_eq!(
            SubagentMode::parse(Some("workspace")),
            Ok(SubagentMode::Workspace)
        );
        assert!(SubagentMode::parse(Some("Workspace")).is_err());
        assert!(SubagentMode::parse(Some("readonly")).is_err());
    }

    #[tokio::test]
    async fn executes_runner_and_returns_report() {
        let tool = tool();
        let output = tool
            .execute(
                json!({"description": "audit tui", "prompt": "scan crates/tui"}),
                CancellationToken::new(),
            )
            .await;
        assert!(!output.is_error);
        assert_eq!(output.content, "report body");
        assert_eq!(output.summary, "audit tui");
    }

    #[tokio::test]
    async fn missing_or_empty_prompt_is_an_errored_result() {
        let tool = tool();
        for args in [json!({}), json!({"prompt": ""}), json!({"prompt": 3})] {
            let output = tool.execute(args, CancellationToken::new()).await;
            assert!(output.is_error, "{output:?}");
        }
    }

    #[tokio::test]
    async fn runner_errors_surface_as_errored_results() {
        let runner = RecordingRunner::default();
        *runner.reply.lock().unwrap() = Some(Err("provider down".to_owned()));
        let tool = SubagentTool::new(std::sync::Arc::new(runner));
        let output = tool
            .execute(
                json!({"description": "x", "prompt": "y"}),
                CancellationToken::new(),
            )
            .await;
        assert!(output.is_error);
        assert!(output.content.contains("provider down"));
    }

    #[tokio::test]
    async fn unknown_mode_errors_without_running_the_runner() {
        let runner = std::sync::Arc::new(RecordingRunner::default());
        let tool = SubagentTool::new(runner.clone());
        let output = tool
            .execute(
                json!({"description": "x", "prompt": "y", "mode": "sudo"}),
                CancellationToken::new(),
            )
            .await;
        assert!(output.is_error);
        assert!(output.content.contains("unknown subagent mode"));
        assert!(runner.calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn mode_is_forwarded_to_the_runner() {
        let runner = std::sync::Arc::new(RecordingRunner::default());
        let tool = SubagentTool::new(runner.clone());
        tool.execute(
            json!({"description": "d", "prompt": "p", "mode": "workspace"}),
            CancellationToken::new(),
        )
        .await;
        assert_eq!(runner.calls.lock().unwrap()[0].2, SubagentMode::Workspace);
    }

    #[tokio::test]
    async fn model_is_trimmed_forwarded_and_shown_in_the_summary() {
        let runner = std::sync::Arc::new(RecordingRunner::default());
        let tool = SubagentTool::new(runner.clone());
        let output = tool
            .execute(
                json!({"description": "d", "prompt": "p", "model": " opencode-go:deepseek "}),
                CancellationToken::new(),
            )
            .await;
        assert!(!output.is_error, "{output:?}");
        assert_eq!(output.summary, "d (opencode-go:deepseek)");
        assert_eq!(
            runner.calls.lock().unwrap()[0].3.as_deref(),
            Some("opencode-go:deepseek")
        );
        // An absent or null model means the runner's default.
        for args in [
            json!({"description": "d", "prompt": "p"}),
            json!({"description": "d", "prompt": "p", "model": null}),
        ] {
            tool.execute(args, CancellationToken::new()).await;
        }
        let calls = runner.calls.lock().unwrap();
        assert_eq!(calls[1].3, None);
        assert_eq!(calls[2].3, None);
    }

    #[tokio::test]
    async fn malformed_models_fail_closed_without_running() {
        let runner = std::sync::Arc::new(RecordingRunner::default());
        let tool = SubagentTool::new(runner.clone());
        for model in [json!(""), json!("   "), json!(4), json!(["opus"])] {
            let args = json!({"description": "d", "prompt": "p", "model": model});
            assert_eq!(tool.concurrency(&args), Concurrency::Exclusive);
            let output = tool.execute(args, CancellationToken::new()).await;
            assert!(output.is_error);
            assert!(output.content.contains("`model`"), "{}", output.content);
        }
        assert!(runner.calls.lock().unwrap().is_empty());
        // A valid model keeps read-only delegations concurrent.
        assert_eq!(
            tool.concurrency(&json!({"prompt": "p", "model": "opus"})),
            Concurrency::Parallel
        );
    }

    #[test]
    fn preview_prefers_description_over_prompt() {
        assert_eq!(
            preview(Some("label"), Some("long prompt")),
            "label".to_owned()
        );
        let long = preview(None, Some(&"x".repeat(120)));
        assert_eq!(long.chars().count(), 81);
        assert!(long.ends_with('…'));
        assert_eq!(preview(None, None), "subagent");
    }

    #[test]
    fn call_summary_uses_description() {
        assert_eq!(
            super::super::call_summary(
                "subagent",
                &json!({"description": "audit llm", "prompt": "go"})
            ),
            "subagent: audit llm"
        );
    }
}
