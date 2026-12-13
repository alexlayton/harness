//! Headless / non-interactive runtime: `harness prompt "…"`.
//!
//! This is an alternative *frontend* that drives the exact same
//! [`agent::Agent`] stack the TUI uses.  One prompt is ingested
//! (positional argument, or stdin when no positional is given), the agent runs
//! to completion, the model's answer is written to stdout, and the process
//! exits.  All progress chatter is optional and goes to stderr behind `-v`;
//! stdout carries only the answer.

use crate::config::{Config, PromptArgs, provider_factory};
#[cfg(test)]
use crate::context::project_context_for;
use crate::turn_output::TurnOutputReducer;
use agent::assembly::AgentBuilder;
use agent::{AgentEvent, InputMessage, StreamRecovery};
use anyhow::{Context, Result, anyhow};
use llm::Provider;
use session::{SessionCreateOptions, SessionStore};
use std::io::{IsTerminal, Read, Write};
use std::process::ExitCode;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tools::ToolRegistry;

/// Resolve the one-shot prompt for the `prompt` command.
///
/// A positional prompt wins over stdin; absent a positional, a pipe (non-tty
/// stdin) is read in full; a tty with no positional is an error.
pub fn resolve_prompt(args: &PromptArgs) -> Result<String> {
    resolve_prompt_with(
        args,
        || std::io::stdin().is_terminal(),
        || {
            let mut buffer = String::new();
            std::io::stdin()
                .read_to_string(&mut buffer)
                .context("read prompt from stdin")?;
            Ok(buffer)
        },
    )
}

/// Testable core of [`resolve_prompt`]: the tty probe and the stdin read are
/// injected so unit tests need neither a real terminal nor a real pipe.
fn resolve_prompt_with(
    args: &PromptArgs,
    stdin_is_tty: impl FnOnce() -> bool,
    read_stdin: impl FnOnce() -> Result<String>,
) -> Result<String> {
    let prompt = if !args.prompt.is_empty() {
        args.prompt.join(" ").trim().to_owned()
    } else {
        if stdin_is_tty() {
            return Err(anyhow!(
                "no prompt: pass a prompt argument or pipe one on stdin"
            ));
        }
        read_stdin()?.trim().to_owned()
    };
    if prompt.is_empty() {
        return Err(anyhow!("prompt cannot be blank"));
    }
    Ok(prompt)
}

/// Install a SIGINT handler that cancels the agent's application token.  The
/// agent already selects on that token throughout `run`/`run_turn`, persists
/// `TurnCancelled`, and returns cleanly, so no new cancellation logic lives
/// here.
fn cancel_on_sigint(cancel: CancellationToken) {
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel.cancel();
        }
    });
}

/// Observe runtime lifecycle without adding any output to stdout or stderr.
fn observe_herdr_tui_events(
    mut input: mpsc::UnboundedReceiver<AgentEvent>,
    reporter: crate::herdr_tui::Reporter,
    options: crate::herdr_tui::ResumeOptions,
) -> mpsc::UnboundedReceiver<AgentEvent> {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let mut options = options;
        while let Some(event) = input.recv().await {
            reporter.observe(&event, &mut options);
            if tx.send(event).is_err() {
                break;
            }
        }
    });
    rx
}

/// OSC 7501 status shared between the event observer and the lifecycle code.
type SharedStatus = Arc<std::sync::Mutex<tui::program_status::Tracker>>;

/// Write a program-status report to stderr. Stdout carries only the answer,
/// and the caller enables reports only when stderr is a terminal.
fn write_status_report(report: Option<String>) {
    if let Some(report) = report {
        let mut stderr = std::io::stderr();
        let _ = stderr.write_all(report.as_bytes());
        let _ = stderr.flush();
    }
}

/// Track the turn for OSC 7501 without adding output. Reports are written
/// only at the start and end of the run, so nothing interleaves with `-v`
/// output.
fn observe_program_status(
    mut input: mpsc::UnboundedReceiver<AgentEvent>,
    status: SharedStatus,
) -> mpsc::UnboundedReceiver<AgentEvent> {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        while let Some(event) = input.recv().await {
            if let Ok(mut status) = status.lock() {
                match &event {
                    AgentEvent::TextDelta(_) => status.progress(),
                    AgentEvent::ReasoningDelta(_)
                    | AgentEvent::ToolCallStarted { .. }
                    | AgentEvent::Retrying { .. } => status.start_work(),
                    AgentEvent::Error(message) => status.fail(message),
                    AgentEvent::SessionChanged { title, .. } => {
                        status.set_title(title.as_deref());
                    }
                    AgentEvent::SessionTitleChanged { title } => status.set_title(Some(title)),
                    _ => {}
                }
            }
            if tx.send(event).is_err() {
                break;
            }
        }
    });
    rx
}

/// Headless event driver variant that knows the application cancellation
/// token, allowing it to discard a cancelled round's buffered prose.
async fn drive_headless_events_with_cancel(
    event_rx: mpsc::UnboundedReceiver<AgentEvent>,
    verbose: bool,
    cancellation: Option<&CancellationToken>,
) -> (ExitCode, bool) {
    let mut stdout = std::io::BufWriter::new(std::io::stdout());
    let mut stderr = std::io::stderr();
    let result =
        drive_headless_events_core(event_rx, verbose, &mut stdout, &mut stderr, cancellation).await;
    if stdout.flush().is_err() {
        return (
            ExitCode::from(1),
            cancellation.is_some_and(|c| c.is_cancelled()),
        );
    }
    // Without a finished turn there is no answer to protect, so a
    // cancellation observed now is the reason the run stopped.
    result.unwrap_or_else(|_| {
        (
            ExitCode::from(1),
            cancellation.is_some_and(|c| c.is_cancelled()),
        )
    })
}

/// Writer-injectable core of the headless event driver so tests can assert the
/// stdout/stderr split without touching the process streams.
#[cfg(test)]
async fn drive_headless_events_into(
    event_rx: mpsc::UnboundedReceiver<AgentEvent>,
    verbose: bool,
    stdout: &mut (impl Write + Unpin),
    stderr: &mut (impl Write + Unpin),
    cancellation: Option<&CancellationToken>,
) -> Result<ExitCode> {
    drive_headless_events_core(event_rx, verbose, stdout, stderr, cancellation)
        .await
        .map(|(code, _)| code)
}

/// Returns the exit code and whether the turn ended while cancelled.
async fn drive_headless_events_core(
    mut event_rx: mpsc::UnboundedReceiver<AgentEvent>,
    verbose: bool,
    stdout: &mut (impl Write + Unpin),
    stderr: &mut (impl Write + Unpin),
    cancellation: Option<&CancellationToken>,
) -> Result<(ExitCode, bool)> {
    // Text is held until the model round is known to be text-only. Prose
    // emitted before a tool call is an intermediate thought, not the answer a
    // shell pipeline should consume. Stdout therefore never streams: the
    // answer is written and flushed once, when the turn finishes.
    // `TurnOutputReducer` owns that policy (shared with the SDK and ACP).
    let mut turn = TurnOutputReducer::default();
    let mut reasoning_open = false;
    let mut interrupted = false;

    while let Some(event) = event_rx.recv().await {
        // A genuine recovery (text or a new tool call) clears a prior error;
        // metadata, retries, and lifecycle events do not.
        let intermediate = turn.observe(&event);
        match &event {
            AgentEvent::TextDelta(_) => {}
            AgentEvent::ReasoningDelta(delta) => {
                if verbose {
                    write!(stderr, "{delta}")?;
                    reasoning_open = true;
                }
            }
            AgentEvent::ToolCallStarted { summary, .. } => {
                if let Some(text) = intermediate
                    && verbose
                {
                    writeln!(stderr, "intermediate: {text}")?;
                }
                if reasoning_open {
                    writeln!(stderr)?;
                    reasoning_open = false;
                }
                if verbose {
                    writeln!(stderr, "▸ {summary}")?;
                }
            }
            AgentEvent::ToolCallFinished {
                summary,
                ok,
                duration_ms,
                output,
                error,
                ..
            } => {
                if verbose {
                    let mark = if *ok { "✓" } else { "✗" };
                    writeln!(stderr, "{mark} {summary} ({duration_ms}ms)")?;
                    if let Some(error) = error {
                        writeln!(stderr, "{error}")?;
                    } else if !output.is_empty() {
                        writeln!(stderr, "{output}")?;
                    }
                }
            }
            AgentEvent::Retrying { attempt, message } => {
                if verbose {
                    writeln!(stderr, "retry #{attempt}: {message}")?;
                }
            }
            AgentEvent::SessionExported { path } => {
                if verbose {
                    writeln!(stderr, "Exported session to {path}")?;
                }
            }
            AgentEvent::OperationStarted { label }
            | AgentEvent::BackgroundOperationStarted { label, .. } => {
                if verbose {
                    writeln!(stderr, "{label}")?;
                }
            }
            AgentEvent::BackgroundOperationFinished { error, .. } => {
                if let Some(error) = error {
                    writeln!(stderr, "error: {error}")?;
                }
            }
            AgentEvent::Notice(message) => {
                if verbose {
                    writeln!(stderr, "{message}")?;
                }
            }
            AgentEvent::Error(message) => {
                writeln!(stderr, "error: {message}")?;
            }
            AgentEvent::UsageUpdated {
                input_tokens,
                output_tokens,
                cached_tokens,
                reasoning_tokens,
                cost,
            } => {
                if verbose {
                    writeln!(
                        stderr,
                        "tokens {input_tokens}/{output_tokens} (cached {cached_tokens}, \
                         reasoning {reasoning_tokens}) · ${cost}"
                    )?;
                }
            }
            AgentEvent::SubscriptionUsageLoaded { provider, usage } => {
                if verbose {
                    let plan = usage
                        .plan
                        .as_deref()
                        .map(|plan| format!(" · {plan}"))
                        .unwrap_or_default();
                    writeln!(stderr, "{provider} subscription usage{plan}")?;
                    for window in &usage.windows {
                        writeln!(stderr, "{}: {}% used", window.label, window.used_percent)?;
                    }
                }
            }
            AgentEvent::TurnFinished => {
                if reasoning_open {
                    writeln!(stderr)?;
                    reasoning_open = false;
                }
                // Decide at the turn boundary: a SIGINT that arrives after
                // the answer is complete must not turn it into exit 130.
                interrupted = cancellation.is_some_and(CancellationToken::is_cancelled);
                if interrupted {
                    // A cancelled provider round may have emitted prose
                    // before its tool calls were complete, but it is not a
                    // final answer and must never leak to stdout.
                    turn.discard_pending();
                }
                let answer = if interrupted { "" } else { turn.answer() };
                if !answer.is_empty() {
                    stdout.write_all(answer.as_bytes())?;
                    stdout.write_all(b"\n")?;
                }
                stdout.flush()?;
            }
            AgentEvent::SessionChanged { id, .. } => {
                if verbose {
                    writeln!(stderr, "session {id}")?;
                }
            }
            AgentEvent::ModelChanged { provider, model } => {
                if verbose {
                    writeln!(stderr, "model → {provider} · {model}")?;
                }
            }
            AgentEvent::ReasoningChanged { level } => {
                if verbose {
                    writeln!(stderr, "reasoning → {level}")?;
                }
            }
            // Headless runs never submit `/reload`; report it like a model
            // change if a host ever does.
            AgentEvent::Reloaded {
                provider, model, ..
            } => {
                if verbose {
                    writeln!(stderr, "reloaded → {provider} · {model}")?;
                }
            }
            AgentEvent::PrewalkChanged { armed, target, .. } => {
                if verbose
                    && *armed
                    && let Some(target) = target
                {
                    writeln!(stderr, "prewalk armed → {target}")?;
                }
            }
            AgentEvent::PrewalkHandoff {
                provider,
                model,
                reasoning,
            }
            | AgentEvent::PrewalkRestored {
                provider,
                model,
                reasoning,
            } => {
                if verbose {
                    let label = if matches!(event, AgentEvent::PrewalkHandoff { .. }) {
                        "prewalk handoff"
                    } else {
                        "prewalk planning model"
                    };
                    write!(stderr, "{label} → {provider} · {model}")?;
                    match reasoning {
                        Some(reasoning) => writeln!(stderr, " · reasoning {reasoning}")?,
                        None => writeln!(stderr)?,
                    }
                }
            }
            AgentEvent::CompactionFinished {
                compacted_through,
                summary_bytes,
                auto,
                reason,
            } => {
                if verbose {
                    writeln!(
                        stderr,
                        "{}compacted through {compacted_through} ({summary_bytes}b) [{reason}]",
                        if *auto { "auto-" } else { "" }
                    )?;
                }
            }
            // Isolated ask answers are intentionally not part of a headless
            // prompt's final response or any session output.
            AgentEvent::AskStarted | AgentEvent::AskAnswer(_) => {}
            AgentEvent::OperationFinished
            | AgentEvent::SessionSnapshot { .. }
            | AgentEvent::SessionTitleChanged { .. }
            | AgentEvent::SessionList { .. }
            | AgentEvent::ModelList { .. }
            | AgentEvent::ContextUsageUpdated { .. }
            | AgentEvent::ReasoningOptions { .. }
            // `/skills` is a TUI command; headless stdout stays answer-only.
            | AgentEvent::SkillsLoaded { .. } => {}
        }
    }

    if !turn.finished() {
        return Err(anyhow!(
            "agent event stream ended before the turn completed"
        ));
    }
    let code = if turn.error().is_some() {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    };
    Ok((code, interrupted))
}

/// Run one non-interactive prompt to completion and return the process code.
///
/// Fresh session by default (persisted, resumable later); `--resume <sel>`
/// loads an existing one through the store's existing selector. Passing
/// `store = None` (the `--no-session` escape hatch) runs the same agent with
/// no durable state at all — no header, no events, nothing to resume. The
/// agent, its channels, and the cancellation token are the same objects the
/// interactive path uses.
#[cfg(test)]
async fn run_headless(
    config: &Config,
    args: &PromptArgs,
    no_context_files: bool,
    provider: Arc<dyn Provider>,
    tools: ToolRegistry,
    store: Option<SessionStore>,
) -> Result<ExitCode> {
    let prompt = resolve_prompt(args)?;
    let project_context = project_context_for(tools.workspace_root(), no_context_files);
    run_headless_resolved(
        config,
        args,
        provider,
        tools,
        store,
        None,
        prompt,
        project_context,
        no_context_files,
        false,
        None,
    )
    .await
}

/// Headless entry point used by the host after it has already loaded startup
/// context and resolved the prompt. This avoids duplicate stdin/context work
/// in the main frontend dispatcher.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_headless_with_prompt(
    config: &Config,
    args: &PromptArgs,
    provider: Arc<dyn Provider>,
    tools: ToolRegistry,
    store: Option<SessionStore>,
    prompt: String,
    project_context: String,
    no_context_files: bool,
    defer_session_sync: bool,
    herdr_tui_worktree: Option<crate::herdr_tui::WorktreeResume>,
) -> Result<ExitCode> {
    run_headless_resolved(
        config,
        args,
        provider,
        tools,
        store,
        None,
        prompt,
        project_context,
        no_context_files,
        defer_session_sync,
        herdr_tui_worktree,
    )
    .await
}

/// [`run_headless`] with an optional externally supplied cancellation token so
/// tests can interrupt a turn at a deterministic point. Production always
/// passes `None`, which installs the real SIGINT handler.
#[cfg(test)]
async fn run_headless_with_cancel(
    config: &Config,
    args: &PromptArgs,
    no_context_files: bool,
    provider: Arc<dyn Provider>,
    tools: ToolRegistry,
    store: Option<SessionStore>,
    external_cancel: Option<CancellationToken>,
) -> Result<ExitCode> {
    let prompt = resolve_prompt(args)?;
    let project_context = project_context_for(tools.workspace_root(), no_context_files);
    run_headless_resolved(
        config,
        args,
        provider,
        tools,
        store,
        external_cancel,
        prompt,
        project_context,
        no_context_files,
        false,
        None,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_headless_resolved(
    config: &Config,
    args: &PromptArgs,
    provider: Arc<dyn Provider>,
    tools: ToolRegistry,
    store: Option<SessionStore>,
    external_cancel: Option<CancellationToken>,
    prompt: String,
    project_context: String,
    no_context_files: bool,
    defer_session_sync: bool,
    herdr_tui_worktree: Option<crate::herdr_tui::WorktreeResume>,
) -> Result<ExitCode> {
    let session = match (&args.resume, &store) {
        (Some(selector), Some(store)) => Some(
            store
                .load(selector)
                .with_context(|| format!("load session `{selector}`"))?,
        ),
        // Resuming without a store cannot work; surface it as a usage error.
        (Some(_), None) => {
            return Err(anyhow!(
                "--resume requires sessions, which --no-session disables"
            ));
        }
        (None, Some(store)) => Some(store.create(SessionCreateOptions {
            provider: Some(provider.name().to_owned()),
            model: Some(config.model.clone()),
            ..SessionCreateOptions::default()
        })?),
        (None, None) => None,
    };

    let session_id = session.as_ref().map(|session| session.id().to_string());
    let install_sigint = external_cancel.is_none();
    let cancel = external_cancel.unwrap_or_default();
    // Install the handler before assembly: MCP startup can take many
    // seconds, and stdio servers run in their own process groups, so a
    // default-disposition SIGINT there would exit without stopping them.
    if install_sigint {
        cancel_on_sigint(cancel.clone());
    }
    let (input_tx, input_rx): (
        mpsc::UnboundedSender<InputMessage>,
        mpsc::UnboundedReceiver<InputMessage>,
    ) = mpsc::unbounded_channel();
    let (event_tx, event_rx) = mpsc::unbounded_channel();

    let mut builder = AgentBuilder::new(provider, config.model.clone(), tools, cancel.clone())
        .with_secret_masker(config.secret_masker.clone())
        .with_reasoning(config.reasoning)
        .with_reasoning_summary(config.reasoning_summary.unwrap_or(if args.verbose {
            llm::ReasoningSummary::Auto
        } else {
            llm::ReasoningSummary::None
        }))
        .with_stream_recovery(StreamRecovery::Replace)
        .with_compaction(config.compaction.clone())
        .with_subagents(config.subagents, config.rtk)
        .with_subagent_models(config.subagent_model_settings())
        .with_mcp_servers(config.mcp_servers.clone())
        .with_project_context(project_context)
        .with_prewalk(config.prewalk.settings(args.resume.is_some())?)
        .with_vision_target(config.vision.clone())
        .with_provider_factory(provider_factory(
            config.custom_providers.clone(),
            config.copilot_auth.clone(),
            config.codex_auth.clone(),
            config.anthropic_auth.clone(),
        ));
    if let Some(tools) = &config.codemode {
        builder = builder.with_codemode(tools.clone());
    }
    if let (Some(store), Some(session)) = (&store, session) {
        builder = builder.with_session(store.clone(), session);
    }
    let agent = match builder.build().await {
        Ok(agent) => agent,
        // Interrupted during assembly: MCP servers were already shut down.
        Err(_) if cancel.is_cancelled() => return Ok(ExitCode::from(130)),
        Err(error) => return Err(error),
    };
    // Headless chatter stays behind `-v`; the failure is still visible to
    // the model through the codemode roster.
    if args.verbose {
        for warning in agent.warnings() {
            eprintln!("warning: {warning}");
        }
    }
    let herdr_tui_options = crate::herdr_tui::ResumeOptions {
        provider: config.provider.to_string(),
        model: config.model.clone(),
        reasoning: config.reasoning.as_str().into(),
        no_context_files,
        trust: matches!(
            config.workspace_config,
            crate::config::WorkspaceConfigState::Loaded(_)
        ),
        defer_session_sync,
        worktree: herdr_tui_worktree,
        mcp: config.mcp_requested.clone(),
    };
    let herdr_tui = crate::herdr_tui::HerdrTui::from_env();
    let herdr_tui_reporter = herdr_tui.as_ref().map(|h| h.start());
    if let (Some((reporter, _)), Some(id)) = (&herdr_tui_reporter, session_id) {
        reporter.with_session(id, &herdr_tui_options);
    }

    // Report OSC 7501 status on stderr, only when a person can see it. Herdr
    // TUI panes use that integration's own reports instead.
    let program_status: Option<SharedStatus> = (config.program_status
        && herdr_tui.is_none()
        && std::io::stderr().is_terminal())
    .then(|| {
        let mut tracker = tui::program_status::Tracker::new();
        tracker.start_work();
        write_status_report(tracker.take_report());
        Arc::new(std::sync::Mutex::new(tracker))
    });

    let agent_task = tokio::spawn(agent.run(input_rx, event_tx));

    // Send the single user turn, then close the channel so the agent's run
    // loop exits after this turn has drained its tool-call rounds.
    if let Some((reporter, _)) = &herdr_tui_reporter {
        reporter.report(crate::herdr_tui::State::Working, None);
    }
    let send_result = input_tx.send(InputMessage::Message(prompt));
    drop(input_tx);

    let event_rx = if let Some((reporter, _)) = &herdr_tui_reporter {
        observe_herdr_tui_events(event_rx, reporter.clone(), herdr_tui_options)
    } else if let Some(status) = &program_status {
        observe_program_status(event_rx, status.clone())
    } else {
        event_rx
    };
    let (exit_code, interrupted) =
        drive_headless_events_with_cancel(event_rx, args.verbose, Some(&cancel)).await;
    cancel.cancel();
    // A closed event channel is not proof that the agent completed: preserve
    // panics and runtime task failures instead of returning a blank success.
    let agent_result = agent_task.await;
    // Leave a `done`/`error` record behind, as the protocol asks of a program
    // that exits when it finishes. A cancelled run is `idle`.
    if let Some(status) = &program_status
        && let Ok(mut status) = status.lock()
    {
        if interrupted {
            status.interrupt();
        } else if agent_result.is_err() {
            status.fail("agent task failed");
        }
        status.finish_turn();
        write_status_report(status.take_report());
    }
    if let Some((reporter, task)) = herdr_tui_reporter {
        drop(reporter);
        let _ = task.await;
        if let Some(herdr_tui) = herdr_tui {
            herdr_tui.release().await;
        }
    }
    send_result.context("send prompt to agent")?;
    agent_result.context("headless agent task failed")?;
    if interrupted {
        // The agent has already persisted `TurnCancelled`; 130 mirrors the
        // conventional SIGINT status while the session flush is awaited above.
        return Ok(ExitCode::from(130));
    }
    Ok(exit_code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Cli, FileConfig};
    use async_trait::async_trait;
    use futures_util::stream;
    use llm::{
        CompletionRequest, Content, EventStream, LlmError, Message, ModelInfo, StreamEvent, Usage,
    };
    use session::SessionEvent;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    use tempfile::tempdir;

    // ------------------------------------------------------------------ resolve_prompt

    #[test]
    fn positional_prompt_wins_over_stdin() {
        let args = PromptArgs {
            prompt: vec!["write".into(), "a".into(), "poem".into()],
            ..PromptArgs::default()
        };
        let prompt = resolve_prompt_with(&args, || true, || unreachable!()).unwrap();
        assert_eq!(prompt, "write a poem");
    }

    #[test]
    fn stdin_is_used_when_no_positional_and_stdin_is_not_a_tty() {
        let prompt = resolve_prompt_with(
            &PromptArgs::default(),
            || false,
            || Ok("piped\nprompt\n".into()),
        )
        .unwrap();
        assert_eq!(prompt, "piped\nprompt");
    }

    #[test]
    fn blank_positional_prompt_is_rejected() {
        let args = PromptArgs {
            prompt: vec!["  ".into(), "\n".into()],
            ..PromptArgs::default()
        };
        let error = resolve_prompt_with(&args, || true, || unreachable!()).unwrap_err();
        assert!(error.to_string().contains("blank"));
    }

    #[test]
    fn blank_stdin_prompt_is_rejected() {
        let error =
            resolve_prompt_with(&PromptArgs::default(), || false, || Ok(" \n".into())).unwrap_err();
        assert!(error.to_string().contains("blank"));
    }

    #[test]
    fn tty_without_positional_is_an_error() {
        let error = resolve_prompt_with(&PromptArgs::default(), || true, || unreachable!())
            .err()
            .unwrap();
        assert!(error.to_string().contains("no prompt"));
    }

    // ------------------------------------------------------------- event routing

    fn route(events: Vec<AgentEvent>, verbose: bool) -> (Vec<u8>, Vec<u8>, ExitCode) {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let (tx, rx) = mpsc::unbounded_channel();
            for event in events {
                tx.send(event).unwrap();
            }
            drop(tx);
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let code = drive_headless_events_into(rx, verbose, &mut stdout, &mut stderr, None)
                .await
                .unwrap();
            (stdout, stderr, code)
        })
    }

    fn route_result(
        events: Vec<AgentEvent>,
        verbose: bool,
    ) -> Result<(Vec<u8>, Vec<u8>, ExitCode)> {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let (tx, rx) = mpsc::unbounded_channel();
            for event in events {
                tx.send(event).unwrap();
            }
            drop(tx);
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let code =
                drive_headless_events_into(rx, verbose, &mut stdout, &mut stderr, None).await?;
            Ok((stdout, stderr, code))
        })
    }

    fn clean_turn() -> Vec<AgentEvent> {
        vec![
            AgentEvent::SessionChanged {
                id: "s1".into(),
                title: None,
                loaded: false,
            },
            AgentEvent::TextDelta("answer ".into()),
            AgentEvent::TextDelta("text".into()),
            AgentEvent::TurnFinished,
        ]
    }

    #[test]
    fn cancelled_round_does_not_emit_buffered_prose() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let (stdout, code) = runtime.block_on(async {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(AgentEvent::TextDelta("partial tool request".into()))
                .unwrap();
            tx.send(AgentEvent::TurnFinished).unwrap();
            drop(tx);
            let cancel = CancellationToken::new();
            cancel.cancel();
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let code =
                drive_headless_events_into(rx, false, &mut stdout, &mut stderr, Some(&cancel))
                    .await
                    .unwrap();
            (stdout, code)
        });
        assert!(stdout.is_empty());
        assert_eq!(code, ExitCode::SUCCESS);
    }

    #[test]
    fn interrupt_after_the_turn_finished_keeps_the_answer_and_is_not_130() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let (stdout, outcome) = runtime.block_on(async {
            let (tx, rx) = mpsc::unbounded_channel();
            let cancel = CancellationToken::new();
            tx.send(AgentEvent::TextDelta("the answer".into())).unwrap();
            tx.send(AgentEvent::TurnFinished).unwrap();
            // SIGINT lands during post-turn shutdown, after the answer.
            let late = cancel.clone();
            tokio::spawn(async move {
                tokio::task::yield_now().await;
                late.cancel();
                drop(tx);
            });
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let outcome =
                drive_headless_events_core(rx, false, &mut stdout, &mut stderr, Some(&cancel))
                    .await
                    .unwrap();
            (stdout, outcome)
        });
        assert_eq!(String::from_utf8(stdout).unwrap(), "the answer\n");
        assert_eq!(outcome, (ExitCode::SUCCESS, false));
    }

    #[test]
    fn channel_close_without_turn_finished_is_failure() {
        let error = route_result(vec![AgentEvent::TextDelta("partial".into())], false).unwrap_err();
        assert!(error.to_string().contains("before the turn completed"));
    }

    #[test]
    fn default_mode_prints_text_and_stays_silent_on_stderr() {
        let (stdout, stderr, code) = route(clean_turn(), false);
        assert_eq!(String::from_utf8(stdout).unwrap(), "answer text\n");
        assert!(stderr.is_empty(), "default stderr must stay silent");
        assert_eq!(code, ExitCode::SUCCESS);
    }

    #[test]
    fn multiple_tool_rounds_emit_only_the_last_text_only_round() {
        // Two full tool rounds: prose → tools → prose → tools → final.
        // Only the last text-only round reaches stdout; everything
        // intermediate is discarded (or verbose-only).
        let (stdout, stderr, code) = route(
            vec![
                AgentEvent::TextDelta("first thought".into()),
                AgentEvent::ToolCallStarted {
                    call_id: "c1".into(),
                    name: "read".into(),
                    summary: "read a".into(),
                },
                AgentEvent::ToolCallFinished {
                    call_id: "c1".into(),
                    name: "read".into(),
                    summary: "read a".into(),
                    ok: true,
                    duration_ms: 1,
                    output: "a-contents".into(),
                    error: None,
                },
                AgentEvent::TextDelta("second thought".into()),
                AgentEvent::ToolCallStarted {
                    call_id: "c2".into(),
                    name: "bash".into(),
                    summary: "run b".into(),
                },
                AgentEvent::ToolCallFinished {
                    call_id: "c2".into(),
                    name: "bash".into(),
                    summary: "run b".into(),
                    ok: true,
                    duration_ms: 2,
                    output: "b-output".into(),
                    error: None,
                },
                AgentEvent::TextDelta("final answer".into()),
                AgentEvent::TurnFinished,
            ],
            false,
        );
        assert_eq!(stdout, b"final answer\n");
        assert!(stderr.is_empty());
        assert_eq!(code, ExitCode::SUCCESS);
    }

    #[test]
    fn error_followed_by_usage_update_still_fails_the_run() {
        // Only a `TextDelta` (genuine recovery) clears the failure state:
        // usage/telemetry metadata arriving after an error must not.
        let (stdout, _, code) = route(
            vec![
                AgentEvent::TextDelta("partial".into()),
                AgentEvent::Error("provider failed".into()),
                AgentEvent::UsageUpdated {
                    input_tokens: 10,
                    output_tokens: 3,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                    cost: "0".into(),
                },
                AgentEvent::TurnFinished,
            ],
            false,
        );
        assert!(stdout.is_empty());
        assert_eq!(code, ExitCode::from(1));
    }

    #[test]
    fn verbose_mode_reports_tool_activity_on_stderr() {
        let events = vec![
            AgentEvent::ToolCallStarted {
                call_id: "c".into(),
                name: "bash".into(),
                summary: "echo hi".into(),
            },
            AgentEvent::ToolCallFinished {
                call_id: "c".into(),
                name: "bash".into(),
                summary: "echo hi".into(),
                ok: true,
                duration_ms: 12,
                output: "hi\n".into(),
                error: None,
            },
            AgentEvent::TextDelta("done".into()),
            AgentEvent::TurnFinished,
        ];
        let (stdout, stderr, code) = route(events.clone(), false);
        assert_eq!(String::from_utf8(stdout).unwrap(), "done\n");
        assert!(stderr.is_empty(), "tool activity must be hidden by default");
        assert_eq!(code, ExitCode::SUCCESS);

        let (stdout, stderr, code) = route(events, true);
        assert_eq!(String::from_utf8(stdout).unwrap(), "done\n");
        let stderr = String::from_utf8(stderr).unwrap();
        assert!(
            stderr.contains("▸ echo hi"),
            "missing started marker: {stderr}"
        );
        assert!(
            stderr.contains("✓ echo hi (12ms)"),
            "missing finished line: {stderr}"
        );
        assert!(stderr.contains("hi"), "missing tool output: {stderr}");
        assert_eq!(code, ExitCode::SUCCESS);
    }

    #[test]
    fn tool_only_turn_leaves_stdout_empty() {
        let (stdout, _, code) = route(
            vec![
                AgentEvent::ToolCallStarted {
                    call_id: "c".into(),
                    name: "bash".into(),
                    summary: "touch x".into(),
                },
                AgentEvent::ToolCallFinished {
                    call_id: "c".into(),
                    name: "bash".into(),
                    summary: "touch x".into(),
                    ok: true,
                    duration_ms: 3,
                    output: String::new(),
                    error: None,
                },
                AgentEvent::TurnFinished,
            ],
            false,
        );
        assert!(stdout.is_empty(), "no TextDelta means empty stdout");
        assert_eq!(code, ExitCode::SUCCESS);
    }

    #[test]
    fn unrecovered_error_exits_1() {
        let (stdout, stderr, code) = route(
            vec![
                AgentEvent::TextDelta("extra".into()),
                AgentEvent::Error("provider failed".into()),
                AgentEvent::TurnFinished,
            ],
            false,
        );
        assert!(
            stdout.is_empty(),
            "failed intermediate output must not leak"
        );
        assert!(
            String::from_utf8(stderr)
                .unwrap()
                .contains("error: provider failed")
        );
        assert_eq!(code, ExitCode::from(1));
    }

    #[test]
    fn error_followed_by_recovery_exits_0() {
        // The agent emits Error, then re-streams and produces output: the turn
        // recovered and must not fail the run.
        let (stdout, stderr, code) = route(
            vec![
                AgentEvent::TextDelta("The result is ".into()),
                AgentEvent::Error("http 500".into()),
                AgentEvent::Retrying {
                    attempt: 1,
                    message: "transient".into(),
                },
                AgentEvent::TextDelta("The result is 42.".into()),
                AgentEvent::TurnFinished,
            ],
            false,
        );
        assert_eq!(String::from_utf8(stdout).unwrap(), "The result is 42.\n");
        assert!(
            String::from_utf8(stderr)
                .unwrap()
                .contains("error: http 500")
        );
        assert_eq!(code, ExitCode::SUCCESS);
    }

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buffer: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "closed",
            ))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "closed",
            ))
        }
    }

    #[test]
    fn writer_failure_is_reported() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let error = runtime.block_on(async {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(AgentEvent::TextDelta("answer".into())).unwrap();
            tx.send(AgentEvent::TurnFinished).unwrap();
            drop(tx);
            let mut stdout = FailingWriter;
            let mut stderr = Vec::new();
            drive_headless_events_into(rx, false, &mut stdout, &mut stderr, None).await
        });
        assert!(error.is_err());
    }

    #[test]
    fn tool_error_does_not_fail_the_run() {
        let (_, _, code) = route(
            vec![
                AgentEvent::ToolCallStarted {
                    call_id: "c".into(),
                    name: "bash".into(),
                    summary: "false".into(),
                },
                AgentEvent::ToolCallFinished {
                    call_id: "c".into(),
                    name: "bash".into(),
                    summary: "false".into(),
                    ok: false,
                    duration_ms: 5,
                    output: "exit 1".into(),
                    error: Some("exit 1".into()),
                },
                AgentEvent::TextDelta("i'll fix it".into()),
                AgentEvent::TurnFinished,
            ],
            false,
        );
        assert_eq!(code, ExitCode::SUCCESS);
    }

    #[test]
    fn verbose_mode_reports_usage_model_and_session() {
        let events = vec![
            AgentEvent::SessionChanged {
                id: "abc123".into(),
                title: None,
                loaded: false,
            },
            AgentEvent::ModelChanged {
                provider: "opencode-go".into(),
                model: "gpt-x".into(),
            },
            AgentEvent::UsageUpdated {
                input_tokens: 10,
                output_tokens: 3,
                cached_tokens: 2,
                reasoning_tokens: 4,
                cost: "0.000123".into(),
            },
            AgentEvent::TurnFinished,
        ];
        let (_, silent, _) = route(events.clone(), false);
        assert!(silent.is_empty());

        let (_, stderr, _) = route(events, true);
        let stderr = String::from_utf8(stderr).unwrap();
        assert!(stderr.contains("session abc123"));
        assert!(stderr.contains("model → opencode-go · gpt-x"));
        assert!(stderr.contains("tokens 10/3 (cached 2, reasoning 4) · $0.000123"));
    }

    // ------------------------------------------------------------------ resume

    /// Records the requests it serves so tests can assert on the conversation
    /// history the agent actually sent.
    #[derive(Default)]
    struct RecordingProvider {
        requests: Mutex<Vec<CompletionRequest>>,
    }

    impl RecordingProvider {
        fn texts(&self) -> Vec<String> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .flat_map(|request| {
                    request
                        .messages
                        .iter()
                        .flat_map(|message| {
                            message.content.iter().filter_map(|content| match content {
                                Content::Text(text) => Some(text.clone()),
                                _ => None,
                            })
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        }
    }

    #[async_trait]
    impl Provider for RecordingProvider {
        fn name(&self) -> &str {
            "record"
        }

        async fn stream(&self, request: &CompletionRequest) -> Result<EventStream, LlmError> {
            self.requests.lock().unwrap().push(request.clone());
            Ok(Box::pin(stream::iter(vec![
                Ok(StreamEvent::TextDelta("hi back".into())),
                Ok(StreamEvent::Done {
                    stop_reason: Some("stop".into()),
                    usage: Some(Usage::default()),
                }),
            ])))
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    fn headless_config() -> Config {
        Config::resolve_from_file(
            &Cli::default(),
            &FileConfig {
                provider: Some("opencode-go".into()),
                ..FileConfig::default()
            },
            PathBuf::from("/tmp/harness-headless-config.toml"),
            |_| Some("secret".into()),
        )
        .unwrap()
    }

    #[test]
    fn resume_loads_previous_context_into_the_prompt() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let mut session = store
                .create(SessionCreateOptions {
                    provider: Some("record".into()),
                    model: Some("demo".into()),
                    ..SessionCreateOptions::default()
                })
                .unwrap();
            store
                .append_event(
                    &mut session,
                    SessionEvent::UserMessage {
                        message: session::StoredMessage::from_llm(&Message::user(
                            "earlier question",
                        )),
                    },
                )
                .unwrap();
            store
                .append_event(
                    &mut session,
                    SessionEvent::AssistantMessage {
                        message: session::StoredMessage::from_llm(&Message::assistant(vec![
                            Content::Text("earlier answer".into()),
                        ])),
                    },
                )
                .unwrap();

            let provider = Arc::new(RecordingProvider::default());
            let args = PromptArgs {
                resume: Some(session.id().to_string()),
                prompt: vec!["follow up".into()],
                ..PromptArgs::default()
            };
            let config = headless_config();
            let code = run_headless(
                &config,
                &args,
                false,
                provider.clone(),
                ToolRegistry::empty(),
                Some(store),
            )
            .await
            .unwrap();
            assert_eq!(code, ExitCode::SUCCESS);

            let texts = provider.texts();
            assert!(
                texts.iter().any(|text| text.contains("earlier answer")),
                "resumed context must be visible to the agent: {texts:?}"
            );
            assert!(
                texts.iter().any(|text| text.contains("follow up")),
                "the new prompt must be sent: {texts:?}"
            );
        });
    }

    /// `--no-session` (store = None) must run the turn normally but leave no
    /// trace on disk: no session file, no store directory.
    #[test]
    fn no_session_mode_runs_without_persisting_anything() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let provider = Arc::new(RecordingProvider::default());
            let args = PromptArgs {
                prompt: vec!["ephemeral".into()],
                ..PromptArgs::default()
            };
            let config = headless_config();
            let code = run_headless(
                &config,
                &args,
                false,
                provider.clone(),
                ToolRegistry::empty(),
                None,
            )
            .await
            .unwrap();
            assert_eq!(code, ExitCode::SUCCESS);
            assert_eq!(provider.texts(), vec!["ephemeral".to_owned()]);
            // The no-session contract also rejects attempts to resume: there
            // is no durable history from which a selector could load.
            let resume = PromptArgs {
                resume: Some("latest".into()),
                prompt: vec!["follow up".into()],
                ..PromptArgs::default()
            };
            let error = run_headless(
                &config,
                &resume,
                false,
                provider,
                ToolRegistry::empty(),
                None,
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("requires sessions"));
        });
    }

    #[test]
    fn fresh_run_has_no_previous_context() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let provider = Arc::new(RecordingProvider::default());
            let args = PromptArgs {
                prompt: vec!["hello".into()],
                ..PromptArgs::default()
            };
            let config = headless_config();
            let code = run_headless(
                &config,
                &args,
                false,
                provider.clone(),
                ToolRegistry::empty(),
                Some(store),
            )
            .await
            .unwrap();
            assert_eq!(code, ExitCode::SUCCESS);
            let texts = provider.texts();
            assert_eq!(texts, vec!["hello".to_owned()]);
        });
    }

    #[test]
    fn blank_prompt_creates_no_session_on_disk() {
        // `run_headless` resolves (and rejects) the prompt before the
        // store/session/agent are touched: a blank prompt leaves the
        // session directory empty.
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let before: Vec<_> = std::fs::read_dir(root.path()).unwrap().collect();
            let provider = Arc::new(RecordingProvider::default());
            let args = PromptArgs {
                prompt: vec!["   ".into()],
                ..PromptArgs::default()
            };
            let config = headless_config();
            let error = run_headless(
                &config,
                &args,
                false,
                provider,
                ToolRegistry::empty(),
                Some(store),
            )
            .await
            .unwrap_err();
            assert!(error.to_string().contains("blank"));
            let after: Vec<_> = std::fs::read_dir(root.path()).unwrap().collect();
            assert_eq!(
                before.len(),
                after.len(),
                "a blank prompt must not create any session file"
            );
        });
    }

    #[test]
    fn agent_task_panic_surfaces_instead_of_blank_success() {
        // `agent_task.await` uses `.context(...)`: a panicked agent task
        // propagates as an error, never a blank successful turn.
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let task: tokio::task::JoinHandle<()> = tokio::spawn(async { panic!("boom") });
            let result = task.await.context("headless agent task failed");
            assert!(result.is_err());
        });
    }

    // ------------------------------------------------------------ cancellation

    /// A provider whose stream never yields, so the turn stays in flight until
    /// the cancellation token fires.
    struct HangingProvider;

    #[async_trait]
    impl Provider for HangingProvider {
        fn name(&self) -> &str {
            "hang"
        }

        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            Ok(Box::pin(stream::pending()))
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    /// External cancellation mid-turn must persist `TurnCancelled`, drain the
    /// agent task, and surface as exit 130.
    #[test]
    fn cancellation_persists_turn_cancelled_and_exits_130() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let root = tempdir().unwrap();
            let workspace = tempdir().unwrap();
            let store = SessionStore::new(root.path(), workspace.path()).unwrap();
            let session = store
                .create(SessionCreateOptions {
                    provider: Some("hang".into()),
                    model: Some("demo".into()),
                    ..SessionCreateOptions::default()
                })
                .unwrap();
            let id = session.id().to_string();

            let args = PromptArgs {
                resume: Some(id.clone()),
                prompt: vec!["hello".into()],
                ..PromptArgs::default()
            };
            let config = headless_config();
            let cancel = CancellationToken::new();
            let store_for_run = store.clone();
            let cancel_for_run = cancel.clone();
            let task = tokio::spawn(async move {
                run_headless_with_cancel(
                    &config,
                    &args,
                    false,
                    Arc::new(HangingProvider),
                    ToolRegistry::empty(),
                    Some(store_for_run),
                    Some(cancel_for_run),
                )
                .await
                .unwrap()
            });

            // Wait until the turn has actually started (user message persisted
            // before the provider hand-off) so cancellation lands mid-turn.
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                let started = store
                    .open(&session::SessionId::parse(&id).unwrap())
                    .is_ok_and(|loaded| {
                        loaded
                            .events
                            .iter()
                            .any(|record| matches!(record.event, SessionEvent::UserMessage { .. }))
                    });
                if started || Instant::now() > deadline {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }

            cancel.cancel();
            let code = task.await.unwrap();
            assert_eq!(code, ExitCode::from(130));

            let loaded = store
                .open(&session::SessionId::parse(&id).unwrap())
                .unwrap();
            assert!(
                loaded
                    .events
                    .iter()
                    .any(|record| matches!(record.event, SessionEvent::TurnCancelled { .. })),
                "cancellation must persist TurnCancelled"
            );
        });
    }
}
