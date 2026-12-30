use super::{Concurrency, Tool, ToolOutput, ToolPrompt, ToolSpec, normalize_workspace_root};
#[cfg(target_os = "linux")]
use crate::process_scope::{
    CgroupScope as CgroupGuard, attach_current_process as attach_pid_to_cgroup,
};
use async_trait::async_trait;
use llm::ToolDefinition;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

pub struct BashTool {
    rtk: bool,
    cwd: PathBuf,
}

impl BashTool {
    /// A bash tool rooted at the workspace that runs commands unchanged.
    /// Use [`BashTool::with_rtk_and_workspace_root`] to opt in to `rtk`
    /// rewriting.
    pub fn with_workspace_root(root: impl Into<PathBuf>) -> Self {
        Self {
            rtk: false,
            cwd: normalize_workspace_root(root),
        }
    }

    /// A bash tool that, when `rtk` is true, first asks the external `rtk`
    /// binary to rewrite supported commands to token-optimized equivalents.
    /// A missing binary, an unsupported command, or a timeout runs the
    /// original command.
    pub fn with_rtk_and_workspace_root(rtk: bool, root: impl Into<PathBuf>) -> Self {
        Self {
            rtk,
            cwd: normalize_workspace_root(root),
        }
    }
}

const MAX_LINES: usize = 2_000;
const MAX_BYTES: usize = 50 * 1024;
const RTK_REWRITE_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum shell timeout in seconds (24 hours). Documented in the JSON
/// schema and enforced at runtime; larger values (including `u64::MAX`)
/// are rejected as a tool error instead of overflowing deadline arithmetic.
pub const MAX_TIMEOUT_SECS: u64 = 86_400;
/// Grace period after TERM before escalating a process group to KILL.
const KILL_GRACE: Duration = Duration::from_millis(500);
/// Shared deadline for draining stdout+stderr after the shell ends.
const DRAIN_TIMEOUT: Duration = Duration::from_secs(1);

/// Do not give tool-launched processes the parent's Herdr TUI pane identity.
/// A nested Harness process would otherwise claim the same pane and release
/// its agent status when it exits. This is not a sandbox: shell commands can
/// still set these variables explicitly.
fn remove_herdr_tui_pane_env(command: &mut Command) {
    for name in [
        "HERDR_ENV",
        "HERDR_PANE_ID",
        "HERDR_SOCKET_PATH",
        "HERDR_BIN_PATH",
    ] {
        command.env_remove(name);
    }
}

/// Harness-side concurrency classification for one bash invocation.
/// Every invocation is [`Concurrency::Exclusive`]: shell is the optimized
/// parallel path's *escape hatch*, not a member of it — dedicated `read`,
/// `find`, `grep`, and `multigrep` remain the parallel path. The old
/// shell/Git read-only classifier was fragile word-level analysis that a
/// wrong `ReadOnly` could turn into interleaved mutations; a wrong
/// `Exclusive` merely forfeits latency, so exclusivity fails closed.
/// Kept as a function (rather than inlining in `concurrency()`) so agent
/// dispatch tests and callers can assert the contract directly.
pub fn command_concurrency(_command: &str) -> Concurrency {
    Concurrency::Exclusive
}

/// Largest rtk rewrite accepted on stdout.
const RTK_REWRITE_MAX_BYTES: usize = 64 * 1024;

/// Ask rtk to rewrite a command to its token-optimized equivalent.  rtk
/// signals support by printing the rewritten command on stdout; unsupported
/// commands, a missing rtk binary, and timeouts all degrade to `None`, in
/// which case the caller runs the original command unchanged.  Cancellation
/// also returns `None`; the caller must check the token before it spawns.  The exit code
/// is only authoritative for versions known to implement the documented
/// semantics: relying on stdout alone would misread a future version that
/// prints diagnostics but exits non-zero on error.
async fn rtk_rewrite_cancellable(
    command: &str,
    cancel: &CancellationToken,
    deadline: tokio::time::Instant,
) -> Option<String> {
    if command.trim_start().starts_with("rtk ") {
        return None;
    }
    let mut process = Command::new("rtk");
    remove_herdr_tui_pane_env(&mut process);
    process
        .arg("rewrite")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let rewrite_deadline = deadline.min(tokio::time::Instant::now() + RTK_REWRITE_TIMEOUT);
    let mut child = process.spawn().ok()?;
    let mut stdout = child.stdout.take()?;
    // A rewritten command is one shell line; never buffer more than the cap
    // (a broken rtk could print without end within the timeout).
    let collect = async {
        let mut bytes = Vec::new();
        (&mut stdout)
            .take(RTK_REWRITE_MAX_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .await
            .ok()?;
        let status = child.wait().await.ok()?;
        Some((status, bytes))
    };
    let (status, stdout) = tokio::select! {
        biased;
        _ = cancel.cancelled() => return None,
        output = collect => output?,
        _ = tokio::time::sleep_until(rewrite_deadline) => return None,
    };
    if stdout.len() > RTK_REWRITE_MAX_BYTES {
        return None;
    }
    let accepted = matches!(status.code(), Some(0 | 3));
    let rewritten = String::from_utf8_lossy(&stdout).trim().to_owned();
    (accepted && !rewritten.is_empty()).then_some(rewritten)
}

/// Resolve the bash `dir` argument: workspace-relative paths must stay
/// inside the workspace, while absolute paths may point anywhere (the shell
/// itself was never confined, so `cd /tmp && ...` in `command` always
/// escaped it; accepting `dir: "/tmp"` openly keeps the access visible
/// instead). Either way the directory must exist.
async fn resolve_workspace_dir(root: &Path, dir: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(dir);
    if path.is_absolute() {
        let metadata = tokio::fs::metadata(&path)
            .await
            .map_err(|error| format!("dir {dir}: {error}"))?;
        if !metadata.is_dir() {
            return Err(format!("dir {dir} is not a directory"));
        }
        return Ok(path);
    }
    let candidate = super::resolve_workspace_path(dir, root, false).await?;
    let metadata = tokio::fs::metadata(&candidate)
        .await
        .map_err(|error| format!("dir {dir}: {error}"))?;
    if !metadata.is_dir() {
        return Err(format!("dir {dir} is not a directory"));
    }
    Ok(candidate)
}

#[async_trait]
impl Tool for BashTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            definition: ToolDefinition {
            name: "bash".into(),
            description: "Run a shell command, starting in the workspace root. Returns bounded stdout and stderr tails. Optionally run in a workspace-relative directory via the dir argument (absolute paths outside the workspace are allowed too). Workspace cwd/path resolution is not an OS sandbox; shell commands can access paths allowed by the operating-system user.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Command passed to sh -c" },
                    "dir": { "type": "string", "description": "Optional working directory: workspace-relative, or an absolute path (including outside the workspace). Prefer this over prefixing the command with cd <dir> && ..." },
                    "timeout": { "type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT_SECS, "description": "Timeout in seconds (default 120, maximum 86400)" }
                },
                "required": ["command"],
                "additionalProperties": false
            }),
            },
            prompt: ToolPrompt::new(
                "Run commands",
                [
                    "Use bash for tests, builds, git, or when no dedicated tool applies. Use the available Monty tool for standalone Python calculations instead of launching Python with bash.".to_owned(),
                    "Prefer an available MCP tool over a CLI that does the same thing.".to_owned(),
                    "Bash commands already start in the workspace root, so never cd there; to run elsewhere, use dir instead of cd.".to_owned(),
                    "Combine independent inspection commands (ls, git status, cat of several files) into one bash call instead of one call each.".to_owned(),
                ],
            ),
        }
    }

    fn concurrency(&self, _args: &Value) -> Concurrency {
        // Every bash invocation is exclusive: shell text is never provably
        // side-effect-light. See `command_concurrency`.
        Concurrency::Exclusive
    }

    fn accepts_restored_secrets(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, cancel: CancellationToken) -> ToolOutput {
        let command = match args.get("command").and_then(Value::as_str) {
            Some(command) if !command.is_empty() => command.to_owned(),
            _ => return error("bash", "missing required argument: command"),
        };
        // Documented maximum timeout, enforced with checked arithmetic:
        // `u64::MAX` (or anything past the cap) is a tool error, never a
        // panic or wrap. `checked_add` on the `Instant` likewise fails to
        // an error instead of overflowing the deadline.
        let timeout_secs = match args.get("timeout") {
            None => 120,
            Some(value) => match value.as_u64() {
                Some(value) if (1..=MAX_TIMEOUT_SECS).contains(&value) => value,
                _ => {
                    return error(
                        "bash",
                        &format!(
                            "timeout must be an integer between 1 and {MAX_TIMEOUT_SECS} seconds"
                        ),
                    );
                }
            },
        };
        let timeout = timeout_secs;
        let dir = match args.get("dir") {
            None => None,
            Some(Value::String(dir)) if !dir.trim().is_empty() => Some(dir.clone()),
            Some(_) => return error("bash", "dir must be a non-empty string when provided"),
        };
        let run_dir = match dir.as_deref() {
            None => None,
            Some(dir) => match resolve_workspace_dir(&self.cwd, dir).await {
                Ok(resolved) => Some(resolved),
                Err(message) => return error("bash", &message),
            },
        };
        if cancel.is_cancelled() {
            return error(&format!("bash: {}", first_line(&command)), "cancelled");
        }

        // RTK owns rewrite policy: one cancellable whole-command request,
        // with rewrite time charged to the bash call's total deadline.
        // Checked arithmetic: an unrepresentable deadline is a tool error,
        // never a panic.
        let deadline = tokio::time::Instant::now()
            .checked_add(Duration::from_secs(timeout))
            .ok_or_else(|| {
                error(
                    "bash",
                    &format!("timeout {timeout}s overflows the deadline clock"),
                )
            });
        let deadline = match deadline {
            Ok(deadline) => deadline,
            Err(output) => return output,
        };
        let run_command = if self.rtk {
            rtk_rewrite_cancellable(&command, &cancel, deadline)
                .await
                .unwrap_or_else(|| command.clone())
        } else {
            command.clone()
        };
        // The rewrite returns `None` both for "unsupported" and for
        // "interrupted". Check cancellation again so an interrupt during the
        // rewrite never falls through to spawning the original command.
        if cancel.is_cancelled() {
            return error(&format!("bash: {}", first_line(&command)), "cancelled");
        }

        let cwd = self.cwd.clone();
        let mut command_builder = Command::new("sh");
        remove_herdr_tui_pane_env(&mut command_builder);
        command_builder
            .arg("-c")
            .arg(&run_command)
            .current_dir(run_dir.as_deref().unwrap_or(&cwd))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        // Own a process group on Unix. Linux additionally uses a private
        // cgroup when the host exposes a writable cgroup v2 hierarchy. A
        // process group is deliberately only a fallback: a command can call
        // setsid(2), while cgroup membership survives that escape.
        #[cfg(unix)]
        command_builder.process_group(0);
        #[cfg(target_os = "linux")]
        let mut cgroup = CgroupGuard::new("harness-bash");
        #[cfg(target_os = "linux")]
        if let Some(scope) = cgroup.as_ref() {
            let cgroup_procs = scope.procs_cstring();
            // SAFETY: the closure only performs the async-signal-safe open,
            // write, and close operations needed between fork and exec. It
            // runs before the shell can fork any user descendants.
            unsafe {
                // A failed attach (for example a cgroup that became
                // unwritable) must not fail the command: the process group
                // below still contains it, and terminate_tree signals both.
                command_builder.pre_exec(move || {
                    let _ = attach_pid_to_cgroup(&cgroup_procs);
                    Ok(())
                });
            }
        }
        let mut child = match command_builder.spawn() {
            Ok(child) => child,
            Err(io_error) => {
                // A missing working directory fails the spawn with the same
                // bare "No such file or directory" as a missing shell. Name
                // the directory, or the model retries the command in vain.
                let run_dir = run_dir.as_deref().unwrap_or(&cwd);
                let message = if run_dir.is_dir() {
                    format!("failed to start shell: {io_error}")
                } else {
                    format!(
                        "working directory {} no longer exists (moved or deleted?); \
                         pass an existing absolute path as dir",
                        run_dir.display()
                    )
                };
                return error(&format!("bash: {}", first_line(&command)), &message);
            }
        };
        // The shell's pid is the process-group leader (process_group(0)),
        // so group signals target exactly this invocation's tree.
        #[cfg(unix)]
        let group_id = child.id();
        #[cfg(not(unix))]
        let group_id = None;
        let mut process_guard = ProcessGroupGuard::new(
            group_id,
            #[cfg(target_os = "linux")]
            cgroup.take(),
        );

        let stdout = child.stdout.take().expect("stdout was piped");
        let stderr = child.stderr.take().expect("stderr was piped");
        let mut readers = ReaderTasks::new(stdout, stderr);

        enum End {
            Exited(std::process::ExitStatus),
            TimedOut,
            Cancelled,
            WaitFailed(std::io::Error),
        }
        let end = tokio::select! {
            result = child.wait() => match result {
                Ok(status) => End::Exited(status),
                Err(error) => End::WaitFailed(error),
            },
            _ = tokio::time::sleep_until(deadline) => {
                terminate_tree(
                    &mut child,
                    group_id,
                    process_guard.containment(),
                    &cancel,
                    EndReason::TimedOut,
                )
                .await;
                let _ = child.wait().await;
                End::TimedOut
            },
            _ = cancel.cancelled() => {
                terminate_tree(
                    &mut child,
                    group_id,
                    process_guard.containment(),
                    &cancel,
                    EndReason::Cancelled,
                )
                .await;
                let _ = child.wait().await;
                End::Cancelled
            },
        };
        // The shell may have exited, or `wait` may have failed. Repeat the
        // idempotent cleanup for every branch before draining: the Linux
        // cgroup (when available) and the Unix process group terminate
        // detached descendants before they can keep these pipes open or
        // mutate the workspace after this tool returns. Other Unix platforms
        // retain only the process-group best effort documented below.
        let cleanup_reason = match &end {
            End::TimedOut => EndReason::TimedOut,
            End::Cancelled => EndReason::Cancelled,
            End::Exited(_) | End::WaitFailed(_) => EndReason::Finished,
        };
        terminate_tree(
            &mut child,
            group_id,
            process_guard.containment(),
            &cancel,
            cleanup_reason,
        )
        .await;

        // Drain stdout and stderr concurrently under one shared deadline
        // (not two sequential one-second waits): held pipes on both
        // streams together consume at most DRAIN_TIMEOUT.
        let drain_deadline = tokio::time::Instant::now()
            .checked_add(DRAIN_TIMEOUT)
            .unwrap_or_else(tokio::time::Instant::now);
        let drain_stdout = drain_reader(&mut readers.stdout, drain_deadline);
        let drain_stderr = drain_reader(&mut readers.stderr, drain_deadline);
        let (stdout, stderr) = tokio::join!(drain_stdout, drain_stderr);
        let (stdout, stdout_lost) = stdout;
        let (stderr, stderr_lost) = stderr;
        let mut output = stdout.render();
        if !stderr.bytes.is_empty() {
            if !output.is_empty() {
                output.push('\n');
            }
            output.push_str("--- stderr ---\n");
            output.push_str(&stderr.render());
        }
        let mut is_error = false;
        let mut status = String::new();
        match end {
            End::Exited(exit) => {
                if !exit.success() {
                    is_error = true;
                    if let Some(code) = exit.code() {
                        status = format!("[exit code {code}]");
                    } else {
                        status = "[process terminated by signal]".into();
                    }
                }
            }
            End::TimedOut => {
                is_error = true;
                status = format!("[timed out after {timeout}s]");
            }
            End::Cancelled => {
                is_error = true;
                status = "[cancelled]".into();
            }
            End::WaitFailed(error) => {
                is_error = true;
                status = format!("[failed to wait for shell: {error}]");
            }
        }
        let suffix = compose_suffix(stdout_lost, stderr_lost, &status);
        output = truncate_command_output(&output);
        if !suffix.is_empty() {
            if !output.is_empty() {
                output.push('\n');
            }
            output.push_str(&suffix);
        }

        process_guard.disarm();
        ToolOutput {
            content: output,
            is_error,
            summary: match dir.as_deref() {
                Some(dir) => format!("bash: {} (in {dir})", first_line(&run_command)),
                None => format!("bash: {}", first_line(&run_command)),
            },
            images: Vec::new(),
        }
    }
}

/// Join the lost-output warning (if any) and the status marker (if any), each
/// on its own line, so the warning never runs into e.g. `[exit code 3]`.
fn compose_suffix(stdout_lost: bool, stderr_lost: bool, status: &str) -> String {
    let mut lines = Vec::new();
    if stdout_lost || stderr_lost {
        // A timed-out drain or panicked reader must not look like a command
        // that simply printed nothing.
        let which = match (stdout_lost, stderr_lost) {
            (true, true) => "stdout and stderr",
            (true, false) => "stdout",
            _ => "stderr",
        };
        lines.push(format!(
            "[warning: {which} output was lost or incomplete (reader timed out or failed)]"
        ));
    }
    if !status.is_empty() {
        lines.push(status.to_owned());
    }
    lines.join("\n")
}

/// Why the shell's tree is being ended. Kill-grace policy keys off this
/// rather than off whether the cancel token happens to be cancelled.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EndReason {
    /// The user cancelled: escalate to SIGKILL without a grace period.
    Cancelled,
    /// The deadline passed: SIGTERM, then SIGKILL after the grace period.
    TimedOut,
    /// The shell already finished; only clean up leftover descendants.
    Finished,
}

/// One pipe's reader task and the capture it fills as it goes. Bytes are
/// stored in the shared capture rather than returned at EOF, so a drain
/// timeout (a detached descendant still holding the pipe) or a reader panic
/// loses only what had not been read yet, not the command's whole output.
struct PipeReader {
    task: tokio::task::JoinHandle<()>,
    capture: Arc<Mutex<TailCapture>>,
}

/// Await one reader under the shared drain deadline. The flag is true when
/// the reader did not finish (timeout or panic), not merely when its capture
/// is empty; the bytes read so far are always returned.
async fn drain_reader(
    reader: &mut PipeReader,
    deadline: tokio::time::Instant,
) -> (TailCapture, bool) {
    let finished = matches!(
        tokio::time::timeout_at(deadline, &mut reader.task).await,
        Ok(Ok(()))
    );
    if !finished {
        reader.task.abort();
    }
    let capture = lock_capture(&reader.capture).clone();
    (capture, !finished)
}

/// Owns the asynchronous pipe readers. Tokio detaches a task when its
/// `JoinHandle` is merely dropped, so the explicit abort-on-drop behavior is
/// required when the bash execution future itself is cancelled or aborted.
struct ReaderTasks {
    stdout: PipeReader,
    stderr: PipeReader,
}

impl ReaderTasks {
    fn new(
        stdout: impl AsyncRead + Unpin + Send + 'static,
        stderr: impl AsyncRead + Unpin + Send + 'static,
    ) -> Self {
        let (stdout_pipe, stderr_pipe) = (
            Arc::new(Mutex::new(TailCapture::default())),
            Arc::new(Mutex::new(TailCapture::default())),
        );
        let stdout_task = tokio::spawn(read_bounded_tail(stdout, stdout_pipe.clone()));
        let stderr_task = tokio::spawn(read_bounded_tail(stderr, stderr_pipe.clone()));
        Self {
            stdout: PipeReader {
                task: stdout_task,
                capture: stdout_pipe,
            },
            stderr: PipeReader {
                task: stderr_task,
                capture: stderr_pipe,
            },
        }
    }
}

impl Drop for ReaderTasks {
    fn drop(&mut self) {
        self.stdout.task.abort();
        self.stderr.task.abort();
    }
}

fn lock_capture(capture: &Mutex<TailCapture>) -> std::sync::MutexGuard<'_, TailCapture> {
    // The reader only holds the lock while pushing a chunk, so a poisoned lock
    // still has the bytes read before the panic.
    capture.lock().unwrap_or_else(|error| error.into_inner())
}

#[derive(Default, Clone)]
struct TailCapture {
    bytes: Vec<u8>,
    omitted_lines: usize,
    truncated: bool,
}

impl TailCapture {
    fn render(&self) -> String {
        let body = String::from_utf8_lossy(&self.bytes);
        if self.truncated {
            format!(
                "[truncated while running: at least {} lines omitted]\n{body}",
                self.omitted_lines
            )
        } else {
            body.into_owned()
        }
    }
}

async fn read_bounded_tail<R: AsyncRead + Unpin>(mut reader: R, capture: Arc<Mutex<TailCapture>>) {
    let mut chunk = [0u8; 8 * 1024];
    while let Ok(read) = reader.read(&mut chunk).await {
        if read == 0 {
            break;
        }
        let mut capture = lock_capture(&capture);
        capture.bytes.extend_from_slice(&chunk[..read]);
        if capture.bytes.len() > MAX_BYTES {
            let drain = capture.bytes.len() - MAX_BYTES;
            let omitted = capture.bytes[..drain]
                .iter()
                .filter(|&&byte| byte == b'\n')
                .count();
            capture.omitted_lines += omitted;
            capture.bytes.drain(..drain);
            capture.truncated = true;
        }
        let line_count = capture.bytes.iter().filter(|&&byte| byte == b'\n').count();
        if line_count > MAX_LINES {
            let skip = line_count - MAX_LINES;
            let boundary = capture
                .bytes
                .iter()
                .enumerate()
                .filter(|(_, byte)| **byte == b'\n')
                .nth(skip - 1)
                .map_or(0, |(index, _)| index + 1);
            capture.bytes.drain(..boundary);
            capture.omitted_lines += skip;
            capture.truncated = true;
        }
    }
}

/// Keep the tail of a command's output.  Shell commands often print the useful
/// diagnostic at the end, so unlike read this intentionally discards the head.
pub fn truncate_command_output(output: &str) -> String {
    let mut start = 0usize;
    let mut omitted_lines = 0usize;
    let line_count = output.lines().count();

    if line_count > MAX_LINES {
        let to_skip = line_count - MAX_LINES;
        let mut skipped = 0;
        for (index, byte) in output.bytes().enumerate() {
            if byte == b'\n' {
                skipped += 1;
                if skipped == to_skip {
                    start = index + 1;
                    break;
                }
            }
        }
        omitted_lines += to_skip;
    }

    if output.len().saturating_sub(start) > MAX_BYTES {
        let tail_start = output.len() - MAX_BYTES;
        let mut boundary = tail_start;
        while boundary < output.len() && !output.is_char_boundary(boundary) {
            boundary += 1;
        }
        omitted_lines += output[start..boundary].lines().count();
        start = boundary;
    }

    if omitted_lines == 0 {
        return output.to_owned();
    }
    format!(
        "[truncated: {omitted_lines} lines omitted]\n{}",
        &output[start..]
    )
}

fn first_line(value: &str) -> &str {
    value.lines().next().unwrap_or(value)
}

/// Process containment kept for the lifetime of one shell invocation. Linux
/// owns a cgroup when available; Unix process groups remain the portable
/// best-effort fallback, and non-Unix platforms only kill the direct child.
/// The synchronous drop path is the last line of defense when the async
/// execution future is aborted before normal cleanup runs.
struct Containment {
    #[cfg(target_os = "linux")]
    cgroup: Option<CgroupGuard>,
}

impl Containment {
    #[cfg(target_os = "linux")]
    fn new(cgroup: Option<CgroupGuard>) -> Self {
        Self { cgroup }
    }

    #[cfg(not(target_os = "linux"))]
    fn new() -> Self {
        Self {}
    }

    fn kill(&self) {
        #[cfg(target_os = "linux")]
        if let Some(cgroup) = &self.cgroup {
            cgroup.kill();
        }
    }
}

/// Owns the shell's process group and, on Linux, its cgroup until all output
/// has drained. The cgroup is killed before the output drain, so a detached
/// descendant cannot retain the tool's pipes on the strong Linux path.
struct ProcessGroupGuard {
    group_id: Option<u32>,
    containment: Containment,
    armed: bool,
}

impl ProcessGroupGuard {
    fn new(group_id: Option<u32>, #[cfg(target_os = "linux")] cgroup: Option<CgroupGuard>) -> Self {
        Self {
            group_id,
            containment: Containment::new(
                #[cfg(target_os = "linux")]
                cgroup,
            ),
            armed: true,
        }
    }

    fn containment(&self) -> &Containment {
        &self.containment
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.containment.kill();
        #[cfg(unix)]
        if let Some(pgid) = self.group_id {
            // SAFETY: the group ID came from the shell created by this tool;
            // a negative PID targets only that process group.
            unsafe {
                libc::kill(-(pgid as libc::pid_t), libc::SIGKILL);
            }
        }
    }
}

#[cfg(unix)]
fn process_group_alive(pgid: u32) -> bool {
    if pgid == 0 {
        return false;
    }
    // SAFETY: signal 0 only probes the process group selected by our child ID.
    let result = unsafe { libc::kill(-(pgid as libc::pid_t), 0) };
    result == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// `child` is used to reap the directly manageable shell handle when the
/// group signal path is unavailable; on Unix the group signals do the
/// work and the caller waits on the shell separately.
async fn terminate_tree(
    child: &mut tokio::process::Child,
    group_id: Option<u32>,
    containment: &Containment,
    cancel: &CancellationToken,
    reason: EndReason,
) {
    containment.kill();
    #[cfg(unix)]
    {
        let _ = child;
        if let Some(pgid) = group_id {
            // SAFETY: `killpg`-equivalent via libc with the group's own
            // pgid; a negative pid targets the group, signals are
            // SIGTERM/SIGKILL constants. The pgid came from our own
            // spawned child, never from external input.
            unsafe {
                libc::kill(-(pgid as libc::pid_t), libc::SIGTERM);
            }
            // If the shell already exited, its group normally disappears
            // immediately. Only wait for the grace period when a descendant
            // is still holding the group, avoiding a fixed delay on ordinary
            // successful commands.
            if reason != EndReason::Cancelled && process_group_alive(pgid) {
                tokio::select! {
                    _ = tokio::time::sleep(KILL_GRACE) => {}
                    _ = cancel.cancelled() => {}
                }
            }
            if process_group_alive(pgid) {
                unsafe {
                    libc::kill(-(pgid as libc::pid_t), libc::SIGKILL);
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        // Fallback: kill the shell handle. This cannot reach already-detached
        // grandchildren, but the direct child must still be killed before the
        // timeout/cancellation branch waits for it.
        let _ = (group_id, cancel, reason);
        let _ = child.start_kill();
    }
}

fn error(summary: &str, content: &str) -> ToolOutput {
    ToolOutput {
        content: content.to_owned(),
        is_error: true,
        summary: summary.to_owned(),
        images: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn drain_reader_flags_timeout_and_panic_as_lost_output() {
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        let stuck_capture = Arc::new(Mutex::new(TailCapture::default()));
        let mut stuck = PipeReader {
            task: tokio::spawn(std::future::pending::<()>()),
            capture: stuck_capture.clone(),
        };
        lock_capture(&stuck_capture).bytes = b"partial".to_vec();
        let (capture, lost) = drain_reader(&mut stuck, deadline).await;
        assert!(lost, "timed-out drain must be reported");
        assert_eq!(
            capture.bytes, b"partial",
            "bytes read before the timeout must survive"
        );

        let panic_capture = Arc::new(Mutex::new(TailCapture::default()));
        let panic_writer = panic_capture.clone();
        let mut panicked = PipeReader {
            task: tokio::spawn(async move {
                lock_capture(&panic_writer).bytes = b"before panic".to_vec();
                tokio::task::yield_now().await;
                panic!("reader died")
            }),
            capture: panic_capture,
        };
        let (capture, lost) = drain_reader(
            &mut panicked,
            tokio::time::Instant::now() + Duration::from_secs(5),
        )
        .await;
        assert!(lost, "panicked reader must be reported");
        assert_eq!(capture.bytes, b"before panic");

        let ok_capture = Arc::new(Mutex::new(TailCapture {
            bytes: b"hi".to_vec(),
            ..TailCapture::default()
        }));
        let mut ok = PipeReader {
            task: tokio::spawn(async {}),
            capture: ok_capture,
        };
        let (capture, lost) = drain_reader(
            &mut ok,
            tokio::time::Instant::now() + Duration::from_secs(5),
        )
        .await;
        assert!(!lost);
        assert_eq!(capture.bytes, b"hi");
    }

    #[test]
    fn suffix_puts_warning_and_status_on_separate_lines() {
        assert_eq!(compose_suffix(false, false, ""), "");
        assert_eq!(
            compose_suffix(false, false, "[exit code 3]"),
            "[exit code 3]"
        );
        assert_eq!(
            compose_suffix(true, false, ""),
            "[warning: stdout output was lost or incomplete (reader timed out or failed)]"
        );
        assert_eq!(
            compose_suffix(true, true, "[exit code 3]"),
            "[warning: stdout and stderr output was lost or incomplete (reader timed out or failed)]\n[exit code 3]"
        );
        assert!(compose_suffix(false, true, "[cancelled]").starts_with("[warning: stderr "));
    }

    #[cfg(unix)]
    #[test]
    fn detached_marker_helper() {
        let Some(ready) = std::env::var_os("HARNESS_BASH_HELPER_READY") else {
            return;
        };
        let Some(marker) = std::env::var_os("HARNESS_BASH_HELPER_MARKER") else {
            return;
        };
        let Some(pid_path) = std::env::var_os("HARNESS_BASH_HELPER_PID") else {
            return;
        };
        let delay = std::env::var("HARNESS_BASH_HELPER_DELAY")
            .expect("helper delay")
            .parse::<u64>()
            .expect("helper delay is an integer");
        // This test executable is launched as an ordinary child of the shell;
        // setsid makes it the leader of a new session/process group without
        // relying on the non-portable external `setsid` utility.
        assert_eq!(unsafe { libc::setsid() }, unsafe { libc::getpid() });
        std::fs::write(&pid_path, format!("{}\n", std::process::id())).unwrap();
        std::fs::write(ready, b"ready").unwrap();
        std::thread::sleep(Duration::from_secs(delay));
        std::fs::write(marker, b"detached").unwrap();
    }

    #[cfg(unix)]
    fn shell_quote(value: &str) -> String {
        format!("'{}'", value.replace('\'', "'\\\"'\\\"'"))
    }

    #[tokio::test]
    async fn child_commands_do_not_inherit_herdr_tui_pane_identity() {
        // Set these on the child command, not the process, so this test is
        // safe even if other tests run while Harness itself is inside Herdr TUI.
        let mut command = Command::new("sh");
        command
            .arg("-c")
            .arg(concat!(
                "printf '%s\\n' ",
                "\"${HERDR_ENV-unset}\" \"${HERDR_PANE_ID-unset}\" ",
                "\"${HERDR_SOCKET_PATH-unset}\" \"${HERDR_BIN_PATH-unset}\" ",
                "\"${HARNESS_CHILD_ENV_TEST-unset}\"",
            ))
            .env("HERDR_ENV", "1")
            .env("HERDR_PANE_ID", "parent-pane")
            .env("HERDR_SOCKET_PATH", "/tmp/parent.sock")
            .env("HERDR_BIN_PATH", "/tmp/herdr")
            .env("HARNESS_CHILD_ENV_TEST", "kept");
        remove_herdr_tui_pane_env(&mut command);
        let output = command.output().await.unwrap();
        assert!(output.status.success());
        assert_eq!(
            String::from_utf8(output.stdout).unwrap(),
            "unset\nunset\nunset\nunset\nkept\n"
        );
    }

    #[tokio::test]
    async fn captures_stderr_and_exit_code() {
        let directory = tempfile::tempdir().unwrap();
        let output = BashTool::with_workspace_root(directory.path())
            .execute(
                json!({"command":"printf out; printf err >&2; exit 3"}),
                CancellationToken::new(),
            )
            .await;
        assert!(output.is_error);
        assert!(output.content.contains("out"));
        assert!(output.content.contains("--- stderr ---"));
        assert!(output.content.contains("[exit code 3]"));
    }

    #[tokio::test]
    async fn timeout_kills_command() {
        let directory = tempfile::tempdir().unwrap();
        let output = BashTool::with_workspace_root(directory.path())
            .execute(
                json!({"command":"sleep 2", "timeout": 1}),
                CancellationToken::new(),
            )
            .await;
        assert!(output.is_error);
        assert!(output.content.contains("timed out"));
    }

    #[test]
    fn truncates_to_tail() {
        let input = (0..2_100).map(|i| format!("{i}\n")).collect::<String>();
        let output = truncate_command_output(&input);
        assert!(output.starts_with("[truncated:"));
        assert!(output.contains("2099"));
        assert!(!output.contains("\n0\n"));
    }

    /// rtk is an optional external binary; tests that need it skip silently
    /// when it is not installed.
    async fn rtk_available() -> bool {
        Command::new("rtk")
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .map(|status| status.success())
            .unwrap_or(false)
    }

    #[tokio::test]
    async fn dir_argument_runs_command_in_subdirectory() {
        let directory = tempfile::tempdir().unwrap();
        let subdirectory = directory.path().join("src");
        std::fs::create_dir_all(&subdirectory).unwrap();
        let tool = BashTool::with_workspace_root(directory.path());
        let output = tool
            .execute(
                json!({"command": "printf ran > cwd-marker", "dir": "src"}),
                CancellationToken::new(),
            )
            .await;
        assert!(!output.is_error, "{}", output.content);
        assert_eq!(
            std::fs::read_to_string(subdirectory.join("cwd-marker")).unwrap(),
            "ran"
        );
        assert!(!directory.path().join("cwd-marker").exists());
        assert!(output.summary.contains("(in src)"));
    }

    #[tokio::test]
    async fn deleted_workspace_is_named_and_absolute_dir_still_works() {
        let parent = tempfile::tempdir().unwrap();
        let workspace = parent.path().join("renamed-away");
        std::fs::create_dir(&workspace).unwrap();
        let tool = BashTool::with_workspace_root(&workspace);
        std::fs::remove_dir(&workspace).unwrap();
        let output = tool
            .execute(json!({"command": "echo ok"}), CancellationToken::new())
            .await;
        assert!(output.is_error);
        assert!(
            output.content.contains("renamed-away no longer exists"),
            "{}",
            output.content
        );
        // The message's advice must hold.
        let output = tool
            .execute(
                json!({"command": "echo ok", "dir": parent.path().to_string_lossy()}),
                CancellationToken::new(),
            )
            .await;
        assert!(!output.is_error, "{}", output.content);
    }

    #[tokio::test]
    async fn dir_argument_accepts_absolute_paths_outside_workspace() {
        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let tool = BashTool::with_workspace_root(directory.path());
        let output = tool
            .execute(
                json!({
                    "command": "pwd",
                    "dir": outside.path().to_string_lossy(),
                }),
                CancellationToken::new(),
            )
            .await;
        assert!(!output.is_error, "{}", output.content);
        assert!(
            output.content.trim_end().ends_with(
                outside
                    .path()
                    .canonicalize()
                    .unwrap_or_else(|_| outside.path().to_path_buf())
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .as_ref()
            ),
            "{}",
            output.content
        );
        // An absolute path to a file (not a directory) is rejected.
        let file = outside.path().join("file.txt");
        std::fs::write(&file, "x").unwrap();
        let output = tool
            .execute(
                json!({"command": "pwd", "dir": file.to_string_lossy()}),
                CancellationToken::new(),
            )
            .await;
        assert!(output.is_error);
        assert!(output.content.contains("not a directory"));
    }

    #[tokio::test]
    async fn dir_argument_rejects_escape_and_missing_directories() {
        let directory = tempfile::tempdir().unwrap();
        let tool = BashTool::with_workspace_root(directory.path());
        let outside = tool
            .execute(
                json!({"command": "pwd", "dir": "../outside"}),
                CancellationToken::new(),
            )
            .await;
        assert!(outside.is_error);
        assert!(outside.content.contains("outside"));

        let missing = tool
            .execute(
                json!({"command": "pwd", "dir": "nope"}),
                CancellationToken::new(),
            )
            .await;
        assert!(missing.is_error);
        assert!(missing.content.contains("nope"));
    }

    /// The end-to-end rewrite test runs `git status` in the crate directory,
    /// so it also needs to be inside a git work tree.
    async fn git_work_tree_available() -> bool {
        Command::new("git")
            .arg("status")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_COMMON_DIR")
            .env_remove("GIT_INDEX_FILE")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .await
            .map(|status| status.success())
            .unwrap_or(false)
    }

    #[tokio::test]
    async fn rtk_enabled_tool_executes_rewritten_command() {
        if !rtk_available().await || !git_work_tree_available().await {
            return;
        }
        let cwd = std::env::current_dir().unwrap();
        let output = BashTool::with_rtk_and_workspace_root(true, &cwd)
            .execute(json!({"command": "git status"}), CancellationToken::new())
            .await;
        assert!(!output.is_error, "{}", output.content);
        // `rtk git status` prints a compact `* <branch>` header instead of
        // git's "On branch", proving the rewrite path ran.
        assert!(output.content.starts_with("* "), "{}", output.content);
        // The summary names the command that actually ran.
        assert_eq!(output.summary, "bash: rtk git status");
    }

    #[tokio::test]
    async fn rtk_enabled_tool_falls_back_for_unsupported_commands() {
        if !rtk_available().await {
            return;
        }
        let cwd = std::env::current_dir().unwrap();
        let output = BashTool::with_rtk_and_workspace_root(true, &cwd)
            .execute(json!({"command": "echo hi"}), CancellationToken::new())
            .await;
        assert!(!output.is_error);
        assert_eq!(output.content.trim(), "hi");
    }

    #[test]
    fn every_bash_invocation_is_exclusive() {
        // Even env-prefixed and Git helper commands - the old classifier's
        // read-only set - are exclusive now. Dedicated read/find/grep/
        // multigrep remain the optimized parallel path.
        for command in [
            "git status",
            "git log --oneline -5",
            "FOO=bar git status",
            "ls -la",
            "cat README.md",
            "echo hello",
            "cargo --version",
            "rg TODO src/",
            "cargo test",
            "rm -rf target",
            "echo hi > out.txt",
            "",
        ] {
            assert_eq!(
                command_concurrency(command),
                Concurrency::Exclusive,
                "{command:?} must be exclusive"
            );
        }
        // The tool-level classification agrees, with or without a command.
        let tool = BashTool::with_workspace_root("/tmp");
        assert_eq!(
            tool.concurrency(&json!({"command": "git status"})),
            Concurrency::Exclusive
        );
        assert_eq!(tool.concurrency(&json!({})), Concurrency::Exclusive);
    }

    #[tokio::test]
    async fn max_timeout_rejects_u64_max() {
        let directory = tempfile::tempdir().unwrap();
        let output = BashTool::with_workspace_root(directory.path())
            .execute(
                json!({"command": "echo hi", "timeout": u64::MAX}),
                CancellationToken::new(),
            )
            .await;
        assert!(
            output.is_error,
            "u64::MAX must not panic: {}",
            output.content
        );
        assert!(output.content.contains("timeout"), "{}", output.content);
    }

    #[cfg(target_os = "linux")]
    struct DetachedMarker {
        directory: tempfile::TempDir,
        ready: std::path::PathBuf,
        marker: std::path::PathBuf,
        pid: std::path::PathBuf,
    }

    #[cfg(target_os = "linux")]
    impl DetachedMarker {
        fn new() -> Option<Self> {
            // The production fallback is intentionally usable on hosts that
            // do not delegate cgroup v2. These tests specifically exercise
            // the stronger detached-descendant guarantee, so skip rather than
            // turn a host capability limitation into a flaky process leak.
            let cgroup = CgroupGuard::new("harness-bash")?;
            drop(cgroup);
            let directory = tempfile::tempdir().unwrap();
            Some(Self {
                ready: directory.path().join("ready"),
                marker: directory.path().join("marker"),
                pid: directory.path().join("pid"),
                directory,
            })
        }

        fn command(&self, delay: u64, tail: &str) -> String {
            let helper = shell_quote(&std::env::current_exe().unwrap().display().to_string());
            format!(
                "HARNESS_BASH_HELPER_READY={} HARNESS_BASH_HELPER_MARKER={} HARNESS_BASH_HELPER_PID={} HARNESS_BASH_HELPER_DELAY={} {} --exact bash::tests::detached_marker_helper --nocapture & while [ ! -f {} ]; do sleep 0.01; done; {}",
                shell_quote(&self.ready.display().to_string()),
                shell_quote(&self.marker.display().to_string()),
                shell_quote(&self.pid.display().to_string()),
                delay,
                helper,
                shell_quote(&self.ready.display().to_string()),
                tail,
            )
        }

        async fn wait_until_ready(&self) {
            let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
            while !self.ready.exists() {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "detached marker child did not become ready"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }

        async fn assert_marker_absent(&self) {
            let deadline = tokio::time::Instant::now() + Duration::from_millis(1_500);
            while tokio::time::Instant::now() < deadline {
                assert!(
                    !self.marker.exists(),
                    "detached descendant wrote after tool cleanup"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
    }

    #[cfg(target_os = "linux")]
    impl Drop for DetachedMarker {
        fn drop(&mut self) {
            if let Ok(text) = std::fs::read_to_string(&self.pid)
                && let Ok(pid) = text.trim().parse::<libc::pid_t>()
            {
                // The helper calls setsid, making its PID its process-group
                // ID. This is an unconditional test cleanup fallback for a
                // failed assertion or a shell-startup error.
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn detached_marker_is_killed_after_normal_shell_exit() {
        let Some(fixture) = DetachedMarker::new() else {
            return;
        };
        let output = BashTool::with_workspace_root(fixture.directory.path())
            .execute(
                json!({
                    "command": fixture.command(2, "exit 0"),
                    "timeout": 10,
                }),
                CancellationToken::new(),
            )
            .await;
        assert!(!output.is_error, "{}", output.content);
        fixture.assert_marker_absent().await;
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn detached_marker_is_killed_when_execution_future_is_dropped() {
        let Some(fixture) = DetachedMarker::new() else {
            return;
        };
        let command = fixture.command(2, "sleep 30");
        let tool = BashTool::with_workspace_root(fixture.directory.path());
        let task = tokio::spawn(async move {
            tool.execute(
                json!({"command": command, "timeout": 60}),
                CancellationToken::new(),
            )
            .await
        });
        fixture.wait_until_ready().await;
        task.abort();
        let _ = task.await;
        fixture.assert_marker_absent().await;
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn detached_marker_is_killed_on_timeout() {
        let Some(fixture) = DetachedMarker::new() else {
            return;
        };
        let output = BashTool::with_workspace_root(fixture.directory.path())
            .execute(
                json!({
                    "command": fixture.command(2, "sleep 30"),
                    "timeout": 1,
                }),
                CancellationToken::new(),
            )
            .await;
        assert!(output.is_error, "expected timeout: {}", output.content);
        assert!(output.content.contains("timed out"), "{}", output.content);
        fixture.assert_marker_absent().await;
    }

    #[cfg(target_os = "linux")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn detached_marker_is_killed_on_explicit_cancellation() {
        let Some(fixture) = DetachedMarker::new() else {
            return;
        };
        let cancel = CancellationToken::new();
        let tool = BashTool::with_workspace_root(fixture.directory.path());
        let cancel_task = cancel.clone();
        let command = fixture.command(2, "sleep 30");
        let task = tokio::spawn(async move {
            tool.execute(json!({"command": command, "timeout": 60}), cancel_task)
                .await
        });
        fixture.wait_until_ready().await;
        cancel.cancel();
        let output = task.await.unwrap();
        assert!(output.content.contains("cancelled"), "{}", output.content);
        fixture.assert_marker_absent().await;
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    struct DetachedChildCleanup {
        pid_file: std::path::PathBuf,
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    impl DetachedChildCleanup {
        fn kill(&self) {
            if let Ok(text) = std::fs::read_to_string(&self.pid_file)
                && let Ok(pid) = text.trim().parse::<libc::pid_t>()
            {
                // SAFETY: the helper called setsid, so its pid is also its
                // process-group id. Kill both the group and direct pid; the
                // direct signal also covers a race with session setup.
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        }
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    impl Drop for DetachedChildCleanup {
        fn drop(&mut self) {
            self.kill();
        }
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    #[tokio::test]
    async fn held_stdout_and_stderr_share_one_drain_deadline_without_cgroup() {
        // On Unix platforms without the Linux cgroup containment path, a
        // survivor detached into a new session can inherit both pipes. The
        // shared deadline still bounds Harness waiting (~1s): two sequential
        // per-stream waits would take ~2s instead. The cleanup guard is
        // required because this is an explicitly documented best-effort path.
        //
        // The survivor is backgrounded so the outer shell can exit; the
        // trailing `sleep 1` keeps the shell alive long enough for the
        // survivor to detach before group teardown signals the old group.
        // True timeline is ~1s (outer sleep) + ~1s (shared drain) ~= 2s:
        // an early EOF would finish at ~1s, sequential drains at ~3s.
        let directory = tempfile::tempdir().unwrap();
        let pid_file = directory.path().join("drain-survivor.pid");
        let cleanup = DetachedChildCleanup {
            pid_file: pid_file.clone(),
        };
        let ready = directory.path().join("drain-ready");
        let marker = directory.path().join("drain-marker");
        let helper = shell_quote(&std::env::current_exe().unwrap().display().to_string());
        let started = std::time::Instant::now();
        let output = BashTool::with_workspace_root(directory.path())
            .execute(
                json!({
                    "command": format!(
                        "echo shell-stdout; echo shell-stderr >&2; HARNESS_BASH_HELPER_READY={} HARNESS_BASH_HELPER_MARKER={} HARNESS_BASH_HELPER_PID={} HARNESS_BASH_HELPER_DELAY=15 {} --exact bash::tests::detached_marker_helper --nocapture & while [ ! -f {} ]; do sleep 0.01; done; sleep 1; exit 0",
                        shell_quote(&ready.display().to_string()),
                        shell_quote(&marker.display().to_string()),
                        shell_quote(&pid_file.display().to_string()),
                        helper,
                        shell_quote(&ready.display().to_string()),
                    ),
                    "timeout": 30,
                }),
                CancellationToken::new(),
            )
            .await;
        let elapsed = started.elapsed();
        // Kill the detached survivor before asserting. The guard also repeats
        // this cleanup during unwinding so a failed test cannot leak a
        // pipe-holding child into later tests.
        cleanup.kill();
        assert!(!output.is_error, "{}", output.content);
        assert!(
            output
                .content
                .contains("[warning: stdout and stderr output was lost or incomplete"),
            "{}",
            output.content
        );
        // What the command printed before the deadline must survive it.
        for expected in ["shell-stdout", "shell-stderr"] {
            assert!(output.content.contains(expected), "{}", output.content);
        }
        // The lower bound proves both pipes were actually held through the
        // drain (an early EOF would finish at ~1s); the upper bound proves
        // both streams shared one deadline instead of two sequential waits
        // (~3s).
        assert!(
            elapsed >= std::time::Duration::from_millis(1_500),
            "pipes were not actually held open: finished in {elapsed:?}"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(2_900),
            "stdout+stderr did not share one drain deadline: took {elapsed:?}"
        );
    }
}
