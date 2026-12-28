use crate::client::{HarnessClient, ServerHealth, ServerStatus};
use crate::config::Redactions;
use crate::config::{MAX_CONCURRENT_MCP_STARTUPS, McpServerConfig, McpTransportConfig};
use crate::http_client::BoundedHttpClient;
use crate::tool::{MAX_REMOTE_DEFINITION_BYTES, MAX_REMOTE_TOOLS, McpTool, validate_remote_tool};
use crate::{
    MCP_INITIALIZE_TIMEOUT, MCP_LIST_TIMEOUT, MCP_MAX_FRAME_BYTES, MCP_SHUTDOWN_TIMEOUT,
    MCP_STDERR_CHUNK_BYTES, McpError,
};
use futures_util::future::join_all;
use rmcp::ClientLifecycleMode;
use rmcp::model::{
    ClientNotification, ErrorData, JsonRpcMessage, PaginatedRequestParams, ProtocolVersion,
    RequestId, Tool as RemoteTool,
};
use rmcp::service::{
    RoleClient, RunningService, RxJsonRpcMessage, TxJsonRpcMessage,
    serve_client_with_lifecycle_and_ct,
};
use rmcp::transport::async_rw::AsyncRwTransport;
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use rmcp::transport::{StreamableHttpClientTransport, Transport, TransportAdapterIdentity};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::process::Stdio;
use std::sync::{Arc, Mutex as StdMutex};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncReadExt, ReadBuf};
use tokio::process::{Child, ChildStdin, ChildStdout};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tools::ToolRegistry;

/// Why the frame reader stopped. Kept distinct so an I/O failure is never
/// reported as an oversized frame (or vice versa).
#[derive(Clone, Debug, PartialEq, Eq)]
enum FrameFailure {
    /// A frame exceeded the configured byte limit.
    Overflow,
    /// The underlying reader failed.
    Io {
        kind: std::io::ErrorKind,
        message: String,
    },
}

/// Failure shared between the reader and its transport wrapper.
type FrameFailureSlot = Arc<StdMutex<Option<FrameFailure>>>;

/// A bounded newline-delimited reader for MCP stdio.
///
/// rmcp's normal async reader uses a growable line buffer before it invokes
/// serde. Keeping this guard below rmcp's `BufReader` means an overlong frame
/// fails while bytes are still in the transport, while complete valid frames
/// and arbitrary read boundaries retain the normal MCP framing semantics.
struct BoundedFrameReader<R> {
    inner: R,
    max_length: usize,
    frame_length: usize,
    pending: Vec<u8>,
    pending_start: usize,
    failed: Option<FrameFailure>,
    failure_signal: FrameFailureSlot,
    eof: bool,
}

impl<R> BoundedFrameReader<R> {
    #[cfg(test)]
    fn new(inner: R, max_length: usize) -> Self {
        Self::new_with_failure(inner, max_length, FrameFailureSlot::default())
    }

    fn new_with_failure(inner: R, max_length: usize, failure_signal: FrameFailureSlot) -> Self {
        Self {
            inner,
            max_length,
            frame_length: 0,
            pending: Vec::new(),
            pending_start: 0,
            failed: None,
            failure_signal,
            eof: false,
        }
    }

    fn fail(&mut self, failure: FrameFailure) {
        *self.failure_signal.lock().expect("frame failure lock") = Some(failure.clone());
        self.failed = Some(failure);
    }

    fn failure_error(&self) -> std::io::Error {
        match &self.failed {
            Some(FrameFailure::Io { kind, message }) => std::io::Error::new(*kind, message.clone()),
            _ => std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("MCP frame exceeds {} bytes", self.max_length),
            ),
        }
    }

    fn has_pending(&self) -> bool {
        self.pending_start < self.pending.len()
    }

    fn copy_pending(&mut self, buffer: &mut ReadBuf<'_>) {
        let available = &self.pending[self.pending_start..];
        let length = available.len().min(buffer.remaining());
        buffer.put_slice(&available[..length]);
        self.pending_start += length;
        if self.pending_start == self.pending.len() {
            self.pending.clear();
            self.pending_start = 0;
        }
    }

    fn process_chunk(&mut self, chunk: &[u8]) {
        for &byte in chunk {
            if byte == b'\n' {
                self.frame_length = 0;
                self.pending.push(byte);
            } else if self.frame_length >= self.max_length {
                // Do not retain the offending byte or any bytes after it. The
                // already pending prefix is delivered first, then the next
                // read reports the terminal framing error.
                self.fail(FrameFailure::Overflow);
                break;
            } else {
                self.frame_length += 1;
                self.pending.push(byte);
            }
        }
    }
}

impl<R: AsyncRead + Unpin> AsyncRead for BoundedFrameReader<R> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buffer: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        if buffer.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        if self.has_pending() {
            self.copy_pending(buffer);
            return Poll::Ready(Ok(()));
        }
        if self.failed.is_some() {
            return Poll::Ready(Err(self.failure_error()));
        }
        if self.eof {
            return Poll::Ready(Ok(()));
        }

        // A fixed temporary chunk is important: processing a read must not
        // allocate in proportion to an untrusted frame's eventual length.
        let mut chunk = [0u8; 4096];
        let mut chunk_buffer = ReadBuf::new(&mut chunk);
        match Pin::new(&mut self.inner).poll_read(cx, &mut chunk_buffer) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Err(error)) => {
                self.fail(FrameFailure::Io {
                    kind: error.kind(),
                    message: error.to_string(),
                });
                Poll::Ready(Err(error))
            }
            Poll::Ready(Ok(())) => {
                let filled = chunk_buffer.filled();
                if filled.is_empty() {
                    self.eof = true;
                    return Poll::Ready(Ok(()));
                }
                self.process_chunk(filled);
                if self.has_pending() {
                    self.copy_pending(buffer);
                    Poll::Ready(Ok(()))
                } else {
                    Poll::Ready(Err(self.failure_error()))
                }
            }
        }
    }
}

type BoundedMcpTransport =
    AsyncRwTransport<RoleClient, BoundedFrameReader<ChildStdout>, ChildStdin>;

/// Stdio transport using rmcp's protocol machinery with a pre-deserialization
/// frame guard. The child remains owned here so close and drop retain the
/// lifecycle guarantees of rmcp's regular child-process transport.
/// Strong process-tree scope for a stdio server, when the platform has one.
/// Linux uses a delegated cgroup v2 (a server that calls `setsid` cannot
/// leave it); elsewhere only the Unix process group applies. Windows has
/// neither here: only the direct child is killed.
#[cfg(target_os = "linux")]
type ProcessScope = Option<tools::process_scope::CgroupScope>;
#[cfg(not(target_os = "linux"))]
type ProcessScope = ();

/// Kill every remaining member of the scope and remove it.
fn release_scope(scope: &mut ProcessScope) {
    #[cfg(target_os = "linux")]
    drop(scope.take());
    #[cfg(not(target_os = "linux"))]
    let _ = scope;
}

struct BoundedStdioTransport {
    child: Option<Child>,
    /// Dropped (which kills every member and removes the cgroup) after the
    /// process group is signalled.
    scope: ProcessScope,
    /// The server's own process group (Unix), so launchers such as `npx` or
    /// `uvx` cannot leave workers or grandchildren behind after close/drop.
    process_group: Option<u32>,
    transport: BoundedMcpTransport,
    pending_requests: Arc<StdMutex<VecDeque<RequestId>>>,
    frame_failure: FrameFailureSlot,
}

impl BoundedStdioTransport {
    fn new(child: Child, stdout: ChildStdout, stdin: ChildStdin, scope: ProcessScope) -> Self {
        let frame_failure = FrameFailureSlot::default();
        let process_group = if cfg!(unix) { child.id() } else { None };
        Self {
            scope,
            process_group,
            child: Some(child),
            transport: AsyncRwTransport::new(
                BoundedFrameReader::new_with_failure(
                    stdout,
                    MCP_MAX_FRAME_BYTES,
                    frame_failure.clone(),
                ),
                stdin,
            ),
            pending_requests: Arc::new(StdMutex::new(VecDeque::new())),
            frame_failure,
        }
    }

    fn forget_response(&self, message: &RxJsonRpcMessage<RoleClient>) {
        let id = match message {
            JsonRpcMessage::Response(response) => Some(&response.id),
            JsonRpcMessage::Error(error) => error.id.as_ref(),
            _ => None,
        };
        let Some(id) = id else { return };
        let mut pending = self
            .pending_requests
            .lock()
            .expect("pending MCP requests lock");
        if let Some(index) = pending.iter().position(|pending_id| pending_id == id) {
            pending.remove(index);
        }
    }

    fn frame_failure_response(&self) -> Option<RxJsonRpcMessage<RoleClient>> {
        let failure = self
            .frame_failure
            .lock()
            .expect("frame failure lock")
            .clone()?;
        let id = self
            .pending_requests
            .lock()
            .expect("pending MCP requests lock")
            .pop_front()?;
        Some(JsonRpcMessage::error(
            match failure {
                FrameFailure::Overflow => ErrorData::invalid_request(
                    format!("MCP frame exceeds {MCP_MAX_FRAME_BYTES} bytes"),
                    None,
                ),
                FrameFailure::Io { message, .. } => {
                    ErrorData::internal_error(format!("MCP transport read failed: {message}"), None)
                }
            },
            Some(id),
        ))
    }
}

impl Transport<RoleClient> for BoundedStdioTransport {
    type Error = std::io::Error;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        let request_id = match &item {
            JsonRpcMessage::Request(request) => Some(request.id.clone()),
            _ => None,
        };
        if let Some(id) = &request_id {
            self.pending_requests
                .lock()
                .expect("pending MCP requests lock")
                .push_back(id.clone());
        }
        // A cancelled (or timed-out, then cancelled) request may never get a
        // response. Forget its id now: otherwise every cancelled call leaked
        // an entry, and a later frame failure could be reported against the
        // stale id instead of the request that actually failed.
        if let JsonRpcMessage::Notification(notification) = &item
            && let ClientNotification::CancelledNotification(cancelled) = &notification.notification
            && let Some(id) = &cancelled.params.request_id
        {
            let mut pending = self
                .pending_requests
                .lock()
                .expect("pending MCP requests lock");
            if let Some(index) = pending.iter().position(|pending_id| pending_id == id) {
                pending.remove(index);
            }
        }
        let pending_requests = self.pending_requests.clone();
        let send = self.transport.send(item);
        async move {
            let result = send.await;
            if result.is_err()
                && let Some(id) = request_id
            {
                let mut pending = pending_requests.lock().expect("pending MCP requests lock");
                if let Some(index) = pending.iter().position(|pending_id| pending_id == &id) {
                    pending.remove(index);
                }
            }
            result
        }
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        if let Some(message) = self.transport.receive().await {
            self.forget_response(&message);
            Some(message)
        } else {
            self.frame_failure_response()
        }
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        let transport_result = self.transport.close().await;
        self.finish_close(transport_result).await
    }
}

impl BoundedStdioTransport {
    /// Reap the child, sweep its process group, and release the scope, given
    /// the outcome of the transport shutdown. Every cleanup step runs even
    /// when an earlier one failed: a failed transport shutdown must not leave
    /// the child, its process group, or the cgroup scope behind. The first
    /// error is returned. Split out of `close` so tests can inject a failure.
    async fn finish_close(
        &mut self,
        transport_result: Result<(), std::io::Error>,
    ) -> Result<(), std::io::Error> {
        let Some(mut child) = self.child.take() else {
            release_scope(&mut self.scope);
            return transport_result;
        };
        let group = self.process_group.take();
        let reap_result = match tokio::time::timeout(Duration::from_secs(3), child.wait()).await {
            Ok(result) => result.map(|_| ()),
            Err(_) => {
                // Signal the group before reaping the leader: an unreaped
                // leader keeps the group ID from being reused.
                kill_process_group(group);
                match child.start_kill() {
                    Ok(()) => child.wait().await.map(|_| ()),
                    Err(error) => Err(error),
                }
            }
        };
        // Sweep descendants that outlived a graceful leader exit, including
        // ones that left the process group (cgroup, on Linux).
        kill_process_group(group);
        release_scope(&mut self.scope);
        first_error(transport_result, reap_result)
    }
}

/// Return the first failure of two sequential cleanup steps.
fn first_error<E>(first: Result<(), E>, second: Result<(), E>) -> Result<(), E> {
    first.and(second)
}

impl Drop for BoundedStdioTransport {
    fn drop(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        // The leader is not reaped yet, so the group ID is still reserved.
        kill_process_group(self.process_group.take());
        let _ = child.start_kill();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let _ = child.wait().await;
            });
        }
    }
}

/// SIGKILL every process in a stdio server's process group.
#[cfg(unix)]
fn kill_process_group(group: Option<u32>) {
    if let Some(group) = group.filter(|group| *group > 0)
        && let Ok(group) = libc::pid_t::try_from(group)
    {
        // SAFETY: the group ID is the PID of a child this runtime spawned with
        // `process_group(0)`; a negative PID targets only that group.
        unsafe {
            libc::kill(-group, libc::SIGKILL);
        }
    }
}

#[cfg(not(unix))]
fn kill_process_group(_group: Option<u32>) {}

/// Connected MCP servers for one agent/session. The runtime owns protocol and
/// child-process lifetimes; tools only retain cloneable request handles.
pub struct McpRuntime {
    servers: Vec<ConnectedServer>,
    failures: Vec<McpServerFailure>,
}

/// An optional (`required = false`) server that failed to start. The runtime
/// keeps going without it so one broken server cannot block every session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpServerFailure {
    pub name: String,
    /// Redacted failure text, including the tail of the server's stderr.
    pub message: String,
}

impl Drop for McpRuntime {
    fn drop(&mut self) {
        // Async shutdown is preferred, but assembly cancellation can drop a
        // partially built runtime. Abort diagnostic readers here; the bounded
        // stdio transport owns kill-on-drop child cleanup.
        for server in &mut self.servers {
            if let Some(task) = server.stderr_task.take() {
                task.abort();
            }
        }
    }
}

struct ConnectedServer {
    name: String,
    client: RunningService<RoleClient, HarnessClient>,
    tools: Vec<RemoteTool>,
    /// Server-supplied usage guidance, raw; bounded when registered.
    instructions: Option<String>,
    stderr_task: Option<StderrTask>,
    /// Configured secret values removed from this server's tool errors.
    redactions: Redactions,
    health: Arc<ServerHealth>,
}

impl McpRuntime {
    /// Connect every configured server and discover its complete static tool
    /// catalogue. Startup is atomic: a failure shuts down already connected
    /// servers before returning the named error.
    pub async fn connect(
        servers: &[McpServerConfig],
        workspace_root: &Path,
        cancel: CancellationToken,
    ) -> Result<Self, McpError> {
        let mut configs = servers.to_vec();
        configs.sort_by(|left, right| left.name.cmp(&right.name));
        crate::McpConfig {
            servers: configs.clone(),
        }
        .validate()?;
        let startup_cancel = cancel.child_token();
        let mut pending = configs.into_iter();
        let mut tasks = tokio::task::JoinSet::new();
        let mut connected = Self {
            servers: Vec::with_capacity(servers.len()),
            failures: Vec::new(),
        };
        let mut failure = None;
        loop {
            // Admit at most the configured connection bound at once. A completed
            // attempt frees its slot before another server (or process) is
            // started; sorting and validation happened before any launch.
            while tasks.len() < MAX_CONCURRENT_MCP_STARTUPS && !startup_cancel.is_cancelled() {
                let Some(server) = pending.next() else { break };
                let required = server.required;
                let workspace_root = workspace_root.to_path_buf();
                let server_cancel = startup_cancel.clone();
                tasks.spawn(async move {
                    let redactions = Redactions::for_server(&server);
                    connect_server(&server, &workspace_root, server_cancel)
                        .await
                        .map(|mut connected| {
                            connected.redactions = redactions.clone();
                            (server.name.clone(), connected)
                        })
                        .map_err(|error| (server.name.clone(), required, error.redact(&redactions)))
                });
            }
            if startup_cancel.is_cancelled() {
                failure = Some(McpError::operation("<mcp>", "initialize", "cancelled"));
                break;
            }
            if tasks.is_empty() {
                break;
            }
            tokio::select! {
                biased;
                _ = startup_cancel.cancelled() => {
                    failure = Some(McpError::operation("<mcp>", "initialize", "cancelled"));
                }
                result = tasks.join_next() => {
                    match result.expect("active connection task") {
                        Ok(Ok((_, server))) => connected.servers.push(server),
                        Ok(Err((name, required, error))) => {
                            if required || startup_cancel.is_cancelled() {
                                failure = Some(error);
                            } else {
                                tracing::warn!(server = %name, "optional MCP server failed to start");
                                connected.failures.push(McpServerFailure {
                                    name,
                                    message: failure_message(&error),
                                });
                            }
                        }
                        Err(error) => {
                            failure = Some(McpError::operation(
                                "<mcp>",
                                "initialize",
                                format!("connection task failed: {error}"),
                            ));
                        }
                    }
                }
            }
            if failure.is_some() {
                break;
            }
        }
        if let Some(error) = failure {
            startup_cancel.cancel();
            tasks.abort_all();
            // A task may have completed concurrently with failure. Retain
            // those clients for the same atomic shutdown as earlier ones.
            while let Some(result) = tasks.join_next().await {
                if let Ok(Ok((_, server))) = result {
                    connected.servers.push(server);
                }
            }
            connected.shutdown().await;
            return Err(error);
        }
        connected
            .servers
            .sort_by(|left, right| left.name.cmp(&right.name));
        connected
            .failures
            .sort_by(|left, right| left.name.cmp(&right.name));
        Ok(connected)
    }

    /// Apply an extra text filter (the host's secret masker) to everything
    /// server-supplied that later reaches the model or the user. Call before
    /// [`Self::register_into`].
    pub fn mask_diagnostics(&mut self, mask: impl Fn(&str) -> String) {
        for failure in &mut self.failures {
            failure.message = mask(&failure.message);
        }
        for server in &mut self.servers {
            server.instructions = server.instructions.take().map(|text| mask(&text));
        }
    }

    /// Optional servers that failed to start, in name order.
    pub fn failures(&self) -> &[McpServerFailure] {
        &self.failures
    }

    /// Current status of the named server, or `None` if it is unknown. A
    /// transport that died since the last call is detected here.
    pub fn server_status(&self, name: &str) -> Option<ServerStatus> {
        let server = self.servers.iter().find(|server| server.name == name)?;
        if server.client.peer().is_transport_closed() {
            server.health.mark_failed();
        }
        Some(server.health.status())
    }

    /// Names of servers that need a new connection: those whose transport
    /// died since startup and, with `include_all`, optional servers that
    /// failed to start and servers that announced a changed tool catalogue
    /// (which is only refreshed by reconnecting). Name order. Detects a dead
    /// transport here, so this may mark a server `Failed`.
    pub fn unhealthy_servers(&self, include_all: bool) -> Vec<String> {
        let mut names: Vec<String> = self
            .servers
            .iter()
            .filter(|server| {
                if server.client.peer().is_transport_closed() {
                    server.health.mark_failed();
                }
                server.health.status() == ServerStatus::Failed
                    || (include_all && server.health.tools_stale())
            })
            .map(|server| server.name.clone())
            .collect();
        if include_all {
            names.extend(self.failures.iter().map(|failure| failure.name.clone()));
        }
        names.sort();
        names.dedup();
        names
    }

    /// Swap in the servers of `replacement`, a runtime connected for a subset
    /// of this one's names, replacing same-named connections and startup
    /// failures. Returns a runtime holding everything that was replaced, so
    /// the caller can shut it down outside any lock, or merge it back to undo
    /// the swap.
    ///
    /// A failure in `replacement` updates a recorded startup failure, but a
    /// server that is still connected in this runtime is left in place: its
    /// tools keep failing fast and it stays eligible for another retry
    /// instead of turning into a startup failure.
    pub fn merge(&mut self, mut replacement: McpRuntime) -> McpRuntime {
        let mut displaced = McpRuntime {
            servers: Vec::new(),
            failures: Vec::new(),
        };
        for server in std::mem::take(&mut replacement.servers) {
            if let Some(index) = self.servers.iter().position(|old| old.name == server.name) {
                displaced.servers.push(self.servers.swap_remove(index));
            }
            if let Some(index) = self.failures.iter().position(|old| old.name == server.name) {
                displaced.failures.push(self.failures.swap_remove(index));
            }
            self.servers.push(server);
        }
        for failure in std::mem::take(&mut replacement.failures) {
            if self
                .servers
                .iter()
                .any(|server| server.name == failure.name)
            {
                continue;
            }
            if let Some(index) = self
                .failures
                .iter()
                .position(|old| old.name == failure.name)
            {
                displaced.failures.push(self.failures.swap_remove(index));
            }
            self.failures.push(failure);
        }
        self.servers
            .sort_by(|left, right| left.name.cmp(&right.name));
        self.failures
            .sort_by(|left, right| left.name.cmp(&right.name));
        displaced
    }

    /// Undo a [`Self::merge`]: put the entries of `previous` (the runtime
    /// `merge` returned) back verbatim, replacing whatever now holds those
    /// names. Returns the entries that were replaced, for shutdown outside any
    /// lock.
    pub fn restore(&mut self, mut previous: McpRuntime) -> McpRuntime {
        let mut replaced = McpRuntime {
            servers: Vec::new(),
            failures: Vec::new(),
        };
        for server in std::mem::take(&mut previous.servers) {
            if let Some(index) = self.servers.iter().position(|old| old.name == server.name) {
                replaced.servers.push(self.servers.swap_remove(index));
            }
            if let Some(index) = self.failures.iter().position(|old| old.name == server.name) {
                replaced.failures.push(self.failures.swap_remove(index));
            }
            self.servers.push(server);
        }
        for failure in std::mem::take(&mut previous.failures) {
            if let Some(index) = self.servers.iter().position(|old| old.name == failure.name) {
                replaced.servers.push(self.servers.swap_remove(index));
            }
            if let Some(index) = self
                .failures
                .iter()
                .position(|old| old.name == failure.name)
            {
                replaced.failures.push(self.failures.swap_remove(index));
            }
            self.failures.push(failure);
        }
        self.servers
            .sort_by(|left, right| left.name.cmp(&right.name));
        self.failures
            .sort_by(|left, right| left.name.cmp(&right.name));
        replaced
    }

    /// True when the server sent `tools/list_changed`; the registered tools
    /// are not refreshed until the session reconnects.
    pub fn tools_stale(&self, name: &str) -> Option<bool> {
        let server = self.servers.iter().find(|server| server.name == name)?;
        Some(server.health.tools_stale())
    }

    /// Register all discovered remote tools into a registry. The caller must
    /// retain this runtime until every resulting agent tool call has completed.
    /// Register all discovered remote tools into a registry. The caller must
    /// retain this runtime until every resulting agent tool call has completed.
    pub fn register_into(&self, registry: &mut ToolRegistry) -> Result<(), McpError> {
        for failure in &self.failures {
            registry.register_mcp_server(tools::McpServerInfo {
                name: failure.name.clone(),
                instructions: None,
                failure: Some(failure.message.clone()),
            });
        }
        for server in &self.servers {
            // Server text is untrusted: strip control characters, cap it, and
            // remove configured secrets before it reaches the model.
            let instructions = server
                .instructions
                .as_deref()
                .map(|text| crate::tool::truncate(&crate::tool::sanitize_description(text), 1024))
                .map(|text| server.redactions.apply(&text))
                .filter(|text| !text.trim().is_empty());
            registry.register_mcp_server(tools::McpServerInfo {
                name: server.name.clone(),
                instructions,
                failure: None,
            });
            for remote in &server.tools {
                registry.register(Box::new(McpTool::new(
                    &server.name,
                    remote.clone(),
                    server.client.peer().clone(),
                    server.redactions.clone(),
                    server.health.clone(),
                )?))?;
            }
        }
        Ok(())
    }

    /// Close protocol services, reap stdio children, and stop stderr readers
    /// under one global deadline rather than one timeout per server.
    pub async fn shutdown(mut self) {
        let mut servers = std::mem::take(&mut self.servers);
        // Stop diagnostic readers before moving the services into concurrent
        // close futures. This also prevents a global shutdown timeout from
        // dropping JoinHandles and detaching stderr tasks.
        for server in &mut servers {
            server.health.mark_closed();
            if let Some(task) = server.stderr_task.take() {
                task.abort();
            }
        }
        let closes = servers.into_iter().map(|mut server| async move {
            let _ = server.client.close_with_timeout(MCP_SHUTDOWN_TIMEOUT).await;
        });
        let _ = tokio::time::timeout(MCP_SHUTDOWN_TIMEOUT, join_all(closes)).await;
        // Dropping the services after the global deadline releases their
        // transports; the configured child process uses kill-on-drop below.
    }
}

/// Failure text for a skipped server: the operation message without the
/// repeated server prefix, so it reads well in the roster.
fn failure_message(error: &McpError) -> String {
    match error {
        McpError::Operation {
            operation, message, ..
        } => match message.split_once("; stderr: ") {
            // Lead with what the server said: that is the actionable part.
            Some((rest, stderr)) => format!("{stderr} ({operation}: {rest})"),
            None => format!("{operation}: {message}"),
        },
        other => other.to_string(),
    }
}

async fn connect_server(
    server: &McpServerConfig,
    workspace_root: &Path,
    cancel: CancellationToken,
) -> Result<ConnectedServer, McpError> {
    match &server.transport {
        McpTransportConfig::Stdio {
            command,
            args,
            env,
            cwd,
        } => {
            let mut command = tokio::process::Command::new(command);
            // Own a process group so close and drop can stop the whole tree.
            #[cfg(unix)]
            command.process_group(0);
            // On Linux, also own a cgroup when this process has a delegated
            // cgroup v2 subtree: membership survives `setsid`.
            #[cfg(target_os = "linux")]
            let scope = tools::process_scope::CgroupScope::new("harness-mcp");
            #[cfg(target_os = "linux")]
            if let Some(scope) = scope.as_ref() {
                let procs = scope.procs_cstring();
                // SAFETY: the hook only performs the async-signal-safe open,
                // write, and close calls between fork and exec. A failed
                // attach keeps the server running with its process group.
                unsafe {
                    command.pre_exec(move || {
                        let _ = tools::process_scope::attach_current_process(&procs);
                        Ok(())
                    });
                }
            }
            #[cfg(not(target_os = "linux"))]
            let scope = ();
            command
                .kill_on_drop(true)
                .args(args)
                // Relative paths resolve against the workspace; an absolute
                // `cwd` replaces it under `join`.
                .current_dir(match cwd {
                    Some(cwd) => workspace_root.join(cwd),
                    None => workspace_root.to_path_buf(),
                })
                .envs(env)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = command
                .spawn()
                .map_err(|error| McpError::operation(&server.name, "initialize", error))?;
            let stdin = child.stdin.take().ok_or_else(|| {
                McpError::operation(&server.name, "initialize", "MCP child stdin was not piped")
            })?;
            let stdout = child.stdout.take().ok_or_else(|| {
                McpError::operation(&server.name, "initialize", "MCP child stdout was not piped")
            })?;
            let stderr = child.stderr.take();
            let transport = BoundedStdioTransport::new(child, stdout, stdin, scope);
            let tail = StderrTail::new(Redactions::for_server(server));
            let stderr_task =
                stderr.map(|stderr| spawn_stderr_reader(server.name.clone(), stderr, tail.clone()));
            connect_transport(
                server,
                workspace_root,
                cancel,
                transport,
                stderr_task,
                ClientLifecycleMode::Initialize,
            )
            .await
            .map_err(|failure| {
                let mut error = failure.into_error();
                if let (McpError::Operation { message, .. }, Some(tail)) =
                    (&mut error, tail.render())
                {
                    message.push_str(&format!("; stderr: {tail}"));
                }
                error
            })
        }
        McpTransportConfig::Http { url, headers } => {
            let headers = headers
                .iter()
                .map(|(name, value)| {
                    let name = http::HeaderName::try_from(name).map_err(|_| {
                        McpError::operation(&server.name, "initialize", "invalid HTTP header name")
                    })?;
                    let value = http::HeaderValue::try_from(value).map_err(|_| {
                        McpError::operation(&server.name, "initialize", "invalid HTTP header value")
                    })?;
                    Ok((name, value))
                })
                .collect::<Result<HashMap<_, _>, McpError>>()?;
            // rmcp's reqwest client reads JSON and error bodies without a
            // byte cap; the bounded client applies the frame limit to every
            // response body before parsing.
            let client = BoundedHttpClient::new(MCP_MAX_FRAME_BYTES)
                .map_err(|error| McpError::operation(&server.name, "initialize", error))?;
            let make_transport = || {
                let config = StreamableHttpClientTransportConfig::with_uri(url.clone())
                    .custom_headers(headers.clone())
                    .max_sse_event_size(MCP_MAX_FRAME_BYTES);
                StreamableHttpClientTransport::with_client(client.clone(), config)
            };
            let result = connect_transport(
                server,
                workspace_root,
                cancel.clone(),
                make_transport(),
                None,
                ClientLifecycleMode::Auto {
                    preferred_versions: vec![ProtocolVersion::V_2026_07_28],
                    legacy_version: Some(ProtocolVersion::V_2025_11_25),
                },
            )
            .await;

            // Some legacy Streamable HTTP servers close a stateless request
            // when they receive the newer server/discover method; others
            // reject it at the HTTP layer (for example safari-mcp answers a
            // sessionless non-initialize request with `400 No valid session`).
            // rmcp's Auto mode can fall back after a JSON-RPC rejection, but
            // not after either of these; reconnect before using legacy
            // initialization.
            if matches!(&result, Err(ConnectFailure::DiscoveryUnsupported(_)))
                && !cancel.is_cancelled()
            {
                tracing::debug!(
                    server = %server.name,
                    "MCP discovery connection closed; retrying legacy initialization"
                );
                return connect_transport(
                    server,
                    workspace_root,
                    cancel,
                    make_transport(),
                    None,
                    ClientLifecycleMode::Initialize,
                )
                .await
                .map_err(ConnectFailure::into_error);
            }
            result.map_err(ConnectFailure::into_error)
        }
    }
}

/// Why a connection attempt failed. The discovery-closed case is a distinct
/// variant so the legacy-HTTP fallback is decided structurally, not by
/// matching rendered error text.
enum ConnectFailure {
    /// The server closed the transport or rejected the HTTP request for
    /// `server/discover`, which marks a legacy server that only understands
    /// `initialize`.
    DiscoveryUnsupported(McpError),
    Other(McpError),
}

impl ConnectFailure {
    fn into_error(self) -> McpError {
        match self {
            Self::DiscoveryUnsupported(error) | Self::Other(error) => error,
        }
    }
}

impl From<McpError> for ConnectFailure {
    fn from(error: McpError) -> Self {
        Self::Other(error)
    }
}

/// Classify an rmcp initialization error by variant.
fn classify_initialize_error(
    server: &str,
    error: rmcp::service::ClientInitializeError,
) -> ConnectFailure {
    let unsupported = discovery_unsupported(&error);
    let error = McpError::operation(server, "initialize", error);
    if unsupported {
        ConnectFailure::DiscoveryUnsupported(error)
    } else {
        ConnectFailure::Other(error)
    }
}

/// Whether a failed `server/discover` exchange means the server only speaks
/// the legacy `initialize` lifecycle: the connection closed while awaiting
/// the response, or the HTTP layer rejected the request with a client error.
/// Legacy servers commonly refuse any sessionless request other than
/// `initialize` with a 4xx whose body is not a correlatable JSON-RPC error
/// (`"id": null`), which the HTTP client surfaces as an unexpected response.
/// Falling back is cheap and safe: if the server is genuinely broken, the
/// legacy attempt fails too and reports its own error.
fn discovery_unsupported(error: &rmcp::service::ClientInitializeError) -> bool {
    use rmcp::service::ClientInitializeError;
    use rmcp::transport::streamable_http_client::StreamableHttpError;
    match error {
        ClientInitializeError::ConnectionClosed(context) => context == "discover response",
        ClientInitializeError::TransportError { error, context }
            if context == "send discover request" =>
        {
            match error
                .error
                .downcast_ref::<StreamableHttpError<reqwest::Error>>()
            {
                Some(StreamableHttpError::HttpStatus(status)) => {
                    (400..500).contains(&status.status)
                }
                // The HTTP client renders rejected responses as
                // `HTTP <code> <reason>: <body>`; only 4xx implies "unsupported".
                Some(StreamableHttpError::UnexpectedServerResponse(text)) => {
                    text.starts_with("HTTP 4")
                }
                _ => false,
            }
        }
        _ => false,
    }
}

async fn connect_transport<T>(
    server: &McpServerConfig,
    workspace_root: &Path,
    cancel: CancellationToken,
    transport: T,
    stderr_task: Option<StderrTask>,
    lifecycle: ClientLifecycleMode,
) -> Result<ConnectedServer, ConnectFailure>
where
    T: Transport<RoleClient> + 'static,
    T::Error: std::error::Error + Send + Sync + 'static,
{
    let health = Arc::new(ServerHealth::default());
    let handler = match HarnessClient::new(workspace_root, health.clone()) {
        Ok(handler) => handler,
        Err(error) => {
            abort_stderr_task(stderr_task).await;
            return Err(error.into());
        }
    };
    let server_cancel = cancel.child_token();
    let initialize = tokio::time::timeout(
        MCP_INITIALIZE_TIMEOUT,
        serve_client_with_lifecycle_and_ct::<_, _, _, TransportAdapterIdentity>(
            handler,
            transport,
            lifecycle,
            server_cancel.clone(),
        ),
    );
    tokio::pin!(initialize);
    let mut client = tokio::select! {
        _ = server_cancel.cancelled() => {
            server_cancel.cancel();
            abort_stderr_task(stderr_task).await;
            return Err(McpError::operation(&server.name, "initialize", "cancelled").into());
        }
        result = &mut initialize => match result {
            Ok(Ok(client)) => client,
            Ok(Err(error)) => {
                drain_stderr_task(stderr_task).await;
                return Err(classify_initialize_error(&server.name, error));
            }
            Err(_) => {
                server_cancel.cancel();
                abort_stderr_task(stderr_task).await;
                return Err(McpError::operation(
                    &server.name,
                    "initialize",
                    "request timed out",
                )
                .into());
            }
        }
    };
    let tools = match list_tools_bounded(&client, &server.name, &server_cancel).await {
        Ok(tools) => tools,
        Err(error) => {
            server_cancel.cancel();
            if !cancel.is_cancelled() {
                let _ = client.close_with_timeout(MCP_SHUTDOWN_TIMEOUT).await;
            }
            abort_stderr_task(stderr_task).await;
            return Err(error.into());
        }
    };
    tracing::debug!(server = %server.name, tools = tools.len(), "connected MCP server");
    let instructions = client
        .peer_info()
        .and_then(|info| info.instructions.clone());
    Ok(ConnectedServer {
        name: server.name.clone(),
        client,
        tools,
        instructions,
        stderr_task,
        redactions: Redactions::default(),
        health,
    })
}

/// Stderr reader task that is aborted when dropped. Startup futures can be
/// dropped mid-connection (cancellation, or a sibling server failing); a
/// plain `JoinHandle` would then detach the reader, and a surviving
/// descendant holding the pipe would keep it alive.
struct StderrTask(Option<JoinHandle<()>>);

/// Last few stderr lines of a stdio server, kept so a startup failure can
/// say why (e.g. "No .tinysearch/ found") rather than just "closed".
#[derive(Clone, Default)]
struct StderrTail {
    lines: Arc<std::sync::Mutex<std::collections::VecDeque<String>>>,
    /// Applied to each complete line before any display truncation, so a
    /// limit can never cut a secret in half and slip past exact-match redaction.
    redactions: Redactions,
}

/// Longest stderr line inspected. A longer line is dropped whole rather than
/// truncated, because a truncated secret would not match its redaction.
const STDERR_LINE_MAX_BYTES: usize = 8 * 1024;

const STDERR_TAIL_LINES: usize = 5;
const STDERR_TAIL_LINE_CHARS: usize = 200;
/// How long a failed startup waits for the dying child's stderr to drain.
const STDERR_DRAIN_GRACE: Duration = Duration::from_millis(250);

impl StderrTail {
    fn new(redactions: Redactions) -> Self {
        Self {
            lines: Arc::default(),
            redactions,
        }
    }

    /// Record one line; `overflowed` means bytes past the cap were dropped.
    fn push_line(&self, bytes: &[u8], overflowed: bool) {
        let redacted = if overflowed {
            "[stderr line too long]".to_owned()
        } else {
            self.redactions.apply(&String::from_utf8_lossy(bytes))
        };
        let text: String = redacted
            .chars()
            .filter(|c| !c.is_control())
            .take(STDERR_TAIL_LINE_CHARS)
            .collect();
        let text = text.trim();
        if text.is_empty() {
            return;
        }
        let mut lines = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        if lines.len() == STDERR_TAIL_LINES {
            lines.pop_front();
        }
        lines.push_back(text.to_owned());
    }

    fn render(&self) -> Option<String> {
        let lines = self.lines.lock().unwrap_or_else(|e| e.into_inner());
        (!lines.is_empty()).then(|| lines.iter().cloned().collect::<Vec<_>>().join(" | "))
    }
}

impl StderrTask {
    /// Give the reader a short grace period to reach EOF (the child is
    /// usually already dead), then stop it.
    async fn drain_then_stop(mut self) {
        if let Some(mut task) = self.0.take()
            && tokio::time::timeout(STDERR_DRAIN_GRACE, &mut task)
                .await
                .is_err()
        {
            task.abort();
            let _ = task.await;
        }
    }

    fn abort(mut self) {
        if let Some(task) = self.0.take() {
            task.abort();
        }
    }

    async fn stop(mut self) {
        if let Some(task) = self.0.take() {
            task.abort();
            let _ = task.await;
        }
    }
}

impl Drop for StderrTask {
    fn drop(&mut self) {
        if let Some(task) = self.0.take() {
            task.abort();
        }
    }
}

fn spawn_stderr_reader(
    name: String,
    mut stderr: tokio::process::ChildStderr,
    tail: StderrTail,
) -> StderrTask {
    StderrTask(Some(tokio::spawn(async move {
        let mut buffer = [0u8; MCP_STDERR_CHUNK_BYTES];
        let mut bytes = 0usize;
        let mut line = Vec::new();
        let mut overflowed = false;
        while let Ok(read) = stderr.read(&mut buffer).await {
            if read == 0 {
                break;
            }
            bytes = bytes.saturating_add(read);
            for &byte in &buffer[..read] {
                if byte == b'\n' {
                    tail.push_line(&line, overflowed);
                    line.clear();
                    overflowed = false;
                } else if line.len() < STDERR_LINE_MAX_BYTES {
                    line.push(byte);
                } else {
                    overflowed = true;
                }
            }
        }
        tail.push_line(&line, overflowed);
        if bytes > 0 {
            tracing::debug!(server = %name, bytes, "MCP server emitted stderr");
        }
    })))
}

async fn list_tools_bounded(
    client: &RunningService<RoleClient, HarnessClient>,
    server: &str,
    cancel: &CancellationToken,
) -> Result<Vec<RemoteTool>, McpError> {
    let deadline = tokio::time::Instant::now()
        .checked_add(MCP_LIST_TIMEOUT)
        .ok_or_else(|| McpError::operation(server, "tools/list", "deadline overflow"))?;
    let mut tools = Vec::new();
    let mut total_bytes = 0usize;
    let mut cursor = None;
    loop {
        let page = tokio::select! {
            _ = cancel.cancelled() => {
                return Err(McpError::operation(server, "tools/list", "cancelled"));
            }
            result = tokio::time::timeout_at(
                deadline,
                client
                    .peer()
                    .list_tools(Some(PaginatedRequestParams::default().with_cursor(cursor))),
            ) => result
                .map_err(|_| McpError::operation(server, "tools/list", "request timed out"))?
                .map_err(|error| McpError::operation(server, "tools/list", error))?,
        };
        for tool in page.tools {
            if tools.len() >= MAX_REMOTE_TOOLS {
                return Err(McpError::Operation {
                    server: server.into(),
                    operation: "tools/list",
                    message: format!("tool catalogue exceeds limit of {MAX_REMOTE_TOOLS} entries"),
                });
            }
            total_bytes = total_bytes.saturating_add(validate_remote_tool(server, &tool)?);
            if total_bytes > MAX_REMOTE_DEFINITION_BYTES {
                return Err(McpError::Operation {
                    server: server.into(),
                    operation: "tools/list",
                    message: format!(
                        "tool catalogue exceeds definition limit of {MAX_REMOTE_DEFINITION_BYTES} bytes"
                    ),
                });
            }
            tools.push(tool);
        }
        cursor = page.next_cursor;
        if cursor.is_none() {
            return Ok(tools);
        }
    }
}

async fn drain_stderr_task(task: Option<StderrTask>) {
    if let Some(task) = task {
        task.drain_then_stop().await;
    }
}

async fn abort_stderr_task(task: Option<StderrTask>) {
    if let Some(task) = task {
        task.stop().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct ChunkedReader {
        data: Vec<u8>,
        position: usize,
        chunk_size: usize,
    }

    impl ChunkedReader {
        fn new(data: impl Into<Vec<u8>>, chunk_size: usize) -> Self {
            assert!(chunk_size > 0);
            Self {
                data: data.into(),
                position: 0,
                chunk_size,
            }
        }
    }

    impl AsyncRead for ChunkedReader {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buffer: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            if self.position == self.data.len() {
                return Poll::Ready(Ok(()));
            }
            let length = (self.data.len() - self.position)
                .min(self.chunk_size)
                .min(buffer.remaining());
            buffer.put_slice(&self.data[self.position..self.position + length]);
            self.position += length;
            Poll::Ready(Ok(()))
        }
    }

    async fn read_guarded<R: AsyncRead + Unpin>(reader: R) -> (Vec<u8>, Option<io::Error>) {
        let mut reader = reader;
        let mut output = Vec::new();
        let mut buffer = [0u8; 32];
        loop {
            match reader.read(&mut buffer).await {
                Ok(0) => return (output, None),
                Ok(length) => output.extend_from_slice(&buffer[..length]),
                Err(error) => return (output, Some(error)),
            }
        }
    }

    #[tokio::test]
    async fn frame_limit_allows_exact_boundary_and_resets_after_newline() {
        let reader =
            BoundedFrameReader::new(ChunkedReader::new(b"12345678\nok\r\n".to_vec(), 1), 8);
        let (output, error) = read_guarded(reader).await;
        assert_eq!(output, b"12345678\nok\r\n");
        assert!(error.is_none());
    }

    #[tokio::test]
    async fn oversized_single_chunk_fails_before_the_delimiter() {
        let reader = BoundedFrameReader::new(ChunkedReader::new(b"123456789\n", 64), 8);
        let (output, error) = read_guarded(reader).await;
        assert_eq!(output, b"12345678");
        let error = error.expect("frame must be rejected");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[tokio::test]
    async fn oversized_frame_split_across_chunks_fails_without_growing_pending_data() {
        let reader = BoundedFrameReader::new(ChunkedReader::new(b"123456789\n", 1), 8);
        let (output, error) = read_guarded(reader).await;
        assert_eq!(output, b"12345678");
        let error = error.expect("chunked frame must be rejected");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn first_cleanup_error_wins_and_a_later_error_surfaces_alone() {
        assert_eq!(first_error::<&str>(Ok(()), Ok(())), Ok(()));
        assert_eq!(first_error(Err("a"), Err("b")), Err("a"));
        assert_eq!(first_error(Err("a"), Ok(())), Err("a"));
        assert_eq!(first_error(Ok(()), Err("b")), Err("b"));
    }

    struct FailingReader;

    impl AsyncRead for FailingReader {
        fn poll_read(
            self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            _buffer: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            Poll::Ready(Err(io::Error::new(io::ErrorKind::BrokenPipe, "pipe gone")))
        }
    }

    #[tokio::test]
    async fn io_errors_are_not_reported_as_oversized_frames() {
        let slot = FrameFailureSlot::default();
        let mut reader = BoundedFrameReader::new_with_failure(FailingReader, 8, slot.clone());
        let mut byte = [0u8; 1];
        for _ in 0..2 {
            let error = reader.read(&mut byte).await.expect_err("io error");
            assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
            assert!(!error.to_string().contains("exceeds"), "{error}");
        }
        assert!(matches!(
            slot.lock().unwrap().clone(),
            Some(FrameFailure::Io {
                kind: io::ErrorKind::BrokenPipe,
                ..
            })
        ));
    }

    #[tokio::test]
    async fn valid_frame_before_oversized_frame_is_preserved() {
        let reader = BoundedFrameReader::new(ChunkedReader::new(b"ok\n123456789\n", 3), 8);
        let (output, error) = read_guarded(reader).await;
        assert_eq!(output, b"ok\n12345678");
        assert!(error.is_some());
    }

    #[test]
    fn only_discover_connection_close_selects_legacy_fallback() {
        use rmcp::service::ClientInitializeError::ConnectionClosed;
        let closed = classify_initialize_error("s", ConnectionClosed("discover response".into()));
        assert!(matches!(closed, ConnectFailure::DiscoveryUnsupported(_)));
        let other = classify_initialize_error("s", ConnectionClosed("initialize response".into()));
        assert!(matches!(other, ConnectFailure::Other(_)));
    }

    fn http_transport_error(
        error: rmcp::transport::streamable_http_client::StreamableHttpError<reqwest::Error>,
        context: &'static str,
    ) -> rmcp::service::ClientInitializeError {
        rmcp::service::ClientInitializeError::TransportError {
            error: rmcp::transport::DynamicTransportError::from_parts(
                "http",
                std::any::TypeId::of::<()>(),
                Box::new(error),
            ),
            context: context.into(),
        }
    }

    #[test]
    fn http_rejection_of_discover_selects_legacy_fallback() {
        use rmcp::transport::streamable_http_client::{HttpStatusError, StreamableHttpError};
        // safari-mcp: `400 {"jsonrpc":"2.0","error":{...},"id":null}`.
        let rejected = || {
            StreamableHttpError::UnexpectedServerResponse(
                r#"HTTP 400 Bad Request: {"error":{"message":"No valid session"},"id":null}"#
                    .into(),
            )
        };
        let discover = classify_initialize_error(
            "s",
            http_transport_error(rejected(), "send discover request"),
        );
        assert!(matches!(discover, ConnectFailure::DiscoveryUnsupported(_)));
        let status = classify_initialize_error(
            "s",
            http_transport_error(
                StreamableHttpError::HttpStatus(HttpStatusError::new(404, None)),
                "send discover request",
            ),
        );
        assert!(matches!(status, ConnectFailure::DiscoveryUnsupported(_)));

        // Server faults and non-discover requests do not trigger the fallback.
        let server_fault = classify_initialize_error(
            "s",
            http_transport_error(
                StreamableHttpError::HttpStatus(HttpStatusError::new(503, None)),
                "send discover request",
            ),
        );
        assert!(matches!(server_fault, ConnectFailure::Other(_)));
        let initialize = classify_initialize_error(
            "s",
            http_transport_error(rejected(), "send initialize request"),
        );
        assert!(matches!(initialize, ConnectFailure::Other(_)));
    }

    #[derive(Clone, Default)]
    struct HttpFixture;

    impl rmcp::ServerHandler for HttpFixture {
        // rmcp 3.13 rejects methods a server did not advertise (#1446), so the
        // fixture must claim `tools` for the `tools/list` the runtime issues.
        fn get_info(&self) -> rmcp::model::ServerConfig {
            rmcp::model::ServerConfig::new(
                rmcp::model::ServerCapabilities::builder()
                    .enable_tools()
                    .build(),
            )
        }
    }

    async fn connect_http_fixture(json_response: bool, server_count: usize) {
        use rmcp::transport::streamable_http_server::{
            StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
        };

        let server_cancel = CancellationToken::new();
        let service: StreamableHttpService<HttpFixture, LocalSessionManager> =
            StreamableHttpService::new(
                || Ok(HttpFixture),
                Default::default(),
                StreamableHttpServerConfig::default()
                    .with_legacy_session_mode(false)
                    .with_json_response(json_response)
                    .with_cancellation_token(server_cancel.child_token()),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let saw_header = Arc::new(AtomicBool::new(false));
        let header_probe = axum::middleware::from_fn({
            let saw_header = saw_header.clone();
            move |request: axum::extract::Request, next: axum::middleware::Next| {
                let saw_header = saw_header.clone();
                async move {
                    if request
                        .headers()
                        .get("x-harness-test")
                        .is_some_and(|value| value == "present")
                    {
                        saw_header.store(true, Ordering::Release);
                    }
                    next.run(request).await
                }
            }
        });
        let server_task = tokio::spawn({
            let server_cancel = server_cancel.clone();
            async move {
                let router = axum::Router::new()
                    .nest_service("/mcp", service)
                    .layer(header_probe);
                axum::serve(listener, router)
                    .with_graceful_shutdown(async move { server_cancel.cancelled_owned().await })
                    .await
                    .unwrap();
            }
        });
        let configs = (0..server_count)
            .map(|index| McpServerConfig {
                required: false,
                name: format!("http-fixture-{index}"),
                transport: McpTransportConfig::Http {
                    url: format!("http://{address}/mcp"),
                    headers: [("X-Harness-Test".into(), "present".into())]
                        .into_iter()
                        .collect(),
                },
            })
            .collect::<Vec<_>>();

        let runtime = McpRuntime::connect(&configs, Path::new("/"), CancellationToken::new())
            .await
            .expect("HTTP MCP servers should connect");
        assert_eq!(runtime.servers.len(), server_count);
        assert!(saw_header.load(Ordering::Acquire));
        runtime.shutdown().await;
        server_cancel.cancel();
        server_task.await.unwrap();
    }

    #[tokio::test]
    async fn startup_bounds_in_flight_servers_and_stops_on_failure() {
        use std::collections::HashSet;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let seen = Arc::new(StdMutex::new(HashSet::<String>::new()));
        let release = Arc::new(tokio::sync::Notify::new());
        let router = axum::Router::new().fallback(axum::routing::any({
            let seen = seen.clone();
            let release = release.clone();
            move |request: axum::extract::Request| {
                let seen = seen.clone();
                let release = release.clone();
                async move {
                    seen.lock().unwrap().insert(request.uri().path().to_owned());
                    release.notified().await;
                    axum::http::StatusCode::INTERNAL_SERVER_ERROR
                }
            }
        }));
        let server = tokio::spawn(async move { axum::serve(listener, router).await });
        let configs = (0..MAX_CONCURRENT_MCP_STARTUPS + 3)
            .map(|index| McpServerConfig {
                required: true,
                name: format!("server-{index}"),
                transport: McpTransportConfig::Http {
                    url: format!("http://{address}/server-{index}"),
                    headers: Default::default(),
                },
            })
            .collect::<Vec<_>>();
        let startup = tokio::spawn(async move {
            McpRuntime::connect(&configs, Path::new("/"), CancellationToken::new()).await
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while seen.lock().unwrap().len() < MAX_CONCURRENT_MCP_STARTUPS {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("initial connection attempts did not reach the server");
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(seen.lock().unwrap().len(), MAX_CONCURRENT_MCP_STARTUPS);
        release.notify_waiters();
        let result = tokio::time::timeout(Duration::from_secs(5), startup)
            .await
            .expect("startup failure did not finish")
            .unwrap();
        assert!(result.is_err());
        assert_eq!(seen.lock().unwrap().len(), MAX_CONCURRENT_MCP_STARTUPS);
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn streamable_http_accepts_json_responses() {
        connect_http_fixture(true, 1).await;
    }

    #[tokio::test]
    async fn streamable_http_accepts_sse_responses() {
        connect_http_fixture(false, 1).await;
    }

    #[tokio::test]
    async fn startup_visits_servers_waiting_for_a_connection_slot() {
        connect_http_fixture(true, MAX_CONCURRENT_MCP_STARTUPS + 1).await;
    }

    #[cfg(unix)]
    mod stdio_server_tests {
        use super::*;

        /// A cancelled request may never get a response; its pending id
        /// must not stay behind.
        #[tokio::test]
        async fn cancelled_requests_leave_no_pending_id() {
            use rmcp::model::{
                CancelledNotification, CancelledNotificationParam, ClientRequest, PingRequest,
            };
            let mut child = tokio::process::Command::new("/bin/cat")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let stdin = child.stdin.take().unwrap();
            let stdout = child.stdout.take().unwrap();
            #[cfg(target_os = "linux")]
            let scope = None;
            #[cfg(not(target_os = "linux"))]
            let scope = ();
            let mut transport = BoundedStdioTransport::new(child, stdout, stdin, scope);
            transport
                .send(JsonRpcMessage::request(
                    ClientRequest::PingRequest(PingRequest::default()),
                    RequestId::Number(7),
                ))
                .await
                .unwrap();
            assert_eq!(transport.pending_requests.lock().unwrap().len(), 1);
            transport
                .send(JsonRpcMessage::notification(
                    ClientNotification::CancelledNotification(CancelledNotification::new(
                        CancelledNotificationParam::new(Some(RequestId::Number(7)), None),
                    )),
                ))
                .await
                .unwrap();
            assert!(transport.pending_requests.lock().unwrap().is_empty());
        }
        use std::collections::BTreeMap;

        // The fixture deliberately writes both one large printf and many small
        // writes. The production reader must enforce one frame budget in both
        // cases, rather than relying on OS pipe read boundaries.
        const FIXTURE: &str = r#"
set -eu
chunk=$(printf '%01000d' 0 | tr '0' x)
single_huge() {
    prefix=$1
    suffix=$2
    # Build one huge payload by doubling. Appending a 1KB chunk 1200 times is
    # quadratic in POSIX sh (~1.7s here) and made these tests hit the server
    # request timeouts on slower CI runners.
    payload=$chunk
    while [ ${#payload} -lt 1200000 ]; do
        payload=$payload$payload
    done
    printf '%s%s%s\n' "$prefix" "$(printf '%s' "$payload" | head -c 1200000)" "$suffix"
}
chunked_huge() {
    prefix=$1
    suffix=$2
    printf '%s' "$prefix"
    i=0
    while [ "$i" -lt 1200 ]; do
        printf '%s' "$chunk"
        i=$((i + 1))
    done
    printf '%s\n' "$suffix"
}
while IFS= read -r line; do
    id=$(printf '%s\n' "$line" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p')
    [ -n "$id" ] || continue
    case "$line" in
        *'"method":"initialize"'*)
            case "$MCP_TEST_MODE" in
                initialize-single)
                    single_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"serverInfo\":{\"name\":\"fixture\",\"version\":\"1\"},\"instructions\":\"" "\"}}"
                    ;;
                initialize-chunked)
                    chunked_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"protocolVersion\":\"2025-03-26\",\"capabilities\":{},\"serverInfo\":{\"name\":\"fixture\",\"version\":\"1\"},\"instructions\":\"" "\"}}"
                    ;;
                *)
                    printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}},"serverInfo":{"name":"fixture","version":"1"}}}\n' "$id"
                    ;;
            esac
            ;;
        *'"method":"tools/list"'*)
            case "$MCP_TEST_MODE" in
                list-single)
                    single_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"tools\":[{\"name\":\"fixture\",\"description\":\"" "\",\"inputSchema\":{\"type\":\"object\"}}]}}"
                    ;;
                list-chunked)
                    chunked_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"tools\":[{\"name\":\"fixture\",\"description\":\"" "\",\"inputSchema\":{\"type\":\"object\"}}]}}"
                    ;;
                codemode-structured)
                    printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"numeric-step","inputSchema":{"type":"object","properties":{"value":{"type":"integer","minimum":0}},"required":["value"],"additionalProperties":false},"outputSchema":{"title":"Fixture numeric step","type":"object","properties":{"next_value":{"type":"integer","minimum":1}},"required":["next_value"],"additionalProperties":false}}]}}\n' "$id"
                    ;;
                paged)
                    case "$line" in
                        *'"cursor":"page-2"'*)
                            printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"second","inputSchema":{"type":"object"}}]}}\n' "$id"
                            ;;
                        *)
                            printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"first","inputSchema":{"type":"object"}}],"nextCursor":"page-2"}}\n' "$id"
                            ;;
                    esac
                    ;;
                *)
                    printf '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"fixture","inputSchema":{"type":"object"}}]}}\n' "$id"
                    ;;
            esac
            ;;
        *'"method":"tools/call"'*)
            case "$MCP_TEST_MODE" in
                codemode-structured)
                    value=$(printf '%s\n' "$line" | sed -n 's/.*"value":\([0-9][0-9]*\).*/\1/p')
                    printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"display must not be parsed"}],"structuredContent":{"next_value":%s}}}\n' "$id" "$((value * 3 + 1))"
                    ;;
                list-changed)
                    printf '{"jsonrpc":"2.0","method":"notifications/tools/list_changed"}\n'
                    printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"ok"}]}}\n' "$id"
                    ;;
                call-text-single)
                    single_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"" "\"}]}}"
                    ;;
                call-structured-chunked)
                    chunked_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"structuredContent\":{\"payload\":\"" "\"}}}"
                    ;;
                call-image-chunked)
                    chunked_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"image\",\"data\":\"" "\",\"mimeType\":\"image/png\"}]}}"
                    ;;
                call-binary-chunked)
                    chunked_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"result\":{\"content\":[{\"type\":\"resource\",\"resource\":{\"uri\":\"file:///fixture\",\"mimeType\":\"application/octet-stream\",\"blob\":\"" "\"}}]}}"
                    ;;
                call-error-chunked)
                    chunked_huge "{\"jsonrpc\":\"2.0\",\"id\":$id,\"error\":{\"code\":-32000,\"message\":\"" "\"}}"
                    ;;
                *)
                    printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"ok"}]}}\n' "$id"
                    ;;
            esac
            ;;
    esac
done
"#;

        fn fixture_server(mode: &str) -> McpServerConfig {
            McpServerConfig {
                // Fixture tests assert atomic failure behaviour.
                required: true,
                name: "fixture".into(),
                transport: McpTransportConfig::Stdio {
                    cwd: None,
                    command: "/bin/sh".into(),
                    args: vec!["-c".into(), FIXTURE.into()],
                    env: BTreeMap::from([(String::from("MCP_TEST_MODE"), mode.into())]),
                },
            }
        }

        fn failing_server(name: &str, required: bool) -> McpServerConfig {
            McpServerConfig {
                required,
                name: name.into(),
                transport: McpTransportConfig::Stdio {
                    cwd: None,
                    command: "/bin/sh".into(),
                    args: vec![
                        "-c".into(),
                        "echo 'No .tinysearch/ found in cwd' >&2; exit 3".into(),
                    ],
                    env: BTreeMap::new(),
                },
            }
        }

        #[tokio::test]
        async fn optional_server_failure_is_recorded_with_stderr_and_others_connect() {
            let runtime = McpRuntime::connect(
                &[failing_server("broken", false), fixture_server("normal")],
                &std::env::current_dir().expect("test workspace should exist"),
                CancellationToken::new(),
            )
            .await
            .expect("optional failure must not abort startup");
            assert_eq!(runtime.server_status("fixture"), Some(ServerStatus::Ready));
            let failures = runtime.failures();
            assert_eq!(failures.len(), 1);
            assert_eq!(failures[0].name, "broken");
            assert!(
                failures[0].message.contains("No .tinysearch/ found"),
                "{}",
                failures[0].message
            );
            let mut runtime = runtime;
            runtime.mask_diagnostics(|text| text.replace("tinysearch", "[masked]"));
            assert!(
                runtime.failures()[0]
                    .message
                    .contains("No .[masked]/ found")
            );
            runtime.shutdown().await;
        }

        #[tokio::test]
        async fn stdio_cwd_is_resolved_against_the_workspace_root() {
            let server = McpServerConfig {
                required: false,
                name: "probe".into(),
                transport: McpTransportConfig::Stdio {
                    cwd: Some("src".into()),
                    command: "/bin/sh".into(),
                    args: vec!["-c".into(), "pwd >&2; exit 3".into()],
                    env: BTreeMap::new(),
                },
            };
            let runtime = McpRuntime::connect(
                &[server],
                &std::env::current_dir().expect("test workspace should exist"),
                CancellationToken::new(),
            )
            .await
            .unwrap();
            let message = &runtime.failures()[0].message;
            assert!(message.contains("mcp/src"), "{message}");
        }

        #[tokio::test]
        async fn stderr_secrets_are_redacted_even_near_the_display_limit() {
            // A secret straddling the 200-char display cut must not leak a prefix.
            let secret = "s3cr3t-token-value";
            let script = "printf '%0190d%s\\n' 0 \"$TOKEN\" >&2; exit 3".to_owned();
            let server = McpServerConfig {
                required: false,
                name: "leaky".into(),
                transport: McpTransportConfig::Stdio {
                    cwd: None,
                    command: "/bin/sh".into(),
                    args: vec!["-c".into(), script],
                    env: BTreeMap::from([("TOKEN".to_owned(), secret.to_owned())]),
                },
            };
            let runtime = McpRuntime::connect(
                &[server],
                &std::env::current_dir().expect("test workspace should exist"),
                CancellationToken::new(),
            )
            .await
            .unwrap();
            let message = &runtime.failures()[0].message;
            assert!(!message.contains("s3cr3t"), "{message}");
        }

        #[tokio::test]
        async fn required_server_failure_keeps_startup_atomic() {
            let result = McpRuntime::connect(
                &[failing_server("broken", true), fixture_server("normal")],
                &std::env::current_dir().expect("test workspace should exist"),
                CancellationToken::new(),
            )
            .await;
            let error = result.err().expect("required failure must abort startup");
            assert!(
                error.to_string().contains("No .tinysearch/ found"),
                "{error}"
            );
        }

        async fn connect_fixture(mode: &str) -> Result<McpRuntime, McpError> {
            McpRuntime::connect(
                &[fixture_server(mode)],
                &std::env::current_dir().expect("test workspace should exist"),
                CancellationToken::new(),
            )
            .await
        }

        fn assert_prompt_error(result: Result<McpRuntime, McpError>, operation: &str) {
            let error = match result {
                Ok(_) => panic!("oversized frame must fail"),
                Err(error) => error,
            };
            let rendered = error.to_string();
            assert!(rendered.contains(operation), "{rendered}");
            // The point of these tests: the oversized frame is rejected
            // itself, not by the operation's own deadline expiring.
            assert!(!rendered.contains("timed out"), "{rendered}");
            assert!(rendered.len() <= crate::output::MAX_OUTPUT_BYTES);
        }

        #[tokio::test]
        async fn oversized_initialize_frames_fail_promptly() {
            // The outer bound is only a hang guard. Promptness is asserted
            // by the error not being the 15s initialize deadline; a wall
            // clock bound tripped spuriously on loaded macOS runners.
            for mode in ["initialize-single", "initialize-chunked"] {
                let result = tokio::time::timeout(Duration::from_secs(60), connect_fixture(mode))
                    .await
                    .expect("frame rejection must not wait for initialize timeout");
                assert_prompt_error(result, "initialize");
            }
        }

        #[tokio::test]
        async fn oversized_catalogue_frame_fails_before_tools_are_materialized() {
            for mode in ["list-single", "list-chunked"] {
                let result = tokio::time::timeout(Duration::from_secs(60), connect_fixture(mode))
                    .await
                    .expect("frame rejection must not wait for list timeout");
                assert_prompt_error(result, "tools/list");
            }
        }

        /// Launchers such as `npx` start workers; closing the server must
        /// also stop descendants that do not hold its pipes.
        #[tokio::test]
        async fn shutdown_stops_server_descendants() {
            let directory = tempfile::tempdir().unwrap();
            let pid_file = directory.path().join("descendant.pid");
            let script = format!(
                "sleep 300 </dev/null >/dev/null 2>&1 &\necho $! > '{}'\n{FIXTURE}",
                pid_file.display()
            );
            let server = McpServerConfig {
                required: false,
                name: "fixture".into(),
                transport: McpTransportConfig::Stdio {
                    cwd: None,
                    command: "/bin/sh".into(),
                    args: vec!["-c".into(), script],
                    env: BTreeMap::from([(String::from("MCP_TEST_MODE"), "plain".into())]),
                },
            };
            let runtime = McpRuntime::connect(
                &[server],
                &std::env::current_dir().unwrap(),
                CancellationToken::new(),
            )
            .await
            .expect("fixture should connect");
            let pid: libc::pid_t = std::fs::read_to_string(&pid_file)
                .unwrap()
                .trim()
                .parse()
                .unwrap();
            runtime.shutdown().await;
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            // SAFETY: signal 0 only probes the test's own descendant.
            while unsafe { libc::kill(pid, 0) } == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "descendant {pid} survived MCP shutdown"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }

        /// A descendant that calls `setsid` leaves the process group; on
        /// Linux the cgroup scope must still stop it. Skipped when this host
        /// does not delegate a writable cgroup v2 subtree.
        #[cfg(target_os = "linux")]
        #[tokio::test]
        async fn shutdown_stops_descendants_that_left_the_process_group() {
            if tools::process_scope::CgroupScope::new("harness-mcp-probe").is_none() {
                return;
            }
            let directory = tempfile::tempdir().unwrap();
            let pid_file = directory.path().join("escaped.pid");
            let script = format!(
                "setsid sh -c 'echo $$ > \"{}\"; exec sleep 300' </dev/null >/dev/null 2>&1 &\n{FIXTURE}",
                pid_file.display()
            );
            let server = McpServerConfig {
                required: false,
                name: "fixture".into(),
                transport: McpTransportConfig::Stdio {
                    cwd: None,
                    command: "/bin/sh".into(),
                    args: vec!["-c".into(), script],
                    env: BTreeMap::from([(String::from("MCP_TEST_MODE"), "plain".into())]),
                },
            };
            let runtime = McpRuntime::connect(
                &[server],
                &std::env::current_dir().unwrap(),
                CancellationToken::new(),
            )
            .await
            .expect("fixture should connect");
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            let pid: libc::pid_t = loop {
                if let Some(pid) = std::fs::read_to_string(&pid_file)
                    .ok()
                    .and_then(|text| text.trim().parse().ok())
                {
                    break pid;
                }
                assert!(
                    std::time::Instant::now() < deadline,
                    "descendant never started"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            };
            runtime.shutdown().await;
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            // SAFETY: signal 0 only probes the test's own descendant.
            while unsafe { libc::kill(pid, 0) } == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "setsid descendant {pid} survived MCP shutdown"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }

        #[tokio::test]
        async fn list_changed_notification_marks_tools_stale() {
            let runtime = connect_fixture("list-changed")
                .await
                .expect("fixture should connect");
            let mut registry = ToolRegistry::empty();
            runtime.register_into(&mut registry).unwrap();
            assert_eq!(runtime.tools_stale("fixture"), Some(false));
            assert_eq!(runtime.tools_stale("nope"), None);
            // The fixture sends the notification just before the call result,
            // so it has been handled by the time the call returns or soon after.
            let output = registry
                .execute(
                    &crate::normalized_tool_name("fixture", "fixture"),
                    serde_json::json!({}),
                    CancellationToken::new(),
                )
                .await;
            assert!(!output.is_error, "{}", output.content);
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while runtime.tools_stale("fixture") != Some(true) {
                assert!(tokio::time::Instant::now() < deadline, "never marked stale");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            // Staleness is informational; the server stays usable.
            assert_eq!(runtime.server_status("fixture"), Some(ServerStatus::Ready));
            runtime.shutdown().await;
        }

        /// A failed transport shutdown must still sweep descendants that
        /// outlived the leader and return the transport error.
        #[tokio::test]
        async fn failed_transport_close_still_sweeps_process_group() {
            let mut command = tokio::process::Command::new("/bin/sh");
            command
                .arg("-c")
                .arg("sleep 300 >/dev/null 2>&1 & echo $!; exit 0")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .kill_on_drop(true)
                .process_group(0);
            let mut child = command.spawn().unwrap();
            let stdin = child.stdin.take().unwrap();
            let mut stdout = child.stdout.take().unwrap();
            let mut line = Vec::new();
            loop {
                let mut byte = [0u8; 1];
                if stdout.read(&mut byte).await.unwrap() == 0 || byte[0] == b'\n' {
                    break;
                }
                line.push(byte[0]);
            }
            let pid: libc::pid_t = String::from_utf8(line).unwrap().trim().parse().unwrap();
            #[cfg(target_os = "linux")]
            let scope = None;
            #[cfg(not(target_os = "linux"))]
            let scope = ();
            let mut transport = BoundedStdioTransport::new(child, stdout, stdin, scope);
            // SAFETY: signal 0 only probes for existence.
            assert_eq!(unsafe { libc::kill(pid, 0) }, 0, "grandchild should run");
            let error = transport
                .finish_close(Err(io::Error::new(io::ErrorKind::BrokenPipe, "injected")))
                .await
                .expect_err("injected transport error must be returned");
            assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
            assert!(transport.child.is_none());
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            // SAFETY: as above. The killed orphan is reaped by init.
            while unsafe { libc::kill(pid, 0) } == 0 {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "descendant survived close"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }

        #[tokio::test]
        async fn dead_server_is_marked_failed_and_calls_fail_fast() {
            let runtime = connect_fixture("paged")
                .await
                .expect("fixture should connect");
            let mut registry = ToolRegistry::empty();
            runtime.register_into(&mut registry).unwrap();
            assert_eq!(runtime.server_status("fixture"), Some(ServerStatus::Ready));
            // Stop the protocol loop as a crash/EOF would.
            runtime.servers[0].client.cancellation_token().cancel();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while runtime.server_status("fixture") != Some(ServerStatus::Failed) {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "never marked failed"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let output = tokio::time::timeout(
                Duration::from_secs(2),
                registry.execute(
                    &crate::normalized_tool_name("fixture", "first"),
                    serde_json::json!({}),
                    CancellationToken::new(),
                ),
            )
            .await
            .expect("call to a dead server must not hang");
            assert!(output.is_error);
            assert!(output.content.contains("unavailable"), "{}", output.content);
            assert_eq!(runtime.server_status("nope"), None);
            runtime.shutdown().await;
        }

        #[tokio::test]
        async fn dead_server_is_reported_and_a_merged_replacement_restores_calls() {
            let mut runtime = connect_fixture("paged")
                .await
                .expect("fixture should connect");
            assert!(runtime.unhealthy_servers(true).is_empty());
            runtime.servers[0].client.cancellation_token().cancel();
            let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
            while runtime.unhealthy_servers(false) != ["fixture"] {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "never reported unhealthy"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }

            let replacement = connect_fixture("paged")
                .await
                .expect("replacement should connect");
            let displaced = runtime.merge(replacement);
            assert_eq!(displaced.servers.len(), 1);
            displaced.shutdown().await;
            assert_eq!(runtime.servers.len(), 1);
            assert_eq!(runtime.server_status("fixture"), Some(ServerStatus::Ready));
            assert!(runtime.unhealthy_servers(true).is_empty());

            let mut registry = ToolRegistry::empty();
            runtime.register_into(&mut registry).unwrap();
            let output = registry
                .execute(
                    &crate::normalized_tool_name("fixture", "first"),
                    serde_json::json!({}),
                    CancellationToken::new(),
                )
                .await;
            assert!(
                !output.content.contains("unavailable"),
                "{}",
                output.content
            );
            runtime.shutdown().await;
        }

        #[tokio::test]
        async fn startup_failures_count_as_unhealthy_only_on_request_and_merge_replaces_them() {
            let mut runtime = McpRuntime::connect(
                &[failing_server("broken", false)],
                Path::new("/"),
                CancellationToken::new(),
            )
            .await
            .expect("optional failure keeps startup going");
            assert!(runtime.unhealthy_servers(false).is_empty());
            assert_eq!(runtime.unhealthy_servers(true), ["broken"]);

            let mut fixed = connect_fixture("paged").await.expect("fixture");
            fixed.servers[0].name = "broken".into();
            let displaced = runtime.merge(fixed);
            assert!(displaced.servers.is_empty());
            assert_eq!(
                displaced.failures.len(),
                1,
                "the startup failure is displaced"
            );
            assert!(runtime.failures().is_empty());
            assert!(runtime.unhealthy_servers(true).is_empty());

            // Restoring the displaced runtime undoes the merge exactly: the
            // startup failure is back and the live server is handed back.
            let replaced = runtime.restore(displaced);
            assert_eq!(replaced.servers.len(), 1);
            assert!(replaced.failures().is_empty());
            assert!(runtime.servers.is_empty());
            assert_eq!(runtime.unhealthy_servers(true), ["broken"]);
            replaced.shutdown().await;
            runtime.shutdown().await;
        }

        #[tokio::test]
        async fn paginated_catalogues_remain_compatible_with_the_frame_guard() {
            let runtime = connect_fixture("paged")
                .await
                .expect("fixture should connect");
            let mut registry = ToolRegistry::empty();
            runtime
                .register_into(&mut registry)
                .expect("fixture tools should register");
            let names: Vec<_> = registry
                .definitions()
                .into_iter()
                .map(|definition| definition.name)
                .collect();
            assert_eq!(names.len(), 2);
            assert_eq!(names[0], crate::normalized_tool_name("fixture", "first"));
            assert_eq!(names[1], crate::normalized_tool_name("fixture", "second"));
            runtime.shutdown().await;
        }

        #[tokio::test]
        async fn codemode_preserves_remote_output_schema_and_dependent_structured_calls() {
            let runtime = tokio::time::timeout(
                Duration::from_secs(15),
                connect_fixture("codemode-structured"),
            )
            .await
            .expect("fixture connection must finish promptly")
            .expect("fixture should connect");
            let mut registry = ToolRegistry::empty();
            runtime
                .register_into(&mut registry)
                .expect("fixture tool should register");
            registry
                .enable_codemode(&[])
                .expect("remote tool should support codemode");
            let definitions = registry.definitions();
            let name = crate::normalized_tool_name("fixture", "numeric-step");
            // Both results must be JSON, not the deliberately non-JSON display
            // text. The second remote result also checks its dependent argument.
            let code = format!(
                "first = tools[\"{name}\"](value=4)\n\
                 second = tools[\"{name}\"](value=first['next_value'] + 2)\n\
                 second['next_value']"
            );
            let output = tokio::time::timeout(
                Duration::from_secs(15),
                registry.execute(
                    "codemode",
                    serde_json::json!({
                        "code": code,
                        "description": "Compute two dependent remote numeric steps"
                    }),
                    CancellationToken::new(),
                ),
            )
            .await;
            // Reap the fixture before assertions, including timeout failures.
            runtime.shutdown().await;

            // The full schema is served on demand by `describe`, not embedded
            // in the provider-visible description. This is host metadata only,
            // so it works after the fixture is gone.
            assert!(
                !definitions
                    .iter()
                    .find(|definition| definition.name == "codemode")
                    .expect("codemode should expose codemode")
                    .description
                    .contains("Fixture numeric step")
            );
            let described = registry
                .execute(
                    "codemode",
                    serde_json::json!({
                        "code": format!("describe(\"{name}\")['output_schema']"),
                        "description": "Read the remote output schema"
                    }),
                    CancellationToken::new(),
                )
                .await;
            assert!(!described.is_error, "{}", described.content);
            for expected in ["Fixture numeric step", "next_value", "'minimum': 1"] {
                assert!(
                    described.content.contains(expected),
                    "{}",
                    described.content
                );
            }
            let output = output.expect("dependent remote calls must finish promptly");
            assert!(!output.is_error, "{}", output.content);
            // 4 -> 13, then (13 + 2) -> 46. A fixed or lost argument cannot pass.
            assert!(output.content.contains("Result: 46"), "{}", output.content);
            assert!(!output.content.contains("display must not be parsed"));
        }

        #[tokio::test]
        async fn oversized_call_payloads_fail_with_bounded_tool_errors() {
            for mode in [
                "call-text-single",
                "call-structured-chunked",
                "call-image-chunked",
                "call-binary-chunked",
                "call-error-chunked",
            ] {
                let runtime = connect_fixture(mode).await.expect("fixture should connect");
                let mut registry = ToolRegistry::empty();
                runtime
                    .register_into(&mut registry)
                    .expect("fixture tool should register");
                // 15s: same slow-fixture-spawn allowance as the
                // initialize/catalogue siblings. The assertion is that the
                // oversized frame fails as a bounded tool error, not that
                // the fixture round-trips in 5s on macOS runners.
                let output = tokio::time::timeout(
                    Duration::from_secs(15),
                    registry.execute(
                        &crate::normalized_tool_name("fixture", "fixture"),
                        serde_json::json!({}),
                        CancellationToken::new(),
                    ),
                )
                .await
                .expect("oversized call frame must fail promptly");
                assert!(output.is_error, "{mode} unexpectedly succeeded");
                assert!(output.content.len() <= crate::output::MAX_OUTPUT_BYTES);
                runtime.shutdown().await;
            }
        }
    }
}
