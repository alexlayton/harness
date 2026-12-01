use super::InputMessage;
use super::prewalk::triggers_handoff;
use super::{Agent, AgentEvent, AgentSessionState, TurnError, send};
use crate::codemode::{AgentCodemodeExecutor, NestedEventSink, NestedNotification};
use crate::secrets::SecretMasker;
use futures_util::FutureExt;
use futures_util::stream::{FuturesUnordered, StreamExt};
use futures_util::task::noop_waker_ref;
use llm::{Content, Message, Role, ToolCall};
use session::SessionEvent;
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tools::{
    CODEMODE_TOOL_NAME, CodemodeEvent, Concurrency, ToolOutput, ToolRegistry, call_summary,
};

/// Upper bound on read-only tool calls running at once.  Read tools are
/// cheap, but the shared `FileSearchIndex` already gates its own concurrency
/// and a runaway batch would thrash the disk; 8 keeps latency wins while
/// staying polite.
pub(crate) const MAX_CONCURRENT_READ_ONLY_TOOLS: usize = 8;

/// Upper bound on concurrent potentially mutating fan-out calls.
pub(crate) const MAX_CONCURRENT_PARALLEL_TOOLS: usize = 4;

/// Fan-out bounds for `Parallel` tool calls (subagents).  Each parallel slot
/// is an entire nested agent loop, so this is deliberately separate from (and
/// smaller than) the read-only cap.
#[derive(Clone, Copy, Debug)]
pub struct SubagentLimits {
    /// Upper bound on `Parallel` calls of one batch running at once.
    /// [`Agent::with_subagent_limits`] clamps it to at least 1.
    pub max_concurrent: usize,
}

impl Default for SubagentLimits {
    fn default() -> Self {
        Self { max_concurrent: 4 }
    }
}

/// One scheduling unit of a turn's tool calls.  Read-only calls group into a
/// batch that runs concurrently; adjacent `Parallel` calls of the same
/// fan-out tool form their own concurrent batch; every exclusive call forms
/// a singleton batch, preserving program order around it.  A batch of one is
/// executed exactly like the historical serial path.
pub(crate) struct ToolBatch {
    pub(crate) calls: Vec<ToolCall>,
    /// Which concurrency class this batch runs under; only [`Concurrency::ReadOnly`]
    /// and [`Concurrency::Parallel`] batches ever hold more than one call.
    pub(crate) class: Concurrency,
}

impl ToolBatch {
    /// Whether this batch may launch more than one call at once.
    pub(crate) fn concurrent(&self) -> bool {
        matches!(self.class, Concurrency::ReadOnly | Concurrency::Parallel)
    }
}

/// Partition a turn's calls into batches without reordering anything: a
/// maximal run of read-only calls becomes one batch, a maximal run of
/// `Parallel` calls *of one tool* becomes its own batch, and every exclusive
/// call is a singleton.  A read is never hoisted above a write because the
/// model may intend the read to observe that write's effect; parallel
/// fan-out tools are likewise never merged across an intervening call.
pub(crate) fn plan_tool_batches(calls: Vec<ToolCall>, registry: &ToolRegistry) -> Vec<ToolBatch> {
    plan_tool_batches_with_secrets(calls, registry, None, false)
}

/// Plan calls with the same temporary argument view that execution will use.
/// Public calls remain masked for hooks, history, and persistence.
pub(crate) fn plan_tool_batches_with_secrets(
    calls: Vec<ToolCall>,
    registry: &ToolRegistry,
    secrets: Option<&SecretMasker>,
    restore_secrets: bool,
) -> Vec<ToolBatch> {
    let mut batches: Vec<ToolBatch> = Vec::new();
    for call in calls {
        let arguments = execution_arguments(registry, secrets, restore_secrets, &call);
        let class = registry.concurrency(&call.name, &arguments.value);
        match batches.last_mut() {
            // Read-only calls all share one class, so any maximal run merges.
            Some(batch)
                if batch.class == Concurrency::ReadOnly && class == Concurrency::ReadOnly =>
            {
                batch.calls.push(call);
            }
            // Parallel calls merge only with the same fan-out tool so two
            // different parallelizable tools cannot interleave their slots.
            Some(batch)
                if batch.class == Concurrency::Parallel
                    && class == Concurrency::Parallel
                    && batch.calls.iter().all(|prior| prior.name == call.name) =>
            {
                batch.calls.push(call);
            }
            _ => batches.push(ToolBatch {
                calls: vec![call],
                class,
            }),
        }
    }
    batches
}

struct ExecutionArguments {
    value: serde_json::Value,
    rejected_key: bool,
}

fn execution_arguments(
    registry: &ToolRegistry,
    secrets: Option<&SecretMasker>,
    restore_secrets: bool,
    call: &ToolCall,
) -> ExecutionArguments {
    match secrets {
        Some(masker)
            if restore_secrets
                && call.name != CODEMODE_TOOL_NAME
                && registry.accepts_restored_secrets(&call.name) =>
        {
            let (value, rejected_key) = masker.restore_json_for_execution(&call.arguments);
            ExecutionArguments {
                value,
                rejected_key,
            }
        }
        _ => ExecutionArguments {
            value: call.arguments.clone(),
            rejected_key: false,
        },
    }
}

/// The reason a shared tool batch stopped admitting work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DispatchCancellation {
    /// The user interrupted the current turn or a child run.
    Explicit,
    /// The owning agent is shutting down.
    Shutdown,
}

/// State of one call returned by the shared batch executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallState {
    /// The tool future produced a real result.
    Completed,
    /// The call was admitted or not admitted, then cancelled before a result.
    Cancelled { launched: bool },
}

/// One result in original provider call order. Completion hooks observe live
/// completion order, while callers consume this vector in durable order.
pub(crate) struct CallOutcome {
    pub(crate) output: ToolOutput,
}

/// Result of executing one planned batch.
pub(crate) struct BatchOutcome {
    pub(crate) outcomes: Vec<CallOutcome>,
    pub(crate) cancellation: Option<DispatchCancellation>,
    /// A nested lifecycle event could not be recorded. The parent must abort
    /// the turn rather than return an ordinary tool failure to the provider.
    pub(crate) nested_error: Option<String>,
}

/// Lifecycle hooks for shared execution. Nested events may borrow session
/// state separately from the registry, without borrowing the whole agent.
pub(crate) trait ToolDispatchHooks {
    fn started(&mut self, call: &ToolCall, started: Instant, synthetic: bool);

    fn finished(
        &mut self,
        call: &ToolCall,
        output: &ToolOutput,
        started: Instant,
        state: CallState,
    );

    /// Acknowledge a nested event before the workflow can continue. In
    /// particular, a start must be durable before tool side effects begin.
    fn nested(&mut self, _parent: &str, _event: CodemodeEvent) -> Result<(), String> {
        Ok(())
    }
}

/// Parent hook translating shared lifecycle callbacks into agent events.
struct AgentToolDispatchHooks<'a> {
    events: &'a mpsc::UnboundedSender<AgentEvent>,
    session: Option<&'a mut AgentSessionState>,
    secrets: &'a SecretMasker,
    nested_starts: HashMap<String, (String, Instant)>,
    /// A nested codemode call that ends the prewalk planning phase.
    nested_handoff: bool,
}

impl<'a> AgentToolDispatchHooks<'a> {
    fn new(
        events: &'a mpsc::UnboundedSender<AgentEvent>,
        session: Option<&'a mut AgentSessionState>,
        secrets: &'a SecretMasker,
    ) -> Self {
        Self {
            events,
            session,
            secrets,
            nested_starts: HashMap::new(),
            nested_handoff: false,
        }
    }
}

impl Drop for AgentToolDispatchHooks<'_> {
    fn drop(&mut self) {
        // A cancelled or dropped workflow cannot promise a final tool result.
        // Close live UI entries without inventing a durable completion record.
        for (call_id, (name, started)) in self.nested_starts.drain() {
            send(
                self.events,
                AgentEvent::ToolCallFinished {
                    call_id,
                    name,
                    summary: "cancelled; execution status unknown".into(),
                    ok: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                    output: String::new(),
                    error: Some("cancelled; execution status unknown".into()),
                },
            );
        }
    }
}

impl ToolDispatchHooks for AgentToolDispatchHooks<'_> {
    fn started(&mut self, call: &ToolCall, _started: Instant, _synthetic: bool) {
        send_started(self.events, call);
    }

    fn finished(
        &mut self,
        call: &ToolCall,
        output: &ToolOutput,
        started: Instant,
        state: CallState,
    ) {
        match state {
            CallState::Completed => send_finished(self.events, call, output, started),
            CallState::Cancelled { .. } => send(
                self.events,
                AgentEvent::ToolCallFinished {
                    call_id: call.id.clone(),
                    name: call.name.clone(),
                    summary: output.summary.clone(),
                    ok: false,
                    duration_ms: started.elapsed().as_millis() as u64,
                    // A cancelled call has no result to display, but its
                    // execution status is useful in the error field.
                    output: String::new(),
                    error: Some(output.content.clone()),
                },
            ),
        }
    }

    fn nested(&mut self, parent: &str, event: CodemodeEvent) -> Result<(), String> {
        // Unknown events are durable audit records, not provider messages.
        // Only the parent codemode call/result enters model history.
        let durable = match &event {
            CodemodeEvent::Started {
                call_id,
                name,
                arguments,
            } => SessionEvent::Unknown {
                kind: "code_mode_call".into(),
                data: serde_json::json!({
                    "parent_call_id": parent,
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                }),
            },
            CodemodeEvent::Finished {
                call_id,
                name,
                output,
            } => SessionEvent::Unknown {
                kind: "code_mode_result".into(),
                data: serde_json::json!({
                    "parent_call_id": parent,
                    "call_id": call_id,
                    "name": name,
                    "content": output.content,
                    "is_error": output.is_error,
                }),
            },
        };
        if let Some(state) = self.session.as_mut() {
            crate::blocking::blocking_io(|| {
                state
                    .store
                    .append_event(&mut state.session, durable)
                    .and_then(|_| {
                        // A deferred-sync session still needs a durable
                        // admission before a nested tool can apply external
                        // side effects.
                        if state.store.deferred_sync() {
                            state.store.sync_session(&state.session)?;
                        }
                        Ok(())
                    })
            })
            .map_err(|error| {
                let message = self
                    .secrets
                    .mask_text(&format!("session persistence failed: {error}"));
                send(self.events, AgentEvent::Error(message.clone()));
                message
            })?;
        }
        match event {
            CodemodeEvent::Started {
                call_id,
                name,
                arguments,
            } => {
                self.nested_handoff |= triggers_handoff(&name);
                self.nested_starts
                    .insert(call_id.clone(), (name.clone(), Instant::now()));
                send_started(
                    self.events,
                    &ToolCall {
                        id: call_id,
                        name,
                        arguments,
                    },
                );
            }
            CodemodeEvent::Finished {
                call_id,
                name,
                output,
            } => {
                let started = self
                    .nested_starts
                    .remove(&call_id)
                    .map(|(_, started)| started)
                    .unwrap_or_else(Instant::now);
                send_finished(
                    self.events,
                    &ToolCall {
                        id: call_id,
                        name,
                        arguments: serde_json::Value::Null,
                    },
                    &output,
                    started,
                );
            }
        }
        Ok(())
    }
}

/// Child runs have no frontend lifecycle, but use the same scheduling and
/// cancellation implementation as the parent.
pub(crate) struct NoopToolDispatchHooks;

impl ToolDispatchHooks for NoopToolDispatchHooks {
    fn started(&mut self, _call: &ToolCall, _started: Instant, _synthetic: bool) {}

    fn finished(
        &mut self,
        _call: &ToolCall,
        _output: &ToolOutput,
        _started: Instant,
        _state: CallState,
    ) {
    }
}

/// A cancellation-only control future used by child runs.
pub(crate) struct CancellationControl<'a> {
    future: Pin<Box<dyn Future<Output = ()> + Send + 'a>>,
    reason: DispatchCancellation,
}

impl<'a> CancellationControl<'a> {
    pub(crate) fn new(token: &'a CancellationToken, reason: DispatchCancellation) -> Self {
        Self {
            future: Box::pin(token.cancelled()),
            reason,
        }
    }
}

impl Future for CancellationControl<'_> {
    type Output = DispatchCancellation;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.future.as_mut().poll(cx).is_ready() {
            Poll::Ready(this.reason)
        } else {
            Poll::Pending
        }
    }
}

/// Parent control also drains ordinary messages into the agent queue while
/// waiting for an interrupt or application shutdown. This keeps normal input
/// from competing with tool completions in the scheduler.
pub(crate) struct ParentDispatchControl<'a> {
    input: &'a mut mpsc::UnboundedReceiver<InputMessage>,
    queued: &'a mut VecDeque<InputMessage>,
    input_open: &'a mut bool,
    application: Pin<Box<dyn Future<Output = ()> + Send + 'a>>,
    turn: Pin<Box<dyn Future<Output = ()> + Send + 'a>>,
}

impl<'a> ParentDispatchControl<'a> {
    pub(crate) fn new(
        input: &'a mut mpsc::UnboundedReceiver<InputMessage>,
        queued: &'a mut VecDeque<InputMessage>,
        input_open: &'a mut bool,
        application: &'a CancellationToken,
        turn: &'a CancellationToken,
    ) -> Self {
        Self {
            input,
            queued,
            input_open,
            application: Box::pin(application.cancelled()),
            turn: Box::pin(turn.cancelled()),
        }
    }
}

impl Future for ParentDispatchControl<'_> {
    type Output = DispatchCancellation;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.application.as_mut().poll(cx).is_ready() {
            return Poll::Ready(DispatchCancellation::Shutdown);
        }
        if this.turn.as_mut().poll(cx).is_ready() {
            return Poll::Ready(DispatchCancellation::Explicit);
        }
        if *this.input_open {
            loop {
                match Pin::new(&mut *this.input).poll_recv(cx) {
                    Poll::Ready(Some(InputMessage::Interrupt)) => {
                        return Poll::Ready(DispatchCancellation::Explicit);
                    }
                    Poll::Ready(Some(message)) => this.queued.push_back(message),
                    Poll::Ready(None) => {
                        *this.input_open = false;
                        break;
                    }
                    Poll::Pending => break,
                }
            }
        }
        Poll::Pending
    }
}

/// Poll a control future once without waiting. This closes the race where a
/// tool result and an interrupt become ready together: no replacement call is
/// admitted after the interrupt is observable.
fn poll_control_now<C>(control: &mut C) -> Option<DispatchCancellation>
where
    C: Future<Output = DispatchCancellation> + Unpin,
{
    let mut context = Context::from_waker(noop_waker_ref());
    match Pin::new(control).poll(&mut context) {
        Poll::Ready(reason) => Some(reason),
        Poll::Pending => None,
    }
}

/// One in-flight tool execution carrying its slot index so results can be
/// recorded in original provider call order rather than completion order.
type ToolRun<'a> = Pin<Box<dyn Future<Output = (usize, ToolOutput, Instant)> + Send + 'a>>;

/// Execute one planned batch with bounded admission and shared cancellation
/// semantics. Results are returned in `batch.calls` order; hooks are called
/// as work completes, so a frontend can render real-time completion order.
#[cfg(test)]
pub(crate) async fn execute_tool_batch<C, H>(
    registry: &ToolRegistry,
    batch: &ToolBatch,
    launch_limit: usize,
    control: &mut C,
    hooks: &mut H,
) -> BatchOutcome
where
    C: Future<Output = DispatchCancellation> + Unpin,
    H: ToolDispatchHooks,
{
    execute_tool_batch_with_secrets(registry, batch, launch_limit, control, hooks, None, false)
        .await
}

async fn execute_with_secret_policy(
    registry: &ToolRegistry,
    name: &str,
    arguments: ExecutionArguments,
    secrets: Option<&SecretMasker>,
    restore_secrets: bool,
    notifications: NestedEventSink,
) -> ToolOutput {
    let output = if arguments.rejected_key || name == crate::secrets::REJECTED_TOOL_CALL_NAME {
        ToolOutput {
            content: "tool arguments were rejected because secret values and placeholders are not supported in JSON object keys".into(),
            is_error: true,
            summary: "rejected secret-bearing argument key".into(), images: Vec::new(),
}
    } else if name == CODEMODE_TOOL_NAME && registry.codemode_enabled() {
        let cancel = notifications.cancel.clone();
        let executor =
            AgentCodemodeExecutor::new(registry, secrets, restore_secrets, notifications);
        registry
            .execute_codemode(arguments.value, cancel, &executor)
            .await
    } else {
        registry
            .execute(name, arguments.value, notifications.cancel)
            .await
    };
    match secrets {
        Some(masker) => masker.mask_tool_output(output),
        None => output,
    }
}

/// Execute with optional output masking and local-tool argument restoration.
pub(crate) async fn execute_tool_batch_with_secrets<C, H>(
    registry: &ToolRegistry,
    batch: &ToolBatch,
    launch_limit: usize,
    control: &mut C,
    hooks: &mut H,
    secrets: Option<&SecretMasker>,
    restore_secrets: bool,
) -> BatchOutcome
where
    C: Future<Output = DispatchCancellation> + Unpin,
    H: ToolDispatchHooks,
{
    let launch_limit = launch_limit.max(1);
    let batch_cancel = CancellationToken::new();
    // Also cancel callbacks when the owning future is dropped, not only when
    // the control branch wins. Receivers/acks are dropped with the batch.
    let _cancel_on_drop = batch_cancel.clone().drop_guard();
    // Close nested admission before polling ready results on interruption.
    // Draining must never consume a start ack and launch a new mutation.
    let nested_admission = CancellationToken::new();
    let _admission_on_drop = nested_admission.clone().drop_guard();
    let (nested_sender, mut nested_receiver) = mpsc::channel::<NestedNotification>(16);
    let mut nested_error = None;
    let mut futures: FuturesUnordered<ToolRun<'_>> = FuturesUnordered::new();
    let mut starts: Vec<Option<Instant>> = (0..batch.calls.len()).map(|_| None).collect();
    let mut slots: Vec<Option<CallOutcome>> = (0..batch.calls.len()).map(|_| None).collect();
    let mut next_launch = 0usize;
    let mut finished = 0usize;
    let mut cancellation = poll_control_now(control);

    // Build the future for one call. The initial fill and the refill after a
    // completion must launch calls identically, so both go through here.
    let launch = |index: usize, started: Instant| -> ToolRun<'_> {
        let call = &batch.calls[index];
        let name = call.name.clone();
        let arguments = execution_arguments(registry, secrets, restore_secrets, call);
        let notifications = NestedEventSink {
            parent_call_id: call.id.clone(),
            sender: nested_sender.clone(),
            cancel: batch_cancel.clone(),
            admission: nested_admission.clone(),
        };
        Box::pin(async move {
            let output = execute_with_secret_policy(
                registry,
                &name,
                arguments,
                secrets,
                restore_secrets,
                notifications,
            )
            .await;
            (index, output, started)
        })
    };

    while cancellation.is_none() && next_launch < batch.calls.len().min(launch_limit) {
        let started = Instant::now();
        starts[next_launch] = Some(started);
        hooks.started(&batch.calls[next_launch], started, false);
        futures.push(launch(next_launch, started));
        next_launch += 1;
    }

    while cancellation.is_none() && finished < batch.calls.len() {
        tokio::select! {
            biased;
            reason = &mut *control => {
                cancellation = Some(reason);
            }
            Some(notification) = nested_receiver.recv() => {
                let result = hooks.nested(&notification.parent_call_id, notification.event);
                if let Err(error) = &result {
                    nested_error = Some(error.clone());
                    cancellation = Some(DispatchCancellation::Explicit);
                    // Stop all callbacks before returning the failed ack.
                    batch_cancel.cancel();
                }
                let _ = notification.ack.send(result);
            }
            item = futures.next() => match item {
                Some((index, output, started)) => {
                    hooks.finished(&batch.calls[index], &output, started, CallState::Completed);
                    slots[index] = Some(CallOutcome { output });
                    finished += 1;
                    if finished == batch.calls.len() {
                        break;
                    }
                    // Poll the control before refilling a freed slot. A
                    // ready interrupt wins over a simultaneous completion.
                    if let Some(reason) = poll_control_now(control) {
                        cancellation = Some(reason);
                        break;
                    }
                    if next_launch < batch.calls.len() {
                        let started = Instant::now();
                        starts[next_launch] = Some(started);
                        hooks.started(&batch.calls[next_launch], started, false);
                        futures.push(launch(next_launch, started));
                        next_launch += 1;
                    }
                }
                None => break,
            }
        }
    }

    if cancellation.is_some() {
        nested_admission.cancel();
        // Harvest work that completed before user cancellation was broadcast.
        // Except after a persistence failure, cancel only after this drain so
        // a ready mutation result is not relabelled as unknown cancellation.
        while let Some(Some((index, output, started))) = futures.next().now_or_never() {
            hooks.finished(&batch.calls[index], &output, started, CallState::Completed);
            slots[index] = Some(CallOutcome { output });
        }
        batch_cancel.cancel();
    }
    drop(futures);

    let mut outcomes = Vec::with_capacity(batch.calls.len());
    for (index, call) in batch.calls.iter().enumerate() {
        let outcome = slots[index].take().unwrap_or_else(|| {
            let started = starts[index].unwrap_or_else(|| {
                let started = Instant::now();
                hooks.started(call, started, true);
                started
            });
            let launched = starts[index].is_some();
            let content = if launched && batch.class != Concurrency::ReadOnly {
                "cancelled; execution status unknown"
            } else {
                "cancelled"
            };
            let output = ToolOutput {
                content: content.to_owned(),
                is_error: true,
                summary: call_summary(&call.name, &call.arguments),
                images: Vec::new(),
            };
            let state = CallState::Cancelled { launched };
            hooks.finished(call, &output, started, state);
            CallOutcome { output }
        });
        outcomes.push(outcome);
    }

    BatchOutcome {
        outcomes,
        cancellation,
        nested_error,
    }
}

impl Agent {
    /// Dispatch a turn's tool calls in program order, running provably
    /// read-only batches concurrently (bounded by
    /// [`MAX_CONCURRENT_READ_ONLY_TOOLS`]) and exclusive calls alone.
    ///
    /// Event contract: `ToolCallStarted` fires when a call is admitted, and
    /// once more as a synthetic lifecycle marker for a never-admitted call
    /// cancelled before the batch could start it. `ToolCallFinished` fires
    /// exactly once for every such lifecycle, while real finishes can arrive
    /// in completion order. History and the durable session remain in
    /// original call order.
    ///
    /// Cancellation is uniform and exactly-once: the executor gives each
    /// batch a private tool token, drains ready results, then cancels the
    /// unresolved work before synthesizing its durable outcomes.
    /// Calls that completed keep their real events; launched-but-unfinished
    /// calls get one synthetic cancelled finish; calls never launched get a
    /// synthetic start + cancelled finish pair so every frontend sees a
    /// balanced lifecycle; all of them still receive failed tool results in
    /// parent history so provider history stays valid.
    ///
    /// Returns whether the round called a tool that ends the prewalk
    /// planning phase, directly or through codemode.
    pub(crate) async fn dispatch_tool_batches(
        &mut self,
        tool_calls: Vec<ToolCall>,
        events: &mpsc::UnboundedSender<AgentEvent>,
        input: &mut mpsc::UnboundedReceiver<InputMessage>,
        cancel: &CancellationToken,
    ) -> Result<bool, TurnError> {
        let mut handoff = tool_calls.iter().any(|call| triggers_handoff(&call.name));
        let mut batches = plan_tool_batches_with_secrets(
            tool_calls,
            &self.tools,
            Some(self.secret_masker.as_ref()),
            true,
        )
        .into_iter();
        while let Some(batch) = batches.next() {
            let limit = if batch.concurrent() {
                match batch.class {
                    Concurrency::ReadOnly => MAX_CONCURRENT_READ_ONLY_TOOLS,
                    Concurrency::Parallel => self.subagent_limits.max_concurrent,
                    Concurrency::Exclusive => 1,
                }
            } else {
                1
            };
            if batch.calls.len() > 1 {
                tracing::debug!(
                    count = batch.calls.len(),
                    class = ?batch.class,
                    launch_limit = limit,
                    "running concurrent tool batch"
                );
            }

            let mut control = ParentDispatchControl::new(
                input,
                &mut self.input.queued,
                &mut self.input.open,
                &self.cancel,
                cancel,
            );
            let mut hooks = AgentToolDispatchHooks::new(
                events,
                self.session.as_mut(),
                self.secret_masker.as_ref(),
            );
            let outcome = execute_tool_batch_with_secrets(
                &self.tools,
                &batch,
                limit,
                &mut control,
                &mut hooks,
                Some(self.secret_masker.as_ref()),
                true,
            )
            .await;
            drop(control);
            handoff |= hooks.nested_handoff;
            drop(hooks);
            if let Some(error) = outcome.nested_error {
                return Err(TurnError::Persist(error));
            }

            for (call, call_outcome) in batch.calls.iter().zip(outcome.outcomes) {
                self.persist_tool_result(
                    call,
                    &call_outcome.output.content,
                    call_outcome.output.is_error,
                    events,
                )?;
                let mut content = vec![Content::ToolResult {
                    tool_call_id: call.id.clone(),
                    content: call_outcome.output.content,
                    is_error: call_outcome.output.is_error,
                }];
                // Images ride in the same tool message, after their result.
                // Error results keep theirs too: a codemode snippet that fails
                // after taking a picture still delivers the picture.
                let images = self
                    .describe_tool_images(
                        &call_outcome.output.summary,
                        call_outcome.output.images,
                        events,
                        cancel,
                    )
                    .await;
                if !images.is_empty() {
                    self.persist_event(
                        SessionEvent::ToolImages {
                            tool_call_id: call.id.clone(),
                            images: images.iter().map(session::StoredImage::from).collect(),
                        },
                        events,
                    )?;
                    content.extend(images.into_iter().map(Content::Image));
                }
                self.history.push(Message {
                    role: Role::Tool,
                    content,
                });
            }

            if let Some(reason) = outcome.cancellation {
                // The assistant already announced calls in later batches. Do
                // not execute them, but close each call in both histories
                // before appending the cancellation marker.
                for pending in batches {
                    for call in &pending.calls {
                        let started = Instant::now();
                        let mut hooks =
                            AgentToolDispatchHooks::new(events, None, self.secret_masker.as_ref());
                        hooks.started(call, started, true);
                        let output = ToolOutput {
                            content: "cancelled".into(),
                            is_error: true,
                            summary: call_summary(&call.name, &call.arguments),
                            images: Vec::new(),
                        };
                        hooks.finished(
                            call,
                            &output,
                            started,
                            CallState::Cancelled { launched: false },
                        );
                        drop(hooks);
                        self.persist_tool_result(call, &output.content, true, events)?;
                        self.history.push(Message {
                            role: Role::Tool,
                            content: vec![Content::ToolResult {
                                tool_call_id: call.id.clone(),
                                content: output.content,
                                is_error: true,
                            }],
                        });
                    }
                }
                // Mark the turn token so the enclosing turn returns rather
                // than issuing a provider request after an interrupt.
                if reason == DispatchCancellation::Explicit {
                    cancel.cancel();
                }
                self.persist_cancelled(
                    match reason {
                        DispatchCancellation::Explicit => "tool execution interrupted",
                        DispatchCancellation::Shutdown => "application shutdown",
                    },
                    events,
                )?;
                if reason == DispatchCancellation::Shutdown {
                    return Err(TurnError::Shutdown);
                }
                return Ok(handoff);
            }
        }
        Ok(handoff)
    }
}

fn send_started(events: &mpsc::UnboundedSender<AgentEvent>, call: &ToolCall) {
    send(
        events,
        AgentEvent::ToolCallStarted {
            call_id: call.id.clone(),
            name: call.name.clone(),
            summary: call_summary(&call.name, &call.arguments),
        },
    );
}

fn send_finished(
    events: &mpsc::UnboundedSender<AgentEvent>,
    call: &ToolCall,
    result: &ToolOutput,
    started: Instant,
) {
    send(
        events,
        AgentEvent::ToolCallFinished {
            call_id: call.id.clone(),
            name: call.name.clone(),
            summary: result.summary.clone(),
            ok: !result.is_error,
            duration_ms: started.elapsed().as_millis() as u64,
            output: result.content.clone(),
            error: result.is_error.then(|| result.content.clone()),
        },
    );
}

#[cfg(test)]
mod codemode_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::sync::Notify;
    use tools::{Tool, ToolSpec};

    struct TestTool {
        class: Concurrency,
        started: Option<Arc<Notify>>,
    }

    #[async_trait]
    impl Tool for TestTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                definition: llm::ToolDefinition {
                    name: "test".into(),
                    description: "test tool".into(),
                    parameters: json!({"type": "object"}),
                },
                prompt: tools::ToolPrompt::default(),
            }
        }

        fn concurrency(&self, _args: &Value) -> Concurrency {
            self.class
        }

        async fn execute(&self, args: Value, _cancel: CancellationToken) -> ToolOutput {
            if let Some(started) = &self.started {
                started.notify_one();
                std::future::pending::<()>().await;
            }
            tokio::time::sleep(Duration::from_millis(
                args.get("delay_ms").and_then(Value::as_u64).unwrap_or(0),
            ))
            .await;
            ToolOutput {
                content: args["label"].as_str().unwrap_or_default().to_owned(),
                is_error: false,
                summary: "test".into(),
                images: Vec::new(),
            }
        }
    }

    fn call(id: &str, label: &str, delay_ms: u64) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: "test".into(),
            arguments: json!({"label": label, "delay_ms": delay_ms}),
        }
    }

    #[tokio::test]
    async fn restores_only_for_opted_in_tools_and_masks_the_result() {
        struct SecretTool {
            name: &'static str,
            restore: bool,
            received: Arc<std::sync::Mutex<Option<Value>>>,
        }

        #[async_trait]
        impl Tool for SecretTool {
            fn spec(&self) -> ToolSpec {
                ToolSpec {
                    definition: llm::ToolDefinition {
                        name: self.name.into(),
                        description: "secret test".into(),
                        parameters: json!({"type": "object"}),
                    },
                    prompt: tools::ToolPrompt::default(),
                }
            }

            fn accepts_restored_secrets(&self) -> bool {
                self.restore
            }

            async fn execute(&self, args: Value, _cancel: CancellationToken) -> ToolOutput {
                *self.received.lock().unwrap() = Some(args.clone());
                ToolOutput {
                    content: args["value"].as_str().unwrap().into(),
                    is_error: false,
                    summary: args["value"].as_str().unwrap().into(),
                    images: Vec::new(),
                }
            }
        }

        let local_received = Arc::new(std::sync::Mutex::new(None));
        let external_received = Arc::new(std::sync::Mutex::new(None));
        let registry = ToolRegistry::try_new(vec![
            Box::new(SecretTool {
                name: "local",
                restore: true,
                received: local_received.clone(),
            }),
            Box::new(SecretTool {
                name: "external",
                restore: false,
                received: external_received.clone(),
            }),
        ])
        .unwrap();
        let masker = SecretMasker::new([("TOKEN".into(), "secret-value".into())]).unwrap();
        let placeholder = "{{harness-secret:TOKEN}}";
        let batch = ToolBatch {
            calls: vec![
                ToolCall {
                    id: "local".into(),
                    name: "local".into(),
                    arguments: json!({"value": placeholder}),
                },
                ToolCall {
                    id: "external".into(),
                    name: "external".into(),
                    arguments: json!({"value": placeholder}),
                },
            ],
            class: Concurrency::Exclusive,
        };
        let cancel = CancellationToken::new();
        let mut control = CancellationControl::new(&cancel, DispatchCancellation::Explicit);
        let mut hooks = NoopToolDispatchHooks;

        let outcome = execute_tool_batch_with_secrets(
            &registry,
            &batch,
            1,
            &mut control,
            &mut hooks,
            Some(&masker),
            true,
        )
        .await;

        assert_eq!(
            local_received.lock().unwrap().as_ref().unwrap()["value"],
            "secret-value"
        );
        assert_eq!(
            external_received.lock().unwrap().as_ref().unwrap()["value"],
            placeholder
        );
        assert_eq!(outcome.outcomes[0].output.content, placeholder);
        assert_eq!(outcome.outcomes[0].output.summary, placeholder);

        let rejected_batch = ToolBatch {
            calls: vec![ToolCall {
                id: "rejected".into(),
                name: "local".into(),
                arguments: Value::Object(serde_json::Map::from_iter([(
                    placeholder.into(),
                    json!("cannot become a secret key"),
                )])),
            }],
            class: Concurrency::Exclusive,
        };
        let mut control = CancellationControl::new(&cancel, DispatchCancellation::Explicit);
        let rejected = execute_tool_batch_with_secrets(
            &registry,
            &rejected_batch,
            1,
            &mut control,
            &mut hooks,
            Some(&masker),
            true,
        )
        .await;
        assert!(rejected.outcomes[0].output.is_error);
        assert!(
            rejected.outcomes[0]
                .output
                .content
                .contains("were rejected")
        );

        let legitimate_marker_batch = ToolBatch {
            calls: vec![ToolCall {
                id: "legitimate-marker".into(),
                name: "local".into(),
                arguments: json!({
                    "value": placeholder,
                    "__harness_secret_key_error": "ordinary user data"
                }),
            }],
            class: Concurrency::Exclusive,
        };
        let mut control = CancellationControl::new(&cancel, DispatchCancellation::Explicit);
        let legitimate_marker = execute_tool_batch_with_secrets(
            &registry,
            &legitimate_marker_batch,
            1,
            &mut control,
            &mut hooks,
            Some(&masker),
            true,
        )
        .await;
        assert!(!legitimate_marker.outcomes[0].output.is_error);
        assert_eq!(legitimate_marker.outcomes[0].output.content, placeholder);
    }

    #[tokio::test]
    async fn shared_executor_keeps_original_result_order() {
        let registry = ToolRegistry::try_new(vec![Box::new(TestTool {
            class: Concurrency::Parallel,
            started: None,
        })])
        .unwrap();
        let batch = ToolBatch {
            calls: vec![call("first", "first", 30), call("second", "second", 1)],
            class: Concurrency::Parallel,
        };
        let cancel = CancellationToken::new();
        let mut control = CancellationControl::new(&cancel, DispatchCancellation::Explicit);
        let mut hooks = NoopToolDispatchHooks;
        let outcome = execute_tool_batch(&registry, &batch, 2, &mut control, &mut hooks).await;

        assert_eq!(outcome.cancellation, None);
        let labels: Vec<&str> = outcome
            .outcomes
            .iter()
            .map(|outcome| outcome.output.content.as_str())
            .collect();
        assert_eq!(labels, vec!["first", "second"]);
    }

    #[tokio::test]
    async fn shared_executor_retains_ready_result_racing_cancellation() {
        // A call that completed before cancellation was observed keeps its
        // real result: the ready-drain after cancellation harvests it
        // instead of relabelling it as unknown cancellation. This is the
        // shared-executor path both parent and child (subagent) dispatch
        // flow through, so it pins the behavior for both.
        let finished_first = Arc::new(Notify::new());
        let release_second = Arc::new(Notify::new());
        struct GatedTool {
            finished_first: Arc<Notify>,
            release_second: Arc<Notify>,
        }
        #[async_trait]
        impl Tool for GatedTool {
            fn spec(&self) -> ToolSpec {
                ToolSpec {
                    definition: llm::ToolDefinition {
                        name: "gated".into(),
                        description: "gated tool".into(),
                        parameters: json!({"type": "object"}),
                    },
                    prompt: tools::ToolPrompt::default(),
                }
            }
            fn concurrency(&self, _args: &Value) -> Concurrency {
                Concurrency::Parallel
            }
            async fn execute(&self, args: Value, _cancel: CancellationToken) -> ToolOutput {
                if args["label"] == "first" {
                    self.finished_first.notify_one();
                    // Stay in-flight (but already completed-from-the-test's
                    // view) until the test releases us — then report the
                    // real result while cancellation is already pending.
                    self.release_second.notified().await;
                    ToolOutput {
                        content: "first".into(),
                        is_error: false,
                        summary: "gated".into(),
                        images: Vec::new(),
                    }
                } else {
                    // Park until the batch token is cancelled; the drop
                    // ends this future without a result (unresolved).
                    std::future::pending::<()>().await;
                    unreachable!("cancelled futures are dropped before returning")
                }
            }
        }
        let registry = ToolRegistry::try_new(vec![Box::new(GatedTool {
            finished_first: finished_first.clone(),
            release_second: release_second.clone(),
        })])
        .unwrap();
        let batch = ToolBatch {
            calls: vec![
                ToolCall {
                    id: "first".into(),
                    name: "gated".into(),
                    arguments: json!({"label": "first"}),
                },
                ToolCall {
                    id: "second".into(),
                    name: "gated".into(),
                    arguments: json!({"label": "second"}),
                },
            ],
            class: Concurrency::Parallel,
        };
        let cancel = CancellationToken::new();
        let mut control = CancellationControl::new(&cancel, DispatchCancellation::Explicit);
        let mut hooks = NoopToolDispatchHooks;
        let mut execution = Box::pin(execute_tool_batch(
            &registry,
            &batch,
            2,
            &mut control,
            &mut hooks,
        ));
        // Both calls are in flight. Cancel while the first is parked just
        // before reporting: the `select!` observes cancellation, then the
        // ready-drain must still harvest the first call's real result once
        // the test releases it.
        tokio::select! {
            _ = finished_first.notified() => cancel.cancel(),
            _ = &mut execution => panic!("batch completed before cancellation"),
        }
        release_second.notify_one();
        let outcome = execution.await;

        assert_eq!(outcome.cancellation, Some(DispatchCancellation::Explicit));
        assert_eq!(outcome.outcomes[0].output.content, "first");
        assert!(!outcome.outcomes[0].output.is_error);
        assert_eq!(
            outcome.outcomes[1].output.content,
            "cancelled; execution status unknown"
        );
    }

    #[tokio::test]
    async fn shared_executor_distinguishes_launched_and_queued_cancellation() {
        let started = Arc::new(Notify::new());
        let registry = ToolRegistry::try_new(vec![Box::new(TestTool {
            class: Concurrency::Exclusive,
            started: Some(started.clone()),
        })])
        .unwrap();
        let batch = ToolBatch {
            calls: vec![call("first", "first", 0), call("second", "second", 0)],
            class: Concurrency::Exclusive,
        };
        let cancel = CancellationToken::new();
        let mut control = CancellationControl::new(&cancel, DispatchCancellation::Explicit);
        let mut hooks = NoopToolDispatchHooks;
        let mut execution = Box::pin(execute_tool_batch(
            &registry,
            &batch,
            1,
            &mut control,
            &mut hooks,
        ));
        tokio::select! {
            outcome = &mut execution => panic!("batch completed unexpectedly: {}", outcome.outcomes.len()),
            _ = started.notified() => cancel.cancel(),
        }
        let outcome = execution.await;

        assert_eq!(outcome.cancellation, Some(DispatchCancellation::Explicit));
        assert_eq!(
            outcome.outcomes[0].output.content,
            "cancelled; execution status unknown"
        );
        assert_eq!(outcome.outcomes[1].output.content, "cancelled");
    }
}
