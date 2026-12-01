//! Cut-point selection over session events (pure).
//!
//! The planner decides *where* to cut a session's event log for compaction.
//! It never mutates anything: it returns a [`CompactionPlan`] describing the
//! boundary and the events to summarize; the agent persists the summary.
//!
//! Keep-recent is turn-count primary (last N user turns complete), with the
//! token cap as a backstop: when the last N turns alone exceed
//! `keep_recent_tokens`, the cut moves to an assistant message mid-turn — a
//! "split turn".

use crate::estimate::estimate_provider_context_tokens;
use crate::policy::CompactionPolicy;
use session::model::{Session, SessionEvent, SessionEventRecord, StoredContent};
use session::model::{events_after_latest_compaction, latest_compaction_boundary};

/// A completed compaction plan: what to summarize and where the new
/// boundary is.
#[derive(Clone, Debug, PartialEq)]
pub struct CompactionPlan {
    /// Sequence boundary a new `CompactionSummary { compacted_through: … }`
    /// event will carry. Everything at or below this sequence (from the
    /// previous compaction's boundary onward) is represented by the summary.
    pub boundary: u64,
    /// Events between the previous compaction's boundary and `boundary` that
    /// become the summarize input. Folded into the next summary on repeated
    /// compaction (iterative compaction).
    pub to_summarize: Vec<SessionEventRecord>,
    /// The most recent previous summarizer output, if any, threaded into the
    /// summarizer so context survives across compactions.
    pub previous_summary: Option<String>,
}

/// Plan a compaction for `session` under `policy`, or return `None` when
/// there is nothing meaningful to summarize (first turn, no new events since
/// the last compaction, or the active region is already within the keep
/// budget).
///
/// `estimated_context_tokens` is the agent's current estimate of the full
/// context size (exact last-request usage when available). The planner does
/// not trigger on it — the agent decides *when* — but it is accepted so
/// callers can short-circuit on clear no-pressure sessions and so future
/// token-calibration work has a stable hook.
pub fn plan_compaction(
    session: &Session,
    policy: &CompactionPolicy,
    estimated_context_tokens: u64,
) -> Option<CompactionPlan> {
    // Never bother planning when the whole session clearly fits in the keep
    // budget: there is nothing to compress.
    if estimated_context_tokens > 0 && estimated_context_tokens <= policy.keep_recent_tokens {
        return None;
    }

    let (previous_boundary, previous_summary) = previous_compaction(session);

    // The live region = events kept since the most recent compaction boundary
    // (the summary event itself plus everything after it in the same region).
    let active = events_after_latest_compaction(&session.events);
    let live: Vec<&SessionEventRecord> = active
        .iter()
        .copied()
        .filter(|record| !is_compaction(record))
        .collect();

    let cut = choose_cut(&live, policy)?;

    let cut_record = live[cut];
    let boundary = cut_record.sequence.saturating_sub(1);
    if boundary <= previous_boundary {
        // Cutting here would not advance past the previous compaction — either
        // there is no pressure or there is nothing new to summarize.
        return None;
    }

    build_plan(session, previous_boundary, previous_summary, boundary)
}

/// Plan a compaction to recover from a context-overflow rejection.
///
/// [`plan_compaction`] always retains a tail that starts at a valid cut. When
/// the newest unit alone (for example a huge tool result and its call) is
/// larger than `keep_recent_tokens`, that tail keeps the oversized material,
/// so every retried request overflowed again and recovery failed every turn.
/// In that case, or when no cut exists, summarize the whole live region
/// instead, provided every tool call in it has a result. Serialization caps
/// tool results, so the summary fits where the raw unit did not. The next
/// request then starts from the summary alone.
pub fn plan_overflow_compaction(
    session: &Session,
    policy: &CompactionPolicy,
    estimated_context_tokens: u64,
) -> Option<CompactionPlan> {
    let active = events_after_latest_compaction(&session.events);
    let live: Vec<&SessionEventRecord> = active
        .iter()
        .copied()
        .filter(|record| !is_compaction(record))
        .collect();
    if let Some(plan) = plan_compaction(session, policy, estimated_context_tokens) {
        let tail_tokens = live
            .iter()
            .filter(|record| record.sequence > plan.boundary)
            .map(|record| event_tokens(record))
            .fold(0u64, u64::saturating_add);
        if tail_tokens <= policy.keep_recent_tokens {
            return Some(plan);
        }
    }
    let (_, resolved) = scan_cut_points(&live);
    if !resolved {
        return None;
    }
    let boundary = live.last()?.sequence;
    let (previous_boundary, previous_summary) = previous_compaction(session);
    if boundary <= previous_boundary {
        return None;
    }
    build_plan(session, previous_boundary, previous_summary, boundary)
}

/// The previous compaction's boundary and summary, if any.
fn previous_compaction(session: &Session) -> (u64, Option<String>) {
    match latest_compaction_boundary(&session.events) {
        Some((sequence, boundary)) => {
            let summary = session
                .events
                .iter()
                .find(|record| record.sequence == sequence)
                .and_then(|record| match &record.event {
                    SessionEvent::CompactionSummary { summary, .. } => Some(summary.clone()),
                    _ => None,
                });
            (boundary, summary)
        }
        None => (0, None),
    }
}

/// Collect the events between the previous boundary and `boundary`.
fn build_plan(
    session: &Session,
    previous_boundary: u64,
    previous_summary: Option<String>,
    boundary: u64,
) -> Option<CompactionPlan> {
    let to_summarize: Vec<SessionEventRecord> = session
        .events
        .iter()
        .filter(|record| {
            record.sequence > previous_boundary
                && record.sequence <= boundary
                && !is_compaction(record)
        })
        .cloned()
        .collect();
    if to_summarize.is_empty() {
        return None;
    }
    Some(CompactionPlan {
        boundary,
        to_summarize,
        previous_summary,
    })
}

fn is_compaction(record: &SessionEventRecord) -> bool {
    matches!(record.event, SessionEvent::CompactionSummary { .. })
}

/// Event kinds that can begin the retained tail. Cutting before a
/// `UserMessage` is a normal turn boundary; before an `AssistantMessage` is a
/// split turn. A standalone `ToolCall` may begin the tail only when there are
/// no earlier unresolved calls in the retained region. We never cut before a
/// `ToolResult` — that would orphan a tool call from its result.
fn is_cut_point(record: &SessionEventRecord) -> bool {
    matches!(
        record.event,
        SessionEvent::UserMessage { .. }
            | SessionEvent::AssistantMessage { .. }
            | SessionEvent::ToolCall { .. }
    )
}

/// Return cut points whose prefix leaves no unresolved tool calls. This is
/// deliberately separate from the event-kind check above: a parallel batch
/// can contain several standalone calls, and cutting before the second one
/// would leave the first call in the summarized prefix while retaining its
/// result in the live tail.
fn valid_cut_points(live: &[&SessionEventRecord]) -> Vec<usize> {
    scan_cut_points(live).0
}

/// Valid cut points, plus whether every tool call in `live` has a result
/// (so the whole region can be summarized without splitting a call).
fn scan_cut_points(live: &[&SessionEventRecord]) -> (Vec<usize>, bool) {
    let mut pending = Vec::<String>::new();
    let mut cut_points = Vec::new();
    // Mirrors `session`'s tracker: after an `Error` or cancellation, the next
    // user/assistant/tool-call event abandons any calls still pending.
    let mut cancelled = false;
    // Calls abandoned by that rule, with the index that abandoned them. A
    // legacy log may still answer one later; a cut between the two would
    // summarize the call and retain its result.
    let mut abandoned = Vec::<(String, usize)>::new();
    let mut late_results = Vec::<(usize, usize)>::new();
    for (index, record) in live.iter().enumerate() {
        // Checked before the tail is closed: a boundary at the event that
        // closes it would still leave the call unresolved for validation.
        if is_cut_point(record) && pending.is_empty() {
            cut_points.push(index);
        }
        if cancelled
            && matches!(
                record.event,
                SessionEvent::UserMessage { .. }
                    | SessionEvent::AssistantMessage { .. }
                    | SessionEvent::ToolCall { .. }
            )
        {
            abandoned.extend(pending.drain(..).map(|id| (id, index)));
        }
        match &record.event {
            SessionEvent::AssistantMessage { message } => {
                for content in &message.content {
                    if let StoredContent::ToolCall { id, .. } = content {
                        pending.push(id.clone());
                    }
                }
                cancelled = false;
            }
            SessionEvent::ToolCall { call } => {
                pending.push(call.id.clone());
                cancelled = false;
            }
            SessionEvent::ToolResult { tool_call_id, .. } => {
                if let Some((_, closed_at)) = abandoned.iter().find(|(id, _)| id == tool_call_id) {
                    late_results.push((*closed_at, index));
                }
                if let Some(position) = pending.iter().position(|id| id == tool_call_id) {
                    pending.remove(position);
                }
            }
            SessionEvent::TurnCancelled { .. } => {
                pending.clear();
                cancelled = true;
            }
            SessionEvent::Error { .. } => cancelled = true,
            SessionEvent::UserMessage { .. }
            | SessionEvent::Reasoning { .. }
            | SessionEvent::ModelChange { .. }
            | SessionEvent::Usage { .. }
            | SessionEvent::MetadataChange { .. }
            | SessionEvent::CompactionSummary { .. }
            | SessionEvent::ToolImages { .. }
            | SessionEvent::Unknown { .. } => {}
        }
    }
    cut_points.retain(|cut| {
        !late_results
            .iter()
            .any(|(closed_at, result_at)| (*closed_at..=*result_at).contains(cut))
    });
    let resolved = pending.is_empty();
    (cut_points, resolved)
}

/// Estimated provider-context tokens represented by a live event.
fn event_tokens(record: &SessionEventRecord) -> u64 {
    // Planning must budget the provider context, not the shorter summarizer
    // transcript. In particular, retained tool results are sent in full and
    // provider-owned opaque state may be required for replay.
    let messages = record.event.to_messages();
    if messages.is_empty() {
        return 0;
    }
    estimate_provider_context_tokens(None, &[], &messages).saturating_add(4)
}

/// Choose the cut index within `live` under the policy, or `None` when there
/// is no pressure (fewer than `keep_recent_turns` complete turns and the whole
/// region is within the token cap).
fn choose_cut(live: &[&SessionEventRecord], policy: &CompactionPolicy) -> Option<usize> {
    if live.is_empty() {
        return None;
    }
    // Prefix-sum of estimated tokens so suffix totals are O(1).
    let mut suffix = vec![0u64; live.len() + 1];
    for i in (0..live.len()).rev() {
        suffix[i] = suffix[i + 1].saturating_add(event_tokens(live[i]));
    }
    let cut_points = valid_cut_points(live);

    // --- Phase 1: turn-count primary -------------------------------------
    // Walk backward from the newest event until we have keep_recent_turns
    // complete user turns. The oldest kept event at that point is a user
    // message, so the cut is normally a turn boundary. Zero means "no turn
    // rule": skip this phase and let the token backstop choose. A user
    // message that is not a valid cut point (for example inside an open tool
    // call) is never returned, because a cut there would split a call from
    // its result and the session would reject the summary.
    let mut turn_cut: Option<usize> = None;
    if policy.keep_recent_turns > 0 {
        let mut turns = 0usize;
        for i in (0..live.len()).rev() {
            if matches!(live[i].event, SessionEvent::UserMessage { .. }) {
                turns = turns.saturating_add(1);
            }
            if turns >= policy.keep_recent_turns {
                turn_cut = Some(i);
                break;
            }
        }
    }

    if let Some(turn_index) = turn_cut {
        if suffix[turn_index] <= policy.keep_recent_tokens
            && cut_points.binary_search(&turn_index).is_ok()
        {
            return Some(turn_index);
        }
    } else if suffix[0] <= policy.keep_recent_tokens {
        // Fewer than keep_recent_turns in the whole live region and it all
        // fits the budget → nothing to compact.
        return None;
    }

    // --- Phase 2: token backstop -----------------------------------------
    // The last N turns alone exceed keep_recent_tokens (or there are fewer
    // than N turns but we are already over budget). Keep the newest content
    // up to the token cap, snapping to the nearest valid cut point. This can
    // land mid-turn on an assistant message (split turn).
    let mut accumulated = 0u64;
    let mut cut = *cut_points.first()?;
    for i in (0..live.len()).rev() {
        accumulated = accumulated.saturating_add(suffix[i].saturating_sub(suffix[i + 1]));
        if accumulated >= policy.keep_recent_tokens {
            cut = snap_cut_point(live, &cut_points, i).unwrap_or(cut);
            break;
        }
    }
    Some(cut)
}

/// Snap a token-driven cut to a valid boundary. Prefer splitting before an
/// assistant response when a huge retained tool result would otherwise make
/// the nearest boundary the standalone tool call; this preserves the whole
/// call/result pair while keeping the cut semantically at a turn boundary.
fn snap_cut_point(
    live: &[&SessionEventRecord],
    cut_points: &[usize],
    index: usize,
) -> Option<usize> {
    let tool_index = cut_points
        .iter()
        .copied()
        .rev()
        .find(|&candidate| candidate <= index)?;
    if matches!(live[tool_index].event, SessionEvent::ToolCall { .. }) {
        cut_points
            .iter()
            .copied()
            .rev()
            .find(|&prior| {
                prior < tool_index
                    && matches!(live[prior].event, SessionEvent::AssistantMessage { .. })
            })
            .or(Some(tool_index))
    } else {
        Some(tool_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::Message;
    use serde_json::json;
    use session::model::{EventId, Session, SessionMetadata, StoredMessage, StoredToolCall};

    fn new_session() -> Session {
        Session::new(SessionMetadata::new("/tmp/project", None, None))
    }

    fn push_user(session: &mut Session, text: &str) {
        session.append(SessionEvent::UserMessage {
            message: StoredMessage::from_llm(&Message::user(text)),
        });
    }

    fn push_assistant(session: &mut Session, text: &str) {
        session.append(SessionEvent::AssistantMessage {
            message: StoredMessage::from_llm(&Message::assistant(vec![llm::Content::Text(
                text.into(),
            )])),
        });
    }

    fn push_tool_call(session: &mut Session, id: &str, name: &str) {
        session.append(SessionEvent::ToolCall {
            call: StoredToolCall {
                id: id.into(),
                name: name.into(),
                arguments: json!({}),
            },
        });
    }

    fn push_tool_result(session: &mut Session, id: &str, content: &str) {
        session.append(SessionEvent::ToolResult {
            tool_call_id: id.into(),
            content: content.into(),
            is_error: false,
            tool_name: None,
        });
    }

    #[test]
    fn overflow_compaction_summarizes_after_mid_tool_call_error() {
        let mut session = new_session();
        push_user(&mut session, "start");
        push_tool_call(&mut session, "call-a", "read");
        session.append(SessionEvent::Error {
            message: "stream died".into(),
        });
        push_user(&mut session, &"z".repeat(400_000));
        push_assistant(&mut session, "answer");
        let policy = CompactionPolicy {
            keep_recent_turns: 1,
            keep_recent_tokens: 20_000,
            ..CompactionPolicy::default()
        };
        let plan = plan_overflow_compaction(&session, &policy, 500_000)
            .expect("an error tail must not block overflow compaction");
        // Never the user message that closes the error tail: validation
        // still sees the call as unresolved at that boundary.
        let closing_user = session.events[3].sequence;
        assert!(plan.boundary > closing_user);
    }

    #[test]
    fn legacy_late_result_is_never_split_from_its_call_by_a_cut() {
        let mut session = new_session();
        push_user(&mut session, "start");
        push_tool_call(&mut session, "call-a", "read");
        session.append(SessionEvent::Error {
            message: "stream died".into(),
        });
        push_user(&mut session, "again");
        push_assistant(&mut session, "thinking");
        // Shape written by earlier versions: the result lands after the turn.
        let sequence = session.events.last().unwrap().sequence + 1;
        let mut late = session.events[1].clone();
        late.id = EventId::new();
        late.sequence = sequence;
        late.event = SessionEvent::ToolResult {
            tool_call_id: "call-a".into(),
            content: "late".into(),
            is_error: false,
            tool_name: Some("read".into()),
        };
        session.events.push(late);
        let live = session.events.iter().collect::<Vec<_>>();
        // user(0) call(1) error(2) user(3) assistant(4) result(5): cuts at
        // 3 and 4 would split call-a from its result.
        assert_eq!(scan_cut_points(&live).0, vec![0, 1]);
    }

    #[test]
    fn bare_error_tail_is_not_compacted() {
        let mut session = new_session();
        push_user(&mut session, &"z".repeat(400_000));
        push_tool_call(&mut session, "call-a", "read");
        session.append(SessionEvent::Error {
            message: "stream died".into(),
        });
        let policy = CompactionPolicy {
            keep_recent_turns: 1,
            keep_recent_tokens: 20_000,
            ..CompactionPolicy::default()
        };
        let live = session.events.iter().collect::<Vec<_>>();
        assert!(!scan_cut_points(&live).1);
        assert!(plan_overflow_compaction(&session, &policy, 500_000).is_none());
    }

    #[test]
    fn parallel_standalone_calls_are_one_compaction_unit() {
        let mut session = new_session();
        push_user(&mut session, "run these calls");
        push_tool_call(&mut session, "call-a", "read");
        push_tool_call(&mut session, "call-b", "read");
        push_tool_result(&mut session, "call-a", "result a");
        push_tool_result(&mut session, "call-b", "result b");
        let live = session.events.iter().collect::<Vec<_>>();
        let cut_points = valid_cut_points(&live);
        let call_a = live
            .iter()
            .position(|record| matches!(record.event, SessionEvent::ToolCall { ref call } if call.id == "call-a"))
            .unwrap();
        let call_b = live
            .iter()
            .position(|record| matches!(record.event, SessionEvent::ToolCall { ref call } if call.id == "call-b"))
            .unwrap();
        assert!(cut_points.contains(&call_a));
        assert!(
            !cut_points.contains(&call_b),
            "a compaction cut must not split a parallel call batch"
        );
    }

    fn default_policy() -> CompactionPolicy {
        CompactionPolicy {
            keep_recent_turns: 2,
            keep_recent_tokens: 8_000,
            ..CompactionPolicy::default()
        }
    }

    /// Build several turns of a realistic size so compaction pressure is real.
    fn grow_session(turns: usize, bytes_per_turn: usize) -> Session {
        let mut session = new_session();
        for index in 0..turns {
            push_user(&mut session, &format!("question {index}"));
            push_assistant(&mut session, &"a".repeat(bytes_per_turn));
            push_tool_call(&mut session, &format!("call-{index}"), "read");
            push_tool_result(
                &mut session,
                &format!("call-{index}"),
                &"b".repeat(bytes_per_turn),
            );
        }
        session
    }

    #[test]
    fn cut_lands_on_a_user_turn_boundary() {
        let session = grow_session(6, 2_000);
        let plan = plan_compaction(&session, &default_policy(), 60_000).unwrap();
        // The boundary is immediately before a user message (start of a kept turn).
        let next = session
            .events
            .iter()
            .find(|record| record.sequence == plan.boundary + 1)
            .unwrap();
        assert!(matches!(next.event, SessionEvent::UserMessage { .. }));
        assert!(plan.boundary > 0);
        assert!(plan.boundary < session.events.len() as u64);
        // Exactly keep_recent_turns user turns are kept.
        let kept_turns = session
            .events
            .iter()
            .filter(|record| {
                record.sequence > plan.boundary
                    && matches!(record.event, SessionEvent::UserMessage { .. })
            })
            .count();
        assert_eq!(kept_turns, 2);
        assert!(!plan.to_summarize.is_empty());
    }

    #[test]
    fn zero_recent_turns_never_cuts_between_a_call_and_its_result() {
        // `keep_recent_turns = 0` is a documented valid setting. The newest
        // event is a tool result, so a cut directly before it would split
        // the call from its result and the summary append would be rejected.
        let session = grow_session(6, 2_000);
        let policy = CompactionPolicy {
            keep_recent_turns: 0,
            keep_recent_tokens: 1_000,
            ..CompactionPolicy::default()
        };
        let plan = plan_compaction(&session, &policy, 60_000).unwrap();
        let live = session.events.iter().collect::<Vec<_>>();
        let cut_points = valid_cut_points(&live);
        let first_kept = live
            .iter()
            .position(|record| record.sequence == plan.boundary + 1)
            .unwrap();
        assert!(
            cut_points.contains(&first_kept),
            "boundary {} is not a valid cut point",
            plan.boundary
        );
    }

    #[test]
    fn overflow_plan_summarizes_an_oversized_newest_unit() {
        // The newest call/result pair alone exceeds the keep budget, so any
        // normal cut keeps it and the retried request overflows again.
        let mut session = new_session();
        push_user(&mut session, "older");
        push_assistant(&mut session, "old answer");
        push_user(&mut session, "read the log");
        push_tool_call(&mut session, "big-call", "read");
        push_tool_result(&mut session, "big-call", &"y".repeat(400_000));
        let policy = CompactionPolicy {
            keep_recent_turns: 1,
            keep_recent_tokens: 20_000,
            ..CompactionPolicy::default()
        };
        let plan = plan_overflow_compaction(&session, &policy, 500_000).unwrap();
        assert_eq!(plan.boundary, session.events.last().unwrap().sequence);
        // An unresolved newest call cannot be summarized away.
        push_tool_call(&mut session, "open-call", "read");
        assert!(plan_overflow_compaction(&session, &policy, 500_000).is_none());
    }

    #[test]
    fn split_turn_when_one_turn_exceeds_the_keep_budget() {
        // One enormous turn that alone exceeds keep_recent_tokens, preceded by
        // some older material. The cut must split the turn: keep its tail,
        // summarize its head + older turns.
        let mut session = new_session();
        push_user(&mut session, "older");
        push_assistant(&mut session, "old answer");
        push_user(&mut session, "big turn");
        push_assistant(&mut session, &"x".repeat(100_000)); // huge assistant text
        push_tool_call(&mut session, "big-call", "bash");
        push_tool_result(&mut session, "big-call", &"y".repeat(100_000)); // huge result

        let policy = CompactionPolicy {
            keep_recent_turns: 1,
            keep_recent_tokens: 20_000,
            ..CompactionPolicy::default()
        };
        let plan = plan_compaction(&session, &policy, 500_000).unwrap();
        let first_kept = session
            .events
            .iter()
            .find(|record| record.sequence == plan.boundary + 1)
            .unwrap();
        // The kept tail must not start with a ToolResult, and must contain the
        // huge tool result (the current turn's tail) while the older "big turn"
        // user message is summarized (sequence <= boundary).
        assert!(matches!(
            first_kept.event,
            SessionEvent::AssistantMessage { .. }
        ));
        let big_user = session
            .events
            .iter()
            .find(|record| {
                matches!(&record.event, SessionEvent::UserMessage { message }
                    if message_text_contains(message, "big turn"))
            })
            .unwrap();
        assert!(
            big_user.sequence <= plan.boundary,
            "the split turn's head is summarized"
        );
    }

    fn message_text_contains(message: &StoredMessage, needle: &str) -> bool {
        message.content.iter().any(|content| match content {
            session::model::StoredContent::Text { text } => text.contains(needle),
            _ => false,
        })
    }

    #[test]
    fn no_op_when_small_session_fits_the_keep_budget() {
        let mut session = new_session();
        push_user(&mut session, "hello");
        push_assistant(&mut session, "hi");
        assert_eq!(
            plan_compaction(&session, &default_policy(), 1_000),
            None,
            "a tiny session has nothing to compact"
        );
    }

    #[test]
    fn no_op_when_estimated_context_already_within_keep_budget() {
        let session = grow_session(3, 1_000);
        // Even though live tokens may exceed the budget, the caller saying the
        // context is small short-circuits the planner.
        assert_eq!(plan_compaction(&session, &default_policy(), 5_000), None);
    }

    #[test]
    fn iterative_compaction_folds_previous_messages_into_next_summary() {
        let mut session = grow_session(4, 2_000);
        let policy = default_policy();
        // First compaction.
        let first = plan_compaction(&session, &policy, 40_000).unwrap();
        session.append(SessionEvent::CompactionSummary {
            summary: "first summary".into(),
            compacted_through: first.boundary,
        });
        // Grow more after the first compaction.
        for index in 4..8 {
            push_user(&mut session, &format!("question {index}"));
            push_assistant(&mut session, &"a".repeat(2_000));
            push_tool_call(&mut session, &format!("call-{index}"), "read");
            push_tool_result(&mut session, &format!("call-{index}"), &"b".repeat(2_000));
        }
        let second = plan_compaction(&session, &policy, 60_000).unwrap();
        assert!(second.boundary > first.boundary);
        assert_eq!(
            second.previous_summary.as_deref(),
            Some("first summary"),
            "iterative compaction threads the previous summary through"
        );
        // Events between the first boundary and the second boundary are folded
        // into the next summary.
        assert!(second.to_summarize.iter().any(|record| {
            record.sequence > first.boundary && record.sequence <= second.boundary
        }));
    }

    #[test]
    fn boundary_advances_strictly_past_previous_boundary() {
        let mut session = grow_session(4, 2_000);
        let policy = default_policy();
        let first = plan_compaction(&session, &policy, 40_000).unwrap();
        session.append(SessionEvent::CompactionSummary {
            summary: "first".into(),
            compacted_through: first.boundary,
        });
        // No new events: a repeated plan must be a no-op.
        assert!(plan_compaction(&session, &policy, 40_000).is_none());
    }
}
