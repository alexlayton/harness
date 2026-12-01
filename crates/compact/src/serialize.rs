//! Event → text serialization for the summarizer.
//!
//! Moved from `session::compaction::summarize_events` and hardened: tool
//! results are truncated per-item, the whole transcript is capped from the
//! oldest side (the tail is most relevant), and the output is explicitly
//! marked as a serialized transcript so the summarizer does not try to
//! "reply" to it.

use serde_json::Value;
use session::model::{SessionEvent, SessionEventRecord, StoredContent, StoredMessage};
use std::collections::BTreeSet;

/// One serialized transcript plus whether any material was dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SerializedTranscript {
    pub text: String,
    pub truncated: bool,
}

/// Marker appended by the summarizer when older transcript material was
/// omitted. Serialization reserves space for this marker so the configured
/// transcript byte budget remains a hard limit.
pub const OMISSION_MARKER: &str = "[... older transcript material omitted ...]";

/// Serialize `events` into a flat transcript for the summarizer.
///
/// Events are emitted oldest → newest. The newest material is always kept:
/// when the accumulated bytes exceed `max_input_bytes`, the *oldest* lines are
/// dropped. Tool results are each truncated to `max_tool_result_chars`.
pub fn serialize_events(
    events: &[SessionEventRecord],
    max_input_bytes: usize,
    max_tool_result_chars: usize,
) -> SerializedTranscript {
    // Walk newest → oldest, keeping lines until the budget is exhausted. The
    // budget includes the newline separators in the final joined string. If
    // the newest line alone is too large, retain its newest prefix at a UTF-8
    // boundary rather than allowing one event to defeat the cap.
    let mut kept = Vec::<String>::new();
    let mut bytes = 0usize;
    let mut truncated = false;
    for record in events.iter().rev() {
        let line = serialize_record(&record.event, max_tool_result_chars);
        if line.is_empty() {
            continue;
        }
        let separator = usize::from(!kept.is_empty());
        let available = max_input_bytes.saturating_sub(bytes.saturating_add(separator));
        if line.len() > available {
            truncated = true;
            if kept.is_empty() && available > 0 {
                kept.push(truncate_bytes(&line, available).to_owned());
            }
            break;
        }
        bytes = bytes.saturating_add(separator).saturating_add(line.len());
        kept.push(line);
    }
    kept.reverse();
    if truncated {
        // `summarize` adds a newline before the marker. Reserve both pieces
        // now instead of allowing the marker to exceed max_input_bytes later.
        // Make room by dropping the *oldest* kept lines: cutting the joined
        // text from its end removed the newest material.
        let marker_reserve = if max_input_bytes > OMISSION_MARKER.len() {
            OMISSION_MARKER.len() + 1
        } else {
            0
        };
        let transcript_budget = max_input_bytes.saturating_sub(marker_reserve);
        let mut joined = bytes;
        let mut first = 0;
        while joined > transcript_budget && first + 1 < kept.len() {
            joined -= kept[first].len() + 1;
            first += 1;
        }
        kept.drain(..first);
        let text = kept.join("\n");
        // A single remaining line keeps its beginning (the event header).
        let text = truncate_bytes(&text, transcript_budget).to_owned();
        return SerializedTranscript { text, truncated };
    }
    SerializedTranscript {
        text: kept.join("\n"),
        truncated,
    }
}

/// Return the longest UTF-8 prefix that fits within `max_bytes`.
pub(crate) fn truncate_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// Serialize one event to its transcript line (empty for events that do not
/// contribute to the summarizer's view, e.g. usage accounting).  `pub(crate)`
/// so the planner can reuse it for per-event token estimation over the live
/// region.
pub(crate) fn serialize_record(event: &SessionEvent, max_tool_result_chars: usize) -> String {
    match event {
        SessionEvent::UserMessage { message } => message_joined_text(message)
            .map(|text| format!("[User]: {text}"))
            .unwrap_or_default(),
        SessionEvent::AssistantMessage { message } => {
            serialize_assistant_message(message, max_tool_result_chars)
        }
        SessionEvent::Reasoning { text } => {
            if text.trim().is_empty() {
                String::new()
            } else {
                format!("[Assistant reasoning]: {text}")
            }
        }
        SessionEvent::ToolCall { call } => format!(
            "[Assistant tool calls]: {}",
            format_tool_call(&call.name, &call.arguments)
        ),
        SessionEvent::ToolResult {
            tool_call_id,
            content,
            is_error,
            ..
        } => {
            if content.trim().is_empty() {
                return String::new();
            }
            let status = if *is_error { "error" } else { "ok" };
            let body = truncate_for_summary(content, max_tool_result_chars);
            format!("[Tool result {status}]: ({tool_call_id}) {body}")
        }
        SessionEvent::ToolImages {
            tool_call_id,
            images,
        } => images
            .iter()
            .map(|image| {
                format!(
                    "[Tool result image]: ({tool_call_id}) {}",
                    image_marker(&image.media_type, image.description.as_deref())
                )
            })
            .collect::<Vec<_>>()
            .join("\n"),
        SessionEvent::CompactionSummary { summary, .. } => {
            if summary.trim().is_empty() {
                String::new()
            } else {
                format!("[Earlier generated summary]: {summary}")
            }
        }
        SessionEvent::ModelChange { provider, model } => {
            format!("[Model changed]: {provider} · {model}")
        }
        SessionEvent::TurnCancelled { reason } => format!("[Turn cancelled]: {reason}"),
        SessionEvent::Error { message } => format!("[Error]: {message}"),
        // These never enter provider context, so they do not matter to the
        // summarizer either.
        SessionEvent::Usage { .. }
        | SessionEvent::MetadataChange { .. }
        | SessionEvent::Unknown { .. } => String::new(),
    }
}

fn serialize_assistant_message(message: &StoredMessage, max_tool_result_chars: usize) -> String {
    let mut sections = Vec::<String>::new();
    let mut reasoning = Vec::<String>::new();
    let mut text = Vec::<String>::new();
    let mut calls = Vec::<String>::new();
    for content in &message.content {
        match content {
            StoredContent::Text { text: value } => text.push(value.clone()),
            StoredContent::Reasoning { text: value } => reasoning.push(value.clone()),
            // Opaque continuation state is intentionally excluded from summary prose.
            StoredContent::Opaque { .. } | StoredContent::Image { .. } => {}
            StoredContent::ToolCall {
                name, arguments, ..
            } => {
                calls.push(format_tool_call(name, arguments));
            }
            StoredContent::ToolResult {
                tool_call_id,
                content,
                is_error,
                ..
            } => {
                sections.push(serialize_embedded_tool_result(
                    tool_call_id,
                    content,
                    *is_error,
                    max_tool_result_chars,
                ));
            }
        }
    }
    if !reasoning.is_empty() {
        sections.push(format!("[Assistant reasoning]: {}", reasoning.join("\n")));
    }
    if !text.is_empty() {
        sections.push(format!("[Assistant]: {}", text.join("\n")));
    }
    if !calls.is_empty() {
        sections.push(format!("[Assistant tool calls]: {}", calls.join("; ")));
    }
    sections
        .iter()
        .filter(|section| !section.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join("\n")
}

fn serialize_embedded_tool_result(
    tool_call_id: &str,
    content: &str,
    is_error: bool,
    max_tool_result_chars: usize,
) -> String {
    if content.trim().is_empty() {
        return String::new();
    }
    let status = if is_error { "error" } else { "ok" };
    let body = truncate_for_summary(content, max_tool_result_chars);
    format!("[Tool result {status}]: ({tool_call_id}) {body}")
}

/// Text stand-in for an image in a summarizer transcript.
pub(crate) fn image_marker(media_type: &str, description: Option<&str>) -> String {
    match description {
        Some(text) => format!(
            "[image attached ({media_type}): {}]",
            truncate_for_summary(text, 1_000)
        ),
        None => format!("[image attached ({media_type})]"),
    }
}

fn message_joined_text(message: &StoredMessage) -> Option<String> {
    let text = message
        .content
        .iter()
        .filter_map(|content| match content {
            StoredContent::Text { text } => Some(text.clone()),
            // The summarizer cannot see pixels, so say an image existed (and
            // what a vision model made of it) instead of dropping it silently.
            StoredContent::Image {
                media_type,
                description,
                ..
            } => Some(image_marker(media_type, description.as_deref())),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ");
    (!text.trim().is_empty()).then_some(text)
}

/// Render a tool call as `read(path="foo.txt")` for the transcript.
/// Tool-call arguments in a summarizer transcript are capped like tool
/// results: a large `write` or `edit` payload is the file body, not context.
const MAX_TOOL_ARGUMENT_CHARS: usize = 2_000;

pub fn format_tool_call(name: &str, arguments: &Value) -> String {
    let rendered = match arguments {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            keys.iter()
                .map(|key| format!("{key}={}", json_arg(&map[*key])))
                .collect::<Vec<_>>()
                .join(", ")
        }
        other => other.to_string(),
    };
    format!(
        "{name}({})",
        truncate_for_summary(&rendered, MAX_TOOL_ARGUMENT_CHARS)
    )
}

/// A JSON value rendered compactly (strings stay quoted).
fn json_arg(value: &Value) -> String {
    match value {
        Value::String(text) => format!("\"{text}\""),
        other => other.to_string(),
    }
}

/// Truncate a tool result to `max_chars` characters, keeping the beginning
/// and appending a marker with the dropped count.
pub fn truncate_for_summary(text: &str, max_chars: usize) -> String {
    let chars = text.chars().count();
    if chars <= max_chars {
        return text.to_owned();
    }
    let kept: String = text.chars().take(max_chars).collect();
    let dropped = chars - max_chars;
    format!("{kept}\n\n[... {dropped} more characters truncated]")
}

/// File-touching operations extracted from tool calls for the summary's
/// structured file lists. Follows the "names + paths only" rule.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FileOperations {
    /// Paths read but not modified.
    pub read: Vec<String>,
    /// Paths written or edited.
    pub modified: Vec<String>,
}

/// Collect file-touching tool calls (`read` / `write` / `edit`, plus any
/// tool call carrying a `path` argument) from a span of events.
pub fn extract_file_operations(events: &[SessionEventRecord]) -> FileOperations {
    let mut read = BTreeSet::new();
    let mut modified = BTreeSet::new();
    for record in events {
        match &record.event {
            SessionEvent::AssistantMessage { message } => {
                for content in &message.content {
                    if let StoredContent::ToolCall {
                        name, arguments, ..
                    } = content
                    {
                        record_tool_path(name, arguments, &mut read, &mut modified);
                    }
                }
            }
            SessionEvent::ToolCall { call } => {
                record_tool_path(&call.name, &call.arguments, &mut read, &mut modified);
            }
            _ => {}
        }
    }
    FileOperations {
        read: read
            .into_iter()
            .filter(|path| !modified.contains(path))
            .collect(),
        modified: modified.into_iter().collect(),
    }
}

fn record_tool_path(
    name: &str,
    arguments: &Value,
    read: &mut BTreeSet<String>,
    modified: &mut BTreeSet<String>,
) {
    let Some(path) = arguments.get("path").and_then(Value::as_str) else {
        return;
    };
    if path.trim().is_empty() {
        return;
    }
    match name {
        "write" | "edit" => {
            modified.insert(path.to_owned());
        }
        "read" => {
            read.insert(path.to_owned());
        }
        _ => {
            // Any other tool with a path argument is treated as a read.
            read.insert(path.to_owned());
        }
    }
}

/// Render the file lists as trailing summary sections, if any.
pub fn format_file_operations(operations: &FileOperations) -> String {
    let mut sections = Vec::<String>::new();
    if !operations.read.is_empty() {
        sections.push(format!(
            "<files-read>\n{}\n</files-read>",
            operations.read.join("\n")
        ));
    }
    if !operations.modified.is_empty() {
        sections.push(format!(
            "<files-modified>\n{}\n</files-modified>",
            operations.modified.join("\n")
        ));
    }
    if sections.is_empty() {
        return String::new();
    }
    format!("\n\n{}", sections.join("\n\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm::Message;
    use serde_json::json;
    use session::model::{Session, SessionMetadata, StoredMessage, StoredToolCall};

    fn user(session: &mut Session, text: &str) -> u64 {
        let record = session.append(SessionEvent::UserMessage {
            message: StoredMessage::from_llm(&Message::user(text)),
        });
        record.sequence
    }

    fn assistant(session: &mut Session, text: &str) -> u64 {
        let record = session.append(SessionEvent::AssistantMessage {
            message: StoredMessage::from_llm(&Message::assistant(vec![llm::Content::Text(
                text.into(),
            )])),
        });
        record.sequence
    }

    fn tool_result(session: &mut Session, content: &str, is_error: bool) -> u64 {
        let record = session.append(SessionEvent::ToolResult {
            tool_call_id: "call-1".into(),
            content: content.into(),
            is_error,
            tool_name: Some("read".into()),
        });
        record.sequence
    }

    #[test]
    fn serializes_mixed_history_with_markers() {
        let mut session = Session::new(SessionMetadata::new("/tmp", None, None));
        user(&mut session, "hello");
        assistant(&mut session, "working…");
        tool_result(&mut session, "file contents", false);

        let transcript = serialize_events(&session.events, 96 * 1024, 2_000);
        assert!(transcript.text.contains("[User]: hello"));
        assert!(transcript.text.contains("[Assistant]: working…"));
        assert!(
            transcript
                .text
                .contains("[Tool result ok]: (call-1) file contents")
        );
        assert!(!transcript.truncated);
    }

    #[test]
    fn tool_results_are_truncated_per_item() {
        let mut session = Session::new(SessionMetadata::new("/tmp", None, None));
        user(&mut session, "hi");
        tool_result(&mut session, &"x".repeat(5_000), false);
        let transcript = serialize_events(&session.events, 96 * 1024, 100);
        assert!(
            transcript
                .text
                .contains("[... 4900 more characters truncated]")
        );
    }

    #[test]
    fn marker_reserve_drops_oldest_lines_not_the_newest() {
        let mut session = Session::new(SessionMetadata::new("/tmp", None, None));
        for index in 0..20 {
            user(
                &mut session,
                &format!("message number {index} with some padding"),
            );
        }
        let transcript = serialize_events(&session.events, 200, 2_000);
        assert!(transcript.truncated);
        assert!(transcript.text.len() + OMISSION_MARKER.len() < 200);
        assert!(
            transcript
                .text
                .ends_with("message number 19 with some padding"),
            "{}",
            transcript.text
        );
    }

    #[test]
    fn oldest_material_is_dropped_first_when_over_budget() {
        let mut session = Session::new(SessionMetadata::new("/tmp", None, None));
        user(&mut session, "oldest message that is fairly long");
        assistant(&mut session, "old answer");
        user(&mut session, "newest message");
        assistant(&mut session, "new answer");

        let transcript = serialize_events(&session.events, 40, 2_000);
        assert!(
            transcript.text.contains("new"),
            "the newest tail must survive the cap"
        );
        assert!(
            !transcript.text.contains("oldest"),
            "oldest material must be dropped first"
        );
        assert!(transcript.truncated);
    }

    #[test]
    fn transcript_budget_includes_separators_and_oversized_newest_lines() {
        let mut session = Session::new(SessionMetadata::new("/tmp", None, None));
        user(&mut session, &"é".repeat(200));
        assistant(&mut session, "newest");

        for budget in 0..=128 {
            let transcript = serialize_events(&session.events, budget, 2_000);
            assert!(
                transcript.text.len() <= budget,
                "budget {budget} exceeded by {} bytes",
                transcript.text.len()
            );
            assert!(std::str::from_utf8(transcript.text.as_bytes()).is_ok());
            if transcript.truncated && budget > OMISSION_MARKER.len() {
                assert!(
                    transcript.text.len() + 1 + OMISSION_MARKER.len() <= budget,
                    "omission marker exceeded budget {budget}"
                );
            }
        }
    }

    #[test]
    fn zero_transcript_budget_keeps_no_event_bytes() {
        let mut session = Session::new(SessionMetadata::new("/tmp", None, None));
        user(&mut session, "message");
        let transcript = serialize_events(&session.events, 0, 2_000);
        assert!(transcript.text.is_empty());
        assert!(transcript.truncated);
    }

    #[test]
    fn embedded_tool_result_is_truncated_once_with_its_id() {
        let content = "y".repeat(5_000);
        let rendered = serialize_embedded_tool_result("call-9", &content, false, 100);
        assert_eq!(
            rendered,
            format!(
                "[Tool result ok]: (call-9) {}",
                truncate_for_summary(&content, 100)
            ),
            "body truncated once and rendered with its id"
        );

        let error = serialize_embedded_tool_result("call-9", &"boom".repeat(5_000), true, 2);
        assert!(error.starts_with("[Tool result error]:"), "{error}");
    }

    #[test]
    fn embedded_tool_result_in_assistant_message_keeps_id_and_truncates() {
        let message =
            StoredMessage::from_llm(&Message::assistant(vec![llm::Content::ToolResult {
                tool_call_id: "call-7".into(),
                content: "z".repeat(8_000),
                is_error: false,
            }]));
        let rendered = serialize_record(&SessionEvent::AssistantMessage { message }, 50);
        assert!(rendered.contains("(call-7)"), "{rendered}");
        assert!(
            rendered.contains("[... 7950 more characters truncated]"),
            "{rendered}"
        );
    }

    #[test]
    fn format_tool_call_renders_arguments_compactly() {
        assert_eq!(
            format_tool_call("read", &json!({ "path": "foo.txt", "offset": 5 })),
            "read(offset=5, path=\"foo.txt\")"
        );
    }

    #[test]
    fn file_operations_are_extracted_from_tool_calls() {
        let mut session = Session::new(SessionMetadata::new("/tmp", None, None));
        user(&mut session, "read and write");
        session.append(SessionEvent::ToolCall {
            call: StoredToolCall {
                id: "1".into(),
                name: "read".into(),
                arguments: json!({ "path": "a.txt" }),
            },
        });
        session.append(SessionEvent::ToolCall {
            call: StoredToolCall {
                id: "2".into(),
                name: "write".into(),
                arguments: json!({ "path": "b.rs" }),
            },
        });
        session.append(SessionEvent::ToolCall {
            call: StoredToolCall {
                id: "3".into(),
                name: "edit".into(),
                arguments: json!({ "path": "a.txt" }),
            },
        });

        let ops = extract_file_operations(&session.events);
        // a.txt was both read and edited → modified only.
        assert_eq!(ops.read, Vec::<String>::new());
        assert_eq!(ops.modified, vec!["a.txt".to_owned(), "b.rs".to_owned()]);
    }

    #[test]
    fn file_operation_lists_format_as_sections() {
        let ops = FileOperations {
            read: vec!["a.txt".into()],
            modified: vec!["b.rs".into()],
        };
        let rendered = format_file_operations(&ops);
        assert!(rendered.contains("<files-read>"));
        assert!(rendered.contains("a.txt"));
        assert!(rendered.contains("<files-modified>"));
        assert!(rendered.contains("b.rs"));

        assert_eq!(
            format_file_operations(&FileOperations::default()),
            String::new()
        );
    }

    #[test]
    fn user_images_leave_a_marker_in_the_transcript() {
        let message = StoredMessage {
            role: session::StoredRole::User,
            content: vec![
                StoredContent::Text {
                    text: "why red?".into(),
                },
                StoredContent::Image {
                    media_type: "image/png".into(),
                    data: "AAAA".into(),
                    description: Some("a red button".into()),
                },
            ],
        };
        let line = serialize_record(&SessionEvent::UserMessage { message }, 100);
        assert_eq!(
            line,
            "[User]: why red? [image attached (image/png): a red button]"
        );
    }

    #[test]
    fn truncate_for_summary_keeps_beginning_and_marks_dropped_count() {
        assert_eq!(truncate_for_summary("abc", 10), "abc");
        let rendered = truncate_for_summary("abcdef", 3);
        assert!(rendered.starts_with("abc"));
        assert!(rendered.contains("3 more characters truncated"));
    }
}
