use crate::as_u64;
use crate::dialects::openai_reasoning_effort;
use crate::http::HttpClient;
use crate::sse::{SseEvent, stream_response};
use crate::{
    CompletionRequest, Content, EventStream, LlmError, Message, ReasoningPolicy, Role, StreamEvent,
    ToolCall, ToolDefinition, Usage,
};
use reqwest::header::HeaderMap;
use serde_json::{Map, Value, json};

#[derive(Clone)]
pub struct OpenAiResponsesClient {
    http: HttpClient,
}

impl OpenAiResponsesClient {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            http: HttpClient::new(base_url, api_key),
        }
    }

    pub fn with_headers(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        extra_headers: HeaderMap,
    ) -> Self {
        Self {
            http: HttpClient::with_headers(base_url, api_key, extra_headers),
        }
    }

    pub async fn stream(&self, req: &CompletionRequest) -> Result<EventStream, LlmError> {
        tracing::debug!(provider = "openai-responses", model = %req.model, "starting stream request");
        // Some zen-compatible proxies reject the Responses reasoning field even
        // for models that otherwise speak Responses.  This narrow fallback is
        // intentionally separate from transient retry handling.
        let response = match self
            .http
            .post_json("/responses", &build_request_body(req, req.reasoning))
            .await
        {
            Ok(response) => response,
            // `Auto` is deliberately best-effort so compatible proxies retain
            // the old fallback. Explicit user choices are never silently
            // discarded.
            Err(error)
                if req.reasoning == ReasoningPolicy::Auto
                    && matches!(&error, LlmError::Http {
                        status: 400,
                        body,
                        ..
                    } if body.to_ascii_lowercase().contains("reasoning")) =>
            {
                tracing::debug!("Responses endpoint rejected reasoning; retrying without it");
                self.http
                    .post_json("/responses", &build_request_body(req, ReasoningPolicy::Off))
                    .await?
            }
            Err(error) => return Err(error),
        };
        Ok(event_stream(stream_response(response), &self.http.api_key))
    }
}

/// Request instructions: the system prompt plus any message-level system
/// text. Responses has no system role in `input` (`convert_input` skips
/// those messages), so their text would otherwise be dropped.
pub(crate) fn request_instructions(req: &CompletionRequest) -> Option<String> {
    let instructions = req
        .system
        .iter()
        .cloned()
        .chain(
            req.messages
                .iter()
                .filter(|message| message.role == Role::System)
                .flat_map(|message| text_parts(&message.content).map(str::to_owned)),
        )
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>();
    (!instructions.is_empty()).then(|| instructions.join("\n\n"))
}

pub fn build_request_body(req: &CompletionRequest, reasoning: ReasoningPolicy) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), Value::String(req.model.clone()));
    if let Some(instructions) = request_instructions(req) {
        body.insert("instructions".into(), Value::String(instructions));
    }
    body.insert("input".into(), Value::Array(convert_input(&req.messages)));
    if !req.tools.is_empty() {
        body.insert("tools".into(), Value::Array(convert_tools(&req.tools)));
        body.insert("tool_choice".into(), Value::String("auto".into()));
    }
    match reasoning {
        ReasoningPolicy::Off => {}
        ReasoningPolicy::Auto => {
            let mut object = Map::new();
            if let Some(summary) = req.reasoning_summary.wire_value() {
                object.insert("summary".into(), json!(summary));
            }
            if !object.is_empty() {
                body.insert("reasoning".into(), Value::Object(object));
            }
        }
        ReasoningPolicy::Effort(_) => {
            let mut object = Map::new();
            object.insert("effort".into(), json!(openai_reasoning_effort(reasoning)));
            if let Some(summary) = req.reasoning_summary.wire_value() {
                object.insert("summary".into(), json!(summary));
            }
            body.insert("reasoning".into(), Value::Object(object));
        }
    }
    if let Some(max_tokens) = req.max_tokens {
        body.insert("max_output_tokens".into(), json!(max_tokens));
    }
    if let Some(temperature) = req.temperature {
        body.insert("temperature".into(), json!(temperature));
    }
    body.insert("store".into(), Value::Bool(false));
    body.insert("stream".into(), Value::Bool(true));
    Value::Object(body)
}

pub fn convert_input(messages: &[Message]) -> Vec<Value> {
    let mut items = Vec::new();
    for message in messages {
        match message.role {
            Role::System => {}
            Role::User
                if message
                    .content
                    .iter()
                    .any(|item| matches!(item, Content::Image(_))) =>
            {
                let parts: Vec<Value> = message
                    .content
                    .iter()
                    .filter_map(|item| match item {
                        Content::Text(text) => Some(json!({ "type": "input_text", "text": text })),
                        Content::Image(image) => Some(json!({
                            "type": "input_image",
                            "image_url": image.data_url(),
                        })),
                        _ => None,
                    })
                    .collect();
                items.push(json!({ "type": "message", "role": "user", "content": parts }));
            }
            Role::User => {
                for text in text_parts(&message.content) {
                    items.push(json!({
                        "type": "message",
                        "role": "user",
                        "content": [{ "type": "input_text", "text": text }]
                    }));
                }
            }
            Role::Assistant => {
                if let Some(text) = assistant_text_item(message) {
                    items.push(text);
                }
                for content in &message.content {
                    if let Content::ToolCall(call) = content {
                        items.push(function_call_item(call));
                    }
                }
            }
            Role::Tool => {
                for content in &message.content {
                    match content {
                        Content::ToolResult {
                            tool_call_id,
                            content,
                            is_error,
                        } => {
                            let output = if *is_error {
                                format!("Error: {content}")
                            } else {
                                content.clone()
                            };
                            items.push(json!({
                                "type": "function_call_output",
                                "call_id": tool_call_id,
                                "output": output,
                            }));
                        }
                        // Images after a result ride in that result's output,
                        // which then becomes an array of input parts.
                        Content::Image(image) => {
                            if let Some(item) = items.last_mut()
                                && item["type"] == "function_call_output"
                            {
                                attach_output_image(item, image);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    items
}

/// Append an `input_image` part to a `function_call_output`, converting its
/// text output to an array of parts first.
fn attach_output_image(item: &mut Value, image: &crate::ImageData) {
    let mut parts = match item["output"].take() {
        Value::String(text) if text.is_empty() => Vec::new(),
        Value::String(text) => vec![json!({ "type": "input_text", "text": text })],
        Value::Array(parts) => parts,
        _ => Vec::new(),
    };
    parts.push(json!({ "type": "input_image", "image_url": image.data_url() }));
    item["output"] = Value::Array(parts);
}

/// Shared ordinary Responses item encoding. Codex uses these two items in
/// its own ordered assistant pass, so opaque reasoning never moves past calls.
pub(super) fn assistant_text_item(message: &Message) -> Option<Value> {
    let text: String = message
        .content
        .iter()
        .filter_map(|content| match content {
            Content::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    (!text.is_empty()).then(|| {
        json!({
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": text }]
        })
    })
}

pub(super) fn function_call_item(call: &ToolCall) -> Value {
    json!({
        "type": "function_call",
        "call_id": call.id,
        "name": call.name,
        "arguments": super::stringify_arguments(&call.arguments),
    })
}

fn text_parts(content: &[Content]) -> impl Iterator<Item = &str> {
    content.iter().filter_map(|content| match content {
        Content::Text(text) => Some(text.as_str()),
        _ => None,
    })
}

pub fn convert_tools(tools: &[ToolDefinition]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            })
        })
        .collect()
}

#[derive(Debug, Default)]
pub struct ResponsesParser {
    phase: Phase,
    /// Call IDs already observed in this response. IDs are unique per
    /// assistant response; malformed calls are held until the terminal event
    /// so an earlier valid call cannot escape before a later invalid one is
    /// detected.
    seen_ids: std::collections::HashSet<String>,
    pending_calls: Vec<ToolCall>,
}

/// Lifecycle of one Responses stream. `Done` and `Failed` are distinct so a
/// stream that errored (e.g. unparsable terminal usage) never looks completed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum Phase {
    #[default]
    Streaming,
    Done,
    Failed,
}

impl ResponsesParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn parse_event(&mut self, event: &SseEvent) -> Result<Vec<StreamEvent>, LlmError> {
        self.parse_payload(&event.data)
    }

    pub fn parse_payload(&mut self, payload: &str) -> Result<Vec<StreamEvent>, LlmError> {
        if self.phase != Phase::Streaming {
            // Anything after a terminal event or failure is ignored, so a
            // duplicate terminal cannot yield a second `Done`.
            return Ok(Vec::new());
        }
        let result = self.parse_inner(payload);
        match &result {
            Err(_) => {
                self.phase = Phase::Failed;
                self.pending_calls.clear();
            }
            Ok(events) if events.iter().any(|e| matches!(e, StreamEvent::Done { .. })) => {
                self.phase = Phase::Done;
            }
            Ok(_) => {}
        }
        result
    }

    fn parse_inner(&mut self, payload: &str) -> Result<Vec<StreamEvent>, LlmError> {
        let value: Value = serde_json::from_str(payload)
            .map_err(|error| LlmError::Parse(format!("Responses SSE payload: {error}")))?;
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match kind {
            "response.output_text.delta" => Ok(value
                .get("delta")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(|value| vec![StreamEvent::TextDelta(value.to_owned())])
                .unwrap_or_default()),
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => Ok(value
                .get("delta")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(|value| vec![StreamEvent::ReasoningDelta(value.to_owned())])
                .unwrap_or_default()),
            "response.output_item.done" => {
                let item = value.get("item").unwrap_or(&Value::Null);
                if item.get("type").and_then(Value::as_str) != Some("function_call") {
                    return Ok(Vec::new());
                }
                let arguments = item.get("arguments").and_then(Value::as_str).unwrap_or("");
                let arguments = if arguments.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(arguments).map_err(|error| {
                        LlmError::Parse(format!("invalid Responses tool arguments: {error}"))
                    })?
                };
                // Missing or blank IDs/names cannot be replayed to the
                // provider, so they fail with `LlmError::Parse` (handled by
                // the agent's malformed-tool recovery) instead of becoming
                // synthetic IDs.  No `ToolCallComplete` is emitted.
                let id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| {
                        LlmError::Parse("Responses tool call is missing a call ID".into())
                    })?
                    .to_owned();
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| {
                        LlmError::Parse(format!("Responses tool call {id} is missing a name"))
                    })?
                    .to_owned();
                if self.seen_ids.contains(&id) {
                    return Err(LlmError::Parse(format!(
                        "duplicate Responses tool call ID {id}"
                    )));
                }
                self.seen_ids.insert(id.clone());
                self.pending_calls.push(ToolCall {
                    id,
                    name,
                    arguments,
                });
                Ok(Vec::new())
            }
            "response.completed" | "response.incomplete" => {
                let response = value.get("response").unwrap_or(&Value::Null);
                let usage = response.get("usage").map(parse_usage).transpose()?;
                // Preserve the terminal status verbatim: `completed` and
                // each `incomplete` reason (e.g. `max_output_tokens`) are
                // normal stop reasons the agent records, not errors (see
                // the all-normal rationale below).  The
                // `incomplete_details.reason` (when present) is surfaced by
                // mapping it into the stop reason so it survives in
                // `Done` even though no separate event carries it.
                let mut stop_reason = response
                    .get("status")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                // Every `incomplete` reason is a normal stop: the provider
                // delivered a complete terminal event (status + reason +
                // usage), so the turn records it in `Done` rather than
                // retrying. Only transient failures (truncation, overload,
                // server faults, network and 429/5xx HTTP errors) are
                // retryable — see `LlmError::is_retryable`.
                if kind == "response.incomplete" {
                    let detail = response
                        .get("incomplete_details")
                        .and_then(|details| details.get("reason"))
                        .and_then(Value::as_str);
                    stop_reason = Some(match (stop_reason, detail) {
                        (Some(status), Some(reason)) => format!("{status}: {reason}"),
                        (Some(status), None) => status,
                        (None, Some(reason)) => format!("incomplete: {reason}"),
                        (None, None) => "incomplete".to_owned(),
                    });
                }
                let mut output = self
                    .pending_calls
                    .drain(..)
                    .map(StreamEvent::ToolCallComplete)
                    .collect::<Vec<_>>();
                output.push(StreamEvent::Done { stop_reason, usage });
                Ok(output)
            }
            "response.failed" => Err(super::in_band_error(
                &[value
                    .get("response")
                    .and_then(|response| response.get("error"))],
                error_message(&value, "response failed"),
            )),
            "error" => Err(super::in_band_error(
                &[value.get("error"), Some(&value)],
                error_message(&value, "Responses error"),
            )),
            _ => {
                tracing::trace!(event_type = kind, "ignored Responses SSE event");
                Ok(Vec::new())
            }
        }
    }

    pub fn is_done(&self) -> bool {
        self.phase != Phase::Streaming
    }

    /// Clean transport EOF without `response.completed`/`response.incomplete`
    /// is a truncated stream, not a successful turn: surface it as the
    /// transient `LlmError::StreamInterrupted` so the agent re-streams.
    /// Never manufacture `Done` and never finalize unfinished tool calls here.
    pub fn finish(&mut self) -> Result<Vec<StreamEvent>, LlmError> {
        if self.phase != Phase::Streaming {
            return Ok(Vec::new());
        }
        self.phase = Phase::Failed;
        self.pending_calls.clear();
        Err(super::truncated_stream(
            "Responses stream ended without a terminal event (expected response.completed or response.incomplete)",
        ))
    }
}

/// Responses events put the error at the top level (`error`) or, for
/// `response.failed`, inside the response object; check both in that order.
fn error_message(value: &Value, fallback: &str) -> String {
    super::error_message(
        &[
            value.get("error"),
            value
                .get("response")
                .and_then(|response| response.get("error")),
        ],
        value,
        fallback,
    )
}

fn parse_usage(value: &Value) -> Result<Usage, LlmError> {
    Ok(Usage {
        input_tokens: value.get("input_tokens").and_then(as_u64).unwrap_or(0),
        output_tokens: value.get("output_tokens").and_then(as_u64).unwrap_or(0),
        cached_tokens: value
            .get("input_tokens_details")
            .and_then(|details| details.get("cached_tokens"))
            .and_then(as_u64),
        reasoning_tokens: value
            .get("output_tokens_details")
            .and_then(|details| details.get("reasoning_tokens"))
            .and_then(as_u64),
        cost: value.get("cost").and_then(Value::as_f64),
    })
}

impl super::StreamParser for ResponsesParser {
    fn parse_event(&mut self, event: &SseEvent) -> Result<Vec<StreamEvent>, LlmError> {
        Self::parse_event(self, event)
    }

    fn is_done(&self) -> bool {
        Self::is_done(self)
    }

    fn finish(&mut self) -> Result<Vec<StreamEvent>, LlmError> {
        Self::finish(self)
    }
}

fn event_stream(sse: crate::sse::SseStream, secret: &str) -> EventStream {
    super::drive_parser_stream(sse, ResponsesParser::new(), secret)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failure_is_terminal_and_duplicate_terminal_is_ignored() {
        let ok = r#"{"type":"response.completed","response":{"status":"completed"}}"#;
        let mut parser = ResponsesParser::new();
        parser
            .parse_payload(r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"c","name":"n","arguments":"{}"}}"#)
            .unwrap();
        assert!(parser.parse_payload("not json").is_err());
        assert_eq!(parser.phase, Phase::Failed);
        assert!(parser.pending_calls.is_empty());
        assert!(parser.is_done());
        // A later terminal must not flush the discarded call or yield Done.
        assert!(parser.parse_payload(ok).unwrap().is_empty());

        let mut parser = ResponsesParser::new();
        let ok = r#"{"type":"response.completed","response":{"status":"completed"}}"#;
        assert_eq!(parser.parse_payload(ok).unwrap().len(), 1);
        assert_eq!(parser.phase, Phase::Done);
        assert!(parser.parse_payload(ok).unwrap().is_empty());
    }

    fn request(reasoning: ReasoningPolicy) -> CompletionRequest {
        CompletionRequest {
            model: "demo".into(),
            system: None,
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            reasoning,
            session_id: None,
            reasoning_summary: Default::default(),
        }
    }

    #[test]
    fn message_level_system_text_joins_instructions() {
        let mut req = request(ReasoningPolicy::Off);
        req.system = Some("base".into());
        req.messages.insert(
            0,
            Message {
                role: Role::System,
                content: vec![Content::Text("extra".into())],
            },
        );
        let body = build_request_body(&req, ReasoningPolicy::Off);
        assert_eq!(body["instructions"], "base\n\nextra");
    }

    #[test]
    fn serializes_reasoning_policy() {
        let off = build_request_body(&request(ReasoningPolicy::Off), ReasoningPolicy::Off);
        assert!(off.get("reasoning").is_none());

        let auto = build_request_body(&request(ReasoningPolicy::Auto), ReasoningPolicy::Auto);
        assert_eq!(auto["reasoning"]["summary"], "auto");
        assert!(auto["reasoning"].get("effort").is_none());

        let extra = ReasoningPolicy::Effort(crate::ReasoningEffort::ExtraHigh);
        let explicit = build_request_body(&request(extra), extra);
        assert_eq!(explicit["reasoning"]["effort"], "xhigh");
        let maximum = ReasoningPolicy::Effort(crate::ReasoningEffort::Maximum);
        let explicit = build_request_body(&request(maximum), maximum);
        assert_eq!(explicit["reasoning"]["effort"], "max");
        assert_eq!(explicit["reasoning"]["summary"], "auto");
    }

    #[test]
    fn converts_input_items() {
        let messages = vec![
            Message::user("hello"),
            Message::assistant(vec![
                Content::Text("sure".into()),
                Content::ToolCall(ToolCall {
                    id: "call-1".into(),
                    name: "bash".into(),
                    arguments: json!({"command":"pwd"}),
                }),
            ]),
            Message::tool_result("call-1", "output", false),
        ];
        let input = convert_input(&messages);
        assert_eq!(input[0]["content"][0]["type"], "input_text");
        assert_eq!(input[1]["content"][0]["type"], "output_text");
        assert_eq!(input[2]["type"], "function_call");
        assert_eq!(input[3]["type"], "function_call_output");
    }

    #[test]
    fn finish_without_terminal_event_is_a_stream_error() {
        // Clean EOF with no `response.completed`/`response.incomplete` is
        // a truncated stream, not success: `finish` returns
        // `LlmError::StreamInterrupted` and emits no completed calls.
        let mut parser = ResponsesParser::new();
        assert!(!parser.is_done());
        let error = parser.finish().unwrap_err();
        assert!(
            matches!(error, LlmError::StreamInterrupted(_)),
            "got {error:?}"
        );
        assert!(parser.is_done());
        // A second finish after the error is a no-op.
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn text_then_eof_fails_and_partial_tool_call_emits_nothing() {
        let mut parser = ResponsesParser::new();
        parser
            .parse_payload(r#"{"type":"response.output_text.delta","delta":"hi"}"#)
            .unwrap();
        let error = parser.finish().unwrap_err();
        assert!(
            matches!(error, LlmError::StreamInterrupted(_)),
            "got {error:?}"
        );
    }

    #[test]
    fn held_partial_tool_call_emits_nothing_at_eof() {
        // A completed `function_call` item is held (no `ToolCallComplete`
        // escapes before the terminal event). Clean EOF first must surface
        // `StreamInterrupted` (never `Done`); `finish` never drains held calls.
        let mut parser = ResponsesParser::new();
        let held = parser.parse_payload(r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"held-1","name":"read","arguments":"{\"path\":\"x\"}"}}"#).unwrap();
        assert!(
            !held
                .iter()
                .any(|event| matches!(event, StreamEvent::ToolCallComplete(_))),
            "held call escaped before terminal: {held:?}"
        );
        let error = parser.finish().unwrap_err();
        assert!(
            matches!(error, LlmError::StreamInterrupted(_)),
            "got {error:?}"
        );
        assert!(parser.is_done());
        // A second finish after the error is a no-op, still no `Done`.
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn stream_error_after_partial_output_remains_an_error() {
        // Partial text followed by a provider failure payload stays an
        // error: `response.failed` without a transient code surfaces the
        // permanent `LlmError::Stream` instead of ever reaching `Done`.
        let mut parser = ResponsesParser::new();
        let events = parser
            .parse_payload(r#"{"type":"response.output_text.delta","delta":"hi"}"#)
            .unwrap();
        assert_eq!(events, vec![StreamEvent::TextDelta("hi".into())]);
        let error = parser
            .parse_payload(r#"{"type":"response.failed","response":{"status":"failed","error":{"message":"boom"}}}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Stream(_)), "got {error:?}");
        // Failed is terminal (same as ChatStreamParser): no more events.
        assert!(parser.is_done());
        assert_eq!(parser.phase, Phase::Failed);
    }

    #[test]
    fn incomplete_terminal_event_succeeds_with_reason_and_usage() {
        // All `incomplete` reasons are normal stops: the provider sent a
        // complete terminal event, so the turn records `Done` (with reason
        // and usage) instead of retrying. Only transport/HTTP/auth
        // failures are retryable.
        let mut parser = ResponsesParser::new();
        let done = parser.parse_payload(r#"{"type":"response.incomplete","response":{"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":10,"output_tokens":20}}}"#).unwrap();
        assert!(matches!(
            &done[0],
            StreamEvent::Done {
                stop_reason: Some(reason),
                usage: Some(Usage { input_tokens: 10, output_tokens: 20, .. }),
            } if reason.contains("max_output_tokens")
        ));
        assert!(parser.is_done());
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn finish_is_noop_after_completed() {
        let mut parser = ResponsesParser::new();
        parser
            .parse_payload(r#"{"type":"response.completed","response":{"status":"completed"}}"#)
            .unwrap();
        assert!(parser.is_done());
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn terminal_event_split_across_transport_chunks_succeeds() {
        // The `response.completed` terminal split mid-object across two
        // `push_bytes` calls still terminates: the decoder buffers the
        // partial line and only `process_line`s on `\n`, so dialect
        // parsing sees the reassembled payload.
        use crate::sse::SseParser;
        let mut sse = SseParser::new();
        // Split *between* SSE lines (after the `data:` line's `\n`): the
        // first chunk holds a complete data line, the second the blank
        // dispatch line. Byte-halving one `push_bytes` call would split
        // inside the JSON string instead (an interior `\n` is a line
        // separator, and half a `\n\n` terminator dispatches nothing).
        let first = r#"{"type":"response.completed","response":{"status":"completed"}}"#;
        let payload = format!("data: {first}\n");
        assert!(sse.push_bytes(payload.as_bytes()).unwrap().is_empty());
        let events = sse.push_bytes(b"\n").unwrap();
        assert_eq!(events.len(), 1, "reassembled terminal: {events:?}");
        let mut parser = ResponsesParser::new();
        let done = parser.parse_event(&events[0]).unwrap();
        assert!(matches!(&done[0], StreamEvent::Done { .. }), "got {done:?}");
        assert!(parser.is_done());
    }
    #[test]
    fn parses_response_events() {
        let mut parser = ResponsesParser::new();
        assert_eq!(
            parser
                .parse_payload(r#"{"type":"response.output_text.delta","delta":"hi"}"#)
                .unwrap(),
            vec![StreamEvent::TextDelta("hi".into())]
        );
        assert_eq!(
            parser
                .parse_payload(
                    r#"{"type":"response.reasoning_summary_text.delta","delta":"think"}"#
                )
                .unwrap(),
            vec![StreamEvent::ReasoningDelta("think".into())]
        );
        let calls = parser.parse_payload(r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"c","name":"read","arguments":"{\"path\":\"x\"}"}}"#).unwrap();
        assert!(calls.is_empty(), "calls are held until the terminal event");
        let done = parser.parse_payload(r#"{"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":3,"output_tokens":4,"output_tokens_details":{"reasoning_tokens":1}}}}"#).unwrap();
        assert!(matches!(&done[0], StreamEvent::ToolCallComplete(call) if call.name == "read"));
        assert!(matches!(
            &done[1],
            StreamEvent::Done {
                usage: Some(Usage {
                    input_tokens: 3,
                    reasoning_tokens: Some(1),
                    ..
                }),
                ..
            }
        ));
    }

    #[test]
    fn rejects_missing_id() {
        let mut parser = ResponsesParser::new();
        let error = parser
            .parse_payload(r#"{"type":"response.output_item.done","item":{"type":"function_call","name":"read","arguments":"{}"}}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Parse(_)), "got {error:?}");
    }

    #[test]
    fn rejects_blank_id_and_missing_name() {
        let mut parser = ResponsesParser::new();
        let error = parser
            .parse_payload(r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"  ","name":"read","arguments":"{}"}}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Parse(_)), "got {error:?}");
        let mut parser = ResponsesParser::new();
        let error = parser
            .parse_payload(r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"c1","arguments":"{}"}}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Parse(_)), "got {error:?}");
    }

    #[test]
    fn rejects_duplicate_ids_in_parallel_calls() {
        let mut parser = ResponsesParser::new();
        parser
            .parse_payload(r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"dup","name":"read","arguments":"{}"}}"#)
            .unwrap();
        let error = parser
            .parse_payload(r#"{"type":"response.output_item.done","item":{"type":"function_call","call_id":"dup","name":"bash","arguments":"{}"}}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Parse(_)), "got {error:?}");
    }
}
