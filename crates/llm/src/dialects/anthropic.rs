use crate::as_u64;
use crate::sse::{SseEvent, stream_response};
use crate::{
    CompletionRequest, Content, EventStream, LlmError, Message, Role, StreamEvent, ToolCall,
    ToolDefinition, Usage,
};
use reqwest::Client;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

#[derive(Clone)]
pub struct AnthropicMessagesClient {
    http: Client,
    pub base_url: String,
    pub api_key: String,
    extra_headers: HeaderMap,
    /// Copilot's backend expects only `Authorization: Bearer`; when set, the
    /// `x-api-key` header is omitted.  Defaults to the dual-header behaviour
    /// used by the Anthropic API and zen-compatible proxies.
    bearer_only: bool,
    /// Extended thinking to request; `None` keeps the historical behaviour
    /// of never sending the parameter.
    thinking: Option<ThinkingRequest>,
    /// Opaque-state tag for signed thinking replay; see
    /// [`AnthropicMessagesClient::with_signed_replay`].
    replay_tag: Option<&'static str>,
}

/// Extended-thinking parameters for one Messages request. The provider picks
/// the shape from the model's capabilities, so it travels beside the
/// portable `CompletionRequest` rather than inside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ThinkingRequest {
    /// `thinking: {type: "adaptive"}`, plus `output_config.effort` when set.
    Adaptive { effort: Option<&'static str> },
    /// `thinking: {type: "enabled", budget_tokens}`.
    Budget(u32),
}

impl AnthropicMessagesClient {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self::with_headers(base_url, api_key, HeaderMap::new())
    }

    pub fn with_headers(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        extra_headers: HeaderMap,
    ) -> Self {
        Self::internal(base_url, api_key, extra_headers, false)
    }

    /// Construct a client that sends only `Authorization: Bearer <key>` and
    /// omits `x-api-key`.  Required for the GitHub Copilot backend, which
    /// rejects requests carrying both headers.
    pub fn with_bearer_only_headers(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        extra_headers: HeaderMap,
    ) -> Self {
        Self::internal(base_url, api_key, extra_headers, true)
    }

    fn internal(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        extra_headers: HeaderMap,
        bearer_only: bool,
    ) -> Self {
        Self {
            http: crate::http::streaming_client(),
            base_url: base_url.into().trim_end_matches('/').to_owned(),
            api_key: api_key.into(),
            extra_headers,
            bearer_only,
            thinking: None,
            replay_tag: None,
        }
    }

    /// Request extended thinking (or not, with `None`).
    pub fn with_thinking(mut self, thinking: Option<ThinkingRequest>) -> Self {
        self.thinking = thinking;
        self
    }

    /// Keep each response's signed thinking blocks as opaque state tagged
    /// `tag`, and send them back verbatim on later turns. With thinking
    /// enabled the API rejects a tool-use continuation whose assistant turn
    /// lost its signed thinking, so any thinking-enabled caller needs this.
    pub fn with_signed_replay(mut self, tag: &'static str) -> Self {
        self.replay_tag = Some(tag);
        self
    }

    pub async fn stream(&self, req: &CompletionRequest) -> Result<EventStream, LlmError> {
        tracing::debug!(provider = "anthropic-messages", model = %req.model, "starting stream request");
        let response = self
            .http
            .post(format!("{}/messages", self.base_url))
            .headers(self.headers())
            .json(&build_request_body_with(
                req,
                self.thinking.as_ref(),
                self.replay_tag,
            ))
            .send()
            .await
            .map_err(LlmError::Network)?;
        let response = crate::http::check_status_with_secret(response, &self.api_key).await?;
        let sse = stream_response(response);
        Ok(match self.replay_tag {
            Some(tag) => {
                super::drive_parser_stream(sse, SignedReplayParser::new(tag), &self.api_key)
            }
            None => event_stream(sse, &self.api_key),
        })
    }

    fn headers(&self) -> HeaderMap {
        let mut headers = self.extra_headers.clone();
        if let Ok(value) = HeaderValue::from_str(&format!("Bearer {}", self.api_key)) {
            headers.insert(AUTHORIZATION, value);
        }
        if !self.bearer_only
            && let Ok(value) = HeaderValue::from_str(&self.api_key)
        {
            headers.insert(HeaderName::from_static("x-api-key"), value);
        }
        headers.insert(
            HeaderName::from_static("anthropic-version"),
            HeaderValue::from_static("2023-06-01"),
        );
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        headers
    }
}

pub fn build_request_body(req: &CompletionRequest) -> Value {
    build_request_body_with(req, None, None)
}

/// [`build_request_body`] with optional extended thinking and replay of
/// signed assistant blocks stored under `replay_tag`.
pub fn build_request_body_with(
    req: &CompletionRequest,
    thinking: Option<&ThinkingRequest>,
    replay_tag: Option<&str>,
) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), Value::String(req.model.clone()));
    body.insert("max_tokens".into(), json!(req.max_tokens.unwrap_or(32_768)));
    let system = system_text(req);
    if !system.is_empty() {
        // Prompt caching: the system prompt is byte-stable across turns
        // (rebuilt from the same registry snapshot every time), so an
        // ephemeral breakpoint here lets the provider reuse tools + system
        // processing instead of re-reading them per request. This cuts both
        // time-to-first-token and billed input tokens on long sessions.
        // Sent as a one-block array because `cache_control` lives on content
        // blocks, not on the string form.
        body.insert(
            "system".into(),
            json!([{
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }]),
        );
    }
    let mut messages = convert_messages_replaying(&req.messages, replay_tag);
    // Third breakpoint (of four allowed): the end of the conversation, so
    // the next turn reads the whole prior history from cache instead of
    // paying for it again. Thinking blocks cannot carry cache_control.
    if let Some(block) = messages
        .last_mut()
        .and_then(|message| message["content"].as_array_mut())
        .and_then(|blocks| blocks.last_mut())
        && block["type"] != "thinking"
        && block["type"] != "redacted_thinking"
    {
        block["cache_control"] = json!({"type": "ephemeral"});
    }
    body.insert("messages".into(), Value::Array(messages));
    if !req.tools.is_empty() {
        // Breakpoint on the last tool covers every tool definition (they sit
        // before the system block in the effective prompt prefix).
        let mut tools = convert_tools(&req.tools);
        if let Some(last) = tools.last_mut()
            && let Some(object) = last.as_object_mut()
        {
            object.insert("cache_control".into(), json!({"type": "ephemeral"}));
        }
        body.insert("tools".into(), Value::Array(tools));
    }
    match thinking {
        // Without an explicit request, deliberately do not send the extended
        // thinking parameter.  A zen proxy may still emit thinking blocks for
        // a model that enables them itself.
        None => {
            if let Some(temperature) = req.temperature {
                body.insert("temperature".into(), json!(temperature));
            }
        }
        // The API rejects a custom temperature alongside thinking.
        Some(ThinkingRequest::Adaptive { effort }) => {
            body.insert("thinking".into(), json!({"type": "adaptive"}));
            if let Some(effort) = effort {
                body.insert("output_config".into(), json!({"effort": effort}));
            }
        }
        Some(ThinkingRequest::Budget(budget)) => {
            body.insert(
                "thinking".into(),
                json!({"type": "enabled", "budget_tokens": budget}),
            );
        }
    }
    body.insert("stream".into(), Value::Bool(true));
    Value::Object(body)
}

fn system_text(req: &CompletionRequest) -> String {
    let mut parts = Vec::new();
    if let Some(system) = &req.system {
        parts.push(system.clone());
    }
    for message in &req.messages {
        if message.role == Role::System {
            let text: String = message
                .content
                .iter()
                .filter_map(|content| match content {
                    Content::Text(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect();
            if !text.is_empty() {
                parts.push(text);
            }
        }
    }
    parts.join("\n\n")
}

/// Convert internal messages to Anthropic's alternating role/block format.
/// In particular, a run of local Tool messages is represented by one user
/// message, as required by the Messages API.
pub fn convert_messages(messages: &[Message]) -> Vec<Value> {
    convert_messages_replaying(messages, None)
}

/// [`convert_messages`], except an assistant message carrying opaque state
/// tagged `replay_tag` is sent as its recorded blocks, so signed thinking
/// stays byte-identical and in its original position.
fn convert_messages_replaying(messages: &[Message], replay_tag: Option<&str>) -> Vec<Value> {
    let mut result = Vec::new();
    let mut pending_tool_results: Vec<Value> = Vec::new();
    // Error results cannot carry images on this API, so theirs follow the
    // whole run of results as extra blocks of the same user message.
    let mut trailing_images: Vec<Value> = Vec::new();

    for message in messages {
        if message.role == Role::Tool {
            for content in &message.content {
                match content {
                    Content::ToolResult {
                        tool_call_id,
                        content,
                        is_error,
                    } => pending_tool_results.push(json!({
                        "type": "tool_result",
                        "tool_use_id": tool_call_id,
                        "content": content,
                        "is_error": is_error,
                    })),
                    // An image after a result belongs to that result.
                    Content::Image(image) => match pending_tool_results.last_mut() {
                        Some(result) if result["is_error"] == json!(false) => {
                            attach_tool_image(result, image);
                        }
                        Some(_) => trailing_images.push(image_block(image)),
                        None => {}
                    },
                    _ => {}
                }
            }
            continue;
        }

        flush_tool_results(&mut result, &mut pending_tool_results, &mut trailing_images);
        match message.role {
            Role::System => {}
            Role::User => {
                let blocks: Vec<Value> = message
                    .content
                    .iter()
                    .filter_map(|content| match content {
                        Content::Text(text) => Some(json!({ "type": "text", "text": text })),
                        Content::Image(image) => Some(json!({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": image.media_type,
                                "data": image.data,
                            },
                        })),
                        _ => None,
                    })
                    .collect();
                result.push(json!({ "role": "user", "content": blocks }));
            }
            Role::Assistant => {
                if let Some(blocks) = replay_tag.and_then(|tag| replay_blocks_for(message, tag)) {
                    result.push(json!({ "role": "assistant", "content": blocks }));
                    continue;
                }
                let mut blocks = Vec::new();
                for content in &message.content {
                    match content {
                        Content::Text(text) => blocks.push(json!({ "type": "text", "text": text })),
                        Content::ToolCall(call) => blocks.push(json!({
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments,
                        })),
                        Content::Reasoning(_)
                        | Content::Opaque { .. }
                        | Content::Image(_)
                        | Content::ToolResult { .. } => {}
                    }
                }
                result.push(json!({ "role": "assistant", "content": blocks }));
            }
            Role::Tool => unreachable!(),
        }
    }
    flush_tool_results(&mut result, &mut pending_tool_results, &mut trailing_images);
    result
}

/// Turn a string-content `tool_result` into block content and append an image.
fn attach_tool_image(result: &mut Value, image: &crate::ImageData) {
    let mut blocks = match result["content"].take() {
        Value::String(text) if text.is_empty() => vec![json!({
            "type": "text",
            "text": "(see attached image)",
        })],
        Value::String(text) => vec![json!({ "type": "text", "text": text })],
        Value::Array(blocks) => blocks,
        _ => Vec::new(),
    };
    blocks.push(image_block(image));
    result["content"] = Value::Array(blocks);
}

fn image_block(image: &crate::ImageData) -> Value {
    json!({
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": image.media_type,
            "data": image.data,
        },
    })
}

fn flush_tool_results(result: &mut Vec<Value>, pending: &mut Vec<Value>, images: &mut Vec<Value>) {
    if pending.is_empty() {
        return;
    }
    if !images.is_empty() {
        pending.push(json!({
            "type": "text",
            "text": "(image attached from a failed tool result)",
        }));
        pending.append(images);
    }
    result.push(json!({ "role": "user", "content": std::mem::take(pending) }));
}

pub fn convert_tools(tools: &[ToolDefinition]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            })
        })
        .collect()
}

#[derive(Debug, Default)]
pub struct AnthropicParser {
    blocks: BTreeMap<u64, BlockKind>,
    tools: BTreeMap<u64, PartialToolUse>,
    input_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    output_tokens: Option<u64>,
    stop_reason: Option<String>,
    done: bool,
    current_index: Option<u64>,
    /// Call IDs already observed in this response. Completed calls are held
    /// until `message_stop` so a later malformed block cannot emit a partial
    /// executable response.
    seen_tool_ids: std::collections::HashSet<String>,
    completed_tools: Vec<ToolCall>,
}

#[derive(Debug)]
enum BlockKind {
    Text,
    Thinking,
    Tool,
    /// Block types this parser does not surface (`redacted_thinking`,
    /// `server_tool_use`, `web_search_tool_result`, ...). Their deltas, such
    /// as `input_json_delta` on `server_tool_use`, are ignored rather than
    /// checked against a kind.
    Other,
}

#[derive(Debug, Default)]
struct PartialToolUse {
    id: String,
    name: String,
    arguments: String,
    /// Non-empty `input` from `content_block_start`, used when no input
    /// deltas follow.
    initial_input: Option<Value>,
}

impl AnthropicParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn parse_event(&mut self, event: &SseEvent) -> Result<Vec<StreamEvent>, LlmError> {
        self.parse_payload(&event.data)
    }

    pub fn parse_payload(&mut self, payload: &str) -> Result<Vec<StreamEvent>, LlmError> {
        let value: Value = serde_json::from_str(payload)
            .map_err(|error| LlmError::Parse(format!("Anthropic SSE payload: {error}")))?;
        let kind = value
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if self.done {
            // Anything after the terminal event (duplicate `message_stop`,
            // trailing blocks) must not yield a second `Done`.
            tracing::trace!(event_type = kind, "ignored Anthropic event after terminal");
            return Ok(Vec::new());
        }
        match kind {
            "content_block_start" => {
                let index = value.get("index").and_then(as_u64).ok_or_else(|| {
                    LlmError::Parse("Anthropic content_block_start is missing an index".into())
                })?;
                if self.blocks.contains_key(&index) {
                    return Err(LlmError::Parse(format!(
                        "duplicate Anthropic content_block_start for open index {index}"
                    )));
                }
                self.current_index = Some(index);
                let block = value.get("content_block").unwrap_or(&Value::Null);
                match block.get("type").and_then(Value::as_str) {
                    Some("tool_use") => {
                        self.blocks.insert(index, BlockKind::Tool);
                        self.tools.insert(
                            index,
                            PartialToolUse {
                                id: block
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .into(),
                                name: block
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .into(),
                                arguments: String::new(),
                                // Some endpoints send the complete input here
                                // and no `input_json_delta` events.
                                initial_input: block
                                    .get("input")
                                    .filter(|input| {
                                        input.as_object().is_some_and(|object| !object.is_empty())
                                    })
                                    .cloned(),
                            },
                        );
                    }
                    Some("thinking") => {
                        self.blocks.insert(index, BlockKind::Thinking);
                    }
                    Some("text") | None => {
                        self.blocks.insert(index, BlockKind::Text);
                    }
                    Some(_) => {
                        self.blocks.insert(index, BlockKind::Other);
                    }
                }
                Ok(Vec::new())
            }
            "content_block_delta" => {
                let index = self.block_index(&value, "content_block_delta")?;
                let delta = value.get("delta").unwrap_or(&Value::Null);
                let delta_type = delta.get("type").and_then(Value::as_str);
                let expected = match delta_type {
                    Some("text_delta") => Some((
                        "text",
                        matches!(
                            self.blocks.get(&index),
                            Some(BlockKind::Text | BlockKind::Other)
                        ),
                    )),
                    Some("thinking_delta") => Some((
                        "thinking",
                        matches!(
                            self.blocks.get(&index),
                            Some(BlockKind::Thinking | BlockKind::Other)
                        ),
                    )),
                    Some("input_json_delta") => Some((
                        "tool_use",
                        matches!(
                            self.blocks.get(&index),
                            Some(BlockKind::Tool | BlockKind::Other)
                        ),
                    )),
                    _ => None,
                };
                if let Some((block, false)) = expected {
                    return Err(LlmError::Parse(format!(
                        "Anthropic {} does not match open block at index {index} (expected {block})",
                        delta_type.unwrap_or_default()
                    )));
                }
                match delta_type {
                    Some("text_delta") => Ok(delta
                        .get("text")
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                        .map(|value| vec![StreamEvent::TextDelta(value.into())])
                        .unwrap_or_default()),
                    Some("thinking_delta") => Ok(delta
                        .get("thinking")
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                        .map(|value| vec![StreamEvent::ReasoningDelta(value.into())])
                        .unwrap_or_default()),
                    Some("input_json_delta") => {
                        if let Some(tool) = self.tools.get_mut(&index)
                            && let Some(fragment) =
                                delta.get("partial_json").and_then(Value::as_str)
                        {
                            tool.arguments.push_str(fragment);
                        }
                        Ok(Vec::new())
                    }
                    _ => Ok(Vec::new()),
                }
            }
            "content_block_stop" => {
                let index = self.block_index(&value, "content_block_stop")?;
                if self.current_index == Some(index) {
                    self.current_index = None;
                }
                let result = self.finish_tool(index);
                self.blocks.remove(&index);
                result
            }
            "message_start" => {
                if let Some(usage) = value
                    .get("message")
                    .and_then(|message| message.get("usage"))
                {
                    // Full prompt usage: uncached input plus both cache
                    // categories, with saturating addition so large cached
                    // prompts cannot wrap.  `cached_tokens` keeps the
                    // cache-read portion for billing/reporting semantics.
                    let uncached = usage.get("input_tokens").and_then(as_u64).unwrap_or(0);
                    let cache_creation = usage
                        .get("cache_creation_input_tokens")
                        .and_then(as_u64)
                        .unwrap_or(0);
                    let cache_read = usage
                        .get("cache_read_input_tokens")
                        .and_then(as_u64)
                        .unwrap_or(0);
                    self.input_tokens = Some(
                        uncached
                            .saturating_add(cache_creation)
                            .saturating_add(cache_read),
                    );
                    self.cached_tokens = (cache_read > 0)
                        .then_some(cache_read)
                        .or(self.cached_tokens);
                }
                Ok(Vec::new())
            }
            "message_delta" => {
                let delta = value.get("delta").unwrap_or(&Value::Null);
                self.stop_reason = delta
                    .get("stop_reason")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                self.output_tokens = value
                    .get("usage")
                    .and_then(|usage| usage.get("output_tokens"))
                    .and_then(as_u64)
                    .or(self.output_tokens);
                Ok(Vec::new())
            }
            "message_stop" => {
                if !self.tools.is_empty() {
                    return Err(LlmError::Parse(
                        "Anthropic tool block ended without content_block_stop".into(),
                    ));
                }
                let mut output = self
                    .completed_tools
                    .drain(..)
                    .map(StreamEvent::ToolCallComplete)
                    .collect::<Vec<_>>();
                self.done = true;
                let usage = if self.input_tokens.is_some()
                    || self.output_tokens.is_some()
                    || self.cached_tokens.is_some()
                {
                    Some(Usage {
                        input_tokens: self.input_tokens.unwrap_or(0),
                        output_tokens: self.output_tokens.unwrap_or(0),
                        cached_tokens: self.cached_tokens,
                        reasoning_tokens: None,
                        cost: None,
                    })
                } else {
                    None
                };
                output.push(StreamEvent::Done {
                    stop_reason: self.stop_reason.clone(),
                    usage,
                });
                Ok(output)
            }
            "error" => Err(super::in_band_error(
                &[value.get("error")],
                super::error_message(&[value.get("error")], &value, "Anthropic error"),
            )),
            "ping" => Ok(Vec::new()),
            _ => {
                tracing::trace!(event_type = kind, "ignored Anthropic SSE event");
                Ok(Vec::new())
            }
        }
    }

    /// Resolve the block index of a delta/stop: the explicit `index`, else
    /// the most recently started open block. Never defaults to 0.
    fn block_index(&self, value: &Value, kind: &str) -> Result<u64, LlmError> {
        value
            .get("index")
            .and_then(as_u64)
            .or(self.current_index)
            .ok_or_else(|| LlmError::Parse(format!("Anthropic {kind} has no open block index")))
    }

    fn finish_tool(&mut self, index: u64) -> Result<Vec<StreamEvent>, LlmError> {
        if !matches!(self.blocks.get(&index), Some(BlockKind::Tool)) {
            return Ok(Vec::new());
        }
        let Some(tool) = self.tools.remove(&index) else {
            return Ok(Vec::new());
        };
        // Missing or blank IDs/names cannot be replayed, so they fail with
        // `LlmError::Parse` (handled by the agent's malformed-tool recovery)
        // and no `ToolCallComplete` is emitted.
        let id = tool.id.trim();
        if id.is_empty() {
            return Err(LlmError::Parse(
                "Anthropic tool call is missing a call ID".into(),
            ));
        }
        if tool.name.trim().is_empty() {
            return Err(LlmError::Parse(format!(
                "Anthropic tool call {id} is missing a name"
            )));
        }
        if self.seen_tool_ids.contains(id) {
            return Err(LlmError::Parse(format!(
                "duplicate Anthropic tool call ID {id}"
            )));
        }
        self.seen_tool_ids.insert(id.to_owned());
        let arguments = if tool.arguments.trim().is_empty() {
            tool.initial_input.unwrap_or_else(|| json!({}))
        } else {
            serde_json::from_str(&tool.arguments).map_err(|error| {
                LlmError::Parse(format!("invalid Anthropic tool arguments: {error}"))
            })?
        };
        self.completed_tools.push(ToolCall {
            id: id.to_owned(),
            name: tool.name,
            arguments,
        });
        Ok(Vec::new())
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Clean transport EOF without `message_stop` is a truncated stream,
    /// not a successful turn: surface it as the transient
    /// `LlmError::StreamInterrupted` so the agent re-streams.  Never
    /// manufacture `Done` and never finalize unfinished tool calls here.
    pub fn finish(&mut self) -> Result<Vec<StreamEvent>, LlmError> {
        if self.done {
            return Ok(Vec::new());
        }
        self.done = true;
        Err(super::truncated_stream(
            "Anthropic stream ended without a terminal event (expected message_stop)",
        ))
    }
}

impl super::StreamParser for AnthropicParser {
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
    super::drive_parser_stream(sse, AnthropicParser::new(), secret)
}

/// Recorded blocks for an assistant message, when it carries valid opaque
/// state under `tag`.
fn replay_blocks_for(message: &Message, tag: &str) -> Option<Vec<Value>> {
    message.content.iter().find_map(|content| match content {
        Content::Opaque { provider, data } if provider == tag => signed_blocks(data),
        _ => None,
    })
}

/// Validate recorded assistant blocks: only replayable block types, and at
/// least one signed thinking block (otherwise the plain conversion is
/// equivalent and there is nothing to preserve).
fn signed_blocks(data: &Value) -> Option<Vec<Value>> {
    let blocks = data.get("blocks")?.as_array()?;
    let nonempty = |value: &Value| value.as_str().is_some_and(|s| !s.is_empty());
    let valid = blocks.iter().all(|block| match block["type"].as_str() {
        Some("thinking") => block["thinking"].is_string() && nonempty(&block["signature"]),
        Some("redacted_thinking") => nonempty(&block["data"]),
        Some("text") => block["text"].is_string(),
        Some("tool_use") => {
            nonempty(&block["id"]) && nonempty(&block["name"]) && block["input"].is_object()
        }
        _ => false,
    });
    let signed = blocks.iter().any(|block| {
        matches!(
            block["type"].as_str(),
            Some("thinking" | "redacted_thinking")
        )
    });
    (valid && signed).then(|| blocks.clone())
}

/// Wraps [`AnthropicParser`] and records the response's content blocks in
/// order, emitting them as opaque state when the message completes. Only
/// responses with signed thinking produce state, so a model that did not
/// think leaves history exactly as before.
struct SignedReplayParser {
    inner: AnthropicParser,
    tag: &'static str,
    blocks: BTreeMap<u64, Value>,
    /// A block type that cannot be replayed (for example a server tool)
    /// was seen; replaying a partial turn would be wrong, so record nothing.
    unsupported: bool,
    emitted: bool,
}

impl SignedReplayParser {
    fn new(tag: &'static str) -> Self {
        Self {
            inner: AnthropicParser::new(),
            tag,
            blocks: BTreeMap::new(),
            unsupported: false,
            emitted: false,
        }
    }

    fn observe(&mut self, payload: &str) {
        // Malformed payloads are reported by the inner parser.
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return;
        };
        let Some(index) = value.get("index").and_then(as_u64) else {
            return;
        };
        match value["type"].as_str() {
            Some("content_block_start") => {
                let block = &value["content_block"];
                let recorded = match block["type"].as_str() {
                    Some("text") => {
                        json!({"type": "text", "text": block["text"].as_str().unwrap_or_default()})
                    }
                    Some("thinking") => json!({
                        "type": "thinking",
                        "thinking": block["thinking"].as_str().unwrap_or_default(),
                        "signature": block["signature"].as_str().unwrap_or_default(),
                    }),
                    Some("redacted_thinking") => {
                        json!({"type": "redacted_thinking", "data": block["data"].clone()})
                    }
                    // Input is filled from the completed call, which has the
                    // same parse and validation as the executed arguments.
                    Some("tool_use") => json!({
                        "type": "tool_use",
                        "id": block["id"].clone(),
                        "name": block["name"].clone(),
                        "input": {},
                    }),
                    _ => {
                        self.unsupported = true;
                        return;
                    }
                };
                self.blocks.insert(index, recorded);
            }
            Some("content_block_delta") => {
                let delta = &value["delta"];
                let (key, source) = match delta["type"].as_str() {
                    Some("text_delta") => ("text", "text"),
                    Some("thinking_delta") => ("thinking", "thinking"),
                    Some("signature_delta") => ("signature", "signature"),
                    _ => return,
                };
                if let Some(block) = self.blocks.get_mut(&index)
                    && block.get(key).is_some()
                    && let Some(fragment) = delta[source].as_str()
                {
                    let mut text = block[key].as_str().unwrap_or_default().to_owned();
                    text.push_str(fragment);
                    block[key] = json!(text);
                }
            }
            _ => {}
        }
    }
}

impl super::StreamParser for SignedReplayParser {
    fn parse_event(&mut self, event: &SseEvent) -> Result<Vec<StreamEvent>, LlmError> {
        if !self.inner.is_done() {
            self.observe(&event.data);
        }
        let mut events = self.inner.parse_event(event)?;
        for event in &events {
            if let StreamEvent::ToolCallComplete(call) = event {
                for block in self.blocks.values_mut() {
                    if block["type"] == "tool_use" && block["id"].as_str() == Some(&call.id) {
                        block["input"] = call.arguments.clone();
                    }
                }
            }
        }
        if self.inner.is_done() && !self.emitted {
            self.emitted = true;
            let data = json!({"blocks": self.blocks.values().collect::<Vec<_>>()});
            if !self.unsupported && signed_blocks(&data).is_some() {
                events.insert(
                    0,
                    StreamEvent::OpaqueState {
                        provider: self.tag.into(),
                        data,
                    },
                );
            }
        }
        Ok(events)
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    fn finish(&mut self) -> Result<Vec<StreamEvent>, LlmError> {
        self.inner.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_and_last_tool_carry_ephemeral_cache_breakpoints() {
        let request = CompletionRequest {
            model: "claude-test".into(),
            system: Some("stable system prompt".into()),
            messages: vec![Message::user("hi")],
            tools: vec![ToolDefinition {
                name: "read".into(),
                description: "d".into(),
                parameters: json!({"type": "object"}),
            }],
            max_tokens: None,
            temperature: None,
            reasoning: crate::ReasoningPolicy::Auto,
            session_id: None,
            reasoning_summary: Default::default(),
        };
        let body = build_request_body(&request);
        let system = body.get("system").unwrap().as_array().unwrap();
        assert_eq!(system.len(), 1);
        assert_eq!(system[0]["type"], "text");
        assert_eq!(system[0]["text"], "stable system prompt");
        assert_eq!(system[0]["cache_control"]["type"], "ephemeral");

        let tools = body.get("tools").unwrap().as_array().unwrap();
        assert_eq!(tools.last().unwrap()["cache_control"]["type"], "ephemeral");

        // The end of the conversation is a breakpoint too.
        let messages = body["messages"].as_array().unwrap();
        let last_block = messages.last().unwrap()["content"]
            .as_array()
            .unwrap()
            .last()
            .unwrap();
        assert_eq!(last_block["cache_control"]["type"], "ephemeral");

        // No tools: only the system breakpoint exists.
        let bare = CompletionRequest {
            tools: Vec::new(),
            ..request
        };
        let body = build_request_body(&bare);
        assert!(body.get("tools").is_none());
        assert!(body.get("system").is_some());
    }

    fn start(index: u64, kind: &str) -> String {
        format!(
            r#"{{"type":"content_block_start","index":{index},"content_block":{{"type":"{kind}","id":"t{index}","name":"bash"}}}}"#
        )
    }

    #[test]
    fn rejects_duplicate_start_for_open_index() {
        let mut parser = AnthropicParser::new();
        parser.parse_payload(&start(0, "tool_use")).unwrap();
        assert!(matches!(
            parser.parse_payload(&start(0, "text")),
            Err(LlmError::Parse(_))
        ));
    }

    #[test]
    fn missing_index_is_not_defaulted_to_zero() {
        let mut parser = AnthropicParser::new();
        parser.parse_payload(&start(0, "text")).unwrap();
        parser
            .parse_payload(r#"{"type":"content_block_stop","index":0}"#)
            .unwrap();
        // No open block: a stop without an index must not hit block 0.
        assert!(matches!(
            parser.parse_payload(r#"{"type":"content_block_stop"}"#),
            Err(LlmError::Parse(_))
        ));
        assert!(matches!(
            parser
                .parse_payload(r#"{"type":"content_block_start","content_block":{"type":"text"}}"#),
            Err(LlmError::Parse(_))
        ));
    }

    #[test]
    fn rejects_kind_mismatched_delta() {
        let mut parser = AnthropicParser::new();
        parser.parse_payload(&start(0, "text")).unwrap();
        assert!(matches!(
            parser.parse_payload(
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}"#
            ),
            Err(LlmError::Parse(_))
        ));
    }

    #[test]
    fn events_after_message_stop_are_ignored() {
        let mut parser = AnthropicParser::new();
        let first = parser.parse_payload(r#"{"type":"message_stop"}"#).unwrap();
        assert_eq!(first.len(), 1);
        assert!(
            parser
                .parse_payload(r#"{"type":"message_stop"}"#)
                .unwrap()
                .is_empty()
        );
        assert!(parser.parse_payload(&start(0, "text")).unwrap().is_empty());
    }

    fn feed(parser: &mut AnthropicParser, payloads: &[&str]) -> Vec<StreamEvent> {
        payloads
            .iter()
            .flat_map(|p| {
                parser
                    .parse_payload(p)
                    .unwrap_or_else(|e| panic!("rejected {p}: {e:?}"))
            })
            .collect()
    }

    #[test]
    fn full_realistic_stream_is_accepted() {
        let mut parser = AnthropicParser::new();
        let events = feed(
            &mut parser,
            &[
                r#"{"type":"message_start","message":{"id":"msg_01","type":"message","role":"assistant","content":[],"model":"claude","stop_reason":null,"usage":{"input_tokens":25,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":1}}}"#,
                r#"{"type":"ping"}"#,
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me"}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"EqQB"}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hello"}}"#,
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"citations_delta","citation":{"type":"char_location","cited_text":"x"}}}"#,
                r#"{"type":"content_block_stop","index":1}"#,
                r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_01","name":"bash","input":{}}}"#,
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":""}}"#,
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"cmd\":"}}"#,
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"ls\"}"}}"#,
                r#"{"type":"content_block_stop","index":2}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":15}}"#,
                r#"{"type":"message_stop"}"#,
            ],
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::ReasoningDelta(t) if t == "Let me"))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::TextDelta(t) if t == "Hello"))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::ToolCallComplete(c) if c.id == "toolu_01" && c.arguments["cmd"] == "ls"
        )));
        assert!(matches!(
            events.last(),
            Some(StreamEvent::Done { stop_reason: Some(r), usage: Some(u) })
                if r == "tool_use" && u.input_tokens == 25 && u.output_tokens == 15
        ));
    }

    #[test]
    fn server_tool_and_redacted_blocks_are_ignored_not_rejected() {
        let mut parser = AnthropicParser::new();
        let events = feed(
            &mut parser,
            &[
                r#"{"type":"message_start","message":{"usage":{"input_tokens":3,"output_tokens":1}}}"#,
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"abc"}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}"#,
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"rust\"}"}}"#,
                r#"{"type":"content_block_stop","index":1}"#,
                r#"{"type":"content_block_start","index":2,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","url":"https://x","title":"t","encrypted_content":"e"}]}}"#,
                r#"{"type":"content_block_stop","index":2}"#,
                r#"{"type":"content_block_start","index":3,"content_block":{"type":"text","text":""}}"#,
                r#"{"type":"content_block_delta","index":3,"delta":{"type":"text_delta","text":"ok"}}"#,
                r#"{"type":"content_block_stop","index":3}"#,
                r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}"#,
                r#"{"type":"message_stop"}"#,
            ],
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, StreamEvent::ToolCallComplete(_)))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::TextDelta(t) if t == "ok"))
        );
        assert!(matches!(events.last(), Some(StreamEvent::Done { .. })));
    }

    #[test]
    fn interleaved_indexes_and_empty_text_block_are_accepted() {
        let mut parser = AnthropicParser::new();
        let events = feed(
            &mut parser,
            &[
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t1","name":"bash","input":{}}}"#,
                r#"{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"a\":1}"}}"#,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":""}}"#,
                r#"{"type":"content_block_stop","index":0}"#,
                r#"{"type":"content_block_stop","index":1}"#,
                r#"{"type":"message_stop"}"#,
            ],
        );
        assert!(events.iter().any(
            |e| matches!(e, StreamEvent::ToolCallComplete(c) if c.id == "t1" && c.arguments["a"] == 1)
        ));
    }

    #[test]
    fn redacted_block_without_deltas_then_error_event_surfaces_error() {
        let mut parser = AnthropicParser::new();
        feed(
            &mut parser,
            &[
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"abc"}}"#,
            ],
        );
        let error = parser
            .parse_payload(
                r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            )
            .unwrap_err();
        assert!(!matches!(error, LlmError::Parse(_)), "got {error:?}");
    }

    #[test]
    fn cached_tokens_are_surfaced_from_message_start() {
        // Uncached input plus cache-read: total is the saturating sum,
        // cached keeps the cache-read portion for billing.
        let mut parser = AnthropicParser::new();
        parser
            .parse_payload(
                r#"{"type":"message_start","message":{"usage":{"input_tokens":20,
                "cache_read_input_tokens":80}}}"#,
            )
            .unwrap();
        let done = parser.parse_payload(r#"{"type":"message_stop"}"#).unwrap();
        assert!(matches!(
            &done[0],
            StreamEvent::Done {
                usage: Some(Usage {
                    input_tokens: 100,
                    cached_tokens: Some(80),
                    ..
                }),
                ..
            }
        ));
    }

    #[test]
    fn message_stop_without_usage_does_not_synthesize_zero_usage() {
        let mut parser = AnthropicParser::new();
        let done = parser.parse_payload(r#"{"type":"message_stop"}"#).unwrap();
        assert!(matches!(
            done.as_slice(),
            [StreamEvent::Done { usage: None, .. }]
        ));
    }

    #[test]
    fn full_prompt_usage_sums_all_input_categories() {
        // Fixture with all three input categories: total is the saturating
        // sum, cached keeps the cache-read portion for billing.
        let mut parser = AnthropicParser::new();
        parser
            .parse_payload(
                r#"{"type":"message_start","message":{"usage":{"input_tokens":100,
                "cache_creation_input_tokens":50,"cache_read_input_tokens":80}}}"#,
            )
            .unwrap();
        let done = parser.parse_payload(r#"{"type":"message_stop"}"#).unwrap();
        assert!(matches!(
            &done[0],
            StreamEvent::Done {
                usage: Some(Usage {
                    input_tokens: 230,
                    cached_tokens: Some(80),
                    ..
                }),
                ..
            }
        ));
    }

    #[test]
    fn bearer_only_omits_x_api_key() {
        let default = AnthropicMessagesClient::new("https://api.anthropic.com", "secret");
        let headers = default.headers();
        assert_eq!(headers.get("authorization").unwrap(), "Bearer secret");
        assert_eq!(headers.get("x-api-key").unwrap(), "secret");

        let bearer_only = AnthropicMessagesClient::with_bearer_only_headers(
            "https://api.githubcopilot.com",
            "secret",
            HeaderMap::new(),
        );
        let headers = bearer_only.headers();
        assert_eq!(headers.get("authorization").unwrap(), "Bearer secret");
        assert!(headers.get("x-api-key").is_none());
    }

    #[test]
    fn groups_consecutive_tool_results() {
        let messages = vec![
            Message::user("use bash"),
            Message::assistant(vec![Content::ToolCall(ToolCall {
                id: "a".into(),
                name: "bash".into(),
                arguments: json!({"command":"true"}),
            })]),
            Message::tool_result("a", "one", false),
            Message::tool_result("b", "two", true),
        ];
        let wire = convert_messages(&messages);
        assert_eq!(wire.len(), 3);
        assert_eq!(wire[2]["role"], "user");
        assert_eq!(wire[2]["content"].as_array().unwrap().len(), 2);
        assert_eq!(wire[2]["content"][1]["is_error"], true);
    }

    fn thinking_request(reasoning: crate::ReasoningPolicy) -> CompletionRequest {
        CompletionRequest {
            model: "claude-test".into(),
            system: None,
            messages: vec![Message::user("hi")],
            tools: Vec::new(),
            max_tokens: Some(32_000),
            temperature: Some(0.2),
            reasoning,
            session_id: None,
            reasoning_summary: Default::default(),
        }
    }

    #[test]
    fn thinking_request_shapes_body_and_drops_temperature() {
        let req = thinking_request(crate::ReasoningPolicy::Auto);
        let plain = build_request_body(&req);
        assert!(plain.get("thinking").is_none());
        assert!(plain["temperature"].is_number());

        let adaptive = build_request_body_with(
            &req,
            Some(&ThinkingRequest::Adaptive {
                effort: Some("medium"),
            }),
            None,
        );
        assert_eq!(adaptive["thinking"], json!({"type": "adaptive"}));
        assert_eq!(adaptive["output_config"], json!({"effort": "medium"}));
        assert!(adaptive.get("temperature").is_none());

        let no_effort = build_request_body_with(
            &req,
            Some(&ThinkingRequest::Adaptive { effort: None }),
            None,
        );
        assert!(no_effort.get("output_config").is_none());

        let budget = build_request_body_with(&req, Some(&ThinkingRequest::Budget(4096)), None);
        assert_eq!(
            budget["thinking"],
            json!({"type": "enabled", "budget_tokens": 4096})
        );
        assert!(budget.get("output_config").is_none());
        assert!(budget.get("temperature").is_none());
    }

    fn replay_events(payloads: &[&str]) -> Vec<StreamEvent> {
        use crate::dialects::StreamParser;
        let mut parser = SignedReplayParser::new("test-tag");
        payloads
            .iter()
            .flat_map(|data| {
                parser
                    .parse_event(&SseEvent {
                        event: None,
                        data: (*data).into(),
                    })
                    .unwrap()
            })
            .collect()
    }

    const SIGNED_TOOL_TURN: &[&str] = &[
        r#"{"type":"message_start","message":{"usage":{"input_tokens":5}}}"#,
        r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Let me "}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"look."}}"#,
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig=="}}"#,
        r#"{"type":"content_block_stop","index":0}"#,
        r#"{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"enc"}}"#,
        r#"{"type":"content_block_stop","index":1}"#,
        r#"{"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}"#,
        r#"{"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"Reading."}}"#,
        r#"{"type":"content_block_stop","index":2}"#,
        r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"toolu_1","name":"read","input":{}}}"#,
        r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"path\":\"a\"}"}}"#,
        r#"{"type":"content_block_stop","index":3}"#,
        r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}"#,
        r#"{"type":"message_stop"}"#,
    ];

    #[test]
    fn signed_thinking_is_captured_and_replayed_in_order() {
        let events = replay_events(SIGNED_TOOL_TURN);
        let Some(StreamEvent::OpaqueState { provider, data }) = events
            .iter()
            .find(|event| matches!(event, StreamEvent::OpaqueState { .. }))
        else {
            panic!("expected opaque state, got {events:?}");
        };
        assert_eq!(provider, "test-tag");
        let expected = json!([
            {"type": "thinking", "thinking": "Let me look.", "signature": "sig=="},
            {"type": "redacted_thinking", "data": "enc"},
            {"type": "text", "text": "Reading."},
            {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a"}},
        ]);
        assert_eq!(data["blocks"], expected);
        // Normal events still flow, and the state precedes the tool call so
        // the agent stores it with the same assistant turn.
        assert!(events.contains(&StreamEvent::ReasoningDelta("Let me ".into())));
        let opaque_at = events
            .iter()
            .position(|e| matches!(e, StreamEvent::OpaqueState { .. }));
        let call_at = events
            .iter()
            .position(|e| matches!(e, StreamEvent::ToolCallComplete(_)));
        assert!(opaque_at < call_at);

        let assistant = Message::assistant(vec![
            Content::Reasoning("Let me look.".into()),
            Content::Text("Reading.".into()),
            Content::Opaque {
                provider: "test-tag".into(),
                data: data.clone(),
            },
            Content::ToolCall(ToolCall {
                id: "toolu_1".into(),
                name: "read".into(),
                arguments: json!({"path": "a"}),
            }),
        ]);
        let history = [
            Message::user("hi"),
            assistant,
            Message::tool_result("toolu_1", "contents", false),
        ];
        let replayed = convert_messages_replaying(&history, Some("test-tag"));
        assert_eq!(
            replayed[1],
            json!({"role": "assistant", "content": expected})
        );
        // Another provider's tag, or no tag, falls back to the plain form.
        for tag in [Some("other"), None] {
            let plain = convert_messages_replaying(&history, tag);
            assert_eq!(
                plain[1]["content"][0],
                json!({"type": "text", "text": "Reading."})
            );
        }
    }

    #[test]
    fn responses_without_signed_thinking_record_no_state() {
        let events = replay_events(&[
            r#"{"type":"message_start","message":{"usage":{"input_tokens":5}}}"#,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#,
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_stop"}"#,
        ]);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, StreamEvent::OpaqueState { .. }))
        );
        // Thinking whose signature never arrived cannot be replayed either.
        let unsigned: Vec<&str> = SIGNED_TOOL_TURN
            .iter()
            .copied()
            .filter(|line| !line.contains("signature_delta") && !line.contains("redacted"))
            .filter(|line| !line.contains(r#""index":1"#))
            .collect();
        assert!(
            !replay_events(&unsigned)
                .iter()
                .any(|e| matches!(e, StreamEvent::OpaqueState { .. }))
        );
    }

    #[test]
    fn parses_text_thinking_tool_and_usage() {
        let mut parser = AnthropicParser::new();
        parser
            .parse_payload(r#"{"type":"message_start","message":{"usage":{"input_tokens":5}}}"#)
            .unwrap();
        parser
            .parse_payload(
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text"}}"#,
            )
            .unwrap();
        assert_eq!(parser.parse_payload(r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}"#).unwrap(), vec![StreamEvent::TextDelta("hello".into())]);
        parser
            .parse_payload(
                r#"{"type":"content_block_start","index":1,"content_block":{"type":"thinking"}}"#,
            )
            .unwrap();
        assert_eq!(parser.parse_payload(r#"{"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"hmm"}}"#).unwrap(), vec![StreamEvent::ReasoningDelta("hmm".into())]);
        parser.parse_payload(r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"t","name":"read","input":{}}}"#).unwrap();
        parser.parse_payload(r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#).unwrap();
        parser.parse_payload(r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\"x\"}"}}"#).unwrap();
        let call = parser
            .parse_payload(r#"{"type":"content_block_stop","index":2}"#)
            .unwrap();
        assert!(call.is_empty(), "calls are held until message_stop");
        parser.parse_payload(r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}"#).unwrap();
        let done = parser.parse_payload(r#"{"type":"message_stop"}"#).unwrap();
        assert!(matches!(&done[0], StreamEvent::ToolCallComplete(call) if call.name == "read"));
        assert!(matches!(
            &done[1],
            StreamEvent::Done {
                usage: Some(Usage {
                    input_tokens: 5,
                    output_tokens: 7,
                    ..
                }),
                ..
            }
        ));
    }

    #[test]
    fn rejects_missing_id() {
        let mut parser = AnthropicParser::new();
        parser
            .parse_payload(r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"read","input":{}}}"#)
            .unwrap();
        let error = parser
            .parse_payload(r#"{"type":"content_block_stop","index":0}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Parse(_)), "got {error:?}");
    }

    #[test]
    fn rejects_blank_name_and_duplicate_ids() {
        let mut parser = AnthropicParser::new();
        parser
            .parse_payload(r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"a","name":"  ","input":{}}}"#)
            .unwrap();
        let error = parser
            .parse_payload(r#"{"type":"content_block_stop","index":0}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Parse(_)), "got {error:?}");

        let mut parser = AnthropicParser::new();
        for index in [0u64, 1] {
            parser
                .parse_payload(&format!(
                    r#"{{"type":"content_block_start","index":{index},"content_block":{{"type":"tool_use","id":"dup","name":"read","input":{{}}}}}}"#
                ))
                .unwrap();
            if index == 0 {
                parser
                    .parse_payload(r#"{"type":"content_block_stop","index":0}"#)
                    .unwrap();
            }
        }
        let error = parser
            .parse_payload(r#"{"type":"content_block_stop","index":1}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Parse(_)), "got {error:?}");
    }

    #[test]
    fn fragmented_arguments_still_assemble() {
        let mut parser = AnthropicParser::new();
        parser.parse_payload(r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"frag","name":"read","input":{}}}"#).unwrap();
        parser.parse_payload(r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#).unwrap();
        parser.parse_payload(r#"{"type":"content_block_delta","index":3,"delta":{"type":"input_json_delta","partial_json":"\"x\"}"}}"#).unwrap();
        let call = parser
            .parse_payload(r#"{"type":"content_block_stop","index":3}"#)
            .unwrap();
        assert!(call.is_empty());
        let call = parser.parse_payload(r#"{"type":"message_stop"}"#).unwrap();
        assert!(
            matches!(&call[0], StreamEvent::ToolCallComplete(call) if call.id == "frag" && call.name == "read" && call.arguments["path"] == "x"),
            "got {call:?}"
        );
    }

    #[test]
    fn finish_without_message_stop_is_a_stream_error() {
        // Clean EOF with no `message_stop` is a truncated stream: `finish`
        // returns `LlmError::Stream` and emits no completed calls.
        let mut parser = AnthropicParser::new();
        parser
            .parse_payload(r#"{"type":"message_start","message":{"usage":{"input_tokens":5}}}"#)
            .unwrap();
        parser
            .parse_payload(
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text"}}"#,
            )
            .unwrap();
        parser
            .parse_payload(
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}"#,
            )
            .unwrap();
        parser
            .parse_payload(r#"{"type":"content_block_stop","index":0}"#)
            .unwrap();

        assert!(!parser.is_done());
        let error = parser.finish().unwrap_err();
        assert!(
            matches!(error, LlmError::StreamInterrupted(_)),
            "got {error:?}"
        );
        assert!(parser.is_done());
        assert!(parser.finish().unwrap().is_empty());
    }

    #[test]
    fn partial_tool_call_then_eof_fails_and_emits_no_completed_call() {
        let mut parser = AnthropicParser::new();
        parser.parse_payload(r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"read","input":{}}}"#).unwrap();
        parser.parse_payload(r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}"#).unwrap();
        let error = parser.finish().unwrap_err();
        assert!(
            matches!(error, LlmError::StreamInterrupted(_)),
            "got {error:?}"
        );
    }

    #[test]
    fn stream_error_after_partial_output_remains_an_error() {
        // Partial text followed by a provider `error` payload stays an
        // error: it surfaces the permanent `LlmError::Stream` and never
        // reaches a terminal `Done`.
        let mut parser = AnthropicParser::new();
        parser
            .parse_payload(
                r#"{"type":"content_block_start","index":0,"content_block":{"type":"text"}}"#,
            )
            .unwrap();
        let events = parser
            .parse_payload(r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}"#)
            .unwrap();
        assert_eq!(events, vec![StreamEvent::TextDelta("hi".into())]);
        let error = parser
            .parse_payload(r#"{"type":"error","error":{"message":"boom"}}"#)
            .unwrap_err();
        assert!(matches!(error, LlmError::Stream(_)), "got {error:?}");
        assert!(!parser.is_done());
    }

    #[test]
    fn tool_input_from_block_start_is_kept_without_deltas() {
        let mut parser = AnthropicParser::new();
        let mut events = Vec::new();
        for payload in [
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t1","name":"read","input":{"path":"a.rs"}}}"#,
            r#"{"type":"content_block_stop","index":0}"#,
            r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":1}}"#,
            r#"{"type":"message_stop"}"#,
        ] {
            events.extend(parser.parse_payload(payload).unwrap());
        }
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ToolCallComplete(call) if call.arguments == json!({"path": "a.rs"})
        )));
    }

    #[test]
    fn overloaded_in_band_error_is_transient() {
        // Anthropic reports overload mid-stream as an `error` event. A new
        // request can succeed, so the agent must be able to re-stream it.
        let mut parser = AnthropicParser::new();
        let error = parser
            .parse_payload(
                r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            )
            .unwrap_err();
        assert!(
            matches!(error, LlmError::StreamInterrupted(_)),
            "got {error:?}"
        );
        assert!(error.is_retryable());
        let error = AnthropicParser::new()
            .parse_payload(
                r#"{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}"#,
            )
            .unwrap_err();
        assert!(matches!(error, LlmError::Stream(_)), "got {error:?}");
    }

    #[test]
    fn terminal_event_split_across_transport_chunks_succeeds() {
        // The `message_stop` terminal split across two `push_bytes` calls
        // still terminates: the decoder buffers the partial line and only
        // `process_line`s on `\n`, so dialect parsing sees the reassembled
        // payload. Split *between* SSE lines: the first chunk holds a
        // complete data line, the second the blank dispatch line.
        use crate::sse::SseParser;
        let mut sse = SseParser::new();
        let first = r#"{"type":"message_stop"}"#;
        let payload = format!("data: {first}\n");
        assert!(sse.push_bytes(payload.as_bytes()).unwrap().is_empty());
        let events = sse.push_bytes(b"\n").unwrap();
        assert_eq!(events.len(), 1);
        let mut parser = AnthropicParser::new();
        let done = parser.parse_event(&events[0]).unwrap();
        assert!(matches!(&done[0], StreamEvent::Done { .. }), "got {done:?}");
        assert!(parser.is_done());
    }
}
