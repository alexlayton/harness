use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;
use std::fmt;
use std::str::FromStr;

/// The role of a message in a conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// A piece of a message.  Reasoning is kept in local history for display/debugging,
/// but every provider deliberately drops it when it builds a request.
#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    Text(String),
    Reasoning(String),
    /// Provider-owned state required to continue a conversation. It is never
    /// displayable text and other providers must ignore tags they do not own.
    Opaque {
        provider: String,
        data: Value,
    },
    ToolCall(ToolCall),
    ToolResult {
        tool_call_id: String,
        content: String,
        is_error: bool,
    },
    /// An image attached to a user message. Dialects send it natively to
    /// image-capable models; [`downgrade_images`] replaces it with text for
    /// models that cannot read images.
    Image(ImageData),
}

/// Base64 image bytes plus an optional text stand-in.
///
/// `description` is filled when a vision model described the image on behalf
/// of a text-only model, so the description is persisted with the image and a
/// later text-only request never has to describe it again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageData {
    /// IANA media type such as `image/png`.
    pub media_type: String,
    /// Standard (padded) base64 of the image bytes.
    pub data: String,
    /// Vision-model description used when the active model is text-only.
    pub description: Option<String>,
}

impl ImageData {
    /// `data:` URL form used by OpenAI-style wire formats.
    pub fn data_url(&self) -> String {
        format!("data:{};base64,{}", self.media_type, self.data)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub content: Vec<Content>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Portable reasoning effort requested from a model, weakest first.
///
/// The ladder is the union of the levels providers actually expose
/// (`minimal` through `max`), so for most models a portable level is the
/// model's own level, not an approximation. Providers report which levels a
/// model offers through [`crate::Provider::reasoning_efforts`] and fit other
/// levels to the nearest one ([`ReasoningPolicy::fit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReasoningEffort {
    Minimal,
    Low,
    Medium,
    High,
    /// Spelled `xhigh`, as OpenAI and Anthropic do.
    ExtraHigh,
    /// Spelled `max`; `maximum` is accepted as an alias.
    Maximum,
}

impl ReasoningEffort {
    /// Every level, weakest first.
    pub const ALL: [Self; 6] = [
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::ExtraHigh,
        Self::Maximum,
    ];

    /// Canonical spelling, which is also the common wire value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::ExtraHigh => "xhigh",
            Self::Maximum => "max",
        }
    }

    /// Parse a level as spelled by users or model catalogues. `none` and
    /// unknown spellings are not effort levels and return `None`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::ExtraHigh),
            "max" | "maximum" => Some(Self::Maximum),
            _ => None,
        }
    }

    /// The distinct effort levels in a catalogue list, weakest first.
    /// Non-effort values such as `none` are dropped.
    pub fn parse_levels<S: AsRef<str>>(values: &[S]) -> Vec<Self> {
        let mut levels: Vec<Self> = values
            .iter()
            .filter_map(|value| Self::parse(value.as_ref()))
            .collect();
        levels.sort_unstable();
        levels.dedup();
        levels
    }

    /// Levels from a model's catalogue effort list, or `None` when the
    /// catalogue has no effort metadata (no entry or an empty list) and the
    /// caller should fall back to its own default. A list naming only
    /// non-effort values such as `none` yields `Some(vec![])`: the model
    /// explicitly offers no adjustable effort, which must not be mistaken
    /// for missing data.
    pub fn parse_listed<S: AsRef<str>>(listed: Option<&[S]>) -> Option<Vec<Self>> {
        listed
            .filter(|listed| !listed.is_empty())
            .map(Self::parse_levels)
    }

    /// The supported level closest to `self`: itself when offered, else the
    /// next weaker one (asking for less is the cheaper surprise), else the
    /// weakest stronger one. `None` when `supported` is empty.
    pub fn nearest(self, supported: &[Self]) -> Option<Self> {
        supported
            .iter()
            .copied()
            .filter(|level| *level <= self)
            .max()
            .or_else(|| {
                supported
                    .iter()
                    .copied()
                    .filter(|level| *level > self)
                    .min()
            })
    }
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// How much reasoning summary text to request alongside reasoning. Summaries
/// cost generation time and only matter when something displays them, so
/// headless runs can ask for none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReasoningSummary {
    /// Let the provider choose a summary style.
    #[default]
    Auto,
    /// Request short summaries.
    Concise,
    /// Request detailed summaries.
    Detailed,
    /// Do not request summaries; the wire field is omitted.
    None,
}

impl ReasoningSummary {
    /// Stable configuration spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
            Self::None => "none",
        }
    }

    /// Wire value for the Responses `reasoning.summary` field; `None` omits it.
    pub const fn wire_value(self) -> Option<&'static str> {
        match self {
            Self::None => Option::None,
            other => Some(other.as_str()),
        }
    }
}

impl fmt::Display for ReasoningSummary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for ReasoningSummary {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "concise" => Ok(Self::Concise),
            "detailed" => Ok(Self::Detailed),
            "none" | "off" => Ok(Self::None),
            _ => Err(format!(
                "invalid reasoning summary `{value}` (expected auto, concise, detailed, or none)"
            )),
        }
    }
}

impl Serialize for ReasoningSummary {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ReasoningSummary {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

/// Provider-neutral control over model reasoning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReasoningPolicy {
    /// Preserve the provider/model default behavior.
    #[default]
    Auto,
    /// Do not request extended reasoning.
    Off,
    /// Request a portable effort level.
    Effort(ReasoningEffort),
}

impl ReasoningPolicy {
    /// Stable configuration and CLI spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Effort(effort) => effort.as_str(),
        }
    }

    /// Fit this policy to the levels a model offers (see
    /// [`crate::Provider::reasoning_efforts`]). `None` means unknown and
    /// leaves the policy unchanged; an effort snaps to the nearest offered
    /// level, and a model with no adjustable effort falls back to its own
    /// default (`Auto`) rather than failing every request.
    pub fn fit(self, supported: Option<&[ReasoningEffort]>) -> Self {
        match (self, supported) {
            (Self::Effort(effort), Some(supported)) => {
                effort.nearest(supported).map_or(Self::Auto, Self::Effort)
            }
            _ => self,
        }
    }
}

impl fmt::Display for ReasoningPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for ReasoningPolicy {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" | "none" => Ok(Self::Off),
            other => ReasoningEffort::parse(other).map(Self::Effort).ok_or_else(|| {
                format!(
                    "invalid reasoning effort `{value}` (expected auto, off, minimal, low, medium, high, xhigh, or max)"
                )
            }),
        }
    }
}

impl Serialize for ReasoningPolicy {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ReasoningPolicy {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer)?
            .parse()
            .map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CompletionRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolDefinition>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub reasoning: ReasoningPolicy,
    /// Reasoning summary style for Responses-style providers.
    pub reasoning_summary: ReasoningSummary,
    /// Stable per-conversation identifier forwarded to providers that scope
    /// usage by conversation (currently OpenCode Go's `x-opencode-session`
    /// header). `None` for ephemeral runs or providers that ignore it. A
    /// plain string keeps `llm` independent of the session crate.
    pub session_id: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cached_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    pub cost: Option<f64>,
}

/// Current subscription allowance reported by a provider. This is distinct
/// from [`Usage`], which describes tokens consumed by one model request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubscriptionUsage {
    /// Provider plan name when the endpoint exposes one (for example `plus`).
    pub plan: Option<String>,
    /// Independently resetting allowance windows, in provider display order.
    pub windows: Vec<SubscriptionUsageWindow>,
}

/// One rolling subscription allowance window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubscriptionUsageWindow {
    /// Human-readable window name, such as `rolling`, `weekly`, or `5 hours`.
    pub label: String,
    /// Percentage of the allowance consumed. Providers currently report whole
    /// percentages; `u16` avoids silently wrapping unexpected values over 255.
    pub used_percent: u16,
    /// Provider status when available (OpenCode Go reports `ok`).
    pub status: Option<String>,
    /// Absolute reset time. Kept as provider text because OpenCode returns
    /// RFC 3339 while Codex returns Unix seconds.
    pub resets_at: Option<String>,
    /// Relative reset duration when the provider reports it.
    pub resets_after_seconds: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    TextDelta(String),
    ReasoningDelta(String),
    /// Opaque continuation state returned by a provider (for example Codex
    /// encrypted reasoning). Frontends deliberately never render this.
    OpaqueState {
        provider: String,
        data: Value,
    },
    ToolCallComplete(ToolCall),
    Done {
        stop_reason: Option<String>,
        usage: Option<Usage>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub name: Option<String>,
    pub context_length: Option<u64>,
}

impl Message {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: vec![Content::Text(text.into())],
        }
    }

    pub fn assistant(content: Vec<Content>) -> Self {
        Self {
            role: Role::Assistant,
            content,
        }
    }

    pub fn tool_result(
        call_id: impl Into<String>,
        content: impl Into<String>,
        is_error: bool,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: vec![Content::ToolResult {
                tool_call_id: call_id.into(),
                content: content.into(),
                is_error,
            }],
        }
    }
}

/// Replace every image with text so a text-only model can take the history.
///
/// Runs per request and never mutates stored history, so switching back to a
/// vision model still sees the real image. A vision-model description is used
/// when present; otherwise a short placeholder.
pub fn downgrade_images(messages: &[Message]) -> Vec<Message> {
    let stand_in = |image: &ImageData| match &image.description {
        Some(text) => format!("<image>\n{text}\n</image>"),
        None => "(image omitted: model does not support images)".to_owned(),
    };
    messages
        .iter()
        .map(|message| {
            let mut content: Vec<Content> = Vec::with_capacity(message.content.len());
            for item in &message.content {
                match item {
                    // Tool messages only carry text on the wire, so the
                    // stand-in joins the result it belongs to.
                    Content::Image(image) if message.role == Role::Tool => {
                        if let Some(Content::ToolResult { content: text, .. }) = content.last_mut()
                        {
                            text.push('\n');
                            text.push_str(&stand_in(image));
                        }
                    }
                    Content::Image(image) => content.push(Content::Text(stand_in(image))),
                    other => content.push(other.clone()),
                }
            }
            Message {
                role: message.role.clone(),
                content,
            }
        })
        .collect()
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn downgrade_uses_description_or_placeholder() {
        let image = |description: Option<&str>| {
            Content::Image(ImageData {
                media_type: "image/png".into(),
                data: "AAAA".into(),
                description: description.map(str::to_owned),
            })
        };
        let messages = vec![Message {
            role: Role::User,
            content: vec![image(Some("a cat")), image(None)],
        }];
        let out = downgrade_images(&messages);
        assert_eq!(
            out[0].content,
            vec![
                Content::Text("<image>\na cat\n</image>".into()),
                Content::Text("(image omitted: model does not support images)".into())
            ]
        );
        assert!(matches!(messages[0].content[0], Content::Image(_)));
    }
}

#[cfg(test)]
mod reasoning_tests {
    use super::*;

    #[test]
    fn spellings_round_trip_and_keep_legacy_aliases() {
        for effort in ReasoningEffort::ALL {
            let policy = ReasoningPolicy::Effort(effort);
            assert_eq!(policy.to_string().parse::<ReasoningPolicy>(), Ok(policy));
        }
        // `maximum` was the canonical spelling before `xhigh` existed, so
        // saved configs and sessions keep parsing.
        assert_eq!(
            "maximum".parse::<ReasoningPolicy>(),
            Ok(ReasoningPolicy::Effort(ReasoningEffort::Maximum))
        );
        assert_eq!(
            "XHigh".parse::<ReasoningPolicy>(),
            Ok(ReasoningPolicy::Effort(ReasoningEffort::ExtraHigh))
        );
        assert_eq!("none".parse::<ReasoningPolicy>(), Ok(ReasoningPolicy::Off));
        assert!("extreme".parse::<ReasoningPolicy>().is_err());
    }

    #[test]
    fn catalogue_levels_parse_sorted_without_none() {
        assert_eq!(
            ReasoningEffort::parse_levels(&["max", "none", "high", "max", "bogus"]),
            [ReasoningEffort::High, ReasoningEffort::Maximum]
        );
    }

    #[test]
    fn explicit_no_effort_lists_are_not_missing_metadata() {
        assert_eq!(ReasoningEffort::parse_listed::<&str>(None), None);
        assert_eq!(ReasoningEffort::parse_listed::<&str>(Some(&[])), None);
        assert_eq!(ReasoningEffort::parse_listed(Some(&["none"])), Some(vec![]));
        assert_eq!(
            ReasoningEffort::parse_listed(Some(&["none", "high"])),
            Some(vec![ReasoningEffort::High])
        );
    }

    #[test]
    fn fit_snaps_weaker_first_and_drops_unsupported_effort() {
        use ReasoningEffort::*;
        let pro = [High, Maximum];
        let fit =
            |effort, levels: &[ReasoningEffort]| ReasoningPolicy::Effort(effort).fit(Some(levels));
        assert_eq!(fit(Maximum, &pro), ReasoningPolicy::Effort(Maximum));
        assert_eq!(fit(ExtraHigh, &pro), ReasoningPolicy::Effort(High));
        // Nothing weaker is offered, so the weakest stronger level.
        assert_eq!(fit(Low, &pro), ReasoningPolicy::Effort(High));
        assert_eq!(fit(High, &[]), ReasoningPolicy::Auto);
        // Unknown capabilities and non-effort policies pass through.
        assert_eq!(
            ReasoningPolicy::Effort(Minimal).fit(None),
            ReasoningPolicy::Effort(Minimal)
        );
        assert_eq!(ReasoningPolicy::Off.fit(Some(&pro)), ReasoningPolicy::Off);
    }
}

#[cfg(test)]
mod image_wire_tests {
    use super::*;
    use crate::dialects::{anthropic, openai_chat, openai_responses};
    use serde_json::json;

    fn message() -> Vec<Message> {
        vec![Message {
            role: Role::User,
            content: vec![
                Content::Text("what is this".into()),
                Content::Image(ImageData {
                    media_type: "image/png".into(),
                    data: "AAAA".into(),
                    description: None,
                }),
            ],
        }]
    }

    #[test]
    fn anthropic_uses_base64_source_blocks() {
        let wire = anthropic::convert_messages(&message());
        assert_eq!(
            wire[0]["content"][1],
            json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}})
        );
    }

    #[test]
    fn chat_completions_uses_image_url_data_urls() {
        let wire = openai_chat::convert_messages(&message());
        assert_eq!(wire[0]["content"][0]["type"], "text");
        assert_eq!(
            wire[0]["content"][1],
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})
        );
    }

    #[test]
    fn responses_uses_input_image() {
        let wire = openai_responses::convert_input(&message());
        assert_eq!(wire.len(), 1);
        assert_eq!(
            wire[0]["content"][1],
            json!({"type": "input_image", "image_url": "data:image/png;base64,AAAA"})
        );
    }

    fn tool_messages() -> Vec<Message> {
        vec![
            Message::assistant(vec![Content::ToolCall(ToolCall {
                id: "c1".into(),
                name: "read".into(),
                arguments: json!({}),
            })]),
            Message {
                role: Role::Tool,
                content: vec![
                    Content::ToolResult {
                        tool_call_id: "c1".into(),
                        content: "Read image".into(),
                        is_error: false,
                    },
                    Content::Image(ImageData {
                        media_type: "image/png".into(),
                        data: "AAAA".into(),
                        description: None,
                    }),
                ],
            },
        ]
    }

    #[test]
    fn anthropic_nests_tool_images_in_the_result() {
        let wire = anthropic::convert_messages(&tool_messages());
        let result = &wire[1]["content"][0];
        assert_eq!(result["content"][0]["text"], "Read image");
        assert_eq!(result["content"][1]["type"], "image");
    }

    #[test]
    fn responses_puts_tool_images_in_the_output_array() {
        let wire = openai_responses::convert_input(&tool_messages());
        let output = &wire.last().unwrap()["output"];
        assert_eq!(
            output[0],
            json!({"type": "input_text", "text": "Read image"})
        );
        assert_eq!(output[1]["type"], "input_image");
    }

    #[test]
    fn chat_sends_tool_images_in_a_following_user_message() {
        let wire = openai_chat::convert_messages(&tool_messages());
        assert_eq!(wire[1]["role"], "tool");
        assert_eq!(wire[1]["content"], "Read image");
        assert_eq!(wire[2]["role"], "user");
        assert_eq!(wire[2]["content"][1]["type"], "image_url");
    }

    #[test]
    fn downgrade_folds_tool_images_into_the_result_text() {
        let out = downgrade_images(&tool_messages());
        match &out[1].content[..] {
            [Content::ToolResult { content, .. }] => {
                assert!(content.starts_with("Read image\n(image omitted"))
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn anthropic_moves_error_result_images_after_the_results() {
        let mut messages = tool_messages();
        if let Content::ToolResult { is_error, .. } = &mut messages[1].content[0] {
            *is_error = true;
        }
        let wire = anthropic::convert_messages(&messages);
        let blocks = wire[1]["content"].as_array().unwrap();
        assert_eq!(blocks[0]["type"], "tool_result");
        // The error result itself stays text; the image follows it.
        assert!(blocks[0]["content"].is_string());
        assert_eq!(blocks.last().unwrap()["type"], "image");
    }
}
