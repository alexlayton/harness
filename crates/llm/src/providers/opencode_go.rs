use crate::dialects::anthropic::AnthropicMessagesClient;
use crate::dialects::openai_chat::{ChatReasoningFormat, OpenAiChatClient};
use crate::dialects::openai_responses::OpenAiResponsesClient;
use crate::http::HttpClient;
use crate::{
    CompletionRequest, EventStream, LlmError, ModelInfo, Provider, ReasoningEffort,
    ReasoningPolicy, SubscriptionUsage, SubscriptionUsageWindow,
};
use reqwest::header::{HeaderMap, HeaderValue};
use serde::Deserialize;

pub const BASE_URL: &str = "https://opencode.ai/zen/go/v1";

/// Name for the static client-identity header sent on every OpenCode Go
/// request. This identifies the harness build (User-Agent semantics); the
/// per-conversation `x-opencode-session` id is request-scoped instead.
pub const USER_AGENT: &str = concat!("harness/", env!("CARGO_PKG_VERSION"));

/// Per-conversation session header expected by the OpenCode Go backend.
const SESSION_HEADER: &str = "x-opencode-session";

pub const RESPONSES_MODELS: &[&str] = &[
    "gpt-5.6-luna",
    "grok-4.6",
    "muse-spark-1.3-contributor",
    "muse-spark-1.2-contributor",
];
pub const MESSAGES_MODELS: &[&str] = &[
    "minimax-m3",
    "minimax-m2.7",
    "minimax-m2.5",
    "qwen3.8-max",
    "qwen3.7-max",
    "qwen3.7-plus",
    "qwen3.6-plus",
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Responses,
    Messages,
    Chat,
}

pub fn dialect_for_model(model: &str) -> Dialect {
    if RESPONSES_MODELS.contains(&model) {
        Dialect::Responses
    } else if MESSAGES_MODELS.contains(&model) {
        Dialect::Messages
    } else {
        // Unknown/new Go models are most likely added to the OpenAI-compatible
        // endpoint, so Chat is the safe forward-compatible fallback.
        Dialect::Chat
    }
}

#[derive(Clone)]
pub struct OpenCodeGoProvider {
    pub chat: OpenAiChatClient,
    usage: HttpClient,
}

impl OpenCodeGoProvider {
    pub fn new(api_key: impl Into<String>) -> Self {
        let api_key = api_key.into();

        // Static client identity only (User-Agent semantics): the same for
        // every conversation. The per-conversation id goes on each request
        // via `session_headers` instead, so one provider can serve parent
        // and subagent conversations concurrently without shared state.
        Self {
            chat: OpenAiChatClient::with_headers(BASE_URL, api_key.clone(), base_headers()),
            usage: HttpClient::with_headers(BASE_URL, api_key, base_headers()),
        }
    }
}

/// Static client-identity headers sent on every OpenCode Go request.
fn base_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        reqwest::header::USER_AGENT,
        HeaderValue::from_static(USER_AGENT),
    );
    headers
}

/// Extra headers for one request: the static client identity plus the
/// stable per-conversation id when the caller knows it. `None` (ephemeral
/// runs) sends no session header rather than a placeholder.
fn session_headers(session_id: Option<&str>) -> HeaderMap {
    let mut headers = base_headers();
    if let Some(session_id) = session_id
        && !session_id.is_empty()
        && let Ok(value) = HeaderValue::from_str(session_id)
    {
        headers.insert(SESSION_HEADER, value);
    }
    headers
}

#[async_trait::async_trait]
impl Provider for OpenCodeGoProvider {
    fn name(&self) -> &str {
        "opencode-go"
    }

    /// Unlisted models are treated as text-only rather than risking a
    /// provider error on an image.
    fn supports_images(&self, model: &str) -> bool {
        crate::catalog::model_accepts_images(crate::catalog::OPENCODE_GO, model).unwrap_or(false)
    }

    async fn stream(&self, req: &CompletionRequest) -> Result<EventStream, LlmError> {
        let dialect = dialect_for_model(&req.model);
        let chat_reasoning = match (req.reasoning, dialect) {
            (ReasoningPolicy::Effort(effort), Dialect::Chat) => {
                let listed = crate::catalog::remote_model(crate::catalog::OPENCODE_GO, &req.model)
                    .map(|model| model.efforts);
                ChatReasoningFormat::ReasoningEffort(chat_reasoning_effort(
                    &req.model,
                    effort,
                    listed.as_deref(),
                )?)
            }
            (ReasoningPolicy::Effort(_), Dialect::Messages) => {
                return Err(LlmError::Parse(format!(
                    "OpenCode Go model `{}` does not expose portable reasoning effort on its Messages endpoint; use `auto` or `off`",
                    req.model
                )));
            }
            _ => ChatReasoningFormat::None,
        };
        // Per-request clients carrying the conversation id as a header, so
        // parallel turns from different sessions never share an id. Cheap:
        // the underlying reqwest client is Arc-backed; only the small
        // header map is rebuilt.
        let headers = session_headers(req.session_id.as_deref());
        let access = self.usage.api_key.clone();
        let api_key = access.clone();
        match dialect {
            Dialect::Responses => {
                OpenAiResponsesClient::with_headers(BASE_URL, api_key.clone(), headers.clone())
                    .stream(req)
                    .await
            }
            Dialect::Messages => {
                AnthropicMessagesClient::with_headers(BASE_URL, api_key.clone(), headers.clone())
                    .stream(req)
                    .await
            }
            Dialect::Chat => {
                OpenAiChatClient::with_headers(BASE_URL, api_key, headers)
                    .with_reasoning_format(chat_reasoning)
                    .stream(req)
                    .await
            }
        }
        .map_err(|error| error.redacted(&access))
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
        self.chat
            .list_models()
            .await
            .map_err(|error| error.redacted(&self.usage.api_key))
    }

    async fn subscription_usage(&self) -> Result<Option<SubscriptionUsage>, LlmError> {
        let response = self
            .usage
            .get("/usage")
            .await
            .map_err(|error| error.redacted(&self.usage.api_key))?;
        let body =
            crate::http::read_bounded_text(response, crate::http::MAX_METADATA_BODY_BYTES).await?;
        parse_usage_body(&body)
            .map(Some)
            .map_err(|error| error.redacted(&self.usage.api_key))
    }
}

/// Chat-completions `reasoning_effort` spellings, weakest first.
const CHAT_EFFORTS: &[&str] = &["minimal", "low", "medium", "high", "xhigh", "max"];

/// Resolve a portable effort to a `reasoning_effort` value the model lists in
/// the models.dev catalogue, as OpenCode does for Go's OpenAI-compatible
/// models. Levels differ per model (DeepSeek V4 Pro takes only `high`/`max`),
/// so this picks the nearest listed level, preferring weaker on a miss, rather
/// than sending a value the backend rejects. Models the catalogue lists no
/// efforts for are refused, since guessing would also fail upstream.
fn chat_reasoning_effort(
    model: &str,
    effort: ReasoningEffort,
    listed: Option<&[String]>,
) -> Result<&'static str, LlmError> {
    let wanted = match effort {
        ReasoningEffort::Minimal => 0,
        ReasoningEffort::Low => 1,
        ReasoningEffort::Medium => 2,
        ReasoningEffort::High => 3,
        ReasoningEffort::Maximum => 5,
    };
    let listed = listed.unwrap_or_default();
    let available = |index: &usize| listed.iter().any(|value| value == CHAT_EFFORTS[*index]);
    (0..=wanted)
        .rev()
        .find(available)
        .or_else(|| (wanted + 1..CHAT_EFFORTS.len()).find(available))
        .map(|index| CHAT_EFFORTS[index])
        .ok_or_else(|| {
            LlmError::Parse(format!(
                "OpenCode Go model `{model}` lists no adjustable reasoning effort; use `auto` or `off`"
            ))
        })
}

#[derive(Debug, Deserialize)]
struct UsageResponse {
    usage: UsageWindows,
}

#[derive(Debug, Deserialize)]
struct UsageWindows {
    rolling: UsageWindow,
    weekly: UsageWindow,
    monthly: UsageWindow,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct UsageWindow {
    status: String,
    percent: u16,
    resets_at: Option<String>,
}

fn parse_usage_body(body: &str) -> Result<SubscriptionUsage, LlmError> {
    let response: UsageResponse = serde_json::from_str(body)
        .map_err(|error| LlmError::Parse(format!("invalid OpenCode Go usage response: {error}")))?;
    let UsageWindows {
        rolling,
        weekly,
        monthly,
    } = response.usage;
    Ok(SubscriptionUsage {
        plan: Some("Go".into()),
        windows: [
            ("rolling", rolling),
            ("weekly", weekly),
            ("monthly", monthly),
        ]
        .into_iter()
        .map(|(label, window)| SubscriptionUsageWindow {
            label: label.into(),
            used_percent: window.percent,
            status: Some(window.status),
            resets_at: window.resets_at,
            resets_after_seconds: None,
        })
        .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_header_scopes_requests_to_the_conversation() {
        // The static identity rides every request; the conversation id only
        // when the caller knows it (ephemeral runs send no placeholder).
        let scoped = session_headers(Some("01933f2e-uuid"));
        assert_eq!(scoped.get(SESSION_HEADER).unwrap(), "01933f2e-uuid");
        assert_eq!(scoped.get(reqwest::header::USER_AGENT).unwrap(), USER_AGENT);

        let ephemeral = session_headers(None);
        assert!(ephemeral.get(SESSION_HEADER).is_none());
        assert_eq!(
            ephemeral.get(reqwest::header::USER_AGENT).unwrap(),
            USER_AGENT
        );
    }

    #[test]
    fn routes_every_documented_model_and_falls_back() {
        for model in RESPONSES_MODELS {
            assert_eq!(dialect_for_model(model), Dialect::Responses);
        }
        assert_eq!(
            dialect_for_model("muse-spark-1.3-contributor"),
            Dialect::Responses
        );
        for model in MESSAGES_MODELS {
            assert_eq!(dialect_for_model(model), Dialect::Messages);
        }
        // Models without an explicit wire-format entry use the safe Chat
        // fallback, including formerly documented Chat-only catalogue items.
        assert_eq!(dialect_for_model("grok-4.5"), Dialect::Chat);
        assert_eq!(dialect_for_model("new-model"), Dialect::Chat);
    }

    #[test]
    fn chat_effort_snaps_to_the_models_listed_levels() {
        let levels = |values: &[&str]| values.iter().map(|v| v.to_string()).collect::<Vec<_>>();
        let pro = levels(&["high", "max"]);
        let flash = levels(&["low", "high", "max"]);
        let resolve = |effort, listed: &[String]| {
            chat_reasoning_effort("deepseek-v4-pro", effort, Some(listed)).unwrap()
        };

        assert_eq!(resolve(ReasoningEffort::Maximum, &pro), "max");
        assert_eq!(resolve(ReasoningEffort::High, &pro), "high");
        // Nothing at or below `low` is listed, so the weakest listed level.
        assert_eq!(resolve(ReasoningEffort::Low, &pro), "high");
        assert_eq!(resolve(ReasoningEffort::Medium, &flash), "low");
        assert_eq!(resolve(ReasoningEffort::Minimal, &flash), "low");
        // `xhigh`-only models still get their strongest level for maximum.
        assert_eq!(
            resolve(ReasoningEffort::Maximum, &levels(&["low", "xhigh"])),
            "xhigh"
        );

        assert!(chat_reasoning_effort("mimo", ReasoningEffort::High, Some(&[])).is_err());
        assert!(chat_reasoning_effort("unknown", ReasoningEffort::High, None).is_err());
    }

    #[test]
    fn parses_all_subscription_windows() {
        let usage = parse_usage_body(
            r#"{
                "usage": {
                    "rolling": {"status":"ok","percent":0,"resetsAt":"2026-08-25T14:48:50.201Z"},
                    "weekly": {"status":"ok","percent":12,"resetsAt":"2026-08-31T00:00:00.201Z"},
                    "monthly": {"status":"limited","percent":54,"resetsAt":"2026-09-14T10:36:14.201Z"}
                }
            }"#,
        )
        .unwrap();

        assert_eq!(usage.plan.as_deref(), Some("Go"));
        assert_eq!(usage.windows.len(), 3);
        assert_eq!(usage.windows[0].label, "rolling");
        assert_eq!(usage.windows[1].used_percent, 12);
        assert_eq!(usage.windows[2].status.as_deref(), Some("limited"));
        assert_eq!(
            usage.windows[2].resets_at.as_deref(),
            Some("2026-09-14T10:36:14.201Z")
        );
    }

    #[test]
    fn rejects_incomplete_subscription_usage() {
        let error = parse_usage_body(r#"{"usage":{"rolling":{}}}"#).unwrap_err();
        assert!(error.to_string().contains("OpenCode Go usage response"));
    }
}
