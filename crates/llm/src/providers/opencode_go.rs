use crate::dialects::anthropic::AnthropicMessagesClient;
use crate::dialects::openai_chat::{ChatReasoningFormat, OpenAiChatClient};
use crate::dialects::openai_responses::OpenAiResponsesClient;
use crate::http::HttpClient;
use crate::provider::fit_reasoning;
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

    fn reasoning_efforts(&self, model: &str) -> Option<Vec<ReasoningEffort>> {
        let listed = crate::catalog::remote_model(crate::catalog::OPENCODE_GO, model)
            .map(|remote| remote.efforts);
        efforts_for(dialect_for_model(model), listed.as_deref())
    }

    async fn stream(&self, req: &CompletionRequest) -> Result<EventStream, LlmError> {
        let dialect = dialect_for_model(&req.model);
        let req = fit_reasoning(req, self.reasoning_efforts(&req.model).as_deref());
        let req = req.as_ref();
        let chat_reasoning = match req.reasoning {
            ReasoningPolicy::Effort(effort) => {
                ChatReasoningFormat::ReasoningEffort(effort.as_str())
            }
            ReasoningPolicy::Auto | ReasoningPolicy::Off => ChatReasoningFormat::None,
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

/// Effort levels a Go model offers, from its models.dev `effort` list, as
/// OpenCode does: levels differ per model (DeepSeek V4 Pro takes only
/// `high`/`max`), and Chat models take them as a top-level
/// `reasoning_effort`. Messages models get no portable effort here, and an
/// Chat model without catalogue levels gets none rather than a guess the backend
/// would reject; a Responses model without them passes every level through.
fn efforts_for(dialect: Dialect, listed: Option<&[String]>) -> Option<Vec<ReasoningEffort>> {
    let listed = ReasoningEffort::parse_listed(listed);
    match dialect {
        Dialect::Messages => Some(Vec::new()),
        Dialect::Chat => Some(listed.unwrap_or_default()),
        Dialect::Responses => listed,
    }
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
    fn efforts_come_from_the_catalogue_per_dialect() {
        use ReasoningEffort::*;
        let listed = |values: &[&str]| values.iter().map(|v| v.to_string()).collect::<Vec<_>>();
        assert_eq!(
            efforts_for(Dialect::Chat, Some(&listed(&["high", "max"]))),
            Some(vec![High, Maximum])
        );
        assert_eq!(
            efforts_for(
                Dialect::Responses,
                Some(&listed(&["none", "low", "xhigh", "max"]))
            ),
            Some(vec![Low, ExtraHigh, Maximum])
        );
        assert_eq!(efforts_for(Dialect::Chat, Some(&[])), Some(vec![]));
        assert_eq!(efforts_for(Dialect::Chat, None), Some(vec![]));
        assert_eq!(efforts_for(Dialect::Responses, None), None);
        assert_eq!(efforts_for(Dialect::Responses, Some(&[])), None);
        assert_eq!(
            efforts_for(Dialect::Responses, Some(&listed(&["none"]))),
            Some(vec![])
        );
        assert_eq!(
            efforts_for(Dialect::Messages, Some(&listed(&["low", "xhigh"]))),
            Some(vec![])
        );
    }

    #[test]
    fn fitted_deepseek_request_sends_its_own_level() {
        let mut req = CompletionRequest {
            model: "deepseek-v4-pro".into(),
            system: None,
            messages: vec![],
            tools: vec![],
            max_tokens: None,
            temperature: None,
            reasoning: ReasoningPolicy::Effort(ReasoningEffort::Low),
            session_id: None,
            reasoning_summary: Default::default(),
        };
        let supported = [ReasoningEffort::High, ReasoningEffort::Maximum];
        assert_eq!(
            fit_reasoning(&req, Some(&supported)).reasoning,
            ReasoningPolicy::Effort(ReasoningEffort::High)
        );
        req.reasoning = ReasoningPolicy::Effort(ReasoningEffort::Maximum);
        assert!(matches!(
            fit_reasoning(&req, Some(&supported)),
            std::borrow::Cow::Borrowed(_)
        ));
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
