//! GitHub Copilot provider.
//!
//! Copilot exposes several request dialects behind one token and a
//! credential-specific proxy endpoint.  This module deliberately owns the
//! routing/catalog/header policy instead of changing the existing providers.

use crate::dialects::anthropic::{AnthropicMessagesClient, ThinkingRequest};
use crate::dialects::openai_chat::OpenAiChatClient;
use crate::dialects::openai_responses::OpenAiResponsesClient;
use crate::provider::fit_reasoning;
use crate::{
    CompletionRequest, EventStream, LlmError, Message, ModelInfo, Provider, ReasoningEffort,
    ReasoningPolicy, Role,
};
use auth::{
    COPILOT_EDITOR_PLUGIN_VERSION, COPILOT_EDITOR_VERSION, COPILOT_INTEGRATION_ID,
    COPILOT_USER_AGENT, CopilotAuth, CopilotModelThinking,
};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

pub const PROVIDER_NAME: &str = "github-copilot";

/// Request dialect selected by the static Copilot catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    AnthropicMessages,
    OpenAiChatCompletions,
    OpenAiResponses,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopilotModel {
    pub id: &'static str,
    pub name: &'static str,
    pub dialect: Dialect,
    pub context_length: u64,
    pub reasoning_supported: bool,
    pub max_tokens: u32,
}

/// Static routing metadata; the remote policy endpoint tells us which IDs an
/// account can use, but not which wire dialect or limits belong to each model.
pub const COPILOT_MODELS: &[CopilotModel] = &[
    CopilotModel {
        id: "claude-haiku-4.5",
        name: "Claude Haiku 4.5",
        dialect: Dialect::AnthropicMessages,
        context_length: 200_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "claude-opus-4.5",
        name: "Claude Opus 4.5",
        dialect: Dialect::AnthropicMessages,
        context_length: 200_000,
        reasoning_supported: true,
        max_tokens: 32_000,
    },
    CopilotModel {
        id: "claude-opus-4.6",
        name: "Claude Opus 4.6",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 32_000,
    },
    CopilotModel {
        id: "claude-opus-4.7",
        name: "Claude Opus 4.7",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 32_000,
    },
    CopilotModel {
        id: "claude-opus-4.8",
        name: "Claude Opus 4.8",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "claude-opus-5",
        name: "Claude Opus 5",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "claude-opus-5.5",
        name: "Claude Opus 5.5",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "claude-opus-5.6",
        name: "Claude Opus 5.6",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "claude-sonnet-4",
        name: "Claude Sonnet 4",
        dialect: Dialect::AnthropicMessages,
        context_length: 216_000,
        reasoning_supported: true,
        max_tokens: 16_000,
    },
    CopilotModel {
        id: "claude-sonnet-4.5",
        name: "Claude Sonnet 4.5",
        dialect: Dialect::AnthropicMessages,
        context_length: 200_000,
        reasoning_supported: true,
        max_tokens: 32_000,
    },
    CopilotModel {
        id: "claude-sonnet-4.6",
        name: "Claude Sonnet 4.6",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 32_000,
    },
    CopilotModel {
        id: "claude-sonnet-5",
        name: "Claude Sonnet 5",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "claude-sonnet-5.6",
        name: "Claude Sonnet 5.6",
        dialect: Dialect::AnthropicMessages,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "claude-fable-5",
        name: "Claude Fable 5",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "claude-fable-5.1",
        name: "Claude Fable 5.1",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gemini-3.1-pro-preview",
        name: "Gemini 3.1 Pro Preview",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "gemini-3.5-flash",
        name: "Gemini 3.5 Flash",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 200_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "gemini-3.6-flash",
        name: "Gemini 3.6 Flash",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "gemini-3.7-flash",
        name: "Gemini 3.7 Flash",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "gemini-3.8-flash",
        name: "Gemini 3.8 Flash",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "gpt-4.1",
        name: "GPT-4.1",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 128_000,
        reasoning_supported: false,
        max_tokens: 16_384,
    },
    CopilotModel {
        id: "kimi-k2.7-code",
        name: "Kimi K2.7 Code",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 256_000,
        reasoning_supported: true,
        max_tokens: 32_000,
    },
    CopilotModel {
        id: "kimi-k3",
        name: "Kimi K3",
        dialect: Dialect::OpenAiChatCompletions,
        context_length: 1_048_576,
        reasoning_supported: true,
        max_tokens: 131_072,
    },
    CopilotModel {
        id: "gpt-5-mini",
        name: "GPT-5 Mini",
        dialect: Dialect::OpenAiResponses,
        context_length: 264_000,
        reasoning_supported: true,
        max_tokens: 64_000,
    },
    CopilotModel {
        id: "gpt-5.2",
        name: "GPT-5.2",
        dialect: Dialect::OpenAiResponses,
        context_length: 400_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.2-codex",
        name: "GPT-5.2 Codex",
        dialect: Dialect::OpenAiResponses,
        context_length: 400_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.3-codex",
        name: "GPT-5.3 Codex",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.4",
        name: "GPT-5.4",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.4-mini",
        name: "GPT-5.4 mini",
        dialect: Dialect::OpenAiResponses,
        context_length: 400_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.4-nano",
        name: "GPT-5.4 nano",
        dialect: Dialect::OpenAiResponses,
        context_length: 400_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.5",
        name: "GPT-5.5",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_000_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.6-luna",
        name: "GPT-5.6 Luna",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_050_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.6-sol",
        name: "GPT-5.6 Sol",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_050_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-5.6-terra",
        name: "GPT-5.6 Terra",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_050_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-6-astra",
        name: "GPT-6 Astra",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_050_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-6-luna",
        name: "GPT-6 Luna",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_050_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-6-sol",
        name: "GPT-6 Sol",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_050_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "gpt-6.1-sol",
        name: "GPT-6.1 Sol",
        dialect: Dialect::OpenAiResponses,
        context_length: 1_050_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "grok-4.5",
        name: "Grok 4.5",
        dialect: Dialect::OpenAiResponses,
        context_length: 500_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "grok-4.6",
        name: "Grok 4.6",
        dialect: Dialect::OpenAiResponses,
        context_length: 500_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "grok-4.7",
        name: "Grok 4.7",
        dialect: Dialect::OpenAiResponses,
        context_length: 500_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "mai-code-1-flash-picker",
        name: "MAI-Code-1-Flash",
        dialect: Dialect::OpenAiResponses,
        context_length: 256_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
    CopilotModel {
        id: "mai-code-1.1-flash",
        name: "MAI-Code-1.1-Flash",
        dialect: Dialect::OpenAiResponses,
        context_length: 256_000,
        reasoning_supported: true,
        max_tokens: 128_000,
    },
];

pub fn model_metadata(model: &str) -> Option<&'static CopilotModel> {
    COPILOT_MODELS.iter().find(|entry| entry.id == model)
}

/// Routing facts needed to send a request, from the static table or, for ids
/// newer than this build, the cached models.dev catalogue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelRoute {
    pub dialect: Dialect,
    pub context_length: u64,
    pub reasoning_supported: bool,
    pub max_tokens: u32,
}

/// Fallback limits when models.dev omits them.
const REMOTE_DEFAULT_CONTEXT: u64 = 128_000;
const REMOTE_DEFAULT_MAX_TOKENS: u32 = 32_000;

/// Resolve routing for a model id. The static table is authoritative; the
/// cached catalogue only supplies ids it does not know.
pub fn route_for_model(model: &str) -> Option<ModelRoute> {
    if let Some(entry) = model_metadata(model) {
        return Some(ModelRoute {
            dialect: entry.dialect,
            context_length: entry.context_length,
            reasoning_supported: entry.reasoning_supported,
            max_tokens: entry.max_tokens,
        });
    }
    let remote = crate::catalog::remote_model(crate::catalog::GITHUB_COPILOT, model)?;
    Some(ModelRoute {
        dialect: match remote.dialect.as_deref() {
            Some("anthropic") => Dialect::AnthropicMessages,
            Some("responses") => Dialect::OpenAiResponses,
            _ => Dialect::OpenAiChatCompletions,
        },
        context_length: remote.context_length.unwrap_or(REMOTE_DEFAULT_CONTEXT),
        reasoning_supported: remote.reasoning,
        max_tokens: remote
            .max_output
            .and_then(|tokens| u32::try_from(tokens).ok())
            .unwrap_or(REMOTE_DEFAULT_MAX_TOKENS),
    })
}

pub fn dialect_for_model(model: &str) -> Option<Dialect> {
    route_for_model(model).map(|route| route.dialect)
}

/// Opaque-state tag for signed Claude thinking blocks sent back to Copilot's
/// Messages endpoint. Distinct from the subscription provider's tag: the
/// two replay paths rewrite history differently.
const ANTHROPIC_REPLAY_TAG: &str = "github-copilot-anthropic";

/// Beta VS Code's Copilot Chat sends with budget (non-adaptive) thinking so
/// Claude can think between tool calls.
const INTERLEAVED_THINKING_BETA: &str = "interleaved-thinking-2025-05-14";

/// Claude models on Copilot that take an explicit thinking budget rather
/// than adaptive thinking, for credentials saved before `/models`
/// capabilities were recorded.
const BUDGET_THINKING_MODELS: &[&str] = &[
    "claude-haiku-4.5",
    "claude-opus-4.5",
    "claude-sonnet-4",
    "claude-sonnet-4.5",
];

/// Effort values Copilot's Messages endpoint accepts, lowest first.
const COPILOT_EFFORTS: [&str; 3] = ["low", "medium", "high"];

/// Thinking capabilities for a Messages-dialect model: what the account's
/// `/models` reported, else the static table, else the cached models.dev
/// catalogue. `None` means the model cannot be asked to think.
fn thinking_capabilities(
    model: &str,
    reported: &BTreeMap<String, CopilotModelThinking>,
) -> Option<CopilotModelThinking> {
    if let Some(reported) = reported.get(model) {
        return Some(reported.clone());
    }
    let budget = || CopilotModelThinking {
        adaptive: false,
        min_budget: Some(1_024),
        max_budget: Some(32_000),
        efforts: Vec::new(),
    };
    let adaptive = |efforts: Vec<String>| CopilotModelThinking {
        adaptive: true,
        min_budget: None,
        max_budget: None,
        efforts,
    };
    if let Some(entry) = model_metadata(model) {
        if entry.dialect != Dialect::AnthropicMessages || !entry.reasoning_supported {
            return None;
        }
        return Some(if BUDGET_THINKING_MODELS.contains(&model) {
            budget()
        } else {
            adaptive(COPILOT_EFFORTS.map(str::to_owned).to_vec())
        });
    }
    let remote = crate::catalog::remote_model(crate::catalog::GITHUB_COPILOT, model)?;
    if remote.dialect.as_deref() != Some("anthropic") || !remote.reasoning {
        return None;
    }
    if remote.budget_tokens {
        Some(budget())
    } else if !remote.efforts.is_empty() {
        Some(adaptive(
            remote
                .efforts
                .into_iter()
                .filter(|effort| COPILOT_EFFORTS.contains(&effort.as_str()))
                .collect(),
        ))
    } else {
        None
    }
}

/// Translate the portable reasoning policy into a Messages thinking request,
/// following VS Code's Copilot Chat: adaptive models get `adaptive` plus an
/// effort the model lists, budget models a token budget clamped to the
/// model's range and below `max_tokens`.
///
/// `auto` keeps each model's default: adaptive models think (as they do in
/// Copilot Chat), budget models do not, matching the subscription provider.
fn thinking_request(
    policy: ReasoningPolicy,
    capabilities: Option<&CopilotModelThinking>,
    max_tokens: u32,
) -> Result<Option<ThinkingRequest>, String> {
    let effort = match policy {
        ReasoningPolicy::Off => return Ok(None),
        ReasoningPolicy::Auto => None,
        ReasoningPolicy::Effort(effort) => Some(effort),
    };
    let Some(capabilities) = capabilities else {
        return match effort {
            None => Ok(None),
            Some(_) => {
                Err("does not support adjustable reasoning on Copilot; use `auto` or `off`".into())
            }
        };
    };
    if capabilities.adaptive {
        return Ok(Some(ThinkingRequest::Adaptive {
            effort: effort.and_then(|effort| nearest_effort(effort, &capabilities.efforts)),
        }));
    }
    let Some(effort) = effort else {
        return Ok(None);
    };
    let wanted: u32 = match effort {
        ReasoningEffort::Minimal => 1_024,
        ReasoningEffort::Low => 4_096,
        ReasoningEffort::Medium => 10_240,
        // VS Code's default `chat.anthropic.thinking.budgetTokens`.
        ReasoningEffort::High => 16_000,
        ReasoningEffort::ExtraHigh => 24_000,
        ReasoningEffort::Maximum => 32_000,
    };
    let min = capabilities.min_budget.unwrap_or(1_024);
    let max = capabilities.max_budget.unwrap_or(32_000).max(min);
    let budget = wanted.clamp(min, max).min(max_tokens.saturating_sub(1));
    if budget < min {
        return Err(format!(
            "needs max_tokens above {min} to think; raise max_tokens or use `off`"
        ));
    }
    Ok(Some(ThinkingRequest::Budget(budget)))
}

/// Effort levels a Copilot model offers. Chat models expose none and
/// Responses models the levels models.dev lists (else the levels up to
/// `xhigh` that Copilot's GPT models have long accepted). Messages models
/// return `None`: their thinking capabilities come from the account's
/// `/models` response, which [`thinking_request`] applies per request.
fn route_efforts(route: ModelRoute, listed: Option<&[String]>) -> Option<Vec<ReasoningEffort>> {
    if !route.reasoning_supported {
        return Some(Vec::new());
    }
    match route.dialect {
        Dialect::OpenAiChatCompletions => Some(Vec::new()),
        Dialect::OpenAiResponses => Some(
            ReasoningEffort::parse_listed(listed)
                .unwrap_or_else(|| ReasoningEffort::ALL[..5].to_vec()),
        ),
        Dialect::AnthropicMessages => None,
    }
}

/// The listed effort closest to `effort` (preferring lower on a miss), or
/// `None` when the model lists none so the server default applies.
fn nearest_effort(effort: ReasoningEffort, listed: &[String]) -> Option<&'static str> {
    let wanted = match effort {
        ReasoningEffort::Minimal | ReasoningEffort::Low => 0,
        ReasoningEffort::Medium => 1,
        ReasoningEffort::High | ReasoningEffort::ExtraHigh | ReasoningEffort::Maximum => 2,
    };
    let available = |index: &usize| listed.iter().any(|e| e == COPILOT_EFFORTS[*index]);
    (0..=wanted)
        .rev()
        .find(available)
        .or_else(|| (wanted + 1..COPILOT_EFFORTS.len()).find(available))
        .map(|index| COPILOT_EFFORTS[index])
}

/// Merge a dynamic account allow-list with static routing metadata.  This
/// pure helper is also useful to callers that already fetched `/models`.
pub fn models_for_available_ids<I, S>(available_ids: I) -> Vec<ModelInfo>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let available = available_ids
        .into_iter()
        .map(|id| id.as_ref().to_owned())
        .collect::<HashSet<_>>();
    let mut models: Vec<ModelInfo> = COPILOT_MODELS
        .iter()
        .filter(|model| available.contains(model.id))
        .map(|model| ModelInfo {
            id: model.id.into(),
            name: Some(model.name.into()),
            context_length: Some(model.context_length),
        })
        .collect();
    // Account-available ids newer than the static table, newest first.
    let newer = crate::catalog::remote_models(crate::catalog::GITHUB_COPILOT)
        .into_iter()
        .filter(|remote| available.contains(&remote.id) && model_metadata(&remote.id).is_none())
        .map(|remote| ModelInfo {
            name: remote.name.clone().or_else(|| Some(remote.id.clone())),
            id: remote.id,
            context_length: remote.context_length,
        });
    models.splice(0..0, newer);
    models
}

/// Pick a sensible default model for a signed-in account: the first entry,
/// in the account's own ordering, that this build also knows how to route.
/// Returns `None` when the list is empty or contains nothing from the
/// catalog, leaving the caller on the static default.  Free Copilot SKUs gate
/// most premium models behind billing even when the account's model list
/// advertises them, so prefer a model every plan can serve; other plans keep
/// the account's own order.
pub fn default_model_for(sku: Option<&str>, available_ids: &[String]) -> Option<String> {
    if is_free_sku(sku) && available_ids.iter().any(|id| id == "gpt-4.1") {
        return Some("gpt-4.1".to_owned());
    }
    available_ids
        .iter()
        .find(|&id| route_for_model(id).is_some())
        .cloned()
}

fn is_free_sku(sku: Option<&str>) -> bool {
    sku.is_some_and(|sku| sku.starts_with("free"))
}

fn usable_model_suggestions(available: &[String], sku: Option<&str>) -> Vec<String> {
    if is_free_sku(sku) && available.iter().any(|id| id == "gpt-4.1") {
        return vec!["gpt-4.1".to_owned()];
    }
    models_for_available_ids(available.iter())
        .into_iter()
        .map(|model| model.id)
        .take(3)
        .collect()
}

fn model_gate_error(
    model: &str,
    available: &[String],
    sku: Option<&str>,
    reason: &str,
) -> LlmError {
    let suggestions = usable_model_suggestions(available, sku);
    let hint = if suggestions.is_empty() {
        "run /models to list usable models".to_owned()
    } else {
        format!("try {} (run /models to list all)", suggestions.join(", "))
    };
    LlmError::Auth(format!("GitHub Copilot model `{model}` {reason}; {hint}"))
}

/// Pre-flight the requested model against the account's available list.
/// An empty list (policy endpoint unavailable, or a credential saved before
/// the field existed) defers to the server's own error.  A miss is permanent
/// for this account, so it surfaces as an actionable error instead of the
/// raw 404 the API would return.
fn entitlement_error_for(model: &str, available: &[String], sku: Option<&str>) -> Option<LlmError> {
    if available.is_empty() || available.iter().any(|id| id == model) {
        return None;
    }
    Some(model_gate_error(
        model,
        available,
        sku,
        "is not in this account's available model list",
    ))
}

/// Copilot answers plan-gated models with a bare 400 `model_not_supported`,
/// which says nothing about what to do next.  Translate it into the same
/// actionable shape as the pre-flight check.  Any other error passes through.
fn plan_gate_error(
    error: LlmError,
    model: &str,
    available: &[String],
    sku: Option<&str>,
) -> LlmError {
    if let LlmError::Http {
        status: 400,
        ref body,
        ..
    } = error
        && body.contains("model_not_supported")
    {
        return model_gate_error(model, available, sku, "is not usable on this Copilot plan");
    }
    error
}

/// Build the headers shared by Copilot's three LLM dialects.
pub fn copilot_headers(messages: &[Message]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    insert_static_header(&mut headers, "user-agent", COPILOT_USER_AGENT);
    insert_static_header(&mut headers, "editor-version", COPILOT_EDITOR_VERSION);
    insert_static_header(
        &mut headers,
        "editor-plugin-version",
        COPILOT_EDITOR_PLUGIN_VERSION,
    );
    insert_static_header(
        &mut headers,
        "copilot-integration-id",
        COPILOT_INTEGRATION_ID,
    );
    insert_static_header(&mut headers, "openai-intent", "conversation-edits");
    insert_static_header(&mut headers, "x-initiator", copilot_initiator(messages));
    headers
}

pub fn copilot_initiator(messages: &[Message]) -> &'static str {
    match messages.last().map(|message| &message.role) {
        Some(Role::User) | None => "user",
        Some(_) => "agent",
    }
}

fn insert_static_header(headers: &mut HeaderMap, name: &'static str, value: &str) {
    if let Ok(value) = HeaderValue::from_str(value) {
        headers.insert(HeaderName::from_static(name), value);
    }
}

#[derive(Clone)]
pub struct GithubCopilotProvider {
    pub auth: Arc<CopilotAuth>,
}

impl std::fmt::Debug for GithubCopilotProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GithubCopilotProvider")
            .field("auth", &self.auth)
            .finish()
    }
}

impl GithubCopilotProvider {
    pub fn new(auth: Arc<CopilotAuth>) -> Self {
        Self { auth }
    }

    pub fn from_default() -> Result<Self, auth::AuthError> {
        Ok(Self::new(Arc::new(CopilotAuth::from_default()?)))
    }
}

impl GithubCopilotProvider {
    /// One request with `credential`; the caller retries once after a 401.
    async fn stream_with(
        &self,
        req: &CompletionRequest,
        model: ModelRoute,
        credential: auth::CopilotCredential,
    ) -> Result<EventStream, LlmError> {
        let sku = auth::sku_from_proxy_token(&credential.access).map(str::to_owned);
        let sku = sku.as_deref();
        if let Some(error) = entitlement_error_for(&req.model, &credential.available_model_ids, sku)
        {
            return Err(error);
        }
        let base_url = self.auth.base_url_for(&credential);
        let mut headers = copilot_headers(&req.messages);
        let mut request = req.clone();
        if request.max_tokens.is_none() {
            request.max_tokens = Some(model.max_tokens);
        }
        if !model.reasoning_supported {
            request.reasoning = ReasoningPolicy::Off;
        }
        let access = credential.access;
        let result = match model.dialect {
            // Copilot's Anthropic-compatible endpoint is `/v1/messages`
            // (per the per-model `supported_endpoints` metadata), so the
            // Anthropic dialect client gets the base with the `/v1` prefix.
            Dialect::AnthropicMessages => {
                let capabilities = thinking_capabilities(&req.model, &credential.model_thinking);
                let thinking = thinking_request(
                    request.reasoning,
                    capabilities.as_ref(),
                    request.max_tokens.unwrap_or(model.max_tokens),
                )
                .map_err(|reason| {
                    LlmError::Parse(format!("GitHub Copilot model `{}` {reason}", req.model))
                })?;
                if matches!(thinking, Some(ThinkingRequest::Budget(_))) {
                    insert_static_header(&mut headers, "anthropic-beta", INTERLEAVED_THINKING_BETA);
                }
                let mut client = AnthropicMessagesClient::with_bearer_only_headers(
                    format!("{base_url}/v1"),
                    access.clone(),
                    headers,
                );
                // Replay only while thinking: with it off, the plain
                // conversion (no thinking blocks) is what the API expects.
                if thinking.is_some() {
                    client = client
                        .with_thinking(thinking)
                        .with_signed_replay(ANTHROPIC_REPLAY_TAG);
                }
                client.stream(&request).await
            }
            Dialect::OpenAiChatCompletions => {
                OpenAiChatClient::with_headers(base_url, access.clone(), headers)
                    .stream(&request)
                    .await
            }
            Dialect::OpenAiResponses => {
                OpenAiResponsesClient::with_headers(base_url, access.clone(), headers)
                    .stream(&request)
                    .await
            }
        };
        result
            .map_err(|error| {
                plan_gate_error(error, &req.model, &credential.available_model_ids, sku)
            })
            .map_err(|error| redact_error(error, &access))
    }
}

#[async_trait::async_trait]
impl Provider for GithubCopilotProvider {
    fn name(&self) -> &'static str {
        PROVIDER_NAME
    }

    fn supports_images(&self, model: &str) -> bool {
        crate::catalog::model_accepts_images(crate::catalog::GITHUB_COPILOT, model).unwrap_or(false)
    }

    fn reasoning_efforts(&self, model: &str) -> Option<Vec<ReasoningEffort>> {
        let route = route_for_model(model)?;
        let listed = crate::catalog::remote_model(crate::catalog::GITHUB_COPILOT, model)
            .map(|remote| remote.efforts);
        route_efforts(route, listed.as_deref())
    }

    async fn stream(&self, req: &CompletionRequest) -> Result<EventStream, LlmError> {
        let model = route_for_model(&req.model).ok_or_else(|| {
            LlmError::Parse(format!(
                "GitHub Copilot model `{}` is not in the supported model catalog",
                req.model
            ))
        })?;
        // Chat models take no effort and Responses models only the levels
        // they list; Messages models validate effort against their thinking
        // capabilities once the credential is known.
        let req = fit_reasoning(req, self.reasoning_efforts(&req.model).as_deref());
        let req = req.as_ref();
        let credential = self.auth.ensure_valid().await.map_err(auth_error)?;
        match self.stream_with(req, model, credential.clone()).await {
            // An unexpired token can still be revoked server-side. Refresh
            // once (single-flight across handles) and repeat the request.
            Err(LlmError::Http { status: 401, .. }) => {
                let credential = self
                    .auth
                    .refresh_rejected(&credential.access)
                    .await
                    .map_err(auth_error)?;
                self.stream_with(req, model, credential).await
            }
            result => result,
        }
    }

    async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
        let available = self
            .auth
            .refresh_available_model_ids()
            .await
            .map_err(auth_error)?;
        Ok(models_for_available_ids(available))
    }
}

fn auth_error(error: auth::AuthError) -> LlmError {
    LlmError::Auth(error.to_string())
}

/// Consolidated OAuth-provider redaction: delegate to the shared
/// [`LlmError::redacted`] point so every variant is covered once.
fn redact_error(error: LlmError, secret: &str) -> LlmError {
    error.redacted(secret)
}

#[cfg(test)]
mod tests {
    use super::*;
    use auth::{AuthStore, CopilotAuth};
    use tempfile::tempdir;

    fn effort(level: ReasoningEffort) -> ReasoningPolicy {
        ReasoningPolicy::Effort(level)
    }

    #[test]
    fn claude_models_have_static_thinking_capabilities() {
        let none = BTreeMap::new();
        let opus = thinking_capabilities("claude-opus-4.7", &none).unwrap();
        assert!(opus.adaptive);
        assert_eq!(opus.efforts, ["low", "medium", "high"]);
        let sonnet = thinking_capabilities("claude-sonnet-4.5", &none).unwrap();
        assert!(!sonnet.adaptive);
        assert_eq!(
            (sonnet.min_budget, sonnet.max_budget),
            (Some(1_024), Some(32_000))
        );
        // Non-Messages models never get a thinking request.
        assert_eq!(thinking_capabilities("gpt-5.4", &none), None);
        assert_eq!(thinking_capabilities("claude-fable-5", &none), None);
    }

    #[test]
    fn reported_capabilities_override_the_static_table() {
        let reported = BTreeMap::from([(
            "claude-sonnet-4.5".to_owned(),
            CopilotModelThinking {
                adaptive: true,
                efforts: vec!["high".into()],
                ..Default::default()
            },
        )]);
        assert!(
            thinking_capabilities("claude-sonnet-4.5", &reported)
                .unwrap()
                .adaptive
        );
    }

    #[test]
    fn adaptive_models_map_policy_to_listed_effort() {
        let caps = thinking_capabilities("claude-opus-4.7", &BTreeMap::new());
        let request = |policy| thinking_request(policy, caps.as_ref(), 32_000).unwrap();
        assert_eq!(request(ReasoningPolicy::Off), None);
        assert_eq!(
            request(ReasoningPolicy::Auto),
            Some(ThinkingRequest::Adaptive { effort: None })
        );
        for (level, wire) in [
            (ReasoningEffort::Minimal, "low"),
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::Maximum, "high"),
        ] {
            assert_eq!(
                request(effort(level)),
                Some(ThinkingRequest::Adaptive { effort: Some(wire) })
            );
        }
    }

    #[test]
    fn route_efforts_expose_only_what_each_endpoint_takes() {
        use ReasoningEffort::*;
        let route = |dialect, reasoning_supported| ModelRoute {
            dialect,
            context_length: 0,
            reasoning_supported,
            max_tokens: 0,
        };
        let listed = ["low", "medium", "high", "xhigh", "max"].map(String::from);
        assert_eq!(
            route_efforts(route(Dialect::OpenAiResponses, true), Some(&listed)),
            Some(vec![Low, Medium, High, ExtraHigh, Maximum])
        );
        assert_eq!(
            route_efforts(route(Dialect::OpenAiResponses, true), None),
            Some(vec![Minimal, Low, Medium, High, ExtraHigh])
        );
        assert_eq!(
            route_efforts(
                route(Dialect::OpenAiResponses, true),
                Some(&["none".into()])
            ),
            Some(vec![])
        );
        assert_eq!(
            route_efforts(route(Dialect::OpenAiChatCompletions, true), None),
            Some(vec![])
        );
        assert_eq!(
            route_efforts(route(Dialect::OpenAiResponses, false), Some(&listed)),
            Some(vec![])
        );
        assert_eq!(
            route_efforts(route(Dialect::AnthropicMessages, true), Some(&listed)),
            None
        );
    }

    #[test]
    fn nearest_effort_prefers_lower_then_higher() {
        let listed = |values: &[&str]| values.iter().map(|v| v.to_string()).collect::<Vec<_>>();
        assert_eq!(
            nearest_effort(ReasoningEffort::Medium, &listed(&["low", "high"])),
            Some("low")
        );
        assert_eq!(
            nearest_effort(ReasoningEffort::Low, &listed(&["high"])),
            Some("high")
        );
        assert_eq!(nearest_effort(ReasoningEffort::High, &[]), None);
    }

    #[test]
    fn budget_models_clamp_to_range_and_max_tokens() {
        let caps = thinking_capabilities("claude-sonnet-4.5", &BTreeMap::new());
        let request = |policy, max| thinking_request(policy, caps.as_ref(), max);
        // Auto keeps the historical no-thinking default for budget models.
        assert_eq!(request(ReasoningPolicy::Auto, 32_000), Ok(None));
        assert_eq!(
            request(effort(ReasoningEffort::Low), 32_000),
            Ok(Some(ThinkingRequest::Budget(4_096)))
        );
        assert_eq!(
            request(effort(ReasoningEffort::High), 32_000),
            Ok(Some(ThinkingRequest::Budget(16_000)))
        );
        assert_eq!(
            request(effort(ReasoningEffort::Maximum), 20_000),
            Ok(Some(ThinkingRequest::Budget(19_999)))
        );
        assert!(request(effort(ReasoningEffort::Low), 1_024).is_err());
    }

    #[test]
    fn models_without_thinking_reject_effort_but_allow_auto() {
        assert_eq!(
            thinking_request(ReasoningPolicy::Auto, None, 32_000),
            Ok(None)
        );
        assert!(thinking_request(effort(ReasoningEffort::High), None, 32_000).is_err());
    }

    #[test]
    fn every_representative_model_has_explicit_dialect() {
        assert_eq!(
            dialect_for_model("claude-sonnet-4.6"),
            Some(Dialect::AnthropicMessages)
        );
        for id in ["gpt-6-astra", "gpt-6-luna", "gpt-6-sol", "gpt-6.1-sol"] {
            assert_eq!(dialect_for_model(id), Some(Dialect::OpenAiResponses));
        }
        assert_eq!(dialect_for_model("gpt-5.4"), Some(Dialect::OpenAiResponses));
        assert_eq!(
            dialect_for_model("gpt-5.4-mini"),
            Some(Dialect::OpenAiResponses)
        );
        assert_eq!(
            dialect_for_model("gpt-5.3-codex"),
            Some(Dialect::OpenAiResponses)
        );
        assert_eq!(
            dialect_for_model("grok-4.5"),
            Some(Dialect::OpenAiResponses)
        );
        assert_eq!(
            dialect_for_model("gemini-3.1-pro-preview"),
            Some(Dialect::OpenAiChatCompletions)
        );
        assert_eq!(
            dialect_for_model("kimi-k3"),
            Some(Dialect::OpenAiChatCompletions)
        );
        assert_eq!(dialect_for_model("unknown"), None);
    }

    #[test]
    fn policy_enablement_covers_every_routable_model() {
        for model in COPILOT_MODELS {
            assert!(
                auth::KNOWN_MODEL_IDS.contains(&model.id),
                "missing policy enablement for {}",
                model.id
            );
        }
    }

    #[test]
    fn dynamic_headers_mark_followups_as_agent_initiated() {
        let user = vec![Message::user("hello")];
        let user_headers = copilot_headers(&user);
        assert_eq!(user_headers.get("x-initiator").unwrap(), "user");
        let followup = vec![Message::assistant(vec![crate::Content::Text(
            "answer".into(),
        )])];
        let followup_headers = copilot_headers(&followup);
        assert_eq!(followup_headers.get("x-initiator").unwrap(), "agent");
        assert_eq!(
            followup_headers.get("openai-intent").unwrap(),
            "conversation-edits"
        );
    }

    #[test]
    fn dynamic_model_merge_discards_unknown_remote_ids() {
        let models = models_for_available_ids(["gpt-5.4", "unknown", "kimi-k3", "gpt-6-astra"]);
        assert_eq!(models.len(), 3);
        assert_eq!(models[0].id, "kimi-k3");
        assert_eq!(models[1].id, "gpt-5.4");
        assert_eq!(models[2].id, "gpt-6-astra");
    }

    #[test]
    fn default_model_follows_account_order_and_skips_unknown_ids() {
        assert_eq!(
            default_model_for(
                None,
                &[
                    "gpt-5.4-mini-free-auto".into(),
                    "gpt-5.6-luna".into(),
                    "claude-haiku-4.5".into()
                ]
            ),
            Some("gpt-5.6-luna".into())
        );
        // Nothing routable: keep the static default.
        assert_eq!(
            default_model_for(None, &["unknown".into(), "also-unknown".into()]),
            None
        );
        assert_eq!(default_model_for(None, &[]), None);
    }

    #[test]
    fn free_sku_defaults_to_a_plan_servable_model() {
        let available = vec!["gpt-5.6-luna".into(), "gpt-4.1".into()];
        assert_eq!(
            default_model_for(Some("free_limited_copilot"), &available),
            Some("gpt-4.1".into())
        );
        // Paid plans keep the account's own ordering.
        assert_eq!(
            default_model_for(Some("copilot_business"), &available),
            Some("gpt-5.6-luna".into())
        );
        assert_eq!(
            default_model_for(None, &available),
            Some("gpt-5.6-luna".into())
        );
        // Free SKU whose account does not list gpt-4.1 falls through.
        let no_gpt41 = vec!["gpt-5.6-luna".into()];
        assert_eq!(
            default_model_for(Some("free_limited_copilot"), &no_gpt41),
            Some("gpt-5.6-luna".into())
        );
    }

    #[test]
    fn entitlement_check_flags_unlisted_models_with_a_hint() {
        let available = vec!["gpt-5.6-luna".to_owned(), "claude-haiku-4.5".to_owned()];
        let error = entitlement_error_for("gpt-5.4", &available, None).unwrap();
        assert!(matches!(error, LlmError::Auth(_)));
        let message = error.to_string();
        assert!(message.contains("`gpt-5.4`"), "{message}");
        assert!(message.contains("claude-haiku-4.5"), "{message}");
        assert!(message.contains("/models"), "{message}");

        // Entitled models pass the pre-flight.
        assert!(entitlement_error_for("gpt-5.6-luna", &available, None).is_none());
        // An empty list cannot judge; defer to the server's own error.
        assert!(entitlement_error_for("gpt-5.4", &[], None).is_none());
    }

    #[test]
    fn plan_gated_models_map_to_an_actionable_error() {
        let available = vec!["gpt-5.6-luna".to_owned(), "gpt-4.1".to_owned()];
        let error = plan_gate_error(
            LlmError::Http {
                status: 400,
                body: "{\"error\":{\"code\":\"model_not_supported\"}}".into(),
                retry_after_secs: None,
            },
            "claude-haiku-4.5",
            &available,
            Some("free_limited_copilot"),
        );
        let message = error.to_string();
        assert!(
            message.contains("not usable on this Copilot plan"),
            "{message}"
        );
        assert!(message.contains("try gpt-4.1"), "{message}");

        // Unrelated 400s and other statuses pass through untouched.
        let other = || LlmError::Http {
            status: 400,
            body: "bad json".into(),
            retry_after_secs: None,
        };
        assert!(matches!(
            plan_gate_error(other(), "m", &available, None),
            LlmError::Http { status: 400, .. }
        ));
        let not_found = LlmError::Http {
            status: 404,
            body: "model_not_supported".into(),
            retry_after_secs: None,
        };
        assert!(matches!(
            plan_gate_error(not_found, "m", &available, None),
            LlmError::Http { status: 404, .. }
        ));
    }

    #[test]
    fn provider_errors_redact_access_tokens() {
        let error = redact_error(
            LlmError::Http {
                status: 401,
                body: "token=access-secret".into(),
                retry_after_secs: None,
            },
            "access-secret",
        );
        assert_eq!(error.to_string(), "http 401: token=[redacted]");
    }

    #[tokio::test]
    async fn missing_auth_is_an_actionable_llm_error() {
        let directory = tempdir().unwrap();
        let auth =
            Arc::new(CopilotAuth::new(AuthStore::new(directory.path().join("auth.json"))).unwrap());
        let provider = GithubCopilotProvider::new(auth);
        let request = crate::CompletionRequest {
            model: "gpt-5.4".into(),
            system: None,
            messages: vec![Message::user("hello")],
            tools: Vec::new(),
            max_tokens: None,
            temperature: None,
            reasoning: ReasoningPolicy::Auto,
            session_id: None,
            reasoning_summary: Default::default(),
        };
        let error = match provider.stream(&request).await {
            Ok(_) => panic!("missing auth unexpectedly produced a stream"),
            Err(error) => error,
        };
        assert!(
            matches!(error, LlmError::Auth(message) if message.contains("harness login github-copilot"))
        );
    }
}
