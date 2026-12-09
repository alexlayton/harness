//! OAuth login, token refresh, and private credential storage for Harness:
//! GitHub Copilot (device flow), OpenAI Codex (ChatGPT subscription), and the
//! unofficial Anthropic Claude subscription.
//!
//! This crate is intentionally independent of `llm`, `agent`, and `tui`.
//! Callers receive neutral [`AuthEvent`] values and decide how to render or
//! queue input while a login flow is running.

pub mod device_code;
pub mod error;
pub mod github_copilot;
pub mod openai_codex;
pub mod storage;

pub use device_code::{AuthEvent, DeviceCode, PollResult, validate_verification_url};
pub use error::{AuthError, Result};
pub use github_copilot::{
    COPILOT_API_VERSION, COPILOT_EDITOR_PLUGIN_VERSION, COPILOT_EDITOR_VERSION,
    COPILOT_INTEGRATION_ID, COPILOT_USER_AGENT, CopilotAuth, CopilotEndpoints, CopilotModelList,
    GITHUB_DEVICE_CLIENT_ID, GithubCopilotClient, KNOWN_MODEL_IDS, base_url_from_proxy_token,
    copilot_base_url, normalize_domain, parse_available_model_ids_value, parse_copilot_token,
    parse_model_thinking_value, sku_from_proxy_token,
};
pub use openai_codex::{
    CALLBACK_PATH, CALLBACK_PORT, OPENAI_CODEX_CLIENT_ID, OpenAiCodexAuth, OpenAiCodexEndpoints,
    Pkce, account_id_from_tokens, pkce,
};
pub use storage::{
    AuthEntries, AuthStore, COPILOT_PROVIDER_KEY, CopilotCredential, CopilotModelThinking,
    OPENAI_CODEX_PROVIDER_KEY, OpenAiCodexCredential, RedactedCredential, RefreshLease, auth_path,
    config_dir,
};

/// Unofficial Anthropic subscription OAuth.
pub mod anthropic_subscription;
pub use anthropic_subscription::{AnthropicSubscriptionAuth, AnthropicSubscriptionEndpoints};
pub use storage::AnthropicSubscriptionCredential;
