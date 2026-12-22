//! GitHub Copilot's device OAuth flow and short-lived proxy credentials.
//!
//! GitHub Copilot is not a normal API-key provider.  A GitHub OAuth token is
//! exchanged for a short-lived Copilot token, and the token's `proxy-ep` value
//! selects the API host.  Keeping those details here makes the rest of Harness
//! independent from this unstable client protocol.

use crate::device_code::{
    AuthEvent, DeviceCode, PollResult, parse_device_code, parse_u64, required_string,
};
use crate::error::{AuthError, Result};
use crate::storage::{AuthStore, CopilotCredential, CopilotModelThinking};
use reqwest::header::{
    ACCEPT, AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue, USER_AGENT,
};
use reqwest::{Client, Url};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// The public device-flow client ID used by GitHub's Copilot editors.
pub const GITHUB_DEVICE_CLIENT_ID: &str = "Iv1.b507a08c87ecfe98";

pub const COPILOT_USER_AGENT: &str = "GitHubCopilotChat/0.35.0";
pub const COPILOT_EDITOR_VERSION: &str = "vscode/1.107.0";
pub const COPILOT_EDITOR_PLUGIN_VERSION: &str = "copilot-chat/0.35.0";
pub const COPILOT_INTEGRATION_ID: &str = "vscode-chat";
pub const COPILOT_API_VERSION: &str = "2026-06-01";
/// Bound optional model discovery so a successful token exchange is never
/// held hostage by an unavailable enrichment endpoint.
const MODEL_DISCOVERY_TIMEOUT: Duration = Duration::from_secs(15);

/// Copilot model IDs that Harness knows about.
///
/// Routing metadata lives in the LLM crate; this list intentionally keeps
/// only IDs. Login no longer sends per-model policy-enablement requests, so
/// the list is not used to make any network calls.
pub const KNOWN_MODEL_IDS: &[&str] = &[
    "claude-haiku-4.5",
    "claude-opus-4.5",
    "claude-opus-4.6",
    "claude-opus-4.7",
    "claude-opus-4.8",
    "claude-opus-5",
    "claude-opus-5.5",
    "claude-opus-5.6",
    "claude-sonnet-4",
    "claude-sonnet-4.5",
    "claude-sonnet-4.6",
    "claude-sonnet-5",
    "claude-sonnet-5.6",
    "claude-fable-5",
    "claude-fable-5.1",
    "gemini-3.1-pro-preview",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gpt-4.1",
    "kimi-k2.7-code",
    "kimi-k3",
    "gpt-5-mini",
    "gpt-5.2",
    "gpt-5.2-codex",
    "gpt-5.3-codex",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gpt-6-luna",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "grok-4.5",
    "grok-4.6",
    "grok-4.7",
    "mai-code-1-flash-picker",
    "mai-code-1.1-flash",
];

/// Normalize a GitHub.com or GitHub Enterprise domain.  The stored value is a
/// hostname, not a URL, so it can safely be used to construct the three
/// endpoint families.
pub fn normalize_domain(input: Option<&str>) -> Result<Option<String>> {
    let Some(input) = input else {
        return Ok(None);
    };
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    };
    let url = Url::parse(&candidate).map_err(|_| AuthError::InvalidDomain(trimmed.to_owned()))?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || url.username() != ""
        || url.password().is_some()
        || url.port().is_some()
        || (url.path() != "" && url.path() != "/")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(AuthError::InvalidDomain(trimmed.to_owned()));
    }
    let host = url
        .host_str()
        .ok_or_else(|| AuthError::InvalidDomain(trimmed.to_owned()))?
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if host.is_empty() || host.chars().any(|character| character.is_whitespace()) {
        return Err(AuthError::InvalidDomain(trimmed.to_owned()));
    }
    Ok(Some(host))
}

/// Endpoint set used by the device flow.  It is public so tests and enterprise
/// integrations can inject a local HTTP fixture without changing production
/// endpoint construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CopilotEndpoints {
    pub device_code_url: String,
    pub access_token_url: String,
    pub copilot_token_url: String,
}

impl CopilotEndpoints {
    pub fn for_domain(domain: Option<&str>) -> Result<Self> {
        let domain = normalize_domain(domain)?.unwrap_or_else(|| "github.com".into());
        let api_domain = if domain == "github.com" {
            "api.github.com".to_owned()
        } else {
            format!("api.{domain}")
        };
        Ok(Self {
            device_code_url: format!("https://{domain}/login/device/code"),
            access_token_url: format!("https://{domain}/login/oauth/access_token"),
            copilot_token_url: format!("https://{api_domain}/copilot_internal/v2/token"),
        })
    }
}

#[derive(Clone)]
pub struct GithubCopilotClient {
    http: Client,
    pub endpoints: CopilotEndpoints,
    api_base_url: Option<String>,
}

impl fmt::Debug for GithubCopilotClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GithubCopilotClient")
            .field("endpoints", &self.endpoints)
            .field("api_base_url", &self.api_base_url)
            .finish()
    }
}

impl GithubCopilotClient {
    pub fn new() -> Result<Self> {
        Self::from_endpoints(CopilotEndpoints::for_domain(None)?)
    }

    /// Test seam: build a client whose token exchange and model discovery
    /// hit injectable endpoints (local fixture), keeping production
    /// endpoint construction untouched. `CopilotAuth` uses this in tests so
    /// concurrent `ensure_valid` exercises the real `refresh` path.
    /// Takes a client builder (not a built client) so the provider
    /// install inside always precedes `reqwest::Client` construction —
    /// the crate uses `rustls-no-provider`, and building first panics.
    #[cfg(test)]
    #[allow(dead_code)] // consumed by the rewritten single-flight/login tests
    pub(crate) fn with_client_and_endpoints(
        build_http: impl FnOnce() -> Client,
        endpoints: CopilotEndpoints,
    ) -> Result<Self> {
        let _ = rustls::crypto::ring::default_provider().install_default();
        Ok(Self {
            http: build_http(),
            endpoints,
            api_base_url: None,
        })
    }

    /// Test seam: redirect the model-catalogue base URL at a local
    /// fixture. Production callers leave this unset so the Copilot token's
    /// `proxy-ep` (or the pinned host) chooses the host; tests set it so a
    /// failing `/models` endpoint proves login still persists. Prefer this
    /// over `with_api_base_url` in tests: the `_for_test` name marks the
    /// redirect as fixture-only at the call site.
    #[cfg(test)]
    #[allow(dead_code)] // consumed by the model-list-failure login test
    pub(crate) fn with_api_base_url_for_test(self, base_url: impl Into<String>) -> Self {
        self.with_api_base_url(base_url)
    }

    pub fn with_endpoints(endpoints: CopilotEndpoints) -> Result<Self> {
        Self::from_endpoints(endpoints)
    }

    fn from_endpoints(endpoints: CopilotEndpoints) -> Result<Self> {
        // The auth client shares the process-wide rustls crypto provider
        // installed by `llm`'s HTTP setup; with `rustls-no-provider` a Client
        // built before that install would panic, so mirror the install here.
        // Idempotent: rustls rejects double installs and we ignore the error.
        let _ = rustls::crypto::ring::default_provider().install_default();
        Ok(Self {
            // Bound every request: Copilot refresh holds the single-flight
            // lock while it waits. Never follow redirects, so the GitHub
            // token is never replayed to another host.
            http: Client::builder()
                .user_agent(COPILOT_USER_AGENT)
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(30))
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|error| AuthError::Network {
                    endpoint: "GitHub".into(),
                    message: error.to_string(),
                })?,
            endpoints,
            api_base_url: None,
        })
    }

    /// Override the API base used for `/models` requests.  This is
    /// primarily useful for local fixtures and enterprise gateways; normal
    /// callers should let the Copilot token's `proxy-ep` choose the host.
    pub fn with_api_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.api_base_url = Some(base_url.into().trim_end_matches('/').to_owned());
        self
    }

    pub fn for_domain(&self, domain: Option<&str>) -> Result<Self> {
        Ok(Self {
            http: self.http.clone(),
            endpoints: CopilotEndpoints::for_domain(domain)?,
            api_base_url: self.api_base_url.clone(),
        })
    }

    pub async fn start_device_flow(&self, cancel: &CancellationToken) -> Result<DeviceCode> {
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/x-www-form-urlencoded"),
        );
        headers.insert(USER_AGENT, HeaderValue::from_static(COPILOT_USER_AGENT));
        let request = self
            .http
            .post(&self.endpoints.device_code_url)
            .headers(headers)
            .form(&[
                ("client_id", GITHUB_DEVICE_CLIENT_ID),
                ("scope", "read:user"),
            ]);
        let response = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            response = request.send() => response.map_err(|error| network_error(&self.endpoints.device_code_url, error))?,
        };
        let status = response.status();
        if !status.is_success() {
            return Err(AuthError::Http {
                status: status.as_u16(),
                endpoint: endpoint_label(&self.endpoints.device_code_url),
            });
        }
        let value = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            value = read_json_bounded(response) => value.map_err(|_| {
                AuthError::InvalidDeviceCode("response is not valid JSON".into())
            })?,
        };
        parse_device_code(&value)
    }

    /// Poll GitHub until a GitHub OAuth token is available.
    pub async fn poll_for_github_access_token(
        &self,
        device: &DeviceCode,
        cancel: &CancellationToken,
    ) -> Result<String> {
        // `DeviceCode` fields are public, so clamp again here: a caller-built
        // value must not overflow the deadline or the interval arithmetic.
        let lifetime = Duration::from_secs(
            device
                .expires_in
                .min(crate::device_code::MAX_DEVICE_CODE_LIFETIME_SECS),
        );
        let start = Instant::now();
        let deadline = start.checked_add(lifetime).unwrap_or(start);
        let mut interval = crate::device_code::clamp_poll_interval(device.interval);
        // RFC 8628 waits before the first poll.
        loop {
            if Instant::now() >= deadline {
                return Err(AuthError::DeviceCodeExpired);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            let wait = Duration::from_secs(interval).min(remaining);
            tokio::select! {
                _ = cancel.cancelled() => return Err(AuthError::Cancelled),
                _ = tokio::time::sleep(wait) => {}
            }
            if Instant::now() >= deadline {
                return Err(AuthError::DeviceCodeExpired);
            }
            match self.poll_once(device, cancel).await? {
                PollResult::Complete { access_token } => return Ok(access_token),
                PollResult::Pending => {}
                PollResult::SlowDown {
                    interval: new_interval,
                } => {
                    // RFC 8628: slow_down adds at least 5 seconds.
                    interval = crate::device_code::clamp_poll_interval(
                        new_interval.unwrap_or(0).max(interval.saturating_add(5)),
                    );
                }
            }
        }
    }

    async fn poll_once(
        &self,
        device: &DeviceCode,
        cancel: &CancellationToken,
    ) -> Result<PollResult> {
        let mut headers = HeaderMap::new();
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        headers.insert(
            CONTENT_TYPE,
            HeaderValue::from_static("application/x-www-form-urlencoded"),
        );
        headers.insert(USER_AGENT, HeaderValue::from_static(COPILOT_USER_AGENT));
        let request = self
            .http
            .post(&self.endpoints.access_token_url)
            .headers(headers)
            .form(&[
                ("client_id", GITHUB_DEVICE_CLIENT_ID),
                ("device_code", device.device_code.as_str()),
                ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
            ]);
        let response = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            response = request.send() => response.map_err(|error| network_error(&self.endpoints.access_token_url, error))?,
        };
        let status = response.status();
        let value = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            value = read_json_bounded(response) => value.map_err(|_| AuthError::DeviceFlowFailed("invalid token response".into()))?,
        };
        if !status.is_success() && value.get("error").is_none() {
            return Err(AuthError::Http {
                status: status.as_u16(),
                endpoint: endpoint_label(&self.endpoints.access_token_url),
            });
        }
        if let Some(access_token) = value.get("access_token").and_then(Value::as_str) {
            if access_token.is_empty() {
                return Err(AuthError::DeviceFlowFailed("empty access token".into()));
            }
            return Ok(PollResult::Complete {
                access_token: access_token.to_owned(),
            });
        }
        let Some(error) = value.get("error").and_then(Value::as_str) else {
            return Err(AuthError::DeviceFlowFailed("invalid token response".into()));
        };
        match error {
            "authorization_pending" => Ok(PollResult::Pending),
            "slow_down" => Ok(PollResult::SlowDown {
                interval: value
                    .get("interval")
                    .and_then(|value| parse_u64(value, "interval").ok()),
            }),
            "expired_token" => Err(AuthError::DeviceCodeExpired),
            _other => Err(AuthError::DeviceFlowFailed(
                "device authorization failed".into(),
            )),
        }
    }

    /// Exchange a GitHub OAuth token for a short-lived Copilot token.
    pub async fn exchange_copilot_token(
        &self,
        github_access_token: &str,
        enterprise_domain: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<CopilotCredential> {
        self.fetch_copilot_token(github_access_token, enterprise_domain, cancel)
            .await
    }

    /// Refresh a Copilot token from a stored GitHub token.
    pub async fn refresh_copilot_token(
        &self,
        credential: &CopilotCredential,
        cancel: &CancellationToken,
    ) -> Result<CopilotCredential> {
        self.fetch_copilot_token(
            &credential.refresh,
            credential.enterprise_url.as_deref(),
            cancel,
        )
        .await
    }

    /// GET `/copilot_internal/v2/token` with a bearer token and parse the
    /// resulting Copilot credential.  The exchange and refresh flows differ
    /// only in which token is sent and what is threaded through as the
    /// re-exchange token.
    async fn fetch_copilot_token(
        &self,
        bearer_token: &str,
        enterprise_domain: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<CopilotCredential> {
        let domain = normalize_domain(enterprise_domain)?;
        let endpoints = if domain.is_some() {
            self.for_domain(domain.as_deref())?.endpoints
        } else {
            self.endpoints.clone()
        };
        let mut headers = copilot_headers();
        headers.insert(
            AUTHORIZATION,
            bearer(bearer_token)
                .ok_or_else(|| AuthError::InvalidCredential("invalid GitHub token".into()))?,
        );
        let request = self.http.get(&endpoints.copilot_token_url).headers(headers);
        let response = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            response = request.send() => response.map_err(|error| network_error(&endpoints.copilot_token_url, error))?,
        };
        let status = response.status();
        if !status.is_success() {
            return Err(AuthError::Http {
                status: status.as_u16(),
                endpoint: endpoint_label(&endpoints.copilot_token_url),
            });
        }
        let value = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            value = read_json_bounded(response) => value.map_err(|_| AuthError::DeviceFlowFailed("invalid Copilot token response".into()))?,
        };
        parse_copilot_token(&value, bearer_token, domain)
    }

    /// Fetch the account's usable model ids and their thinking capabilities
    /// from one `/models` response.
    pub async fn fetch_models(
        &self,
        copilot_token: &str,
        enterprise_domain: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<CopilotModelList> {
        let domain = normalize_domain(enterprise_domain)?;
        let base_url = self
            .api_base_url
            .clone()
            .unwrap_or_else(|| copilot_base_url(copilot_token, domain.as_deref()));
        let url = format!("{base_url}/models");
        let mut headers = copilot_headers();
        headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
        headers.insert(
            AUTHORIZATION,
            bearer(copilot_token)
                .ok_or_else(|| AuthError::InvalidCredential("invalid Copilot token".into()))?,
        );
        headers.insert(
            HeaderName::from_static("x-github-api-version"),
            HeaderValue::from_static(COPILOT_API_VERSION),
        );
        let request = self.http.get(&url).headers(headers);
        let response = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            response = request.send() => response.map_err(|error| network_error(&url, error))?,
        };
        let status = response.status();
        if !status.is_success() {
            return Err(AuthError::Http {
                status: status.as_u16(),
                endpoint: endpoint_label(&url),
            });
        }
        let value = tokio::select! {
            _ = cancel.cancelled() => return Err(AuthError::Cancelled),
            value = read_json_bounded(response) => value.map_err(|_| AuthError::DeviceFlowFailed("invalid Copilot models response".into()))?,
        };
        let fallback = base_url == "https://api.individual.githubcopilot.com";
        Ok(CopilotModelList {
            ids: parse_available_model_ids_value(&value, fallback)?,
            thinking: parse_model_thinking_value(&value),
        })
    }

    /// Token-derived Copilot proxy endpoints must be HTTPS without embedded
    /// credentials: accept only `https://host[:port]` with no userinfo,
    /// query, or fragment.  HTTP or credential-bearing endpoints are
    /// rejected rather than used for bearer-token requests.
    pub fn proxy_endpoint(&self, token: &str) -> Result<String> {
        let url = base_url_from_proxy_token(token)
            .ok_or_else(|| AuthError::InvalidCredential("invalid Copilot proxy endpoint".into()))?;
        let parsed = Url::parse(&url)
            .map_err(|_| AuthError::InvalidCredential("invalid Copilot proxy endpoint".into()))?;
        if parsed.scheme() != "https"
            || parsed.host_str().is_none()
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.query().is_some()
            || parsed.fragment().is_some()
        {
            return Err(AuthError::InvalidCredential(
                "untrusted Copilot proxy endpoint".into(),
            ));
        }
        Ok(url)
    }

    /// Complete the entire device login, emitting only UI-neutral events.
    pub async fn login_with_events<F>(
        &self,
        enterprise_domain: Option<&str>,
        cancel: &CancellationToken,
        emit: F,
    ) -> Result<CopilotCredential>
    where
        F: FnMut(AuthEvent) + Send,
    {
        self.login_with_events_and_persist(enterprise_domain, cancel, emit, |_| Ok(()))
            .await
    }

    /// Complete device login while durably saving the exchanged credential
    /// before optional model discovery. The persistence hook lets the auth
    /// wrapper make the initial token usable even when enrichment hangs or
    /// fails.
    pub async fn login_with_events_and_persist<F, P>(
        &self,
        enterprise_domain: Option<&str>,
        cancel: &CancellationToken,
        mut emit: F,
        mut persist: P,
    ) -> Result<CopilotCredential>
    where
        F: FnMut(AuthEvent) + Send,
        P: FnMut(&CopilotCredential) -> Result<()> + Send,
    {
        emit(AuthEvent::Started);
        let domain = normalize_domain(enterprise_domain)?;
        let client = if domain.is_some() {
            self.for_domain(domain.as_deref())?
        } else {
            self.clone()
        };
        let result = async {
            let device = client.start_device_flow(cancel).await?;
            emit(AuthEvent::DeviceCode {
                verification_url: device.verification_url.clone(),
                user_code: device.user_code.clone(),
                expires_in: device.expires_in,
                interval: device.interval,
            });
            let github_token = client.poll_for_github_access_token(&device, cancel).await?;
            emit(AuthEvent::Progress {
                message: "GitHub authorized; exchanging Copilot token...".into(),
            });
            // Persist the exchanged credential before optional model
            // discovery: a models/policy failure must still leave a usable
            // login. Discovery and enrichment stay best effort.
            let credential = client
                .exchange_copilot_token(&github_token, domain.as_deref(), cancel)
                .await?;
            persist(&credential)?;
            let mut enriched = credential.clone();
            let discovery = tokio::time::timeout(
                MODEL_DISCOVERY_TIMEOUT,
                client.fetch_models(&credential.access, domain.as_deref(), cancel),
            )
            .await;
            match discovery {
                Ok(Ok(models)) => models.apply_to(&mut enriched),
                Ok(Err(AuthError::Cancelled)) => return Err(AuthError::Cancelled),
                Ok(Err(_)) | Err(_) => {}
            }
            if enriched != credential {
                persist(&enriched)?;
            }
            Ok::<_, AuthError>(enriched)
        }
        .await;
        match result {
            Ok(credential) => {
                // The client owns no store, so it persists nothing itself;
                // the `CopilotAuth` wrapper persists exactly once.  A models
                // failure was already swallowed above and can never lose the
                // login.
                emit(AuthEvent::Finished);
                Ok(credential)
            }
            Err(error) => {
                emit(AuthEvent::Failed {
                    message: error.to_string(),
                });
                Err(error)
            }
        }
    }
}

/// Parse the token response returned by `/copilot_internal/v2/token`.
pub fn parse_copilot_token(
    value: &Value,
    refresh_token: &str,
    enterprise_domain: Option<String>,
) -> Result<CopilotCredential> {
    let object = value.as_object().ok_or_else(|| {
        AuthError::InvalidCredential("Copilot token response is not an object".into())
    })?;
    let access = required_string(object.get("token"), "token")?;
    let expires_at = object.get("expires_at").ok_or_else(|| {
        AuthError::InvalidCredential("Copilot token response is missing expires_at".into())
    })?;
    let expires_seconds = parse_u64(expires_at, "expires_at")?;
    if expires_seconds == 0 {
        return Err(AuthError::InvalidCredential(
            "Copilot token expires_at is zero".into(),
        ));
    }
    let expires = expires_seconds
        .saturating_mul(1_000)
        .saturating_sub(5 * 60 * 1_000);
    Ok(CopilotCredential::new(
        access,
        refresh_token,
        expires,
        enterprise_domain,
        Vec::new(),
    ))
}

/// Derive the API host from Copilot's semicolon-delimited token metadata.
/// The `proxy-ep` value may be a bare host or a full URL; userinfo-bearing
/// values are rejected here (returning `None`) so neither
/// `base_url_from_proxy_token` nor its trusted callers can launder
/// `user@host` into a bearer-token endpoint.
pub fn base_url_from_proxy_token(token: &str) -> Option<String> {
    let proxy = token.split(';').find_map(|part| {
        part.trim()
            .strip_prefix("proxy-ep=")
            .map(str::trim)
            .filter(|value| !value.is_empty())
    })?;
    let (scheme, host) = if let Ok(url) = Url::parse(proxy) {
        // Reject embedded credentials at parse time: `Url` splits
        // `user@host`, and a laundered host must never become an API base.
        if !url.username().is_empty() || url.password().is_some() {
            return None;
        }
        let host = url.host_str()?.to_owned();
        let host = url
            .port()
            .map(|port| format!("{host}:{port}"))
            .unwrap_or(host);
        (url.scheme().to_owned(), host)
    } else {
        ("https".to_owned(), proxy.trim_end_matches('/').to_owned())
    };
    let valid_port = host
        .rsplit_once(':')
        .is_none_or(|(name, port)| !name.contains(':') && port.parse::<u16>().is_ok());
    if host.is_empty()
        || host.contains(['/', '?', '#', '@'])
        || !valid_port
        || host.chars().any(|character| character.is_whitespace())
    {
        return None;
    }
    let api_host = host
        .strip_prefix("proxy.")
        .map(|rest| format!("api.{rest}"))
        .unwrap_or(host);
    if api_host.is_empty() {
        return None;
    }
    Some(format!("{scheme}://{api_host}"))
}

/// The billing SKU from Copilot's semicolon-delimited token metadata (for
/// example `free_limited_copilot`).  Free plans gate most premium models
/// behind billing, so callers use this to bias defaults and error hints
/// toward models such plans can actually serve.
pub fn sku_from_proxy_token(token: &str) -> Option<&str> {
    token.split(';').find_map(|part| {
        let part = part.trim();
        part.strip_prefix("sku=")
            .map(str::trim)
            .filter(|value| !value.is_empty())
    })
}

pub fn copilot_base_url(token: &str, enterprise_domain: Option<&str>) -> String {
    // Only HTTPS token-derived endpoints are trusted for bearer-token use;
    // anything else (HTTP, userinfo, query) falls through to the pinned
    // enterprise/individual hosts so a malicious token cannot redirect API
    // calls.
    if let Some(url) = base_url_from_proxy_token(token)
        && let Ok(parsed) = Url::parse(&url)
        && parsed.scheme() == "https"
        && parsed.host_str().is_some()
        && parsed.username().is_empty()
        && parsed.password().is_none()
        && parsed.query().is_none()
        && parsed.fragment().is_none()
    {
        return url;
    }
    if let Ok(Some(domain)) = normalize_domain(enterprise_domain) {
        return format!("https://copilot-api.{domain}");
    }
    "https://api.individual.githubcopilot.com".into()
}

/// Filter the dynamic `/models` response: picker-enabled models unless the
/// policy state is `disabled`, with policy-enabled models as the fallback on
/// the individual SKU.  Unknown fields are ignored, while unknown model IDs
/// are left for the provider's static catalog to discard.
pub fn parse_available_model_ids_value(
    value: &Value,
    allow_policy_fallback: bool,
) -> Result<Vec<String>> {
    let data = value.get("data").and_then(Value::as_array).ok_or_else(|| {
        AuthError::InvalidCredential("Copilot models response has no data array".into())
    })?;
    let mut picker = Vec::new();
    let mut policy = Vec::new();
    for item in data {
        let Some(object) = item.as_object() else {
            continue;
        };
        let Some(id) = object.get("id").and_then(Value::as_str) else {
            continue;
        };
        let supports_tools = object
            .get("capabilities")
            .and_then(|value| value.get("supports"))
            .and_then(|value| value.get("tool_calls"))
            .and_then(Value::as_bool)
            != Some(false);
        if !supports_tools {
            continue;
        }
        let policy_state = object
            .get("policy")
            .and_then(|value| value.get("state"))
            .and_then(Value::as_str);
        if object.get("model_picker_enabled").and_then(Value::as_bool) == Some(true)
            && policy_state != Some("disabled")
        {
            push_unique(&mut picker, id);
        }
        if policy_state == Some("enabled") {
            push_unique(&mut policy, id);
        }
    }
    if !picker.is_empty() || !allow_policy_fallback {
        Ok(picker)
    } else {
        Ok(policy)
    }
}

/// Model discovery result: the usable ids plus per-model thinking support.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CopilotModelList {
    pub ids: Vec<String>,
    pub thinking: BTreeMap<String, CopilotModelThinking>,
}

impl CopilotModelList {
    /// Store this discovery result on `credential`.
    fn apply_to(self, credential: &mut CopilotCredential) {
        credential.available_model_ids = self.ids;
        credential.model_thinking = self.thinking;
    }
}

/// Extract `capabilities.supports` thinking fields from a `/models`
/// response, keyed by model id. Models that report neither adaptive thinking
/// nor a budget range are omitted: Copilot's own client only enables
/// thinking when one of the two is present.
pub fn parse_model_thinking_value(value: &Value) -> BTreeMap<String, CopilotModelThinking> {
    let budget = |supports: &Value, key: &str| {
        supports
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|tokens| u32::try_from(tokens).ok())
    };
    let mut thinking = BTreeMap::new();
    let Some(data) = value.get("data").and_then(Value::as_array) else {
        return thinking;
    };
    for item in data {
        let (Some(id), Some(supports)) = (
            item.get("id").and_then(Value::as_str),
            item.get("capabilities").and_then(|c| c.get("supports")),
        ) else {
            continue;
        };
        let entry = CopilotModelThinking {
            adaptive: supports.get("adaptive_thinking").and_then(Value::as_bool) == Some(true),
            min_budget: budget(supports, "min_thinking_budget"),
            max_budget: budget(supports, "max_thinking_budget"),
            efforts: supports
                .get("reasoning_effort")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect(),
        };
        if entry.adaptive || (entry.min_budget.is_some() && entry.max_budget.is_some()) {
            thinking.insert(id.to_owned(), entry);
        }
    }
    thinking
}

fn push_unique(values: &mut Vec<String>, value: &str) {
    if !values.iter().any(|existing| existing == value) {
        values.push(value.to_owned());
    }
}

/// Auth state shared by the provider and the agent.  It caches the current
/// credential but always persists refreshes through `AuthStore`, so a restart
/// observes the same short-lived token state.
#[derive(Clone)]
pub struct CopilotAuth {
    store: AuthStore,
    client: GithubCopilotClient,
    credential: Arc<Mutex<Option<CopilotCredential>>>,
    /// Serializes rotating refresh-token exchanges so concurrent
    /// `ensure_valid` calls produce one network refresh and never let an
    /// older completion overwrite newer credentials.
    refresh_lock: Arc<tokio::sync::Mutex<()>>,
}

impl fmt::Debug for CopilotAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let credential = self.credential.lock().ok().and_then(|value| value.clone());
        formatter
            .debug_struct("CopilotAuth")
            .field("store", &self.store)
            .field(
                "credential",
                &credential.as_ref().map(CopilotCredential::redacted),
            )
            .finish()
    }
}

impl CopilotAuth {
    pub fn new(store: AuthStore) -> Result<Self> {
        let credential = store.copilot()?;
        Ok(Self {
            store,
            client: GithubCopilotClient::new()?,
            credential: Arc::new(Mutex::new(credential)),
            refresh_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    pub fn from_default() -> Result<Self> {
        Self::new(AuthStore::default())
    }

    /// Test seam: swap the HTTP client/endpoints on a live auth handle
    /// (which already holds the seeded store + cache) so refresh tests hit
    /// a local fixture through the real `ensure_valid` path. Takes `&self`
    /// because `CopilotAuth` is shared by clone across waiter tasks.
    /// (`with_client`, the by-value variant, was removed once this
    /// landed: rebuilding from the store reseeds the cache from disk
    /// and drops in-memory state the test had seeded.)
    #[cfg(test)]
    #[allow(dead_code)] // consumed by the rewritten single-flight test
    pub(crate) fn with_client_for_test(&self, client: GithubCopilotClient) -> Self {
        Self {
            store: self.store.clone(),
            client,
            credential: self.credential.clone(),
            refresh_lock: self.refresh_lock.clone(),
        }
    }

    pub fn credential(&self) -> Result<Option<CopilotCredential>> {
        if let Some(credential) = self
            .credential
            .lock()
            .map_err(|_| AuthError::InvalidCredential("credential lock poisoned".into()))?
            .clone()
        {
            return Ok(Some(credential));
        }
        let credential = self.store.copilot()?;
        if let Some(value) = credential.clone() {
            *self
                .credential
                .lock()
                .map_err(|_| AuthError::InvalidCredential("credential lock poisoned".into()))? =
                Some(value);
        }
        Ok(credential)
    }

    pub fn base_url_for(&self, credential: &CopilotCredential) -> String {
        self.client.api_base_url.clone().unwrap_or_else(|| {
            copilot_base_url(&credential.access, credential.enterprise_url.as_deref())
        })
    }

    pub async fn ensure_valid(&self) -> Result<CopilotCredential> {
        let credential = self.credential()?.ok_or(AuthError::NotAuthenticated)?;
        if !credential.is_expired() {
            // A separate process can rotate the token before this cache
            // expires. A failed disk read is not evidence the cache is still
            // current: fail closed rather than reuse an unconfirmed token.
            let current = self.store.copilot()?.ok_or(AuthError::NotAuthenticated)?;
            if copilot_newer_generation(&current, &credential) {
                self.cache_credential(&current)?;
                return Ok(current);
            }
            return Ok(credential);
        }
        self.refresh().await
    }

    fn cache_credential(&self, credential: &CopilotCredential) -> Result<()> {
        *self
            .credential
            .lock()
            .map_err(|_| AuthError::InvalidCredential("credential lock poisoned".into()))? =
            Some(credential.clone());
        Ok(())
    }

    pub async fn refresh(&self) -> Result<CopilotCredential> {
        self.refresh_inner(None).await
    }

    /// Refresh because the provider rejected `rejected_access` (HTTP 401)
    /// although it had not expired, for example after a server-side
    /// revocation. If another handle or process already replaced that token,
    /// the newer credential is returned without a new exchange.
    pub async fn refresh_rejected(&self, rejected_access: &str) -> Result<CopilotCredential> {
        self.refresh_inner(Some(rejected_access)).await
    }

    async fn refresh_inner(&self, rejected: Option<&str>) -> Result<CopilotCredential> {
        let usable = |credential: &CopilotCredential| {
            !credential.is_expired() && rejected != Some(credential.access.as_str())
        };
        // Single-flight: concurrent refreshers queue on the async guard,
        // then recheck before hitting the network.  The blocking cache
        // mutex is never held across network work.
        let _guard = self.refresh_lock.lock().await;
        // Reload after taking the single-flight lock. Disk read failures
        // propagate: they must not turn into a refresh of an obsolete cache.
        let current = self.store.copilot()?.ok_or(AuthError::NotAuthenticated)?;
        let cached = self.credential()?.ok_or(AuthError::NotAuthenticated)?;
        if usable(&current) && (!usable(&cached) || copilot_newer_generation(&current, &cached)) {
            self.cache_credential(&current)?;
            return Ok(current);
        }
        if usable(&cached) {
            return Ok(cached);
        }
        // If both are expired, use the persisted refresh token even if it
        // changed while this handle was idle.
        let old = current;
        let cancel = CancellationToken::new();
        let mut refreshed = self.client.refresh_copilot_token(&old, &cancel).await?;
        // Token refresh must remain useful if the optional model-policy
        // endpoint hangs or fails. Bound enrichment just like login: a
        // stalled /models request must not hold the single-flight lock
        // indefinitely. Keep the last known list on timeout or failure;
        // an explicit model-list refresh still reports endpoint errors.
        if let Ok(Ok(models)) = tokio::time::timeout(
            MODEL_DISCOVERY_TIMEOUT,
            self.client.fetch_models(
                &refreshed.access,
                refreshed.enterprise_url.as_deref(),
                &cancel,
            ),
        )
        .await
        {
            models.apply_to(&mut refreshed);
        } else {
            refreshed.available_model_ids = old.available_model_ids.clone();
            refreshed.model_thinking = old.model_thinking.clone();
        }
        // Compare and save under the auth-file lock. A separate process may
        // have rotated the credential while this exchange and enrichment were
        // in flight, so a stale completion must never overwrite it.
        if self.store.save_copilot_if_current(&old, &refreshed)? {
            self.cache_credential(&refreshed)?;
            return Ok(refreshed);
        }
        let current = self.store.copilot()?.ok_or_else(|| {
            AuthError::InvalidCredential("credential changed during refresh".into())
        })?;
        self.cache_credential(&current)?;
        Ok(current)
    }

    /// Fetch current model policy data and persist the refreshed list without
    /// changing either OAuth token.
    pub async fn refresh_available_model_ids(&self) -> Result<Vec<String>> {
        let credential = self.ensure_valid().await?;
        let cancel = CancellationToken::new();
        let models = self
            .client
            .fetch_models(
                &credential.access,
                credential.enterprise_url.as_deref(),
                &cancel,
            )
            .await?;
        let ids = models.ids.clone();
        // Discovery is optional enrichment, not a token refresh. Another
        // process can rotate the token while /models is in flight. Serialize
        // local refreshers, then compare under the auth-file lock so the old
        // token cannot be restored by a late model-list response.
        let _guard = self.refresh_lock.lock().await;
        let mut updated = credential.clone();
        models.apply_to(&mut updated);
        if self.store.save_copilot_if_current(&credential, &updated)? {
            *self
                .credential
                .lock()
                .map_err(|_| AuthError::InvalidCredential("credential lock poisoned".into()))? =
                Some(updated);
            return Ok(ids);
        }
        // Do not retry discovery with a second token here: return that
        // generation's existing list, leaving token refresh errors separate
        // from optional catalogue errors.
        let current = self.store.copilot()?.ok_or_else(|| {
            AuthError::InvalidCredential("credential changed during model discovery".into())
        })?;
        let current_ids = current.available_model_ids.clone();
        *self
            .credential
            .lock()
            .map_err(|_| AuthError::InvalidCredential("credential lock poisoned".into()))? =
            Some(current);
        Ok(current_ids)
    }

    pub async fn login(
        &self,
        enterprise_domain: Option<&str>,
        cancel: &CancellationToken,
    ) -> Result<CopilotCredential> {
        self.login_with_events(enterprise_domain, cancel, |_| {})
            .await
    }

    pub async fn login_with_events<F>(
        &self,
        enterprise_domain: Option<&str>,
        cancel: &CancellationToken,
        emit: F,
    ) -> Result<CopilotCredential>
    where
        F: FnMut(AuthEvent) + Send,
    {
        let domain = normalize_domain(enterprise_domain)?;
        let client = if domain.is_some() {
            self.client.for_domain(domain.as_deref())?
        } else {
            self.client.clone()
        };
        let store = self.store.clone();
        let credential = client
            .login_with_events_and_persist(domain.as_deref(), cancel, emit, move |credential| {
                store.save_copilot(credential)
            })
            .await?;
        self.cache_login(&credential).await?;
        Ok(credential)
    }

    /// Cache a freshly logged-in credential under the single-flight lock so a
    /// refresh that started from the previous login cannot cache its result
    /// over this credential.
    async fn cache_login(&self, credential: &CopilotCredential) -> Result<()> {
        let _guard = self.refresh_lock.lock().await;
        self.cache_credential(credential)
    }
}

/// With no persisted sequence number, changed token/domain identity or an
/// extended expiry identifies a newer usable on-disk generation. Model-list
/// changes alone are optional enrichment, not token rotation.
fn copilot_newer_generation(current: &CopilotCredential, cached: &CopilotCredential) -> bool {
    !current.is_expired()
        && (current.access != cached.access
            || current.refresh != cached.refresh
            || current.enterprise_url != cached.enterprise_url
            || current.expires > cached.expires)
}

fn copilot_headers() -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(ACCEPT, HeaderValue::from_static("application/json"));
    headers.insert(USER_AGENT, HeaderValue::from_static(COPILOT_USER_AGENT));
    headers.insert(
        HeaderName::from_static("editor-version"),
        HeaderValue::from_static(COPILOT_EDITOR_VERSION),
    );
    headers.insert(
        HeaderName::from_static("editor-plugin-version"),
        HeaderValue::from_static(COPILOT_EDITOR_PLUGIN_VERSION),
    );
    headers.insert(
        HeaderName::from_static("copilot-integration-id"),
        HeaderValue::from_static(COPILOT_INTEGRATION_ID),
    );
    headers
}

fn bearer(token: &str) -> Option<HeaderValue> {
    HeaderValue::from_str(&format!("Bearer {token}")).ok()
}

/// Largest GitHub/Copilot auth response accepted.  Token and device-code
/// payloads are small; the model catalogue is the largest.  Bounding the
/// read keeps a hostile or broken endpoint from filling memory.
const AUTH_BODY_LIMIT: usize = 1024 * 1024;

/// Read a JSON response body of at most [`AUTH_BODY_LIMIT`] bytes.  Callers
/// map the error to their own message; the body is never echoed.
async fn read_json_bounded(mut response: reqwest::Response) -> std::result::Result<Value, ()> {
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| ())? {
        if chunk.len() > AUTH_BODY_LIMIT.saturating_sub(body.len()) {
            return Err(());
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body).map_err(|_| ())
}

fn network_error(endpoint: &str, error: reqwest::Error) -> AuthError {
    AuthError::Network {
        endpoint: endpoint_label(endpoint),
        message: error
            .status()
            .map(|status| format!("HTTP status {}", status.as_u16()))
            .unwrap_or_else(|| "request failed".into()),
    }
}

fn endpoint_label(endpoint: &str) -> String {
    Url::parse(endpoint)
        .ok()
        .and_then(|url| url.host_str().map(str::to_owned))
        .unwrap_or_else(|| "GitHub".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn login_cache_waits_for_an_in_flight_refresh() {
        let dir = tempfile::tempdir().unwrap();
        let auth = CopilotAuth::new(AuthStore::new(dir.path().join("auth.json"))).unwrap();
        let guard = auth.refresh_lock.lock().await;
        let login = auth.clone();
        let fresh = CopilotCredential::new("access", "refresh", u64::MAX - 1, None, Vec::new());
        let expected = fresh.clone();
        let task = tokio::spawn(async move { login.cache_login(&fresh).await });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(!task.is_finished(), "login must queue behind refresh");
        assert!(auth.credential.lock().unwrap().is_none());
        drop(guard);
        task.await.unwrap().unwrap();
        assert_eq!(*auth.credential.lock().unwrap(), Some(expected));
    }

    #[test]
    fn normalizes_github_and_enterprise_domains() {
        assert_eq!(normalize_domain(None).unwrap(), None);
        assert_eq!(
            normalize_domain(Some("github.com")).unwrap(),
            Some("github.com".into())
        );
        assert_eq!(
            normalize_domain(Some("https://GHE.Example.com/")).unwrap(),
            Some("ghe.example.com".into())
        );
        assert!(normalize_domain(Some("https://ghe.example.com/path")).is_err());
    }

    #[test]
    fn constructs_github_endpoints() {
        let endpoints = CopilotEndpoints::for_domain(None).unwrap();
        assert_eq!(
            endpoints.device_code_url,
            "https://github.com/login/device/code"
        );
        assert_eq!(
            endpoints.access_token_url,
            "https://github.com/login/oauth/access_token"
        );
        assert_eq!(
            endpoints.copilot_token_url,
            "https://api.github.com/copilot_internal/v2/token"
        );
    }

    #[test]
    fn parses_proxy_endpoint_and_fallbacks() {
        assert_eq!(
            base_url_from_proxy_token("tid=x;proxy-ep=proxy.individual.githubcopilot.com;exp=1"),
            Some("https://api.individual.githubcopilot.com".into())
        );
        assert_eq!(
            copilot_base_url("no-proxy", Some("ghe.example.com")),
            "https://copilot-api.ghe.example.com"
        );
        assert_eq!(
            copilot_base_url("no-proxy", None),
            "https://api.individual.githubcopilot.com"
        );
    }

    #[test]
    fn untrusted_proxy_endpoints_fall_back_and_are_rejected() {
        // HTTP token-derived endpoints are never trusted for bearer use.
        assert_eq!(
            copilot_base_url(
                "tid=x;proxy-ep=http://proxy.individual.githubcopilot.com;exp=1",
                None
            ),
            "https://api.individual.githubcopilot.com"
        );
        let client = GithubCopilotClient::new().unwrap();
        assert!(
            client
                .proxy_endpoint("tid=x;proxy-ep=http://evil.example.com;exp=1")
                .is_err()
        );
        assert!(
            client
                .proxy_endpoint("tid=x;proxy-ep=https://evil.example.com@other.example.com;exp=1")
                .is_err()
        );
        assert_eq!(
            client
                .proxy_endpoint("tid=x;proxy-ep=proxy.individual.githubcopilot.com;exp=1")
                .unwrap(),
            "https://api.individual.githubcopilot.com"
        );
    }

    #[test]
    fn parses_billing_sku_from_token_metadata() {
        assert_eq!(
            sku_from_proxy_token("tid=x;sku=free_limited_copilot;chat=1"),
            Some("free_limited_copilot")
        );
        assert_eq!(sku_from_proxy_token("tid=x;sku="), None);
        assert_eq!(sku_from_proxy_token("tid=x;chat=1"), None);
    }

    #[test]
    fn filters_models_by_tool_support_and_policy() {
        let ids = parse_available_model_ids_value(
            &json!({"data": [
                {"id":"gpt-5.4", "model_picker_enabled":true, "policy":{"state":"enabled"}},
                {"id":"no-tools", "model_picker_enabled":true, "capabilities":{"supports":{"tool_calls":false}}},
                {"id":"disabled", "model_picker_enabled":true, "policy":{"state":"disabled"}},
                {"id":"policy-only", "policy":{"state":"enabled"}}
            ]}),
            false,
        )
        .unwrap();
        assert_eq!(ids, vec!["gpt-5.4"]);
        let fallback = parse_available_model_ids_value(
            &json!({"data": [{"id":"policy-only", "policy":{"state":"enabled"}}]}),
            true,
        )
        .unwrap();
        assert_eq!(fallback, vec!["policy-only"]);
    }

    #[test]
    fn parses_thinking_capabilities_per_model() {
        let thinking = parse_model_thinking_value(&json!({"data": [
            {"id":"claude-opus-4.7", "capabilities":{"supports":{
                "adaptive_thinking":true, "reasoning_effort":["low","medium","high"]}}},
            {"id":"claude-sonnet-4.5", "capabilities":{"supports":{
                "thinking":true, "min_thinking_budget":1024, "max_thinking_budget":32000}}},
            {"id":"half-budget", "capabilities":{"supports":{"max_thinking_budget":32000}}},
            {"id":"gpt-4.1", "capabilities":{"supports":{"tool_calls":true}}}
        ]}));
        assert_eq!(
            thinking.keys().collect::<Vec<_>>(),
            ["claude-opus-4.7", "claude-sonnet-4.5"]
        );
        assert_eq!(
            thinking["claude-opus-4.7"],
            CopilotModelThinking {
                adaptive: true,
                min_budget: None,
                max_budget: None,
                efforts: vec!["low".into(), "medium".into(), "high".into()],
            }
        );
        assert_eq!(thinking["claude-sonnet-4.5"].min_budget, Some(1024));
        assert_eq!(thinking["claude-sonnet-4.5"].max_budget, Some(32000));
        assert!(!thinking["claude-sonnet-4.5"].adaptive);
    }

    #[test]
    fn token_exchange_applies_refresh_skew_without_exposing_tokens() {
        let credential = parse_copilot_token(
            &json!({"token":"secret-access", "expires_at": 2_000_000}),
            "secret-refresh",
            None,
        )
        .unwrap();
        assert_eq!(credential.expires, 1_999_700_000);
        assert!(!format!("{credential:?}").contains("secret"));
    }

    #[tokio::test]
    async fn concurrent_refresh_single_flights_on_one_network_call() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        // Local fixture emulating a single-use rotating refresh token:
        // the FIRST `/copilot_internal/v2/token` exchange succeeds and
        // rotates the token; any SECOND exchange fails, so every waiter
        // must share the first waiter's result through the real
        // `ensure_valid` single-flight guard — not a reimplemented copy.
        let exchanges = std::sync::Arc::new(AtomicUsize::new(0));
        let exchanges_task = exchanges.clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let mut scratch = [0u8; 8192];
                let _ = socket.read(&mut scratch).await;
                let request = String::from_utf8_lossy(&scratch).into_owned();
                let (status, body) = if request.contains("/copilot_internal/v2/token") {
                    let n = exchanges_task.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        // First exchange rotates to a fresh single-use pair.
                        // `expires_at` is far-future seconds; the 5-minute
                        // skew still leaves the credential unexpired.
                        (
                            200,
                            r#"{"token":"access-rotated","expires_at":9999999999}"#.to_owned(),
                        )
                    } else {
                        // A second exchange means single-flight failed:
                        // the rotated refresh token is already spent.
                        (401, r#"{"error":"rotated token already used"}"#.to_owned())
                    }
                } else if request.contains("GET /models ") {
                    // Model enrichment succeeds so the persisted result is
                    // the fully-enriched credential every waiter saw.
                    (
                        200,
                        r#"{"data":[{"id":"gpt-5.4","model_picker_enabled":true}]}"#.to_owned(),
                    )
                } else {
                    (404, r#"{"error":"unexpected"}"#.to_owned())
                };
                let reason = if status == 200 { "OK" } else { "Error" };
                let head = format!(
                    "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(body.as_bytes()).await;
            }
        });
        let directory = tempfile::tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        // Expired credential so every waiter wants a refresh.
        store
            .save_copilot(&CopilotCredential::new(
                "access-old",
                "refresh-single-use",
                1,
                None,
                Vec::new(),
            ))
            .unwrap();
        let auth = CopilotAuth::new(store).unwrap().with_client_for_test(
            GithubCopilotClient::with_client_and_endpoints(
                reqwest::Client::new,
                CopilotEndpoints {
                    device_code_url: format!("http://{addr}/login/device/code"),
                    access_token_url: format!("http://{addr}/login/oauth/access_token"),
                    copilot_token_url: format!("http://{addr}/copilot_internal/v2/token"),
                },
            )
            .unwrap()
            .with_api_base_url_for_test(format!("http://{addr}")),
        );
        // N concurrent `ensure_valid` calls through the REAL refresh path.
        // A barrier releases them together so they pile onto the guard
        // while the first exchange is in flight.
        let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(8));
        let waiters = (0..8)
            .map(|_| {
                let auth = auth.clone();
                let barrier = barrier.clone();
                tokio::spawn(async move {
                    barrier.wait().await;
                    auth.ensure_valid().await.unwrap()
                })
            })
            .collect::<Vec<_>>();
        let mut results = Vec::new();
        for waiter in waiters {
            results.push(waiter.await.unwrap());
        }
        // One network exchange despite 8 concurrent waiters…
        assert_eq!(exchanges.load(Ordering::SeqCst), 1);
        // …every waiter shares the rotated credential…
        for credential in &results {
            assert_eq!(credential.access, "access-rotated");
            assert_eq!(credential.refresh, "refresh-single-use");
        }
        // …and the persisted credential equals what the waiters saw.
        let persisted = auth.store.copilot().unwrap().unwrap();
        assert_eq!(persisted.access, "access-rotated");
        assert_eq!(persisted.refresh, "refresh-single-use");
        assert_eq!(persisted.available_model_ids, vec!["gpt-5.4"]);
    }

    #[tokio::test]
    async fn hanging_model_discovery_does_not_block_token_refresh() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::sync::oneshot;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (models_started_tx, models_started_rx) = oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut token_socket, _) = listener.accept().await.unwrap();
            let mut scratch = [0u8; 8192];
            let read = token_socket.read(&mut scratch).await.unwrap();
            assert!(
                String::from_utf8_lossy(&scratch[..read]).contains("/copilot_internal/v2/token")
            );
            let body = r#"{"token":"access-new","expires_at":9999999999}"#;
            let header = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            token_socket.write_all(header.as_bytes()).await.unwrap();
            token_socket.write_all(body.as_bytes()).await.unwrap();
            drop(token_socket);

            let (mut models_socket, _) = listener.accept().await.unwrap();
            let read = models_socket.read(&mut scratch).await.unwrap();
            assert!(String::from_utf8_lossy(&scratch[..read]).contains("GET /models "));
            models_started_tx.send(()).unwrap();
            std::future::pending::<()>().await;
        });
        let directory = tempfile::tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        store
            .save_copilot(&CopilotCredential::new(
                "access-old",
                "refresh-old",
                1,
                None,
                vec!["saved-model".into()],
            ))
            .unwrap();
        let auth = CopilotAuth::new(store.clone())
            .unwrap()
            .with_client_for_test(
                GithubCopilotClient::with_client_and_endpoints(
                    reqwest::Client::new,
                    CopilotEndpoints {
                        device_code_url: format!("http://{addr}/login/device/code"),
                        access_token_url: format!("http://{addr}/login/oauth/access_token"),
                        copilot_token_url: format!("http://{addr}/copilot_internal/v2/token"),
                    },
                )
                .unwrap()
                .with_api_base_url_for_test(format!("http://{addr}")),
            );
        let first = tokio::spawn({
            let auth = auth.clone();
            async move { auth.ensure_valid().await }
        });
        tokio::time::timeout(Duration::from_secs(5), models_started_rx)
            .await
            .expect("optional models request did not start")
            .unwrap();
        let second = tokio::spawn({
            let auth = auth.clone();
            async move { auth.ensure_valid().await }
        });
        tokio::time::pause();
        tokio::time::advance(MODEL_DISCOVERY_TIMEOUT + Duration::from_millis(1)).await;
        let refreshed = first.await.unwrap().unwrap();
        assert_eq!(second.await.unwrap().unwrap(), refreshed);
        assert_eq!(refreshed.access, "access-new");
        assert_eq!(refreshed.available_model_ids, vec!["saved-model"]);
        assert_eq!(store.copilot().unwrap().unwrap(), refreshed);
        server.abort();
        let _ = server.await;
    }

    /// AUTH-2: two handles on one store (two processes, two agent
    /// instances) racing `ensure_valid` still produce one exchange: the
    /// loser adopts the winner's persisted rotation via the reload-
    /// recheck guard instead of exchanging a second time. (True
    /// simultaneity could still double-exchange — separate guards, one
    /// file — but compare-and-save then keeps the loser's stale
    /// completion from overwriting the winner; the single-use fixture
    /// would reject it with 401. What this test pins is the
    /// reload-recheck path: a handle whose guard acquisition lands after
    /// the winner's persist never hits the network.)
    #[tokio::test]
    async fn two_handles_racing_refresh_share_one_exchange() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let exchanges = std::sync::Arc::new(AtomicUsize::new(0));
        let exchanges_task = exchanges.clone();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let mut scratch = [0u8; 8192];
                let _ = socket.read(&mut scratch).await;
                let request = String::from_utf8_lossy(&scratch).into_owned();
                let (status, body) = if request.contains("/copilot_internal/v2/token") {
                    let n = exchanges_task.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        // Hold the first exchange open so the second handle
                        // starts its own exchange concurrently.
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        (
                            200,
                            r#"{"token":"access-winner","expires_at":9999999999}"#.to_owned(),
                        )
                    } else {
                        (401, r#"{"error":"rotated token already used"}"#.to_owned())
                    }
                } else if request.contains("GET /models ") {
                    (
                        200,
                        r#"{"data":[{"id":"gpt-5.4","model_picker_enabled":true}]}"#.to_owned(),
                    )
                } else {
                    (404, r#"{"error":"unexpected"}"#.to_owned())
                };
                let reason = if status == 200 { "OK" } else { "Error" };
                let head = format!(
                    "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(body.as_bytes()).await;
            }
        });
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("auth.json");
        AuthStore::new(path.clone())
            .save_copilot(&CopilotCredential::new(
                "access-old",
                "refresh-single-use",
                1,
                None,
                Vec::new(),
            ))
            .unwrap();
        let client = || {
            GithubCopilotClient::with_client_and_endpoints(
                reqwest::Client::new,
                CopilotEndpoints {
                    device_code_url: format!("http://{addr}/login/device/code"),
                    access_token_url: format!("http://{addr}/login/oauth/access_token"),
                    copilot_token_url: format!("http://{addr}/copilot_internal/v2/token"),
                },
            )
            .unwrap()
            .with_api_base_url_for_test(format!("http://{addr}"))
        };
        // Two independent handles, one shared file — the closest a unit
        // test gets to two processes. Separate caches, separate guards.
        let first = CopilotAuth::new(AuthStore::new(path.clone()))
            .unwrap()
            .with_client_for_test(client());
        let second = CopilotAuth::new(AuthStore::new(path.clone()))
            .unwrap()
            .with_client_for_test(client());
        let barrier = std::sync::Arc::new(tokio::sync::Barrier::new(2));
        let first_task = tokio::spawn({
            let first = first.clone();
            let barrier = barrier.clone();
            async move {
                barrier.wait().await;
                first.ensure_valid().await
            }
        });
        let second_task = tokio::spawn({
            let second = second.clone();
            let barrier = barrier.clone();
            async move {
                barrier.wait().await;
                // Let the winner's persist land first so the loser's
                // reload-recheck path is deterministic: it must adopt
                // the winner's unexpired rotation with no new exchange.
                // (The exchange itself cannot be delayed past the
                // winner's persist — both handles race it — but the
                // loser's guard acquisition can.)
                tokio::time::sleep(Duration::from_millis(300)).await;
                second.ensure_valid().await
            }
        });
        let (first_result, second_result) = tokio::join!(first_task, second_task);
        let first_result = first_result.unwrap().unwrap();
        assert_eq!(first_result.access, "access-winner");
        // The loser adopted the winner's persisted rotation instead of
        // exchanging a second time: one network exchange total.
        let second_result = second_result.unwrap().unwrap();
        assert_eq!(second_result.access, "access-winner");
        assert_eq!(exchanges.load(Ordering::SeqCst), 1);
        let persisted = AuthStore::new(path).copilot().unwrap().unwrap();
        assert_eq!(persisted.access, "access-winner");
    }

    #[tokio::test]
    async fn model_discovery_cannot_restore_token_rotated_during_request() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (arrived_tx, arrived_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 8192];
            let bytes = socket.read(&mut request).await.unwrap();
            assert!(String::from_utf8_lossy(&request[..bytes]).contains("GET /models "));
            arrived_tx.send(()).unwrap();
            release_rx.await.unwrap();
            let body = r#"{"data":[{"id":"stale-model","model_picker_enabled":true}]}"#;
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(body.as_bytes()).await.unwrap();
        });
        let directory = tempfile::tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        let expires = 9_999_999_999_000;
        store
            .save_copilot(&CopilotCredential::new(
                "old-access",
                "old-refresh",
                expires,
                None,
                vec!["old-model".into()],
            ))
            .unwrap();
        let client = GithubCopilotClient::new()
            .unwrap()
            .with_api_base_url_for_test(format!("http://{addr}"));
        let auth = CopilotAuth::new(store.clone())
            .unwrap()
            .with_client_for_test(client);
        let task = tokio::spawn({
            let auth = auth.clone();
            async move { auth.refresh_available_model_ids().await }
        });
        tokio::time::timeout(Duration::from_secs(5), arrived_rx)
            .await
            .expect("model request did not reach fixture")
            .unwrap();
        store
            .save_copilot(&CopilotCredential::new(
                "new-access",
                "new-refresh",
                expires,
                None,
                vec!["new-model".into()],
            ))
            .unwrap();
        release_tx.send(()).unwrap();
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(5), task)
                .await
                .expect("model refresh did not complete")
                .unwrap()
                .unwrap(),
            vec!["new-model"]
        );
        server.await.unwrap();
        let persisted = store.copilot().unwrap().unwrap();
        assert_eq!(persisted.access, "new-access");
        assert_eq!(persisted.refresh, "new-refresh");
        assert_eq!(auth.credential().unwrap().unwrap(), persisted);
    }

    #[tokio::test]
    async fn independent_copilot_handles_adopt_rotated_disk_token() {
        let directory = tempfile::tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        let old = CopilotCredential::new("old", "refresh-old", u64::MAX - 1, None, vec![]);
        store.save_copilot(&old).unwrap();
        let first = CopilotAuth::new(store.clone()).unwrap();
        let second = CopilotAuth::new(store.clone()).unwrap();
        let newer = CopilotCredential::new("new", "refresh-new", u64::MAX, None, vec![]);
        store.save_copilot(&newer).unwrap();
        assert_eq!(first.ensure_valid().await.unwrap(), newer);
        assert_eq!(second.refresh().await.unwrap(), newer);
        assert_eq!(first.credential().unwrap(), Some(newer.clone()));
        assert_eq!(second.credential().unwrap(), Some(newer));
    }

    #[tokio::test]
    async fn unreadable_copilot_store_does_not_fall_back_to_cache() {
        let directory = tempfile::tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        store
            .save_copilot(&CopilotCredential::new(
                "old",
                "refresh-old",
                u64::MAX,
                None,
                vec![],
            ))
            .unwrap();
        let auth = CopilotAuth::new(store.clone()).unwrap();
        std::fs::write(store.path(), "invalid JSON").unwrap();
        assert!(auth.ensure_valid().await.is_err());
        assert!(auth.refresh().await.is_err());
    }

    /// AUTH-3: a failing model catalogue still leaves a usable persisted
    /// credential. The fixture's `/models` endpoint fails (500); login
    /// must return the exchanged credential anyway, `Finished` must
    /// fire, and the store must hold the pre-discovery credential — not
    /// an enrichment failure. (A hang would exercise the same swallow
    /// path via the 15s discovery timeout, but failing fast keeps the
    /// suite fast; the timeout itself is covered by construction.)
    #[tokio::test]
    async fn model_list_failure_still_leaves_a_usable_persisted_credential() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let mut scratch = [0u8; 8192];
                let _ = socket.read(&mut scratch).await;
                let request = String::from_utf8_lossy(&scratch).into_owned();
                // Device + access-token polls succeed immediately;
                // exchange mints the Copilot token; `/models` hangs so
                // discovery can only resolve via the login timeout.
                let reply = if request.contains("POST /login/device/code ") {
                    (
                        200,
                        serde_json::json!({
                            "device_code": "device-1",
                            "user_code": "ABCD-EFGH",
                            "verification_uri": "https://github.com/login/device",
                            "expires_in": 900,
                            "interval": 0,
                        })
                        .to_string(),
                    )
                } else if request.contains("POST /login/oauth/access_token ") {
                    (
                        200,
                        r#"{"access_token":"github-token","token_type":"bearer"}"#.to_owned(),
                    )
                } else if request.contains("/copilot_internal/v2/token") {
                    (
                        200,
                        r#"{"token":"access-login","expires_at":9999999999}"#.to_owned(),
                    )
                } else if request.contains("GET /models ") {
                    // Fail the catalogue: discovery swallows the error
                    // and login keeps the pre-discovery credential.
                    (500, r#"{"error":"catalogue unavailable"}"#.to_owned())
                } else {
                    (404, r#"{"error":"unexpected"}"#.to_owned())
                };
                let (status, body) = reply;
                let reason = if status == 200 { "OK" } else { "Error" };
                let head = format!(
                    "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(body.as_bytes()).await;
            }
        });
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("auth.json");
        let client = GithubCopilotClient::with_client_and_endpoints(
            reqwest::Client::new,
            CopilotEndpoints {
                device_code_url: format!("http://{addr}/login/device/code"),
                access_token_url: format!("http://{addr}/login/oauth/access_token"),
                copilot_token_url: format!("http://{addr}/copilot_internal/v2/token"),
            },
        )
        .unwrap()
        .with_api_base_url_for_test(format!("http://{addr}"));
        let auth = CopilotAuth::new(AuthStore::new(path.clone()))
            .unwrap()
            .with_client_for_test(client);
        let mut events = Vec::new();
        let credential = tokio::time::timeout(
            Duration::from_secs(60),
            auth.login_with_events(None, &CancellationToken::new(), |event| {
                events.push(event);
            }),
        )
        .await
        .expect("login must resolve via the discovery timeout, not hang")
        .unwrap();
        // Returned credential is the exchanged token, unenriched…
        assert_eq!(credential.access, "access-login");
        assert!(credential.available_model_ids.is_empty());
        // …and the persisted credential matches: usable without models.
        let persisted = AuthStore::new(path).copilot().unwrap().unwrap();
        assert_eq!(persisted.access, "access-login");
        assert_eq!(persisted.refresh, "github-token");
        assert!(persisted.available_model_ids.is_empty());
        assert!(events.contains(&AuthEvent::Started));
        assert!(events.contains(&AuthEvent::Finished));
    }
}
