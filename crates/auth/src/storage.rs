//! Private, provider-keyed credential storage.
//!
//! The normal Harness TOML configuration and session files deliberately do
//! not contain credentials.  This module owns `auth.json` and performs
//! read-modify-write updates so an OAuth flow cannot discard credentials for a
//! different provider.

use crate::error::{AuthError, Result, io_error};
use fs2::FileExt;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime};

pub const COPILOT_PROVIDER_KEY: &str = "github-copilot";
/// Isolated subscription credential namespace.
pub const ANTHROPIC_SUBSCRIPTION_PROVIDER_KEY: &str = "anthropic-subscription";
/// Provider key used by ChatGPT/Codex OAuth credentials.
pub const OPENAI_CODEX_PROVIDER_KEY: &str = "openai-codex";
const LOCK_WAIT: Duration = Duration::from_millis(10);
const LOCK_ATTEMPTS: usize = 200;
/// Longest wait for another process's refresh exchange. One exchange is
/// bounded by the 30-second OAuth client timeout, so this covers a full
/// exchange plus its compare-and-save.
const REFRESH_LEASE_WAIT: Duration = Duration::from_secs(45);
const REFRESH_LEASE_POLL: Duration = Duration::from_millis(25);

// Test-only fault injection for fail-closed hardening (SESSION-4).
//
// Running as root makes real `chmod`/`fsync` failures hard to trigger, so
// tests force them deterministically through these thread-local flags.
// Each flag makes one hardening step return the same `AuthError::Io`
// it would return for a real OS failure, proving callers propagate instead
// of silently continuing. Production builds contain no hook: every item
// here is `#[cfg(test)]` and the checks below compile out otherwise.
// Thread-local (not process-global) so parallel tests cannot interfere.
// (Plain `//` comments: `thread_local!` is a macro invocation, which
// rustdoc denies `///` docs on.)
#[cfg(test)]
thread_local! {
    static INJECT_SECURE_DIR_FAILURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static INJECT_SECURE_FILE_FAILURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    static INJECT_SYNC_PARENT_FAILURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Whether directory permission repair should fail. Test-only.
#[cfg(test)]
fn injected_secure_dir_failure() -> bool {
    INJECT_SECURE_DIR_FAILURE.with(|flag| flag.get())
}

/// Whether file permission repair should fail. Test-only.
#[cfg(test)]
fn injected_secure_file_failure() -> bool {
    INJECT_SECURE_FILE_FAILURE.with(|flag| flag.get())
}

/// Whether parent-directory sync should fail. Test-only.
#[cfg(test)]
fn injected_sync_parent_failure() -> bool {
    INJECT_SYNC_PARENT_FAILURE.with(|flag| flag.get())
}

/// Hold hardening-failure flags for a fail-closed test and clear them on
/// drop (including on panic) so no later test on this thread observes a
/// stale injection.
#[cfg(test)]
struct HardeningFaultGuard;

#[cfg(test)]
impl HardeningFaultGuard {
    fn new(secure_dir: bool, secure_file: bool, sync_parent: bool) -> Self {
        INJECT_SECURE_DIR_FAILURE.with(|flag| flag.set(secure_dir));
        INJECT_SECURE_FILE_FAILURE.with(|flag| flag.set(secure_file));
        INJECT_SYNC_PARENT_FAILURE.with(|flag| flag.set(sync_parent));
        Self
    }
}

#[cfg(test)]
impl Drop for HardeningFaultGuard {
    fn drop(&mut self) {
        INJECT_SECURE_DIR_FAILURE.with(|flag| flag.set(false));
        INJECT_SECURE_FILE_FAILURE.with(|flag| flag.set(false));
        INJECT_SYNC_PARENT_FAILURE.with(|flag| flag.set(false));
    }
}

/// Credentials persisted by the GitHub Copilot OAuth flow.
///
/// `access` is the short-lived Copilot token and `refresh` is the GitHub OAuth
/// token.  `expires` is a Unix timestamp in milliseconds after the refresh
/// skew has been applied.  The custom `Debug` implementation below prevents
/// either token from appearing in logs or test diagnostics.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CopilotCredential {
    #[serde(rename = "type")]
    pub credential_type: String,
    pub access: String,
    pub refresh: String,
    #[serde(default)]
    pub expires: u64,
    #[serde(rename = "enterpriseUrl", default)]
    pub enterprise_url: Option<String>,
    #[serde(rename = "availableModelIds", default)]
    pub available_model_ids: Vec<String>,
    /// Extended-thinking capabilities per model id, from the same `/models`
    /// response as `available_model_ids`. Absent in credentials saved before
    /// the field existed, so the provider keeps a static fallback.
    #[serde(
        rename = "modelThinking",
        default,
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub model_thinking: BTreeMap<String, CopilotModelThinking>,
}

/// Extended-thinking support Copilot reports for one model
/// (`capabilities.supports` in `/models`). The request shape depends on it:
/// adaptive models take `thinking: {type: "adaptive"}` plus an optional
/// effort, older models an explicit token budget within these bounds.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct CopilotModelThinking {
    /// `adaptive_thinking`: the model decides how much to think.
    #[serde(default)]
    pub adaptive: bool,
    /// `min_thinking_budget`, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_budget: Option<u32>,
    /// `max_thinking_budget`, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_budget: Option<u32>,
    /// `reasoning_effort`: accepted `output_config.effort` values.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub efforts: Vec<String>,
}

impl Default for CopilotCredential {
    fn default() -> Self {
        Self::new("", "", 0, None, Vec::new())
    }
}

impl CopilotCredential {
    pub fn new(
        access: impl Into<String>,
        refresh: impl Into<String>,
        expires: u64,
        enterprise_url: Option<String>,
        available_model_ids: Vec<String>,
    ) -> Self {
        Self {
            credential_type: "oauth".into(),
            access: access.into(),
            refresh: refresh.into(),
            expires,
            enterprise_url,
            available_model_ids,
            model_thinking: BTreeMap::new(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.credential_type == "oauth"
            && !self.access.trim().is_empty()
            && !self.refresh.trim().is_empty()
    }

    /// `expires == 0` is treated as expired.  It is useful for old or
    /// hand-written auth files to fail with an actionable refresh/login error
    /// rather than sending an unknown token to the API.
    pub fn is_expired(&self) -> bool {
        self.expires == 0 || self.expires <= unix_millis()
    }

    pub fn redacted(&self) -> RedactedCredential<'_> {
        RedactedCredential(self)
    }
}

impl fmt::Debug for CopilotCredential {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.redacted().fmt(formatter)
    }
}

/// Private Anthropic subscription OAuth tokens and optional login identity.
/// Expiration is a Unix timestamp in milliseconds.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AnthropicSubscriptionCredential {
    #[serde(rename = "type")]
    pub credential_type: String,
    pub access: String,
    pub refresh: String,
    pub expires: u64,
    #[serde(rename = "accountId")]
    pub account_id: String,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub org_id: Option<String>,
    #[serde(default)]
    pub org_name: Option<String>,
}

impl AnthropicSubscriptionCredential {
    pub fn new(
        access: impl Into<String>,
        refresh: impl Into<String>,
        expires: u64,
        account_id: impl Into<String>,
    ) -> Self {
        Self {
            credential_type: "oauth".into(),
            access: access.into(),
            refresh: refresh.into(),
            expires,
            account_id: account_id.into(),
            email: None,
            org_id: None,
            org_name: None,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.credential_type == "oauth"
            && !self.access.trim().is_empty()
            && !self.refresh.trim().is_empty()
    }

    pub fn is_expired(&self) -> bool {
        self.expires == 0 || self.expires <= unix_millis().saturating_add(60_000)
    }

    /// Returns whether two credentials describe the same persisted Anthropic subscription
    /// generation. The generation is the token triple (access, refresh,
    /// expiry); account id, email, and organisation are metadata and never
    /// part of identity, matching [`Self::is_newer_generation_than`].
    pub fn has_same_generation(&self, other: &Self) -> bool {
        self.access == other.access
            && self.refresh == other.refresh
            && self.expires == other.expires
    }

    /// Whether this is a valid generation newer than `previous`.
    ///
    /// There is no sequence number in the on-disk format, so a token or
    /// account change is treated as a new generation. For an otherwise
    /// identical credential, only an extended expiry is newer; retaining a
    /// locally cached credential with a later expiry avoids adopting an older
    /// disk write. Callers still require the persisted value to be complete
    /// before using this comparison.
    pub fn is_newer_generation_than(&self, previous: &Self) -> bool {
        self.is_complete()
            && !self.is_expired()
            && (self.access != previous.access
                || self.refresh != previous.refresh
                || self.expires > previous.expires)
    }
}

impl fmt::Debug for AnthropicSubscriptionCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicSubscriptionCredential")
            .field("credential_type", &self.credential_type)
            .field("access", &"<redacted>")
            .field("refresh", &"<redacted>")
            .field("expires", &self.expires)
            .field("account_id", &self.account_id)
            .finish()
    }
}

/// OAuth credentials used by the ChatGPT Codex subscription endpoint.
/// Expiration is a Unix timestamp in milliseconds.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OpenAiCodexCredential {
    #[serde(rename = "type")]
    pub credential_type: String,
    pub access: String,
    pub refresh: String,
    pub expires: u64,
    #[serde(rename = "accountId")]
    pub account_id: String,
}

impl OpenAiCodexCredential {
    pub fn new(
        access: impl Into<String>,
        refresh: impl Into<String>,
        expires: u64,
        account_id: impl Into<String>,
    ) -> Self {
        Self {
            credential_type: "oauth".into(),
            access: access.into(),
            refresh: refresh.into(),
            expires,
            account_id: account_id.into(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.credential_type == "oauth"
            && !self.access.trim().is_empty()
            && !self.refresh.trim().is_empty()
            && !self.account_id.trim().is_empty()
    }

    pub fn is_expired(&self) -> bool {
        self.expires == 0 || self.expires <= unix_millis().saturating_add(60_000)
    }

    /// Returns whether two credentials describe the same persisted Codex
    /// generation. Token values, expiry, and account identity all belong to
    /// the generation; the credential type is validated separately.
    pub fn has_same_generation(&self, other: &Self) -> bool {
        self.access == other.access
            && self.refresh == other.refresh
            && self.expires == other.expires
            && self.account_id == other.account_id
    }

    /// Whether this is a valid generation newer than `previous`.
    ///
    /// There is no sequence number in the on-disk format, so a token or
    /// account change is treated as a new generation. For an otherwise
    /// identical credential, only an extended expiry is newer; retaining a
    /// locally cached credential with a later expiry avoids adopting an older
    /// disk write. Callers still require the persisted value to be complete
    /// before using this comparison.
    pub fn is_newer_generation_than(&self, previous: &Self) -> bool {
        self.is_complete()
            && !self.is_expired()
            && (self.access != previous.access
                || self.refresh != previous.refresh
                || self.account_id != previous.account_id
                || self.expires > previous.expires)
    }
}

impl fmt::Debug for OpenAiCodexCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCodexCredential")
            .field("credential_type", &self.credential_type)
            .field("access", &"<redacted>")
            .field("refresh", &"<redacted>")
            .field("expires", &self.expires)
            .field("account_id", &self.account_id)
            .finish()
    }
}

/// A deliberately non-secret view useful in diagnostics.
pub struct RedactedCredential<'a>(&'a CopilotCredential);

impl fmt::Debug for RedactedCredential<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CopilotCredential")
            .field("credential_type", &self.0.credential_type)
            .field("access", &"<redacted>")
            .field("refresh", &"<redacted>")
            .field("expires", &self.0.expires)
            .field("enterprise_url", &self.0.enterprise_url)
            .field("available_model_ids", &self.0.available_model_ids)
            .field("model_thinking", &self.0.model_thinking)
            .finish()
    }
}

/// Per-provider policy for the shared load/save paths in [`AuthStore`].
///
/// Every provider shares the same locking, private-permission, and
/// read-modify-write mechanics; only the key, the error text, and the
/// compare-and-save rule differ, so those are the only things captured here.
trait StoredCredential: Serialize + DeserializeOwned + Clone {
    /// Entry name in `auth.json`.
    const PROVIDER_KEY: &'static str;

    /// Whether the credential carries every field a provider request needs.
    fn has_oauth_fields(&self) -> bool;

    /// Error returned when a stored or to-be-saved credential is incomplete.
    fn missing_fields() -> AuthError;

    /// Map a decode failure without ever quoting serde's message, which can
    /// contain stored token values.
    fn decode_error(path: &Path, error: &serde_json::Error) -> AuthError {
        AuthError::json(path, error)
    }

    /// Whether the persisted `stored` value is still the generation a refresh
    /// started from, so its result may replace it.
    fn is_current(stored: &Self, expected: &Self) -> bool;

    /// Called under the auth-file lock once `stored` is known to be current,
    /// before `new` replaces it. Lets a provider keep metadata that was
    /// updated on disk (and untouched by the refresh) while the exchange
    /// was in flight. Metadata is not part of generation identity.
    fn carry_over_metadata(_stored: &Self, _expected: &Self, _new: &mut Self) {}
}

impl StoredCredential for CopilotCredential {
    const PROVIDER_KEY: &'static str = COPILOT_PROVIDER_KEY;

    fn has_oauth_fields(&self) -> bool {
        self.is_complete()
    }

    fn missing_fields() -> AuthError {
        AuthError::InvalidCredential("credential is missing its OAuth token fields".into())
    }

    /// The token triple (access, refresh, expiry) is the generation;
    /// enrichment such as `available_model_ids` is not, so model-list
    /// updates keep matching.
    fn is_current(stored: &Self, expected: &Self) -> bool {
        stored.access == expected.access
            && stored.refresh == expected.refresh
            && stored.expires == expected.expires
    }
}

impl StoredCredential for AnthropicSubscriptionCredential {
    const PROVIDER_KEY: &'static str = ANTHROPIC_SUBSCRIPTION_PROVIDER_KEY;

    fn has_oauth_fields(&self) -> bool {
        self.is_complete()
    }

    fn missing_fields() -> AuthError {
        AuthError::InvalidCredential(
            "Anthropic subscription credential is missing OAuth fields".into(),
        )
    }

    fn decode_error(_path: &Path, _error: &serde_json::Error) -> AuthError {
        AuthError::InvalidCredential(
            "Anthropic subscription credential has invalid OAuth fields".into(),
        )
    }

    fn is_current(stored: &Self, expected: &Self) -> bool {
        stored.is_complete() && stored.has_same_generation(expected)
    }

    fn carry_over_metadata(stored: &Self, expected: &Self, new: &mut Self) {
        if new.account_id == expected.account_id {
            new.account_id = stored.account_id.clone();
        }
        if new.email == expected.email {
            new.email = stored.email.clone();
        }
        if new.org_id == expected.org_id {
            new.org_id = stored.org_id.clone();
        }
        if new.org_name == expected.org_name {
            new.org_name = stored.org_name.clone();
        }
    }
}

impl StoredCredential for OpenAiCodexCredential {
    const PROVIDER_KEY: &'static str = OPENAI_CODEX_PROVIDER_KEY;

    fn has_oauth_fields(&self) -> bool {
        self.is_complete()
    }

    fn missing_fields() -> AuthError {
        AuthError::InvalidCredential("OpenAI Codex credential is missing OAuth fields".into())
    }

    fn is_current(stored: &Self, expected: &Self) -> bool {
        stored.is_complete() && stored.has_same_generation(expected)
    }
}

/// Provider-keyed values from `auth.json`.  Unknown providers are kept as raw
/// JSON so a Harness update cannot erase credentials written by another tool.
pub type AuthEntries = BTreeMap<String, serde_json::Value>;

/// The path of the Harness configuration directory, shared by auth and the
/// normal TOML configuration.
pub fn config_dir() -> PathBuf {
    if let Some(path) = non_empty_env_path("HARNESS_CONFIG_DIR") {
        return path;
    }
    if let Some(path) = non_empty_env_path("XDG_CONFIG_HOME") {
        return path.join("harness");
    }
    home_dir()
        .map(|home| home.join(".config").join("harness"))
        .unwrap_or_else(|| PathBuf::from(".config").join("harness"))
}

pub fn auth_path() -> PathBuf {
    config_dir().join("auth.json")
}

/// Filesystem-backed auth storage.  Constructing it does not touch disk.
#[derive(Clone)]
pub struct AuthStore {
    path: PathBuf,
}

impl fmt::Debug for AuthStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AuthStore")
            .field("path", &self.path)
            .finish()
    }
}

impl Default for AuthStore {
    fn default() -> Self {
        Self::new(auth_path())
    }
}

impl AuthStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn anthropic_subscription(&self) -> Result<Option<AnthropicSubscriptionCredential>> {
        self.load_provider()
    }

    pub fn save_anthropic_subscription(
        &self,
        credential: &AnthropicSubscriptionCredential,
    ) -> Result<()> {
        self.save_provider(credential)
    }

    /// Replace a subscription credential only if the persisted generation is still
    /// the one used for the exchange. This compare-and-save runs under the
    /// same auth-file lock as ordinary updates, preventing a delayed refresh
    /// in another process from overwriting a newer token or expiry generation.
    pub fn save_anthropic_subscription_if_current(
        &self,
        expected: &AnthropicSubscriptionCredential,
        credential: &AnthropicSubscriptionCredential,
    ) -> Result<bool> {
        self.save_provider_if_current(expected, credential)
    }

    pub fn openai_codex(&self) -> Result<Option<OpenAiCodexCredential>> {
        self.load_provider()
    }

    pub fn save_openai_codex(&self, credential: &OpenAiCodexCredential) -> Result<()> {
        self.save_provider(credential)
    }

    /// Replace a Codex credential only if the persisted generation is still
    /// the one used for the exchange. This compare-and-save runs under the
    /// same auth-file lock as ordinary updates, preventing a delayed refresh
    /// in another process from overwriting a newer token or expiry generation.
    pub fn save_openai_codex_if_current(
        &self,
        expected: &OpenAiCodexCredential,
        credential: &OpenAiCodexCredential,
    ) -> Result<bool> {
        self.save_provider_if_current(expected, credential)
    }

    pub fn copilot(&self) -> Result<Option<CopilotCredential>> {
        self.load_provider()
    }

    /// Update one provider while retaining all unrelated entries.  The lock is
    /// held across the read and atomic replacement, which prevents concurrent
    /// login processes from losing one another's credentials.  Directories
    /// and files are created private (`0o700`/`0o600` on Unix) at creation
    /// time; permission and parent-sync failures fail closed.
    pub fn save_provider_value(&self, provider: &str, value: serde_json::Value) -> Result<()> {
        if provider.trim().is_empty() {
            return Err(AuthError::InvalidCredential(
                "provider name cannot be empty".into(),
            ));
        }
        let parent = self.parent_dir();
        private_dir_all(&parent)?;
        ensure_private_directory(&parent)?;
        let _lock = AuthFileLock::acquire(&self.path)?;
        let mut entries = self.load_unlocked()?;
        entries.insert(provider.to_owned(), value);
        self.write_unlocked(&entries)
    }

    pub fn save_copilot(&self, credential: &CopilotCredential) -> Result<()> {
        self.save_provider(credential)
    }

    /// Compare-and-save the result of a Copilot refresh under the auth-file
    /// lock, so separate processes cannot overwrite a newer token generation.
    pub fn save_copilot_if_current(
        &self,
        expected: &CopilotCredential,
        credential: &CopilotCredential,
    ) -> Result<bool> {
        self.save_provider_if_current(expected, credential)
    }

    /// Read and validate one provider's credential. Absence is `Ok(None)`;
    /// a present but undecodable or incomplete entry is an error rather than
    /// a silent logout, so a damaged file is surfaced instead of overwritten.
    fn load_provider<T: StoredCredential>(&self) -> Result<Option<T>> {
        let entries = self.load_unlocked()?;
        let Some(value) = entries.get(T::PROVIDER_KEY) else {
            return Ok(None);
        };
        let credential = serde_json::from_value::<T>(value.clone())
            .map_err(|source| T::decode_error(&self.path, &source))?;
        if !credential.has_oauth_fields() {
            return Err(T::missing_fields());
        }
        Ok(Some(credential))
    }

    /// Validate and serialize a credential before any disk work, so an
    /// incomplete credential is never written over a usable one.
    fn encode_provider<T: StoredCredential>(&self, credential: &T) -> Result<serde_json::Value> {
        if !credential.has_oauth_fields() {
            return Err(T::missing_fields());
        }
        serde_json::to_value(credential).map_err(|source| AuthError::json(&self.path, &source))
    }

    /// Unconditionally replace one provider's credential under the file lock.
    fn save_provider<T: StoredCredential>(&self, credential: &T) -> Result<()> {
        let value = self.encode_provider(credential)?;
        self.save_provider_value(T::PROVIDER_KEY, value)
    }

    /// Replace one provider's credential only while the stored entry still
    /// matches `expected` per [`StoredCredential::is_current`]. An entry that
    /// no longer decodes counts as changed, so the refresh result is dropped.
    fn save_provider_if_current<T: StoredCredential>(
        &self,
        expected: &T,
        credential: &T,
    ) -> Result<bool> {
        self.encode_provider(credential)?;
        self.save_provider_value_if_current(T::PROVIDER_KEY, |current| {
            let Some(stored) = current
                .and_then(|value| serde_json::from_value::<T>(value.clone()).ok())
                .filter(|stored| T::is_current(stored, expected))
            else {
                return Ok(None);
            };
            let mut merged = credential.clone();
            T::carry_over_metadata(&stored, expected, &mut merged);
            self.encode_provider(&merged).map(Some)
        })
    }

    fn save_provider_value_if_current(
        &self,
        provider: &str,
        replacement: impl FnOnce(Option<&serde_json::Value>) -> Result<Option<serde_json::Value>>,
    ) -> Result<bool> {
        let parent = self.parent_dir();
        private_dir_all(&parent)?;
        ensure_private_directory(&parent)?;
        let _lock = AuthFileLock::acquire(&self.path)?;
        let mut entries = self.load_unlocked()?;
        let Some(value) = replacement(entries.get(provider))? else {
            return Ok(false);
        };
        entries.insert(provider.to_owned(), value);
        self.write_unlocked(&entries)?;
        Ok(true)
    }

    fn parent_dir(&self) -> PathBuf {
        self.path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf()
    }

    fn load_unlocked(&self) -> Result<AuthEntries> {
        let mut file = match fs::File::open(&self.path) {
            Ok(file) => {
                // Reading an auth file is also an opportunity to repair a
                // permissive mode left by an older Harness version. Reads
                // happen on every provider request, so no chmod or
                // directory fsync is paid when the mode is already private.
                secure_open_file(&file, &self.path)?;
                file
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(BTreeMap::new());
            }
            Err(source) => return Err(io_error("read auth file", &self.path, source)),
        };
        let mut contents = String::new();
        file.read_to_string(&mut contents)
            .map_err(|source| io_error("read auth file", &self.path, source))?;
        if contents.trim().is_empty() {
            return Ok(BTreeMap::new());
        }
        serde_json::from_str(&contents).map_err(|source| AuthError::json(&self.path, &source))
    }

    fn write_unlocked(&self, entries: &AuthEntries) -> Result<()> {
        let parent = self.parent_dir();
        private_dir_all(&parent)?;
        ensure_private_directory(&parent)?;
        let contents = serde_json::to_string_pretty(entries)
            .map_err(|source| AuthError::json(&self.path, &source))?;
        let temp = temporary_path(&self.path);
        let result = (|| -> Result<()> {
            let mut file = private_file(&temp)?;
            file.write_all(contents.as_bytes())
                .and_then(|_| file.write_all(b"\n"))
                .and_then(|_| file.flush())
                .and_then(|_| file.sync_all())
                .map_err(|source| io_error("write temporary auth file", &temp, source))?;
            drop(file);
            fs::rename(&temp, &self.path)
                .map_err(|source| io_error("replace auth file", &self.path, source))?;
            ensure_private_file(&self.path)?;
            sync_parent(&parent)?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temp);
        }
        result
    }
}

static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn temporary_path(path: &Path) -> PathBuf {
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("auth.json");
    path.with_file_name(format!(".{name}.tmp-{}-{sequence}", std::process::id()))
}

pub(crate) fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

fn home_dir() -> Option<PathBuf> {
    non_empty_env_path("HOME").or_else(|| non_empty_env_path("USERPROFILE"))
}

fn non_empty_env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// Fail-closed private-path helpers, mirroring the session store design so
/// both writers share one reviewed scheme: create private at creation time
/// on Unix (`0o700` dirs / `0o600` files), propagate permission and
/// parent-sync failures, and document that Windows inherits the parent
/// directory's ACLs instead of claiming unenforced privacy.
fn private_dir_all(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder
            .create(path)
            .map_err(|source| io_error("create auth directory", path, source))?;
        ensure_private_directory(path)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(path)
            .map_err(|source| io_error("create auth directory", path, source))?;
        sync_parent(path)?;
        Ok(())
    }
}

fn ensure_private_directory(path: &Path) -> Result<()> {
    // Fail-closed test hook: simulate an OS permission failure before any
    // repair so tests prove saves propagate instead of continuing with a
    // permissive directory. Only active under `#[cfg(test)]` injection.
    #[cfg(test)]
    if injected_secure_dir_failure() {
        return Err(io_error(
            "secure auth directory",
            path,
            std::io::Error::other("injected directory permission failure"),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Do not change the mode of whatever a symlink points at. A
        // symlinked config directory is a common dotfiles setup, so it is
        // left as the user configured it rather than treated as an error.
        let metadata = fs::symlink_metadata(path)
            .map_err(|source| io_error("stat auth directory", path, source))?;
        if metadata.file_type().is_symlink() {
            return Ok(());
        }
        let mut permissions = metadata.permissions();
        permissions.set_mode(0o700);
        fs::set_permissions(path, permissions)
            .map_err(|source| io_error("secure auth directory", path, source))?;
    }
    sync_parent(path)?;
    Ok(())
}

fn private_file(path: &Path) -> Result<fs::File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .map_err(|source| io_error("create temporary auth file", path, source))
    }
    #[cfg(not(unix))]
    {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|source| io_error("create temporary auth file", path, source))
    }
}

/// Repair an open file's mode only when it is not already 0600, through its
/// handle, and without a parent-directory sync (a mode change creates no
/// directory entry). Used on read and lock paths, which run per request.
fn secure_open_file(file: &fs::File, path: &Path) -> Result<()> {
    #[cfg(test)]
    if injected_secure_file_failure() {
        return Err(io_error(
            "secure auth file",
            path,
            std::io::Error::other("injected file permission failure"),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let metadata = file
            .metadata()
            .map_err(|source| io_error("stat auth file", path, source))?;
        if metadata.permissions().mode() & 0o777 != 0o600 {
            file.set_permissions(fs::Permissions::from_mode(0o600))
                .map_err(|source| io_error("secure auth file", path, source))?;
        }
    }
    #[cfg(not(unix))]
    let _ = (file, path);
    Ok(())
}

fn ensure_private_file(path: &Path) -> Result<()> {
    // Fail-closed test hook: simulate an OS permission failure before any
    // repair so tests prove lock acquisition/saves propagate instead of
    // continuing with a permissive file. Only active under `#[cfg(test)]`.
    #[cfg(test)]
    if injected_secure_file_failure() {
        return Err(io_error(
            "secure auth file",
            path,
            std::io::Error::other("injected file permission failure"),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // Do not change the mode of whatever a symlink points at.
        let metadata = fs::symlink_metadata(path)
            .map_err(|source| io_error("stat auth file", path, source))?;
        if metadata.file_type().is_symlink() {
            return Err(io_error(
                "secure auth file",
                path,
                std::io::Error::other("refusing to change permissions through a symlink"),
            ));
        }
        let mut permissions = metadata.permissions();
        permissions.set_mode(0o600);
        fs::set_permissions(path, permissions)
            .map_err(|source| io_error("secure auth file", path, source))?;
    }
    sync_parent(path)?;
    Ok(())
}

/// Sync the parent directory after durable create/rename operations;
/// failures fail closed.  No-op success where directory fsync is
/// unsupported.
fn sync_parent(path: &Path) -> Result<()> {
    // Fail-closed test hook: simulate a parent-fsync failure so tests prove
    // durable saves propagate instead of leaving an undiscoverable entry.
    // Only active under `#[cfg(test)]` injection.
    #[cfg(test)]
    if injected_sync_parent_failure() {
        return Err(io_error(
            "sync parent directory",
            path,
            std::io::Error::other("injected parent sync failure"),
        ));
    }
    #[cfg(unix)]
    {
        // `path` here is the durable file or directory whose parent entry
        // must survive: open the parent directory itself and fsync it.
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let directory = match fs::File::open(parent) {
            Ok(directory) => directory,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(source) => return Err(io_error("open parent directory", parent, source)),
        };
        directory
            .sync_all()
            .map_err(|source| io_error("sync parent directory", parent, source))
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        Ok(())
    }
}

/// Cross-process lease held across one provider's refresh-token exchange.
///
/// Rotating providers (Codex, Anthropic) accept each refresh token once and
/// can revoke the whole grant when a used token is presented again. Per-handle
/// mutexes do not serialize separate processes, so every refresh takes this
/// lease, reloads the stored credential, and only then exchanges. The main
/// auth-file lock is never held across the network request. The lease is
/// released on drop, including when the refresh future is cancelled.
#[derive(Debug)]
pub struct RefreshLease {
    file: fs::File,
}

impl Drop for RefreshLease {
    fn drop(&mut self) {
        // Retain the sidecar inode, as for the auth-file lock.
        let _ = self.file.unlock();
    }
}

impl AuthStore {
    /// Acquire the refresh lease for `provider`, waiting asynchronously (up
    /// to a bound) while another process holds it.
    pub async fn acquire_refresh_lease(&self, provider: &str) -> Result<RefreshLease> {
        let path = self
            .path
            .with_extension(format!("json.{provider}.refresh.lock"));
        let file = {
            let mut options = OpenOptions::new();
            options.read(true).write(true).create(true).truncate(false);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                // Never follow a planted symlink: the handle is chmod-ed.
                options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
            }
            options.open(&path)
        }
        .map_err(|source| io_error("open refresh lease", &path, source))?;
        secure_open_file(&file, &path)?;
        let deadline = tokio::time::Instant::now() + REFRESH_LEASE_WAIT;
        loop {
            match file.try_lock_exclusive() {
                Ok(()) => return Ok(RefreshLease { file }),
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    if tokio::time::Instant::now() >= deadline {
                        return Err(AuthError::LockUnavailable(path));
                    }
                    tokio::time::sleep(REFRESH_LEASE_POLL).await;
                }
                Err(source) => return Err(io_error("lock refresh lease", &path, source)),
            }
        }
    }
}

struct AuthFileLock {
    file: fs::File,
}

impl AuthFileLock {
    fn lock_path(auth_path: &Path) -> PathBuf {
        auth_path.with_extension("json.lock")
    }

    fn acquire(auth_path: &Path) -> Result<Self> {
        let path = Self::lock_path(auth_path);
        let file = {
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                // Never follow a planted symlink: the handle is chmod-ed.
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .mode(0o600)
                    .custom_flags(libc::O_NOFOLLOW)
                    .open(&path)
            }
            #[cfg(not(unix))]
            {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(&path)
            }
        }
        .map_err(|source| io_error("open auth lock", &path, source))?;
        secure_open_file(&file, &path)?;

        for _ in 0..LOCK_ATTEMPTS {
            match file.try_lock_exclusive() {
                Ok(()) => return Ok(Self { file }),
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(LOCK_WAIT);
                }
                Err(source) => return Err(io_error("lock auth file", &path, source)),
            }
        }
        Err(AuthError::LockUnavailable(path))
    }
}

impl Drop for AuthFileLock {
    fn drop(&mut self) {
        // Retain the sidecar inode so a waiter cannot switch to a replacement
        // pathname between unlock and its next acquisition.
        let _ = self.file.unlock();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn credential() -> CopilotCredential {
        CopilotCredential::new(
            "access-secret",
            "refresh-secret",
            u64::MAX,
            None,
            vec!["gpt-5.4".into()],
        )
    }

    #[tokio::test(start_paused = true)]
    async fn refresh_lease_is_exclusive_bounded_and_released_on_drop() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        let owner = store.acquire_refresh_lease("openai-codex").await.unwrap();
        // A contender waits, then fails after the bound instead of hanging.
        assert!(matches!(
            store.acquire_refresh_lease("openai-codex").await,
            Err(AuthError::LockUnavailable(_))
        ));
        // Leases are per provider.
        drop(
            store
                .acquire_refresh_lease("anthropic-subscription")
                .await
                .unwrap(),
        );
        drop(owner);
        store.acquire_refresh_lease("openai-codex").await.unwrap();
    }

    #[test]
    fn invalid_stored_credentials_never_quote_token_values() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("auth.json");
        // A token in a numeric field makes serde quote it in its message.
        fs::write(
            &path,
            r#"{"github-copilot":{"type":"oauth","access":"a","refresh":"r","expires":"token-sentinel-value"},
               "openai-codex":{"type":"oauth","access":"a","refresh":"r","expires":"token-sentinel-value"}}"#,
        )
        .unwrap();
        let store = AuthStore::new(&path);
        for error in [
            store.copilot().unwrap_err().to_string(),
            store.openai_codex().unwrap_err().to_string(),
        ] {
            assert!(!error.contains("token-sentinel-value"), "{error}");
        }
        fs::write(&path, r#""token-sentinel-value""#).unwrap();
        let error = AuthStore::new(&path).copilot().unwrap_err().to_string();
        assert!(!error.contains("token-sentinel-value"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn lock_files_are_never_opened_through_a_symlink() {
        let directory = tempdir().unwrap();
        let auth = directory.path().join("auth.json");
        let victim = directory.path().join("victim");
        use std::os::unix::fs::PermissionsExt;
        fs::write(&victim, "data").unwrap();
        fs::set_permissions(&victim, fs::Permissions::from_mode(0o644)).unwrap();
        std::os::unix::fs::symlink(&victim, AuthFileLock::lock_path(&auth)).unwrap();
        assert!(AuthFileLock::acquire(&auth).is_err());
        // The symlink target's mode was not changed through the link.
        assert_ne!(
            fs::metadata(&victim).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[test]
    fn credentials_round_trip_without_debugging_tokens() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("nested").join("auth.json"));
        store.save_copilot(&credential()).unwrap();
        let loaded = store.copilot().unwrap().unwrap();
        assert_eq!(loaded, credential());
        let debug = format!("{loaded:?}");
        assert!(!debug.contains("access-secret"));
        assert!(!debug.contains("refresh-secret"));
        let contents = fs::read_to_string(store.path()).unwrap();
        assert!(contents.contains("access-secret"));
        assert!(contents.contains("availableModelIds"));
    }

    #[test]
    fn compare_and_save_rejects_stale_refresh_generations() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        let old = credential();
        let mut current = old.clone();
        current.access = "current-access".into();
        current.refresh = "current-refresh".into();
        let mut stale_result = old.clone();
        stale_result.access = "stale-access".into();
        stale_result.refresh = "stale-refresh".into();

        store.save_copilot(&old).unwrap();
        assert!(store.save_copilot_if_current(&old, &current).unwrap());
        assert!(!store.save_copilot_if_current(&old, &stale_result).unwrap());
        assert_eq!(store.copilot().unwrap().unwrap(), current);
    }

    #[test]
    fn anthropic_generation_ignores_metadata_and_keeps_disk_metadata_on_save() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        let mut old = AnthropicSubscriptionCredential::new("a", "r", u64::MAX - 1, "acct");
        old.expires = u64::MAX - 1;
        let mut enriched = old.clone();
        enriched.email = Some("a@example.com".into());
        // Same predicate family: metadata is neither "same" breaking nor "newer".
        assert!(old.has_same_generation(&enriched));
        assert!(!enriched.is_newer_generation_than(&old));

        store.save_anthropic_subscription(&enriched).unwrap();
        let mut refreshed = old.clone();
        refreshed.access = "a2".into();
        refreshed.refresh = "r2".into();
        // `old` (no email) is still the generation on disk, so the save wins
        // and keeps the email another process wrote meanwhile.
        assert!(
            store
                .save_anthropic_subscription_if_current(&old, &refreshed)
                .unwrap()
        );
        let disk = store.anthropic_subscription().unwrap().unwrap();
        assert_eq!(disk.refresh, "r2");
        assert_eq!(disk.email.as_deref(), Some("a@example.com"));
    }

    #[test]
    fn copilot_compare_and_save_rejects_stale_expiry_but_accepts_enrichment() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        let mut old = credential();
        old.expires = 1_000;
        let mut extended = old.clone();
        extended.expires = 2_000;
        let mut enriched = old.clone();
        enriched.available_model_ids = vec!["m".into()];
        store.save_copilot(&old).unwrap();
        assert!(store.save_copilot_if_current(&old, &enriched).unwrap());
        store.save_copilot(&extended).unwrap();
        assert!(!store.save_copilot_if_current(&old, &enriched).unwrap());
        assert_eq!(store.copilot().unwrap().unwrap(), extended);
    }

    #[test]
    fn compare_and_save_rejects_stale_codex_expiry_generation() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        let old = OpenAiCodexCredential::new("access", "refresh", 1, "acct");
        let mut newer = old.clone();
        newer.expires = u64::MAX;

        store.save_openai_codex(&old).unwrap();
        assert!(store.save_openai_codex_if_current(&old, &newer).unwrap());
        // The token pair is unchanged, but the old completion must not be
        // allowed to erase the newer expiry generation.
        assert!(!store.save_openai_codex_if_current(&old, &old).unwrap());
        assert_eq!(store.openai_codex().unwrap().unwrap(), newer);
    }

    #[test]
    fn unknown_provider_entries_survive_copilot_updates() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        store
            .save_provider_value("other", serde_json::json!({"token":"keep"}))
            .unwrap();
        store.save_copilot(&credential()).unwrap();
        let entries = store.load_unlocked().unwrap();
        assert_eq!(entries["other"]["token"], "keep");
        assert!(entries.contains_key(COPILOT_PROVIDER_KEY));
    }

    #[test]
    fn advisory_auth_lock_serializes_contenders_and_retains_sidecar_inode() {
        let directory = tempdir().unwrap();
        let victim = directory.path().join("auth.json");
        fs::write(&victim, "{}").unwrap();
        let lock_path = AuthFileLock::lock_path(&victim);

        let owner = AuthFileLock::acquire(&victim).unwrap();
        assert!(lock_path.exists());
        let contender = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        assert_eq!(
            contender.try_lock_exclusive().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        drop(owner);

        let next = AuthFileLock::acquire(&victim).unwrap();
        assert!(lock_path.exists());
        drop(next);
        assert!(lock_path.exists());
    }

    #[test]
    fn concurrent_auth_lock_contenders_never_overlap() {
        let directory = tempdir().unwrap();
        let victim = directory.path().join("auth.json");
        fs::write(&victim, "{}").unwrap();
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let active = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut threads = Vec::new();
        for _ in 0..2 {
            let victim = victim.clone();
            let barrier = barrier.clone();
            let active = active.clone();
            threads.push(std::thread::spawn(move || {
                barrier.wait();
                let lock = AuthFileLock::acquire(&victim).unwrap();
                assert_eq!(active.fetch_add(1, std::sync::atomic::Ordering::SeqCst), 0);
                std::thread::sleep(Duration::from_millis(10));
                active.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                drop(lock);
            }));
        }
        for thread in threads {
            thread.join().unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn permissive_umask_still_yields_private_auth_paths() {
        use std::os::unix::fs::PermissionsExt;
        let old = unsafe { libc::umask(0) };
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("nested").join("auth.json"));
        store.save_copilot(&credential()).unwrap();
        let auth_dir = store.path().parent().unwrap().to_path_buf();
        let dir_mode = fs::metadata(&auth_dir).unwrap().permissions().mode() & 0o777;
        let file_mode = fs::metadata(store.path()).unwrap().permissions().mode() & 0o777;
        unsafe { libc::umask(old) };
        assert_eq!(dir_mode, 0o700);
        assert_eq!(file_mode, 0o600);
    }

    /// SESSION-4: a directory-repair failure must fail the whole save
    /// instead of continuing with a permissive auth directory. The injected
    /// error mirrors a real `chmod` failure; the lock is never taken and no
    /// credential bytes are written.
    #[test]
    fn directory_permission_failure_fails_auth_save() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("nested").join("auth.json"));
        let _guard = HardeningFaultGuard::new(true, false, false);
        let error = store
            .save_copilot(&credential())
            .expect_err("save must fail closed on directory repair failure");
        assert!(
            matches!(error, AuthError::Io { operation, .. } if operation == "secure auth directory"),
            "unexpected error: {error:?}"
        );
        assert!(
            !store.path().exists(),
            "failed save must not create the credential file"
        );
    }

    /// SESSION-4: a file-repair failure inside lock acquisition must fail
    /// the save instead of writing through a permissively-mode sidecar or
    /// credential file. The persisted credential set is left untouched.
    ///
    /// Note the fault flag stays armed through the post-write assertions:
    /// plain reads also repair permissions, so reading without clearing the
    /// flag would hit the same fail-closed path. Dropping the guard before
    /// verifying durability is the point — a failed save must leave the
    /// previous credentials intact and readable.
    #[test]
    fn file_permission_failure_fails_auth_save() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("auth.json"));
        store.save_copilot(&credential()).unwrap();
        let bytes_before = fs::metadata(store.path()).unwrap().len();
        let mut rotated = credential();
        rotated.access = "rotated-access".into();
        let error = {
            let _guard = HardeningFaultGuard::new(false, true, false);
            store
                .save_copilot(&rotated)
                .expect_err("save must fail closed on lock-sidecar repair failure")
        };
        assert!(
            matches!(error, AuthError::Io { operation, .. } if operation == "secure auth file"),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            fs::metadata(store.path()).unwrap().len(),
            bytes_before,
            "failed save must not rewrite the credential file"
        );
        assert_eq!(store.copilot().unwrap().unwrap(), credential());
    }

    /// SESSION-4: a parent-sync failure must fail the whole save instead of
    /// leaving credentials whose directory entry may not survive a crash.
    /// The injected error mirrors a real directory-`fsync` failure.
    #[test]
    fn parent_sync_failure_fails_auth_save() {
        let directory = tempdir().unwrap();
        let store = AuthStore::new(directory.path().join("nested").join("auth.json"));
        let _guard = HardeningFaultGuard::new(false, false, true);
        let error = store
            .save_copilot(&credential())
            .expect_err("save must fail closed on parent sync failure");
        assert!(
            matches!(error, AuthError::Io { operation, .. } if operation == "sync parent directory"),
            "unexpected error: {error:?}"
        );
    }
}
