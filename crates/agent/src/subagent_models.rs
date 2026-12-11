//! Which providers and models subagents can run on, and how a delegation's
//! `model` request becomes one concrete provider and model.
//!
//! The host knows which providers the user can reach (environment keys,
//! OAuth logins, configured endpoints) and how to build them; it supplies
//! that through [`ProviderDirectory`] and the shared `ProviderFactory`. This
//! module fetches and caches each provider's model list and applies
//! [`llm::resolve_model`]: a family name picks its newest version, ties
//! between providers go to `[subagents].preferred_providers` (or the parent's
//! current provider when that list is empty), and anything still ambiguous
//! is refused with the candidates so the parent model asks the user instead
//! of guessing.

use crate::agent::ProviderFactory;
use crate::secrets::SecretMasker;
use futures_util::future::join_all;
use llm::{ModelCandidate, ModelInfo, ModelResolution, Provider, ProviderPreference};
use std::collections::HashMap;
use std::fmt::{self, Write as _};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::OnceCell;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

/// Bound for one provider's model-list request.
const MODEL_LIST_TIMEOUT: Duration = Duration::from_secs(10);
/// How long a failed (or models.dev stand-in) model list is kept. Without
/// it a fan-out against an unreachable provider would retry once per
/// waiting delegation, each waiting out its own timeout in turn.
const FAILED_LIST_RETRY_AFTER: Duration = Duration::from_secs(60);
/// How long a live model list is kept, so new releases and entitlement
/// changes show up in a long session.
const LIST_REFRESH_AFTER: Duration = Duration::from_secs(15 * 60);
/// Models listed per provider in an all-provider overview.
const OVERVIEW_MODELS_PER_PROVIDER: usize = 60;
/// Models listed for a single requested provider.
const PROVIDER_LISTING_MAX_MODELS: usize = 500;
/// Candidates named in an ambiguity message.
const MAX_LISTED_CANDIDATES: usize = 12;

/// One provider the host knows about, reachable or not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProviderEntry {
    /// Canonical name, as accepted by the provider factory.
    pub name: String,
    /// Alternative spellings accepted in `provider:model` requests.
    pub aliases: Vec<String>,
    /// Whether credentials or configuration exist so it can be built now.
    pub available: bool,
    /// How to make an unavailable provider usable, e.g. a login command.
    pub setup_hint: Option<String>,
}

impl ProviderEntry {
    fn is_named(&self, name: &str) -> bool {
        self.name.eq_ignore_ascii_case(name)
            || self
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(name))
    }
}

/// Host callback listing known providers. It may read local credential
/// files but must not touch the network.
pub type ProviderDirectory = Arc<dyn Fn() -> Vec<ProviderEntry> + Send + Sync + 'static>;

/// Host-resolved `[subagents]` model settings.
#[derive(Clone, Default)]
pub struct SubagentModelSettings {
    /// Known providers; `None` exposes only the parent's current provider.
    pub providers: Option<ProviderDirectory>,
    /// `[<provider>:]<model>` for delegations that name no model; `None`
    /// follows the parent's model.
    pub default_model: Option<String>,
    /// Canonical provider names that settle cross-provider ties, in order.
    /// Empty means the parent's current provider wins ties.
    pub preferred_providers: Vec<String>,
}

impl fmt::Debug for SubagentModelSettings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SubagentModelSettings")
            .field("providers", &self.providers.as_ref().map(|_| "<directory>"))
            .field("default_model", &self.default_model)
            .field("preferred_providers", &self.preferred_providers)
            .finish()
    }
}

/// The parent's selection at the time of a request.
pub(crate) struct CurrentModel<'a> {
    pub provider: &'a Arc<dyn Provider>,
    pub model: &'a str,
    /// Masks provider errors and requests before they reach the log.
    pub secret_masker: &'a Arc<SecretMasker>,
}

impl CurrentModel<'_> {
    fn name(&self) -> &str {
        self.provider.name()
    }
}

/// A resolved delegation target. The provider is unmasked; the runner wraps
/// it with its current secret policy.
pub(crate) struct ResolvedModel {
    pub provider: Arc<dyn Provider>,
    pub model: String,
    pub context_length: Option<u64>,
}

/// Cached provider instances and model lists for subagent requests.
pub(crate) struct ModelDirectory {
    settings: SubagentModelSettings,
    factory: Option<ProviderFactory>,
    /// Providers built through the factory, so repeated delegations share
    /// one HTTP client and credential handle.
    providers: Mutex<HashMap<String, Arc<dyn Provider>>>,
    /// One cell per provider: concurrent first lookups (a fan-out of
    /// several delegations) share a single list request. Once a result
    /// expires the cell is replaced and the next lookup fetches again.
    catalogs: Mutex<HashMap<String, CatalogCell>>,
}

/// When a list result expires, and the result.
type CatalogCell = Arc<OnceCell<(Instant, Result<Vec<ModelInfo>, String>)>>;

impl ModelDirectory {
    pub(crate) fn new(settings: SubagentModelSettings, factory: Option<ProviderFactory>) -> Self {
        Self {
            settings,
            factory,
            providers: Mutex::new(HashMap::new()),
            catalogs: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn default_model(&self) -> Option<&str> {
        self.settings.default_model.as_deref()
    }

    /// Known providers, with the parent's current one always present and
    /// available (it is running, whatever the host's check says).
    fn entries(&self, current: &CurrentModel<'_>) -> Vec<ProviderEntry> {
        let mut entries = match &self.settings.providers {
            Some(directory) => crate::blocking::blocking_io(|| directory()),
            None => Vec::new(),
        };
        match entries
            .iter_mut()
            .find(|entry| entry.is_named(current.name()))
        {
            Some(entry) => entry.available = true,
            None => entries.insert(
                0,
                ProviderEntry {
                    name: current.name().to_owned(),
                    aliases: Vec::new(),
                    available: true,
                    setup_hint: None,
                },
            ),
        }
        // Without a factory only the current provider can be built.
        if self.factory.is_none() {
            for entry in &mut entries {
                if !entry.is_named(current.name()) {
                    entry.available = false;
                    entry.setup_hint = Some("this host cannot switch providers".to_owned());
                }
            }
        }
        entries
    }

    fn provider(
        &self,
        name: &str,
        current: &CurrentModel<'_>,
    ) -> Result<Arc<dyn Provider>, String> {
        if name.eq_ignore_ascii_case(current.name()) {
            return Ok(current.provider.clone());
        }
        if let Some(provider) = self
            .providers
            .lock()
            .expect("provider cache poisoned")
            .get(name)
        {
            return Ok(provider.clone());
        }
        let factory = self
            .factory
            .as_ref()
            .ok_or("provider switching is unavailable in this host")?;
        // Built outside the lock: construction may read credential files.
        // A concurrent build of the same provider is harmless; the first
        // one cached wins so later calls share it.
        let provider = crate::blocking::blocking_io(|| factory(name))
            .map_err(|error| format!("{name}: {error}"))?;
        Ok(self
            .providers
            .lock()
            .expect("provider cache poisoned")
            .entry(name.to_owned())
            .or_insert(provider)
            .clone())
    }

    /// The provider's model list, fetched once and cached. When the live
    /// request fails, the models.dev catalogue for that provider stands in.
    async fn catalog(
        &self,
        name: &str,
        current: &CurrentModel<'_>,
        cancel: &CancellationToken,
    ) -> Result<Vec<ModelInfo>, String> {
        let cell = {
            let mut catalogs = self.catalogs.lock().expect("catalog cache poisoned");
            let cell = catalogs.entry(name.to_owned()).or_default();
            if let Some((expires, _)) = cell.get()
                && Instant::now() >= *expires
            {
                *cell = CatalogCell::default();
            }
            cell.clone()
        };
        let provider = self.provider(name, current)?;
        // Cancellation is the caller's, so it stays outside the shared
        // initializer: one cancelled delegation must neither record a
        // failure for its siblings nor stop their lookup (dropping this
        // future hands initialization to the next waiter).
        let masker = current.secret_masker.clone();
        let fetch = cell.get_or_init(|| async move {
            let (result, live) = Self::fetch_catalog(name, provider, &masker).await;
            let keep = if live {
                LIST_REFRESH_AFTER
            } else {
                FAILED_LIST_RETRY_AFTER
            };
            (Instant::now() + keep, result)
        });
        tokio::select! {
            biased;
            _ = cancel.cancelled() => Err("cancelled by user".to_owned()),
            (_, result) = fetch => result.clone(),
        }
    }

    /// One bounded list request, falling back to the models.dev catalogue.
    /// The flag says whether the result came from the provider itself.
    async fn fetch_catalog(
        name: &str,
        provider: Arc<dyn Provider>,
        masker: &SecretMasker,
    ) -> (Result<Vec<ModelInfo>, String>, bool) {
        let listed = tokio::time::timeout(MODEL_LIST_TIMEOUT, provider.list_models()).await;
        let error = match listed {
            Ok(Ok(models)) if !models.is_empty() => return (Ok(models), true),
            Ok(Ok(_)) => "the provider listed no models".to_owned(),
            Ok(Err(error)) => error.to_string(),
            Err(_) => "the model list request timed out".to_owned(),
        };
        let fallback: Vec<ModelInfo> = llm::catalog::remote_models(name)
            .into_iter()
            .map(|model| ModelInfo {
                id: model.id,
                name: model.name,
                context_length: model.context_length,
            })
            .collect();
        let error = masker.mask_text(&error);
        if fallback.is_empty() {
            (Err(format!("could not list {name} models: {error}")), false)
        } else {
            tracing::warn!(provider = %name, %error, "using cached catalogue for subagent models");
            (Ok(fallback), false)
        }
    }

    /// Split `[<provider>:]<model>`. The prefix counts as a provider only
    /// when it names a known one, so ids such as `vendor/model:free` keep
    /// their colon.
    fn split_request<'r>(
        &self,
        request: &'r str,
        entries: &[ProviderEntry],
    ) -> Result<(Option<String>, &'r str), String> {
        let request = request.trim();
        let Some((prefix, rest)) = request.split_once(':') else {
            return Ok((None, request));
        };
        let Some(entry) = entries.iter().find(|entry| entry.is_named(prefix.trim())) else {
            return Ok((None, request));
        };
        if !entry.available {
            let hint = entry
                .setup_hint
                .as_deref()
                .map(|hint| format!(" ({hint})"))
                .unwrap_or_default();
            return Err(format!(
                "provider `{}` is not available{hint}. Available providers: {}. Ask the user \
                 how to proceed; do not substitute another provider.",
                entry.name,
                available_names(entries)
            ));
        }
        let rest = rest.trim();
        if rest.is_empty() {
            return Err(format!("no model given after `{}:`", entry.name));
        }
        Ok((Some(entry.name.clone()), rest))
    }

    /// Resolve a delegation's model request. Errors are model-facing and
    /// tell the parent to ask the user when the request is ambiguous.
    pub(crate) async fn resolve(
        &self,
        request: &str,
        current: &CurrentModel<'_>,
        cancel: &CancellationToken,
    ) -> Result<ResolvedModel, String> {
        let entries = self.entries(current);
        let (provider, query) = self.split_request(request, &entries)?;
        let names: Vec<String> = match &provider {
            Some(name) => vec![name.clone()],
            None => entries
                .iter()
                .filter(|entry| entry.available)
                .map(|entry| entry.name.clone())
                .collect(),
        };
        let listed = join_all(
            names
                .iter()
                .map(|name| async move { (name, self.catalog(name, current, cancel).await) }),
        )
        .await;
        if cancel.is_cancelled() {
            return Err("cancelled by user".into());
        }
        let mut catalogs = Vec::new();
        let mut failures = Vec::new();
        for (name, result) in listed {
            match result {
                Ok(models) => catalogs.push((name.clone(), models)),
                Err(error) => failures.push(error),
            }
        }
        // A named provider whose list is unavailable still accepts an id
        // the user typed, exactly like `/model provider:id`.
        if let Some(name) = &provider
            && catalogs.is_empty()
        {
            tracing::warn!(
                provider = %name,
                model = %current.secret_masker.mask_text(query),
                "using an unlisted subagent model"
            );
            return Ok(ResolvedModel {
                provider: self.provider(name, current)?,
                model: query.to_owned(),
                context_length: None,
            });
        }
        let preferred = self.canonical_preferences(&entries);
        let resolution = llm::resolve_model(
            query,
            &catalogs,
            ProviderPreference {
                preferred: &preferred,
                current: Some(current.name()),
            },
        );
        match resolution {
            ModelResolution::Resolved(candidate) => Ok(ResolvedModel {
                provider: self.provider(&candidate.provider, current)?,
                context_length: candidate.model.context_length,
                model: candidate.model.id,
            }),
            ModelResolution::AmbiguousModel(candidates) => Err(format!(
                "model `{query}` is ambiguous; it matches {}. Ask the user which model they \
                 meant (do not pick one yourself), then retry with that exact \
                 `provider:model`.",
                list_candidates(&candidates)
            )),
            ModelResolution::AmbiguousProvider(candidates) => Err(format!(
                "model `{query}` is offered by several providers: {}. Ask the user which \
                 provider to use (do not pick one yourself), then retry with that \
                 `provider:model`. [subagents].preferred_providers in config.toml \
                 chooses automatically.",
                list_candidates(&candidates)
            )),
            ModelResolution::NotFound => {
                let mut message = format!(
                    "no model matches `{query}` on {}. Ask the user which model they meant; \
                     do not substitute another. The models tool lists what is available.",
                    names.join(", ")
                );
                for failure in failures {
                    message.push_str("\nNote: ");
                    message.push_str(&failure);
                }
                Err(message)
            }
        }
    }

    /// Preferred providers spelled canonically, so an alias in the config
    /// still matches catalogue provider names.
    fn canonical_preferences(&self, entries: &[ProviderEntry]) -> Vec<String> {
        self.settings
            .preferred_providers
            .iter()
            .map(|name| {
                entries
                    .iter()
                    .find(|entry| entry.is_named(name))
                    .map_or_else(|| name.clone(), |entry| entry.name.clone())
            })
            .collect()
    }

    /// Model-facing answer for the `models` tool.
    pub(crate) async fn describe(
        &self,
        provider: Option<&str>,
        query: Option<&str>,
        current: &CurrentModel<'_>,
        cancel: &CancellationToken,
    ) -> Result<String, String> {
        let entries = self.entries(current);
        let named = match provider {
            Some(name) => Some(
                entries
                    .iter()
                    .find(|entry| entry.is_named(name))
                    .ok_or_else(|| {
                        format!(
                            "unknown provider `{name}`. Available providers: {}",
                            available_names(&entries)
                        )
                    })?,
            ),
            None => None,
        };
        if let Some(query) = query {
            let request = match named {
                Some(entry) => format!("{}:{query}", entry.name),
                None => query.to_owned(),
            };
            return Ok(match self.resolve(&request, current, cancel).await {
                Ok(resolved) => {
                    let context = resolved
                        .context_length
                        .map(|tokens| format!(" ({} context)", format_tokens(tokens)))
                        .unwrap_or_default();
                    format!(
                        "`{request}` resolves to {}:{}{context}.",
                        resolved.provider.name(),
                        resolved.model
                    )
                }
                Err(message) => message,
            });
        }
        let selected: Vec<&ProviderEntry> = match named {
            Some(entry) => vec![entry],
            None => entries.iter().collect(),
        };
        let limit = if provider.is_some() {
            PROVIDER_LISTING_MAX_MODELS
        } else {
            OVERVIEW_MODELS_PER_PROVIDER
        };
        let mut out = String::new();
        let _ = writeln!(out, "Parent model: {}:{}", current.name(), current.model);
        let _ = writeln!(
            out,
            "Default subagent model: {}",
            self.default_model()
                .unwrap_or("the parent model (no [subagents].model)")
        );
        let preferences = self.canonical_preferences(&entries);
        let _ = writeln!(
            out,
            "Provider ties: {}",
            if preferences.is_empty() {
                format!(
                    "the parent's provider ({}) wins, otherwise ask",
                    current.name()
                )
            } else {
                format!("preferred order {}, otherwise ask", preferences.join(", "))
            }
        );
        let available: Vec<&ProviderEntry> = selected
            .iter()
            .copied()
            .filter(|entry| entry.available)
            .collect();
        let listed =
            join_all(available.iter().map(|entry| async move {
                (entry, self.catalog(&entry.name, current, cancel).await)
            }))
            .await;
        for (entry, result) in listed {
            let marker = if entry.is_named(current.name()) {
                " (parent)"
            } else {
                ""
            };
            match result {
                Ok(models) => {
                    let shown = models.len().min(limit);
                    let _ = write!(out, "\n{}{marker}: {} models", entry.name, models.len());
                    if shown < models.len() {
                        let _ = write!(
                            out,
                            " (showing {shown}; pass provider=\"{}\" to list more)",
                            entry.name
                        );
                    }
                    let ids: Vec<&str> = models
                        .iter()
                        .take(shown)
                        .map(|model| model.id.as_str())
                        .collect();
                    let _ = write!(out, "\n  {}\n", ids.join(", "));
                }
                Err(error) => {
                    let _ = write!(out, "\n{}{marker}: {error}\n", entry.name);
                }
            }
        }
        let unavailable: Vec<String> = selected
            .iter()
            .filter(|entry| !entry.available)
            .map(|entry| match &entry.setup_hint {
                Some(hint) => format!("{} ({hint})", entry.name),
                None => entry.name.clone(),
            })
            .collect();
        if !unavailable.is_empty() {
            let _ = write!(out, "\nNot available: {}\n", unavailable.join(", "));
        }
        Ok(out.trim_end().to_owned())
    }
}

fn available_names(entries: &[ProviderEntry]) -> String {
    let names: Vec<&str> = entries
        .iter()
        .filter(|entry| entry.available)
        .map(|entry| entry.name.as_str())
        .collect();
    names.join(", ")
}

fn list_candidates(candidates: &[ModelCandidate]) -> String {
    let mut listed: Vec<String> = candidates
        .iter()
        .take(MAX_LISTED_CANDIDATES)
        .map(ModelCandidate::qualified)
        .collect();
    if candidates.len() > MAX_LISTED_CANDIDATES {
        listed.push(format!(
            "and {} more",
            candidates.len() - MAX_LISTED_CANDIDATES
        ));
    }
    listed.join(", ")
}

fn format_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 && tokens.is_multiple_of(1_000_000) {
        format!("{}M", tokens / 1_000_000)
    } else if tokens >= 1_000 {
        format!("{}k", tokens / 1_000)
    } else {
        tokens.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use llm::{CompletionRequest, EventStream, LlmError};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ListedProvider {
        name: String,
        models: Result<Vec<&'static str>, ()>,
        lists: AtomicUsize,
    }

    impl ListedProvider {
        fn new(name: &str, models: &[&'static str]) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_owned(),
                models: Ok(models.to_vec()),
                lists: AtomicUsize::new(0),
            })
        }

        fn failing(name: &str) -> Arc<Self> {
            Arc::new(Self {
                name: name.to_owned(),
                models: Err(()),
                lists: AtomicUsize::new(0),
            })
        }
    }

    #[async_trait]
    impl Provider for ListedProvider {
        fn name(&self) -> &str {
            &self.name
        }

        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            Err(LlmError::Stream("not used".into()))
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            self.lists.fetch_add(1, Ordering::SeqCst);
            // Give concurrent lookups a chance to overlap.
            tokio::task::yield_now().await;
            match &self.models {
                Ok(models) => Ok(models
                    .iter()
                    .map(|id| ModelInfo {
                        id: (*id).to_owned(),
                        name: None,
                        context_length: Some(200_000),
                    })
                    .collect()),
                Err(()) => Err(LlmError::Stream("offline".into())),
            }
        }
    }

    fn entry(name: &str, available: bool) -> ProviderEntry {
        ProviderEntry {
            name: name.to_owned(),
            aliases: if name == "anthropic-claude" {
                vec!["claude".into()]
            } else {
                Vec::new()
            },
            available,
            setup_hint: (!available).then(|| format!("run `harness login {name}`")),
        }
    }

    struct Fixture {
        directory: ModelDirectory,
        current: Arc<dyn Provider>,
        masker: Arc<SecretMasker>,
        /// Provider names the factory was asked to build.
        built: Arc<Mutex<Vec<String>>>,
    }

    fn fixture(preferred: &[&str], default_model: Option<&str>) -> Fixture {
        let claude = ListedProvider::new(
            "anthropic-claude",
            &["claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-4-5"],
        );
        let opencode = ListedProvider::new(
            "opencode-go",
            &["deepseek-v4", "deepseek-v4-flash", "deepseek-v3.2"],
        );
        let built = Arc::new(Mutex::new(Vec::new()));
        let factory: ProviderFactory = Arc::new({
            let built = built.clone();
            move |name: &str| {
                built.lock().unwrap().push(name.to_owned());
                match name {
                    "anthropic-claude" => Ok(claude.clone() as Arc<dyn Provider>),
                    "opencode-go" => Ok(opencode.clone() as Arc<dyn Provider>),
                    other => Err(anyhow::anyhow!("cannot build {other}")),
                }
            }
        });
        let directory: ProviderDirectory = Arc::new(|| {
            vec![
                entry("github-copilot", true),
                entry("anthropic-claude", true),
                entry("opencode-go", true),
                entry("openai-codex", false),
            ]
        });
        let current: Arc<dyn Provider> =
            ListedProvider::new("github-copilot", &["claude-opus-5.5", "gpt-5.4"]);
        Fixture {
            directory: ModelDirectory::new(
                SubagentModelSettings {
                    providers: Some(directory),
                    default_model: default_model.map(str::to_owned),
                    preferred_providers: preferred.iter().map(|name| (*name).to_owned()).collect(),
                },
                Some(factory),
            ),
            current,
            masker: Arc::new(SecretMasker::default()),
            built,
        }
    }

    impl Fixture {
        fn current(&self) -> CurrentModel<'_> {
            CurrentModel {
                provider: &self.current,
                model: "gpt-5.4",
                secret_masker: &self.masker,
            }
        }

        async fn resolve(&self, request: &str) -> Result<String, String> {
            self.directory
                .resolve(request, &self.current(), &CancellationToken::new())
                .await
                .map(|resolved| format!("{}:{}", resolved.provider.name(), resolved.model))
        }
    }

    #[tokio::test]
    async fn family_names_resolve_to_the_newest_model_across_providers() {
        let fixture = fixture(&[], None);
        assert_eq!(
            fixture.resolve("deepseek").await.unwrap(),
            "opencode-go:deepseek-v4"
        );
        // Opus 5.5 is on the parent's provider and Claude: the parent wins.
        assert_eq!(
            fixture.resolve("opus").await.unwrap(),
            "github-copilot:claude-opus-5.5"
        );
        // Each provider was built once despite repeated lookups, and the
        // parent's own provider is reused rather than rebuilt.
        fixture.resolve("deepseek flash").await.unwrap();
        let mut built = fixture.built.lock().unwrap().clone();
        built.sort();
        assert_eq!(built, ["anthropic-claude", "opencode-go"]);
        // A provider prefix (or alias) narrows the search.
        assert_eq!(
            fixture.resolve("claude:opus").await.unwrap(),
            "anthropic-claude:claude-opus-5-5"
        );
        assert_eq!(
            fixture.resolve("anthropic-claude:opus 4").await.unwrap(),
            "anthropic-claude:claude-opus-4-5"
        );
    }

    #[tokio::test]
    async fn preferred_providers_replace_the_parent_tie_break() {
        let fixture = fixture(&["claude"], None);
        assert_eq!(
            fixture.resolve("opus").await.unwrap(),
            "anthropic-claude:claude-opus-5-5"
        );
        let unrelated = self::fixture(&["opencode-go"], None);
        let error = unrelated.resolve("opus").await.unwrap_err();
        assert!(error.contains("several providers"), "{error}");
        assert!(
            error.contains("anthropic-claude:claude-opus-5-5"),
            "{error}"
        );
        assert!(error.contains("github-copilot:claude-opus-5.5"), "{error}");
        assert!(error.contains("Ask the user"), "{error}");
    }

    #[tokio::test]
    async fn ambiguous_and_unknown_models_are_refused() {
        let fixture = fixture(&[], None);
        let error = fixture.resolve("claude").await.unwrap_err();
        assert!(error.contains("ambiguous"), "{error}");
        assert!(error.contains("Ask the user"), "{error}");
        let error = fixture.resolve("gemini").await.unwrap_err();
        assert!(error.contains("no model matches `gemini`"), "{error}");
    }

    #[tokio::test]
    async fn unavailable_providers_name_their_setup_and_the_alternatives() {
        let fixture = fixture(&[], None);
        let error = fixture.resolve("openai-codex:gpt").await.unwrap_err();
        assert!(error.contains("harness login openai-codex"), "{error}");
        assert!(
            error.contains("github-copilot, anthropic-claude, opencode-go"),
            "{error}"
        );
        // An unknown prefix is part of the model id, not a provider.
        let error = fixture.resolve("vendor:model").await.unwrap_err();
        assert!(error.contains("no model matches `vendor:model`"), "{error}");
    }

    #[tokio::test]
    async fn fan_out_shares_one_list_request_and_provider_per_provider() {
        let fixture = fixture(&[], None);
        let opencode = ListedProvider::new("opencode-go", &["deepseek-v4"]);
        let factory: ProviderFactory = Arc::new({
            let opencode = opencode.clone();
            move |_: &str| Ok(opencode.clone() as Arc<dyn Provider>)
        });
        let directory = ModelDirectory::new(
            SubagentModelSettings {
                providers: Some(Arc::new(|| vec![entry("opencode-go", true)])),
                ..SubagentModelSettings::default()
            },
            Some(factory),
        );
        let current = fixture.current();
        let cancel = CancellationToken::new();
        let results =
            join_all((0..5).map(|_| directory.resolve("opencode-go:deepseek", &current, &cancel)))
                .await;
        assert!(results.iter().all(Result::is_ok));
        assert_eq!(opencode.lists.load(Ordering::SeqCst), 1);
    }

    fn single_provider_directory(provider: Arc<dyn Provider>) -> ModelDirectory {
        let name = provider.name().to_owned();
        ModelDirectory::new(
            SubagentModelSettings {
                providers: Some(Arc::new(move || vec![entry(&name, true)])),
                ..SubagentModelSettings::default()
            },
            Some(Arc::new(move |_: &str| Ok(provider.clone()))),
        )
    }

    #[tokio::test(start_paused = true)]
    async fn failed_lists_are_remembered_briefly_and_explicit_ids_still_work() {
        let failing = ListedProvider::failing("custom");
        let directory = single_provider_directory(failing.clone());
        let fixture = fixture(&[], None);
        let current = fixture.current();
        let cancel = CancellationToken::new();
        // A named provider whose list fails still takes the id as typed.
        let resolved = directory
            .resolve("custom:my-local-model", &current, &cancel)
            .await
            .unwrap();
        assert_eq!(resolved.model, "my-local-model");
        directory
            .resolve("custom:other", &current, &cancel)
            .await
            .unwrap();
        assert_eq!(failing.lists.load(Ordering::SeqCst), 1, "failure is cached");
        tokio::time::advance(FAILED_LIST_RETRY_AFTER).await;
        directory
            .resolve("custom:other", &current, &cancel)
            .await
            .unwrap();
        assert_eq!(failing.lists.load(Ordering::SeqCst), 2, "then retried");
    }

    #[tokio::test(start_paused = true)]
    async fn live_lists_refresh_after_a_while() {
        let listed = ListedProvider::new("custom", &["m-1"]);
        let directory = single_provider_directory(listed.clone());
        let fixture = fixture(&[], None);
        let current = fixture.current();
        let cancel = CancellationToken::new();
        directory
            .resolve("custom:m", &current, &cancel)
            .await
            .unwrap();
        tokio::time::advance(FAILED_LIST_RETRY_AFTER).await;
        directory
            .resolve("custom:m", &current, &cancel)
            .await
            .unwrap();
        assert_eq!(listed.lists.load(Ordering::SeqCst), 1, "still fresh");
        tokio::time::advance(LIST_REFRESH_AFTER).await;
        directory
            .resolve("custom:m", &current, &cancel)
            .await
            .unwrap();
        assert_eq!(listed.lists.load(Ordering::SeqCst), 2, "refreshed");
    }

    #[tokio::test]
    async fn describe_rejects_unknown_providers_and_explains_missing_switching() {
        let fixture = fixture(&[], None);
        let cancel = CancellationToken::new();
        for query in [None, Some("opus")] {
            let error = fixture
                .directory
                .describe(Some("nope"), query, &fixture.current(), &cancel)
                .await
                .unwrap_err();
            assert!(error.contains("unknown provider `nope`"), "{error}");
        }
        let without_factory = ModelDirectory::new(
            SubagentModelSettings {
                providers: Some(Arc::new(|| vec![entry("opencode-go", true)])),
                ..SubagentModelSettings::default()
            },
            None,
        );
        let listing = without_factory
            .describe(None, None, &fixture.current(), &cancel)
            .await
            .unwrap();
        assert!(
            listing.contains("opencode-go (this host cannot switch providers)"),
            "{listing}"
        );
    }

    #[tokio::test]
    async fn a_fan_out_against_a_failing_provider_lists_once() {
        let failing = ListedProvider::failing("custom");
        let directory = single_provider_directory(failing.clone());
        let fixture = fixture(&[], None);
        let current = fixture.current();
        let cancel = CancellationToken::new();
        join_all((0..5).map(|_| directory.resolve("custom:m", &current, &cancel))).await;
        assert_eq!(failing.lists.load(Ordering::SeqCst), 1);
    }

    /// Lists one model `m`, but only once `release` is cancelled.
    struct GatedProvider {
        release: CancellationToken,
        lists: AtomicUsize,
    }

    #[async_trait]
    impl Provider for GatedProvider {
        fn name(&self) -> &str {
            "gated"
        }

        async fn stream(&self, _request: &CompletionRequest) -> Result<EventStream, LlmError> {
            Err(LlmError::Stream("not used".into()))
        }

        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            self.lists.fetch_add(1, Ordering::SeqCst);
            self.release.cancelled().await;
            Ok(vec![ModelInfo {
                id: "m-1".into(),
                name: None,
                context_length: None,
            }])
        }
    }

    #[tokio::test]
    async fn a_cancelled_delegation_does_not_fail_its_siblings_lookup() {
        let gated = Arc::new(GatedProvider {
            release: CancellationToken::new(),
            lists: AtomicUsize::new(0),
        });
        let directory = single_provider_directory(gated.clone());
        let fixture = fixture(&[], None);
        let current = fixture.current();
        let cancelled = CancellationToken::new();
        let sibling = CancellationToken::new();
        let (first, second, ()) = tokio::join!(
            directory.resolve("gated:m", &current, &cancelled),
            directory.resolve("gated:m", &current, &sibling),
            async {
                tokio::task::yield_now().await;
                cancelled.cancel();
                tokio::task::yield_now().await;
                gated.release.cancel();
            },
        );
        assert_eq!(first.err().as_deref(), Some("cancelled by user"));
        assert_eq!(second.unwrap().model, "m-1");
        // The sibling's success is what the cache now holds.
        let lists = gated.lists.load(Ordering::SeqCst);
        directory
            .resolve("gated:m", &current, &sibling)
            .await
            .unwrap();
        assert_eq!(gated.lists.load(Ordering::SeqCst), lists);
    }

    #[tokio::test]
    async fn without_a_directory_only_the_parent_provider_is_used() {
        let current: Arc<dyn Provider> =
            ListedProvider::new("github-copilot", &["claude-opus-5.5", "gpt-5.4"]);
        let directory = ModelDirectory::new(SubagentModelSettings::default(), None);
        let masker = Arc::new(SecretMasker::default());
        let current = CurrentModel {
            provider: &current,
            model: "gpt-5.4",
            secret_masker: &masker,
        };
        let resolved = directory
            .resolve("opus", &current, &CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(resolved.model, "claude-opus-5.5");
        assert_eq!(resolved.context_length, Some(200_000));
    }

    #[tokio::test]
    async fn describe_lists_providers_and_explains_queries() {
        let fixture = fixture(&[], Some("opencode-go:deepseek"));
        let cancel = CancellationToken::new();
        let listing = fixture
            .directory
            .describe(None, None, &fixture.current(), &cancel)
            .await
            .unwrap();
        assert!(
            listing.contains("Parent model: github-copilot:gpt-5.4"),
            "{listing}"
        );
        assert!(listing.contains("Default subagent model: opencode-go:deepseek"));
        assert!(
            listing.contains("github-copilot (parent): 2 models"),
            "{listing}"
        );
        assert!(listing.contains("deepseek-v4-flash"), "{listing}");
        assert!(listing.contains("Not available: openai-codex (run `harness login openai-codex`)"));

        let answer = fixture
            .directory
            .describe(None, Some("deepseek"), &fixture.current(), &cancel)
            .await
            .unwrap();
        assert_eq!(
            answer,
            "`deepseek` resolves to opencode-go:deepseek-v4 (200k context)."
        );
        let answer = fixture
            .directory
            .describe(Some("claude"), Some("opus"), &fixture.current(), &cancel)
            .await
            .unwrap();
        assert!(
            answer.contains("anthropic-claude:claude-opus-5-5"),
            "{answer}"
        );
        assert!(
            fixture
                .directory
                .describe(Some("nope"), None, &fixture.current(), &cancel)
                .await
                .is_err()
        );
    }
}
