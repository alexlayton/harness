//! Resolve a loose model request ("opus", "gpt 5", "deepseek v4") to one
//! concrete model id on one provider.
//!
//! Providers spell the same model differently (`claude-opus-5-5`,
//! `claude-opus-5.5`, `anthropic/claude-opus-5.5`), and users name models by
//! family rather than by id. Resolution therefore works on a normalized
//! shape of each id:
//!
//! - the vendor prefix (`anthropic/`) is dropped and the rest split into
//!   *name* tokens and *version* numbers (`claude-opus-5-5` is names
//!   `[claude, opus]`, version `[5, 5]`; a `v` before a number and a number
//!   glued to letters, as in `deepseek-v4` or `kimi-k2`, are versions too);
//! - dates and build tags (`-20251101`, `-2024-08-06`, `-2507`, `-05-06`,
//!   `-001`) are recognized: at equal versions an undated alias beats a
//!   snapshot and a later snapshot beats an earlier one, but a snapshot of a
//!   newer version still wins;
//! - a *line* is the set of name tokens plus whether a version follows, so
//!   `gpt-5.5` and `gpt-5` share a line (as do `claude-3-5-sonnet` and
//!   `claude-sonnet-4-5`) while `gpt-5.5-mini` does not.
//!
//! A request matches a model when every requested name token is one of the
//! model's name tokens and any requested version is a prefix of the model's
//! version. Among the matching lines the one with the fewest name tokens
//! wins (`gpt` means `gpt-5.5`, not `gpt-5.5-mini`), and within that line the
//! newest version wins. Ties between different lines are ambiguous, and so
//! is a plain line that another matching line has overtaken (`gpt` when
//! only `gpt-6-sol` is newer than `gpt-5.6`): the caller must ask instead of
//! guessing. When the winner is offered by more
//! than one provider, [`ProviderPreference`] picks one or the result is
//! ambiguous between providers.
//!
//! An id typed exactly is never upgraded to a newer version, but other
//! providers serving the same model under their own spelling still compete
//! for it, so a provider-specific id cannot bypass the provider tie-break.

use crate::ModelInfo;
use std::cmp::Ordering;

/// One concrete model on one provider.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelCandidate {
    /// Canonical provider name, as given in the catalogue list.
    pub provider: String,
    /// The provider's own entry, with its exact id.
    pub model: ModelInfo,
}

impl ModelCandidate {
    /// `provider:model`, the form the `subagent` tool accepts.
    pub fn qualified(&self) -> String {
        format!("{}:{}", self.provider, self.model.id)
    }
}

/// Outcome of [`resolve_model`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelResolution {
    /// Exactly one model on one provider.
    Resolved(ModelCandidate),
    /// Several different models match equally well; the request must be
    /// made more specific. Holds the newest model of each tied line.
    AmbiguousModel(Vec<ModelCandidate>),
    /// One model is offered by several providers and no preference picks
    /// one. Holds one candidate per provider.
    AmbiguousProvider(Vec<ModelCandidate>),
    /// Nothing matches.
    NotFound,
}

/// How to choose between providers that offer the same model.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProviderPreference<'a> {
    /// Explicit order. When non-empty it is the only tie-break: a tie
    /// between providers none of which are listed stays ambiguous.
    pub preferred: &'a [String],
    /// The provider the caller currently uses; wins ties when `preferred`
    /// is empty.
    pub current: Option<&'a str>,
}

impl ProviderPreference<'_> {
    fn pick(&self, candidates: &[ModelCandidate]) -> Option<usize> {
        let position = |provider: &str| {
            candidates
                .iter()
                .position(|candidate| candidate.provider.eq_ignore_ascii_case(provider))
        };
        if self.preferred.is_empty() {
            self.current.and_then(position)
        } else {
            self.preferred
                .iter()
                .find_map(|provider| position(provider))
        }
    }
}

/// Resolve `query` against the models each provider offers. `catalogs`
/// lists `(provider, models)`; callers pass only the providers the user can
/// actually reach (or only the one they named).
pub fn resolve_model(
    query: &str,
    catalogs: &[(String, Vec<ModelInfo>)],
    preference: ProviderPreference<'_>,
) -> ModelResolution {
    let query = query.trim();
    if query.is_empty() {
        return ModelResolution::NotFound;
    }
    let exact = exact_matches(query, catalogs);
    if !exact.is_empty() {
        return choose_provider(with_equivalents(exact, catalogs), preference);
    }
    let wanted = ParsedId::parse(query);
    if wanted.names.is_empty() && wanted.version.is_empty() {
        return ModelResolution::NotFound;
    }
    let matches: Vec<(ModelCandidate, ParsedId)> = catalogs
        .iter()
        .flat_map(|(provider, models)| {
            models.iter().map(move |model| {
                (
                    ModelCandidate {
                        provider: provider.clone(),
                        model: model.clone(),
                    },
                    ParsedId::parse(&model.id),
                )
            })
        })
        .filter(|(_, parsed)| parsed.satisfies(&wanted))
        .collect();
    if matches.is_empty() {
        return ModelResolution::NotFound;
    }
    let fewest = matches
        .iter()
        .map(|(_, parsed)| parsed.names.len())
        .min()
        .unwrap_or(0);
    let mut lines: Vec<&str> = matches
        .iter()
        .filter(|(_, parsed)| parsed.names.len() == fewest)
        .map(|(_, parsed)| parsed.line.as_str())
        .collect();
    lines.sort_unstable();
    lines.dedup();
    if lines.len() > 1 {
        let mut newest: Vec<ModelCandidate> = lines
            .iter()
            .filter_map(|line| newest_in_line(&matches, line).into_iter().next())
            .collect();
        newest.sort_by(|a, b| a.model.id.cmp(&b.model.id));
        return ModelResolution::AmbiguousModel(newest);
    }
    let best = newest_in_line(&matches, lines[0]);
    // The plainest line only stands for "the latest" when no variant line
    // has moved past it (`gpt` must not mean 5.6 when `gpt-6.2-sol`
    // exists); otherwise the user has to pick.
    if let Some(base) = best
        .first()
        .map(|candidate| ParsedId::parse(&candidate.model.id))
    {
        let mut newer_lines: Vec<&str> = matches
            .iter()
            .filter(|(_, parsed)| {
                parsed.line != base.line
                    && compare_versions(&parsed.version, &base.version) == Ordering::Greater
            })
            .map(|(_, parsed)| parsed.line.as_str())
            .collect();
        newer_lines.sort_unstable();
        newer_lines.dedup();
        if !newer_lines.is_empty() {
            let mut candidates: Vec<ModelCandidate> = best.into_iter().take(1).collect();
            candidates.extend(
                newer_lines
                    .iter()
                    .filter_map(|line| newest_in_line(&matches, line).into_iter().next()),
            );
            return ModelResolution::AmbiguousModel(candidates);
        }
    }
    choose_provider(best, preference)
}

/// The newest model of `line`, one per provider, in catalogue order. At the
/// newest version a provider's undated alias beats its snapshots, and a
/// later snapshot beats an earlier one.
fn newest_in_line(matches: &[(ModelCandidate, ParsedId)], line: &str) -> Vec<ModelCandidate> {
    let in_line: Vec<&(ModelCandidate, ParsedId)> = matches
        .iter()
        .filter(|(_, parsed)| parsed.line == line)
        .collect();
    let Some(newest) = in_line
        .iter()
        .map(|(_, parsed)| &parsed.version)
        .max_by(|a, b| compare_versions(a, b))
    else {
        return Vec::new();
    };
    let mut best: Vec<&(ModelCandidate, ParsedId)> = Vec::new();
    for entry in in_line
        .iter()
        .copied()
        .filter(|(_, parsed)| compare_versions(&parsed.version, newest) == Ordering::Equal)
    {
        match best
            .iter_mut()
            .find(|kept| kept.0.provider == entry.0.provider)
        {
            Some(kept) if entry.1.fresher_than(&kept.1) => *kept = entry,
            Some(_) => {}
            None => best.push(entry),
        }
    }
    best.into_iter()
        .map(|(candidate, _)| candidate.clone())
        .collect()
}

fn exact_matches(query: &str, catalogs: &[(String, Vec<ModelInfo>)]) -> Vec<ModelCandidate> {
    let query = query.to_ascii_lowercase();
    catalogs
        .iter()
        .flat_map(|(provider, models)| models.iter().map(move |model| (provider, model)))
        .filter(|(_, model)| {
            let id = model.id.to_ascii_lowercase();
            id == query || strip_vendor(&id) == query
        })
        .map(|(provider, model)| ModelCandidate {
            provider: provider.clone(),
            model: model.clone(),
        })
        .collect()
}

/// An exact id names one model, but other providers may spell that model
/// differently (`claude-opus-4-5` against `claude-opus-4.5`). They compete
/// for it too, so typing a provider-specific spelling cannot bypass the
/// provider tie-break. A dated snapshot is pinned and has no equivalents.
fn with_equivalents(
    exact: Vec<ModelCandidate>,
    catalogs: &[(String, Vec<ModelInfo>)],
) -> Vec<ModelCandidate> {
    let parsed = ParsedId::parse(&exact[0].model.id);
    if parsed.snapshot() {
        return exact;
    }
    catalogs
        .iter()
        .filter_map(|(provider, models)| {
            exact
                .iter()
                .find(|candidate| &candidate.provider == provider)
                .cloned()
                .or_else(|| {
                    models
                        .iter()
                        .find(|model| {
                            let other = ParsedId::parse(&model.id);
                            !other.snapshot()
                                && other.line == parsed.line
                                && compare_versions(&other.version, &parsed.version)
                                    == Ordering::Equal
                        })
                        .map(|model| ModelCandidate {
                            provider: provider.clone(),
                            model: model.clone(),
                        })
                })
        })
        .collect()
}

fn choose_provider(
    candidates: Vec<ModelCandidate>,
    preference: ProviderPreference<'_>,
) -> ModelResolution {
    if candidates.len() == 1 {
        return ModelResolution::Resolved(candidates.into_iter().next().expect("one candidate"));
    }
    match preference.pick(&candidates) {
        Some(index) => ModelResolution::Resolved(candidates[index].clone()),
        None => ModelResolution::AmbiguousProvider(candidates),
    }
}

fn strip_vendor(id: &str) -> &str {
    id.rsplit_once('/').map_or(id, |(_, rest)| rest)
}

/// Versions compare numerically, with missing trailing parts as zero so
/// `5` and `5.0` are the same release.
fn compare_versions(a: &[u64], b: &[u64]) -> Ordering {
    (0..a.len().max(b.len()))
        .map(|index| {
            let left = a.get(index).copied().unwrap_or(0);
            let right = b.get(index).copied().unwrap_or(0);
            left.cmp(&right)
        })
        .find(|ordering| ordering.is_ne())
        .unwrap_or(Ordering::Equal)
}

/// The normalized shape of a model id or request.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedId {
    names: Vec<String>,
    version: Vec<u64>,
    /// The sorted names, plus `#` when there is a version. Position does
    /// not matter, so `claude-3-5-sonnet` and `claude-sonnet-4-5` share a
    /// line.
    line: String,
    /// Release date or build tag parts (`20251101`, `2024-08-06`, `-001`);
    /// empty for an undated alias.
    stamp: Vec<u64>,
}

impl ParsedId {
    fn parse(raw: &str) -> Self {
        let lower = raw.to_ascii_lowercase();
        let mut names = Vec::new();
        let mut version = Vec::new();
        let mut stamp = Vec::new();
        // Month and day parts follow a date's first part; they are not a
        // version.
        let mut in_date = false;
        for segment in strip_vendor(&lower)
            .split(|character: char| !character.is_ascii_alphanumeric())
            .filter(|segment| !segment.is_empty())
        {
            let digits = segment.bytes().all(|byte| byte.is_ascii_digit());
            if digits {
                let value = segment.parse().unwrap_or(u64::MAX);
                // Four or more digits is a date (`20251101`, `2507`); a
                // zero-padded number is a date part or build tag (`05`,
                // `001`). Versions are short and unpadded.
                let dated = segment.len() >= 4
                    || (segment.len() >= 2 && segment.starts_with('0'))
                    || (in_date && segment.len() == 2);
                if dated {
                    stamp.push(value);
                    in_date = true;
                } else {
                    version.push(value);
                    in_date = false;
                }
                continue;
            }
            in_date = false;
            // `v4`, `k2`, `qwen3`: letters followed by a version number.
            let split = segment
                .find(|character: char| character.is_ascii_digit())
                .filter(|&index| {
                    let number = &segment[index..];
                    index > 0
                        && number.len() < 4
                        && !(number.len() > 1 && number.starts_with('0'))
                        && number.bytes().all(|byte| byte.is_ascii_digit())
                });
            match split {
                Some(index) => {
                    let (letters, number) = segment.split_at(index);
                    if letters != "v" {
                        names.push(letters.to_owned());
                    }
                    version.push(number.parse().unwrap_or(u64::MAX));
                }
                None => names.push(segment.to_owned()),
            }
        }
        let mut line = names.clone();
        line.sort_unstable();
        if !version.is_empty() {
            line.push("#".to_owned());
        }
        Self {
            names,
            version,
            line: line.join("-"),
            stamp,
        }
    }

    fn snapshot(&self) -> bool {
        !self.stamp.is_empty()
    }

    /// At equal versions: an undated alias beats a snapshot (it tracks the
    /// newest one), and a later snapshot beats an earlier one.
    fn fresher_than(&self, other: &ParsedId) -> bool {
        match (self.snapshot(), other.snapshot()) {
            (false, true) => true,
            (true, true) => compare_versions(&self.stamp, &other.stamp) == Ordering::Greater,
            _ => false,
        }
    }

    /// Whether this model satisfies the request `wanted`.
    fn satisfies(&self, wanted: &ParsedId) -> bool {
        wanted.names.iter().all(|name| self.names.contains(name))
            && wanted.version.len() <= self.version.len()
            && wanted
                .version
                .iter()
                .zip(&self.version)
                .all(|(wanted, have)| wanted == have)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models(ids: &[&str]) -> Vec<ModelInfo> {
        ids.iter()
            .map(|id| ModelInfo {
                id: (*id).to_owned(),
                name: None,
                context_length: None,
            })
            .collect()
    }

    fn catalogs(entries: &[(&str, &[&str])]) -> Vec<(String, Vec<ModelInfo>)> {
        entries
            .iter()
            .map(|(provider, ids)| ((*provider).to_owned(), models(ids)))
            .collect()
    }

    fn resolved(resolution: ModelResolution) -> String {
        match resolution {
            ModelResolution::Resolved(candidate) => candidate.qualified(),
            other => panic!("expected a resolution, got {other:?}"),
        }
    }

    fn ids(candidates: &[ModelCandidate]) -> Vec<String> {
        candidates.iter().map(ModelCandidate::qualified).collect()
    }

    const CLAUDE: &[&str] = &[
        "claude-opus-5-6",
        "claude-sonnet-5-6",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-4-5",
        "claude-sonnet-4-5",
        "claude-opus-4-5-20251101",
    ];

    #[test]
    fn parses_versions_names_lines_and_snapshots() {
        let parsed = ParsedId::parse("anthropic/claude-opus-5.5");
        assert_eq!(parsed.names, ["claude", "opus"]);
        assert_eq!(parsed.version, [5, 5]);
        assert_eq!(parsed.line, "claude-opus-#");
        assert!(!parsed.snapshot());
        assert_eq!(ParsedId::parse("claude-opus-5-5").line, parsed.line);

        let deepseek = ParsedId::parse("deepseek/deepseek-v4-flash");
        assert_eq!(deepseek.names, ["deepseek", "flash"]);
        assert_eq!(deepseek.version, [4]);
        assert_eq!(deepseek.line, "deepseek-flash-#");

        let kimi = ParsedId::parse("moonshotai/kimi-k2.5");
        assert_eq!(kimi.names, ["kimi", "k"]);
        assert_eq!(kimi.version, [2, 5]);

        let dated = ParsedId::parse("gpt-4o-2024-08-06");
        assert_eq!(dated.names, ["gpt", "4o"]);
        assert!(dated.version.is_empty());
        assert_eq!(dated.stamp, [2024, 8, 6]);
        assert_eq!(dated.line, ParsedId::parse("gpt-4o").line);

        let compact_date = ParsedId::parse("claude-opus-4-5-20251101");
        assert_eq!(compact_date.version, [4, 5]);
        assert!(compact_date.snapshot());

        // Version position does not split a family into two lines.
        let old_style = ParsedId::parse("claude-3-5-sonnet-20241022");
        assert_eq!(old_style.version, [3, 5]);
        assert_eq!(old_style.line, ParsedId::parse("claude-sonnet-4-5").line);

        // Zero-padded parts are dates or build tags, never versions.
        for id in [
            "gemini-2.5-pro-preview-05-06",
            "google/gemini-2.5-flash-preview-09-2025",
        ] {
            let parsed = ParsedId::parse(id);
            assert_eq!(parsed.version, [2, 5], "{id}");
            assert!(parsed.snapshot(), "{id}");
        }
        let build = ParsedId::parse("gemini-2.0-flash-001");
        assert_eq!(build.version, [2, 0]);
        assert_eq!(build.stamp, [1]);
    }

    #[test]
    fn a_newer_snapshot_beats_an_older_alias() {
        let catalogs = catalogs(&[("p", &["claude-opus-4-1", "claude-opus-4-5-20251101"])]);
        assert_eq!(
            resolved(resolve_model(
                "opus",
                &catalogs,
                ProviderPreference::default()
            )),
            "p:claude-opus-4-5-20251101"
        );
        // Among snapshots of one version, the latest; an alias beats both.
        let dated = self::catalogs(&[("p", &["kimi-k2-0711", "kimi-k2-0905"])]);
        assert_eq!(
            resolved(resolve_model("kimi", &dated, ProviderPreference::default())),
            "p:kimi-k2-0905"
        );
        let aliased = self::catalogs(&[(
            "p",
            &[
                "claude-opus-4-5-20251101",
                "claude-opus-4-5",
                "claude-opus-4-5-20250101",
            ],
        )]);
        assert_eq!(
            resolved(resolve_model(
                "opus",
                &aliased,
                ProviderPreference::default()
            )),
            "p:claude-opus-4-5"
        );
    }

    #[test]
    fn a_provider_listing_only_snapshots_still_competes() {
        let catalogs = catalogs(&[
            ("anthropic", &["claude-opus-4-5-20251101"]),
            ("github-copilot", &["claude-opus-4.5"]),
        ]);
        let preferred = ["anthropic".to_owned()];
        assert_eq!(
            resolved(resolve_model(
                "opus",
                &catalogs,
                ProviderPreference {
                    preferred: &preferred,
                    current: Some("github-copilot"),
                },
            )),
            "anthropic:claude-opus-4-5-20251101"
        );
        assert!(matches!(
            resolve_model("opus", &catalogs, ProviderPreference::default()),
            ModelResolution::AmbiguousProvider(_)
        ));
    }

    #[test]
    fn old_and_new_naming_schemes_are_one_family() {
        let catalogs = catalogs(&[(
            "openrouter",
            &[
                "anthropic/claude-3-5-sonnet-20241022",
                "anthropic/claude-3.5-sonnet",
                "anthropic/claude-sonnet-4.5",
            ],
        )]);
        assert_eq!(
            resolved(resolve_model(
                "sonnet",
                &catalogs,
                ProviderPreference::default()
            )),
            "openrouter:anthropic/claude-sonnet-4.5"
        );
        let gemini = self::catalogs(&[(
            "p",
            &[
                "gemini-2.5-pro",
                "gemini-2.5-pro-preview-05-06",
                "gemini-2.0-flash-001",
            ],
        )]);
        assert_eq!(
            resolved(resolve_model(
                "gemini pro",
                &gemini,
                ProviderPreference::default()
            )),
            "p:gemini-2.5-pro"
        );
    }

    #[test]
    fn exact_ids_compete_with_the_same_model_on_other_providers() {
        let catalogs = catalogs(&[
            (
                "anthropic-claude",
                &["claude-opus-4-5", "claude-opus-4-5-20251101"],
            ),
            ("github-copilot", &["claude-opus-4.5", "claude-opus-4.1"]),
        ]);
        // The parent's provider serves the same model under its own id.
        assert_eq!(
            resolved(resolve_model(
                "claude-opus-4-5",
                &catalogs,
                ProviderPreference {
                    preferred: &[],
                    current: Some("github-copilot"),
                },
            )),
            "github-copilot:claude-opus-4.5"
        );
        let ModelResolution::AmbiguousProvider(candidates) =
            resolve_model("claude-opus-4-5", &catalogs, ProviderPreference::default())
        else {
            panic!("expected provider ambiguity");
        };
        assert_eq!(
            ids(&candidates),
            [
                "anthropic-claude:claude-opus-4-5",
                "github-copilot:claude-opus-4.5",
            ]
        );
        // A dated snapshot is pinned to the provider that lists it.
        assert_eq!(
            resolved(resolve_model(
                "claude-opus-4-5-20251101",
                &catalogs,
                ProviderPreference {
                    preferred: &[],
                    current: Some("github-copilot"),
                },
            )),
            "anthropic-claude:claude-opus-4-5-20251101"
        );
    }

    #[test]
    fn family_name_resolves_to_the_newest_version() {
        let catalogs = catalogs(&[("anthropic-claude", CLAUDE)]);
        let pick = |query| {
            resolved(resolve_model(
                query,
                &catalogs,
                ProviderPreference::default(),
            ))
        };
        assert_eq!(pick("opus"), "anthropic-claude:claude-opus-5-6");
        assert_eq!(pick("Opus"), "anthropic-claude:claude-opus-5-6");
        assert_eq!(pick("sonnet"), "anthropic-claude:claude-sonnet-5-6");
        // A partial version pins the major release and takes its newest minor.
        assert_eq!(pick("opus 4"), "anthropic-claude:claude-opus-4-8");
        assert_eq!(pick("opus4.5"), "anthropic-claude:claude-opus-4-5");
        assert_eq!(pick("claude opus 5"), "anthropic-claude:claude-opus-5-6");
    }

    #[test]
    fn exact_ids_are_never_upgraded() {
        let catalogs = catalogs(&[("anthropic-claude", CLAUDE)]);
        let pick = |query| {
            resolved(resolve_model(
                query,
                &catalogs,
                ProviderPreference::default(),
            ))
        };
        assert_eq!(pick("claude-opus-4-5"), "anthropic-claude:claude-opus-4-5");
        assert_eq!(
            pick("claude-opus-4-5-20251101"),
            "anthropic-claude:claude-opus-4-5-20251101"
        );
    }

    #[test]
    fn dated_snapshots_only_stand_in_for_lines_without_an_alias() {
        let with_alias = catalogs(&[("p", &["gpt-4o", "gpt-4o-2024-08-06"])]);
        assert_eq!(
            resolved(resolve_model(
                "4o",
                &with_alias,
                ProviderPreference::default()
            )),
            "p:gpt-4o"
        );
        let only_dated = catalogs(&[("p", &["kimi-k2-0905"])]);
        assert_eq!(
            resolved(resolve_model(
                "kimi",
                &only_dated,
                ProviderPreference::default()
            )),
            "p:kimi-k2-0905"
        );
    }

    #[test]
    fn the_plainest_line_wins_over_variants() {
        let catalogs = catalogs(&[(
            "openai-codex",
            &[
                "gpt-5.5",
                "gpt-5.5-mini",
                "gpt-5.5-codex",
                "gpt-5.4",
                "gpt-5",
            ],
        )]);
        let pick = |query| {
            resolved(resolve_model(
                query,
                &catalogs,
                ProviderPreference::default(),
            ))
        };
        assert_eq!(pick("gpt"), "openai-codex:gpt-5.5");
        assert_eq!(pick("gpt 5.4"), "openai-codex:gpt-5.4");
        assert_eq!(pick("mini"), "openai-codex:gpt-5.5-mini");
        assert_eq!(pick("codex"), "openai-codex:gpt-5.5-codex");

        let deepseek = self::catalogs(&[(
            "opencode-go",
            &[
                "deepseek-v4",
                "deepseek-v4-flash",
                "deepseek-v3.2",
                "deepseek-r1",
            ],
        )]);
        assert_eq!(
            resolved(resolve_model(
                "deepseek",
                &deepseek,
                ProviderPreference::default()
            )),
            "opencode-go:deepseek-v4"
        );
        assert_eq!(
            resolved(resolve_model(
                "deepseek flash",
                &deepseek,
                ProviderPreference::default()
            )),
            "opencode-go:deepseek-v4-flash"
        );
    }

    #[test]
    fn a_plain_line_behind_newer_variants_is_ambiguous() {
        let catalogs = catalogs(&[(
            "openai-codex",
            &[
                "gpt-5.6",
                "gpt-5.6-sol",
                "gpt-6.2-sol",
                "gpt-6-luna",
                "gpt-5.4-mini",
            ],
        )]);
        let ModelResolution::AmbiguousModel(candidates) =
            resolve_model("gpt", &catalogs, ProviderPreference::default())
        else {
            panic!("expected model ambiguity");
        };
        // The plain newest first, then each line that has moved past it.
        assert_eq!(
            ids(&candidates),
            [
                "openai-codex:gpt-5.6",
                "openai-codex:gpt-6-luna",
                "openai-codex:gpt-6.2-sol",
            ]
        );
        // Naming the variant, or a version only the plain line has, is fine.
        assert_eq!(
            resolved(resolve_model(
                "gpt sol",
                &catalogs,
                ProviderPreference::default()
            )),
            "openai-codex:gpt-6.2-sol"
        );
        assert_eq!(
            resolved(resolve_model(
                "gpt 5",
                &catalogs,
                ProviderPreference::default()
            )),
            "openai-codex:gpt-5.6"
        );
    }

    #[test]
    fn equally_plain_lines_are_ambiguous() {
        let catalogs = catalogs(&[("anthropic-claude", CLAUDE)]);
        let ModelResolution::AmbiguousModel(candidates) =
            resolve_model("claude", &catalogs, ProviderPreference::default())
        else {
            panic!("expected model ambiguity");
        };
        assert_eq!(
            ids(&candidates),
            [
                "anthropic-claude:claude-haiku-5-5",
                "anthropic-claude:claude-opus-5-6",
                "anthropic-claude:claude-sonnet-5-6",
            ]
        );
        // Preferences never settle a model ambiguity.
        let preferred = ["anthropic-claude".to_owned()];
        assert!(matches!(
            resolve_model(
                "claude",
                &catalogs,
                ProviderPreference {
                    preferred: &preferred,
                    current: Some("anthropic-claude"),
                },
            ),
            ModelResolution::AmbiguousModel(_)
        ));
    }

    #[test]
    fn unknown_or_blank_requests_are_not_found() {
        let catalogs = catalogs(&[("anthropic-claude", CLAUDE)]);
        for query in ["", "  ", "gemini", "opus 9", "-"] {
            assert_eq!(
                resolve_model(query, &catalogs, ProviderPreference::default()),
                ModelResolution::NotFound,
                "{query:?}"
            );
        }
    }

    fn shared_opus() -> Vec<(String, Vec<ModelInfo>)> {
        catalogs(&[
            ("anthropic-claude", &["claude-opus-5-5", "claude-opus-5"]),
            ("github-copilot", &["claude-opus-5.5", "gpt-5.4"]),
            ("openrouter", &["anthropic/claude-opus-5", "openai/gpt-5.5"]),
        ])
    }

    #[test]
    fn only_providers_with_the_newest_version_compete() {
        let ModelResolution::AmbiguousProvider(candidates) =
            resolve_model("opus", &shared_opus(), ProviderPreference::default())
        else {
            panic!("expected provider ambiguity");
        };
        assert_eq!(
            ids(&candidates),
            [
                "anthropic-claude:claude-opus-5-5",
                "github-copilot:claude-opus-5.5",
            ]
        );
    }

    #[test]
    fn the_current_provider_breaks_ties_without_a_preference_list() {
        let pick = |current| {
            resolve_model(
                "opus",
                &shared_opus(),
                ProviderPreference {
                    preferred: &[],
                    current: Some(current),
                },
            )
        };
        assert_eq!(
            resolved(pick("github-copilot")),
            "github-copilot:claude-opus-5.5"
        );
        // The current provider only wins when it is one of the tied ones.
        assert!(matches!(
            pick("openrouter"),
            ModelResolution::AmbiguousProvider(_)
        ));
    }

    #[test]
    fn a_preference_list_replaces_the_current_provider_tie_break() {
        let preferred = ["openrouter".to_owned(), "anthropic-claude".to_owned()];
        let pick = |current| {
            resolve_model(
                "opus",
                &shared_opus(),
                ProviderPreference {
                    preferred: &preferred,
                    current: Some(current),
                },
            )
        };
        assert_eq!(
            resolved(pick("github-copilot")),
            "anthropic-claude:claude-opus-5-5"
        );
        let unrelated = ["opencode-go".to_owned()];
        assert!(matches!(
            resolve_model(
                "opus",
                &shared_opus(),
                ProviderPreference {
                    preferred: &unrelated,
                    current: Some("github-copilot"),
                },
            ),
            ModelResolution::AmbiguousProvider(_)
        ));
    }

    #[test]
    fn a_single_provider_needs_no_tie_break() {
        assert_eq!(
            resolved(resolve_model(
                "gpt",
                &shared_opus(),
                ProviderPreference::default()
            )),
            "openrouter:openai/gpt-5.5"
        );
        // A vendor-prefixed id still competes with the same model elsewhere.
        assert!(matches!(
            resolve_model(
                "anthropic/claude-opus-5",
                &shared_opus(),
                ProviderPreference::default()
            ),
            ModelResolution::AmbiguousProvider(_)
        ));
        assert_eq!(
            resolved(resolve_model(
                "anthropic/claude-opus-5",
                &shared_opus(),
                ProviderPreference {
                    preferred: &[],
                    current: Some("openrouter"),
                },
            )),
            "openrouter:anthropic/claude-opus-5"
        );
    }

    #[test]
    fn versions_compare_numerically_with_implicit_zeros() {
        assert_eq!(compare_versions(&[5], &[5, 0]), Ordering::Equal);
        assert_eq!(compare_versions(&[4, 10], &[4, 9]), Ordering::Greater);
        assert_eq!(compare_versions(&[4, 8], &[5]), Ordering::Less);
    }
}
