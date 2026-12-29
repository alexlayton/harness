use super::{Concurrency, Tool, ToolOutput, ToolPrompt, ToolSpec, resolve_workspace_path};
use async_trait::async_trait;
use fff_search::{
    Constraint, FFFMode, FilePicker, FilePickerOptions, FrecencyTracker, FuzzySearchOptions,
    GrepMode, GrepResult, GrepSearchOptions, MixedItemRef, MixedSearchConfig, PaginationArgs,
    QueryParser, Score, SharedFilePicker, SharedFrecency, parse_grep_query,
};
use llm::ToolDefinition;
use llm::util::truncate_utf8_prefix;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::fs;
use tokio::sync::{OnceCell, Semaphore};
use tokio_util::sync::CancellationToken;

pub const DEFAULT_FIND_LIMIT: usize = 100;
pub const MAX_FIND_LIMIT: usize = 500;
pub const DEFAULT_GREP_LIMIT: usize = 50;
pub const MAX_GREP_LIMIT: usize = 500;
/// Largest context window either side of a match. Models routinely ask for
/// 30-75 lines around one hit in a file they named, so leave plenty of room;
/// [`format_grep_output`] bounds the rendered size regardless.
pub const MAX_GREP_CONTEXT: usize = 100;
/// A pathological regex can spend minutes scanning a large tree; cap each
/// grep call at a generous budget and return partial results with a notice.
const GREP_TIME_BUDGET_MS: u64 = 10_000;
const MAX_SEARCH_CANDIDATES: usize = 20_000;
/// Smallest candidate window for an unscoped `find`; see `search_sync`.
const MIN_FIND_WINDOW: usize = 200;
const MAX_OUTPUT_LINES: usize = 2_000;
const MAX_OUTPUT_BYTES: usize = 50 * 1024;
const MAX_TRUNCATION_NOTICE_BYTES: usize = 512;
/// Matches kept per file. FFF's own default (200) lets a handful of large
/// files consume the whole match budget, hiding every other matching file.
const MAX_GREP_MATCHES_PER_FILE: usize = 10;
/// Bound each copied match/context excerpt while preserving its location.
const MAX_GREP_CONTENT_BYTES: usize = 4 * 1024;
const MAX_GREP_RENDER_LINE_BYTES: usize = 8 * 1024;
const GREP_LINE_TRUNCATION: &str = " … [line truncated]";

/// Cadence of the scan-wait loop in [`search_sync`].  fff's `wait_for_scan`
/// polls internally every 10 ms, so scan-completion latency is unaffected by
/// this outer interval; it only governs how often the loop can observe
/// cancellation and enforce the overall timeout.  A 200 ms cadence keeps a
/// 10 s cancelled scan to ~50 wake-ups instead of ~200 at 50 ms.
const SCAN_WAIT_POLL: Duration = Duration::from_millis(200);

/// Runtime knobs for the long-lived FFF index and bounded searches.
#[derive(Clone, Debug)]
pub struct FindConfig {
    pub scan_timeout: Duration,
    pub max_concurrent_searches: usize,
    pub default_limit: usize,
    pub max_limit: usize,
    /// Directory for the persistent frecency database that boosts recently
    /// modified files. FFF's watcher records changes on disk in AI mode, with
    /// a cooldown so bursts of edits count once; reads are not recorded,
    /// since agents read far more files than they work on, and boosting every
    /// file looked at would drown out the ones changed. `None` disables it, which is what
    /// tests and embedders that must not write to disk want. The database is
    /// safe to share between workspaces, processes, and subagents: FFF pools
    /// one LMDB environment per path within a process and LMDB arbitrates
    /// across processes.
    pub frecency_dir: Option<PathBuf>,
}

impl Default for FindConfig {
    fn default() -> Self {
        Self {
            scan_timeout: Duration::from_secs(10),
            max_concurrent_searches: 2,
            default_limit: DEFAULT_FIND_LIMIT,
            max_limit: MAX_FIND_LIMIT,
            frecency_dir: None,
        }
    }
}

/// `$HARNESS_STATE_DIR/frecency`, else `~/.harness/frecency`.
pub fn default_frecency_dir() -> Option<PathBuf> {
    let non_empty = |name: &str| {
        std::env::var_os(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    };
    let root = non_empty("HARNESS_STATE_DIR").or_else(|| {
        non_empty("HOME")
            .or_else(|| non_empty("USERPROFILE"))
            .map(|home| home.join(".harness"))
    })?;
    Some(root.join("frecency"))
}

/// Open the frecency database, failing open: ranking is a nicety, so a corrupt
/// or unwritable database must never break `find` or `grep`.
fn open_frecency(dir: Option<&Path>) -> SharedFrecency {
    let Some(dir) = dir else {
        return SharedFrecency::noop();
    };
    let shared = SharedFrecency::default();
    match FrecencyTracker::open(dir).and_then(|tracker| shared.init(tracker)) {
        Ok(()) => shared,
        Err(error) => {
            tracing::warn!(%error, path = %dir.display(), "frecency disabled");
            SharedFrecency::noop()
        }
    }
}

/// A per-workspace, watched FFF index. The [`FilePicker`] is created lazily
/// on first use — never during tool-registry construction — so process startup
/// does not pay for a full filesystem scan before the first frame paints. The
/// scan itself then runs on fff's own background thread while the UI is live;
/// the first `find`/`grep` call awaits scan completion exactly as before.
pub struct FileSearchIndex {
    root: PathBuf,
    picker: OnceCell<SharedFilePicker>,
    config: FindConfig,
    search_slots: Arc<Semaphore>,
    shutdown: AtomicBool,
}

impl FileSearchIndex {
    pub fn new(root: impl AsRef<Path>) -> Result<Self, String> {
        Self::new_with_config(root, FindConfig::default())
    }

    pub fn new_with_config(root: impl AsRef<Path>, config: FindConfig) -> Result<Self, String> {
        let root = std::fs::canonicalize(root.as_ref())
            .map_err(|error| format!("cannot canonicalize workspace: {error}"))?;
        if !root.is_dir() {
            return Err(format!("workspace is not a directory: {}", root.display()));
        }
        let mut config = config;
        config.max_limit = config.max_limit.clamp(1, MAX_FIND_LIMIT);
        config.default_limit = config.default_limit.clamp(1, config.max_limit);

        Ok(Self {
            root,
            picker: OnceCell::new(),
            search_slots: Arc::new(Semaphore::new(config.max_concurrent_searches.max(1))),
            config,
            shutdown: AtomicBool::new(false),
        })
    }

    /// Create the underlying picker on first use. Construction itself is
    /// cheap (thread spawns only); the filesystem walk runs on fff's own
    /// background thread afterwards, and the first search waits for scan
    /// completion exactly as it always has. Failures are deliberately *not*
    /// cached: [`OnceCell::get_or_try_init`] leaves the cell empty on error,
    /// so a transient failure (e.g. watcher limits) is retried by the next
    /// call. The failed attempt's local picker is dropped, leaving no
    /// half-initialised state behind.
    async fn ensure_picker(&self) -> Result<&SharedFilePicker, String> {
        if self.shutdown.load(Ordering::Acquire) {
            return Err("find index is shut down".into());
        }
        let picker = self
            .picker
            .get_or_try_init(|| async {
                if self.shutdown.load(Ordering::Acquire) {
                    return Err("find index is shut down".to_owned());
                }
                let picker = SharedFilePicker::default();
                FilePicker::new_with_shared_state(
                    picker.clone(),
                    open_frecency(self.config.frecency_dir.as_deref()),
                    FilePickerOptions {
                        base_path: self.root.to_string_lossy().into_owned(),
                        mode: FFFMode::Ai,
                        // Unit tests create many short-lived temporary indexes in
                        // parallel; watchers add no coverage there and can starve
                        // FFF's scan pool. Production indexes remain watched.
                        watch: !cfg!(test),
                        follow_symlinks: false,
                        // Mmap pre-warming measured no gain. The background bigram
                        // index prefilters grep: on a 49k-file tree a rare literal
                        // went from ~800 ms to ~67 ms and common ones 2-3x faster,
                        // for ~1.5 s of background work and no measurable memory.
                        // Searches work while it builds, and the watcher keeps it
                        // current (an edit and a new file were found within 50 ms).
                        enable_mmap_cache: false,
                        enable_content_indexing: true,
                        ..FilePickerOptions::default()
                    },
                )
                .map_err(|error| error.to_string())?;
                Ok(picker)
            })
            .await?;
        if self.shutdown.load(Ordering::Acquire) {
            stop_picker(picker);
            return Err("find index is shut down".into());
        }
        Ok(picker)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn config(&self) -> &FindConfig {
        &self.config
    }

    /// Explicitly stop the watcher and release the picker.  `Drop` calls this
    /// as a safety net, while the application can use it at a known lifecycle
    /// boundary before awaiting its agent task.  A lazily-created index that
    /// was never used has nothing to shut down.
    pub fn shutdown(&self) {
        if self.shutdown.swap(true, Ordering::AcqRel) {
            return;
        }
        // Closing the semaphore makes any search that passed the flag check
        // but has not yet been admitted fail instead of starting new work.
        self.search_slots.close();
        let Some(picker) = self.picker.get() else {
            return;
        };
        stop_picker(picker);
    }

    /// Shared admission for find/grep/multigrep (CLEANUP-3): one shutdown
    /// check, scope validation, cancellation pre-check, semaphore admission,
    /// and `spawn_blocking` join — previously copy-pasted across all three
    /// with only the sync job differing. The job closure receives the cloned
    /// picker, the validated scope, and the cancellation token.
    async fn run_search<T, F>(
        &self,
        task: &str,
        scope: Option<String>,
        allow_file: bool,
        cancel: CancellationToken,
        job: impl FnOnce(SharedFilePicker, Option<SearchScope>, CancellationToken, Arc<AtomicBool>) -> F,
    ) -> Result<T, String>
    where
        F: FnOnce() -> Result<T, String> + Send + 'static,
        T: Send + 'static,
    {
        if self.shutdown.load(Ordering::Acquire) {
            return Err(format!("{task} index is shut down"));
        }
        let picker = self.ensure_picker().await?.clone();
        let scope = match scope {
            Some(scope) if !scope.trim().is_empty() && scope != "." => {
                self.validate_scope(&scope, allow_file).await?
            }
            _ => None,
        };
        if cancel.is_cancelled() {
            return Err("cancelled".into());
        }
        let permit = tokio::select! {
            permit = Arc::clone(&self.search_slots).acquire_owned() => {
                permit.map_err(|_| format!("{task} index is shut down"))?
            }
            _ = cancel.cancelled() => return Err("cancelled".into()),
        };
        let cancel_for_job = cancel.clone();
        // FFF's grep cannot see the async token; this flag stops it early so
        // a cancelled search releases its slot instead of running on.
        let abort = Arc::new(AtomicBool::new(false));
        let run = job(picker, scope, cancel_for_job, abort.clone());
        let join = tokio::task::spawn_blocking(move || {
            // If the caller is cancelled while FFF is doing synchronous work,
            // the task still owns the semaphore permit. This keeps repeated
            // cancellations from creating unbounded detached searches.
            let _permit = permit;
            run()
        });
        tokio::select! {
            result = join => result.map_err(|error| format!("{task} search task failed: {error}"))?,
            _ = cancel.cancelled() => {
                abort.store(true, Ordering::Release);
                Err("cancelled".into())
            }
        }
    }

    async fn search(
        &self,
        query: String,
        scope: Option<String>,
        limit: usize,
        cancel: CancellationToken,
    ) -> Result<SearchOutput, String> {
        if query.trim().is_empty() {
            return Err("query must not be empty".into());
        }
        self.run_search(
            "find",
            scope,
            false,
            cancel,
            |picker, scope, cancel, _abort| {
                let query = query.clone();
                let scan_timeout = self.config.scan_timeout;
                move || {
                    search_sync(
                        &picker,
                        &query,
                        scope.as_ref().map(|scope| scope.path.as_str()),
                        limit,
                        scan_timeout,
                        &cancel,
                    )
                }
            },
        )
        .await
    }

    /// Search file contents for a pattern across the same watched index used
    /// by [`Self::search`]. Admission (shutdown/scope/cancel/semaphore) is
    /// the shared [`Self::run_search`]; only the grep job differs.
    // Each argument is a distinct, independently optional search parameter.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn grep(
        &self,
        pattern: String,
        scope: Option<String>,
        limit: usize,
        context: usize,
        mode: GrepMode,
        offset: usize,
        cancel: CancellationToken,
    ) -> Result<GrepRawOutput, String> {
        if pattern.trim().is_empty() {
            return Err("pattern must not be empty".into());
        }
        let options = GrepSearchOptions {
            // Ask FFF for one sentinel match beyond the public hard cap. Its
            // page limit is soft (it finishes the current file), so Harness
            // still applies the aggregate limit while collecting below.
            // The limit is a page size: FFF finishes the file that fills the
            // page and reports where the next page starts, so nothing is cut
            // mid-file and `offset` resumes exactly.
            page_limit: limit,
            file_offset: offset,
            // Fixed, not tied to `limit`: offsets advance by whole files, so a
            // smaller per-file cap would make the rest of a file unreachable.
            max_matches_per_file: MAX_GREP_MATCHES_PER_FILE,
            mode,
            before_context: context,
            after_context: context,
            trim_whitespace: true,
            // Cheap (~2%) tagging of lines that look like definitions, used to
            // list the files that define a symbol before those that only use it.
            classify_definitions: true,
            time_budget_ms: GREP_TIME_BUDGET_MS,
            ..GrepSearchOptions::default()
        };
        self.run_search(
            "grep",
            scope,
            true,
            cancel,
            |picker, scope, cancel, abort| {
                let scan_timeout = self.config.scan_timeout;
                let mut options = options;
                options.abort_signal = Some(abort);
                move || {
                    grep_sync(
                        &picker,
                        &pattern,
                        scope.as_ref(),
                        &options,
                        limit,
                        scan_timeout,
                        &cancel,
                    )
                }
            },
        )
        .await
    }

    /// Search for several literal alternatives in one native FFF traversal.
    /// Admission is the shared [`Self::run_search`]; only the multigrep job
    /// differs.
    pub(crate) async fn multi_grep(
        &self,
        patterns: Vec<String>,
        scope: Option<String>,
        limit: usize,
        context: usize,
        offset: usize,
        cancel: CancellationToken,
    ) -> Result<GrepRawOutput, String> {
        let options = GrepSearchOptions {
            // The limit is a page size: FFF finishes the file that fills the
            // page and reports where the next page starts, so nothing is cut
            // mid-file and `offset` resumes exactly.
            page_limit: limit,
            file_offset: offset,
            // Fixed, not tied to `limit`: offsets advance by whole files, so a
            // smaller per-file cap would make the rest of a file unreachable.
            max_matches_per_file: MAX_GREP_MATCHES_PER_FILE,
            mode: GrepMode::PlainText,
            before_context: context,
            after_context: context,
            trim_whitespace: true,
            // Cheap (~2%) tagging of lines that look like definitions, used to
            // list the files that define a symbol before those that only use it.
            classify_definitions: true,
            time_budget_ms: GREP_TIME_BUDGET_MS,
            ..GrepSearchOptions::default()
        };
        self.run_search(
            "grep",
            scope,
            true,
            cancel,
            |picker, scope, cancel, abort| {
                let scan_timeout = self.config.scan_timeout;
                let mut options = options;
                options.abort_signal = Some(abort);
                move || {
                    multi_grep_sync(
                        &picker,
                        &patterns,
                        scope.as_ref(),
                        &options,
                        limit,
                        scan_timeout,
                        &cancel,
                    )
                }
            },
        )
        .await
    }

    /// Resolve a model-supplied scope to a workspace-relative directory, or
    /// a single file when `allow_file` is set. `None` means the whole
    /// workspace (the scope resolved to the root).
    async fn validate_scope(
        &self,
        scope: &str,
        allow_file: bool,
    ) -> Result<Option<SearchScope>, String> {
        let candidate = resolve_workspace_path(scope, &self.root, false).await?;
        let canonical = fs::canonicalize(&candidate)
            .await
            .map_err(|error| format!("cannot use search path {scope}: {error}"))?;
        if !canonical.starts_with(&self.root) {
            return Err(format!(
                "search path {scope} is outside workspace root {}",
                self.root.display()
            ));
        }
        let metadata = fs::metadata(&canonical)
            .await
            .map_err(|error| format!("cannot inspect search path {scope}: {error}"))?;
        let file = metadata.is_file();
        if !metadata.is_dir() && !(allow_file && file) {
            return Err(if allow_file {
                format!("search path {scope} is not a file or directory")
            } else {
                format!("search path {scope} is not a directory")
            });
        }
        let relative = canonical
            .strip_prefix(&self.root)
            .map_err(|_| format!("search path {scope} is outside the workspace"))?
            .to_string_lossy()
            .slash_separators()
            .trim_matches('/')
            .to_owned();
        Ok((!relative.is_empty()).then_some(SearchScope {
            path: relative,
            file,
        }))
    }
}

/// Bounded echo of a user query in a no-result message.
fn echo(query: &str) -> String {
    const MAX_ECHO_BYTES: usize = 200;
    if query.len() <= MAX_ECHO_BYTES {
        return query.to_owned();
    }
    format!("{}…", truncate_utf8_prefix(query, MAX_ECHO_BYTES))
}

/// Display paths with `/`. Only Windows uses `\` as a separator; on Unix a
/// backslash is a literal file-name character and must be kept.
trait SlashSeparators {
    fn slash_separators(&self) -> String;
}

impl<T: AsRef<str> + ?Sized> SlashSeparators for T {
    fn slash_separators(&self) -> String {
        if cfg!(windows) {
            self.as_ref().replace('\\', "/")
        } else {
            self.as_ref().to_owned()
        }
    }
}

fn stop_picker(picker: &SharedFilePicker) {
    picker.cancel();
    picker.shutdown_watches_and_wait();
    if let Ok(mut guard) = picker.write() {
        if let Some(picker) = guard.as_mut() {
            picker.cancel();
            picker.stop_background_monitor();
        }
        guard.take();
    }
}

impl Drop for FileSearchIndex {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Debug)]
struct SearchOutput {
    paths: Vec<String>,
    total_matched: usize,
    /// Fuzzy matches dropped for scoring far below the best hit. Zero when
    /// every match was kept.
    weaker_omitted: usize,
}

fn wait_for_scan(
    shared_picker: &SharedFilePicker,
    scan_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<(), String> {
    let scan_start = Instant::now();
    loop {
        if cancel.is_cancelled() {
            return Err("cancelled".into());
        }
        let elapsed = scan_start.elapsed();
        if elapsed >= scan_timeout {
            return Err(format!(
                "initial file scan did not finish within {} seconds",
                scan_timeout.as_secs()
            ));
        }
        let remaining = scan_timeout.saturating_sub(elapsed);
        if shared_picker.wait_for_scan(remaining.min(SCAN_WAIT_POLL)) {
            return Ok(());
        }
    }
}

fn search_sync(
    shared_picker: &SharedFilePicker,
    query: &str,
    scope: Option<&str>,
    requested_limit: usize,
    scan_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<SearchOutput, String> {
    wait_for_scan(shared_picker, scan_timeout, cancel)?;

    let guard = shared_picker
        .read()
        .map_err(|error| format!("cannot access find index: {error}"))?;
    let picker = guard
        .as_ref()
        .ok_or_else(|| "find index is unavailable".to_owned())?;

    // MixedSearchConfig preserves a trailing slash as the directory-only
    // signal and keeps ordinary fuzzy path text intact.  The generated glob
    // adds exact directory scoping without a second FilePicker.
    let parser = QueryParser::new(MixedSearchConfig);
    let mut parsed = parser.parse(query);
    let scoped_glob = scope.map(|scope| format!("{}/**", escape_glob(scope)));
    if let Some(glob) = scoped_glob.as_deref() {
        parsed.constraints.push(Constraint::Glob(glob));
    }

    // Fuzzy matching accepts any subsequence, so strong hits are followed by
    // a long tail of incidental ones (`codemode` matching `openai_codex`).
    // FFF orders candidates by its boosted total, so boosted weak matches can
    // fill a window while stronger, untouched ones sit just beyond it. Start
    // with a few pages' worth and widen only when the cutoff leaves the page
    // short and FFF has more: a full-size window on every call measured ~8x
    // slower on a 52k-file tree (20-40 ms against 3-5 ms). Scoped searches
    // start wide because the scope check below can drop candidates too.
    let mut window = if scope.is_some() {
        MAX_SEARCH_CANDIDATES
    } else {
        requested_limit
            .saturating_mul(4)
            .clamp(MIN_FIND_WINDOW, MAX_SEARCH_CANDIDATES)
    };
    let scope_prefix = scope.map(|scope| format!("{scope}/"));
    loop {
        let result = picker.fuzzy_search_mixed(
            &parsed,
            None,
            FuzzySearchOptions {
                pagination: PaginationArgs {
                    offset: 0,
                    limit: window,
                },
                ..FuzzySearchOptions::default()
            },
        );
        if cancel.is_cancelled() {
            return Err("cancelled".into());
        }
        let unseen = result.total_matched.saturating_sub(result.items.len());

        // Candidates' paths are rendered for the scope check and once more
        // as the cached sort key; the kept results render them again.
        let mut candidates = Vec::with_capacity(result.items.len());
        for (item, score) in result.items.into_iter().zip(result.scores.iter()) {
            if cancel.is_cancelled() {
                return Err("cancelled".into());
            }
            if let Some(prefix) = scope_prefix.as_deref() {
                let path = item_path(&item, picker);
                if path.trim_end_matches('/') != scope.unwrap_or_default()
                    && !path.starts_with(prefix)
                {
                    continue;
                }
            }
            candidates.push((item, fuzzy_relevance(score), score.total));
        }
        // FFF orders by total and breaks ties by newest mtime; tie-break on
        // path instead so equal matches keep a stable, predictable order.
        // Ties are only resolved among the fetched window: a tie group wider
        // than the window is still paged by mtime first.
        candidates.sort_by_cached_key(|(item, _, total)| {
            (std::cmp::Reverse(*total), item_path(item, picker))
        });
        let candidates = candidates
            .into_iter()
            .map(|(item, relevance, _)| (item, relevance))
            .collect();
        let selected = select_relevant(candidates, requested_limit, unseen);
        if selected.weaker_omitted > 0
            && selected.items.len() < requested_limit
            && unseen > 0
            && window < MAX_SEARCH_CANDIDATES
        {
            window = window.saturating_mul(8).min(MAX_SEARCH_CANDIDATES);
            continue;
        }
        return Ok(SearchOutput {
            paths: selected
                .items
                .iter()
                .map(|item| item_path(item, picker))
                .collect(),
            total_matched: selected.total_matched,
            weaker_omitted: selected.weaker_omitted,
        });
    }
}

/// Workspace-relative, slash-separated path; directories end in `/`.
fn item_path(item: &MixedItemRef<'_>, picker: &FilePicker) -> String {
    let (path, is_directory) = match item {
        MixedItemRef::File(file) => (file.relative_path(picker), false),
        MixedItemRef::Dir(directory) => (directory.relative_path(picker), true),
    };
    let path = path.slash_separators();
    if is_directory && !path.ends_with('/') {
        format!("{path}/")
    } else {
        path
    }
}

/// Candidates kept by [`select_relevant`], with counts for the footer.
struct Relevant<T> {
    items: Vec<T>,
    total_matched: usize,
    weaker_omitted: usize,
}

/// Keep candidates whose fuzzy relevance clears [`weak_match_floor`] of the
/// best one, in FFF's order, up to `limit`. `unseen` counts FFF matches
/// beyond the fetched window; their relevance is unknown, so they count as
/// possible results (a truncation) rather than as weak ones.
fn select_relevant<T>(candidates: Vec<(T, i32)>, limit: usize, unseen: usize) -> Relevant<T> {
    let floor = candidates
        .iter()
        .map(|(_, relevance)| *relevance)
        .max()
        .map_or(i32::MIN, weak_match_floor);
    let strong = candidates
        .iter()
        .filter(|(_, relevance)| *relevance >= floor)
        .count();
    let weak = candidates.len() - strong;
    // Activity order is kept among the strong matches: the boosts may reorder
    // relevant files, they just must not decide which ones are relevant.
    let items: Vec<T> = candidates
        .into_iter()
        .filter(|(_, relevance)| *relevance >= floor)
        .map(|(item, _)| item)
        .take(limit)
        .collect();

    // The weak tail is not part of the result, so it never counts as
    // truncation; strong and unseen matches beyond the limit do.
    Relevant {
        items,
        total_matched: strong.saturating_add(unseen),
        weaker_omitted: weak,
    }
}

/// FFF's score without its activity boosts (frecency, git status and git
/// recency). Those reflect what was touched recently, not how well the path
/// matches the query, so they must not move the weak-match cutoff: a boosted
/// file would otherwise raise the floor above equally good, untouched files.
/// Pure-frecency results (a query of only constraints) have no fuzzy part and
/// score zero here, which disables the cutoff.
fn fuzzy_relevance(score: &Score) -> i32 {
    score
        .total
        .saturating_sub(score.frecency_boost)
        .saturating_sub(score.git_status_boost)
        .saturating_sub(score.git_recency_boost)
}

/// Lowest relevance worth showing given the best one. Measured on this repository:
/// strong hits for `codemode` scored 101-116 against 68 and below for the
/// incidental ones, and `registry` scored 117 against 57. Scores are on FFF's
/// own scale, so the threshold is relative to the best hit.
fn weak_match_floor(best: i32) -> i32 {
    // A ratio only makes sense for positive scores; with penalties the best
    // score can be zero or negative, and scaling it would raise the floor
    // above the best hit itself and drop everything.
    if best <= 0 {
        return i32::MIN;
    }
    best.saturating_mul(7) / 10
}

fn escape_glob(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' | '*' | '?' | '[' | ']' | '{' | '}' => {
                escaped.push('\\');
                escaped.push(character);
            }
            character => escaped.push(character),
        }
    }
    escaped
}

/// A validated, workspace-relative search scope. Grep accepts a single file
/// because models routinely pass one (and a rejected call costs a full model
/// round trip); find only accepts directories.
#[derive(Clone, Debug)]
pub(crate) struct SearchScope {
    path: String,
    file: bool,
}

impl SearchScope {
    /// FFF glob constraint selecting exactly this scope.
    fn glob(&self) -> String {
        if self.file {
            escape_glob(&self.path)
        } else {
            format!("{}/**", escape_glob(&self.path))
        }
    }

    /// Defensive post-filter: whether an indexed path lies inside the scope.
    fn contains(&self, candidate: &str) -> bool {
        candidate == self.path
            || (!self.file
                && candidate
                    .strip_prefix(self.path.as_str())
                    .is_some_and(|rest| rest.starts_with('/')))
    }
}

/// Fully formatted, owned result of a grep search.  Everything the formatter
/// needs is copied out while the picker read guard is alive.
pub(crate) struct GrepRawOutput {
    lines: Vec<String>,
    match_count: usize,
    file_count: usize,
    rendered_line_count: usize,
    /// File offset at which the next page starts, when more files remain.
    next_offset: Option<usize>,
    /// Files that reached the per-file match cap, so more matches may exist.
    capped_files: usize,
    /// The page filled at the limit and more files remain from
    /// `next_offset` (always set when this is).
    has_more: bool,
    /// The search stopped before every file was searched (FFF's time
    /// budget), so a missing match does not mean the pattern is absent.
    incomplete: bool,
    pub(crate) regex_fallback_error: Option<String>,
    literal_fallback: bool,
}

fn grep_sync(
    shared_picker: &SharedFilePicker,
    pattern: &str,
    scope: Option<&SearchScope>,
    options: &GrepSearchOptions,
    page_limit: usize,
    scan_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<GrepRawOutput, String> {
    wait_for_scan(shared_picker, scan_timeout, cancel)?;

    let guard = shared_picker
        .read()
        .map_err(|error| format!("cannot access find index: {error}"))?;
    let picker = guard
        .as_ref()
        .ok_or_else(|| "find index is unavailable".to_owned())?;

    let mut parsed = parse_grep_query(pattern);
    let scoped_glob = scope.map(SearchScope::glob);
    if let Some(glob) = scoped_glob.as_deref() {
        parsed.constraints.push(Constraint::Glob(glob));
    }
    if cancel.is_cancelled() {
        return Err("cancelled".into());
    }
    let result = picker.grep(&parsed, options);
    collect_grep_result(result, picker, scope, page_limit, cancel)
}

fn multi_grep_sync(
    shared_picker: &SharedFilePicker,
    patterns: &[String],
    scope: Option<&SearchScope>,
    options: &GrepSearchOptions,
    page_limit: usize,
    scan_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<GrepRawOutput, String> {
    wait_for_scan(shared_picker, scan_timeout, cancel)?;
    let guard = shared_picker
        .read()
        .map_err(|error| format!("cannot access find index: {error}"))?;
    let picker = guard
        .as_ref()
        .ok_or_else(|| "find index is unavailable".to_owned())?;
    let scoped_glob = scope.map(SearchScope::glob);
    let constraints = scoped_glob
        .as_deref()
        .map(|glob| vec![Constraint::Glob(glob)])
        .unwrap_or_default();
    let pattern_refs = patterns.iter().map(String::as_str).collect::<Vec<_>>();
    let result = picker.multi_grep(&pattern_refs, &constraints, options);
    collect_grep_result(result, picker, scope, page_limit, cancel)
}

fn collect_grep_result(
    result: GrepResult<'_>,
    picker: &FilePicker,
    scope: Option<&SearchScope>,
    page_limit: usize,
    cancel: &CancellationToken,
) -> Result<GrepRawOutput, String> {
    let mut source_lines: BTreeMap<(String, u64), (String, bool)> = BTreeMap::new();
    let mut matched_files = BTreeSet::new();
    let mut definition_files = BTreeSet::new();
    let mut per_file: BTreeMap<String, usize> = BTreeMap::new();
    let mut match_count = 0usize;
    for m in &result.matches {
        if cancel.is_cancelled() {
            return Err("cancelled".into());
        }
        let path = result.files[m.file_index]
            .relative_path(picker)
            .slash_separators();
        if scope.is_some_and(|scope| !scope.contains(&path)) {
            continue;
        }
        match_count += 1;
        *per_file.entry(path.clone()).or_default() += 1;
        matched_files.insert(path.clone());
        if m.is_definition {
            definition_files.insert(path.clone());
        }
        let before_count = m.context_before.len();
        for (index, line) in m.context_before.iter().enumerate() {
            let line_number = m.line_number.saturating_sub((before_count - index) as u64);
            source_lines
                .entry((path.clone(), line_number))
                .or_insert_with(|| (bounded_grep_text(line), false));
        }
        source_lines
            .entry((path.clone(), m.line_number))
            .and_modify(|entry| {
                entry.0 = bounded_grep_text(&m.line_content);
                entry.1 = true;
            })
            .or_insert_with(|| (bounded_grep_text(&m.line_content), true));
        for (index, line) in m.context_after.iter().enumerate() {
            let line_number = m.line_number + index as u64 + 1;
            source_lines
                .entry((path.clone(), line_number))
                .or_insert_with(|| (bounded_grep_text(line), false));
        }
    }

    let next_offset = (result.next_file_offset > 0).then_some(result.next_file_offset);
    let mut ordered = source_lines
        .into_iter()
        .map(|((path, line_number), (content, is_match))| {
            let separator = if is_match { ':' } else { '-' };
            let line = format!("{path}{separator}{line_number}{separator}{content}");
            (path, line)
        })
        .collect::<Vec<_>>();
    // Stable, so files keep path order within each group and lines stay in
    // line order: definitions first, then everything else.
    ordered.sort_by_key(|(path, _)| !definition_files.contains(path));
    let lines = ordered
        .into_iter()
        .map(|(_, line)| line)
        .collect::<Vec<_>>();
    let rendered_line_count = lines.len();
    Ok(GrepRawOutput {
        lines,
        match_count,
        file_count: matched_files.len(),
        rendered_line_count,
        capped_files: per_file
            .values()
            .filter(|count| **count >= MAX_GREP_MATCHES_PER_FILE)
            .count(),
        // More files remain: the page filled when it reached the limit,
        // otherwise FFF's time budget ran out first.
        has_more: next_offset.is_some() && match_count >= page_limit,
        incomplete: next_offset.is_some() && match_count < page_limit,
        next_offset,
        regex_fallback_error: result.regex_fallback_error.clone(),
        literal_fallback: result.literal_fallback,
    })
}

fn bounded_grep_text(text: &str) -> String {
    bounded_grep_excerpt(text, MAX_GREP_CONTENT_BYTES)
}

fn bounded_grep_excerpt(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let prefix = truncate_utf8_prefix(text, max_bytes.saturating_sub(GREP_LINE_TRUNCATION.len()));
    format!("{prefix}{GREP_LINE_TRUNCATION}")
}

pub struct FindTool {
    index: Arc<FileSearchIndex>,
}

impl FindTool {
    pub fn new(index: Arc<FileSearchIndex>) -> Self {
        Self { index }
    }
}

#[async_trait]
impl Tool for FindTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            definition: ToolDefinition {
                name: "find".into(),
                description: "Search indexed project files and directories using a fuzzy FFF query. Plain words match fuzzily against paths; add space-separated constraints to narrow them: `*.rs` or `**/*.json` (glob), `!test` (exclude), `status:modified|untracked|staged` (git state), and a trailing `/` for directories only, e.g. `parser *.rs !test`. Strong matches come first and weak fuzzy ones are dropped. Results respect repository ignore rules and are returned as paths relative to the workspace.".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Fuzzy filename or path query, optionally with constraints such as *.rs, !test or status:modified"
                        },
                        "path": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Optional workspace-relative directory scope. Omit this field to search the entire workspace; when provided it must not be empty."
                        },
                        "limit": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_FIND_LIMIT,
                            "default": DEFAULT_FIND_LIMIT,
                            "description": "Maximum number of results"
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }),
            },
            prompt: ToolPrompt::new(
                "Find files and directories",
                ["Use find for path discovery instead of shell searches.".to_owned()],
            ),
        }
    }

    fn concurrency(&self, _args: &Value) -> Concurrency {
        Concurrency::ReadOnly
    }

    fn accepts_restored_secrets(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, cancel: CancellationToken) -> ToolOutput {
        let query = match args.get("query").and_then(Value::as_str) {
            Some(query) if !query.trim().is_empty() => query.trim().to_owned(),
            _ => return error("find", "query must be a non-empty string"),
        };
        let path = match args.get("path") {
            None => None,
            Some(Value::String(path)) if !path.trim().is_empty() => Some(path.clone()),
            Some(_) => return error("find", "path must be a non-empty string when provided"),
        };
        let limit = match args.get("limit") {
            None => self
                .index
                .config
                .default_limit
                .min(self.index.config.max_limit),
            Some(value) => match value.as_u64() {
                Some(value)
                    if value > 0
                        && value <= self.index.config.max_limit as u64
                        && value <= usize::MAX as u64 =>
                {
                    value as usize
                }
                _ => {
                    return error(
                        "find",
                        &format!(
                            "limit must be a positive integer no greater than {}",
                            self.index.config.max_limit
                        ),
                    );
                }
            },
        };
        if cancel.is_cancelled() {
            return error(&format!("find {query}"), "cancelled");
        }

        let summary = match path.as_deref() {
            Some(path) => format!("find {query} in {path}"),
            None => format!("find {query}"),
        };
        let result = self.index.search(query.clone(), path, limit, cancel).await;
        match result {
            Ok(result) => {
                let content = format_results(&query, result, limit, self.index.config.max_limit);
                ToolOutput {
                    content,
                    is_error: false,
                    summary,
                    images: Vec::new(),
                }
            }
            Err(message) => error(&summary, &message),
        }
    }
}

fn format_results(
    query: &str,
    result: SearchOutput,
    requested_limit: usize,
    max_limit: usize,
) -> String {
    if result.paths.is_empty() {
        return format!("No files found for query `{}`.", echo(query));
    }

    let total = result.total_matched.max(result.paths.len());
    let mut output = String::new();
    let mut shown = 0usize;
    let mut output_truncated = false;
    let output_budget = MAX_OUTPUT_BYTES.saturating_sub(MAX_TRUNCATION_NOTICE_BYTES);
    for path in &result.paths {
        if shown >= MAX_OUTPUT_LINES || output.len() + path.len() + 1 > output_budget {
            output_truncated = true;
            break;
        }
        output.push_str(path);
        output.push('\n');
        shown += 1;
    }

    let limited = total > shown || result.paths.len() >= requested_limit && total > requested_limit;
    if limited || output_truncated {
        let omitted = total.saturating_sub(shown);
        let notice = if requested_limit < max_limit && total > requested_limit {
            format!(
                "[truncated: showing {shown} of at least {total}; increase limit (maximum {max_limit}) or narrow the query]"
            )
        } else if omitted > 0 {
            format!(
                "[truncated: showing {shown} of at least {total}; narrow the query to see fewer results]"
            )
        } else {
            format!("[truncated: showing {shown} results; output size limit reached]")
        };
        if output.len() + notice.len() >= MAX_OUTPUT_BYTES {
            let max_output = MAX_OUTPUT_BYTES.saturating_sub(notice.len() + 1);
            output = truncate_utf8_prefix(&output, max_output).to_owned();
            output.push('\n');
        }
        output.push_str(&notice);
    } else if result.weaker_omitted > 0 {
        output.push_str(&format!(
            "[{} weaker fuzzy match(es) omitted; use a more specific query or a glob such as *.rs to see others]",
            result.weaker_omitted
        ));
    }
    output.trim_end_matches('\n').to_owned()
}

/// Render grep matches ripgrep-style: `path:line:content` for matches and
/// `path-line-content` for context lines, with a trailing notice when results
/// were truncated or the query silently degraded.
pub(crate) fn format_grep_output(raw: GrepRawOutput, pattern: &str) -> String {
    if raw.lines.is_empty() {
        let fallback = if raw.literal_fallback {
            " (query constraints were ignored; searched the full pattern as literal text)"
        } else {
            ""
        };
        if raw.incomplete {
            return format!(
                "No matches for pattern `{}`{fallback} in the files searched before the \
                 search time budget ran out; the pattern can still be present. {}Narrow the path \
                 or the pattern and search again.",
                echo(pattern),
                raw.next_offset
                    .map(|offset| format!("Call again with offset={offset} to continue. "))
                    .unwrap_or_default()
            );
        }
        return format!("No matches for pattern `{}`{fallback}.", echo(pattern));
    }

    let mut output = String::new();
    let mut byte_truncated = false;
    let output_budget = MAX_OUTPUT_BYTES.saturating_sub(MAX_TRUNCATION_NOTICE_BYTES);
    let mut rendered = 0usize;
    for line in &raw.lines {
        // The collector caps real search lines. Cap again here for callers
        // with pre-collected results, so a single oversized first match
        // still yields its path:line rather than only a limit notice.
        let excerpt = bounded_grep_excerpt(line, MAX_GREP_RENDER_LINE_BYTES);
        if rendered >= MAX_OUTPUT_LINES || output.len() + excerpt.len() + 1 > output_budget {
            byte_truncated = true;
            break;
        }
        output.push_str(&excerpt);
        output.push('\n');
        rendered += 1;
    }

    let mut notices: Vec<String> = Vec::new();
    if raw.literal_fallback {
        notices.push(
            "query constraints did not match any files; searched the full pattern as literal text"
                .to_owned(),
        );
    }
    // A size cut shows a prefix of the collected lines, so any `offset=N`
    // resume would skip the matches that were cut; ask for a narrower search
    // instead of offering a resume hint that loses results.
    if byte_truncated {
        notices.push(
            "output size limit reached before every collected line was shown; narrow the pattern or path instead of continuing from an offset"
                .to_owned(),
        );
    }
    if raw.has_more
        && !byte_truncated
        && let Some(offset) = raw.next_offset
    {
        notices.push(format!(
            "limit reached: {} matches in {} file(s); more files remain, call again with offset={offset} to continue (same pattern and path), or narrow the pattern",
            raw.match_count, raw.file_count,
        ));
    }
    if raw.capped_files > 0 {
        notices.push(format!(
            "{} file(s) show only their first {MAX_GREP_MATCHES_PER_FILE} matches; narrow the path or pattern to see more",
            raw.capped_files
        ));
    }
    if raw.incomplete {
        // A size cut already hides the collected tail, so resuming from an
        // offset would skip matches that were never shown. The incomplete
        // warning itself must stay: a timed-out search may have skipped
        // whole files and must not look complete.
        let resume = if byte_truncated {
            String::new()
        } else {
            raw.next_offset
                .map(|offset| format!("call again with offset={offset} to continue, or "))
                .unwrap_or_default()
        };
        notices.push(format!(
            "search time budget reached before all files were searched; results may be \
             incomplete, {resume}narrow the path or pattern"
        ));
    }
    if !raw.has_more && (raw.match_count > 1 || raw.rendered_line_count != raw.match_count) {
        notices.push(format!(
            "{} matches in {} file(s), {} source lines rendered",
            raw.match_count, raw.file_count, rendered
        ));
    }

    if !notices.is_empty() {
        let joined = notices.join("; ");
        let notice_overhead = joined.len() + 3; // \n [ ]
        if output.len() + notice_overhead > MAX_OUTPUT_BYTES {
            let max_output = MAX_OUTPUT_BYTES.saturating_sub(notice_overhead);
            output = truncate_utf8_prefix(&output, max_output).to_owned();
        }
        output.push('\n');
        output.push('[');
        output.push_str(&joined);
        output.push(']');
    }
    output.trim_end_matches('\n').to_owned()
}

fn error(summary: &str, content: &str) -> ToolOutput {
    ToolOutput {
        content: content.to_owned(),
        is_error: true,
        summary: summary.to_owned(),
        images: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    async fn wait_for_results(index: &FileSearchIndex, query: &str) -> SearchOutput {
        index
            .search(query.to_owned(), None, 100, CancellationToken::new())
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn frecency_promotes_recently_used_files_and_fails_open() {
        let workspace = tempdir().unwrap();
        for name in ["note_a.txt", "note_b.txt", "note_c.txt"] {
            std::fs::write(workspace.path().join(name), "x").unwrap();
        }
        let state = tempdir().unwrap();
        let dir = state.path().join("frecency");
        // Seed through a second handle: FFF pools one env per path, so this
        // is the same database the index opens below.
        let tracker = FrecencyTracker::open(&dir).unwrap();
        for _ in 0..5 {
            tracker
                .track_access(&workspace.path().join("note_c.txt").canonicalize().unwrap())
                .unwrap();
        }
        let config = FindConfig {
            frecency_dir: Some(dir),
            ..FindConfig::default()
        };
        let index = FileSearchIndex::new_with_config(workspace.path(), config).unwrap();
        let result = wait_for_results(&index, "note").await;
        assert_eq!(result.paths.first().map(String::as_str), Some("note_c.txt"));
        index.shutdown();

        // A database that cannot be created must not break search.
        let blocker = state.path().join("blocker");
        std::fs::write(&blocker, "file").unwrap();
        let config = FindConfig {
            frecency_dir: Some(blocker.join("frecency")),
            ..FindConfig::default()
        };
        let index = FileSearchIndex::new_with_config(workspace.path(), config).unwrap();
        assert_eq!(wait_for_results(&index, "note").await.paths.len(), 3);
    }

    #[tokio::test]
    async fn shutdown_closes_search_admission() {
        let directory = tempdir().unwrap();
        let index = FileSearchIndex::new(directory.path()).unwrap();
        assert!(!index.search_slots.is_closed());
        index.shutdown();
        assert!(index.search_slots.is_closed());
        assert!(
            Arc::clone(&index.search_slots)
                .acquire_owned()
                .await
                .is_err()
        );
        let error = index
            .search("x".into(), None, 10, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(error.contains("shut down"), "{error}");
    }

    #[tokio::test]
    async fn searches_files_and_directories_without_a_shell() {
        let directory = tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("src/nested")).unwrap();
        std::fs::write(directory.path().join("src/ViewModel.rs"), "fn main() {}\n").unwrap();
        std::fs::write(directory.path().join("src/nested/data.json"), "{}\n").unwrap();

        let index = FileSearchIndex::new_with_config(
            directory.path(),
            FindConfig {
                scan_timeout: Duration::from_secs(5),
                ..FindConfig::default()
            },
        )
        .unwrap();
        let result = wait_for_results(&index, "ViewModel").await;
        assert!(result.paths.iter().any(|path| path == "src/ViewModel.rs"));
        let rust = wait_for_results(&index, "*.rs").await;
        assert!(rust.paths.iter().any(|path| path == "src/ViewModel.rs"));
        let json = wait_for_results(&index, "**/*.json").await;
        assert!(json.paths.iter().any(|path| path == "src/nested/data.json"));
        let dirs = wait_for_results(&index, "nested").await;
        assert!(dirs.paths.iter().any(|path| path == "src/nested/"));
    }

    #[test]
    fn scope_schema_requires_a_non_empty_string_when_present() {
        let directory = tempdir().unwrap();
        let tool = FindTool::new(Arc::new(FileSearchIndex::new(directory.path()).unwrap()));
        let parameters = tool.spec().definition.parameters;

        assert_eq!(parameters["properties"]["path"]["minLength"], 1);
        assert!(
            parameters["properties"]["path"]["description"]
                .as_str()
                .unwrap()
                .contains("Omit this field")
        );
    }

    #[tokio::test]
    async fn validates_scope_and_empty_queries() {
        let directory = tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("src/nested")).unwrap();
        std::fs::write(directory.path().join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(directory.path().join("other.rs"), "fn other() {}\n").unwrap();
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let scoped = index
            .search(
                "*.rs".into(),
                Some("src".into()),
                100,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(scoped.paths, vec!["src/main.rs"]);
        let error = index
            .search(
                "x".into(),
                Some("../outside".into()),
                10,
                CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(error.contains("outside") || error.contains("search path"));
        let error = index
            .search(" ".into(), None, 10, CancellationToken::new())
            .await
            .unwrap_err();
        assert!(error.contains("empty"));
    }

    #[tokio::test]
    async fn respects_ignore_rules_and_excludes_symlinked_files() {
        let directory = tempdir().unwrap();
        std::fs::create_dir_all(directory.path().join("src/ignored")).unwrap();
        std::fs::create_dir(directory.path().join(".git")).unwrap();
        std::fs::write(directory.path().join(".gitignore"), "src/ignored/\n").unwrap();
        std::fs::write(directory.path().join("src/visible.rs"), "visible\n").unwrap();
        std::fs::write(directory.path().join("src/ignored/hidden.rs"), "hidden\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            directory.path().join("src/visible.rs"),
            directory.path().join("src/link.rs"),
        )
        .unwrap();

        let index = FileSearchIndex::new(directory.path()).unwrap();
        let result = wait_for_results(&index, "*.rs").await;
        assert!(result.paths.iter().any(|path| path == "src/visible.rs"));
        assert!(!result.paths.iter().any(|path| path.contains("ignored")));
        #[cfg(unix)]
        assert!(!result.paths.iter().any(|path| path == "src/link.rs"));
    }

    #[tokio::test]
    async fn documented_constraints_narrow_the_results() {
        let directory = tempdir().unwrap();
        for name in [
            "pkg/src/parser.rs",
            "pkg/src/parser_test.rs",
            "pkg/docs/parser.md",
            "pkg/lib/parser.rs",
        ] {
            let path = directory.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "x").unwrap();
        }
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let paths = |query: &'static str| {
            let index = &index;
            async move {
                let mut paths = wait_for_results(index, query).await.paths;
                paths.sort();
                paths
            }
        };
        assert_eq!(
            paths("parser *.rs").await,
            [
                "pkg/lib/parser.rs",
                "pkg/src/parser.rs",
                "pkg/src/parser_test.rs"
            ]
        );
        assert_eq!(
            paths("parser *.rs !test").await,
            ["pkg/lib/parser.rs", "pkg/src/parser.rs"]
        );
        assert_eq!(
            paths("lib/").await,
            ["pkg/lib/"],
            "trailing slash = directories only"
        );
        assert_eq!(paths("parser *.md").await, ["pkg/docs/parser.md"]);
    }

    #[tokio::test]
    async fn git_status_constraint_selects_changed_files() {
        let git = |dir: &Path, args: &[&str]| {
            // Git exports GIT_DIR and friends to hooks; a scratch repository
            // created under them would silently address the outer one instead.
            std::process::Command::new("git")
                .args(["-c", "user.name=t", "-c", "user.email=t@t"])
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_COMMON_DIR")
                .env_remove("GIT_INDEX_FILE")
                .env_remove("GIT_OBJECT_DIRECTORY")
                .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
                .current_dir(dir)
                .output()
                .map(|output| output.status.success())
                .unwrap_or(false)
        };
        let directory = tempdir().unwrap();
        if !git(directory.path(), &["init", "-q"]) {
            return; // no git available; nothing to verify
        }
        std::fs::write(directory.path().join("kept.txt"), "a").unwrap();
        std::fs::write(directory.path().join("changed.txt"), "a").unwrap();
        assert!(git(directory.path(), &["add", "."]));
        assert!(git(directory.path(), &["commit", "-q", "-m", "init"]));
        std::fs::write(directory.path().join("changed.txt"), "b").unwrap();
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let result = wait_for_results(&index, "txt status:modified").await;
        assert_eq!(result.paths, ["changed.txt"]);
    }

    #[tokio::test]
    async fn weak_fuzzy_tail_is_cut_and_reported() {
        let directory = tempdir().unwrap();
        for name in [
            "registry.rs",
            "registry_tests.rs",
            "docs/rendering_engine_notes/guide/internal_style/tokens/yaml.txt",
            "crates/llm/src/retry.rs",
        ] {
            let path = directory.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "x").unwrap();
        }
        // FFF breaks equal scores by newest mtime; make one match newer so
        // the order must come from the path tie-break, not from write timing.
        for (name, seconds) in [
            ("registry.rs", 1_600_000_000),
            ("registry_tests.rs", 1_600_000_100),
        ] {
            let file = std::fs::File::options()
                .write(true)
                .open(directory.path().join(name))
                .unwrap();
            file.set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(seconds))
                .unwrap();
        }
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let result = wait_for_results(&index, "registry").await;
        assert_eq!(
            result.paths.first().map(String::as_str),
            Some("registry.rs")
        );
        assert!(result.weaker_omitted > 0, "{:?}", result.paths);
        assert_eq!(result.paths, ["registry.rs", "registry_tests.rs"]);
        // A cutoff is not a limit truncation and must not claim one.
        assert_eq!(result.total_matched, result.paths.len());
        let output = format_results("registry", result, 100, 500);
        assert!(output.contains("weaker fuzzy match"), "{output}");
        assert!(!output.contains("truncated"), "{output}");
    }

    #[test]
    fn activity_boosts_do_not_move_the_weak_match_cutoff() {
        // An edited file ranks first on total, but its activity boost must not
        // raise the floor: an untouched file with a near-equal fuzzy score
        // stays, and only the genuinely weak tail is cut.
        let hot = Score {
            total: 168,
            frecency_boost: 39,
            git_status_boost: 17,
            ..Score::default()
        };
        let cold = Score {
            total: 110,
            ..Score::default()
        };
        let weak = Score {
            total: 57,
            ..Score::default()
        };
        assert_eq!(fuzzy_relevance(&hot), 112);
        let candidates = [
            ("registry.rs", &hot),
            ("registry_tests.rs", &cold),
            ("retry.rs", &weak),
        ]
        .into_iter()
        .map(|(path, score)| (path.to_owned(), fuzzy_relevance(score)))
        .collect();
        let result = select_relevant(candidates, 100, 0);
        assert_eq!(result.items, ["registry.rs", "registry_tests.rs"]);
        assert_eq!(result.total_matched, 2);
        assert_eq!(result.weaker_omitted, 1);

        // Constraint-only queries rank purely by activity, so nothing is cut.
        let frecency_only = vec![("a.rs".to_owned(), 0), ("b.rs".to_owned(), 0)];
        let result = select_relevant(frecency_only, 1, 0);
        assert_eq!(result.items, ["a.rs"]);
        assert_eq!((result.total_matched, result.weaker_omitted), (2, 0));

        // Boosted weak matches ahead of every strong one in FFF's order must
        // not crowd it out: the page refills from further down the window.
        let crowded: Vec<(String, i32)> = [50, 50, 50, 50, 100, 95]
            .into_iter()
            .enumerate()
            .map(|(index, relevance)| (format!("f{index}"), relevance))
            .collect();
        let result = select_relevant(crowded.clone(), 3, 0);
        assert_eq!(result.items, ["f4", "f5"]);
        assert_eq!((result.total_matched, result.weaker_omitted), (2, 4));

        // Matches past the fetched window are unknown, not weak: they are
        // reported as possible further results, never as omitted weak ones.
        let result = select_relevant(crowded, 3, 10);
        assert_eq!((result.total_matched, result.weaker_omitted), (12, 4));
    }

    #[test]
    fn weak_match_floor_never_exceeds_the_best_score() {
        assert_eq!(weak_match_floor(100), 70);
        for best in [i32::MIN, -50, -1, 0, 1, 7, i32::MAX] {
            assert!(weak_match_floor(best) <= best, "best={best}");
        }
    }

    #[test]
    fn output_is_bounded_and_actionable() {
        let result = SearchOutput {
            paths: (0..600).map(|i| format!("file-{i}.rs")).collect(),
            total_matched: 600,
            weaker_omitted: 0,
        };
        let output = format_results("*.rs", result, 100, 500);
        assert!(output.contains("truncated"));
        assert!(output.contains("increase limit"));
        assert!(output.len() <= MAX_OUTPUT_BYTES);
    }

    #[tokio::test]
    async fn offset_pages_through_every_matching_file_exactly_once() {
        let directory = tempdir().unwrap();
        for i in 0..25 {
            std::fs::write(directory.path().join(format!("f{i:02}.txt")), "needle\n").unwrap();
        }
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let mut seen = Vec::new();
        let mut offset = 0;
        let mut pages = 0;
        loop {
            let raw = index
                .grep(
                    "needle".into(),
                    None,
                    10,
                    0,
                    GrepMode::PlainText,
                    offset,
                    CancellationToken::new(),
                )
                .await
                .unwrap();
            pages += 1;
            seen.extend(raw.lines.iter().cloned());
            let next = raw.next_offset;
            let output = format_grep_output(raw, "needle");
            match next {
                Some(next) => {
                    assert!(output.contains(&format!("offset={next}")), "{output}");
                    assert!(next > offset, "offset must advance");
                    offset = next;
                }
                None => {
                    assert!(!output.contains("offset="), "{output}");
                    break;
                }
            }
            assert!(pages < 10, "paging did not terminate");
        }
        assert!(pages >= 3, "limit 10 over 25 files needs several pages");
        seen.sort();
        let expected: Vec<String> = (0..25).map(|i| format!("f{i:02}.txt:1:needle")).collect();
        assert_eq!(seen, expected, "every match exactly once across pages");
    }

    #[tokio::test]
    async fn files_defining_the_symbol_are_listed_first() {
        let directory = tempdir().unwrap();
        // `a_usage.rs` sorts before `z_def.rs`, so path order alone would put
        // the use ahead of the definition.
        std::fs::write(
            directory.path().join("a_usage.rs"),
            "let x = Widget::new();\n",
        )
        .unwrap();
        std::fs::write(directory.path().join("z_def.rs"), "pub struct Widget {}\n").unwrap();
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let raw = index
            .grep(
                "Widget".into(),
                None,
                50,
                0,
                GrepMode::PlainText,
                0,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(raw.lines.len(), 2, "{:?}", raw.lines);
        assert!(raw.lines[0].starts_with("z_def.rs:1:"), "{:?}", raw.lines);
        assert!(raw.lines[1].starts_with("a_usage.rs:1:"), "{:?}", raw.lines);
    }

    #[tokio::test]
    async fn small_page_does_not_shrink_the_per_file_cap() {
        // Offsets advance by whole files, so if a page of 3 also capped each
        // file at 3 matches, the other 5 here could never be reached.
        let directory = tempdir().unwrap();
        std::fs::write(directory.path().join("many.txt"), "needle\n".repeat(8)).unwrap();
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let grep = index
            .grep(
                "needle".into(),
                None,
                3,
                0,
                GrepMode::PlainText,
                0,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let multi = index
            .multi_grep(
                vec!["needle".into()],
                None,
                3,
                0,
                0,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        for raw in [grep, multi] {
            assert_eq!(raw.match_count, 8, "{:?}", raw.lines);
            assert_eq!(raw.capped_files, 0);
            assert_eq!(raw.next_offset, None);
        }
    }

    #[tokio::test]
    async fn per_file_cap_keeps_every_matching_file_visible() {
        let directory = tempdir().unwrap();
        std::fs::write(directory.path().join("big.txt"), "needle\n".repeat(100)).unwrap();
        std::fs::write(directory.path().join("small.txt"), "needle\n").unwrap();
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let raw = index
            .grep(
                "needle".into(),
                None,
                50,
                0,
                GrepMode::PlainText,
                0,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(raw.file_count, 2, "{:?}", raw.lines);
        assert_eq!(raw.match_count, MAX_GREP_MATCHES_PER_FILE + 1);
        assert_eq!(raw.capped_files, 1);
        let output = format_grep_output(raw, "needle");
        assert!(output.contains("small.txt:1:needle"), "{output}");
        assert!(output.contains("show only their first"), "{output}");
    }

    #[tokio::test]
    async fn long_match_is_bounded_while_collecting() {
        let directory = tempdir().unwrap();
        std::fs::write(
            directory.path().join("long.txt"),
            format!("needle{}\n", "é".repeat(30_000)),
        )
        .unwrap();
        let index = FileSearchIndex::new(directory.path()).unwrap();
        let raw = index
            .grep(
                "needle".into(),
                None,
                10,
                0,
                GrepMode::PlainText,
                0,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(raw.match_count, 1);
        assert!(raw.lines[0].starts_with("long.txt:1:needle"));
        // FFF may apply a smaller excerpt limit before collection. In
        // either case the location remains and copied text stays bounded.
        assert!(raw.lines[0].len() < MAX_GREP_CONTENT_BYTES + 100);
    }

    #[test]
    fn oversized_first_grep_match_retains_its_location() {
        let raw = GrepRawOutput {
            lines: vec![format!(
                "src/long.rs:42:match{}",
                "é".repeat(MAX_OUTPUT_BYTES)
            )],
            match_count: 1,
            file_count: 1,
            rendered_line_count: 1,
            has_more: false,
            incomplete: false,
            next_offset: None,
            capped_files: 0,
            regex_fallback_error: None,
            literal_fallback: false,
        };
        let output = format_grep_output(raw, "match");
        assert!(output.starts_with("src/long.rs:42:match"), "{output}");
        assert!(output.contains(GREP_LINE_TRUNCATION));
        assert!(!output.contains("output size limit reached"));
        assert!(output.len() <= MAX_OUTPUT_BYTES);
    }

    #[test]
    fn size_cut_grep_does_not_offer_an_offset_that_skips_matches() {
        let raw = GrepRawOutput {
            lines: (0..600)
                .map(|i| format!("file-{i}.rs:{i}:line {i} {}", "x".repeat(100)))
                .collect(),
            match_count: 600,
            file_count: 600,
            rendered_line_count: 600,
            has_more: true,
            incomplete: false,
            next_offset: Some(600),
            capped_files: 0,
            regex_fallback_error: None,
            literal_fallback: false,
        };
        let output = format_grep_output(raw, "line");
        assert!(output.contains("output size limit reached"), "{output}");
        assert!(!output.contains("offset=600"), "{output}");
        assert!(output.len() <= MAX_OUTPUT_BYTES);

        let incomplete = GrepRawOutput {
            lines: (0..600)
                .map(|i| format!("file-{i}.rs:{i}:line {i} {}", "x".repeat(100)))
                .collect(),
            match_count: 600,
            file_count: 600,
            rendered_line_count: 600,
            has_more: false,
            incomplete: true,
            next_offset: Some(12),
            capped_files: 0,
            regex_fallback_error: None,
            literal_fallback: false,
        };
        let output = format_grep_output(incomplete, "line");
        assert!(output.contains("output size limit reached"), "{output}");
        assert!(output.contains("search time budget reached"), "{output}");
        assert!(!output.contains("offset=12"), "{output}");
        assert!(output.len() <= MAX_OUTPUT_BYTES);
    }

    #[test]
    fn grep_output_is_bounded_and_actionable() {
        let raw = GrepRawOutput {
            lines: (0..600)
                .map(|i| format!("file-{i}.rs:{i}:line {i}"))
                .collect(),
            match_count: 600,
            file_count: 600,
            rendered_line_count: 600,
            has_more: true,
            incomplete: false,
            next_offset: Some(600),
            capped_files: 0,
            regex_fallback_error: None,
            literal_fallback: false,
        };
        let output = format_grep_output(raw, "line");
        assert!(output.contains("offset=600"), "{output}");
        assert!(output.len() <= MAX_OUTPUT_BYTES);

        let no_matches = format_grep_output(
            GrepRawOutput {
                lines: Vec::new(),
                match_count: 0,
                file_count: 0,
                rendered_line_count: 0,
                has_more: false,
                incomplete: false,
                next_offset: None,
                capped_files: 0,
                regex_fallback_error: None,
                literal_fallback: false,
            },
            "zzz",
        );
        assert!(no_matches.contains("No matches"));

        // A search cut by the time budget must not claim the pattern is absent.
        let budget = format_grep_output(
            GrepRawOutput {
                lines: Vec::new(),
                match_count: 0,
                file_count: 0,
                rendered_line_count: 0,
                has_more: false,
                incomplete: true,
                next_offset: None,
                capped_files: 0,
                regex_fallback_error: None,
                literal_fallback: false,
            },
            "zzz",
        );
        assert!(budget.contains("time budget"), "{budget}");

        let fallback = format_grep_output(
            GrepRawOutput {
                lines: vec!["a.rs:1:x".into()],
                match_count: 1,
                file_count: 1,
                rendered_line_count: 1,
                has_more: false,
                incomplete: false,
                next_offset: None,
                capped_files: 0,
                regex_fallback_error: Some("bad regex".into()),
                literal_fallback: false,
            },
            "(unclosed",
        );
        assert_eq!(fallback, "a.rs:1:x");
    }
}
