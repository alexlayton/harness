mod bash;
mod codemode;
pub mod context_files;
mod edit;
pub mod file_mutation;
mod find;
mod grep;
pub mod image;
mod models;
mod multigrep;
mod outline;
#[cfg(target_os = "linux")]
pub mod process_scope;
mod python;
mod read;
mod registry;
pub mod skills;
mod subagent;
pub mod vfs;
mod write;

pub use bash::{BashTool, command_concurrency, truncate_command_output};
pub use codemode::{CODEMODE_TOOL_NAME, CodemodeEvent, CodemodeExecutor};
pub use context_files::{
    display_path, format_context_files, load_context_files, load_context_files_with,
};
pub use edit::EditTool;
pub use find::{FileSearchIndex, FindConfig, FindTool, default_frecency_dir};
pub use grep::GrepTool;
pub use models::{MODELS_TOOL_NAME, ModelCatalog, ModelsTool};
pub use multigrep::MultiGrepTool;
pub use outline::OutlineTool;
pub use python::PythonTool;
pub use read::ReadTool;
pub use registry::{
    CodemodeSnapshot, ToolExecutionGate, ToolPromptContext, ToolPromptEntry, ToolRegistry,
    ToolRegistryError, ToolRegistrySnapshot,
};
pub use skills::{
    Skill, SkillCatalog, SkillDiagnostic, SkillEntry, SkillMode, SkillSeverity, discover,
    expand_tilde, format_skills_prompt, load_skills_from_dir, parse_frontmatter,
};
pub use subagent::{
    SUBAGENT_TOOL_NAME, SubagentMode, SubagentRequest, SubagentRunner, SubagentTool,
};
pub use write::WriteTool;

use crate::vfs::WorkspaceFs;
use async_trait::async_trait;
use llm::ToolDefinition;
use serde_json::Value;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use tokio::fs;
use tokio_util::sync::CancellationToken;

/// Short, model-facing prompt information for a tool.  The JSON schema and
/// full description remain in [`ToolSpec::definition`]; this metadata is
/// intentionally small enough to repeat in the system prompt.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolPrompt {
    pub snippet: Option<String>,
    pub guidelines: Vec<String>,
}

impl ToolPrompt {
    pub fn new<I, S>(snippet: impl Into<String>, guidelines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            snippet: Some(snippet.into()),
            guidelines: guidelines.into_iter().map(Into::into).collect(),
        }
    }

    pub fn without_snippet<I, S>(guidelines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            snippet: None,
            guidelines: guidelines.into_iter().map(Into::into).collect(),
        }
    }
}

/// The structured provider definition and the prompt metadata belonging to a
/// tool.  Keeping these together makes it difficult for the system prompt and
/// the provider request to drift apart.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolSpec {
    pub definition: ToolDefinition,
    pub prompt: ToolPrompt,
}

/// Which MCP server a tool came from, and its name on that server. Codemode
/// uses it to group tools per server so one large server cannot hide a small
/// one; deriving it from the tool avoids parsing normalized names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpOrigin {
    pub server: String,
    pub tool: String,
}

/// Server-level facts for the codemode roster and `SERVERS` global. A server
/// with a `failure` has no tools but must still be visible to the model so it
/// can tell the user instead of silently falling back to a shell CLI.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct McpServerInfo {
    pub name: String,
    /// Bounded, sanitized `instructions` from the initialize result.
    pub instructions: Option<String>,
    /// Why the server did not start, when it failed.
    pub failure: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolOutput {
    pub content: String,
    pub is_error: bool,
    pub summary: String,
    /// Images the model should see alongside `content`. They are attached to
    /// the tool result, never rendered into the text, and are downgraded to
    /// descriptions for text-only models like prompt images.
    pub images: Vec<llm::ImageData>,
}

/// Whether one tool invocation may run concurrently with other read-only
/// calls or must occupy the workspace alone.
///
/// Classification is decided by the harness, never the model: the model is
/// only told that batching independent calls is encouraged. It fails closed —
/// anything not provably side-effect-light is [`Concurrency::Exclusive`] —
/// because a wrong `ReadOnly` corrupts workspace state, while a wrong
/// `Exclusive` merely forfeits a little latency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Concurrency {
    /// Provably read-only for these arguments: safe to run concurrently
    /// with other `ReadOnly` calls from the same turn.
    ReadOnly,
    /// Not side-effect-free, yet designed for fan-out: safe to run
    /// concurrently with other `Parallel` calls *of the same tool* (each
    /// invocation is expected to stay within its own scope, e.g. one
    /// subagent per crate), but never batched together with `ReadOnly`
    /// calls. Adjacent `Parallel` calls of one tool form their own
    /// concurrent batch; everything else stays in program order.
    Parallel,
    /// May observe or mutate workspace state: runs alone, in program order.
    Exclusive,
}

#[async_trait]
pub trait Tool: Send + Sync {
    /// Return the structured definition and prompt metadata for this tool.
    fn spec(&self) -> ToolSpec;

    /// Harness-side concurrency classification for one invocation. Consulted
    /// by the agent before dispatch to plan concurrent batches; the result
    /// never reaches the model. Defaults to [`Concurrency::Exclusive`] so
    /// custom and unknown tools always serialize; provably read-only tools
    /// override, and argument-sensitive tools (bash) inspect `args`.
    fn concurrency(&self, _args: &Value) -> Concurrency {
        Concurrency::Exclusive
    }

    /// Whether the agent may restore configured secret placeholders in a
    /// temporary argument copy before this tool runs. External tools and
    /// delegated model prompts default to false so restoration cannot silently
    /// cross another process or provider boundary.
    fn accepts_restored_secrets(&self) -> bool {
        false
    }

    /// Return the JSON schema for structured results, when available.
    fn output_schema(&self) -> Option<Value> {
        None
    }

    /// The MCP server and remote tool name behind this tool; `None` for
    /// built-in and other local tools.
    fn mcp_origin(&self) -> Option<McpOrigin> {
        None
    }

    async fn execute(&self, args: Value, cancel: CancellationToken) -> ToolOutput;

    /// Execute once and return display output plus an optional structured result.
    /// Tools without structured results use their existing executor unchanged.
    async fn execute_structured(
        &self,
        args: Value,
        cancel: CancellationToken,
    ) -> (ToolOutput, Option<Value>) {
        (self.execute(args, cancel).await, None)
    }
}

/// Runtime settings shared by all built-in tools in a registry.
#[derive(Clone, Debug)]
pub struct ToolConfig {
    pub cwd: PathBuf,
    pub rtk: bool,
    /// Optional resolved skill catalog, including an explicitly empty catalog.
    pub skills: Option<SkillCatalog>,
    /// Whether `read` notes repeat reads of unchanged content. Child
    /// registries are shared by sibling subagents, so they turn this off: one
    /// child's earlier read says nothing about what another child has seen.
    pub repeat_read_notes: bool,
    /// Where the shared search index keeps its frecency database; `None`
    /// (the default) keeps ranking purely path-based and writes nothing.
    pub frecency_dir: Option<PathBuf>,
}

impl ToolConfig {
    pub fn new(cwd: impl Into<PathBuf>, rtk: bool) -> Self {
        Self {
            cwd: cwd.into(),
            rtk,
            skills: None,
            repeat_read_notes: true,
            frecency_dir: None,
        }
    }

    /// Persist recently-modified-file ranking for `find` in `dir` (see
    /// [`default_frecency_dir`]).
    pub fn with_frecency_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.frecency_dir = dir;
        self
    }

    /// Stop `read` from annotating repeat reads (used for shared child registries).
    pub fn without_repeat_read_notes(mut self) -> Self {
        self.repeat_read_notes = false;
        self
    }

    /// Replace default skill discovery with a host-owned catalog.
    pub fn with_skills(mut self, skills: SkillCatalog) -> Self {
        self.skills = Some(skills);
        self
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ToolInitError {
    #[error("could not resolve workspace root {path}: {source}")]
    Workspace {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("could not initialize find index: {0}")]
    Find(String),
    #[error(transparent)]
    Registry(#[from] ToolRegistryError),
}

/// Construct the built-in tools for one workspace.  The index is created
/// once here and shared by every `find` call; it is never initialized per
/// request.
///
/// Unless a host-owned catalog is supplied, skills are discovered from the
/// project walk + global roots. The selected skill paths are handed to
/// `ReadTool` so the model can load a skill body via `read` on its absolute
/// `<location>`, and the catalog is
/// stored on the registry for the prompt builder.
///
/// The generic argument accepts the workspace-aware [`ToolConfig`].
pub fn default_registry(config: ToolConfig) -> Result<ToolRegistry, ToolInitError> {
    let workspace_root = resolve_registry_workspace(&config.cwd)?;
    let index = Arc::new(
        FileSearchIndex::new_with_config(
            &workspace_root,
            FindConfig {
                frecency_dir: config.frecency_dir.clone(),
                ..FindConfig::default()
            },
        )
        .map_err(|error| ToolInitError::Find(error.to_string()))?,
    );
    default_registry_with_index(config, index)
}

/// Construct the full built-in registry around an assembly-owned search
/// index. Parent and child registries for one workspace should use this path
/// so FFF performs one scan and owns one watcher.
pub fn default_registry_with_index(
    config: ToolConfig,
    index: Arc<FileSearchIndex>,
) -> Result<ToolRegistry, ToolInitError> {
    let workspace_root = resolve_registry_workspace(&config.cwd)?;
    if index.root() != workspace_root {
        return Err(ToolInitError::Find(
            "search index workspace does not match registry".into(),
        ));
    }
    let skills = config
        .skills
        .unwrap_or_else(|| discover_skills_for_config(&workspace_root))
        .with_derived_read_paths();
    let read_paths = skills.read_paths.clone();
    let workspace_fs = Arc::new(WorkspaceFs::open_root(&workspace_root).map_err(|source| {
        ToolInitError::Workspace {
            path: workspace_root.clone(),
            source,
        }
    })?);
    let mut registry = ToolRegistry::try_new_with_workspace(
        vec![
            Box::new(
                ReadTool::with_workspace_fs(&workspace_root, workspace_fs.clone())
                    .with_repeat_notes(config.repeat_read_notes)
                    .with_allowed_paths(read_paths.clone()),
            ),
            Box::new(EditTool::with_workspace_fs(
                &workspace_root,
                workspace_fs.clone(),
            )),
            Box::new(WriteTool::with_workspace_fs(
                &workspace_root,
                workspace_fs.clone(),
            )),
            Box::new(BashTool::with_rtk_and_workspace_root(
                config.rtk,
                &workspace_root,
            )),
            Box::new(PythonTool),
            Box::new(OutlineTool::new(workspace_fs.clone())),
            Box::new(FindTool::new(index.clone())),
            Box::new(GrepTool::new(index.clone())),
            Box::new(MultiGrepTool::new(index.clone())),
        ],
        workspace_root.clone(),
    )
    .map_err(ToolInitError::from)?;
    registry.set_skills(skills);
    registry.set_file_search_index(index);
    Ok(registry)
}

/// Construct the read-only subregistry used by `read_only` subagents:
/// `read`, `outline`, `find`, `grep`, and `multigrep`, plus the same skill
/// discovery/read allowlists and one shared file index. Deliberately no
/// `edit`/`write`/`bash`: the scheduler class is not a sandbox, so
/// exclusion of mutating tools is the actual enforcement, not prompt
/// wording.
pub fn read_only_registry(config: ToolConfig) -> Result<ToolRegistry, ToolInitError> {
    let workspace_root = resolve_registry_workspace(&config.cwd)?;
    let index = Arc::new(
        FileSearchIndex::new_with_config(
            &workspace_root,
            FindConfig {
                frecency_dir: config.frecency_dir.clone(),
                ..FindConfig::default()
            },
        )
        .map_err(|error| ToolInitError::Find(error.to_string()))?,
    );
    read_only_registry_with_index(config, index)
}

/// Construct the read-only registry with an assembly-owned search index.
pub fn read_only_registry_with_index(
    config: ToolConfig,
    index: Arc<FileSearchIndex>,
) -> Result<ToolRegistry, ToolInitError> {
    let workspace_root = resolve_registry_workspace(&config.cwd)?;
    if index.root() != workspace_root {
        return Err(ToolInitError::Find(
            "search index workspace does not match registry".into(),
        ));
    }
    let skills = config
        .skills
        .unwrap_or_else(|| discover_skills_for_config(&workspace_root))
        .with_derived_read_paths();
    let read_paths = skills.read_paths.clone();
    let workspace_fs = Arc::new(WorkspaceFs::open_root(&workspace_root).map_err(|source| {
        ToolInitError::Workspace {
            path: workspace_root.clone(),
            source,
        }
    })?);
    let mut registry = ToolRegistry::try_new_with_workspace(
        vec![
            Box::new(
                ReadTool::with_workspace_fs(&workspace_root, workspace_fs.clone())
                    .with_repeat_notes(config.repeat_read_notes)
                    .with_allowed_paths(read_paths),
            ),
            Box::new(OutlineTool::new(workspace_fs)),
            Box::new(FindTool::new(index.clone())),
            Box::new(GrepTool::new(index.clone())),
            Box::new(MultiGrepTool::new(index.clone())),
        ],
        workspace_root,
    )
    .map_err(ToolInitError::from)?;
    registry.set_skills(skills);
    registry.set_file_search_index(index);
    Ok(registry)
}

/// Canonicalized workspace root shared by both registry constructors.
fn resolve_registry_workspace(cwd: &Path) -> Result<PathBuf, ToolInitError> {
    std::fs::canonicalize(cwd).map_err(|source| ToolInitError::Workspace {
        path: cwd.to_path_buf(),
        source,
    })
}

/// Run blocking file work (reads, `fsync`, bounded lock waits) from async
/// code without stalling the other tasks on this Tokio worker.
///
/// On the multi-thread runtime, `block_in_place` first hands the worker's
/// queued tasks to another thread. The current-thread runtime (unit tests
/// and some embedders) cannot do that, and calling `block_in_place` there
/// panics, so `f` runs inline.
pub fn blocking_io<T>(f: impl FnOnce() -> T) -> T {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(f)
        }
        _ => f(),
    }
}

/// Directories searched for project context (instructions and skills),
/// nearest first: `start` and each ancestor up to and including the git
/// repository root.  Without a git root only `start` is returned: walking to
/// `/` would treat files such as `/tmp/AGENTS.md`, written by any local user,
/// as trusted project instructions.
pub(crate) fn project_context_dirs(start: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut dir = start.to_path_buf();
    loop {
        dirs.push(dir.clone());
        if dir.join(".git").exists() {
            return dirs;
        }
        match dir.parent() {
            Some(parent) if parent != dir => dir = parent.to_path_buf(),
            _ => break,
        }
    }
    vec![start.to_path_buf()]
}

/// Discover skills for a workspace the way registry construction does, for a
/// host that wants a fresh catalogue to pass to [`reload_skills`].
pub fn discover_skills(workspace_root: &Path) -> SkillCatalog {
    discover_skills_for_config(workspace_root).with_derived_read_paths()
}

/// Swap a registry's skill catalogue for a fresh one. The `read` tool's skill
/// allowlist is fixed when the tool is built, so it is rebuilt too; otherwise
/// the model could be told about a skill whose file `read` refuses.
pub fn reload_skills(
    registry: &mut ToolRegistry,
    skills: SkillCatalog,
    repeat_read_notes: bool,
) -> Result<(), ToolInitError> {
    let workspace_root = registry.workspace_root().to_path_buf();
    let skills = skills.with_derived_read_paths();
    let workspace_fs = Arc::new(WorkspaceFs::open_root(&workspace_root).map_err(|source| {
        ToolInitError::Workspace {
            path: workspace_root.clone(),
            source,
        }
    })?);
    registry.replace_tool(Box::new(
        ReadTool::with_workspace_fs(&workspace_root, workspace_fs)
            .with_repeat_notes(repeat_read_notes)
            .with_allowed_paths(skills.read_paths.clone()),
    ))?;
    registry.set_skills(skills);
    Ok(())
}

pub(crate) fn discover_skills_for_config(workspace_root: &Path) -> SkillCatalog {
    // Project roots: cwd up to the git repo root (only cwd outside a repo).
    let mut roots: Vec<(PathBuf, SkillMode)> = Vec::new();
    for dir in project_context_dirs(workspace_root) {
        roots.push((dir.join(".harness/skills"), SkillMode::Harness));
        roots.push((dir.join(".agents/skills"), SkillMode::Agents));
    }
    // Global: ~/.harness/skills (or $HARNESS_SKILLS_DIR).
    let global = std::env::var_os("HARNESS_SKILLS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            skills::home_dir()
                .map(|home| home.join(".harness/skills"))
                .unwrap_or_default()
        });
    if !global.as_os_str().is_empty() {
        roots.push((global, SkillMode::Harness));
    }
    let agents_global = skills::home_dir()
        .map(|home| home.join(".agents/skills"))
        .unwrap_or_default();
    if !agents_global.as_os_str().is_empty() {
        roots.push((agents_global, SkillMode::Agents));
    }
    let catalog = discover(&roots);
    // Surface discovery diagnostics (frontmatter typos, dropped skills,
    // collisions) so silent drops become visible in the log at startup.
    for diagnostic in &catalog.diagnostics {
        tracing::warn!(
            severity = ?diagnostic.severity,
            path = ?diagnostic.path,
            "{}", diagnostic.message
        );
    }
    catalog
}

pub(crate) fn normalize_workspace_root(root: impl Into<PathBuf>) -> PathBuf {
    let root = root.into();
    std::fs::canonicalize(&root).unwrap_or(root)
}

/// Resolve a tool path inside the workspace root, the same root that `bash`
/// and `find` use, so every tool applies one containment rule.
pub(crate) async fn resolve_workspace_path(
    value: &str,
    root: &Path,
    strip_at_prefix: bool,
) -> Result<PathBuf, String> {
    let value = if strip_at_prefix {
        value.strip_prefix('@').unwrap_or(value)
    } else {
        value
    };
    if value.is_empty() {
        return Err("path must not be empty".into());
    }

    let path = PathBuf::from(value);
    let root = lexical_normalize(root);
    // Canonicalize the workspace root once up front so every containment
    // check below compares like-for-like.  Production callers pass an already
    // canonicalized root; doing it here also keeps a symlinked root safe for
    // embedded and test callers.
    let canonical_root = fs::canonicalize(&root)
        .await
        .map_err(|error| format!("cannot resolve workspace root {}: {error}", root.display()))?;
    let candidate_path = if path.is_absolute() {
        path
    } else {
        root.join(path)
    };
    let candidate = lexical_normalize(&candidate_path);
    if !candidate.starts_with(&root) {
        return Err(format!("path is outside workspace root {}", root.display()));
    }

    // Lexical containment handles `..`; canonicalizing also prevents a
    // symlink inside the workspace from escaping it.  The fast path covers
    // the common case where the path already exists: one canonicalize, one
    // containment check.
    match fs::canonicalize(&candidate).await {
        Ok(canonical) => {
            if !canonical.starts_with(&canonical_root) {
                return Err(format!(
                    "path resolves outside workspace root {}",
                    root.display()
                ));
            }
            return Ok(candidate);
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("cannot resolve path {value}: {error}")),
    }

    // The candidate does not exist yet (a new file).  Its parent directory
    // almost always exists (writing a new file into an existing tree), so try
    // canonicalizing just the parent: one canonicalize, no per-level probing.
    if let Some(parent) = candidate.parent() {
        match fs::canonicalize(parent).await {
            Ok(canonical_parent) => {
                if !canonical_parent.starts_with(&canonical_root) {
                    return Err(format!(
                        "path resolves outside workspace root {}",
                        root.display()
                    ));
                }
                return Ok(candidate);
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(format!("cannot resolve path {value}: {error}")),
        }
    }

    // Neither the candidate nor its parent exists (e.g. `write` creating a
    // deeply nested directory tree).  Locate the deepest existing ancestor
    // with cheap metadata probes — one stat per level, no symlink resolution
    // — then canonicalize only that single ancestor for the containment
    // check.  This path is rare; the cases above are O(1).
    let mut existing = candidate.clone();
    let canonical = loop {
        match fs::metadata(&existing).await {
            Ok(_) => {
                break fs::canonicalize(&existing)
                    .await
                    .map_err(|error| format!("cannot resolve path {value}: {error}"))?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if !existing.pop() {
                    return Err(format!("cannot resolve path {value}: {error}"));
                }
            }
            Err(error) => return Err(format!("cannot resolve path {value}: {error}")),
        }
    };
    if !canonical.starts_with(&canonical_root) {
        return Err(format!(
            "path resolves outside workspace root {}",
            root.display()
        ));
    }
    Ok(candidate)
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                // Do not pop a filesystem root or a Windows prefix.
                let _ = normalized.pop();
            }
            Component::RootDir | Component::Prefix(_) | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
        }
    }
    normalized
}

/// Build a concise preview used before a tool has completed.
pub fn call_summary(name: &str, args: &Value) -> String {
    match name {
        "read" => args
            .get("path")
            .and_then(Value::as_str)
            .map(|path| format!("read {path}"))
            .unwrap_or_else(|| "read".into()),
        "edit" => args
            .get("path")
            .and_then(Value::as_str)
            .map(|path| format!("edit {path}"))
            .unwrap_or_else(|| "edit".into()),
        "write" => args
            .get("path")
            .and_then(Value::as_str)
            .map(|path| format!("write {path}"))
            .unwrap_or_else(|| "write".into()),
        "bash" => args
            .get("command")
            .and_then(Value::as_str)
            .map(|command| format!("bash: {}", first_line(command)))
            .unwrap_or_else(|| "bash".into()),
        "python" => python::summary(args),
        // `run_code` is the pre-rename name; old sessions still replay it.
        CODEMODE_TOOL_NAME | "run_code" => codemode::summary(args),
        "find" => {
            let query = args.get("query").and_then(Value::as_str);
            let path = args.get("path").and_then(Value::as_str);
            match (query, path) {
                (Some(query), Some(path)) => format!("find {query} in {path}"),
                (Some(query), None) => format!("find {query}"),
                _ => "find".into(),
            }
        }
        "grep" => {
            let pattern = args.get("pattern").and_then(Value::as_str);
            let path = args.get("path").and_then(Value::as_str);
            match (pattern, path) {
                (Some(pattern), Some(path)) => format!("grep {pattern} in {path}"),
                (Some(pattern), None) => format!("grep {pattern}"),
                _ => "grep".into(),
            }
        }
        "multigrep" => {
            let count = args
                .get("patterns")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            match args.get("path").and_then(Value::as_str) {
                Some(path) => format!("multigrep {count} patterns in {path}"),
                None => format!("multigrep {count} patterns"),
            }
        }
        "models" => models::summary(
            args.get("provider").and_then(Value::as_str),
            args.get("query").and_then(Value::as_str),
        ),
        "subagent" => {
            // Same helper the tool uses for its live summary, so previews
            // never diverge between dispatch time and snapshot replay.
            match subagent::parse_args(args) {
                Ok(parsed) => format!("subagent: {}", subagent::preview_with_model(&parsed)),
                Err(_) => format!("subagent: {}", subagent::preview(None, None)),
            }
        }
        _ => name.to_owned(),
    }
}

fn first_line(value: &str) -> &str {
    value.lines().next().unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_path_normalization_does_not_escape_root() {
        let root = PathBuf::from("/tmp/workspace");
        assert_eq!(
            lexical_normalize(&root.join("src/../main.rs")),
            PathBuf::from("/tmp/workspace/main.rs")
        );
        assert!(!lexical_normalize(&root.join("../outside")).starts_with(&root));
    }

    #[test]
    fn find_is_in_call_summaries() {
        assert_eq!(
            call_summary("find", &serde_json::json!({"query": "ViewModel"})),
            "find ViewModel"
        );
        assert_eq!(
            call_summary(
                "find",
                &serde_json::json!({"query": "ViewModel", "path": "src"})
            ),
            "find ViewModel in src"
        );
    }

    #[test]
    fn python_call_summary_uses_description_not_source() {
        let args = serde_json::json!({"code": "print('private value')", "description": "Compute Fibonacci 100"});
        assert_eq!(
            call_summary("python", &args),
            "python Compute Fibonacci 100"
        );
        assert_eq!(
            call_summary("python", &serde_json::json!({"code": "1 + 1"})),
            "python"
        );
    }

    #[tokio::test]
    async fn reload_skills_replaces_the_catalogue_and_keeps_skill_files_readable() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let file = outside.path().join("SKILL.md");
        std::fs::write(&file, "---\nname: s\ndescription: d\n---\nbody\n").unwrap();
        let mut registry = default_registry(ToolConfig::new(workspace.path(), false).with_skills(
            SkillCatalog {
                skills: Vec::new(),
                diagnostics: Vec::new(),
                read_paths: Vec::new(),
            },
        ))
        .unwrap();
        assert!(registry.skills().unwrap().entries().is_empty());

        let catalog = SkillCatalog {
            skills: vec![Skill {
                name: "s".into(),
                description: "d".into(),
                file_path: file.clone(),
                base_dir: outside.path().to_path_buf(),
                instructions: "body".into(),
                disable_model_invocation: false,
            }],
            diagnostics: Vec::new(),
            read_paths: Vec::new(),
        };
        reload_skills(&mut registry, catalog, true).unwrap();
        assert_eq!(registry.skills().unwrap().entries().len(), 1);
        let allowed = registry
            .execute(
                "read",
                serde_json::json!({"path": file.to_string_lossy()}),
                tokio_util::sync::CancellationToken::new(),
            )
            .await;
        assert!(!allowed.is_error, "{}", allowed.content);
    }

    #[tokio::test]
    async fn read_allowlist_is_derived_from_the_registered_skills() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let file = outside.path().join("SKILL.md");
        std::fs::write(&file, "---\nname: s\ndescription: d\n---\nbody\n").unwrap();
        // Hand-built catalog whose `read_paths` drifted (empty) from `skills`.
        let catalog = SkillCatalog {
            skills: vec![Skill {
                name: "s".into(),
                description: "d".into(),
                file_path: file.clone(),
                base_dir: outside.path().to_path_buf(),
                instructions: "body".into(),
                disable_model_invocation: false,
            }],
            diagnostics: Vec::new(),
            read_paths: Vec::new(),
        };
        let registry =
            default_registry(ToolConfig::new(workspace.path(), false).with_skills(catalog.clone()))
                .unwrap();
        assert!(!registry.skills().unwrap().read_paths.is_empty());
        let output = registry
            .execute(
                "read",
                serde_json::json!({"path": file.to_string_lossy()}),
                tokio_util::sync::CancellationToken::new(),
            )
            .await;
        assert!(!output.is_error, "{}", output.content);
        let read_only =
            read_only_registry(ToolConfig::new(workspace.path(), false).with_skills(catalog))
                .unwrap();
        assert!(!read_only.skills().unwrap().read_paths.is_empty());
    }

    #[test]
    fn default_registry_has_all_tools_and_prompt_metadata() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("main.rs"), "fn main() {}\n").unwrap();
        let registry = default_registry(ToolConfig::new(directory.path(), false)).unwrap();
        let names: Vec<String> = registry
            .definitions()
            .into_iter()
            .map(|definition| definition.name)
            .collect();
        assert_eq!(
            names,
            vec![
                "read",
                "edit",
                "write",
                "bash",
                "python",
                "outline",
                "find",
                "grep",
                "multigrep"
            ]
        );
        let context = registry.prompt_context();
        let snippets: Vec<(&str, &str)> = context
            .snippets
            .iter()
            .map(|tool| (tool.name.as_str(), tool.snippet.as_str()))
            .collect();
        assert_eq!(
            snippets,
            vec![
                ("read", "Read files"),
                ("edit", "Apply exact replacements"),
                ("write", "Create or replace files"),
                ("bash", "Run commands"),
                (
                    "python",
                    "Run short Python calculations (Monty, no filesystem)"
                ),
                ("outline", "Outline source files"),
                ("find", "Find files and directories"),
                ("grep", "Search file contents"),
                ("multigrep", "Search multiple literal patterns"),
            ]
        );
        assert!(
            context
                .guidelines
                .iter()
                .any(|guideline| guideline.contains("Use find"))
        );
    }

    #[test]
    fn read_only_registry_exposes_no_mutating_tools() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("main.rs"), "fn main() {}\n").unwrap();
        let registry = read_only_registry(ToolConfig::new(directory.path(), false)).unwrap();
        let names: Vec<String> = registry
            .definitions()
            .into_iter()
            .map(|definition| definition.name)
            .collect();
        assert_eq!(names, vec!["read", "outline", "find", "grep", "multigrep"]);
        // Skill discovery still applies, so skill bodies stay loadable.
        assert_eq!(
            registry.workspace_root(),
            std::fs::canonicalize(directory.path()).unwrap()
        );
    }

    #[tokio::test]
    async fn resolve_workspace_path_finds_deepest_existing_ancestor() {
        let directory = tempfile::tempdir().unwrap();
        // Production passes a canonicalized root; mirror that so the
        // containment check is not confused by platform symlinks (e.g.
        // /var -> /private/var on macOS).
        let root = std::fs::canonicalize(directory.path()).unwrap();
        std::fs::create_dir_all(root.join("a")).unwrap();

        // Only `a/` exists; the deep tail resolves lexically after a single
        // canonicalize of the existing ancestor.
        let resolved = resolve_workspace_path("a/b/c/d.txt", &root, false)
            .await
            .unwrap();
        assert_eq!(resolved, root.join("a/b/c/d.txt"));

        // An existing file resolves through the fast path.
        std::fs::write(root.join("keep.txt"), "x").unwrap();
        let resolved = resolve_workspace_path("keep.txt", &root, false)
            .await
            .unwrap();
        assert_eq!(resolved, root.join("keep.txt"));

        // A path that lexically escapes the root is rejected up front.
        let error = resolve_workspace_path("../outside/file.txt", &root, false)
            .await
            .unwrap_err();
        assert!(error.contains("outside"), "{error}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn resolve_workspace_path_rejects_symlink_escape_in_deep_paths() {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), root.join("link")).unwrap();

        // The symlink is the deepest existing ancestor; canonicalizing it
        // once must surface the escape even though the tail does not exist.
        let error = resolve_workspace_path("link/sub/file.txt", &root, false)
            .await
            .unwrap_err();
        assert!(error.contains("outside"), "{error}");
    }

    #[tokio::test]
    async fn resolve_workspace_path_new_file_in_existing_dir_uses_parent_fast_path() {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        std::fs::create_dir_all(root.join("src")).unwrap();

        // Only `src/` exists; the file does not.  The parent fast path
        // resolves it with a single canonicalize of `src/`.
        let resolved = resolve_workspace_path("src/main.rs", &root, false)
            .await
            .unwrap();
        assert_eq!(resolved, root.join("src/main.rs"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn resolve_workspace_path_parent_symlink_inside_workspace_resolves() {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        std::fs::create_dir_all(root.join("real")).unwrap();
        std::os::unix::fs::symlink(root.join("real"), root.join("link")).unwrap();

        // The parent is a symlink inside the workspace; the parent fast path
        // canonicalizes it and must accept the candidate.
        let resolved = resolve_workspace_path("link/new.txt", &root, false)
            .await
            .unwrap();
        assert_eq!(resolved, root.join("link/new.txt"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn resolve_workspace_path_parent_symlink_escape_is_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(outside.path(), root.join("escape")).unwrap();

        // The parent fast path canonicalizes the symlink and must surface
        // the escape before the tail is considered.
        let error = resolve_workspace_path("escape/new.txt", &root, false)
            .await
            .unwrap_err();
        assert!(error.contains("outside"), "{error}");
    }

    /// Swap an ancestor directory for an external symlink between the
    /// production resolution step and the handle-relative open, and assert
    /// the open still cannot escape. This is the deterministic TOCTOU
    /// barrier the plan requires: resolution and I/O are separated by an
    /// explicit filesystem mutation.
    #[cfg(unix)]
    #[tokio::test]
    async fn ancestor_swap_between_resolve_and_open_cannot_escape() {
        use crate::vfs::{WorkspaceFs, split_relative};
        let workspace = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(workspace.path()).unwrap();
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), "secret").unwrap();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/file.txt"), "inside").unwrap();

        // 1. Resolve while the tree is intact (production step).
        let resolved = resolve_workspace_path("sub/file.txt", &root, false)
            .await
            .unwrap();
        assert_eq!(resolved, root.join("sub/file.txt"));
        let components = split_relative("sub/file.txt").unwrap();

        // 2. Barrier: swap the ancestor for an external symlink.
        std::fs::remove_dir_all(root.join("sub")).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.join("sub")).unwrap();

        // 3. The handle-relative open must not follow the swapped ancestor.
        let fs = WorkspaceFs::open_root(&root).unwrap();
        let error = crate::vfs::unix::open_file_relative(&fs, &components).unwrap_err();
        assert!(
            error.to_string().contains("outside workspace")
                || error.to_string().contains("symlink"),
            "unexpected: {error:?}"
        );
        // And the workspace file is untouched, as is the outside file.
        assert_eq!(
            std::fs::read_to_string(outside.path().join("secret.txt")).unwrap(),
            "secret"
        );
    }
}
