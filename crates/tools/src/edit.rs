use super::file_mutation::with_file_mutation_lock;
use super::vfs::{WorkspaceFs, split_relative};
use super::{
    Tool, ToolOutput, ToolPrompt, ToolSpec, normalize_workspace_root, resolve_workspace_path,
};
use async_trait::async_trait;
use llm::ToolDefinition;
use llm::util::truncate_utf8;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Maximum source size for an exact edit (4 MiB). Larger files need a
/// different workflow; bounded reads also protect against concurrent growth.
const MAX_EDIT_INPUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_DIFF_LINES: usize = 80;
/// Largest LCS table (old lines × new lines of the changed middle) that the
/// preview computes; the diff crate allocates one cell per pair.
const MAX_DIFF_CELLS: usize = 1_000_000;
const DIFF_CONTEXT_LINES: usize = 2;
const MAX_DIFF_LINE_BYTES: usize = 400;
const MAX_DIFF_OUTPUT_BYTES: usize = 12 * 1024;
/// Most line comparisons (file lines × oldText lines) spent on finding the
/// closest match for a failed edit; beyond it the error carries no hint.
const MAX_HINT_CELLS: usize = 8_000_000;
/// Bytes that must agree before a region counts as a near match. Shared
/// braces and blank lines alone would point the model at the wrong place.
const MIN_HINT_MATCH_BYTES: usize = 12;
const HINT_LINES_BEFORE: usize = 1;
const HINT_LINES_AFTER: usize = 4;
const MAX_HINT_LINE_BYTES: usize = 200;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Edit {
    old_text: String,
    new_text: String,
}

#[derive(Clone, Debug)]
struct MatchedEdit {
    edit_index: usize,
    match_index: usize,
    match_length: usize,
    new_text: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AppliedEdits {
    base_content: String,
    new_content: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DiffSummary {
    text: String,
    added_lines: usize,
    removed_lines: usize,
}

pub struct EditTool {
    workspace_root: PathBuf,
    workspace_fs: Option<Arc<WorkspaceFs>>,
}

impl EditTool {
    pub fn with_workspace_root(root: impl Into<PathBuf>) -> Self {
        let root = normalize_workspace_root(root);
        Self {
            workspace_fs: WorkspaceFs::open_root(&root).ok().map(Arc::new),
            workspace_root: root,
        }
    }

    /// Construct an editor using a workspace capability retained by registry
    /// assembly rather than reopening the root pathname for every Unix edit.
    /// Non-Unix edits fail closed because pathname reopening is not safe.
    pub fn with_workspace_fs(_root: impl Into<PathBuf>, workspace_fs: Arc<WorkspaceFs>) -> Self {
        Self {
            workspace_root: workspace_fs.root().to_path_buf(),
            workspace_fs: Some(workspace_fs),
        }
    }
}

#[async_trait]
impl Tool for EditTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            definition: ToolDefinition {
            name: "edit".into(),
            description: "Edit a single file up to 4 MiB using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file. If two changes affect the same block or nearby lines, merge them into one edit instead of emitting overlapping edits. Do not include large unchanged regions just to connect distant changes.".into(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to edit (relative or absolute)"
                    },
                    "edits": {
                        "type": "array",
                        "minItems": 1,
                        "description": "One or more targeted replacements. Each edit is matched against the original file, not incrementally. Do not include overlapping or nested edits.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {
                                    "type": "string",
                                    "description": "Exact text for one targeted replacement. It must be unique in the original file."
                                },
                                "newText": {
                                    "type": "string",
                                    "description": "Replacement text for this targeted edit."
                                }
                            },
                            "required": ["oldText", "newText"],
                            "additionalProperties": false
                        }
                    }
                },
                "required": ["path", "edits"],
                "additionalProperties": false
            }),
            },
            prompt: ToolPrompt::new(
                "Apply exact replacements",
                ["Use edit for targeted changes; oldText matches the original file.".to_owned()],
            ),
        }
    }

    fn accepts_restored_secrets(&self) -> bool {
        true
    }

    async fn execute(&self, args: Value, cancel: CancellationToken) -> ToolOutput {
        let (path, edits) = match parse_args(&args) {
            Ok(value) => value,
            Err(message) => return error("edit", &message),
        };
        let summary = format!("edit {path}");
        if cancel.is_cancelled() {
            return error(&summary, "cancelled");
        }
        #[cfg(not(unix))]
        {
            return error(
                &summary,
                &format!(
                    "cannot edit {path}: {}",
                    WorkspaceFs::unsupported_operation("edit")
                ),
            );
        }

        // Resolve lexically first (for precise workspace-relative errors),
        // then open through the validated workspace handle: the file read,
        // matched, and committed is opened handle-relatively, so an ancestor
        // swapped after validation cannot redirect the edit. The
        // pre-commit re-read below compares against bytes read from the
        // same handle.
        let components = match resolve_workspace_path(&path, &self.workspace_root, true).await {
            Ok(_) => {
                let root = self.workspace_root.as_path();
                let value = path.strip_prefix('@').unwrap_or(&path);
                let value_path = Path::new(value);
                let relative = if value_path.is_absolute() {
                    match value_path.strip_prefix(root) {
                        Ok(relative) => relative.to_string_lossy().into_owned(),
                        Err(_) => {
                            return error(
                                &summary,
                                &format!("cannot edit {path}: path is outside workspace"),
                            );
                        }
                    }
                } else {
                    value.to_owned()
                };
                match split_relative(&relative) {
                    Ok(components) => components,
                    Err(io_error) => {
                        return error(&summary, &format!("cannot edit {path}: {io_error}"));
                    }
                }
            }
            Err(message) => return error(&summary, &format!("cannot edit {path}: {message}")),
        };
        let root = self.workspace_root.clone();
        let workspace_fs = self.workspace_fs.clone();
        let edit_path_display = path.clone();
        let edit_cancel = cancel.clone();
        let edit_result = with_file_mutation_lock(
            &root.join(components.join("/")),
            &cancel,
            move || async move {
                execute_edit_validated(
                    &edit_path_display,
                    &root,
                    workspace_fs.as_deref(),
                    &components,
                    &edits,
                    &edit_cancel,
                )
                .await
            },
        )
        .await;

        let Some(edit_result) = edit_result else {
            return error(&summary, "cancelled");
        };
        match edit_result {
            Ok(result) => {
                // The LCS preview is CPU work; keep it off the async worker.
                let EditResult {
                    base_content,
                    new_content,
                    replacement_count,
                } = result;
                let diff =
                    tokio::task::spawn_blocking(move || generate_diff(&base_content, &new_content))
                        .await
                        .unwrap_or_else(|_| DiffSummary {
                            text: String::new(),
                            added_lines: 0,
                            removed_lines: 0,
                        });
                let mut content = format!(
                    "Successfully replaced {} block(s) in {path} (+{} / -{} lines).",
                    replacement_count, diff.added_lines, diff.removed_lines,
                );
                if !diff.text.is_empty() {
                    content.push('\n');
                    content.push_str(&diff.text);
                }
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct EditResult {
    base_content: String,
    new_content: String,
    replacement_count: usize,
}

/// Handle-validated edit: open the file through the workspace handle,
/// match against bytes read from that handle, and commit through the
/// validated parent handle. The pre-commit re-read compares handle-read
/// bytes, so a swapped ancestor cannot redirect the result.
async fn execute_edit_validated(
    path: &str,
    root: &Path,
    workspace_fs: Option<&WorkspaceFs>,
    components: &[String],
    edits: &[Edit],
    cancel: &CancellationToken,
) -> Result<EditResult, String> {
    check_cancelled(cancel)?;
    #[cfg(unix)]
    {
        // Opening, reading (up to 4 MiB twice), matching, and the metadata
        // lookups are blocking work; keep them off the async worker. The
        // write itself is async.
        let PreparedEdit {
            applied,
            final_content,
            existing_permissions,
            parent_fd,
            name,
        } = super::blocking_io(|| {
            prepare_edit(path, root, workspace_fs, components, edits, cancel)
        })?;
        super::file_mutation::atomic_write_at(
            &parent_fd,
            &name,
            final_content.as_bytes(),
            existing_permissions,
            cancel,
        )
        .await
        .map_err(|error| format!("Could not edit file: {path}. {error}"))?;
        Ok(EditResult {
            base_content: applied.base_content,
            new_content: applied.new_content,
            replacement_count: edits.len(),
        })
    }
    // Non-Unix callers fail closed in `execute` before reaching this
    // function; this arm only keeps the signature total.
    #[cfg(not(unix))]
    {
        let _ = (path, root, workspace_fs, components, edits, cancel);
        Err(WorkspaceFs::unsupported_operation("edit").to_string())
    }
}

/// Everything the handle-relative edit needs before its async write.
#[cfg(unix)]
struct PreparedEdit {
    applied: AppliedEdits,
    final_content: String,
    existing_permissions: Option<std::fs::Permissions>,
    parent_fd: std::os::fd::OwnedFd,
    name: String,
}

/// Blocking part of a handle-relative edit: read, match, re-read to detect
/// a concurrent change, and open the parent for the atomic write.
#[cfg(unix)]
fn prepare_edit(
    path: &str,
    root: &Path,
    workspace_fs: Option<&WorkspaceFs>,
    components: &[String],
    edits: &[Edit],
    cancel: &CancellationToken,
) -> Result<PreparedEdit, String> {
    let owned_fs;
    let fs = if let Some(workspace_fs) = workspace_fs {
        workspace_fs
    } else {
        owned_fs = WorkspaceFs::open_root(root)
            .map_err(|error| format!("Could not edit file: {path}. {error}"))?;
        &owned_fs
    };
    let fd = super::vfs::unix::open_file_relative(fs, components)
        .map_err(|error| format!("Could not edit file: {path}. {error}"))?;
    let mut file = std::fs::File::from(fd);
    let original_bytes = read_edit_file(&mut file, path)?;
    check_cancelled(cancel)?;
    if original_bytes.contains(&0) {
        return Err(format!(
            "Could not edit file: {path}. Binary files are not supported."
        ));
    }
    let raw_content = String::from_utf8(original_bytes).map_err(|_| {
        format!("Could not edit file: {path}. The file is not valid UTF-8 or is binary.")
    })?;
    let (bom, content) = strip_bom(&raw_content);
    let applied = apply_edits_exact(content, edits, path)?;
    check_cancelled(cancel)?;
    let mut final_content = String::with_capacity(bom.len() + applied.new_content.len());
    final_content.push_str(bom);
    final_content.push_str(&applied.new_content);
    // Re-read from the same handle before committing.
    let fd = super::vfs::unix::open_file_relative(fs, components)
        .map_err(|error| format!("Could not edit file: {path}. {error}"))?;
    let mut current = std::fs::File::from(fd);
    let current_bytes = read_edit_file(&mut current, path)?;
    if current_bytes != raw_content.as_bytes() {
        return Err(format!(
            "Could not edit file: {path}. The file changed while the edit was being prepared; no changes were made."
        ));
    }
    check_cancelled(cancel)?;
    let existing_permissions = Some(
        super::vfs::unix::open_file_metadata(fs, components)
            .map(|metadata| metadata.permissions())
            .map_err(|error| format!("Could not edit file: {path}. {error}"))?,
    );
    let (parent_fd, name) = super::vfs::unix::open_parent_relative(fs, components)
        .map_err(|error| format!("Could not edit file: {path}. {error}"))?;
    Ok(PreparedEdit {
        applied,
        final_content,
        existing_permissions,
        parent_fd,
        name,
    })
}

#[cfg(unix)]
fn oversized_edit_error(path: &str) -> String {
    format!(
        "Could not edit file: {path}. Input exceeds the 4 MiB edit limit; use another method for large files."
    )
}

/// Check the opened file first, then read one byte beyond the limit so a
/// file that grows after the metadata check cannot cause a large allocation.
#[cfg(unix)]
fn read_edit_file(file: &mut std::fs::File, path: &str) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let metadata = file
        .metadata()
        .map_err(|error| format!("Could not edit file: {path}. {error}"))?;
    if metadata.len() > MAX_EDIT_INPUT_BYTES as u64 {
        return Err(oversized_edit_error(path));
    }
    let mut bytes = Vec::new();
    file.take((MAX_EDIT_INPUT_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Could not edit file: {path}. {error}"))?;
    if bytes.len() > MAX_EDIT_INPUT_BYTES {
        return Err(oversized_edit_error(path));
    }
    Ok(bytes)
}

fn parse_args(args: &Value) -> Result<(String, Vec<Edit>), String> {
    let path = match args.get("path").and_then(Value::as_str) {
        Some(path) if !path.is_empty() => path.to_owned(),
        _ => return Err("missing required argument: path".into()),
    };

    let edits = match args.get("edits") {
        Some(Value::Array(values)) => parse_edit_array(values)?,
        Some(_) => return Err("edits must be an array of replacement objects".into()),
        None => Vec::new(),
    };

    if edits.is_empty() {
        return Err("edits must contain at least one replacement".into());
    }
    Ok((path, edits))
}

fn parse_edit_array(values: &[Value]) -> Result<Vec<Edit>, String> {
    values
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let Some(object) = value.as_object() else {
                return Err(format!("edits[{index}] must be an object"));
            };
            let old_text = object
                .get("oldText")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("edits[{index}].oldText must be a string"))?;
            let new_text = object
                .get("newText")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("edits[{index}].newText must be a string"))?;
            Ok(Edit {
                old_text: old_text.to_owned(),
                new_text: new_text.to_owned(),
            })
        })
        .collect()
}

/// Match every edit exactly and uniquely against the original content
/// (post-BOM), with no normalization and no fuzzy fallback.  Replacement
/// spans are computed against the original string, checked for overlap,
/// then applied from the end so earlier spans stay valid.  The caller
/// reattaches the BOM, preserving it and every byte outside the spans —
/// including mixed CRLF/LF endings, typographic characters, and trailing
/// whitespace.
fn apply_edits_exact(content: &str, edits: &[Edit], path: &str) -> Result<AppliedEdits, String> {
    for (index, edit) in edits.iter().enumerate() {
        if edit.old_text.is_empty() {
            return Err(format!(
                "edits[{index}].oldText must not be empty in {path}."
            ));
        }
    }

    let mut matched_edits = Vec::with_capacity(edits.len());
    for (index, edit) in edits.iter().enumerate() {
        let occurrences = match_positions(content, &edit.old_text);
        let Some(&first) = occurrences.first() else {
            let mut message = not_found_error(path, index, edits.len());
            if let Some(hint) = closest_match_hint(content, &edit.old_text) {
                message.push('\n');
                message.push_str(&hint);
            }
            return Err(message);
        };
        if occurrences.len() > 1 {
            return Err(duplicate_error(path, index, edits.len(), occurrences.len()));
        }
        matched_edits.push(MatchedEdit {
            edit_index: index,
            match_index: first,
            match_length: edit.old_text.len(),
            new_text: edit.new_text.clone(),
        });
    }

    matched_edits.sort_by_key(|edit| edit.match_index);
    for pair in matched_edits.windows(2) {
        let previous = &pair[0];
        let current = &pair[1];
        if previous.match_index + previous.match_length > current.match_index {
            return Err(format!(
                "edits[{}] and edits[{}] overlap in {path}. Merge them into one edit or target disjoint regions.",
                previous.edit_index, current.edit_index
            ));
        }
    }

    let original = content.to_owned();
    let new_content = apply_replacements(content, &matched_edits);
    if original == new_content {
        return Err(no_change_error(path, edits.len()));
    }

    Ok(AppliedEdits {
        base_content: original,
        new_content,
    })
}

fn apply_replacements(content: &str, replacements: &[MatchedEdit]) -> String {
    let mut result = content.to_owned();
    for replacement in replacements.iter().rev() {
        let start = replacement.match_index;
        let end = start + replacement.match_length;
        result.replace_range(start..end, &replacement.new_text);
    }
    result
}

/// Every start position of `old_text` in `content`, including overlapping
/// occurrences (they make an edit ambiguous too). Each step is a substring
/// search from just after the previous match, so the cost is linear in the
/// content for a unique match instead of O(content × old_text).
fn match_positions(content: &str, old_text: &str) -> Vec<usize> {
    if old_text.is_empty() {
        return Vec::new();
    }
    let mut positions = Vec::new();
    let mut from = 0;
    while let Some(offset) = content[from..].find(old_text) {
        let position = from + offset;
        positions.push(position);
        // Continue at the next character boundary after this match start.
        let step = content[position..].chars().next().map_or(1, char::len_utf8);
        from = position + step;
        if from > content.len() {
            break;
        }
    }
    positions
}

fn strip_bom(content: &str) -> (&str, &str) {
    content
        .strip_prefix('\u{feff}')
        .map_or(("", content), |content| ("\u{feff}", content))
}

fn not_found_error(path: &str, index: usize, total: usize) -> String {
    if total == 1 {
        format!(
            "Could not find the exact text in {path}. The old text must match exactly including all whitespace and newlines."
        )
    } else {
        format!(
            "Could not find edits[{index}] in {path}. The oldText must match exactly including all whitespace and newlines."
        )
    }
}

/// Describe where the file comes closest to `old_text`, so a failed edit can
/// be corrected without rereading the file. This only informs the error:
/// matching itself stays exact.
///
/// The closest region is the longest run of consecutive lines both sides
/// share, ignoring surrounding whitespace. Lines are printed as they are
/// rather than escaped, so secret masking still recognizes their content.
fn closest_match_hint(content: &str, old_text: &str) -> Option<String> {
    let file = content.split('\n').collect::<Vec<_>>();
    let old = old_text.split('\n').collect::<Vec<_>>();
    if file.len().saturating_mul(old.len()) > MAX_HINT_CELLS {
        return None;
    }
    let (file_start, old_start) = longest_shared_run(&file, &old)?;

    // Line both sides up on that run and find the nearest line that differs:
    // downwards first, then upwards. Going outwards matters because a line
    // added or removed on one side misaligns everything beyond it.
    // oldText may start or end partway through a line.
    let last = old.len() - 1;
    let file_line = |index: usize| (file_start + index).checked_sub(old_start);
    let differs = |index: &usize| {
        let Some(line) = file_line(*index).and_then(|line| file.get(line)) else {
            return true;
        };
        match *index {
            0 => !line.ends_with(old[0]),
            index if index == last => !line.starts_with(old[index]),
            index => *line != old[index],
        }
    };
    let index = (old_start..old.len())
        .find(differs)
        .or_else(|| (0..old_start).rev().find(differs))?;
    let Some(line) = file_line(index) else {
        return Some(format!(
            "Closest match: the file starts at oldText line {}; the lines before it are not there.",
            index + 2
        ));
    };
    let Some(actual) = file.get(line) else {
        return Some(format!(
            "Closest match: the file ends at line {}, before oldText line {}.",
            file.len(),
            index + 1
        ));
    };

    let reason = if actual.trim() != old[index].trim() {
        ""
    } else if actual.ends_with('\r') && !old[index].ends_with('\r') {
        " only in its line ending (the file uses CRLF)"
    } else {
        " only in whitespace"
    };
    let mut hint = format!(
        "Closest match: file line {} differs from oldText line {}{reason}.\noldText line {}:\n{}\nFile:",
        line + 1,
        index + 1,
        index + 1,
        truncate_utf8(old[index], MAX_HINT_LINE_BYTES),
    );
    let shown = line.saturating_sub(HINT_LINES_BEFORE)..file.len().min(line + HINT_LINES_AFTER + 1);
    for number in shown {
        hint.push_str(&format!(
            "\n{}: {}",
            number + 1,
            truncate_utf8(file[number].trim_end_matches('\r'), MAX_HINT_LINE_BYTES)
        ));
    }
    Some(hint)
}

/// Start (file line, oldText line) of the run of consecutive lines that agree
/// on the most bytes once trimmed; the earliest one wins a tie.
fn longest_shared_run(file: &[&str], old: &[&str]) -> Option<(usize, usize)> {
    let old = old.iter().map(|line| line.trim()).collect::<Vec<_>>();
    // Per oldText line, the run ending there: (matched bytes, line count).
    let mut runs = vec![(0usize, 0usize); old.len()];
    let mut best = (MIN_HINT_MATCH_BYTES - 1, None);
    for (file_index, line) in file.iter().enumerate() {
        let line = line.trim();
        // Backwards, so runs[old_index - 1] still describes the previous line.
        for old_index in (0..old.len()).rev() {
            if line != old[old_index] {
                runs[old_index] = (0, 0);
                continue;
            }
            let (bytes, lines) = match old_index {
                0 => (0, 0),
                _ => runs[old_index - 1],
            };
            let run = (bytes + line.len(), lines + 1);
            runs[old_index] = run;
            if run.0 > best.0 {
                best = (run.0, Some((file_index - lines, old_index - lines)));
            }
        }
    }
    best.1
}

fn duplicate_error(path: &str, index: usize, total: usize, occurrences: usize) -> String {
    if total == 1 {
        format!(
            "Found {occurrences} occurrences of the text in {path}. The text must be unique. Please provide more context to make it unique."
        )
    } else {
        format!(
            "Found {occurrences} occurrences of edits[{index}] in {path}. Each oldText must be unique. Please provide more context to make it unique."
        )
    }
}

fn no_change_error(path: &str, total: usize) -> String {
    if total == 1 {
        format!("No changes made to {path}. The replacement produced identical content.")
    } else {
        format!("No changes made to {path}. The replacements produced identical content.")
    }
}

fn generate_diff(old_content: &str, new_content: &str) -> DiffSummary {
    // Only the changed middle needs an LCS. Strip the common leading and
    // trailing lines first (keeping the context lines next to the change),
    // so an edit in a large file no longer builds a table for every line.
    let old_lines = old_content.split('\n').collect::<Vec<_>>();
    let new_lines = new_content.split('\n').collect::<Vec<_>>();
    let mut prefix = old_lines
        .iter()
        .zip(&new_lines)
        .take_while(|(old, new)| old == new)
        .count();
    let limit = old_lines.len().min(new_lines.len()) - prefix;
    let mut suffix = old_lines
        .iter()
        .rev()
        .zip(new_lines.iter().rev())
        .take(limit)
        .take_while(|(old, new)| old == new)
        .count();
    prefix = prefix.saturating_sub(DIFF_CONTEXT_LINES);
    suffix = suffix.saturating_sub(DIFF_CONTEXT_LINES);
    let old_middle = &old_lines[prefix..old_lines.len() - suffix];
    let new_middle = &new_lines[prefix..new_lines.len() - suffix];
    if old_middle.len().saturating_mul(new_middle.len()) > MAX_DIFF_CELLS {
        return DiffSummary {
            text: "[diff omitted: the change is too large for a bounded preview]".into(),
            added_lines: new_lines.len().saturating_sub(old_lines.len()),
            removed_lines: old_lines.len().saturating_sub(new_lines.len()),
        };
    }

    let old_middle = old_middle.join("\n");
    let new_middle = new_middle.join("\n");
    let parts = diff::lines(&old_middle, &new_middle);
    let mut entries = Vec::with_capacity(parts.len());
    let mut added_lines = 0;
    let mut removed_lines = 0;
    for part in parts {
        match part {
            diff::Result::Both(old, _) => entries.push(DiffEntry::Context(old.to_owned())),
            diff::Result::Left(old) => {
                removed_lines += 1;
                entries.push(DiffEntry::Removed(old.to_owned()));
            }
            diff::Result::Right(new) => {
                added_lines += 1;
                entries.push(DiffEntry::Added(new.to_owned()));
            }
        }
    }

    let changed_indices = entries
        .iter()
        .enumerate()
        .filter_map(|(index, entry)| (!entry.is_context()).then_some(index))
        .collect::<Vec<_>>();
    if changed_indices.is_empty() {
        return DiffSummary {
            text: String::new(),
            added_lines,
            removed_lines,
        };
    }

    let mut selected = vec![false; entries.len()];
    for index in changed_indices {
        let start = index.saturating_sub(DIFF_CONTEXT_LINES);
        let end = (index + DIFF_CONTEXT_LINES + 1).min(entries.len());
        selected[start..end].fill(true);
    }

    let mut text = String::new();
    let mut previous_selected = None;
    let mut output_lines = 0;
    let mut truncated = false;
    for (index, entry) in entries.iter().enumerate() {
        if !selected[index] {
            continue;
        }
        if let Some(previous) = previous_selected
            && index > previous + 1
        {
            append_diff_text(&mut text, "  …\n", &mut truncated);
        }
        let (prefix, line) = match entry {
            DiffEntry::Context(line) => ("  ", line.as_str()),
            DiffEntry::Removed(line) => ("- ", line.as_str()),
            DiffEntry::Added(line) => ("+ ", line.as_str()),
        };
        if output_lines >= MAX_DIFF_LINES {
            truncated = true;
            break;
        }
        let display_line = truncate_utf8(line, MAX_DIFF_LINE_BYTES);
        append_diff_text(
            &mut text,
            &format!("{prefix}{display_line}\n"),
            &mut truncated,
        );
        output_lines += 1;
        previous_selected = Some(index);
        if truncated {
            break;
        }
    }
    if truncated && text.len() + "… diff truncated\n".len() <= MAX_DIFF_OUTPUT_BYTES {
        text.push_str("… diff truncated\n");
    }

    DiffSummary {
        text,
        added_lines,
        removed_lines,
    }
}

#[derive(Clone, Debug)]
enum DiffEntry {
    Context(String),
    Removed(String),
    Added(String),
}

impl DiffEntry {
    fn is_context(&self) -> bool {
        matches!(self, Self::Context(_))
    }
}

fn append_diff_text(output: &mut String, value: &str, truncated: &mut bool) {
    if *truncated {
        return;
    }
    if output.len() + value.len() <= MAX_DIFF_OUTPUT_BYTES {
        output.push_str(value);
        return;
    }
    *truncated = true;
}

fn error(summary: &str, content: &str) -> ToolOutput {
    ToolOutput {
        content: content.to_owned(),
        is_error: true,
        summary: summary.to_owned(),
        images: Vec::new(),
    }
}

fn check_cancelled(cancel: &CancellationToken) -> Result<(), String> {
    if cancel.is_cancelled() {
        Err("cancelled".into())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use serde_json::json;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn matching_counts_overlapping_occurrences() {
        assert_eq!(match_positions("aaaa", "aa"), vec![0, 1, 2]);
        assert_eq!(match_positions("é-é-é", "é"), vec![0, 3, 6]);
        assert_eq!(match_positions("abc", "d"), Vec::<usize>::new());
    }

    #[test]
    fn large_file_edit_still_gets_a_bounded_diff() {
        // The whole-file LCS was skipped (or built a ~100 MB table); the
        // changed middle alone is small.
        let old = (0..50_000)
            .map(|line| format!("line {line}"))
            .collect::<Vec<_>>()
            .join("\n");
        let new = old.replace("line 25000\n", "changed\n");
        let diff = generate_diff(&old, &new);
        assert!(diff.text.contains("- line 25000"), "{}", diff.text);
        assert!(diff.text.contains("+ changed"), "{}", diff.text);
        assert!(diff.text.contains("  line 24999"), "{}", diff.text);
        assert_eq!((diff.added_lines, diff.removed_lines), (1, 1));
    }

    #[cfg(unix)]
    fn create_fifo(path: &std::path::Path) {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let path = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: the C string remains valid for this libc call.
        let result = unsafe { libc::mkfifo(path.as_ptr(), 0o600) };
        assert_eq!(
            result,
            0,
            "mkfifo failed: {}",
            std::io::Error::last_os_error()
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn replaces_one_block_and_returns_a_bounded_diff() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("main.rs");
        fs::write(&path, "fn main() {\n    println!(\"old\");\n}\n").unwrap();

        let output = EditTool::with_workspace_root(directory.path())
            .execute(
                json!({
                    "path": "main.rs",
                    "edits": [{
                        "oldText": "println!(\"old\")",
                        "newText": "println!(\"new\")"
                    }]
                }),
                CancellationToken::new(),
            )
            .await;

        assert!(!output.is_error, "{}", output.content);
        assert!(output.content.contains("Successfully replaced 1 block"));
        assert!(
            output.content.contains("-     println!(\"old\")"),
            "{}",
            output.content
        );
        assert!(
            output.content.contains("+     println!(\"new\")"),
            "{}",
            output.content
        );
        assert_eq!(
            fs::read_to_string(path).unwrap(),
            "fn main() {\n    println!(\"new\");\n}\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn oversized_input_is_rejected_before_editing() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("large.txt");
        let file = fs::File::create(&path).unwrap();
        file.set_len((MAX_EDIT_INPUT_BYTES + 1) as u64).unwrap();
        let output = EditTool::with_workspace_root(directory.path())
            .execute(
                json!({"path":"large.txt","edits":[{"oldText":"a","newText":"b"}]}),
                CancellationToken::new(),
            )
            .await;
        assert!(output.is_error);
        assert!(
            output.content.contains("4 MiB edit limit"),
            "{}",
            output.content
        );
        assert_eq!(
            fs::metadata(path).unwrap().len(),
            (MAX_EDIT_INPUT_BYTES + 1) as u64
        );
    }

    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn fifo_rejection_is_responsive_to_a_timeout() {
        use std::time::Duration;

        let dir = tempdir().unwrap();
        create_fifo(&dir.path().join("input.fifo"));
        let tool = EditTool::with_workspace_root(dir.path());
        let task = tokio::spawn(async move {
            tool.execute(
                json!({
                    "path": "input.fifo",
                    "edits": [{"oldText": "old", "newText": "new"}]
                }),
                CancellationToken::new(),
            )
            .await
        });
        let output = tokio::time::timeout(Duration::from_secs(1), task)
            .await
            .expect("opening a FIFO must not block the Tokio worker")
            .expect("edit task panicked");
        assert!(output.is_error);
        assert!(
            output.content.contains("not a regular file"),
            "{}",
            output.content
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn applies_multiple_disjoint_edits_against_the_original() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("file.txt");
        fs::write(&path, "alpha\nbeta\ngamma\n").unwrap();

        let output = EditTool::with_workspace_root(directory.path())
            .execute(
                json!({
                    "path": "file.txt",
                    "edits": [
                        {"oldText": "alpha", "newText": "one"},
                        {"oldText": "gamma", "newText": "three"}
                    ]
                }),
                CancellationToken::new(),
            )
            .await;

        assert!(!output.is_error, "{}", output.content);
        assert_eq!(fs::read_to_string(path).unwrap(), "one\nbeta\nthree\n");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn rejects_missing_duplicate_overlap_and_empty_matches() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("file.txt");
        fs::write(&path, "same\nsame\nabcdef\naaa\n").unwrap();

        let cases = [
            (
                json!([{"oldText":"missing", "newText":"x"}]),
                "Could not find",
            ),
            (
                json!([{"oldText":"same", "newText":"x"}]),
                "Found 2 occurrences",
            ),
            (
                json!([{"oldText":"aa", "newText":"x"}]),
                "Found 2 occurrences",
            ),
            (
                json!([
                    {"oldText":"abcdef", "newText":"x"},
                    {"oldText":"cde", "newText":"y"}
                ]),
                "overlap",
            ),
            (json!([{"oldText":"", "newText":"x"}]), "must not be empty"),
        ];

        for (edits, expected) in cases {
            let output = EditTool::with_workspace_root(directory.path())
                .execute(
                    json!({"path": "file.txt", "edits": edits}),
                    CancellationToken::new(),
                )
                .await;
            assert!(output.is_error, "unexpected success: {}", output.content);
            assert!(output.content.contains(expected), "{}", output.content);
        }
        assert_eq!(
            fs::read_to_string(path).unwrap(),
            "same\nsame\nabcdef\naaa\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn preserves_existing_file_permissions() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let path = directory.path().join("script.sh");
        fs::write(&path, "echo old\n").unwrap();
        let mut permissions = fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&path, permissions).unwrap();

        let output = EditTool::with_workspace_root(directory.path())
            .execute(
                json!({
                    "path": "script.sh",
                    "edits": [{"oldText":"old", "newText":"new"}]
                }),
                CancellationToken::new(),
            )
            .await;

        assert!(!output.is_error, "{}", output.content);
        assert_eq!(
            fs::metadata(path).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn preserves_bom_and_crlf_line_endings() {
        let directory = tempdir().unwrap();
        let path = directory.path().join("file.txt");
        fs::write(&path, "\u{feff}first\r\nsecond\r\n").unwrap();

        let output = EditTool::with_workspace_root(directory.path())
            .execute(
                json!({
                    "path": "file.txt",
                    "edits": [{"oldText":"second", "newText":"changed"}]
                }),
                CancellationToken::new(),
            )
            .await;
        assert!(!output.is_error, "{}", output.content);
        assert_eq!(
            fs::read(path).unwrap(),
            "\u{feff}first\r\nchanged\r\n".as_bytes()
        );
    }

    #[test]
    fn mixed_crlf_endings_are_preserved_outside_spans() {
        // Only the replaced span changes; untouched CRLF/LF endings stay.
        let content = "first\r\nsecond\r\nthird\nfourth\r\n";
        let edits = vec![Edit {
            old_text: "second".into(),
            new_text: "CHANGED".into(),
        }];
        let result = apply_edits_exact(content, &edits, "file.txt").unwrap();
        assert_eq!(result.new_content, "first\r\nCHANGED\r\nthird\nfourth\r\n");
    }

    fn not_found(content: &str, old: &str) -> String {
        let edits = [Edit {
            old_text: old.into(),
            new_text: "replacement".into(),
        }];
        apply_edits_exact(content, &edits, "file.txt").unwrap_err()
    }

    const HINT_FILE: &str =
        "start\nfn alpha() {\n    let first = 1;\n    let second = 2;\n    finish();\n}\nend\n";

    #[test]
    fn not_found_points_at_the_first_differing_line() {
        assert_eq!(
            not_found(
                HINT_FILE,
                "fn alpha() {\n    let first = 1;\n    let second = 3;\n    finish();"
            ),
            "Could not find the exact text in file.txt. The old text must match exactly including all whitespace and newlines.\n\
             Closest match: file line 4 differs from oldText line 3.\n\
             oldText line 3:\n    let second = 3;\n\
             File:\n3:     let first = 1;\n4:     let second = 2;\n5:     finish();\n6: }\n7: end\n8: "
        );
        // The first line can be the one that drifted, and oldText may start
        // and end partway through a line.
        let error = not_found(HINT_FILE, "fn beta() {\n    let first = 1;\n    let sec");
        assert!(
            error.contains("file line 2 differs from oldText line 1."),
            "{error}"
        );
        let error = not_found(
            HINT_FILE,
            "alpha() {\n    let first = 9;\n    let second = 2;\n    fin",
        );
        assert!(
            error.contains("file line 3 differs from oldText line 2."),
            "{error}"
        );
    }

    #[test]
    fn not_found_hint_stays_aligned_when_a_line_was_removed() {
        // oldText still has a line the file lost, above the shared run.
        let error = not_found(
            HINT_FILE,
            "start\nfn alpha() {\n    removed();\n    let first = 1;\n    let second = 2;\n    finish();",
        );
        assert!(
            error.contains("file line 2 differs from oldText line 3."),
            "{error}"
        );
    }

    #[test]
    fn not_found_names_whitespace_and_line_ending_differences() {
        let error = not_found(HINT_FILE, "fn alpha() {\n  let first = 1;\n");
        assert!(
            error.contains("file line 3 differs from oldText line 2 only in whitespace."),
            "{error}"
        );
        let error = not_found(
            "let first = 1;\r\nlet second = 2;\r\n",
            "let first = 1;\nlet second = 2;",
        );
        assert!(
            error.contains("only in its line ending (the file uses CRLF)"),
            "{error}"
        );
        assert!(!error.contains('\r'), "{error:?}");
    }

    #[test]
    fn not_found_hint_handles_file_edges() {
        let error = not_found(
            "let last_line = 1;",
            "let last_line = 1;\nlet missing = 2;\n",
        );
        assert!(
            error.ends_with("the file ends at line 1, before oldText line 2."),
            "{error}"
        );
        // oldText lines that would fall before the file starts.
        let error = not_found(
            "let first_line = 1;\nlet second = 2;",
            "gone\ngone\nlet first_line = 1;\nlet second = 2;",
        );
        assert!(
            error.contains("the file starts at oldText line 3;"),
            "{error}"
        );
    }

    #[test]
    fn not_found_has_no_hint_without_a_substantial_match() {
        for old in ["unrelated", "}\n}\n", "fn other() {\n    nothing();\n}\n"] {
            let error = not_found(HINT_FILE, old);
            assert!(!error.contains("Closest match"), "{old:?}: {error}");
        }
    }

    #[test]
    fn not_found_hint_is_bounded() {
        let long = "x".repeat(50_000);
        let content = format!("let shared_line = 1;\n{long}\n{long}\n{long}\n");
        let error = not_found(&content, &format!("let shared_line = 1;\n{long}y\n"));
        assert!(error.contains("Closest match"), "{error}");
        assert!(error.len() < 2_000, "{}", error.len());
    }

    #[test]
    fn typographic_chars_and_trailing_spaces_require_exact_match() {
        // Curly quotes, dashes, compat chars, and trailing spaces no longer
        // fold: they must match byte-exactly or fail as not-found.
        for (content, old) in [
            ("say \u{2018}hello\u{2019}\n", "say 'hello'"),
            ("a\u{2014}b\n", "a-b"),
            ("caf\u{00e9}\n", "cafe\u{0301}"),
            ("foo\n", "foo  "),
        ] {
            let edits = vec![Edit {
                old_text: old.into(),
                new_text: "x".into(),
            }];
            let error = apply_edits_exact(content, &edits, "file.txt").unwrap_err();
            assert!(
                error.contains("Could not find"),
                "{content:?} vs {old:?}: {error}"
            );
        }
        // Substring matching is exact: "foo" matches inside "foo  ", but
        // trailing spaces in oldText must be present in the file.
        let edits = vec![Edit {
            old_text: "foo".into(),
            new_text: "x".into(),
        }];
        let result = apply_edits_exact("foo  \n", &edits, "file.txt").unwrap();
        assert_eq!(result.new_content, "x  \n");
        // Exact duplicates still report uniqueness errors.
        let edits = vec![Edit {
            old_text: "same".into(),
            new_text: "x".into(),
        }];
        let error = apply_edits_exact("same\nsame\n", &edits, "file.txt").unwrap_err();
        assert!(error.contains("Found 2 occurrences"), "{error}");
    }

    #[test]
    fn batch_edits_match_independently_and_overlap_is_rejected() {
        let edits = vec![
            Edit {
                old_text: "alpha".into(),
                new_text: "one".into(),
            },
            Edit {
                old_text: "gamma".into(),
                new_text: "three".into(),
            },
        ];
        let result = apply_edits_exact("alpha\nbeta\ngamma\n", &edits, "file.txt").unwrap();
        assert_eq!(result.new_content, "one\nbeta\nthree\n");
        let edits = vec![
            Edit {
                old_text: "abcdef".into(),
                new_text: "x".into(),
            },
            Edit {
                old_text: "cde".into(),
                new_text: "y".into(),
            },
        ];
        let error = apply_edits_exact("abcdef\n", &edits, "file.txt").unwrap_err();
        assert!(error.contains("overlap"), "{error}");
    }

    proptest! {
        /// Every byte outside the replacement spans is unchanged: remove the
        /// replaced spans from both sides and require identical remainders.
        #[test]
        fn byte_preservation_outside_spans(
            lines in prop::collection::vec("[a-zA-Z0-9 \t\u{00e9}\u{2019}\u{2014}]{0,12}", 2..8),
        ) {
            use std::collections::HashSet;
            // Build content with unique lines so spans are unambiguous.
            let mut seen = HashSet::new();
            let mut unique = Vec::new();
            for (i, line) in lines.iter().enumerate() {
                let candidate = format!("{i}_{line}");
                if seen.insert(candidate.clone()) {
                    unique.push(candidate);
                }
            }
            prop_assume!(unique.len() >= 2);
            let content = format!("{}\n", unique.join("\n"));
            // Two disjoint single-line edits.
            let edits = vec![
                Edit { old_text: unique[0].clone(), new_text: "NEW0".into() },
                Edit { old_text: unique[unique.len() - 1].clone(), new_text: "NEW1".into() },
            ];
            let result = apply_edits_exact(&content, &edits, "file.txt").unwrap();
            // Mask out the replaced spans on both sides; remainders match.
            let mut masked_original = content.clone();
            let mut masked_new = result.new_content.clone();
            for (old, new) in [(unique[0].as_str(), "NEW0"), (unique[unique.len()-1].as_str(), "NEW1")] {
                masked_original = masked_original.replacen(old, "\0", 1);
                masked_new = masked_new.replacen(new, "\0", 1);
            }
            prop_assert_eq!(masked_original, masked_new);
        }
    }

    #[test]
    fn diff_is_bounded_for_large_inputs() {
        let old = (0..6_000)
            .map(|line| format!("old {line}\n"))
            .collect::<String>();
        let new = (0..6_000)
            .map(|line| format!("new {line}\n"))
            .collect::<String>();
        let diff = generate_diff(&old, &new);
        assert!(diff.text.contains("diff omitted"));
        assert!(diff.text.len() < 200);
    }

    /// Non-Unix intentionally performs no path lookup after an ancestor is
    /// replaced. This deterministic test covers the fail-closed choice
    /// without depending on Windows junction privileges.
    #[cfg(not(unix))]
    #[tokio::test]
    async fn non_unix_edit_is_disabled_before_an_ancestor_swap() {
        let workspace = tempdir().unwrap();
        let outside = tempdir().unwrap();
        std::fs::create_dir(workspace.path().join("sub")).unwrap();
        std::fs::write(outside.path().join("file.txt"), "EXTERNAL").unwrap();
        let tool = EditTool::with_workspace_root(workspace.path());
        std::fs::rename(
            workspace.path().join("sub"),
            workspace.path().join("sub.old"),
        )
        .unwrap();
        std::fs::create_dir(workspace.path().join("sub")).unwrap();

        let output = tool
            .execute(
                json!({
                    "path": "sub/file.txt",
                    "edits": [{"oldText": "EXTERNAL", "newText": "evil"}]
                }),
                CancellationToken::new(),
            )
            .await;
        assert!(output.is_error);
        assert!(output.content.contains("disabled"), "{}", output.content);
        assert_eq!(
            std::fs::read_to_string(outside.path().join("file.txt")).unwrap(),
            "EXTERNAL"
        );
    }

    /// End-to-end TOCTOU barrier for `edit`: resolve, swap an ancestor for
    /// an external symlink, then execute. The handle-relative open must
    /// refuse and leave both trees unchanged.
    #[cfg(unix)]
    #[tokio::test]
    async fn edit_cannot_replace_through_swapped_ancestor() {
        let workspace = tempdir().unwrap();
        let root = std::fs::canonicalize(workspace.path()).unwrap();
        let outside = tempdir().unwrap();
        std::fs::write(outside.path().join("target.txt"), "EXTERNAL").unwrap();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/file.txt"), "hello\n").unwrap();
        let tool = EditTool::with_workspace_root(&root);
        // Warm the resolution path, then swap the ancestor.
        let before = tool
            .execute(
                json!({
                    "path": "sub/file.txt",
                    "edits": [{"oldText": "hello", "newText": "warm"}]
                }),
                CancellationToken::new(),
            )
            .await;
        assert!(!before.is_error, "{}", before.content);
        std::fs::write(root.join("sub/file.txt"), "hello\n").unwrap();
        std::fs::remove_dir_all(root.join("sub")).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.join("sub")).unwrap();
        let output = tool
            .execute(
                json!({
                    "path": "sub/file.txt",
                    "edits": [{"oldText": "hello", "newText": "evil"}]
                }),
                CancellationToken::new(),
            )
            .await;
        // The swapped ancestor no longer contains the old text (it now
        // points outside); either a not-found or a confinement error is
        // acceptable, but the outside file must be unchanged.
        assert!(output.is_error, "edit escaped: {}", output.content);
        assert_eq!(
            std::fs::read_to_string(outside.path().join("target.txt")).unwrap(),
            "EXTERNAL"
        );
        assert!(!outside.path().join("file.txt").exists());
    }
}
