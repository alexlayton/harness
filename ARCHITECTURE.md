# Architecture

Harness is a terminal coding agent. It streams LLM responses, executes tools,
returns output through terminal, headless, ACP, or native Python frontends, and
stores an append-only session log.

This document is a map of stable boundaries and invariants. For implementation
detail, read the linked module or focused documentation for the subsystem you
are changing.

## Crate map

Harness is a Cargo workspace of ten crates. `harness` builds the only binary
and also exposes a native library. `harness-python` builds a CPython extension;
the remaining crates are Rust libraries. Python packaging lives in root
`pyproject.toml` beside `Cargo.toml`; its sources stay in `python/src/harness`.
Git dependencies therefore need no subdirectory selector.

```text
harness-python ── harness ──┬── agent ──┬── compact ── llm, session
                           │           ├── session ── llm
                           │           ├── mcp ────── tools, llm
                           │           ├── tools ──── llm
                           │           └── llm ────── auth
                           └── tui ───── tui-md
```

| Crate | Responsibility |
|---|---|
| `harness` | CLI, shared configuration, native one-shot SDK, authentication UX, logging, frontend adapters, and process orchestration. |
| `harness-python` | PyO3 binding, process-lifetime Tokio runtime, Python signal handling, and result/error conversion. |
| `agent` | Frontend-independent runtime assembly, agent loop, events, retries, tool dispatch, persistence integration, MCP lifecycle, and subagents. |
| `tui` | Terminal rendering, input, slash commands, and path completion. It must not depend on `agent`. |
| `tui-md` | Markdown to width-aware, styled terminal rows with crossterm types: parsing, layout, tables, and syntax highlighting. It has no `agent` or `ratatui` dependency. |
| `compact` | Token estimation, compaction policy and planning, and summary generation. |
| `session` | Append-only JSONL format, locking, replay, export, and provider-history reconstruction. |
| `llm` | Provider-neutral types, provider clients, retry behavior, SSE handling, and wire-format dialects. |
| `auth` | GitHub Copilot, OpenAI Codex, and Anthropic Claude subscription OAuth, refresh, and private credential storage. |
| `tools` | Built-in tools, registry, scheduling metadata, path checks, project context, skills, and the subagent interface. |
| `mcp` | External MCP process lifecycle, tool discovery, namespacing, and tool adapters. |

Dependency direction is one-way. Provider wire formats stay in `llm`; auth
storage stays in `auth`; rendering stays in `tui`. Explicit input/event adapters
in `crates/harness/src/tui_adapter.rs` compose the independent `agent` and `tui`
protocols without a dependency in either direction.

## Request flow

The main loop is `Agent::run` in `crates/agent/src/agent/mod.rs`. Its modules
separate events, persistence, tool scheduling, turn streaming, commands, and
compaction.

1. A frontend sends an `InputMessage`.
2. The agent appends the message to its live provider history. That history
   is rebuilt from the `Session` only when a session is attached or after
   compaction. Each request builds the system prompt and tool definitions
   from one fresh `ToolRegistry` snapshot.
3. The provider streams text, reasoning, tool calls, and usage. Bounded retry
   logic handles recoverable stream and tool-argument failures.
4. The registry schedules tool calls by their declared concurrency class. Tool
   events and results are persisted, then the loop requests the next model
   response.
5. A text-only response completes the turn. An empty response gets a bounded
   recovery request, and a turn stops with an error after 200 tool rounds.

An armed prewalk (`crates/agent/src/agent/prewalk.rs`) can switch the active
model once inside a turn, only after a persisted tool round that called `edit`
or `write`, so a tool call and its result never span two models. While
`[prewalk] enabled = true`, the next user or skill turn starts a new cycle:
the agent returns to the planning model and effort, then arms again, so a
later task is not planned on the previous target.

Compaction runs on `/compact`, before a request when opt-in `[compaction] auto`
is set, or after a context-overflow response. It appends a summary event and
rebuilds provider history; it never rewrites old session events.

## Frontends

All frontends use `agent::assembly::AgentBuilder`, so provider, tool, session,
MCP, and subagent setup has one implementation. Stream recovery follows the
host's output contract: TUI/ACP keep the default continuation policy, while
headless/Python select replacement answers because they discard failed-round
text from their final result.

- **TUI:** direct Crossterm UI with completed output in native terminal
  scrollback. `tui` receives only provider-independent `UiEvent`s.
- **Headless:** `harness prompt "…"` writes only the final answer to stdout.
  Optional progress goes to stderr behind `-v`; stdout purity is an invariant.
- **ACP:** `harness acp` serves Agent Client Protocol over stdio. Stdout is
  JSON-RPC only and tracing remains file-only. Each ACP session owns an agent,
  registry, and session store rooted at the editor workspace.
- **Python:** `harness.run(prompt=..., options=...)` uses the native library SDK.
  It reads the normal configuration and returns the final answer as text. The
  extension releases the GIL during waits and requests native cancellation on
  Python signals before waiting for cleanup. It does not change cwd, install
  signal handlers, initialize global logging, or report Herdr TUI state. Per-call
  `mcp_servers` and `skill_dirs` lists replace defaults; omitted lists inherit
  them and empty lists disable the corresponding source. MCP overrides apply
  before persisted server validation and environment expansion.

`harness worktree BRANCH` is a launch mode around the TUI or a nested `prompt`
command, not a separate frontend. It enters a dedicated Git worktree before
workspace-scoped setup and restores the original directory before conservative
cleanup. Worktree process leases and sticky-retention markers live in Git's
common directory; automatic destinations live under the Harness state root.

See `crates/harness/src/headless.rs`, `crates/harness/src/acp.rs`, and
[`docs/editor-integration.md`](./docs/editor-integration.md) for frontend
protocol detail. See [Python library](./python/README.md),
`crates/harness/src/sdk.rs`, and `crates/python/src/lib.rs` for native execution.

## Providers and authentication

`llm::Provider` is the provider-neutral contract used by the agent. Provider
clients own endpoint selection, headers, model metadata, and response parsing.
Dialects in `llm/src/dialects/` translate neutral messages and tools to the
OpenAI Chat, OpenAI Responses, or Anthropic wire formats.

Adding a provider requires:

1. A dialect when no existing wire format applies.
2. A provider implementation in `llm/src/providers/`.
3. Authentication support in `auth` when required.
4. Registration through `ProviderArg` in `crates/harness/src/config.rs`; the
   runtime receives provider construction as an injected factory.

Do not put endpoint paths, provider headers, or wire-format types in `agent`.
See [`docs/providers.md`](./docs/providers.md) for supported providers and
login behavior.

## Tools, MCP, and subagents

A built-in tool implements `tools::Tool`, which combines its JSON definition,
prompt metadata, concurrency class, and executor. The system prompt and
`CompletionRequest.tools` are generated from the same immutable
`ToolRegistry` snapshot; never maintain a second hand-written tool list.

`find`, `grep`, and `multigrep` use one shared, watched FFF index per workspace
(`crates/tools/src/find.rs`), which parent and subagent registries share.
The index builds lazily on first use. A background content index prefilters
`grep`, and an LMDB frecency database (opt-in per `ToolConfig`, enabled by the
host binaries under `$HARNESS_STATE_DIR/frecency`) lets recently modified
files rank higher in `find`. FFF's watcher records changes on disk (5-minute
cooldown per file); reads are deliberately not recorded. If it cannot be opened, ranking falls back to
paths alone. `find` drops fuzzy matches scoring below 70% of the best hit,
judged on match quality without the activity boosts, and says how many it
omitted. `grep` keeps at most 10 matches per file so one large
file cannot hide the rest, lists files with a definition-looking match first,
and treats `limit` as a page size: FFF finishes the file that fills the page, and
the footer's `offset=N` resumes exactly after it. `outline` uses
Tree-sitter to locate declarations and line ranges in supported workspace
source files. `python` runs fresh Monty snippets for calculations without
filesystem access or host callbacks; it runs in-process and is not
crash-isolated or a security sandbox. Use dedicated file tools for files and
bash for commands, builds, and tests.

Opt-in `[codemode]` exposes selected parent tools as functions in one generated
`codemode` catalogue from that same registry. Built-in tools (`read`, `grep`, …)
stay directly callable as well, so a single lookup needs no snippet; MCP tools
are folded away from native definitions and reachable only through codemode,
which keeps their schemas out of every request. Monty calls functions through a
`tools` dictionary; calls are synchronous and sequential, with fresh state per snippet.
Shell, calculation-only Python, subagents, and recursive code calls are excluded
from nested execution. When codemode is enabled, standalone `python` is also
hidden from native definitions and prompt guidance; `codemode` handles pure
calculations without tool calls. Registries without codemode, including
workspace subagents, retain standalone `python` unchanged.
The workflow holds the shared execution gate once; admitted nested calls use an
ungated, selection-checked entry point. Interpreter steps run on blocking threads
without host authority. The async driver owns callback admission, limits, and
cancellation. The agent applies secret policy per nested call and acknowledges
starts only after persistence (including sync in deferred-sync sessions).
Nested lifecycle events use history-only `code_mode_call` / `code_mode_result`
audit records, not model-issued tool-call events. Only the outer result enters
provider history. See `crates/tools/src/codemode.rs`,
`crates/agent/src/codemode.rs`, and the tool-dispatch hooks.

Dedicated path tools confine writes to the workspace and reject lexical or
symlink escapes. `read` and `outline` accept absolute paths outside the workspace (a plain
open plus a regular-file check, under the same text/line/byte limits), because
the shell was never a sandbox and rejecting the read only pushed the model to
`cat` the same file through `bash`. The shell is not a sandbox and can access anything available
to the operating-system user, but every bash invocation is exclusive. Bash runs
with a 120-second default timeout (maximum 86,400 seconds) and caps output at
2,000 lines or 50 KiB. On Linux, it creates a private writable cgroup-v2 scope
when the host permits it, attaches the shell before exec, and uses
`cgroup.kill` plus a process group for timeout, cancellation, future-drop, and
normal-exit cleanup. That scope reaches descendants which call `setsid`, so
those descendants cannot retain the tool's pipes or mutate the workspace after
cleanup. If cgroup-v2 delegation is unavailable, Linux falls back to the
process group and its guarantee is only best effort. macOS has the same
process-group best effort: a descendant that calls `setsid` may survive and
still access operating-system paths after the call returns, although the
shared one-second drain deadline bounds Harness waiting. Other non-Unix
platforms only guarantee direct-child termination. File mutations also use
process-local locks to prevent overlapping writes.

`mcp` connects configured stdio and Streamable HTTP servers during assembly,
discovers their tools, namespaces them, and registers adapters in the same
registry. HTTP uses modern discovery with fallback to the initialized
2025-11-25 protocol; deprecated HTTP+SSE is not supported. MCP calls are
exclusive. Limits: 15-second initialization/discovery and catalogue deadlines,
60-second call deadline, four-second global shutdown; each newline-delimited
stdio frame and HTTP SSE event is capped at 1 MiB before rmcp deserialization;
at most 256 tools and 512 KiB of aggregate definitions per server; schemas
bounded by depth, node count, and
string/total size; output compacted and capped at 20 KiB. Structured JSON
is retained separately for codemode callbacks, with the server's
optional output schema. Codemode returns values over 50 KiB as bounded display
text with a note. Tool-list changes require a new connection, and MCP tools are not passed
to subagents.

The subagent schema lives in `tools`, while its runner lives in `agent` to
preserve dependency direction. Important invariants are:

- Read-only children receive only `read`, `outline`, `find`, `grep`, and `multigrep`;
  unavailable tools, not prompt wording, enforce the restriction.
- Workspace children can use normal built-ins and run exclusively.
- Children cannot create subagents.
- Each child gets fresh model context and bounded turns/context; older tool
  evidence is compacted or truncated before the final synthesis request.
  A cancelled compaction persists neither a summary nor usage; without a
  session, automatic compaction is disabled and `/compact` reports that it
  is unavailable.
- Tool call IDs remain stable through scheduling, UI events, and persistence.
- Child sessions link to their parent, but child usage is not added to parent
  totals.
- A delegation may name a model (`[<provider>:]<model>`); `[subagents].model`
  supplies a default. Resolution is code, not prompt: `llm::model_match`
  turns a family name into the newest matching id, ties between providers go
  to `preferred_providers` or else the parent's provider, and anything still
  ambiguous fails before a request with the candidates so the parent asks
  the user. The host injects which providers are reachable
  (`ProviderDirectory`, local checks only) and builds them through the shared
  `ProviderFactory`; `crates/agent/src/subagent_models.rs` caches providers
  and model lists. The `models` tool exposes the same directory to the
  parent only.

Implementation details are in `crates/agent/src/subagent.rs`,
`crates/agent/src/subagent_models.rs`, `crates/tools/src/subagent.rs`,
`crates/tools/src/models.rs`, and `crates/mcp/src/`.

## Project context and skills

`crates/tools/src/context_files.rs` loads the global instruction file and the
first matching `AGENTS.md`/`CLAUDE.md` candidate in each directory from the Git
root to the workspace. Nearest files have highest priority. Content is capped
and can be disabled with `--no-context-files` or
`HARNESS_NO_CONTEXT_FILES`.

Skills are discovered from project `.harness/skills/` and `.agents/skills/`
roots plus their global equivalents. Only skill name, description, and path are
put in the system prompt. The model reads a skill body only when needed.
Candidates are canonicalized and must stay beneath their canonical discovery
root: contained symlinks work, and external ones never enter the catalogue or
the read allowlist.
Native callers can replace discovery roots with ordered `skill_dirs`; relative
roots use the workspace. Explicit catalogs and read paths are passed to both
child registry modes so a disabled or replaced skill set cannot revert to
default discovery in subagents.

The system prompt is rebuilt on every turn and remains outside session history.
Therefore project instructions and the skill catalogue survive compaction,
while skill content read through a tool is normal compactable history.

See [`docs/configuration.md`](./docs/configuration.md) and
`crates/tools/src/skills.rs` for precedence, limits, and environment overrides.

## Sessions

`session` owns durable state. Its key invariants are:

- One JSON object per line, with a header first and append-only events after it.
- Metadata changes are events; existing history is never rewritten.
- Appends are flushed and normally synced, with a sidecar lock preventing
  interleaved records. A separate lifetime lease prevents two live agents from
  owning the same conversation and diverging in-memory model histories.
- `context_messages()` reconstructs valid provider history and handles
  incomplete final tool calls.
- Model-assisted compaction appends a bounded summary event and falls back to
  a deterministic local summary when the provider cannot summarize; history
  remains append-only.
- Sessions are grouped by workspace and stored outside the project by default.

See [`crates/session/README.md`](./crates/session/README.md) for the format and
`crates/session/src/store.rs` for locking and durability behavior.

## Configuration and secrets

Normal configuration is in `~/.config/harness/config.toml`, with
`HARNESS_CONFIG_DIR` as an override. A `.harness/config.toml` in the launch
directory is merged over it on raw TOML before parsing: tables merge key by
key, `[[mcp.servers]]` entries merge by `name` and replace wholesale (so
`enabled = false` can switch a global server off), and other values replace.
It is ignored unless the launch passes `--trust` or the global file sets
`trust_workspace_config = true` (a workspace file cannot grant itself trust),
because it is repository-supplied and can start MCP servers or redefine
providers. The TUI header shows a `config` row saying whether it was applied
or skipped, and Herdr resume commands repeat `--trust`. Settings saved by commands such as `/model` still go to the
global file. `/reload` re-resolves configuration through a host-supplied
`Reloader` and applies it to the live agent: provider, model and reasoning,
plus MCP servers, codemode, skills and project context. The agent connects the
new MCP runtime before touching the registry, swaps tools via
`ToolRegistry::remove_mcp_tools`, rebuilds codemode, and rolls back to the old
runtime on failure; the runtime lives in a slot shared with `AssembledAgent` so
shutdown closes whichever is current. With an unchanged server set, `/reload`
reconnects only the servers that need a new connection (dead transport, a
startup failure, or an announced tool-list change), splicing the replacements
into the running runtime and keeping healthy servers and their state. Each
retried server is connected independently so a required one that is still down
cannot discard the others' replacements. Between model requests the agent also
reconnects dead servers, backing failed attempts off 15s from the end of the
attempt and giving up after three failed attempts per server, with turn
cancellation; `/reload` retries manually and resets the budget. Only `rtk`
still needs a restart, and
subagents keep their startup skills and context. OAuth credentials are stored separately in
`auth.json`; API keys remain environment variables. Session roots can be
changed with `HARNESS_SESSION_DIR` or `HARNESS_STATE_DIR`. `HARNESS_LOG` enables
file-only tracing.

Do not write API keys or OAuth credentials to configuration, session history,
tool output, or logs.

Exact-value masking is configured with environment-variable names under
`[secrets]`. Names that look secret (`*_KEY`, `*_TOKEN`, `*_SECRET`,
`*_PASSWORD`, `*_CREDENTIAL`, `*_PRIVATE`, `*_AUTH` by name segment) are masked
automatically unless the global config sets `auto = false`; `env` adds explicit
names. `harness` resolves the values once and injects an immutable masker
through `AgentBuilder`; `agent` masks provider traffic, new durable conversation
content, and tool results. Opaque provider continuation items cannot be changed
safely, so an item containing an exact secret is dropped as a unit. Only built-in
local tools can receive a temporary argument copy with placeholders restored.
JSON object keys are not restoration targets: secret-bearing key objects become
rejection markers so key collisions cannot silently alter a tool call. Subagent
prompts, MCP tools, and other external tools keep placeholders. This reduces
accidental disclosure but is not
a sandbox: local shell commands retain the operating-system access described
above.

## Reading guide

For a focused change, read the crate map and only the relevant section above,
then inspect these sources:

| Change | Start here |
|---|---|
| Agent loop or scheduling | `crates/agent/src/agent/` |
| TUI behavior | `crates/tui/src/app.rs`, `render.rs`, `commands.rs` |
| Provider or wire format | `crates/llm/src/providers/`, `dialects/` |
| Authentication | `crates/auth/src/` |
| Tool behavior or path safety | `crates/tools/src/` |
| MCP integration | `crates/mcp/src/` |
| Compaction | `crates/compact/src/` and `crates/agent/src/agent/compaction.rs` |
| Session durability or format | `crates/session/src/` and `crates/session/README.md` |
| ACP | `crates/harness/src/acp.rs`, `docs/editor-integration.md` |

Historical scratch notes are not authoritative. Verify detailed behavior
against source and tests.
