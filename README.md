![Harness header](assets/header.png)

> **NEW ACHIEVEMENT! YOU BUILT YOUR OWN CODING HARNESS.**
>
> **REWARD:** You get to use the harness. That's it.

99.999% slop. That's five nines! You should probably pick a different
harness.

Harness is a Rust-based coding agent with an emphasis on speed and efficiency.
It streams model responses, runs workspace-scoped file tools, delegates work to
subagents, and stores durable sessions. Use it in a direct terminal UI, in
headless scripts, or from an editor through the Agent Client Protocol (ACP).

> [!WARNING]
> **THE ILLUSION OF CHOICE!**
>
> Harness runs tools without a confirmation step. But you were going to blindly
> click **Accept all** anyway, weren't you? Congratulations. The tedious
> illusion of informed consent has been removed for your convenience.
>
> This applies to the terminal UI, headless mode, ACP, and external MCP tools.
> Harness is not a sandbox. Dedicated file tools restrict writes to the
> workspace, but `read` can open absolute paths outside it. Shell commands and
> MCP tools can access resources available to the operating-system user. Run
> Harness only in workspaces and environments where you accept that behavior.
>
> A permission system would be nice. There isn't one yet.

## The gimmick: spend fewer tokens

Harness has built-in support for [RTK (Rust Token Killer)][rtk]. When enabled,
the bash tool asks an installed `rtk` binary to rewrite supported commands into
token-optimized equivalents. Unsupported commands, rewrite failures, and a
missing RTK binary fall back to the original command. RTK is optional and off
by default; set `rtk = true` in `config.toml` to enable it.

The `find`, `grep`, and `multigrep` tools use the [fff-search crate][fff]. They
share one lazy, watched workspace index. The `grep` tool uses fff-search's
ripgrep-compatible engine directly, so the model can search files without
building a shell pipeline. Results are ranked: `find` favours files you have
recently worked on and drops weak fuzzy matches, and `grep` lists definitions
first and pages through large result sets. For source navigation, `outline` uses Tree-sitter to
list declarations and their line ranges before the model reads a full file.

For small calculations and data transformations, `python` runs a fresh snippet
in [Monty][monty] without a separate Python installation. It has no file access,
third-party packages, or host callbacks. It runs in the Harness process, so it
is **not** a security sandbox for untrusted code; use the file tools for files
and the shell for commands, builds, and tests.

Opt-in **codemode** lets the model call selected built-in and MCP tools as
Python functions inside one `codemode` request. Built-in tools such as `read`
and `grep` also stay available as ordinary single calls. It can use loops and conditions,
filter intermediate results, and return only useful data. Calls are sequential
and each request starts with fresh state. Set `enabled = true` under
`[codemode]` in `config.toml`; see [Codemode](docs/configuration.md#codemode)
for selection, limits, and safety details.

See [Configuration][configuration] for tool limits, the RTK setting, and other
advanced options.

## Highlights

- A fast, direct-crossterm terminal UI that keeps completed output in native
  terminal scrollback.
- Program status reporting with OSC 7501 (works with the Herdr app and other supporting terminals).
- Herdr TUI pane status reporting and session resume when launched from a Herdr TUI pane.
- Headless output for scripts and pipelines.
- ACP support for compatible editors.
- OpenCode Go, OpenRouter, GitHub Copilot, and OpenAI Codex subscription
  providers.
- Indexed search, Tree-sitter source outlines, Monty Python calculations,
  workspace-scoped file tools, an unrestricted shell, optional MCP servers,
  and bounded subagents.
- Model-assisted context compaction with a deterministic local fallback.
- Automatic `AGENTS.md`/`CLAUDE.md` context and Agent Skills discovery.
- Append-only JSONL sessions with reload, export, and context compaction.

For scripting, `harness prompt` writes only the final answer to stdout;
verbose progress and diagnostics go to stderr. The `harness acp` frontend
writes only JSON-RPC protocol traffic to stdout, keeping both frontends safe
for pipelines and editor transports.

## Documentation

- [Providers and authentication][providers]
- [Configuration][configuration]
- [Editor integration (ACP)][editor-integration]
- [Python library (native MVP)](./python/README.md)
- [Architecture and contributor guide][architecture]
- [Session format][session-format]

## Installation

The installer downloads the latest release, verifies its SHA-256 checksum, and
puts `harness` in `~/.local/bin` (or a directory passed with `--bin-dir`):

```sh
curl -fsSL https://raw.githubusercontent.com/alexlayton/harness/main/install.sh | bash
```

To install a specific release, pass the version through to the script:

```sh
curl -fsSL https://raw.githubusercontent.com/alexlayton/harness/main/install.sh \
  | bash -s -- --version v0.13.0
```

The script uses `curl` rather than a browser, so macOS downloads normally do
not acquire a browser quarantine attribute. It does not invoke `sudo` or modify
shell startup files. Once installed, run `harness update` to download and
checksum-verify the latest compatible release and replace the running
installation. The interactive launch header quietly checks for newer stable
releases and suggests `harness update`; network errors do not prevent startup.

Alternatively, download the archive from [GitHub Releases][releases]. Each
archive contains the `harness` binary, this README, its header image, and the
license. Verify the archive with `SHA256SUMS`, then put the binary in a
directory on your `PATH`.

Release archives also have a signed build provenance attestation. It shows
that the archive was built by this repository's release workflow. To check it
with the [GitHub CLI](https://cli.github.com/):

```sh
gh attestation verify harness-v0.13.0-aarch64-apple-darwin.tar.gz \
  --repo alexlayton/harness \
  --signer-workflow alexlayton/harness/.github/workflows/release.yml
```

The checksum check in the installer and in `harness update` confirms that the
download is complete. It does not check the attestation.

Initial releases provide these builds:

- macOS on Apple silicon (`aarch64-apple-darwin`)
- macOS on Intel (`x86_64-apple-darwin`)
- Linux x86-64 with glibc 2.35 or newer (`x86_64-unknown-linux-gnu`)
- Linux arm64 with glibc 2.35 or newer (`aarch64-unknown-linux-gnu`)

The GNU Linux artifacts are built on Ubuntu 22.04 runners, x86-64 and arm64,
to keep that minimum runtime baseline stable. Windows is not supported in the
initial release.

Homebrew users can install the source formula:

```text
brew install alexlayton/tap/harness
```

## Quick start

The shortest setup uses a GitHub Copilot subscription. Sign in, then run one
prompt in the current workspace:

```text
harness login github-copilot
harness prompt "Summarize this workspace"
```

The login command shows a device URL and one-time code. When no provider is
configured, login selects Copilot without replacing an existing choice.
Harness selects an available Copilot model when no model is configured. See
[Providers and authentication][providers] for API-key providers and OpenAI
Codex.

Start the terminal UI with the same provider:

```text
harness
```

## Usage overview

Start the terminal UI by running `harness`. Use `/help` to list its commands.
The main commands include session management, model selection, usage reporting,
compaction, and discovered skills. Run `harness update` to update from the
latest compatible GitHub release.

Start the terminal UI in a dedicated Git worktree, creating the branch from the
current `HEAD` when it does not already exist:

```text
harness worktree feat/new-feature
```

Use `--start-point REV` (also accepted as `--base REV`) to create a missing
branch from another commit, and `--dir PATH` to select its location. Automatic
worktrees live below `~/.harness/worktrees`, or
`$HARNESS_STATE_DIR/worktrees` when the state root is overridden.

Harness removes a clean ephemeral worktree when the frontend exits but always
leaves the branch in place. Modified or untracked files cause the worktree to
be retained rather than force-removed. Ignored-only files do not pin an
ephemeral worktree and are removed with it, so use `--keep` if an ignored file
contains data you need. `--keep` makes retention sticky across later Harness
runs at the same branch and path; `--ephemeral` clears that policy and
restores automatic cleanup.

A new worktree contains committed Git state, not uncommitted changes from the
launch checkout; Harness warns when it detects those changes. To run a
headless prompt with the same lifecycle, nest the prompt command:

```text
harness worktree feat/new-feature prompt --no-session "Implement the change"
```

Sessions remain scoped to the physical worktree path. Recreating an automatic
worktree at its stable default path sees its previous sessions, while choosing
a different `--dir` creates a separate session namespace.

Run one prompt without the terminal UI:

```text
harness prompt "Summarize this workspace"
```

Run Harness as an ACP subprocess for an editor:

```text
harness acp
```

For provider selection, sign-in commands, configuration paths, MCP setup, and
advanced settings, use the documentation links above.

## Python library

The native Python MVP runs the agent in your Python process. Install it from a
local checkout with uv (a Rust toolchain is required for the first build):

```sh
CARGO_BUILD_JOBS=1 uv add /absolute/path/to/harness
```

To install the 0.13.0 Python MVP, use this Git dependency in `requirements.txt`.
No subdirectory setting is needed:

```text
harness-agent @ git+https://github.com/alexlayton/harness.git@v0.13.0
```

```python
import harness

answer = harness.run(prompt="Summarize this workspace.")
print(answer)
```

Omitted options use the normal `config.toml` and credentials. Pass a dictionary
for per-call overrides, such as `options={"workspace": "/path/to/project",
"no_session": True}`. See the [Python guide](./python/README.md) for supported
options and limitations. No prebuilt Python wheels are provided yet.

## Development

Contributing to this repository, or running an agent in it? Read
[AGENTS.md][agents] first. [ARCHITECTURE.md][architecture] explains the crate
map, data flow, and project invariants.

Development uses the current stable Rust toolchain. The project does not yet
declare a minimum supported Rust version (MSRV).

Source package managers can avoid the expensive fat LTO used for official
release artifacts while retaining an optimized, stripped binary:

```text
cargo install --locked --profile fast-release --path crates/harness
```

The common workspace checks are:

```text
cargo fmt --check
cargo clippy --workspace
cargo test --workspace
cargo build --workspace
```

## License

Harness is available under the [MIT License](./LICENSE).

[agents]: https://github.com/alexlayton/harness/blob/main/AGENTS.md
[architecture]: https://github.com/alexlayton/harness/blob/main/ARCHITECTURE.md
[configuration]: https://github.com/alexlayton/harness/blob/main/docs/configuration.md
[editor-integration]: https://github.com/alexlayton/harness/blob/main/docs/editor-integration.md
[fff]: https://crates.io/crates/fff-search
[monty]: https://pydantic.dev/docs/monty/
[providers]: https://github.com/alexlayton/harness/blob/main/docs/providers.md
[releases]: https://github.com/alexlayton/harness/releases
[rtk]: https://github.com/rtk-ai/rtk
[session-format]: https://github.com/alexlayton/harness/blob/main/crates/session/README.md
