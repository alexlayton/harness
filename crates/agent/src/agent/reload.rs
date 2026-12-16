//! The externally sourced half of `/reload`: MCP servers, codemode, skills and
//! project context. Provider, model and reasoning are applied by
//! `handle_reload_boundary`.

use super::{Agent, AgentEvent, McpSlot, commands::ReloadSettings, send};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Minimum spacing between automatic MCP reconnect attempts while the runtime
/// still has dead servers. Measured from the end of a failed attempt, so an
/// unreachable or hanging server is retried at most once per window rather
/// than on every model request.
const MCP_RECONNECT_BACKOFF: Duration = Duration::from_secs(15);

/// Automatic reconnect attempts per server before Harness gives up and leaves
/// the next attempt to `/reload`. A server that stays down (editor closed, host
/// unreachable) must not spawn a process or block a request every 15 seconds
/// for the rest of the session.
pub(super) const MAX_AUTOMATIC_MCP_RECONNECTS: u32 = 3;

/// What one reconnect attempt changed.
struct Reconnect {
    /// Names that connected again and are now registered.
    recovered: Vec<String>,
    /// Names that were retried and are still down, with the server's message.
    still_down: Vec<mcp::McpServerFailure>,
}

impl Reconnect {
    /// One line per outcome, suitable for the `/reload` notice.
    fn notes(&self) -> Vec<String> {
        let mut notes = Vec::new();
        if !self.recovered.is_empty() {
            notes.push(format!(
                "MCP server(s) `{}` reconnected",
                self.recovered.join("`, `")
            ));
        }
        for failure in &self.still_down {
            notes.push(format!(
                "MCP server `{}` is still unavailable: {}",
                failure.name, failure.message
            ));
        }
        notes
    }
}

impl Agent {
    /// Apply everything in `settings` that is not a model selection and return
    /// one line per noteworthy outcome (failures and reconnect summaries) for
    /// the reload notice. A failure leaves the previous state in place.
    pub(crate) async fn reload_external(&mut self, settings: &ReloadSettings) -> Vec<String> {
        let mut notes = Vec::new();
        self.project_context = settings.project_context.clone();
        if let Err(error) = tools::reload_skills(&mut self.tools, settings.skills.clone(), true) {
            notes.push(format!("skills not reloaded: {error}"));
        }
        if let Err(error) = self
            .reload_mcp(
                &settings.mcp_servers,
                settings.codemode.as_deref(),
                &mut notes,
            )
            .await
        {
            notes.push(self.secret_masker.mask_text(&error));
        }
        notes
    }

    /// Reconnect MCP servers and rebuild codemode when either changed.
    ///
    /// The new servers connect before anything is touched, so a failure to
    /// start leaves the old tools working. Registration is then undone from
    /// the old runtime if it fails part way.
    ///
    /// When the server settings are unchanged, servers that need a new
    /// connection (dead transport, startup failure, or an announced tool-list
    /// change) are reconnected instead: `/reload` re-resolves the same config
    /// from disk, so without this it would be a no-op after a mid-session
    /// disconnect and the dead tools would last until harness restarts.
    pub(super) async fn reload_mcp(
        &mut self,
        servers: &[mcp::McpServerConfig],
        codemode: Option<&[String]>,
        notes: &mut Vec<String>,
    ) -> Result<(), String> {
        let mcp_changed = servers != self.mcp_configs.as_slice();
        let codemode_changed = codemode != self.tools.codemode_selection();
        if !mcp_changed {
            // Reconnect whatever is unhealthy, then apply the codemode
            // selection even if a reconnect failed: an edited selection must
            // not be silently dropped because a server is down.
            let unhealthy = self.unhealthy_mcp_servers(true);
            let mut error = None;
            if !unhealthy.is_empty() {
                // An explicit `/reload` gives every retried server a fresh
                // budget of automatic attempts, even if this attempt fails.
                for name in &unhealthy {
                    self.mcp_reconnect_attempts.remove(name);
                }
                match self.reconnect_mcp_servers(&unhealthy).await {
                    Ok(reconnect) => {
                        self.mcp_reconnect_after = None;
                        if !reconnect.recovered.is_empty() {
                            self.push_ephemeral_note(format!(
                                "MCP server(s) `{}` were reconnected by /reload and their tools work again.",
                                reconnect.recovered.join("`, `")
                            ));
                        }
                        notes.extend(reconnect.notes());
                    }
                    Err(failure) => error = Some(failure),
                }
            }
            if codemode_changed
                && self.tools.codemode_selection() != codemode
                && let Err(failure) = self.rebuild_codemode(codemode).await
            {
                return Err(match error {
                    Some(error) => format!("{error}; {failure}"),
                    None => failure,
                });
            }
            return match error {
                Some(error) => Err(error),
                None => Ok(()),
            };
        }

        // Connect before touching the registry: a required server that fails
        // to start must leave codemode and the previous tools untouched.
        let new_runtime = if servers.is_empty() {
            None
        } else {
            let mut runtime =
                mcp::McpRuntime::connect(servers, self.tools.workspace_root(), self.cancel.clone())
                    .await
                    .map_err(|error| {
                        format!("MCP reload failed, keeping previous servers: {error}")
                    })?;
            runtime.mask_diagnostics(|text| self.secret_masker.mask_text(text));
            for failure in runtime.failures() {
                notes.push(format!(
                    "MCP server `{}` is unavailable: {}",
                    failure.name, failure.message
                ));
            }
            Some(runtime)
        };
        let selection = codemode.map(ToOwned::to_owned);
        let snapshot = self.tools.disable_codemode();
        if let Err(error) = self.swap_in_runtime(new_runtime, snapshot, selection).await {
            return Err(format!(
                "MCP reload failed, keeping previous servers: {error}"
            ));
        }
        let before = std::mem::replace(&mut self.mcp_configs, servers.to_vec());
        self.mcp_reconnect_after = None;
        self.mcp_reconnect_attempts.clear();
        notes.insert(
            0,
            mcp_summary(&before, servers, &|text| self.secret_masker.mask_text(text)),
        );
        Ok(())
    }

    /// Names of servers that need a new connection under the running config.
    pub(super) fn unhealthy_mcp_servers(&self, include_all: bool) -> Vec<String> {
        let runtime = self
            .mcp
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        runtime
            .as_ref()
            .map(|runtime| runtime.unhealthy_servers(include_all))
            .unwrap_or_default()
    }

    /// Reconnect only the named servers and splice them into the running
    /// runtime. Healthy servers keep their connections (and, for stdio, their
    /// processes and state).
    ///
    /// Replacements are merged into the slot first, then all MCP tools and
    /// codemode are rebuilt from the merged runtime. Any registration or
    /// codemode failure restores the displaced entries and re-registers the
    /// previous runtime synchronously, so the registry and slot agree again
    /// even if this future is dropped during shutdown. Retried servers are
    /// connected as optional, so one that stays down does not discard the
    /// others' replacements.
    async fn reconnect_mcp_servers(&mut self, names: &[String]) -> Result<Reconnect, String> {
        // Reconnect each server independently: a required server that is
        // still down must not shut down the replacements that did connect.
        // Failures are recorded per server in `failures()` instead.
        let selected: Vec<mcp::McpServerConfig> = self
            .mcp_configs
            .iter()
            .filter(|server| names.contains(&server.name))
            .map(|server| mcp::McpServerConfig {
                required: false,
                ..server.clone()
            })
            .collect();
        if selected.is_empty() {
            return Ok(Reconnect {
                recovered: Vec::new(),
                still_down: Vec::new(),
            });
        }
        let mut replacement =
            mcp::McpRuntime::connect(&selected, self.tools.workspace_root(), self.cancel.clone())
                .await
                .map_err(|error| {
                    format!("MCP reconnect failed, keeping previous servers: {error}")
                })?;
        replacement.mask_diagnostics(|text| self.secret_masker.mask_text(text));
        let still_down = replacement.failures().to_vec();
        let recovered: Vec<String> = names
            .iter()
            .filter(|name| !still_down.iter().any(|failure| &failure.name == *name))
            .cloned()
            .collect();

        let selection = self.tools.codemode_selection().map(ToOwned::to_owned);
        let snapshot = self.tools.disable_codemode();
        self.tools.remove_mcp_tools();
        // Splice first, then register: the slot and registry must agree before
        // anything fallible runs, so every failure path below puts the
        // displaced entries back in the slot and re-registers the previous
        // runtime. Both rollback steps are synchronous.
        let displaced = {
            let mut guard = self
                .mcp
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match guard.as_mut() {
                Some(runtime) => Some(runtime.merge(replacement)),
                None => {
                    *guard = Some(replacement);
                    None
                }
            }
        };
        let registered = {
            let guard = self
                .mcp
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard
                .as_ref()
                .map(|runtime| runtime.register_into(&mut self.tools))
                .unwrap_or(Ok(()))
        };
        if let Err(error) = registered {
            let replaced = self.restore_displaced(displaced);
            self.restore_registry(snapshot);
            shutdown_runtime(replaced).await;
            return Err(format!(
                "MCP reconnect failed, keeping previous tools: {error}"
            ));
        }
        if let Some(selection) = selection
            && let Err(error) = self.tools.enable_codemode(&selection)
        {
            let replaced = self.restore_displaced(displaced);
            self.restore_registry(snapshot);
            shutdown_runtime(replaced).await;
            return Err(format!(
                "MCP reconnect failed, keeping previous tools: {error}"
            ));
        }
        // Everything succeeded; the displaced connections can be closed.
        shutdown_runtime(displaced).await;
        Ok(Reconnect {
            recovered,
            still_down,
        })
    }

    /// Put the entries a [`mcp::McpRuntime::merge`] displaced back in the slot
    /// and return the connections that replaced them, for shutdown outside any
    /// lock. Synchronous so it runs even if the caller's future is dropped.
    fn restore_displaced(&mut self, displaced: Option<mcp::McpRuntime>) -> Option<mcp::McpRuntime> {
        let displaced = displaced?;
        let mut guard = self
            .mcp
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match guard.as_mut() {
            Some(runtime) => Some(runtime.restore(displaced)),
            None => Some(displaced),
        }
    }

    /// Re-register the previous runtime's tools and codemode from `snapshot`.
    fn restore_registry(&mut self, snapshot: tools::CodemodeSnapshot) {
        self.tools.remove_mcp_tools();
        let guard = self
            .mcp
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(runtime) = guard.as_ref() {
            let _ = runtime.register_into(&mut self.tools);
        }
        drop(guard);
        self.tools.restore_codemode(snapshot);
    }

    /// Swap a freshly connected runtime into the slot and register its tools,
    /// restoring the previous tools and codemode on failure.
    async fn swap_in_runtime(
        &mut self,
        new_runtime: Option<mcp::McpRuntime>,
        snapshot: tools::CodemodeSnapshot,
        selection: Option<Vec<String>>,
    ) -> Result<(), String> {
        self.tools.remove_mcp_tools();
        if let Some(runtime) = &new_runtime
            && let Err(error) = runtime.register_into(&mut self.tools)
        {
            self.restore_registry(snapshot);
            shutdown_runtime(new_runtime).await;
            return Err(error.to_string());
        }
        if let Some(selection) = selection
            && let Err(error) = self.tools.enable_codemode(&selection)
        {
            self.restore_registry(snapshot);
            shutdown_runtime(new_runtime).await;
            return Err(format!("codemode: {error}"));
        }
        let old = swap_runtime(&self.mcp, new_runtime);
        shutdown_runtime(old).await;
        Ok(())
    }

    /// Rebuild codemode with `codemode` without touching MCP connections.
    async fn rebuild_codemode(&mut self, codemode: Option<&[String]>) -> Result<(), String> {
        let snapshot = self.tools.disable_codemode();
        if let Some(names) = codemode
            && let Err(error) = self.tools.enable_codemode(names)
        {
            self.tools.restore_codemode(snapshot);
            return Err(format!(
                "codemode reload failed, keeping previous tools: {error}"
            ));
        }
        Ok(())
    }

    /// Reconnect MCP servers whose transport died during the session before
    /// the next model request, so the model does not keep hitting permanent
    /// "unavailable" errors. Optional servers that failed at startup are not
    /// retried here, only on `/reload`. Each server gets
    /// [`MAX_AUTOMATIC_MCP_RECONNECTS`] attempts, spaced by
    /// [`MCP_RECONNECT_BACKOFF`] measured from the end of the previous attempt
    /// and cancelled with the turn. Once the budget is spent the server is
    /// left alone until `/reload` (or a config change) resets it.
    pub(crate) async fn reconnect_dead_mcp(
        &mut self,
        events: &mpsc::UnboundedSender<AgentEvent>,
        cancel: &CancellationToken,
    ) {
        let unhealthy: Vec<String> = self
            .unhealthy_mcp_servers(false)
            .into_iter()
            .filter(|name| self.attempts_for(name) < MAX_AUTOMATIC_MCP_RECONNECTS)
            .collect();
        if unhealthy.is_empty() {
            return;
        }
        if let Some(after) = self.mcp_reconnect_after
            && Instant::now() < after
        {
            return;
        }
        let result = tokio::select! {
            biased;
            _ = cancel.cancelled() => return,
            result = self.reconnect_mcp_servers(&unhealthy) => result,
        };
        let still_down: Vec<mcp::McpServerFailure> = match result {
            Ok(reconnect) => {
                for name in &reconnect.recovered {
                    self.mcp_reconnect_attempts.remove(name);
                }
                if !reconnect.recovered.is_empty() {
                    let names = reconnect.recovered.join("`, `");
                    send(
                        events,
                        AgentEvent::Notice(format!(
                            "MCP server(s) `{names}` reconnected after a dropped connection"
                        )),
                    );
                    self.push_ephemeral_note(format!(
                        "MCP server(s) `{names}` dropped and were reconnected; their tools work again."
                    ));
                }
                reconnect.still_down
            }
            Err(error) => {
                send(
                    events,
                    AgentEvent::Notice(self.secret_masker.mask_text(&error)),
                );
                // Every retried server failed to connect; record the attempt
                // against each so the budget still runs out.
                unhealthy
                    .iter()
                    .map(|name| mcp::McpServerFailure {
                        name: name.clone(),
                        message: error.clone(),
                    })
                    .collect()
            }
        };
        let mut backoff = false;
        for failure in &still_down {
            let attempts = self
                .mcp_reconnect_attempts
                .entry(failure.name.clone())
                .or_insert(0);
            *attempts = attempts.saturating_add(1);
            if *attempts >= MAX_AUTOMATIC_MCP_RECONNECTS {
                send(
                    events,
                    AgentEvent::Notice(format!(
                        "MCP server `{}` is still unavailable after {MAX_AUTOMATIC_MCP_RECONNECTS} \
                         automatic reconnects; run /reload to retry",
                        failure.name
                    )),
                );
            } else {
                backoff = true;
                // Notify only when the set of failures or their messages
                // changed; a server that stays down across backoff windows
                // must not repeat the same notice every attempt.
                if !self.mcp_failure_notices.contains(failure) {
                    send(
                        events,
                        AgentEvent::Notice(format!(
                            "MCP server `{}` is still unavailable: {}",
                            failure.name,
                            self.secret_masker.mask_text(&failure.message)
                        )),
                    );
                }
            }
        }
        self.mcp_failure_notices = still_down;
        self.mcp_reconnect_after = backoff.then(|| Instant::now() + MCP_RECONNECT_BACKOFF);
    }

    fn attempts_for(&self, name: &str) -> u32 {
        self.mcp_reconnect_attempts.get(name).copied().unwrap_or(0)
    }
}

fn swap_runtime(slot: &McpSlot, new: Option<mcp::McpRuntime>) -> Option<mcp::McpRuntime> {
    match slot.lock() {
        Ok(mut guard) => std::mem::replace(&mut *guard, new),
        Err(poisoned) => std::mem::replace(&mut poisoned.into_inner(), new),
    }
}

async fn shutdown_runtime(runtime: Option<mcp::McpRuntime>) {
    if let Some(runtime) = runtime {
        runtime.shutdown().await;
    }
}

/// `MCP: +docs (cmd), -safari` style line, or a plain reconnect line when only
/// settings of existing servers changed.
///
/// Each added server is shown with what it will run or contact. A reload can
/// follow an edit the user did not make (the model can write a trusted
/// workspace config), so the notice must not hide the command being started.
pub(super) fn mcp_summary(
    before: &[mcp::McpServerConfig],
    after: &[mcp::McpServerConfig],
    mask: &dyn Fn(&str) -> String,
) -> String {
    let known = |servers: &[mcp::McpServerConfig], name: &str| {
        servers.iter().any(|server| server.name == name)
    };
    let mut changes: Vec<String> = after
        .iter()
        .filter(|server| !known(before, &server.name))
        .map(|server| format!("+{} ({})", server.name, server.describe_with(mask)))
        .chain(
            before
                .iter()
                .filter(|server| !known(after, &server.name))
                .map(|server| format!("-{}", server.name)),
        )
        .collect();
    if changes.is_empty() {
        changes.push("settings changed".into());
    }
    format!(
        "MCP servers reconnected ({} running): {}",
        after.len(),
        changes.join(", ")
    )
}
