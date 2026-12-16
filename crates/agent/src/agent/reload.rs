//! The externally sourced half of `/reload`: MCP servers, codemode, skills and
//! project context. Provider, model and reasoning are applied by
//! `handle_reload_boundary`.

use super::{Agent, AgentEvent, McpSlot, commands::ReloadSettings, send};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Minimum spacing between automatic MCP reconnects while the runtime still
/// has dead servers, so one unreachable server cannot stall every model
/// request.
const MCP_RECONNECT_BACKOFF: Duration = Duration::from_secs(15);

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
    /// When the server settings are unchanged, dead or startup-failed servers
    /// are reconnected instead: `/reload` re-resolves the same config from
    /// disk, so without this it would be a no-op after a mid-session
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
            let unhealthy = self.unhealthy_mcp_servers(true);
            if !unhealthy.is_empty() {
                self.reconnect_mcp_servers(&unhealthy, notes).await?;
                self.mcp_reconnect_after = None;
            }
            if codemode_changed {
                self.rebuild_codemode(codemode).await?;
            }
            return Ok(());
        }

        let selection = codemode.map(ToOwned::to_owned);
        let snapshot = self.tools.disable_codemode();
        // An empty server list disconnects everything without starting a
        // runtime at all.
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
        if let Err(error) = self.swap_in_runtime(new_runtime, snapshot, selection).await {
            return Err(format!(
                "MCP reload failed, keeping previous servers: {error}"
            ));
        }
        let before = std::mem::replace(&mut self.mcp_configs, servers.to_vec());
        self.mcp_reconnect_after = None;
        notes.insert(
            0,
            mcp_summary(&before, servers, &|text| self.secret_masker.mask_text(text)),
        );
        Ok(())
    }

    /// Names of servers that need a new connection under the running config.
    pub(super) fn unhealthy_mcp_servers(&self, include_startup_failures: bool) -> Vec<String> {
        let runtime = self
            .mcp
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        runtime
            .as_ref()
            .map(|runtime| runtime.unhealthy_servers(include_startup_failures))
            .unwrap_or_default()
    }

    /// Reconnect only the named servers and splice them into the running
    /// runtime. Healthy servers keep their connections (and, for stdio, their
    /// processes and state).
    async fn reconnect_mcp_servers(
        &mut self,
        names: &[String],
        notes: &mut Vec<String>,
    ) -> Result<(), String> {
        let selected: Vec<mcp::McpServerConfig> = self
            .mcp_configs
            .iter()
            .filter(|server| names.contains(&server.name))
            .cloned()
            .collect();
        if selected.is_empty() {
            return Ok(());
        }
        let mut replacement =
            mcp::McpRuntime::connect(&selected, self.tools.workspace_root(), self.cancel.clone())
                .await
                .map_err(|error| {
                    format!("MCP reconnect failed, keeping previous servers: {error}")
                })?;
        replacement.mask_diagnostics(|text| self.secret_masker.mask_text(text));
        for failure in replacement.failures() {
            notes.push(format!(
                "MCP server `{}` is still unavailable: {}",
                failure.name, failure.message
            ));
        }

        let selection = self.tools.codemode_selection().map(ToOwned::to_owned);
        let snapshot = self.tools.disable_codemode();
        self.tools.remove_mcp_tools();
        let mut displaced = None;
        let register_result = {
            let mut guard = self
                .mcp
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(runtime) = guard.as_mut() {
                displaced = Some(runtime.merge(replacement));
            } else {
                *guard = Some(replacement);
            }
            guard
                .as_ref()
                .expect("runtime present after merge")
                .register_into(&mut self.tools)
        };
        if let Err(error) = register_result {
            self.restore_displaced(displaced).await;
            self.rollback_mcp(snapshot);
            return Err(format!(
                "MCP reconnect failed, keeping previous tools: {error}"
            ));
        }
        if let Some(selection) = selection
            && let Err(error) = self.tools.enable_codemode(&selection)
        {
            self.restore_displaced(displaced).await;
            self.rollback_mcp(snapshot);
            return Err(format!(
                "MCP reconnect failed, keeping previous tools: {error}"
            ));
        }
        shutdown_runtime(displaced).await;
        Ok(())
    }

    /// Undo a [`mcp::McpRuntime::merge`]: put the displaced connections back
    /// into the slot and shut down the connections that replaced them.
    async fn restore_displaced(&mut self, displaced: Option<mcp::McpRuntime>) {
        let Some(displaced) = displaced else {
            return;
        };
        let replaced = {
            let mut guard = self
                .mcp
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match guard.as_mut() {
                Some(runtime) => runtime.merge(displaced),
                None => displaced,
            }
        };
        shutdown_runtime(Some(replaced)).await;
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
            self.rollback_mcp(snapshot);
            shutdown_runtime(new_runtime).await;
            return Err(error.to_string());
        }
        if let Some(selection) = selection
            && let Err(error) = self.tools.enable_codemode(&selection)
        {
            self.rollback_mcp(snapshot);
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
    /// retried here, only on `/reload`. While a reconnect fails, retries are
    /// spaced by [`MCP_RECONNECT_BACKOFF`] and cancelled with the turn.
    pub(crate) async fn reconnect_dead_mcp(
        &mut self,
        events: &mpsc::UnboundedSender<AgentEvent>,
        cancel: &CancellationToken,
    ) {
        let unhealthy = self.unhealthy_mcp_servers(false);
        if unhealthy.is_empty() {
            return;
        }
        if let Some(after) = self.mcp_reconnect_after
            && Instant::now() < after
        {
            return;
        }
        self.mcp_reconnect_after = Some(Instant::now() + MCP_RECONNECT_BACKOFF);
        let mut notes = Vec::new();
        let result = tokio::select! {
            biased;
            _ = cancel.cancelled() => return,
            result = self.reconnect_mcp_servers(&unhealthy, &mut notes) => result,
        };
        match result {
            Ok(()) if notes.is_empty() => {
                let names = unhealthy.join("`, `");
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
            Ok(()) => send(
                events,
                AgentEvent::Notice(self.secret_masker.mask_text(&notes.join("; "))),
            ),
            Err(error) => send(
                events,
                AgentEvent::Notice(self.secret_masker.mask_text(&error)),
            ),
        }
    }

    /// Put the previous runtime's tools and codemode back after a failed swap.
    fn rollback_mcp(&mut self, snapshot: tools::CodemodeSnapshot) {
        self.tools.remove_mcp_tools();
        let guard = self
            .mcp
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(old) = guard.as_ref() {
            let _ = old.register_into(&mut self.tools);
        }
        drop(guard);
        self.tools.restore_codemode(snapshot);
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
