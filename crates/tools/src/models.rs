//! The `models` tool: shows which providers and models subagents can use,
//! and how a model request would resolve.
//!
//! Like `subagent`, this module only defines the tool surface. Provider
//! availability, catalogues, and resolution live behind [`ModelCatalog`],
//! which the agent crate implements, so this crate never builds providers.

use super::{Concurrency, Tool, ToolOutput, ToolPrompt, ToolSpec};
use async_trait::async_trait;
use llm::ToolDefinition;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Name under which the models tool registers.
pub const MODELS_TOOL_NAME: &str = "models";

/// Lists reachable providers and resolves model requests. Implemented by the
/// agent crate.
#[async_trait]
pub trait ModelCatalog: Send + Sync {
    /// Describe what subagents can run on. With `query`, report how that
    /// `[<provider>:]<model>` request resolves (or why it is ambiguous or
    /// unknown); otherwise list the models of `provider`, or of every
    /// reachable provider when it is `None`. Returns model-facing text, or a
    /// human-readable error.
    async fn describe(
        &self,
        provider: Option<&str>,
        query: Option<&str>,
        cancel: CancellationToken,
    ) -> Result<String, String>;
}

/// The `models` tool. Read-only: it only reads catalogues.
pub struct ModelsTool {
    catalog: Arc<dyn ModelCatalog>,
}

impl ModelsTool {
    pub fn new(catalog: Arc<dyn ModelCatalog>) -> Self {
        Self { catalog }
    }
}

/// Optional non-blank string argument; anything else is a validation error.
fn optional_string<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) if raw.trim().is_empty() => Ok(None),
        Some(Value::String(raw)) => Ok(Some(raw.trim())),
        Some(_) => Err(format!("`{key}` must be a string")),
    }
}

#[async_trait]
impl Tool for ModelsTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            definition: ToolDefinition {
                name: MODELS_TOOL_NAME.to_owned(),
                description: "List the providers and models available to subagents, or check \
                              how a model request resolves before delegating to it. A family \
                              name such as \"opus\" resolves to its newest version."
                    .to_owned(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "provider": {
                            "type": "string",
                            "description": "Only list this provider's models."
                        },
                        "query": {
                            "type": "string",
                            "description": "A model request as `[<provider>:]<model>` to resolve, e.g. \"opus\" or \"openrouter:deepseek\"."
                        }
                    },
                    "additionalProperties": false
                }),
            },
            prompt: ToolPrompt::new(
                "List subagent providers and models",
                vec![
                    "Use models when the user names a model for subagents and you are unsure it exists or which provider serves it.",
                ],
            ),
        }
    }

    fn concurrency(&self, _args: &Value) -> Concurrency {
        Concurrency::ReadOnly
    }

    async fn execute(&self, args: Value, cancel: CancellationToken) -> ToolOutput {
        let output = |content: String, is_error: bool, summary: String| ToolOutput {
            content,
            is_error,
            summary,
            images: Vec::new(),
        };
        let Some(object) = args.as_object() else {
            return output(
                "arguments must be an object".into(),
                true,
                MODELS_TOOL_NAME.into(),
            );
        };
        if let Some(unknown) = object
            .keys()
            .find(|key| !matches!(key.as_str(), "provider" | "query"))
        {
            return output(
                format!("unknown models argument `{unknown}`"),
                true,
                MODELS_TOOL_NAME.into(),
            );
        }
        let (provider, query) = match (
            optional_string(&args, "provider"),
            optional_string(&args, "query"),
        ) {
            (Ok(provider), Ok(query)) => (provider, query),
            (Err(message), _) | (_, Err(message)) => {
                return output(message, true, MODELS_TOOL_NAME.into());
            }
        };
        let summary = summary(provider, query);
        match self.catalog.describe(provider, query, cancel).await {
            Ok(content) => output(content, false, summary),
            Err(error) => output(error, true, summary),
        }
    }
}

/// Display summary shared with [`super::call_summary`].
pub(crate) fn summary(provider: Option<&str>, query: Option<&str>) -> String {
    match (provider, query) {
        (_, Some(query)) => format!("models {query}"),
        (Some(provider), None) => format!("models {provider}"),
        (None, None) => MODELS_TOOL_NAME.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct RecordingCatalog {
        calls: Mutex<Vec<(Option<String>, Option<String>)>>,
    }

    #[async_trait]
    impl ModelCatalog for RecordingCatalog {
        async fn describe(
            &self,
            provider: Option<&str>,
            query: Option<&str>,
            _cancel: CancellationToken,
        ) -> Result<String, String> {
            self.calls
                .lock()
                .unwrap()
                .push((provider.map(str::to_owned), query.map(str::to_owned)));
            match query {
                Some("missing") => Err("no model matches".into()),
                _ => Ok("listing".into()),
            }
        }
    }

    #[tokio::test]
    async fn forwards_trimmed_arguments_and_reports_errors() {
        let catalog = Arc::new(RecordingCatalog::default());
        let tool = ModelsTool::new(catalog.clone());
        let listed = tool
            .execute(
                json!({"provider": " openrouter "}),
                CancellationToken::new(),
            )
            .await;
        assert!(!listed.is_error);
        assert_eq!(listed.summary, "models openrouter");
        let missing = tool
            .execute(json!({"query": "missing"}), CancellationToken::new())
            .await;
        assert!(missing.is_error);
        assert_eq!(missing.content, "no model matches");
        tool.execute(json!({"query": ""}), CancellationToken::new())
            .await;
        assert_eq!(
            *catalog.calls.lock().unwrap(),
            [
                (Some("openrouter".into()), None),
                (None, Some("missing".into())),
                (None, None),
            ]
        );
    }

    #[tokio::test]
    async fn rejects_malformed_arguments_without_calling_the_catalog() {
        let catalog = Arc::new(RecordingCatalog::default());
        let tool = ModelsTool::new(catalog.clone());
        for args in [json!([]), json!({"query": 3}), json!({"model": "opus"})] {
            assert!(tool.execute(args, CancellationToken::new()).await.is_error);
        }
        assert!(catalog.calls.lock().unwrap().is_empty());
        assert_eq!(tool.concurrency(&json!({})), Concurrency::ReadOnly);
    }
}
