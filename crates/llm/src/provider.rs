use crate::retry::with_retry;
use crate::{
    CompletionRequest, LlmError, ModelInfo, ReasoningEffort, StreamEvent, SubscriptionUsage,
};
use futures_core::Stream;
use futures_util::StreamExt;
use std::borrow::Cow;
use std::pin::Pin;
use std::sync::Arc;

pub type EventStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, LlmError>> + Send>>;
pub type RetryCallback = Arc<dyn for<'a> Fn(u32, &'a LlmError) + Send + Sync>;

/// Attach the active provider credential to an event stream's error boundary.
///
/// SSE parsing happens after a dialect's request method has returned, so
/// redacting only the `Result<EventStream, LlmError>` from that method leaves
/// provider-supplied error payloads exposed.  Every dialect driver uses this
/// adapter before returning its stream; it preserves the original error
/// variants and therefore does not affect retry classification.
pub(crate) fn redact_stream(stream: EventStream, secret: &str) -> EventStream {
    let secret = secret.to_owned();
    Box::pin(stream.map(move |item| item.map_err(|error| error.redacted(&secret))))
}

/// `req` with its reasoning fitted to the levels the model offers (see
/// [`crate::ReasoningPolicy::fit`]). Borrowed when nothing changes, which is
/// the common case, so the history is only cloned for a snapped level.
pub(crate) fn fit_reasoning<'a>(
    req: &'a CompletionRequest,
    supported: Option<&[ReasoningEffort]>,
) -> Cow<'a, CompletionRequest> {
    let fitted = req.reasoning.fit(supported);
    if fitted == req.reasoning {
        Cow::Borrowed(req)
    } else {
        let mut owned = req.clone();
        owned.reasoning = fitted;
        Cow::Owned(owned)
    }
}

#[async_trait::async_trait]
pub trait Provider: Send + Sync {
    /// Provider identifier used in sessions and logs.  Returns `&str` (rather
    /// than `&'static str`) so dynamically constructed providers (e.g. GitHub
    /// Copilot with a runtime-derived name) can return a stored `String`
    /// reference instead of leaking or registering statics.
    fn name(&self) -> &str;

    /// Perform a single request and return its event stream.  Implementations
    /// do not back off and retry transient failures: callers that want that
    /// use [`Provider::stream_with_retry`], which wraps this method, so the
    /// retry policy stays in one place for every provider.  (A provider may
    /// still repeat a request once after refreshing a rejected credential.)
    async fn stream(&self, req: &CompletionRequest) -> Result<EventStream, LlmError>;

    async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError>;

    /// A context window to plan against when the model catalogue cannot
    /// supply one (the request failed, or the model is not listed). Only
    /// providers with user-supplied knowledge, such as a local server whose
    /// `/models` reports no lengths, return `Some`.
    fn context_window_hint(&self) -> Option<u64> {
        None
    }

    /// Whether `model` accepts image input. Defaults to `false` so an
    /// unknown model is treated as text-only and never receives an image it
    /// would reject; providers with knowledge of their models override it.
    fn supports_images(&self, _model: &str) -> bool {
        false
    }

    /// Reasoning effort levels `model` offers, weakest first, so frontends
    /// can show the model's real choices. `None` means unknown: every level
    /// is offered and passed through. An empty list means the model has no
    /// adjustable effort. Providers fit requests to this list, so an
    /// inherited level the model lacks snaps to the nearest offered one.
    fn reasoning_efforts(&self, _model: &str) -> Option<Vec<ReasoningEffort>> {
        None
    }

    /// The provider this one decorates, when it is a pure wrapper (for
    /// example secret masking). Lets a host replace a decorator instead of
    /// stacking a second one on top of it.
    ///
    /// Callers such as `agent::secrets::mask_provider` discard the layer that
    /// returns `Some` and re-wrap its inner provider, so only decorators that
    /// are safe to drop and rebuild should implement this. Behavioral
    /// wrappers (retries, logging, rate limiting) must keep the default
    /// `None`, or re-masking would silently remove them.
    fn wrapped_provider(&self) -> Option<Arc<dyn Provider>> {
        None
    }

    /// Fetch the current subscription allowance, when this provider has a
    /// usage endpoint. Providers without subscription allowances return `None`.
    async fn subscription_usage(&self) -> Result<Option<SubscriptionUsage>, LlmError> {
        Ok(None)
    }

    /// Run [`Provider::stream`] with retry, notifying `on_retry` before each
    /// repeated attempt so the agent loop can surface the failure in the UI.
    async fn stream_with_retry(
        &self,
        req: &CompletionRequest,
        on_retry: RetryCallback,
    ) -> Result<EventStream, LlmError> {
        let callback = on_retry.clone();
        let provider = self.name().to_owned();
        with_retry(
            || async { self.stream(req).await },
            move |attempt, error| {
                tracing::warn!(provider = %provider, attempt, error = %error, "retrying provider request");
                callback(attempt, error);
            },
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::stream;

    #[tokio::test]
    async fn late_stream_errors_are_redacted_without_changing_the_variant() {
        let secret = "late-stream-sentinel-token";
        let raw: EventStream = Box::pin(stream::iter([Err(LlmError::Stream(format!(
            "provider echoed {secret}",
        )))]));
        let mut stream = redact_stream(raw, secret);
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(matches!(error, LlmError::Stream(_)));
        assert!(!error.to_string().contains(secret));
        assert!(error.to_string().contains("[redacted]"));
    }
}
