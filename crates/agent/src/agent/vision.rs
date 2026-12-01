//! Routing for images attached to a prompt.
//!
//! An image is sent natively when the active model reads images. Otherwise a
//! configured vision model describes it once and the description travels with
//! the image, so text-only models still get the content. With neither, the
//! prompt is rejected before anything is persisted.

use super::{Agent, AgentEvent, TurnError, send};
use crate::images::PromptImages;
use futures_util::stream::StreamExt;
use llm::{CompletionRequest, Content, ImageData, Message, Provider, RetryCallback, StreamEvent};
use std::fmt;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Model that describes images for text-only models, as `[provider:]model`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionTarget {
    /// Provider name; `None` keeps the active provider.
    pub provider: Option<String>,
    /// Vision-capable model id.
    pub model: String,
}

impl fmt::Display for VisionTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.provider {
            Some(provider) => write!(formatter, "{provider}:{}", self.model),
            None => formatter.write_str(&self.model),
        }
    }
}

const DESCRIBE_SYSTEM: &str = "You describe images for a coding assistant that cannot see them. \
Be exact and complete: transcribe all visible text verbatim (error messages, code, \
terminal output, UI labels), and describe layout, UI state, diagrams, and anything \
relevant to the user's request. Do not speculate beyond what is visible.";

/// Cap on a stored description so one image cannot flood the context.
const MAX_DESCRIPTION_BYTES: usize = 16 * 1024;

impl Agent {
    /// Attach the model that describes images for text-only models.
    pub fn with_vision_target(mut self, target: Option<VisionTarget>) -> Self {
        self.vision = target;
        self
    }

    /// Turn the images found in a prompt into message content, or explain
    /// why the prompt cannot be sent. `Ok(None)` means the prompt was
    /// rejected and the error has already been reported.
    pub(crate) async fn attach_prompt_images(
        &self,
        prompt: &str,
        found: PromptImages,
        events: &mpsc::UnboundedSender<AgentEvent>,
        cancel: &CancellationToken,
    ) -> Result<Option<Vec<Content>>, TurnError> {
        for warning in &found.warnings {
            send(events, AgentEvent::Notice(warning.clone()));
        }
        if found.images.is_empty() {
            return Ok(Some(Vec::new()));
        }
        if self.provider.supports_images(&self.model) {
            return Ok(Some(found.images.into_iter().map(Content::Image).collect()));
        }
        let Some(target) = self.vision.clone() else {
            send(
                events,
                AgentEvent::Error(format!(
                    "`{}` cannot read images and no vision model is configured; \
                     set [vision].model in config.toml or switch to an image-capable model",
                    self.model
                )),
            );
            return Ok(None);
        };
        let provider = match self.vision_provider(&target) {
            Ok(provider) => provider,
            Err(message) => {
                send(events, AgentEvent::Error(message));
                return Ok(None);
            }
        };
        if !provider.supports_images(&target.model) {
            send(
                events,
                AgentEvent::Error(format!(
                    "vision model `{target}` does not accept images; \
                     mark the provider with images = true or pick another model"
                )),
            );
            return Ok(None);
        }
        send(
            events,
            AgentEvent::Notice(format!(
                "describing {} image(s) with {target}",
                found.images.len()
            )),
        );
        let mut content = Vec::new();
        for (image, path) in found.images.into_iter().zip(&found.paths) {
            match describe_image(provider.clone(), &target.model, prompt, &image, cancel).await {
                Ok(description) => content.push(Content::Image(ImageData {
                    description: Some(self.secret_masker.mask_text(&description)),
                    ..image
                })),
                Err(_) if cancel.is_cancelled() => {
                    return if self.cancel.is_cancelled() {
                        Err(TurnError::Shutdown)
                    } else {
                        Ok(None)
                    };
                }
                Err(error) => {
                    send(
                        events,
                        AgentEvent::Error(format!("could not describe {path}: {error}")),
                    );
                    return Ok(None);
                }
            }
        }
        Ok(Some(content))
    }

    fn vision_provider(&self, target: &VisionTarget) -> Result<Arc<dyn Provider>, String> {
        match &target.provider {
            Some(name) if !name.eq_ignore_ascii_case(self.provider.name()) => {
                let factory = self.provider_factory.as_ref().ok_or(
                    "provider switching is unavailable, so the vision model cannot be used",
                )?;
                factory(name).map_err(|error| error.to_string())
            }
            _ => Ok(self.provider.clone()),
        }
    }
}

/// Ask the vision model for a description of one image, using the user's
/// prompt as context so the description focuses on what they care about.
async fn describe_image(
    provider: Arc<dyn Provider>,
    model: &str,
    prompt: &str,
    image: &ImageData,
    cancel: &CancellationToken,
) -> Result<String, String> {
    let request = |reasoning: llm::ReasoningPolicy, max_tokens: u32| CompletionRequest {
        model: model.to_owned(),
        system: Some(DESCRIBE_SYSTEM.to_owned()),
        messages: vec![Message {
            role: llm::Role::User,
            content: vec![
                Content::Text(format!(
                    "The user's request, for context:\n{prompt}\n\nDescribe the attached image."
                )),
                Content::Image(ImageData {
                    description: None,
                    ..image.clone()
                }),
            ],
        }],
        tools: Vec::new(),
        max_tokens: Some(max_tokens),
        temperature: None,
        reasoning,
        session_id: None,
        reasoning_summary: llm::ReasoningSummary::None,
    };
    let on_retry: RetryCallback = Arc::new(|_, _| {});
    // Prefer no reasoning, which is cheapest. Some models (adaptive-thinking
    // Claude models) reject `Off`, so a failed open is retried once with the
    // lowest effort, leaving room in the budget for the thinking tokens.
    let mut stream = None;
    let mut last_error = String::new();
    for (reasoning, max_tokens) in [
        (llm::ReasoningPolicy::Off, 2048),
        (
            llm::ReasoningPolicy::Effort(llm::ReasoningEffort::Minimal),
            4096,
        ),
    ] {
        let request = request(reasoning, max_tokens);
        let opened = tokio::select! {
            _ = cancel.cancelled() => return Err("cancelled".into()),
            result = provider.stream_with_retry(&request, on_retry.clone()) => result,
        };
        match opened {
            Ok(opened) => {
                stream = Some(opened);
                break;
            }
            Err(error) => last_error = error.to_string(),
        }
    }
    let Some(mut stream) = stream else {
        return Err(last_error);
    };
    let mut text = String::new();
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return Err("cancelled".into()),
            next = stream.next() => match next {
                Some(Ok(StreamEvent::TextDelta(delta))) => {
                    if text.len() < MAX_DESCRIPTION_BYTES {
                        text.push_str(&delta);
                    }
                }
                Some(Ok(StreamEvent::Done { .. })) | None => break,
                Some(Ok(_)) => {}
                Some(Err(error)) => return Err(error.to_string()),
            },
        }
    }
    let text = llm::truncate_utf8_prefix(&text, MAX_DESCRIPTION_BYTES)
        .trim()
        .to_owned();
    if text.is_empty() {
        return Err("the vision model returned no description".into());
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::InputMessage;
    use futures_util::stream;
    use llm::{EventStream, LlmError, ModelInfo};
    use std::sync::Mutex;
    use tools::ToolRegistry;

    /// Records every request; only the model named `seeing` reads images.
    struct Recorder {
        seeing: &'static str,
        requests: Mutex<Vec<CompletionRequest>>,
    }

    #[async_trait::async_trait]
    impl Provider for Recorder {
        fn name(&self) -> &str {
            "rec"
        }
        fn supports_images(&self, model: &str) -> bool {
            model == self.seeing
        }
        async fn stream(&self, request: &CompletionRequest) -> Result<EventStream, LlmError> {
            self.requests.lock().unwrap().push(request.clone());
            let text = if request.system.as_deref() == Some(DESCRIBE_SYSTEM) {
                "a red button"
            } else {
                "ok"
            };
            Ok(Box::pin(stream::iter(vec![
                Ok(StreamEvent::TextDelta(text.into())),
                Ok(StreamEvent::Done {
                    usage: None,
                    stop_reason: None,
                }),
            ])))
        }
        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    async fn run(
        model: &str,
        vision: Option<VisionTarget>,
    ) -> (Vec<AgentEvent>, Vec<CompletionRequest>) {
        let dir = tempfile::tempdir().unwrap();
        let mut png = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(4, 4)
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let path = dir.path().join("shot.png");
        std::fs::write(&path, png.into_inner()).unwrap();
        let provider = Arc::new(Recorder {
            seeing: "vision",
            requests: Mutex::new(Vec::new()),
        });
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message(format!("what is {}", path.display())))
            .unwrap();
        drop(input_tx);
        Agent::new(
            provider.clone(),
            ToolRegistry::empty(),
            model,
            CancellationToken::new(),
        )
        .with_vision_target(vision)
        .run(input_rx, event_tx)
        .await;
        let mut events = Vec::new();
        while let Ok(event) = event_rx.try_recv() {
            events.push(event);
        }
        let requests = provider.requests.lock().unwrap().clone();
        (events, requests)
    }

    #[tokio::test]
    async fn image_capable_model_receives_the_image() {
        let (_, requests) = run("vision", None).await;
        assert_eq!(requests.len(), 1);
        assert!(requests[0].messages[0].content.iter().any(
            |content| matches!(content, Content::Image(image) if image.description.is_none())
        ));
    }

    #[tokio::test]
    async fn text_only_model_without_vision_rejects_the_prompt() {
        let (events, requests) = run("text", None).await;
        assert!(requests.is_empty());
        assert!(events.iter().any(
            |event| matches!(event, AgentEvent::Error(message) if message.contains("[vision].model"))
        ));
    }

    #[tokio::test]
    async fn vision_model_describes_for_a_text_only_model() {
        let target = VisionTarget {
            provider: None,
            model: "vision".into(),
        };
        let (_, requests) = run("text", Some(target)).await;
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].model, "vision");
        // The main request carries text only: the description replaces the image.
        assert_eq!(requests[1].model, "text");
        let texts: Vec<_> = requests[1].messages[0]
            .content
            .iter()
            .map(|content| match content {
                Content::Text(text) => text.as_str(),
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert!(texts.iter().any(|text| text.contains("a red button")));
    }
    /// Rejects `ReasoningPolicy::Off` like an adaptive-thinking model.
    struct RejectsOff(Mutex<Vec<llm::ReasoningPolicy>>);

    #[async_trait::async_trait]
    impl Provider for RejectsOff {
        fn name(&self) -> &str {
            "adaptive"
        }
        fn supports_images(&self, _model: &str) -> bool {
            true
        }
        async fn stream(&self, request: &CompletionRequest) -> Result<EventStream, LlmError> {
            self.0.lock().unwrap().push(request.reasoning);
            if request.reasoning == llm::ReasoningPolicy::Off {
                return Err(LlmError::Parse("Off is unsupported".into()));
            }
            Ok(Box::pin(stream::iter(vec![
                Ok(StreamEvent::TextDelta("a chart".into())),
                Ok(StreamEvent::Done {
                    usage: None,
                    stop_reason: None,
                }),
            ])))
        }
        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    #[tokio::test]
    async fn description_retries_when_a_model_rejects_reasoning_off() {
        let provider = Arc::new(RejectsOff(Mutex::new(Vec::new())));
        let image = ImageData {
            media_type: "image/png".into(),
            data: "AAAA".into(),
            description: None,
        };
        let text = describe_image(
            provider.clone(),
            "m",
            "what is this",
            &image,
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(text, "a chart");
        assert_eq!(
            *provider.0.lock().unwrap(),
            [
                llm::ReasoningPolicy::Off,
                llm::ReasoningPolicy::Effort(llm::ReasoningEffort::Minimal)
            ]
        );
    }
}
