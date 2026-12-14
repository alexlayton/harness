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

    /// Turn the images found in a prompt into message content for `model`
    /// on `reader` (the model that will receive the prompt, which can differ
    /// from the active one when a prewalk cycle is about to restart), or
    /// explain why the prompt cannot be sent. `Ok(None)` means the prompt
    /// was rejected and the error has already been reported.
    pub(crate) async fn attach_prompt_images(
        &self,
        reader: &Arc<dyn Provider>,
        model: &str,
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
        if reader.supports_images(model) {
            return Ok(Some(found.images.into_iter().map(Content::Image).collect()));
        }
        let Some(target) = self.vision.clone() else {
            send(
                events,
                AgentEvent::Error(format!(
                    "`{model}` cannot read images and no vision model is configured; \
                     set [vision].model in config.toml or switch to an image-capable model"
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

    /// Describe images a tool returned when the active model cannot read
    /// them. Best effort: on any problem the images are kept undescribed and
    /// become a placeholder at request time, so a tool result never fails
    /// because of its pictures.
    pub(crate) async fn describe_tool_images(
        &self,
        context: &str,
        images: Vec<ImageData>,
        events: &mpsc::UnboundedSender<AgentEvent>,
        cancel: &CancellationToken,
    ) -> Vec<ImageData> {
        if images.is_empty() || self.provider.supports_images(&self.model) {
            return images;
        }
        let Some(target) = self.vision.clone() else {
            return images;
        };
        let provider = match self.vision_provider(&target) {
            Ok(provider) if provider.supports_images(&target.model) => provider,
            _ => return images,
        };
        send(
            events,
            AgentEvent::Notice(format!(
                "describing {} tool image(s) with {target}",
                images.len()
            )),
        );
        let mut described = Vec::with_capacity(images.len());
        for image in images {
            let text = describe_image(provider.clone(), &target.model, context, &image, cancel)
                .await
                .ok()
                .map(|text| self.secret_masker.mask_text(&text));
            described.push(ImageData {
                description: text.or(image.description.clone()),
                ..image
            });
        }
        described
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

    /// Tool that returns a tiny PNG, like a camera snapshot.
    struct Snap {
        fail: bool,
    }

    #[async_trait::async_trait]
    impl tools::Tool for Snap {
        fn spec(&self) -> tools::ToolSpec {
            tools::ToolSpec {
                definition: llm::ToolDefinition {
                    name: "snap".into(),
                    description: "take a picture".into(),
                    parameters: serde_json::json!({"type": "object"}),
                },
                prompt: tools::ToolPrompt::default(),
            }
        }

        fn concurrency(&self, _args: &serde_json::Value) -> tools::Concurrency {
            tools::Concurrency::ReadOnly
        }

        async fn execute(
            &self,
            _args: serde_json::Value,
            _cancel: CancellationToken,
        ) -> tools::ToolOutput {
            tools::ToolOutput {
                content: "took a picture".into(),
                is_error: self.fail,
                summary: "snap".into(),
                images: vec![ImageData {
                    media_type: "image/png".into(),
                    data: "AAAA".into(),
                    description: None,
                }],
            }
        }
    }

    /// Calls `snap` once, then answers; records non-description requests.
    struct ToolCaller {
        seeing: &'static str,
        main_calls: Mutex<usize>,
        requests: Mutex<Vec<CompletionRequest>>,
    }

    #[async_trait::async_trait]
    impl Provider for ToolCaller {
        fn name(&self) -> &str {
            "caller"
        }
        fn supports_images(&self, model: &str) -> bool {
            model == self.seeing
        }
        async fn stream(&self, request: &CompletionRequest) -> Result<EventStream, LlmError> {
            self.requests.lock().unwrap().push(request.clone());
            let mut events = Vec::new();
            if request.system.as_deref() == Some(DESCRIBE_SYSTEM) {
                events.push(Ok(StreamEvent::TextDelta("a desk".into())));
            } else {
                let mut calls = self.main_calls.lock().unwrap();
                *calls += 1;
                if *calls == 1 {
                    events.push(Ok(StreamEvent::ToolCallComplete(llm::ToolCall {
                        id: "t1".into(),
                        name: "snap".into(),
                        arguments: serde_json::json!({}),
                    })));
                } else {
                    events.push(Ok(StreamEvent::TextDelta("done".into())));
                }
            }
            events.push(Ok(StreamEvent::Done {
                usage: None,
                stop_reason: None,
            }));
            Ok(Box::pin(stream::iter(events)))
        }
        async fn list_models(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(Vec::new())
        }
    }

    async fn run_snap(
        model: &str,
        vision: Option<VisionTarget>,
        fail: bool,
    ) -> Vec<CompletionRequest> {
        let provider = Arc::new(ToolCaller {
            seeing: "vision",
            main_calls: Mutex::new(0),
            requests: Mutex::new(Vec::new()),
        });
        let (input_tx, input_rx) = mpsc::unbounded_channel();
        let (event_tx, _event_rx) = mpsc::unbounded_channel();
        input_tx
            .send(InputMessage::Message("what do you see".into()))
            .unwrap();
        drop(input_tx);
        Agent::new(
            provider.clone(),
            ToolRegistry::new(vec![Box::new(Snap { fail })]),
            model,
            CancellationToken::new(),
        )
        .with_vision_target(vision)
        .run(input_rx, event_tx)
        .await;
        provider.requests.lock().unwrap().clone()
    }

    fn tool_message(request: &CompletionRequest) -> &Message {
        request
            .messages
            .iter()
            .find(|message| message.role == llm::Role::Tool)
            .expect("tool message")
    }

    #[tokio::test]
    async fn tool_images_reach_an_image_capable_model() {
        let requests = run_snap("vision", None, false).await;
        let last = requests.last().unwrap();
        assert!(matches!(
            tool_message(last).content.as_slice(),
            [Content::ToolResult { .. }, Content::Image(_)]
        ));
    }

    #[tokio::test]
    async fn images_on_error_results_are_kept() {
        // A codemode snippet that fails after taking a picture still delivers it.
        let requests = run_snap("vision", None, true).await;
        let last = requests.last().unwrap();
        assert!(matches!(
            tool_message(last).content.as_slice(),
            [
                Content::ToolResult { is_error: true, .. },
                Content::Image(_)
            ]
        ));
    }

    #[tokio::test]
    async fn tool_images_become_text_for_a_text_only_model() {
        let target = VisionTarget {
            provider: None,
            model: "vision".into(),
        };
        let requests = run_snap("text", Some(target), false).await;
        let last = requests.last().unwrap();
        match tool_message(last).content.as_slice() {
            [Content::ToolResult { content, .. }] => assert!(content.contains("a desk")),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn tool_images_without_a_vision_model_leave_a_placeholder() {
        let requests = run_snap("text", None, false).await;
        match tool_message(requests.last().unwrap()).content.as_slice() {
            [Content::ToolResult { content, .. }] => assert!(content.contains("image omitted")),
            other => panic!("unexpected {other:?}"),
        }
    }
}
