//! Request and response types, normalised across providers.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tools::{Tool, ToolCall, ToolChoice};
use crate::usage::{CostEstimate, TokenUsage};

/// Role of a [`Message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// End user.
    User,
    /// The model.
    Assistant,
    /// System / developer instruction.
    System,
    /// A tool result fed back to the model.
    Tool,
}

/// The content of a [`Message`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    /// Plain text.
    Text(String),
    /// A sequence of typed parts.
    Parts(Vec<ContentPart>),
    /// A tool call requested by the assistant.
    ToolUse {
        /// Tool call id.
        id: String,
        /// Tool name.
        name: String,
        /// Tool input.
        input: Value,
    },
    /// A tool result fed back to the model.
    ToolResult {
        /// Id of the originating tool call.
        tool_use_id: String,
        /// Result content.
        content: String,
    },
}

impl MessageContent {
    /// Extract plain text if this content is (or contains) text.
    pub fn as_text(&self) -> Option<String> {
        match self {
            MessageContent::Text(t) => Some(t.clone()),
            MessageContent::Parts(parts) => {
                let joined: String = parts
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::Text { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("");
                if joined.is_empty() { None } else { Some(joined) }
            }
            _ => None,
        }
    }
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        MessageContent::Text(s)
    }
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        MessageContent::Text(s.to_string())
    }
}

/// A typed part of multi-part message content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    /// Text part.
    Text {
        /// The text.
        text: String,
    },
    /// Image part referenced by URL.
    ImageUrl {
        /// Image URL.
        url: String,
    },
}

/// A single conversational message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    /// Who authored the message.
    pub role: Role,
    /// Message content.
    pub content: MessageContent,
}

impl Message {
    /// A user message.
    pub fn user(content: impl Into<MessageContent>) -> Self {
        Self { role: Role::User, content: content.into() }
    }

    /// An assistant message.
    pub fn assistant(content: impl Into<MessageContent>) -> Self {
        Self { role: Role::Assistant, content: content.into() }
    }

    /// A system message.
    pub fn system(content: impl Into<MessageContent>) -> Self {
        Self { role: Role::System, content: content.into() }
    }

    /// A tool result message.
    pub fn tool_result(tool_use_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: MessageContent::ToolResult {
                tool_use_id: tool_use_id.into(),
                content: content.into(),
            },
        }
    }
}

/// Why the model stopped generating.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Completed naturally.
    Stop,
    /// Hit the `max_tokens` limit.
    MaxTokens,
    /// Stopped to call a tool.
    ToolUse,
    /// Stopped by a content filter.
    ContentFilter,
    /// Provider-specific reason.
    Other(String),
}

/// A single-shot or streaming chat completion request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatRequest {
    /// Conversation messages.
    pub messages: Vec<Message>,
    /// Overrides the provider's default model when set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Maximum tokens to generate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Sampling temperature.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Stop sequences.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    /// Tools the model may call.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    /// Tool selection strategy.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// System prompt, normalised across providers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
}

impl ChatRequest {
    /// Start building a request.
    pub fn builder() -> ChatRequestBuilder {
        ChatRequestBuilder::default()
    }
}

/// Ergonomic builder for [`ChatRequest`].
#[derive(Debug, Default, Clone)]
pub struct ChatRequestBuilder {
    req: ChatRequest,
}

impl ChatRequestBuilder {
    /// Append a user message.
    pub fn user(mut self, content: impl Into<MessageContent>) -> Self {
        self.req.messages.push(Message::user(content));
        self
    }

    /// Append an assistant message.
    pub fn assistant(mut self, content: impl Into<MessageContent>) -> Self {
        self.req.messages.push(Message::assistant(content));
        self
    }

    /// Append an arbitrary message.
    pub fn message(mut self, message: Message) -> Self {
        self.req.messages.push(message);
        self
    }

    /// Set the system prompt.
    pub fn system(mut self, content: impl Into<String>) -> Self {
        self.req.system = Some(content.into());
        self
    }

    /// Override the model.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.req.model = Some(model.into());
        self
    }

    /// Set the max output tokens.
    pub fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.req.max_tokens = Some(max_tokens);
        self
    }

    /// Set the sampling temperature.
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.req.temperature = Some(temperature);
        self
    }

    /// Set stop sequences.
    pub fn stop(mut self, stop: Vec<String>) -> Self {
        self.req.stop = Some(stop);
        self
    }

    /// Set the tools.
    pub fn tools(mut self, tools: Vec<Tool>) -> Self {
        self.req.tools = Some(tools);
        self
    }

    /// Add a single tool.
    pub fn tool(mut self, tool: Tool) -> Self {
        self.req.tools.get_or_insert_with(Vec::new).push(tool);
        self
    }

    /// Set the tool choice.
    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.req.tool_choice = Some(choice);
        self
    }

    /// Finish building.
    pub fn build(self) -> ChatRequest {
        self.req
    }
}

/// A completed chat response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    /// Provider-assigned response id.
    pub id: String,
    /// Provider name ("openai" | "anthropic" | "ollama").
    pub provider: String,
    /// Model that produced the response.
    pub model: String,
    /// The assistant message.
    pub message: Message,
    /// Why generation stopped.
    pub finish_reason: FinishReason,
    /// Any tool calls the model requested.
    #[serde(default)]
    pub tool_calls: Vec<ToolCall>,
    /// Token usage.
    pub usage: TokenUsage,
    /// Cost, if pricing was known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<CostEstimate>,
    /// End-to-end latency in milliseconds.
    pub latency_ms: u64,
}

impl ChatResponse {
    /// Convenience accessor for the response text, if any.
    pub fn text(&self) -> Option<String> {
        self.message.content.as_text()
    }
}

/// An embeddings request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EmbedRequest {
    /// Inputs to embed.
    pub input: Vec<String>,
    /// Overrides the provider's default embedding model when set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

impl EmbedRequest {
    /// Build a request from a list of inputs.
    pub fn new(input: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self { input: input.into_iter().map(Into::into).collect(), model: None }
    }

    /// Override the embedding model.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }
}

/// An embeddings response, one vector per input.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedResponse {
    /// Provider name.
    pub provider: String,
    /// Embedding model used.
    pub model: String,
    /// One embedding vector per input, in order.
    pub embeddings: Vec<Vec<f32>>,
    /// Token usage.
    pub usage: TokenUsage,
}
