llmkit-rs
0.1.0 — planned
Unified Multi-Provider LLM Client

# Problem Statement
async-openai exists, but there is no production-grade Anthropic Rust client and nothing unified across providers. llmkit-rs closes that gap: one trait, one streaming API, one Tower middleware stack — works against OpenAI, Anthropic, and local Ollama models with zero provider lock-in.


# Technology Stack
Tokio
Tower
reqwest
Serde
SSE
proc-macro

# Functional Requirements
FR-01
Multi-provider: OpenAI (GPT-4o, o1), Anthropic (Claude 3.x), Ollama (Llama/Mistral local)
FR-02
Unified async LlmProvider trait — single call site regardless of backend
FR-03
Streaming chat via Tokio async Stream (SSE parsing per provider)
FR-04
Tool/function calling with type-safe JSON Schema via schemars + derive macro
FR-05
Embeddings API normalised across all providers
FR-06
Tower RetryLayer — exponential backoff, configurable attempts
FR-07
Tower RateLimitLayer — token-bucket per provider
FR-08
CostTrackingLayer — per-request + cumulative session cost in USD
FR-09
TracingLayer — structured spans per call with latency + token counts
FR-10
Provider fallback chaining (primary → secondary on error/timeout)
FR-11
Model aliasing: "fast" → gpt-4o-mini, "smart" → claude-3-5-sonnet
FR-12
Configurable connection pooling and timeouts via reqwest


# Non-Functional Requirements
NFR
Zero unsafe code outside buffer management
NFR
Compile-time tool schema validation via proc-macro
NFR
< 1 ms per middleware layer overhead
NFR
All errors via Result<T, LlmError> — no panics
NFR
Fully async, tokio-compatible, no blocking calls


# Key Technical Challenges
⚠
Normalising provider-specific SSE formats (OpenAI vs. Anthropic differ significantly) into one unified Stream
⚠
proc-macro generating valid JSON Schema from arbitrary Rust struct field types (nested, Option, Vec)
⚠
Tower Service<Request> generic type bounds with the provider abstraction — avoiding excessive where clauses
⚠
Multi-turn tool-use loop: deciding automatic vs. manual execution and how to expose both ergonomically


Core Trait — LlmProvider
●
llmkit-core/src/provider.rs
#[async_trait]
pub trait LlmProvider: Send + Sync + 'static {
    /// Single-shot chat completion.
    async fn chat(&self, req: ChatRequest) -> LlmResult<ChatResponse>;

    /// Streaming chat via Tokio async Stream.
    async fn chat_stream(
        &self,
        req: ChatRequest,
    ) -> LlmResult<Pin<Box<dyn Stream<Item = LlmResult<StreamDelta>> + Send>>>;

    /// Generate embeddings.
    async fn embed(&self, req: EmbedRequest) -> LlmResult<EmbedResponse>;

    /// Provider name ("openai" | "anthropic" | "ollama").
    fn name(&self) -> &'static str;

    /// Active model slug.
    fn model(&self) -> &str;

    /// Pre-flight cost estimate (no network call).
    fn estimate_cost(&self, req: &ChatRequest) -> Option<CostEstimate> { None }
}
Request / Response Types
●
llmkit-core/src/types.rs
pub struct ChatRequest {
    pub messages:    Vec<Message>,
    pub model:       Option<String>,       // overrides provider default
    pub max_tokens:  Option<u32>,
    pub temperature: Option<f32>,
    pub stop:        Option<Vec<String>>,
    pub tools:       Option<Vec<Tool>>,
    pub tool_choice: Option<ToolChoice>,
    pub system:      Option<String>,       // normalised across providers
}

pub struct ChatResponse {
    pub id:           String,
    pub provider:     String,
    pub model:        String,
    pub message:      Message,
    pub finish_reason:FinishReason,
    pub tool_calls:   Vec<ToolCall>,
    pub usage:        TokenUsage,
    pub cost:         Option<CostEstimate>,
    pub latency_ms:   u64,
}

pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
    ToolUse   { id: String, name: String, input: Value },
    ToolResult { tool_use_id: String, content: String },
}

pub enum FinishReason { Stop, MaxTokens, ToolUse, ContentFilter, Other(String) }
Tool Calling — Type-Safe Schema Derive
●
llmkit-macros/src/lib.rs
// The macro generates a JSON Schema and registers the tool name/description.
#[derive(Debug, Serialize, Deserialize, ToolSchema)]
#[tool(name = "get_weather", description = "Get current weather for a city")]
pub struct GetWeatherInput {
    /// City name to look up.
    pub city: String,
    /// "celsius" or "fahrenheit".
    #[serde(default)]
    pub units: Option<String>,
}

// Execution with automatic tool loop
let response = client
    .chat(ChatRequest::builder().user("What's the weather in Karachi?").build())
    .with_tool::<GetWeatherInput>(|input| async move {
        Ok(format!("{}°C in {}", fetch_temp(&input.city).await?, input.city))
    })
    .await?;
Tower Middleware Stack Builder
●
llmkit/src/builder.rs
let client = LlmClientBuilder::new()
    .provider(AnthropicProvider::from_env().model("claude-sonnet-4-5"))
    .fallback(OpenAiProvider::from_env().model("gpt-4o-mini"))
    // Middleware: outermost applied first
    .layer(TracingLayer::new())                           // tracing spans
    .layer(CostTrackingLayer::with_budget(10.00))         // $10 session cap
    .layer(RateLimitLayer::token_bucket(60, 60_000))      // 60k tokens/min
    .layer(RetryLayer::exponential(3, Duration::from_millis(200)))
    .build()?;

let resp = client.chat(req).await?;
println!("Cost so far: ${:.4}", client.session_cost_usd());
Streaming via Tokio Stream
●
examples/streaming.rs
use futures::StreamExt;

let mut stream = client
    .chat_stream(ChatRequest::builder().user("Tell me a story").build())
    .await?;

while let Some(event) = stream.next().await {
    match event? {
        StreamDelta::Text(t)  => print!("{t}"),
        StreamDelta::ToolCall { name, input_delta, .. } => { /* accumulate */ }
        StreamDelta::Done { usage } => {
            eprintln!("\n[{} prompt / {} completion tokens]",
                usage.prompt, usage.completion);
        }
    }
}



Dependencies (Cargo.toml)
Crate	Version	Features	Purpose
tokio	1	full	Async runtime, channels, tasks
reqwest	0.12	json,stream	HTTP client for REST APIs
serde / serde_json	1	derive	Serialisation + JSON
tower	0.5	—	Middleware Service trait + layers
async-stream	0.3	—	SSE → Tokio Stream bridge
eventsource-stream	0.2	—	Server-Sent Events parsing
async-trait	0.1	—	Async methods on traits
schemars	0.8	derive	JSON Schema generation for tools
thiserror	1	—	LlmError enum derivation
tracing	0.1	—	Structured async-aware logging
proc-macro2 / syn	latest	—	ToolSchema derive procedural macro
bytes	1	—	Zero-copy buffer for streaming


WORKSPACE STRUCTURE

llmkit-rs/
├── Cargo.toml                          # workspace root
├── README.md
├── LICENSE
│
├── crates/
│   │
│   ├── llmkit-core/                    # Traits, types, errors — no I/O, no tokio dep
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── provider.rs             # LlmProvider async trait
│   │       ├── types.rs                # ChatRequest, ChatResponse, Message, Role
│   │       ├── stream.rs               # StreamDelta, streaming types
│   │       ├── tools.rs                # Tool, ToolCall, ToolChoice, ToolSchema trait
│   │       ├── error.rs                # LlmError enum
│   │       └── usage.rs                # TokenUsage, CostEstimate, per-model pricing table
│   │
│   ├── llmkit-openai/                  # OpenAI REST + SSE adapter
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── provider.rs             # OpenAiProvider — implements LlmProvider
│   │       ├── chat.rs                 # /v1/chat/completions request/response mapping
│   │       ├── stream.rs               # SSE → StreamDelta parser
│   │       ├── embed.rs                # /v1/embeddings
│   │       └── types.rs                # OpenAI-specific wire types (serde structs)
│   │
│   ├── llmkit-anthropic/               # Anthropic Messages API + SSE adapter
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── provider.rs             # AnthropicProvider — implements LlmProvider
│   │       ├── chat.rs                 # /v1/messages request/response mapping
│   │       ├── stream.rs               # SSE → StreamDelta parser (Anthropic format)
│   │       └── types.rs                # Anthropic-specific wire types
│   │
│   ├── llmkit-ollama/                  # Ollama local model adapter
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── provider.rs             # OllamaProvider — implements LlmProvider
│   │       ├── chat.rs                 # /api/chat request/response mapping
│   │       └── stream.rs               # NDJSON streaming → StreamDelta
│   │
│   ├── llmkit-tower/                   # Tower middleware layers
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── retry.rs                # RetryLayer — exponential backoff
│   │       ├── rate_limit.rs           # RateLimitLayer — token bucket
│   │       ├── cost.rs                 # CostTrackingLayer — per-request + cumulative
│   │       └── tracing.rs              # TracingLayer — spans with latency + token counts
│   │
│   ├── llmkit-macros/                  # Procedural macros
│   │   ├── Cargo.toml                  # crate-type = ["proc-macro"]
│   │   └── src/
│   │       ├── lib.rs
│   │       └── tool_schema.rs          # #[derive(ToolSchema)] — emits JSON Schema via schemars
│   │
│   └── llmkit/                         # Public-facing re-export crate (what users add to Cargo.toml)
│       ├── Cargo.toml
│       └── src/
│           ├── lib.rs                  # re-exports from all crates above
│           └── builder.rs              # LlmClientBuilder — provider + Tower layer composition
│
├── examples/
│   ├── basic_chat.rs                   # Single-shot chat, print response
│   ├── streaming.rs                    # Streaming chat, print deltas
│   ├── tool_calling.rs                 # Tool derive macro + automatic tool loop
│   ├── multi_provider.rs               # Same request sent to OpenAI + Anthropic
│   └── cost_tracking.rs                # CostTrackingLayer session budget example
│
└── tests/
    ├── openai_integration.rs           # Live API tests (requires OPENAI_API_KEY)
    ├── anthropic_integration.rs        # Live API tests (requires ANTHROPIC_API_KEY)
    └── middleware.rs                   # Tower layer unit tests (mock provider)
