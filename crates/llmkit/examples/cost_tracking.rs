//! CostTrackingLayer with a session budget.
//! Run with `ANTHROPIC_API_KEY=... cargo run --example cost_tracking`.

use llmkit::prelude::*;

#[tokio::main]
async fn main() -> LlmResult<()> {
    let cost_layer = CostTrackingLayer::with_budget(10.00);
    let cost_handle = cost_layer.session_cost();

    let client = LlmClientBuilder::new()
        .provider(AnthropicProvider::from_env()?.model("claude-opus-4-8"))
        .layer(cost_layer)
        .track_cost(cost_handle)
        .build()?;

    for q in ["What is 2+2?", "Capital of France?", "Name a Rust web framework."] {
        let resp = client.chat_once(ChatRequest::builder().user(q).build()).await?;
        println!("{q} -> {}", resp.text().unwrap_or_default());
    }

    println!("\nSession cost so far: ${:.4}", client.session_cost_usd());
    Ok(())
}
