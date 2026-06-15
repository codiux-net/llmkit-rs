//! Live Anthropic tests. Require `ANTHROPIC_API_KEY`; run with `--ignored`.

use llmkit::prelude::*;

#[tokio::test]
#[ignore = "requires ANTHROPIC_API_KEY and network"]
async fn anthropic_chat_roundtrip() {
    let client = LlmClientBuilder::new()
        .provider(AnthropicProvider::from_env().unwrap().model("claude-opus-4-8"))
        .build()
        .unwrap();

    let resp = client
        .chat_once(ChatRequest::builder().user("Reply with exactly: pong").max_tokens(16).build())
        .await
        .unwrap();

    assert_eq!(resp.provider, "anthropic");
    assert!(resp.text().unwrap_or_default().to_lowercase().contains("pong"));
    assert!(resp.usage.total() > 0);
}
