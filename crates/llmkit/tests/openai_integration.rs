//! Live OpenAI tests. Require `OPENAI_API_KEY`; run with `--ignored`.

use llmkit::prelude::*;

#[tokio::test]
#[ignore = "requires OPENAI_API_KEY and network"]
async fn openai_chat_roundtrip() {
    let client = LlmClientBuilder::new()
        .provider(OpenAiProvider::from_env().unwrap().model("gpt-4o-mini"))
        .build()
        .unwrap();

    let resp = client
        .chat_once(ChatRequest::builder().user("Reply with exactly: pong").max_tokens(16).build())
        .await
        .unwrap();

    assert_eq!(resp.provider, "openai");
    assert!(resp.text().unwrap_or_default().to_lowercase().contains("pong"));
}
