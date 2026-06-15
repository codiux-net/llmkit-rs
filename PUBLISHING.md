# Publishing to crates.io

Crates must be published in dependency order — each depends on the ones above it.
The workspace deps carry both a `path` and a `version`, so Cargo uses the path
locally and the published version on crates.io automatically.

Publish in this order, waiting for the index to update between each:

```sh
cargo publish -p llmkit-core
cargo publish -p llmkit-macros
cargo publish -p llmkit-openai
cargo publish -p llmkit-anthropic
cargo publish -p llmkit-ollama
cargo publish -p llmkit-tower
cargo publish -p llmkit-rs   # the facade; imported as `llmkit`
```

Before publishing:

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo package -p <crate>   # dry-run packaging for each
```

Bump `version` in the workspace `[workspace.package]` for a coordinated release;
all crates share it.
