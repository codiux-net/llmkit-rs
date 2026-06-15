//! Procedural macros for `llmkit-rs`.
//!
//! Provides `#[derive(ToolSchema)]`, which implements [`llmkit_core::ToolSchema`]
//! for a tool input struct, emitting a JSON Schema via `schemars`.
//!
//! ```ignore
//! use llmkit_macros::ToolSchema;
//! use serde::{Serialize, Deserialize};
//!
//! #[derive(Serialize, Deserialize, schemars::JsonSchema, ToolSchema)]
//! #[tool(name = "get_weather", description = "Get current weather for a city")]
//! struct GetWeatherInput {
//!     /// City name to look up.
//!     city: String,
//!     #[serde(default)]
//!     units: Option<String>,
//! }
//! ```

#![forbid(unsafe_code)]

use proc_macro::TokenStream;
use syn::{parse_macro_input, DeriveInput};

mod tool_schema;

/// Derive [`llmkit_core::ToolSchema`] for a struct.
///
/// Reads `#[tool(name = "...", description = "...")]`; both are optional (`name`
/// defaults to the lowercased type name). The type must also derive
/// `schemars::JsonSchema`.
#[proc_macro_derive(ToolSchema, attributes(tool))]
pub fn derive_tool_schema(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    tool_schema::expand(input)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}
