//! Validate that `#[derive(ToolSchema)]` produces correct JSON Schema for
//! nested structs, `Option<T>`, and `Vec<T>` (the proc-macro challenge in the
//! spec).

use llmkit::{Tool, ToolSchema};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, JsonSchema, ToolSchema)]
#[tool(name = "create_order", description = "Create an order")]
struct CreateOrder {
    /// Customer name.
    customer: String,
    /// Line items.
    items: Vec<LineItem>,
    /// Optional discount code.
    #[serde(default)]
    discount_code: Option<String>,
}

#[derive(Serialize, Deserialize, JsonSchema)]
struct LineItem {
    sku: String,
    qty: u32,
}

#[test]
fn derive_sets_name_and_description() {
    assert_eq!(CreateOrder::tool_name(), "create_order");
    assert_eq!(CreateOrder::tool_description(), "Create an order");
}

#[test]
fn schema_is_object_with_expected_fields() {
    let schema = CreateOrder::input_schema();
    assert_eq!(schema["type"], "object");

    let props = &schema["properties"];
    assert_eq!(props["customer"]["type"], "string");
    // Vec<T> => array
    assert_eq!(props["items"]["type"], "array");
    // Option<String> => nullable string (schemars emits a type union/anyOf).
    assert!(props.get("discount_code").is_some());

    // Nested struct referenced via $defs/definitions.
    let has_defs = schema.get("$defs").is_some() || schema.get("definitions").is_some();
    assert!(has_defs, "nested LineItem schema should be present in defs");
}

#[test]
fn tool_from_schema_round_trips() {
    let tool = Tool::from_schema::<CreateOrder>();
    assert_eq!(tool.name, "create_order");
    assert_eq!(tool.description, "Create an order");
    assert_eq!(tool.input_schema["type"], "object");
}

#[derive(Serialize, Deserialize, JsonSchema, ToolSchema)]
struct NoAttrs {
    field: String,
}

#[test]
fn name_defaults_to_lowercased_type() {
    assert_eq!(NoAttrs::tool_name(), "noattrs");
    assert_eq!(NoAttrs::tool_description(), "");
}
