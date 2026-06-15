use proc_macro2::TokenStream;
use quote::quote;
use syn::{Attribute, DeriveInput, LitStr};

pub fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let ident = &input.ident;
    let (name, description) = parse_tool_attr(&input.attrs, &input.ident)?;

    // Delegate JSON Schema generation to schemars, which correctly handles
    // nested structs, Option<T>, Vec<T>, and enums. The derived type must also
    // derive `schemars::JsonSchema`.
    let expanded = quote! {
        impl ::llmkit_core::ToolSchema for #ident {
            fn tool_name() -> &'static str {
                #name
            }

            fn tool_description() -> &'static str {
                #description
            }

            fn input_schema() -> ::serde_json::Value {
                // Serialize the whole RootSchema so nested-type definitions (the
                // `$ref` targets for Vec<Struct>, Option<Struct>, …) are retained.
                let schema = ::schemars::schema_for!(#ident);
                let mut value = ::serde_json::to_value(schema)
                    .expect("schemars schema is always serializable");
                if let ::serde_json::Value::Object(ref mut map) = value {
                    map.entry("type").or_insert(::serde_json::json!("object"));
                    map.remove("$schema");
                    map.remove("title");
                }
                value
            }
        }
    };

    Ok(expanded)
}

/// Parse `#[tool(name = "...", description = "...")]`. `name` defaults to the
/// snake_case-ish lowercased struct name; `description` defaults to empty.
fn parse_tool_attr(
    attrs: &[Attribute],
    ident: &syn::Ident,
) -> syn::Result<(String, String)> {
    let mut name: Option<String> = None;
    let mut description: Option<String> = None;

    for attr in attrs {
        if !attr.path().is_ident("tool") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("name") {
                let lit: LitStr = meta.value()?.parse()?;
                name = Some(lit.value());
            } else if meta.path.is_ident("description") {
                let lit: LitStr = meta.value()?.parse()?;
                description = Some(lit.value());
            } else {
                return Err(meta.error("unknown `tool` attribute key (expected `name` or `description`)"));
            }
            Ok(())
        })?;
    }

    let name = name.unwrap_or_else(|| ident.to_string().to_ascii_lowercase());
    let description = description.unwrap_or_default();
    Ok((name, description))
}
