// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! OpenAI-compatible tool calling definitions, prompt formatting helpers, and
//! non-streaming / incremental streaming parsers for DeepSeek-V4.1 (DSML) and
//! ChatML (Qwen2.5 / Qwen3.5 Hermes XML).

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::chat::EncodeSegment;
use crate::qwen4_tools::{Qwen4ToolError, Qwen4ToolStreamScanner, parse_qwen4_tool_calls};
use crate::{
    ChatTemplateFormat, HY_ARGKEY_BEGIN_TOKEN, HY_ARGKEY_END_TOKEN, HY_ARGVALUE_BEGIN_TOKEN,
    HY_ARGVALUE_END_TOKEN, HY_TOOLCALL_BEGIN_TOKEN, HY_TOOLCALL_END_TOKEN,
    HY_TOOLCALLS_BEGIN_TOKEN, HY_TOOLCALLS_END_TOKEN, Result, THINK_END_TOKEN, THINK_START_TOKEN,
    TokenizerError,
};

pub(crate) const DEEPSEEK_REQUIRED_DIRECTIVE: &str =
    "You MUST invoke at least one of the available tools in your response.\n";

/// DeepSeek-V4.1 DSML control token (`encoding.py`: `dsml_token = "｜DSML｜"`).
pub const DEEPSEEK_DSML_TOKEN: &str = "｜DSML｜";
/// Eight DeepSeek-V4.1 visual grounding markers preserved as special tokens only inside assistant output.
pub const DEEPSEEK_GROUNDING_TOKENS: [&str; 8] = [
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
];

/// DeepSeek-V4.1 DSML tags (`encoding.py`: leading space in the tag name).
pub const DSML_FUNCTION_CALLS_START: &str = "<｜DSML｜ calls>";
pub const DSML_FUNCTION_CALLS_END: &str = "</｜DSML｜ calls>";
pub const DSML_TOOL_CALLS_START: &str = "<｜DSML｜ calls>";
pub const DSML_TOOL_CALLS_END: &str = "</｜DSML｜ calls>";
pub const DSML_INVOKE_PREFIX: &str = "<｜DSML｜ invoke ";
pub const DSML_INVOKE_END: &str = "</｜DSML｜ invoke>";
pub const DSML_PARAM_PREFIX: &str = "<｜DSML｜ parameter ";
pub const DSML_PARAM_END: &str = "</｜DSML｜ parameter>";
pub const DEEPSEEK_TOOL_RESULT_START: &str = "<tool_result>";
pub const DEEPSEEK_TOOL_RESULT_END: &str = "</tool_result>";

/// Append assistant-authored text into `segs`, preserving only the 8 `DEEPSEEK_GROUNDING_TOKENS`
/// as special tokens while keeping all other text (including literal `<think>` or `｜DSML｜`)
/// in `EncodeSegment::data`.
pub fn push_deepseek_assistant_text(segs: &mut Vec<EncodeSegment>, text: &str) {
    let mut cursor = text;
    while !cursor.is_empty() {
        let mut best: Option<(usize, &'static str)> = None;
        for &gtok in &DEEPSEEK_GROUNDING_TOKENS {
            if let Some(pos) = cursor.find(gtok) {
                match best {
                    None => best = Some((pos, gtok)),
                    Some((bpos, _)) if pos < bpos => best = Some((pos, gtok)),
                    _ => {}
                }
            }
        }
        match best {
            Some((pos, gtok)) => {
                if pos > 0 {
                    segs.push(EncodeSegment::data(&cursor[..pos]));
                }
                segs.push(EncodeSegment::special(gtok));
                cursor = &cursor[pos + gtok.len()..];
            }
            None => {
                segs.push(EncodeSegment::data(cursor));
                break;
            }
        }
    }
}

/// ChatML / Hermes tool-call tags (Qwen2.5 / Qwen3.5).
pub const CHATML_TOOL_CALL_START: &str = "<tool_call>";
pub const CHATML_TOOL_CALL_END: &str = "</tool_call>";

static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

fn next_call_id() -> String {
    let seq = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("call_{seq:016x}")
}

/// OpenAI `tools[].function` schema definition.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<Value>,
}

/// One entry in the OpenAI `tools` request array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionDefinition,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<Value>,
}

/// Named function selector inside `tool_choice: {"type": "function", "function": {"name": "..."}}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedFunctionChoice {
    pub name: String,
}

/// Object form of OpenAI `tool_choice`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamedToolChoice {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: NamedFunctionChoice,
}

/// OpenAI `tool_choice` parameter (`"none" | "auto" | "required" | {"type": "function", ...}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(String),
    Named(NamedToolChoice),
}

/// Validated, normalized tool choice mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolvedToolChoice {
    None,
    Auto,
    Required,
    Function(String),
}

/// Validate `tools` and `tool_choice` according to OpenAI Chat Completions rules.
pub fn validate_tools_and_choice(
    tools: Option<&[ToolDefinition]>,
    tool_choice: Option<&ToolChoice>,
) -> Result<ResolvedToolChoice> {
    let tools_slice = tools.unwrap_or(&[]);
    for tool in tools_slice {
        if tool.kind != "function" {
            return Err(TokenizerError::Unsupported(format!(
                "tool type `{}` is not supported (only `function` is supported)",
                tool.kind
            )));
        }
        if tool.function.name.trim().is_empty() {
            return Err(TokenizerError::Invalid(
                "tool function.name must not be empty".to_owned(),
            ));
        }
    }

    let resolved = match tool_choice {
        None => {
            if tools_slice.is_empty() {
                ResolvedToolChoice::None
            } else {
                ResolvedToolChoice::Auto
            }
        }
        Some(ToolChoice::Mode(mode)) => match mode.as_str() {
            "none" => ResolvedToolChoice::None,
            "auto" => {
                if tools_slice.is_empty() {
                    ResolvedToolChoice::None
                } else {
                    ResolvedToolChoice::Auto
                }
            }
            "required" => {
                if tools_slice.is_empty() {
                    return Err(TokenizerError::Invalid(
                        "tool_choice=`required` requires at least one tool in `tools`".to_owned(),
                    ));
                }
                ResolvedToolChoice::Required
            }
            other => {
                return Err(TokenizerError::Invalid(format!(
                    "invalid tool_choice `{other}`: expected `none`, `auto`, `required`, or a function object"
                )));
            }
        },
        Some(ToolChoice::Named(named)) => {
            if named.kind != "function" {
                return Err(TokenizerError::Unsupported(format!(
                    "tool_choice type `{}` is not supported (only `function` is supported)",
                    named.kind
                )));
            }
            if named.function.name.trim().is_empty() {
                return Err(TokenizerError::Invalid(
                    "tool_choice.function.name must not be empty".to_owned(),
                ));
            }
            let matches_tool = tools_slice.iter().any(|t| {
                t.function.name == named.function.name
                    || qualify_tool_definition_for_deepseek(t)
                        .is_ok_and(|(qname, _)| qname == named.function.name)
            });
            if !matches_tool {
                return Err(TokenizerError::Invalid(format!(
                    "tool_choice function `{}` was not found in `tools`",
                    named.function.name
                )));
            }
            ResolvedToolChoice::Function(named.function.name.clone())
        }
    };

    Ok(resolved)
}

/// OpenAI `tool_calls[].function` object.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// OpenAI `message.tool_calls[]` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
}

impl ToolCall {
    pub fn function(name: impl Into<String>, arguments: impl Into<String>) -> Self {
        let raw_name = name.into();
        let (namespace, bare_name) = match raw_name.split_once("::") {
            Some((ns, bare)) if !ns.is_empty() && !bare.is_empty() && !bare.contains("::") => {
                (Some(ns.to_owned()), bare.to_owned())
            }
            _ => (None, raw_name),
        };
        Self {
            id: next_call_id(),
            kind: "function".to_owned(),
            function: ToolCallFunction {
                name: bare_name,
                arguments: arguments.into(),
            },
            namespace,
        }
    }
}

fn split_and_validate_tool_namespace(
    raw_name: &str,
    explicit_ns: Option<&str>,
) -> Result<(Option<String>, String)> {
    let (ns_opt, bare_name) = if let Some((prefix, bare)) = raw_name.split_once("::") {
        if let Some(exp) = explicit_ns
            && exp != prefix
        {
            return Err(TokenizerError::Invalid(format!(
                "conflicting tool namespaces: `{exp}` != `{prefix}`"
            )));
        }
        (Some(prefix.to_owned()), bare.to_owned())
    } else {
        (explicit_ns.map(str::to_owned), raw_name.to_owned())
    };
    if bare_name.contains("::") {
        return Err(TokenizerError::Invalid(format!(
            "tool name must not contain `::`: `{bare_name}`"
        )));
    }
    if let Some(ref ns) = ns_opt
        && ns.contains("::")
    {
        return Err(TokenizerError::Invalid(format!(
            "tool namespace must not contain `::`: `{ns}`"
        )));
    }
    Ok((ns_opt, bare_name))
}

fn parse_namespace_value(ns_val: Option<&Value>) -> Result<(Option<&str>, Option<&str>)> {
    let Some(val) = ns_val.filter(|v| !v.is_null()) else {
        return Ok((None, None));
    };
    match val {
        Value::String(s) => Ok((Some(s.as_str()), None)),
        Value::Object(map) => {
            let Some(name) = map.get("name").and_then(Value::as_str) else {
                return Err(TokenizerError::Invalid(
                    "tool `namespace` object must contain a string `name`".to_owned(),
                ));
            };
            let desc = map
                .get("description")
                .and_then(Value::as_str)
                .filter(|d| !d.is_empty());
            Ok((Some(name), desc))
        }
        _ => Err(TokenizerError::Invalid(
            "tool `namespace` must be a string or `{\"name\": ..., \"description\": ...}`"
                .to_owned(),
        )),
    }
}

fn qualify_tool_definition_for_deepseek(tool: &ToolDefinition) -> Result<(String, Value)> {
    let eff_ns_val = tool.namespace.as_ref().or(tool.function.namespace.as_ref());
    let (ns_name, ns_desc) = parse_namespace_value(eff_ns_val)?;
    let (resolved_ns, bare_name) = split_and_validate_tool_namespace(&tool.function.name, ns_name)?;
    let qualified = match resolved_ns {
        Some(ns) => format!("{ns}::{bare_name}"),
        None => bare_name,
    };
    let merged_desc = match (ns_desc, tool.function.description.as_deref()) {
        (Some(nd), Some(fd)) => Some(format!("{nd}\n{fd}")),
        (Some(nd), None) => Some(format!("{nd}\n")),
        (None, Some(fd)) => Some(fd.to_owned()),
        (None, None) => None,
    };
    let mut obj = Map::new();
    obj.insert("name".to_owned(), Value::String(qualified.clone()));
    if let Some(d) = merged_desc {
        obj.insert("description".to_owned(), Value::String(d));
    }
    if let Some(p) = &tool.function.parameters {
        obj.insert("parameters".to_owned(), p.clone());
    }
    if let Some(st) = tool.function.strict {
        obj.insert("strict".to_owned(), Value::Bool(st));
    }
    Ok((qualified, Value::Object(obj)))
}

/// Result of parsing a complete model generation for tool calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolOutput {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// Append DeepSeek-V4.1-1214 `TOOLS_TEMPLATE` segments (`｜DSML｜`, `<think>`, and `</think>` as
/// control tokens, prose + JSON schemas as literal data).
pub fn push_deepseek_tools_prompt_segments(
    segs: &mut Vec<EncodeSegment>,
    tools: &[ToolDefinition],
    choice: &ResolvedToolChoice,
    parallel_tool_calls: bool,
) -> Result<()> {
    if tools.is_empty() || matches!(choice, ResolvedToolChoice::None) {
        return Ok(());
    }
    let mut schema_lines = Vec::with_capacity(tools.len());
    for tool in tools {
        let (_, schema_val) = qualify_tool_definition_for_deepseek(tool)?;
        schema_lines.push(serde_json::to_string(&schema_val).unwrap_or_default());
    }

    segs.push(EncodeSegment::data(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<",
    ));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(
        " calls>\" block like the following:\n\n<",
    ));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(" calls>\n<"));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(" invoke name=\"$TOOL_NAME\">\n<"));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(
        " parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</",
    ));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(" parameter>\n...\n</"));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(" invoke>\n<"));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(
        " invoke name=\"$TOOL_NAME2\">\n...\n</",
    ));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(" invoke>\n</"));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(
        " calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by ",
    ));
    segs.push(EncodeSegment::special(THINK_START_TOKEN));
    segs.push(EncodeSegment::data(
        "), you MUST output your complete reasoning inside ",
    ));
    segs.push(EncodeSegment::special(THINK_START_TOKEN));
    segs.push(EncodeSegment::data("..."));
    segs.push(EncodeSegment::special(THINK_END_TOKEN));
    segs.push(EncodeSegment::data(
        " BEFORE any tool calls or final response.\n\nOtherwise, output directly after ",
    ));
    segs.push(EncodeSegment::special(THINK_END_TOKEN));
    let mut tail = format!(
        " with tool calls or final response.\n\n### Available Tool Schemas\n\n{}\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        schema_lines.join("\n")
    );
    match choice {
        ResolvedToolChoice::Required => {
            tail.push_str(DEEPSEEK_REQUIRED_DIRECTIVE);
        }
        ResolvedToolChoice::Function(name) => {
            tail.push_str(&format!(
                "You MUST invoke the tool `{name}` in your response.\n"
            ));
        }
        ResolvedToolChoice::Auto | ResolvedToolChoice::None => {}
    }
    if !parallel_tool_calls {
        tail.push_str("Invoke at most one tool.\n");
    }
    segs.push(EncodeSegment::data(tail));
    Ok(())
}

/// Render DeepSeek-V4.1 DSML tool definitions & calling instructions for the system frame.
pub fn render_deepseek_tools_prompt(
    tools: &[ToolDefinition],
    choice: &ResolvedToolChoice,
) -> String {
    let mut segs = Vec::new();
    if push_deepseek_tools_prompt_segments(&mut segs, tools, choice, true).is_err() {
        return String::new();
    }
    let mut out = String::new();
    for seg in segs {
        out.push_str(&seg.text);
    }
    out
}

/// Render ChatML / Qwen Hermes `<tools>` block for the system frame.
pub fn render_chatml_tools_prompt(tools: &[ToolDefinition], choice: &ResolvedToolChoice) -> String {
    if tools.is_empty() || matches!(choice, ResolvedToolChoice::None) {
        return String::new();
    }
    let mut out = String::new();
    out.push_str(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    for tool in tools {
        let serialized = serde_json::to_string(tool).unwrap_or_default();
        out.push_str(&serialized);
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\n\
         For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
         </tool_call>",
    );
    match choice {
        ResolvedToolChoice::Required => {
            out.push_str("\nYou MUST call at least one of the provided tools in your response.");
        }
        ResolvedToolChoice::Function(name) => {
            out.push_str(&format!(
                "\nYou MUST call the function `{name}` in your response."
            ));
        }
        ResolvedToolChoice::Auto | ResolvedToolChoice::None => {}
    }
    out
}

/// Parse an OpenAI `message.tool_calls` JSON array into `(qualified_name, arguments_value)` pairs.
fn extract_message_tool_calls(raw: &Value) -> Result<Vec<(String, Value)>> {
    let Some(items) = raw.as_array() else {
        return Err(TokenizerError::Invalid(
            "message `tool_calls` must be a JSON array".to_owned(),
        ));
    };
    let mut parsed = Vec::with_capacity(items.len());
    for item in items {
        let Some(func) = item.get("function") else {
            return Err(TokenizerError::Invalid(
                "each entry in `tool_calls` must contain a `function` object".to_owned(),
            ));
        };
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            return Err(TokenizerError::Invalid(
                "each entry in `tool_calls` must contain `function.name` string".to_owned(),
            ));
        };
        let explicit_ns = item
            .get("namespace")
            .or_else(|| func.get("namespace"))
            .filter(|v| !v.is_null());
        let (ns_str, _) = parse_namespace_value(explicit_ns)?;
        let (resolved_ns, bare_name) = split_and_validate_tool_namespace(name, ns_str)?;
        let qualified_name = match resolved_ns {
            Some(ns) => format!("{ns}::{bare_name}"),
            None => bare_name,
        };
        let mut args_val = match func.get("arguments") {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(other) => other.clone(),
        };
        for _ in 0..2 {
            if let Value::String(ref s) = args_val {
                if s.trim().is_empty() {
                    args_val = Value::Object(Map::new());
                    break;
                }
                if let Ok(unwrapped) = serde_json::from_str::<Value>(s) {
                    args_val = unwrapped;
                    continue;
                }
            }
            break;
        }
        parsed.push((qualified_name, args_val));
    }
    Ok(parsed)
}

/// Append historical assistant `tool_calls` as DeepSeek-V4.1-1214 DSML segments (`\n\n<｜DSML｜ calls>...`).
///
/// Structural `｜DSML｜` delimiters are `EncodeSegment::special`, while parameter keys and values
/// preserve only the 8 `DEEPSEEK_GROUNDING_TOKENS` via `push_deepseek_assistant_text`.
pub fn push_deepseek_tool_calls_segments(
    segs: &mut Vec<EncodeSegment>,
    raw: &Value,
    prepend_blank_line: bool,
) -> Result<bool> {
    let calls = extract_message_tool_calls(raw)?;
    if calls.is_empty() {
        return Ok(false);
    }
    if prepend_blank_line {
        segs.push(EncodeSegment::data("\n\n"));
    }
    segs.push(EncodeSegment::data("<"));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(" calls>\n"));
    for (name, args) in calls {
        segs.push(EncodeSegment::data("<"));
        segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
        segs.push(EncodeSegment::data(format!(" invoke name=\"{name}\">\n")));
        let normalized_map: Map<String, Value> = match args {
            Value::Object(map) => map,
            other => {
                let mut m = Map::new();
                m.insert("arguments".to_owned(), other);
                m
            }
        };
        for (k, v) in normalized_map {
            segs.push(EncodeSegment::data("<"));
            segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
            segs.push(EncodeSegment::data(" parameter name=\""));
            push_deepseek_assistant_text(segs, &k);
            match v {
                Value::String(s) => {
                    segs.push(EncodeSegment::data("\" string=\"true\">"));
                    push_deepseek_assistant_text(segs, &s);
                }
                other => {
                    let j = serde_json::to_string(&other).unwrap_or_default();
                    segs.push(EncodeSegment::data("\" string=\"false\">"));
                    push_deepseek_assistant_text(segs, &j);
                }
            }
            segs.push(EncodeSegment::data("</"));
            segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
            segs.push(EncodeSegment::data(" parameter>\n"));
        }
        segs.push(EncodeSegment::data("</"));
        segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
        segs.push(EncodeSegment::data(" invoke>\n"));
    }
    segs.push(EncodeSegment::data("</"));
    segs.push(EncodeSegment::special(DEEPSEEK_DSML_TOKEN));
    segs.push(EncodeSegment::data(" calls>"));
    Ok(true)
}

/// Render historical assistant `tool_calls` into DeepSeek DSML markup.
pub fn render_deepseek_tool_calls(raw: &Value) -> Result<String> {
    let mut segs = Vec::new();
    push_deepseek_tool_calls_segments(&mut segs, raw, false)?;
    let mut out = String::new();
    for seg in segs {
        out.push_str(&seg.text);
    }
    Ok(out)
}

/// Render historical assistant `tool_calls` into ChatML `<tool_call>` blocks.
pub fn render_chatml_tool_calls(raw: &Value) -> Result<String> {
    let calls = extract_message_tool_calls(raw)?;
    if calls.is_empty() {
        return Ok(String::new());
    }
    let mut out = String::new();
    for (idx, (name, args)) in calls.into_iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let payload = json!({
            "name": name,
            "arguments": args,
        });
        out.push_str(CHATML_TOOL_CALL_START);
        out.push('\n');
        out.push_str(&serde_json::to_string(&payload).unwrap_or_default());
        out.push('\n');
        out.push_str(CHATML_TOOL_CALL_END);
    }
    Ok(out)
}

/// Extract an XML-like attribute value `attr="value"` from a tag header slice.
fn extract_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("{key}=\"");
    let start = attrs.find(&needle)? + needle.len();
    let rest = &attrs[start..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Parse one DSML block body (everything between `<｜DSML｜ calls>` and `</｜DSML｜ calls>`).
fn parse_dsml_block(body: &str) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut cursor = body;
    while let Some(inv_start) = cursor.find(DSML_INVOKE_PREFIX) {
        let after_prefix = &cursor[inv_start + DSML_INVOKE_PREFIX.len()..];
        let Some(tag_end) = after_prefix.find('>') else {
            break;
        };
        let attrs = &after_prefix[..tag_end];
        let after_tag = &after_prefix[tag_end + 1..];
        let Some(inv_end) = after_tag.find(DSML_INVOKE_END) else {
            break;
        };
        let invoke_body = &after_tag[..inv_end];
        if let Some(tool_name) = extract_attr(attrs, "name") {
            let mut params = Map::new();
            let mut p_cursor = invoke_body;
            while let Some(p_start) = p_cursor.find(DSML_PARAM_PREFIX) {
                let p_after_prefix = &p_cursor[p_start + DSML_PARAM_PREFIX.len()..];
                let Some(p_tag_end) = p_after_prefix.find('>') else {
                    break;
                };
                let p_attrs = &p_after_prefix[..p_tag_end];
                let p_after_tag = &p_after_prefix[p_tag_end + 1..];
                let Some(p_end) = p_after_tag.find(DSML_PARAM_END) else {
                    break;
                };
                let raw_val = &p_after_tag[..p_end];
                if let Some(param_name) = extract_attr(p_attrs, "name") {
                    let is_string = extract_attr(p_attrs, "string") != Some("false");
                    let value = if is_string {
                        Value::String(raw_val.to_owned())
                    } else {
                        serde_json::from_str::<Value>(raw_val.trim())
                            .unwrap_or_else(|_| Value::String(raw_val.to_owned()))
                    };
                    params.insert(param_name.to_owned(), value);
                }
                p_cursor = &p_after_tag[p_end + DSML_PARAM_END.len()..];
            }
            let args_json =
                serde_json::to_string(&Value::Object(params)).unwrap_or_else(|_| "{}".to_owned());
            calls.push(ToolCall::function(tool_name, args_json));
        }
        cursor = &after_tag[inv_end + DSML_INVOKE_END.len()..];
    }
    calls
}

/// Parse one Qwen4 XML `<function=name>\n<parameter=k>\nv\n</parameter>\n</function>` body.
fn parse_qwen4_xml_tool_call_body(body: &str) -> Option<ToolCall> {
    let normalized = body.replace("\r\n", "\n");
    let trimmed = normalized.trim();
    let after_fn_prefix = trimmed.strip_prefix("<function=")?;
    let fn_tag_end = after_fn_prefix.find('>')?;
    let name = after_fn_prefix[..fn_tag_end].trim();
    if name.is_empty() {
        return None;
    }
    let after_fn_tag = &after_fn_prefix[fn_tag_end + 1..];
    let fn_close = after_fn_tag.rfind("</function>")?;
    let fn_body = &after_fn_tag[..fn_close];

    let mut params = Map::new();
    let mut cursor = fn_body;
    while let Some(p_start) = cursor.find("<parameter=") {
        let after_p_prefix = &cursor[p_start + "<parameter=".len()..];
        let Some(p_tag_end) = after_p_prefix.find('>') else {
            break;
        };
        let key = after_p_prefix[..p_tag_end].trim();
        let after_p_tag = &after_p_prefix[p_tag_end + 1..];
        let Some(p_close) = after_p_tag.find("</parameter>") else {
            break;
        };
        let mut raw_val = &after_p_tag[..p_close];
        if let Some(stripped) = raw_val.strip_prefix('\n') {
            raw_val = stripped;
        }
        if let Some(stripped) = raw_val.strip_suffix('\n') {
            raw_val = stripped;
        }
        if !key.is_empty() {
            let value = serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
            params.insert(key.to_owned(), value);
        }
        cursor = &after_p_tag[p_close + "</parameter>".len()..];
    }

    let args_json =
        serde_json::to_string(&Value::Object(params)).unwrap_or_else(|_| "{}".to_owned());
    Some(ToolCall::function(name, args_json))
}

/// Parse one ChatML `<tool_call>...</tool_call>` body (Hermes JSON or Qwen4 XML).
fn parse_chatml_tool_call_body(body: &str) -> Option<ToolCall> {
    if let Ok(parsed) = serde_json::from_str::<Value>(body.trim()) {
        let name = parsed.get("name")?.as_str()?;
        let args = match parsed.get("arguments") {
            None | Some(Value::Null) => "{}".to_owned(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_owned()),
        };
        return Some(ToolCall::function(name, args));
    }
    parse_qwen4_xml_tool_call_body(body)
}

fn find_next_dsml_open(text: &str) -> Option<(usize, &'static str, &'static str)> {
    let fc = text.find(DSML_FUNCTION_CALLS_START);
    let tc = text.find(DSML_TOOL_CALLS_START);
    match (fc, tc) {
        (Some(a), Some(b)) if a <= b => {
            Some((a, DSML_FUNCTION_CALLS_START, DSML_FUNCTION_CALLS_END))
        }
        (Some(_), Some(b)) => Some((b, DSML_TOOL_CALLS_START, DSML_TOOL_CALLS_END)),
        (Some(a), None) => Some((a, DSML_FUNCTION_CALLS_START, DSML_FUNCTION_CALLS_END)),
        (None, Some(b)) => Some((b, DSML_TOOL_CALLS_START, DSML_TOOL_CALLS_END)),
        (None, None) => None,
    }
}

fn parse_hy4_arg_value(raw: &str) -> serde_json::Value {
    let trimmed = raw.trim();
    if (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || trimmed == "true"
        || trimmed == "false"
        || trimmed == "null"
        || trimmed.parse::<i64>().is_ok()
        || trimmed.parse::<f64>().is_ok()
    {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            return val;
        }
    }
    serde_json::Value::String(raw.to_owned())
}

fn parse_hy4_tool_calls_block(body: &str, base_idx: usize) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut cursor = body;
    while let Some(call_start) = cursor.find(HY_TOOLCALL_BEGIN_TOKEN) {
        let after_call = &cursor[call_start + HY_TOOLCALL_BEGIN_TOKEN.len()..];
        let Some(call_end) = after_call.find(HY_TOOLCALL_END_TOKEN) else {
            return Vec::new();
        };
        let call_inner = &after_call[..call_end];
        cursor = &after_call[call_end + HY_TOOLCALL_END_TOKEN.len()..];

        let (name_part, mut arg_cursor) = match call_inner.find(HY_ARGKEY_BEGIN_TOKEN) {
            Some(pos) => (&call_inner[..pos], &call_inner[pos..]),
            None => (call_inner, ""),
        };
        let func_name = name_part.trim();
        if func_name.is_empty() {
            return Vec::new();
        }
        let mut args_map = serde_json::Map::new();
        while !arg_cursor.trim().is_empty() {
            let Some(after_k_open) = arg_cursor.strip_prefix(HY_ARGKEY_BEGIN_TOKEN) else {
                return Vec::new();
            };
            let Some(k_end) = after_k_open.find(HY_ARGKEY_END_TOKEN) else {
                return Vec::new();
            };
            let key = after_k_open[..k_end].trim();
            if key.is_empty() {
                return Vec::new();
            }
            let after_k_close = &after_k_open[k_end + HY_ARGKEY_END_TOKEN.len()..];
            let Some(after_v_open) = after_k_close.strip_prefix(HY_ARGVALUE_BEGIN_TOKEN) else {
                return Vec::new();
            };
            let Some(v_end) = after_v_open.find(HY_ARGVALUE_END_TOKEN) else {
                return Vec::new();
            };
            let val_raw = &after_v_open[..v_end];
            args_map.insert(key.to_owned(), parse_hy4_arg_value(val_raw));
            arg_cursor = &after_v_open[v_end + HY_ARGVALUE_END_TOKEN.len()..];
        }
        let arguments =
            serde_json::to_string(&serde_json::Value::Object(args_map)).unwrap_or_default();
        let idx = base_idx + calls.len();
        calls.push(ToolCall {
            id: format!("call_{idx}"),
            kind: "function".to_owned(),
            function: ToolCallFunction {
                name: func_name.to_owned(),
                arguments,
            },
            namespace: None,
        });
    }
    calls
}

/// Parse all tool calls from a complete assistant generation (with optional tool schemas).
pub fn parse_tool_calls_with_tools(
    format: ChatTemplateFormat,
    text: &str,
    tools: Option<&[ToolDefinition]>,
) -> (ParsedToolOutput, Option<Qwen4ToolError>) {
    if format == ChatTemplateFormat::Qwen4 {
        return parse_qwen4_tool_calls(text, tools);
    }
    (parse_tool_calls(format, text), None)
}

/// Parse all tool calls from a complete assistant generation.
///
/// Any text outside valid tool call blocks is preserved in `content`. Malformed or
/// unclosed blocks are left verbatim in `content` rather than dropped (except on Qwen4,
/// which is fail-closed).
pub fn parse_tool_calls(format: ChatTemplateFormat, text: &str) -> ParsedToolOutput {
    if format == ChatTemplateFormat::Qwen4 {
        return parse_qwen4_tool_calls(text, None).0;
    }
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut cursor = text;

    match format {
        ChatTemplateFormat::DeepSeekV41 => {
            while let Some((start_idx, open_tag, close_tag)) = find_next_dsml_open(cursor) {
                let after_open = &cursor[start_idx + open_tag.len()..];
                let Some(end_rel) = after_open.find(close_tag) else {
                    break;
                };
                let block_body = &after_open[..end_rel];
                let parsed = parse_dsml_block(block_body);
                if parsed.is_empty() {
                    // Malformed block: keep verbatim up through close tag.
                    let full_end = start_idx + open_tag.len() + end_rel + close_tag.len();
                    content.push_str(&cursor[..full_end]);
                    cursor = &cursor[full_end..];
                } else {
                    content.push_str(&cursor[..start_idx]);
                    tool_calls.extend(parsed);
                    cursor = &after_open[end_rel + close_tag.len()..];
                }
            }
            content.push_str(cursor);
        }
        ChatTemplateFormat::ChatMl => {
            while let Some(start_idx) = cursor.find(CHATML_TOOL_CALL_START) {
                let after_open = &cursor[start_idx + CHATML_TOOL_CALL_START.len()..];
                let Some(end_rel) = after_open.find(CHATML_TOOL_CALL_END) else {
                    break;
                };
                let block_body = &after_open[..end_rel];
                if let Some(call) = parse_chatml_tool_call_body(block_body) {
                    content.push_str(&cursor[..start_idx]);
                    tool_calls.push(call);
                    cursor = &after_open[end_rel + CHATML_TOOL_CALL_END.len()..];
                } else {
                    let full_end = start_idx
                        + CHATML_TOOL_CALL_START.len()
                        + end_rel
                        + CHATML_TOOL_CALL_END.len();
                    content.push_str(&cursor[..full_end]);
                    cursor = &cursor[full_end..];
                }
            }
            content.push_str(cursor);
        }
        ChatTemplateFormat::HyV4Flash => {
            while let Some(start_idx) = cursor.find(HY_TOOLCALLS_BEGIN_TOKEN) {
                let after_open = &cursor[start_idx + HY_TOOLCALLS_BEGIN_TOKEN.len()..];
                let Some(end_rel) = after_open.find(HY_TOOLCALLS_END_TOKEN) else {
                    break;
                };
                let block_body = &after_open[..end_rel];
                let parsed = parse_hy4_tool_calls_block(block_body, tool_calls.len());
                if parsed.is_empty() {
                    let full_end = start_idx
                        + HY_TOOLCALLS_BEGIN_TOKEN.len()
                        + end_rel
                        + HY_TOOLCALLS_END_TOKEN.len();
                    content.push_str(&cursor[..full_end]);
                    cursor = &cursor[full_end..];
                } else {
                    content.push_str(&cursor[..start_idx]);
                    tool_calls.extend(parsed);
                    cursor = &after_open[end_rel + HY_TOOLCALLS_END_TOKEN.len()..];
                }
            }
            content.push_str(cursor);
        }
        ChatTemplateFormat::Qwen4 => unreachable!("handled above"),
    }

    ParsedToolOutput {
        content,
        tool_calls,
    }
}

/// One incremental event emitted by [`ToolCallStreamParser`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamToolEvent {
    Content(String),
    ToolCall { index: usize, call: ToolCall },
}

/// Length of the longest suffix of `haystack` that is a proper prefix of any tag in `tags`.
fn trailing_partial_prefix_len(haystack: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    for tag in tags {
        let max_len = haystack.len().min(tag.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if len <= best {
                break;
            }
            if haystack.is_char_boundary(haystack.len() - len)
                && tag.is_char_boundary(len)
                && haystack.ends_with(&tag[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

/// Incremental SSE parser that splits normal assistant content from DSML / ChatML / Qwen4
/// tool calls without leaking partial opening tags across chunk boundaries.
#[derive(Debug)]
pub struct ToolCallStreamParser {
    format: ChatTemplateFormat,
    pending: String,
    active_block: Option<(&'static str, &'static str)>,
    next_index: usize,
    max_calls: usize,
    qwen4_scanner: Option<Qwen4ToolStreamScanner>,
}

impl ToolCallStreamParser {
    pub fn new(format: ChatTemplateFormat) -> Self {
        Self::new_with_tools(format, None)
    }

    pub fn new_with_tools(format: ChatTemplateFormat, tools: Option<Vec<ToolDefinition>>) -> Self {
        let qwen4_scanner =
            (format == ChatTemplateFormat::Qwen4).then(|| Qwen4ToolStreamScanner::new(tools));
        Self {
            format,
            pending: String::new(),
            active_block: None,
            next_index: 0,
            max_calls: usize::MAX,
            qwen4_scanner,
        }
    }

    /// Keep at most `max_calls` parsed calls. Later calls in the same generation are dropped.
    pub fn set_max_calls(&mut self, max_calls: usize) {
        self.max_calls = max_calls;
        if let Some(scanner) = &mut self.qwen4_scanner {
            scanner.set_max_calls(max_calls);
        }
    }

    pub fn emitted_tool_calls(&self) -> usize {
        if let Some(scanner) = &self.qwen4_scanner {
            scanner.emitted_tool_calls()
        } else {
            self.next_index
        }
    }

    pub fn qwen4_error(&self) -> Option<&Qwen4ToolError> {
        self.qwen4_scanner.as_ref().and_then(|s| s.error())
    }

    fn open_tags(&self) -> &'static [&'static str] {
        match self.format {
            ChatTemplateFormat::DeepSeekV41 => &[DSML_FUNCTION_CALLS_START, DSML_TOOL_CALLS_START],
            ChatTemplateFormat::HyV4Flash => &[HY_TOOLCALLS_BEGIN_TOKEN],
            ChatTemplateFormat::ChatMl | ChatTemplateFormat::Qwen4 => &[CHATML_TOOL_CALL_START],
        }
    }

    fn find_open(&self, text: &str) -> Option<(usize, &'static str, &'static str)> {
        match self.format {
            ChatTemplateFormat::DeepSeekV41 => find_next_dsml_open(text),
            ChatTemplateFormat::HyV4Flash => text
                .find(HY_TOOLCALLS_BEGIN_TOKEN)
                .map(|idx| (idx, HY_TOOLCALLS_BEGIN_TOKEN, HY_TOOLCALLS_END_TOKEN)),
            ChatTemplateFormat::ChatMl | ChatTemplateFormat::Qwen4 => text
                .find(CHATML_TOOL_CALL_START)
                .map(|idx| (idx, CHATML_TOOL_CALL_START, CHATML_TOOL_CALL_END)),
        }
    }

    /// Push the next decoded UTF-8 text delta and return ready content / tool-call events.
    pub fn push(&mut self, chunk: &str) -> Vec<StreamToolEvent> {
        if let Some(scanner) = &mut self.qwen4_scanner {
            return scanner.push(chunk);
        }
        if chunk.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(chunk);
        let mut events = Vec::new();

        loop {
            if let Some((open_tag, close_tag)) = self.active_block {
                let Some(end_idx) = self.pending.find(close_tag) else {
                    break;
                };
                let body = self.pending[..end_idx].to_owned();
                self.pending.drain(..end_idx + close_tag.len());
                self.active_block = None;

                let parsed_calls = match self.format {
                    ChatTemplateFormat::DeepSeekV41 => parse_dsml_block(&body),
                    ChatTemplateFormat::HyV4Flash => {
                        parse_hy4_tool_calls_block(&body, self.next_index)
                    }
                    ChatTemplateFormat::ChatMl | ChatTemplateFormat::Qwen4 => {
                        parse_chatml_tool_call_body(&body).into_iter().collect()
                    }
                };
                if parsed_calls.is_empty() {
                    let mut raw =
                        String::with_capacity(open_tag.len() + body.len() + close_tag.len());
                    raw.push_str(open_tag);
                    raw.push_str(&body);
                    raw.push_str(close_tag);
                    events.push(StreamToolEvent::Content(raw));
                } else {
                    for call in parsed_calls {
                        if self.next_index >= self.max_calls {
                            break;
                        }
                        let idx = self.next_index;
                        self.next_index += 1;
                        events.push(StreamToolEvent::ToolCall { index: idx, call });
                    }
                }
            } else if let Some((start_idx, open_tag, close_tag)) = self.find_open(&self.pending) {
                if start_idx > 0 {
                    let prefix = self.pending[..start_idx].to_owned();
                    events.push(StreamToolEvent::Content(prefix));
                }
                self.pending.drain(..start_idx + open_tag.len());
                self.active_block = Some((open_tag, close_tag));
            } else {
                let hold = trailing_partial_prefix_len(&self.pending, self.open_tags());
                let emit_len = self.pending.len() - hold;
                if emit_len > 0 {
                    let ready = self.pending[..emit_len].to_owned();
                    self.pending.drain(..emit_len);
                    events.push(StreamToolEvent::Content(ready));
                }
                break;
            }
        }

        events
    }

    /// Flush any remaining buffered text when the stream finishes.
    pub fn finish(&mut self) -> Vec<StreamToolEvent> {
        if let Some(scanner) = &mut self.qwen4_scanner {
            return scanner.finish();
        }
        let mut events = Vec::new();
        if let Some((open_tag, _)) = self.active_block.take() {
            let mut raw = String::with_capacity(open_tag.len() + self.pending.len());
            raw.push_str(open_tag);
            raw.push_str(&self.pending);
            self.pending.clear();
            if !raw.is_empty() {
                events.push(StreamToolEvent::Content(raw));
            }
        } else if !self.pending.is_empty() {
            events.push(StreamToolEvent::Content(std::mem::take(&mut self.pending)));
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_weather_tool() -> ToolDefinition {
        ToolDefinition {
            kind: "function".to_owned(),
            function: FunctionDefinition {
                name: "get_weather".to_owned(),
                description: Some("Get weather for a city".to_owned()),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    },
                    "required": ["city"]
                })),
                strict: None,
                namespace: None,
            },
            namespace: None,
        }
    }

    #[test]
    fn validate_tools_and_choice_enforces_schema() {
        let tools = vec![sample_weather_tool()];
        assert_eq!(
            validate_tools_and_choice(Some(&tools), None).unwrap(),
            ResolvedToolChoice::Auto
        );
        assert_eq!(
            validate_tools_and_choice(Some(&tools), Some(&ToolChoice::Mode("none".to_owned())))
                .unwrap(),
            ResolvedToolChoice::None
        );
        assert_eq!(
            validate_tools_and_choice(Some(&tools), Some(&ToolChoice::Mode("required".to_owned())))
                .unwrap(),
            ResolvedToolChoice::Required
        );
        assert_eq!(
            validate_tools_and_choice(
                Some(&tools),
                Some(&ToolChoice::Named(NamedToolChoice {
                    kind: "function".to_owned(),
                    function: NamedFunctionChoice {
                        name: "get_weather".to_owned()
                    }
                }))
            )
            .unwrap(),
            ResolvedToolChoice::Function("get_weather".to_owned())
        );

        // Missing function in tools -> Invalid
        assert!(matches!(
            validate_tools_and_choice(
                Some(&tools),
                Some(&ToolChoice::Named(NamedToolChoice {
                    kind: "function".to_owned(),
                    function: NamedFunctionChoice {
                        name: "unknown_fn".to_owned()
                    }
                }))
            ),
            Err(TokenizerError::Invalid(_))
        ));

        // required without tools -> Invalid
        assert!(matches!(
            validate_tools_and_choice(None, Some(&ToolChoice::Mode("required".to_owned()))),
            Err(TokenizerError::Invalid(_))
        ));
    }

    #[test]
    fn parse_deepseek_dsml_typed_and_multiple_calls() {
        let raw = "Let me check that.\n\
            <｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"get_weather\">\n\
            <｜DSML｜ parameter name=\"city\" string=\"true\">San Francisco</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"units\" string=\"false\">{\"temp\":\"c\"}</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            <｜DSML｜ invoke name=\"get_time\">\n\
            <｜DSML｜ parameter name=\"tz\" string=\"true\">UTC</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";

        let parsed = parse_tool_calls(ChatTemplateFormat::DeepSeekV41, raw);
        assert_eq!(parsed.content, "Let me check that.\n");
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        let args0: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args0["city"], "San Francisco");
        assert_eq!(args0["days"], 3);
        assert_eq!(args0["units"]["temp"], "c");
        assert_eq!(parsed.tool_calls[1].function.name, "get_time");
        let args1: Value = serde_json::from_str(&parsed.tool_calls[1].function.arguments).unwrap();
        assert_eq!(args1["tz"], "UTC");
    }

    #[test]
    fn parse_chatml_tool_calls_extracts_multiple_blocks() {
        let raw = "Calling tool:\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>\nDone.";
        let parsed = parse_tool_calls(ChatTemplateFormat::ChatMl, raw);
        assert_eq!(parsed.content, "Calling tool:\n\nDone.");
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["city"], "Tokyo");
    }

    #[test]
    fn streaming_parser_matches_batch_across_char_boundaries() {
        let raw = "Thinking done. <｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"get_weather\">\n\
            <｜DSML｜ parameter name=\"city\" string=\"true\">Beijing</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls> Tail.";

        let mut parser = ToolCallStreamParser::new(ChatTemplateFormat::DeepSeekV41);
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            for ev in parser.push(s) {
                match ev {
                    StreamToolEvent::Content(t) => content.push_str(&t),
                    StreamToolEvent::ToolCall { index, call } => calls.push((index, call)),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                StreamToolEvent::Content(t) => content.push_str(&t),
                StreamToolEvent::ToolCall { index, call } => calls.push((index, call)),
            }
        }
        assert_eq!(content, "Thinking done.  Tail.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, 0);
        assert_eq!(calls[0].1.function.name, "get_weather");
        assert_eq!(parser.emitted_tool_calls(), 1);
    }

    #[test]
    fn streaming_parser_drops_calls_past_the_limit() {
        let raw = "<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"get_weather\">\n\
            <｜DSML｜ parameter name=\"city\" string=\"true\">Beijing</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            <｜DSML｜ invoke name=\"get_time\">\n\
            <｜DSML｜ parameter name=\"tz\" string=\"true\">UTC</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n\
            </｜DSML｜ calls>";
        let mut parser = ToolCallStreamParser::new(ChatTemplateFormat::DeepSeekV41);
        parser.set_max_calls(1);
        let mut calls = Vec::new();
        let mut content = String::new();
        for ev in parser.push(raw) {
            match ev {
                StreamToolEvent::Content(text) => content.push_str(&text),
                StreamToolEvent::ToolCall { call, .. } => calls.push(call.function.name),
            }
        }
        assert_eq!(calls, vec!["get_weather".to_owned()]);
        assert!(!content.contains("get_time"));
        assert!(!content.contains("DSML"));
    }

    #[test]
    fn streaming_parser_flushes_unclosed_tag_as_content() {
        let mut parser = ToolCallStreamParser::new(ChatTemplateFormat::ChatMl);
        let mut out = String::new();
        for chunk in ["Hello <tool_", "call>not closed"] {
            for ev in parser.push(chunk) {
                if let StreamToolEvent::Content(t) = ev {
                    out.push_str(&t);
                }
            }
        }
        for ev in parser.finish() {
            if let StreamToolEvent::Content(t) = ev {
                out.push_str(&t);
            }
        }
        assert_eq!(out, "Hello <tool_call>not closed");
        assert_eq!(parser.emitted_tool_calls(), 0);
    }

    #[test]
    fn chatml_malformed_json_and_multibyte_utf8_streaming_are_resilient() {
        // Malformed JSON inside <tool_call> must not panic or emit invalid tool_calls JSON.
        let malformed = "Prefix <tool_call>{not valid json</tool_call> Suffix";
        let parsed = parse_tool_calls(ChatTemplateFormat::ChatMl, malformed);
        assert!(parsed.tool_calls.is_empty());

        // Valid nested JSON + multi-byte UTF-8 streamed char-by-char matches batch output.
        let valid = "前缀 <tool_call>\n{\"name\":\"search\",\"arguments\":{\"query\":\"北京天气\",\"filters\":[\"今日\",\"湿度\"],\"limit\":3}}\n</tool_call> 后缀";
        let batch = parse_tool_calls(ChatTemplateFormat::ChatMl, valid);
        assert_eq!(batch.tool_calls.len(), 1);
        let batch_args: Value =
            serde_json::from_str(&batch.tool_calls[0].function.arguments).expect("valid json");
        assert_eq!(batch_args["query"], "北京天气");
        assert_eq!(batch_args["limit"], 3);

        let mut parser = ToolCallStreamParser::new(ChatTemplateFormat::ChatMl);
        let mut streamed_content = String::new();
        let mut streamed_calls = Vec::new();
        for ch in valid.chars() {
            let mut buf = [0u8; 4];
            for ev in parser.push(ch.encode_utf8(&mut buf)) {
                match ev {
                    StreamToolEvent::Content(t) => streamed_content.push_str(&t),
                    StreamToolEvent::ToolCall { call, .. } => streamed_calls.push(call),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                StreamToolEvent::Content(t) => streamed_content.push_str(&t),
                StreamToolEvent::ToolCall { call, .. } => streamed_calls.push(call),
            }
        }
        assert_eq!(streamed_content, batch.content);
        assert_eq!(streamed_calls.len(), 1);
        assert_eq!(streamed_calls[0].function.name, "search");
        let stream_args: Value =
            serde_json::from_str(&streamed_calls[0].function.arguments).expect("valid json");
        assert_eq!(stream_args, batch_args);
    }

    #[test]
    fn qwen4_xml_tool_calls_parse_batch_and_streaming() {
        let raw = "Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nShanghai\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metrics>\n[\"temp\", \"humidity\"]\n</parameter>\n</function>\n</tool_call>\nDone.";
        let batch = parse_tool_calls(ChatTemplateFormat::ChatMl, raw);
        assert_eq!(batch.content, "Let me check.\n\nDone.");
        assert_eq!(batch.tool_calls.len(), 1);
        assert_eq!(batch.tool_calls[0].function.name, "get_weather");
        let args: Value =
            serde_json::from_str(&batch.tool_calls[0].function.arguments).expect("valid json");
        assert_eq!(args["city"], "Shanghai");
        assert_eq!(args["days"], 3);
        assert_eq!(args["metrics"], serde_json::json!(["temp", "humidity"]));

        // Stream char-by-char and verify exact parity with batch parse.
        let mut parser = ToolCallStreamParser::new(ChatTemplateFormat::ChatMl);
        let mut streamed_content = String::new();
        let mut streamed_calls = Vec::new();
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            for ev in parser.push(ch.encode_utf8(&mut buf)) {
                match ev {
                    StreamToolEvent::Content(t) => streamed_content.push_str(&t),
                    StreamToolEvent::ToolCall { call, .. } => streamed_calls.push(call),
                }
            }
        }
        for ev in parser.finish() {
            match ev {
                StreamToolEvent::Content(t) => streamed_content.push_str(&t),
                StreamToolEvent::ToolCall { call, .. } => streamed_calls.push(call),
            }
        }
        assert_eq!(streamed_content, batch.content);
        assert_eq!(streamed_calls.len(), 1);
        assert_eq!(streamed_calls[0].function.name, "get_weather");
        let stream_args: Value =
            serde_json::from_str(&streamed_calls[0].function.arguments).expect("valid json");
        assert_eq!(stream_args, args);

        // Empty-name Qwen4 XML block is treated as malformed and kept verbatim.
        let malformed = "<tool_call>\n<function=>\n</function>\n</tool_call>";
        let bad = parse_tool_calls(ChatTemplateFormat::ChatMl, malformed);
        assert!(bad.tool_calls.is_empty());
        assert_eq!(bad.content, malformed);
    }
}
