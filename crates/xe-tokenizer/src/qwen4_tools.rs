// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Qwen4 (`Qwen4-35B-A3B`) native tool-call prompt formatting, line-anchored XML-ish
//! block & parameter scanner, 3-pass safe repair, schema-aware argument decoding,
//! fail-closed error tracking, and `tool_choice` ("required" / named function) token
//! constraint state machine.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io;
use std::sync::Arc;

use serde::Serialize;
use serde_json::ser::Formatter;
use serde_json::{Map, Value, json};

use crate::chat::{ChatMessage, EncodeSegment};
use crate::structured::{MASK_WORDS, VocabConstraintIndex};
use crate::tools::{
    ParsedToolOutput, ResolvedToolChoice, StreamToolEvent, ToolCall, ToolDefinition,
};
use crate::{Result, Tokenizer, TokenizerError};

pub const QWEN4_TOOL_OPEN: &str = "<tool_call>";
pub const QWEN4_TOOL_CLOSE: &str = "</tool_call>";
const FUNCTION_HEADERS: [&str; 3] = ["\n<function=", "\r\n<function=", "<function="];
const MAX_HEADER_LEN: usize = 13; // "\r\n<function=".len()
const CALL_END_COMPACT: &str = "</function></tool_call>";
const CALL_END_LF: &str = "</function>\n</tool_call>";
const CALL_END_CRLF: &str = "</function>\r\n</tool_call>";
const CALL_END_OVERLAP: usize = CALL_END_CRLF.len() - 1; // 24 bytes

/// Typed fail-closed error for Qwen4 tool-call parsing (matches SGLang `qwen4_detector.py`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4ToolError {
    Incomplete,
    Malformed(&'static str),
}

impl Qwen4ToolError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Incomplete => "incomplete_tool_call",
            Self::Malformed(_) => "malformed_tool_call",
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::Incomplete => {
                "Incomplete Qwen4 tool call: the output ended inside a <tool_call> block".to_owned()
            }
            Self::Malformed(reason) => format!("Malformed Qwen4 tool call: {reason}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Python-style JSON serialization (`", "` and `": "` separators)
// ---------------------------------------------------------------------------

struct PythonJsonFormatter;

impl Formatter for PythonJsonFormatter {
    #[inline]
    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    #[inline]
    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    #[inline]
    fn begin_object_value<W>(&mut self, writer: &mut W) -> io::Result<()>
    where
        W: ?Sized + io::Write,
    {
        writer.write_all(b": ")
    }
}

/// Serialize a JSON value with Python `json.dumps` default spacing (`", "` and `": "`).
pub fn python_json_dumps<T: Serialize + ?Sized>(value: &T) -> String {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonJsonFormatter);
    if value.serialize(&mut ser).is_ok() {
        String::from_utf8(buf).unwrap_or_default()
    } else {
        String::new()
    }
}

// ---------------------------------------------------------------------------
// Prompt segment builders (`encoding_qwen4.py`)
// ---------------------------------------------------------------------------

/// Render Turn-0 `# Tools` segments for `ChatTemplateFormat::Qwen4`.
pub fn render_qwen4_tools_segments(
    tools: &[ToolDefinition],
    choice: &ResolvedToolChoice,
) -> Vec<EncodeSegment> {
    if tools.is_empty() || matches!(choice, ResolvedToolChoice::None) {
        return Vec::new();
    }
    let mut segs = Vec::with_capacity(tools.len() * 2 + 5);
    segs.push(EncodeSegment::special(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    ));
    for tool in tools {
        let mut fn_obj = Map::new();
        fn_obj.insert("name".to_owned(), Value::String(tool.function.name.clone()));
        if let Some(desc) = &tool.function.description {
            fn_obj.insert("description".to_owned(), Value::String(desc.clone()));
        }
        if let Some(params) = &tool.function.parameters {
            fn_obj.insert("parameters".to_owned(), params.clone());
        }
        if let Some(strict) = tool.function.strict {
            fn_obj.insert("strict".to_owned(), Value::Bool(strict));
        }
        let mut wrapper = Map::new();
        wrapper.insert("type".to_owned(), Value::String("function".to_owned()));
        wrapper.insert("function".to_owned(), Value::Object(fn_obj));
        segs.push(EncodeSegment::data(python_json_dumps(&Value::Object(
            wrapper,
        ))));
        segs.push(EncodeSegment::special("\n"));
    }
    segs.push(EncodeSegment::special(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    ));
    segs.push(EncodeSegment::special("<tool_call>\n"));
    segs.push(EncodeSegment::data(
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
    ));
    segs.push(EncodeSegment::special("</tool_call>"));
    segs
}

fn format_param_value_as_text(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        other => python_json_dumps(other),
    }
}

fn parse_assistant_call_args_strict(raw_args: Option<&Value>) -> Result<Vec<(String, Value)>> {
    match raw_args {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                return Ok(Vec::new());
            }
            let parsed: Value = serde_json::from_str(s).map_err(|err| {
                TokenizerError::Invalid(format!(
                    "assistant tool_calls[].function.arguments must be valid JSON: {err}"
                ))
            })?;
            parse_assistant_call_args_strict(Some(&parsed))
        }
        Some(Value::Object(map)) => Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        Some(Value::Array(items)) => {
            let mut pairs = Vec::new();
            for item in items {
                let Some(obj) = item.as_object() else {
                    return Err(TokenizerError::Invalid(
                        "assistant tool_calls[].function.arguments array items must be JSON objects"
                            .to_owned(),
                    ));
                };
                for (k, v) in obj {
                    pairs.push((k.clone(), v.clone()));
                }
            }
            Ok(pairs)
        }
        Some(_) => Err(TokenizerError::Invalid(
            "assistant tool_calls[].function.arguments must be a JSON object or JSON string"
                .to_owned(),
        )),
    }
}

/// Render historical assistant `tool_calls` as Qwen4 segments (`S("<tool_call>\n")`, `D(...)`, `S("</tool_call>")`).
pub fn render_qwen4_assistant_tool_calls(raw: &Value) -> Result<Vec<EncodeSegment>> {
    let Some(items) = raw.as_array() else {
        return Err(TokenizerError::Invalid(
            "message `tool_calls` must be a JSON array".to_owned(),
        ));
    };
    let mut segs = Vec::with_capacity(items.len() * 3);
    for item in items {
        let func = item.get("function").unwrap_or(item);
        let Some(name) = func
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        else {
            return Err(TokenizerError::Invalid(
                "each entry in `tool_calls` must contain non-empty `function.name`".to_owned(),
            ));
        };
        let params = parse_assistant_call_args_strict(func.get("arguments"))?;
        let mut body = format!("<function={name}>\n");
        for (k, v) in params {
            body.push_str("<parameter=");
            body.push_str(&k);
            body.push_str(">\n");
            body.push_str(&format_param_value_as_text(&v));
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");
        segs.push(EncodeSegment::special("<tool_call>\n"));
        segs.push(EncodeSegment::data(body));
        segs.push(EncodeSegment::special("</tool_call>"));
    }
    Ok(segs)
}

/// Reorder consecutive `tool` messages to match the preceding assistant turn's `tool_calls` ID order
/// when every message in the run is text-only and carries a matching `tool_call_id`.
pub fn reorder_qwen4_tool_results(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<String, usize> = HashMap::new();
    let mut idx = 0usize;

    while idx < messages.len() {
        let msg = &messages[idx];
        if msg.role == "assistant" {
            id_index.clear();
            if let Some(Value::Array(calls)) = &msg.tool_calls {
                for call in calls {
                    if let Some(id) = call.get("id").and_then(Value::as_str)
                        && !id.is_empty()
                    {
                        let next_pos = id_index.len();
                        id_index.entry(id.to_owned()).or_insert(next_pos);
                    }
                }
            }
            out.push(msg.clone());
            idx += 1;
            continue;
        }
        if msg.role != "tool" {
            if msg.role == "user" {
                id_index.clear();
            }
            out.push(msg.clone());
            idx += 1;
            continue;
        }

        let run_start = idx;
        while idx < messages.len() && messages[idx].role == "tool" {
            idx += 1;
        }
        let run = &messages[run_start..idx];
        if run.len() > 1 && !id_index.is_empty() {
            let mut matched: Vec<(usize, usize)> = Vec::with_capacity(run.len());
            let mut all_ok = true;
            for (offset, item) in run.iter().enumerate() {
                if let Some(tc_id) = item.tool_call_id.as_deref()
                    && let Some(&pos) = id_index.get(tc_id)
                {
                    matched.push((pos, offset));
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                matched.sort_by_key(|&(pos, offset)| (pos, offset));
                for (_, offset) in matched {
                    out.push(run[offset].clone());
                }
                continue;
            }
        }
        out.extend_from_slice(run);
    }
    out
}

// ---------------------------------------------------------------------------
// Schema-aware argument decoding & validation (`qwen4_detector.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum JsonType {
    String,
    Integer,
    Number,
    Boolean,
    Object,
    Array,
    Null,
}

fn all_json_types() -> BTreeSet<JsonType> {
    [
        JsonType::String,
        JsonType::Integer,
        JsonType::Number,
        JsonType::Boolean,
        JsonType::Object,
        JsonType::Array,
        JsonType::Null,
    ]
    .into_iter()
    .collect()
}

fn parse_type_name(name: &str) -> Option<JsonType> {
    match name {
        "string" => Some(JsonType::String),
        "integer" => Some(JsonType::Integer),
        "number" => Some(JsonType::Number),
        "boolean" => Some(JsonType::Boolean),
        "object" => Some(JsonType::Object),
        "array" => Some(JsonType::Array),
        "null" => Some(JsonType::Null),
        _ => None,
    }
}

fn value_json_type(val: &Value) -> JsonType {
    match val {
        Value::Null => JsonType::Null,
        Value::Bool(_) => JsonType::Boolean,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                JsonType::Integer
            } else {
                JsonType::Number
            }
        }
        Value::String(_) => JsonType::String,
        Value::Array(_) => JsonType::Array,
        Value::Object(_) => JsonType::Object,
    }
}

fn type_matches_set(val: &Value, allowed: &BTreeSet<JsonType>) -> bool {
    let vt = value_json_type(val);
    if allowed.contains(&vt) {
        return true;
    }
    if vt == JsonType::Integer && allowed.contains(&JsonType::Number) {
        return true;
    }
    if let Value::Number(n) = val
        && allowed.contains(&JsonType::Integer)
        && let Some(f) = n.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
    {
        return true;
    }
    false
}

fn resolve_local_ref<'a>(ref_str: &str, root: &'a Value) -> Option<&'a Value> {
    if ref_str == "#" {
        return Some(root);
    }
    let pointer = ref_str.strip_prefix("#/")?;
    let mut cur = root;
    for raw_seg in pointer.split('/') {
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&seg)?;
    }
    Some(cur)
}

fn infer_schema_types<'a>(
    schema: &'a Value,
    root: &'a Value,
    open_refs: &mut HashSet<&'a str>,
) -> Option<BTreeSet<JsonType>> {
    let obj = schema.as_object()?;
    let mut constrained: Option<BTreeSet<JsonType>> = None;

    let mut intersect_with = |next: BTreeSet<JsonType>| {
        constrained = Some(match constrained.take() {
            None => next,
            Some(prev) => prev.intersection(&next).copied().collect(),
        });
    };

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str)
        && open_refs.insert(ref_str)
    {
        if let Some(target) = resolve_local_ref(ref_str, root)
            && let Some(ref_types) = infer_schema_types(target, root, open_refs)
        {
            intersect_with(ref_types);
        }
        open_refs.remove(ref_str);
    }

    if let Some(type_val) = obj.get("type") {
        let mut set = BTreeSet::new();
        match type_val {
            Value::String(s) => {
                if let Some(t) = parse_type_name(s) {
                    set.insert(t);
                    if t == JsonType::Number {
                        set.insert(JsonType::Integer);
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Some(s) = item.as_str()
                        && let Some(t) = parse_type_name(s)
                    {
                        set.insert(t);
                        if t == JsonType::Number {
                            set.insert(JsonType::Integer);
                        }
                    }
                }
            }
            _ => {}
        }
        if !set.is_empty() {
            intersect_with(set);
        }
    }

    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = obj.get(kw)
            && !branches.is_empty()
        {
            let mut union_set = BTreeSet::new();
            let mut all_constrained = true;
            for branch in branches {
                if let Some(bt) = infer_schema_types(branch, root, open_refs) {
                    union_set.extend(bt);
                } else {
                    all_constrained = false;
                    break;
                }
            }
            if all_constrained {
                intersect_with(union_set);
            }
        }
    }

    if let Some(Value::Array(branches)) = obj.get("allOf") {
        for branch in branches {
            if let Some(bt) = infer_schema_types(branch, root, open_refs) {
                intersect_with(bt);
            }
        }
    }

    if let Some(Value::Array(vals)) = obj.get("enum")
        && !vals.is_empty()
    {
        let mut set = BTreeSet::new();
        for v in vals {
            let vt = value_json_type(v);
            set.insert(vt);
            if vt == JsonType::Number
                && let Some(f) = v.as_f64()
                && f.fract() == 0.0
            {
                set.insert(JsonType::Integer);
            }
        }
        intersect_with(set);
    }

    if let Some(const_val) = obj.get("const") {
        let mut set = BTreeSet::new();
        let vt = value_json_type(const_val);
        set.insert(vt);
        if vt == JsonType::Number
            && let Some(f) = const_val.as_f64()
            && f.fract() == 0.0
        {
            set.insert(JsonType::Integer);
        }
        intersect_with(set);
    }

    if constrained.is_none() {
        if obj.contains_key("properties") || obj.contains_key("required") {
            let mut s = BTreeSet::new();
            s.insert(JsonType::Object);
            return Some(s);
        }
        if obj.contains_key("items") {
            let mut s = BTreeSet::new();
            s.insert(JsonType::Array);
            return Some(s);
        }
    }
    constrained
}

fn validate_against_schema<'a>(
    val: &Value,
    schema: &'a Value,
    root: &'a Value,
    open_refs: &mut HashSet<&'a str>,
) -> bool {
    let obj = match schema {
        Value::Bool(b) => return *b,
        Value::Object(map) => map,
        _ => return true,
    };

    if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
        if !open_refs.insert(ref_str) {
            return true;
        }
        let ok = resolve_local_ref(ref_str, root)
            .is_none_or(|target| validate_against_schema(val, target, root, open_refs));
        open_refs.remove(ref_str);
        if !ok {
            return false;
        }
    }

    if let Some(const_val) = obj.get("const")
        && !json_values_equal(val, const_val)
    {
        return false;
    }

    if let Some(Value::Array(enum_vals)) = obj.get("enum")
        && !enum_vals.iter().any(|ev| json_values_equal(val, ev))
    {
        return false;
    }

    if let Some(type_val) = obj.get("type") {
        let mut allowed = BTreeSet::new();
        match type_val {
            Value::String(s) => {
                if let Some(t) = parse_type_name(s) {
                    allowed.insert(t);
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Some(s) = item.as_str()
                        && let Some(t) = parse_type_name(s)
                    {
                        allowed.insert(t);
                    }
                }
            }
            _ => allowed = all_json_types(),
        }
        if !allowed.is_empty() && !type_matches_set(val, &allowed) {
            return false;
        }
    }

    if let Some(Value::Array(branches)) = obj.get("anyOf")
        && !branches
            .iter()
            .any(|b| validate_against_schema(val, b, root, open_refs))
    {
        return false;
    }

    if let Some(Value::Array(branches)) = obj.get("oneOf") {
        let matches = branches
            .iter()
            .filter(|b| validate_against_schema(val, b, root, open_refs))
            .count();
        if matches != 1 {
            return false;
        }
    }

    if let Some(Value::Array(branches)) = obj.get("allOf")
        && !branches
            .iter()
            .all(|b| validate_against_schema(val, b, root, open_refs))
    {
        return false;
    }

    match val {
        Value::String(s) => {
            let char_len = s.chars().count() as u64;
            if let Some(min_l) = obj.get("minLength").and_then(Value::as_u64)
                && char_len < min_l
            {
                return false;
            }
            if let Some(max_l) = obj.get("maxLength").and_then(Value::as_u64)
                && char_len > max_l
            {
                return false;
            }
        }
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if let Some(min_v) = obj.get("minimum").and_then(Value::as_f64)
                    && f < min_v
                {
                    return false;
                }
                if let Some(max_v) = obj.get("maximum").and_then(Value::as_f64)
                    && f > max_v
                {
                    return false;
                }
                if let Some(ex_min) = obj.get("exclusiveMinimum").and_then(Value::as_f64)
                    && f <= ex_min
                {
                    return false;
                }
                if let Some(ex_max) = obj.get("exclusiveMaximum").and_then(Value::as_f64)
                    && f >= ex_max
                {
                    return false;
                }
            }
        }
        Value::Array(items) => {
            if let Some(min_i) = obj.get("minItems").and_then(Value::as_u64)
                && (items.len() as u64) < min_i
            {
                return false;
            }
            if let Some(max_i) = obj.get("maxItems").and_then(Value::as_u64)
                && (items.len() as u64) > max_i
            {
                return false;
            }
            if let Some(item_schema) = obj.get("items") {
                for item in items {
                    if !validate_against_schema(item, item_schema, root, open_refs) {
                        return false;
                    }
                }
            }
        }
        Value::Object(map) => {
            if let Some(Value::Array(req)) = obj.get("required") {
                for r in req {
                    if let Some(rk) = r.as_str()
                        && !map.contains_key(rk)
                    {
                        return false;
                    }
                }
            }
            let props = obj.get("properties").and_then(Value::as_object);
            let addl = obj.get("additionalProperties");
            for (k, v) in map {
                if let Some(p_map) = props
                    && let Some(p_schema) = p_map.get(k)
                {
                    if !validate_against_schema(v, p_schema, root, open_refs) {
                        return false;
                    }
                } else if let Some(addl_schema) = addl
                    && !validate_against_schema(v, addl_schema, root, open_refs)
                {
                    return false;
                }
            }
        }
        _ => {}
    }
    true
}

fn json_values_equal(a: &Value, b: &Value) -> bool {
    if a == b {
        return true;
    }
    if let (Value::Number(na), Value::Number(nb)) = (a, b)
        && let (Some(fa), Some(fb)) = (na.as_f64(), nb.as_f64())
    {
        return fa == fb;
    }
    false
}

fn coerce_integral_float(val: Value, types: Option<&BTreeSet<JsonType>>) -> Value {
    if let Some(ts) = types
        && ts.contains(&JsonType::Integer)
        && !ts.contains(&JsonType::Number)
        && let Value::Number(ref n) = val
        && !n.is_i64()
        && !n.is_u64()
        && let Some(f) = n.as_f64()
        && f.is_finite()
        && f.fract() == 0.0
        && f >= (i64::MIN as f64)
        && f < (i64::MAX as f64)
    {
        return json!(f as i64);
    }
    val
}

fn decode_parameter_value(raw: &str, param_schema: Option<&Value>, root_schema: &Value) -> Value {
    let types = param_schema.and_then(|ps| {
        let mut refs = HashSet::new();
        infer_schema_types(ps, root_schema, &mut refs)
    });

    if let Some(ref ts) = types
        && ts.len() == 1
        && ts.contains(&JsonType::String)
    {
        return Value::String(raw.to_owned());
    }

    let raw_str_val = Value::String(raw.to_owned());
    let validates = |candidate: &Value| -> bool {
        param_schema.is_none_or(|ps| {
            let mut refs = HashSet::new();
            validate_against_schema(candidate, ps, root_schema, &mut refs)
        })
    };

    match serde_json::from_str::<Value>(raw) {
        Ok(parsed) => {
            let coerced = coerce_integral_float(parsed, types.as_ref());
            let Some(ref ts) = types else {
                return coerced;
            };
            if ts.contains(&JsonType::String) {
                if matches!(coerced, Value::Null | Value::String(_)) {
                    if !validates(&raw_str_val) && validates(&coerced) {
                        return coerced;
                    }
                    return raw_str_val;
                }
                if type_matches_set(&coerced, ts) && validates(&coerced) {
                    return coerced;
                }
                return raw_str_val;
            }
            if type_matches_set(&coerced, ts) {
                coerced
            } else {
                raw_str_val
            }
        }
        Err(_) => {
            let Some(ref ts) = types else {
                return raw_str_val;
            };
            let stripped = raw.trim();
            let candidate = if stripped.eq_ignore_ascii_case("true")
                && ts.contains(&JsonType::Boolean)
            {
                Some(Value::Bool(true))
            } else if stripped.eq_ignore_ascii_case("false") && ts.contains(&JsonType::Boolean) {
                Some(Value::Bool(false))
            } else if stripped == "None" && ts.contains(&JsonType::Null) {
                Some(Value::Null)
            } else {
                None
            };
            let Some(cand) = candidate else {
                return raw_str_val;
            };
            if ts.contains(&JsonType::String) {
                if !validates(&raw_str_val) && validates(&cand) {
                    cand
                } else {
                    raw_str_val
                }
            } else if validates(&cand) {
                cand
            } else {
                raw_str_val
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3-Pass Line-Anchored Parameter Scanner & Repair (`qwen4_detector.py`)
// ---------------------------------------------------------------------------

struct ParsedParams {
    values: Vec<(String, String)>,
    embedded: HashSet<String>,
}

fn parameter_open_prefix(line: &str) -> Option<(&str, &str)> {
    let rest = line.strip_prefix("<parameter=")?;
    let gt = rest.find('>')?;
    if gt == 0 {
        return None;
    }
    Some((&rest[..gt], &rest[gt + 1..]))
}

fn parameter_open_key(line: &str) -> Option<&str> {
    if line.starts_with("<parameter=") && line.ends_with('>') && line.len() > 12 {
        let key = &line[11..line.len() - 1];
        (!key.contains('>') && !key.contains('<')).then_some(key)
    } else {
        None
    }
}

fn upsert_param(values: &mut Vec<(String, String)>, key: String, val: String) {
    if let Some(existing) = values.iter_mut().find(|(k, _)| k == &key) {
        existing.1 = val;
    } else {
        values.push((key, val));
    }
}

fn read_parameter_lines(
    lines: &[&str],
    declared_props: &HashSet<String>,
    split_keys: &HashSet<String>,
    repair: bool,
    split: bool,
) -> std::result::Result<ParsedParams, Qwen4ToolError> {
    let mut values: Vec<(String, String)> = Vec::new();
    let mut embedded: HashSet<String> = HashSet::new();
    let mut active_key: Option<String> = None;
    let mut value_lines: Vec<&str> = Vec::new();

    for (idx, &line) in lines.iter().enumerate() {
        if let Some(ref cur_key) = active_key {
            if line == "</parameter>" {
                let joined = value_lines.join("\n");
                if let Some(key_done) = active_key.take() {
                    upsert_param(&mut values, key_done, joined);
                }
                value_lines.clear();
                continue;
            }
            if let Some(prefix) = line.strip_suffix("</parameter>") {
                if !prefix.is_empty() {
                    value_lines.push(prefix);
                }
                let joined = value_lines.join("\n");
                if let Some(key_done) = active_key.take() {
                    upsert_param(&mut values, key_done, joined);
                }
                value_lines.clear();
                continue;
            }
            if repair
                && line.starts_with("</parameter")
                && !value_lines.is_empty()
                && lines[idx + 1..]
                    .iter()
                    .find(|rem| !rem.trim().is_empty())
                    .is_none_or(|next| parameter_open_prefix(next).is_some())
            {
                let joined = value_lines.join("\n");
                if let Some(key_done) = active_key.take() {
                    upsert_param(&mut values, key_done, joined);
                }
                value_lines.clear();
                continue;
            }
            if let Some(next_key) = parameter_open_key(line) {
                if split && split_keys.contains(next_key) && !value_lines.is_empty() {
                    let joined = value_lines.join("\n");
                    if let Some(key_done) = active_key.take() {
                        upsert_param(&mut values, key_done, joined);
                    }
                    value_lines.clear();
                    active_key = Some(next_key.to_owned());
                    continue;
                }
                if next_key != cur_key
                    && declared_props.contains(next_key)
                    && !values.iter().any(|(k, _)| k == next_key)
                {
                    embedded.insert(next_key.to_owned());
                }
            }
            value_lines.push(line);
        } else {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(k) = parameter_open_key(line) {
                active_key = Some(k.to_owned());
                value_lines.clear();
            } else if parameter_open_prefix(line).is_some() {
                // Support compact inline `<parameter=k>val</parameter>` (one or more per line)
                // as well as inline-start `<parameter=k>first_line`.
                let mut cursor = line;
                while !cursor.trim().is_empty() {
                    let cur_trim = cursor.trim_start();
                    let Some((k, after_gt)) = parameter_open_prefix(cur_trim) else {
                        return Err(Qwen4ToolError::Malformed(
                            "unexpected text outside <parameter=...> block",
                        ));
                    };
                    if let Some(close_pos) = after_gt.find("</parameter>") {
                        let inline_val = &after_gt[..close_pos];
                        upsert_param(&mut values, k.to_owned(), inline_val.to_owned());
                        cursor = &after_gt[close_pos + "</parameter>".len()..];
                    } else {
                        active_key = Some(k.to_owned());
                        value_lines.clear();
                        if !after_gt.is_empty() {
                            value_lines.push(after_gt);
                        }
                        break;
                    }
                }
            } else {
                return Err(Qwen4ToolError::Malformed(
                    "unexpected text outside <parameter=...> block",
                ));
            }
        }
    }

    if let Some(cur_key) = active_key {
        if repair
            && value_lines
                .last()
                .is_some_and(|last| !last.starts_with("</"))
        {
            upsert_param(&mut values, cur_key, value_lines.join("\n"));
        } else {
            return Err(Qwen4ToolError::Malformed(
                "missing </parameter> closing line",
            ));
        }
    }

    Ok(ParsedParams { values, embedded })
}

fn decode_params_map(
    params: &[(String, String)],
    root_schema: Option<&Value>,
) -> Map<String, Value> {
    let empty_root = Value::Object(Map::new());
    let root = root_schema.unwrap_or(&empty_root);
    let props = root.get("properties").and_then(Value::as_object);
    let addl = root.get("additionalProperties");

    let mut out = Map::new();
    for (key, raw) in params {
        let p_schema = props
            .and_then(|pm| pm.get(key))
            .or_else(|| addl.filter(|v| v.is_object() || v.is_boolean()));
        let decoded = decode_parameter_value(raw, p_schema, root);
        out.insert(key.clone(), decoded);
    }
    out
}

fn parse_one_qwen4_block(
    name_line: &str,
    body_opt: Option<&str>,
    tools: Option<&[ToolDefinition]>,
) -> std::result::Result<ToolCall, Qwen4ToolError> {
    let Some(body_raw) = body_opt else {
        return Err(Qwen4ToolError::Incomplete);
    };
    let clean_name_line = name_line.strip_suffix('\r').unwrap_or(name_line);
    let Some(raw_fn_name) = clean_name_line.strip_suffix('>') else {
        return Err(Qwen4ToolError::Malformed(
            "missing `>` on <function=...> header line",
        ));
    };
    let fn_name = raw_fn_name.trim();
    if fn_name.is_empty() || fn_name.contains('<') || fn_name.contains('>') {
        return Err(Qwen4ToolError::Malformed(
            "invalid function name in <function=...>",
        ));
    }

    let matched_tool = tools.and_then(|list| list.iter().find(|t| t.function.name == fn_name));
    if let Some(list) = tools
        && !list.is_empty()
        && matched_tool.is_none()
    {
        return Err(Qwen4ToolError::Malformed("unknown tool function name"));
    }

    let root_schema = matched_tool.and_then(|t| t.function.parameters.as_ref());
    let declared_props: HashSet<String> = root_schema
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object)
        .map(|m| m.keys().cloned().collect())
        .unwrap_or_default();
    let required_keys: HashSet<String> = root_schema
        .and_then(|s| s.get("required"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();

    let normalized = body_raw.replace("\r\n", "\n");
    let args_map = if normalized.is_empty() || normalized.chars().all(char::is_whitespace) {
        Map::new()
    } else {
        let mut lines: Vec<&str> = normalized.split('\n').collect();
        if lines.last() == Some(&"") {
            lines.pop();
        }
        let empty_set = HashSet::new();
        let base_res = read_parameter_lines(&lines, &declared_props, &empty_set, false, false)
            .or_else(|_| read_parameter_lines(&lines, &declared_props, &empty_set, true, false));

        match base_res {
            Ok(parsed) => {
                let mut chosen = decode_params_map(&parsed.values, root_schema);
                let unopened: HashSet<String> = parsed
                    .embedded
                    .intersection(&required_keys)
                    .filter(|k| !chosen.contains_key(*k))
                    .cloned()
                    .collect();
                if !unopened.is_empty()
                    && let Some(schema) = root_schema
                    && let Ok(split_parsed) =
                        read_parameter_lines(&lines, &declared_props, &unopened, true, true)
                {
                    let split_map = decode_params_map(&split_parsed.values, root_schema);
                    let mut refs = HashSet::new();
                    if validate_against_schema(
                        &Value::Object(split_map.clone()),
                        schema,
                        schema,
                        &mut refs,
                    ) {
                        chosen = split_map;
                    }
                }
                chosen
            }
            Err(err2) => {
                let split_parsed =
                    read_parameter_lines(&lines, &declared_props, &declared_props, true, true)
                        .map_err(|_| err2)?;
                decode_params_map(&split_parsed.values, root_schema)
            }
        }
    };

    let args_val = Value::Object(args_map);
    if let Some(tool) = matched_tool
        && tool.function.strict == Some(true)
        && let Some(schema) = root_schema
    {
        let mut refs = HashSet::new();
        if !validate_against_schema(&args_val, schema, schema, &mut refs) {
            return Err(Qwen4ToolError::Malformed(
                "decoded arguments failed strict JSON Schema validation",
            ));
        }
    }

    let serialized = serde_json::to_string(&args_val).unwrap_or_else(|_| "{}".to_owned());
    Ok(ToolCall::function(fn_name, serialized))
}

// ---------------------------------------------------------------------------
// Incremental Line-Anchored Block Scanner (Shared by Batch & Streaming)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct Qwen4ToolStreamScanner {
    tools: Option<Vec<ToolDefinition>>,
    pending: String,
    in_block: bool,
    name_line: Option<String>,
    body_buf: String,
    after_block: bool,
    held_space: String,
    next_index: usize,
    max_calls: usize,
    first_error: Option<Qwen4ToolError>,
}

impl Qwen4ToolStreamScanner {
    pub fn new(tools: Option<Vec<ToolDefinition>>) -> Self {
        Self {
            tools,
            pending: String::new(),
            in_block: false,
            name_line: None,
            body_buf: String::new(),
            after_block: false,
            held_space: String::new(),
            next_index: 0,
            max_calls: usize::MAX,
            first_error: None,
        }
    }

    pub fn set_max_calls(&mut self, max_calls: usize) {
        self.max_calls = max_calls;
    }

    pub fn emitted_tool_calls(&self) -> usize {
        self.next_index
    }

    pub fn error(&self) -> Option<&Qwen4ToolError> {
        self.first_error.as_ref()
    }

    fn record_error(&mut self, err: Qwen4ToolError) {
        if self.first_error.is_none() {
            self.first_error = Some(err);
        }
    }

    fn emit_text_chunk(&mut self, text: &str, events: &mut Vec<StreamToolEvent>) {
        if text.is_empty() {
            return;
        }
        if self.after_block {
            if text.chars().all(char::is_whitespace) {
                self.held_space.push_str(text);
                return;
            }
            self.after_block = false;
            let mut combined = std::mem::take(&mut self.held_space);
            combined.push_str(text);
            events.push(StreamToolEvent::Content(combined));
        } else {
            events.push(StreamToolEvent::Content(text.to_owned()));
        }
    }

    fn handle_block(
        &mut self,
        name_line: String,
        body: Option<String>,
        events: &mut Vec<StreamToolEvent>,
    ) {
        self.held_space.clear();
        self.after_block = true;
        match parse_one_qwen4_block(&name_line, body.as_deref(), self.tools.as_deref()) {
            Ok(call) => {
                if self.next_index < self.max_calls {
                    let idx = self.next_index;
                    self.next_index += 1;
                    events.push(StreamToolEvent::ToolCall { index: idx, call });
                }
            }
            Err(err) => self.record_error(err),
        }
    }

    fn find_call_end(body: &str, search_from: usize) -> Option<(usize, usize)> {
        let slice = &body[search_from..];
        let mut best: Option<(usize, usize)> = None;
        for marker in [CALL_END_COMPACT, CALL_END_LF, CALL_END_CRLF] {
            if let Some(p) = slice.find(marker) {
                let cand = (search_from + p, marker.len());
                best = Some(match best {
                    Some(prev) if prev.0 <= cand.0 => prev,
                    _ => cand,
                });
            }
        }
        best
    }

    pub fn push(&mut self, chunk: &str) -> Vec<StreamToolEvent> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(chunk);
        let mut events = Vec::new();

        loop {
            if self.in_block {
                if self.name_line.is_none() {
                    let nl_idx = self.pending.find('\n');
                    let gt_idx = self.pending.find('>');
                    match (gt_idx, nl_idx) {
                        (Some(g), Some(n)) if g < n => {
                            self.name_line = Some(self.pending[..=g].to_owned());
                            let mut drain_to = g + 1;
                            if self.pending[drain_to..].starts_with("\r\n") {
                                drain_to += 2;
                            } else if self.pending[drain_to..].starts_with('\n') {
                                drain_to += 1;
                            }
                            self.pending.drain(..drain_to);
                        }
                        (Some(g), None) => {
                            // Compact header `<function=name><parameter=...>` with no newline yet:
                            // if there is a following byte that isn't `\r`/`\n`, close header immediately;
                            // otherwise wait briefly for `\n` or EOF.
                            let rest = &self.pending[g + 1..];
                            if !rest.is_empty()
                                && !rest.starts_with('\r')
                                && !rest.starts_with('\n')
                            {
                                self.name_line = Some(self.pending[..=g].to_owned());
                                self.pending.drain(..=g);
                            } else {
                                break;
                            }
                        }
                        (_, Some(n)) => {
                            self.name_line = Some(self.pending[..n].to_owned());
                            self.pending.drain(..n + 1);
                        }
                        (None, None) => break,
                    }
                }
                let prev_len = self.body_buf.len();
                self.body_buf.push_str(&self.pending);
                self.pending.clear();
                let mut search_from = prev_len.saturating_sub(CALL_END_OVERLAP);
                while search_from > 0 && !self.body_buf.is_char_boundary(search_from) {
                    search_from -= 1;
                }
                if let Some((end_pos, end_len)) = Self::find_call_end(&self.body_buf, search_from) {
                    let body = self.body_buf[..end_pos].to_owned();
                    let remainder = self.body_buf[end_pos + end_len..].to_owned();
                    self.body_buf.clear();
                    let name_line = self.name_line.take().unwrap_or_default();
                    self.in_block = false;
                    self.pending = remainder;
                    self.handle_block(name_line, Some(body), &mut events);
                    continue;
                }
                break;
            }

            if let Some(open_pos) = self.pending.find(QWEN4_TOOL_OPEN) {
                if open_pos > 0 {
                    let prefix = self.pending[..open_pos].to_owned();
                    self.emit_text_chunk(&prefix, &mut events);
                    self.pending.drain(..open_pos);
                }
                let after = &self.pending[QWEN4_TOOL_OPEN.len()..];
                let matched_hdr = FUNCTION_HEADERS
                    .iter()
                    .copied()
                    .find(|hdr| after.starts_with(hdr));
                if let Some(hdr) = matched_hdr {
                    self.pending.drain(..QWEN4_TOOL_OPEN.len() + hdr.len());
                    self.in_block = true;
                    self.name_line = None;
                    self.body_buf.clear();
                    continue;
                }
                if after.len() < MAX_HEADER_LEN
                    && FUNCTION_HEADERS.iter().any(|hdr| hdr.starts_with(after))
                {
                    // Undecided `<tool_call>` header across chunk boundary: wait for more bytes.
                    break;
                }
                // Not followed by `\r?\n<function=`: emit `<tool_call>` as literal prose!
                self.pending.drain(..QWEN4_TOOL_OPEN.len());
                self.emit_text_chunk(QWEN4_TOOL_OPEN, &mut events);
                continue;
            }

            let hold = trailing_prefix_len(&self.pending, QWEN4_TOOL_OPEN);
            let emit_len = self.pending.len() - hold;
            if emit_len > 0 {
                let ready = self.pending[..emit_len].to_owned();
                self.pending.drain(..emit_len);
                self.emit_text_chunk(&ready, &mut events);
            }
            break;
        }

        events
    }

    pub fn finish(&mut self) -> Vec<StreamToolEvent> {
        let mut events = Vec::new();
        if self.in_block {
            let name_line = self.name_line.take().unwrap_or_default();
            self.body_buf.clear();
            self.pending.clear();
            self.in_block = false;
            self.handle_block(name_line, None, &mut events);
        } else if self.pending.starts_with(QWEN4_TOOL_OPEN) {
            let after = &self.pending[QWEN4_TOOL_OPEN.len()..];
            if FUNCTION_HEADERS.iter().any(|hdr| hdr.starts_with(after)) {
                self.pending.clear();
                self.handle_block(String::new(), None, &mut events);
            } else {
                let rem = std::mem::take(&mut self.pending);
                self.emit_text_chunk(&rem, &mut events);
            }
        } else if !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            self.emit_text_chunk(&rem, &mut events);
        }
        // Trailing whitespace after a tool block is dropped on EOF.
        self.held_space.clear();
        events
    }
}

fn trailing_prefix_len(haystack: &str, tag: &str) -> usize {
    let max_len = haystack.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = haystack.len() - len;
        if haystack.is_char_boundary(start) && tag.starts_with(&haystack[start..]) {
            return len;
        }
    }
    0
}

/// Parse a complete Qwen4 assistant generation into `(ParsedToolOutput, Option<Qwen4ToolError>)`.
pub fn parse_qwen4_tool_calls(
    text: &str,
    tools: Option<&[ToolDefinition]>,
) -> (ParsedToolOutput, Option<Qwen4ToolError>) {
    let mut scanner = Qwen4ToolStreamScanner::new(tools.map(<[ToolDefinition]>::to_vec));
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for ev in scanner.push(text).into_iter().chain(scanner.finish()) {
        match ev {
            StreamToolEvent::Content(c) => content.push_str(&c),
            StreamToolEvent::ToolCall { call, .. } => tool_calls.push(call),
        }
    }
    (
        ParsedToolOutput {
            content,
            tool_calls,
        },
        scanner.error().cloned(),
    )
}

// ---------------------------------------------------------------------------
// Qwen4 `tool_choice` ("required" / named function) Token Constraint
// ---------------------------------------------------------------------------

/// Constrained decoding automaton for `tool_choice="required"` or named function on Qwen4:
/// 1. Unconstrained during `<think>...</think>` until `</think>` (`248069`).
/// 2. Immediately after `</think>`, forces `<tool_call>` (`248058`) followed by one of the
///    allowed `\n<function={name}>\n` token prefixes.
/// 3. Unconstrained inside the parameter body until `</tool_call>` (`248059`).
/// 4. If `parallel_tool_calls == false`, forces primary EOS (`<|im_end|>`) after the first `</tool_call>`.
pub struct Qwen4ToolChoiceConstraint {
    vocab_len: usize,
    in_thinking: bool,
    think_end_id: Option<u32>,
    tool_open_id: u32,
    tool_close_id: u32,
    eos_ids: Vec<u32>,
    newline_id: Option<u32>,
    allowed_header_seqs: Vec<Vec<u32>>,
    parallel_tool_calls: bool,
    phase: ToolChoicePhase,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolChoicePhase {
    BeforeFirstOpen { allowed_newlines: u8 },
    InHeader { matched: Vec<u32> },
    InBody,
    AfterClose { allowed_newlines: u8 },
    Done,
}

impl Qwen4ToolChoiceConstraint {
    pub fn build(
        tokenizer: &Tokenizer,
        vocab: &Arc<VocabConstraintIndex>,
        tools: &[ToolDefinition],
        choice: &ResolvedToolChoice,
        thinking_enabled: bool,
        parallel_tool_calls: bool,
    ) -> Option<Self> {
        let allowed_names: Vec<&str> = match choice {
            ResolvedToolChoice::Required => {
                tools.iter().map(|t| t.function.name.as_str()).collect()
            }
            ResolvedToolChoice::Function(name) => vec![name.as_str()],
            _ => return None,
        };
        if allowed_names.is_empty() {
            return None;
        }
        let tool_open_id = tokenizer.token_to_id(QWEN4_TOOL_OPEN)?;
        let tool_close_id = tokenizer.token_to_id(QWEN4_TOOL_CLOSE)?;
        let eos_ids = tokenizer.eos_token_ids().to_vec();
        if eos_ids.is_empty() {
            return None;
        }
        let think_end_id = tokenizer.token_to_id("</think>");
        let newline_id = tokenizer
            .encode_plain("\n")
            .ok()
            .and_then(|ids| (ids.len() == 1).then(|| ids[0]));

        let mut allowed_header_seqs = Vec::with_capacity(allowed_names.len());
        for name in allowed_names {
            let hdr = format!("\n<function={name}>\n");
            let seq = tokenizer.encode_plain(&hdr).ok()?;
            if seq.is_empty() {
                return None;
            }
            allowed_header_seqs.push(seq);
        }

        Some(Self {
            vocab_len: vocab.vocab_len(),
            in_thinking: thinking_enabled,
            think_end_id,
            tool_open_id,
            tool_close_id,
            eos_ids,
            newline_id,
            allowed_header_seqs,
            parallel_tool_calls,
            phase: ToolChoicePhase::BeforeFirstOpen {
                allowed_newlines: 2,
            },
        })
    }

    #[inline]
    fn allow_token(bitmask: &mut [u32], vocab_len: usize, tid: u32) {
        let idx = tid as usize;
        if idx < vocab_len && (idx >> 5) < MASK_WORDS {
            bitmask[idx >> 5] |= 1u32 << (idx & 31);
        }
    }

    pub fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        if self.in_thinking {
            return false;
        }
        match &self.phase {
            ToolChoicePhase::BeforeFirstOpen { allowed_newlines } => {
                bitmask.fill(0);
                Self::allow_token(bitmask, self.vocab_len, self.tool_open_id);
                if *allowed_newlines > 0
                    && let Some(nl) = self.newline_id
                {
                    Self::allow_token(bitmask, self.vocab_len, nl);
                }
                true
            }
            ToolChoicePhase::InHeader { matched } => {
                bitmask.fill(0);
                let step = matched.len();
                for seq in &self.allowed_header_seqs {
                    if seq.len() > step && seq[..step] == matched[..] {
                        Self::allow_token(bitmask, self.vocab_len, seq[step]);
                    }
                }
                true
            }
            ToolChoicePhase::InBody | ToolChoicePhase::Done => false,
            ToolChoicePhase::AfterClose { allowed_newlines } => {
                bitmask.fill(0);
                for &eid in &self.eos_ids {
                    Self::allow_token(bitmask, self.vocab_len, eid);
                }
                if *allowed_newlines > 0
                    && let Some(nl) = self.newline_id
                {
                    Self::allow_token(bitmask, self.vocab_len, nl);
                }
                if self.parallel_tool_calls {
                    Self::allow_token(bitmask, self.vocab_len, self.tool_open_id);
                }
                true
            }
        }
    }

    pub fn advance_token(&mut self, token_id: u32) {
        if self.in_thinking {
            if Some(token_id) == self.think_end_id {
                self.in_thinking = false;
            }
            return;
        }
        match &mut self.phase {
            ToolChoicePhase::BeforeFirstOpen { allowed_newlines } => {
                if token_id == self.tool_open_id {
                    self.phase = ToolChoicePhase::InHeader {
                        matched: Vec::new(),
                    };
                } else if Some(token_id) == self.newline_id && *allowed_newlines > 0 {
                    *allowed_newlines -= 1;
                }
            }
            ToolChoicePhase::InHeader { matched } => {
                matched.push(token_id);
                let has_longer = self
                    .allowed_header_seqs
                    .iter()
                    .any(|seq| seq.len() > matched.len() && seq.starts_with(matched));
                if !has_longer {
                    self.phase = ToolChoicePhase::InBody;
                }
            }
            ToolChoicePhase::InBody => {
                if token_id == self.tool_close_id {
                    self.phase = ToolChoicePhase::AfterClose {
                        allowed_newlines: 2,
                    };
                }
            }
            ToolChoicePhase::AfterClose { allowed_newlines } => {
                if token_id == self.tool_open_id {
                    self.phase = ToolChoicePhase::InHeader {
                        matched: Vec::new(),
                    };
                } else if self.eos_ids.contains(&token_id) {
                    self.phase = ToolChoicePhase::Done;
                } else if Some(token_id) == self.newline_id && *allowed_newlines > 0 {
                    *allowed_newlines -= 1;
                }
            }
            ToolChoicePhase::Done => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::FunctionDefinition;

    fn sample_tools() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                kind: "function".to_owned(),
                function: FunctionDefinition {
                    name: "get_weather".to_owned(),
                    description: Some("Lookup weather".to_owned()),
                    parameters: Some(json!({
                        "type": "object",
                        "properties": {
                            "zip": {"type": "string"},
                            "days": {"type": "integer"},
                            "include_hourly": {"type": "boolean"},
                            "tag": {"type": ["string", "null"]},
                            "filter": {"type": "object", "required": ["env"]}
                        },
                        "required": ["zip"],
                        "additionalProperties": false
                    })),
                    strict: Some(true),
                    namespace: None,
                },
                namespace: None,
            },
            ToolDefinition {
                kind: "function".to_owned(),
                function: FunctionDefinition {
                    name: "run_code".to_owned(),
                    description: None,
                    parameters: Some(json!({
                        "type": "object",
                        "properties": {
                            "code": {"type": "string"},
                            "timeout": {"type": ["integer", "string"]}
                        },
                        "required": ["code"]
                    })),
                    strict: None,
                    namespace: None,
                },
                namespace: None,
            },
        ]
    }

    #[test]
    fn qwen4_schema_aware_decoding_preserves_strings_and_types() {
        let tools = sample_tools();
        let raw = "Checking:\n<tool_call>\n<function=get_weather>\n\
            <parameter=zip>\n07501\n</parameter>\n\
            <parameter=days>\n3\n</parameter>\n\
            <parameter=include_hourly>\nTrue\n</parameter>\n\
            <parameter=tag>\nnull\n</parameter>\n\
            </function>\n</tool_call>\n";
        let (parsed, err) = parse_qwen4_tool_calls(raw, Some(&tools));
        assert_eq!(err, None);
        assert_eq!(parsed.content, "Checking:\n");
        assert_eq!(parsed.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["zip"], Value::String("07501".to_owned()));
        assert_eq!(args["days"], json!(3));
        assert_eq!(args["include_hourly"], json!(true));
        // Union `["string", "null"]` keeps literal `"null"` as string!
        assert_eq!(args["tag"], Value::String("null".to_owned()));
    }

    #[test]
    fn qwen4_repairs_missing_and_typoed_parameter_closers_and_fails_closed() {
        let tools = sample_tools();
        // Typoed `</parameter1>` and missing final `</parameter>` before `</function>`
        let repaired_raw = "<tool_call>\n<function=run_code>\n\
            <parameter=code>\nx = '</tool_call>'\nprint(x)\n</parameter1>\n\
            <parameter=timeout>\n30\n\
            </function>\n</tool_call>";
        let (parsed, err) = parse_qwen4_tool_calls(repaired_raw, Some(&tools));
        assert_eq!(err, None);
        assert_eq!(parsed.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
        assert_eq!(args["code"], "x = '</tool_call>'\nprint(x)");
        assert_eq!(args["timeout"], json!(30));

        // Unclosed `<tool_call>` NEVER leaks to content and sets `Incomplete`
        let incomplete_raw = "Prefix text.<tool_call>\n<function=run_code>\n<parameter=code>\n1+1";
        let (inc_out, inc_err) = parse_qwen4_tool_calls(incomplete_raw, Some(&tools));
        assert_eq!(inc_out.content, "Prefix text.");
        assert!(inc_out.tool_calls.is_empty());
        assert_eq!(inc_err, Some(Qwen4ToolError::Incomplete));

        // Inline `<tool_call>` in prose without `\n<function=` stays ordinary content
        let prose = "Mentioning <tool_call> inline in prose is fine.";
        let (prose_out, prose_err) = parse_qwen4_tool_calls(prose, Some(&tools));
        assert_eq!(prose_err, None);
        assert_eq!(prose_out.content, prose);
    }

    #[test]
    fn qwen4_streaming_char_by_char_matches_batch_and_suppresses_interblock_ws() {
        let tools = sample_tools();
        let raw = "pre <tool_call>\n<function=run_code>\n<parameter=code>\na\n</parameter>\n</function>\n</tool_call>\n\n\
            <tool_call>\n<function=run_code>\n<parameter=code>\nb\n</parameter>\n</function>\n</tool_call>\n";
        let mut scanner = Qwen4ToolStreamScanner::new(Some(tools.clone()));
        let mut stream_content = String::new();
        let mut stream_calls = Vec::new();
        for ch in raw.chars() {
            let mut b = [0u8; 4];
            for ev in scanner.push(ch.encode_utf8(&mut b)) {
                match ev {
                    StreamToolEvent::Content(t) => stream_content.push_str(&t),
                    StreamToolEvent::ToolCall { call, .. } => stream_calls.push(call),
                }
            }
        }
        for ev in scanner.finish() {
            match ev {
                StreamToolEvent::Content(t) => stream_content.push_str(&t),
                StreamToolEvent::ToolCall { call, .. } => stream_calls.push(call),
            }
        }
        assert_eq!(scanner.error(), None);
        assert_eq!(stream_content, "pre ");
        assert_eq!(stream_calls.len(), 2);
    }

    #[test]
    fn qwen4_parses_compact_mimo_qwen35_tool_calls_batch_and_streaming() {
        let tools = sample_tools();
        for raw in [
            "<tool_call>\n<function=get_weather>\n<parameter=zip>07501</parameter>\n<parameter=days>3</parameter>\n</function></tool_call>",
            "<tool_call><function=get_weather><parameter=zip>07501</parameter><parameter=days>3</parameter></function></tool_call>",
        ] {
            let (parsed, err) = parse_qwen4_tool_calls(raw, Some(&tools));
            assert_eq!(err, None, "raw={raw}");
            assert_eq!(parsed.tool_calls.len(), 1, "raw={raw}");
            assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
            let args: Value =
                serde_json::from_str(&parsed.tool_calls[0].function.arguments).unwrap();
            assert_eq!(args["zip"], Value::String("07501".to_owned()));
            assert_eq!(args["days"], json!(3));

            let mut scanner = Qwen4ToolStreamScanner::new(Some(tools.clone()));
            let mut stream_calls = Vec::new();
            for ch in raw.chars() {
                let mut b = [0u8; 4];
                for ev in scanner.push(ch.encode_utf8(&mut b)) {
                    if let StreamToolEvent::ToolCall { call, .. } = ev {
                        stream_calls.push(call);
                    }
                }
            }
            for ev in scanner.finish() {
                if let StreamToolEvent::ToolCall { call, .. } = ev {
                    stream_calls.push(call);
                }
            }
            assert_eq!(scanner.error(), None, "stream raw={raw}");
            assert_eq!(stream_calls.len(), 1, "stream raw={raw}");
        }
    }
}
