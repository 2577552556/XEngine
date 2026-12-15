// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! OpenAI `response_format` (`text` | `json_object` | `json_schema`) parsing, JSON Schema
//! validation/compilation, and incremental byte-level constrained-decoding bitmask generation.
//!
//! This module implements a deterministic, zero-external-dependency pushdown FSM that operates
//! over raw decoded token bytes, supporting multi-character BPE tokens, multi-byte UTF-8
//! codepoints split across tokens, optional `<think>...</think>` reasoning prefixes, and
//! fast first-byte bucketed vocabulary masking.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Result, THINK_END_TOKEN, Tokenizer, TokenizerError};

/// Maximum vocabulary ID covered by `fill_allowed_mask` (matches `xe_wire::MAX_LOGIT_MASK_VOCAB`).
pub const MAX_MASK_VOCAB: usize = 262_144;
/// Number of `u32` words in a full vocabulary bitmask (`MAX_MASK_VOCAB / 32 = 8192`).
pub const MASK_WORDS: usize = MAX_MASK_VOCAB / 32;
/// Maximum simultaneous parser branches kept alive for `anyOf` / `oneOf` / `enum`.
const MAX_BRANCHES: usize = 64;
/// Maximum JSON Schema nesting / `$ref` expansion depth.
const MAX_SCHEMA_DEPTH: usize = 32;

/// Parsed and validated OpenAI `response_format` specification.
#[derive(Debug, Clone, PartialEq)]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema(JsonSchemaConfig),
}

/// Validated `response_format.json_schema` payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonSchemaConfig {
    pub name: String,
    pub description: Option<String>,
    pub schema: Value,
    pub strict: Option<bool>,
}

/// Parse and validate an OpenAI `response_format` JSON value.
///
/// Supports:
/// - `{"type": "text"}`
/// - `{"type": "json_object"}`
/// - `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}, ...}}`
///
/// Unknown fields, unsupported `type` values, or unsupported JSON Schema keywords are
/// explicitly rejected with [`TokenizerError::Invalid`] or [`TokenizerError::Unsupported`].
pub fn parse_response_format(
    value: &Value,
) -> Result<(ResponseFormat, Option<CompiledJsonSchema>)> {
    let obj = value.as_object().ok_or_else(|| {
        TokenizerError::Invalid("response_format must be a JSON object".to_owned())
    })?;
    let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        TokenizerError::Invalid("response_format.type must be a non-empty string".to_owned())
    })?;

    for key in obj.keys() {
        match (kind, key.as_str()) {
            (_, "type") => {}
            ("json_schema", "json_schema") => {}
            _ => {
                return Err(TokenizerError::Invalid(format!(
                    "unsupported response_format field `{key}` for type `{kind}`"
                )));
            }
        }
    }

    match kind {
        "text" => Ok((ResponseFormat::Text, None)),
        "json_object" => {
            let compiled = CompiledJsonSchema::any_object();
            Ok((ResponseFormat::JsonObject, Some(compiled)))
        }
        "json_schema" => {
            let js_val = obj.get("json_schema").ok_or_else(|| {
                TokenizerError::Invalid(
                    "response_format.json_schema is required when type is `json_schema`".to_owned(),
                )
            })?;
            let js_obj = js_val.as_object().ok_or_else(|| {
                TokenizerError::Invalid(
                    "response_format.json_schema must be a JSON object".to_owned(),
                )
            })?;
            for key in js_obj.keys() {
                if !matches!(key.as_str(), "name" | "description" | "schema" | "strict") {
                    return Err(TokenizerError::Invalid(format!(
                        "unsupported response_format.json_schema field `{key}`"
                    )));
                }
            }
            let name = js_obj
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    TokenizerError::Invalid(
                        "response_format.json_schema.name must be a non-empty string".to_owned(),
                    )
                })?
                .to_owned();
            let description = match js_obj.get("description") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.clone()),
                Some(_) => {
                    return Err(TokenizerError::Invalid(
                        "response_format.json_schema.description must be a string".to_owned(),
                    ));
                }
            };
            let strict = match js_obj.get("strict") {
                None | Some(Value::Null) => None,
                Some(Value::Bool(b)) => Some(*b),
                Some(_) => {
                    return Err(TokenizerError::Invalid(
                        "response_format.json_schema.strict must be a boolean".to_owned(),
                    ));
                }
            };
            let schema = js_obj
                .get("schema")
                .ok_or_else(|| {
                    TokenizerError::Invalid(
                        "response_format.json_schema.schema is required".to_owned(),
                    )
                })?
                .clone();
            if !schema.is_object() {
                return Err(TokenizerError::Invalid(
                    "response_format.json_schema.schema must be a JSON object".to_owned(),
                ));
            }
            let compiled = CompiledJsonSchema::compile(&schema)?;
            Ok((
                ResponseFormat::JsonSchema(JsonSchemaConfig {
                    name,
                    description,
                    schema,
                    strict,
                }),
                Some(compiled),
            ))
        }
        other => Err(TokenizerError::Unsupported(format!(
            "unsupported response_format.type `{other}` (supported: `text`, `json_object`, `json_schema`)"
        ))),
    }
}

/// Additional-properties policy for an object schema node.
#[derive(Debug, Clone, PartialEq, Eq)]
enum AdditionalProps {
    False,
    Any,
    Schema(usize),
}

/// Compiled JSON Schema IR node stored inside [`CompiledJsonSchema`].
#[derive(Debug, Clone, PartialEq)]
enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String,
    ExactLiteral(Arc<[u8]>),
    ExactString(Arc<[u8]>),
    Object {
        properties: BTreeMap<String, usize>,
        required: Vec<String>,
        additional_properties: AdditionalProps,
    },
    Array {
        items: Option<usize>,
        min_items: usize,
        max_items: Option<usize>,
    },
    AnyOf(Vec<usize>),
}

/// Maximum cached `(vocab_ptr, parser_branches) -> full vocabulary bitmask` entries per schema.
const MAX_CACHED_STATE_MASKS: usize = 512;
/// Maximum total estimated bytes (key metadata + bitmask payloads) retained in a schema's mask cache.
const MAX_MASK_CACHE_BYTES_PER_SCHEMA: usize = 8 * 1024 * 1024;

type StateMaskCacheKey = (usize, Vec<ParserBranch>);
type StateMaskCacheMap = HashMap<StateMaskCacheKey, Arc<[u32; MASK_WORDS]>>;

#[derive(Default)]
struct StateMaskCache {
    entries: StateMaskCacheMap,
    total_bytes: usize,
}

fn static_literal_arc(slot: &'static OnceLock<Arc<[u8]>>, bytes: &'static [u8]) -> Arc<[u8]> {
    Arc::clone(slot.get_or_init(|| Arc::from(bytes)))
}

fn literal_null_arc() -> Arc<[u8]> {
    static CELL: OnceLock<Arc<[u8]>> = OnceLock::new();
    static_literal_arc(&CELL, b"null")
}

fn literal_true_arc() -> Arc<[u8]> {
    static CELL: OnceLock<Arc<[u8]>> = OnceLock::new();
    static_literal_arc(&CELL, b"true")
}

fn literal_false_arc() -> Arc<[u8]> {
    static CELL: OnceLock<Arc<[u8]>> = OnceLock::new();
    static_literal_arc(&CELL, b"false")
}

/// Validated, self-contained JSON Schema graph ready for incremental constrained decoding.
#[derive(Clone)]
pub struct CompiledJsonSchema {
    nodes: Vec<SchemaNode>,
    root: usize,
    mask_cache: Arc<Mutex<StateMaskCache>>,
}

impl std::fmt::Debug for CompiledJsonSchema {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledJsonSchema")
            .field("nodes", &self.nodes)
            .field("root", &self.root)
            .finish()
    }
}

impl PartialEq for CompiledJsonSchema {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root && self.nodes == other.nodes
    }
}

const ANNOTATION_KEYWORDS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "$schema",
    "$id",
    "$comment",
    "readOnly",
    "writeOnly",
    "deprecated",
    "$defs",
    "definitions",
];

const SUPPORTED_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "enum",
    "const",
    "anyOf",
    "oneOf",
    "$ref",
];

impl CompiledJsonSchema {
    /// Schema accepting any valid JSON object (`{"type": "object"}`).
    pub fn any_object() -> Self {
        Self {
            nodes: vec![SchemaNode::Object {
                properties: BTreeMap::new(),
                required: Vec::new(),
                additional_properties: AdditionalProps::Any,
            }],
            root: 0,
            mask_cache: Arc::new(Mutex::new(StateMaskCache::default())),
        }
    }

    /// Compile and validate a JSON Schema document.
    pub fn compile(root_schema: &Value) -> Result<Self> {
        let mut compiler = SchemaCompiler {
            root_doc: root_schema,
            nodes: Vec::new(),
            active_refs: Vec::new(),
        };
        let root = compiler.compile_value(root_schema, 0)?;
        Ok(Self {
            nodes: compiler.nodes,
            root,
            mask_cache: Arc::new(Mutex::new(StateMaskCache::default())),
        })
    }
}

struct SchemaCompiler<'a> {
    root_doc: &'a Value,
    nodes: Vec<SchemaNode>,
    active_refs: Vec<String>,
}

impl<'a> SchemaCompiler<'a> {
    fn push(&mut self, node: SchemaNode) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    fn resolve_local_ref(&self, reference: &str) -> Result<&'a Value> {
        let pointer = reference.strip_prefix('#').ok_or_else(|| {
            TokenizerError::Unsupported(format!(
                "external $ref `{reference}` is not supported (only local `#/...` refs are supported)"
            ))
        })?;
        if pointer.is_empty() {
            return Ok(self.root_doc);
        }
        self.root_doc.pointer(pointer).ok_or_else(|| {
            TokenizerError::Invalid(format!("unresolved local JSON Schema $ref `{reference}`"))
        })
    }

    fn compile_const_value(&mut self, value: &Value) -> Result<usize> {
        match value {
            Value::Null => Ok(self.push(SchemaNode::ExactLiteral(literal_null_arc()))),
            Value::Bool(true) => Ok(self.push(SchemaNode::ExactLiteral(literal_true_arc()))),
            Value::Bool(false) => Ok(self.push(SchemaNode::ExactLiteral(literal_false_arc()))),
            Value::Number(num) => Ok(self.push(SchemaNode::ExactLiteral(Arc::from(
                num.to_string().into_bytes(),
            )))),
            Value::String(s) => Ok(self.push(SchemaNode::ExactString(Arc::from(s.as_bytes())))),
            Value::Object(map) => {
                let mut properties = BTreeMap::new();
                let mut required = Vec::with_capacity(map.len());
                for (k, v) in map {
                    let sub = self.compile_const_value(v)?;
                    properties.insert(k.clone(), sub);
                    required.push(k.clone());
                }
                Ok(self.push(SchemaNode::Object {
                    properties,
                    required,
                    additional_properties: AdditionalProps::False,
                }))
            }
            Value::Array(items) => {
                // Exact heterogeneous tuple arrays in const are uncommon; compile homogeneous or
                // reject non-empty heterogeneous arrays explicitly.
                if items.is_empty() {
                    Ok(self.push(SchemaNode::Array {
                        items: None,
                        min_items: 0,
                        max_items: Some(0),
                    }))
                } else {
                    let mut branches = Vec::with_capacity(items.len());
                    for item in items {
                        branches.push(self.compile_const_value(item)?);
                    }
                    let first = branches[0];
                    if branches.iter().all(|&b| b == first) {
                        Ok(self.push(SchemaNode::Array {
                            items: Some(first),
                            min_items: items.len(),
                            max_items: Some(items.len()),
                        }))
                    } else {
                        Err(TokenizerError::Unsupported(
                            "heterogeneous array literals inside `const`/`enum` are not supported"
                                .to_owned(),
                        ))
                    }
                }
            }
        }
    }

    fn compile_value(&mut self, schema: &Value, depth: usize) -> Result<usize> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(TokenizerError::Unsupported(format!(
                "JSON Schema nesting depth exceeds maximum supported depth {MAX_SCHEMA_DEPTH}"
            )));
        }
        let obj = schema.as_object().ok_or_else(|| {
            TokenizerError::Invalid("JSON Schema node must be an object".to_owned())
        })?;

        for key in obj.keys() {
            let k = key.as_str();
            if !ANNOTATION_KEYWORDS.contains(&k) && !SUPPORTED_SCHEMA_KEYWORDS.contains(&k) {
                return Err(TokenizerError::Unsupported(format!(
                    "unsupported JSON Schema keyword `{k}`"
                )));
            }
        }

        if let Some(ref_val) = obj.get("$ref") {
            for key in obj.keys() {
                let k = key.as_str();
                if k != "$ref" && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `$ref` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            let ref_str = ref_val.as_str().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `$ref` must be a string".to_owned())
            })?;
            if self.active_refs.iter().any(|r| r == ref_str) {
                return Err(TokenizerError::Unsupported(format!(
                    "recursive JSON Schema $ref `{ref_str}` is not supported"
                )));
            }
            let target = self.resolve_local_ref(ref_str)?;
            self.active_refs.push(ref_str.to_owned());
            let idx = self.compile_value(target, depth + 1);
            self.active_refs.pop();
            return idx;
        }

        if let Some(const_val) = obj.get("const") {
            for key in obj.keys() {
                let k = key.as_str();
                if !matches!(k, "const" | "type") && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `const` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            if let Some(ty_val) = obj.get("type")
                && !value_matches_type_decl(const_val, ty_val)?
            {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `const` value does not satisfy sibling `type` constraint"
                        .to_owned(),
                ));
            }
            return self.compile_const_value(const_val);
        }

        if let Some(enum_val) = obj.get("enum") {
            for key in obj.keys() {
                let k = key.as_str();
                if !matches!(k, "enum" | "type") && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `enum` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            let items = enum_val.as_array().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `enum` must be a non-empty array".to_owned())
            })?;
            if items.is_empty() {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `enum` must not be empty".to_owned(),
                ));
            }
            let ty_decl = obj.get("type");
            let mut branches = Vec::with_capacity(items.len());
            for item in items {
                if let Some(ty_val) = ty_decl
                    && !value_matches_type_decl(item, ty_val)?
                {
                    return Err(TokenizerError::Invalid(
                        "JSON Schema `enum` entry does not satisfy sibling `type` constraint"
                            .to_owned(),
                    ));
                }
                branches.push(self.compile_const_value(item)?);
            }
            return if branches.len() == 1 {
                Ok(branches[0])
            } else {
                Ok(self.push(SchemaNode::AnyOf(branches)))
            };
        }

        if obj.contains_key("anyOf") && obj.contains_key("oneOf") {
            return Err(TokenizerError::Unsupported(
                "JSON Schema combining `anyOf` and `oneOf` on the same node is not supported"
                    .to_owned(),
            ));
        }

        if let Some(arr_val) = obj.get("anyOf") {
            for key in obj.keys() {
                let k = key.as_str();
                if k != "anyOf" && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `anyOf` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            let items = arr_val.as_array().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `anyOf` must be a non-empty array".to_owned())
            })?;
            if items.is_empty() {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `anyOf` must not be empty".to_owned(),
                ));
            }
            let mut branches = Vec::with_capacity(items.len());
            for item in items {
                branches.push(self.compile_value(item, depth + 1)?);
            }
            return if branches.len() == 1 {
                Ok(branches[0])
            } else {
                Ok(self.push(SchemaNode::AnyOf(branches)))
            };
        }

        if let Some(arr_val) = obj.get("oneOf") {
            for key in obj.keys() {
                let k = key.as_str();
                if k != "oneOf" && !ANNOTATION_KEYWORDS.contains(&k) {
                    return Err(TokenizerError::Unsupported(format!(
                        "JSON Schema `oneOf` combined with sibling keyword `{k}` is not supported"
                    )));
                }
            }
            let items = arr_val.as_array().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `oneOf` must be a non-empty array".to_owned())
            })?;
            if items.is_empty() {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `oneOf` must not be empty".to_owned(),
                ));
            }
            let mut branches = Vec::with_capacity(items.len());
            for item in items {
                branches.push(self.compile_value(item, depth + 1)?);
            }
            if branches.len() == 1 {
                return Ok(branches[0]);
            }
            // Soundness guarantee for `oneOf`: a union automaton (`AnyOf`) preserves exact-one
            // semantics if and only if all branches are pairwise mutually exclusive. If any pair
            // can overlap (or cannot be statically proven disjoint), reject at schema compile time
            // rather than silently downgrading `oneOf` to `anyOf`.
            for i in 0..branches.len() {
                for j in (i + 1)..branches.len() {
                    if !self.are_nodes_disjoint(branches[i], branches[j], 0) {
                        return Err(TokenizerError::Unsupported(format!(
                            "JSON Schema `oneOf` branches {i} and {j} are not provably mutually exclusive; overlapping `oneOf` schemas are rejected rather than downgraded to `anyOf`"
                        )));
                    }
                }
            }
            return Ok(self.push(SchemaNode::AnyOf(branches)));
        }

        match obj.get("type") {
            None => {
                // Infer object or array if structural keywords are present; otherwise Any.
                if obj.contains_key("properties")
                    || obj.contains_key("required")
                    || obj.contains_key("additionalProperties")
                {
                    self.compile_object(obj, depth)
                } else if obj.contains_key("items")
                    || obj.contains_key("minItems")
                    || obj.contains_key("maxItems")
                {
                    self.compile_array(obj, depth)
                } else {
                    Ok(self.push(SchemaNode::Any))
                }
            }
            Some(Value::String(ty)) => self.compile_single_type(ty, obj, depth),
            Some(Value::Array(types)) => {
                if types.is_empty() {
                    return Err(TokenizerError::Invalid(
                        "JSON Schema `type` array must not be empty".to_owned(),
                    ));
                }
                let mut branches = Vec::with_capacity(types.len());
                for item in types {
                    let ty = item.as_str().ok_or_else(|| {
                        TokenizerError::Invalid(
                            "JSON Schema `type` array entries must be strings".to_owned(),
                        )
                    })?;
                    branches.push(self.compile_single_type(ty, obj, depth)?);
                }
                if branches.len() == 1 {
                    Ok(branches[0])
                } else {
                    Ok(self.push(SchemaNode::AnyOf(branches)))
                }
            }
            Some(_) => Err(TokenizerError::Invalid(
                "JSON Schema `type` must be a string or array of strings".to_owned(),
            )),
        }
    }

    fn compile_single_type(
        &mut self,
        ty: &str,
        obj: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<usize> {
        match ty {
            "null" => Ok(self.push(SchemaNode::Null)),
            "boolean" => Ok(self.push(SchemaNode::Boolean)),
            "integer" => Ok(self.push(SchemaNode::Integer)),
            "number" => Ok(self.push(SchemaNode::Number)),
            "string" => Ok(self.push(SchemaNode::String)),
            "object" => self.compile_object(obj, depth),
            "array" => self.compile_array(obj, depth),
            other => Err(TokenizerError::Invalid(format!(
                "unknown JSON Schema type `{other}`"
            ))),
        }
    }

    fn compile_object(
        &mut self,
        obj: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<usize> {
        let mut properties = BTreeMap::new();
        if let Some(props_val) = obj.get("properties") {
            let props_map = props_val.as_object().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `properties` must be an object".to_owned())
            })?;
            for (k, v) in props_map {
                let sub = self.compile_value(v, depth + 1)?;
                properties.insert(k.clone(), sub);
            }
        }
        let mut required = Vec::new();
        if let Some(req_val) = obj.get("required") {
            let req_arr = req_val.as_array().ok_or_else(|| {
                TokenizerError::Invalid("JSON Schema `required` must be an array".to_owned())
            })?;
            for item in req_arr {
                let name = item.as_str().ok_or_else(|| {
                    TokenizerError::Invalid(
                        "JSON Schema `required` entries must be strings".to_owned(),
                    )
                })?;
                if !required.iter().any(|r| r == name) {
                    required.push(name.to_owned());
                }
            }
        }
        let additional_properties = match obj.get("additionalProperties") {
            None | Some(Value::Bool(true)) => AdditionalProps::Any,
            Some(Value::Bool(false)) => AdditionalProps::False,
            Some(sub @ Value::Object(_)) => {
                AdditionalProps::Schema(self.compile_value(sub, depth + 1)?)
            }
            Some(_) => {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `additionalProperties` must be a boolean or schema object"
                        .to_owned(),
                ));
            }
        };
        if matches!(additional_properties, AdditionalProps::False) {
            for req in &required {
                if !properties.contains_key(req) {
                    return Err(TokenizerError::Invalid(format!(
                        "required property `{req}` is missing from `properties` while `additionalProperties` is false"
                    )));
                }
            }
        }
        Ok(self.push(SchemaNode::Object {
            properties,
            required,
            additional_properties,
        }))
    }

    fn compile_array(
        &mut self,
        obj: &serde_json::Map<String, Value>,
        depth: usize,
    ) -> Result<usize> {
        let items = match obj.get("items") {
            None => None,
            Some(sub @ Value::Object(_)) => Some(self.compile_value(sub, depth + 1)?),
            Some(_) => {
                return Err(TokenizerError::Unsupported(
                    "JSON Schema `items` must be a schema object (tuple arrays are not supported)"
                        .to_owned(),
                ));
            }
        };
        let min_items = match obj.get("minItems") {
            None => 0,
            Some(v) => v.as_u64().ok_or_else(|| {
                TokenizerError::Invalid(
                    "JSON Schema `minItems` must be a non-negative integer".to_owned(),
                )
            })? as usize,
        };
        let max_items = match obj.get("maxItems") {
            None => None,
            Some(v) => Some(v.as_u64().ok_or_else(|| {
                TokenizerError::Invalid(
                    "JSON Schema `maxItems` must be a non-negative integer".to_owned(),
                )
            })? as usize),
        };
        if let Some(max) = max_items
            && min_items > max
        {
            return Err(TokenizerError::Invalid(format!(
                "JSON Schema minItems ({min_items}) > maxItems ({max})"
            )));
        }
        Ok(self.push(SchemaNode::Array {
            items,
            min_items,
            max_items,
        }))
    }

    fn node_kind_mask(&self, idx: usize, depth: usize) -> u8 {
        const KIND_NULL: u8 = 1 << 0;
        const KIND_BOOL: u8 = 1 << 1;
        const KIND_NUMBER: u8 = 1 << 2;
        const KIND_STRING: u8 = 1 << 3;
        const KIND_OBJECT: u8 = 1 << 4;
        const KIND_ARRAY: u8 = 1 << 5;
        const KIND_ALL: u8 =
            KIND_NULL | KIND_BOOL | KIND_NUMBER | KIND_STRING | KIND_OBJECT | KIND_ARRAY;

        if depth > MAX_SCHEMA_DEPTH {
            return KIND_ALL;
        }
        match &self.nodes[idx] {
            SchemaNode::Any => KIND_ALL,
            SchemaNode::Null => KIND_NULL,
            SchemaNode::Boolean => KIND_BOOL,
            SchemaNode::Integer | SchemaNode::Number => KIND_NUMBER,
            SchemaNode::String | SchemaNode::ExactString(_) => KIND_STRING,
            SchemaNode::ExactLiteral(lit) => match lit.as_ref() {
                b"null" => KIND_NULL,
                b"true" | b"false" => KIND_BOOL,
                _ => KIND_NUMBER,
            },
            SchemaNode::Object { .. } => KIND_OBJECT,
            SchemaNode::Array { .. } => KIND_ARRAY,
            SchemaNode::AnyOf(alts) => alts
                .iter()
                .fold(0u8, |acc, &alt| acc | self.node_kind_mask(alt, depth + 1)),
        }
    }

    /// Soundness-preserving static disjointness check between two compiled schema nodes.
    ///
    /// Returns `true` ONLY when it is mathematically impossible for any JSON value to satisfy
    /// both `a` and `b`. Whenever uncertain (e.g., `integer` vs `number`, open objects with
    /// overlapping keys, or depth exceeded), conservatively returns `false`.
    fn are_nodes_disjoint(&self, a: usize, b: usize, depth: usize) -> bool {
        if depth > MAX_SCHEMA_DEPTH {
            return false;
        }
        if let SchemaNode::AnyOf(alts) = &self.nodes[a] {
            return alts
                .iter()
                .all(|&alt| self.are_nodes_disjoint(alt, b, depth + 1));
        }
        if let SchemaNode::AnyOf(alts) = &self.nodes[b] {
            return alts
                .iter()
                .all(|&alt| self.are_nodes_disjoint(a, alt, depth + 1));
        }

        if (self.node_kind_mask(a, depth) & self.node_kind_mask(b, depth)) == 0 {
            return true;
        }

        match (&self.nodes[a], &self.nodes[b]) {
            (SchemaNode::ExactString(s1), SchemaNode::ExactString(s2)) => s1 != s2,
            (SchemaNode::ExactLiteral(l1), SchemaNode::ExactLiteral(l2)) => {
                are_exact_literals_disjoint(l1, l2)
            }
            (SchemaNode::ExactLiteral(lit), SchemaNode::Integer)
            | (SchemaNode::Integer, SchemaNode::ExactLiteral(lit)) => {
                is_non_integer_json_number(lit)
            }
            (
                SchemaNode::Object {
                    properties: p1,
                    required: r1,
                    additional_properties: ap1,
                },
                SchemaNode::Object {
                    properties: p2,
                    required: r2,
                    additional_properties: ap2,
                },
            ) => {
                // 1. A key required by one object is explicitly forbidden by the other.
                if r1
                    .iter()
                    .any(|k| matches!(ap2, AdditionalProps::False) && !p2.contains_key(k))
                {
                    return true;
                }
                if r2
                    .iter()
                    .any(|k| matches!(ap1, AdditionalProps::False) && !p1.contains_key(k))
                {
                    return true;
                }
                // 2. A key required by both objects has provably disjoint value schemas
                //    (e.g., discriminated unions via `{"kind": {"const": "a"}}` vs `"b"`).
                for k in r1 {
                    if !r2.iter().any(|rk| rk == k) {
                        continue;
                    }
                    let s1 = p1.get(k).copied().or(match ap1 {
                        AdditionalProps::Schema(idx) => Some(*idx),
                        AdditionalProps::Any | AdditionalProps::False => None,
                    });
                    let s2 = p2.get(k).copied().or(match ap2 {
                        AdditionalProps::Schema(idx) => Some(*idx),
                        AdditionalProps::Any | AdditionalProps::False => None,
                    });
                    if let (Some(n1), Some(n2)) = (s1, s2)
                        && self.are_nodes_disjoint(n1, n2, depth + 1)
                    {
                        return true;
                    }
                }
                false
            }
            (
                SchemaNode::Array {
                    items: items1,
                    min_items: min1,
                    max_items: max1,
                },
                SchemaNode::Array {
                    items: items2,
                    min_items: min2,
                    max_items: max2,
                },
            ) => {
                if max1.is_some_and(|m1| m1 < *min2) || max2.is_some_and(|m2| m2 < *min1) {
                    return true;
                }
                if *min1 >= 1
                    && *min2 >= 1
                    && let (Some(i1), Some(i2)) = (*items1, *items2)
                    && self.are_nodes_disjoint(i1, i2, depth + 1)
                {
                    return true;
                }
                false
            }
            _ => false,
        }
    }
}

fn are_exact_literals_disjoint(l1: &[u8], l2: &[u8]) -> bool {
    match (l1, l2) {
        (b"true", b"false") | (b"false", b"true") => true,
        (b"true", b"true") | (b"false", b"false") | (b"null", b"null") => false,
        _ => {
            let (Ok(Value::Number(n1)), Ok(Value::Number(n2))) = (
                serde_json::from_slice::<Value>(l1),
                serde_json::from_slice::<Value>(l2),
            ) else {
                return false;
            };
            if let (Some(i1), Some(i2)) = (n1.as_i64(), n2.as_i64()) {
                return i1 != i2;
            }
            if let (Some(u1), Some(u2)) = (n1.as_u64(), n2.as_u64()) {
                return u1 != u2;
            }
            if let (Some(f1), Some(f2)) = (n1.as_f64(), n2.as_f64())
                && f1.is_finite()
                && f2.is_finite()
            {
                let scale = f1.abs().max(f2.abs()).max(1.0);
                return (f1 - f2).abs() > 1e-9 * scale;
            }
            false
        }
    }
}

fn is_non_integer_json_number(lit: &[u8]) -> bool {
    if let Ok(Value::Number(n)) = serde_json::from_slice::<Value>(lit)
        && let Some(f) = n.as_f64()
    {
        return f.is_finite() && f.fract() != 0.0;
    }
    false
}

fn value_matches_single_type(value: &Value, ty: &str) -> Result<bool> {
    let ok = match ty {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => match value {
            Value::Number(n) => {
                n.is_i64()
                    || n.is_u64()
                    || n.as_f64()
                        .is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
            _ => false,
        },
        "number" => value.is_number(),
        "string" => value.is_string(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        other => {
            return Err(TokenizerError::Unsupported(format!(
                "unsupported JSON Schema type `{other}`"
            )));
        }
    };
    Ok(ok)
}

fn value_matches_type_decl(value: &Value, ty_decl: &Value) -> Result<bool> {
    match ty_decl {
        Value::String(ty) => value_matches_single_type(value, ty),
        Value::Array(types) => {
            if types.is_empty() {
                return Err(TokenizerError::Invalid(
                    "JSON Schema `type` array must not be empty".to_owned(),
                ));
            }
            for t in types {
                let ty = t.as_str().ok_or_else(|| {
                    TokenizerError::Invalid(
                        "JSON Schema `type` array entries must be strings".to_owned(),
                    )
                })?;
                if value_matches_single_type(value, ty)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Err(TokenizerError::Invalid(
            "JSON Schema `type` must be a string or array of strings".to_owned(),
        )),
    }
}

// ---------------------------------------------------------------------------
// Precomputed vocabulary index for fast bitmask computation
// ---------------------------------------------------------------------------

/// Lexicographically sorted bucket entry storing `tid` and its longest common byte prefix length
/// (`lcp >= 1` for `i > 0`) with the immediately preceding token in the same `first_byte` bucket.
#[derive(Clone, Copy)]
struct SortedBucketToken {
    tid: u32,
    lcp: u16,
}

/// Maximum interned [`CompiledJsonSchema`] graphs retained per [`VocabConstraintIndex`].
const MAX_INTERNED_SCHEMAS: usize = 64;

/// Precomputed per-tokenizer byte & first-byte bucket index for constrained decoding.
pub struct VocabConstraintIndex {
    vocab_len: usize,
    token_bytes: Vec<Vec<u8>>,
    eos_ids: Vec<u32>,
    think_end_ids: Vec<u32>,
    sorted_buckets: Box<[Vec<SortedBucketToken>; 256]>,
    /// Precomputed bitmask of tokens safe to emit inside an unconstrained JSON string body
    /// (non-special, non-empty, valid ASCII/UTF-8, no control bytes `0x00..=0x1F`, no `"`, no `\`).
    safe_plain_string_mask: Vec<u32>,
    /// Cross-request interned schemas so concurrent requests with identical `response_format`
    /// share one `Arc<CompiledJsonSchema>` and its `mask_cache` (`O(1)` bitmask reuse).
    interned_schemas: Mutex<Vec<Arc<CompiledJsonSchema>>>,
}

impl std::fmt::Debug for VocabConstraintIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VocabConstraintIndex")
            .field("vocab_len", &self.vocab_len)
            .field("eos_ids", &self.eos_ids)
            .finish_non_exhaustive()
    }
}

impl VocabConstraintIndex {
    /// Build the vocabulary index once from a loaded [`Tokenizer`].
    pub fn build(tokenizer: &Tokenizer) -> Self {
        let vocab_len = tokenizer.vocab_size().min(MAX_MASK_VOCAB);
        let eos_ids: Vec<u32> = tokenizer
            .eos_token_ids()
            .iter()
            .copied()
            .filter(|&id| (id as usize) < vocab_len)
            .collect();
        let mut think_end_ids = Vec::new();
        if let Some(id) = tokenizer.token_to_id(THINK_END_TOKEN)
            && (id as usize) < vocab_len
        {
            think_end_ids.push(id);
        }
        let mut token_bytes = Vec::with_capacity(vocab_len);
        let mut first_byte_buckets: Box<[Vec<u32>; 256]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        let mut safe_plain_string_mask = vec![0u32; MASK_WORDS];

        for id in 0..vocab_len {
            let tid = id as u32;
            if tokenizer.is_special_token(tid) {
                token_bytes.push(Vec::new());
                continue;
            }
            let (_text, bytes) = tokenizer.decode_single_token(tid);
            if let Some(&first) = bytes.first() {
                first_byte_buckets[first as usize].push(tid);
                if is_safe_plain_json_string_bytes(&bytes) {
                    safe_plain_string_mask[id >> 5] |= 1u32 << (id & 31);
                }
            }
            token_bytes.push(bytes);
        }

        let sorted_buckets: Box<[Vec<SortedBucketToken>; 256]> =
            Box::new(std::array::from_fn(|b| {
                let mut tids = first_byte_buckets[b].clone();
                tids.sort_by(|&a, &c| {
                    token_bytes[a as usize]
                        .cmp(&token_bytes[c as usize])
                        .then_with(|| a.cmp(&c))
                });
                let mut entries = Vec::with_capacity(tids.len());
                for (i, &tid) in tids.iter().enumerate() {
                    let lcp = if i == 0 {
                        0u16
                    } else {
                        let prev = &token_bytes[tids[i - 1] as usize];
                        let curr = &token_bytes[tid as usize];
                        prev.iter()
                            .zip(curr.iter())
                            .take_while(|(x, y)| x == y)
                            .count()
                            .min(usize::from(u16::MAX)) as u16
                    };
                    entries.push(SortedBucketToken { tid, lcp });
                }
                entries
            }));

        Self {
            vocab_len,
            token_bytes,
            eos_ids,
            think_end_ids,
            sorted_buckets,
            safe_plain_string_mask,
            interned_schemas: Mutex::new(Vec::new()),
        }
    }

    /// Intern `compiled` so concurrent/repeated requests with an identical JSON Schema graph
    /// share the same [`CompiledJsonSchema`] and its precomputed parser-state bitmask cache.
    pub fn intern_schema(&self, compiled: CompiledJsonSchema) -> Arc<CompiledJsonSchema> {
        let mut guard = self
            .interned_schemas
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = guard.iter().find(|entry| entry.as_ref() == &compiled) {
            return Arc::clone(existing);
        }
        if guard.len() >= MAX_INTERNED_SCHEMAS {
            guard.remove(0);
        }
        let shared = Arc::new(compiled);
        guard.push(Arc::clone(&shared));
        shared
    }

    /// Raw decoded bytes for `token_id`, or `&[]` if special/out-of-range.
    #[inline]
    pub fn bytes_for(&self, token_id: u32) -> &[u8] {
        self.token_bytes
            .get(token_id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[inline]
    pub fn vocab_len(&self) -> usize {
        self.vocab_len
    }
}

fn estimate_mask_cache_entry_bytes(branches: &[ParserBranch]) -> usize {
    let mut bytes = std::mem::size_of::<StateMaskCacheKey>()
        + std::mem::size_of::<Arc<[u32; MASK_WORDS]>>()
        + MASK_WORDS * std::mem::size_of::<u32>()
        + std::mem::size_of_val(branches);
    for branch in branches {
        bytes = bytes.saturating_add(std::mem::size_of_val(branch.stack.as_slice()));
        for frame in &branch.stack {
            if let Frame::InObject {
                seen_keys, phase, ..
            } = frame
            {
                bytes = bytes.saturating_add(std::mem::size_of_val(seen_keys.as_slice()));
                for k in seen_keys {
                    bytes = bytes.saturating_add(k.len());
                }
                match phase {
                    ObjectPhase::InKey { buf, .. } => {
                        bytes = bytes.saturating_add(buf.len());
                    }
                    ObjectPhase::AfterKey { key } => {
                        bytes = bytes.saturating_add(key.len());
                    }
                    ObjectPhase::AfterOpen | ObjectPhase::AfterValue | ObjectPhase::AfterComma => {}
                }
            }
        }
    }
    bytes
}

fn is_safe_plain_json_string_bytes(bytes: &[u8]) -> bool {
    if bytes.is_empty() || std::str::from_utf8(bytes).is_err() {
        return false;
    }
    bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
}

// ---------------------------------------------------------------------------
// Incremental byte-level JSON / JSON Schema pushdown automaton
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum EscapeState {
    None,
    AfterBackslash,
    UnicodeHex(u8), // remaining hex digits: 1..=4
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NumberPhase {
    Start,
    AfterMinus,
    AfterZero,
    InInt,
    AfterDot,
    InFrac,
    AfterExp,
    AfterExpSign,
    InExp,
}

impl NumberPhase {
    #[inline]
    fn is_accepting(self) -> bool {
        matches!(
            self,
            Self::AfterZero | Self::InInt | Self::InFrac | Self::InExp
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ObjectPhase {
    AfterOpen,
    InKey { buf: Vec<u8>, escape: EscapeState },
    AfterKey { key: String },
    AfterValue,
    AfterComma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::enum_variant_names,
    reason = "mirrors grammar/JSON-schema spec terms"
)]
enum ArrayPhase {
    AfterOpen,
    AfterValue,
    AfterComma,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Frame {
    ExpectValue(usize),
    ExpectAnyValue,
    Literal {
        expected: Arc<[u8]>,
        pos: usize,
    },
    ExactString {
        target: Arc<[u8]>,
        pos: usize,
        escape: EscapeState,
    },
    InString {
        escape: EscapeState,
    },
    InNumber {
        integer_only: bool,
        phase: NumberPhase,
    },
    InObject {
        schema_idx: usize,
        seen_keys: Vec<String>,
        phase: ObjectPhase,
    },
    InArray {
        items_schema: Option<usize>,
        min_items: usize,
        max_items: Option<usize>,
        count: usize,
        phase: ArrayPhase,
    },
    /// Free-form JSON object/array (for `SchemaNode::Any`).
    AnyObject {
        phase: AnyObjectPhase,
    },
    AnyArray {
        phase: ArrayPhase,
    },
    Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::enum_variant_names,
    reason = "mirrors grammar/JSON-schema spec terms"
)]
enum AnyObjectPhase {
    AfterOpen,
    AfterKey,
    AfterValue,
    AfterComma,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ParserBranch {
    stack: Vec<Frame>,
    utf8_rem: u8,
}

#[inline]
fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

impl ParserBranch {
    fn new(root: usize) -> Self {
        Self {
            stack: vec![Frame::Done, Frame::ExpectValue(root)],
            utf8_rem: 0,
        }
    }

    fn can_finish(&self) -> bool {
        match self.stack.as_slice() {
            [Frame::Done] => true,
            [Frame::Done, Frame::InNumber { phase, .. }] => phase.is_accepting(),
            _ => false,
        }
    }

    fn is_unconstrained_plain_string(&self) -> bool {
        self.utf8_rem == 0
            && matches!(
                self.stack.last(),
                Some(Frame::InString {
                    escape: EscapeState::None
                })
            )
    }

    /// Expand top-of-stack `ExpectValue(AnyOf)` into concrete branches before consuming a byte.
    fn expand_expect(self, schema: &CompiledJsonSchema, out: &mut Vec<ParserBranch>) {
        if out.len() >= MAX_BRANCHES {
            return;
        }
        if let Some(&Frame::ExpectValue(idx)) = self.stack.last()
            && let SchemaNode::AnyOf(alts) = &schema.nodes[idx]
        {
            for &alt in alts {
                let mut b = self.clone();
                if let Some(top) = b.stack.last_mut() {
                    *top = Frame::ExpectValue(alt);
                }
                b.expand_expect(schema, out);
                if out.len() >= MAX_BRANCHES {
                    break;
                }
            }
            return;
        }
        out.push(self);
    }

    /// Mark bytes that could possibly be accepted as the next byte from this branch.
    fn mark_allowed_first_bytes(&self, schema: &CompiledJsonSchema, allowed: &mut [bool; 256]) {
        if self.utf8_rem > 0 {
            allowed[0x80..=0xBF].fill(true);
            return;
        }
        let Some(top) = self.stack.last() else {
            return;
        };
        match top {
            Frame::Done => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
            }
            Frame::ExpectAnyValue => {
                for &ws in b" \t\r\n\"{[tfn-0123456789" {
                    allowed[ws as usize] = true;
                }
            }
            Frame::ExpectValue(idx) => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
                mark_schema_first_bytes(schema, *idx, allowed);
            }
            Frame::Literal { expected, pos } => {
                if let Some(&b) = expected.get(*pos) {
                    allowed[b as usize] = true;
                }
            }
            Frame::ExactString {
                target,
                pos,
                escape,
            } => {
                match escape {
                    EscapeState::None => {
                        if *pos == target.len() {
                            allowed[b'"' as usize] = true;
                        } else {
                            let next = target[*pos];
                            if next >= 0x20 && next != b'"' && next != b'\\' {
                                allowed[next as usize] = true;
                            }
                            // Also allow backslash escape for characters that can be escaped.
                            allowed[b'\\' as usize] = true;
                        }
                    }
                    EscapeState::AfterBackslash => {
                        for &c in b"\"\\/bfnrtu" {
                            allowed[c as usize] = true;
                        }
                    }
                    EscapeState::UnicodeHex(_) => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                        for b in b'a'..=b'f' {
                            allowed[b as usize] = true;
                        }
                        for b in b'A'..=b'F' {
                            allowed[b as usize] = true;
                        }
                    }
                }
            }
            Frame::InString { escape } => match escape {
                EscapeState::None => {
                    allowed[0x20..=0x7F].fill(true);
                    allowed[0xC2..=0xF4].fill(true);
                }
                EscapeState::AfterBackslash => {
                    for &c in b"\"\\/bfnrtu" {
                        allowed[c as usize] = true;
                    }
                }
                EscapeState::UnicodeHex(_) => {
                    for b in b'0'..=b'9' {
                        allowed[b as usize] = true;
                    }
                    for b in b'a'..=b'f' {
                        allowed[b as usize] = true;
                    }
                    for b in b'A'..=b'F' {
                        allowed[b as usize] = true;
                    }
                }
            },
            Frame::InNumber {
                integer_only,
                phase,
            } => {
                match phase {
                    NumberPhase::Start => {
                        allowed[b'-' as usize] = true;
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumberPhase::AfterMinus => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumberPhase::AfterZero => {
                        if !integer_only {
                            allowed[b'.' as usize] = true;
                            allowed[b'e' as usize] = true;
                            allowed[b'E' as usize] = true;
                        }
                    }
                    NumberPhase::InInt => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                        if !integer_only {
                            allowed[b'.' as usize] = true;
                            allowed[b'e' as usize] = true;
                            allowed[b'E' as usize] = true;
                        }
                    }
                    NumberPhase::AfterDot | NumberPhase::AfterExpSign => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumberPhase::InFrac => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                        allowed[b'e' as usize] = true;
                        allowed[b'E' as usize] = true;
                    }
                    NumberPhase::AfterExp => {
                        allowed[b'+' as usize] = true;
                        allowed[b'-' as usize] = true;
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                    NumberPhase::InExp => {
                        for b in b'0'..=b'9' {
                            allowed[b as usize] = true;
                        }
                    }
                }
                if phase.is_accepting() {
                    // Any delimiter accepted by parent frame can terminate the number.
                    for &d in b" \t\r\n,}]" {
                        allowed[d as usize] = true;
                    }
                }
            }
            Frame::InObject {
                schema_idx,
                seen_keys,
                phase,
            } => {
                let SchemaNode::Object {
                    properties,
                    required,
                    additional_properties,
                } = &schema.nodes[*schema_idx]
                else {
                    return;
                };
                match phase {
                    ObjectPhase::AfterOpen => {
                        for &ws in b" \t\r\n" {
                            allowed[ws as usize] = true;
                        }
                        if can_add_more_keys(properties, seen_keys, additional_properties) {
                            allowed[b'"' as usize] = true;
                        }
                        if all_required_seen(required, seen_keys) {
                            allowed[b'}' as usize] = true;
                        }
                    }
                    ObjectPhase::InKey { buf, escape } => match escape {
                        EscapeState::None => {
                            if matches!(additional_properties, AdditionalProps::False) {
                                // Only allow bytes matching an unseen property name prefix (or `"` if exact match).
                                for key in properties.keys() {
                                    if seen_keys.iter().any(|s| s == key) {
                                        continue;
                                    }
                                    let kb = key.as_bytes();
                                    if kb == buf.as_slice() {
                                        allowed[b'"' as usize] = true;
                                    } else if kb.starts_with(buf) {
                                        let next = kb[buf.len()];
                                        if next >= 0x20 && next != b'"' && next != b'\\' {
                                            allowed[next as usize] = true;
                                        }
                                        allowed[b'\\' as usize] = true;
                                    }
                                }
                            } else {
                                allowed[0x20..=0x7F].fill(true);
                                allowed[0xC2..=0xF4].fill(true);
                            }
                        }
                        EscapeState::AfterBackslash => {
                            for &c in b"\"\\/bfnrtu" {
                                allowed[c as usize] = true;
                            }
                        }
                        EscapeState::UnicodeHex(_) => {
                            for b in b'0'..=b'9' {
                                allowed[b as usize] = true;
                            }
                            for b in b'a'..=b'f' {
                                allowed[b as usize] = true;
                            }
                            for b in b'A'..=b'F' {
                                allowed[b as usize] = true;
                            }
                        }
                    },
                    ObjectPhase::AfterKey { .. } => {
                        for &ws in b" \t\r\n:" {
                            allowed[ws as usize] = true;
                        }
                    }
                    ObjectPhase::AfterValue => {
                        for &ws in b" \t\r\n" {
                            allowed[ws as usize] = true;
                        }
                        if can_add_more_keys(properties, seen_keys, additional_properties) {
                            allowed[b',' as usize] = true;
                        }
                        if all_required_seen(required, seen_keys) {
                            allowed[b'}' as usize] = true;
                        }
                    }
                    ObjectPhase::AfterComma => {
                        for &ws in b" \t\r\n\"" {
                            allowed[ws as usize] = true;
                        }
                    }
                }
            }
            Frame::InArray {
                min_items,
                max_items,
                count,
                phase,
                ..
            } => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
                match phase {
                    ArrayPhase::AfterOpen => {
                        if *count >= *min_items {
                            allowed[b']' as usize] = true;
                        }
                        if max_items.is_none_or(|m| *count < m) {
                            // First element can start with any value's first byte.
                            allowed[0x20..=0x7F].fill(true);
                        }
                    }
                    ArrayPhase::AfterValue => {
                        if *count >= *min_items {
                            allowed[b']' as usize] = true;
                        }
                        if max_items.is_none_or(|m| *count < m) {
                            allowed[b',' as usize] = true;
                        }
                    }
                    ArrayPhase::AfterComma => {
                        allowed[0x20..=0x7F].fill(true);
                    }
                }
            }
            Frame::AnyObject { phase } => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
                match phase {
                    AnyObjectPhase::AfterOpen => {
                        allowed[b'}' as usize] = true;
                        allowed[b'"' as usize] = true;
                    }
                    AnyObjectPhase::AfterKey => {
                        allowed[b':' as usize] = true;
                    }
                    AnyObjectPhase::AfterValue => {
                        allowed[b',' as usize] = true;
                        allowed[b'}' as usize] = true;
                    }
                    AnyObjectPhase::AfterComma => {
                        allowed[b'"' as usize] = true;
                    }
                }
            }
            Frame::AnyArray { phase } => {
                for &ws in b" \t\r\n" {
                    allowed[ws as usize] = true;
                }
                match phase {
                    ArrayPhase::AfterOpen => {
                        allowed[b']' as usize] = true;
                        allowed[0x20..=0x7F].fill(true);
                    }
                    ArrayPhase::AfterValue => {
                        allowed[b',' as usize] = true;
                        allowed[b']' as usize] = true;
                    }
                    ArrayPhase::AfterComma => {
                        allowed[0x20..=0x7F].fill(true);
                    }
                }
            }
        }
    }

    /// Feed a single byte, pushing all surviving successor branches into `out`.
    fn step_byte(mut self, byte: u8, schema: &CompiledJsonSchema, out: &mut Vec<ParserBranch>) {
        if out.len() >= MAX_BRANCHES {
            return;
        }
        // Handle multi-byte UTF-8 continuation bytes inside string frames.
        if self.utf8_rem > 0 {
            if !(0x80..=0xBF).contains(&byte) {
                return;
            }
            self.utf8_rem -= 1;
            match self.stack.last_mut() {
                Some(Frame::InString { .. }) => {
                    out.push(self);
                }
                Some(Frame::InObject {
                    schema_idx,
                    seen_keys,
                    phase: ObjectPhase::InKey { buf, .. },
                }) => {
                    buf.push(byte);
                    if let SchemaNode::Object {
                        properties,
                        additional_properties: AdditionalProps::False,
                        ..
                    } = &schema.nodes[*schema_idx]
                    {
                        let ok = properties.keys().any(|k| {
                            !seen_keys.iter().any(|s| s == k) && k.as_bytes().starts_with(buf)
                        });
                        if !ok {
                            return;
                        }
                    }
                    out.push(self);
                }
                Some(Frame::ExactString { target, pos, .. }) if target.get(*pos) == Some(&byte) => {
                    *pos += 1;
                    out.push(self);
                }
                _ => {}
            }
            return;
        }

        let Some(top) = self.stack.pop() else {
            return;
        };

        match top {
            Frame::Done => {
                if is_json_ws(byte) {
                    self.stack.push(Frame::Done);
                    out.push(self);
                }
            }
            Frame::ExpectAnyValue => {
                self.enter_any_value(byte, schema, out);
            }
            Frame::ExpectValue(idx) => {
                if is_json_ws(byte) {
                    self.stack.push(Frame::ExpectValue(idx));
                    out.push(self);
                    return;
                }
                match &schema.nodes[idx] {
                    SchemaNode::Any => self.enter_any_value(byte, schema, out),
                    SchemaNode::Null => {
                        if byte == b'n' {
                            self.stack.push(Frame::Literal {
                                expected: literal_null_arc(),
                                pos: 1,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::Boolean => {
                        if byte == b't' {
                            self.stack.push(Frame::Literal {
                                expected: literal_true_arc(),
                                pos: 1,
                            });
                            out.push(self);
                        } else if byte == b'f' {
                            self.stack.push(Frame::Literal {
                                expected: literal_false_arc(),
                                pos: 1,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::Integer => {
                        self.stack.push(Frame::InNumber {
                            integer_only: true,
                            phase: NumberPhase::Start,
                        });
                        self.step_byte(byte, schema, out);
                    }
                    SchemaNode::Number => {
                        self.stack.push(Frame::InNumber {
                            integer_only: false,
                            phase: NumberPhase::Start,
                        });
                        self.step_byte(byte, schema, out);
                    }
                    SchemaNode::String => {
                        if byte == b'"' {
                            self.stack.push(Frame::InString {
                                escape: EscapeState::None,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::ExactLiteral(lit) => {
                        if lit.first() == Some(&byte) {
                            if lit.len() > 1 {
                                self.stack.push(Frame::Literal {
                                    expected: Arc::clone(lit),
                                    pos: 1,
                                });
                            }
                            out.push(self);
                        }
                    }
                    SchemaNode::ExactString(s) => {
                        if byte == b'"' {
                            self.stack.push(Frame::ExactString {
                                target: Arc::clone(s),
                                pos: 0,
                                escape: EscapeState::None,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::Object { .. } => {
                        if byte == b'{' {
                            self.stack.push(Frame::InObject {
                                schema_idx: idx,
                                seen_keys: Vec::new(),
                                phase: ObjectPhase::AfterOpen,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::Array {
                        items,
                        min_items,
                        max_items,
                    } => {
                        if byte == b'[' {
                            self.stack.push(Frame::InArray {
                                items_schema: *items,
                                min_items: *min_items,
                                max_items: *max_items,
                                count: 0,
                                phase: ArrayPhase::AfterOpen,
                            });
                            out.push(self);
                        }
                    }
                    SchemaNode::AnyOf(alts) => {
                        for &alt in alts {
                            let mut b = self.clone();
                            b.stack.push(Frame::ExpectValue(alt));
                            b.step_byte(byte, schema, out);
                            if out.len() >= MAX_BRANCHES {
                                break;
                            }
                        }
                    }
                }
            }
            Frame::Literal { expected, pos } => {
                if expected.get(pos) == Some(&byte) {
                    if pos + 1 < expected.len() {
                        self.stack.push(Frame::Literal {
                            expected,
                            pos: pos + 1,
                        });
                    }
                    out.push(self);
                }
            }
            Frame::ExactString {
                target,
                pos,
                escape,
            } => {
                match escape {
                    EscapeState::None => {
                        if byte == b'"' {
                            if pos == target.len() {
                                out.push(self);
                            }
                        } else if byte == b'\\' {
                            if pos < target.len() {
                                self.stack.push(Frame::ExactString {
                                    target,
                                    pos,
                                    escape: EscapeState::AfterBackslash,
                                });
                                out.push(self);
                            }
                        } else if byte >= 0x20 && target.get(pos) == Some(&byte) {
                            if let Some(rem) = utf8_lead_continuation_len(byte) {
                                self.utf8_rem = rem;
                            } else if byte >= 0x80 {
                                return;
                            }
                            self.stack.push(Frame::ExactString {
                                target,
                                pos: pos + 1,
                                escape: EscapeState::None,
                            });
                            out.push(self);
                        }
                    }
                    EscapeState::AfterBackslash => {
                        if let Some(unescaped) = decode_simple_escape(byte) {
                            if target.get(pos) == Some(&unescaped) {
                                self.stack.push(Frame::ExactString {
                                    target,
                                    pos: pos + 1,
                                    escape: EscapeState::None,
                                });
                                out.push(self);
                            }
                        } else if byte == b'u' {
                            // Keep unicode escape simple: reject `\uXXXX` inside ExactString
                            // unless target has remaining bytes (rare in enum keys).
                        }
                    }
                    EscapeState::UnicodeHex(_) => {}
                }
            }
            Frame::InString { escape } => match escape {
                EscapeState::None => {
                    if byte == b'"' {
                        out.push(self);
                    } else if byte == b'\\' {
                        self.stack.push(Frame::InString {
                            escape: EscapeState::AfterBackslash,
                        });
                        out.push(self);
                    } else if byte < 0x20 {
                        // Unescaped control bytes are invalid in JSON strings.
                    } else if byte < 0x80 {
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    } else if let Some(rem) = utf8_lead_continuation_len(byte) {
                        self.utf8_rem = rem;
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    }
                }
                EscapeState::AfterBackslash => {
                    if decode_simple_escape(byte).is_some() {
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    } else if byte == b'u' {
                        self.stack.push(Frame::InString {
                            escape: EscapeState::UnicodeHex(4),
                        });
                        out.push(self);
                    }
                }
                EscapeState::UnicodeHex(rem) => {
                    if byte.is_ascii_hexdigit() {
                        let next_esc = if rem <= 1 {
                            EscapeState::None
                        } else {
                            EscapeState::UnicodeHex(rem - 1)
                        };
                        self.stack.push(Frame::InString { escape: next_esc });
                        out.push(self);
                    }
                }
            },
            Frame::InNumber {
                integer_only,
                phase,
            } => {
                let next_phase = match phase {
                    NumberPhase::Start => match byte {
                        b'-' => Some(NumberPhase::AfterMinus),
                        b'0' => Some(NumberPhase::AfterZero),
                        b'1'..=b'9' => Some(NumberPhase::InInt),
                        _ => None,
                    },
                    NumberPhase::AfterMinus => match byte {
                        b'0' => Some(NumberPhase::AfterZero),
                        b'1'..=b'9' => Some(NumberPhase::InInt),
                        _ => None,
                    },
                    NumberPhase::AfterZero => match byte {
                        b'.' if !integer_only => Some(NumberPhase::AfterDot),
                        b'e' | b'E' if !integer_only => Some(NumberPhase::AfterExp),
                        _ => None,
                    },
                    NumberPhase::InInt => match byte {
                        b'0'..=b'9' => Some(NumberPhase::InInt),
                        b'.' if !integer_only => Some(NumberPhase::AfterDot),
                        b'e' | b'E' if !integer_only => Some(NumberPhase::AfterExp),
                        _ => None,
                    },
                    NumberPhase::AfterDot => match byte {
                        b'0'..=b'9' => Some(NumberPhase::InFrac),
                        _ => None,
                    },
                    NumberPhase::InFrac => match byte {
                        b'0'..=b'9' => Some(NumberPhase::InFrac),
                        b'e' | b'E' => Some(NumberPhase::AfterExp),
                        _ => None,
                    },
                    NumberPhase::AfterExp => match byte {
                        b'+' | b'-' => Some(NumberPhase::AfterExpSign),
                        b'0'..=b'9' => Some(NumberPhase::InExp),
                        _ => None,
                    },
                    NumberPhase::AfterExpSign | NumberPhase::InExp => match byte {
                        b'0'..=b'9' => Some(NumberPhase::InExp),
                        _ => None,
                    },
                };
                if let Some(np) = next_phase {
                    self.stack.push(Frame::InNumber {
                        integer_only,
                        phase: np,
                    });
                    out.push(self);
                } else if phase.is_accepting() {
                    // Number finished: re-process delimiter byte in the parent frame.
                    self.step_byte(byte, schema, out);
                }
            }
            Frame::InObject {
                schema_idx,
                mut seen_keys,
                phase,
            } => {
                let SchemaNode::Object {
                    properties,
                    required,
                    additional_properties,
                } = &schema.nodes[schema_idx]
                else {
                    return;
                };
                match phase {
                    ObjectPhase::AfterOpen => {
                        if is_json_ws(byte) {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterOpen,
                            });
                            out.push(self);
                        } else if byte == b'}' {
                            if all_required_seen(required, &seen_keys) {
                                out.push(self);
                            }
                        } else if byte == b'"'
                            && can_add_more_keys(properties, &seen_keys, additional_properties)
                        {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::InKey {
                                    buf: Vec::new(),
                                    escape: EscapeState::None,
                                },
                            });
                            out.push(self);
                        }
                    }
                    ObjectPhase::InKey { mut buf, escape } => match escape {
                        EscapeState::None => {
                            if byte == b'"' {
                                let Ok(key) = String::from_utf8(buf) else {
                                    return;
                                };
                                // Reject duplicate keys.
                                if seen_keys.iter().any(|s| s == &key) {
                                    return;
                                }
                                if matches!(additional_properties, AdditionalProps::False)
                                    && !properties.contains_key(&key)
                                {
                                    return;
                                }
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::AfterKey { key },
                                });
                                out.push(self);
                            } else if byte == b'\\' {
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: EscapeState::AfterBackslash,
                                    },
                                });
                                out.push(self);
                            } else if byte < 0x20 {
                                // Unescaped control bytes are invalid in JSON keys.
                            } else {
                                if byte >= 0x80 {
                                    let Some(rem) = utf8_lead_continuation_len(byte) else {
                                        return;
                                    };
                                    self.utf8_rem = rem;
                                }
                                buf.push(byte);
                                if matches!(additional_properties, AdditionalProps::False) {
                                    let ok = properties.keys().any(|k| {
                                        !seen_keys.iter().any(|s| s == k)
                                            && k.as_bytes().starts_with(&buf)
                                    });
                                    if !ok {
                                        return;
                                    }
                                }
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: EscapeState::None,
                                    },
                                });
                                out.push(self);
                            }
                        }
                        EscapeState::AfterBackslash => {
                            if let Some(unescaped) = decode_simple_escape(byte) {
                                buf.push(unescaped);
                                if matches!(additional_properties, AdditionalProps::False) {
                                    let ok = properties.keys().any(|k| {
                                        !seen_keys.iter().any(|s| s == k)
                                            && k.as_bytes().starts_with(&buf)
                                    });
                                    if !ok {
                                        return;
                                    }
                                }
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: EscapeState::None,
                                    },
                                });
                                out.push(self);
                            } else if byte == b'u'
                                && !matches!(additional_properties, AdditionalProps::False)
                            {
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: EscapeState::UnicodeHex(4),
                                    },
                                });
                                out.push(self);
                            }
                        }
                        EscapeState::UnicodeHex(rem) => {
                            if byte.is_ascii_hexdigit() {
                                let next_esc = if rem <= 1 {
                                    EscapeState::None
                                } else {
                                    EscapeState::UnicodeHex(rem - 1)
                                };
                                self.stack.push(Frame::InObject {
                                    schema_idx,
                                    seen_keys,
                                    phase: ObjectPhase::InKey {
                                        buf,
                                        escape: next_esc,
                                    },
                                });
                                out.push(self);
                            }
                        }
                    },
                    ObjectPhase::AfterKey { key } => {
                        if is_json_ws(byte) {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterKey { key },
                            });
                            out.push(self);
                        } else if byte == b':' {
                            let val_schema =
                                properties
                                    .get(&key)
                                    .copied()
                                    .or(match additional_properties {
                                        AdditionalProps::Schema(s) => Some(*s),
                                        AdditionalProps::Any | AdditionalProps::False => None,
                                    });
                            seen_keys.push(key);
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterValue,
                            });
                            if let Some(vs) = val_schema {
                                self.stack.push(Frame::ExpectValue(vs));
                            } else {
                                self.stack.push(Frame::ExpectAnyValue);
                            }
                            out.push(self);
                        }
                    }
                    ObjectPhase::AfterValue => {
                        if is_json_ws(byte) {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterValue,
                            });
                            out.push(self);
                        } else if byte == b'}' {
                            if all_required_seen(required, &seen_keys) {
                                out.push(self);
                            }
                        } else if byte == b','
                            && can_add_more_keys(properties, &seen_keys, additional_properties)
                        {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterComma,
                            });
                            out.push(self);
                        }
                    }
                    ObjectPhase::AfterComma => {
                        if is_json_ws(byte) {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::AfterComma,
                            });
                            out.push(self);
                        } else if byte == b'"' {
                            self.stack.push(Frame::InObject {
                                schema_idx,
                                seen_keys,
                                phase: ObjectPhase::InKey {
                                    buf: Vec::new(),
                                    escape: EscapeState::None,
                                },
                            });
                            out.push(self);
                        }
                    }
                }
            }
            Frame::InArray {
                items_schema,
                min_items,
                max_items,
                count,
                phase,
            } => match phase {
                ArrayPhase::AfterOpen => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count,
                            phase: ArrayPhase::AfterOpen,
                        });
                        out.push(self);
                    } else if byte == b']' {
                        if count >= min_items {
                            out.push(self);
                        }
                    } else if max_items.is_none_or(|m| count < m) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count: count + 1,
                            phase: ArrayPhase::AfterValue,
                        });
                        if let Some(is) = items_schema {
                            self.stack.push(Frame::ExpectValue(is));
                            self.step_byte(byte, schema, out);
                        } else {
                            self.enter_any_value(byte, schema, out);
                        }
                    }
                }
                ArrayPhase::AfterValue => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count,
                            phase: ArrayPhase::AfterValue,
                        });
                        out.push(self);
                    } else if byte == b']' {
                        if count >= min_items {
                            out.push(self);
                        }
                    } else if byte == b',' && max_items.is_none_or(|m| count < m) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count,
                            phase: ArrayPhase::AfterComma,
                        });
                        out.push(self);
                    }
                }
                ArrayPhase::AfterComma => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count,
                            phase: ArrayPhase::AfterComma,
                        });
                        out.push(self);
                    } else {
                        self.stack.push(Frame::InArray {
                            items_schema,
                            min_items,
                            max_items,
                            count: count + 1,
                            phase: ArrayPhase::AfterValue,
                        });
                        if let Some(is) = items_schema {
                            self.stack.push(Frame::ExpectValue(is));
                            self.step_byte(byte, schema, out);
                        } else {
                            self.enter_any_value(byte, schema, out);
                        }
                    }
                }
            },
            Frame::AnyObject { phase } => match phase {
                AnyObjectPhase::AfterOpen => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterOpen,
                        });
                        out.push(self);
                    } else if byte == b'}' {
                        out.push(self);
                    } else if byte == b'"' {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterKey,
                        });
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    }
                }
                AnyObjectPhase::AfterKey => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterKey,
                        });
                        out.push(self);
                    } else if byte == b':' {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterValue,
                        });
                        self.push_any_value_frame();
                        out.push(self);
                    }
                }
                AnyObjectPhase::AfterValue => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterValue,
                        });
                        out.push(self);
                    } else if byte == b'}' {
                        out.push(self);
                    } else if byte == b',' {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterComma,
                        });
                        out.push(self);
                    }
                }
                AnyObjectPhase::AfterComma => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterComma,
                        });
                        out.push(self);
                    } else if byte == b'"' {
                        self.stack.push(Frame::AnyObject {
                            phase: AnyObjectPhase::AfterKey,
                        });
                        self.stack.push(Frame::InString {
                            escape: EscapeState::None,
                        });
                        out.push(self);
                    }
                }
            },
            Frame::AnyArray { phase } => match phase {
                ArrayPhase::AfterOpen => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterOpen,
                        });
                        out.push(self);
                    } else if byte == b']' {
                        out.push(self);
                    } else {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterValue,
                        });
                        self.enter_any_value(byte, schema, out);
                    }
                }
                ArrayPhase::AfterValue => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterValue,
                        });
                        out.push(self);
                    } else if byte == b']' {
                        out.push(self);
                    } else if byte == b',' {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterComma,
                        });
                        out.push(self);
                    }
                }
                ArrayPhase::AfterComma => {
                    if is_json_ws(byte) {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterComma,
                        });
                        out.push(self);
                    } else {
                        self.stack.push(Frame::AnyArray {
                            phase: ArrayPhase::AfterValue,
                        });
                        self.enter_any_value(byte, schema, out);
                    }
                }
            },
        }
    }

    fn push_any_value_frame(&mut self) {
        self.stack.push(Frame::ExpectAnyValue);
    }

    fn enter_any_value(
        mut self,
        byte: u8,
        schema: &CompiledJsonSchema,
        out: &mut Vec<ParserBranch>,
    ) {
        if is_json_ws(byte) {
            self.push_any_value_frame();
            out.push(self);
            return;
        }
        match byte {
            b'"' => {
                self.stack.push(Frame::InString {
                    escape: EscapeState::None,
                });
                out.push(self);
            }
            b'{' => {
                self.stack.push(Frame::AnyObject {
                    phase: AnyObjectPhase::AfterOpen,
                });
                out.push(self);
            }
            b'[' => {
                self.stack.push(Frame::AnyArray {
                    phase: ArrayPhase::AfterOpen,
                });
                out.push(self);
            }
            b't' => {
                self.stack.push(Frame::Literal {
                    expected: literal_true_arc(),
                    pos: 1,
                });
                out.push(self);
            }
            b'f' => {
                self.stack.push(Frame::Literal {
                    expected: literal_false_arc(),
                    pos: 1,
                });
                out.push(self);
            }
            b'n' => {
                self.stack.push(Frame::Literal {
                    expected: literal_null_arc(),
                    pos: 1,
                });
                out.push(self);
            }
            b'-' | b'0'..=b'9' => {
                self.stack.push(Frame::InNumber {
                    integer_only: false,
                    phase: NumberPhase::Start,
                });
                self.step_byte(byte, schema, out);
            }
            _ => {}
        }
    }
}

fn mark_schema_first_bytes(schema: &CompiledJsonSchema, idx: usize, allowed: &mut [bool; 256]) {
    match &schema.nodes[idx] {
        SchemaNode::Any => {
            for &b in b"\"{[tfn-0123456789" {
                allowed[b as usize] = true;
            }
        }
        SchemaNode::Null => allowed[b'n' as usize] = true,
        SchemaNode::Boolean => {
            allowed[b't' as usize] = true;
            allowed[b'f' as usize] = true;
        }
        SchemaNode::Integer | SchemaNode::Number => {
            allowed[b'-' as usize] = true;
            for b in b'0'..=b'9' {
                allowed[b as usize] = true;
            }
        }
        SchemaNode::String | SchemaNode::ExactString(_) => allowed[b'"' as usize] = true,
        SchemaNode::ExactLiteral(lit) => {
            if let Some(&b) = lit.first() {
                allowed[b as usize] = true;
            }
        }
        SchemaNode::Object { .. } => allowed[b'{' as usize] = true,
        SchemaNode::Array { .. } => allowed[b'[' as usize] = true,
        SchemaNode::AnyOf(alts) => {
            for &alt in alts {
                mark_schema_first_bytes(schema, alt, allowed);
            }
        }
    }
}

fn all_required_seen(required: &[String], seen_keys: &[String]) -> bool {
    required
        .iter()
        .all(|req| seen_keys.iter().any(|seen| seen == req))
}

fn can_add_more_keys(
    properties: &BTreeMap<String, usize>,
    seen_keys: &[String],
    additional: &AdditionalProps,
) -> bool {
    match additional {
        AdditionalProps::Any | AdditionalProps::Schema(_) => true,
        AdditionalProps::False => properties.keys().any(|k| !seen_keys.iter().any(|s| s == k)),
    }
}

#[inline]
fn decode_simple_escape(byte: u8) -> Option<u8> {
    match byte {
        b'"' => Some(b'"'),
        b'\\' => Some(b'\\'),
        b'/' => Some(b'/'),
        b'b' => Some(0x08),
        b'f' => Some(0x0C),
        b'n' => Some(b'\n'),
        b'r' => Some(b'\r'),
        b't' => Some(b'\t'),
        _ => None,
    }
}

#[inline]
fn utf8_lead_continuation_len(byte: u8) -> Option<u8> {
    match byte {
        0xC2..=0xDF => Some(1),
        0xE0..=0xEF => Some(2),
        0xF0..=0xF4 => Some(3),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Public per-request constraint controller
// ---------------------------------------------------------------------------

/// Stateful per-request structured-output constraint (JSON object / JSON Schema).
///
/// Tracks optional `<think>...</think>` reasoning prefixes before activating JSON
/// masking, advances on every sampled token, and writes `u32` vocabulary bitmasks.
#[derive(Debug, Clone)]
pub struct StructuredOutputConstraint {
    schema: Arc<CompiledJsonSchema>,
    vocab: Arc<VocabConstraintIndex>,
    branches: Vec<ParserBranch>,
    waiting_for_think_end: bool,
    think_tail: Vec<u8>,
}

impl StructuredOutputConstraint {
    /// Create a new structured-output constraint for a single request.
    ///
    /// When `wait_for_think_end` is `true`, tokens are unconstrained until `</think>`
    /// has been emitted, after which the JSON/Schema constraint activates immediately.
    pub fn new(
        schema: Arc<CompiledJsonSchema>,
        vocab: Arc<VocabConstraintIndex>,
        wait_for_think_end: bool,
    ) -> Self {
        let mut branches = Vec::new();
        ParserBranch::new(schema.root).expand_expect(&schema, &mut branches);
        Self {
            schema,
            vocab,
            branches,
            waiting_for_think_end: wait_for_think_end,
            think_tail: Vec::new(),
        }
    }

    /// Returns `true` if the current JSON state is complete and may terminate with EOS.
    pub fn can_finish(&self) -> bool {
        !self.waiting_for_think_end && self.branches.iter().any(ParserBranch::can_finish)
    }

    /// Returns `true` if at least one parser branch is alive.
    pub fn is_alive(&self) -> bool {
        self.waiting_for_think_end || !self.branches.is_empty()
    }

    /// Feed raw bytes directly into the JSON FSM (useful for tests and post-`</think>` tails).
    pub fn advance_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.branches = step_branches(&self.branches, b, &self.schema);
            if self.branches.is_empty() {
                break;
            }
        }
    }

    /// Advance the constraint after the worker sampled `token_id`.
    pub fn advance_token(&mut self, token_id: u32) {
        if self.waiting_for_think_end {
            if self.vocab.think_end_ids.contains(&token_id) {
                self.waiting_for_think_end = false;
                self.think_tail.clear();
                return;
            }
            let bytes = self.vocab.bytes_for(token_id);
            self.think_tail.extend_from_slice(bytes);
            let marker = THINK_END_TOKEN.as_bytes();
            if let Some(pos) = find_subslice(&self.think_tail, marker) {
                let after = self.think_tail[pos + marker.len()..].to_vec();
                self.waiting_for_think_end = false;
                self.think_tail.clear();
                self.advance_bytes(&after);
            } else if self.think_tail.len() > marker.len() {
                let drain = self.think_tail.len() - marker.len();
                self.think_tail.drain(..drain);
            }
            return;
        }
        if self.vocab.eos_ids.contains(&token_id) {
            return;
        }
        let bytes = self.vocab.bytes_for(token_id).to_vec();
        self.advance_bytes(&bytes);
    }

    /// Compute the allowed-token bitmask for the next decode step.
    ///
    /// Returns `false` if this step is currently unconstrained (e.g., while inside
    /// `<think>...</think>`), or `true` after writing `bitmask` (length >= [`MASK_WORDS`]).
    pub fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        if self.waiting_for_think_end {
            return false;
        }
        let words = bitmask.len().min(MASK_WORDS);
        if words == 0 {
            return true;
        }

        if self.branches.is_empty() {
            bitmask[..words].fill(0);
            // Fallback: allow EOS so the request terminates cleanly instead of stalling.
            for &eos in &self.vocab.eos_ids {
                let idx = eos as usize;
                if (idx >> 5) < words {
                    bitmask[idx >> 5] |= 1u32 << (idx & 31);
                }
            }
            return true;
        }

        let vocab_key = Arc::as_ptr(&self.vocab) as usize;
        if let Ok(guard) = self.schema.mask_cache.lock()
            && let Some(cached) = guard.entries.get(&(vocab_key, self.branches.clone()))
        {
            bitmask[..words].copy_from_slice(&cached[..words]);
            return true;
        }

        let full = self.compute_full_allowed_mask();
        bitmask[..words].copy_from_slice(&full[..words]);

        let entry_bytes = estimate_mask_cache_entry_bytes(&self.branches);
        if entry_bytes <= MAX_MASK_CACHE_BYTES_PER_SCHEMA
            && let Ok(mut guard) = self.schema.mask_cache.lock()
        {
            if guard.entries.len() >= MAX_CACHED_STATE_MASKS
                || guard.total_bytes.saturating_add(entry_bytes) > MAX_MASK_CACHE_BYTES_PER_SCHEMA
            {
                guard.entries.clear();
                guard.total_bytes = 0;
            }
            let key = (vocab_key, self.branches.clone());
            if guard.entries.insert(key, Arc::new(full)).is_none() {
                guard.total_bytes = guard.total_bytes.saturating_add(entry_bytes);
            }
        }

        true
    }

    fn compute_full_allowed_mask(&self) -> [u32; MASK_WORDS] {
        let mut full = [0u32; MASK_WORDS];

        // Fast path: if any branch is in an unconstrained plain string body, OR the
        // precomputed safe plain-string bitmask in O(MASK_WORDS) (~2 µs).
        let has_plain_string = self
            .branches
            .iter()
            .any(ParserBranch::is_unconstrained_plain_string);
        if has_plain_string {
            for (dst, &src) in full
                .iter_mut()
                .zip(self.vocab.safe_plain_string_mask.iter())
            {
                *dst |= src;
            }
        }

        let mut allowed_first = [false; 256];
        for branch in &self.branches {
            branch.mark_allowed_first_bytes(&self.schema, &mut allowed_first);
        }

        let mut depth_states: Vec<Vec<ParserBranch>> = Vec::with_capacity(32);
        for (first_byte, &is_allowed) in allowed_first.iter().enumerate() {
            if !is_allowed {
                continue;
            }
            let bucket = &self.vocab.sorted_buckets[first_byte];
            if bucket.is_empty() {
                continue;
            }
            let d1 = step_branches(&self.branches, first_byte as u8, &self.schema);
            if d1.is_empty() {
                continue;
            }

            depth_states.clear();
            depth_states.push(Vec::new());
            depth_states.push(d1);
            let mut valid_depth = 1usize;
            let mut dead_depth: Option<usize> = None;
            let first_arr = [first_byte as u8];
            let mut last_bytes: &[u8] = &first_arr;
            let mut prev_was_skipped = true;

            for entry in bucket {
                let idx = entry.tid as usize;
                let word = idx >> 5;
                if word >= MASK_WORDS {
                    prev_was_skipped = true;
                    continue;
                }
                let bit = 1u32 << (idx & 31);
                if (full[word] & bit) != 0 {
                    prev_was_skipped = true;
                    continue;
                }
                let bytes = &self.vocab.token_bytes[idx];
                let common = if prev_was_skipped {
                    last_bytes
                        .iter()
                        .zip(bytes.iter())
                        .take_while(|(x, y)| x == y)
                        .count()
                } else {
                    usize::from(entry.lcp)
                };
                prev_was_skipped = false;

                if let Some(dd) = dead_depth {
                    if common >= dd {
                        last_bytes = bytes;
                        continue;
                    }
                    dead_depth = None;
                }

                let keep_depth = common.min(valid_depth);
                valid_depth = keep_depth;
                depth_states.truncate(valid_depth + 1);
                last_bytes = bytes;

                for &byte_val in &bytes[valid_depth..] {
                    let next_b = step_branches(&depth_states[valid_depth], byte_val, &self.schema);
                    if next_b.is_empty() {
                        dead_depth = Some(valid_depth + 1);
                        break;
                    }
                    depth_states.push(next_b);
                    valid_depth += 1;
                }

                if dead_depth.is_none() {
                    full[word] |= bit;
                }
            }
        }

        if self.can_finish() {
            for &eos in &self.vocab.eos_ids {
                let idx = eos as usize;
                if (idx >> 5) < MASK_WORDS {
                    full[idx >> 5] |= 1u32 << (idx & 31);
                }
            }
        }

        full
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn step_branches(
    branches: &[ParserBranch],
    byte: u8,
    schema: &CompiledJsonSchema,
) -> Vec<ParserBranch> {
    let mut next = Vec::with_capacity(branches.len().saturating_mul(2).min(MAX_BRANCHES));
    for branch in branches {
        branch.clone().step_byte(byte, schema, &mut next);
        if next.len() >= MAX_BRANCHES {
            break;
        }
    }
    if next.is_empty() {
        return Vec::new();
    }
    // Deduplicate surviving branches directly via `ParserBranch: Eq + Hash` (zero string formatting).
    let mut deduped = Vec::with_capacity(next.len().min(MAX_BRANCHES));
    let mut seen_large: Option<HashSet<ParserBranch>> = None;
    let mut expanded = Vec::with_capacity(4);
    for b in next {
        expanded.clear();
        b.expand_expect(schema, &mut expanded);
        for eb in expanded.drain(..) {
            let is_new = if let Some(ref mut set) = seen_large {
                set.insert(eb.clone())
            } else if deduped.len() < 8 {
                !deduped.contains(&eb)
            } else {
                let mut set: HashSet<ParserBranch> = deduped.iter().cloned().collect();
                let inserted = set.insert(eb.clone());
                seen_large = Some(set);
                inserted
            };
            if is_new {
                deduped.push(eb);
                if deduped.len() >= MAX_BRANCHES {
                    return deduped;
                }
            }
        }
    }
    deduped
}

#[cfg(test)]
fn branches_accept_bytes(
    branches: &[ParserBranch],
    bytes: &[u8],
    schema: &CompiledJsonSchema,
) -> bool {
    if bytes.is_empty() {
        return false;
    }
    // Single-byte fast path avoids cloning/allocating intermediate vectors for most tokens.
    if bytes.len() == 1 {
        let b = bytes[0];
        let mut tmp = Vec::with_capacity(2);
        for branch in branches {
            tmp.clear();
            branch.clone().step_byte(b, schema, &mut tmp);
            if !tmp.is_empty() {
                return true;
            }
        }
        return false;
    }

    let mut cur: Vec<ParserBranch> = branches.to_vec();
    for &b in bytes {
        cur = step_branches(&cur, b, schema);
        if cur.is_empty() {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn accepts_full_json(schema: &CompiledJsonSchema, text: &str) -> bool {
        let mut branches = Vec::new();
        ParserBranch::new(schema.root).expand_expect(schema, &mut branches);
        for &b in text.as_bytes() {
            branches = step_branches(&branches, b, schema);
            if branches.is_empty() {
                return false;
            }
        }
        branches.iter().any(ParserBranch::can_finish)
    }

    #[test]
    fn parse_response_format_validates_types_and_rejects_unknown_keywords() {
        let (fmt, compiled) = parse_response_format(&json!({"type": "text"})).unwrap();
        assert_eq!(fmt, ResponseFormat::Text);
        assert!(compiled.is_none());

        let (fmt, compiled) = parse_response_format(&json!({"type": "json_object"})).unwrap();
        assert_eq!(fmt, ResponseFormat::JsonObject);
        assert!(compiled.is_some());

        let (fmt, compiled) = parse_response_format(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "ok": {"type": "boolean"},
                        "count": {"type": "integer"}
                    },
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        }))
        .unwrap();
        assert!(matches!(fmt, ResponseFormat::JsonSchema(_)));
        assert!(compiled.is_some());

        // Unsupported type
        assert!(parse_response_format(&json!({"type": "xml"})).is_err());
        // Missing name
        assert!(
            parse_response_format(&json!({
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object"}}
            }))
            .is_err()
        );
        // Unsupported keyword `pattern` must be rejected explicitly (not silently ignored)
        let err = parse_response_format(&json!({
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "schema": {"type": "string", "pattern": "^[a-z]+$"}
            }
        }))
        .unwrap_err();
        assert!(err.to_string().contains("pattern"));
    }

    #[test]
    fn json_object_accepts_arbitrary_valid_objects_and_rejects_non_objects() {
        let schema = CompiledJsonSchema::any_object();
        assert!(accepts_full_json(&schema, r#"{}"#));
        assert!(accepts_full_json(
            &schema,
            r#"{"a": 1, "b": [true, false, null, -3.14e+2, "hi\n中"], "c": {"k": "v"}}"#
        ));
        assert!(!accepts_full_json(&schema, r#"[1, 2, 3]"#));
        assert!(!accepts_full_json(&schema, r#""hello""#));
        assert!(!accepts_full_json(&schema, r#"{"a": 1,}"#));
        assert!(!accepts_full_json(&schema, r#"{"a": 1"#));
    }

    #[test]
    fn json_schema_enforces_required_additional_properties_enum_anyof_and_refs() {
        let schema_json = json!({
            "$defs": {
                "status": {
                    "type": "string",
                    "enum": ["ok", "error"]
                }
            },
            "type": "object",
            "properties": {
                "status": {"$ref": "#/$defs/status"},
                "code": {"type": "integer"},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2}
            },
            "required": ["status", "code"],
            "additionalProperties": false
        });
        let schema = CompiledJsonSchema::compile(&schema_json).unwrap();

        assert!(accepts_full_json(
            &schema,
            r#"{"status":"ok","code":200,"note":null,"tags":["a"]}"#
        ));
        assert!(accepts_full_json(
            &schema,
            r#"{"code": 404, "status": "error", "note": "missing", "tags": ["x", "y"]}"#
        ));
        // Missing required key `code`
        assert!(!accepts_full_json(&schema, r#"{"status":"ok"}"#));
        // Unknown property rejected when additionalProperties == false
        assert!(!accepts_full_json(
            &schema,
            r#"{"status":"ok","code":200,"extra":1}"#
        ));
        // Invalid enum value
        assert!(!accepts_full_json(
            &schema,
            r#"{"status":"pending","code":200}"#
        ));
        // Float rejected for integer
        assert!(!accepts_full_json(
            &schema,
            r#"{"status":"ok","code":20.5}"#
        ));
        // Array bounds violated
        assert!(!accepts_full_json(
            &schema,
            r#"{"status":"ok","code":200,"tags":[]}"#
        ));
        assert!(!accepts_full_json(
            &schema,
            r#"{"status":"ok","code":200,"tags":["a","b","c"]}"#
        ));
    }

    #[test]
    fn recursive_ref_is_explicitly_rejected() {
        let err = CompiledJsonSchema::compile(&json!({
            "$defs": {
                "node": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/node"}}
                }
            },
            "$ref": "#/$defs/node"
        }))
        .unwrap_err();
        assert!(err.to_string().contains("recursive"));
    }

    /// Independent JSON Schema validator implementing Draft 2020-12 semantics (including exact-1
    /// `oneOf` counting) over parsed `serde_json::Value` to cross-check the compiled automaton.
    fn independent_validate(root: &Value, schema: &Value, instance: &Value) -> bool {
        let Some(obj) = schema.as_object() else {
            return false;
        };
        if let Some(ref_str) = obj.get("$ref").and_then(Value::as_str) {
            let Some(ptr) = ref_str.strip_prefix('#') else {
                return false;
            };
            let Some(target) = (if ptr.is_empty() {
                Some(root)
            } else {
                root.pointer(ptr)
            }) else {
                return false;
            };
            if !independent_validate(root, target, instance) {
                return false;
            }
        }
        if let Some(c) = obj.get("const")
            && instance != c
        {
            return false;
        }
        if let Some(items) = obj.get("enum").and_then(Value::as_array)
            && !items.iter().any(|item| item == instance)
        {
            return false;
        }
        if let Some(branches) = obj.get("anyOf").and_then(Value::as_array)
            && !branches
                .iter()
                .any(|br| independent_validate(root, br, instance))
        {
            return false;
        }
        if let Some(branches) = obj.get("oneOf").and_then(Value::as_array) {
            let matches = branches
                .iter()
                .filter(|br| independent_validate(root, br, instance))
                .count();
            if matches != 1 {
                return false;
            }
        }
        if let Some(ty) = obj.get("type")
            && !value_matches_type_decl(instance, ty).unwrap_or(false)
        {
            return false;
        }
        if let Some(map) = instance.as_object() {
            if let Some(req) = obj.get("required").and_then(Value::as_array) {
                for r in req {
                    if let Some(k) = r.as_str()
                        && !map.contains_key(k)
                    {
                        return false;
                    }
                }
            }
            let props = obj.get("properties").and_then(Value::as_object);
            for (k, v) in map {
                if let Some(prop_schema) = props.and_then(|p| p.get(k)) {
                    if !independent_validate(root, prop_schema, v) {
                        return false;
                    }
                } else if let Some(ap) = obj.get("additionalProperties") {
                    match ap {
                        Value::Bool(false) => return false,
                        Value::Bool(true) => {}
                        Value::Object(_) => {
                            if !independent_validate(root, ap, v) {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
        if let Some(arr) = instance.as_array() {
            if let Some(min) = obj.get("minItems").and_then(Value::as_u64)
                && (arr.len() as u64) < min
            {
                return false;
            }
            if let Some(max) = obj.get("maxItems").and_then(Value::as_u64)
                && (arr.len() as u64) > max
            {
                return false;
            }
            if let Some(item_schema) = obj.get("items") {
                for elem in arr {
                    if !independent_validate(root, item_schema, elem) {
                        return false;
                    }
                }
            }
        }
        true
    }

    #[test]
    fn oneof_rejects_overlapping_branches_and_accepts_provably_disjoint_unions() {
        // Counterexample from Issue #106: `integer` is a subset of `number`, so `1` matches both
        // branches. `anyOf` accepts `1`; `oneOf` MUST be rejected at compile time rather than
        // downgraded to `AnyOf`.
        let overlapping_num = json!({
            "oneOf": [{"type": "integer"}, {"type": "number"}]
        });
        let err = CompiledJsonSchema::compile(&overlapping_num).unwrap_err();
        assert!(
            err.to_string().contains("mutually exclusive"),
            "unexpected error: {err}"
        );
        // Independent validator confirms `1` violates `oneOf`, while `1.5` matches only `number`.
        assert!(!independent_validate(
            &overlapping_num,
            &overlapping_num,
            &json!(1)
        ));
        assert!(independent_validate(
            &overlapping_num,
            &overlapping_num,
            &json!(1.5)
        ));

        // Overlapping open objects: `{"a": 1, "b": 2}` matches both branches. Must be rejected.
        let overlapping_obj = json!({
            "oneOf": [
                {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                {"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["b"]}
            ]
        });
        assert!(CompiledJsonSchema::compile(&overlapping_obj).is_err());

        // Overlapping const + string: `"ok"` matches both branches. Must be rejected.
        let overlapping_str = json!({
            "oneOf": [{"const": "ok"}, {"type": "string"}]
        });
        assert!(CompiledJsonSchema::compile(&overlapping_str).is_err());

        // Overlapping numeric literals `1` vs `1.0`: equal in JSON Schema. Must be rejected.
        let overlapping_lit = json!({
            "oneOf": [{"const": 1}, {"const": 1.0}]
        });
        assert!(CompiledJsonSchema::compile(&overlapping_lit).is_err());

        // Sibling keyword combined with `oneOf`/`anyOf` must be rejected (no silent drop).
        let sibling_oneof = json!({
            "type": "object",
            "oneOf": [{"type": "string"}, {"type": "null"}]
        });
        assert!(CompiledJsonSchema::compile(&sibling_oneof).is_err());

        // Provably disjoint primitive `oneOf`: string | null | boolean.
        let disjoint_prim = json!({
            "oneOf": [{"type": "string"}, {"type": "null"}, {"type": "boolean"}]
        });
        let compiled_prim = CompiledJsonSchema::compile(&disjoint_prim).unwrap();
        for sample in [r#""hi""#, "null", "true", "false", "123", "{}", "[]"] {
            let val: Value = serde_json::from_str(sample).unwrap();
            assert_eq!(
                accepts_full_json(&compiled_prim, sample),
                independent_validate(&disjoint_prim, &disjoint_prim, &val),
                "parity mismatch for {sample}"
            );
        }

        // Provably disjoint discriminated-union objects (standard Agent action schema).
        let tagged_union = json!({
            "oneOf": [
                {
                    "type": "object",
                    "properties": {
                        "action": {"const": "read"},
                        "path": {"type": "string"}
                    },
                    "required": ["action", "path"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {
                        "action": {"const": "calc"},
                        "expression": {"type": "string"},
                        "result": {"type": "integer"}
                    },
                    "required": ["action", "expression", "result"],
                    "additionalProperties": false
                }
            ]
        });
        let compiled_union = CompiledJsonSchema::compile(&tagged_union).unwrap();
        let samples = [
            r#"{"action":"read","path":"README.md"}"#,
            r#"{"action":"calc","expression":"17 * 23","result":391}"#,
            r#"{"action":"read","expression":"1+1","result":2}"#,
            r#"{"action":"unknown","path":"a"}"#,
            r#"{"action":"calc","expression":"1+1","result":2.5}"#,
            r#"{"action":"read","path":"a","extra":1}"#,
        ];
        for sample in samples {
            let val: Value = serde_json::from_str(sample).unwrap();
            assert_eq!(
                accepts_full_json(&compiled_union, sample),
                independent_validate(&tagged_union, &tagged_union, &val),
                "parity mismatch for {sample}"
            );
        }

        // Disjoint closed objects via mutually forbidden required keys.
        let closed_disjoint = json!({
            "oneOf": [
                {
                    "type": "object",
                    "properties": {"left": {"type": "integer"}},
                    "required": ["left"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {"right": {"type": "integer"}},
                    "required": ["right"],
                    "additionalProperties": false
                }
            ]
        });
        let compiled_closed = CompiledJsonSchema::compile(&closed_disjoint).unwrap();
        for sample in [
            r#"{"left":1}"#,
            r#"{"right":2}"#,
            r#"{"left":1,"right":2}"#,
            r#"{}"#,
        ] {
            let val: Value = serde_json::from_str(sample).unwrap();
            assert_eq!(
                accepts_full_json(&compiled_closed, sample),
                independent_validate(&closed_disjoint, &closed_disjoint, &val),
                "parity mismatch for {sample}"
            );
        }
    }

    #[test]
    fn sorted_lcp_prefix_mask_matches_bruteforce_across_all_states() -> Result<()> {
        let raw_tokens: Vec<&[u8]> = vec![
            b"",
            b"{",
            b"{\"",
            b"{\"tool\"",
            b"{\"tool\":",
            b"{\"tool\":\"",
            b"{\"tool\":\"search\"",
            b"{\"tool\":\"calc\"",
            b"{\"tool\":\"unknown\"",
            b"\"",
            b"\"tool\"",
            b"\"tool",
            b"\"to",
            b"\"query\"",
            b"\"query",
            b"\"limit\"",
            b"\"limit",
            b"\"bad_key\"",
            b":",
            b":\"",
            b": ",
            b",",
            b",\"",
            b"}",
            b"}\n",
            b"search",
            b"search\"",
            b"sear",
            b"sea",
            b"calc",
            b"calc\"",
            b"hello",
            b"hello ",
            b"hello\"",
            b"hello\\nworld",
            b"hello\\x",
            b"\\\"",
            b"\\n",
            b"\\u0041",
            b"\\u004G",
            b"0",
            b"1",
            b"16",
            b"16}",
            b"16,",
            b"-42",
            b"3.14",
            b"true",
            b"false",
            b"null",
            "昇腾".as_bytes(),
            &"昇腾".as_bytes()[..3],
            &"昇腾".as_bytes()[3..],
        ];
        let vocab_len = raw_tokens.len();
        let token_bytes: Vec<Vec<u8>> = raw_tokens.iter().map(|s| s.to_vec()).collect();
        let eos_ids = vec![0u32];
        let mut first_byte_buckets: Box<[Vec<u32>; 256]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        let mut safe_plain_string_mask = vec![0u32; MASK_WORDS];
        for (id, bytes) in token_bytes.iter().enumerate() {
            if id == 0 {
                continue;
            }
            if let Some(&first) = bytes.first() {
                first_byte_buckets[first as usize].push(id as u32);
                if is_safe_plain_json_string_bytes(bytes) {
                    safe_plain_string_mask[id >> 5] |= 1u32 << (id & 31);
                }
            }
        }
        let sorted_buckets: Box<[Vec<SortedBucketToken>; 256]> =
            Box::new(std::array::from_fn(|b| {
                let mut tids = first_byte_buckets[b].clone();
                tids.sort_by(|&a, &c| {
                    token_bytes[a as usize]
                        .cmp(&token_bytes[c as usize])
                        .then_with(|| a.cmp(&c))
                });
                let mut entries = Vec::with_capacity(tids.len());
                for (i, &tid) in tids.iter().enumerate() {
                    let lcp = if i == 0 {
                        0u16
                    } else {
                        token_bytes[tids[i - 1] as usize]
                            .iter()
                            .zip(token_bytes[tid as usize].iter())
                            .take_while(|(x, y)| x == y)
                            .count() as u16
                    };
                    entries.push(SortedBucketToken { tid, lcp });
                }
                entries
            }));
        let vocab = Arc::new(VocabConstraintIndex {
            vocab_len,
            token_bytes,
            eos_ids,
            think_end_ids: Vec::new(),
            sorted_buckets,
            safe_plain_string_mask,
            interned_schemas: Mutex::new(Vec::new()),
        });

        let schema_val = json!({
            "type": "object",
            "properties": {
                "tool": {"type": "string", "enum": ["search", "calc"]},
                "query": {"type": "string"},
                "limit": {"type": "integer"}
            },
            "required": ["tool", "query", "limit"],
            "additionalProperties": false
        });
        let schema = vocab.intern_schema(CompiledJsonSchema::compile(&schema_val)?);
        let sibling_schema = vocab.intern_schema(CompiledJsonSchema::compile(&schema_val)?);
        assert!(Arc::ptr_eq(&schema, &sibling_schema));
        let mut constraint =
            StructuredOutputConstraint::new(Arc::clone(&schema), Arc::clone(&vocab), false);
        let mut sibling =
            StructuredOutputConstraint::new(sibling_schema, Arc::clone(&vocab), false);

        let valid_payload =
            r#"{"tool":"search","query":"hello\nworld 昇腾","limit":16}"#.as_bytes();
        let mut fast_mask = [0u32; 4];
        let mut cached_mask = [0u32; 4];
        for step_idx in 0..=valid_payload.len() {
            assert!(constraint.fill_allowed_mask(&mut fast_mask));
            // Second call hits the schema-level state bitmask cache (`O(1)` memcpy).
            assert!(sibling.fill_allowed_mask(&mut cached_mask));
            assert_eq!(fast_mask, cached_mask, "cache mismatch at byte {step_idx}");

            for tid in 0..vocab_len {
                let got = (fast_mask[tid >> 5] & (1u32 << (tid & 31))) != 0;
                let expected = if tid == 0 {
                    constraint.can_finish()
                } else {
                    branches_accept_bytes(&constraint.branches, &vocab.token_bytes[tid], &schema)
                };
                assert_eq!(
                    got,
                    expected,
                    "token {tid} ({:?}) mismatch at byte {step_idx}",
                    String::from_utf8_lossy(&vocab.token_bytes[tid])
                );
            }

            if let Some(&b) = valid_payload.get(step_idx) {
                constraint.advance_bytes(&[b]);
                sibling.advance_bytes(&[b]);
            }
        }
        assert!(constraint.can_finish());
        Ok(())
    }

    #[test]
    fn mask_cache_bounds_memory_and_shares_large_exact_string_via_arc() -> Result<()> {
        let mut token_bytes: Vec<Vec<u8>> = vec![Vec::new(), b"\"".to_vec(), b"a".to_vec()];
        for b in b'b'..=b'f' {
            token_bytes.push(vec![b]);
        }
        let vocab_len = token_bytes.len();
        let eos_ids = vec![0u32];
        let mut first_byte_buckets: Box<[Vec<u32>; 256]> =
            Box::new(std::array::from_fn(|_| Vec::new()));
        let mut safe_plain_string_mask = vec![0u32; MASK_WORDS];
        for (id, bytes) in token_bytes.iter().enumerate() {
            if let Some(&first) = bytes.first() {
                first_byte_buckets[first as usize].push(id as u32);
                if is_safe_plain_json_string_bytes(bytes) {
                    safe_plain_string_mask[id >> 5] |= 1u32 << (id & 31);
                }
            }
        }
        let sorted_buckets: Box<[Vec<SortedBucketToken>; 256]> =
            Box::new(std::array::from_fn(|b| {
                first_byte_buckets[b]
                    .iter()
                    .enumerate()
                    .map(|(i, &tid)| SortedBucketToken {
                        tid,
                        lcp: if i == 0 { 0 } else { 1 },
                    })
                    .collect()
            }));
        let vocab = Arc::new(VocabConstraintIndex {
            vocab_len,
            token_bytes,
            eos_ids,
            think_end_ids: Vec::new(),
            sorted_buckets,
            safe_plain_string_mask,
            interned_schemas: Mutex::new(Vec::new()),
        });

        let one_mib_const = "a".repeat(1024 * 1024);
        let schema = vocab.intern_schema(CompiledJsonSchema::compile(&json!({
            "const": one_mib_const
        }))?);
        let schema_arc = match &schema.nodes[schema.root] {
            SchemaNode::ExactString(buf) => Arc::clone(buf),
            other => panic!("expected ExactString schema node, got {other:?}"),
        };

        let mut constraint =
            StructuredOutputConstraint::new(Arc::clone(&schema), Arc::clone(&vocab), false);
        let mut mask = [0u32; 4];
        constraint.advance_bytes(b"\"");

        // Walk 350 distinct parser states across the 1 MiB exact string literal:
        // exceeds 8 MiB bitmask budget (~255 entries x 32 KiB) and verifies bounded eviction + Arc sharing.
        for _ in 0..350 {
            assert!(constraint.fill_allowed_mask(&mut mask));
            let branch_arc = match constraint.branches[0].stack.last() {
                Some(Frame::ExactString { target, .. }) => Arc::clone(target),
                other => panic!("expected ExactString frame, got {other:?}"),
            };
            assert!(
                Arc::ptr_eq(&schema_arc, &branch_arc),
                "ExactString.target must share the schema Arc<[u8]> without deep-copying 1 MiB"
            );
            constraint.advance_bytes(b"a");
        }

        let cache = schema.mask_cache.lock().expect("mask_cache lock");
        assert!(
            cache.total_bytes <= MAX_MASK_CACHE_BYTES_PER_SCHEMA,
            "mask_cache exceeded byte budget: {} > {}",
            cache.total_bytes,
            MAX_MASK_CACHE_BYTES_PER_SCHEMA
        );
        assert!(
            cache.entries.len() < 350,
            "mask_cache must evict before accumulating unbounded 32 KiB bitmasks (got {})",
            cache.entries.len()
        );
        for (_, branches) in cache.entries.keys() {
            for branch in branches {
                for frame in &branch.stack {
                    if let Frame::ExactString { target, .. } = frame {
                        assert!(Arc::ptr_eq(&schema_arc, target));
                    }
                }
            }
        }
        Ok(())
    }
}
