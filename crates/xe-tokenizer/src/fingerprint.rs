// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Cross-language `render_fingerprint` (layout `rf1`, aligned with vLLM RFC #65502).
//!
//! Format: `rf1:<sha256 of canonical RFC 8785 JSON manifest>:<renderer tag>`.
//! The manifest hashes a fixed inventory of tokenizer, chat template, config, and
//! processor files alongside render-affecting flags so any implementation given the
//! same files and flags computes the exact same digest.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// Layout schema version (`rf1`).
pub const LAYOUT_VERSION: u32 = 1;

/// Fixed tokenizer and chat-template files hashed from `tokenizer_dir`.
pub const TOKENIZER_FILES: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "vocab.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "spm.model",
    "tekken.json",
    "tiktoken.model",
    "chat_template.jinja",
    "chat_template.json",
];

/// Fixed model configuration files hashed from `config_dir`.
pub const CONFIG_FILES: &[&str] = &["config.json", "params.json"];

/// Fixed multimodal processor configuration files hashed from `model_dir`.
pub const PROCESSOR_FILES: &[&str] = &[
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
];

const ADDITIONAL_TEMPLATES_DIR: &str = "additional_chat_templates";
const MAX_SAFE_INTEGER: i64 = (1i64 << 53) - 1;

/// Computed `rf1` render fingerprint and its underlying manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderFingerprint {
    pub render_fingerprint: String,
    pub manifest: Value,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

fn hash_file(path: &Path) -> Option<String> {
    if !path.is_file() {
        return None;
    }
    std::fs::read(path).ok().map(|bytes| sha256_hex(&bytes))
}

fn matches_tokenizer_glob(name: &str) -> bool {
    if let Some(suffix) = name.strip_prefix("tokenizer.model.v") {
        return !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some(stem) = name.strip_suffix(".tiktoken") {
        return !stem.is_empty() && !stem.contains('/');
    }
    if let Some(stem) = name.strip_suffix(".jinja") {
        return !stem.is_empty() && !stem.contains('/');
    }
    false
}

/// Collect SHA-256 hex digests for the fixed `rf1` file inventory and dynamic
/// tokenizer/template glob matches.
///
/// Missing fixed files map to `None` (serialized as JSON `null` in the manifest);
/// dynamic glob matches are included only when present as regular files.
pub fn collect_files(
    tokenizer_dir: &Path,
    config_dir: &Path,
    model_dir: &Path,
) -> BTreeMap<String, Option<String>> {
    let mut files = BTreeMap::new();
    for &name in TOKENIZER_FILES {
        files.insert(name.to_owned(), hash_file(&tokenizer_dir.join(name)));
    }
    for &name in CONFIG_FILES {
        files.insert(name.to_owned(), hash_file(&config_dir.join(name)));
    }
    for &name in PROCESSOR_FILES {
        files.insert(name.to_owned(), hash_file(&model_dir.join(name)));
    }

    if let Ok(entries) = std::fs::read_dir(tokenizer_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(name) = entry.file_name().to_str()
                && !files.contains_key(name)
                && matches_tokenizer_glob(name)
                && let Some(digest) = hash_file(&path)
            {
                files.insert(name.to_owned(), Some(digest));
            }
        }
    }

    let templates_dir = tokenizer_dir.join(ADDITIONAL_TEMPLATES_DIR);
    if let Ok(entries) = std::fs::read_dir(&templates_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(name) = entry.file_name().to_str()
                && name.ends_with(".jinja")
                && name.len() > ".jinja".len()
                && let Some(digest) = hash_file(&path)
            {
                files.insert(format!("{ADDITIONAL_TEMPLATES_DIR}/{name}"), Some(digest));
            }
        }
    }

    files
}

/// Build the canonical `rf1` manifest JSON object (`{"schema": 1, "files": ..., "flags": ...}`).
pub fn build_manifest(
    files: &BTreeMap<String, Option<String>>,
    flags: &BTreeMap<String, Value>,
) -> Value {
    let mut files_map = Map::with_capacity(files.len());
    for (k, v) in files {
        let val = match v {
            Some(digest) => Value::String(digest.clone()),
            None => Value::Null,
        };
        files_map.insert(k.clone(), val);
    }
    let mut flags_map = Map::with_capacity(flags.len());
    for (k, v) in flags {
        flags_map.insert(k.clone(), v.clone());
    }
    let mut root = Map::with_capacity(3);
    root.insert("schema".to_owned(), Value::from(LAYOUT_VERSION));
    root.insert("files".to_owned(), Value::Object(files_map));
    root.insert("flags".to_owned(), Value::Object(flags_map));
    Value::Object(root)
}

/// Build a validated `xengine-rs/<version>;renderer=<name>;tokenizer=<lib>/<version>` tag.
pub fn renderer_tag(version: &str, renderer: &str, tokenizer: &str) -> Result<String, String> {
    let tag = format!("xengine-rs/{version};renderer={renderer};tokenizer={tokenizer}");
    if tag.contains(':') || tag.contains(' ') || !tag.is_ascii() {
        return Err(format!("invalid renderer tag: {tag:?}"));
    }
    Ok(tag)
}

/// Serialize a JSON float per RFC 8785 / ECMAScript `Number::toString`.
fn format_canonical_f64(value: f64) -> Result<String, String> {
    if !value.is_finite() {
        return Err(format!("non-finite number in render manifest: {value}"));
    }
    if value == 0.0 {
        return Ok("0".to_owned());
    }
    let neg = value.is_sign_negative();
    let abs = value.abs();
    // Use Rust's shortest round-trip scientific representation (`{:e}`), then apply
    // ECMAScript 7.1.12.1 Number::toString formatting rules.
    let sci = format!("{abs:e}");
    let (mantissa_str, exp_str) = sci
        .split_once('e')
        .ok_or_else(|| format!("unexpected float format: {sci}"))?;
    let exp10: i32 = exp_str
        .parse()
        .map_err(|_| format!("invalid exponent in float format: {sci}"))?;
    let mut digits = String::with_capacity(mantissa_str.len());
    let mut frac_digits = 0i32;
    let mut seen_dot = false;
    for ch in mantissa_str.chars() {
        if ch == '.' {
            seen_dot = true;
        } else {
            digits.push(ch);
            if seen_dot {
                frac_digits += 1;
            }
        }
    }
    let raw_len = digits.len();
    let trimmed = digits.trim_end_matches('0');
    let trimmed_zeros = (raw_len - trimmed.len()) as i32;
    let k = trimmed.len() as i32;
    let exponent = exp10 - frac_digits + trimmed_zeros;
    let n = k + exponent;

    let body = if k <= n && n <= 21 {
        let mut s = trimmed.to_owned();
        for _ in 0..(n - k) {
            s.push('0');
        }
        s
    } else if 0 < n && n <= 21 {
        let split = n as usize;
        format!("{}.{}", &trimmed[..split], &trimmed[split..])
    } else if -6 < n && n <= 0 {
        let mut s = String::from("0.");
        for _ in 0..(-n) {
            s.push('0');
        }
        s.push_str(trimmed);
        s
    } else {
        let sign_char = if n > 0 { '+' } else { '-' };
        if k > 1 {
            format!(
                "{}.{}e{}{}",
                &trimmed[..1],
                &trimmed[1..],
                sign_char,
                (n - 1).abs()
            )
        } else {
            format!("{}e{}{}", trimmed, sign_char, (n - 1).abs())
        }
    };
    if neg {
        Ok(format!("-{body}"))
    } else {
        Ok(body)
    }
}

fn canonicalize_into(value: &Value, out: &mut String) -> Result<(), String> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                if i.unsigned_abs() > MAX_SAFE_INTEGER as u64 {
                    return Err(format!(
                        "integer outside +/-(2^53 - 1) in render manifest: {i}"
                    ));
                }
                let _ = write!(out, "{i}");
            } else if let Some(u) = num.as_u64() {
                if u > MAX_SAFE_INTEGER as u64 {
                    return Err(format!(
                        "integer outside +/-(2^53 - 1) in render manifest: {u}"
                    ));
                }
                let _ = write!(out, "{u}");
            } else if let Some(f) = num.as_f64() {
                out.push_str(&format_canonical_f64(f)?);
            } else {
                return Err(format!("unsupported number in render manifest: {num}"));
            }
        }
        Value::String(s) => {
            let escaped = serde_json::to_string(s)
                .map_err(|err| format!("failed to canonicalize string: {err}"))?;
            out.push_str(&escaped);
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                canonicalize_into(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            // RFC 8785 §3.2.3: sort object keys by UTF-16 code unit sequence.
            keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (idx, key) in keys.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let escaped_key = serde_json::to_string(key)
                    .map_err(|err| format!("failed to canonicalize key: {err}"))?;
                out.push_str(&escaped_key);
                out.push(':');
                if let Some(val) = map.get(*key) {
                    canonicalize_into(val, out)?;
                }
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Serialize `value` per RFC 8785 (JSON Canonicalization Scheme).
pub fn canonical_json(value: &Value) -> Result<Vec<u8>, String> {
    let mut out = String::new();
    canonicalize_into(value, &mut out)?;
    Ok(out.into_bytes())
}

/// Format `rf1:<sha256>:<tag>` from a manifest and validated renderer tag.
pub fn render_fingerprint(manifest: &Value, tag: &str) -> Result<String, String> {
    if tag.contains(':') || tag.contains(' ') || !tag.is_ascii() {
        return Err(format!("invalid renderer tag: {tag:?}"));
    }
    let bytes = canonical_json(manifest)?;
    let digest = sha256_hex(&bytes);
    Ok(format!("rf{LAYOUT_VERSION}:{digest}:{tag}"))
}

/// Compute a deterministic `rf1` render fingerprint directly from `model_dir`, render
/// `flags`, and validated renderer `tag`.
pub fn compute_render_fingerprint(
    model_dir: &Path,
    flags: &BTreeMap<String, Value>,
    tag: &str,
) -> Result<RenderFingerprint, String> {
    let files = collect_files(model_dir, model_dir, model_dir);
    let manifest = build_manifest(&files, flags);
    let fp = render_fingerprint(&manifest, tag)?;
    Ok(RenderFingerprint {
        render_fingerprint: fp,
        manifest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(prefix: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "xe_rf1_{prefix}_{}_{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&dir).expect("create temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn canonical_json_matches_rfc8785_utf16_key_order_and_numbers() {
        // RFC 8785 §3.2.3: U+E000 (0xE000) sorts AFTER U+1F600 (surrogate pair 0xD83D 0xDE00)
        // in UTF-16 code units, opposite of UTF-8 byte order.
        let val = json!({
            "\u{E000}": 1,
            "\u{1F600}": 2,
            "b": -0.0,
            "a": [true, false, null, 0.000001, 1e-7, 1e21]
        });
        let encoded = String::from_utf8(canonical_json(&val).expect("canonical")).expect("utf8");
        let idx_emoji = encoded.find('\u{1F600}').expect("emoji");
        let idx_pua = encoded.find('\u{E000}').expect("pua");
        assert!(
            idx_emoji < idx_pua,
            "UTF-16 ordering must place U+1F600 before U+E000: {encoded}"
        );
        assert!(
            encoded.contains("\"b\":0"),
            "-0.0 must canonicalize to 0: {encoded}"
        );
        assert!(
            encoded.contains("1e-7"),
            "1e-7 must use scientific notation: {encoded}"
        );
        assert!(
            encoded.contains("1e+21"),
            "1e21 must use scientific notation: {encoded}"
        );

        let too_big = json!((1i64 << 53));
        assert!(canonical_json(&too_big).is_err());
    }

    #[test]
    fn rf1_inventory_is_deterministic_and_sensitive_to_tokenizer_and_flag_changes() {
        let dir = TempDir::new("det");
        std::fs::write(dir.0.join("tokenizer.json"), br#"{"version":"1.0"}"#).expect("tok");
        std::fs::write(dir.0.join("config.json"), br#"{"model_type":"qwen4"}"#).expect("cfg");
        std::fs::write(dir.0.join("chat_template.jinja"), b"{{ messages }}").expect("tpl");
        std::fs::write(dir.0.join("custom.tiktoken"), b"abc").expect("tiktoken");
        std::fs::write(dir.0.join("tokenizer.model.v3"), b"spm").expect("spm");
        std::fs::create_dir_all(dir.0.join("additional_chat_templates")).expect("mkdir");
        std::fs::write(
            dir.0.join("additional_chat_templates/tool.jinja"),
            b"tool_tpl",
        )
        .expect("extra tpl");
        // Unrelated weight / doc files must be ignored.
        std::fs::write(dir.0.join("model.safetensors"), b"weights").expect("weights");
        std::fs::write(dir.0.join("README.md"), b"readme").expect("readme");

        let mut flags = BTreeMap::new();
        flags.insert("tokenizer_mode".to_owned(), json!("auto"));
        let tag = renderer_tag("1.7.7", "qwen4", "tokenizers/0.21").expect("tag");

        let fp1 = compute_render_fingerprint(&dir.0, &flags, &tag).expect("fp1");
        let fp2 = compute_render_fingerprint(&dir.0, &flags, &tag).expect("fp2");
        assert_eq!(fp1.render_fingerprint, fp2.render_fingerprint);
        assert!(fp1.render_fingerprint.starts_with("rf1:"));
        let parts: Vec<&str> = fp1.render_fingerprint.split(':').collect();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], "rf1");
        assert_eq!(parts[1].len(), 64);
        assert_eq!(parts[2], tag);

        let files_obj = fp1.manifest["files"].as_object().expect("files obj");
        assert!(files_obj["tokenizer.json"].is_string());
        assert!(files_obj["config.json"].is_string());
        assert!(files_obj["chat_template.jinja"].is_string());
        assert!(files_obj["custom.tiktoken"].is_string());
        assert!(files_obj["tokenizer.model.v3"].is_string());
        assert!(files_obj["additional_chat_templates/tool.jinja"].is_string());
        // Missing fixed files must be present as JSON null.
        assert!(files_obj["vocab.json"].is_null());
        assert!(files_obj["processor_config.json"].is_null());
        // Unrelated files must not appear.
        assert!(!files_obj.contains_key("model.safetensors"));
        assert!(!files_obj.contains_key("README.md"));

        // Modifying an unrelated file does not change fingerprint.
        std::fs::write(dir.0.join("model.safetensors"), b"different-weights").expect("w2");
        let fp_same = compute_render_fingerprint(&dir.0, &flags, &tag).expect("fp_same");
        assert_eq!(fp1.render_fingerprint, fp_same.render_fingerprint);

        // Modifying chat_template.jinja changes digest.
        std::fs::write(dir.0.join("chat_template.jinja"), b"{{ messages }}!").expect("tpl2");
        let fp_tpl = compute_render_fingerprint(&dir.0, &flags, &tag).expect("fp_tpl");
        assert_ne!(fp1.render_fingerprint, fp_tpl.render_fingerprint);

        // Modifying flags changes digest.
        flags.insert("tokenizer_mode".to_owned(), json!("chatml"));
        let fp_flag = compute_render_fingerprint(&dir.0, &flags, &tag).expect("fp_flag");
        assert_ne!(fp_tpl.render_fingerprint, fp_flag.render_fingerprint);
    }

    #[test]
    fn renderer_tag_rejects_invalid_characters() {
        assert!(renderer_tag("1.7.7", "qwen4", "tokenizers/0.21").is_ok());
        assert!(renderer_tag("1.7.7", "bad:name", "tokenizers/0.21").is_err());
        assert!(renderer_tag("1.7.7", "bad name", "tokenizers/0.21").is_err());
        assert!(renderer_tag("1.7.7", "qwen4", "tok/λ").is_err());
    }

    #[test]
    fn rf1_matches_vllm_rfc8785_vectors_and_shared_cross_language_fixture() {
        // 1. All RFC 8785 scalar vectors from vLLM's `tests/renderers/test_fingerprint.py`.
        let scalar_vectors: &[(Value, &str)] = &[
            (json!(1e-7), "1e-7"),
            (json!(1.5e-7), "1.5e-7"),
            (json!(0.000001), "0.000001"),
            (json!(-0.0), "0"),
            (json!(4.5), "4.5"),
            (json!(100.0), "100"),
            (json!(1e21), "1e+21"),
            (json!(1e20), "100000000000000000000"),
            (
                json!("333333333.33333329".parse::<f64>().expect("rfc8785 float")),
                "333333333.3333333",
            ),
            (json!((1i64 << 53) - 1), "9007199254740991"),
            (json!(true), "true"),
            (json!(null), "null"),
        ];
        for (val, expected) in scalar_vectors {
            let actual =
                String::from_utf8(canonical_json(val).expect("canonical scalar")).expect("utf8");
            assert_eq!(actual, *expected, "scalar mismatch for {val:?}");
        }
        assert!(canonical_json(&json!(i64::MIN)).is_err());
        assert!(canonical_json(&json!(-(1i64 << 53))).is_err());

        // 2. RFC 8785 §3.2.3 UTF-16 key ordering vector from vLLM's test suite.
        let utf16_obj = json!({
            "€": 0,
            "\r": 0,
            "\u{FB33}": 0,
            "1": 0,
            "\u{1F600}": 0,
            "\u{0080}": 0,
            "ö": 0
        });
        let encoded =
            String::from_utf8(canonical_json(&utf16_obj).expect("utf16 obj")).expect("utf8");
        let expected_order = ["\r", "1", "\u{0080}", "ö", "€", "\u{1F600}", "\u{FB33}"];
        let positions: Vec<usize> = expected_order
            .iter()
            .map(|k| {
                let needle =
                    String::from_utf8(canonical_json(&json!(k)).expect("key")).expect("utf8");
                encoded.find(&needle).expect("key present")
            })
            .collect();
        let mut sorted_positions = positions.clone();
        sorted_positions.sort_unstable();
        assert_eq!(positions, sorted_positions, "UTF-16 key order: {encoded}");

        // 3. Non-ASCII preserved + control char escaping (`{"k":"é\n\u0001"}`).
        let ctrl = String::from_utf8(canonical_json(&json!({"k": "é\n\u{0001}"})).expect("ctrl"))
            .expect("utf8");
        assert_eq!(ctrl, "{\"k\":\"é\\n\\u0001\"}");

        // 4. Exact pinned vLLM cross-frontend contract fixture (`render_fingerprint_fixture/`).
        let dir = TempDir::new("vllm_fixture");
        std::fs::write(dir.0.join("tokenizer.json"), b"{\"version\": \"1.0\"}\n").expect("tok");
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            b"{\"model_max_length\": 16}\n",
        )
        .expect("tok_cfg");
        std::fs::write(dir.0.join("merges.txt"), b"").expect("merges");
        std::fs::write(
            dir.0.join("chat_template.jinja"),
            b"{% for m in messages %}{{ m.content }}{% endfor %}\n",
        )
        .expect("tpl");
        std::fs::write(
            dir.0.join("config.json"),
            b"{\"model_type\": \"fixture\"}\n",
        )
        .expect("cfg");
        std::fs::create_dir_all(dir.0.join("additional_chat_templates")).expect("mkdir");
        std::fs::write(
            dir.0.join("additional_chat_templates/rag.jinja"),
            b"rag {{ messages | length }}\n",
        )
        .expect("rag");

        let files = collect_files(&dir.0, &dir.0, &dir.0);
        assert_eq!(
            files.get("tokenizer.json").and_then(|v| v.as_deref()),
            Some("e0e77b70ca77d0be8f321590c0deb449d364cc3c4edaeaa6eef40636d56a298e")
        );
        assert_eq!(
            files.get("merges.txt").and_then(|v| v.as_deref()),
            Some("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        );
        assert_eq!(
            files
                .get("additional_chat_templates/rag.jinja")
                .and_then(|v| v.as_deref()),
            Some("b05ec776f11ab765ea912404ec7cb95c13a09abd8c70a21da41b9b6b32300f53")
        );

        let flags_val = json!({
            "tokenizer_mode": "auto",
            "config_format": "auto",
            "trust_remote_code": false,
            "chat_template": "{% for m in messages %}[{{ m.content }}]{% endfor %}\r\n",
            "chat_template_fallback": null,
            "chat_template_content_format": "string",
            "default_chat_template_kwargs": {
                "b": {
                    "z": 1,
                    "a": 1e-07
                },
                "a": true,
                "é": "x"
            },
            "reasoning_parser": "qwen3",
            "reasoning_effort_map": null,
            "anthropic_disabled_thinking_effort": "none",
            "exclude_tools_when_tool_choice_none": false,
            "hf_overrides": null,
            "mm_processor_kwargs": null,
            "media_io_kwargs": null,
            "language_model_only": false,
            "interleave_mm_strings": false,
            "video_pruning_rate": null,
            "video_pruning_method": null,
            "max_model_len": null,
            "trust_request_chat_template": true
        });
        let flags: BTreeMap<String, Value> = flags_val
            .as_object()
            .expect("flags object")
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let manifest = build_manifest(&files, &flags);
        let tag = renderer_tag("1.7.7", "qwen4", "tokenizers/0.21").expect("tag");
        let fp = render_fingerprint(&manifest, &tag).expect("rf1");
        assert_eq!(
            fp,
            format!("rf1:53bec25934b503f65751fe42cff3b00a20686c6be7384489de83d27b4ba87f4b:{tag}"),
            "XEngine rf1 SHA-256 digest must match vLLM's pinned cross-language fixture"
        );
    }
}
