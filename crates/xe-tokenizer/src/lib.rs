// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! HuggingFace tokenizer, DeepSeek-V4.1 / ChatML chat template renderer, and incremental
//! streaming detokenizer for the `xengine` online serving path.
//!
//! This crate is independent from the SHM data plane: it turns OpenAI-style chat messages
//! into prompt token IDs and turns generated token IDs back into UTF-8 chunks with
//! cross-chunk `stop` string clipping.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};

use serde::{Deserialize, Serialize};

pub mod chat;
pub mod fingerprint;
pub mod multimodal;
pub mod qwen4_tools;
pub mod stream;
pub mod structured;
pub mod tools;

pub use chat::{
    ChatMessage, ChatTemplateFormat, ChatTemplateOptions, ContentPiece, EncodeSegment,
    EncodeSegmentKind, MediaUrlField, MessageContent, ReasoningPiece, ReasoningSplitter,
    ThinkingMode, VideoUrlField, normalize_hy4_thinking, normalize_qwen4_thinking,
    render_deepseek_segments_with_mm, render_qwen4_segments, render_qwen4_segments_with_mm,
    split_reasoning_content, split_reasoning_content_for_format,
};
pub use fingerprint::{
    CONFIG_FILES as RF1_CONFIG_FILES, LAYOUT_VERSION as RF1_LAYOUT_VERSION,
    PROCESSOR_FILES as RF1_PROCESSOR_FILES, RenderFingerprint,
    TOKENIZER_FILES as RF1_TOKENIZER_FILES, build_manifest as build_rf1_manifest,
    canonical_json as rf1_canonical_json, collect_files as collect_rf1_files,
    compute_render_fingerprint, render_fingerprint as format_render_fingerprint,
    renderer_tag as build_renderer_tag,
};
pub use multimodal::{
    DEEPSEEK_IMAGE_TOKEN, MAX_MULTIMODAL_ITEMS_PER_REQUEST, MAX_SINGLE_MEDIA_BYTES,
    MAX_VIDEO_FRAMES_PER_ITEM, MediaModality, MultimodalConfig, MultimodalPromptData,
    QWEN_IMAGE_PAD_TOKEN, QWEN_VIDEO_PAD_TOKEN, QWEN_VISION_END_TOKEN, QWEN_VISION_START_TOKEN,
    StagedMediaItem, VisionArchitecture, build_cache_key_tokens, compute_image_layout,
    compute_qwen_video_layout, decode_base64, decode_media_url, deepseek_v41_image_geometry,
    hash_media_frames, probe_image_dimensions, qwen_smart_resize,
};
pub use qwen4_tools::{Qwen4ToolChoiceConstraint, Qwen4ToolError, parse_qwen4_tool_calls};
pub use stream::{FinishReason, StreamDecoder, StreamDelta};
pub use structured::{
    CompiledJsonSchema, JsonSchemaConfig, MASK_WORDS, MAX_MASK_VOCAB, ResponseFormat,
    StructuredOutputConstraint, VocabConstraintIndex, parse_response_format,
};
pub use tools::{
    FunctionDefinition, NamedFunctionChoice, NamedToolChoice, ParsedToolOutput, ResolvedToolChoice,
    StreamToolEvent, ToolCall, ToolCallFunction, ToolCallStreamParser, ToolChoice, ToolDefinition,
    parse_tool_calls, parse_tool_calls_with_tools, validate_tools_and_choice,
};

/// Errors surfaced by the tokenizer layer. The HTTP layer maps
/// [`TokenizerError::ContextLengthExceeded`] to `400 context_length_exceeded` and
/// [`TokenizerError::Unsupported`] / [`TokenizerError::Invalid`] to `400 invalid_parameter`.
#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("model directory {path} does not contain tokenizer.json")]
    MissingTokenizerJson { path: PathBuf },
    #[error("failed to load tokenizer.json: {0}")]
    Load(String),
    #[error("failed to tokenize prompt: {0}")]
    Encode(String),
    #[error(
        "requested {requested_total} tokens ({prompt_tokens} prompt + {max_new_tokens} completion) exceeds max_model_len {max_model_len}"
    )]
    ContextLengthExceeded {
        prompt_tokens: usize,
        max_new_tokens: usize,
        requested_total: usize,
        max_model_len: usize,
    },
    #[error("unsupported request feature: {0}")]
    Unsupported(String),
    #[error("invalid request: {0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

/// Canonical DeepSeek-V4.1 control tokens (must match `encoding/encoding.py`).
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
pub const THINK_START_TOKEN: &str = "<think>";
pub const THINK_END_TOKEN: &str = "</think>";

/// Canonical Tencent HY-V4-Flash (`:opensource`) control tokens (`chat_template.jinja`).
pub const HY_START_TOKEN: &str = "<｜hy_start:opensource｜>";
pub const HY_MIDDLE_TOKEN: &str = "<｜hy_middle:opensource｜>";
pub const HY_END_TOKEN: &str = "<｜hy_end:opensource｜>";
pub const HY_EOT_TOKEN: &str = "<｜hy_EOT｜>";
pub const HY_REASONING_MODE_TOKEN: &str = "<｜reasoning_mode:opensource｜>";
pub const HY_THINK_BEGIN_TOKEN: &str = "<think:opensource>";
pub const HY_THINK_END_TOKEN: &str = "</think:opensource>";
pub const HY_TOOLCALLS_BEGIN_TOKEN: &str = "<tool_calls:opensource>";
pub const HY_TOOLCALLS_END_TOKEN: &str = "</tool_calls:opensource>";
pub const HY_TOOLCALL_BEGIN_TOKEN: &str = "<tool_call:opensource>";
pub const HY_TOOLCALL_END_TOKEN: &str = "</tool_call:opensource>";
pub const HY_ARGKEY_BEGIN_TOKEN: &str = "<arg_key:opensource>";
pub const HY_ARGKEY_END_TOKEN: &str = "</arg_key:opensource>";
pub const HY_ARGVALUE_BEGIN_TOKEN: &str = "<arg_value:opensource>";
pub const HY_ARGVALUE_END_TOKEN: &str = "</arg_value:opensource>";
pub const HY_TOOLRESPONSE_BEGIN_TOKEN: &str = "<tool_response:opensource>";
pub const HY_TOOLRESPONSE_END_TOKEN: &str = "</tool_response:opensource>";

/// Rendered prompt string, encoded token IDs, APC prefix-cache key tokens,
/// and staged multimodal media metadata for one message list.
#[derive(Debug, Clone)]
pub struct EncodedChat {
    pub prompt: String,
    pub token_ids: Vec<u32>,
    pub cache_key_tokens: Vec<i32>,
    pub multimodal: MultimodalPromptData,
}

#[derive(Debug, Default, Deserialize)]
struct ModelConfigTextEosProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
}

#[derive(Debug, Default, Deserialize)]
struct ModelConfigEosProbe {
    #[serde(default)]
    model_type: Option<String>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    text_config: Option<ModelConfigTextEosProbe>,
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i32>,
}

#[derive(Debug, Default, Deserialize)]
struct TokenizerConfigClassProbe {
    #[serde(default)]
    tokenizer_class: Option<String>,
}

/// Default sampling parameters loaded from `generation_config.json` (when `do_sample != false`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GenerationDefaults {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i32,
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
        }
    }
}

pub fn is_qwen4_model_type(kind: &str) -> bool {
    matches!(
        kind,
        "qwen4" | "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text"
    )
}

pub fn is_hy4_flash_model_type(kind: &str) -> bool {
    matches!(kind, "hy_v4_flash" | "hy_v4_flash_text" | "hy4_flash")
}

fn push_unique_id(dst: &mut Vec<u32>, id: u32) {
    if !dst.contains(&id) {
        dst.push(id);
    }
}

fn collect_eos_from_json_value(dst: &mut Vec<u32>, value: &serde_json::Value) {
    match value {
        serde_json::Value::Number(num) => {
            if let Some(raw) = num.as_u64()
                && let Ok(id) = u32::try_from(raw)
            {
                push_unique_id(dst, id);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_eos_from_json_value(dst, item);
            }
        }
        _ => {}
    }
}

const PLAIN_CACHE_MIN_BYTES: usize = 16;
const PLAIN_CACHE_MAX_ENTRY_BYTES: usize = 256 * 1024;
const PLAIN_CACHE_MAX_ENTRIES: usize = 1024;
const PLAIN_CACHE_MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;
const PARALLEL_PLAIN_MIN_BYTES: usize = 4 * 1024;
const PARALLEL_PLAIN_TARGET_CHUNK_BYTES: usize = 2 * 1024;
const PARALLEL_PLAIN_MAX_CHUNKS: usize = 256;
// Cap helper threads to 16 so multi-socket / 8-NUMA hosts (e.g. 192-core Kunpeng 920)
// stay within one NUMA domain and avoid cross-socket contention on tokenizers' BPE cache RwLock.
const PARALLEL_PLAIN_MAX_WORKERS: usize = 16;

const QWEN4_PARALLEL_SAFE_REGEXES: &[&str] = &[
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

fn supports_parallel_plain_split_json(plain_json: &serde_json::Value) -> bool {
    let model_is_bpe = plain_json
        .get("model")
        .and_then(|m| m.get("type"))
        .and_then(serde_json::Value::as_str)
        == Some("BPE");
    if !model_is_bpe {
        return false;
    }

    let normalizer_ok = match plain_json.get("normalizer") {
        None | Some(serde_json::Value::Null) => true,
        Some(norm) => norm.get("type").and_then(serde_json::Value::as_str) == Some("NFC"),
    };
    if !normalizer_ok {
        return false;
    }

    let post_proc_ok = match plain_json.get("post_processor") {
        None | Some(serde_json::Value::Null) => true,
        Some(pp) => {
            pp.get("type").and_then(serde_json::Value::as_str) == Some("ByteLevel")
                && pp
                    .get("add_prefix_space")
                    .and_then(serde_json::Value::as_bool)
                    != Some(true)
        }
    };
    if !post_proc_ok {
        return false;
    }

    let Some(pre) = plain_json.get("pre_tokenizer") else {
        return false;
    };
    if pre.get("type").and_then(serde_json::Value::as_str) != Some("Sequence") {
        return false;
    }
    let Some(parts) = pre
        .get("pretokenizers")
        .and_then(serde_json::Value::as_array)
    else {
        return false;
    };
    if parts.len() != 2 {
        return false;
    }
    let split = &parts[0];
    let split_ok = split.get("type").and_then(serde_json::Value::as_str) == Some("Split")
        && split.get("behavior").and_then(serde_json::Value::as_str) == Some("Isolated")
        && split.get("invert").and_then(serde_json::Value::as_bool) == Some(false)
        && split
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|re| QWEN4_PARALLEL_SAFE_REGEXES.contains(&re));
    let byte_level = &parts[1];
    let byte_level_ok = byte_level.get("type").and_then(serde_json::Value::as_str)
        == Some("ByteLevel")
        && byte_level
            .get("add_prefix_space")
            .and_then(serde_json::Value::as_bool)
            == Some(false)
        && byte_level
            .get("use_regex")
            .and_then(serde_json::Value::as_bool)
            == Some(false);
    split_ok && byte_level_ok
}

fn is_safe_qwen4_plain_split_boundary(bytes: &[u8], i: usize) -> bool {
    if i == 0 || i >= bytes.len() {
        return false;
    }
    let prev = bytes[i - 1];
    let cur = bytes[i];
    // ASCII newline -> ASCII alphanumeric: NFC is independent across ASCII starters, and
    // Qwen4's leftmost-first Split branches ending in `[\r\n]+` or `[\r\n]*` always stop
    // strictly before `[A-Za-z0-9]`.
    if prev == b'\n' && cur.is_ascii_alphanumeric() {
        return true;
    }
    // ASCII word/closing-punct -> ASCII space -> ASCII letter: NFC is independent across 3
    // consecutive ASCII bytes, no regex branch joins `prev` with `' '`, and `' ' + [A-Za-z]`
    // always opens a fresh `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` match.
    if cur == b' ' && i + 1 < bytes.len() {
        let next = bytes[i + 1];
        let prev_ok = prev.is_ascii_alphanumeric()
            || matches!(
                prev,
                b'.' | b',' | b'!' | b'?' | b';' | b':' | b')' | b']' | b'}'
            );
        if prev_ok && next.is_ascii_alphabetic() {
            return true;
        }
    }
    false
}

fn prefix_stable_chunk_step(pos: usize, min_bytes: usize) -> usize {
    // Depend strictly on byte offset `pos` (never on total `bytes.len()`) so extending
    // a shared prefix across 256 KiB / 512 KiB boundaries never invalidates cached chunks.
    if pos < 64 * 1024 {
        min_bytes
    } else if pos < 512 * 1024 {
        min_bytes.saturating_mul(2)
    } else if pos < 2 * 1024 * 1024 {
        min_bytes.saturating_mul(8)
    } else {
        min_bytes.saturating_mul(32)
    }
}

fn split_parallel_plain_ranges(
    text: &str,
    max_chunks: usize,
    min_chunk_bytes: usize,
) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let min_bytes = min_chunk_bytes.max(1);
    if bytes.len() < PARALLEL_PLAIN_MIN_BYTES || max_chunks <= 1 {
        return vec![(0, bytes.len())];
    }
    let desired_chunks = (bytes.len() / min_bytes).clamp(1, max_chunks);
    if desired_chunks <= 1 {
        return vec![(0, bytes.len())];
    }
    let mut ranges = Vec::with_capacity(desired_chunks);
    let mut pos = 0usize;
    while ranges.len() + 1 < max_chunks {
        let step = prefix_stable_chunk_step(pos, min_bytes);
        if pos.saturating_add(step) >= bytes.len().saturating_sub(1) {
            break;
        }
        let mut cut = pos + step;
        while cut < bytes.len() && !is_safe_qwen4_plain_split_boundary(bytes, cut) {
            cut += 1;
        }
        if cut >= bytes.len() {
            break;
        }
        ranges.push((pos, cut));
        pos = cut;
    }
    ranges.push((pos, bytes.len()));
    ranges
}

fn encode_plain_piece(
    tokenizer: &tokenizers::Tokenizer,
    cache: &RwLock<PlainSegmentCache>,
    text: &str,
) -> Result<Arc<[u32]>> {
    let cacheable = (PLAIN_CACHE_MIN_BYTES..=PLAIN_CACHE_MAX_ENTRY_BYTES).contains(&text.len());
    if cacheable {
        let guard = cache
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(ids) = guard.get(text) {
            return Ok(ids);
        }
    }
    let encoding = tokenizer
        .encode_fast(text, false)
        .map_err(|error| TokenizerError::Encode(error.to_string()))?;
    let ids: Arc<[u32]> = Arc::from(encoding.get_ids());
    if cacheable {
        cache
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(text, Arc::clone(&ids));
    }
    Ok(ids)
}

struct ParallelChunkJob {
    cache: Arc<RwLock<PlainSegmentCache>>,
    tokenizer: Arc<tokenizers::Tokenizer>,
    text: Arc<str>,
    ranges: Vec<(usize, usize)>,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    results: Vec<OnceLock<Result<Arc<[u32]>>>>,
    done_mu: Mutex<()>,
    done_cv: Condvar,
}

impl ParallelChunkJob {
    fn run_worker_loop(&self) {
        let total = self.ranges.len();
        loop {
            let idx = self.next_idx.fetch_add(1, Ordering::Relaxed);
            if idx >= total {
                break;
            }
            let (start, end) = self.ranges[idx];
            let chunk = &self.text[start..end];
            let res = encode_plain_piece(&self.tokenizer, &self.cache, chunk);
            let _ = self.results[idx].set(res);
            if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = self
                    .done_mu
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                self.done_cv.notify_one();
            }
        }
    }
}

type ParallelJobQueue = (Mutex<VecDeque<(Arc<ParallelChunkJob>, usize)>>, Condvar);

struct ParallelPlainPool {
    queue: Arc<ParallelJobQueue>,
    num_helpers: usize,
}

impl ParallelPlainPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ParallelPlainPool> = OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let disabled = std::env::var("TOKENIZERS_PARALLELISM")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("false") || v == "0");
        let avail = if disabled {
            1
        } else {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .clamp(1, PARALLEL_PLAIN_MAX_WORKERS)
        };
        let num_helpers = avail.saturating_sub(1);
        let queue: Arc<ParallelJobQueue> = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
        let mut spawned = 0usize;
        for worker_idx in 0..num_helpers {
            let q = Arc::clone(&queue);
            if std::thread::Builder::new()
                .name(format!("xe-tok-{worker_idx}"))
                .spawn(move || {
                    let (mu, cv) = &*q;
                    loop {
                        let job = {
                            let mut guard =
                                mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                            loop {
                                if let Some((front_job, rem_helpers)) = guard.front_mut() {
                                    let cloned = Arc::clone(front_job);
                                    if *rem_helpers <= 1 {
                                        guard.pop_front();
                                    } else {
                                        *rem_helpers -= 1;
                                    }
                                    break cloned;
                                }
                                guard = cv
                                    .wait(guard)
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                            }
                        };
                        job.run_worker_loop();
                    }
                })
                .is_ok()
            {
                spawned += 1;
            }
        }
        Self {
            queue,
            num_helpers: spawned,
        }
    }

    fn encode_ranges(
        &self,
        tokenizer: &Arc<tokenizers::Tokenizer>,
        cache: &Arc<RwLock<PlainSegmentCache>>,
        text: &str,
        ranges: Vec<(usize, usize)>,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let num_chunks = ranges.len();
        if num_chunks <= 1 || self.num_helpers == 0 {
            for (start, end) in ranges {
                out.extend_from_slice(&encode_plain_piece(tokenizer, cache, &text[start..end])?);
            }
            return Ok(());
        }
        let mut results = Vec::with_capacity(num_chunks);
        results.resize_with(num_chunks, OnceLock::new);
        let job = Arc::new(ParallelChunkJob {
            cache: Arc::clone(cache),
            tokenizer: Arc::clone(tokenizer),
            text: Arc::from(text),
            ranges,
            next_idx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(num_chunks),
            results,
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
        });
        let helpers_needed = (num_chunks - 1).min(self.num_helpers);
        {
            let (mu, cv) = &*self.queue;
            let mut guard = mu.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.push_back((Arc::clone(&job), helpers_needed));
            if helpers_needed == 1 {
                cv.notify_one();
            } else {
                cv.notify_all();
            }
        }
        // Calling thread participates in work-stealing until all chunks are claimed.
        job.run_worker_loop();
        if job.remaining.load(Ordering::Acquire) > 0 {
            let mut guard = job
                .done_mu
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            while job.remaining.load(Ordering::Acquire) > 0 {
                guard = job
                    .done_cv
                    .wait(guard)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        let mut total_ids = 0usize;
        for slot in &job.results {
            let Some(res) = slot.get() else {
                return Err(TokenizerError::Encode(
                    "parallel tokenizer chunk missing result".to_owned(),
                ));
            };
            match res {
                Ok(ids) => total_ids = total_ids.saturating_add(ids.len()),
                Err(err) => return Err(TokenizerError::Encode(err.to_string())),
            }
        }
        out.reserve(total_ids);
        for slot in &job.results {
            if let Some(Ok(ids)) = slot.get() {
                out.extend_from_slice(ids);
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct PlainSegmentCache {
    entries: HashMap<Arc<str>, Arc<[u32]>>,
    order: VecDeque<Arc<str>>,
    total_bytes: usize,
}

impl PlainSegmentCache {
    fn get(&self, text: &str) -> Option<Arc<[u32]>> {
        self.entries.get(text).cloned()
    }

    fn insert(&mut self, text: &str, ids: Arc<[u32]>) {
        if self.entries.contains_key(text) {
            return;
        }
        let entry_bytes = text
            .len()
            .saturating_add(std::mem::size_of_val(ids.as_ref()));
        if entry_bytes > PLAIN_CACHE_MAX_TOTAL_BYTES {
            return;
        }
        while self.entries.len() >= PLAIN_CACHE_MAX_ENTRIES
            || self.total_bytes.saturating_add(entry_bytes) > PLAIN_CACHE_MAX_TOTAL_BYTES
        {
            let Some(evicted_key) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted_val) = self.entries.remove(&evicted_key) {
                let evicted_bytes = evicted_key
                    .len()
                    .saturating_add(std::mem::size_of_val(evicted_val.as_ref()));
                self.total_bytes = self.total_bytes.saturating_sub(evicted_bytes);
            }
        }
        let key: Arc<str> = Arc::from(text);
        self.order.push_back(Arc::clone(&key));
        self.entries.insert(key, ids);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
    }
}

/// Loaded HuggingFace tokenizer plus model metadata and EOS token IDs.
#[derive(Clone)]
pub struct Tokenizer {
    inner: Arc<tokenizers::Tokenizer>,
    plain_inner: Option<Arc<tokenizers::Tokenizer>>,
    decode_inner: Arc<tokenizers::Tokenizer>,
    eos_ids: Vec<u32>,
    model_type: Option<String>,
    is_qwen4: bool,
    supports_parallel_plain_split: bool,
    generation_defaults: GenerationDefaults,
    multimodal_config: Option<MultimodalConfig>,
    pub model_dir: PathBuf,
    rf1_files: Arc<BTreeMap<String, Option<String>>>,
    constraint_index: Arc<OnceLock<Arc<VocabConstraintIndex>>>,
    plain_segment_cache: Arc<RwLock<PlainSegmentCache>>,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Tokenizer")
            .field("model_dir", &self.model_dir)
            .field("model_type", &self.model_type)
            .field("eos_ids", &self.eos_ids)
            .finish_non_exhaustive()
    }
}

impl Tokenizer {
    /// Load `<model_dir>/tokenizer.json` (falling back to `<model_dir>/tokenizer-compat/tokenizer.json`
    /// for read-only Qwen4 checkpoints) and inspect `config.json` / `generation_config.json`.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let root_tokenizer_path = model_dir.join("tokenizer.json");
        let compat_tokenizer_path = model_dir.join("tokenizer-compat").join("tokenizer.json");
        let tokenizer_path = if root_tokenizer_path.is_file() {
            root_tokenizer_path
        } else if compat_tokenizer_path.is_file() {
            compat_tokenizer_path
        } else {
            return Err(TokenizerError::MissingTokenizerJson {
                path: root_tokenizer_path,
            });
        };
        let raw_tok_bytes = std::fs::read(&tokenizer_path)
            .map_err(|error| TokenizerError::Load(error.to_string()))?;
        let mut inner = tokenizers::Tokenizer::from_bytes(&raw_tok_bytes)
            .map_err(|error| TokenizerError::Load(error.to_string()))?;
        inner.with_padding(None);
        let _ = inner.with_truncation(None);

        let mut eos_ids = Vec::new();
        let mut model_type = None;
        let mut generation_defaults = GenerationDefaults::default();

        for filename in ["config.json", "generation_config.json"] {
            let path = model_dir.join(filename);
            if let Ok(raw) = std::fs::read_to_string(&path)
                && let Ok(probe) = serde_json::from_str::<ModelConfigEosProbe>(&raw)
            {
                if model_type.is_none() {
                    model_type = probe.model_type.filter(|s| !s.is_empty()).or_else(|| {
                        probe
                            .text_config
                            .as_ref()
                            .and_then(|tc| tc.model_type.clone())
                            .filter(|s| !s.is_empty())
                    });
                }
                if let Some(eos_val) = &probe.eos_token_id {
                    collect_eos_from_json_value(&mut eos_ids, eos_val);
                }
                if let Some(tc) = &probe.text_config
                    && let Some(eos_val) = &tc.eos_token_id
                {
                    collect_eos_from_json_value(&mut eos_ids, eos_val);
                }
                if filename == "generation_config.json" && probe.do_sample != Some(false) {
                    if let Some(temp) = probe.temperature {
                        generation_defaults.temperature = temp;
                    }
                    if let Some(tp) = probe.top_p {
                        generation_defaults.top_p = tp;
                    }
                    if let Some(tk) = probe.top_k {
                        generation_defaults.top_k = tk;
                    }
                }
            }
        }

        let mut is_qwen4 = model_type.as_deref().is_some_and(is_qwen4_model_type);
        if !is_qwen4 {
            let tok_cfg_path = model_dir.join("tokenizer_config.json");
            if let Ok(raw) = std::fs::read_to_string(&tok_cfg_path)
                && let Ok(probe) = serde_json::from_str::<TokenizerConfigClassProbe>(&raw)
                && probe.tokenizer_class.as_deref() == Some("Qwen4Tokenizer")
            {
                is_qwen4 = true;
            }
        }

        for candidate in [
            EOS_TOKEN,
            HY_END_TOKEN,
            HY_EOT_TOKEN,
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
        ] {
            if let Some(id) = inner.token_to_id(candidate) {
                push_unique_id(&mut eos_ids, id);
            }
        }

        let is_deepseek_v41 = model_type.as_deref() == Some("deepseek_v41")
            || (model_type.is_none()
                && inner.token_to_id(BOS_TOKEN).is_some()
                && inner.token_to_id(USER_TOKEN).is_some());

        let inner = Arc::new(inner);
        let (plain_inner, decode_inner, supports_parallel_plain_split) = if is_qwen4 {
            let mut plain_json: serde_json::Value = serde_json::from_slice(&raw_tok_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let mut decode_json = plain_json.clone();
            plain_json["added_tokens"] = serde_json::json!([]);
            plain_json["padding"] = serde_json::Value::Null;
            plain_json["truncation"] = serde_json::Value::Null;
            let parallel_ok = supports_parallel_plain_split_json(&plain_json);
            if let Some(arr) = decode_json
                .get_mut("added_tokens")
                .and_then(serde_json::Value::as_array_mut)
            {
                for entry in arr {
                    if let Some(content) = entry.get("content").and_then(serde_json::Value::as_str)
                        && matches!(
                            content,
                            "<think>" | "</think>" | "<tool_call>" | "</tool_call>"
                        )
                    {
                        entry["special"] = serde_json::Value::Bool(false);
                    }
                }
            }
            let plain_bytes = serde_json::to_vec(&plain_json)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let decode_bytes = serde_json::to_vec(&decode_json)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let p_tok = tokenizers::Tokenizer::from_bytes(&plain_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let mut d_tok = tokenizers::Tokenizer::from_bytes(&decode_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            d_tok.with_padding(None);
            let _ = d_tok.with_truncation(None);
            if parallel_ok {
                let _ = ParallelPlainPool::global();
            }
            (Some(Arc::new(p_tok)), Arc::new(d_tok), parallel_ok)
        } else if is_deepseek_v41 {
            let mut plain_json: serde_json::Value = serde_json::from_slice(&raw_tok_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            plain_json["added_tokens"] = serde_json::json!([]);
            plain_json["padding"] = serde_json::Value::Null;
            plain_json["truncation"] = serde_json::Value::Null;
            let parallel_ok = supports_parallel_plain_split_json(&plain_json);
            let plain_bytes = serde_json::to_vec(&plain_json)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            let p_tok = tokenizers::Tokenizer::from_bytes(&plain_bytes)
                .map_err(|err| TokenizerError::Load(err.to_string()))?;
            if parallel_ok {
                let _ = ParallelPlainPool::global();
            }
            (Some(Arc::new(p_tok)), Arc::clone(&inner), parallel_ok)
        } else {
            (None, Arc::clone(&inner), false)
        };

        let multimodal_config =
            MultimodalConfig::from_model_dir(&model_dir, |tok| inner.token_to_id(tok));
        let rf1_files = Arc::new(fingerprint::collect_files(
            &model_dir, &model_dir, &model_dir,
        ));

        Ok(Self {
            inner,
            plain_inner,
            decode_inner,
            eos_ids,
            model_type,
            is_qwen4,
            supports_parallel_plain_split,
            generation_defaults,
            multimodal_config,
            model_dir,
            rf1_files,
            constraint_index: Arc::new(OnceLock::new()),
            plain_segment_cache: Arc::new(RwLock::new(PlainSegmentCache::default())),
        })
    }

    /// Compute the deterministic cross-language `rf1` render fingerprint from the
    /// file hashes captured when this tokenizer was loaded and the active render flags.
    pub fn render_fingerprint(
        &self,
        tokenizer_mode: &str,
        max_model_len: Option<usize>,
    ) -> RenderFingerprint {
        let renderer = match tokenizer_mode {
            "deepseek_v41" => "deepseek_v41",
            "chatml" => "chatml",
            "qwen4" => "qwen4",
            "hy_v4_flash" | "hy4_flash" => "hy_v4_flash",
            _ => match self.default_template_format() {
                ChatTemplateFormat::DeepSeekV41 => "deepseek_v41",
                ChatTemplateFormat::ChatMl => "chatml",
                ChatTemplateFormat::Qwen4 => "qwen4",
                ChatTemplateFormat::HyV4Flash => "hy_v4_flash",
            },
        };
        let mut flags = BTreeMap::new();
        flags.insert(
            "tokenizer_mode".to_owned(),
            serde_json::Value::String(tokenizer_mode.to_owned()),
        );
        flags.insert(
            "renderer".to_owned(),
            serde_json::Value::String(renderer.to_owned()),
        );
        flags.insert(
            "multimodal_enabled".to_owned(),
            serde_json::Value::Bool(self.multimodal_config.is_some()),
        );
        flags.insert(
            "max_model_len".to_owned(),
            match max_model_len {
                Some(len) => serde_json::Value::from(len as u64),
                None => serde_json::Value::Null,
            },
        );
        let manifest = fingerprint::build_manifest(&self.rf1_files, &flags);
        let tag = fingerprint::renderer_tag(env!("CARGO_PKG_VERSION"), renderer, "tokenizers/0.21")
            .unwrap_or_else(|_| {
                format!(
                    "xengine-rs/{};renderer=auto;tokenizer=tokenizers/0.21",
                    env!("CARGO_PKG_VERSION")
                )
            });
        let fp = fingerprint::render_fingerprint(&manifest, &tag)
            .unwrap_or_else(|_| format!("rf{}:{:064}:{tag}", fingerprint::LAYOUT_VERSION, 0u8));
        RenderFingerprint {
            render_fingerprint: fp,
            manifest,
        }
    }

    pub fn multimodal_config(&self) -> Option<&MultimodalConfig> {
        self.multimodal_config.as_ref()
    }

    pub fn disable_multimodal(&mut self) {
        self.multimodal_config = None;
    }

    pub fn generation_defaults(&self) -> GenerationDefaults {
        self.generation_defaults
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_ids
    }

    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_ids.contains(&token_id)
    }

    pub fn model_type(&self) -> Option<&str> {
        self.model_type.as_deref()
    }

    /// Infer the chat template format when `--tokenizer-mode auto` is active.
    pub fn default_template_format(&self) -> ChatTemplateFormat {
        if self.is_qwen4 || matches!(self.model_type.as_deref(), Some("qwen3_5" | "qwen3_5_text")) {
            return ChatTemplateFormat::Qwen4;
        }
        if self
            .model_type
            .as_deref()
            .is_some_and(is_hy4_flash_model_type)
        {
            return ChatTemplateFormat::HyV4Flash;
        }
        if self.model_type.as_deref() == Some("deepseek_v41") {
            return ChatTemplateFormat::DeepSeekV41;
        }
        if self.model_type.is_none()
            && self.inner.token_to_id(BOS_TOKEN).is_some()
            && self.inner.token_to_id(USER_TOKEN).is_some()
        {
            return ChatTemplateFormat::DeepSeekV41;
        }
        ChatTemplateFormat::ChatMl
    }

    pub fn vocab_size(&self) -> usize {
        if self.is_qwen4 {
            self.inner.get_vocab_size(true).max(248_320)
        } else {
            self.inner.get_vocab_size(true)
        }
    }

    /// Returns `true` if `token_id` is an EOS or special control token.
    pub fn is_special_token(&self, token_id: u32) -> bool {
        (self.is_qwen4 && token_id >= 248_044)
            || self.eos_ids.contains(&token_id)
            || self
                .inner
                .get_added_vocabulary()
                .get_added_tokens_decoder()
                .get(&token_id)
                .is_some_and(|tok| tok.special)
    }

    /// Lazily build and cache the vocabulary constraint index for structured decoding.
    pub fn constraint_index(&self) -> Arc<VocabConstraintIndex> {
        Arc::clone(
            self.constraint_index
                .get_or_init(|| Arc::new(VocabConstraintIndex::build(self))),
        )
    }

    /// Encode raw text with added/special tokens enabled in the vocabulary trie.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .inner
            .encode_fast(text, false)
            .map_err(|error| TokenizerError::Encode(error.to_string()))?;
        Ok(encoding.get_ids().to_vec())
    }

    fn encode_plain_into(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        let target = self.plain_inner.as_ref().unwrap_or(&self.inner);
        if self.supports_parallel_plain_split && text.len() >= PARALLEL_PLAIN_MIN_BYTES {
            let ranges = split_parallel_plain_ranges(
                text,
                PARALLEL_PLAIN_MAX_CHUNKS,
                PARALLEL_PLAIN_TARGET_CHUNK_BYTES,
            );
            if ranges.len() > 1 {
                return ParallelPlainPool::global().encode_ranges(
                    target,
                    &self.plain_segment_cache,
                    text,
                    ranges,
                    out,
                );
            }
        }
        out.extend_from_slice(&encode_plain_piece(
            target,
            &self.plain_segment_cache,
            text,
        )?);
        Ok(())
    }

    /// Encode plain data text without matching any `added_tokens` (prevents control-token
    /// injection on Qwen4, matching `tiktoken` `disallowed_special=()`).
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        let mut out = Vec::new();
        self.encode_plain_into(text, &mut out)?;
        Ok(out)
    }

    /// Decode a token sequence with EOS/control tokens filtered out (preserving `<think>`,
    /// `</think>`, `<tool_call>`, and `</tool_call>` on Qwen4).
    pub fn decode(&self, token_ids: &[u32]) -> String {
        if self.is_qwen4 && token_ids.iter().any(|id| self.eos_ids.contains(id)) {
            let filtered: Vec<u32> = token_ids
                .iter()
                .copied()
                .filter(|id| !self.eos_ids.contains(id))
                .collect();
            return self
                .decode_inner
                .decode(&filtered, true)
                .unwrap_or_default();
        }
        self.decode_inner
            .decode(token_ids, true)
            .unwrap_or_default()
    }

    /// Decode a single token ID with special tokens preserved (for logprobs formatting).
    pub fn decode_single_token(&self, token_id: u32) -> (String, Vec<u8>) {
        if let Ok(text) = self.inner.decode(&[token_id], false) {
            let bytes = text.as_bytes().to_vec();
            (text, bytes)
        } else if let Some(token_str) = self.inner.id_to_token(token_id) {
            let bytes = token_str.as_bytes().to_vec();
            (token_str, bytes)
        } else {
            (String::new(), Vec::new())
        }
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    /// Render the prompt string for `messages` (no tokenizer round-trip).
    pub fn render_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
    ) -> Result<String> {
        chat::render_chat(messages, options)
    }

    /// Render + encode a chat request (including multimodal image/video placeholder expansion
    /// when the loaded checkpoint exposes a vision tower).
    pub fn encode_chat(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
    ) -> Result<EncodedChat> {
        self.encode_chat_inner(messages, options, true)
    }

    /// Render + encode a chat request for online serving without allocating an unused rendered
    /// prompt string or redundant text-only cache-key copy.
    pub fn encode_chat_for_serving(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
    ) -> Result<EncodedChat> {
        self.encode_chat_inner(messages, options, false)
    }

    fn encode_chat_inner(
        &self,
        messages: &[ChatMessage],
        options: &ChatTemplateOptions,
        include_prompt: bool,
    ) -> Result<EncodedChat> {
        let mm_cfg = self.multimodal_config.as_ref();
        match options.format {
            ChatTemplateFormat::Qwen4 => {
                let segs = chat::render_qwen4_segments_with_mm(messages, options, mm_cfg)?;
                self.encode_segments_with_mm(segs, mm_cfg, include_prompt)
            }
            ChatTemplateFormat::DeepSeekV41 => {
                let segs = chat::render_deepseek_segments_with_mm(messages, options, mm_cfg)?;
                self.encode_segments_with_mm(segs, mm_cfg, include_prompt)
            }
            ChatTemplateFormat::ChatMl | ChatTemplateFormat::HyV4Flash => {
                let prompt = chat::render_chat(messages, options)?;
                let token_ids = self.encode(&prompt)?;
                let cache_key_tokens = if include_prompt {
                    token_ids.iter().map(|&id| id as i32).collect()
                } else {
                    Vec::new()
                };
                Ok(EncodedChat {
                    prompt: if include_prompt {
                        prompt
                    } else {
                        String::new()
                    },
                    token_ids,
                    cache_key_tokens,
                    multimodal: MultimodalPromptData::default(),
                })
            }
        }
    }

    fn encode_segments_with_mm(
        &self,
        segs: Vec<EncodeSegment>,
        mm_cfg: Option<&MultimodalConfig>,
        include_prompt: bool,
    ) -> Result<EncodedChat> {
        let mut prompt = String::new();
        let mut token_ids: Vec<u32> = Vec::new();
        let mut items: Vec<StagedMediaItem> = Vec::new();
        let mut mrope_delta: i32 = 0;
        let mut pending_plain = String::new();

        for seg in segs {
            match seg.kind {
                EncodeSegmentKind::Text {
                    text,
                    allow_special,
                } => {
                    if text.is_empty() {
                        continue;
                    }
                    if include_prompt {
                        prompt.push_str(&text);
                    }
                    if allow_special {
                        if !pending_plain.is_empty() {
                            self.encode_plain_into(&pending_plain, &mut token_ids)?;
                            pending_plain.clear();
                        }
                        if let Some(exact_id) = self.inner.token_to_id(&text) {
                            token_ids.push(exact_id);
                        } else {
                            token_ids.extend(self.encode(&text)?);
                        }
                    } else {
                        pending_plain.push_str(&text);
                    }
                }
                EncodeSegmentKind::Image { url } => {
                    if !pending_plain.is_empty() {
                        self.encode_plain_into(&pending_plain, &mut token_ids)?;
                        pending_plain.clear();
                    }
                    let Some(cfg) = mm_cfg.filter(|c| c.supports_images()) else {
                        return Err(TokenizerError::Unsupported(
                            "multimodal content part type `image_url` is not supported".to_owned(),
                        ));
                    };
                    if items.len() >= MAX_MULTIMODAL_ITEMS_PER_REQUEST {
                        return Err(TokenizerError::Invalid(format!(
                            "request exceeds maximum of {MAX_MULTIMODAL_ITEMS_PER_REQUEST} multimodal items"
                        )));
                    }
                    let raw = decode_media_url(&url)?;
                    let (width, height) = probe_image_dimensions(&raw)?;
                    let (grid_thw, llm_grid_hw, num_tokens) =
                        compute_image_layout(width, height, cfg)?;
                    let content_hash =
                        hash_media_frames(MediaModality::Image, std::slice::from_ref(&raw));
                    let image_token_id = cfg.image_token_id.ok_or_else(|| {
                        TokenizerError::Unsupported(
                            "model config is missing `image_token_id`".to_owned(),
                        )
                    })?;

                    let span_start = token_ids.len();
                    let token_offset = match cfg.architecture {
                        VisionArchitecture::Qwen4Vl => {
                            let vs = cfg.vision_start_token_id.ok_or_else(|| {
                                TokenizerError::Unsupported(
                                    "model config is missing `vision_start_token_id`".to_owned(),
                                )
                            })?;
                            let ve = cfg.vision_end_token_id.ok_or_else(|| {
                                TokenizerError::Unsupported(
                                    "model config is missing `vision_end_token_id`".to_owned(),
                                )
                            })?;
                            if include_prompt {
                                prompt.push_str(QWEN_VISION_START_TOKEN);
                                prompt.push_str(QWEN_IMAGE_PAD_TOKEN);
                                prompt.push_str(QWEN_VISION_END_TOKEN);
                            }
                            token_ids.push(vs);
                            let off = token_ids.len();
                            token_ids.extend(std::iter::repeat_n(image_token_id, num_tokens));
                            token_ids.push(ve);
                            let extent = llm_grid_hw[0].max(llm_grid_hw[1]) as i32;
                            mrope_delta += extent - (num_tokens as i32);
                            off
                        }
                        VisionArchitecture::DeepSeekV41 => {
                            if include_prompt {
                                prompt.push_str(DEEPSEEK_IMAGE_TOKEN);
                            }
                            let off = token_ids.len();
                            token_ids.extend(std::iter::repeat_n(image_token_id, num_tokens));
                            off
                        }
                    };
                    let span_end = token_ids.len();
                    items.push(StagedMediaItem {
                        modality: MediaModality::Image,
                        content_hash,
                        frame_bytes: vec![raw],
                        width,
                        height,
                        token_offset,
                        num_vision_tokens: num_tokens,
                        span_start,
                        span_end,
                        grid_thw,
                        llm_grid_hw,
                        timestamps: Vec::new(),
                        frame_token_offsets: Vec::new(),
                    });
                }
                EncodeSegmentKind::Video { frame_urls, fps } => {
                    if !pending_plain.is_empty() {
                        self.encode_plain_into(&pending_plain, &mut token_ids)?;
                        pending_plain.clear();
                    }
                    let Some(cfg) = mm_cfg.filter(|c| c.supports_videos()) else {
                        return Err(TokenizerError::Unsupported(
                            "multimodal content part type `video_url` is not supported".to_owned(),
                        ));
                    };
                    if items.len() >= MAX_MULTIMODAL_ITEMS_PER_REQUEST {
                        return Err(TokenizerError::Invalid(format!(
                            "request exceeds maximum of {MAX_MULTIMODAL_ITEMS_PER_REQUEST} multimodal items"
                        )));
                    }
                    if frame_urls.is_empty() {
                        return Err(TokenizerError::Invalid(
                            "video item must include at least one frame".to_owned(),
                        ));
                    }
                    let mut frame_bytes = Vec::with_capacity(frame_urls.len());
                    let mut base_dims: Option<(u32, u32)> = None;
                    for frame_url in &frame_urls {
                        let raw = decode_media_url(frame_url)?;
                        let dims = probe_image_dimensions(&raw)?;
                        if base_dims.is_none() {
                            base_dims = Some(dims);
                        }
                        frame_bytes.push(raw);
                    }
                    let (width, height) = base_dims.unwrap_or((1, 1));
                    let eff_fps = fps.unwrap_or(cfg.default_video_fps);
                    let (grid_thw, llm_grid_hw, timestamps) =
                        compute_qwen_video_layout(frame_bytes.len(), width, height, eff_fps, cfg)?;
                    let content_hash = hash_media_frames(MediaModality::Video, &frame_bytes);
                    let video_token_id = cfg.video_token_id.ok_or_else(|| {
                        TokenizerError::Unsupported(
                            "model config is missing `video_token_id`".to_owned(),
                        )
                    })?;
                    let vs = cfg.vision_start_token_id.ok_or_else(|| {
                        TokenizerError::Unsupported(
                            "model config is missing `vision_start_token_id`".to_owned(),
                        )
                    })?;
                    let ve = cfg.vision_end_token_id.ok_or_else(|| {
                        TokenizerError::Unsupported(
                            "model config is missing `vision_end_token_id`".to_owned(),
                        )
                    })?;
                    let tokens_per_frame = (llm_grid_hw[0] as usize) * (llm_grid_hw[1] as usize);
                    let extent = llm_grid_hw[0].max(llm_grid_hw[1]) as i32;
                    let span_start = token_ids.len();
                    let mut frame_token_offsets = Vec::with_capacity(timestamps.len());
                    for &ts in &timestamps {
                        let ts_text = format!("<{ts:.1} seconds>");
                        if include_prompt {
                            prompt.push_str(&ts_text);
                        }
                        self.encode_plain_into(&ts_text, &mut token_ids)?;
                        if include_prompt {
                            prompt.push_str(QWEN_VISION_START_TOKEN);
                            prompt.push_str(QWEN_VIDEO_PAD_TOKEN);
                            prompt.push_str(QWEN_VISION_END_TOKEN);
                        }
                        token_ids.push(vs);
                        frame_token_offsets.push(token_ids.len());
                        token_ids.extend(std::iter::repeat_n(video_token_id, tokens_per_frame));
                        token_ids.push(ve);
                        mrope_delta += extent - (tokens_per_frame as i32);
                    }
                    let span_end = token_ids.len();
                    items.push(StagedMediaItem {
                        modality: MediaModality::Video,
                        content_hash,
                        frame_bytes,
                        width,
                        height,
                        token_offset: frame_token_offsets.first().copied().unwrap_or(span_start),
                        num_vision_tokens: (grid_thw[0] as usize) * tokens_per_frame,
                        span_start,
                        span_end,
                        grid_thw,
                        llm_grid_hw,
                        timestamps,
                        frame_token_offsets,
                    });
                }
            }
        }
        if !pending_plain.is_empty() {
            self.encode_plain_into(&pending_plain, &mut token_ids)?;
        }

        let multimodal = MultimodalPromptData {
            items,
            mrope_position_delta: mrope_delta,
        };
        let cache_key_tokens = if multimodal.is_empty() {
            if include_prompt {
                token_ids.iter().map(|&id| id as i32).collect()
            } else {
                Vec::new()
            }
        } else {
            build_cache_key_tokens(&token_ids, &multimodal)
        };
        Ok(EncodedChat {
            prompt,
            token_ids,
            cache_key_tokens,
            multimodal,
        })
    }

    /// Enforce `prompt + max_new_tokens <= max_model_len` before admitting a request.
    pub fn validate_lengths(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
        max_model_len: usize,
    ) -> Result<()> {
        if prompt_tokens == 0 {
            return Err(TokenizerError::Invalid(
                "prompt must not be empty".to_owned(),
            ));
        }
        let requested_total = prompt_tokens.saturating_add(max_new_tokens);
        if requested_total > max_model_len {
            return Err(TokenizerError::ContextLengthExceeded {
                prompt_tokens,
                max_new_tokens,
                requested_total,
                max_model_len,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/deepseek_v41_golden.json")
    }

    fn model_dir() -> Option<PathBuf> {
        std::env::var_os("XENGINE_TOKENIZER_MODEL_DIR").map(PathBuf::from)
    }

    #[test]
    fn renders_deepseek_prompt_frames_without_model() {
        let messages = vec![
            ChatMessage::system("You are a helpful assistant."),
            ChatMessage::user("Capital of France?"),
        ];
        let prompt = chat::render_chat(&messages, &ChatTemplateOptions::chat()).expect("render");
        assert_eq!(
            prompt,
            "<｜begin▁of▁sentence｜><｜System｜>You are a helpful assistant.<｜User｜>Capital of France?<｜Assistant｜></think>"
        );
    }

    #[test]
    fn renders_chatml_prompt_frames_for_qwen35() {
        let messages = vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("Hello!"),
        ];
        let options = ChatTemplateOptions::for_format(ChatTemplateFormat::ChatMl);
        let prompt = chat::render_chat(&messages, &options).expect("render chatml");
        assert_eq!(
            prompt,
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn loads_eos_ids_and_model_type_from_config_json() {
        let dir = std::env::temp_dir().join(format!("xengine_tok_cfg_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{
              "version": "1.0",
              "truncation": null,
              "padding": null,
              "added_tokens": [
                {"id": 151644, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 151645, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
              ],
              "normalizer": null,
              "pre_tokenizer": {"type": "Whitespace"},
              "post_processor": null,
              "decoder": null,
              "model": {
                "type": "WordLevel",
                "vocab": {"[UNK]": 0, "hello": 1, "<|im_start|>": 151644, "<|im_end|>": 151645},
                "unk_token": "[UNK]"
              }
            }"#,
        )
        .expect("write tokenizer.json");
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type": "qwen3_5_moe", "eos_token_id": [151645, 151643]}"#,
        )
        .expect("write config.json");

        let tok = Tokenizer::from_model_dir(&dir).expect("load");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(tok.model_type(), Some("qwen3_5_moe"));
        assert_eq!(tok.default_template_format(), ChatTemplateFormat::ChatMl);
        assert!(tok.is_eos(151645));
        assert!(tok.is_eos(151643));
    }

    #[test]
    fn golden_prompt_strings_match_reference_fixture() {
        let raw = std::fs::read_to_string(fixture_path()).expect("golden fixture");
        let cases: Vec<serde_json::Value> = serde_json::from_str(&raw).expect("valid json");
        assert!(cases.len() >= 4);
        for case in cases {
            let messages: Vec<ChatMessage> =
                serde_json::from_value(case["messages"].clone()).expect("messages");
            let mode = match case["thinking_mode"].as_str().expect("mode") {
                "thinking" => ThinkingMode::Thinking,
                _ => ThinkingMode::Chat,
            };
            let options = ChatTemplateOptions {
                thinking_mode: mode,
                reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
                ..ChatTemplateOptions::default()
            };
            let prompt = chat::render_chat(&messages, &options).expect("render");
            assert_eq!(
                prompt,
                case["prompt"].as_str().expect("prompt"),
                "case {} prompt mismatch",
                case["name"]
            );
        }
    }

    /// Token-ID parity against the HF reference. Requires the model directory:
    /// `XENGINE_TOKENIZER_MODEL_DIR=/models/DeepSeek-V4.1-Flash cargo test -p xe-tokenizer`.
    #[test]
    fn golden_token_ids_match_reference_fixture() {
        let Some(dir) = model_dir() else {
            return;
        };
        let tokenizer = Tokenizer::from_model_dir(&dir).expect("load tokenizer");
        let raw = std::fs::read_to_string(fixture_path()).expect("golden fixture");
        let cases: Vec<serde_json::Value> = serde_json::from_str(&raw).expect("valid json");
        for case in cases {
            let messages: Vec<ChatMessage> =
                serde_json::from_value(case["messages"].clone()).expect("messages");
            let mode = match case["thinking_mode"].as_str().expect("mode") {
                "thinking" => ThinkingMode::Thinking,
                _ => ThinkingMode::Chat,
            };
            let options = ChatTemplateOptions {
                thinking_mode: mode,
                reasoning_effort: case["reasoning_effort"].as_str().map(str::to_owned),
                ..ChatTemplateOptions::default()
            };
            let encoded = tokenizer.encode_chat(&messages, &options).expect("encode");
            let expected: Vec<u32> = case["ids"]
                .as_array()
                .expect("ids")
                .iter()
                .map(|value| value.as_u64().expect("id") as u32)
                .collect();
            assert_eq!(
                encoded.token_ids, expected,
                "case {} token IDs mismatch",
                case["name"]
            );
        }
        assert!(tokenizer.is_eos(1), "EOS token id must be 1");
        let (token_str, token_bytes) = tokenizer.decode_single_token(1);
        assert_eq!(token_bytes, token_str.as_bytes());
    }

    fn encode_base64_for_test(data: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

    fn make_png_data_url(width: u32, height: u32, salt: u8) -> String {
        let mut buf = Vec::with_capacity(32);
        buf.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        buf.extend_from_slice(&13u32.to_be_bytes());
        buf.extend_from_slice(b"IHDR");
        buf.extend_from_slice(&width.to_be_bytes());
        buf.extend_from_slice(&height.to_be_bytes());
        buf.extend_from_slice(&[8, 2, 0, 0, 0, salt]);
        format!("data:image/png;base64,{}", encode_base64_for_test(&buf))
    }

    #[test]
    fn encodes_qwen4_and_deepseek_multimodal_prompts_and_rejects_text_only() {
        let base = std::env::temp_dir().join(format!("xengine_mm_tok_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let qwen_dir = base.join("qwen4_exp");
        let ds_dir = base.join("dsv41");
        let txt_dir = base.join("qwen4_text_only");
        std::fs::create_dir_all(&qwen_dir).expect("mkdir qwen");
        std::fs::create_dir_all(&ds_dir).expect("mkdir ds");
        std::fs::create_dir_all(&txt_dir).expect("mkdir txt");

        let qwen_tok_json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {"id": 248044, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 248045, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 248053, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 248054, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 248056, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 248057, "content": "<|video_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 248068, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 248069, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {
              "[UNK]": 0, "describe": 1, "this": 2, "video": 3,
              "<|im_start|>": 248044, "<|im_end|>": 248045,
              "<|vision_start|>": 248053, "<|vision_end|>": 248054,
              "<|image_pad|>": 248056, "<|video_pad|>": 248057,
              "<think>": 248068, "</think>": 248069
            },
            "unk_token": "[UNK]"
          }
        }"#;
        std::fs::write(qwen_dir.join("tokenizer.json"), qwen_tok_json).expect("write qwen tok");
        std::fs::write(
            qwen_dir.join("config.json"),
            r#"{
              "model_type": "qwen4_exp",
              "language_model_only": false,
              "image_token_id": 248056,
              "video_token_id": 248057,
              "vision_start_token_id": 248053,
              "vision_end_token_id": 248054,
              "vision_config": {
                "model_type": "qwen4_exp_vision",
                "depth": 27,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2
              }
            }"#,
        )
        .expect("write qwen cfg");

        std::fs::write(txt_dir.join("tokenizer.json"), qwen_tok_json).expect("write txt tok");
        std::fs::write(
            txt_dir.join("config.json"),
            r#"{
              "model_type": "qwen4_moe",
              "language_model_only": true,
              "vision_config": {"model_type": "qwen4_moe_vision", "depth": 27}
            }"#,
        )
        .expect("write txt cfg");

        let ds_tok_json = r#"{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 128803, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 128804, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 128798, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 128799, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 129264, "content": "<｜deepseek_image｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "Whitespace"},
          "post_processor": null,
          "decoder": null,
          "model": {
            "type": "WordLevel",
            "vocab": {
              "<｜begin▁of▁sentence｜>": 0, "<｜end▁of▁sentence｜>": 1,
              "[UNK]": 2, "describe": 3,
              "<think>": 128798, "</think>": 128799,
              "<｜User｜>": 128803, "<｜Assistant｜>": 128804,
              "<｜deepseek_image｜>": 129264
            },
            "unk_token": "[UNK]"
          }
        }"#;
        std::fs::write(ds_dir.join("tokenizer.json"), ds_tok_json).expect("write ds tok");
        std::fs::write(
            ds_dir.join("config.json"),
            r#"{
              "model_type": "deepseek_v41",
              "image_token_id": 129264,
              "vision_config": {
                "model_type": "deepseek_v41_vision",
                "num_hidden_layers": 32,
                "patch_size": 14,
                "downsample_ratio": 3,
                "max_image_tokens": 1024,
                "min_pixels": 295936
              }
            }"#,
        )
        .expect("write ds cfg");

        let qwen_tok = Tokenizer::from_model_dir(&qwen_dir).expect("load qwen");
        let ds_tok = Tokenizer::from_model_dir(&ds_dir).expect("load ds");
        let txt_tok = Tokenizer::from_model_dir(&txt_dir).expect("load txt");

        let url1 = make_png_data_url(448, 448, 1);
        let url2 = make_png_data_url(448, 448, 2);
        let img_msg1: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url1}},
                {"type": "text", "text": "describe"}
            ]
        }))
        .expect("msg1");
        let img_msg2: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url2}},
                {"type": "text", "text": "describe"}
            ]
        }))
        .expect("msg2");

        let q_opts = ChatTemplateOptions::for_format(ChatTemplateFormat::Qwen4);
        let q_enc1 = qwen_tok
            .encode_chat(std::slice::from_ref(&img_msg1), &q_opts)
            .expect("qwen img1");
        let q_enc2 = qwen_tok
            .encode_chat(&[img_msg2], &q_opts)
            .expect("qwen img2");
        assert_eq!(q_enc1.multimodal.items.len(), 1);
        assert_eq!(q_enc1.multimodal.items[0].num_vision_tokens, 196);
        assert_eq!(q_enc1.multimodal.mrope_position_delta, 14 - 196);
        assert_eq!(q_enc1.token_ids, q_enc2.token_ids);
        assert_ne!(
            q_enc1.cache_key_tokens, q_enc2.cache_key_tokens,
            "distinct images must never collide in APC cache_key_tokens"
        );

        // Qwen3.8 multi-frame video
        let vid_msg: ChatMessage = serde_json::from_value(serde_json::json!({
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"urls": [make_png_data_url(256, 256, 3), make_png_data_url(256, 256, 4)], "fps": 2.0}},
                {"type": "text", "text": "video"}
            ]
        }))
        .expect("vid msg");
        let q_vid = qwen_tok
            .encode_chat(std::slice::from_ref(&vid_msg), &q_opts)
            .expect("qwen vid");
        assert_eq!(q_vid.multimodal.items.len(), 1);
        assert_eq!(q_vid.multimodal.items[0].modality, MediaModality::Video);
        assert_eq!(q_vid.multimodal.items[0].grid_thw[0], 1);

        // DeepSeek-V4.1 image succeeds, video rejected
        let ds_opts = ChatTemplateOptions::chat();
        let ds_enc = ds_tok
            .encode_chat(std::slice::from_ref(&img_msg1), &ds_opts)
            .expect("ds img");
        assert_eq!(ds_enc.multimodal.items.len(), 1);
        assert_eq!(ds_enc.multimodal.mrope_position_delta, 0);
        let img_tok_count = ds_enc.token_ids.iter().filter(|&&id| id == 129_264).count();
        assert_eq!(img_tok_count, ds_enc.multimodal.items[0].num_vision_tokens);
        assert!(matches!(
            ds_tok.encode_chat(&[vid_msg], &ds_opts),
            Err(TokenizerError::Unsupported(_))
        ));

        // language_model_only=true rejects images cleanly
        assert!(matches!(
            txt_tok.encode_chat(std::slice::from_ref(&img_msg1), &q_opts),
            Err(TokenizerError::Unsupported(_))
        ));

        // Explicit --disable-vision disables multimodal on a vision-capable model
        let mut qwen_disabled = qwen_tok.clone();
        qwen_disabled.disable_multimodal();
        assert!(qwen_disabled.multimodal_config().is_none());
        assert!(matches!(
            qwen_disabled.encode_chat(&[img_msg1], &q_opts),
            Err(TokenizerError::Unsupported(_))
        ));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn deepseek_v41_1214_encoding_boundaries_grounding_namespaces_and_tool_results() {
        let base =
            std::env::temp_dir().join(format!("xengine_dsv41_1214_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("mkdir");

        // Synthetic tokenizer with padding/truncation pre-enabled in JSON to also verify
        // `test_tokenization_ignores_backend_batch_padding_and_truncation` and literal-vs-control
        // isolation (`added_tokens` IDs vs ordinary word-level IDs).
        let tok_json = r#"{
          "version": "1.0",
          "truncation": {"max_length": 2, "strategy": "LongestFirst", "stride": 0, "direction": "Right"},
          "padding": {"strategy": {"Fixed": 16}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 2, "pad_type_id": 0, "pad_token": "<pad>"},
          "added_tokens": [
            {"id": 0, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 1, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 128799, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
            {"id": 128803, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
            {"id": 128804, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
            {"id": 128821, "content": "<think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
            {"id": 128822, "content": "</think>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
            {"id": 128825, "content": "｜DSML｜", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
            {"id": 129264, "content": "<｜deepseek_image｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false},
            {"id": 129275, "content": "<｜/box｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 129276, "content": "<｜box｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 129277, "content": "<｜/ref｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            {"id": 129278, "content": "<｜ref｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
          ],
          "normalizer": null,
          "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
          "post_processor": null,
          "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
          "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": {
              "!": 0, "?": 1, "[": 2,
              " ": 3, "Ġ": 4, "Ċ": 5, "\"": 6, ",": 7, ":": 8, "<": 9, "=": 10, ">": 11, "/": 12,
              "{": 13, "}": 14, "_": 15, "1": 16, "2": 17,
              "A": 18, "D": 19, "E": 20, "L": 21, "M": 22, "S": 23, "U": 24,
              "a": 25, "b": 26, "c": 27, "d": 28, "e": 29, "f": 30, "g": 31, "h": 32, "i": 33,
              "k": 34, "l": 35, "m": 36, "n": 37, "o": 38, "p": 39, "r": 40, "s": 41, "t": 42,
              "u": 43, "v": 44, "w": 45, "x": 46, "y": 47,
              "ï": 48, "½": 49, "ľ": 50, "â": 51, "ĸ": 52, "ā": 53, "\\": 54
            },
            "merges": []
          }
        }"#;
        std::fs::write(base.join("tokenizer.json"), tok_json).expect("write tok");
        std::fs::write(
            base.join("config.json"),
            r#"{
              "model_type": "deepseek_v41",
              "image_token_id": 129264,
              "vision_config": {
                "model_type": "deepseek_v41_vision",
                "num_hidden_layers": 32,
                "patch_size": 14,
                "downsample_ratio": 3,
                "max_image_tokens": 1024,
                "min_pixels": 295936
              }
            }"#,
        )
        .expect("write cfg");

        let tok = Tokenizer::from_model_dir(&base).expect("load dsv41 1214");
        let chat_opts = ChatTemplateOptions::chat();
        let bos_id = tok.token_to_id(BOS_TOKEN).expect("bos");
        let user_id = tok.token_to_id(USER_TOKEN).expect("user");
        let asst_id = tok.token_to_id(ASSISTANT_TOKEN).expect("assistant");
        let think_open_id = tok.token_to_id(THINK_START_TOKEN).expect("think open");
        let think_close_id = tok.token_to_id(THINK_END_TOKEN).expect("think close");
        let dsml_id = tok.token_to_id("｜DSML｜").expect("dsml");
        let box_close_id = tok.token_to_id("<｜/box｜>").expect("/box");
        let box_open_id = tok.token_to_id("<｜box｜>").expect("box");
        let ref_close_id = tok.token_to_id("<｜/ref｜>").expect("/ref");
        let ref_open_id = tok.token_to_id("<｜ref｜>").expect("ref");

        // 1. Batch padding (16) and truncation (max_length=2) in tokenizer.json are ignored.
        let six_words = tok
            .encode_chat(
                &[ChatMessage::user("one two three four five six")],
                &chat_opts,
            )
            .expect("six words");
        assert_eq!(six_words.token_ids[0], bos_id);
        assert_eq!(six_words.token_ids[1], user_id);
        assert_eq!(
            &six_words.token_ids[six_words.token_ids.len() - 2..],
            &[asst_id, think_close_id]
        );
        assert!(
            six_words.token_ids.len() > 16 && !six_words.token_ids.contains(&2),
            "prompt tokenization must neither truncate to 2 nor pad with pad_id=2: {:?}",
            six_words.token_ids
        );

        // 2. Literal user tokens keep template boundaries.
        let lit = tok
            .encode_chat(
                &[ChatMessage::user("Explain <think> ｜DSML｜ and <｜ref｜>")],
                &chat_opts,
            )
            .expect("literal user");
        assert_eq!(lit.token_ids[0], bos_id);
        assert_eq!(
            &lit.token_ids[lit.token_ids.len() - 2..],
            &[asst_id, think_close_id]
        );
        for forbidden in [think_open_id, dsml_id, ref_open_id] {
            assert!(
                !lit.token_ids.contains(&forbidden),
                "user text must not emit control token {forbidden}: {:?}",
                lit.token_ids
            );
        }

        // 3. Quoted previous prompt in user and tool turns is literal data, not extra role delimiters.
        let prev_prompt = tok
            .render_chat(&[ChatMessage::user("hello")], &chat_opts)
            .expect("prev");
        let quoted_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": prev_prompt},
            {"role": "assistant", "content": "acknowledged"},
            {"role": "tool", "tool_call_id": "c1", "content": prev_prompt}
        ]))
        .expect("quoted msgs");
        let quoted = tok
            .encode_chat(&quoted_msgs, &chat_opts)
            .expect("encode quoted");
        assert_eq!(
            quoted.token_ids.iter().filter(|&&id| id == bos_id).count(),
            1
        );
        assert_eq!(
            quoted.token_ids.iter().filter(|&&id| id == user_id).count(),
            2
        );
        assert_eq!(
            quoted.token_ids.iter().filter(|&&id| id == asst_id).count(),
            2
        );

        // 4. Grounding tokens are preserved ONLY in assistant content & tool-call arguments.
        let text = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜";
        let grounding_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": text},
            {
                "role": "assistant",
                "content": "<｜box｜>1,2<｜/box｜>",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": serde_json::json!({"target": text}).to_string()
                    }
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": text}
        ]))
        .expect("grounding msgs");
        let gr = tok
            .encode_chat(&grounding_msgs, &chat_opts)
            .expect("encode grounding");
        for gid in [box_close_id, box_open_id, ref_close_id, ref_open_id] {
            assert_eq!(
                gr.token_ids.iter().filter(|&&id| id == gid).count(),
                1,
                "grounding token {gid} must appear once (assistant only): {:?}",
                gr.token_ids
            );
        }
        assert!(!gr.token_ids.contains(&think_open_id));
        assert!(gr.token_ids.contains(&dsml_id));

        // 5. Raw `<｜deepseek_image｜>` in user/tool text is rejected.
        for bad_role in ["user", "tool"] {
            let bad_msg: ChatMessage = serde_json::from_value(serde_json::json!({
                "role": bad_role,
                "content": "hi <｜deepseek_image｜>"
            }))
            .expect("bad msg");
            assert!(matches!(
                tok.encode_chat(&[bad_msg], &chat_opts),
                Err(TokenizerError::Invalid(_))
            ));
        }

        // 6. Tool-result images reorder to match preceding assistant `tool_calls` ID order.
        let url_hist = make_png_data_url(448, 448, 10);
        let url_a = make_png_data_url(448, 448, 11);
        let url_b = make_png_data_url(448, 448, 12);
        let reorder_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": url_hist}}]
            },
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "b", "type": "function", "function": {"name": "b", "arguments": "{}"}}
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "b",
                "content": [
                    {"type": "text", "text": "result b"},
                    {"type": "image_url", "image_url": {"url": url_b}}
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "a",
                "content": [
                    {"type": "text", "text": "result a"},
                    {"type": "image_url", "image_url": {"url": url_a}}
                ]
            }
        ]))
        .expect("reorder msgs");
        let reordered = tok
            .encode_chat(&reorder_msgs, &chat_opts)
            .expect("encode reordered");
        assert!(reordered.prompt.ends_with(
            "<｜User｜><tool_result>result a\n\n<｜deepseek_image｜></tool_result>\n\n<tool_result>result b\n\n<｜deepseek_image｜></tool_result><｜Assistant｜></think>"
        ));
        assert_eq!(reordered.multimodal.items.len(), 3);
        let expected_hashes = [
            multimodal::hash_media_frames(
                MediaModality::Image,
                &[multimodal::decode_media_url(&url_hist).expect("hist")],
            ),
            multimodal::hash_media_frames(
                MediaModality::Image,
                &[multimodal::decode_media_url(&url_a).expect("a")],
            ),
            multimodal::hash_media_frames(
                MediaModality::Image,
                &[multimodal::decode_media_url(&url_b).expect("b")],
            ),
        ];
        assert_eq!(
            [
                reordered.multimodal.items[0].content_hash,
                reordered.multimodal.items[1].content_hash,
                reordered.multimodal.items[2].content_hash
            ],
            expected_hashes
        );

        // 7. Tool namespaces round-trip (`lookup`, `search::lookup`, `files::lookup`) and
        // `drop_thinking`: without `tools`, completed-turn reasoning drops while current-turn
        // tool-result reasoning stays; with `tools`, `drop_thinking` is disabled automatically.
        let ns_tools: Vec<ToolDefinition> = serde_json::from_value(serde_json::json!([
            {
                "type": "function",
                "function": {"name": "lookup", "description": "Look up a value"}
            },
            {
                "type": "function",
                "namespace": {"name": "search", "description": "Search tools."},
                "function": {"name": "lookup", "description": "Look up a value"}
            },
            {
                "type": "function",
                "function": {"name": "lookup", "namespace": "files", "description": "Look up a value"}
            }
        ]))
        .expect("ns tools");
        let ns_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role": "system", "content": "system"},
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": "summary",
                "tool_calls": [
                    {"type": "function", "function": {"name": "lookup", "arguments": "{\"query\":\"value\",\"limit\":2}"}},
                    {"type": "function", "namespace": "search", "function": {"name": "lookup", "arguments": "{\"query\":\"value\",\"limit\":2}"}},
                    {"type": "function", "function": {"name": "lookup", "namespace": "files", "arguments": "{\"query\":\"value\",\"limit\":2}"}}
                ]
            }
        ]))
        .expect("ns msgs");
        let mut ns_opts = ChatTemplateOptions::chat();
        ns_opts.tools = Some(ns_tools.clone());
        let ns_prompt = tok.render_chat(&ns_msgs, &ns_opts).expect("ns render");
        for qname in ["lookup", "search::lookup", "files::lookup"] {
            assert!(ns_prompt.contains(&format!("\"name\":\"{qname}\"")));
            assert!(ns_prompt.contains(&format!("<｜DSML｜ invoke name=\"{qname}\">")));
        }
        assert!(ns_prompt.contains("\"Search tools.\\nLook up a value\""));
        let assistant_completion = ns_prompt.split(USER_TOKEN).nth(1).expect("after user turn");
        let parsed_ns = parse_tool_calls(ChatTemplateFormat::DeepSeekV41, assistant_completion);
        assert_eq!(
            parsed_ns
                .tool_calls
                .iter()
                .map(|c| (c.namespace.as_deref(), c.function.name.as_str()))
                .collect::<Vec<_>>(),
            vec![
                (None, "lookup"),
                (Some("search"), "lookup"),
                (Some("files"), "lookup")
            ]
        );

        let dt_msgs: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "user", "content": "q2"},
            {
                "role": "assistant",
                "thinking": "r2",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]
            },
            {"role": "tool", "tool_call_id": "c1", "content": "value"}
        ]))
        .expect("dt msgs");
        let think_opts = ChatTemplateOptions::thinking(None);
        let without_tools = tok.render_chat(&dt_msgs, &think_opts).expect("no tools");
        assert!(
            without_tools.contains("<｜User｜>q1<｜Assistant｜></think>a1<｜end▁of▁sentence｜>")
        );
        assert!(!without_tools.contains("r1"));
        assert!(without_tools.contains("<think>r2</think>"));
        assert!(without_tools.ends_with("<tool_result>value</tool_result><｜Assistant｜><think>"));

        let mut with_tools_opts = ChatTemplateOptions::thinking(None);
        with_tools_opts.tools = Some(ns_tools);
        let with_tools = tok
            .render_chat(&dt_msgs, &with_tools_opts)
            .expect("with tools");
        assert!(
            with_tools.contains("<think>r1</think>a1"),
            "tools present anywhere must disable drop_thinking per V4.1-1214"
        );
        assert!(with_tools.contains("<think>r2</think>"));

        // 8. If real checkpoint tokenizer is provided via XENGINE_TOKENIZER_MODEL_DIR, verify roundtrip decode parity.
        if let Some(real_dir) = model_dir() {
            let real_tok = Tokenizer::from_model_dir(&real_dir).expect("real tok");
            let real_gr = real_tok
                .encode_chat(&grounding_msgs, &chat_opts)
                .expect("real grounding");
            for gid in [129275u32, 129276, 129277, 129278] {
                assert_eq!(real_gr.token_ids.iter().filter(|&&id| id == gid).count(), 1);
            }
            assert!(!real_gr.token_ids.contains(&128821));
            assert!(real_gr.token_ids.contains(&128825));
            let roundtrip = real_tok
                .inner
                .decode(&real_gr.token_ids, false)
                .expect("decode roundtrip");
            assert_eq!(roundtrip, real_gr.prompt);
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn plain_segment_cache_preserves_exact_ids_and_evicts_bounded() {
        let mut cache = PlainSegmentCache::default();
        assert!(cache.get("hello world repeated segment").is_none());
        cache.insert("hello world repeated segment", Arc::from([1, 2, 3, 4]));
        assert_eq!(
            cache.get("hello world repeated segment").as_deref(),
            Some(&[1u32, 2, 3, 4][..])
        );
        // Duplicate insert must not duplicate FIFO entries or inflate byte accounting.
        let bytes_after_first = cache.total_bytes;
        cache.insert("hello world repeated segment", Arc::from([1, 2, 3, 4]));
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.order.len(), 1);
        assert_eq!(cache.total_bytes, bytes_after_first);

        for i in 0..(PLAIN_CACHE_MAX_ENTRIES + 16) {
            let key = format!("shared-system-segment-{i:04}");
            cache.insert(&key, Arc::from([i as u32, (i + 1) as u32]));
        }
        assert!(cache.entries.len() <= PLAIN_CACHE_MAX_ENTRIES);
        assert!(cache.total_bytes <= PLAIN_CACHE_MAX_TOTAL_BYTES);
        assert!(cache.get("hello world repeated segment").is_none());
        let newest = format!("shared-system-segment-{:04}", PLAIN_CACHE_MAX_ENTRIES + 15);
        assert_eq!(
            cache.get(&newest).as_deref(),
            Some(
                &[
                    (PLAIN_CACHE_MAX_ENTRIES + 15) as u32,
                    (PLAIN_CACHE_MAX_ENTRIES + 16) as u32
                ][..]
            )
        );
    }

    #[test]
    fn parallel_plain_split_gate_and_boundary_parity_match_sequential_exact() {
        // Populate full GPT-2/Qwen4 ByteLevel 256 single-byte alphabet + sample BPE merges.
        let mut vocab_tokens: Vec<String> = Vec::with_capacity(280);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        let mut cs: Vec<u32> = Vec::with_capacity(256);
        for b in 33u8..=126 {
            bs.push(b);
            cs.push(u32::from(b));
        }
        for b in 161u8..=172 {
            bs.push(b);
            cs.push(u32::from(b));
        }
        for b in 174u8..=255 {
            bs.push(b);
            cs.push(u32::from(b));
        }
        let mut n = 0u32;
        for b in 0u8..=255 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        for cp in cs {
            vocab_tokens.push(
                char::from_u32(cp)
                    .expect("valid byte-level char")
                    .to_string(),
            );
        }
        for extra in [
            "Ġo", "Ġoa", "Ġoak", "th", "the", "Ġth", "Ġthe", "in", "ing", "er", "re", "on", "an",
            "'s", "'t", "'re", "is", "Ġis", "ĠK", "ĠKE", "ĠKEY", "Ġc", "Ġco", "Ġcod", "Ġcode",
            "ĊĊ",
        ] {
            vocab_tokens.push(extra.to_owned());
        }
        let vocab: serde_json::Map<String, serde_json::Value> = vocab_tokens
            .iter()
            .enumerate()
            .map(|(id, tok)| (tok.clone(), serde_json::json!(id)))
            .collect();
        let merges: Vec<serde_json::Value> = [
            ("Ġ", "o"),
            ("Ġo", "a"),
            ("Ġoa", "k"),
            ("t", "h"),
            ("th", "e"),
            ("Ġ", "th"),
            ("Ġth", "e"),
            ("i", "n"),
            ("in", "g"),
            ("e", "r"),
            ("r", "e"),
            ("o", "n"),
            ("a", "n"),
            ("'", "s"),
            ("'", "t"),
            ("'", "re"),
            ("i", "s"),
            ("Ġ", "is"),
            ("Ġ", "K"),
            ("ĠK", "E"),
            ("ĠKE", "Y"),
            ("Ġ", "c"),
            ("Ġc", "o"),
            ("Ġco", "d"),
            ("Ġcod", "e"),
            ("Ċ", "Ċ"),
        ]
        .into_iter()
        .map(|(a, b)| serde_json::json!([a, b]))
        .collect();
        let qwen4_tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 248044, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": QWEN4_PARALLEL_SAFE_REGEXES[0]},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "trim_offsets": false,
                        "use_regex": false
                    }
                ]
            },
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": merges
            }
        });
        assert!(supports_parallel_plain_split_json(&qwen4_tok_json));

        let mut bad_prefix = qwen4_tok_json.clone();
        bad_prefix["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] =
            serde_json::json!(true);
        assert!(!supports_parallel_plain_split_json(&bad_prefix));

        let mut bad_norm = qwen4_tok_json.clone();
        bad_norm["normalizer"] = serde_json::json!({"type": "NFKC"});
        assert!(!supports_parallel_plain_split_json(&bad_norm));

        let mut bad_regex = qwen4_tok_json.clone();
        bad_regex["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
            serde_json::json!(r"\s+");
        assert!(!supports_parallel_plain_split_json(&bad_regex));

        let base =
            std::env::temp_dir().join(format!("xe_tok_parallel_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).expect("mkdir");
        std::fs::write(
            base.join("config.json"),
            r#"{"model_type": "qwen4_exp", "eos_token_id": 248044}"#,
        )
        .expect("write config");
        std::fs::write(
            base.join("tokenizer.json"),
            serde_json::to_vec(&qwen4_tok_json).expect("serialize tok"),
        )
        .expect("write tok");

        let tok = Tokenizer::from_model_dir(&base).expect("load tok");
        assert!(tok.supports_parallel_plain_split);
        let plain_ref = tok.plain_inner.as_ref().expect("plain_inner");

        // Build diverse >4 KiB corpora: repeated words, contractions, punctuation, newlines,
        // double newlines, CRLF, multi-space indentation, JSON, and non-ASCII NFC/NFD accents.
        let cases = [
            format!(
                "Reference archive. The secret verification code is KEY-A1B2C3D4. {}",
                " oak".repeat(2500)
            ),
            format!(
                "Line 1: don't, it's, we're, can't!   \n\nNext line (foo): [1, 2, 3]; cafe\u{0301}!\r\n{}",
                "Spec clause 42: preserve determinism, KV alignment, and top-10 routing.\n\n"
                    .repeat(180)
            ),
            format!(
                "{{\"key\": \"val\", \"items\": [1, 2, 3]}}   \n{}",
                "   indented   code   line\nfoo. bar! baz? qux: (ok) [yes] {no} don't stop.\n"
                    .repeat(160)
            ),
            // No safe split boundaries at all (single contiguous identifier) must stay exact.
            "a".repeat(9000),
        ];

        for (idx, text) in cases.iter().enumerate() {
            let expected = plain_ref
                .encode(text.as_str(), false)
                .expect("seq encode")
                .get_ids()
                .to_vec();
            let got = tok.encode_plain(text).expect("parallel encode_plain");
            assert_eq!(got, expected, "parity mismatch on case {idx}");
            // Second call exercises PlainSegmentCache hit path.
            let got_cached = tok.encode_plain(text).expect("cached encode_plain");
            assert_eq!(got_cached, expected, "cache parity mismatch on case {idx}");
            if idx < 3 {
                let ranges = split_parallel_plain_ranges(
                    text,
                    PARALLEL_PLAIN_MAX_CHUNKS,
                    PARALLEL_PLAIN_TARGET_CHUNK_BYTES,
                );
                assert!(
                    ranges.len() >= 2,
                    "case {idx} should split into multiple chunks, got {}",
                    ranges.len()
                );
            }
        }

        let prefix = "New chapter. Here is a long reference passage. ".repeat(6000);
        assert!(prefix.len() > PLAIN_CACHE_MAX_ENTRY_BYTES);
        let first = format!("{prefix}Question one?");
        let second = format!("{prefix}Another question with a different length?");
        let ranges = |text: &str| {
            split_parallel_plain_ranges(
                text,
                PARALLEL_PLAIN_MAX_CHUNKS,
                PARALLEL_PLAIN_TARGET_CHUNK_BYTES,
            )
        };
        let cuts = ranges(&first);
        assert_eq!(cuts[0], ranges(&second)[0]);
        tok.encode_plain(&first).expect("prime prefix");
        let chunk = &prefix[..cuts[0].1];
        let cached = || {
            tok.plain_segment_cache
                .read()
                .expect("cache")
                .get(chunk)
                .expect("cached chunk")
        };
        let before = cached();
        let expected = plain_ref
            .encode(second.as_str(), false)
            .expect("sequential");
        assert_eq!(
            tok.encode_plain(&second).expect("changed suffix"),
            expected.get_ids()
        );
        assert!(Arc::ptr_eq(&before, &cached()));

        // Regression test: crossing the 256 KiB (60K-token) boundary when appending a
        // slightly longer user question must preserve every prefix cut strictly before the tail.
        let prewarm_suffix = "Question 0: Briefly acknowledge receipt.";
        let query_suffix = "Question 1: Provide a concise structured analysis of item 1.";
        let unit = "Balancing memory bandwidth, KV cache capacity, and compute throughput.\n";
        let mut boundary_prefix = unit.repeat((256 * 1024) / unit.len());
        while boundary_prefix.len() + 1 + prewarm_suffix.len() > 256 * 1024 {
            boundary_prefix.truncate(boundary_prefix.len() - unit.len());
        }
        boundary_prefix
            .push_str(&"a".repeat(256 * 1024 - boundary_prefix.len() - 1 - prewarm_suffix.len()));
        boundary_prefix.push('\n');
        let prewarm_text = format!("{boundary_prefix}{prewarm_suffix}");
        let query_text = format!("{boundary_prefix}{query_suffix}");
        assert_eq!(prewarm_text.len(), 256 * 1024);
        assert!(query_text.len() > 256 * 1024);
        let pw_cuts = ranges(&prewarm_text);
        let q_cuts = ranges(&query_text);
        assert!(pw_cuts.len() >= 16);
        assert_eq!(
            &pw_cuts[..pw_cuts.len() - 1],
            &q_cuts[..pw_cuts.len() - 1],
            "all prefix chunks must remain identical across the 256 KiB boundary"
        );
        tok.encode_plain(&prewarm_text)
            .expect("prime 256 KiB prewarm");
        let mid_cut = pw_cuts[pw_cuts.len() / 2];
        let mid_slice = &prewarm_text[mid_cut.0..mid_cut.1];
        let cached_mid = tok
            .plain_segment_cache
            .read()
            .expect("cache")
            .get(mid_slice)
            .expect("cached mid chunk");
        let query_ids = tok.encode_plain(&query_text).expect("encode 256 KiB query");
        let expected_query = plain_ref
            .encode(query_text.as_str(), false)
            .expect("sequential 256 KiB query");
        assert_eq!(query_ids, expected_query.get_ids());
        let cached_mid_after = tok
            .plain_segment_cache
            .read()
            .expect("cache")
            .get(mid_slice)
            .expect("cached mid chunk after query");
        assert!(Arc::ptr_eq(&cached_mid, &cached_mid_after));

        let _ = std::fs::remove_dir_all(&base);
    }
}
