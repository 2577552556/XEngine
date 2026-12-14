// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Multimodal configuration probing, zero-dependency media payload decoding/sizing,
//! placeholder geometry calculation, and APC prefix-cache salting for `xengine`.
//!
//! Supports:
//! - Qwen4-35B-A3B (`qwen4_moe_vision`) and Qwen3.8-Flash-Next (`qwen4_exp`)
//!   images and multi-frame videos (`Qwen3-VL` vision tower + 3D mRoPE).
//! - DeepSeek-V4.1-Flash (`deepseek_v41_vision`) images (`DeepSeek-V4` ViT + aligner).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::{Result, TokenizerError};

/// Canonical DeepSeek-V4.1 image placeholder special token (`token_id = 129264`).
pub const DEEPSEEK_IMAGE_TOKEN: &str = "<｜deepseek_image｜>";
/// Canonical Qwen3-VL / Qwen4 vision delimiter and placeholder tokens.
pub const QWEN_VISION_START_TOKEN: &str = "<|vision_start|>";
pub const QWEN_VISION_END_TOKEN: &str = "<|vision_end|>";
pub const QWEN_IMAGE_PAD_TOKEN: &str = "<|image_pad|>";
pub const QWEN_VIDEO_PAD_TOKEN: &str = "<|video_pad|>";

/// Maximum raw media payload size per single image/frame (32 MiB).
pub const MAX_SINGLE_MEDIA_BYTES: usize = 32 * 1024 * 1024;
/// Maximum number of images/videos per chat request.
pub const MAX_MULTIMODAL_ITEMS_PER_REQUEST: usize = 64;
/// Maximum number of frames in a single video item.
pub const MAX_VIDEO_FRAMES_PER_ITEM: usize = 128;

/// Vision architecture family probed from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionArchitecture {
    Qwen4Vl,
    DeepSeekV41,
}

/// Model-level multimodal capabilities & image/video processor geometry probed from `config.json`
/// and optional `preprocessor_config.json` / `video_preprocessor_config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultimodalConfig {
    pub architecture: VisionArchitecture,
    pub vision_model_type: String,
    pub language_model_only: bool,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    pub temporal_patch_size: u32,
    pub downsample_ratio: u32,
    pub max_image_tokens: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub video_min_pixels: u64,
    pub video_max_pixels: u64,
    pub max_wh_ratio: Option<f64>,
    pub default_video_fps: f64,
}

impl MultimodalConfig {
    /// Returns `true` when the checkpoint has a live vision tower accepting image inputs.
    pub fn supports_images(&self) -> bool {
        !self.language_model_only && self.image_token_id.is_some()
    }

    /// Returns `true` when the checkpoint accepts video inputs (`video_token_id` present).
    pub fn supports_videos(&self) -> bool {
        !self.language_model_only
            && self.architecture == VisionArchitecture::Qwen4Vl
            && self.video_token_id.is_some()
    }

    /// Probe `config.json` and optional preprocessor configs in `model_dir`.
    pub fn from_model_dir(
        model_dir: &Path,
        token_to_id: impl Fn(&str) -> Option<u32>,
    ) -> Option<Self> {
        let cfg_raw = std::fs::read_to_string(model_dir.join("config.json")).ok()?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_raw).ok()?;
        let preproc: Option<serde_json::Value> =
            std::fs::read_to_string(model_dir.join("preprocessor_config.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        let video_preproc: Option<serde_json::Value> =
            std::fs::read_to_string(model_dir.join("video_preprocessor_config.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
        Self::from_json_values(&cfg, preproc.as_ref(), video_preproc.as_ref(), token_to_id)
    }

    /// Parse [`MultimodalConfig`] from parsed JSON config objects (used by both disk loading and tests).
    pub fn from_json_values(
        cfg: &serde_json::Value,
        preproc: Option<&serde_json::Value>,
        video_preproc: Option<&serde_json::Value>,
        token_to_id: impl Fn(&str) -> Option<u32>,
    ) -> Option<Self> {
        let vision = cfg
            .get("vision_config")
            .and_then(serde_json::Value::as_object)?;
        let language_model_only = cfg
            .get("language_model_only")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let top_model_type = cfg
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        let vision_model_type = vision
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("")
            .to_owned();

        let architecture =
            if vision_model_type == "deepseek_v41_vision" || top_model_type == "deepseek_v41" {
                VisionArchitecture::DeepSeekV41
            } else if matches!(
                vision_model_type.as_str(),
                "qwen4_moe_vision"
                    | "qwen4_exp_vision"
                    | "qwen4_vision"
                    | "qwen3_vl"
                    | "qwen3_5"
                    | "qwen3_5_vision"
            ) || matches!(
                top_model_type,
                "qwen4_moe" | "qwen4_exp" | "qwen4" | "qwen3_5_moe" | "qwen3_5"
            ) {
                VisionArchitecture::Qwen4Vl
            } else {
                return None;
            };

        let json_u32 = |obj: &serde_json::Value, key: &str| -> Option<u32> {
            obj.get(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        };
        let vision_u32 = |key: &str| -> Option<u32> {
            vision
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        };
        let vision_u64 =
            |key: &str| -> Option<u64> { vision.get(key).and_then(serde_json::Value::as_u64) };

        let (image_token_id, video_token_id, vision_start_token_id, vision_end_token_id) =
            match architecture {
                VisionArchitecture::DeepSeekV41 => (
                    json_u32(cfg, "image_token_id")
                        .or_else(|| token_to_id(DEEPSEEK_IMAGE_TOKEN))
                        .or(Some(129_264)),
                    None,
                    None,
                    None,
                ),
                VisionArchitecture::Qwen4Vl => (
                    json_u32(cfg, "image_token_id").or_else(|| token_to_id(QWEN_IMAGE_PAD_TOKEN)),
                    json_u32(cfg, "video_token_id").or_else(|| token_to_id(QWEN_VIDEO_PAD_TOKEN)),
                    json_u32(cfg, "vision_start_token_id")
                        .or_else(|| token_to_id(QWEN_VISION_START_TOKEN)),
                    json_u32(cfg, "vision_end_token_id")
                        .or_else(|| token_to_id(QWEN_VISION_END_TOKEN)),
                ),
            };

        let preproc_u64 = |doc: Option<&serde_json::Value>, key: &str| -> Option<u64> {
            doc.and_then(|d| d.get(key))
                .and_then(serde_json::Value::as_u64)
        };
        let preproc_size_u64 = |doc: Option<&serde_json::Value>, key: &str| -> Option<u64> {
            doc.and_then(|d| d.get("size"))
                .and_then(|s| s.get(key))
                .and_then(serde_json::Value::as_u64)
        };

        let patch_size = vision_u32("patch_size").unwrap_or(match architecture {
            VisionArchitecture::DeepSeekV41 => 14,
            VisionArchitecture::Qwen4Vl => 16,
        });
        let spatial_merge_size = vision_u32("spatial_merge_size").unwrap_or(2);
        let temporal_patch_size = vision_u32("temporal_patch_size").unwrap_or(2);
        let downsample_ratio = vision_u32("downsample_ratio").unwrap_or(3);
        let max_image_tokens = vision_u32("max_image_tokens").unwrap_or(1024);
        let max_wh_ratio = vision
            .get("max_wh_ratio")
            .and_then(serde_json::Value::as_f64);

        let min_pixels = match architecture {
            VisionArchitecture::DeepSeekV41 => vision_u64("min_pixels").unwrap_or(295_936),
            VisionArchitecture::Qwen4Vl => preproc_size_u64(preproc, "shortest_edge")
                .or_else(|| preproc_u64(preproc, "min_pixels"))
                .unwrap_or(65_536),
        };
        let max_pixels = preproc_size_u64(preproc, "longest_edge")
            .or_else(|| preproc_u64(preproc, "max_pixels"))
            .unwrap_or(16_777_216);

        let video_min_pixels = preproc_size_u64(video_preproc, "shortest_edge")
            .or_else(|| preproc_u64(video_preproc, "min_pixels"))
            .unwrap_or(min_pixels);
        let video_max_pixels = preproc_size_u64(video_preproc, "longest_edge")
            .or_else(|| preproc_u64(video_preproc, "max_pixels"))
            .unwrap_or(max_pixels);
        let default_video_fps = video_preproc
            .and_then(|d| d.get("fps"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(2.0);

        Some(Self {
            architecture,
            vision_model_type,
            language_model_only,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
            patch_size,
            spatial_merge_size,
            temporal_patch_size,
            downsample_ratio,
            max_image_tokens,
            min_pixels,
            max_pixels,
            video_min_pixels,
            video_max_pixels,
            max_wh_ratio,
            default_video_fps,
        })
    }
}

/// Media modality of one staged multimodal item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaModality {
    Image,
    Video,
}

/// Decoded image/video item ready for prompt expansion and worker vision encoding.
#[derive(Debug, Clone, PartialEq)]
pub struct StagedMediaItem {
    pub modality: MediaModality,
    /// Deterministic 64-bit content hash over raw media bytes (for APC prefix salting).
    pub content_hash: u64,
    /// Raw encoded image bytes (1 entry for image, `N` frame buffers for video).
    pub frame_bytes: Vec<Vec<u8>>,
    /// Original pixel dimensions `(width, height)` of the image or video frames.
    pub width: u32,
    pub height: u32,
    /// Prompt token offset where the media placeholder tokens begin (excluding `<|vision_start|>`
    /// for Qwen4 images; start of the entire video span for Qwen4 videos).
    pub token_offset: usize,
    /// Total number of media embedding tokens produced by the vision tower for this item.
    pub num_vision_tokens: usize,
    /// Token span `[start, end)` in `prompt_tokens` covered by this item (including timestamps
    /// / delimiters for Qwen4 videos, used for APC cache salting).
    pub span_start: usize,
    pub span_end: usize,
    /// Vision grid `[t, h, w]` for Qwen4/Qwen3.8 (`[1, vit_h, vit_w]` for DeepSeek-V4.1).
    pub grid_thw: [u32; 3],
    /// Post-merge LLM grid `[llm_h, llm_w]`.
    pub llm_grid_hw: [u32; 2],
    /// Frame timestamps in seconds for video items (empty for images).
    pub timestamps: Vec<f64>,
    /// Exact prompt token offsets of each temporal frame's `<|video_pad|>` run (empty for images).
    pub frame_token_offsets: Vec<usize>,
}

/// Complete multimodal metadata attached to one encoded chat prompt.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MultimodalPromptData {
    pub items: Vec<StagedMediaItem>,
    /// Qwen4/Qwen3.8 3D mRoPE decode position delta (`max_mrope_pos + 1 - prompt_len`).
    /// Always `0` for text-only and DeepSeek-V4.1 prompts.
    pub mrope_position_delta: i32,
}

impl MultimodalPromptData {
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Deterministic SplitMix64 mixer.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Deterministic 64-bit FNV-1a content hash over raw media frame buffers.
pub fn hash_media_frames(modality: MediaModality, frames: &[Vec<u8>]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let prime: u64 = 0x0000_0100_0000_01B3;
    let tag = match modality {
        MediaModality::Image => 0x49u8,
        MediaModality::Video => 0x56u8,
    };
    h ^= u64::from(tag);
    h = h.wrapping_mul(prime);
    for frame in frames {
        for &b in &(frame.len() as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(prime);
        }
        for &b in frame {
            h ^= u64::from(b);
            h = h.wrapping_mul(prime);
        }
    }
    splitmix64(h)
}

/// Build APC prefix-cache key tokens that salt every multimodal placeholder span with
/// deterministic negative values (`< 0`), guaranteeing:
/// 1. Zero collision with any real vocabulary token ID (`>= 0`).
/// 2. Zero collision between distinct images/videos of identical token length.
/// 3. 100% prefix cache hit when the exact same image/video is reused across turns.
pub fn build_cache_key_tokens(prompt_tokens: &[u32], mm: &MultimodalPromptData) -> Vec<i32> {
    let mut keys: Vec<i32> = prompt_tokens.iter().map(|&id| id as i32).collect();
    for item in &mm.items {
        let end = item.span_end.min(keys.len());
        let start = item.span_start.min(end);
        for (rel, slot) in keys[start..end].iter_mut().enumerate() {
            let mixed = splitmix64(
                item.content_hash
                    ^ (rel as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (*slot as u64),
            );
            *slot = -(1 + ((mixed & 0x3FFF_FFFF) as i32));
        }
    }
    keys
}

/// Pure-Rust RFC 4648 standard/URL-safe base64 decoder ignoring ASCII whitespace.
pub fn decode_base64(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() / 4).saturating_mul(3));
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    let mut pad_seen = false;

    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad_seen = true;
            continue;
        }
        if pad_seen {
            return Err(TokenizerError::Invalid(
                "invalid base64 payload: non-padding bytes after `=`".to_owned(),
            ));
        }
        let val: u32 = match b {
            b'A'..=b'Z' => u32::from(b - b'A'),
            b'a'..=b'z' => u32::from(b - b'a') + 26,
            b'0'..=b'9' => u32::from(b - b'0') + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => {
                return Err(TokenizerError::Invalid(format!(
                    "invalid base64 byte 0x{b:02x} in media data URL"
                )));
            }
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
        if out.len() > MAX_SINGLE_MEDIA_BYTES {
            return Err(TokenizerError::Invalid(format!(
                "decoded media payload exceeds limit of {} bytes",
                MAX_SINGLE_MEDIA_BYTES
            )));
        }
    }
    Ok(out)
}

/// Resolve an image URL (`data:image/...;base64,...` or `file://...`) into raw encoded image bytes.
pub fn decode_media_url(url: &str) -> Result<Vec<u8>> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(TokenizerError::Invalid(
            "media URL must not be empty".to_owned(),
        ));
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((header, payload)) = rest.split_once(',') else {
            return Err(TokenizerError::Invalid(
                "malformed data URL: missing `,` separator".to_owned(),
            ));
        };
        if !header
            .split(';')
            .any(|seg| seg.trim().eq_ignore_ascii_case("base64"))
        {
            return Err(TokenizerError::Invalid(
                "only base64-encoded data URLs are supported (`data:image/...;base64,...`)"
                    .to_owned(),
            ));
        }
        let bytes = decode_base64(payload)?;
        if bytes.is_empty() {
            return Err(TokenizerError::Invalid(
                "decoded base64 media payload is empty".to_owned(),
            ));
        }
        return Ok(bytes);
    }
    if let Some(path_str) = trimmed.strip_prefix("file://") {
        let meta = std::fs::metadata(path_str).map_err(|err| {
            TokenizerError::Invalid(format!("failed to access media file `{path_str}`: {err}"))
        })?;
        if meta.len() as usize > MAX_SINGLE_MEDIA_BYTES {
            return Err(TokenizerError::Invalid(format!(
                "media file `{path_str}` exceeds limit of {} bytes",
                MAX_SINGLE_MEDIA_BYTES
            )));
        }
        let bytes = std::fs::read(path_str).map_err(|err| {
            TokenizerError::Invalid(format!("failed to read media file `{path_str}`: {err}"))
        })?;
        if bytes.is_empty() {
            return Err(TokenizerError::Invalid(format!(
                "media file `{path_str}` is empty"
            )));
        }
        return Ok(bytes);
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err(TokenizerError::Unsupported(
            "remote HTTP(S) media URLs are disabled in offline serving; pass a `data:image/...;base64,...` URL"
                .to_owned(),
        ));
    }
    Err(TokenizerError::Invalid(format!(
        "unsupported media URL scheme (expected `data:...;base64,...` or `file://...`): `{}`",
        &trimmed[..trimmed.len().min(32)]
    )))
}

/// Extract `(width, height)` directly from PNG, JPEG, GIF, BMP, or WebP headers without external crates.
pub fn probe_image_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    // PNG: 8-byte signature + IHDR chunk (width u32 BE at 16..20, height u32 BE at 20..24)
    if bytes.len() >= 24 && bytes[0..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        if w > 0 && h > 0 {
            return Ok((w, h));
        }
    }
    // GIF87a / GIF89a: width u16 LE at 6..8, height u16 LE at 8..10
    if bytes.len() >= 10 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        let w = u32::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let h = u32::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        if w > 0 && h > 0 {
            return Ok((w, h));
        }
    }
    // BMP: 'BM' + BITMAPINFOHEADER width i32 LE at 18..22, height i32 LE at 22..26
    if bytes.len() >= 26 && &bytes[0..2] == b"BM" {
        let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]).unsigned_abs();
        let h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]).unsigned_abs();
        if w > 0 && h > 0 {
            return Ok((w, h));
        }
    }
    // WebP: RIFF....WEBP + VP8 / VP8L / VP8X
    if bytes.len() >= 30 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        let chunk = &bytes[12..16];
        if chunk == b"VP8X" && bytes.len() >= 30 {
            let w = 1
                + (u32::from(bytes[24])
                    | (u32::from(bytes[25]) << 8)
                    | (u32::from(bytes[26]) << 16));
            let h = 1
                + (u32::from(bytes[27])
                    | (u32::from(bytes[28]) << 8)
                    | (u32::from(bytes[29]) << 16));
            if w > 0 && h > 0 {
                return Ok((w, h));
            }
        } else if chunk == b"VP8L" && bytes.len() >= 25 && bytes[20] == 0x2F {
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let w = (bits & 0x3FFF) + 1;
            let h = ((bits >> 14) & 0x3FFF) + 1;
            if w > 0 && h > 0 {
                return Ok((w, h));
            }
        } else if chunk == b"VP8 "
            && bytes.len() >= 30
            && bytes[23] == 0x9D
            && bytes[24] == 0x01
            && bytes[25] == 0x2A
        {
            let w = u32::from(u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF);
            let h = u32::from(u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF);
            if w > 0 && h > 0 {
                return Ok((w, h));
            }
        }
    }
    // JPEG: SOI (0xFF 0xD8), scan markers until SOF0..SOF3/SOF5..SOF7/SOF9..SOF11/SOF13..SOF15
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        let mut i = 2usize;
        while i + 1 < bytes.len() {
            if bytes[i] != 0xFF {
                i += 1;
                continue;
            }
            while i < bytes.len() && bytes[i] == 0xFF {
                i += 1;
            }
            if i >= bytes.len() {
                break;
            }
            let marker = bytes[i];
            i += 1;
            if marker == 0xD9 || marker == 0xDA {
                break;
            }
            if matches!(marker, 0x01 | 0xD0..=0xD7) {
                continue;
            }
            if i + 2 > bytes.len() {
                break;
            }
            let seg_len = usize::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
            if seg_len < 2 || i + seg_len > bytes.len() {
                break;
            }
            let is_sof = matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            );
            if is_sof && seg_len >= 7 {
                let h = u32::from(u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]));
                let w = u32::from(u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]));
                if w > 0 && h > 0 {
                    return Ok((w, h));
                }
            }
            i += seg_len;
        }
    }
    Err(TokenizerError::Invalid(
        "unrecognized or corrupt image header (supported formats: PNG, JPEG, WebP, GIF, BMP)"
            .to_owned(),
    ))
}

/// Exact Qwen3-VL / Qwen4 `smart_resize` matching `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`.
pub fn qwen_smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(TokenizerError::Invalid(
            "image dimensions and patch factor must be positive".to_owned(),
        ));
    }
    let h_f = f64::from(height);
    let w_f = f64::from(width);
    let factor_f = f64::from(factor);
    let max_dim = h_f.max(w_f);
    let min_dim = h_f.min(w_f);
    if max_dim / min_dim > 200.0 {
        return Err(TokenizerError::Invalid(format!(
            "image aspect ratio {:.2} exceeds Qwen3-VL limit of 200",
            max_dim / min_dim
        )));
    }
    let mut h_bar = ((h_f / factor_f).round_ties_even() as u64).max(1) * u64::from(factor);
    let mut w_bar = ((w_f / factor_f).round_ties_even() as u64).max(1) * u64::from(factor);
    if h_bar.saturating_mul(w_bar) > max_pixels {
        let beta = ((h_f * w_f) / (max_pixels as f64)).sqrt();
        h_bar = (((h_f / beta / factor_f).floor() as u64).max(1)) * u64::from(factor);
        w_bar = (((w_f / beta / factor_f).floor() as u64).max(1)) * u64::from(factor);
    } else if h_bar.saturating_mul(w_bar) < min_pixels {
        let beta = ((min_pixels as f64) / (h_f * w_f)).sqrt();
        h_bar = ((h_f * beta / factor_f).ceil() as u64).max(1) * u64::from(factor);
        w_bar = ((w_f * beta / factor_f).ceil() as u64).max(1) * u64::from(factor);
    }
    Ok((h_bar as u32, w_bar as u32))
}

/// Exact DeepSeek-V4.1 `load_image` geometry (`n_vit_h`, `n_vit_w`, `n_llm_h`, `n_llm_w`, `num_tokens`),
/// bit-matching `vllm/models/deepseek_v41/common/mm_preprocess.py`.
pub fn deepseek_v41_image_geometry(
    width: u32,
    height: u32,
    cfg: &MultimodalConfig,
) -> Result<(u32, u32, u32, u32, usize)> {
    if width == 0 || height == 0 {
        return Err(TokenizerError::Invalid(
            "image dimensions must be positive".to_owned(),
        ));
    }
    let p = f64::from(cfg.patch_size.max(1));
    let max_n_token = cfg.max_image_tokens.max(4) as usize;
    let min_pixels = cfg.min_pixels as f64;

    let mut w = f64::from(width);
    let mut h = f64::from(height);
    if let Some(max_wh) = cfg.max_wh_ratio
        && w > h * max_wh
    {
        w = h * max_wh;
    }
    if w * h > 0.0 && w * h < min_pixels {
        let ratio = (min_pixels / (w * h)).sqrt();
        w = (w * ratio).floor();
        h = (h * ratio).floor();
    }
    let mut best_w = ((w / p).ceil() as u32).max(1) * cfg.patch_size;
    let mut best_h = ((h / p).ceil() as u32).max(1) * cfg.patch_size;

    let llm_grid = |bh: u32, bw: u32| -> (u32, u32) {
        let vh = bh / cfg.patch_size;
        let vw = bw / cfg.patch_size;
        (
            vh.div_ceil(cfg.downsample_ratio),
            vw.div_ceil(cfg.downsample_ratio),
        )
    };
    let num_tokens = |lh: u32, lw: u32| -> usize { (lh as usize) * (lw as usize + 1) + 2 };

    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_h, best_w);
    if num_tokens(n_llm_h, n_llm_w) > max_n_token {
        let r = h / w;
        let max_w_float = (((max_n_token - 2) as f64) / r + 0.25).sqrt() - 0.5;
        let max_h_float = max_w_float * r;
        let cell = cfg.patch_size * cfg.downsample_ratio;
        let (rh, rw) = if max_w_float < 1.0 {
            ((((max_n_token - 2) / 2) as u32).max(1) * cell, cell)
        } else if max_h_float < 1.0 {
            (cell, ((max_n_token - 3) as u32).max(1) * cell)
        } else {
            let beta = (max_w_float.floor() * f64::from(cell) / w)
                .min(max_h_float.floor() * f64::from(cell) / h);
            let rh = (((h * beta / p).floor() as u32).max(1)) * cfg.patch_size;
            let rw = (((w * beta / p).floor() as u32).max(1)) * cfg.patch_size;
            (rh, rw)
        };
        best_h = rh;
        best_w = rw;
        let (lh, lw) = llm_grid(best_h, best_w);
        n_llm_h = lh;
        n_llm_w = lw;
    }
    let n_vit_h = best_h / cfg.patch_size;
    let n_vit_w = best_w / cfg.patch_size;
    let total = num_tokens(n_llm_h, n_llm_w);
    Ok((n_vit_h, n_vit_w, n_llm_h, n_llm_w, total))
}

/// Compute image grid & token count for either Qwen4-VL or DeepSeek-V4.1.
pub fn compute_image_layout(
    width: u32,
    height: u32,
    cfg: &MultimodalConfig,
) -> Result<([u32; 3], [u32; 2], usize)> {
    match cfg.architecture {
        VisionArchitecture::DeepSeekV41 => {
            let (vh, vw, lh, lw, total) = deepseek_v41_image_geometry(width, height, cfg)?;
            Ok(([1, vh, vw], [lh, lw], total))
        }
        VisionArchitecture::Qwen4Vl => {
            let factor = cfg.patch_size * cfg.spatial_merge_size;
            let (rh, rw) =
                qwen_smart_resize(height, width, factor, cfg.min_pixels, cfg.max_pixels)?;
            let gh = rh / cfg.patch_size;
            let gw = rw / cfg.patch_size;
            let lh = gh / cfg.spatial_merge_size;
            let lw = gw / cfg.spatial_merge_size;
            Ok(([1, gh, gw], [lh, lw], (lh as usize) * (lw as usize)))
        }
    }
}

/// Compute Qwen4/Qwen3.8 video grid, per-frame token count, and timestamps for `num_frames` frames.
pub fn compute_qwen_video_layout(
    num_frames: usize,
    width: u32,
    height: u32,
    fps: f64,
    cfg: &MultimodalConfig,
) -> Result<([u32; 3], [u32; 2], Vec<f64>)> {
    if num_frames == 0 || num_frames > MAX_VIDEO_FRAMES_PER_ITEM {
        return Err(TokenizerError::Invalid(format!(
            "video must contain between 1 and {MAX_VIDEO_FRAMES_PER_ITEM} frames, got {num_frames}"
        )));
    }
    let tp = cfg.temporal_patch_size.max(1) as usize;
    let padded_frames = num_frames.div_ceil(tp) * tp;
    let grid_t = (padded_frames / tp) as u32;
    let factor = cfg.patch_size * cfg.spatial_merge_size;
    let per_t_min = cfg
        .video_min_pixels
        .div_ceil(u64::from(grid_t))
        .max(u64::from(factor * factor));
    let per_t_max = (cfg.video_max_pixels / u64::from(grid_t)).max(per_t_min);
    let (rh, rw) = qwen_smart_resize(height, width, factor, per_t_min, per_t_max)?;
    let gh = rh / cfg.patch_size;
    let gw = rw / cfg.patch_size;
    let lh = gh / cfg.spatial_merge_size;
    let lw = gw / cfg.spatial_merge_size;
    let eff_fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        cfg.default_video_fps
    };
    let mut timestamps = Vec::with_capacity(grid_t as usize);
    for t in 0..grid_t {
        let frame_mid = (f64::from(t) * (tp as f64) + 0.5 * (tp as f64 - 1.0)) / eff_fps;
        timestamps.push((frame_mid * 10.0).round() / 10.0);
    }
    Ok(([grid_t, gh, gw], [lh, lw], timestamps))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid PNG header with the given `(width, height)`.
    pub fn make_dummy_png_bytes(width: u32, height: u32) -> Vec<u8> {
        let mut buf = Vec::with_capacity(32);
        buf.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        buf.extend_from_slice(&13u32.to_be_bytes());
        buf.extend_from_slice(b"IHDR");
        buf.extend_from_slice(&width.to_be_bytes());
        buf.extend_from_slice(&height.to_be_bytes());
        buf.extend_from_slice(&[8, 2, 0, 0, 0]);
        buf
    }

    #[test]
    fn base64_and_png_dimension_probe_round_trip() {
        let png = make_dummy_png_bytes(320, 240);
        assert_eq!(probe_image_dimensions(&png).expect("png dims"), (320, 240));
        // Simple base64 check for "hello" -> "aGVsbG8="
        assert_eq!(decode_base64("aGVsbG8=").expect("b64"), b"hello");
        assert_eq!(decode_base64("aGVs\nbG8=").expect("b64 ws"), b"hello");
    }

    #[test]
    fn qwen4_and_deepseek_image_layouts_match_reference_math() {
        let qwen_cfg = MultimodalConfig::from_json_values(
            &serde_json::json!({
                "model_type": "qwen4_moe",
                "language_model_only": false,
                "image_token_id": 248056,
                "video_token_id": 248057,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "vision_config": {
                    "model_type": "qwen4_moe_vision",
                    "depth": 27,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2
                }
            }),
            None,
            None,
            |_| None,
        )
        .expect("qwen4 mm config");
        assert!(qwen_cfg.supports_images());
        assert!(qwen_cfg.supports_videos());
        let (thw, lhw, n_tok) = compute_image_layout(448, 448, &qwen_cfg).expect("qwen4 layout");
        assert_eq!(thw, [1, 28, 28]);
        assert_eq!(lhw, [14, 14]);
        assert_eq!(n_tok, 196);

        let ds_cfg = MultimodalConfig::from_json_values(
            &serde_json::json!({
                "model_type": "deepseek_v41",
                "vision_config": {
                    "model_type": "deepseek_v41_vision",
                    "num_hidden_layers": 32,
                    "patch_size": 14,
                    "downsample_ratio": 3,
                    "max_image_tokens": 1024,
                    "min_pixels": 295936
                }
            }),
            None,
            None,
            |tok| (tok == DEEPSEEK_IMAGE_TOKEN).then_some(129_264),
        )
        .expect("ds41 mm config");
        assert!(ds_cfg.supports_images());
        assert!(!ds_cfg.supports_videos());
        // 588 x 588 -> 42 x 42 patches -> 14 x 14 llm grid -> 14 * 15 + 2 = 212 tokens
        let (thw, lhw, n_tok) = compute_image_layout(588, 588, &ds_cfg).expect("ds41 layout");
        assert_eq!(thw, [1, 42, 42]);
        assert_eq!(lhw, [14, 14]);
        assert_eq!(n_tok, 212);
    }

    #[test]
    fn cache_key_tokens_distinguish_different_images_and_match_identical_images() {
        let prompt = vec![10u32, 248053, 248056, 248056, 248054, 11];
        let mk = |hash: u64| MultimodalPromptData {
            items: vec![StagedMediaItem {
                modality: MediaModality::Image,
                content_hash: hash,
                frame_bytes: vec![],
                width: 64,
                height: 64,
                token_offset: 2,
                num_vision_tokens: 2,
                span_start: 1,
                span_end: 5,
                grid_thw: [1, 4, 4],
                llm_grid_hw: [2, 2],
                timestamps: vec![],
                frame_token_offsets: vec![],
            }],
            mrope_position_delta: -2,
        };
        let k1 = build_cache_key_tokens(&prompt, &mk(111));
        let k1_again = build_cache_key_tokens(&prompt, &mk(111));
        let k2 = build_cache_key_tokens(&prompt, &mk(222));
        assert_eq!(k1, k1_again);
        assert_ne!(k1, k2);
        assert_eq!(k1[0], 10);
        assert_eq!(k1[5], 11);
        assert!(k1[1..5].iter().all(|&v| v < 0));
    }
}
