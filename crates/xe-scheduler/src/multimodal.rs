// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! RAII-managed `/dev/shm` multimodal payload staging for `StepOpcode::EncodeMultimodal`.
//!
//! Binary file format (`ZSMM0001`):
//! - `[0..8]`: ASCII magic `"ZSMM0001"`
//! - `[8..12]`: little-endian `u32` UTF-8 JSON header byte length `L`
//! - `[12..12+L]`: UTF-8 JSON manifest describing architecture, prompt length, mRoPE delta,
//!   and per-item grid/token ranges + raw frame byte lengths
//! - `[12+L..]`: raw encoded image/frame bytes concatenated in item/frame order

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use xe_wire::MM_MANIFEST_PATH_BYTES;

use crate::coordinator::{EngineError, Result};

const MM_BINARY_MAGIC: &[u8; 8] = b"ZSMM0001";
static MM_STAGING_SEQ: AtomicU64 = AtomicU64::new(1);

/// One image or video item serialized into a staged multimodal manifest.
#[derive(Debug, Clone)]
pub struct StagedMmItemSpec {
    pub modality: &'static str,
    pub content_hash: u64,
    pub token_offset: usize,
    pub num_vision_tokens: usize,
    pub span_start: usize,
    pub span_end: usize,
    pub grid_thw: [u32; 3],
    pub llm_grid_hw: [u32; 2],
    pub timestamps: Vec<f64>,
    pub frame_token_offsets: Vec<usize>,
    pub frame_bytes: Vec<Vec<u8>>,
}

/// Complete multimodal prompt specification written to a shared staging file.
#[derive(Debug, Clone)]
pub struct StagedMmManifestSpec {
    pub architecture: &'static str,
    pub prompt_len: usize,
    pub mrope_position_delta: i32,
    pub items: Vec<StagedMmItemSpec>,
}

/// RAII handle that unlinks the staged multimodal payload file on `Drop`.
#[derive(Debug)]
struct MmPayloadFileGuard {
    path: PathBuf,
}

impl Drop for MmPayloadFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Scheduler-owned multimodal request metadata backed by an RAII-guarded shared staging file.
#[derive(Debug, Clone)]
pub struct MultimodalRequestPayload {
    guard: Arc<MmPayloadFileGuard>,
    manifest_path_utf8: String,
    max_span_end: usize,
    mrope_position_delta: i32,
}

impl MultimodalRequestPayload {
    pub fn manifest_path(&self) -> &Path {
        &self.guard.path
    }

    pub fn manifest_path_str(&self) -> &str {
        &self.manifest_path_utf8
    }

    /// Exclusive prompt token index past the last multimodal item.
    pub fn max_span_end(&self) -> usize {
        self.max_span_end
    }

    /// Qwen4/Qwen3.8 3D mRoPE decode position delta (`0` for DeepSeek-V4.1).
    pub fn mrope_position_delta(&self) -> i32 {
        self.mrope_position_delta
    }

    /// Whether the worker must receive `StepOpcode::EncodeMultimodal` given `cached_prefix_tokens`.
    pub fn needs_worker_dispatch(&self, cached_prefix_tokens: usize) -> bool {
        self.max_span_end > cached_prefix_tokens || self.mrope_position_delta != 0
    }
}

fn staging_directory() -> PathBuf {
    let dev_shm = Path::new("/dev/shm");
    if dev_shm.is_dir() {
        dev_shm.to_path_buf()
    } else {
        std::env::temp_dir()
    }
}

fn render_manifest_json(spec: &StagedMmManifestSpec) -> String {
    let mut out = String::with_capacity(256 + spec.items.len() * 192);
    let _ = write!(
        out,
        "{{\"architecture\":\"{}\",\"prompt_len\":{},\"mrope_position_delta\":{},\"items\":[",
        spec.architecture, spec.prompt_len, spec.mrope_position_delta
    );
    for (idx, item) in spec.items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"modality\":\"{}\",\"content_hash\":{},\"token_offset\":{},\"num_vision_tokens\":{},\"span_start\":{},\"span_end\":{},\"grid_thw\":[{},{},{}],\"llm_grid_hw\":[{},{}],\"timestamps\":[",
            item.modality,
            item.content_hash,
            item.token_offset,
            item.num_vision_tokens,
            item.span_start,
            item.span_end,
            item.grid_thw[0],
            item.grid_thw[1],
            item.grid_thw[2],
            item.llm_grid_hw[0],
            item.llm_grid_hw[1],
        );
        for (t_idx, ts) in item.timestamps.iter().enumerate() {
            if t_idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "{ts:.3}");
        }
        out.push_str("],\"frame_token_offsets\":[");
        for (o_idx, &off) in item.frame_token_offsets.iter().enumerate() {
            if o_idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "{off}");
        }
        out.push_str("],\"frame_byte_lengths\":[");
        for (f_idx, frame) in item.frame_bytes.iter().enumerate() {
            if f_idx > 0 {
                out.push(',');
            }
            let _ = write!(out, "{}", frame.len());
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

/// Write a `ZSMM0001` staged multimodal binary file into `/dev/shm` (or temp dir) and return
/// an RAII [`MultimodalRequestPayload`] handle.
pub fn stage_multimodal_payload(spec: &StagedMmManifestSpec) -> Result<MultimodalRequestPayload> {
    if spec.items.is_empty() {
        return Err(EngineError::Protocol(
            "cannot stage an empty multimodal manifest".to_owned(),
        ));
    }
    let json_header = render_manifest_json(spec);
    let header_bytes = json_header.as_bytes();
    let header_len = u32::try_from(header_bytes.len()).map_err(|_| {
        EngineError::Protocol("multimodal manifest JSON header exceeds u32::MAX".to_owned())
    })?;

    let pid = std::process::id();
    let seq = MM_STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = staging_directory().join(format!("xengine_mm_{pid}_{seq}.bin"));
    let path_utf8 = path
        .to_str()
        .ok_or_else(|| {
            EngineError::Protocol("multimodal staging path is not valid UTF-8".to_owned())
        })?
        .to_owned();
    if path_utf8.len() > MM_MANIFEST_PATH_BYTES {
        return Err(EngineError::Protocol(format!(
            "multimodal staging path length {} exceeds SHM limit {}",
            path_utf8.len(),
            MM_MANIFEST_PATH_BYTES
        )));
    }

    let guard = Arc::new(MmPayloadFileGuard { path: path.clone() });
    let mut file = File::create(&path)?;
    file.write_all(MM_BINARY_MAGIC)?;
    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(header_bytes)?;
    for item in &spec.items {
        for frame in &item.frame_bytes {
            file.write_all(frame)?;
        }
    }
    file.flush()?;

    let max_span_end = spec
        .items
        .iter()
        .map(|item| item.span_end)
        .max()
        .unwrap_or(0);

    Ok(MultimodalRequestPayload {
        guard,
        manifest_path_utf8: path_utf8,
        max_span_end,
        mrope_position_delta: spec.mrope_position_delta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_binary_manifest_and_unlinks_on_drop() {
        let payload = stage_multimodal_payload(&StagedMmManifestSpec {
            architecture: "qwen4_vl",
            prompt_len: 210,
            mrope_position_delta: -182,
            items: vec![StagedMmItemSpec {
                modality: "image",
                content_hash: 0x1234_5678_9ABC_DEF0,
                token_offset: 10,
                num_vision_tokens: 196,
                span_start: 9,
                span_end: 207,
                grid_thw: [1, 28, 28],
                llm_grid_hw: [14, 14],
                timestamps: vec![],
                frame_token_offsets: vec![],
                frame_bytes: vec![vec![1, 2, 3, 4]],
            }],
        })
        .expect("stage payload");

        let path = payload.manifest_path().to_path_buf();
        assert!(path.is_file());
        let raw = fs::read(&path).expect("read staged");
        assert_eq!(&raw[0..8], MM_BINARY_MAGIC);
        let jlen = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let json_str = std::str::from_utf8(&raw[12..12 + jlen]).expect("utf8 json");
        assert!(json_str.contains("\"architecture\":\"qwen4_vl\""));
        assert!(json_str.contains("\"content_hash\":1311768467463790320"));
        assert!(json_str.contains("\"mrope_position_delta\":-182"));
        assert_eq!(&raw[12 + jlen..], &[1, 2, 3, 4]);
        assert!(payload.needs_worker_dispatch(0));
        assert!(payload.needs_worker_dispatch(207));

        drop(payload);
        assert!(!path.exists(), "RAII guard must unlink staged file on drop");
    }
}
