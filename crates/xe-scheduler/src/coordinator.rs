// Copyright (c) 2026 xengine Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Shared-memory worker subprocess orchestration and `in_flight_depth = 1` overlap loop.

use std::ffi::CString;
use std::fmt;
use std::fs;
use std::io;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use xe_shm::{EventFd, SharedMemoryArena, ShmError, ShmLayout};
use xe_wire::{
    MAX_WORKERS, StepHeader, StepOpcode, WORKER_STATUS_ERROR, WORKER_STATUS_READY,
    WORKER_STATUS_RUNNING,
};

const INHERITED_PLAN_FD_BASE: i32 = 100;
const INHERITED_DONE_FD_BASE: i32 = 200;
const INHERITED_SHM_FD_BASE: i32 = 300;
/// Default maximum duration a live worker rank's `heartbeat_ns` may remain frozen mid-step.
pub const DEFAULT_HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SpeculativeMethod {
    #[default]
    None,
    Ngram,
    Mtp,
    Dspark,
    Dfly2,
}

impl SpeculativeMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Ngram => "ngram",
            Self::Mtp => "mtp",
            Self::Dspark => "dspark",
            Self::Dfly2 => "dfly2",
        }
    }

    pub fn is_neural(self) -> bool {
        matches!(self, Self::Mtp | Self::Dspark | Self::Dfly2)
    }
}

/// Schema identifier for Evolith-calibrated adaptive speculative draft width policy artifacts.
pub const ADAPTIVE_DRAFT_POLICY_SCHEMA: &str = "evolith.adaptive_draft_policy.v1";

/// Optional precomputed `(batch_size, kv_bucket) -> optimal_draft_width` lookup entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveDraftTableEntry {
    pub batch_size: usize,
    pub kv_bucket: u64,
    pub optimal_draft_width: usize,
}

#[derive(Debug, Deserialize)]
struct AdaptiveDraftPolicyFile {
    schema: String,
    model: String,
    backend: String,
    #[serde(default)]
    hardware: String,
    max_draft_tokens: usize,
    #[serde(default)]
    cudagraph_limit: usize,
    graph_buckets: Vec<usize>,
    kv_ms_per_token: f64,
    #[serde(default)]
    draft_kv_ms_per_token: f64,
    #[serde(default)]
    max_decode_kv_tokens: u64,
    dense_ms_curve: Vec<[f64; 2]>,
    #[serde(default)]
    draft_ms_curve: Vec<[f64; 2]>,
    #[serde(default, alias = "acceptance_by_position")]
    acceptance_by_pos: Option<Vec<f64>>,
    #[serde(default)]
    ema_alpha: Option<f64>,
    #[serde(default)]
    table: Vec<AdaptiveDraftTableEntry>,
}

/// Graph-bucket step-function adaptive speculative draft width policy (mirroring
/// vLLM's `adaptive_verification.py`).
///
/// Chooses `K in 0..=max_k` maximizing expected effective batch throughput:
/// `N * (1 + sum_{i=1..K} prod_{j=1..i} p_j) / (T_draft(N, K, kv) + T_verify(bucket(N * (1 + K)), kv))`
/// where `T_verify` is a step function over captured graph buckets at or below
/// `cudagraph_limit` (recognizing zero marginal dense compute inside a bucket) and
/// piecewise-linear above `cudagraph_limit`, plus a linear KV-read cost term.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveDraftPolicy {
    /// Opt-in flag (`false` preserves exact legacy static threshold behavior).
    pub enabled: bool,
    /// Optional policy-declared maximum draft width (`0` = inherit `SpeculativeConfig::num_speculative_tokens`).
    pub max_draft_tokens: usize,
    /// Sorted captured CUDA/NPU graph token bucket sizes.
    pub graph_buckets: Vec<usize>,
    /// Largest token count covered by captured graphs (`0` derives from `graph_buckets.last()`).
    pub cudagraph_limit: usize,
    /// Profiled `(num_tokens, dense_ms)` curve for target verification (sorted by token count).
    pub verify_dense_curve: Vec<(usize, f64)>,
    /// Profiled `(num_seqs, draft_ms)` curve for drafting `max_k` tokens per sequence.
    pub draft_curve: Vec<(usize, f64)>,
    /// Fitted linear KV-read verify cost in milliseconds per KV token read.
    pub kv_ms_per_token: f64,
    /// Optional linear KV-read draft cost in milliseconds per draft step per KV token read.
    pub draft_kv_ms_per_token: f64,
    /// Optional hard high-KV bypass threshold (`0` = disabled; when `decode_kv_tokens` exceeds
    /// this limit, speculation bypasses to `K = 0`).
    pub max_decode_kv_tokens: u64,
    /// Live per-position conditional acceptance probability EMA (`p_1..p_7`).
    pub acceptance_by_pos: [f64; 7],
    /// Exponential moving average smoothing factor `alpha in (0.0, 1.0]`.
    pub ema_alpha: f64,
    /// Optional precomputed `(batch_size, kv_bucket) -> optimal_draft_width` policy table.
    pub table: Vec<AdaptiveDraftTableEntry>,
}

impl Default for AdaptiveDraftPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            max_draft_tokens: 0,
            graph_buckets: xe_wire::DECODE_GRAPH_BUCKETS
                .iter()
                .map(|&b| b as usize)
                .collect(),
            cudagraph_limit: 0,
            verify_dense_curve: Vec::new(),
            draft_curve: Vec::new(),
            kv_ms_per_token: 0.0,
            draft_kv_ms_per_token: 0.0,
            max_decode_kv_tokens: 0,
            acceptance_by_pos: [0.5; 7],
            ema_alpha: 0.1,
            table: Vec::new(),
        }
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn monotone_curve(points: &[(usize, f64)]) -> Vec<(usize, f64)> {
    let mut sorted = points.to_vec();
    sorted.sort_by_key(|&(x, _)| x);
    let mut acc = 0.0f64;
    for (_, y) in &mut sorted {
        let clamped = if y.is_finite() { y.max(0.0) } else { 0.0 };
        if clamped > acc {
            acc = clamped;
        }
        *y = acc;
    }
    sorted
}

fn interpolate_piecewise(curve: &[(usize, f64)], x: usize) -> f64 {
    if curve.is_empty() {
        return 0.0;
    }
    if x <= curve[0].0 {
        return curve[0].1;
    }
    for window in curve.windows(2) {
        let (x0, y0) = window[0];
        let (x1, y1) = window[1];
        if x <= x1 {
            if x1 == x0 {
                return y1;
            }
            let frac = (x - x0) as f64 / (x1 - x0) as f64;
            return y0 + frac * (y1 - y0);
        }
    }
    let last = curve[curve.len() - 1];
    if curve.len() >= 2 {
        let prev = curve[curve.len() - 2];
        if last.0 > prev.0 {
            let slope = (last.1 - prev.1) / (last.0 - prev.0) as f64;
            return (last.1 + slope * (x - last.0) as f64).max(last.1);
        }
    }
    last.1
}

impl AdaptiveDraftPolicy {
    /// Fit `forward_ms ~ dense_ms[num_target_tokens] + kv_ms * num_kv_tokens` from profiled
    /// `(num_target_tokens, num_kv_tokens, forward_ms)` samples (matching vLLM's
    /// `fit_verify_cost_model`).
    pub fn fit_verify_cost_model(samples: &[(usize, u64, f64)]) -> (Vec<(usize, f64)>, f64) {
        let mut by_size: std::collections::BTreeMap<
            usize,
            std::collections::BTreeMap<u64, Vec<f64>>,
        > = std::collections::BTreeMap::new();
        for &(tokens, kv, ms) in samples {
            if ms.is_finite() {
                by_size
                    .entry(tokens)
                    .or_default()
                    .entry(kv)
                    .or_default()
                    .push(ms);
            }
        }
        let mut slopes = Vec::new();
        for by_kv in by_size.values() {
            if by_kv.len() < 2 {
                continue;
            }
            let Some((&lo_kv, lo_vals)) = by_kv.first_key_value() else {
                continue;
            };
            let Some((&hi_kv, hi_vals)) = by_kv.last_key_value() else {
                continue;
            };
            if hi_kv <= lo_kv {
                continue;
            }
            let mut lo_buf = lo_vals.clone();
            let mut hi_buf = hi_vals.clone();
            let slope =
                (median_f64(&mut hi_buf) - median_f64(&mut lo_buf)) / (hi_kv - lo_kv) as f64;
            slopes.push(slope);
        }
        let kv_ms = if slopes.is_empty() {
            0.0
        } else {
            median_f64(&mut slopes).max(0.0)
        };
        let mut dense_curve = Vec::with_capacity(by_size.len());
        for (size, by_kv) in by_size {
            let mut dense_samples = Vec::new();
            for (kv, mss) in by_kv {
                for ms in mss {
                    dense_samples.push((ms - kv_ms * kv as f64).max(0.0));
                }
            }
            dense_curve.push((size, median_f64(&mut dense_samples)));
        }
        (dense_curve, kv_ms)
    }

    pub fn effective_cudagraph_limit(&self) -> usize {
        if self.cudagraph_limit > 0 {
            self.cudagraph_limit
        } else {
            self.graph_buckets.iter().copied().max().unwrap_or(0)
        }
    }

    /// Map `tokens` to its graph-padded bucket size when `<= cudagraph_limit`, or `tokens`
    /// unchanged in the eager/piecewise regime above `cudagraph_limit`.
    pub fn bucket_tokens(&self, tokens: usize) -> usize {
        if tokens == 0 {
            return 0;
        }
        let limit = self.effective_cudagraph_limit();
        if limit == 0 || tokens > limit {
            return tokens;
        }
        self.graph_buckets
            .iter()
            .copied()
            .filter(|&b| b >= tokens)
            .min()
            .unwrap_or(tokens)
    }

    /// Dense verify forward latency in milliseconds: step function inside captured graph
    /// buckets (`<= cudagraph_limit`) and continuous piecewise-linear above `cudagraph_limit`.
    pub fn verify_dense_ms(&self, tokens: usize) -> f64 {
        let curve = monotone_curve(&self.verify_dense_curve);
        if curve.is_empty() {
            return 1.0;
        }
        let limit = self.effective_cudagraph_limit();
        if limit > 0 && tokens <= limit {
            let padded = self.bucket_tokens(tokens);
            let idx = curve.partition_point(|&(x, _)| x < padded);
            let y = curve[idx.min(curve.len() - 1)].1;
            return y.max(1e-6);
        }
        // Above `cudagraph_limit`, never blend across the cudagraph-to-eager discontinuity.
        if limit > 0 {
            let above: Vec<(usize, f64)> =
                curve.iter().copied().filter(|&(x, _)| x > limit).collect();
            if !above.is_empty() {
                return interpolate_piecewise(&above, tokens).max(1e-6);
            }
        }
        interpolate_piecewise(&curve, tokens).max(1e-6)
    }

    /// Total verify latency (dense compute + KV-read bandwidth cost) in milliseconds.
    pub fn verify_ms(&self, tokens: usize, decode_kv_tokens: u64) -> f64 {
        (self.verify_dense_ms(tokens) + self.kv_ms_per_token.max(0.0) * decode_kv_tokens as f64)
            .max(1e-6)
    }

    /// Draft latency in milliseconds for `num_seqs` sequences drafting `k` of `max_k` tokens.
    pub fn draft_ms(&self, num_seqs: usize, k: usize, max_k: usize, decode_kv_tokens: u64) -> f64 {
        if k == 0 || num_seqs == 0 {
            return 0.0;
        }
        let curve = monotone_curve(&self.draft_curve);
        let base_dense = if curve.is_empty() {
            0.0
        } else {
            let limit = self.effective_cudagraph_limit();
            if limit > 0 && num_seqs <= limit {
                let padded = self.bucket_tokens(num_seqs);
                let idx = curve.partition_point(|&(x, _)| x < padded);
                curve[idx.min(curve.len() - 1)].1
            } else {
                interpolate_piecewise(&curve, num_seqs)
            }
        };
        let scale = k as f64 / max_k.max(1) as f64;
        let kv_cost = k as f64 * self.draft_kv_ms_per_token.max(0.0) * decode_kv_tokens as f64;
        (base_dense * scale + kv_cost).max(0.0)
    }

    /// Expected emitted tokens across `num_seqs` decode sequences with draft width `k`:
    /// `N * (1 + sum_{i=1..k} prod_{j=1..i} p_j)`.
    pub fn expected_emitted_tokens(&self, num_seqs: usize, k: usize) -> f64 {
        if num_seqs == 0 {
            return 0.0;
        }
        let mut survival = 1.0f64;
        let mut extra = 0.0f64;
        for &p in self.acceptance_by_pos.iter().take(k) {
            survival *= p.clamp(0.0, 1.0);
            extra += survival;
        }
        num_seqs as f64 * (1.0 + extra)
    }

    /// Load and validate an Evolith-format `evolith.adaptive_draft_policy.v1` JSON artifact.
    ///
    /// Validates schema version, model/backend compatibility (when `expected_model` or
    /// `expected_backend` is provided and non-empty), finite positive curve costs, non-empty
    /// graph buckets, and optional lookup table entries.
    pub fn load_from_json_file(
        path: &Path,
        expected_model: Option<&str>,
        expected_backend: Option<&str>,
    ) -> std::result::Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|err| {
            format!(
                "failed to read adaptive draft policy `{}`: {err}",
                path.display()
            )
        })?;
        let parsed: AdaptiveDraftPolicyFile = serde_json::from_str(&raw).map_err(|err| {
            format!(
                "malformed adaptive draft policy JSON `{}`: {err}",
                path.display()
            )
        })?;
        if parsed.schema != ADAPTIVE_DRAFT_POLICY_SCHEMA {
            return Err(format!(
                "unsupported adaptive draft policy schema `{}` (expected `{ADAPTIVE_DRAFT_POLICY_SCHEMA}`)",
                parsed.schema
            ));
        }
        let policy_model = parsed.model.trim();
        if policy_model.is_empty() {
            return Err("adaptive draft policy `model` must be non-empty".to_owned());
        }
        if let Some(exp_model) = expected_model.map(str::trim).filter(|s| !s.is_empty())
            && !policy_model.eq_ignore_ascii_case(exp_model)
        {
            return Err(format!(
                "adaptive draft policy model `{policy_model}` does not match expected model `{exp_model}`"
            ));
        }
        let policy_backend = normalize_policy_backend(&parsed.backend);
        if policy_backend.is_empty() {
            return Err("adaptive draft policy `backend` must be non-empty".to_owned());
        }
        if let Some(exp_backend) = expected_backend.map(str::trim).filter(|s| !s.is_empty()) {
            let norm_exp = normalize_policy_backend(exp_backend);
            if norm_exp != "auto" && policy_backend != norm_exp {
                return Err(format!(
                    "adaptive draft policy backend `{}` does not match expected backend `{exp_backend}`",
                    parsed.backend
                ));
            }
        }
        let _ = parsed.hardware.trim();
        if !(1..=7).contains(&parsed.max_draft_tokens) {
            return Err(format!(
                "adaptive draft policy `max_draft_tokens` must be in 1..=7 (got {})",
                parsed.max_draft_tokens
            ));
        }
        if parsed.graph_buckets.is_empty() || parsed.graph_buckets.contains(&0) {
            return Err(
                "adaptive draft policy `graph_buckets` must be non-empty positive integers"
                    .to_owned(),
            );
        }
        let mut graph_buckets = parsed.graph_buckets;
        graph_buckets.sort_unstable();
        graph_buckets.dedup();

        if !parsed.kv_ms_per_token.is_finite() || parsed.kv_ms_per_token < 0.0 {
            return Err(
                "adaptive draft policy `kv_ms_per_token` must be finite and >= 0.0".to_owned(),
            );
        }
        if !parsed.draft_kv_ms_per_token.is_finite() || parsed.draft_kv_ms_per_token < 0.0 {
            return Err(
                "adaptive draft policy `draft_kv_ms_per_token` must be finite and >= 0.0"
                    .to_owned(),
            );
        }
        if parsed.dense_ms_curve.is_empty() {
            return Err("adaptive draft policy `dense_ms_curve` must be non-empty".to_owned());
        }
        let verify_dense_curve = parse_cost_curve(&parsed.dense_ms_curve, "dense_ms_curve", true)?;
        let draft_curve = parse_cost_curve(&parsed.draft_ms_curve, "draft_ms_curve", false)?;

        for entry in &parsed.table {
            if entry.batch_size == 0 {
                return Err("adaptive draft policy `table.batch_size` must be > 0".to_owned());
            }
            if entry.optimal_draft_width > parsed.max_draft_tokens {
                return Err(format!(
                    "adaptive draft policy `table.optimal_draft_width` ({}) exceeds max_draft_tokens ({})",
                    entry.optimal_draft_width, parsed.max_draft_tokens
                ));
            }
        }
        let mut table = parsed.table;
        table.sort_by_key(|e| (e.batch_size, e.kv_bucket));

        let mut acceptance_by_pos = [0.5; 7];
        if let Some(probs) = parsed.acceptance_by_pos {
            if probs.is_empty() || probs.len() > 7 {
                return Err(format!(
                    "adaptive draft policy `acceptance_by_position` must have 1..=7 entries (got {})",
                    probs.len()
                ));
            }
            for (dst, &val) in acceptance_by_pos.iter_mut().zip(&probs) {
                *dst = val;
            }
        }

        let policy = Self {
            enabled: true,
            max_draft_tokens: parsed.max_draft_tokens,
            graph_buckets,
            cudagraph_limit: parsed.cudagraph_limit,
            verify_dense_curve,
            draft_curve,
            kv_ms_per_token: parsed.kv_ms_per_token,
            draft_kv_ms_per_token: parsed.draft_kv_ms_per_token,
            max_decode_kv_tokens: parsed.max_decode_kv_tokens,
            acceptance_by_pos,
            ema_alpha: parsed.ema_alpha.unwrap_or(0.1),
            table,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Safe fallback loader for optional environment-driven policy paths (`XENGINE_SPEC_ADAPTIVE_POLICY`).
    ///
    /// Returns `(policy, None)` on success, or `(AdaptiveDraftPolicy::default(), Some(reason))`
    /// (with `enabled = false`, preserving static draft width) if the file is missing, malformed,
    /// or incompatible with the current model/backend.
    pub fn load_from_json_file_or_fallback(
        path: &Path,
        expected_model: Option<&str>,
        expected_backend: Option<&str>,
    ) -> (Self, Option<String>) {
        match Self::load_from_json_file(path, expected_model, expected_backend) {
            Ok(policy) => (policy, None),
            Err(reason) => (Self::default(), Some(reason)),
        }
    }

    fn lookup_table_draft_width(&self, num_seqs: usize, decode_kv_tokens: u64) -> Option<usize> {
        if self.table.is_empty() {
            return None;
        }
        // Choose the smallest declared batch_size >= num_seqs (or the largest declared batch_size).
        let target_batch = self
            .table
            .iter()
            .map(|e| e.batch_size)
            .filter(|&b| b >= num_seqs)
            .min()
            .or_else(|| self.table.iter().map(|e| e.batch_size).max())?;
        let mut chosen: Option<AdaptiveDraftTableEntry> = None;
        for &entry in self.table.iter().filter(|e| e.batch_size == target_batch) {
            if entry.kv_bucket >= decode_kv_tokens {
                return Some(entry.optimal_draft_width);
            }
            chosen = Some(entry);
        }
        chosen.map(|e| e.optimal_draft_width)
    }

    /// Select optimal draft width `K in 0..=max_k` maximizing expected effective throughput.
    pub fn select_draft_width(
        &self,
        num_seqs: usize,
        decode_kv_tokens: u64,
        max_k: usize,
    ) -> usize {
        if num_seqs == 0 || max_k == 0 {
            return 0;
        }
        if self.max_decode_kv_tokens > 0 && decode_kv_tokens > self.max_decode_kv_tokens {
            return 0;
        }
        let policy_cap = if self.max_draft_tokens > 0 {
            max_k.min(self.max_draft_tokens)
        } else {
            max_k
        };
        let capped_max_k = policy_cap.min(self.acceptance_by_pos.len());
        if let Some(table_k) = self.lookup_table_draft_width(num_seqs, decode_kv_tokens) {
            return table_k.min(capped_max_k);
        }
        let mut best_k = 0usize;
        let mut best_tps = f64::NEG_INFINITY;
        for k in 0..=capped_max_k {
            let expected = self.expected_emitted_tokens(num_seqs, k);
            let verify_tokens = num_seqs.saturating_mul(1 + k);
            let cost_ms = self.draft_ms(num_seqs, k, capped_max_k, decode_kv_tokens)
                + self.verify_ms(verify_tokens, decode_kv_tokens);
            let tps = expected / cost_ms.max(1e-6);
            if tps > best_tps + 1e-12 {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

    /// Update live per-position conditional acceptance probability EMA after verifying
    /// `num_drafts` proposed draft tokens with `accepted_drafts` accepted (excluding bonus).
    pub fn observe_acceptance(&mut self, num_drafts: usize, accepted_drafts: usize) {
        if num_drafts == 0 {
            return;
        }
        let alpha = self.ema_alpha.clamp(1e-4, 1.0);
        let max_pos = num_drafts.min(self.acceptance_by_pos.len());
        let accepted = accepted_drafts.min(max_pos);
        for pos in 0..accepted {
            let cur = self.acceptance_by_pos[pos];
            self.acceptance_by_pos[pos] = ((1.0 - alpha) * cur + alpha * 1.0).clamp(0.0, 1.0);
        }
        if accepted < max_pos {
            let cur = self.acceptance_by_pos[accepted];
            self.acceptance_by_pos[accepted] = ((1.0 - alpha) * cur).clamp(0.0, 1.0);
        }
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.graph_buckets.is_empty() || self.graph_buckets.contains(&0) {
            return Err("adaptive.graph_buckets must be non-empty positive integers".to_owned());
        }
        if !self.ema_alpha.is_finite() || self.ema_alpha <= 0.0 || self.ema_alpha > 1.0 {
            return Err("adaptive.ema_alpha must be finite and in (0.0, 1.0]".to_owned());
        }
        if !self.kv_ms_per_token.is_finite() || self.kv_ms_per_token < 0.0 {
            return Err("adaptive.kv_ms_per_token must be finite and >= 0.0".to_owned());
        }
        if !self.draft_kv_ms_per_token.is_finite() || self.draft_kv_ms_per_token < 0.0 {
            return Err("adaptive.draft_kv_ms_per_token must be finite and >= 0.0".to_owned());
        }
        if self
            .acceptance_by_pos
            .iter()
            .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        {
            return Err(
                "adaptive.acceptance_by_pos values must be finite in [0.0, 1.0]".to_owned(),
            );
        }
        Ok(())
    }
}

fn normalize_policy_backend(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        "cuda" | "sm120" => "sm120".to_owned(),
        "ppu" | "sail" => "sail".to_owned(),
        "npu" | "ascend" => "ascend".to_owned(),
        "hip" | "rocm" | "dcu" => "dcu".to_owned(),
        other => other.to_owned(),
    }
}

fn parse_cost_curve(
    raw: &[[f64; 2]],
    field_name: &str,
    require_strictly_positive: bool,
) -> std::result::Result<Vec<(usize, f64)>, String> {
    let mut curve = Vec::with_capacity(raw.len());
    for pair in raw {
        let tok_f = pair[0];
        let ms = pair[1];
        if !tok_f.is_finite() || tok_f < 1.0 || tok_f.fract() != 0.0 {
            return Err(format!(
                "adaptive draft policy `{field_name}` token count must be a positive integer (got {tok_f})"
            ));
        }
        let valid_ms = if require_strictly_positive {
            ms.is_finite() && ms > 0.0
        } else {
            ms.is_finite() && ms >= 0.0
        };
        if !valid_ms {
            return Err(format!(
                "adaptive draft policy `{field_name}` cost must be finite and {} (got {ms})",
                if require_strictly_positive {
                    "> 0.0"
                } else {
                    ">= 0.0"
                }
            ));
        }
        curve.push((tok_f as usize, ms));
    }
    Ok(curve)
}

#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    pub method: SpeculativeMethod,
    pub num_speculative_tokens: usize,
    pub prompt_lookup_max: usize,
    pub prompt_lookup_min: usize,
    /// Maximum active/in-flight batch size for speculative decoding (`0` = unlimited).
    /// When concurrency exceeds this threshold, prefill and decode bypass speculation
    /// and run pure decode CUDA Graphs with device-token overlap.
    pub max_spec_batch_size: usize,
    /// Optional high-concurrency batch threshold (`>= 1`; `0` = disabled) at or above which
    /// speculative verification/drafting truncates to `high_batch_num_tokens` tokens/seq.
    pub high_batch_threshold: usize,
    /// Draft tokens per sequence (`1..=num_speculative_tokens`; `0` = disabled) used when
    /// active decode concurrency is `>= high_batch_threshold`.
    pub high_batch_num_tokens: usize,
    /// Allow exact lossless stochastic speculative verification (`temperature > 0`) when no
    /// presence/frequency penalties or grammar constraints are active.
    pub allow_stochastic_verify: bool,
    /// Opt-in graph-bucket step-function adaptive draft width policy.
    pub adaptive: AdaptiveDraftPolicy,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            method: SpeculativeMethod::None,
            num_speculative_tokens: 0,
            prompt_lookup_max: 5,
            prompt_lookup_min: 2,
            max_spec_batch_size: 0,
            high_batch_threshold: 0,
            high_batch_num_tokens: 0,
            allow_stochastic_verify: false,
            adaptive: AdaptiveDraftPolicy::default(),
        }
    }
}

impl SpeculativeConfig {
    pub fn enabled(&self) -> bool {
        self.method != SpeculativeMethod::None
    }

    pub fn is_batch_bypassed(&self, batch_size: usize) -> bool {
        self.enabled() && self.max_spec_batch_size > 0 && batch_size > self.max_spec_batch_size
    }

    pub fn effective_num_tokens(&self, active_batch_size: usize) -> usize {
        if !self.enabled() || self.is_batch_bypassed(active_batch_size) {
            return 0;
        }
        if self.high_batch_threshold > 0
            && self.high_batch_num_tokens > 0
            && active_batch_size >= self.high_batch_threshold
        {
            self.high_batch_num_tokens.min(self.num_speculative_tokens)
        } else {
            self.num_speculative_tokens
        }
    }

    /// Select effective draft width for a decode step with `active_batch_size` decode sequences
    /// and `decode_kv_tokens` total KV context tokens. When `self.adaptive.enabled` is `false`,
    /// behaves identically to [`Self::effective_num_tokens`].
    pub fn effective_num_tokens_for_step(
        &self,
        active_batch_size: usize,
        decode_kv_tokens: u64,
    ) -> usize {
        let static_k = self.effective_num_tokens(active_batch_size);
        if static_k == 0 || !self.adaptive.enabled {
            return static_k;
        }
        self.adaptive
            .select_draft_width(active_batch_size, decode_kv_tokens, static_k)
    }

    /// Record one verified sequence's speculative outcome into the live adaptive acceptance EMA.
    pub fn observe_acceptance(&mut self, num_drafts: usize, accepted_drafts: usize) {
        if self.adaptive.enabled {
            self.adaptive
                .observe_acceptance(num_drafts, accepted_drafts);
        }
    }

    pub fn validate(&self) -> std::result::Result<(), String> {
        if !self.enabled() {
            if self.high_batch_threshold != 0 || self.high_batch_num_tokens != 0 {
                return Err(
                    "--spec-high-batch-threshold and --spec-high-batch-tokens require --speculative-method"
                        .to_owned(),
                );
            }
            if self.adaptive.enabled {
                return Err("adaptive draft policy requires --speculative-method".to_owned());
            }
            return Ok(());
        }
        if !(1..=7).contains(&self.num_speculative_tokens) {
            return Err("num_speculative_tokens must be in 1..=7".to_owned());
        }
        if (self.high_batch_threshold > 0) != (self.high_batch_num_tokens > 0) {
            return Err(
                "high_batch_threshold and high_batch_num_tokens must both be > 0 when enabled"
                    .to_owned(),
            );
        }
        if self.high_batch_num_tokens > self.num_speculative_tokens {
            return Err("high_batch_num_tokens must be <= num_speculative_tokens".to_owned());
        }
        if self.prompt_lookup_min == 0 || self.prompt_lookup_max < self.prompt_lookup_min {
            return Err("prompt lookup bounds must satisfy 1 <= min <= max".to_owned());
        }
        self.adaptive.validate()?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct KvCalibration {
    pub utilization: f64,
    pub auto_swa: bool,
}

impl KvCalibration {
    fn validate(
        self,
        reports: &[(u32, usize)],
        min_pages: u32,
        max_pages: u32,
        min_active: usize,
        swa_cap: usize,
    ) -> Result<(u32, usize)> {
        let Some(&(pages, swa)) = reports.first() else {
            return Err(EngineError::Protocol("no KV capacity reports".into()));
        };
        if reports.iter().any(|&pair| pair != (pages, swa))
            || !(min_pages..=max_pages).contains(&pages)
            || swa > swa_cap
            || (!self.auto_swa && swa != swa_cap)
            || (swa_cap != 0 && (swa <= min_active || swa >= pages as usize))
        {
            return Err(EngineError::Protocol(format!(
                "invalid or inconsistent KV/SWA capacity reports {reports:?} (KV {min_pages}..={max_pages}, SWA cap {swa_cap})"
            )));
        }
        Ok((pages, swa))
    }
}

/// Explicit Python worker and micro-step / real-model launch parameters.
#[derive(Debug, Clone)]
pub struct WorkerLaunchConfig {
    pub python_executable: PathBuf,
    pub worker_root: PathBuf,
    pub hidden_size: u32,
    pub output_features: u32,
    pub router_experts: u32,
    pub router_top_k: u32,
    pub allreduce_blocks: u32,
    pub allreduce_threads: u32,
    pub allreduce_blocks_explicit: bool,
    pub allreduce_threads_explicit: bool,
    pub model_dir: Option<PathBuf>,
    pub num_kv_pages: u32,
    pub kv_calibration: Option<KvCalibration>,
    pub num_recurrent_checkpoints: u32,
    /// Host DRAM KV cache blocks per GPU (`0` disables DRAM offload and `sm_h2d` channel isolation).
    pub dram_kv_blocks: usize,
    /// Decoupled SWA 128-token KV pages per GPU for DeepSeek-V4.1 (`0` disables decoupling).
    pub swa_kv_pages: usize,
    pub max_model_len: Option<usize>,
    pub disable_vision: bool,
    /// Expert-parallel placement scope (`group` or `node` for zero-migration P/D switching).
    pub ep_placement_scope: String,
    /// Active redundant expert replicas per node-scoped EP rank (`0` = base shard only).
    pub ep_active_extra_replicas: u32,
    /// Cross-node Shared L2 KV backend configuration (e.g. Mooncake RDMA).
    pub shared_l2: xe_kv::SharedL2Config,
    /// Scheduler Attention Data-Parallel width (`1`, `2`, or `4`) synchronized with worker `dp_size`.
    pub attention_dp_width: usize,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

/// Complete engine run configuration; every behavioral parameter is explicit.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub shm_name: String,
    pub geometry: xe_wire::ShmGeometry,
    pub max_prefill_chunk: usize,
    pub steps: u64,
    pub token_counts: Vec<u32>,
    pub launch: WorkerLaunchConfig,
    pub speculative: SpeculativeConfig,
    pub ready_timeout: Duration,
    pub step_timeout: Duration,
    pub heartbeat_timeout: Duration,
}

#[derive(Debug)]
pub enum EngineError {
    Transport(ShmError),
    Io(io::Error),
    Protocol(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Transport(error) => write!(formatter, "shared-memory transport: {error}"),
            Self::Io(error) => write!(formatter, "worker I/O: {error}"),
            Self::Protocol(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<ShmError> for EngineError {
    fn from(error: ShmError) -> Self {
        Self::Transport(error)
    }
}

impl From<io::Error> for EngineError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Default)]
struct WorkerProcesses(Vec<Child>);

impl WorkerProcesses {
    fn check_alive(&mut self) -> Result<()> {
        for (rank, child) in self.0.iter_mut().enumerate() {
            if let Some(status) = child.try_wait()? {
                return Err(EngineError::Protocol(format!(
                    "GPU worker rank {rank} exited prematurely with status {status}"
                )));
            }
        }
        Ok(())
    }

    fn wait(&mut self) -> Result<()> {
        for child in &mut self.0 {
            let status = child.wait()?;
            if !status.success() {
                return Err(EngineError::Protocol(format!(
                    "GPU worker exited with status {status}"
                )));
            }
        }
        Ok(())
    }

    fn terminate_all(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
        }
        for child in &mut self.0 {
            let _ = child.wait();
        }
        self.0.clear();
    }
}

impl Drop for WorkerProcesses {
    fn drop(&mut self) {
        self.terminate_all();
    }
}

/// Aggregate timing measurements. All latency fields are integer microseconds.
#[derive(Debug, Clone)]
pub struct CoordinatorMetrics {
    pub world_size: u32,
    pub steps: u64,
    pub init_wall_us: u64,
    pub total_wall_us: u64,
    pub gpu_exec_us: u64,
    pub prepare_next_us: u64,
    pub hidden_prepare_us: u64,
    pub control_plane_ipc_us: u64,
    pub publish_signal_us: u64,
    pub accepted_tokens: u64,
    pub worker_numa_nodes: Vec<i32>,
    pub round_trip_samples_us: Vec<u64>,
    pub control_plane_samples_us: Vec<u64>,
}

impl CoordinatorMetrics {
    pub fn overlap_hiding_efficiency(&self) -> f64 {
        ratio(self.hidden_prepare_us, self.prepare_next_us)
    }

    pub fn serial_equivalent_us(&self) -> u64 {
        self.total_wall_us + self.hidden_prepare_us
    }

    pub fn overlap_speedup(&self) -> f64 {
        ratio(self.serial_equivalent_us(), self.total_wall_us)
    }

    pub fn to_json_pretty(&self) -> String {
        let numa_json = self
            .worker_numa_nodes
            .iter()
            .map(i32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            concat!(
                "{{\n",
                "  \"engine\": \"xengine\",\n",
                "  \"world_size\": {},\n",
                "  \"worker_numa_nodes\": [{}],\n",
                "  \"steps\": {},\n",
                "  \"init_wall_us\": {},\n",
                "  \"total_wall_us\": {},\n",
                "  \"mean_step_us\": {:.3},\n",
                "  \"mean_gpu_exec_us\": {:.3},\n",
                "  \"mean_control_plane_ipc_us\": {:.3},\n",
                "  \"control_plane_p50_us\": {},\n",
                "  \"control_plane_p95_us\": {},\n",
                "  \"control_plane_p99_us\": {},\n",
                "  \"round_trip_p50_us\": {},\n",
                "  \"round_trip_p95_us\": {},\n",
                "  \"round_trip_p99_us\": {},\n",
                "  \"mean_publish_signal_us\": {:.3},\n",
                "  \"prepare_next_us\": {},\n",
                "  \"mean_prepare_next_us_per_step\": {:.3},\n",
                "  \"hidden_prepare_us\": {},\n",
                "  \"overlap_hiding_efficiency\": {:.6},\n",
                "  \"overlap_speedup\": {:.6},\n",
                "  \"accepted_tokens\": {}\n",
                "}}\n"
            ),
            self.world_size,
            numa_json,
            self.steps,
            self.init_wall_us,
            self.total_wall_us,
            ratio(self.total_wall_us, self.steps),
            ratio(self.gpu_exec_us, self.steps),
            ratio(self.control_plane_ipc_us, self.steps),
            percentile(&self.control_plane_samples_us, 50),
            percentile(&self.control_plane_samples_us, 95),
            percentile(&self.control_plane_samples_us, 99),
            percentile(&self.round_trip_samples_us, 50),
            percentile(&self.round_trip_samples_us, 95),
            percentile(&self.round_trip_samples_us, 99),
            ratio(self.publish_signal_us, self.steps),
            self.prepare_next_us,
            ratio(self.prepare_next_us, self.steps),
            self.hidden_prepare_us,
            self.overlap_hiding_efficiency(),
            self.overlap_speedup(),
            self.accepted_tokens,
        )
    }
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn percentile(samples: &[u64], percentile: usize) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let index = (sorted.len() - 1) * percentile / 100;
    sorted[index]
}

/// Owns every worker, descriptor, mapping, and rendezvous file for one run.
#[derive(Debug)]
pub struct WorkerCoordinator {
    workers: WorkerProcesses,
    plan_events: Vec<EventFd>,
    done_events: Vec<EventFd>,
    pending_done_signals: Vec<u64>,
    last_published_step: u64,
    arena: SharedMemoryArena,
    layout: ShmLayout,
    config: EngineConfig,
    rendezvous_file: PathBuf,
}

impl WorkerCoordinator {
    /// Create the ABI region, spawn ranks `0..world_size`, and inherit explicit eventfds.
    pub fn launch(config: EngineConfig) -> Result<Self> {
        validate_config(&config)?;
        let layout = ShmLayout::compute(config.geometry)?;
        let mut arena = SharedMemoryArena::create(&config.shm_name, layout.total_bytes)?;
        arena.initialize(&layout)?;
        // Unlink `/dev/shm/<name>` BEFORE spawning children and pass the live open FD via
        // `dup2` in `pre_exec`, eliminating even a millisecond-scale SIGKILL leak window.
        arena.unlink_now()?;
        let world_size = config.geometry.world_size as usize;
        let plan_events = (0..config.geometry.world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        let done_events = (0..config.geometry.world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        let rendezvous_file = std::env::temp_dir().join(format!("{}_gloo", config.shm_name));
        let workers = spawn_workers(
            &config,
            arena.as_raw_fd(),
            &plan_events,
            &done_events,
            &rendezvous_file,
        )?;
        Ok(Self {
            workers,
            plan_events,
            done_events,
            pending_done_signals: vec![0; world_size],
            last_published_step: 0,
            arena,
            layout,
            config,
            rendezvous_file,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_in_memory_test(config: EngineConfig) -> Result<Self> {
        let layout = ShmLayout::compute(config.geometry)?;
        let mut arena = SharedMemoryArena::create(&config.shm_name, layout.total_bytes)?;
        arena.initialize(&layout)?;
        arena.unlink_now()?;
        let world_size = config.geometry.world_size as usize;
        let plan_events = (0..world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        let done_events = (0..world_size)
            .map(|_| EventFd::new())
            .collect::<xe_shm::Result<Vec<_>>>()?;
        for rank in 0..world_size {
            let st = arena.worker_state(rank)?;
            st.status_code.store(WORKER_STATUS_READY, Ordering::Release);
            st.error_code.store(0, Ordering::Release);
            st.ready_step_id.store(0, Ordering::Release);
            st.heartbeat_ns.store(1, Ordering::Release);
        }
        Ok(Self {
            workers: WorkerProcesses::default(),
            plan_events,
            done_events,
            pending_done_signals: vec![0; world_size],
            last_published_step: 0,
            arena,
            layout,
            rendezvous_file: PathBuf::new(),
            config,
        })
    }

    #[cfg(test)]
    pub(crate) fn arena(&self) -> &SharedMemoryArena {
        &self.arena
    }

    #[cfg(test)]
    pub(crate) fn signal_rank_done(&self, rank: usize) -> Result<()> {
        self.done_events[rank].write(1)?;
        Ok(())
    }

    /// Wait for GPU initialization, execute all steps, and gracefully stop every worker.
    pub fn run(mut self) -> Result<CoordinatorMetrics> {
        let init_start = Instant::now();
        self.wait_all(0, self.config.ready_timeout, true)?;
        // Unlink `/dev/shm/<name>` immediately once every worker has attached so even SIGKILL
        // leaves zero orphaned POSIX shared-memory objects.
        self.arena.unlink_now()?;
        let init_wall_us = duration_us(init_start.elapsed());
        let mut worker_numa_nodes = Vec::with_capacity(self.config.geometry.world_size as usize);
        for rank in 0..self.config.geometry.world_size as usize {
            let state = self.arena.worker_state(rank)?;
            worker_numa_nodes.push(state.numa_node.load(Ordering::Acquire));
        }
        let wall_start = Instant::now();
        self.prepare_step(1, StepOpcode::NormalStep)?;
        let mut metrics = CoordinatorMetrics {
            world_size: self.config.geometry.world_size,
            steps: self.config.steps,
            init_wall_us,
            total_wall_us: 0,
            gpu_exec_us: 0,
            prepare_next_us: 0,
            hidden_prepare_us: 0,
            control_plane_ipc_us: 0,
            publish_signal_us: 0,
            accepted_tokens: 0,
            worker_numa_nodes,
            round_trip_samples_us: Vec::with_capacity(self.config.steps as usize),
            control_plane_samples_us: Vec::with_capacity(self.config.steps as usize),
        };

        for step_id in 1..=self.config.steps {
            let round_trip_start = Instant::now();
            let signal_start = Instant::now();
            self.publish_prepared(step_id)?;
            let signal_us = duration_us(signal_start.elapsed());
            metrics.publish_signal_us += signal_us;

            let mut prepare_us = 0;
            if step_id < self.config.steps {
                let prepare_start = Instant::now();
                self.prepare_step(step_id + 1, StepOpcode::NormalStep)?;
                prepare_us = duration_us(prepare_start.elapsed());
                metrics.prepare_next_us += prepare_us;
            }

            self.wait_all(step_id, self.config.step_timeout, false)?;
            let result = self.arena.result_slot(&self.layout, slot(step_id))?;
            if result.completed_step_id()? != step_id {
                return Err(EngineError::Protocol(format!(
                    "rank 0 returned the wrong completed step for {step_id}"
                )));
            }
            let header = result.header()?;
            if header.status_code != 0 {
                return Err(EngineError::Protocol(format!(
                    "rank 0 failed step {step_id} with status {}",
                    header.status_code
                )));
            }
            let round_trip_us = duration_us(round_trip_start.elapsed());
            let gpu_us = u64::from(header.gpu_exec_us);
            let control_us = round_trip_us.saturating_sub(gpu_us.max(prepare_us));
            metrics.gpu_exec_us += gpu_us;
            metrics.control_plane_ipc_us += control_us;
            metrics.hidden_prepare_us += prepare_us.min(gpu_us);
            metrics.round_trip_samples_us.push(round_trip_us);
            metrics.control_plane_samples_us.push(control_us);
            for output in &result.outputs()?[..header.num_seq_results as usize] {
                metrics.accepted_tokens += u64::from(output.num_accepted);
            }
        }

        self.shutdown(self.config.steps + 1)?;
        let (recompilations, _) = self.read_shutdown_triton_stats()?;
        self.workers.wait()?;
        if recompilations > 0 {
            return Err(EngineError::Protocol(format!(
                "worker recorded {recompilations} unexpected runtime Triton JIT recompilations"
            )));
        }
        metrics.total_wall_us = duration_us(wall_start.elapsed());
        Ok(metrics)
    }

    pub(crate) fn wait_workers_ready(&mut self) -> Result<(u64, Vec<i32>)> {
        let init_start = Instant::now();
        self.wait_all(0, self.config.ready_timeout, true)?;
        self.arena.unlink_now()?;
        let init_wall_us = duration_us(init_start.elapsed());
        let mut worker_numa_nodes = Vec::with_capacity(self.config.geometry.world_size as usize);
        for rank in 0..self.config.geometry.world_size as usize {
            let state = self.arena.worker_state(rank)?;
            worker_numa_nodes.push(state.numa_node.load(Ordering::Acquire));
        }
        if let Some(calibration) = self.config.launch.kv_calibration {
            let reports = (0..self.config.geometry.world_size as usize)
                .map(|rank| {
                    let state = self.arena.worker_state(rank)?;
                    Ok((
                        state.kv_pages.load(Ordering::Acquire),
                        state.swa_pages.load(Ordering::Acquire) as usize,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let launch = &mut self.config.launch;
            (launch.num_kv_pages, launch.swa_kv_pages) = calibration.validate(
                &reports,
                self.config.geometry.max_pages_per_seq,
                launch.num_kv_pages,
                3 * self.config.geometry.max_seqs as usize,
                launch.swa_kv_pages,
            )?;
        }
        Ok((init_wall_us, worker_numa_nodes))
    }

    pub(crate) fn config(&self) -> &EngineConfig {
        &self.config
    }

    pub(crate) fn config_mut(&mut self) -> &mut EngineConfig {
        &mut self.config
    }

    pub(crate) fn plan_slot_mut(&mut self, step_id: u64) -> Result<xe_shm::StepPlanSlotMut<'_>> {
        Ok(self.arena.plan_slot_mut(&self.layout, slot(step_id))?)
    }

    pub(crate) fn result_slot(&self, step_id: u64) -> Result<xe_shm::ResultSlot<'_>> {
        Ok(self.arena.result_slot(&self.layout, slot(step_id))?)
    }

    pub(crate) fn publish_step(&mut self, step_id: u64) -> Result<()> {
        self.publish_prepared(step_id)
    }

    pub(crate) fn wait_step_completed(&mut self, step_id: u64) -> Result<()> {
        self.wait_all(step_id, self.config.step_timeout, false)
    }

    pub(crate) fn shutdown_and_wait(mut self, step_id: u64) -> Result<()> {
        self.shutdown(step_id)?;
        let (recompilations, _) = self.read_shutdown_triton_stats()?;
        self.workers.wait()?;
        if recompilations > 0 {
            return Err(EngineError::Protocol(format!(
                "worker recorded {recompilations} unexpected runtime Triton JIT recompilations"
            )));
        }
        Ok(())
    }

    pub(crate) fn shutdown_and_wait_with_stats(mut self, step_id: u64) -> Result<(u32, u32)> {
        self.shutdown(step_id)?;
        let (recompilations, watched) = self.read_shutdown_triton_stats()?;
        self.workers.wait()?;
        Ok((recompilations, watched))
    }

    pub(crate) fn check_workers_healthy(&mut self) -> Result<()> {
        if let Err(err) = self.workers.check_alive() {
            let _ = self.arena.signal_abort();
            return Err(err);
        }
        for rank in 0..self.config.geometry.world_size as usize {
            let state = self.arena.worker_state(rank)?;
            let status = state.status_code.load(Ordering::Acquire);
            let error_code = state.error_code.load(Ordering::Acquire);
            if status == WORKER_STATUS_ERROR || error_code != 0 {
                let _ = self.arena.signal_abort();
                return Err(EngineError::Protocol(format!(
                    "rank {rank} reported worker error {error_code}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn current_triton_recompilations(&self) -> u32 {
        self.read_shutdown_triton_stats()
            .map_or(0, |(recompilations, _)| recompilations)
    }

    fn read_shutdown_triton_stats(&self) -> Result<(u32, u32)> {
        let mut max_recompilations = 0u32;
        let mut watched_kernels = 0u32;
        for rank in 0..self.config.geometry.world_size as usize {
            let state = self.arena.worker_state(rank)?;
            let recomp = state.triton_recompilations.load(Ordering::Acquire);
            max_recompilations = max_recompilations.max(recomp);
            if rank == 0 {
                watched_kernels = state.watched_kernels.load(Ordering::Acquire);
            }
        }
        Ok((max_recompilations, watched_kernels))
    }

    fn prepare_step(&mut self, step_id: u64, opcode: StepOpcode) -> Result<()> {
        let token_count = if opcode == StepOpcode::Shutdown {
            0
        } else {
            self.config.token_counts[(step_id - 1) as usize % self.config.token_counts.len()]
        };
        if token_count > self.config.geometry.max_step_tokens
            || token_count > self.config.geometry.max_decoder_rows
        {
            return Err(EngineError::Protocol(format!(
                "token count {token_count} exceeds configured geometry"
            )));
        }
        let num_seqs = token_count.min(self.config.geometry.max_seqs);
        let mut plan = self.arena.plan_slot_mut(&self.layout, slot(step_id))?;
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: opcode as u32,
            num_seqs,
            num_encoder_tokens: token_count,
            encoder_graph_bucket: 0,
            num_decoder_rows: token_count,
            decoder_graph_bucket: 0,
            num_sample_rows: num_seqs,
            is_dspark_verify: 0,
            flags: 0,
            _reserved: [0; 3],
        };
        let rows = token_count as usize;
        {
            let token_ids = plan.token_ids_mut()?;
            for (row, dst) in token_ids[..rows].iter_mut().enumerate() {
                *dst = ((step_id as i32 * 131 + row as i32 * 17) % 32_000).abs();
            }
        }
        plan.positions_mut()?[..rows].fill(step_id as i32 - 1);
        {
            let req_slot_ids = plan.req_slot_ids_mut()?;
            let denom = num_seqs.max(1);
            for (row, dst) in req_slot_ids[..rows].iter_mut().enumerate() {
                *dst = (row as u32 % denom) as i32;
            }
        }
        let seqs = num_seqs as usize;
        {
            let sample_rows = plan.sample_row_indices_mut()?;
            for (index, dst) in sample_rows[..seqs].iter_mut().enumerate() {
                *dst = index as i32;
            }
        }
        plan.seq_lens_mut()?[..seqs].fill(step_id as i32);
        {
            let query_start_loc = plan.query_start_loc_mut()?;
            for (index, dst) in query_start_loc[..seqs].iter_mut().enumerate() {
                *dst = index as i32;
            }
            query_start_loc[seqs] = num_seqs as i32;
        }
        Ok(())
    }

    fn publish_prepared(&mut self, step_id: u64) -> Result<()> {
        self.last_published_step = step_id;
        self.arena
            .plan_slot_mut(&self.layout, slot(step_id))?
            .publish(step_id)?;
        for event in &self.plan_events {
            event.write(1)?;
        }
        Ok(())
    }

    fn wait_all(&mut self, step_id: u64, timeout: Duration, initializing: bool) -> Result<()> {
        let start_now = Instant::now();
        let deadline = start_now + timeout;
        let stall_limit = self.config.heartbeat_timeout.min(timeout);
        let world_size = self.config.geometry.world_size as usize;
        let mut hb_tracker = [(0u64, start_now); MAX_WORKERS];
        for (peer, slot_entry) in hb_tracker.iter_mut().enumerate().take(world_size) {
            let hb = self
                .arena
                .worker_state(peer)?
                .heartbeat_ns
                .load(Ordering::Acquire);
            *slot_entry = (hb, start_now);
        }

        for rank in 0..world_size {
            if self.pending_done_signals[rank] > 0 {
                self.pending_done_signals[rank] -= 1;
            } else {
                loop {
                    if initializing
                        && self
                            .config
                            .launch
                            .cancel_flag
                            .as_ref()
                            .is_some_and(|flag| flag.load(Ordering::Acquire))
                    {
                        let _ = self.arena.signal_abort();
                        return Err(EngineError::Protocol(
                            "engine launch cancelled by shutdown signal".to_owned(),
                        ));
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        let _ = self.arena.signal_abort();
                        return Err(EngineError::Protocol(format!(
                            "rank {rank} timed out waiting for phase {step_id}"
                        )));
                    }
                    let slice_end = (now + Duration::from_millis(200)).min(deadline);
                    match self.done_events[rank].wait_until(slice_end) {
                        Ok(()) => break,
                        Err(_) => {
                            if let Err(err) = self.workers.check_alive() {
                                let _ = self.arena.signal_abort();
                                return Err(err);
                            }
                            if let Err(err) = check_peer_states_and_heartbeats(
                                &self.arena,
                                world_size,
                                step_id,
                                initializing,
                                stall_limit,
                                Instant::now(),
                                &mut hb_tracker[..world_size],
                            ) {
                                let _ = self.arena.signal_abort();
                                return Err(err);
                            }
                        }
                    }
                }
                let signals = self.done_events[rank].read()?;
                self.pending_done_signals[rank] += signals.saturating_sub(1);
            }
            if let Err(err) = verify_rank_ready_state(
                &self.arena,
                rank,
                step_id,
                self.last_published_step,
                initializing,
            ) {
                let _ = self.arena.signal_abort();
                return Err(err);
            }
        }
        Ok(())
    }

    fn shutdown(&mut self, step_id: u64) -> Result<()> {
        self.prepare_step(step_id, StepOpcode::Shutdown)?;
        self.publish_prepared(step_id)?;
        self.wait_all(step_id, self.config.step_timeout, false)
    }
}

impl Drop for WorkerCoordinator {
    fn drop(&mut self) {
        let _ = self.arena.signal_abort();
        self.workers.terminate_all();
        let _ = fs::remove_file(&self.rendezvous_file);
        for suffix in ["_ar", "_ar_argmax"] {
            if let Ok(c_name) = CString::new(format!("/{}{suffix}", self.config.shm_name)) {
                // SAFETY: `c_name` is a valid NUL-terminated POSIX shared-memory object name.
                unsafe {
                    let _ = libc::shm_unlink(c_name.as_ptr());
                }
            }
        }
    }
}

fn spawn_workers(
    config: &EngineConfig,
    source_shm_fd: i32,
    plan_events: &[EventFd],
    done_events: &[EventFd],
    rendezvous_file: &PathBuf,
) -> Result<WorkerProcesses> {
    let mut workers = WorkerProcesses::default();
    let allreduce_name = format!("{}_ar", config.shm_name);
    for rank in 0..config.geometry.world_size as usize {
        let inherited_plan_fd = INHERITED_PLAN_FD_BASE + rank as i32;
        let inherited_done_fd = INHERITED_DONE_FD_BASE + rank as i32;
        let inherited_shm_fd = INHERITED_SHM_FD_BASE + rank as i32;
        let source_plan_fd = plan_events[rank].as_raw_fd();
        let source_done_fd = done_events[rank].as_raw_fd();
        let mut command = Command::new(&config.launch.python_executable);
        command
            .arg("-u")
            .arg("-m")
            .arg("xengine_worker.runtime_loop")
            .arg("--shm-name")
            .arg(&config.shm_name)
            .arg("--shm-fd")
            .arg(inherited_shm_fd.to_string())
            .arg("--rank")
            .arg(rank.to_string())
            .arg("--plan-fd")
            .arg(inherited_plan_fd.to_string())
            .arg("--done-fd")
            .arg(inherited_done_fd.to_string())
            .arg("--allreduce-name")
            .arg(&allreduce_name)
            .arg("--dist-init-file")
            .arg(rendezvous_file)
            .arg("--hidden-size")
            .arg(config.launch.hidden_size.to_string())
            .arg("--output-features")
            .arg(config.launch.output_features.to_string())
            .arg("--router-experts")
            .arg(config.launch.router_experts.to_string())
            .arg("--router-top-k")
            .arg(config.launch.router_top_k.to_string())
            .arg("--allreduce-blocks")
            .arg(config.launch.allreduce_blocks.to_string())
            .arg("--allreduce-threads")
            .arg(config.launch.allreduce_threads.to_string())
            .arg("--num-kv-pages")
            .arg(config.launch.num_kv_pages.to_string());
        if config.launch.allreduce_blocks_explicit {
            command.arg("--allreduce-blocks-explicit");
        }
        if config.launch.allreduce_threads_explicit {
            command.arg("--allreduce-threads-explicit");
        }
        if let Some(model_dir) = &config.launch.model_dir {
            command.arg("--model-dir").arg(model_dir);
        }
        let pythonpath = match std::env::var_os("PYTHONPATH") {
            Some(existing) if !existing.is_empty() => {
                let mut joined = config.launch.worker_root.as_os_str().to_os_string();
                joined.push(":");
                joined.push(existing);
                joined
            }
            _ => config.launch.worker_root.as_os_str().to_os_string(),
        };
        command
            .env("PYTHONPATH", pythonpath)
            .env("PYTHONUNBUFFERED", "1")
            .env("OMP_NUM_THREADS", "1")
            .env("MKL_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        if std::env::var_os("NCCL_IB_DISABLE").is_none() {
            command.env("NCCL_IB_DISABLE", "1");
        }
        if let Some(max_model_len) = config.launch.max_model_len {
            command.env("XENGINE_MAX_MODEL_LEN", max_model_len.to_string());
        }
        if config.launch.num_recurrent_checkpoints > 0 {
            command.env(
                "XENGINE_NUM_RECURRENT_CHECKPOINTS",
                config.launch.num_recurrent_checkpoints.to_string(),
            );
        }
        if config.launch.dram_kv_blocks > 0 {
            command.env(
                "XENGINE_DRAM_KV_BLOCKS",
                config.launch.dram_kv_blocks.to_string(),
            );
        }
        command
            .env_remove("XENGINE_INTERNAL_KV_BUDGET")
            .env_remove("XENGINE_INTERNAL_AUTO_SWA");
        if let Some(calibration) = config.launch.kv_calibration {
            command.env(
                "XENGINE_INTERNAL_KV_BUDGET",
                calibration.utilization.to_string(),
            );
            command.env(
                "XENGINE_INTERNAL_AUTO_SWA",
                if calibration.auto_swa { "1" } else { "0" },
            );
        }
        if config.launch.swa_kv_pages > 0 {
            command.env(
                "XENGINE_SWA_KV_PAGES",
                config.launch.swa_kv_pages.to_string(),
            );
        } else {
            command.env_remove("XENGINE_SWA_KV_PAGES");
        }
        if config.launch.disable_vision {
            command.env("XENGINE_DISABLE_VISION", "1");
        } else {
            command.env_remove("XENGINE_DISABLE_VISION");
        }
        if !config.launch.ep_placement_scope.is_empty() {
            command.env(
                "XENGINE_EP_PLACEMENT_SCOPE",
                &config.launch.ep_placement_scope,
            );
        }
        command.env(
            "XENGINE_EP_ACTIVE_EXTRA_REPLICAS",
            config.launch.ep_active_extra_replicas.to_string(),
        );
        if config.launch.shared_l2.is_enabled() {
            command
                .env(
                    "XENGINE_SHARED_L2_BACKEND",
                    &config.launch.shared_l2.backend,
                )
                .env(
                    "XENGINE_SHARED_L2_MASTER",
                    &config.launch.shared_l2.master_addr,
                )
                .env(
                    "XENGINE_SHARED_L2_METADATA_SERVER",
                    &config.launch.shared_l2.metadata_server,
                )
                .env(
                    "XENGINE_SHARED_L2_PROTOCOL",
                    &config.launch.shared_l2.protocol,
                )
                .env(
                    "XENGINE_SHARED_L2_RDMA_DEVICES",
                    &config.launch.shared_l2.rdma_devices,
                )
                .env(
                    "XENGINE_SHARED_L2_LOCAL_HOSTNAME",
                    &config.launch.shared_l2.local_hostname,
                )
                .env(
                    "XENGINE_SHARED_L2_SEGMENT_MB",
                    config.launch.shared_l2.segment_mb.to_string(),
                )
                .env(
                    "XENGINE_SHARED_L2_LOCAL_BUFFER_MB",
                    config.launch.shared_l2.local_buffer_mb.to_string(),
                )
                .env(
                    "XENGINE_SHARED_L2_MODEL_KEY",
                    &config.launch.shared_l2.model_key,
                )
                .env(
                    "XENGINE_SHARED_L2_MIN_PULL_TOKENS",
                    config.launch.shared_l2.min_pull_tokens.to_string(),
                );
        } else {
            command.env_remove("XENGINE_SHARED_L2_BACKEND");
        }
        if std::env::var_os("PYTORCH_CUDA_ALLOC_CONF").is_none() {
            // DTK 26.10 / PyTorch 2.11 HIP 7.2 rejects expandable_segments during HIPGraph
            // capture & HIP IPC handle export (`hipErrorOutOfMemory`); disable it on DCU.
            let is_dcu =
                crate::is_dcu_backend_name(std::env::var("XENGINE_BACKEND").ok().as_deref())
                    || std::path::Path::new("/opt/dtk").is_dir();
            command.env(
                "PYTORCH_CUDA_ALLOC_CONF",
                if is_dcu {
                    "expandable_segments:False"
                } else {
                    "expandable_segments:True"
                },
            );
        }
        if config.launch.attention_dp_width >= 1 {
            let dp_w = config.launch.attention_dp_width.clamp(1, 4);
            command.env("XENGINE_SCHEDULER_ATTENTION_DP_WIDTH", dp_w.to_string());
            if crate::is_effective_ascend_backend_from_env() {
                command.env("XENGINE_ASCEND_DP_SIZE", dp_w.to_string());
                command.env("XENGINE_ASCEND_DP_ATTN", if dp_w > 1 { "1" } else { "0" });
            }
        }
        command
            .env("XENGINE_SPEC_METHOD", config.speculative.method.as_str())
            .env(
                "XENGINE_NUM_SPEC_TOKENS",
                config.speculative.num_speculative_tokens.to_string(),
            )
            .env(
                "XENGINE_MAX_SPEC_BATCH_SIZE",
                config.speculative.max_spec_batch_size.to_string(),
            )
            .env(
                "XENGINE_SPEC_HIGH_BATCH_THRESHOLD",
                config.speculative.high_batch_threshold.to_string(),
            )
            .env(
                "XENGINE_SPEC_HIGH_BATCH_TOKENS",
                config.speculative.high_batch_num_tokens.to_string(),
            );
        // SAFETY: the closure only calls async-signal-safe `prctl` and `dup2`; the targets are
        // disjoint from normal descriptors and `dup2` clears CLOEXEC on the inherited descriptors.
        unsafe {
            command.pre_exec(move || {
                #[cfg(target_os = "linux")]
                {
                    let _ = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                }
                if libc::dup2(source_plan_fd, inherited_plan_fd) < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::dup2(source_done_fd, inherited_done_fd) < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::dup2(source_shm_fd, inherited_shm_fd) < 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = command.spawn().map_err(|error| {
            EngineError::Protocol(format!("failed to spawn GPU worker rank {rank}: {error}"))
        })?;
        workers.0.push(child);
    }
    Ok(workers)
}

fn validate_config(config: &EngineConfig) -> Result<()> {
    config
        .speculative
        .validate()
        .map_err(EngineError::Protocol)?;
    let expected_width = if config.speculative.enabled() {
        config.speculative.num_speculative_tokens + 1
    } else {
        6
    };
    if config.geometry.spec_verify_width as usize != expected_width {
        return Err(EngineError::Protocol(format!(
            "spec_verify_width={} does not match speculative K+1={expected_width}",
            config.geometry.spec_verify_width
        )));
    }
    if config.max_prefill_chunk == 0 {
        return Err(EngineError::Protocol(
            "max_prefill_chunk must be positive".to_owned(),
        ));
    }
    if config.steps == 0 {
        return Err(EngineError::Protocol("steps must be positive".to_owned()));
    }
    if config.token_counts.is_empty() || config.token_counts.contains(&0) {
        return Err(EngineError::Protocol(
            "token_counts must contain positive runtime values".to_owned(),
        ));
    }
    if config.launch.hidden_size == 0
        || config.launch.hidden_size % 32 != 0
        || config.launch.output_features < config.launch.router_experts
        || config.launch.router_experts == 0
        || config.launch.router_top_k == 0
        || config.launch.router_top_k > config.launch.router_experts
    {
        return Err(EngineError::Protocol(
            "invalid micro-step dimensions".to_owned(),
        ));
    }
    if config.ready_timeout.is_zero()
        || config.step_timeout.is_zero()
        || config.heartbeat_timeout.is_zero()
    {
        return Err(EngineError::Protocol(
            "timeouts must be positive".to_owned(),
        ));
    }
    if config.launch.num_recurrent_checkpoints > 255 {
        return Err(EngineError::Protocol(format!(
            "num_recurrent_checkpoints={} exceeds uint8 SHM replay_mask limit (255)",
            config.launch.num_recurrent_checkpoints
        )));
    }
    Ok(())
}

fn check_peer_states_and_heartbeats(
    arena: &SharedMemoryArena,
    world_size: usize,
    step_id: u64,
    initializing: bool,
    stall_limit: Duration,
    now: Instant,
    hb_tracker: &mut [(u64, Instant)],
) -> Result<()> {
    for (peer, tracker) in hb_tracker.iter_mut().enumerate().take(world_size) {
        let pstate = arena.worker_state(peer)?;
        let pstatus = pstate.status_code.load(Ordering::Acquire);
        let perror = pstate.error_code.load(Ordering::Acquire);
        if pstatus == WORKER_STATUS_ERROR || perror != 0 {
            return Err(EngineError::Protocol(format!(
                "rank {peer} reported worker error {perror} in phase {step_id}"
            )));
        }
        if !initializing {
            let cur_hb = pstate.heartbeat_ns.load(Ordering::Acquire);
            let pready = pstate.ready_step_id.load(Ordering::Acquire);
            if cur_hb != tracker.0 {
                *tracker = (cur_hb, now);
            } else if cur_hb != 0
                && pready < step_id
                && now.duration_since(tracker.1) >= stall_limit
            {
                let stalled_secs = now.duration_since(tracker.1).as_secs_f64();
                return Err(EngineError::Protocol(format!(
                    "rank {peer} heartbeat stalled for {stalled_secs:.2}s in phase {step_id}"
                )));
            }
        }
    }
    Ok(())
}

fn verify_rank_ready_state(
    arena: &SharedMemoryArena,
    rank: usize,
    step_id: u64,
    last_published_step: u64,
    initializing: bool,
) -> Result<()> {
    let state = arena.worker_state(rank)?;
    let status = state.status_code.load(Ordering::Acquire);
    let error_code = state.error_code.load(Ordering::Acquire);
    if status == WORKER_STATUS_ERROR || error_code != 0 {
        return Err(EngineError::Protocol(format!(
            "rank {rank} reported worker error {error_code} in phase {step_id}"
        )));
    }
    let ready_step = state.ready_step_id.load(Ordering::Acquire);
    let max_expected_step = last_published_step.max(step_id);
    let ahead_running = !initializing
        && status == WORKER_STATUS_RUNNING
        && last_published_step > step_id
        && ready_step >= step_id
        && ready_step <= max_expected_step;
    if !ahead_running {
        if !initializing && status == WORKER_STATUS_RUNNING {
            return Err(EngineError::Protocol(format!(
                "rank {rank} remained running in phase {step_id}"
            )));
        }
        if status != WORKER_STATUS_READY {
            return Err(EngineError::Protocol(format!(
                "rank {rank} has unexpected status {status} in phase {step_id}"
            )));
        }
    }
    if !initializing && (ready_step < step_id || ready_step > max_expected_step) {
        return Err(EngineError::Protocol(format!(
            "rank {rank} completed unexpected step {ready_step} in phase {step_id} (published up to {max_expected_step})"
        )));
    }
    Ok(())
}

fn slot(step_id: u64) -> usize {
    (step_id & 1) as usize
}

fn duration_us(duration: Duration) -> u64 {
    duration.as_micros().min(u128::from(u64::MAX)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_requires_consensus_and_safe_capacity() {
        let calibration = KvCalibration {
            utilization: 0.95,
            auto_swa: true,
        };
        let check = |reports: &[(u32, usize)]| calibration.validate(reports, 1024, 2048, 24, 128);
        assert_eq!(check(&[(1100, 96); 8]).expect("matching ranks"), (1100, 96));
        for invalid in [(0, 0), (1023, 96), (2049, 96), (1100, 24), (1100, 129)] {
            assert!(check(&[invalid; 8]).is_err());
        }
        assert!(check(&[]).is_err());
        assert!(check(&[(1100, 96), (1100, 97)]).is_err());
        assert!(check(&[(1100, 96), (1101, 96)]).is_err());
        let fixed = KvCalibration {
            auto_swa: false,
            ..calibration
        };
        assert!(fixed.validate(&[(1100, 96)], 1024, 2048, 24, 128).is_err());
        assert!(fixed.validate(&[(1100, 0)], 1024, 2048, 24, 0).is_ok());
    }

    #[test]
    fn percentiles_are_deterministic() {
        assert_eq!(percentile(&[10, 20, 30, 40], 50), 20);
        assert_eq!(percentile(&[10, 20, 30, 40], 95), 30);
        assert_eq!(percentile(&[], 99), 0);
    }

    #[test]
    fn slot_alternates_for_depth_one_overlap() {
        assert_eq!(slot(1), 1);
        assert_eq!(slot(2), 0);
        assert_eq!(slot(3), 1);
    }

    #[test]
    fn heartbeat_watchdog_detects_stalled_peer_without_false_positive_on_ready_peer() {
        let geom = xe_wire::ShmGeometry {
            world_size: 2,
            max_seqs: 2,
            max_step_tokens: 8,
            max_decoder_rows: 8,
            max_pages_per_seq: 4,
            page_block_tokens: 64,
            spec_verify_width: 1,
        };
        let layout = ShmLayout::compute(geom).expect("layout");
        let name = format!("xengine_hb_test_{}", std::process::id());
        let mut arena = SharedMemoryArena::create(&name, layout.total_bytes).expect("arena");
        arena.initialize(&layout).expect("init");
        arena.unlink_now().expect("unlink");

        let t0 = Instant::now();
        // Rank 0 finished step 5 (`ready_step_id = 5`); rank 1 is still on step 4 with hb=1000.
        arena
            .worker_state(0)
            .expect("r0")
            .heartbeat_ns
            .store(1000, Ordering::Release);
        arena
            .worker_state(0)
            .expect("r0")
            .ready_step_id
            .store(5, Ordering::Release);
        arena
            .worker_state(1)
            .expect("r1")
            .heartbeat_ns
            .store(2000, Ordering::Release);
        arena
            .worker_state(1)
            .expect("r1")
            .ready_step_id
            .store(4, Ordering::Release);

        let mut tracker = vec![(1000u64, t0), (2000u64, t0)];
        let limit = Duration::from_secs(5);

        // At t0 + 3s, neither rank exceeds the 5s stall limit.
        assert!(
            check_peer_states_and_heartbeats(
                &arena,
                2,
                5,
                false,
                limit,
                t0 + Duration::from_secs(3),
                &mut tracker,
            )
            .is_ok()
        );

        // Rank 1 advances heartbeat at t0 + 4s -> resets timer.
        arena
            .worker_state(1)
            .expect("r1")
            .heartbeat_ns
            .store(2500, Ordering::Release);
        assert!(
            check_peer_states_and_heartbeats(
                &arena,
                2,
                5,
                false,
                limit,
                t0 + Duration::from_secs(6),
                &mut tracker,
            )
            .is_ok()
        );

        // Rank 1 freezes after its heartbeat was observed at t0 + 6s -> detected at t0 + 11.5s (5.5s >= 5s),
        // while rank 0 (`ready_step_id = 5`) is not falsely flagged.
        let err = check_peer_states_and_heartbeats(
            &arena,
            2,
            5,
            false,
            limit,
            t0 + Duration::from_millis(11_500),
            &mut tracker,
        )
        .expect_err("stalled rank 1 must fail fast");
        assert!(
            err.to_string().contains("rank 1 heartbeat stalled"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn done_signal_backlog_preserves_prepublished_completions() {
        let geom = xe_wire::ShmGeometry {
            world_size: 1,
            max_seqs: 2,
            max_step_tokens: 8,
            max_decoder_rows: 8,
            max_pages_per_seq: 4,
            page_block_tokens: 16,
            spec_verify_width: 1,
        };
        let layout = ShmLayout::compute(geom).expect("layout");
        let shm_name = format!("xengine_prepub_done_{}", std::process::id());
        let mut arena = SharedMemoryArena::create(&shm_name, layout.total_bytes).expect("arena");
        arena.initialize(&layout).expect("init");
        arena.unlink_now().expect("unlink");

        let done_fd = EventFd::new().expect("eventfd");
        let mut pending_done = 0u64;

        // Simulate worker completing step 10 AND pre-published tail step 11 (`promise == false`)
        // before master drains `done_fd` for step 10.
        {
            let st = arena.worker_state(0).expect("r0");
            st.status_code.store(WORKER_STATUS_READY, Ordering::Release);
            st.ready_step_id.store(10, Ordering::Release);
            done_fd.write(1).expect("signal 10");

            st.ready_step_id.store(11, Ordering::Release);
            done_fd.write(1).expect("signal 11");
        }

        // Phase 10 (`last_published_step = 11`): coalesced read (`2`) must bank `1` signal
        // and accept `ready_step_id == 11` in `10..=11`.
        let signals = done_fd.read().expect("read coalesced");
        assert_eq!(signals, 2);
        pending_done += signals.saturating_sub(1);
        assert_eq!(pending_done, 1);
        verify_rank_ready_state(&arena, 0, 10, 11, false).expect("phase 10 valid");

        // Phase 11 (`last_published_step = 11`): banked signal resolves without blocking on empty fd.
        assert!(pending_done > 0);
        pending_done -= 1;
        assert_eq!(pending_done, 0);
        verify_rank_ready_state(&arena, 0, 11, 11, false).expect("phase 11 valid");

        // Rogue `ready_step_id` beyond `last_published_step` must still fail fast.
        arena
            .worker_state(0)
            .expect("r0")
            .ready_step_id
            .store(12, Ordering::Release);
        let err = verify_rank_ready_state(&arena, 0, 11, 11, false)
            .expect_err("step beyond published must fail");
        assert!(
            err.to_string().contains("completed unexpected step 12"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn adaptive_draft_policy_graph_bucket_free_slots_and_discontinuity() {
        let policy = AdaptiveDraftPolicy {
            enabled: true,
            max_draft_tokens: 0,
            graph_buckets: vec![1, 4, 8, 16, 32],
            cudagraph_limit: 32,
            verify_dense_curve: vec![
                (1, 1.0),
                (4, 1.5),
                (8, 2.5),
                (16, 4.0),
                (32, 7.0),
                (48, 14.0),
                (64, 18.0),
            ],
            draft_curve: vec![(1, 0.05), (4, 0.05), (8, 0.1)],
            kv_ms_per_token: 0.0,
            draft_kv_ms_per_token: 0.0,
            max_decode_kv_tokens: 0,
            acceptance_by_pos: [0.35, 0.35, 0.35, 0.1, 0.1, 0.1, 0.1],
            ema_alpha: 0.2,
            table: Vec::new(),
        };
        // Step function inside graph buckets: 2, 3, and 4 tokens all pad to bucket 4 (1.5 ms).
        assert_eq!(policy.bucket_tokens(2), 4);
        assert_eq!(policy.bucket_tokens(4), 4);
        assert!((policy.verify_dense_ms(2) - 1.5).abs() < 1e-9);
        assert!((policy.verify_dense_ms(3) - 1.5).abs() < 1e-9);
        assert!((policy.verify_dense_ms(4) - 1.5).abs() < 1e-9);
        // Above cudagraph_limit (32), no padding & continuous interpolation strictly above 32.
        assert_eq!(policy.bucket_tokens(56), 56);
        assert!((policy.verify_dense_ms(56) - 16.0).abs() < 1e-9);

        // N = 2 sequences: K=0 -> 2 tokens (bucket 4, 1.5ms), K=1 -> 4 tokens (bucket 4, 1.5ms!).
        // Zero marginal dense compute inside bucket 4 means K=1 easily beats K=0 despite modest p=0.35.
        // K=2 -> 6 tokens jumps to bucket 8 (2.5ms, +67% verify latency) for only +0.1225 expected tokens,
        // so optimal width stays at K=1!
        let k = policy.select_draft_width(2, 0, 5);
        assert_eq!(
            k, 1,
            "should exploit free slots inside graph bucket 4 without crossing into bucket 8"
        );
    }

    #[test]
    fn adaptive_draft_policy_high_kv_and_low_acceptance_bypass() {
        // 1. Low-acceptance bypass: when p_1 is near zero, draft overhead exceeds expected gain -> K=0.
        let low_acc = AdaptiveDraftPolicy {
            enabled: true,
            max_draft_tokens: 0,
            graph_buckets: vec![1, 4, 8, 16],
            cudagraph_limit: 16,
            verify_dense_curve: vec![(1, 1.0), (4, 1.2), (8, 2.0), (16, 4.0)],
            draft_curve: vec![(1, 0.4), (4, 0.5)],
            kv_ms_per_token: 0.0001,
            draft_kv_ms_per_token: 0.0,
            max_decode_kv_tokens: 0,
            acceptance_by_pos: [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02],
            ema_alpha: 0.1,
            table: Vec::new(),
        };
        assert_eq!(low_acc.select_draft_width(1, 1024, 5), 0);

        // 2. High-KV bypass via draft KV cost (autoregressive drafter reading large KV per step).
        let high_kv_cost = AdaptiveDraftPolicy {
            enabled: true,
            max_draft_tokens: 0,
            graph_buckets: vec![1, 4, 8, 16],
            cudagraph_limit: 16,
            verify_dense_curve: vec![(1, 1.0), (4, 1.0), (8, 1.0), (16, 1.0)],
            draft_curve: vec![(1, 0.1)],
            kv_ms_per_token: 0.00002,
            draft_kv_ms_per_token: 0.00005,
            max_decode_kv_tokens: 0,
            acceptance_by_pos: [0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.1],
            ema_alpha: 0.1,
            table: Vec::new(),
        };
        // Short KV -> drafts aggressively.
        assert!(high_kv_cost.select_draft_width(1, 512, 5) >= 2);
        // Very large KV -> autoregressive draft KV cost dominates -> bypasses to K=0.
        assert_eq!(high_kv_cost.select_draft_width(1, 500_000, 5), 0);

        // 3. Hard high-KV bypass threshold.
        let capped_kv = AdaptiveDraftPolicy {
            enabled: true,
            max_decode_kv_tokens: 32_768,
            verify_dense_curve: vec![(1, 1.0), (8, 1.0)],
            acceptance_by_pos: [0.9; 7],
            ..AdaptiveDraftPolicy::default()
        };
        assert!(capped_kv.select_draft_width(1, 16_384, 5) > 0);
        assert_eq!(capped_kv.select_draft_width(1, 32_769, 5), 0);
    }

    #[test]
    fn adaptive_draft_policy_ema_fit_and_disabled_backward_compatibility() {
        // Fit verify cost curve separating dense_ms and kv_ms_per_token.
        let samples = vec![
            (4, 1_000, 1.0 + 0.0002 * 1_000.0),
            (4, 11_000, 1.0 + 0.0002 * 11_000.0),
            (16, 1_000, 2.5 + 0.0002 * 1_000.0),
            (16, 11_000, 2.5 + 0.0002 * 11_000.0),
        ];
        let (curve, kv_ms) = AdaptiveDraftPolicy::fit_verify_cost_model(&samples);
        assert!((kv_ms - 0.0002).abs() < 1e-9);
        assert_eq!(curve.len(), 2);
        assert_eq!(curve[0].0, 4);
        assert!((curve[0].1 - 1.0).abs() < 1e-9);
        assert_eq!(curve[1].0, 16);
        assert!((curve[1].1 - 2.5).abs() < 1e-9);

        // Live EMA updates only positions reached conditionally.
        let mut cfg = SpeculativeConfig {
            method: SpeculativeMethod::Mtp,
            num_speculative_tokens: 4,
            high_batch_threshold: 8,
            high_batch_num_tokens: 2,
            adaptive: AdaptiveDraftPolicy {
                enabled: false,
                acceptance_by_pos: [0.5; 7],
                ema_alpha: 0.5,
                ..AdaptiveDraftPolicy::default()
            },
            ..SpeculativeConfig::default()
        };
        assert!(cfg.validate().is_ok());
        // Disabled adaptive preserves exact static behavior regardless of decode_kv_tokens.
        assert_eq!(cfg.effective_num_tokens_for_step(4, 999_999), 4);
        assert_eq!(cfg.effective_num_tokens_for_step(8, 999_999), 2);
        cfg.observe_acceptance(4, 0);
        assert_eq!(cfg.adaptive.acceptance_by_pos[0], 0.5);

        // Enabling adaptive updates EMA on reached positions only.
        cfg.adaptive.enabled = true;
        cfg.observe_acceptance(4, 2); // pos 0 -> 0.75, pos 1 -> 0.75, pos 2 -> 0.25, pos 3 untouched (0.5)
        assert!((cfg.adaptive.acceptance_by_pos[0] - 0.75).abs() < 1e-9);
        assert!((cfg.adaptive.acceptance_by_pos[1] - 0.75).abs() < 1e-9);
        assert!((cfg.adaptive.acceptance_by_pos[2] - 0.25).abs() < 1e-9);
        assert!((cfg.adaptive.acceptance_by_pos[3] - 0.5).abs() < 1e-9);
    }
}
