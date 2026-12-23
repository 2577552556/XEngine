// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Lock-free online serving metrics, logprob decoding, and lifecycle state enum.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{OnlineState, ServingEngine};

/// Prometheus histogram bucket upper bounds (seconds) for TTFT.
pub const TTFT_BUCKET_BOUNDS_SECS: [f64; 10] =
    [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];
pub(super) const TTFT_BUCKET_BOUNDS_US: [u64; 10] = [
    25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000,
    30_000_000,
];

/// Prometheus histogram bucket upper bounds (seconds) for TPOT / ITL.
pub const TPOT_BUCKET_BOUNDS_SECS: [f64; 10] =
    [0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5];
pub(super) const TPOT_BUCKET_BOUNDS_US: [u64; 10] = [
    5_000, 10_000, 15_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000,
];

/// Why a request finished (mirrors `xe_tokenizer::FinishReason` without a dependency edge).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopFinishReason {
    Length,
    StopToken,
    Cancelled,
    Failed,
}

/// Candidate token logprob entry for OpenAI `top_logprobs`.
#[derive(Debug, Clone, PartialEq)]
pub struct StepTopLogprob {
    pub token: u32,
    pub logprob: f32,
}

/// Token logprob diagnostics for one output token.
#[derive(Debug, Clone, PartialEq)]
pub struct StepLogprob {
    pub token: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<StepTopLogprob>,
}

/// Compute numerically stable log probabilities for the chosen token and top competitors.
pub fn compute_step_logprob(
    token: i32,
    token_logit_bits: u32,
    runner_up_token: i32,
    runner_up_logit_bits: u32,
    top_k_req: u32,
) -> StepLogprob {
    let z1 = f32::from_bits(token_logit_bits);
    let z2 = f32::from_bits(runner_up_logit_bits);
    let has_finite_runner_up = runner_up_token >= 0 && runner_up_token != token && z2.is_finite();
    let mut top_logprobs = Vec::new();

    let (lp1, lp2) = if has_finite_runner_up && z1.is_finite() {
        let max_z = z1.max(z2);
        let lse = max_z + ((z1 - max_z).exp() + (z2 - max_z).exp()).ln();
        let p1 = (z1 - lse).min(0.0);
        let p2 = (z2 - lse).min(0.0);
        (p1, p2)
    } else {
        (0.0, -100.0)
    };

    if top_k_req >= 1 {
        top_logprobs.push(StepTopLogprob {
            token: token as u32,
            logprob: lp1,
        });
        if has_finite_runner_up {
            top_logprobs.push(StepTopLogprob {
                token: runner_up_token as u32,
                logprob: lp2,
            });
        }
        top_logprobs.sort_by(|a, b| {
            b.logprob
                .partial_cmp(&a.logprob)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        top_logprobs.truncate(top_k_req as usize);
    }

    StepLogprob {
        token: token as u32,
        logprob: lp1,
        top_logprobs,
    }
}

/// Coarse engine lifecycle used by the HTTP probes (`nebula/docs/dev/xengine.md` §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EngineState {
    Starting = 0,
    Ready = 1,
    Draining = 2,
    Faulted = 3,
}

impl EngineState {
    pub fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Ready,
            2 => Self::Draining,
            3 => Self::Faulted,
            _ => Self::Starting,
        }
    }
}

/// Compact per-step Roofline telemetry sample exposed via `GET /admin/step-stats`
/// for Nebula's online `RooflineNnls` predictor and Phase 3 P/D planner.
#[derive(Debug, Clone, Copy, Default)]
pub struct StepRooflineSample {
    pub ts_ms: u64,
    pub is_decode: bool,
    pub batch_size: u32,
    pub uncached_tokens: u32,
    pub cached_tokens: u32,
    pub restored_tokens: u32,
    pub step_ms: f64,
}

pub(super) const MAX_ROOFLINE_STEP_SAMPLES: usize = 256;

/// Lock-free runtime metrics scraped by `GET /metrics`.
#[derive(Debug, Default)]
pub struct OnlineMetrics {
    pub waiting: AtomicU64,
    pub running: AtomicU64,
    pub kv_pages_used: AtomicU64,
    pub kv_pages_capacity: AtomicU64,
    pub kv_ledger_free: AtomicU64,
    pub kv_ledger_private: AtomicU64,
    pub kv_ledger_shared: AtomicU64,
    pub kv_ledger_draining: AtomicU64,
    pub kv_ledger_quarantined: AtomicU64,
    pub preemptions: AtomicU64,
    pub finished: AtomicU64,
    pub cancelled: AtomicU64,
    pub rejected_overloaded: AtomicU64,
    pub failed: AtomicU64,
    pub ttft_count: AtomicU64,
    pub ttft_micros: AtomicU64,
    pub ttft_buckets: [AtomicU64; 10],
    pub tpot_count: AtomicU64,
    pub tpot_micros: AtomicU64,
    pub tpot_buckets: [AtomicU64; 10],
    pub prefix_cache_queries: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
    pub prefix_cache_evictions: AtomicU64,
    pub apc_recurrent_checkpoints_used: AtomicU64,
    pub apc_recurrent_checkpoints_capacity: AtomicU64,
    pub apc_recurrent_internal_reclaims: AtomicU64,
    pub apc_evicted_unhit_leaves: AtomicU64,
    pub apc_evicted_reused_leaves: AtomicU64,
    pub apc_evicted_soft_pinned: AtomicU64,
    pub shared_l2_put_blocks: AtomicU64,
    pub shared_l2_pull_probes: AtomicU64,
    pub shared_l2_pull_hits_blocks: AtomicU64,
    pub shared_l2_pull_hits_tokens: AtomicU64,
    pub shared_l2_pull_misses: AtomicU64,
    pub triton_recompilations: AtomicU64,
    pub spec_decode_num_drafts: AtomicU64,
    pub spec_decode_num_draft_tokens: AtomicU64,
    pub spec_decode_num_accepted_tokens: AtomicU64,
    pub max_active: AtomicU64,
    pub step_prefill_count: AtomicU64,
    pub step_decode_count: AtomicU64,
    pub step_prefill_uncached_tokens: AtomicU64,
    pub step_prefill_cached_tokens: AtomicU64,
    pub step_prefill_restored_tokens: AtomicU64,
    pub step_decode_tokens: AtomicU64,
    pub step_duration_micros: AtomicU64,
    step_samples: Mutex<VecDeque<StepRooflineSample>>,
}

impl OnlineMetrics {
    pub fn record_step_roofline(&self, sample: StepRooflineSample) {
        let dur_us = (sample.step_ms.max(0.0) * 1_000.0) as u64;
        self.step_duration_micros
            .fetch_add(dur_us, Ordering::Relaxed);
        if sample.is_decode {
            self.step_decode_count.fetch_add(1, Ordering::Relaxed);
            self.step_decode_tokens
                .fetch_add(sample.batch_size as u64, Ordering::Relaxed);
        } else {
            self.step_prefill_count.fetch_add(1, Ordering::Relaxed);
            self.step_prefill_uncached_tokens
                .fetch_add(sample.uncached_tokens as u64, Ordering::Relaxed);
            self.step_prefill_cached_tokens
                .fetch_add(sample.cached_tokens as u64, Ordering::Relaxed);
            self.step_prefill_restored_tokens
                .fetch_add(sample.restored_tokens as u64, Ordering::Relaxed);
        }
        let mut ring = self
            .step_samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if ring.len() >= MAX_ROOFLINE_STEP_SAMPLES {
            ring.pop_front();
        }
        ring.push_back(sample);
    }

    pub fn recent_step_samples(&self) -> Vec<StepRooflineSample> {
        self.step_samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .copied()
            .collect()
    }
    pub fn kv_cache_usage(&self) -> f64 {
        let capacity = self.kv_pages_capacity.load(Ordering::Relaxed);
        if capacity == 0 {
            return 0.0;
        }
        let used = self.kv_pages_used.load(Ordering::Relaxed);
        (used as f64 / capacity as f64).clamp(0.0, 1.0)
    }

    pub fn observe_ttft_us(&self, us: u64) {
        self.ttft_count.fetch_add(1, Ordering::Relaxed);
        self.ttft_micros.fetch_add(us, Ordering::Relaxed);
        for (bound, bucket) in TTFT_BUCKET_BOUNDS_US.iter().zip(&self.ttft_buckets) {
            if us <= *bound {
                bucket.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    pub fn observe_tpot_us(&self, us: u64) {
        self.tpot_count.fetch_add(1, Ordering::Relaxed);
        self.tpot_micros.fetch_add(us, Ordering::Relaxed);
        for (bound, bucket) in TPOT_BUCKET_BOUNDS_US.iter().zip(&self.tpot_buckets) {
            if us <= *bound {
                bucket.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

pub(super) fn update_gauges(engine: &ServingEngine, online: &OnlineState, metrics: &OnlineMetrics) {
    metrics
        .waiting
        .store(online.waiting.len() as u64, Ordering::Relaxed);
    metrics
        .running
        .store(online.active.len() as u64, Ordering::Relaxed);
    let capacity = engine.kv_pool.capacity();
    metrics
        .kv_pages_capacity
        .store(capacity as u64, Ordering::Relaxed);
    metrics.kv_pages_used.store(
        capacity.saturating_sub(engine.reclaimable_kv_pages()) as u64,
        Ordering::Relaxed,
    );
    let lc = engine.ledger_counts();
    metrics
        .kv_ledger_free
        .store(lc.free as u64, Ordering::Relaxed);
    metrics
        .kv_ledger_private
        .store(lc.private as u64, Ordering::Relaxed);
    metrics
        .kv_ledger_shared
        .store(lc.shared as u64, Ordering::Relaxed);
    metrics
        .kv_ledger_draining
        .store(lc.draining as u64, Ordering::Relaxed);
    metrics
        .kv_ledger_quarantined
        .store(lc.quarantined as u64, Ordering::Relaxed);
    let (queries, hits, evictions) = engine.prefix_cache_counters();
    metrics
        .prefix_cache_queries
        .store(queries, Ordering::Relaxed);
    metrics.prefix_cache_hits.store(hits, Ordering::Relaxed);
    metrics
        .prefix_cache_evictions
        .store(evictions, Ordering::Relaxed);
    let (ckpt_used, ckpt_cap, ckpt_reclaims) = engine.apc_recurrent_checkpoint_stats();
    metrics
        .apc_recurrent_checkpoints_used
        .store(ckpt_used, Ordering::Relaxed);
    metrics
        .apc_recurrent_checkpoints_capacity
        .store(ckpt_cap, Ordering::Relaxed);
    metrics
        .apc_recurrent_internal_reclaims
        .store(ckpt_reclaims, Ordering::Relaxed);
    let ev_stats = engine.apc_eviction_stats();
    metrics
        .apc_evicted_unhit_leaves
        .store(ev_stats.unhit_leaves, Ordering::Relaxed);
    metrics
        .apc_evicted_reused_leaves
        .store(ev_stats.reused_leaves, Ordering::Relaxed);
    metrics
        .apc_evicted_soft_pinned
        .store(ev_stats.soft_pinned_leaves, Ordering::Relaxed);
    if let Some(l2) = engine.shared_l2_stats() {
        metrics
            .shared_l2_put_blocks
            .store(l2.put_blocks, Ordering::Relaxed);
        metrics
            .shared_l2_pull_probes
            .store(l2.pull_probes, Ordering::Relaxed);
        metrics
            .shared_l2_pull_hits_blocks
            .store(l2.pull_hits_blocks, Ordering::Relaxed);
        metrics
            .shared_l2_pull_hits_tokens
            .store(l2.pull_hits_tokens, Ordering::Relaxed);
        metrics
            .shared_l2_pull_misses
            .store(l2.pull_misses, Ordering::Relaxed);
    }
    metrics.triton_recompilations.store(
        u64::from(engine.coordinator.current_triton_recompilations()),
        Ordering::Relaxed,
    );
    metrics
        .max_active
        .fetch_max(online.active.len() as u64, Ordering::Relaxed);
}
