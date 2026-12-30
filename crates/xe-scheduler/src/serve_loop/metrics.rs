// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Lock-free online serving metrics, unified step/queued workload accounting,
//! engine idle/busy activity tracking, logprob decoding, and lifecycle state enum.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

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

/// Maximum speculative depth tracked per position (`position="1"..="7"`).
pub const MAX_SPEC_POSITION_DEPTH: usize = 7;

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

/// Fine-grained execution activity state of the serving loop (mirroring vLLM #69821).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EngineActivityState {
    Idle = 0,
    Executing = 1,
    Draining = 2,
}

impl EngineActivityState {
    pub fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Executing,
            2 => Self::Draining,
            _ => Self::Idle,
        }
    }
}

/// Point-in-time snapshot of lock-free engine idle/busy/draining activity counters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EngineActivitySnapshot {
    pub state: u8,
    pub is_idle: bool,
    pub idle_seconds_total: f64,
    /// Cumulative seconds spent actively executing steps (`EngineActivityState::Executing`).
    /// Mutually exclusive with `idle_seconds_total` and `draining_seconds_total`.
    pub busy_seconds_total: f64,
    /// Cumulative seconds spent in `EngineActivityState::Draining`.
    /// Mutually exclusive with `idle_seconds_total` and `busy_seconds_total`.
    pub draining_seconds_total: f64,
    pub idle_transitions_total: u64,
    pub last_completed_step_timestamp_seconds: f64,
}

#[derive(Debug)]
struct EngineActivityTracker {
    origin: Instant,
    state: AtomicU8,
    entered_ns: AtomicU64,
    idle_ns_total: AtomicU64,
    busy_ns_total: AtomicU64,
    draining_ns_total: AtomicU64,
    idle_transitions_total: AtomicU64,
    last_completed_step_timestamp_secs_bits: AtomicU64,
}

impl Default for EngineActivityTracker {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
            state: AtomicU8::new(EngineActivityState::Idle as u8),
            entered_ns: AtomicU64::new(0),
            idle_ns_total: AtomicU64::new(0),
            busy_ns_total: AtomicU64::new(0),
            draining_ns_total: AtomicU64::new(0),
            idle_transitions_total: AtomicU64::new(0),
            last_completed_step_timestamp_secs_bits: AtomicU64::new(0.0f64.to_bits()),
        }
    }
}

impl EngineActivityTracker {
    fn transition_to(&self, next: EngineActivityState, now: Instant) {
        let prev = EngineActivityState::from_u8(self.state.load(Ordering::Acquire));
        if prev == next {
            return;
        }
        let now_ns = now.saturating_duration_since(self.origin).as_nanos() as u64;
        let entered = self.entered_ns.swap(now_ns, Ordering::AcqRel);
        let elapsed_ns = now_ns.saturating_sub(entered);
        match prev {
            EngineActivityState::Idle => {
                self.idle_ns_total.fetch_add(elapsed_ns, Ordering::Relaxed);
            }
            EngineActivityState::Executing => {
                self.busy_ns_total.fetch_add(elapsed_ns, Ordering::Relaxed);
            }
            EngineActivityState::Draining => {
                self.draining_ns_total
                    .fetch_add(elapsed_ns, Ordering::Relaxed);
            }
        }
        if (prev == EngineActivityState::Idle) != (next == EngineActivityState::Idle) {
            self.idle_transitions_total.fetch_add(1, Ordering::Relaxed);
        }
        self.state.store(next as u8, Ordering::Release);
    }

    fn record_step_completed_at_unix_secs(&self, ts_secs: f64) {
        let safe = if ts_secs.is_finite() && ts_secs >= 0.0 {
            ts_secs
        } else {
            0.0
        };
        self.last_completed_step_timestamp_secs_bits
            .store(safe.to_bits(), Ordering::Relaxed);
    }

    fn snapshot_at(&self, now: Instant) -> EngineActivitySnapshot {
        let now_ns = now.saturating_duration_since(self.origin).as_nanos() as u64;
        let mut st = EngineActivityState::Idle;
        let mut idle_ns = 0u64;
        let mut busy_ns = 0u64;
        let mut draining_ns = 0u64;
        let mut transitions = 0u64;
        for _ in 0..4 {
            let entered1 = self.entered_ns.load(Ordering::Acquire);
            st = EngineActivityState::from_u8(self.state.load(Ordering::Acquire));
            let base_idle = self.idle_ns_total.load(Ordering::Relaxed);
            let base_busy = self.busy_ns_total.load(Ordering::Relaxed);
            let base_draining = self.draining_ns_total.load(Ordering::Relaxed);
            transitions = self.idle_transitions_total.load(Ordering::Relaxed);
            let entered2 = self.entered_ns.load(Ordering::Acquire);
            let live_ns = now_ns.saturating_sub(entered1);
            idle_ns = if st == EngineActivityState::Idle {
                base_idle.saturating_add(live_ns)
            } else {
                base_idle
            };
            busy_ns = if st == EngineActivityState::Executing {
                base_busy.saturating_add(live_ns)
            } else {
                base_busy
            };
            draining_ns = if st == EngineActivityState::Draining {
                base_draining.saturating_add(live_ns)
            } else {
                base_draining
            };
            if entered1 == entered2 {
                break;
            }
        }
        let last_ts = f64::from_bits(
            self.last_completed_step_timestamp_secs_bits
                .load(Ordering::Relaxed),
        );
        EngineActivitySnapshot {
            state: st as u8,
            is_idle: st == EngineActivityState::Idle,
            idle_seconds_total: idle_ns as f64 / 1e9,
            busy_seconds_total: busy_ns as f64 / 1e9,
            draining_seconds_total: draining_ns as f64 / 1e9,
            idle_transitions_total: transitions,
            last_completed_step_timestamp_seconds: last_ts,
        }
    }
}

/// Population variance from `(count, sum, sum_of_squares)` exact up to the final division.
#[inline]
pub fn population_variance_u128(count: usize, total: u128, total_squares: u128) -> f64 {
    if count == 0 {
        return 0.0;
    }
    let n = count as u128;
    let numer = n
        .saturating_mul(total_squares)
        .saturating_sub(total.saturating_mul(total));
    let denom = n.saturating_mul(n);
    numer as f64 / denom as f64
}

/// Unified per-step workload summary covering pure prefill, pure decode, and mixed steps.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepWorkload {
    pub ts_ms: u64,
    pub prefill_requests: u32,
    pub prefill_uncached_tokens: u32,
    pub prefill_cached_tokens: u32,
    pub prefill_restored_tokens: u32,
    pub decode_requests: u32,
    pub decode_kv_tokens: u64,
    pub var_decode_kv_tokens: f64,
    pub var_prefill_length: f64,
    pub draft_tokens: u32,
    pub verified_tokens: u32,
    pub accepted_tokens: u32,
    pub emitted_tokens: u32,
    pub scheduled_rows: u32,
    pub graph_rows: u32,
    pub step_wall_us: u64,
    pub is_mixed: bool,
}

/// Snapshot of requests waiting in the scheduler queue, split into prefill vs queued decode
/// (preempted / remote-KV) work with exact population length variances (mirroring vLLM's
/// `iteration_workload.py`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QueuedWorkload {
    pub num_prefill_requests: usize,
    pub sum_prefill_tokens: u64,
    pub var_prefill_length: f64,
    pub num_decode_requests: usize,
    pub sum_decode_kv_tokens: u64,
    pub var_decode_kv_tokens: f64,
}

/// Incremental O(1) tally of waiting queue prefill/decode counts, token sums, and length
/// variances. Each waiting request is remembered as counted so `discard` subtracts the
/// exact value added.
#[derive(Debug, Default)]
pub struct QueuedWorkloadTally {
    counted: HashMap<u64, (bool, u64)>,
    prefill: (usize, u128, u128),
    decode: (usize, u128, u128),
}

impl QueuedWorkloadTally {
    pub fn add(&mut self, request_id: u64, is_decode: bool, length: usize) {
        if self.counted.contains_key(&request_id) {
            self.discard(request_id);
        }
        let len_u64 = length as u64;
        let len_u128 = u128::from(len_u64);
        self.counted.insert(request_id, (is_decode, len_u64));
        let totals = if is_decode {
            &mut self.decode
        } else {
            &mut self.prefill
        };
        totals.0 += 1;
        totals.1 = totals.1.saturating_add(len_u128);
        totals.2 = totals.2.saturating_add(len_u128.saturating_mul(len_u128));
    }

    pub fn discard(&mut self, request_id: u64) {
        if let Some((is_decode, len_u64)) = self.counted.remove(&request_id) {
            let len_u128 = u128::from(len_u64);
            let totals = if is_decode {
                &mut self.decode
            } else {
                &mut self.prefill
            };
            totals.0 = totals.0.saturating_sub(1);
            totals.1 = totals.1.saturating_sub(len_u128);
            totals.2 = totals.2.saturating_sub(len_u128.saturating_mul(len_u128));
        }
    }

    pub fn refresh(&mut self, request_id: u64, is_decode: bool, length: usize) {
        if self.counted.contains_key(&request_id) {
            self.add(request_id, is_decode, length);
        }
    }

    pub fn clear(&mut self) {
        self.counted.clear();
        self.prefill = (0, 0, 0);
        self.decode = (0, 0, 0);
    }

    pub fn len(&self) -> usize {
        self.counted.len()
    }

    pub fn is_empty(&self) -> bool {
        self.counted.is_empty()
    }

    pub fn summary(&self) -> QueuedWorkload {
        QueuedWorkload {
            num_prefill_requests: self.prefill.0,
            sum_prefill_tokens: self.prefill.1.min(u128::from(u64::MAX)) as u64,
            var_prefill_length: population_variance_u128(
                self.prefill.0,
                self.prefill.1,
                self.prefill.2,
            ),
            num_decode_requests: self.decode.0,
            sum_decode_kv_tokens: self.decode.1.min(u128::from(u64::MAX)) as u64,
            var_decode_kv_tokens: population_variance_u128(
                self.decode.0,
                self.decode.1,
                self.decode.2,
            ),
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

#[derive(Debug, Copy, Clone)]
pub struct RequestShape {
    pub sequence: u64,
    pub ts_ms: u64,
    pub cached_len: usize,
    pub uncached_len: usize,
    pub output_len: usize,
    pub concurrency: usize,
    pub ttft_us: u64,
    pub decode_us: u64,
}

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
    pub first_token_splits: AtomicU64,
    pub first_schedule_wait_us: AtomicU64,
    pub schedule_to_first_token_us: AtomicU64,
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
    /// Per-position speculative proposals (`index 0` = position `"1"`, up to depth 7).
    pub spec_proposed_by_position: [AtomicU64; 8],
    /// Per-position speculative acceptances (`index 0` = position `"1"`, up to depth 7).
    pub spec_accepted_by_position: [AtomicU64; 8],
    pub max_active: AtomicU64,
    pub step_prefill_count: AtomicU64,
    pub step_decode_count: AtomicU64,
    pub step_mixed_count: AtomicU64,
    /// Speculative mixed plans staged before worker execution.
    pub spec_mixed_staged: AtomicU64,
    /// Speculative mixed attempts that staged a pure decode plan.
    pub spec_mixed_decode_fallback: AtomicU64,
    pub step_prefill_uncached_tokens: AtomicU64,
    pub step_prefill_cached_tokens: AtomicU64,
    pub step_prefill_restored_tokens: AtomicU64,
    pub step_decode_tokens: AtomicU64,
    pub step_decode_kv_tokens: AtomicU64,
    pub step_duration_micros: AtomicU64,
    pub prefill_only_micros: AtomicU64,
    pub decode_only_micros: AtomicU64,
    pub mixed_step_micros: AtomicU64,
    pub scheduled_prefill_requests: AtomicU64,
    pub scheduled_decode_requests: AtomicU64,
    pub scheduled_decode_kv_tokens: AtomicU64,
    pub scheduled_prefill_length_var_bits: AtomicU64,
    pub scheduled_decode_kv_var_bits: AtomicU64,
    pub last_step_scheduled_rows: AtomicU64,
    pub last_step_graph_rows: AtomicU64,
    pub queued_prefill_requests: AtomicU64,
    pub queued_prefill_tokens: AtomicU64,
    pub queued_prefill_length_var_bits: AtomicU64,
    pub queued_decode_requests: AtomicU64,
    pub queued_decode_kv_tokens: AtomicU64,
    pub queued_decode_kv_var_bits: AtomicU64,
    activity: EngineActivityTracker,
    pub(super) trace_every: u64,
    trace_count: AtomicU64,
    shapes: Mutex<VecDeque<RequestShape>>,
    step_samples: Mutex<VecDeque<StepRooflineSample>>,
    workload_samples: Mutex<VecDeque<StepWorkload>>,
}

impl OnlineMetrics {
    pub(super) fn configured() -> Self {
        Self {
            trace_every: std::env::var("XENGINE_TRACE_EVERY")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_default(),
            ..Self::default()
        }
    }

    pub(super) fn sample(
        &self,
        seq: &super::ActiveSequence,
        concurrency: usize,
    ) -> Option<RequestShape> {
        if self.trace_every == 0 || seq.generated_tokens.is_empty() {
            return None;
        }
        let first = seq.first_token_time?;
        let last = seq.last_token_time?;
        let n = self.trace_count.fetch_add(1, Ordering::Relaxed);
        if n % self.trace_every != 0 {
            return None;
        }
        Some(RequestShape {
            sequence: n / self.trace_every,
            ts_ms: xe_kv::now_unix_ms(),
            cached_len: seq.cached_prefix_tokens,
            uncached_len: seq
                .prompt_tokens
                .len()
                .checked_sub(seq.cached_prefix_tokens)?,
            output_len: seq.generated_tokens.len(),
            concurrency,
            ttft_us: first.duration_since(seq.permit_time).as_micros() as u64,
            decode_us: last.duration_since(first).as_micros() as u64,
        })
    }

    pub(super) fn record_shape(&self, sample: Option<RequestShape>, reason: LoopFinishReason) {
        if !matches!(
            reason,
            LoopFinishReason::Length | LoopFinishReason::StopToken
        ) {
            return;
        }
        let Some(row) = sample else {
            return;
        };
        if let Ok(mut ring) = self.shapes.try_lock() {
            if ring.len() >= 256 {
                ring.pop_front();
            }
            ring.push_back(row);
        }
    }

    pub fn recent_shapes(&self) -> Vec<RequestShape> {
        self.shapes
            .lock()
            .map(|r| r.iter().copied().collect())
            .unwrap_or_default()
    }

    pub fn trace_interval(&self) -> u64 {
        self.trace_every
    }

    /// Record unified per-step workload metrics, crediting both prefill and decode work in
    /// mixed steps while preserving backward-compatible `StepRooflineSample` history.
    pub fn record_step_workload(&self, workload: StepWorkload) {
        self.step_duration_micros
            .fetch_add(workload.step_wall_us, Ordering::Relaxed);
        if workload.is_mixed {
            self.mixed_step_micros
                .fetch_add(workload.step_wall_us, Ordering::Relaxed);
            self.step_mixed_count.fetch_add(1, Ordering::Relaxed);
            self.step_prefill_count.fetch_add(1, Ordering::Relaxed);
            self.step_decode_count.fetch_add(1, Ordering::Relaxed);
        } else if workload.prefill_requests > 0 {
            self.prefill_only_micros
                .fetch_add(workload.step_wall_us, Ordering::Relaxed);
            self.step_prefill_count.fetch_add(1, Ordering::Relaxed);
        } else if workload.decode_requests > 0 {
            self.decode_only_micros
                .fetch_add(workload.step_wall_us, Ordering::Relaxed);
            self.step_decode_count.fetch_add(1, Ordering::Relaxed);
        }

        if workload.prefill_requests > 0
            || workload.prefill_uncached_tokens > 0
            || workload.prefill_cached_tokens > 0
            || workload.prefill_restored_tokens > 0
        {
            self.step_prefill_uncached_tokens.fetch_add(
                u64::from(workload.prefill_uncached_tokens),
                Ordering::Relaxed,
            );
            self.step_prefill_cached_tokens
                .fetch_add(u64::from(workload.prefill_cached_tokens), Ordering::Relaxed);
            self.step_prefill_restored_tokens.fetch_add(
                u64::from(workload.prefill_restored_tokens),
                Ordering::Relaxed,
            );
        }
        if workload.decode_requests > 0 {
            self.step_decode_tokens
                .fetch_add(u64::from(workload.decode_requests), Ordering::Relaxed);
            self.step_decode_kv_tokens
                .fetch_add(workload.decode_kv_tokens, Ordering::Relaxed);
        }

        self.scheduled_prefill_requests
            .store(u64::from(workload.prefill_requests), Ordering::Relaxed);
        self.scheduled_decode_requests
            .store(u64::from(workload.decode_requests), Ordering::Relaxed);
        self.scheduled_decode_kv_tokens
            .store(workload.decode_kv_tokens, Ordering::Relaxed);
        self.scheduled_prefill_length_var_bits
            .store(workload.var_prefill_length.to_bits(), Ordering::Relaxed);
        self.scheduled_decode_kv_var_bits
            .store(workload.var_decode_kv_tokens.to_bits(), Ordering::Relaxed);
        self.last_step_scheduled_rows
            .store(u64::from(workload.scheduled_rows), Ordering::Relaxed);
        self.last_step_graph_rows
            .store(u64::from(workload.graph_rows), Ordering::Relaxed);

        let is_pure_decode = workload.prefill_requests == 0 && workload.decode_requests > 0;
        let batch_size = if is_pure_decode {
            workload.decode_requests
        } else {
            workload
                .prefill_requests
                .saturating_add(workload.decode_requests)
        };
        let roofline = StepRooflineSample {
            ts_ms: workload.ts_ms,
            is_decode: is_pure_decode,
            batch_size,
            uncached_tokens: workload.prefill_uncached_tokens,
            cached_tokens: workload.prefill_cached_tokens,
            restored_tokens: workload.prefill_restored_tokens,
            step_ms: workload.step_wall_us as f64 / 1_000.0,
        };
        {
            let mut ring = self
                .step_samples
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if ring.len() >= MAX_ROOFLINE_STEP_SAMPLES {
                ring.pop_front();
            }
            ring.push_back(roofline);
        }
        {
            let mut ring = self
                .workload_samples
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if ring.len() >= MAX_ROOFLINE_STEP_SAMPLES {
                ring.pop_front();
            }
            ring.push_back(workload);
        }
        self.record_step_completed_now();
    }

    pub fn record_step_roofline(&self, sample: StepRooflineSample) {
        let dur_us = (sample.step_ms.max(0.0) * 1_000.0) as u64;
        self.step_duration_micros
            .fetch_add(dur_us, Ordering::Relaxed);
        if sample.is_decode {
            self.decode_only_micros.fetch_add(dur_us, Ordering::Relaxed);
            self.step_decode_count.fetch_add(1, Ordering::Relaxed);
            self.step_decode_tokens
                .fetch_add(sample.batch_size as u64, Ordering::Relaxed);
        } else {
            self.prefill_only_micros
                .fetch_add(dur_us, Ordering::Relaxed);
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

    pub fn recent_step_workloads(&self) -> Vec<StepWorkload> {
        self.workload_samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .copied()
            .collect()
    }

    pub fn update_queued_workload(&self, q: QueuedWorkload) {
        self.queued_prefill_requests
            .store(q.num_prefill_requests as u64, Ordering::Relaxed);
        self.queued_prefill_tokens
            .store(q.sum_prefill_tokens, Ordering::Relaxed);
        self.queued_prefill_length_var_bits
            .store(q.var_prefill_length.to_bits(), Ordering::Relaxed);
        self.queued_decode_requests
            .store(q.num_decode_requests as u64, Ordering::Relaxed);
        self.queued_decode_kv_tokens
            .store(q.sum_decode_kv_tokens, Ordering::Relaxed);
        self.queued_decode_kv_var_bits
            .store(q.var_decode_kv_tokens.to_bits(), Ordering::Relaxed);
    }

    pub fn scheduled_prefill_length_variance(&self) -> f64 {
        f64::from_bits(
            self.scheduled_prefill_length_var_bits
                .load(Ordering::Relaxed),
        )
    }

    pub fn scheduled_decode_kv_variance(&self) -> f64 {
        f64::from_bits(self.scheduled_decode_kv_var_bits.load(Ordering::Relaxed))
    }

    pub fn queued_prefill_length_variance(&self) -> f64 {
        f64::from_bits(self.queued_prefill_length_var_bits.load(Ordering::Relaxed))
    }

    pub fn queued_decode_kv_variance(&self) -> f64 {
        f64::from_bits(self.queued_decode_kv_var_bits.load(Ordering::Relaxed))
    }

    /// Record per-position speculative draft proposals and acceptances (`num_drafts` proposed,
    /// `accepted_drafts` accepted excluding the bonus token). Position `"1"` maps to index `0`.
    pub fn record_spec_position_outcomes(&self, num_drafts: usize, accepted_drafts: usize) {
        let proposed = num_drafts.min(self.spec_proposed_by_position.len());
        let accepted = accepted_drafts.min(proposed);
        for counter in &self.spec_proposed_by_position[..proposed] {
            counter.fetch_add(1, Ordering::Relaxed);
        }
        for counter in &self.spec_accepted_by_position[..accepted] {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn transition_activity(&self, next: EngineActivityState) {
        self.activity.transition_to(next, Instant::now());
    }

    pub fn transition_activity_at(&self, next: EngineActivityState, now: Instant) {
        self.activity.transition_to(next, now);
    }

    pub fn record_step_completed_now(&self) {
        let ts_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        self.activity.record_step_completed_at_unix_secs(ts_secs);
    }

    pub fn record_step_completed_at_unix_secs(&self, ts_secs: f64) {
        self.activity.record_step_completed_at_unix_secs(ts_secs);
    }

    pub fn activity_snapshot(&self) -> EngineActivitySnapshot {
        self.activity.snapshot_at(Instant::now())
    }

    pub fn activity_snapshot_at(&self, now: Instant) -> EngineActivitySnapshot {
        self.activity.snapshot_at(now)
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
    metrics.update_queued_workload(online.queued_tally.summary());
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
