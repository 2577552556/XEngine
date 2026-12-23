// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Persistent online `ServeLoop` (Slice Z2 of the Nebula integration plan).
//!
//! This module is a child module of `serving`, reusing the exact `ActiveSequence`,
//! whole-request KV reservation, `stage_*`, and SHM harvest machinery of
//! [`ServingEngine`] while keeping the offline benchmark/parity paths untouched.
//!
//! Threading model:
//!
//! ```text
//!   HTTP handler ──submit()──► ServeLoopHandle ──channel──► ServeLoop thread
//!        │                         │                          │  (owns engine)
//!        └──── EventSink ◄── LoopEvent (token / finished) ◄────┘
//! ```
//!
//! Cancellation and caller stop-string completion are evaluated strictly at step
//! boundaries (after the in-flight GPU step converges), preserving `SlotLease` and
//! `BlockLease` RAII invariants and clearing any pre-staged next-step plan whenever
//! active batch membership changes.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::mpsc::{SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::*;

/// Prometheus histogram bucket upper bounds (seconds) for TTFT.
pub const TTFT_BUCKET_BOUNDS_SECS: [f64; 10] =
    [0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];
const TTFT_BUCKET_BOUNDS_US: [u64; 10] = [
    25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000,
    30_000_000,
];

/// Prometheus histogram bucket upper bounds (seconds) for TPOT / ITL.
pub const TPOT_BUCKET_BOUNDS_SECS: [f64; 10] =
    [0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5];
const TPOT_BUCKET_BOUNDS_US: [u64; 10] = [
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

/// Event pushed to the HTTP layer by the loop thread. Sinks must be non-blocking.
#[derive(Debug, Clone)]
pub enum LoopEvent {
    Token {
        request_id: u64,
        token: u32,
        logprob: Option<StepLogprob>,
        cached_tokens: usize,
    },
    Finished {
        request_id: u64,
        reason: LoopFinishReason,
        cached_tokens: usize,
    },
    Failed {
        request_id: u64,
        message: String,
    },
}

/// Non-blocking event sink created by the HTTP layer.
pub type EventSink = Arc<dyn Fn(LoopEvent) + Send + Sync>;

/// A request submitted to the loop.
pub struct SubmitRequest {
    pub prompt_tokens: Vec<i32>,
    /// Optional salted APC prefix-cache keys (used for multimodal spans; `None` uses `prompt_tokens`).
    pub cache_key_tokens: Option<Vec<i32>>,
    /// Optional RAII-managed staged multimodal payload for vision-enabled checkpoints.
    pub multimodal: Option<MultimodalRequestPayload>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub constraint: Option<Box<dyn TokenConstraint>>,
    /// Optional cross-node Shared L2 pull hint tokens parsed from `x-nebula-kv-pull-hint`.
    pub kv_pull_hint_tokens: usize,
    pub sink: EventSink,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SubmitError {
    /// Bounded waiting queue full or total in-flight request cap reached.
    Overloaded,
    /// Request exceeds configured KV page geometry and could never be admitted.
    InvalidDemand(String),
    /// Instance is starting / draining / faulted / shut down.
    Unavailable(EngineState),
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

const MAX_ROOFLINE_STEP_SAMPLES: usize = 256;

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

struct OnlineSequenceMeta {
    sink: EventSink,
    first_token_observed: bool,
    last_token_time: Option<Instant>,
}

struct OnlineState {
    waiting: VecDeque<PendingRequest>,
    active: Vec<ActiveSequence>,
    slot_to_active: Vec<usize>,
    meta: HashMap<u64, OnlineSequenceMeta>,
    cancelled: HashSet<u64>,
    completed_stops: HashSet<u64>,
    draining_finished: HashMap<u64, LoopFinishReason>,
    eos_tokens: Vec<u32>,
    next_request_id: u64,
    max_waiting: usize,
    pre_staged: Option<u64>,
    published_ahead: Option<(u64, bool)>,
    pp_1f1b_split: Option<(usize, bool)>,
    consecutive_prefills: usize,
    steps: u64,
    prev_l2_restored_tokens: u64,
    ep_update_pending: bool,
    pending: Arc<AtomicU64>,
    harvest_scratch: Vec<HarvestedOutput>,
}

struct PendingHotReload {
    manifest_path: String,
    flush_prefix_cache: bool,
    reply: SyncSender<std::result::Result<(), String>>,
}

struct PendingEpReplicaUpdate {
    active_extra_replicas: u32,
    participating_nodes: u32,
    reply: SyncSender<std::result::Result<(), String>>,
}

type SubmitReplyCallback = Box<dyn FnOnce(std::result::Result<u64, SubmitError>) + Send>;

struct SubmitReplySlot {
    callback: Option<SubmitReplyCallback>,
    pending: Arc<AtomicU64>,
    state: Arc<AtomicU8>,
}

impl SubmitReplySlot {
    fn new(callback: SubmitReplyCallback, pending: Arc<AtomicU64>, state: Arc<AtomicU8>) -> Self {
        Self {
            callback: Some(callback),
            pending,
            state,
        }
    }

    fn send(mut self, result: std::result::Result<u64, SubmitError>) {
        if result.is_err() {
            self.pending.fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(cb) = self.callback.take() {
            cb(result);
        }
    }
}

impl Drop for SubmitReplySlot {
    fn drop(&mut self) {
        if let Some(cb) = self.callback.take() {
            self.pending.fetch_sub(1, Ordering::Relaxed);
            let cur = EngineState::from_u8(self.state.load(Ordering::Acquire));
            cb(Err(SubmitError::Unavailable(cur)));
        }
    }
}

enum LoopCommand {
    Submit(SubmitRequest, SubmitReplySlot),
    Cancel(u64),
    CompleteStop(u64),
    Drain,
    HotReload {
        manifest_path: String,
        flush_prefix_cache: bool,
        reply: SyncSender<std::result::Result<(), String>>,
    },
    UpdateEpReplicas {
        active_extra_replicas: u32,
        participating_nodes: u32,
        reply: SyncSender<std::result::Result<(), String>>,
    },
    Shutdown,
}

/// Handle cloned into the HTTP layer.
#[derive(Clone)]
pub struct ServeLoopHandle {
    tx: Arc<Mutex<SyncSender<LoopCommand>>>,
    state: Arc<AtomicU8>,
    metrics: Arc<OnlineMetrics>,
    thread: Arc<Mutex<Option<std::thread::JoinHandle<()>>>>,
    pending: Arc<AtomicU64>,
    max_in_flight_total: u64,
    page_block_tokens: usize,
    max_pages_per_seq: usize,
    kv_capacity: usize,
}

impl ServeLoopHandle {
    pub fn state(&self) -> EngineState {
        EngineState::from_u8(self.state.load(Ordering::Acquire))
    }

    pub fn state_arc(&self) -> Arc<AtomicU8> {
        Arc::clone(&self.state)
    }

    pub fn set_state(&self, state: EngineState) {
        self.state.store(state as u8, Ordering::Release);
    }

    pub fn metrics(&self) -> Arc<OnlineMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Non-blocking submission delivering the loop-assigned request id (or typed admission error)
    /// to `reply` as soon as the serve-loop thread drains its command queue.
    ///
    /// Async HTTP handlers must use this entry point paired with an async oneshot channel so Tokio
    /// worker threads never block behind an in-flight GPU/NPU step.
    pub fn submit_with_reply<F>(
        &self,
        request: SubmitRequest,
        reply: F,
    ) -> std::result::Result<(), SubmitError>
    where
        F: FnOnce(std::result::Result<u64, SubmitError>) + Send + 'static,
    {
        let cur_state = self.state();
        if cur_state != EngineState::Ready {
            return Err(SubmitError::Unavailable(cur_state));
        }
        let target_output_len = request.max_new_tokens.max(1);
        if let Err(err) = validate_request_kv_demand_with_limits(
            std::iter::once((request.prompt_tokens.len(), target_output_len)),
            self.page_block_tokens,
            self.max_pages_per_seq,
            self.kv_capacity,
        ) {
            return Err(SubmitError::InvalidDemand(err.to_string()));
        }

        // Contract §4.2: bounded waiting queue + active slots exhaustion returns 429, never 5xx.
        let in_flight = self.pending.fetch_add(1, Ordering::Relaxed);
        if in_flight >= self.max_in_flight_total {
            self.pending.fetch_sub(1, Ordering::Relaxed);
            self.metrics
                .rejected_overloaded
                .fetch_add(1, Ordering::Relaxed);
            return Err(SubmitError::Overloaded);
        }
        let slot = SubmitReplySlot::new(
            Box::new(reply),
            Arc::clone(&self.pending),
            Arc::clone(&self.state),
        );
        let guard = match self.tx.lock() {
            Ok(g) => g,
            Err(_) => return Err(SubmitError::Unavailable(self.state())),
        };
        match guard.try_send(LoopCommand::Submit(request, slot)) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_cmd)) => {
                self.metrics
                    .rejected_overloaded
                    .fetch_add(1, Ordering::Relaxed);
                Err(SubmitError::Overloaded)
            }
            Err(TrySendError::Disconnected(_cmd)) => Err(SubmitError::Unavailable(self.state())),
        }
    }

    /// Submit a request synchronously. For non-async callers and unit tests; async HTTP endpoints
    /// use [`Self::submit_with_reply`] so Tokio worker threads never block during active steps.
    pub fn submit(&self, request: SubmitRequest) -> std::result::Result<u64, SubmitError> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.submit_with_reply(request, move |res| {
            let _ = reply_tx.send(res);
        })?;
        reply_rx
            .recv()
            .unwrap_or_else(|_| Err(SubmitError::Unavailable(self.state())))
    }

    /// Cancel an in-flight or queued request due to client disconnect / timeout / backpressure.
    pub fn cancel(&self, request_id: u64) {
        if let Ok(guard) = self.tx.lock() {
            let _ = guard.try_send(LoopCommand::Cancel(request_id));
        }
    }

    /// Reclaim an active sequence that matched a caller-supplied `stop` string (`outcome="finished"`).
    pub fn complete_stop(&self, request_id: u64) {
        if let Ok(guard) = self.tx.lock() {
            let _ = guard.try_send(LoopCommand::CompleteStop(request_id));
        }
    }

    /// Enter `Draining`: reject new admissions while keeping workers, `/health == 200`,
    /// and `/metrics` alive until [`Self::shutdown`] is invoked on process termination.
    pub fn drain(&self) {
        let _ = self.state.compare_exchange(
            EngineState::Ready as u8,
            EngineState::Draining as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        if let Ok(guard) = self.tx.lock() {
            let _ = guard.try_send(LoopCommand::Drain);
        }
    }

    /// Execute a weight-resident worker hot-reload manifest across all ranks once active
    /// in-flight sequences have drained cleanly at a step boundary.
    pub fn hot_reload(
        &self,
        manifest_path: String,
        flush_prefix_cache: bool,
    ) -> std::result::Result<(), String> {
        let cur_state = self.state();
        if cur_state != EngineState::Ready {
            return Err(format!(
                "engine is not ready for hot reload ({cur_state:?})"
            ));
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        {
            let guard = self
                .tx
                .lock()
                .map_err(|_| "serve loop command channel poisoned".to_owned())?;
            guard
                .try_send(LoopCommand::HotReload {
                    manifest_path,
                    flush_prefix_cache,
                    reply: reply_tx,
                })
                .map_err(|err| format!("failed to enqueue hot reload: {err}"))?;
        }
        reply_rx
            .recv()
            .unwrap_or_else(|_| Err("serve loop exited before completing hot reload".to_owned()))
    }

    /// Update active Node-Scoped EP dispatch LUT replicas across all workers in-place at the next
    /// step boundary without draining active sequences or migrating weights.
    pub fn update_ep_active_extra_replicas(
        &self,
        active_extra_replicas: u32,
        participating_nodes: u32,
    ) -> std::result::Result<(), String> {
        let cur_state = self.state();
        if cur_state != EngineState::Ready {
            return Err(format!(
                "engine is not ready for EP replica update ({cur_state:?})"
            ));
        }
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        {
            let guard = self
                .tx
                .lock()
                .map_err(|_| "serve loop command channel poisoned".to_owned())?;
            guard
                .try_send(LoopCommand::UpdateEpReplicas {
                    active_extra_replicas,
                    participating_nodes: participating_nodes.max(1),
                    reply: reply_tx,
                })
                .map_err(|err| format!("failed to enqueue EP replica update: {err}"))?;
        }
        reply_rx.recv().unwrap_or_else(|_| {
            Err("serve loop exited before completing EP replica update".to_owned())
        })
    }

    /// Stop the loop thread (cancelling any remaining requests) and tear down the engine.
    pub fn shutdown(&self) {
        let _ = self.state.compare_exchange(
            EngineState::Ready as u8,
            EngineState::Draining as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        if let Ok(guard) = self.tx.lock() {
            let _ = guard.try_send(LoopCommand::Shutdown);
        }
    }

    pub fn is_running(&self) -> bool {
        self.thread
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }

    /// Wait for the loop thread to finish (call after [`Self::shutdown`]).
    pub fn join(&self, timeout: Duration) -> bool {
        let handle = self.thread.lock().ok().and_then(|mut guard| guard.take());
        let Some(handle) = handle else {
            return true;
        };
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if handle.is_finished() {
                let _ = handle.join();
                return true;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        false
    }
}

/// Configuration for the online loop (EOS ids + bounded queue size).
#[derive(Debug, Clone)]
pub struct OnlineConfig {
    pub eos_token_ids: Vec<u32>,
    pub max_waiting_requests: usize,
}

/// Spawn the persistent online loop around an already-launched [`ServingEngine`].
pub fn spawn(engine: ServingEngine, config: OnlineConfig) -> ServeLoopHandle {
    let state = Arc::new(AtomicU8::new(EngineState::Ready as u8));
    spawn_with_state(engine, config, state)
}

/// Spawn the persistent online loop sharing `state` directly with the HTTP probe state.
pub fn spawn_with_state(
    engine: ServingEngine,
    config: OnlineConfig,
    state: Arc<AtomicU8>,
) -> ServeLoopHandle {
    let geometry = engine.coordinator.config().geometry;
    let max_seqs = geometry.max_seqs as usize;
    let max_waiting = config.max_waiting_requests.max(1);
    let kv_capacity = engine
        .kv_pool
        .capacity()
        .saturating_sub(engine.loading_area_pages());
    let cmd_capacity = (max_seqs + max_waiting).saturating_mul(2).max(32);
    let (tx, rx) = std::sync::mpsc::sync_channel::<LoopCommand>(cmd_capacity);
    let metrics = Arc::new(OnlineMetrics::default());
    let pending = Arc::new(AtomicU64::new(0));
    let handle = ServeLoopHandle {
        tx: Arc::new(Mutex::new(tx)),
        state: Arc::clone(&state),
        metrics: Arc::clone(&metrics),
        thread: Arc::new(Mutex::new(None)),
        pending: Arc::clone(&pending),
        max_in_flight_total: (max_seqs + max_waiting) as u64,
        page_block_tokens: geometry.page_block_tokens.max(1) as usize,
        max_pages_per_seq: geometry.max_pages_per_seq.max(1) as usize,
        kv_capacity,
    };
    let loop_state = Arc::clone(&state);
    let loop_metrics = Arc::clone(&metrics);
    let thread = std::thread::Builder::new()
        .name("xengine-serve-loop".to_owned())
        .spawn(move || run_loop(engine, config, rx, loop_state, loop_metrics, pending))
        .expect("spawn serve loop thread");
    if let Ok(mut guard) = handle.thread.lock() {
        *guard = Some(thread);
    }
    handle
}

fn run_loop(
    mut engine: ServingEngine,
    config: OnlineConfig,
    rx: std::sync::mpsc::Receiver<LoopCommand>,
    state: Arc<AtomicU8>,
    metrics: Arc<OnlineMetrics>,
    pending: Arc<AtomicU64>,
) {
    let capacity = engine.kv_pool.capacity();
    metrics
        .kv_pages_capacity
        .store(capacity as u64, Ordering::Relaxed);
    let max_seqs = engine.coordinator.config().geometry.max_seqs as usize;
    let mut online = OnlineState {
        waiting: VecDeque::new(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: config.eos_token_ids,
        next_request_id: 1,
        max_waiting: config.max_waiting_requests.max(1),
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 0,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending,
        harvest_scratch: Vec::with_capacity(max_seqs),
    };
    let single_dp_gap = std::env::var("XENGINE_IDLE_BURST_GAP_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_micros)
        .unwrap_or(engine.idle_burst_gap);
    let first_gap = std::env::var("XENGINE_IDLE_FIRST_GAP_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_micros)
        .unwrap_or(if engine.idle_first_gap.is_zero() {
            single_dp_gap
        } else {
            engine.idle_first_gap
        })
        .min(single_dp_gap);
    let idle = Duration::from_millis(2);
    let mut draining = EngineState::from_u8(state.load(Ordering::Acquire)) == EngineState::Draining;
    let mut shutting_down = false;
    let mut fault: Option<String> = None;
    let mut pending_hot_reloads: VecDeque<PendingHotReload> = VecDeque::new();
    let mut pending_ep_updates: VecDeque<PendingEpReplicaUpdate> = VecDeque::new();
    let mut held_waiting: VecDeque<PendingRequest> = VecDeque::new();
    let mut prefetched_cmd: Option<LoopCommand> = None;

    loop {
        loop {
            let next_cmd = if let Some(cmd) = prefetched_cmd.take() {
                Ok(cmd)
            } else {
                match rx.try_recv() {
                    Ok(cmd) => Ok(cmd),
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        let can_coalesce = !draining
                            && !shutting_down
                            && online.published_ahead.is_none()
                            && online.pre_staged.is_none()
                            && pending_hot_reloads.is_empty()
                            && pending_ep_updates.is_empty();
                        let rem = if can_coalesce {
                            let cfg = engine.coordinator.config();
                            let chunk_cap = cfg.max_prefill_chunk.max(1);
                            let queued_prefill_tokens: usize = online
                                .waiting
                                .iter()
                                .map(|req| req.prompt_tokens.len().clamp(1, chunk_cap))
                                .sum();
                            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                                single_dp_gap,
                                first_gap,
                                attention_dp_width: engine.attention_dp_width(),
                                max_prefill_coalesce_wait_ms: engine.max_prefill_coalesce_wait_ms,
                                max_seqs,
                                max_waiting: online.max_waiting,
                                queued_prefill_tokens,
                                max_step_tokens: (cfg.geometry.max_step_tokens as usize).max(1),
                                active_empty: online.active.is_empty(),
                                waiting_len: online.waiting.len(),
                                front_elapsed: online
                                    .waiting
                                    .front()
                                    .map(|req| req.submit_time.elapsed()),
                                last_elapsed: online
                                    .waiting
                                    .back()
                                    .map(|req| req.submit_time.elapsed()),
                            })
                        } else {
                            None
                        };
                        match rem {
                            Some(wait_dur) => match rx.recv_timeout(wait_dur) {
                                Ok(cmd) => Ok(cmd),
                                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                    Err(std::sync::mpsc::TryRecvError::Empty)
                                }
                                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                                    Err(std::sync::mpsc::TryRecvError::Disconnected)
                                }
                            },
                            None => Err(std::sync::mpsc::TryRecvError::Empty),
                        }
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        Err(std::sync::mpsc::TryRecvError::Disconnected)
                    }
                }
            };
            match next_cmd {
                Ok(LoopCommand::Submit(request, reply)) => {
                    let cur_state = EngineState::from_u8(state.load(Ordering::Acquire));
                    let result = if draining || shutting_down || cur_state != EngineState::Ready {
                        let unavailable = if cur_state == EngineState::Ready {
                            EngineState::Draining
                        } else {
                            cur_state
                        };
                        Err(SubmitError::Unavailable(unavailable))
                    } else if online.waiting.len() >= online.max_waiting {
                        metrics.rejected_overloaded.fetch_add(1, Ordering::Relaxed);
                        Err(SubmitError::Overloaded)
                    } else {
                        let request_id = online.next_request_id;
                        online.next_request_id += 1;
                        let now = Instant::now();
                        online.meta.insert(
                            request_id,
                            OnlineSequenceMeta {
                                sink: request.sink,
                                first_token_observed: false,
                                last_token_time: None,
                            },
                        );
                        engine.register_kv_pull_hint(
                            request_id as usize,
                            request.kv_pull_hint_tokens,
                        );
                        online.waiting.push_back(PendingRequest {
                            request_id: request_id as usize,
                            prompt_tokens: request.prompt_tokens,
                            cache_key_tokens: request.cache_key_tokens,
                            multimodal: request.multimodal,
                            target_output_len: request.max_new_tokens.max(1),
                            sampling: request.sampling,
                            constraint: request.constraint,
                            permit_time: now,
                            submit_time: now,
                        });
                        Ok(request_id)
                    };
                    reply.send(result);
                }
                Ok(LoopCommand::Cancel(request_id)) => {
                    online.cancelled.insert(request_id);
                }
                Ok(LoopCommand::CompleteStop(request_id)) => {
                    online.completed_stops.insert(request_id);
                }
                Ok(LoopCommand::Drain) => {
                    draining = true;
                }
                Ok(LoopCommand::HotReload {
                    manifest_path,
                    flush_prefix_cache,
                    reply,
                }) => {
                    if draining || shutting_down {
                        let _ = reply.send(Err("engine is draining or shutting down".to_owned()));
                    } else {
                        pending_hot_reloads.push_back(PendingHotReload {
                            manifest_path,
                            flush_prefix_cache,
                            reply,
                        });
                        while let Some(req) = online.waiting.pop_front() {
                            held_waiting.push_back(req);
                        }
                    }
                }
                Ok(LoopCommand::UpdateEpReplicas {
                    active_extra_replicas,
                    participating_nodes,
                    reply,
                }) => {
                    if draining || shutting_down {
                        let _ = reply.send(Err("engine is draining or shutting down".to_owned()));
                    } else {
                        pending_ep_updates.push_back(PendingEpReplicaUpdate {
                            active_extra_replicas,
                            participating_nodes,
                            reply,
                        });
                    }
                }
                Ok(LoopCommand::Shutdown) => {
                    draining = true;
                    shutting_down = true;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    draining = true;
                    shutting_down = true;
                    break;
                }
            }
        }

        if shutting_down {
            while let Some(item) = pending_hot_reloads.pop_front() {
                let _ = item.reply.send(Err("engine shutting down".to_owned()));
            }
            while let Some(item) = pending_ep_updates.pop_front() {
                let _ = item.reply.send(Err("engine shutting down".to_owned()));
            }
            while let Some(req) = held_waiting.pop_front() {
                online.waiting.push_back(req);
            }
            // Drain deadline reached or process exiting: cancel all remaining queued/active work.
            for req in &online.waiting {
                online.cancelled.insert(req.request_id as u64);
            }
            for seq in &online.active {
                online.cancelled.insert(seq.request_id as u64);
            }
        }

        let geometry = engine.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let dummy_page = dummy_page_value(&engine);
        let mut page_table = ShadowPageTableHandle::new(
            &mut engine.shadow_page_table,
            &mut engine.dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        match reclaim_stopped_and_cancelled(
            &mut page_table,
            Some(&mut engine.ledger),
            &mut online,
            &metrics,
        ) {
            Ok(true) => update_gauges(&engine, &online, &metrics),
            Ok(false) => {}
            Err(err) => {
                fault = Some(err.to_string());
                break;
            }
        }

        if shutting_down
            && online.published_ahead.is_none()
            && online.active.is_empty()
            && online.waiting.is_empty()
        {
            break;
        }

        online.ep_update_pending = !pending_ep_updates.is_empty();
        if !pending_ep_updates.is_empty() && online.published_ahead.is_none() {
            online.pre_staged = None;
            while let Some(item) = pending_ep_updates.pop_front() {
                match engine.execute_update_ep_replicas(
                    item.active_extra_replicas,
                    item.participating_nodes,
                ) {
                    Ok(()) => {
                        let _ = item.reply.send(Ok(()));
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        let _ = item.reply.send(Err(msg.clone()));
                        if engine.coordinator.check_workers_healthy().is_err() {
                            fault = Some(msg);
                            break;
                        }
                    }
                }
            }
            online.ep_update_pending = !pending_ep_updates.is_empty();
            if fault.is_some() {
                while let Some(item) = pending_ep_updates.pop_front() {
                    let _ = item
                        .reply
                        .send(Err("engine faulted during EP replica update".to_owned()));
                }
                break;
            }
            update_gauges(&engine, &online, &metrics);
            continue;
        }

        if !pending_hot_reloads.is_empty() {
            while let Some(req) = online.waiting.pop_front() {
                held_waiting.push_back(req);
            }
            if online.published_ahead.is_none() && online.active.is_empty() {
                online.pre_staged = None;
                while let Some(item) = pending_hot_reloads.pop_front() {
                    match engine
                        .execute_reload_forward(&item.manifest_path, item.flush_prefix_cache)
                    {
                        Ok(()) => {
                            let _ = item.reply.send(Ok(()));
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            let _ = item.reply.send(Err(msg.clone()));
                            if engine.coordinator.check_workers_healthy().is_err() {
                                fault = Some(msg);
                                break;
                            }
                        }
                    }
                }
                while let Some(req) = held_waiting.pop_back() {
                    online.waiting.push_front(req);
                }
                if fault.is_some() {
                    while let Some(item) = pending_hot_reloads.pop_front() {
                        let _ = item
                            .reply
                            .send(Err("engine faulted during hot reload".to_owned()));
                    }
                    break;
                }
                update_gauges(&engine, &online, &metrics);
                continue;
            }
        }

        if online.published_ahead.is_none() && online.active.is_empty() && online.waiting.is_empty()
        {
            if let Err(err) = engine.coordinator.check_workers_healthy() {
                fault = Some(err.to_string());
                break;
            }
            update_gauges(&engine, &online, &metrics);
            match rx.recv_timeout(idle) {
                Ok(cmd) => {
                    prefetched_cmd = Some(cmd);
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    draining = true;
                    shutting_down = true;
                }
            }
            continue;
        }

        match online_step(&mut engine, &mut online, &metrics) {
            Ok(true) => {
                update_gauges(&engine, &online, &metrics);
            }
            Ok(false) => {
                if let Err(err) = engine.coordinator.check_workers_healthy() {
                    fault = Some(err.to_string());
                    break;
                }
                update_gauges(&engine, &online, &metrics);
                std::thread::sleep(idle);
            }
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        }
    }

    if let Some(message) = fault {
        eprintln!("xengine_serve engine faulted: {message}");
        engine.poisoned = true;
        state.store(EngineState::Faulted as u8, Ordering::Release);
        fail_all(&mut online, &metrics, &message);
        update_gauges(&engine, &online, &metrics);
        online.metrics_waiting_zero(&metrics);
        // Skip graceful shutdown on fault: `Drop` signals SHM abort and reaps workers immediately.
        drop(engine);
        return;
    }

    update_gauges(&engine, &online, &metrics);
    online.metrics_waiting_zero(&metrics);
    if engine.shutdown().is_err() {
        state.store(EngineState::Faulted as u8, Ordering::Release);
    } else if state.load(Ordering::Acquire) != EngineState::Faulted as u8 {
        state.store(EngineState::Draining as u8, Ordering::Release);
    }
}

impl OnlineState {
    fn metrics_waiting_zero(&self, metrics: &OnlineMetrics) {
        metrics.waiting.store(0, Ordering::Relaxed);
        metrics.running.store(0, Ordering::Relaxed);
    }
}

fn update_gauges(engine: &ServingEngine, online: &OnlineState, metrics: &OnlineMetrics) {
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

fn emit(online: &OnlineState, event: LoopEvent) {
    let request_id = match &event {
        LoopEvent::Token { request_id, .. }
        | LoopEvent::Finished { request_id, .. }
        | LoopEvent::Failed { request_id, .. } => *request_id,
    };
    if let Some(meta) = online.meta.get(&request_id) {
        let terminal = matches!(event, LoopEvent::Finished { .. } | LoopEvent::Failed { .. });
        (meta.sink)(event);
        if terminal {
            online.pending.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

fn fail_all(online: &mut OnlineState, metrics: &OnlineMetrics, message: &str) {
    for request_id in online.meta.keys().copied().collect::<Vec<_>>() {
        emit(
            online,
            LoopEvent::Failed {
                request_id,
                message: message.to_owned(),
            },
        );
        metrics.failed.fetch_add(1, Ordering::Relaxed);
    }
    online.pre_staged = None;
    online.published_ahead = None;
    online.draining_finished.clear();
    online.meta.clear();
    online.active.clear();
    online.waiting.clear();
}

fn rewind_post_eos_pages(
    seq: &mut ActiveSequence,
    ledger: Option<&mut xe_kv::XeLedger>,
    page_table: &mut ShadowPageTableHandle<'_>,
) -> Result<()> {
    if seq.prefilled_tokens < seq.prompt_tokens.len() {
        return Ok(());
    }
    let committed_len = seq.prefilled_tokens + seq.generated_tokens.len().saturating_sub(1);
    if seq.current_seq_len > committed_len {
        seq.current_seq_len = committed_len;
        rewind_rejected_suffix_pages(seq, committed_len, ledger, page_table)?;
    }
    Ok(())
}

fn retire_active_at(
    index: usize,
    active: &mut Vec<ActiveSequence>,
    slot_to_active: &mut [usize],
    page_table: &mut ShadowPageTableHandle<'_>,
    ledger: Option<&mut xe_kv::XeLedger>,
) -> Result<()> {
    let finished = active.swap_remove(index);
    let slot_id = finished.slot_lease.id() as usize;
    slot_to_active[slot_id] = usize::MAX;
    page_table.clear_row(slot_id);
    if index < active.len() {
        let moved_slot = active[index].slot_lease.id() as usize;
        slot_to_active[moved_slot] = index;
    }
    if let Some(l) = ledger {
        let req_id = finished.request_id as u64;
        for lease in &finished.kv_leases {
            for &pid in lease.ids() {
                l.cancel_private_page(pid, req_id).map_err(ledger_err)?;
            }
        }
        if let Some(pl) = finished.prefix_lease.as_ref() {
            for pid in pl.retained_block_ids() {
                l.cancel_private_page(pid, req_id).map_err(ledger_err)?;
            }
        }
    }
    drop(finished);
    Ok(())
}

/// Reclaim cancelled or stop-string-completed sequences at a step boundary.
/// When `online.published_ahead` is in flight on the GPUs, active-sequence reclamation is
/// deferred into `online.draining_finished` until the in-flight step(s) drain.
fn reclaim_stopped_and_cancelled(
    page_table: &mut ShadowPageTableHandle<'_>,
    mut ledger: Option<&mut xe_kv::XeLedger>,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
) -> Result<bool> {
    if online.cancelled.is_empty()
        && online.completed_stops.is_empty()
        && (online.published_ahead.is_some() || online.draining_finished.is_empty())
    {
        return Ok(false);
    }
    let mut changed = false;
    let mut active_changed = false;

    let mut index = 0;
    while index < online.waiting.len() {
        let id = online.waiting[index].request_id as u64;
        let is_stop = online.completed_stops.contains(&id);
        let is_cancel = online.cancelled.contains(&id);
        if is_stop || is_cancel {
            online.waiting.remove(index);
            let reason = if is_stop {
                metrics.finished.fetch_add(1, Ordering::Relaxed);
                LoopFinishReason::StopToken
            } else {
                metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                LoopFinishReason::Cancelled
            };
            emit(
                online,
                LoopEvent::Finished {
                    request_id: id,
                    reason,
                    cached_tokens: 0,
                },
            );
            online.meta.remove(&id);
            changed = true;
        } else {
            index += 1;
        }
    }

    if online.published_ahead.is_some() {
        for seq in &online.active {
            let id = seq.request_id as u64;
            if online.completed_stops.contains(&id) {
                online
                    .draining_finished
                    .entry(id)
                    .or_insert(LoopFinishReason::StopToken);
            } else if online.cancelled.contains(&id) {
                online
                    .draining_finished
                    .entry(id)
                    .or_insert(LoopFinishReason::Cancelled);
            }
        }
        online.pre_staged = None;
        online.cancelled.clear();
        online.completed_stops.clear();
        return Ok(changed);
    }

    let mut index = 0;
    while index < online.active.len() {
        let id = online.active[index].request_id as u64;
        let is_stop = online.completed_stops.contains(&id);
        let is_cancel = online.cancelled.contains(&id);
        let drained = online.draining_finished.remove(&id);
        if is_stop || is_cancel || drained.is_some() {
            let cached_tokens = online.active[index].cached_prefix_tokens;
            rewind_post_eos_pages(&mut online.active[index], ledger.as_deref_mut(), page_table)?;
            retire_active_at(
                index,
                &mut online.active,
                &mut online.slot_to_active,
                page_table,
                ledger.as_deref_mut(),
            )?;
            let reason = if let Some(prev) = drained {
                if prev == LoopFinishReason::Cancelled {
                    metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                } else {
                    metrics.finished.fetch_add(1, Ordering::Relaxed);
                }
                prev
            } else if is_stop {
                metrics.finished.fetch_add(1, Ordering::Relaxed);
                LoopFinishReason::StopToken
            } else {
                metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                LoopFinishReason::Cancelled
            };
            emit(
                online,
                LoopEvent::Finished {
                    request_id: id,
                    reason,
                    cached_tokens,
                },
            );
            online.meta.remove(&id);
            changed = true;
            active_changed = true;
        } else {
            index += 1;
        }
    }

    if active_changed {
        online.pre_staged = None;
    }
    online.cancelled.clear();
    online.completed_stops.clear();
    Ok(changed)
}

/// Retire active sequences that reached `target_output_len`, emitted an EOS token, or finished
/// draining an overlapped decode burst.
/// Returns `true` if any active sequence retired (invalidating any `pre_staged` step).
fn retire_completed_sequences(
    page_table: &mut ShadowPageTableHandle<'_>,
    mut ledger: Option<&mut xe_kv::XeLedger>,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
) -> Result<bool> {
    if online.published_ahead.is_some() {
        for seq in &online.active {
            let request_id = seq.request_id as u64;
            let prefill_done = seq.prefilled_tokens == seq.prompt_tokens.len();
            let generated = seq.generated_tokens.len();
            let eos = !seq.sampling.ignore_eos
                && prefill_done
                && generated > 0
                && online.eos_tokens.contains(&(seq.last_token as u32));
            if generated >= seq.target_output_len || eos {
                let reason = if eos {
                    LoopFinishReason::StopToken
                } else {
                    LoopFinishReason::Length
                };
                online.draining_finished.entry(request_id).or_insert(reason);
            }
        }
        return Ok(false);
    }

    let mut any_retired = false;
    let mut index = 0;
    while index < online.active.len() {
        let (request_id, prefill_done, generated, target, last_token, ignore_eos, cached_tokens) = {
            let seq = &online.active[index];
            (
                seq.request_id as u64,
                seq.prefilled_tokens == seq.prompt_tokens.len(),
                seq.generated_tokens.len(),
                seq.target_output_len,
                seq.last_token,
                seq.sampling.ignore_eos,
                seq.cached_prefix_tokens,
            )
        };
        let drained = online.draining_finished.remove(&request_id);
        let eos = !ignore_eos
            && prefill_done
            && generated > 0
            && online.eos_tokens.contains(&(last_token as u32));
        if drained.is_some() || generated >= target || eos {
            rewind_post_eos_pages(&mut online.active[index], ledger.as_deref_mut(), page_table)?;
            retire_active_at(
                index,
                &mut online.active,
                &mut online.slot_to_active,
                page_table,
                ledger.as_deref_mut(),
            )?;
            let reason = drained.unwrap_or(if eos {
                LoopFinishReason::StopToken
            } else {
                LoopFinishReason::Length
            });
            emit(
                online,
                LoopEvent::Finished {
                    request_id,
                    reason,
                    cached_tokens,
                },
            );
            online.meta.remove(&request_id);
            if reason == LoopFinishReason::Cancelled {
                metrics.cancelled.fetch_add(1, Ordering::Relaxed);
            } else {
                metrics.finished.fetch_add(1, Ordering::Relaxed);
            }
            any_retired = true;
        } else {
            index += 1;
        }
    }
    if any_retired {
        online.pre_staged = None;
    }
    Ok(any_retired)
}

/// Execute at most one GPU step (`Ok(false)` when no sequence is currently runnable).
fn online_step(
    engine: &mut ServingEngine,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
) -> Result<bool> {
    let geometry = engine.coordinator.config().geometry;
    let max_seqs = geometry.max_seqs as usize;
    let max_step_tokens = geometry.max_step_tokens as usize;
    let max_prefill_chunk = engine.coordinator.config().max_prefill_chunk;
    let page_block_tokens = geometry.page_block_tokens as usize;
    let max_pages_per_seq = geometry.max_pages_per_seq as usize;

    let step_now = Instant::now();
    let waiting_admissible = engine.front_request_admissible(
        &online.active,
        &online.waiting,
        max_seqs,
        page_block_tokens,
        step_now,
    );

    if online.published_ahead.is_none() && online.active.is_empty() && !waiting_admissible {
        online.pre_staged = None;
        return Ok(false);
    }

    // Discard pre-staged pure-decode plan if a newly arrived request is now admissible.
    if waiting_admissible {
        online.pre_staged = None;
    }

    let mut ahead_promise = None;
    let step_id = if let Some((ahead_sid, promise)) = online.published_ahead.take() {
        ahead_promise = Some(promise);
        online.consecutive_prefills = 0;
        ahead_sid
    } else if let Some(next_sid) = online.pre_staged.take() {
        engine.step_cursor = next_sid;
        {
            let mut plan = engine.coordinator.plan_slot_mut(next_sid)?;
            for (index, seq) in online.active.iter_mut().enumerate() {
                let (token, lookback) = seq.revise_overlapped_decode();
                plan.token_ids_mut()?[index] = token;
                plan.engram_prev_window_mut()?[index * 3..index * 3 + 3].copy_from_slice(&lookback);
            }
        }
        online.consecutive_prefills = 0;
        next_sid
    } else {
        engine.prepare_dram_tier_for_step(
            &online.active,
            &online.waiting,
            max_seqs,
            page_block_tokens,
            step_now,
        )?;
        let spec_active_for_step = engine.speculative.enabled()
            && !engine.speculative.is_batch_bypassed(online.active.len());
        let step_tokens_per_seq = if spec_active_for_step {
            1 + 2 * engine.speculative.effective_num_tokens(online.active.len())
        } else {
            1
        };
        let preempted = engine.reclaim_kv_for_decode_step(
            &mut online.active,
            &mut online.slot_to_active,
            &mut online.waiting,
            step_tokens_per_seq,
            max_step_tokens,
        )?;
        if preempted > 0 {
            metrics.preemptions.fetch_add(preempted, Ordering::Relaxed);
        }
        engine.prepare_admissible_multimodal_requests(
            &mut online.active,
            &mut online.slot_to_active,
            &mut online.waiting,
            max_seqs,
            page_block_tokens,
            max_pages_per_seq,
            step_now,
        )?;
        let waiting_admissible = engine.front_request_admissible(
            &online.active,
            &online.waiting,
            max_seqs,
            page_block_tokens,
            step_now,
        );
        engine.step_cursor += 1;
        let sid = engine.step_cursor;
        let decode_active_count = online
            .active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .count();
        let has_partial_prefill = decode_active_count != online.active.len();
        let use_spec_mixed = engine.max_mixed_step_tokens.is_some_and(|mixed_cap| {
            should_use_spec_mixed_step(
                SpecMixedStepGate {
                    spec_enabled: engine.speculative.enabled(),
                    spec_mixed_prefill: engine.spec_mixed_prefill,
                    num_spec_tokens: engine.speculative.effective_num_tokens(decode_active_count),
                    decode_active_count,
                    total_active_count: online.active.len(),
                    has_partial_prefill,
                    max_seqs,
                    mixed_cap,
                    max_prefill_coalesce_wait_ms: engine.max_prefill_coalesce_wait_ms,
                },
                &online.waiting,
            )
        });
        if (!engine.speculative.enabled() || use_spec_mixed)
            && let Some(mixed_cap) = engine.max_mixed_step_tokens
        {
            let can_attempt_mixed = has_partial_prefill || waiting_admissible;
            if can_attempt_mixed {
                match engine.stage_mixed_step(
                    sid,
                    mixed_cap,
                    &mut online.active,
                    &mut online.slot_to_active,
                    &mut online.waiting,
                    step_now,
                )? {
                    MixedStepOutcome::MixedOrPrefill { .. } => {
                        online.consecutive_prefills += 1;
                    }
                    MixedStepOutcome::PureDecodeFallback => {
                        // `stage_mixed_step` already staged the pure-decode plan and advanced
                        // `seq.current_seq_len`; never call `stage_decode_step` a second time.
                        online.consecutive_prefills = 0;
                    }
                }
            } else {
                engine.stage_decode_step(
                    sid,
                    &mut online.active,
                    page_block_tokens,
                    max_pages_per_seq,
                    true,
                )?;
                online.consecutive_prefills = 0;
            }
        } else {
            let run_prefill = (has_partial_prefill || waiting_admissible)
                && should_schedule_prefill(
                    decode_active_count,
                    online.active.len(),
                    has_partial_prefill,
                    max_seqs,
                    max_step_tokens,
                    max_prefill_chunk,
                    &online.waiting,
                    online.consecutive_prefills,
                    engine.prefill_policy.max_consecutive_prefills,
                    engine.max_prefill_coalesce_wait_ms,
                );
            if run_prefill {
                engine.stage_prefill_step(
                    sid,
                    &mut online.active,
                    &mut online.slot_to_active,
                    &mut online.waiting,
                    step_now,
                )?;
                online.consecutive_prefills += 1;
            } else {
                let spec_width = 1 + engine.speculative.num_speculative_tokens;
                let max_ctx = engine
                    .coordinator
                    .config()
                    .launch
                    .max_model_len
                    .unwrap_or(max_pages_per_seq * page_block_tokens);
                let mid = online.active.len().div_ceil(2);
                let can_enter_pp_1f1b = engine.pp_decode_pipeline
                    && !has_partial_prefill
                    && !waiting_admissible
                    && online.draining_finished.is_empty()
                    && online.cancelled.is_empty()
                    && online.completed_stops.is_empty()
                    && pp_1f1b_cohorts_eligible(&online.active, mid, max_ctx, spec_width);
                if can_enter_pp_1f1b {
                    engine.stage_decode_step(
                        sid,
                        &mut online.active[..mid],
                        page_block_tokens,
                        max_pages_per_seq,
                        true,
                    )?;
                    online.pp_1f1b_split = Some((mid, true));
                } else {
                    engine.stage_decode_step(
                        sid,
                        &mut online.active,
                        page_block_tokens,
                        max_pages_per_seq,
                        true,
                    )?;
                }
                online.consecutive_prefills = 0;
            }
        }
        sid
    };

    let post_admit_waiting_admissible = engine.front_request_admissible(
        &online.active,
        &online.waiting,
        max_seqs,
        page_block_tokens,
        Instant::now(),
    );
    let has_prefix_cache = engine.has_prefix_cache();
    let stop_overlap = !online.draining_finished.is_empty()
        || !online.cancelled.is_empty()
        || !online.completed_stops.is_empty()
        || online.ep_update_pending;

    if let Some((mid, next_is_b)) = online.pp_1f1b_split {
        let spec_width = 1 + engine.speculative.num_speculative_tokens;
        let max_ctx = engine
            .coordinator
            .config()
            .launch
            .max_model_len
            .unwrap_or(max_pages_per_seq * page_block_tokens);
        let publish_next = match ahead_promise {
            Some(promise) => promise,
            None => {
                engine.or_plan_flags(step_id, STEP_FLAG_NEXT_PREPUBLISHED)?;
                engine.publish_step_fenced(step_id, &online.active)?;
                online.steps += 1;
                true
            }
        };
        if publish_next {
            let next_sid = engine.step_cursor + 1;
            engine.step_cursor = next_sid;
            let cohort_slice = if next_is_b {
                &mut online.active[mid..]
            } else {
                &mut online.active[..mid]
            };
            engine.stage_decode_step(
                next_sid,
                cohort_slice,
                page_block_tokens,
                max_pages_per_seq,
                true,
            )?;
            let next_promise = !stop_overlap
                && !post_admit_waiting_admissible
                && decode_extra_kv_pages_needed(&online.active, page_block_tokens, 1)
                    <= engine.reclaimable_kv_pages()
                && pp_1f1b_cohorts_eligible(&online.active, mid, max_ctx, spec_width);
            if next_promise {
                engine.or_plan_flags(next_sid, STEP_FLAG_NEXT_PREPUBLISHED)?;
            }
            engine.publish_step_fenced(next_sid, &online.active)?;
            online.steps += 1;
            online.published_ahead = Some((next_sid, next_promise));
            online.pp_1f1b_split = Some((mid, !next_is_b));
        } else {
            online.pp_1f1b_split = None;
        }
    } else {
        let publish_next = match ahead_promise {
            Some(promise) => promise,
            None => {
                let overlap_kv_fits =
                    decode_extra_kv_pages_needed(&online.active, page_block_tokens, 1)
                        <= engine.reclaimable_kv_pages();
                let spec_active_for_overlap = engine.speculative.enabled()
                    && !engine.speculative.is_batch_bypassed(online.active.len());
                let promise = engine.device_token_overlap
                    && !spec_active_for_overlap
                    && !stop_overlap
                    && overlap_kv_fits
                    && engine.plan_flags(step_id)? & STEP_FLAG_DECODE_ONLY != 0
                    && decode_continues_for_all(
                        &online.active,
                        post_admit_waiting_admissible,
                        0,
                        has_prefix_cache,
                    );
                if promise {
                    engine.or_plan_flags(step_id, STEP_FLAG_NEXT_PREPUBLISHED)?;
                }
                engine.publish_step_fenced(step_id, &online.active)?;
                online.steps += 1;
                promise
            }
        };

        if publish_next {
            let next_sid = engine.step_cursor + 1;
            engine.step_cursor = next_sid;
            engine.stage_decode_step(
                next_sid,
                &mut online.active,
                page_block_tokens,
                max_pages_per_seq,
                true,
            )?;
            let next_overlap_kv_fits =
                decode_extra_kv_pages_needed(&online.active, page_block_tokens, 1)
                    <= engine.reclaimable_kv_pages();
            let spec_active_for_next = engine.speculative.enabled()
                && !engine.speculative.is_batch_bypassed(online.active.len());
            let next_promise = !spec_active_for_next
                && !stop_overlap
                && next_overlap_kv_fits
                && decode_continues_for_all(
                    &online.active,
                    post_admit_waiting_admissible,
                    1,
                    has_prefix_cache,
                );
            let mut flags = STEP_FLAG_DEVICE_TOKENS;
            if next_promise {
                flags |= STEP_FLAG_NEXT_PREPUBLISHED;
            }
            engine.or_plan_flags(next_sid, flags)?;
            engine.publish_step_fenced(next_sid, &online.active)?;
            online.steps += 1;
            online.published_ahead = Some((next_sid, next_promise));
        } else if ahead_promise.is_none()
            && !engine.device_token_overlap
            && (!engine.speculative.enabled()
                || engine.speculative.is_batch_bypassed(online.active.len()))
            && !stop_overlap
            && decode_extra_kv_pages_needed(&online.active, page_block_tokens, 1)
                <= engine.reclaimable_kv_pages()
            && decode_continues_for_all(
                &online.active,
                post_admit_waiting_admissible,
                0,
                has_prefix_cache,
            )
        {
            let next_sid = engine.step_cursor + 1;
            engine.stage_decode_step(
                next_sid,
                &mut online.active,
                page_block_tokens,
                max_pages_per_seq,
                false,
            )?;
            online.pre_staged = Some(next_sid);
        }
    }

    engine.wait_step_completed_fenced(step_id)?;
    let now = Instant::now();
    {
        let step_ms = now.duration_since(step_now).as_secs_f64() * 1_000.0;
        let mut uncached_tokens = 0u32;
        let mut cached_tokens = 0u32;
        let mut decode_seqs = 0u32;
        for seq in &online.active {
            if seq.computed_prompt_tokens < seq.prefilled_tokens {
                let delta = seq
                    .prefilled_tokens
                    .saturating_sub(seq.computed_prompt_tokens);
                uncached_tokens = uncached_tokens.saturating_add(delta as u32);
                cached_tokens = cached_tokens.saturating_add(seq.computed_prompt_tokens as u32);
            } else if seq.prefilled_tokens == seq.prompt_tokens.len() {
                decode_seqs = decode_seqs.saturating_add(1);
            }
        }
        let is_decode = uncached_tokens == 0 && decode_seqs > 0;
        let batch_size = if is_decode {
            decode_seqs
        } else {
            online.active.len() as u32
        };
        let cur_l2_restored = engine
            .dram_tier_stats()
            .map_or(0, |s| s.dram_hits_tokens)
            .saturating_add(engine.shared_l2_stats().map_or(0, |s| s.pull_hits_tokens));
        let restored_tokens = cur_l2_restored
            .saturating_sub(online.prev_l2_restored_tokens)
            .min(u32::MAX as u64) as u32;
        online.prev_l2_restored_tokens = cur_l2_restored;
        if batch_size > 0 {
            metrics.record_step_roofline(StepRooflineSample {
                ts_ms: xe_kv::now_unix_ms(),
                is_decode,
                batch_size,
                uncached_tokens,
                cached_tokens,
                restored_tokens,
                step_ms,
            });
        }
    }

    engine.harvested_outputs_into(step_id, &mut online.harvest_scratch)?;

    engine.promote_completed_prefixes(&mut online.active, max_pages_per_seq)?;

    let harvested_len = online.harvest_scratch.len();
    for out_idx in 0..harvested_len {
        let output = online.harvest_scratch[out_idx];
        let idx = *online
            .slot_to_active
            .get(output.req_slot as usize)
            .unwrap_or(&usize::MAX);
        if idx >= online.active.len() {
            continue;
        }
        let seq_req_id = online.active[idx].request_id as u64;
        if online.draining_finished.contains_key(&seq_req_id)
            || online.cancelled.contains(&seq_req_id)
            || online.completed_stops.contains(&seq_req_id)
        {
            online.active[idx].staged_verify = None;
            continue;
        }
        let seq = &mut online.active[idx];
        let cached_tokens = seq.cached_prefix_tokens;
        let staged = seq.staged_verify.take();
        let accept_cap = output.accepted_len.min(
            seq.target_output_len
                .saturating_sub(seq.generated_tokens.len()),
        );
        let generated_before = seq.generated_tokens.len();
        let mut token_events: [Option<(u64, i32, Option<StepLogprob>)>; 8] = Default::default();
        let mut token_events_len = 0usize;
        for (accepted_idx, &token) in output.accepted_slice()[..accept_cap].iter().enumerate() {
            let request_id = {
                let req_id_u64 = seq.request_id as u64;
                if let Some(meta) = online.meta.get_mut(&req_id_u64) {
                    if !meta.first_token_observed {
                        let (ttft_us, _) =
                            first_token_latency_us(seq.permit_time, seq.submit_time, now);
                        metrics.observe_ttft_us(ttft_us);
                        meta.first_token_observed = true;
                        seq.first_token_time = Some(now);
                    } else {
                        let prev = meta.last_token_time.unwrap_or(now);
                        let itl_us = now.duration_since(prev).as_micros() as u64;
                        metrics.observe_tpot_us(itl_us);
                    }
                    meta.last_token_time = Some(now);
                }
                seq.last_token_time = Some(now);
                seq.last_token = token;
                seq.generated_tokens.push(token);
                if let Some(constraint) = seq.constraint.as_mut() {
                    constraint.advance(token as u32);
                }
                req_id_u64
            };
            let logprob = if seq.sampling.logprobs {
                let token_logit_bits = output
                    .accepted_logprobs_slice()
                    .get(accepted_idx)
                    .copied()
                    .unwrap_or(0);
                Some(compute_step_logprob(
                    token,
                    token_logit_bits,
                    output.runner_up_token,
                    output.runner_up_logprob_bits,
                    seq.sampling.top_logprobs,
                ))
            } else {
                None
            };
            token_events[token_events_len] = Some((request_id, token, logprob));
            token_events_len += 1;
            if !seq.sampling.ignore_eos && online.eos_tokens.contains(&(token as u32)) {
                break;
            }
        }
        if let Some((start_pos, num_drafts)) = staged {
            let effective_accepted = seq.generated_tokens.len() - generated_before;
            seq.current_seq_len = start_pos + effective_accepted;
            let dummy_page = dummy_page_value(engine);
            let mut page_table = ShadowPageTableHandle::new(
                &mut engine.shadow_page_table,
                &mut engine.dirty_pt_slots,
                page_block_tokens,
                max_pages_per_seq,
                dummy_page,
            );
            rewind_rejected_suffix_pages(
                seq,
                seq.current_seq_len,
                Some(&mut engine.ledger),
                &mut page_table,
            )?;
            if num_drafts > 0 {
                metrics
                    .spec_decode_num_drafts
                    .fetch_add(1, Ordering::Relaxed);
                metrics
                    .spec_decode_num_draft_tokens
                    .fetch_add(num_drafts as u64, Ordering::Relaxed);
                metrics.spec_decode_num_accepted_tokens.fetch_add(
                    effective_accepted.saturating_sub(1) as u64,
                    Ordering::Relaxed,
                );
            }
        }
        seq.refresh_draft_tokens(output.next_draft_slice(), &engine.speculative);
        for event_slot in token_events.iter_mut().take(token_events_len) {
            if let Some((request_id, token, logprob)) = event_slot.take() {
                emit(
                    online,
                    LoopEvent::Token {
                        request_id,
                        token: token as u32,
                        logprob,
                        cached_tokens,
                    },
                );
            }
        }
    }

    let dummy_page = dummy_page_value(engine);
    let mut page_table = ShadowPageTableHandle::new(
        &mut engine.shadow_page_table,
        &mut engine.dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    let _ = retire_completed_sequences(&mut page_table, Some(&mut engine.ledger), online, metrics)?;
    Ok(true)
}

fn pp_1f1b_cohorts_eligible(
    active: &[ActiveSequence],
    mid: usize,
    max_ctx: usize,
    width: usize,
) -> bool {
    if active.len() < 4 || mid == 0 || mid >= active.len() {
        return false;
    }
    let safe_margin = width.saturating_mul(2).max(2);
    if !active.iter().all(|seq| {
        seq.prefilled_tokens == seq.prompt_tokens.len()
            && seq.current_seq_len + safe_margin < max_ctx
    }) {
        return false;
    }
    let cohort_has_work = |slice: &[ActiveSequence]| {
        slice
            .iter()
            .any(|seq| seq.generated_tokens.len() + width < seq.target_output_len)
    };
    cohort_has_work(&active[..mid]) && cohort_has_work(&active[mid..])
}

fn dummy_page_value(engine: &ServingEngine) -> i32 {
    engine.coordinator.config().launch.num_kv_pages as i32
}

#[derive(Debug, Clone, Copy)]
struct SpecMixedStepGate {
    spec_enabled: bool,
    spec_mixed_prefill: bool,
    num_spec_tokens: usize,
    decode_active_count: usize,
    total_active_count: usize,
    has_partial_prefill: bool,
    max_seqs: usize,
    mixed_cap: usize,
    max_prefill_coalesce_wait_ms: u64,
}

fn should_use_spec_mixed_step(gate: SpecMixedStepGate, waiting: &VecDeque<PendingRequest>) -> bool {
    if !gate.spec_enabled
        || !gate.spec_mixed_prefill
        || gate.decode_active_count == 0
        || gate.has_partial_prefill
    {
        return false;
    }
    let free_slots = gate.max_seqs.saturating_sub(gate.total_active_count);
    let admissible_waiting = waiting.len().min(free_slots);
    if admissible_waiting == 0 || admissible_waiting > 4 {
        return false;
    }
    let Some(front) = waiting.front() else {
        return false;
    };
    if front.multimodal.is_some() {
        return false;
    }
    let dec_tokens = gate
        .decode_active_count
        .saturating_mul(1 + gate.num_spec_tokens);
    let prefill_room = gate.mixed_cap.saturating_sub(dec_tokens);
    if front.prompt_tokens.len() > prefill_room {
        return false;
    }
    waiting.len() >= 2
        || waiting.len() >= free_slots
        || front.permit_time.elapsed().as_millis() >= u128::from(gate.max_prefill_coalesce_wait_ms)
}

const IDLE_MULTI_DP_SINGLE_PROBE_US: u64 = 2_500;
const IDLE_MULTI_DP_INTER_ARRIVAL_GAP_US: u64 = 1_200;
const IDLE_MULTI_DP_SMALL_BURST_CAP_US: u64 = 5_500;
const IDLE_MULTI_DP_MEDIUM_BURST_CAP_US: u64 = 10_500;
const IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS: usize = 32;
const IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS: usize = 512;

#[derive(Debug, Clone, Copy)]
struct IdleBurstCoalesceState {
    single_dp_gap: Duration,
    first_gap: Duration,
    attention_dp_width: usize,
    max_prefill_coalesce_wait_ms: u64,
    max_seqs: usize,
    max_waiting: usize,
    queued_prefill_tokens: usize,
    max_step_tokens: usize,
    active_empty: bool,
    waiting_len: usize,
    front_elapsed: Option<Duration>,
    last_elapsed: Option<Duration>,
}

fn idle_burst_coalesce_remaining(s: IdleBurstCoalesceState) -> Option<Duration> {
    let immediate_seqs = IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS.max(s.attention_dp_width * 8);
    if s.attention_dp_width == 0
        || s.max_prefill_coalesce_wait_ms == 0
        || !s.active_empty
        || s.waiting_len == 0
        || s.waiting_len >= immediate_seqs
        || s.waiting_len >= s.max_waiting
        || s.waiting_len >= s.max_seqs
        || s.queued_prefill_tokens >= s.max_step_tokens
    {
        return None;
    }
    let elapsed = s.front_elapsed?;
    let max_cfg = Duration::from_millis(s.max_prefill_coalesce_wait_ms);
    if s.attention_dp_width == 1 {
        if s.waiting_len == 1 && s.queued_prefill_tokens >= IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS
        {
            return None;
        }
        let budget = max_cfg.checked_sub(elapsed)?;
        let silence = s.last_elapsed.unwrap_or(elapsed);
        let window = if s.waiting_len == 1 {
            s.first_gap.min(s.single_dp_gap)
        } else {
            s.single_dp_gap
        };
        return window
            .checked_sub(silence)
            .map(|gap| gap.min(budget))
            .filter(|d| !d.is_zero());
    }
    let min_probe = Duration::from_micros(IDLE_MULTI_DP_SINGLE_PROBE_US).min(max_cfg);
    if s.waiting_len == 1 {
        return min_probe.checked_sub(elapsed).filter(|d| !d.is_zero());
    }
    let raw_cap_us = if s.waiting_len >= 12 {
        IDLE_MULTI_DP_MEDIUM_BURST_CAP_US
    } else {
        IDLE_MULTI_DP_SMALL_BURST_CAP_US
    };
    let burst_cap = Duration::from_micros(raw_cap_us).min(max_cfg);
    let rem_cap = burst_cap.checked_sub(elapsed).filter(|d| !d.is_zero())?;
    let rem_probe = min_probe.checked_sub(elapsed).unwrap_or(Duration::ZERO);
    let gap_cap = Duration::from_micros(IDLE_MULTI_DP_INTER_ARRIVAL_GAP_US).min(max_cfg);
    let last_el = s.last_elapsed.unwrap_or(elapsed);
    let rem_gap = gap_cap.checked_sub(last_el).unwrap_or(Duration::ZERO);
    let target_wait = rem_probe.max(rem_gap).min(rem_cap);
    if target_wait.is_zero() {
        None
    } else {
        Some(target_wait)
    }
}

// ---------------------------------------------------------------------------
// Mock loop (contract tests + Nebula integration harness)
// ---------------------------------------------------------------------------

/// Deterministic scripted backend used by HTTP contract tests and integration harnesses.
#[derive(Debug, Clone)]
pub struct MockScript {
    pub tokens: Vec<u32>,
    pub finish: LoopFinishReason,
    pub per_token_delay: Duration,
    pub max_waiting: usize,
    pub max_seqs: usize,
    pub page_block_tokens: usize,
    pub max_pages_per_seq: usize,
    pub kv_capacity: usize,
    pub fail_after: Option<usize>,
    pub cached_tokens: usize,
}

impl Default for MockScript {
    fn default() -> Self {
        Self {
            tokens: vec![1, 2, 3],
            finish: LoopFinishReason::Length,
            per_token_delay: Duration::from_millis(1),
            max_waiting: 8,
            max_seqs: 128,
            page_block_tokens: 16,
            max_pages_per_seq: 256,
            kv_capacity: 49_152,
            fail_after: None,
            cached_tokens: 0,
        }
    }
}

/// Spawn a scripted in-process loop (no GPU, no SHM).
pub fn spawn_mock(script: MockScript) -> ServeLoopHandle {
    let max_waiting = script.max_waiting.max(1);
    let max_seqs = script.max_seqs.max(1);
    let max_in_flight_total = (max_seqs + max_waiting) as u64;
    let (tx, rx) = std::sync::mpsc::sync_channel::<LoopCommand>((max_seqs + max_waiting) * 2 + 16);
    let state = Arc::new(AtomicU8::new(EngineState::Ready as u8));
    let metrics = Arc::new(OnlineMetrics::default());
    metrics
        .kv_pages_capacity
        .store(script.kv_capacity as u64, Ordering::Relaxed);
    let pending = Arc::new(AtomicU64::new(0));
    let handle = ServeLoopHandle {
        tx: Arc::new(Mutex::new(tx)),
        state: Arc::clone(&state),
        metrics: Arc::clone(&metrics),
        thread: Arc::new(Mutex::new(None)),
        pending: Arc::clone(&pending),
        max_in_flight_total,
        page_block_tokens: script.page_block_tokens.max(1),
        max_pages_per_seq: script.max_pages_per_seq.max(1),
        kv_capacity: script.kv_capacity.max(1),
    };
    let mock_pending = Arc::clone(&pending);
    let mock_state = Arc::clone(&state);
    let thread = std::thread::Builder::new()
        .name("xengine-serve-mock".to_owned())
        .spawn(move || {
            struct MockSeq {
                id: u64,
                sink: EventSink,
                cursor: usize,
                last_emit: Instant,
                sampling: SamplingParams,
                constraint: Option<Box<dyn TokenConstraint>>,
            }
            type MockWaiting = (
                u64,
                EventSink,
                SamplingParams,
                Option<Box<dyn TokenConstraint>>,
            );
            let mut active: Vec<MockSeq> = Vec::new();
            let mut waiting: VecDeque<MockWaiting> = VecDeque::new();
            let mut cancelled: HashSet<u64> = HashSet::new();
            let mut completed_stops: HashSet<u64> = HashSet::new();
            let mut next_id = 1u64;
            let mut draining = false;
            let mut shutting_down = false;

            loop {
                loop {
                    match rx.try_recv() {
                        Ok(LoopCommand::Submit(request, reply)) => {
                            let cur_state =
                                EngineState::from_u8(mock_state.load(Ordering::Acquire));
                            if draining || shutting_down || cur_state != EngineState::Ready {
                                let unavailable = if cur_state == EngineState::Ready {
                                    EngineState::Draining
                                } else {
                                    cur_state
                                };
                                reply.send(Err(SubmitError::Unavailable(unavailable)));
                                continue;
                            }
                            if waiting.len() >= max_waiting {
                                metrics.rejected_overloaded.fetch_add(1, Ordering::Relaxed);
                                reply.send(Err(SubmitError::Overloaded));
                                continue;
                            }
                            let id = next_id;
                            next_id += 1;
                            reply.send(Ok(id));
                            waiting.push_back((
                                id,
                                request.sink,
                                request.sampling,
                                request.constraint,
                            ));
                        }
                        Ok(LoopCommand::Cancel(id)) => {
                            cancelled.insert(id);
                        }
                        Ok(LoopCommand::CompleteStop(id)) => {
                            completed_stops.insert(id);
                        }
                        Ok(LoopCommand::Drain) => {
                            draining = true;
                        }
                        Ok(LoopCommand::HotReload {
                            manifest_path,
                            flush_prefix_cache: _,
                            reply,
                        }) => {
                            if draining || shutting_down {
                                let _ = reply.send(Err("mock engine is draining".to_owned()));
                            } else {
                                let res = std::fs::read_to_string(&manifest_path)
                                    .map_err(|err| err.to_string())
                                    .and_then(|raw| {
                                        let marker = "\"status_path\":\"";
                                        if let Some(pos) = raw.find(marker) {
                                            let tail = &raw[pos + marker.len()..];
                                            if let Some(end) = tail.find('"') {
                                                let status_path = &tail[..end];
                                                std::fs::write(
                                                    status_path,
                                                    r#"{"ok":true,"mock":true}"#,
                                                )
                                                .map_err(|err| err.to_string())?;
                                            }
                                        }
                                        Ok(())
                                    });
                                let _ = reply.send(res);
                            }
                        }
                        Ok(LoopCommand::UpdateEpReplicas {
                            active_extra_replicas: _,
                            participating_nodes: _,
                            reply,
                        }) => {
                            if draining || shutting_down {
                                let _ = reply.send(Err("mock engine is draining".to_owned()));
                            } else {
                                let _ = reply.send(Ok(()));
                            }
                        }
                        Ok(LoopCommand::Shutdown) => {
                            draining = true;
                            shutting_down = true;
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            draining = true;
                            shutting_down = true;
                            break;
                        }
                    }
                }

                if shutting_down {
                    for (id, ..) in &waiting {
                        cancelled.insert(*id);
                    }
                    for seq in &active {
                        cancelled.insert(seq.id);
                    }
                }

                // Reclaim cancelled / stop-completed queued or active requests.
                let mut w_idx = 0;
                while w_idx < waiting.len() {
                    let id = waiting[w_idx].0;
                    if completed_stops.contains(&id) || cancelled.contains(&id) {
                        let (_, sink, _, _) = waiting.remove(w_idx).expect("waiting entry");
                        let reason = if completed_stops.contains(&id) {
                            metrics.finished.fetch_add(1, Ordering::Relaxed);
                            LoopFinishReason::StopToken
                        } else {
                            metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                            LoopFinishReason::Cancelled
                        };
                        (sink)(LoopEvent::Finished {
                            request_id: id,
                            reason,
                            cached_tokens: 0,
                        });
                        mock_pending.fetch_sub(1, Ordering::Relaxed);
                    } else {
                        w_idx += 1;
                    }
                }
                let mut a_idx = 0;
                while a_idx < active.len() {
                    let id = active[a_idx].id;
                    if completed_stops.contains(&id) || cancelled.contains(&id) {
                        let seq = active.swap_remove(a_idx);
                        let reason = if completed_stops.contains(&id) {
                            metrics.finished.fetch_add(1, Ordering::Relaxed);
                            LoopFinishReason::StopToken
                        } else {
                            metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                            LoopFinishReason::Cancelled
                        };
                        (seq.sink)(LoopEvent::Finished {
                            request_id: id,
                            reason,
                            cached_tokens: script.cached_tokens,
                        });
                        mock_pending.fetch_sub(1, Ordering::Relaxed);
                    } else {
                        a_idx += 1;
                    }
                }
                cancelled.clear();
                completed_stops.clear();

                while active.len() < max_seqs {
                    let Some((id, sink, sampling, constraint)) = waiting.pop_front() else {
                        break;
                    };
                    active.push(MockSeq {
                        id,
                        sink,
                        cursor: 0,
                        last_emit: Instant::now()
                            .checked_sub(script.per_token_delay)
                            .unwrap_or_else(Instant::now),
                        sampling,
                        constraint,
                    });
                }

                metrics
                    .waiting
                    .store(waiting.len() as u64, Ordering::Relaxed);
                metrics
                    .running
                    .store(active.len() as u64, Ordering::Relaxed);

                if shutting_down && waiting.is_empty() && active.is_empty() {
                    break;
                }

                let now = Instant::now();
                let mut progressed = false;
                let mut idx = 0;
                while idx < active.len() {
                    if now.duration_since(active[idx].last_emit) < script.per_token_delay {
                        idx += 1;
                        continue;
                    }
                    progressed = true;
                    let step_idx = active[idx].cursor;
                    if script.fail_after == Some(step_idx) {
                        let seq = active.swap_remove(idx);
                        mock_state.store(EngineState::Faulted as u8, Ordering::Release);
                        (seq.sink)(LoopEvent::Failed {
                            request_id: seq.id,
                            message: "mock worker failure".to_owned(),
                        });
                        mock_pending.fetch_sub(1, Ordering::Relaxed);
                        metrics.failed.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if let Some(&scripted_token) = script.tokens.get(step_idx) {
                        let token = if let Some(constraint) = active[idx].constraint.as_mut() {
                            let mut mask = vec![0u32; LOGIT_MASK_WORDS];
                            let chosen = if constraint.fill_allowed_mask(&mut mask) {
                                let t_idx = scripted_token as usize;
                                let allowed = (t_idx >> 5) < mask.len()
                                    && (mask[t_idx >> 5] & (1u32 << (t_idx & 31))) != 0;
                                if allowed {
                                    scripted_token
                                } else {
                                    mask.iter()
                                        .enumerate()
                                        .find_map(|(w, &bits)| {
                                            (bits != 0).then(|| {
                                                ((w << 5) + bits.trailing_zeros() as usize) as u32
                                            })
                                        })
                                        .unwrap_or(scripted_token)
                                }
                            } else {
                                scripted_token
                            };
                            constraint.advance(chosen);
                            chosen
                        } else {
                            scripted_token
                        };
                        active[idx].cursor += 1;
                        active[idx].last_emit = now;
                        if step_idx == 0 {
                            metrics.observe_ttft_us(1_000);
                        } else {
                            metrics.observe_tpot_us(script.per_token_delay.as_micros() as u64);
                        }
                        let logprob = if active[idx].sampling.logprobs {
                            let mut top_logprobs = Vec::new();
                            if active[idx].sampling.top_logprobs >= 1 {
                                top_logprobs.push(StepTopLogprob {
                                    token,
                                    logprob: -0.25,
                                });
                                if active[idx].sampling.top_logprobs >= 2 {
                                    top_logprobs.push(StepTopLogprob {
                                        token: token + 1,
                                        logprob: -1.5,
                                    });
                                }
                            }
                            Some(StepLogprob {
                                token,
                                logprob: -0.25,
                                top_logprobs,
                            })
                        } else {
                            None
                        };
                        (active[idx].sink)(LoopEvent::Token {
                            request_id: active[idx].id,
                            token,
                            logprob,
                            cached_tokens: script.cached_tokens,
                        });
                    }
                    if active[idx].cursor >= script.tokens.len() {
                        let seq = active.swap_remove(idx);
                        (seq.sink)(LoopEvent::Finished {
                            request_id: seq.id,
                            reason: script.finish,
                            cached_tokens: script.cached_tokens,
                        });
                        mock_pending.fetch_sub(1, Ordering::Relaxed);
                        match script.finish {
                            LoopFinishReason::Cancelled => {
                                metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                            }
                            LoopFinishReason::Failed => {
                                metrics.failed.fetch_add(1, Ordering::Relaxed);
                            }
                            _ => {
                                metrics.finished.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    } else {
                        idx += 1;
                    }
                }

                metrics
                    .waiting
                    .store(waiting.len() as u64, Ordering::Relaxed);
                metrics
                    .running
                    .store(active.len() as u64, Ordering::Relaxed);

                if !progressed {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            metrics.waiting.store(0, Ordering::Relaxed);
            metrics.running.store(0, Ordering::Relaxed);
        })
        .expect("spawn mock loop");
    if let Ok(mut guard) = handle.thread.lock() {
        *guard = Some(thread);
    }
    handle
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_50_percent_cancellation_across_prefill_and_decode_leaks_zero_slots_or_kv_pages() {
        let max_seqs = 8usize;
        let max_pages_per_seq = 8usize;
        let page_block_tokens = 16usize;
        let kv_capacity = 48usize;
        let dummy_page = kv_capacity as i32;

        let slot_pool = SlotPool::new(max_seqs as u32);
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
        let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
        let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
        let pending = Arc::new(AtomicU64::new(0));
        let metrics = OnlineMetrics::default();

        let mut online = OnlineState {
            waiting: VecDeque::new(),
            active: Vec::new(),
            slot_to_active: vec![usize::MAX; max_seqs],
            meta: HashMap::new(),
            cancelled: HashSet::new(),
            completed_stops: HashSet::new(),
            draining_finished: HashMap::new(),
            eos_tokens: vec![2],
            next_request_id: 1,
            max_waiting: 64,
            pre_staged: Some(7),
            published_ahead: None,
            pp_1f1b_split: None,
            consecutive_prefills: 0,
            steps: 0,
            prev_l2_restored_tokens: 0,
            ep_update_pending: false,
            pending: Arc::clone(&pending),
            harvest_scratch: Vec::new(),
        };

        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for step in 0..160u64 {
            // Submit 1..=3 synthetic requests each step.
            rng = splitmix64(rng);
            let arrivals = (rng % 3) + 1;
            for _ in 0..arrivals {
                let id = online.next_request_id;
                online.next_request_id += 1;
                rng = splitmix64(rng);
                let prompt_len = 8 + (rng as usize % 32);
                let target_out = 4 + (rng as usize % 20);
                pending.fetch_add(1, Ordering::Relaxed);
                online.meta.insert(
                    id,
                    OnlineSequenceMeta {
                        sink: Arc::new(|_| {}),
                        first_token_observed: false,
                        last_token_time: None,
                    },
                );
                online.waiting.push_back(PendingRequest {
                    request_id: id as usize,
                    prompt_tokens: vec![11; prompt_len],
                    cache_key_tokens: None,
                    multimodal: None,
                    target_output_len: target_out,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    permit_time: Instant::now(),
                    submit_time: Instant::now(),
                });
            }

            // Admit admissible waiting requests into `active` (whole-request KV reservation).
            while front_request_admissible_in_pools(
                &online.active,
                &online.waiting,
                &slot_pool,
                &kv_pool,
                None,
                max_seqs,
                page_block_tokens,
            ) {
                let req = online.waiting.pop_front().expect("front");
                let slot_lease = slot_pool.allocate().expect("slot");
                let slot_id = slot_lease.id() as usize;
                let demand = request_kv_page_demand(
                    req.prompt_tokens.len(),
                    req.target_output_len,
                    page_block_tokens,
                );
                let mut seq = ActiveSequence {
                    request_id: req.request_id,
                    slot_lease,
                    prefix_lease: None,
                    kv_leases: Vec::new(),
                    page_ids: Vec::new(),
                    prefilled_tokens: req.prompt_tokens.len() / 2,
                    cache_key_tokens: None,
                    multimodal: None,
                    computed_prompt_tokens: req.prompt_tokens.len() / 2,
                    cached_prefix_tokens: 0,
                    initial_uncached_prompt_tokens: 0,
                    chunk_share_ceded_tokens: 0,
                    restore_checkpoint_id: -1,
                    pending_checkpoints: Vec::new(),
                    checkpoint_alloc_stopped: false,
                    current_seq_len: req.prompt_tokens.len() / 2,
                    last_token: 11,
                    prompt_tokens: req.prompt_tokens,
                    generated_tokens: Vec::new(),
                    generated_top2: Vec::new(),
                    pending_draft_tokens: Vec::new(),
                    dspark_ctx_valid: true,
                    staged_verify: None,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    target_output_len: req.target_output_len,
                    reserved_pages: demand,
                    permit_time: req.permit_time,
                    submit_time: req.submit_time,
                    first_token_time: None,
                    last_token_time: None,
                };
                let init_len = seq.current_seq_len.max(1);
                seq.ensure_kv_pages(
                    init_len,
                    page_block_tokens,
                    max_pages_per_seq,
                    &kv_pool,
                    &mut shadow_pt,
                    &mut dirty_pt_slots,
                )
                .expect("initial pages");
                online.slot_to_active[slot_id] = online.active.len();
                online.active.push(seq);
            }

            // Advance active prefill / decode sequences by one step.
            for seq in &mut online.active {
                if seq.prefilled_tokens < seq.prompt_tokens.len() {
                    seq.prefilled_tokens = seq.prompt_tokens.len();
                    seq.current_seq_len = seq.prompt_tokens.len();
                } else {
                    seq.current_seq_len += 1;
                }
                seq.ensure_kv_pages(
                    seq.current_seq_len,
                    page_block_tokens,
                    max_pages_per_seq,
                    &kv_pool,
                    &mut shadow_pt,
                    &mut dirty_pt_slots,
                )
                .expect("step kv growth");
                seq.generated_tokens.push(42);
                seq.last_token = 42;
            }
            online.pre_staged = Some(step + 100);

            // Randomly cancel ~50% of active and waiting requests at the step boundary.
            for req in &online.waiting {
                rng = splitmix64(rng);
                if rng & 1 == 0 {
                    online.cancelled.insert(req.request_id as u64);
                }
            }
            for seq in &online.active {
                rng = splitmix64(rng);
                if rng & 1 == 0 {
                    if rng & 2 == 0 {
                        online.cancelled.insert(seq.request_id as u64);
                    } else {
                        online.completed_stops.insert(seq.request_id as u64);
                    }
                }
            }

            let had_active_cancel = online.active.iter().any(|seq| {
                let id = seq.request_id as u64;
                online.cancelled.contains(&id) || online.completed_stops.contains(&id)
            });
            let mut page_table = ShadowPageTableHandle::new(
                &mut shadow_pt,
                &mut dirty_pt_slots,
                page_block_tokens,
                max_pages_per_seq,
                dummy_page,
            );
            reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
                .expect("reclaim");
            if had_active_cancel {
                assert!(
                    online.pre_staged.is_none(),
                    "active cancellation must invalidate pre_staged plan"
                );
            }

            retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
                .expect("retire");
        }

        // Cancel everything left and verify 100% of slots, KV pages, and page-table cells return.
        for req in &online.waiting {
            online.cancelled.insert(req.request_id as u64);
        }
        for seq in &online.active {
            online.cancelled.insert(seq.request_id as u64);
        }
        let mut page_table = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
            .expect("reclaim all");

        assert!(online.active.is_empty());
        assert!(online.waiting.is_empty());
        assert!(online.meta.is_empty());
        assert_eq!(pending.load(Ordering::Relaxed), 0);
        assert_eq!(slot_pool.available(), max_seqs);
        assert_eq!(kv_pool.available(), kv_capacity);
        assert!(shadow_pt.iter().all(|&cell| cell == dummy_page));
    }

    #[test]
    fn eos_retirement_invalidates_prestaged_decode_step() {
        let slot_pool = SlotPool::new(4);
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let mut shadow_pt = vec![16i32; 4 * 4];
        let mut dirty = EMPTY_DIRTY_PT_SLOTS;
        let pending = Arc::new(AtomicU64::new(1));
        let metrics = OnlineMetrics::default();
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_sink = Arc::clone(&events);

        let mut online = OnlineState {
            waiting: VecDeque::new(),
            active: Vec::new(),
            slot_to_active: vec![usize::MAX; 4],
            meta: HashMap::new(),
            cancelled: HashSet::new(),
            completed_stops: HashSet::new(),
            draining_finished: HashMap::new(),
            eos_tokens: vec![151645],
            next_request_id: 2,
            max_waiting: 8,
            pre_staged: Some(42),
            published_ahead: None,
            pp_1f1b_split: None,
            consecutive_prefills: 0,
            steps: 1,
            prev_l2_restored_tokens: 0,
            ep_update_pending: false,
            pending: Arc::clone(&pending),
            harvest_scratch: Vec::new(),
        };
        online.meta.insert(
            1,
            OnlineSequenceMeta {
                sink: Arc::new(move |ev| events_sink.lock().expect("lock").push(ev)),
                first_token_observed: true,
                last_token_time: Some(Instant::now()),
            },
        );
        let slot = slot_pool.allocate().expect("slot");
        let page_lease = kv_pool.allocate(1).expect("kv page");
        let page_id = page_lease.ids()[0];
        online.slot_to_active[slot.id() as usize] = 0;
        online.active.push(ActiveSequence {
            request_id: 1,
            slot_lease: slot,
            prefix_lease: None,
            kv_leases: vec![page_lease],
            page_ids: vec![page_id],
            prompt_tokens: vec![10, 11],
            prefilled_tokens: 2,
            computed_prompt_tokens: 2,
            cache_key_tokens: None,
            multimodal: None,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 2,
            last_token: 151645,
            generated_tokens: vec![151645],
            generated_top2: Vec::new(),
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 64,
            reserved_pages: 5,
            permit_time: Instant::now(),
            submit_time: Instant::now(),
            first_token_time: Some(Instant::now()),
            last_token_time: Some(Instant::now()),
        });

        let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
        let retired = retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
            .expect("retire");
        assert!(retired);
        assert!(online.pre_staged.is_none());
        assert!(online.active.is_empty());
        assert_eq!(slot_pool.available(), 4);
        assert_eq!(kv_pool.available(), 16);
        assert_eq!(pending.load(Ordering::Relaxed), 0);
        let recorded = events.lock().expect("lock");
        assert!(matches!(
            recorded.as_slice(),
            [LoopEvent::Finished {
                request_id: 1,
                reason: LoopFinishReason::StopToken,
                cached_tokens: 0,
            }]
        ));
    }

    #[test]
    fn retire_and_reclaim_propagate_nonzero_cached_prefix_tokens() {
        let slot_pool = SlotPool::new(4);
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let mut shadow_pt = vec![16i32; 4 * 4];
        let mut dirty = EMPTY_DIRTY_PT_SLOTS;
        let events: Arc<Mutex<Vec<LoopEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let metrics = OnlineMetrics::default();
        let pending = Arc::new(AtomicU64::new(2));

        let mut online = OnlineState {
            waiting: VecDeque::new(),
            active: Vec::new(),
            slot_to_active: vec![usize::MAX; 4],
            meta: HashMap::new(),
            cancelled: HashSet::new(),
            completed_stops: HashSet::new(),
            draining_finished: HashMap::new(),
            eos_tokens: vec![151645],
            next_request_id: 3,
            max_waiting: 8,
            pre_staged: None,
            published_ahead: None,
            pp_1f1b_split: None,
            consecutive_prefills: 0,
            steps: 1,
            prev_l2_restored_tokens: 0,
            ep_update_pending: false,
            pending: Arc::clone(&pending),
            harvest_scratch: Vec::new(),
        };

        for req_id in [1u64, 2u64] {
            let sink_ref = Arc::clone(&events);
            online.meta.insert(
                req_id,
                OnlineSequenceMeta {
                    sink: Arc::new(move |ev| sink_ref.lock().expect("lock").push(ev)),
                    first_token_observed: true,
                    last_token_time: Some(Instant::now()),
                },
            );
        }

        // Seq 1: completes normally via EOS with 128 cached prefix tokens
        let slot1 = slot_pool.allocate().expect("slot1");
        let lease1 = kv_pool.allocate(1).expect("kv1");
        let page1 = lease1.ids()[0];
        online.slot_to_active[slot1.id() as usize] = 0;
        online.active.push(ActiveSequence {
            request_id: 1,
            slot_lease: slot1,
            prefix_lease: None,
            kv_leases: vec![lease1],
            page_ids: vec![page1],
            prompt_tokens: vec![10; 144],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 144,
            computed_prompt_tokens: 144,
            cached_prefix_tokens: 128,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 145,
            last_token: 151645,
            generated_tokens: vec![151645],
            generated_top2: Vec::new(),
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 64,
            reserved_pages: 5,
            permit_time: Instant::now(),
            submit_time: Instant::now(),
            first_token_time: Some(Instant::now()),
            last_token_time: Some(Instant::now()),
        });

        // Seq 2: stopped early via completed_stops with 96 cached prefix tokens
        let slot2 = slot_pool.allocate().expect("slot2");
        let lease2 = kv_pool.allocate(1).expect("kv2");
        let page2 = lease2.ids()[0];
        online.slot_to_active[slot2.id() as usize] = 1;
        online.active.push(ActiveSequence {
            request_id: 2,
            slot_lease: slot2,
            prefix_lease: None,
            kv_leases: vec![lease2],
            page_ids: vec![page2],
            prompt_tokens: vec![20; 112],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 112,
            computed_prompt_tokens: 112,
            cached_prefix_tokens: 96,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 113,
            last_token: 42,
            generated_tokens: vec![42],
            generated_top2: Vec::new(),
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 64,
            reserved_pages: 5,
            permit_time: Instant::now(),
            submit_time: Instant::now(),
            first_token_time: Some(Instant::now()),
            last_token_time: Some(Instant::now()),
        });

        let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
        assert!(
            retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
                .expect("retire")
        );
        online.completed_stops.insert(2);
        assert!(
            reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
                .expect("reclaim")
        );

        let recorded = events.lock().expect("lock");
        assert!(matches!(
            recorded.as_slice(),
            [
                LoopEvent::Finished {
                    request_id: 1,
                    reason: LoopFinishReason::StopToken,
                    cached_tokens: 128,
                },
                LoopEvent::Finished {
                    request_id: 2,
                    reason: LoopFinishReason::StopToken,
                    cached_tokens: 96,
                }
            ]
        ));
    }

    #[test]
    fn mock_drain_keeps_loop_alive_until_shutdown_and_tracks_stop_outcomes() {
        let handle = spawn_mock(MockScript {
            tokens: vec![1, 2, 3, 4, 5],
            per_token_delay: Duration::from_millis(20),
            max_waiting: 2,
            max_seqs: 2,
            ..Default::default()
        });
        let done = Arc::new(Mutex::new(Vec::new()));
        let done_clone = Arc::clone(&done);
        let req_id = handle
            .submit(SubmitRequest {
                prompt_tokens: vec![1, 2],
                cache_key_tokens: None,
                multimodal: None,
                max_new_tokens: 10,
                sampling: SamplingParams::default(),
                constraint: None,
                kv_pull_hint_tokens: 0,
                sink: Arc::new(move |ev| done_clone.lock().expect("lock").push(ev)),
            })
            .expect("submit");
        handle.complete_stop(req_id);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(handle.metrics().finished.load(Ordering::Relaxed), 1);
        assert_eq!(handle.metrics().cancelled.load(Ordering::Relaxed), 0);

        // `drain()` transitions state to Draining and rejects new work, while keeping loop alive.
        handle.drain();
        assert_eq!(handle.state(), EngineState::Draining);
        let rejected = handle.submit(SubmitRequest {
            prompt_tokens: vec![1],
            cache_key_tokens: None,
            multimodal: None,
            max_new_tokens: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(|_| {}),
        });
        assert_eq!(
            rejected,
            Err(SubmitError::Unavailable(EngineState::Draining))
        );

        // `shutdown()` + `join()` cleanly terminates the loop thread.
        handle.shutdown();
        assert!(handle.join(Duration::from_secs(2)));
        assert_eq!(handle.state(), EngineState::Draining);
    }

    #[test]
    fn apc_hybrid_cancellation_across_prefill_and_decode_leaks_zero_kv_or_checkpoint_slots() {
        let max_seqs = 6usize;
        let max_pages_per_seq = 16usize;
        let page_block_tokens = 16usize;
        let pages_per_node = 4usize; // 64 tokens per hybrid node
        let kv_capacity = 64usize;
        let ckpt_capacity = 12usize;
        let dummy_page = kv_capacity as i32;

        let slot_pool = SlotPool::new(max_seqs as u32);
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
        let ckpt_pool = BlockPool::new(CacheGroupKind::RecurrentState, ckpt_capacity);
        let mut tree = PrefixTree::with_pages_per_node(64, pages_per_node).expect("tree");
        let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, true).expect("ledger");
        let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
        let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
        let pending = Arc::new(AtomicU64::new(0));
        let metrics = OnlineMetrics::default();
        let mut queries = 0u64;
        let mut hits = 0u64;
        let mut evictions = 0u64;

        let mut online = OnlineState {
            waiting: VecDeque::new(),
            active: Vec::new(),
            slot_to_active: vec![usize::MAX; max_seqs],
            meta: HashMap::new(),
            cancelled: HashSet::new(),
            completed_stops: HashSet::new(),
            draining_finished: HashMap::new(),
            eos_tokens: vec![2],
            next_request_id: 1,
            max_waiting: 64,
            pre_staged: None,
            published_ahead: None,
            pp_1f1b_split: None,
            consecutive_prefills: 0,
            steps: 0,
            prev_l2_restored_tokens: 0,
            ep_update_pending: false,
            pending: Arc::clone(&pending),
            harvest_scratch: Vec::new(),
        };

        let mut rng = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..120u64 {
            rng = splitmix64(rng);
            let arrivals = (rng % 3) + 1;
            for _ in 0..arrivals {
                let id = online.next_request_id;
                online.next_request_id += 1;
                rng = splitmix64(rng);
                let prefix_family = (rng % 3) as i32;
                let suffix_len = 8 + (rng as usize % 24);
                let mut prompt = vec![100 + prefix_family; 64];
                prompt.extend(std::iter::repeat_n(200 + (id as i32 % 7), suffix_len));
                let target_out = 4 + (rng as usize % 16);
                pending.fetch_add(1, Ordering::Relaxed);
                online.meta.insert(
                    id,
                    OnlineSequenceMeta {
                        sink: Arc::new(|_| {}),
                        first_token_observed: false,
                        last_token_time: None,
                    },
                );
                online.waiting.push_back(PendingRequest {
                    request_id: id as usize,
                    prompt_tokens: prompt,
                    cache_key_tokens: None,
                    multimodal: None,
                    target_output_len: target_out,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    permit_time: Instant::now(),
                    submit_time: Instant::now(),
                });
            }

            while front_request_admissible_in_pools(
                &online.active,
                &online.waiting,
                &slot_pool,
                &kv_pool,
                Some(&tree),
                max_seqs,
                page_block_tokens,
            ) {
                let req = online.waiting.pop_front().expect("front");
                let slot_lease = slot_pool.allocate().expect("slot");
                let slot_id = slot_lease.id() as usize;
                let demand = request_kv_page_demand(
                    req.prompt_tokens.len(),
                    req.target_output_len,
                    page_block_tokens,
                );
                let mut seq = admit_request_into_sequence(
                    req,
                    slot_lease,
                    demand,
                    max_pages_per_seq,
                    Some(&mut tree),
                    true,
                    &mut queries,
                    &mut hits,
                    &mut shadow_pt,
                    &mut dirty_pt_slots,
                )
                .expect("admit");
                let first_end = if seq.prefilled_tokens == 0 {
                    64
                } else {
                    seq.prompt_tokens.len()
                };
                seq.prefilled_tokens = first_end;
                seq.current_seq_len = first_end;
                seq.ensure_kv_pages_with_cache(
                    first_end,
                    page_block_tokens,
                    max_pages_per_seq,
                    &kv_pool,
                    Some(&mut tree),
                    &mut evictions,
                    Some(&mut ledger),
                    &mut shadow_pt,
                    &mut dirty_pt_slots,
                )
                .expect("initial prefill pages");
                if first_end == 64 && seq.cached_prefix_tokens == 0 {
                    if ckpt_pool.available() == 0 {
                        for victim in tree.evict_lru_victims(1) {
                            for &pid in victim.lease.ids() {
                                ledger.release_shared_ref(pid).expect("ledger evict ckpt");
                            }
                        }
                    }
                    if let Some(ckpt) = ckpt_pool.allocate(1) {
                        seq.pending_checkpoints.push((64, ckpt));
                    }
                }
                online.slot_to_active[slot_id] = online.active.len();
                online.active.push(seq);
            }

            promote_completed_prefixes_in_batch(
                &mut online.active,
                Some(&mut tree),
                true,
                false,
                pages_per_node,
                max_pages_per_seq,
                Some(&mut ledger),
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("promote completed prefixes");

            for seq in &mut online.active {
                if seq.prefilled_tokens < seq.prompt_tokens.len() {
                    seq.prefilled_tokens = seq.prompt_tokens.len();
                    seq.current_seq_len = seq.prompt_tokens.len();
                } else {
                    seq.current_seq_len += 1;
                    seq.generated_tokens.push(42);
                    seq.last_token = 42;
                }
                seq.ensure_kv_pages_with_cache(
                    seq.current_seq_len,
                    page_block_tokens,
                    max_pages_per_seq,
                    &kv_pool,
                    Some(&mut tree),
                    &mut evictions,
                    Some(&mut ledger),
                    &mut shadow_pt,
                    &mut dirty_pt_slots,
                )
                .expect("step kv growth");
            }

            for seq in &online.active {
                rng = splitmix64(rng);
                if rng & 1 == 0 {
                    online.cancelled.insert(seq.request_id as u64);
                }
            }
            for req in &online.waiting {
                rng = splitmix64(rng);
                if rng & 1 == 0 {
                    online.cancelled.insert(req.request_id as u64);
                }
            }

            let mut page_table = ShadowPageTableHandle::new(
                &mut shadow_pt,
                &mut dirty_pt_slots,
                page_block_tokens,
                max_pages_per_seq,
                dummy_page,
            );
            reclaim_stopped_and_cancelled(
                &mut page_table,
                Some(&mut ledger),
                &mut online,
                &metrics,
            )
            .expect("reclaim fuzz step");
            retire_completed_sequences(&mut page_table, Some(&mut ledger), &mut online, &metrics)
                .expect("retire fuzz step");
            ledger
                .verify_full_conservation()
                .expect("ledger conservation each fuzz step");
        }

        for req in &online.waiting {
            online.cancelled.insert(req.request_id as u64);
        }
        for seq in &online.active {
            online.cancelled.insert(seq.request_id as u64);
        }
        let mut page_table = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("reclaim fuzz end");

        assert!(online.active.is_empty());
        assert!(online.waiting.is_empty());
        assert_eq!(slot_pool.available(), max_seqs);
        assert_eq!(tree.cached_kv_pages(), tree.evictable_kv_pages());
        assert_eq!(kv_pool.available() + tree.cached_kv_pages(), kv_capacity);
        for victim in tree.evict_lru_victims(usize::MAX) {
            for &pid in victim.lease.ids() {
                ledger.release_shared_ref(pid).expect("final evict");
            }
        }
        assert_eq!(kv_pool.available(), kv_capacity);
        assert_eq!(ckpt_pool.available(), ckpt_capacity);
        ledger.verify_full_conservation().expect("final ledger");
        let counts = ledger.counts();
        assert_eq!(counts.free, kv_capacity);
        assert_eq!(counts.private, 0);
        assert_eq!(counts.shared, 0);
        assert_eq!(counts.draining, 0);
        assert_eq!(counts.quarantined, 0);
        assert!(hits > 0, "expected warm APC prefix hits across 120 steps");
    }

    #[test]
    fn published_ahead_defers_eos_and_cancel_reclamation_until_drained_with_zero_leaks() {
        let slot_pool = SlotPool::new(4);
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let mut shadow_pt = vec![16i32; 4 * 4];
        let mut dirty = EMPTY_DIRTY_PT_SLOTS;
        let pending = Arc::new(AtomicU64::new(2));
        let metrics = OnlineMetrics::default();
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink_eos = Arc::clone(&events);
        let sink_cancel = Arc::clone(&events);

        let mut online = OnlineState {
            waiting: VecDeque::new(),
            active: Vec::new(),
            slot_to_active: vec![usize::MAX; 4],
            meta: HashMap::new(),
            cancelled: HashSet::new(),
            completed_stops: HashSet::new(),
            draining_finished: HashMap::new(),
            eos_tokens: vec![151645],
            next_request_id: 3,
            max_waiting: 8,
            pre_staged: None,
            published_ahead: Some((9, false)),
            pp_1f1b_split: None,
            consecutive_prefills: 0,
            steps: 2,
            prev_l2_restored_tokens: 0,
            ep_update_pending: false,
            pending: Arc::clone(&pending),
            harvest_scratch: Vec::new(),
        };
        online.meta.insert(
            1,
            OnlineSequenceMeta {
                sink: Arc::new(move |ev| sink_eos.lock().expect("lock").push(ev)),
                first_token_observed: true,
                last_token_time: Some(Instant::now()),
            },
        );
        online.meta.insert(
            2,
            OnlineSequenceMeta {
                sink: Arc::new(move |ev| sink_cancel.lock().expect("lock").push(ev)),
                first_token_observed: true,
                last_token_time: Some(Instant::now()),
            },
        );

        // Seq 1 hit EOS at len=16, while pre-published step 9 already allocated a 2nd KV page (len=17).
        let slot1 = slot_pool.allocate().expect("slot1");
        let slot1_id = slot1.id() as usize;
        online.slot_to_active[slot1_id] = 0;
        let mut seq1 = ActiveSequence {
            request_id: 1,
            slot_lease: slot1,
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![10; 15],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 15,
            computed_prompt_tokens: 15,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 17,
            last_token: 151645,
            generated_tokens: vec![42, 151645],
            generated_top2: Vec::new(),
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 64,
            reserved_pages: 5,
            permit_time: Instant::now(),
            submit_time: Instant::now(),
            first_token_time: Some(Instant::now()),
            last_token_time: Some(Instant::now()),
        };
        seq1.ensure_kv_pages(17, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty)
            .expect("pages seq1");
        assert_eq!(seq1.page_ids.len(), 2);
        online.active.push(seq1);

        // Seq 2 receives Cancel while step 9 is still in flight on the GPUs.
        let slot2 = slot_pool.allocate().expect("slot2");
        let slot2_id = slot2.id() as usize;
        online.slot_to_active[slot2_id] = 1;
        let mut seq2 = ActiveSequence {
            request_id: 2,
            slot_lease: slot2,
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![20; 8],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 8,
            computed_prompt_tokens: 8,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 10,
            last_token: 77,
            generated_tokens: vec![76, 77],
            generated_top2: Vec::new(),
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 64,
            reserved_pages: 5,
            permit_time: Instant::now(),
            submit_time: Instant::now(),
            first_token_time: Some(Instant::now()),
            last_token_time: Some(Instant::now()),
        };
        seq2.ensure_kv_pages(10, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty)
            .expect("pages seq2");
        online.active.push(seq2);
        online.cancelled.insert(2);

        // While `published_ahead` is Some, neither EOS nor Cancel may drop leases prematurely.
        let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
        assert!(
            !reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
                .expect("reclaim deferred")
        );
        assert!(
            !retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
                .expect("retire deferred")
        );
        assert_eq!(online.active.len(), 2);
        assert_eq!(slot_pool.available(), 2);
        assert_eq!(kv_pool.available(), 13);
        assert_eq!(
            online.draining_finished.get(&1),
            Some(&LoopFinishReason::StopToken)
        );
        assert_eq!(
            online.draining_finished.get(&2),
            Some(&LoopFinishReason::Cancelled)
        );
        assert!(events.lock().expect("lock").is_empty());

        // Once step 9 finishes (`published_ahead` becomes None), both sequences rewind & retire cleanly.
        online.published_ahead = None;
        assert!(
            retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
                .expect("retire after drain")
        );
        assert!(online.active.is_empty());
        assert!(online.draining_finished.is_empty());
        assert_eq!(slot_pool.available(), 4);
        assert_eq!(kv_pool.available(), 16);
        assert_eq!(pending.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.finished.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
        assert!(shadow_pt.iter().all(|&cell| cell == 16));
    }

    #[test]
    fn test_compute_step_logprob_greedy_and_top_logprobs() {
        let t1 = 42i32;
        let z1 = 20.0f32;
        let t2 = 99i32;
        let z2 = 15.0f32;

        let lp = compute_step_logprob(t1, z1.to_bits(), t2, z2.to_bits(), 2);
        assert_eq!(lp.token, 42);
        assert!(lp.logprob < 0.0 && lp.logprob > -0.01);
        assert_eq!(lp.top_logprobs.len(), 2);
        assert_eq!(lp.top_logprobs[0].token, 42);
        assert_eq!(lp.top_logprobs[1].token, 99);
        assert!(lp.top_logprobs[0].logprob > lp.top_logprobs[1].logprob);

        // top_logprobs: 0 returns empty candidate list
        let lp0 = compute_step_logprob(t1, z1.to_bits(), t2, z2.to_bits(), 0);
        assert_eq!(lp0.top_logprobs.len(), 0);
        assert_eq!(lp0.token, 42);

        // Stochastic sampled token runner up sorting
        let lp_stoch = compute_step_logprob(t2, z2.to_bits(), t1, z1.to_bits(), 2);
        assert_eq!(lp_stoch.token, 99);
        assert!(lp_stoch.logprob < -4.5);
        // Candidate 0 should be t1 (highest probability), candidate 1 should be t2
        assert_eq!(lp_stoch.top_logprobs[0].token, 42);
        assert_eq!(lp_stoch.top_logprobs[1].token, 99);

        // [Wave29B-P2] Masked-out (-inf) runner-up must be omitted from public top_logprobs
        let lp_masked =
            compute_step_logprob(0, (1.0_f32).to_bits(), 1, f32::NEG_INFINITY.to_bits(), 2);
        assert_eq!(lp_masked.token, 0);
        assert_eq!(lp_masked.logprob, 0.0);
        assert_eq!(lp_masked.top_logprobs.len(), 1);
        assert_eq!(lp_masked.top_logprobs[0].token, 0);
        assert_eq!(lp_masked.top_logprobs[0].logprob, 0.0);

        // [Wave29B-P2] Finite negative runner-up logit must still return both tokens
        let lp_neg_finite =
            compute_step_logprob(7, (-1.5_f32).to_bits(), 11, (-3.0_f32).to_bits(), 2);
        assert_eq!(lp_neg_finite.token, 7);
        assert_eq!(lp_neg_finite.top_logprobs.len(), 2);
        assert_eq!(lp_neg_finite.top_logprobs[0].token, 7);
        assert_eq!(lp_neg_finite.top_logprobs[1].token, 11);
        assert!(lp_neg_finite.top_logprobs[0].logprob > lp_neg_finite.top_logprobs[1].logprob);
    }

    #[test]
    fn test_pp_1f1b_cohorts_eligible_guards() {
        let slot_pool = SlotPool::new(8);
        let now = Instant::now();
        let make_seq =
            |id: usize, gen_len: usize, target_len: usize, prefilled: usize| ActiveSequence {
                request_id: id,
                slot_lease: slot_pool.allocate().expect("slot"),
                prefix_lease: None,
                kv_leases: Vec::new(),
                page_ids: Vec::new(),
                prompt_tokens: vec![10, 20, 30, 40],
                prefilled_tokens: prefilled,
                computed_prompt_tokens: prefilled,
                cache_key_tokens: None,
                multimodal: None,
                cached_prefix_tokens: 0,
                initial_uncached_prompt_tokens: 0,
                chunk_share_ceded_tokens: 0,
                restore_checkpoint_id: -1,
                pending_checkpoints: Vec::new(),
                checkpoint_alloc_stopped: false,
                current_seq_len: prefilled + gen_len,
                last_token: 1,
                generated_tokens: vec![1; gen_len],
                generated_top2: Vec::new(),
                pending_draft_tokens: Vec::new(),
                dspark_ctx_valid: true,
                staged_verify: None,
                sampling: SamplingParams::default(),
                constraint: None,
                target_output_len: target_len,
                reserved_pages: 1,
                permit_time: now,
                submit_time: now,
                first_token_time: Some(now),
                last_token_time: Some(now),
            };

        // Fewer than 4 sequences -> ineligible
        let small = vec![
            make_seq(0, 1, 32, 4),
            make_seq(1, 1, 32, 4),
            make_seq(2, 1, 32, 4),
        ];
        assert!(!pp_1f1b_cohorts_eligible(&small, 2, 1024, 4));
        drop(small);

        // 4 prompt-complete sequences with headroom -> eligible
        let mut ready = vec![
            make_seq(0, 1, 32, 4),
            make_seq(1, 1, 32, 4),
            make_seq(2, 1, 32, 4),
            make_seq(3, 1, 32, 4),
        ];
        assert!(pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));

        // Near max_ctx margin -> ineligible
        assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 12, 4));

        // Partial prefill in any sequence -> ineligible
        ready[3].prefilled_tokens = 2;
        assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));
        ready[3].prefilled_tokens = 4;

        // Cohort B nearly finished (within width of target_output_len) -> ineligible
        ready[2].generated_tokens = vec![1; 29];
        ready[3].generated_tokens = vec![1; 29];
        assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));
    }

    #[test]
    fn test_should_use_spec_mixed_step_guards() {
        let make_req = |id: usize, prompt_len: usize, age_ms: u64| PendingRequest {
            request_id: id,
            prompt_tokens: vec![7; prompt_len],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 128,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: Instant::now() - Duration::from_millis(age_ms),
            submit_time: Instant::now() - Duration::from_millis(age_ms),
        };
        let base_gate = SpecMixedStepGate {
            spec_enabled: true,
            spec_mixed_prefill: true,
            num_spec_tokens: 3,
            decode_active_count: 62,
            total_active_count: 62,
            has_partial_prefill: false,
            max_seqs: 64,
            mixed_cap: 4096,
            max_prefill_coalesce_wait_ms: 25,
        };

        // 1. High-concurrency saturation (active=62/64, 10 queued 1K reqs, free_slots=2 <= 4):
        //    admits via mixed-step immediately even though active > 32 and waiting.len() > 4.
        let mut q = VecDeque::new();
        for i in 0..10 {
            q.push_back(make_req(i, 1280, 0));
        }
        assert!(should_use_spec_mixed_step(base_gate, &q));

        // 2. Single-slot refill (active=63/64, 1 fresh req, age=0ms): free_slots=1 == waiting.len(),
        //    so no coalesce delay is wasted.
        let mut q1 = VecDeque::new();
        q1.push_back(make_req(0, 1280, 0));
        assert!(should_use_spec_mixed_step(
            SpecMixedStepGate {
                decode_active_count: 63,
                total_active_count: 63,
                ..base_gate
            },
            &q1
        ));

        // 3. Large 32K prompt must NOT be chopped into a small 4K mixed-step chunk.
        let mut q_big = VecDeque::new();
        q_big.push_back(make_req(0, 32768, 100));
        assert!(!should_use_spec_mixed_step(base_gate, &q_big));

        // 4. Bulk burst with many free slots (active=4/64, 10 waiting): stay on full prefill step.
        assert!(!should_use_spec_mixed_step(
            SpecMixedStepGate {
                decode_active_count: 4,
                total_active_count: 4,
                ..base_gate
            },
            &q
        ));

        // 5. Partial prefill in flight -> skip mixed-step.
        assert!(!should_use_spec_mixed_step(
            SpecMixedStepGate {
                has_partial_prefill: true,
                ..base_gate
            },
            &q1
        ));
    }

    #[test]
    fn single_dp_gap_is_bounded_by_age_and_capacity() {
        let state = IdleBurstCoalesceState {
            single_dp_gap: Duration::from_millis(4),
            first_gap: Duration::from_millis(2),
            attention_dp_width: 1,
            max_prefill_coalesce_wait_ms: 10,
            max_seqs: 64,
            max_waiting: 64,
            queued_prefill_tokens: 128,
            max_step_tokens: 8192,
            active_empty: true,
            waiting_len: 3,
            front_elapsed: Some(Duration::from_millis(6)),
            last_elapsed: Some(Duration::from_millis(1)),
        };
        let wait = idle_burst_coalesce_remaining;
        let first = IdleBurstCoalesceState {
            waiting_len: 1,
            front_elapsed: Some(Duration::from_millis(1)),
            ..state
        };
        assert_eq!(wait(first), Some(Duration::from_millis(1)));
        assert_eq!(
            wait(IdleBurstCoalesceState {
                waiting_len: 2,
                ..first
            }),
            Some(Duration::from_millis(3))
        );
        assert_eq!(
            wait(IdleBurstCoalesceState {
                single_dp_gap: Duration::ZERO,
                ..first
            }),
            None
        );
        assert_eq!(
            wait(IdleBurstCoalesceState {
                first_gap: Duration::from_millis(1),
                ..first
            }),
            None
        );
        assert_eq!(
            wait(IdleBurstCoalesceState {
                first_gap: Duration::from_millis(9),
                ..first
            }),
            Some(Duration::from_millis(3))
        );
        assert_eq!(
            wait(IdleBurstCoalesceState {
                waiting_len: 1,
                queued_prefill_tokens: IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS,
                ..first
            }),
            None
        );
        assert_eq!(
            wait(IdleBurstCoalesceState {
                waiting_len: 2,
                queued_prefill_tokens: IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS,
                ..first
            }),
            Some(Duration::from_millis(3))
        );
        assert_eq!(wait(state), Some(Duration::from_millis(3)));
        assert_eq!(
            wait(IdleBurstCoalesceState {
                front_elapsed: Some(Duration::from_millis(9)),
                ..state
            }),
            Some(Duration::from_millis(1))
        );
        for skip in [
            IdleBurstCoalesceState {
                active_empty: false,
                ..state
            },
            IdleBurstCoalesceState {
                max_seqs: 3,
                ..state
            },
            IdleBurstCoalesceState {
                max_waiting: 3,
                ..state
            },
            IdleBurstCoalesceState {
                max_step_tokens: 128,
                ..state
            },
            IdleBurstCoalesceState {
                max_prefill_coalesce_wait_ms: 0,
                ..state
            },
            IdleBurstCoalesceState {
                front_elapsed: Some(Duration::from_millis(10)),
                ..state
            },
            IdleBurstCoalesceState {
                last_elapsed: Some(Duration::from_millis(4)),
                ..state
            },
            IdleBurstCoalesceState {
                single_dp_gap: Duration::ZERO,
                ..state
            },
        ] {
            assert_eq!(wait(skip), None);
        }
    }

    #[test]
    fn idle_burst_coalesce_remaining_bounds_multi_dp_step1_window() {
        let base = IdleBurstCoalesceState {
            single_dp_gap: Duration::ZERO,
            first_gap: Duration::ZERO,
            attention_dp_width: 2,
            max_prefill_coalesce_wait_ms: 25,
            max_seqs: 64,
            max_waiting: 64,
            queued_prefill_tokens: 128,
            max_step_tokens: 8192,
            active_empty: true,
            waiting_len: 1,
            front_elapsed: Some(Duration::from_micros(100)),
            last_elapsed: Some(Duration::from_micros(100)),
        };
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                attention_dp_width: 1,
                ..base
            }),
            None
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                max_prefill_coalesce_wait_ms: 0,
                ..base
            }),
            None
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                active_empty: false,
                ..base
            }),
            None
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                waiting_len: 0,
                front_elapsed: None,
                last_elapsed: None,
                ..base
            }),
            None
        );
        // Never wait when waiting queue is already at max_waiting (prevents spurious HTTP 429).
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                max_waiting: 1,
                waiting_len: 1,
                ..base
            }),
            None
        );
        // Never wait when queued prefill tokens already saturate max_step_tokens.
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                queued_prefill_tokens: 8192,
                waiting_len: 4,
                ..base
            }),
            None
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                waiting_len: 64,
                ..base
            }),
            None
        );
        // Single arrival (`waiting_len == 1`) uses a 2.5 ms probe window (sufficient to cover
        // concurrent 32K prompt tokenization without prematurely firing Request #1 alone).
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                waiting_len: 1,
                front_elapsed: Some(Duration::from_micros(400)),
                ..base
            }),
            Some(Duration::from_micros(2_100))
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                waiting_len: 1,
                front_elapsed: Some(Duration::from_micros(2_500)),
                ..base
            }),
            None
        );
        // Confirmed active burst (`waiting_len >= 2`) keeps extending past 2.5 ms up to 13.5 ms
        // while inter-arrival gap `< 1.2 ms` (so full C32 ~10 ms 32-request bursts coalesce into
        // one 16/DP prefill NPUGraph step instead of splitting in two at 6.5 ms), and fires
        // immediately once inter-arrival silence reaches 1.2 ms after the 2.5 ms initial probe.
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                queued_prefill_tokens: 256,
                waiting_len: 2,
                front_elapsed: Some(Duration::from_micros(400)),
                last_elapsed: Some(Duration::from_micros(100)),
                ..base
            }),
            Some(Duration::from_micros(2_100))
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                queued_prefill_tokens: 4_500,
                waiting_len: 30,
                front_elapsed: Some(Duration::from_micros(3_000)),
                last_elapsed: Some(Duration::from_micros(200)),
                ..base
            }),
            Some(Duration::from_micros(1_000))
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                queued_prefill_tokens: 4_096,
                waiting_len: 2,
                front_elapsed: Some(Duration::from_micros(2_800)),
                last_elapsed: Some(Duration::from_micros(1_200)),
                ..base
            }),
            None
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                max_prefill_coalesce_wait_ms: 1,
                front_elapsed: Some(Duration::from_micros(400)),
                last_elapsed: Some(Duration::from_micros(400)),
                ..base
            }),
            Some(Duration::from_micros(600))
        );
        // Small bursts (<12) cap at 5.5ms; medium bursts (12..31) extend to 10.5ms; >=32 fires immediately.
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                queued_prefill_tokens: 384,
                waiting_len: 3,
                front_elapsed: Some(Duration::from_micros(5_500)),
                last_elapsed: Some(Duration::from_micros(100)),
                ..base
            }),
            None
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                queued_prefill_tokens: 2_048,
                waiting_len: 16,
                front_elapsed: Some(Duration::from_micros(6_500)),
                last_elapsed: Some(Duration::from_micros(100)),
                ..base
            }),
            Some(Duration::from_micros(1_100))
        );
        assert_eq!(
            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                queued_prefill_tokens: 4_096,
                waiting_len: 32,
                front_elapsed: Some(Duration::from_micros(4_000)),
                last_elapsed: Some(Duration::from_micros(50)),
                ..base
            }),
            None
        );
    }

    #[test]
    fn retire_and_reclaim_propagate_ledger_violations_instead_of_swallowing() {
        let slot_pool = SlotPool::new(4);
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 8);
        let mut ledger = xe_kv::XeLedger::new(8, 2, false).expect("ledger");

        let slot_lease = slot_pool.allocate().expect("slot");
        let kv_lease = kv_pool.allocate(2).expect("2 pages");
        let page_ids = kv_lease.ids().to_vec();
        // Deliberately register pages under a mismatched owner (999) instead of seq request_id (1)
        // so both speculative rewind and retirement encounter real `LedgerViolation::OwnerMismatch`.
        ledger
            .sync_allocate_private(999, &page_ids)
            .expect("sync alloc under wrong owner");

        let mut shadow_pt = vec![8i32; 4 * 4];
        let mut dirty = EMPTY_DIRTY_PT_SLOTS;
        let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 8);

        let mut seq = ActiveSequence {
            request_id: 1,
            slot_lease,
            prefix_lease: None,
            kv_leases: kv_lease.split_individual(),
            page_ids,
            prompt_tokens: vec![1; 16],
            prefilled_tokens: 16,
            computed_prompt_tokens: 16,
            cache_key_tokens: None,
            multimodal: None,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 16,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 20,
            last_token: 5,
            generated_tokens: vec![5],
            generated_top2: Vec::new(),
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 2,
            reserved_pages: 2,
            permit_time: Instant::now(),
            submit_time: Instant::now(),
            first_token_time: Some(Instant::now()),
            last_token_time: Some(Instant::now()),
        };

        // 1) Post-EOS suffix rewind must propagate `LedgerViolation`.
        let rewind_err = rewind_post_eos_pages(&mut seq, Some(&mut ledger), &mut page_table)
            .expect_err("rewind_post_eos_pages must propagate ledger violation");
        assert!(
            rewind_err.to_string().contains("XeLedger"),
            "unexpected error: {rewind_err}"
        );

        // 2) Active retirement via `reclaim_stopped_and_cancelled` must propagate `LedgerViolation`.
        let mut online = OnlineState {
            waiting: VecDeque::new(),
            active: Vec::new(),
            slot_to_active: vec![usize::MAX; 4],
            meta: HashMap::new(),
            cancelled: HashSet::new(),
            completed_stops: HashSet::new(),
            draining_finished: HashMap::new(),
            eos_tokens: vec![5],
            next_request_id: 2,
            max_waiting: 8,
            pre_staged: None,
            published_ahead: None,
            pp_1f1b_split: None,
            consecutive_prefills: 0,
            steps: 1,
            prev_l2_restored_tokens: 0,
            ep_update_pending: false,
            pending: Arc::new(AtomicU64::new(1)),
            harvest_scratch: Vec::new(),
        };
        online.slot_to_active[seq.slot_lease.id() as usize] = 0;
        // Align `current_seq_len` so `rewind_post_eos_pages` is a no-op and `retire_active_at` runs.
        seq.current_seq_len = 16;
        online.active.push(seq);
        online.cancelled.insert(1);
        let metrics = OnlineMetrics::default();

        let reclaim_err = reclaim_stopped_and_cancelled(
            &mut page_table,
            Some(&mut ledger),
            &mut online,
            &metrics,
        )
        .expect_err("reclaim_stopped_and_cancelled must propagate ledger violation");
        assert!(
            reclaim_err.to_string().contains("XeLedger"),
            "unexpected error: {reclaim_err}"
        );
    }
}
