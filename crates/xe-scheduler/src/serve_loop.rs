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

#[path = "serve_loop/metrics.rs"]
mod metrics;
#[path = "serve_loop/mock.rs"]
mod mock;

use self::metrics::*;
pub use self::metrics::{
    EngineActivitySnapshot, EngineActivityState, EngineState, LoopFinishReason,
    MAX_SPEC_POSITION_DEPTH, OnlineMetrics, QueuedWorkload, QueuedWorkloadTally, RequestShape,
    StepLogprob, StepRooflineSample, StepTopLogprob, StepWorkload, TPOT_BUCKET_BOUNDS_SECS,
    TTFT_BUCKET_BOUNDS_SECS, compute_step_logprob, population_variance_u128,
};
pub use self::mock::{MockScript, spawn_mock};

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

enum FirstToken {
    Waiting,
    Scheduled(Instant),
    Observed,
}

impl FirstToken {
    fn schedule(&mut self, step_start: Instant) {
        if matches!(self, Self::Waiting) {
            *self = Self::Scheduled(step_start);
        }
    }

    fn observe(&mut self, metrics: &OnlineMetrics, permit: Instant, now: Instant) {
        if let Self::Scheduled(start) = *self
            && permit <= start
            && start <= now
        {
            let wait = start.duration_since(permit).as_micros() as u64;
            let total = now.duration_since(permit).as_micros() as u64;
            metrics
                .first_schedule_wait_us
                .fetch_add(wait, Ordering::Relaxed);
            metrics
                .schedule_to_first_token_us
                .fetch_add(total - wait, Ordering::Relaxed);
            metrics.first_token_splits.fetch_add(1, Ordering::Relaxed);
        }
        *self = Self::Observed;
    }
}

impl OnlineState {
    fn mark_admissions(&mut self, previous_len: usize, step_start: Instant) {
        for seq in &self.active[previous_len..] {
            let id = seq.request_id as u64;
            self.queued_tally.discard(id);
            if let Some(meta) = self.meta.get_mut(&id) {
                meta.first_token.schedule(step_start);
            }
        }
    }
}

struct OnlineSequenceMeta {
    sink: EventSink,
    first_token: FirstToken,
    last_token_time: Option<Instant>,
}

struct OnlineState {
    waiting: VecDeque<PendingRequest>,
    queued_tally: QueuedWorkloadTally,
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
    let metrics = Arc::new(OnlineMetrics::configured());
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
        queued_tally: QueuedWorkloadTally::default(),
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
    let adaptive = engine.adaptive_idle_bursts && engine.attention_dp_width() == 1;
    let mut bursts = BurstHistory::default();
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
                            let step_cap = (cfg.geometry.max_step_tokens as usize).max(1);
                            let burst_tree = adaptive_idle_burst_tree(
                                engine.prefix_tree.as_ref(),
                                adaptive,
                                single_dp_gap,
                                online.active.is_empty(),
                                &bursts,
                                online.waiting.front(),
                            );
                            let short_burst = burst_tree.is_some_and(|tree| {
                                online.waiting.front().is_some_and(|req| {
                                    bursts.should_wait(req, tree, chunk_cap, step_cap)
                                })
                            });
                            let queued_prefill_tokens = idle_prefill_estimate(
                                &online.waiting,
                                chunk_cap,
                                step_cap,
                                burst_tree.filter(|_| short_burst),
                            );
                            idle_burst_coalesce_remaining(IdleBurstCoalesceState {
                                short_burst,
                                single_dp_gap: if adaptive && !short_burst {
                                    Duration::ZERO
                                } else {
                                    single_dp_gap
                                },
                                first_gap,
                                attention_dp_width: engine.attention_dp_width(),
                                max_prefill_coalesce_wait_ms: engine.max_prefill_coalesce_wait_ms,
                                max_seqs,
                                max_waiting: online.max_waiting,
                                queued_prefill_tokens,
                                max_step_tokens: step_cap,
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
                        let was_idle = online.active.is_empty() && online.waiting.is_empty();
                        let request_id = online.next_request_id;
                        online.next_request_id += 1;
                        let now = Instant::now();
                        online.meta.insert(
                            request_id,
                            OnlineSequenceMeta {
                                sink: request.sink,
                                first_token: FirstToken::Waiting,
                                last_token_time: None,
                            },
                        );
                        engine.register_kv_pull_hint(
                            request_id as usize,
                            request.kv_pull_hint_tokens,
                        );
                        let prompt_len = request.prompt_tokens.len();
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
                        if adaptive {
                            let apc_hit = engine.prefix_tree.as_ref().is_some_and(|tree| {
                                online.waiting.back().is_some_and(|req| {
                                    req.multimodal.is_none()
                                        && req.uncached_prompt_tokens(tree)
                                            < req.prompt_tokens.len()
                                })
                            });
                            bursts.observe_submit(was_idle, apc_hit);
                        }
                        online.queued_tally.add(request_id, false, prompt_len);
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
                    metrics.transition_activity(EngineActivityState::Draining);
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
                    metrics.transition_activity(EngineActivityState::Draining);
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
            metrics.transition_activity(if draining {
                EngineActivityState::Draining
            } else {
                EngineActivityState::Idle
            });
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

        metrics.transition_activity(if draining {
            EngineActivityState::Draining
        } else {
            EngineActivityState::Executing
        });
        match online_step(&mut engine, &mut online, &metrics) {
            Ok(true) => {
                update_gauges(&engine, &online, &metrics);
            }
            Ok(false) => {
                metrics.transition_activity(if draining {
                    EngineActivityState::Draining
                } else {
                    EngineActivityState::Idle
                });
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
        let geom = engine.coordinator.config().geometry;
        let dummy_page = dummy_page_value(&engine);
        let mut page_table = ShadowPageTableHandle::new(
            &mut engine.shadow_page_table,
            &mut engine.dirty_pt_slots,
            geom.page_block_tokens as usize,
            geom.max_pages_per_seq as usize,
            dummy_page,
        );
        fail_all(
            &mut page_table,
            Some(&mut engine.ledger),
            &mut online,
            &metrics,
            &message,
        );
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
        metrics.update_queued_workload(QueuedWorkload::default());
    }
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

fn fail_all(
    page_table: &mut ShadowPageTableHandle<'_>,
    mut ledger: Option<&mut xe_kv::XeLedger>,
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
    message: &str,
) {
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
    online.harvest_scratch.clear();
    online.cancelled.clear();
    online.completed_stops.clear();
    online.meta.clear();
    while !online.active.is_empty() {
        let idx = online.active.len() - 1;
        let finished = online.active.swap_remove(idx);
        let slot_id = finished.slot_lease.id() as usize;
        if slot_id < online.slot_to_active.len() {
            online.slot_to_active[slot_id] = usize::MAX;
        }
        page_table.clear_row(slot_id);
        if let Some(l) = ledger.as_deref_mut() {
            let req_id = finished.request_id as u64;
            for lease in &finished.kv_leases {
                for &pid in lease.ids() {
                    let _ = l.cancel_private_page(pid, req_id);
                }
            }
            if let Some(pl) = finished.prefix_lease.as_ref() {
                for pid in pl.retained_block_ids() {
                    let _ = l.cancel_private_page(pid, req_id);
                }
            }
        }
        drop(finished);
    }
    online.waiting.clear();
    online.queued_tally.clear();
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

    let concurrency = online.active.len();
    let mut index = 0;
    while index < online.waiting.len() {
        let id = online.waiting[index].request_id as u64;
        let is_stop = online.completed_stops.contains(&id);
        let is_cancel = online.cancelled.contains(&id);
        if is_stop || is_cancel {
            online.waiting.remove(index);
            online.queued_tally.discard(id);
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
            let shape = metrics.sample(&online.active[index], concurrency);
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
            metrics.record_shape(shape, reason);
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
    let concurrency = online.active.len();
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
            let shape = metrics.sample(&online.active[index], concurrency);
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
            metrics.record_shape(shape, reason);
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
        let eff_spec_k = engine
            .speculative
            .draft_width_with_context(online.active.len(), || {
                let mut kv = 0u64;
                let mut mixed = false;
                for seq in &online.active {
                    if seq.prefilled_tokens == seq.prompt_tokens.len() {
                        kv = kv.saturating_add(seq.current_seq_len as u64);
                    } else {
                        mixed = true;
                    }
                }
                (kv, mixed)
            });
        let step_tokens_per_seq = 1 + 2 * eff_spec_k;
        let preempted = engine.reclaim_kv_for_decode_step(
            &mut online.active,
            &mut online.slot_to_active,
            &mut online.waiting,
            step_tokens_per_seq,
            max_step_tokens,
        )?;
        if preempted > 0 {
            metrics.preemptions.fetch_add(preempted, Ordering::Relaxed);
            for req in online.waiting.iter().take(preempted as usize) {
                online
                    .queued_tally
                    .add(req.request_id as u64, true, req.prompt_tokens.len());
            }
        }
        let active_before_mm = online.active.len();
        engine.prepare_admissible_multimodal_requests(
            &mut online.active,
            &mut online.slot_to_active,
            &mut online.waiting,
            max_seqs,
            page_block_tokens,
            max_pages_per_seq,
            step_now,
        )?;
        online.mark_admissions(active_before_mm, step_now);
        let waiting_admissible = engine.front_request_admissible(
            &online.active,
            &online.waiting,
            max_seqs,
            page_block_tokens,
            step_now,
        );
        engine.step_cursor += 1;
        let sid = engine.step_cursor;
        let mut decode_active_count = 0usize;
        let mut decode_active_kv = 0u64;
        for seq in &online.active {
            if seq.prefilled_tokens == seq.prompt_tokens.len() {
                decode_active_count += 1;
                decode_active_kv = decode_active_kv.saturating_add(seq.current_seq_len as u64);
            }
        }
        let has_partial_prefill = decode_active_count != online.active.len();
        let use_spec_mixed = engine.max_mixed_step_tokens.is_some_and(|mixed_cap| {
            should_use_spec_mixed_step(
                SpecMixedStepGate {
                    spec_enabled: engine.speculative.enabled(),
                    spec_mixed_prefill: engine.spec_mixed_prefill,
                    num_spec_tokens: engine.speculative.effective_num_tokens_for_step(
                        decode_active_count,
                        decode_active_kv,
                        true,
                    ),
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
                let active_before_stage = online.active.len();
                let outcome = engine.stage_mixed_step(
                    sid,
                    mixed_cap,
                    &mut online.active,
                    &mut online.slot_to_active,
                    &mut online.waiting,
                    step_now,
                )?;
                if use_spec_mixed {
                    record_spec_mixed_plan(metrics, &outcome);
                }
                match outcome {
                    MixedStepOutcome::MixedOrPrefill { .. } => {
                        online.mark_admissions(active_before_stage, step_now);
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
                let active_before_stage = online.active.len();
                engine.stage_prefill_step(
                    sid,
                    &mut online.active,
                    &mut online.slot_to_active,
                    &mut online.waiting,
                    step_now,
                )?;
                online.mark_admissions(active_before_stage, step_now);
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
                let has_pending_drafts = online
                    .active
                    .iter()
                    .any(|seq| !seq.pending_draft_tokens.is_empty());
                let spec_active_for_overlap = engine.speculative.enabled()
                    && !engine.speculative.is_batch_bypassed(online.active.len())
                    && (engine.speculative.method != SpeculativeMethod::Ngram
                        || has_pending_drafts);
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
            let has_pending_drafts_next = online
                .active
                .iter()
                .any(|seq| !seq.pending_draft_tokens.is_empty());
            if engine.speculative.method == SpeculativeMethod::Ngram && has_pending_drafts_next {
                for seq in &mut online.active {
                    seq.pending_draft_tokens.clear();
                }
            }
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
                && !engine.speculative.is_batch_bypassed(online.active.len())
                && (engine.speculative.method != SpeculativeMethod::Ngram
                    || has_pending_drafts_next);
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
    let step_wall_us = now.duration_since(step_now).as_micros() as u64;
    let cur_l2_restored = engine
        .dram_tier_stats()
        .map_or(0, |s| s.dram_hits_tokens)
        .saturating_add(engine.shared_l2_stats().map_or(0, |s| s.pull_hits_tokens));
    let restored_tokens = cur_l2_restored
        .saturating_sub(online.prev_l2_restored_tokens)
        .min(u32::MAX as u64) as u32;
    online.prev_l2_restored_tokens = cur_l2_restored;
    let (plan_scheduled_rows, plan_graph_rows) = engine.plan_row_counts(step_id).unwrap_or((0, 0));
    let mut step_workload = build_step_workload(
        &online.active,
        restored_tokens,
        plan_scheduled_rows,
        plan_graph_rows,
        step_wall_us,
        xe_kv::now_unix_ms(),
    );

    engine.harvested_outputs_into(step_id, &mut online.harvest_scratch)?;

    engine.promote_completed_prefixes(&mut online.active, max_pages_per_seq)?;

    let dummy_page = dummy_page_value(engine);
    let mut page_table = ShadowPageTableHandle::new(
        &mut engine.shadow_page_table,
        &mut engine.dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    let (accepted_tokens, emitted_tokens) = apply_harvested_outputs(
        online,
        metrics,
        &mut engine.speculative,
        &mut page_table,
        Some(&mut engine.ledger),
        now,
    )?;
    step_workload.accepted_tokens = accepted_tokens;
    step_workload.emitted_tokens = emitted_tokens;
    if step_workload.prefill_requests > 0 || step_workload.decode_requests > 0 {
        metrics.record_step_workload(step_workload);
    }

    let _ = retire_completed_sequences(&mut page_table, Some(&mut engine.ledger), online, metrics)?;
    Ok(true)
}

/// Summarize scheduled prefill, decode, and mixed workload for one completed GPU step
/// before `promote_completed_prefixes` advances `computed_prompt_tokens`.
fn build_step_workload(
    active: &[ActiveSequence],
    restored_tokens: u32,
    plan_scheduled_rows: u32,
    plan_graph_rows: u32,
    step_wall_us: u64,
    ts_ms: u64,
) -> StepWorkload {
    let mut prefill_requests = 0u32;
    let mut prefill_uncached_tokens = 0u32;
    let mut prefill_cached_tokens = 0u32;
    let mut prefill_2x_sum = 0u128;
    let mut prefill_2x_sq_sum = 0u128;

    let mut decode_requests = 0u32;
    let mut decode_kv_tokens = 0u64;
    let mut decode_kv_sum = 0u128;
    let mut decode_kv_sq_sum = 0u128;
    let mut draft_tokens = 0u32;
    let mut verified_tokens = 0u32;

    for seq in active {
        if seq.computed_prompt_tokens < seq.prefilled_tokens {
            let delta = seq
                .prefilled_tokens
                .saturating_sub(seq.computed_prompt_tokens);
            let kv_before = seq.computed_prompt_tokens;
            prefill_requests = prefill_requests.saturating_add(1);
            prefill_uncached_tokens = prefill_uncached_tokens.saturating_add(delta as u32);
            prefill_cached_tokens = prefill_cached_tokens.saturating_add(kv_before as u32);
            // Twice the mean prefill context (`2 * kv_before + delta`), matching vLLM's
            // `iteration_workload.py` exact half-token variance convention.
            let doubled = (kv_before as u128)
                .saturating_mul(2)
                .saturating_add(delta as u128);
            prefill_2x_sum = prefill_2x_sum.saturating_add(doubled);
            prefill_2x_sq_sum = prefill_2x_sq_sum.saturating_add(doubled.saturating_mul(doubled));
        } else if seq.prefilled_tokens == seq.prompt_tokens.len() {
            decode_requests = decode_requests.saturating_add(1);
            let (kv_before, drafts, verified) = match seq.staged_verify {
                Some((start_pos, num_drafts)) => (start_pos, num_drafts, 1 + num_drafts),
                None => (seq.current_seq_len.saturating_sub(1), 0, 1),
            };
            decode_kv_tokens = decode_kv_tokens.saturating_add(kv_before as u64);
            let kv_u128 = kv_before as u128;
            decode_kv_sum = decode_kv_sum.saturating_add(kv_u128);
            decode_kv_sq_sum = decode_kv_sq_sum.saturating_add(kv_u128.saturating_mul(kv_u128));
            draft_tokens = draft_tokens.saturating_add(drafts as u32);
            verified_tokens = verified_tokens.saturating_add(verified as u32);
        }
    }

    let is_mixed = prefill_requests > 0 && decode_requests > 0;
    let computed_rows = prefill_uncached_tokens.saturating_add(verified_tokens);
    let scheduled_rows = if plan_scheduled_rows > 0 {
        plan_scheduled_rows
    } else {
        computed_rows
    };
    StepWorkload {
        ts_ms,
        prefill_requests,
        prefill_uncached_tokens,
        prefill_cached_tokens,
        prefill_restored_tokens: restored_tokens,
        decode_requests,
        decode_kv_tokens,
        var_decode_kv_tokens: population_variance_u128(
            decode_requests as usize,
            decode_kv_sum,
            decode_kv_sq_sum,
        ),
        var_prefill_length: population_variance_u128(
            prefill_requests as usize,
            prefill_2x_sum,
            prefill_2x_sq_sum,
        ) / 4.0,
        draft_tokens,
        verified_tokens,
        accepted_tokens: 0,
        emitted_tokens: 0,
        scheduled_rows,
        graph_rows: plan_graph_rows,
        step_wall_us,
        is_mixed,
    }
}

/// Apply harvested worker outputs to active sequences, discarding stale outputs for
/// cancelled/stopped/draining/unmapped slots, rewinding rejected speculative suffix pages,
/// and recording per-position speculative acceptance metrics.
///
/// Returns `(accepted_draft_tokens, emitted_tokens)`.
fn apply_harvested_outputs(
    online: &mut OnlineState,
    metrics: &OnlineMetrics,
    speculative: &mut SpeculativeConfig,
    page_table: &mut ShadowPageTableHandle<'_>,
    mut ledger: Option<&mut xe_kv::XeLedger>,
    now: Instant,
) -> Result<(u32, u32)> {
    let mut total_accepted_drafts = 0u32;
    let mut total_emitted = 0u32;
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
                    if !matches!(meta.first_token, FirstToken::Observed) {
                        let (ttft_us, _) =
                            first_token_latency_us(seq.permit_time, seq.submit_time, now);
                        metrics.observe_ttft_us(ttft_us);
                        meta.first_token.observe(metrics, seq.permit_time, now);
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
        let effective_accepted = seq.generated_tokens.len() - generated_before;
        total_emitted = total_emitted.saturating_add(effective_accepted as u32);
        if let Some((start_pos, num_drafts)) = staged {
            seq.current_seq_len = start_pos + effective_accepted;
            rewind_rejected_suffix_pages(
                seq,
                seq.current_seq_len,
                ledger.as_deref_mut(),
                page_table,
            )?;
            if num_drafts > 0 {
                let accepted_drafts = effective_accepted.saturating_sub(1);
                total_accepted_drafts =
                    total_accepted_drafts.saturating_add(accepted_drafts as u32);
                metrics
                    .spec_decode_num_drafts
                    .fetch_add(1, Ordering::Relaxed);
                metrics
                    .spec_decode_num_draft_tokens
                    .fetch_add(num_drafts as u64, Ordering::Relaxed);
                metrics
                    .spec_decode_num_accepted_tokens
                    .fetch_add(accepted_drafts as u64, Ordering::Relaxed);
                metrics.record_spec_position_outcomes(num_drafts, accepted_drafts);
                speculative.observe_acceptance(num_drafts, accepted_drafts);
            }
        }
        seq.refresh_draft_tokens(output.next_draft_slice(), speculative);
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
    Ok((total_accepted_drafts, total_emitted))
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

fn record_spec_mixed_plan(metrics: &OnlineMetrics, outcome: &MixedStepOutcome) {
    let counter = match outcome {
        MixedStepOutcome::MixedOrPrefill {
            had_decodes: true, ..
        } => &metrics.spec_mixed_staged,
        MixedStepOutcome::PureDecodeFallback => &metrics.spec_mixed_decode_fallback,
        MixedStepOutcome::MixedOrPrefill {
            had_decodes: false, ..
        } => return,
    };
    counter.fetch_add(1, Ordering::Relaxed);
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

#[derive(Default)]
struct BurstHistory {
    previous: usize,
    current: usize,
    current_apc_hit: bool,
    consecutive_single_apc: usize,
    last_multi_burst: bool,
}

impl BurstHistory {
    fn observe_submit(&mut self, idle: bool, apc_hit: bool) {
        if idle {
            if self.current > 1 {
                self.consecutive_single_apc = 0;
                self.last_multi_burst = true;
            } else if self.current == 1 {
                if self.current_apc_hit {
                    self.consecutive_single_apc = self.consecutive_single_apc.saturating_add(1);
                    if self.consecutive_single_apc >= 2 {
                        self.last_multi_burst = false;
                    }
                } else {
                    // An isolated cold/uncached request (e.g. cold prewarm) starts a fresh
                    // prefix regime, so probe the very next APC-hitting wave once.
                    self.consecutive_single_apc = 0;
                    self.last_multi_burst = false;
                }
            }
            self.previous = self.current;
            self.current = 0;
            self.current_apc_hit = false;
        }
        self.current = self.current.saturating_add(1);
        self.current_apc_hit |= apc_hit;
    }

    fn expect_overlap(&self) -> bool {
        self.previous > 1 || self.current > 1
    }

    fn should_probe_apc_burst(&self) -> bool {
        self.expect_overlap()
            || self.consecutive_single_apc == 0
            || (self.last_multi_burst && self.consecutive_single_apc == 1)
    }

    fn should_wait(
        &self,
        req: &PendingRequest,
        tree: &PrefixTree,
        chunk_cap: usize,
        step_cap: usize,
    ) -> bool {
        if req.multimodal.is_some() {
            return false;
        }
        let suffix = req.uncached_prompt_tokens(tree);
        if suffix < req.prompt_tokens.len() {
            // A cached tail can exceed the cold bypass threshold by a partial KV page.
            // Extend the idle window only if the observed burst fits one prefill step.
            let width = self
                .previous
                .max(self.current)
                .clamp(2, IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS);
            return suffix < IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS
                || (suffix <= chunk_cap && suffix <= step_cap / width);
        }
        suffix < IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS
            && self.previous <= IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS
    }
}

fn adaptive_idle_burst_tree<'a>(
    prefix_tree: Option<&'a PrefixTree>,
    adaptive: bool,
    single_dp_gap: Duration,
    active_empty: bool,
    bursts: &BurstHistory,
    front: Option<&PendingRequest>,
) -> Option<&'a PrefixTree> {
    prefix_tree.filter(|tree| {
        adaptive
            && !single_dp_gap.is_zero()
            && active_empty
            && (bursts.expect_overlap()
                || (bursts.should_probe_apc_burst()
                    && front.is_some_and(|req| {
                        req.multimodal.is_none()
                            && req.uncached_prompt_tokens(tree) < req.prompt_tokens.len()
                    })))
    })
}

// Only refine the idle timer's estimate when raw lengths would end the wait.
// Admission independently accounts for actual KV availability and step capacity.
fn idle_prefill_estimate(
    waiting: &VecDeque<PendingRequest>,
    chunk_cap: usize,
    step_cap: usize,
    tree: Option<&PrefixTree>,
) -> usize {
    let raw: usize = waiting
        .iter()
        .map(|req| req.prompt_tokens.len().clamp(1, chunk_cap))
        .sum();
    let Some(tree) = tree.filter(|_| raw >= step_cap) else {
        return raw;
    };
    let mut total = 0usize;
    for req in waiting {
        let tokens = if req.multimodal.is_some() {
            req.prompt_tokens.len()
        } else {
            req.uncached_prompt_tokens(tree)
        };
        total = total.saturating_add(tokens.clamp(1, chunk_cap));
        if total >= step_cap {
            break;
        }
    }
    total
}

#[derive(Debug, Clone, Copy)]
struct IdleBurstCoalesceState {
    short_burst: bool,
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
        if !s.short_burst
            && s.waiting_len == 1
            && s.queued_prefill_tokens >= IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS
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

#[cfg(test)]
#[path = "serve_loop/tests.rs"]
mod tests;
