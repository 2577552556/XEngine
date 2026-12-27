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

//! Continuous-batching serving scheduler and multi-tier benchmark harness.
//!
//! Owns request slots and physical 16-token KV pages via RAII handles (`SlotLease`,
//! `xe_kv::BlockLease`) and overlaps next-step decode preparation (`in_flight_depth = 1`)
//! while the 8 GPU workers execute the current step.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

use xe_kv::{
    BlockLease, BlockPool, CacheGroupKind, DramPrefixCache, PrefixLease, PrefixTree,
    QuarantineReason, SharedL2Config, SharedL2Stats, SlotToken, XeLedger,
};
use xe_wire::{
    MAX_DECODE_GRAPH_SEQS, MM_MANIFEST_PATH_BYTES, STEP_FLAG_DECODE_ONLY, STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_NEXT_PREPUBLISHED, StepHeader, StepOpcode,
};

use crate::coordinator::{
    EngineConfig, EngineError, Result, SpeculativeConfig, SpeculativeMethod, WorkerCoordinator,
};
use crate::multimodal::MultimodalRequestPayload;

mod admission;
mod decode;
mod kv_lifecycle;
mod prefill;
mod report;
mod slot_pool;
mod speculative;

use self::admission::*;
pub use self::admission::{
    DEFAULT_BACKLOG_HIGH_TOKENS, DEFAULT_BACKLOG_LOW_TOKENS, DEFAULT_PREFILL_CHUNK_SHARE,
    DEFAULT_PREFILL_CHUNK_SHARE_ALLOWANCE, DEFAULT_PREFILL_STARVATION_CAP_MS,
    PrefillSchedulingPolicy, request_kv_page_demand,
};
use self::decode::*;
use self::kv_lifecycle::*;
pub use self::report::*;
use self::slot_pool::*;
pub use self::slot_pool::{SlotLease, SlotPool};
use self::speculative::*;

/// Per-step greedy Top-2 logit diagnostics gathered across all TP ranks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepTop2Logits {
    pub top1_token: i32,
    pub top1_logit: f32,
    pub top2_token: i32,
    pub top2_logit: f32,
    pub top1_minus_top2_margin: f32,
}

/// Generated token IDs paired with per-step Top-2 logit diagnostics for a batch of prompts.
pub type GreedyTop2Batch = (Vec<Vec<i32>>, Vec<Vec<StepTop2Logits>>);

#[derive(Debug, Clone, Copy)]
struct HarvestedOutput {
    req_slot: u32,
    accepted_tokens: [i32; 8],
    accepted_len: usize,
    accepted_logprobs_bits: [u32; 8],
    next_draft_tokens: [i32; 8],
    next_draft_len: usize,
    runner_up_token: i32,
    runner_up_logprob_bits: u32,
}

impl HarvestedOutput {
    #[inline]
    fn accepted_slice(&self) -> &[i32] {
        &self.accepted_tokens[..self.accepted_len]
    }

    #[inline]
    fn accepted_logprobs_slice(&self) -> &[u32] {
        &self.accepted_logprobs_bits[..self.accepted_len]
    }

    #[inline]
    fn next_draft_slice(&self) -> &[i32] {
        &self.next_draft_tokens[..self.next_draft_len]
    }
}

/// Per-request sampling configuration forwarded to GPU workers via SHM v5.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    /// Softmax temperature (`0.0` = zero-overhead greedy argmax fast path when penalties are 0).
    pub temperature: f32,
    /// Nucleus cumulative probability threshold in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Top-K truncation (`0` or `-1` = disabled; `>= 1` = keep top-k tokens).
    pub top_k: i32,
    /// Deterministic base PRNG seed for per-step SplitMix64 sampling.
    pub seed: u64,
    /// OpenAI presence penalty in `[-2.0, 2.0]` (`0.0` = disabled).
    pub presence_penalty: f32,
    /// OpenAI frequency penalty in `[-2.0, 2.0]` (`0.0` = disabled).
    pub frequency_penalty: f32,
    /// Continue generating past EOS tokens until `max_tokens` or caller stop strings.
    pub ignore_eos: bool,
    /// Whether to return log probabilities for output tokens.
    pub logprobs: bool,
    /// Number of top log probabilities to return per token (0..=5).
    pub top_logprobs: u32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ignore_eos: false,
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn is_stochastic(self) -> bool {
        self.temperature > 0.0
    }

    #[inline]
    pub fn has_penalty(self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0
    }

    #[inline]
    pub fn needs_sampler(self) -> bool {
        self.is_stochastic() || self.has_penalty()
    }

    /// Deterministic per-step 64-bit RNG seed for generation index `step_idx` (`0, 1, 2, ...`).
    #[inline]
    pub fn step_seed(self, step_idx: u64) -> u64 {
        splitmix64(
            self.seed
                .wrapping_add(step_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        )
    }
}

/// Per-request token constraint state machine (e.g., OpenAI `response_format` JSON / JSON Schema).
///
/// Implementations live in `xe-tokenizer` (or caller crates) so `xe-scheduler` stays decoupled
/// from tokenizer and grammar internals while still enforcing exact per-step vocabulary masking.
pub trait TokenConstraint: Send {
    /// Fill `bitmask` (length [`LOGIT_MASK_WORDS`], bit `t` = 1 means token `t` is allowed).
    /// Returns `true` if a mask was written for this step, or `false` if this step is currently
    /// unconstrained (for example, while inside `<think>...</think>` reasoning).
    fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool;

    /// Advance the constraint state after `token_id` was sampled by the worker.
    fn advance(&mut self, token_id: u32);
}

struct PendingRequest {
    request_id: usize,
    prompt_tokens: Vec<i32>,
    /// Optional APC prefix-cache key tokens (salted with negative IDs on multimodal spans).
    cache_key_tokens: Option<Vec<i32>>,
    /// Optional RAII-managed staged multimodal payload for vision-enabled models.
    multimodal: Option<MultimodalRequestPayload>,
    target_output_len: usize,
    sampling: SamplingParams,
    constraint: Option<Box<dyn TokenConstraint>>,
    permit_time: Instant,
    submit_time: Instant,
}

impl PendingRequest {
    #[inline]
    fn apc_key_tokens(&self) -> &[i32] {
        self.cache_key_tokens
            .as_deref()
            .unwrap_or(&self.prompt_tokens)
    }

    fn uncached_prompt_tokens(&self, tree: &PrefixTree) -> usize {
        let block = tree.block_tokens() as usize;
        let key = self.apc_key_tokens();
        // Leave the final prompt token for sampling, as in request admission.
        let (matched, _) = tree.peek_prefix_bounded(key, key.len().saturating_sub(1) / block);
        self.prompt_tokens.len().saturating_sub(matched * block)
    }
}

struct ActiveSequence {
    request_id: usize,
    slot_lease: SlotLease,
    /// Pinned prefix nodes reused or promoted into `PrefixTree` (`0..cached_pages`).
    prefix_lease: Option<PrefixLease>,
    /// Exclusively owned single-page `BlockLease`s for `cached_pages..page_ids.len()`.
    kv_leases: Vec<BlockLease>,
    page_ids: Vec<i32>,
    prompt_tokens: Vec<i32>,
    /// Optional APC prefix-cache key tokens (salted with negative IDs on multimodal spans).
    cache_key_tokens: Option<Vec<i32>>,
    /// Active staged multimodal payload retained until prompt prefill completes.
    multimodal: Option<MultimodalRequestPayload>,
    prefilled_tokens: usize,
    /// Prompt tokens whose GPU prefill step has completed (`<= prefilled_tokens`).
    computed_prompt_tokens: usize,
    /// Prefix tokens satisfied from `PrefixTree` at admission (`< prompt_tokens.len()`).
    cached_prefix_tokens: usize,
    /// Initial uncached prompt tokens at admission (`prompt_tokens.len() - cached_prefix_tokens`).
    initial_uncached_prompt_tokens: usize,
    /// Cumulative prefill tokens ceded to waiting whole-fit prompts under chunk sharing.
    chunk_share_ceded_tokens: usize,
    /// Hybrid recurrent checkpoint slot ID to restore on the first prefill chunk (`-1` = none).
    restore_checkpoint_id: i32,
    /// Pending `(end_tokens, recurrent_slot_lease)` checkpoints staged for the in-flight prefill.
    pending_checkpoints: Vec<(usize, BlockLease)>,
    /// Stops further checkpoint slot allocation for this sequence once a boundary misses.
    checkpoint_alloc_stopped: bool,
    current_seq_len: usize,
    last_token: i32,
    generated_tokens: Vec<i32>,
    generated_top2: Vec<StepTop2Logits>,
    pending_draft_tokens: Vec<i32>,
    ngram_index: Option<Box<LongCtxNgramIndex>>,
    /// True while contiguous DSpark context KV has been populated for every token of this sequence.
    /// Set to `false` if any prefill/decode step runs without DSpark (`is_dspark_verify == 0`),
    /// preventing stale context-KV re-entry when concurrency later drops below `max_spec_batch_size`.
    dspark_ctx_valid: bool,
    staged_verify: Option<(usize, usize)>,
    target_output_len: usize,
    sampling: SamplingParams,
    constraint: Option<Box<dyn TokenConstraint>>,
    /// KV pages promised at admission for the whole request; only part may be allocated yet.
    reserved_pages: usize,
    permit_time: Instant,
    submit_time: Instant,
    first_token_time: Option<Instant>,
    last_token_time: Option<Instant>,
}

impl ActiveSequence {
    #[inline]
    fn apc_key_tokens(&self) -> &[i32] {
        self.cache_key_tokens
            .as_deref()
            .unwrap_or(&self.prompt_tokens)
    }

    #[cfg(test)]
    fn ensure_kv_pages(
        &mut self,
        target_seq_len: usize,
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        kv_pool: &BlockPool,
        shadow_page_table: &mut [i32],
        dirty_pt_slots: &mut DirtyPtSlots,
    ) -> Result<()> {
        let mut ignored_evictions = 0u64;
        self.ensure_kv_pages_with_cache(
            target_seq_len,
            page_block_tokens,
            max_pages_per_seq,
            kv_pool,
            None,
            &mut ignored_evictions,
            None,
            shadow_page_table,
            dirty_pt_slots,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "evolith#60 AN-5a: bundle context handle"
    )]
    fn ensure_kv_pages_with_cache(
        &mut self,
        target_seq_len: usize,
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        kv_pool: &BlockPool,
        prefix_tree: Option<&mut PrefixTree>,
        evictions_pages: &mut u64,
        ledger: Option<&mut XeLedger>,
        shadow_page_table: &mut [i32],
        dirty_pt_slots: &mut DirtyPtSlots,
    ) -> Result<()> {
        let needed_pages = target_seq_len.div_ceil(page_block_tokens);
        if needed_pages > max_pages_per_seq {
            return Err(EngineError::Protocol(format!(
                "sequence length {target_seq_len} exceeds max_pages_per_seq {max_pages_per_seq}"
            )));
        }
        if needed_pages > self.page_ids.len() {
            let delta = needed_pages - self.page_ids.len();
            let lease = allocate_kv_pages_with_eviction(
                delta,
                self.request_id as u64,
                kv_pool,
                prefix_tree,
                evictions_pages,
                ledger,
            )?
            .ok_or_else(|| {
                EngineError::Protocol(format!(
                    "KV BlockPool exhausted allocating {delta} pages (free={})",
                    kv_pool.available()
                ))
            })?;
            let slot_id = self.slot_lease.id() as usize;
            let slot_row_base = slot_id * max_pages_per_seq;
            let start_col = self.page_ids.len();
            for &pid in lease.ids() {
                let page_col = self.page_ids.len();
                self.page_ids.push(pid);
                shadow_page_table[slot_row_base + page_col] = pid;
            }
            mark_dirty_pt_range(dirty_pt_slots, slot_id, start_col, self.page_ids.len());
            if lease.len() == 1 {
                self.kv_leases.push(lease);
            } else {
                self.kv_leases.extend(lease.split_individual());
            }
        }
        Ok(())
    }

    /// Chronological 3-token accepted history immediately preceding `start_pos`,
    /// padded with `-1` (`DEAD_ID`) before sequence start (`pos < 0`).
    fn lookback_window(&self, start_pos: usize) -> [i32; 3] {
        let prompt_len = self.prompt_tokens.len();
        [3usize, 2, 1].map(|back| {
            let Some(idx) = start_pos.checked_sub(back) else {
                return -1;
            };
            if idx < prompt_len {
                self.prompt_tokens[idx]
            } else {
                self.generated_tokens
                    .get(idx - prompt_len)
                    .copied()
                    .unwrap_or(-1)
            }
        })
    }

    /// Token id and Engram window for a decode step that was planned while the
    /// previous step was still in flight.
    ///
    /// `stage_decode_step(..., commit_tokens_immediately = false)` freezes
    /// positions from `current_seq_len` before `generated_tokens` contains the
    /// token that step produced. Call this only after that token has been
    /// appended, and while `current_seq_len` is still the staged position.
    fn revise_overlapped_decode(&mut self) -> (i32, [i32; 3]) {
        let token = self.last_token;
        let lookback = self.lookback_window(self.current_seq_len);
        self.current_seq_len += 1;
        (token, lookback)
    }

    fn refresh_draft_tokens(&mut self, neural_drafts: &[i32], config: &SpeculativeConfig) {
        self.pending_draft_tokens.clear();
        if self.sampling.logprobs && self.sampling.top_logprobs >= 2 {
            return;
        }
        if config.method == SpeculativeMethod::Dspark && !self.dspark_ctx_valid {
            return;
        }
        if self.sampling.needs_sampler()
            && !(config.allow_stochastic_verify
                && !self.sampling.has_penalty()
                && self.constraint.is_none())
        {
            return;
        }
        match config.method {
            SpeculativeMethod::None => {}
            SpeculativeMethod::Mtp | SpeculativeMethod::Dspark | SpeculativeMethod::Dfly2 => {
                // `-1` marks unused padding slots; `-2` is the device-resident draft
                // sentinel (worker resolves the actual draft token IDs directly on
                // device in the next verify step, overlapping draft execution with
                // host scheduling and SSE token delivery).
                self.pending_draft_tokens.extend(
                    neural_drafts
                        .iter()
                        .copied()
                        .filter(|&token| token >= 0 || token == -2)
                        .take(config.num_speculative_tokens),
                );
            }
            SpeculativeMethod::Ngram => {
                self.pending_draft_tokens = ngram_draft_tokens_fast(
                    &mut self.ngram_index,
                    &self.prompt_tokens,
                    &self.generated_tokens,
                    config,
                );
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenerationScheduleStats {
    pub prefill_steps: u64,
    pub decode_steps: u64,
    pub chunked_prefill_steps: u64,
    pub decode_steps_with_partial_prefill: u64,
    pub max_active_sequences: usize,
}

/// Output metric accumulators bundled for [`ServingEngine::drive_requests`].
struct DriveMetricsOut<'a> {
    ttfts_us: &'a mut Vec<u64>,
    submit_ttfts_us: &'a mut Vec<u64>,
    tpots_us: &'a mut Vec<u64>,
    itls_us: &'a mut Vec<u64>,
    steps_out: &'a mut u64,
    overlapped_out: &'a mut u64,
}

/// Live continuous-batching engine keeping the GPU workers warm across runs.
pub struct ServingEngine {
    coordinator: WorkerCoordinator,
    slot_pool: SlotPool,
    slot_mm_dirty: Vec<bool>,
    kv_pool: BlockPool,
    pub(crate) ledger: XeLedger,
    inflight_step_fences: [Option<(u64, SlotToken)>; 2],
    inflight_shared_readers: [Vec<i32>; 2],
    seen_prefix_leaves_scratch: Vec<usize>,
    prefix_tree: Option<PrefixTree>,
    dram_cache: Option<DramPrefixCache>,
    shared_l2: Option<SharedL2Config>,
    shared_l2_stats: SharedL2Stats,
    shared_l2_hash_seed: String,
    shared_l2_published: HashSet<[u8; 32]>,
    shared_l2_published_order: VecDeque<[u8; 32]>,
    shared_l2_probed_reqs: HashSet<usize>,
    shared_l2_pull_hints: HashMap<usize, usize>,
    prefix_event_sink: Option<xe_kv::KvCacheEventSink>,
    retention_table: Option<xe_kv::SharedKvRetentionTable>,
    recurrent_pool: Option<BlockPool>,
    pages_per_prefix_node: usize,
    prefix_cache_queries_tokens: u64,
    prefix_cache_hits_tokens: u64,
    prefix_cache_evictions_pages: u64,
    shadow_page_table: Vec<i32>,
    dirty_pt_slots: DirtyPtSlots,
    decode_scratch: DecodeScratch,
    decode_mask_scratch: Vec<u32>,
    step_cursor: u64,
    init_wall_us: u64,
    worker_numa_nodes: Vec<i32>,
    max_mixed_step_tokens: Option<usize>,
    spec_mixed_prefill: bool,
    pub(crate) max_prefill_coalesce_wait_ms: u64,
    pub(crate) idle_burst_gap: Duration,
    pub(crate) idle_first_gap: Duration,
    adaptive_idle_bursts: bool,
    prefill_chunk_align: usize,
    attention_dp_width: usize,
    prefill_policy: PrefillSchedulingPolicy,
    optimistic_kv_admission: bool,
    device_token_overlap: bool,
    pub(crate) pp_decode_pipeline: bool,
    speculative: SpeculativeConfig,
    poisoned: bool,
    last_generation_schedule: GenerationScheduleStats,
}

enum MixedStepOutcome {
    MixedOrPrefill { had_decodes: bool, had_chunk: bool },
    PureDecodeFallback,
}

fn validate_serving_max_seqs(max_seqs: u32) -> Result<()> {
    if max_seqs == 0 || max_seqs > MAX_DECODE_GRAPH_SEQS {
        return Err(EngineError::Protocol(format!(
            "max_seqs={max_seqs} is outside supported decode CUDA Graph range 1..={MAX_DECODE_GRAPH_SEQS}"
        )));
    }
    Ok(())
}

/// Bind all private KV leases and deduplicated shared prefix leases for one GPU step fence.
///
/// Sequences sharing an identical `PrefixLease::leaf_node_id()` (with no sequence-exclusive
/// retained private blocks) pin the exact same ancestor chain of immutable `Shared` pages;
/// acquiring one step-scoped reader reference per unique leaf keeps `inflight_readers >= 1`
/// across the entire GPU step while avoiding O(batch * prefix_pages) redundant ledger transitions.
fn bind_step_pages_fenced(
    ledger: &mut XeLedger,
    active: &[ActiveSequence],
    token: SlotToken,
    shared_readers: &mut Vec<i32>,
    seen_prefix_leaves: &mut Vec<usize>,
) -> Result<()> {
    shared_readers.clear();
    seen_prefix_leaves.clear();
    for seq in active {
        let req_id = seq.request_id as u64;
        for lease in &seq.kv_leases {
            ledger
                .bind_private_to_fence_batch(lease.ids(), req_id, token)
                .map_err(ledger_err)?;
        }
        if let Some(ref prefix) = seq.prefix_lease {
            let block_ids = prefix.block_ids();
            if block_ids.is_empty() {
                continue;
            }
            if !prefix.has_retained_blocks() {
                let leaf_id = prefix.leaf_node_id();
                if leaf_id != 0 && seen_prefix_leaves.contains(&leaf_id) {
                    continue;
                }
                if leaf_id != 0 {
                    seen_prefix_leaves.push(leaf_id);
                }
                ledger
                    .acquire_shared_readers_batch(block_ids)
                    .map_err(ledger_err)?;
                shared_readers.extend_from_slice(block_ids);
            } else {
                for &pid in block_ids {
                    if prefix.has_retained_block(pid) {
                        ledger
                            .bind_private_to_fence(pid, req_id, token)
                            .map_err(ledger_err)?;
                    } else {
                        ledger.acquire_shared_reader(pid).map_err(ledger_err)?;
                        shared_readers.push(pid);
                    }
                }
            }
        }
    }
    Ok(())
}

impl ServingEngine {
    pub fn launch(config: EngineConfig) -> Result<Self> {
        let geometry = config.geometry;
        validate_serving_max_seqs(geometry.max_seqs)?;
        let speculative = config.speculative.clone();
        let attention_dp_width = config.launch.attention_dp_width.clamp(1, 4);
        let mut coordinator = WorkerCoordinator::launch(config)?;
        let (init_wall_us, worker_numa_nodes) = coordinator.wait_workers_ready()?;
        let num_kv_pages = coordinator.config().launch.num_kv_pages as usize;
        let dummy_page = num_kv_pages as i32;

        let pt_len = geometry.max_seqs as usize * geometry.max_pages_per_seq as usize;
        let shadow_page_table = vec![dummy_page; pt_len];
        for slot_step in [0u64, 1u64] {
            coordinator
                .plan_slot_mut(slot_step)?
                .global_kv_page_table_mut()?
                .fill(dummy_page);
        }
        let ledger = XeLedger::new(num_kv_pages, 2, false).map_err(ledger_err)?;
        let optimistic_kv_admission = !matches!(
            std::env::var("XENGINE_OPTIMISTIC_KV_ADMISSION")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "no" | "off"
        );
        Ok(Self {
            coordinator,
            slot_pool: SlotPool::new(geometry.max_seqs),
            slot_mm_dirty: vec![false; geometry.max_seqs as usize],
            kv_pool: BlockPool::new(CacheGroupKind::GlobalAndIndex, num_kv_pages),
            ledger,
            inflight_step_fences: [None, None],
            inflight_shared_readers: [Vec::new(), Vec::new()],
            seen_prefix_leaves_scratch: Vec::with_capacity(geometry.max_seqs as usize),
            prefix_tree: None,
            dram_cache: None,
            shared_l2: None,
            shared_l2_stats: SharedL2Stats::default(),
            shared_l2_hash_seed: xe_kv::kv_hash::env_kv_hash_seed(),
            shared_l2_published: HashSet::new(),
            shared_l2_published_order: VecDeque::new(),
            shared_l2_probed_reqs: HashSet::new(),
            shared_l2_pull_hints: HashMap::new(),
            prefix_event_sink: None,
            retention_table: None,
            recurrent_pool: None,
            pages_per_prefix_node: 1,
            prefix_cache_queries_tokens: 0,
            prefix_cache_hits_tokens: 0,
            prefix_cache_evictions_pages: 0,
            shadow_page_table,
            dirty_pt_slots: EMPTY_DIRTY_PT_SLOTS,
            decode_scratch: DecodeScratch::new(geometry.max_seqs as usize),
            decode_mask_scratch: Vec::new(),
            step_cursor: 0,
            init_wall_us,
            worker_numa_nodes,
            max_mixed_step_tokens: None,
            spec_mixed_prefill: false,
            max_prefill_coalesce_wait_ms: DEFAULT_PREFILL_COALESCE_WAIT_MS,
            idle_burst_gap: Duration::ZERO,
            idle_first_gap: Duration::ZERO,
            adaptive_idle_bursts: false,
            prefill_chunk_align: 4,
            attention_dp_width,
            prefill_policy: PrefillSchedulingPolicy::default(),
            optimistic_kv_admission,
            device_token_overlap: false,
            pp_decode_pipeline: std::env::var("XENGINE_PIPELINE_PARALLEL_SIZE")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(1)
                >= 2
                && matches!(
                    std::env::var("XENGINE_PP_DECODE_PIPELINE")
                        .unwrap_or_default()
                        .trim()
                        .to_ascii_lowercase()
                        .as_str(),
                    "1" | "true" | "yes" | "on"
                ),
            speculative,
            poisoned: false,
            last_generation_schedule: GenerationScheduleStats::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_for_in_memory_test(config: EngineConfig) -> Result<Self> {
        let geometry = config.geometry;
        validate_serving_max_seqs(geometry.max_seqs)?;
        let speculative = config.speculative.clone();
        let attention_dp_width = config.launch.attention_dp_width.clamp(1, 4);
        let num_kv_pages = config.launch.num_kv_pages as usize;
        let dummy_page = num_kv_pages as i32;
        let mut coordinator = WorkerCoordinator::for_in_memory_test(config)?;
        let pt_len = geometry.max_seqs as usize * geometry.max_pages_per_seq as usize;
        let shadow_page_table = vec![dummy_page; pt_len];
        for slot_step in [0u64, 1u64] {
            coordinator
                .plan_slot_mut(slot_step)?
                .global_kv_page_table_mut()?
                .fill(dummy_page);
        }
        let ledger = XeLedger::new(num_kv_pages, 2, false).map_err(ledger_err)?;
        Ok(Self {
            coordinator,
            slot_pool: SlotPool::new(geometry.max_seqs),
            slot_mm_dirty: vec![false; geometry.max_seqs as usize],
            kv_pool: BlockPool::new(CacheGroupKind::GlobalAndIndex, num_kv_pages),
            ledger,
            inflight_step_fences: [None, None],
            inflight_shared_readers: [Vec::new(), Vec::new()],
            seen_prefix_leaves_scratch: Vec::with_capacity(geometry.max_seqs as usize),
            prefix_tree: None,
            dram_cache: None,
            shared_l2: None,
            shared_l2_stats: SharedL2Stats::default(),
            shared_l2_hash_seed: String::new(),
            shared_l2_published: HashSet::new(),
            shared_l2_published_order: VecDeque::new(),
            shared_l2_probed_reqs: HashSet::new(),
            shared_l2_pull_hints: HashMap::new(),
            prefix_event_sink: None,
            retention_table: None,
            recurrent_pool: None,
            pages_per_prefix_node: 1,
            prefix_cache_queries_tokens: 0,
            prefix_cache_hits_tokens: 0,
            prefix_cache_evictions_pages: 0,
            shadow_page_table,
            dirty_pt_slots: EMPTY_DIRTY_PT_SLOTS,
            decode_scratch: DecodeScratch::new(geometry.max_seqs as usize),
            decode_mask_scratch: Vec::new(),
            step_cursor: 0,
            init_wall_us: 0,
            worker_numa_nodes: vec![-1; geometry.world_size as usize],
            max_mixed_step_tokens: None,
            spec_mixed_prefill: false,
            max_prefill_coalesce_wait_ms: DEFAULT_PREFILL_COALESCE_WAIT_MS,
            idle_burst_gap: Duration::ZERO,
            idle_first_gap: Duration::ZERO,
            adaptive_idle_bursts: false,
            prefill_chunk_align: 4,
            attention_dp_width,
            prefill_policy: PrefillSchedulingPolicy::default(),
            optimistic_kv_admission: true,
            device_token_overlap: false,
            pp_decode_pipeline: false,
            speculative,
            poisoned: false,
            last_generation_schedule: GenerationScheduleStats::default(),
        })
    }

    pub fn optimistic_kv_admission(&self) -> bool {
        self.optimistic_kv_admission
    }

    pub fn set_optimistic_kv_admission(&mut self, enabled: bool) {
        self.optimistic_kv_admission = enabled;
    }

    /// Acquire a double-buffer `(slot, generation)` fence in [`XeLedger`], bind all active
    /// sequences' private/shared KV pages to it, and publish `step_id` to workers.
    fn publish_step_fenced(&mut self, step_id: u64, active: &[ActiveSequence]) -> Result<()> {
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        let slot_idx = (step_id & 1) as usize;
        bind_step_pages_fenced(
            &mut self.ledger,
            active,
            token,
            &mut self.inflight_shared_readers[slot_idx],
            &mut self.seen_prefix_leaves_scratch,
        )?;
        self.inflight_step_fences[slot_idx] = Some((step_id, token));
        self.coordinator.publish_step(step_id)
    }

    /// Wait for `step_id` completion and retire its [`XeLedger`] fence (`mark_gpu_done` ->
    /// `finish_slot`), releasing shared readers and draining any `Draining` pages back to `Free`.
    /// On worker fault or timeout, permanently quarantines all in-flight pages.
    pub(crate) fn wait_step_completed_fenced(&mut self, step_id: u64) -> Result<()> {
        if let Err(err) = self.coordinator.wait_step_completed(step_id) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        let slot_idx = (step_id & 1) as usize;
        if let Some((stored_sid, token)) = self.inflight_step_fences[slot_idx]
            && stored_sid == step_id
        {
            self.inflight_step_fences[slot_idx] = None;
            self.ledger
                .release_shared_readers_batch(&self.inflight_shared_readers[slot_idx])
                .map_err(ledger_err)?;
            self.inflight_shared_readers[slot_idx].clear();
            self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
            let _drained = self.ledger.finish_slot(token).map_err(ledger_err)?;
        }
        Ok(())
    }

    /// Publish and await one [`StepOpcode::ReloadForward`] micro-step across all workers
    /// to execute a weight-resident Python hot-reload / counter / rollback manifest.
    ///
    /// Callers must ensure all in-flight sequences have drained before invoking this method.
    pub fn execute_reload_forward(
        &mut self,
        manifest_path: &str,
        flush_prefix_cache: bool,
    ) -> Result<()> {
        let path_bytes = manifest_path.as_bytes();
        if path_bytes.is_empty() || path_bytes.len() > MM_MANIFEST_PATH_BYTES {
            return Err(EngineError::Protocol(format!(
                "hot-reload manifest path length {} out of valid range 1..={}",
                path_bytes.len(),
                MM_MANIFEST_PATH_BYTES
            )));
        }
        if flush_prefix_cache && let Some(tree) = self.prefix_tree.as_mut() {
            let pages_per_node = tree.pages_per_node();
            let victims = tree.evict_lru_victims(usize::MAX);
            for victim in &victims {
                for &pid in victim.lease.ids() {
                    self.ledger.release_shared_ref(pid).map_err(ledger_err)?;
                }
            }
            self.prefix_cache_evictions_pages += (victims.len() * pages_per_node) as u64;
            drop(victims);
        }
        self.step_cursor += 1;
        let reload_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(reload_sid)?;
            let dst = plan.mm_manifest_path_mut()?;
            dst[..path_bytes.len()].copy_from_slice(path_bytes);
            if path_bytes.len() < dst.len() {
                dst[path_bytes.len()..].fill(0);
            }
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::ReloadForward as u32,
                num_seqs: 0,
                num_encoder_tokens: path_bytes.len() as u32,
                encoder_graph_bucket: 0,
                num_decoder_rows: 0,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(reload_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(reload_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        Ok(())
    }

    /// Publish and await one [`StepOpcode::UpdateEpReplicas`] control micro-step across all
    /// workers to update Node-Scoped EP dispatch LUTs in-place with zero weight migration.
    pub fn execute_update_ep_replicas(
        &mut self,
        active_extra_replicas: u32,
        participating_nodes: u32,
    ) -> Result<()> {
        self.step_cursor += 1;
        let update_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(update_sid)?;
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::UpdateEpReplicas as u32,
                num_seqs: 0,
                num_encoder_tokens: active_extra_replicas,
                encoder_graph_bucket: participating_nodes.max(1),
                num_decoder_rows: 0,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(update_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(update_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        Ok(())
    }

    pub fn worker_numa_nodes(&self) -> &[i32] {
        &self.worker_numa_nodes
    }

    pub fn init_wall_ms(&self) -> f64 {
        self.init_wall_us as f64 / 1000.0
    }

    pub fn last_generation_schedule(&self) -> &GenerationScheduleStats {
        &self.last_generation_schedule
    }

    pub fn set_max_prefill_chunk(&mut self, max_prefill_chunk: usize) -> Result<()> {
        if max_prefill_chunk == 0 {
            return Err(EngineError::Protocol(
                "max_prefill_chunk must be positive".to_owned(),
            ));
        }
        self.coordinator.config_mut().max_prefill_chunk = max_prefill_chunk;
        Ok(())
    }

    pub fn set_max_mixed_step_tokens(&mut self, max_mixed_step_tokens: Option<usize>) {
        self.max_mixed_step_tokens = max_mixed_step_tokens.filter(|&cap| cap > 0);
    }

    pub fn set_spec_mixed_prefill(&mut self, enabled: bool) {
        self.spec_mixed_prefill = enabled;
    }

    pub fn set_max_prefill_coalesce_wait_ms(&mut self, wait_ms: u64) {
        self.max_prefill_coalesce_wait_ms = wait_ms;
    }

    /// Configure default single-DP idle burst coalescing gaps `(first_gap, inter_arrival_gap)`
    /// used when `XENGINE_IDLE_BURST_GAP_US` / `XENGINE_IDLE_FIRST_GAP_US` are unset.
    pub fn set_idle_burst_gaps(&mut self, first_gap: Duration, inter_arrival_gap: Duration) {
        self.adaptive_idle_bursts = false;
        self.idle_burst_gap = inter_arrival_gap;
        self.idle_first_gap = first_gap.min(inter_arrival_gap);
    }

    /// Coalesce short prefills when overlapping requests indicate a burst.
    pub fn set_adaptive_idle_burst_gap(&mut self, gap: Duration) {
        self.set_idle_burst_gaps(gap, gap);
        self.adaptive_idle_bursts = true;
    }

    pub fn prefill_scheduling_policy(&self) -> PrefillSchedulingPolicy {
        self.prefill_policy
    }

    pub fn set_prefill_scheduling_policy(&mut self, policy: PrefillSchedulingPolicy) {
        self.prefill_policy = policy;
    }

    /// Align non-final chunked-prefill boundaries to `align` tokens (default `4` for
    /// DeepSeek-V4.1 `kpool` `compress_ratio == 4`).
    pub fn set_prefill_chunk_align(&mut self, align: usize) {
        self.prefill_chunk_align = align.max(1);
    }

    /// Configure Attention Data-Parallel group count (`1`, `2`, or `4`) so prefill/mixed
    /// steps enforce `max_step_tokens.div_ceil(dp_width)` per `slot % dp_width` group while
    /// scheduling up to `max_step_tokens` global tokens concurrently across DP groups.
    pub fn set_attention_dp_width(&mut self, dp_width: usize) {
        self.attention_dp_width = dp_width.clamp(1, 4);
    }

    pub fn attention_dp_width(&self) -> usize {
        self.attention_dp_width
    }

    /// Attach a non-blocking [`xe_kv::KvCacheEventSink`] to the active `PrefixTree` and
    /// `DramPrefixCache` (if enabled).
    pub fn set_prefix_event_sink(&mut self, sink: Option<xe_kv::KvCacheEventSink>) {
        self.prefix_event_sink = sink.clone();
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_event_sink(sink.clone());
        }
        if let Some(dram) = self.dram_cache.as_mut() {
            dram.set_event_sink(sink);
        }
    }

    /// Configure shared trie root soft-pinning depth on the active `PrefixTree`.
    pub fn set_prefix_soft_pin_max_depth_tokens(&mut self, max_depth_tokens: usize) {
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_soft_pin_max_depth_tokens(max_depth_tokens);
        }
    }

    /// Configure leaf eviction ordering policy on the active `PrefixTree`.
    pub fn set_prefix_eviction_policy(&mut self, policy: xe_kv::PrefixEvictionPolicy) {
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_eviction_policy(policy);
        }
    }

    /// Publish decode steps before the previous step's result is read.
    ///
    /// Workers must implement `launch`/`finish`, `STEP_FLAG_DEVICE_TOKENS`, and
    /// `STEP_FLAG_NEXT_PREPUBLISHED`, maintaining device-resident sampled tokens (and any
    /// per-slot Engram lookback window) across overlapped decode bursts.
    pub fn set_device_token_overlap(&mut self, enabled: bool) {
        let pp_size = std::env::var("XENGINE_PIPELINE_PARALLEL_SIZE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1);
        self.device_token_overlap = enabled && pp_size <= 1;
    }

    fn harvested_outputs_into(
        &mut self,
        step_id: u64,
        out: &mut Vec<HarvestedOutput>,
    ) -> Result<()> {
        out.clear();
        let result = self.coordinator.result_slot(step_id)?;
        if result.completed_step_id()? != step_id {
            return Err(EngineError::Protocol(format!(
                "completed_step_id mismatch on step {step_id}"
            )));
        }
        let header = result.header()?;
        if header.status_code != 0 {
            return Err(EngineError::Protocol(format!(
                "worker failed step {step_id} with status {}",
                header.status_code
            )));
        }
        for output in &result.outputs()?[..header.num_seq_results as usize] {
            let count = output.num_accepted as usize;
            if count == 0 || count > output.accepted_tokens.len() {
                return Err(EngineError::Protocol(format!(
                    "invalid num_accepted={count} on step {step_id}"
                )));
            }
            let mut next_draft_tokens = [-1i32; 8];
            let mut next_draft_len = 0usize;
            for &token in &output.next_draft_tokens {
                if token >= 0 || token == -2 {
                    next_draft_tokens[next_draft_len] = token;
                    next_draft_len += 1;
                }
            }
            out.push(HarvestedOutput {
                req_slot: output.req_slot,
                accepted_tokens: output.accepted_tokens,
                accepted_len: count,
                accepted_logprobs_bits: output.accepted_logprobs_bits,
                next_draft_tokens,
                next_draft_len,
                runner_up_token: if count == 1 {
                    output.accepted_tokens[1]
                } else {
                    -1
                },
                runner_up_logprob_bits: if count == 1 {
                    output.accepted_logprobs_bits[1]
                } else {
                    0
                },
            });
        }
        Ok(())
    }

    fn harvested_outputs(&mut self, step_id: u64) -> Result<Vec<HarvestedOutput>> {
        let mut out = Vec::new();
        self.harvested_outputs_into(step_id, &mut out)?;
        Ok(out)
    }

    fn plan_flags(&mut self, step_id: u64) -> Result<u32> {
        Ok(self.coordinator.plan_slot_mut(step_id)?.header_mut()?.flags)
    }

    fn plan_row_counts(&mut self, step_id: u64) -> Result<(u32, u32)> {
        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        let header = plan.header_mut()?;
        Ok((
            header.num_encoder_tokens,
            header.encoder_graph_bucket.max(header.decoder_graph_bucket),
        ))
    }

    fn or_plan_flags(&mut self, step_id: u64, bits: u32) -> Result<()> {
        self.coordinator.plan_slot_mut(step_id)?.header_mut()?.flags |= bits;
        Ok(())
    }

    /// Whether any waiting request can be admitted now under [`Self::prefill_scheduling_policy`].
    fn front_request_admissible(
        &self,
        active: &[ActiveSequence],
        waiting_permitted: &VecDeque<PendingRequest>,
        max_seqs: usize,
        page_block_tokens: usize,
        now: Instant,
    ) -> bool {
        select_next_waiting_candidate(
            active,
            waiting_permitted,
            &self.slot_pool,
            &self.kv_pool,
            self.prefix_tree.as_ref(),
            max_seqs,
            page_block_tokens,
            self.loading_area_pages(),
            self.prefill_chunk_align,
            self.prefill_policy,
            self.optimistic_kv_admission,
            now,
            None,
        )
        .is_some()
    }

    /// Reject requests that could never be admitted before any step is published, so the
    /// engine stays usable instead of failing mid-run.
    fn validate_request_kv_demand(
        &self,
        requests: impl Iterator<Item = (usize, usize)>,
        page_block_tokens: usize,
        max_pages_per_seq: usize,
    ) -> Result<()> {
        validate_request_kv_demand_with_limits(
            requests,
            page_block_tokens,
            max_pages_per_seq,
            self.kv_pool
                .capacity()
                .saturating_sub(self.loading_area_pages()),
        )
    }

    /// Generate exact greedy completions for `prompts` (`target_output_len` new tokens each).
    pub fn generate_greedy(
        &mut self,
        prompts: &[Vec<i32>],
        target_output_len: usize,
    ) -> Result<Vec<Vec<i32>>> {
        if target_output_len == 0 {
            return Ok(vec![Vec::new(); prompts.len()]);
        }
        self.generate_greedy_with_lengths(prompts, &vec![target_output_len; prompts.len()])
    }

    /// Generate exact greedy completions with an explicit output length for every prompt.
    pub fn generate_greedy_with_lengths(
        &mut self,
        prompts: &[Vec<i32>],
        target_output_lengths: &[usize],
    ) -> Result<Vec<Vec<i32>>> {
        self.generate_greedy_internal(prompts, target_output_lengths, false)
            .map(|(tokens, _)| tokens)
    }

    /// Generate exact greedy completions along with per-step global Top-2 logit diagnostics.
    pub fn generate_greedy_with_top2(
        &mut self,
        prompts: &[Vec<i32>],
        target_output_lengths: &[usize],
    ) -> Result<GreedyTop2Batch> {
        self.generate_greedy_internal(prompts, target_output_lengths, true)
    }

    fn generate_greedy_internal(
        &mut self,
        prompts: &[Vec<i32>],
        target_output_lengths: &[usize],
        record_top2: bool,
    ) -> Result<GreedyTop2Batch> {
        if prompts.len() != target_output_lengths.len() {
            return Err(EngineError::Protocol(format!(
                "prompt count {} differs from output length count {}",
                prompts.len(),
                target_output_lengths.len()
            )));
        }
        if target_output_lengths.contains(&0) {
            return Err(EngineError::Protocol(
                "greedy output lengths must be positive".to_owned(),
            ));
        }
        let mut completed = vec![Vec::new(); prompts.len()];
        let mut completed_top2 = if record_top2 {
            vec![Vec::new(); prompts.len()]
        } else {
            Vec::new()
        };
        if prompts.is_empty() {
            return Ok((completed, completed_top2));
        }
        self.last_generation_schedule = GenerationScheduleStats::default();
        let now = Instant::now();
        let mut waiting: VecDeque<PendingRequest> = prompts
            .iter()
            .zip(target_output_lengths)
            .enumerate()
            .map(|(idx, (prompt, &target_output_len))| PendingRequest {
                request_id: idx,
                prompt_tokens: prompt.clone(),
                cache_key_tokens: None,
                multimodal: None,
                target_output_len,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: now,
                submit_time: now,
            })
            .collect();
        let mut raw_prompts = VecDeque::new();
        let mut ttfts = Vec::new();
        let mut submit_ttfts = Vec::new();
        let mut tpots = Vec::new();
        let mut itls = Vec::new();
        let mut steps = 0u64;
        let mut overlapped = 0u64;

        self.drive_requests(
            prompts.len(),
            &mut waiting,
            &mut raw_prompts,
            &mut completed,
            if record_top2 {
                Some(&mut completed_top2)
            } else {
                None
            },
            DriveMetricsOut {
                ttfts_us: &mut ttfts,
                submit_ttfts_us: &mut submit_ttfts,
                tpots_us: &mut tpots,
                itls_us: &mut itls,
                steps_out: &mut steps,
                overlapped_out: &mut overlapped,
            },
        )?;
        Ok((completed, completed_top2))
    }

    /// Execute one continuous-batching benchmark tier with default seed `BENCHMARK_RANDOM_SEED`.
    pub fn run_benchmark_tier(&mut self, spec: &BenchmarkTierSpec) -> Result<BenchmarkTierResult> {
        self.run_benchmark_tier_with_seed(spec, BENCHMARK_RANDOM_SEED)
    }

    /// Execute one continuous-batching benchmark tier with semaphore `spec.concurrency` and explicit `seed`.
    pub fn run_benchmark_tier_with_seed(
        &mut self,
        spec: &BenchmarkTierSpec,
        seed: u64,
    ) -> Result<BenchmarkTierResult> {
        if spec.concurrency == 0
            || spec.num_prompts == 0
            || spec.input_len == 0
            || spec.output_len == 0
        {
            return Err(EngineError::Protocol(
                "benchmark tier dimensions must all be positive".to_owned(),
            ));
        }
        let all_prompts =
            build_deterministic_random_prompts_seeded(spec.num_prompts, spec.input_len, seed);
        let initial_admit = spec.concurrency.min(spec.num_prompts);

        let mut completed = vec![Vec::new(); spec.num_prompts];
        let mut ttfts_us = Vec::with_capacity(spec.num_prompts);
        let mut submit_ttfts_us = Vec::with_capacity(spec.num_prompts);
        let mut tpots_us = Vec::with_capacity(spec.num_prompts);
        let mut itls_us = Vec::with_capacity(spec.num_prompts * spec.output_len);
        let mut steps = 0u64;
        let mut overlapped_decode_steps = 0u64;

        let wall_start = Instant::now();
        let mut waiting_permitted: VecDeque<PendingRequest> =
            VecDeque::with_capacity(spec.concurrency);
        let mut unpermitted_pool = VecDeque::with_capacity(spec.num_prompts - initial_admit);

        for (req_id, prompt) in all_prompts.into_iter().enumerate() {
            if req_id < initial_admit {
                waiting_permitted.push_back(PendingRequest {
                    request_id: req_id,
                    prompt_tokens: prompt,
                    cache_key_tokens: None,
                    multimodal: None,
                    target_output_len: spec.output_len,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    permit_time: wall_start,
                    submit_time: wall_start,
                });
            } else {
                unpermitted_pool.push_back((req_id, prompt, spec.output_len, wall_start));
            }
        }

        self.drive_requests(
            spec.concurrency,
            &mut waiting_permitted,
            &mut unpermitted_pool,
            &mut completed,
            None,
            DriveMetricsOut {
                ttfts_us: &mut ttfts_us,
                submit_ttfts_us: &mut submit_ttfts_us,
                tpots_us: &mut tpots_us,
                itls_us: &mut itls_us,
                steps_out: &mut steps,
                overlapped_out: &mut overlapped_decode_steps,
            },
        )?;
        let wall_elapsed = wall_start.elapsed();
        let wall_secs = wall_elapsed.as_secs_f64();
        let total_out_tokens = (spec.num_prompts * spec.output_len) as f64;
        let total_all_tokens = (spec.num_prompts * (spec.input_len + spec.output_len)) as f64;

        Ok(BenchmarkTierResult {
            label: spec.label.clone(),
            repeat: 0,
            seed,
            concurrency: spec.concurrency,
            num_prompts: spec.num_prompts,
            input_len: spec.input_len,
            output_len: spec.output_len,
            steps,
            overlapped_decode_steps,
            wall_time_ms: wall_secs * 1000.0,
            output_throughput_tok_s: total_out_tokens / wall_secs,
            total_throughput_tok_s: total_all_tokens / wall_secs,
            mean_ttft_ms: mean_us_as_ms(&ttfts_us),
            median_ttft_ms: percentile_us_as_ms(&ttfts_us, 50),
            p99_ttft_ms: percentile_us_as_ms(&ttfts_us, 99),
            mean_submit_ttft_ms: mean_us_as_ms(&submit_ttfts_us),
            median_submit_ttft_ms: percentile_us_as_ms(&submit_ttfts_us, 50),
            p99_submit_ttft_ms: percentile_us_as_ms(&submit_ttfts_us, 99),
            mean_tpot_ms: mean_us_as_ms(&tpots_us),
            median_tpot_ms: percentile_us_as_ms(&tpots_us, 50),
            p99_tpot_ms: percentile_us_as_ms(&tpots_us, 99),
            mean_itl_ms: mean_us_as_ms(&itls_us),
            median_itl_ms: percentile_us_as_ms(&itls_us, 50),
            p99_itl_ms: percentile_us_as_ms(&itls_us, 99),
        })
    }

    fn drive_requests(
        &mut self,
        concurrency_cap: usize,
        waiting_permitted: &mut VecDeque<PendingRequest>,
        unpermitted_pool: &mut VecDeque<(usize, Vec<i32>, usize, Instant)>,
        completed: &mut [Vec<i32>],
        mut completed_top2: Option<&mut [Vec<StepTop2Logits>]>,
        metrics_out: DriveMetricsOut<'_>,
    ) -> Result<()> {
        let DriveMetricsOut {
            ttfts_us,
            submit_ttfts_us,
            tpots_us,
            itls_us,
            steps_out,
            overlapped_out,
        } = metrics_out;
        if self.poisoned {
            return Err(EngineError::Protocol(
                "serving engine is poisoned after a failed in-flight step".to_owned(),
            ));
        }
        let geometry = self.coordinator.config().geometry;
        let max_seqs = geometry.max_seqs as usize;
        let max_step_tokens = geometry.max_step_tokens as usize;
        let max_prefill_chunk = self.coordinator.config().max_prefill_chunk;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        self.validate_request_kv_demand(
            waiting_permitted
                .iter()
                .map(|req| (req.prompt_tokens.len(), req.target_output_len))
                .chain(
                    unpermitted_pool
                        .iter()
                        .map(|(_, prompt, target_out, _)| (prompt.len(), *target_out)),
                ),
            page_block_tokens,
            max_pages_per_seq,
        )?;
        self.poisoned = true;

        let mut active: Vec<ActiveSequence> = Vec::with_capacity(max_seqs.min(concurrency_cap));
        let mut slot_to_active: Vec<usize> = vec![usize::MAX; max_seqs];
        let mut consecutive_prefills = 0usize;
        let mut prestaged_step_id: Option<u64> = None;
        // A decode step published before its predecessor's result was read, and whether its
        // plan promised that the step after it is also published ahead.
        let mut published_ahead: Option<(u64, bool)> = None;
        let mut pp_1f1b_split: Option<(usize, bool)> = None;
        let max_ctx = self
            .coordinator
            .config()
            .launch
            .max_model_len
            .unwrap_or(max_pages_per_seq * page_block_tokens);

        while !active.is_empty() || !waiting_permitted.is_empty() || !unpermitted_pool.is_empty() {
            let mut ahead_promise = None;
            let step_id = if let Some((ahead_step, promise)) = published_ahead.take() {
                *overlapped_out += 1;
                ahead_promise = Some(promise);
                ahead_step
            } else if let Some(ready_step) = prestaged_step_id.take() {
                *overlapped_out += 1;
                ready_step
            } else {
                let step_now = Instant::now();
                self.prepare_dram_tier_for_step(
                    &active,
                    waiting_permitted,
                    max_seqs,
                    page_block_tokens,
                    step_now,
                )?;
                let spec_active_for_step =
                    self.speculative.enabled() && !self.speculative.is_batch_bypassed(active.len());
                let step_tokens_per_seq = if spec_active_for_step {
                    1 + 2 * self.speculative.effective_num_tokens(active.len())
                } else {
                    1
                };
                let _ = self.reclaim_kv_for_decode_step(
                    &mut active,
                    &mut slot_to_active,
                    waiting_permitted,
                    step_tokens_per_seq,
                    max_step_tokens,
                )?;
                self.prepare_admissible_multimodal_requests(
                    &mut active,
                    &mut slot_to_active,
                    waiting_permitted,
                    max_seqs,
                    page_block_tokens,
                    max_pages_per_seq,
                    step_now,
                )?;
                let waiting_admissible = self.front_request_admissible(
                    &active,
                    waiting_permitted,
                    max_seqs,
                    page_block_tokens,
                    step_now,
                );
                self.step_cursor += 1;
                let sid = self.step_cursor;
                let decode_active_count = active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .count();
                let has_partial_prefill = decode_active_count != active.len();
                if !self.speculative.enabled()
                    && let Some(mixed_cap) = self.max_mixed_step_tokens
                {
                    let can_attempt_mixed = has_partial_prefill || waiting_admissible;
                    if can_attempt_mixed {
                        match self.stage_mixed_step(
                            sid,
                            mixed_cap,
                            &mut active,
                            &mut slot_to_active,
                            waiting_permitted,
                            step_now,
                        )? {
                            MixedStepOutcome::MixedOrPrefill {
                                had_decodes,
                                had_chunk,
                            } => {
                                self.last_generation_schedule.prefill_steps += 1;
                                if had_chunk {
                                    self.last_generation_schedule.chunked_prefill_steps += 1;
                                }
                                if had_decodes && (has_partial_prefill || had_chunk) {
                                    self.last_generation_schedule
                                        .decode_steps_with_partial_prefill += 1;
                                }
                                self.last_generation_schedule.max_active_sequences = self
                                    .last_generation_schedule
                                    .max_active_sequences
                                    .max(active.len());
                                consecutive_prefills += 1;
                            }
                            MixedStepOutcome::PureDecodeFallback => {
                                self.last_generation_schedule.decode_steps += 1;
                                if has_partial_prefill {
                                    self.last_generation_schedule
                                        .decode_steps_with_partial_prefill += 1;
                                }
                                consecutive_prefills = 0;
                            }
                        }
                    } else {
                        self.stage_decode_or_pp_1f1b(
                            sid,
                            &mut active,
                            &mut pp_1f1b_split,
                            max_ctx,
                            has_partial_prefill,
                            waiting_admissible,
                        )?;
                        self.last_generation_schedule.decode_steps += 1;
                        consecutive_prefills = 0;
                    }
                } else {
                    let run_prefill = (has_partial_prefill || waiting_admissible)
                        && should_schedule_prefill(
                            decode_active_count,
                            active.len(),
                            has_partial_prefill,
                            max_seqs,
                            max_step_tokens,
                            max_prefill_chunk,
                            waiting_permitted,
                            consecutive_prefills,
                            self.prefill_policy.max_consecutive_prefills,
                            self.max_prefill_coalesce_wait_ms,
                        );
                    if run_prefill {
                        let continued_chunk = active.iter().any(|seq| {
                            seq.prefilled_tokens > seq.cached_prefix_tokens
                                && seq.prefilled_tokens < seq.prompt_tokens.len()
                        });
                        self.stage_prefill_step(
                            sid,
                            &mut active,
                            &mut slot_to_active,
                            waiting_permitted,
                            step_now,
                        )?;
                        self.last_generation_schedule.prefill_steps += 1;
                        if continued_chunk
                            || active
                                .iter()
                                .any(|seq| seq.prefilled_tokens < seq.prompt_tokens.len())
                        {
                            self.last_generation_schedule.chunked_prefill_steps += 1;
                        }
                        self.last_generation_schedule.max_active_sequences = self
                            .last_generation_schedule
                            .max_active_sequences
                            .max(active.len());
                        consecutive_prefills += 1;
                    } else {
                        self.stage_decode_or_pp_1f1b(
                            sid,
                            &mut active,
                            &mut pp_1f1b_split,
                            max_ctx,
                            has_partial_prefill,
                            waiting_admissible,
                        )?;
                        self.last_generation_schedule.decode_steps += 1;
                        if has_partial_prefill {
                            self.last_generation_schedule
                                .decode_steps_with_partial_prefill += 1;
                        }
                        consecutive_prefills = 0;
                    }
                }
                sid
            };
            let waiting_admissible = self.front_request_admissible(
                &active,
                waiting_permitted,
                max_seqs,
                page_block_tokens,
                Instant::now(),
            );

            let has_prefix_cache = self.has_prefix_cache();
            let was_pp_1f1b = pp_1f1b_split.is_some();
            let publish_next = if let Some((mid, next_is_b)) = pp_1f1b_split {
                self.advance_pp_1f1b_decode(
                    step_id,
                    ahead_promise,
                    (mid, next_is_b),
                    (max_ctx, waiting_admissible),
                    &mut active,
                    Pp1f1bDecodeState {
                        steps_out,
                        published_ahead: &mut published_ahead,
                        pp_1f1b_split: &mut pp_1f1b_split,
                    },
                )?;
                false
            } else {
                match ahead_promise {
                    Some(promise) => promise,
                    None => {
                        let overlap_kv_fits =
                            decode_extra_kv_pages_needed(&active, page_block_tokens, 1)
                                <= self.reclaimable_kv_pages();
                        let spec_active_for_overlap = self.speculative.enabled()
                            && !self.speculative.is_batch_bypassed(active.len());
                        let promise = self.device_token_overlap
                            && !spec_active_for_overlap
                            && overlap_kv_fits
                            && self.plan_flags(step_id)? & STEP_FLAG_DECODE_ONLY != 0
                            && decode_continues_for_all(
                                &active,
                                waiting_admissible,
                                0,
                                has_prefix_cache,
                            );
                        if promise {
                            self.or_plan_flags(step_id, STEP_FLAG_NEXT_PREPUBLISHED)?;
                        }
                        self.publish_step_fenced(step_id, &active)?;
                        *steps_out += 1;
                        promise
                    }
                }
            };

            // Device-token overlap: while the GPUs run `step_id`, publish the next decode step
            // from known sequence lengths. Workers take its input tokens from the tokens they
            // sampled on the GPU, so the GPUs never wait for this loop to read `step_id`'s result.
            if publish_next {
                let next_sid = self.step_cursor + 1;
                self.step_cursor = next_sid;
                self.last_generation_schedule.decode_steps += 1;
                self.stage_decode_step(
                    next_sid,
                    &mut active,
                    page_block_tokens,
                    max_pages_per_seq,
                    true,
                )?;
                let next_overlap_kv_fits =
                    decode_extra_kv_pages_needed(&active, page_block_tokens, 1)
                        <= self.reclaimable_kv_pages();
                let spec_active_for_next =
                    self.speculative.enabled() && !self.speculative.is_batch_bypassed(active.len());
                let promise = !spec_active_for_next
                    && next_overlap_kv_fits
                    && decode_continues_for_all(&active, waiting_admissible, 1, has_prefix_cache);
                let mut flags = STEP_FLAG_DEVICE_TOKENS;
                if promise {
                    flags |= STEP_FLAG_NEXT_PREPUBLISHED;
                }
                self.or_plan_flags(next_sid, flags)?;
                self.publish_step_fenced(next_sid, &active)?;
                *steps_out += 1;
                published_ahead = Some((next_sid, promise));
            }

            // `in_flight_depth = 1` overlap: if no prefills are waiting and every active
            // sequence still needs >= 2 tokens (so none retires after `step_id`), pre-allocate
            // pages and pre-write `plan_slot(step_id + 1)` while the 8 GPUs execute `step_id`.
            let will_enter_1f1b = self.pp_decode_pipeline
                && !self.speculative.enabled()
                && !waiting_admissible
                && pp_1f1b_cohorts_ready(
                    &active,
                    active.len().div_ceil(2),
                    max_ctx,
                    has_prefix_cache,
                );
            let spec_active_for_overlap =
                self.speculative.enabled() && !self.speculative.is_batch_bypassed(active.len());
            let can_overlap_next = !publish_next
                && !was_pp_1f1b
                && ahead_promise.is_none()
                && !will_enter_1f1b
                && !spec_active_for_overlap
                && decode_extra_kv_pages_needed(&active, page_block_tokens, 1)
                    <= self.reclaimable_kv_pages()
                && decode_continues_for_all(&active, waiting_admissible, 0, has_prefix_cache);

            if can_overlap_next {
                let next_sid = self.step_cursor + 1;
                self.last_generation_schedule.decode_steps += 1;
                self.stage_decode_step(
                    next_sid,
                    &mut active,
                    page_block_tokens,
                    max_pages_per_seq,
                    false,
                )?;
                prestaged_step_id = Some(next_sid);
            }

            self.wait_step_completed_fenced(step_id)?;
            let now = Instant::now();

            let emitted = self.harvested_outputs(step_id)?;

            self.promote_completed_prefixes(&mut active, max_pages_per_seq)?;

            let collect_top2 = completed_top2.is_some();
            for output in emitted {
                let idx = *slot_to_active
                    .get(output.req_slot as usize)
                    .unwrap_or(&usize::MAX);
                if idx >= active.len() {
                    continue;
                }
                let seq = &mut active[idx];
                let accept_cap = output.accepted_len.min(
                    seq.target_output_len
                        .saturating_sub(seq.generated_tokens.len()),
                );
                if let Some((start_pos, _)) = seq.staged_verify.take() {
                    seq.current_seq_len = start_pos + accept_cap;
                    let dummy_page = self.coordinator.config().launch.num_kv_pages as i32;
                    let mut page_table = ShadowPageTableHandle::new(
                        &mut self.shadow_page_table,
                        &mut self.dirty_pt_slots,
                        page_block_tokens,
                        max_pages_per_seq,
                        dummy_page,
                    );
                    rewind_rejected_suffix_pages(
                        seq,
                        seq.current_seq_len,
                        Some(&mut self.ledger),
                        &mut page_table,
                    )?;
                }
                for (accepted_idx, &tok) in output.accepted_slice()[..accept_cap].iter().enumerate()
                {
                    if let Some(prev_t) = seq.last_token_time {
                        let itl = now.duration_since(prev_t).as_micros() as u64;
                        itls_us.push(itl);
                    } else {
                        let (ttft, submit_ttft) =
                            first_token_latency_us(seq.permit_time, seq.submit_time, now);
                        ttfts_us.push(ttft);
                        submit_ttfts_us.push(submit_ttft);
                        seq.first_token_time = Some(now);
                    }
                    seq.last_token_time = Some(now);
                    seq.last_token = tok;
                    seq.generated_tokens.push(tok);
                    if let Some(constraint) = seq.constraint.as_mut() {
                        constraint.advance(tok as u32);
                    }
                    if collect_top2 {
                        let top1_logit = f32::from_bits(
                            output
                                .accepted_logprobs_slice()
                                .get(accepted_idx)
                                .copied()
                                .unwrap_or(0),
                        );
                        let top2_logit = f32::from_bits(output.runner_up_logprob_bits);
                        seq.generated_top2.push(StepTop2Logits {
                            top1_token: tok,
                            top1_logit,
                            top2_token: output.runner_up_token,
                            top2_logit,
                            top1_minus_top2_margin: top1_logit - top2_logit,
                        });
                    }
                }
                seq.refresh_draft_tokens(output.next_draft_slice(), &self.speculative);
            }

            // `decode_continues_for_all` guaranteed that no sequence retires after `step_id`.
            if published_ahead.is_some() {
                consecutive_prefills = 0;
                continue;
            }

            if let Some(next_sid) = prestaged_step_id {
                self.step_cursor = next_sid;
                {
                    let mut plan = self.coordinator.plan_slot_mut(next_sid)?;
                    for (i, seq) in active.iter_mut().enumerate() {
                        // The in-flight step's token is now in `generated_tokens`.
                        // Recompute the 3-token window the pre-stage froze too early.
                        let (token, lookback) = seq.revise_overlapped_decode();
                        plan.token_ids_mut()?[i] = token;
                        plan.engram_prev_window_mut()?[i * 3..i * 3 + 3].copy_from_slice(&lookback);
                    }
                }
                consecutive_prefills = 0;
                continue;
            }

            // Retire completed requests (RAII drops `SlotLease` and `Vec<BlockLease>` automatically)
            let dummy_page = self.coordinator.config().launch.num_kv_pages as i32;
            let mut idx = 0;
            while idx < active.len() {
                if active[idx].generated_tokens.len() >= active[idx].target_output_len {
                    let mut finished = active.swap_remove(idx);
                    let freed_slot = finished.slot_lease.id() as usize;
                    slot_to_active[freed_slot] = usize::MAX;
                    let row_start = freed_slot * max_pages_per_seq;
                    self.shadow_page_table[row_start..row_start + max_pages_per_seq]
                        .fill(dummy_page);
                    mark_dirty_pt_range(&mut self.dirty_pt_slots, freed_slot, 0, max_pages_per_seq);
                    if idx < active.len() {
                        let moved_slot = active[idx].slot_lease.id() as usize;
                        slot_to_active[moved_slot] = idx;
                    }

                    if finished.generated_tokens.len() > 1
                        && let (Some(first_t), Some(last_t)) =
                            (finished.first_token_time, finished.last_token_time)
                    {
                        let span_us = last_t.duration_since(first_t).as_micros() as u64;
                        let denom = (finished.generated_tokens.len() - 1) as u64;
                        tpots_us.push(span_us / denom);
                    }
                    completed[finished.request_id] = std::mem::take(&mut finished.generated_tokens);
                    if let Some(top2_out) = completed_top2.as_deref_mut() {
                        top2_out[finished.request_id] =
                            std::mem::take(&mut finished.generated_top2);
                    }
                    for lease in &finished.kv_leases {
                        for &pid in lease.ids() {
                            self.ledger
                                .cancel_private_page(pid, finished.request_id as u64)
                                .map_err(ledger_err)?;
                        }
                    }
                    if let Some(pl) = finished.prefix_lease.as_ref() {
                        for pid in pl.retained_block_ids() {
                            self.ledger
                                .cancel_private_page(pid, finished.request_id as u64)
                                .map_err(ledger_err)?;
                        }
                    }
                    drop(finished);

                    // Release concurrency permit immediately to next waiting request
                    if let Some((req_id, prompt, target_out, submit_time)) =
                        unpermitted_pool.pop_front()
                    {
                        waiting_permitted.push_back(PendingRequest {
                            request_id: req_id,
                            prompt_tokens: prompt,
                            cache_key_tokens: None,
                            multimodal: None,
                            target_output_len: target_out,
                            sampling: SamplingParams::default(),
                            constraint: None,
                            permit_time: now,
                            submit_time,
                        });
                    }
                } else {
                    idx += 1;
                }
            }
        }
        self.poisoned = false;
        Ok(())
    }

    pub fn shutdown(mut self) -> Result<()> {
        if self.poisoned {
            return Err(EngineError::Protocol(
                "cannot gracefully shut down engine after failed in-flight step; cluster aborted"
                    .to_owned(),
            ));
        }
        self.step_cursor += 1;
        let stop_step = self.step_cursor;
        self.coordinator.shutdown_and_wait(stop_step)
    }

    pub fn shutdown_with_stats(mut self) -> Result<(u32, u32)> {
        if self.poisoned {
            return Err(EngineError::Protocol(
                "cannot gracefully shut down engine after failed in-flight step; cluster aborted"
                    .to_owned(),
            ));
        }
        self.step_cursor += 1;
        let stop_step = self.step_cursor;
        self.coordinator.shutdown_and_wait_with_stats(stop_step)
    }
}

/// SplitMix64 bit-mixing hash used for deterministic prompt generation and sampling seeds.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Generate `num_prompts` deterministic pseudo-random token sequences in `[256, 65536)`
/// using the default [`BENCHMARK_RANDOM_SEED`].
pub fn build_deterministic_random_prompts(num_prompts: usize, input_len: usize) -> Vec<Vec<i32>> {
    build_deterministic_random_prompts_seeded(num_prompts, input_len, BENCHMARK_RANDOM_SEED)
}

/// Generate `num_prompts` deterministic pseudo-random token sequences in `[256, 65536)`
/// parameterized by `seed` so each `(round, tier)` receives fresh uncached prompts.
pub fn build_deterministic_random_prompts_seeded(
    num_prompts: usize,
    input_len: usize,
    seed: u64,
) -> Vec<Vec<i32>> {
    let mut prompts = Vec::with_capacity(num_prompts);
    let mut state: u64 = splitmix64(seed);
    for p in 0..num_prompts {
        let mut row = Vec::with_capacity(input_len);
        let prompt_mix = splitmix64(
            seed.wrapping_add(
                (p as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9),
            ),
        );
        state = state.rotate_left(17) ^ prompt_mix;
        for _ in 0..input_len {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let tok = 256 + ((state >> 32) as i32).rem_euclid(65_000);
            row.push(tok);
        }
        prompts.push(row);
    }
    prompts
}

#[cfg(test)]
mod tests;

#[path = "serve_loop.rs"]
pub mod serve_loop;
pub use serve_loop::{
    EngineActivitySnapshot, EngineActivityState, EngineState, EventSink, LoopEvent,
    LoopFinishReason, MAX_SPEC_POSITION_DEPTH, MockScript, OnlineConfig, OnlineMetrics,
    QueuedWorkload, QueuedWorkloadTally, RequestShape, ServeLoopHandle, StepLogprob,
    StepRooflineSample, StepTopLogprob, StepWorkload, SubmitError, SubmitRequest,
    TPOT_BUCKET_BOUNDS_SECS, TTFT_BUCKET_BOUNDS_SECS, compute_step_logprob,
    population_variance_u128, spawn as spawn_serve_loop, spawn_mock,
    spawn_with_state as spawn_serve_loop_with_state,
};
