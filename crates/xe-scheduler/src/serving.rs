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
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use xe_kv::{
    BlockLease, BlockPool, CacheGroupKind, DramPrefixCache, DramTierConfig, DramTierStats,
    KvCacheEvent, KvMedium, KvTransferOp, LedgerCounts, PrefixLease, PrefixTree, QuarantineReason,
    SharedL2Config, SharedL2Stats, SlotToken, XeLedger, chained_block_hashes, shared_l2_key_hex,
};
use xe_wire::{
    DECODE_GRAPH_BUCKETS, KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_H2D, KV_TRANSFER_DIR_L2_PULL,
    KV_TRANSFER_DIR_L2_PUT, LOGIT_MASK_WORDS, MAX_DECODE_GRAPH_SEQS, MM_MANIFEST_PATH_BYTES,
    STEP_FLAG_DECODE_ONLY, STEP_FLAG_DEVICE_TOKENS, STEP_FLAG_LOGIT_MASK, STEP_FLAG_MULTIMODAL,
    STEP_FLAG_NEXT_PREPUBLISHED, STEP_FLAG_PENALTY, STEP_FLAG_SAMPLING, StepHeader, StepOpcode,
};

use crate::coordinator::{
    EngineConfig, EngineError, Result, SpeculativeConfig, SpeculativeMethod, WorkerCoordinator,
};
use crate::multimodal::MultimodalRequestPayload;
use crate::select_graph_bucket;

struct SlotPoolInner {
    /// Free slots partitioned by `slot % 4`, each kept in descending order so `.pop()` yields
    /// the lowest free slot ID in that residue class.
    free_by_mod4: [Vec<u32>; 4],
    active_by_mod4: [usize; 4],
    available: usize,
    capacity: usize,
}

/// DP-balanced free-list pool of active sequence slot IDs `0..max_seqs` with RAII release on `Drop`.
#[derive(Clone)]
pub struct SlotPool {
    inner: Arc<Mutex<SlotPoolInner>>,
}

impl SlotPool {
    pub fn new(max_seqs: u32) -> Self {
        let mut free_by_mod4: [Vec<u32>; 4] = Default::default();
        for slot in (0..max_seqs).rev() {
            free_by_mod4[(slot % 4) as usize].push(slot);
        }
        Self {
            inner: Arc::new(Mutex::new(SlotPoolInner {
                free_by_mod4,
                active_by_mod4: [0; 4],
                available: max_seqs as usize,
                capacity: max_seqs as usize,
            })),
        }
    }

    pub fn available(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .available
    }

    pub fn capacity(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .capacity
    }

    pub fn allocate(&self) -> Option<SlotLease> {
        self.allocate_with_dp_filter(1, |_| true)
    }

    pub fn available_by_dp(&self, dp_width: usize) -> [usize; 4] {
        let dp_w = dp_width.clamp(1, 4);
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut counts = [0usize; 4];
        for r in 0..4 {
            counts[r % dp_w] += guard.free_by_mod4[r].len();
        }
        counts
    }

    pub fn allocate_with_dp_filter<F>(&self, dp_width: usize, allow_dp: F) -> Option<SlotLease>
    where
        F: Fn(usize) -> bool,
    {
        let dp_w = dp_width.clamp(1, 4);
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Balance `slot % 2` first (DP2), then `slot % 4` (DP4), tie-breaking by lowest slot ID.
        let mut best: Option<(usize, usize, u32, usize)> = None;
        for r in 0..4 {
            if !allow_dp(r % dp_w) {
                continue;
            }
            if let Some(&cand_slot) = guard.free_by_mod4[r].last() {
                let mod2_cnt = guard.active_by_mod4[r & 1] + guard.active_by_mod4[(r & 1) + 2];
                let mod4_cnt = guard.active_by_mod4[r];
                let key = (mod2_cnt, mod4_cnt, cand_slot, r);
                if best.is_none_or(|cur| key < cur) {
                    best = Some(key);
                }
            }
        }
        let (_, _, _, best_r) = best?;
        let slot = guard.free_by_mod4[best_r].pop()?;
        guard.active_by_mod4[best_r] += 1;
        guard.available = guard.available.saturating_sub(1);
        Some(SlotLease {
            pool: Arc::clone(&self.inner),
            slot: Some(slot),
        })
    }
}

/// RAII handle returning a request slot ID to [`SlotPool`] on `Drop` without panicking.
pub struct SlotLease {
    pool: Arc<Mutex<SlotPoolInner>>,
    slot: Option<u32>,
}

impl SlotLease {
    pub fn id(&self) -> u32 {
        self.slot.unwrap_or(0)
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let mut guard = self
                .pool
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let r = (slot % 4) as usize;
            guard.active_by_mod4[r] = guard.active_by_mod4[r].saturating_sub(1);
            let bucket = &mut guard.free_by_mod4[r];
            let pos = bucket.partition_point(|&x| x > slot);
            bucket.insert(pos, slot);
            guard.available += 1;
        }
    }
}

mod report;
pub use self::report::*;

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

/// Default hard starvation cap (ms) before an aged waiting request preempts SRPT ordering.
pub const DEFAULT_PREFILL_STARVATION_CAP_MS: u64 = 60_000;
/// Default remaining prefill backlog (tokens) at or below which mixed steps stay at `mixed_cap`.
pub const DEFAULT_BACKLOG_LOW_TOKENS: usize = 2_048;
/// Default remaining prefill backlog (tokens) at or above which mixed steps scale to `max_step_tokens`.
pub const DEFAULT_BACKLOG_HIGH_TOKENS: usize = 16_384;

/// Default minimum fraction of a prefill step retained by an active chunked long prompt
/// when sharing passes with waiting whole-fit short prompts (`EvolvingInfra` FCFS chunk sharing).
pub const DEFAULT_PREFILL_CHUNK_SHARE: f64 = 0.5;
/// Default maximum cumulative fraction of a chunked prompt's own uncached tokens that it may
/// cede to waiting short prompts before reclaiming whole passes (`10%` -> `<= 4%` long P99 cost).
pub const DEFAULT_PREFILL_CHUNK_SHARE_ALLOWANCE: f64 = 0.1;

/// Compute the aligned chunk cap for an in-flight chunked prefill sequence when sharing its
/// pass with waiting whole-fit prompts, respecting both the per-pass floor (`chunk_share_ratio`)
/// and cumulative allowance (`chunk_share_allowance * initial_uncached_prompt_tokens`).
pub(crate) fn compute_chunk_share_cap(
    normal_chunk_len: usize,
    initial_uncached_prompt_tokens: usize,
    already_ceded_tokens: usize,
    waiting_whole_fit_tokens: usize,
    chunk_share_ratio: f64,
    chunk_share_allowance: f64,
    chunk_align: usize,
) -> usize {
    if normal_chunk_len == 0
        || waiting_whole_fit_tokens == 0
        || !(0.0..1.0).contains(&chunk_share_ratio)
        || chunk_share_ratio <= 0.0
        || chunk_share_allowance <= 0.0
    {
        return normal_chunk_len;
    }
    let align = chunk_align.max(1);
    let max_total_cede =
        ((initial_uncached_prompt_tokens as f64) * chunk_share_allowance).round() as usize;
    let allowance_left = max_total_cede.saturating_sub(already_ceded_tokens);
    if allowance_left < align {
        return normal_chunk_len;
    }
    let min_keep = (((normal_chunk_len as f64) * chunk_share_ratio).ceil() as usize)
        .div_ceil(align)
        .saturating_mul(align)
        .min(normal_chunk_len);
    let max_step_cede = normal_chunk_len.saturating_sub(min_keep);
    let desired_cede = (waiting_whole_fit_tokens
        .min(allowance_left)
        .min(max_step_cede)
        / align)
        * align;
    let aligned_keep = normal_chunk_len.saturating_sub(desired_cede);
    aligned_keep.max(min_keep).min(normal_chunk_len)
}

/// Prefill scheduling policy for mixed-length and APC-heavy workloads (Issue #40 Proposal 4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillSchedulingPolicy {
    /// Order waiting/partial-prefill requests by Shortest Remaining Processing Time (SRPT)
    /// over effective uncached prompt tokens (`prompt_len - cached_prefix_tokens`).
    /// Equal uncached lengths tie-break by `(submit_time, request_id)` (exact FIFO).
    pub srpt_enabled: bool,
    /// Hard starvation cap in milliseconds. Any waiting request whose age since `submit_time`
    /// reaches this cap preempts SRPT ordering (oldest starved request first) and holds back
    /// shorter admissions until KV pages drain enough to admit it. `0` disables starvation promotion.
    pub starvation_cap_ms: u64,
    /// Dynamically ramp mixed-step token budget from `mixed_cap` up to `max_step_tokens`
    /// as remaining prefill backlog grows from `backlog_low_tokens` to `backlog_high_tokens`.
    pub dynamic_budget_enabled: bool,
    /// Remaining prefill backlog (tokens) at or below which mixed steps stay at `mixed_cap`.
    pub backlog_low_tokens: usize,
    /// Remaining prefill backlog (tokens) at or above which mixed steps use `max_step_tokens`.
    pub backlog_high_tokens: usize,
    /// Maximum consecutive standalone prefill steps before forcing a decode step when
    /// decode-ready sequences exist (non-mixed / speculative mode). `0` = unlimited (prefill-first).
    pub max_consecutive_prefills: usize,
    /// Minimum fraction of the prefill step budget preserved for an active chunked prompt when
    /// sharing a pass with waiting whole-fit prompts (`0.0` disables chunk sharing).
    pub chunk_share_ratio: f64,
    /// Maximum cumulative fraction of a chunked prompt's initial uncached tokens it may cede
    /// to waiting prompts across its chunks before taking full passes again.
    pub chunk_share_allowance: f64,
}

impl Default for PrefillSchedulingPolicy {
    fn default() -> Self {
        Self {
            srpt_enabled: true,
            starvation_cap_ms: DEFAULT_PREFILL_STARVATION_CAP_MS,
            dynamic_budget_enabled: true,
            backlog_low_tokens: DEFAULT_BACKLOG_LOW_TOKENS,
            backlog_high_tokens: DEFAULT_BACKLOG_HIGH_TOKENS,
            max_consecutive_prefills: 1,
            chunk_share_ratio: DEFAULT_PREFILL_CHUNK_SHARE,
            chunk_share_allowance: DEFAULT_PREFILL_CHUNK_SHARE_ALLOWANCE,
        }
    }
}

impl PrefillSchedulingPolicy {
    /// Strict FIFO waiting admission with fixed `mixed_cap` budget (legacy baseline behavior).
    pub const fn fifo() -> Self {
        Self {
            srpt_enabled: false,
            starvation_cap_ms: 0,
            dynamic_budget_enabled: false,
            backlog_low_tokens: DEFAULT_BACKLOG_LOW_TOKENS,
            backlog_high_tokens: DEFAULT_BACKLOG_HIGH_TOKENS,
            max_consecutive_prefills: 1,
            chunk_share_ratio: 0.0,
            chunk_share_allowance: 0.0,
        }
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

fn ledger_err(err: xe_kv::LedgerViolation) -> EngineError {
    EngineError::Protocol(format!("XeLedger safety violation: {err}"))
}

fn allocate_kv_pages_with_eviction(
    delta: usize,
    req_id: u64,
    kv_pool: &BlockPool,
    prefix_tree: Option<&mut PrefixTree>,
    evictions_pages: &mut u64,
    mut ledger: Option<&mut XeLedger>,
) -> Result<Option<BlockLease>> {
    if kv_pool.available() < delta
        && let Some(tree) = prefix_tree
    {
        let shortfall = delta - kv_pool.available();
        let nodes_needed = shortfall.div_ceil(tree.pages_per_node());
        let victims = tree.evict_lru_victims(nodes_needed);
        let pages_per_node = tree.pages_per_node();
        if let Some(l) = ledger.as_deref_mut() {
            for victim in &victims {
                for &pid in victim.lease.ids() {
                    l.release_shared_ref(pid).map_err(ledger_err)?;
                }
            }
        }
        *evictions_pages += (victims.len() * pages_per_node) as u64;
        drop(victims);
    }
    let Some(lease) = kv_pool.allocate(delta) else {
        return Ok(None);
    };
    if let Some(l) = ledger {
        l.sync_allocate_private(req_id, lease.ids())
            .map_err(ledger_err)?;
    }
    Ok(Some(lease))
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
        dirty_pt_slots: &mut [DirtyPtMask; 2],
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
        dirty_pt_slots: &mut [DirtyPtMask; 2],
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
            for &pid in lease.ids() {
                let page_col = self.page_ids.len();
                self.page_ids.push(pid);
                shadow_page_table[slot_row_base + page_col] = pid;
            }
            mark_dirty_pt_slot(dirty_pt_slots, slot_id);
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
                self.pending_draft_tokens =
                    ngram_draft_tokens_chained(&self.prompt_tokens, &self.generated_tokens, config);
            }
        }
    }
}

fn rewind_rejected_suffix_pages(
    seq: &mut ActiveSequence,
    verified_len: usize,
    ledger: Option<&mut XeLedger>,
    page_table: &mut ShadowPageTableHandle<'_>,
) -> Result<()> {
    let needed_pages = verified_len.div_ceil(page_table.page_block_tokens());
    if needed_pages >= seq.page_ids.len() {
        return Ok(());
    }
    let slot = seq.slot_lease.id() as usize;
    page_table.clear_suffix(slot, needed_pages, seq.page_ids.len());
    seq.page_ids.truncate(needed_pages);
    let prefix_pages = seq
        .prefix_lease
        .as_ref()
        .map_or(0, |lease| lease.block_ids().len());
    let keep_private = needed_pages.saturating_sub(prefix_pages);
    if let Some(l) = ledger {
        for lease in seq.kv_leases.iter().skip(keep_private) {
            for &pid in lease.ids() {
                l.cancel_private_page(pid, seq.request_id as u64)
                    .map_err(ledger_err)?;
            }
        }
    }
    seq.kv_leases.truncate(keep_private);
    Ok(())
}

#[cfg(test)]
fn ngram_draft_tokens(history: &[i32], config: &SpeculativeConfig) -> Vec<i32> {
    ngram_draft_tokens_chained(history, &[], config)
}

/// Zero-copy reverse n-gram lookup over the logical concatenation `prompt || generated`.
fn ngram_draft_tokens_chained(
    prompt: &[i32],
    generated: &[i32],
    config: &SpeculativeConfig,
) -> Vec<i32> {
    let total_len = prompt.len() + generated.len();
    if total_len < 2 || config.num_speculative_tokens == 0 {
        return Vec::new();
    }
    let p_len = prompt.len();
    let tok_at = |idx: usize| -> i32 {
        if idx < p_len {
            prompt[idx]
        } else {
            generated[idx - p_len]
        }
    };
    let max_n = config.prompt_lookup_max.min(total_len - 1);
    for n in (config.prompt_lookup_min..=max_n).rev() {
        let suffix_start = total_len - n;
        for start in (0..=total_len - n - 1).rev() {
            if (0..n).all(|k| tok_at(start + k) == tok_at(suffix_start + k)) {
                let draft_start = start + n;
                let draft_end = (draft_start + config.num_speculative_tokens).min(total_len);
                let mut out = Vec::with_capacity(draft_end - draft_start);
                for idx in draft_start..draft_end {
                    out.push(tok_at(idx));
                }
                return out;
            }
        }
    }
    Vec::new()
}

#[derive(Debug, Clone, Default)]
pub struct GenerationScheduleStats {
    pub prefill_steps: u64,
    pub decode_steps: u64,
    pub chunked_prefill_steps: u64,
    pub decode_steps_with_partial_prefill: u64,
    pub max_active_sequences: usize,
}

const DIRTY_PT_WORDS: usize = (MAX_DECODE_GRAPH_SEQS as usize).div_ceil(128);
type DirtyPtMask = [u128; DIRTY_PT_WORDS];
const EMPTY_DIRTY_PT_SLOTS: [DirtyPtMask; 2] = [[0; DIRTY_PT_WORDS]; 2];

#[inline]
fn dirty_pt_mask_is_empty(words: &DirtyPtMask) -> bool {
    words.iter().fold(0u128, |acc, word| acc | word) == 0
}

#[inline]
fn mark_dirty_pt_slot(dirty_pt_slots: &mut [DirtyPtMask; 2], slot_id: usize) {
    let word = slot_id >> 7;
    let bit = 1u128 << (slot_id & 127);
    dirty_pt_slots[0][word] |= bit;
    dirty_pt_slots[1][word] |= bit;
}

/// Controlled mutable handle coupling shadow page-table writes with atomic dirty-slot marking.
///
/// Prevents forgetting `mark_dirty_pt_slot(...)` after mutating `shadow_page_table` (Issue #60 AN-5a).
pub(crate) struct ShadowPageTableHandle<'a> {
    shadow_page_table: &'a mut [i32],
    dirty_pt_slots: &'a mut [DirtyPtMask; 2],
    page_block_tokens: usize,
    max_pages_per_seq: usize,
    dummy_page: i32,
}

impl<'a> ShadowPageTableHandle<'a> {
    #[inline]
    pub(crate) fn new(
        shadow_page_table: &'a mut [i32],
        dirty_pt_slots: &'a mut [DirtyPtMask; 2],
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        dummy_page: i32,
    ) -> Self {
        Self {
            shadow_page_table,
            dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        }
    }

    #[inline]
    pub(crate) fn page_block_tokens(&self) -> usize {
        self.page_block_tokens
    }

    #[inline]
    pub(crate) fn clear_suffix(&mut self, slot_id: usize, from_col: usize, to_col: usize) {
        let row_base = slot_id * self.max_pages_per_seq;
        self.shadow_page_table[row_base + from_col..row_base + to_col].fill(self.dummy_page);
        mark_dirty_pt_slot(self.dirty_pt_slots, slot_id);
    }

    #[inline]
    pub(crate) fn clear_row(&mut self, slot_id: usize) {
        self.clear_suffix(slot_id, 0, self.max_pages_per_seq);
    }
}

#[cfg(test)]
#[inline]
fn is_dirty_pt_slot(mask: &DirtyPtMask, slot_id: usize) -> bool {
    (mask[slot_id >> 7] & (1u128 << (slot_id & 127))) != 0
}

/// Mutable pipeline state bundled for [`ServingEngine::advance_pp_1f1b_decode`].
struct Pp1f1bDecodeState<'a> {
    steps_out: &'a mut u64,
    published_ahead: &'a mut Option<(u64, bool)>,
    pp_1f1b_split: &'a mut Option<(usize, bool)>,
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

// Each decode step overwrites the active rows before copying them to its plan slot.
struct DecodeScratch {
    tokens: Box<[i32]>,
    positions: Box<[i32]>,
    slots: Box<[i32]>,
    lookbacks: Box<[i32]>,
    seq_lens: Box<[i32]>,
    temps: Box<[f32]>,
    top_p: Box<[f32]>,
    top_k: Box<[i32]>,
    seeds: Box<[u64]>,
    pres_pen: Box<[f32]>,
    freq_pen: Box<[f32]>,
    mask_flags: Box<[u8]>,
}

impl DecodeScratch {
    fn new(rows: usize) -> Self {
        Self {
            tokens: vec![0; rows].into_boxed_slice(),
            positions: vec![0; rows].into_boxed_slice(),
            slots: vec![0; rows].into_boxed_slice(),
            lookbacks: vec![0; rows * 3].into_boxed_slice(),
            seq_lens: vec![0; rows].into_boxed_slice(),
            temps: vec![0.0; rows].into_boxed_slice(),
            top_p: vec![0.0; rows].into_boxed_slice(),
            top_k: vec![0; rows].into_boxed_slice(),
            seeds: vec![0; rows].into_boxed_slice(),
            pres_pen: vec![0.0; rows].into_boxed_slice(),
            freq_pen: vec![0.0; rows].into_boxed_slice(),
            mask_flags: vec![0; rows].into_boxed_slice(),
        }
    }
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
    dirty_pt_slots: [DirtyPtMask; 2],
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

fn pp_1f1b_cohorts_ready(
    active: &[ActiveSequence],
    mid: usize,
    max_ctx: usize,
    has_prefix_cache: bool,
) -> bool {
    active.len() >= 4
        && mid > 0
        && mid < active.len()
        && active.iter().all(|seq| {
            seq.prefilled_tokens == seq.prompt_tokens.len()
                && (!has_prefix_cache || seq.computed_prompt_tokens == seq.prompt_tokens.len())
                && seq.constraint.is_none()
                && seq.current_seq_len + 2 < max_ctx
                && seq.generated_tokens.len() + 2 <= seq.target_output_len
        })
}

/// Whether every active sequence is prompt-complete and still needs a decode step after the
/// step being planned, given `in_flight` earlier steps whose tokens are not harvested yet.
fn decode_continues_for_all(
    active: &[ActiveSequence],
    waiting_admissible: bool,
    in_flight: usize,
    has_prefix_cache: bool,
) -> bool {
    !waiting_admissible
        && !active.is_empty()
        && active.iter().all(|seq| {
            seq.prefilled_tokens == seq.prompt_tokens.len()
                && (!has_prefix_cache || seq.computed_prompt_tokens == seq.prompt_tokens.len())
                && seq.constraint.is_none()
                && seq.generated_tokens.len() + in_flight + 1 < seq.target_output_len
        })
}

/// Peek prefix-cache reuse and reservation headroom without mutating LRU ticks or pins.
///
/// Returns `(demand_pages, cached_prefix_tokens, extra_demand_pages, reclaimable_after_pin)`.
#[cfg(test)]
fn peek_request_admission(
    prompt_tokens: &[i32],
    target_output_len: usize,
    page_block_tokens: usize,
    kv_pool: &BlockPool,
    prefix_tree: Option<&PrefixTree>,
) -> (usize, usize, usize, usize) {
    peek_request_admission_with_mode(
        prompt_tokens,
        target_output_len,
        page_block_tokens,
        kv_pool,
        prefix_tree,
        false,
    )
}

fn peek_request_admission_with_snapshot(
    prompt_tokens: &[i32],
    target_output_len: usize,
    page_block_tokens: usize,
    free_kv_pages: usize,
    evictable_kv_pages: usize,
    prefix_tree: Option<&PrefixTree>,
    optimistic_kv_admission: bool,
) -> (usize, usize, usize, usize) {
    let demand_pages = request_kv_admission_demand(
        prompt_tokens.len(),
        target_output_len,
        page_block_tokens,
        optimistic_kv_admission,
    );
    if let Some(tree) = prefix_tree {
        let node_tokens = tree.block_tokens() as usize;
        let max_reusable_nodes = prompt_tokens.len().saturating_sub(1) / node_tokens;
        let (matched_nodes, unpinned_matched_nodes) =
            tree.peek_prefix_bounded(prompt_tokens, max_reusable_nodes);
        let pages_per_node = tree.pages_per_node();
        let matched_pages = matched_nodes * pages_per_node;
        let newly_pinned_pages = unpinned_matched_nodes * pages_per_node;
        let reclaimable_after_pin =
            free_kv_pages + evictable_kv_pages.saturating_sub(newly_pinned_pages);
        let extra_demand = demand_pages.saturating_sub(matched_pages);
        (
            demand_pages,
            matched_nodes * node_tokens,
            extra_demand,
            reclaimable_after_pin,
        )
    } else {
        (demand_pages, 0, demand_pages, free_kv_pages)
    }
}

fn peek_request_admission_with_mode(
    prompt_tokens: &[i32],
    target_output_len: usize,
    page_block_tokens: usize,
    kv_pool: &BlockPool,
    prefix_tree: Option<&PrefixTree>,
    optimistic_kv_admission: bool,
) -> (usize, usize, usize, usize) {
    let free_kv_pages = kv_pool.available();
    let evictable_kv_pages = prefix_tree.map_or(0, PrefixTree::evictable_kv_pages);
    peek_request_admission_with_snapshot(
        prompt_tokens,
        target_output_len,
        page_block_tokens,
        free_kv_pages,
        evictable_kv_pages,
        prefix_tree,
        optimistic_kv_admission,
    )
}

/// Admit `req` into `ActiveSequence`, pinning any matched prefix nodes in `prefix_tree`.
#[expect(
    clippy::too_many_arguments,
    reason = "evolith#60 AN-5a: bundle context handle"
)]
fn admit_request_into_sequence(
    req: PendingRequest,
    slot_lease: SlotLease,
    demand_pages: usize,
    max_pages_per_seq: usize,
    prefix_tree: Option<&mut PrefixTree>,
    has_recurrent_pool: bool,
    queries_tokens: &mut u64,
    hits_tokens: &mut u64,
    shadow_page_table: &mut [i32],
    dirty_pt_slots: &mut [DirtyPtMask; 2],
) -> Result<ActiveSequence> {
    let slot_id = slot_lease.id() as usize;
    let last_token = *req.prompt_tokens.last().unwrap_or(&0);
    let mut prefix_lease = None;
    let mut page_ids = Vec::new();
    let mut cached_tokens = 0usize;
    let mut restore_checkpoint_id = -1i32;

    let apc_enabled = prefix_tree.is_some();
    if let Some(tree) = prefix_tree {
        *queries_tokens += req.prompt_tokens.len() as u64;
        let node_tokens = tree.block_tokens() as usize;
        let max_reusable_nodes = req.prompt_tokens.len().saturating_sub(1) / node_tokens;
        let lease = tree.match_prefix_bounded(req.apc_key_tokens(), max_reusable_nodes);
        cached_tokens = lease.matched_tokens() as usize;
        *hits_tokens += cached_tokens as u64;
        if cached_tokens > 0 {
            if lease.block_ids().len() > max_pages_per_seq {
                return Err(EngineError::Protocol(format!(
                    "matched prefix pages {} exceed max_pages_per_seq {max_pages_per_seq}",
                    lease.block_ids().len()
                )));
            }
            if has_recurrent_pool {
                let anchor_block_id = lease.leaf_anchor_block_id().ok_or_else(|| {
                    EngineError::Protocol(
                        "hybrid prefix node missing canonical anchor KV Block-ID".to_owned(),
                    )
                })?;
                let aliased_slot = tree.resolve_aux_for_kv_block(anchor_block_id).ok_or_else(|| {
                    EngineError::Protocol(format!(
                        "hybrid prefix anchor block {anchor_block_id} missing unified recurrent alias"
                    ))
                })?;
                if lease.leaf_aux_id() != Some(aliased_slot) {
                    return Err(EngineError::Protocol(format!(
                        "hybrid prefix alias mismatch: anchor block {anchor_block_id} mapped to slot {aliased_slot}, leaf_aux_id={:?}",
                        lease.leaf_aux_id()
                    )));
                }
                restore_checkpoint_id = aliased_slot;
            }
            page_ids.extend_from_slice(lease.block_ids());
            let row_base = slot_id * max_pages_per_seq;
            shadow_page_table[row_base..row_base + page_ids.len()].copy_from_slice(&page_ids);
            mark_dirty_pt_slot(dirty_pt_slots, slot_id);
        }
        prefix_lease = Some(lease);
    }

    XeLedger::check_restore_slot(restore_checkpoint_id, apc_enabled)
        .map_err(|err| EngineError::Protocol(format!("VS-1 restore slot guard failed: {err}")))?;

    let initial_uncached_prompt_tokens = req.prompt_tokens.len().saturating_sub(cached_tokens);
    Ok(ActiveSequence {
        request_id: req.request_id,
        slot_lease,
        prefix_lease,
        kv_leases: Vec::new(),
        page_ids,
        prompt_tokens: req.prompt_tokens,
        cache_key_tokens: req.cache_key_tokens,
        multimodal: req.multimodal,
        prefilled_tokens: cached_tokens,
        computed_prompt_tokens: cached_tokens,
        cached_prefix_tokens: cached_tokens,
        initial_uncached_prompt_tokens,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: cached_tokens,
        last_token,
        generated_tokens: Vec::with_capacity(req.target_output_len),
        generated_top2: Vec::new(),
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        target_output_len: req.target_output_len,
        sampling: req.sampling,
        constraint: req.constraint,
        reserved_pages: demand_pages,
        permit_time: req.permit_time,
        submit_time: req.submit_time,
        first_token_time: None,
        last_token_time: None,
    })
}

/// Promote newly completed full prompt prefix nodes of `active` into `prefix_tree`.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "evolith#60 AN-5a: bundle context handle"
)]
fn promote_completed_prefixes_in_batch(
    active: &mut [ActiveSequence],
    prefix_tree: Option<&mut PrefixTree>,
    has_recurrent_pool: bool,
    hold_incomplete_tail_token: bool,
    pages_per_node: usize,
    max_pages_per_seq: usize,
    ledger: Option<&mut XeLedger>,
    shadow_page_table: &mut [i32],
    dirty_pt_slots: &mut [DirtyPtMask; 2],
) -> Result<()> {
    let _ = promote_completed_prefixes_in_batch_with_l2(
        active,
        prefix_tree,
        has_recurrent_pool,
        hold_incomplete_tail_token,
        pages_per_node,
        max_pages_per_seq,
        ledger,
        shadow_page_table,
        dirty_pt_slots,
        None,
    )?;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "evolith#60 AN-5a: bundle context handle"
)]
fn promote_completed_prefixes_in_batch_with_l2(
    active: &mut [ActiveSequence],
    mut prefix_tree: Option<&mut PrefixTree>,
    has_recurrent_pool: bool,
    hold_incomplete_tail_token: bool,
    pages_per_node: usize,
    max_pages_per_seq: usize,
    mut ledger: Option<&mut XeLedger>,
    shadow_page_table: &mut [i32],
    dirty_pt_slots: &mut [DirtyPtMask; 2],
    shared_l2_seed: Option<&str>,
) -> Result<Vec<(i32, [u8; 32])>> {
    let mut newly_promoted_blocks: Vec<(i32, [u8; 32])> = Vec::new();
    for seq in active.iter_mut() {
        if seq.computed_prompt_tokens >= seq.prefilled_tokens {
            continue;
        }
        seq.computed_prompt_tokens = seq.prefilled_tokens;
        let Some(tree) = prefix_tree.as_deref_mut() else {
            continue;
        };
        let node_tokens = tree.block_tokens() as usize;
        let already_promoted_nodes = seq
            .prefix_lease
            .as_ref()
            .map_or(0, PrefixLease::matched_nodes);
        let promotable_prompt_tokens =
            if hold_incomplete_tail_token && seq.computed_prompt_tokens < seq.prompt_tokens.len() {
                seq.computed_prompt_tokens.saturating_sub(1)
            } else {
                seq.computed_prompt_tokens
            };
        let total_completed_nodes = promotable_prompt_tokens / node_tokens;
        if total_completed_nodes <= already_promoted_nodes {
            continue;
        }

        let mut aux_leases = Vec::new();
        let promotable_nodes = if has_recurrent_pool {
            let mut count = 0usize;
            for node_idx in already_promoted_nodes..total_completed_nodes {
                let expected_end = (node_idx + 1) * node_tokens;
                if seq
                    .pending_checkpoints
                    .first()
                    .is_some_and(|(end, _)| *end == expected_end)
                {
                    let (_, ckpt_lease) = seq.pending_checkpoints.remove(0);
                    aux_leases.push(ckpt_lease);
                    count += 1;
                } else {
                    break;
                }
            }
            count
        } else {
            total_completed_nodes - already_promoted_nodes
        };
        if promotable_nodes == 0 {
            continue;
        }

        let promote_pages = promotable_nodes * pages_per_node;
        if seq.kv_leases.len() < promote_pages {
            return Err(EngineError::Protocol(format!(
                "sequence {} holds {} exclusive KV leases, fewer than {} promotable prefix pages",
                seq.request_id,
                seq.kv_leases.len(),
                promote_pages
            )));
        }
        let drained: Vec<BlockLease> = seq.kv_leases.drain(..promote_pages).collect();
        let promoted_private_ids: Vec<i32> = drained
            .iter()
            .flat_map(|l| l.ids().iter().copied())
            .collect();
        let mut node_kv_leases = Vec::with_capacity(promotable_nodes);
        let mut iter = drained.into_iter();
        for _ in 0..promotable_nodes {
            let chunk: Vec<BlockLease> = iter.by_ref().take(pages_per_node).collect();
            let merged = BlockLease::merge(chunk).ok_or_else(|| {
                EngineError::Protocol("failed to merge per-node KV BlockLeases".to_owned())
            })?;
            node_kv_leases.push(merged);
        }

        let start_tokens = already_promoted_nodes * node_tokens;
        let target_tokens = (already_promoted_nodes + promotable_nodes) * node_tokens;
        let existing_lease = seq
            .prefix_lease
            .take()
            .unwrap_or_else(|| tree.match_prefix_bounded(&[], 0));
        let new_aux = if has_recurrent_pool {
            Some(aux_leases)
        } else {
            None
        };
        let new_prefix_lease = tree
            .extend_prefix_with_aux(
                existing_lease,
                &seq.apc_key_tokens()[start_tokens..target_tokens],
                node_kv_leases,
                new_aux,
            )
            .map_err(|err| EngineError::Protocol(err.to_string()))?;
        let canonical_pages = new_prefix_lease.block_ids();
        let already_promoted_pages = already_promoted_nodes * pages_per_node;
        if let Some(l) = ledger.as_deref_mut() {
            for &old_pid in new_prefix_lease.replaced_block_ids() {
                l.release_shared_ref(old_pid).map_err(ledger_err)?;
            }
            for (offset, pid) in promoted_private_ids.into_iter().enumerate() {
                if new_prefix_lease.has_retained_block(pid) {
                    // Sequence-exclusive retained page (concurrently pinned node): stays private
                    // in XeLedger until this sequence retires and drops `prefix_lease`.
                } else if canonical_pages.get(already_promoted_pages + offset) == Some(&pid) {
                    l.promote_to_shared(pid, seq.request_id as u64)
                        .map_err(ledger_err)?;
                } else {
                    // Concurrent duplicate prefix node was deduplicated and dropped back to BlockPool.
                    l.cancel_private_page(pid, seq.request_id as u64)
                        .map_err(ledger_err)?;
                }
            }
        }
        let slot_id = seq.slot_lease.id() as usize;
        let row_base = slot_id * max_pages_per_seq;
        if seq.page_ids[..canonical_pages.len()] != *canonical_pages {
            seq.page_ids[..canonical_pages.len()].copy_from_slice(canonical_pages);
            shadow_page_table[row_base..row_base + canonical_pages.len()]
                .copy_from_slice(canonical_pages);
            mark_dirty_pt_slot(dirty_pt_slots, slot_id);
        }
        if let Some(seed) = shared_l2_seed
            && pages_per_node == 1
        {
            let hashes =
                chained_block_hashes(seed, &seq.apc_key_tokens()[..target_tokens], node_tokens);
            for node_idx in already_promoted_nodes..already_promoted_nodes + promotable_nodes {
                if let (Some(&pid), Some(&h)) =
                    (canonical_pages.get(node_idx), hashes.get(node_idx))
                {
                    newly_promoted_blocks.push((pid, h));
                }
            }
        }
        seq.prefix_lease = Some(new_prefix_lease);
    }
    Ok(newly_promoted_blocks)
}

/// KV pages a request occupies at its longest. The last sampled token is never fed back,
/// so its KV row is never written.
pub fn request_kv_page_demand(
    prompt_len: usize,
    target_output_len: usize,
    page_block_tokens: usize,
) -> usize {
    prompt_len
        .saturating_add(target_output_len.saturating_sub(1))
        .div_ceil(page_block_tokens.max(1))
}

/// KV pages required at admission time.
///
/// - When `optimistic == false`: conservatively reserves full worst-case `prompt_len + max_tokens`
///   so running sequences never trigger preemption.
/// - When `optimistic == true`: reserves `prompt_pages + 1 decode headroom page` (capped at full
///   worst-case demand), allowing high concurrency for Coding Agents with large `max_tokens` while
///   relying on recompute-based decode preemption if running sequences simultaneously grow past
///   physical KV capacity.
pub fn request_kv_admission_demand(
    prompt_len: usize,
    target_output_len: usize,
    page_block_tokens: usize,
    optimistic: bool,
) -> usize {
    let full = request_kv_page_demand(prompt_len, target_output_len, page_block_tokens);
    if !optimistic {
        return full;
    }
    let block = page_block_tokens.max(1);
    let headroom_tokens = block.min(target_output_len.saturating_sub(1));
    prompt_len
        .saturating_add(headroom_tokens)
        .div_ceil(block)
        .min(full)
}

/// Additional physical KV pages required by all prompt-complete active sequences for the next
/// decode step (each advancing by up to `step_tokens_per_seq` tokens).
fn decode_extra_kv_pages_needed(
    active: &[ActiveSequence],
    page_block_tokens: usize,
    step_tokens_per_seq: usize,
) -> usize {
    let block = page_block_tokens.max(1);
    active
        .iter()
        .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        .map(|seq| {
            let next_len = seq.current_seq_len.saturating_add(step_tokens_per_seq);
            next_len.div_ceil(block).saturating_sub(seq.page_ids.len())
        })
        .sum()
}

/// Additional physical KV pages required by all active sequences (both prompt-complete decodes
/// and in-progress partial prefills) for the next scheduled step.
fn step_extra_kv_pages_needed(
    active: &[ActiveSequence],
    page_block_tokens: usize,
    step_tokens_per_seq: usize,
    max_prefill_tokens_this_step: usize,
) -> usize {
    let block = page_block_tokens.max(1);
    let mut total = decode_extra_kv_pages_needed(active, block, step_tokens_per_seq);
    if max_prefill_tokens_this_step > 0 {
        let mut budget = max_prefill_tokens_this_step;
        let mut partial_count = 0usize;
        for seq in active {
            if seq.prefilled_tokens < seq.prompt_tokens.len() {
                partial_count += 1;
                if budget > 0 {
                    let rem = seq.prompt_tokens.len() - seq.prefilled_tokens;
                    let chunk = rem.min(budget);
                    let next_end = seq.prefilled_tokens + chunk;
                    total = total.saturating_add(
                        next_end.div_ceil(block).saturating_sub(seq.page_ids.len()),
                    );
                    budget = budget.saturating_sub(chunk);
                }
            }
        }
        // Account for page-boundary rounding when SRPT reorders multiple partial prefills.
        if partial_count > 1 {
            total = total.saturating_add(partial_count - 1);
        }
    }
    total
}

/// Pick the LIFO preemption victim (most recently submitted sequence) when `active.len() > 1`.
/// Never selects the oldest surviving sequence, guaranteeing starvation-free forward progress.
fn select_preemption_victim(active: &[ActiveSequence]) -> Option<usize> {
    if active.len() <= 1 {
        return None;
    }
    active
        .iter()
        .enumerate()
        .max_by_key(|(_, seq)| (seq.submit_time, seq.request_id))
        .map(|(idx, _)| idx)
}

/// Preempt `active[victim_idx]` for recomputation: release its private KV pages (updating
/// `XeLedger`), clear its shadow page-table row, and re-enqueue it at the front of `waiting`
/// with `prompt_tokens = original_prompt + generated_tokens` and remaining `target_output_len`
/// so streaming clients observe zero duplicate or dropped tokens upon resumption.
fn preempt_active_sequence_for_recompute(
    victim_idx: usize,
    active: &mut Vec<ActiveSequence>,
    slot_to_active: &mut [usize],
    waiting: &mut VecDeque<PendingRequest>,
    page_table: &mut ShadowPageTableHandle<'_>,
    ledger: Option<&mut XeLedger>,
) -> Result<u64> {
    let mut victim = active.swap_remove(victim_idx);
    let slot_id = victim.slot_lease.id() as usize;
    slot_to_active[slot_id] = usize::MAX;
    page_table.clear_row(slot_id);
    if victim_idx < active.len() {
        let moved_slot = active[victim_idx].slot_lease.id() as usize;
        slot_to_active[moved_slot] = victim_idx;
    }

    let req_id_u64 = victim.request_id as u64;
    if let Some(l) = ledger {
        for lease in &victim.kv_leases {
            for &pid in lease.ids() {
                l.cancel_private_page(pid, req_id_u64).map_err(ledger_err)?;
            }
        }
        if let Some(pl) = victim.prefix_lease.as_ref() {
            for pid in pl.retained_block_ids() {
                l.cancel_private_page(pid, req_id_u64).map_err(ledger_err)?;
            }
        }
    }

    let emitted = victim.generated_tokens.len();
    let mut resumed_prompt = std::mem::take(&mut victim.prompt_tokens);
    resumed_prompt.extend_from_slice(&victim.generated_tokens);
    let resumed_cache_keys = victim.cache_key_tokens.take().map(|mut keys| {
        keys.extend_from_slice(&victim.generated_tokens);
        keys
    });
    let remaining_target = victim.target_output_len.saturating_sub(emitted).max(1);
    let pending = PendingRequest {
        request_id: victim.request_id,
        prompt_tokens: resumed_prompt,
        cache_key_tokens: resumed_cache_keys,
        multimodal: victim.multimodal.take(),
        target_output_len: remaining_target,
        sampling: victim.sampling,
        constraint: victim.constraint.take(),
        permit_time: victim.permit_time,
        submit_time: victim.submit_time,
    };
    drop(victim);
    waiting.push_front(pending);
    Ok(req_id_u64)
}

/// Pages promised to active sequences but not allocated yet.
fn outstanding_reserved_pages(active: &[ActiveSequence]) -> usize {
    active
        .iter()
        .map(|seq| seq.reserved_pages.saturating_sub(seq.page_ids.len()))
        .sum()
}

/// Admit only when the whole request fits next to what earlier admissions were promised,
/// so a running sequence can never run out of KV pages mid-decode.
fn kv_demand_fits(kv_available: usize, outstanding_reserved: usize, demand_pages: usize) -> bool {
    kv_available.saturating_sub(outstanding_reserved) >= demand_pages
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WaitingSelection {
    index: usize,
    demand_pages: usize,
    cached_tokens: usize,
}

#[inline]
fn is_starved(submit_time: Instant, now: Instant, starvation_cap_ms: u64) -> bool {
    starvation_cap_ms > 0
        && now.saturating_duration_since(submit_time).as_millis() >= u128::from(starvation_cap_ms)
}

/// Compute the effective mixed-step token budget under [`PrefillSchedulingPolicy`].
///
/// Scales linearly from `base_budget` (at `backlog_tokens <= policy.backlog_low_tokens`)
/// up to `max_step_tokens` (at `backlog_tokens >= policy.backlog_high_tokens`).
pub(crate) fn compute_dynamic_mixed_step_budget(
    base_budget: usize,
    max_step_tokens: usize,
    backlog_tokens: usize,
    policy: PrefillSchedulingPolicy,
) -> usize {
    let base = base_budget.min(max_step_tokens);
    if !policy.dynamic_budget_enabled || base >= max_step_tokens {
        return base;
    }
    let low = policy.backlog_low_tokens;
    let high = policy.backlog_high_tokens.max(low);
    if backlog_tokens <= low {
        return base;
    }
    if backlog_tokens >= high || high == low {
        return max_step_tokens;
    }
    let span = high - low;
    let excess = backlog_tokens - low;
    let extra = (max_step_tokens - base).saturating_mul(excess) / span;
    base.saturating_add(extra).min(max_step_tokens)
}

fn estimate_prefill_backlog_tokens(
    active: &[ActiveSequence],
    waiting_permitted: &VecDeque<PendingRequest>,
    page_block_tokens: usize,
    kv_pool: &BlockPool,
    prefix_tree: Option<&PrefixTree>,
    stop_at: usize,
) -> usize {
    let mut backlog = 0usize;
    for seq in active {
        backlog =
            backlog.saturating_add(seq.prompt_tokens.len().saturating_sub(seq.prefilled_tokens));
        if backlog >= stop_at {
            return backlog;
        }
    }
    for req in waiting_permitted {
        let (_, cached_tokens, _, _) = peek_request_admission_with_mode(
            req.apc_key_tokens(),
            req.target_output_len,
            page_block_tokens,
            kv_pool,
            prefix_tree,
            false,
        );
        backlog = backlog.saturating_add(req.prompt_tokens.len().saturating_sub(cached_tokens));
        if backlog >= stop_at {
            return backlog;
        }
    }
    backlog
}

fn ordered_partial_prefill_indices(
    active: &[ActiveSequence],
    policy: PrefillSchedulingPolicy,
    now: Instant,
) -> Vec<usize> {
    let mut indices: Vec<usize> = active
        .iter()
        .enumerate()
        .filter_map(|(idx, seq)| (seq.prefilled_tokens < seq.prompt_tokens.len()).then_some(idx))
        .collect();
    if policy.srpt_enabled && indices.len() > 1 {
        indices.sort_by_key(|&idx| {
            let seq = &active[idx];
            let starved = is_starved(seq.submit_time, now, policy.starvation_cap_ms);
            let remaining = seq.prompt_tokens.len().saturating_sub(seq.prefilled_tokens);
            // Starved requests come first (oldest submit_time first); otherwise SRPT.
            (
                !starved,
                if starved { 0 } else { remaining },
                seq.submit_time,
                seq.request_id,
            )
        });
    }
    indices
}

#[expect(
    clippy::too_many_arguments,
    reason = "evolith#60 AN-5a: bundle context handle"
)]
fn select_next_waiting_candidate(
    active: &[ActiveSequence],
    waiting_permitted: &VecDeque<PendingRequest>,
    slot_pool: &SlotPool,
    kv_pool: &BlockPool,
    prefix_tree: Option<&PrefixTree>,
    max_seqs: usize,
    page_block_tokens: usize,
    loading_area_reserve: usize,
    chunk_align: usize,
    policy: PrefillSchedulingPolicy,
    optimistic_kv_admission: bool,
    now: Instant,
    // Optional `(remaining_budget, max_prefill_chunk, num_seqs_already_staged)` filter.
    budget_filter: Option<(usize, usize, usize)>,
) -> Option<WaitingSelection> {
    if waiting_permitted.is_empty() || active.len() >= max_seqs || slot_pool.available() == 0 {
        return None;
    }
    // Reserve the 10% HBM Loading Area exclusively for DRAM -> HBM reloads so regular new
    // sequence admissions cannot exhaust it and trigger a reload/eviction deadlock.
    let outstanding = outstanding_reserved_pages(active).saturating_add(loading_area_reserve);

    let budget_accepts = |prompt_len: usize, cached_tokens: usize| -> bool {
        let Some((remaining_budget, max_prefill_chunk, num_seqs_staged)) = budget_filter else {
            return true;
        };
        let uncached_prompt_len = prompt_len.saturating_sub(cached_tokens);
        if num_seqs_staged > 0 && remaining_budget < 16 && uncached_prompt_len > remaining_budget {
            return false;
        }
        prefill_chunk_range_aligned(
            prompt_len,
            cached_tokens,
            remaining_budget,
            max_prefill_chunk,
            chunk_align,
        )
        .is_some()
    };

    if !policy.srpt_enabled {
        let front = waiting_permitted.front()?;
        let (demand_pages, cached_tokens, extra_demand, reclaimable_after_pin) =
            peek_request_admission_with_mode(
                front.apc_key_tokens(),
                front.target_output_len,
                page_block_tokens,
                kv_pool,
                prefix_tree,
                optimistic_kv_admission,
            );
        if !kv_demand_fits(reclaimable_after_pin, outstanding, extra_demand)
            || !budget_accepts(front.prompt_tokens.len(), cached_tokens)
        {
            return None;
        }
        return Some(WaitingSelection {
            index: 0,
            demand_pages,
            cached_tokens,
        });
    }

    // Starvation barrier: if any waiting request has waited >= `starvation_cap_ms`, the oldest
    // starved request gets exclusive admission priority. If it cannot fit in KV yet, hold
    // admission so active sequences drain and free pages for it instead of starving it forever.
    if policy.starvation_cap_ms > 0 {
        let oldest_starved = waiting_permitted
            .iter()
            .enumerate()
            .filter(|(_, req)| is_starved(req.submit_time, now, policy.starvation_cap_ms))
            .min_by_key(|&(idx, req)| (req.submit_time, req.request_id, idx));
        if let Some((idx, req)) = oldest_starved {
            let (demand_pages, cached_tokens, extra_demand, reclaimable_after_pin) =
                peek_request_admission_with_mode(
                    req.apc_key_tokens(),
                    req.target_output_len,
                    page_block_tokens,
                    kv_pool,
                    prefix_tree,
                    optimistic_kv_admission,
                );
            if kv_demand_fits(reclaimable_after_pin, outstanding, extra_demand)
                && budget_accepts(req.prompt_tokens.len(), cached_tokens)
            {
                return Some(WaitingSelection {
                    index: idx,
                    demand_pages,
                    cached_tokens,
                });
            }
            return None;
        }
    }

    // SRPT: pick the admissible waiting request with the fewest remaining uncached prompt tokens,
    // tie-breaking by `(submit_time, request_id)` (exact FIFO for equal effective lengths).
    // Snapshot pool availability once outside the candidate loop to avoid repeated lock traffic.
    let free_kv_pages = kv_pool.available();
    let evictable_kv_pages = prefix_tree.map_or(0, PrefixTree::evictable_kv_pages);
    let mut best: Option<((usize, Instant, usize), WaitingSelection)> = None;
    for (idx, req) in waiting_permitted.iter().enumerate() {
        let (demand_pages, cached_tokens, extra_demand, reclaimable_after_pin) =
            peek_request_admission_with_snapshot(
                req.apc_key_tokens(),
                req.target_output_len,
                page_block_tokens,
                free_kv_pages,
                evictable_kv_pages,
                prefix_tree,
                optimistic_kv_admission,
            );
        if !kv_demand_fits(reclaimable_after_pin, outstanding, extra_demand)
            || !budget_accepts(req.prompt_tokens.len(), cached_tokens)
        {
            continue;
        }
        let uncached_tokens = req.prompt_tokens.len().saturating_sub(cached_tokens);
        let key = (uncached_tokens, req.submit_time, req.request_id);
        if best.is_none_or(|(best_key, _)| key < best_key) {
            best = Some((
                key,
                WaitingSelection {
                    index: idx,
                    demand_pages,
                    cached_tokens,
                },
            ));
        }
    }
    best.map(|(_, sel)| sel)
}

#[cfg(test)]
fn front_request_admissible_in_pools(
    active: &[ActiveSequence],
    waiting_permitted: &VecDeque<PendingRequest>,
    slot_pool: &SlotPool,
    kv_pool: &BlockPool,
    prefix_tree: Option<&PrefixTree>,
    max_seqs: usize,
    page_block_tokens: usize,
) -> bool {
    select_next_waiting_candidate(
        active,
        waiting_permitted,
        slot_pool,
        kv_pool,
        prefix_tree,
        max_seqs,
        page_block_tokens,
        0,
        1,
        PrefillSchedulingPolicy::fifo(),
        false,
        Instant::now(),
        None,
    )
    .is_some()
}

fn validate_request_kv_demand_with_limits(
    requests: impl Iterator<Item = (usize, usize)>,
    page_block_tokens: usize,
    max_pages_per_seq: usize,
    kv_capacity: usize,
) -> Result<()> {
    for (prompt_len, target_output_len) in requests {
        if prompt_len == 0 {
            return Err(EngineError::Protocol(
                "prompt length must be positive".to_owned(),
            ));
        }
        let Some(max_kv_tokens) = prompt_len.checked_add(target_output_len.saturating_sub(1))
        else {
            return Err(EngineError::Protocol(format!(
                "request with prompt_len={prompt_len} and output_len={target_output_len} overflows KV token length"
            )));
        };
        let demand = max_kv_tokens.div_ceil(page_block_tokens);
        if demand > max_pages_per_seq || demand > kv_capacity {
            return Err(EngineError::Protocol(format!(
                "request with prompt_len={prompt_len} and output_len={target_output_len} needs {demand} KV pages, exceeding max_pages_per_seq={max_pages_per_seq} or num_kv_pages={kv_capacity}"
            )));
        }
    }
    Ok(())
}

fn stage_decode_mask(
    plan: &mut xe_shm::StepPlanSlotMut<'_>,
    row: usize,
    constraint: &dyn TokenConstraint,
    scratch: &mut Vec<u32>,
) -> Result<bool> {
    // A constraint can set only selected bits, or decline to mask this row.
    scratch.clear();
    scratch.resize(LOGIT_MASK_WORDS, 0);
    if !constraint.fill_allowed_mask(scratch) {
        return Ok(false);
    }
    let start = row * LOGIT_MASK_WORDS;
    plan.logit_mask_bits_mut()?[start..start + LOGIT_MASK_WORDS].copy_from_slice(scratch);
    Ok(true)
}

fn sync_dirty_page_table_rows(
    plan: &mut xe_shm::StepPlanSlotMut<'_>,
    step_id: u64,
    max_pages_per_seq: usize,
    shadow_page_table: &[i32],
    dirty_pt_slots: &mut [DirtyPtMask; 2],
) -> Result<()> {
    let slot_idx = (step_id & 1) as usize;
    let words = dirty_pt_slots[slot_idx];
    if dirty_pt_mask_is_empty(&words) {
        return Ok(());
    }
    let dst_table = plan.global_kv_page_table_mut()?;
    for (word_idx, mut mask) in words.into_iter().enumerate() {
        let base_row = word_idx * 128;
        while mask != 0 {
            let row = base_row + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let start = row * max_pages_per_seq;
            let end = start + max_pages_per_seq;
            dst_table[start..end].copy_from_slice(&shadow_page_table[start..end]);
        }
    }
    dirty_pt_slots[slot_idx] = [0; DIRTY_PT_WORDS];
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

    /// Enable Automatic Prefix Caching (APC) across requests.
    ///
    /// - Pure paged attention (`DeepSeek-V4.1-Flash`): `pages_per_node = 1` (128 tok/node),
    ///   `num_recurrent_checkpoints = 0`.
    /// - Hybrid `GatedDeltaNet` (`Qwen3.5-35B-A3B`): `pages_per_node = 4` (64 tok/node),
    ///   `num_recurrent_checkpoints = 255` (slot IDs `0..=254` in SHM `replay_mask`).
    pub fn enable_prefix_caching(
        &mut self,
        pages_per_node: usize,
        num_recurrent_checkpoints: usize,
    ) -> Result<()> {
        if pages_per_node == 0 {
            return Err(EngineError::Protocol(
                "pages_per_node must be positive".to_owned(),
            ));
        }
        if num_recurrent_checkpoints > 255 {
            return Err(EngineError::Protocol(format!(
                "num_recurrent_checkpoints={num_recurrent_checkpoints} exceeds uint8 SHM limit 255"
            )));
        }
        let page_block_tokens = self.coordinator.config().geometry.page_block_tokens;
        let node_tokens = page_block_tokens
            .checked_mul(pages_per_node as u32)
            .ok_or_else(|| EngineError::Protocol("prefix node_tokens overflow".to_owned()))?;
        let tree = PrefixTree::with_pages_per_node(node_tokens, pages_per_node)
            .map_err(|err| EngineError::Protocol(err.to_string()))?;
        tree.set_event_sink(self.prefix_event_sink.clone());
        tree.set_retention_table(self.retention_table.clone());
        tree.set_requires_leaf_aux(num_recurrent_checkpoints > 0);
        self.prefix_tree = Some(tree);
        self.ledger.set_apc_enabled(true);
        self.pages_per_prefix_node = pages_per_node;
        self.recurrent_pool = (num_recurrent_checkpoints > 0)
            .then(|| BlockPool::new(CacheGroupKind::RecurrentState, num_recurrent_checkpoints));
        Ok(())
    }

    /// Snapshot of the live VS-1 [`XeLedger`] physical KV page state counts.
    pub fn ledger_counts(&self) -> LedgerCounts {
        self.ledger.counts()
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
        let shared_readers = &mut self.inflight_shared_readers[slot_idx];
        shared_readers.clear();
        for seq in active {
            let req_id = seq.request_id as u64;
            for lease in &seq.kv_leases {
                for &pid in lease.ids() {
                    self.ledger
                        .bind_private_to_fence(pid, req_id, token)
                        .map_err(ledger_err)?;
                }
            }
            if let Some(ref prefix) = seq.prefix_lease {
                for &pid in prefix.block_ids() {
                    if prefix.has_retained_block(pid) {
                        self.ledger
                            .bind_private_to_fence(pid, req_id, token)
                            .map_err(ledger_err)?;
                    } else {
                        self.ledger.acquire_shared_reader(pid).map_err(ledger_err)?;
                        shared_readers.push(pid);
                    }
                }
            }
        }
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
            for &pid in &self.inflight_shared_readers[slot_idx] {
                self.ledger.release_shared_reader(pid).map_err(ledger_err)?;
            }
            self.inflight_shared_readers[slot_idx].clear();
            self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
            let _drained = self.ledger.finish_slot(token).map_err(ledger_err)?;
        }
        Ok(())
    }

    /// Ensure enough KV pages (free + evictable APC) exist for the next step across `active`
    /// (both active decodes and in-progress partial prefills). When optimistic KV admission causes
    /// running sequences to outgrow physical KV capacity, preempts LIFO victim sequence(s) back to
    /// the front of `waiting` for seamless recomputation and returns the number of preempted
    /// sequences.
    fn reclaim_kv_for_decode_step(
        &mut self,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting: &mut VecDeque<PendingRequest>,
        step_tokens_per_seq: usize,
        max_prefill_tokens_this_step: usize,
    ) -> Result<u64> {
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let dummy_page = self.coordinator.config().launch.num_kv_pages as i32;
        let mut preempted = 0u64;
        while active.len() > 1 {
            let needed = step_extra_kv_pages_needed(
                active,
                page_block_tokens,
                step_tokens_per_seq,
                max_prefill_tokens_this_step,
            );
            if needed <= self.reclaimable_kv_pages() {
                break;
            }
            let Some(victim_idx) = select_preemption_victim(active) else {
                break;
            };
            let mut page_table = ShadowPageTableHandle::new(
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
                page_block_tokens,
                max_pages_per_seq,
                dummy_page,
            );
            preempt_active_sequence_for_recompute(
                victim_idx,
                active,
                slot_to_active,
                waiting,
                &mut page_table,
                Some(&mut self.ledger),
            )?;
            preempted += 1;
        }
        Ok(preempted)
    }

    /// Attach a shared [`xe_kv::KvRetentionTable`] to both HBM L1 `PrefixTree` and Host DRAM L2
    /// `DramPrefixCache` for Agent branch refcounting and Belady $R$-weighted eviction.
    pub fn set_retention_table(&mut self, retention: Option<xe_kv::SharedKvRetentionTable>) {
        self.retention_table = retention.clone();
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_retention_table(retention.clone());
        }
        if let Some(dram) = self.dram_cache.as_mut() {
            dram.set_retention_table(retention);
        }
    }

    /// Configure conservative SWA-resident LRU capacity on the prefix tree so matches
    /// never stop on a page evicted from the worker's decoupled SWA page pool.
    pub fn set_swa_safe_capacity(&mut self, capacity: Option<usize>) {
        if let Some(tree) = self.prefix_tree.as_ref() {
            tree.set_swa_safe_capacity(capacity);
        }
    }

    pub fn kv_page_counts(&self) -> (usize, usize) {
        (
            self.kv_pool.capacity(),
            self.coordinator.config().launch.swa_kv_pages,
        )
    }

    pub fn has_prefix_cache(&self) -> bool {
        self.prefix_tree.is_some()
    }

    /// Enable the Exclusive Host DRAM KV tier with Victim Chain demotion and a reserved
    /// HBM Loading Area (Issue #40 Proposals 1 & 2).
    pub fn enable_dram_kv_cache(&mut self, config: DramTierConfig) -> Result<()> {
        if !config.is_enabled() {
            self.dram_cache = None;
            return Ok(());
        }
        let Some(ref tree) = self.prefix_tree else {
            return Err(EngineError::Protocol(
                "enable_dram_kv_cache requires enable_prefix_caching to be called first".to_owned(),
            ));
        };
        if self.pages_per_prefix_node != 1 {
            return Err(EngineError::Protocol(format!(
                "Host DRAM KV tier currently requires pages_per_prefix_node == 1 (got {})",
                self.pages_per_prefix_node
            )));
        }
        let mut cache = DramPrefixCache::new(tree.block_tokens(), self.kv_pool.capacity(), config)
            .map_err(|err| EngineError::Protocol(err.to_string()))?;
        cache.set_event_sink(self.prefix_event_sink.clone());
        cache.set_retention_table(self.retention_table.clone());
        tree.set_soft_pin_max_depth_tokens(config.soft_pin_max_depth_tokens);
        tree.set_swa_branch_replay_blocks(config.swa_skip_replay_blocks);
        self.dram_cache = Some(cache);
        Ok(())
    }

    pub fn dram_tier_stats(&self) -> Option<DramTierStats> {
        self.dram_cache.as_ref().map(DramPrefixCache::stats)
    }

    /// Enable the cross-node Shared Host DRAM L2 KV cache backend (e.g. Mooncake RDMA).
    pub fn enable_shared_l2(&mut self, config: SharedL2Config) -> Result<()> {
        if !config.is_enabled() {
            self.shared_l2 = None;
            return Ok(());
        }
        config
            .validate()
            .map_err(|err| EngineError::Protocol(err.to_string()))?;
        let Some(ref tree) = self.prefix_tree else {
            return Err(EngineError::Protocol(
                "enable_shared_l2 requires enable_prefix_caching to be called first".to_owned(),
            ));
        };
        if self.pages_per_prefix_node != 1 {
            return Err(EngineError::Protocol(format!(
                "Shared L2 KV tier currently requires pages_per_prefix_node == 1 (got {})",
                self.pages_per_prefix_node
            )));
        }
        if config.swa_skip_replay_blocks > 0 {
            tree.set_swa_branch_replay_blocks(config.swa_skip_replay_blocks);
        }
        self.shared_l2 = Some(config);
        Ok(())
    }

    pub fn shared_l2_stats(&self) -> Option<SharedL2Stats> {
        self.shared_l2.as_ref().map(|_| self.shared_l2_stats)
    }

    pub fn register_kv_pull_hint(&mut self, request_id: usize, hint_tokens: usize) {
        if hint_tokens > 0 && self.shared_l2.is_some() {
            self.shared_l2_pull_hints.insert(request_id, hint_tokens);
        }
    }

    fn record_shared_l2_published(&mut self, hash: [u8; 32]) {
        const MAX_PUBLISHED_TRACKED: usize = 65_536;
        if self.shared_l2_published.insert(hash) {
            self.shared_l2_published_order.push_back(hash);
            while self.shared_l2_published_order.len() > MAX_PUBLISHED_TRACKED {
                if let Some(old) = self.shared_l2_published_order.pop_front() {
                    self.shared_l2_published.remove(&old);
                }
            }
        }
    }

    fn write_shared_l2_manifest(&self, tag: &str, step_id: u64, payload: &str) -> Result<String> {
        let base_dir = if std::path::Path::new("/dev/shm").is_dir() {
            std::path::PathBuf::from("/dev/shm")
        } else {
            std::env::temp_dir()
        };
        let path = base_dir.join(format!(
            "xengine_l2_{}_{}_{}.json",
            std::process::id(),
            tag,
            step_id & 1
        ));
        std::fs::write(&path, payload.as_bytes()).map_err(EngineError::Io)?;
        let path_str = path.to_string_lossy().into_owned();
        if path_str.len() > MM_MANIFEST_PATH_BYTES {
            return Err(EngineError::Protocol(format!(
                "shared_l2 manifest path length {} exceeds maximum {}",
                path_str.len(),
                MM_MANIFEST_PATH_BYTES
            )));
        }
        Ok(path_str)
    }

    fn execute_shared_l2_transfer(
        &mut self,
        dir: i32,
        hbm_page_ids: &[i32],
        manifest_path: &str,
    ) -> Result<usize> {
        if hbm_page_ids.is_empty() {
            return Ok(0);
        }
        let max_ops = (self.coordinator.config().geometry.max_step_tokens as usize).max(1);
        if hbm_page_ids.len() > max_ops {
            return Err(EngineError::Protocol(format!(
                "shared_l2 transfer ops {} exceeds max_step_tokens {}",
                hbm_page_ids.len(),
                max_ops
            )));
        }
        let path_bytes = manifest_path.as_bytes();
        self.step_cursor += 1;
        let transfer_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(transfer_sid)?;
            {
                let token_ids = plan.token_ids_mut()?;
                for (i, &pid) in hbm_page_ids.iter().enumerate() {
                    token_ids[i] = pid;
                }
            }
            {
                let positions = plan.positions_mut()?;
                for (i, pos) in positions.iter_mut().take(hbm_page_ids.len()).enumerate() {
                    *pos = i as i32;
                }
            }
            {
                let directions = plan.req_slot_ids_mut()?;
                for d in directions.iter_mut().take(hbm_page_ids.len()) {
                    *d = dir;
                }
            }
            {
                let dst = plan.mm_manifest_path_mut()?;
                dst[..path_bytes.len()].copy_from_slice(path_bytes);
                if path_bytes.len() < dst.len() {
                    dst[path_bytes.len()..].fill(0);
                }
            }
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::KvTransfer as u32,
                num_seqs: hbm_page_ids.len() as u32,
                num_encoder_tokens: hbm_page_ids.len() as u32,
                encoder_graph_bucket: path_bytes.len() as u32,
                num_decoder_rows: hbm_page_ids.len() as u32,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: 0,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(transfer_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(transfer_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        if dir == KV_TRANSFER_DIR_L2_PULL {
            let result = self.coordinator.result_slot(transfer_sid)?;
            let header = result.header()?;
            if header.status_code != 0 {
                return Err(EngineError::Protocol(format!(
                    "worker failed shared_l2 pull step {transfer_sid} with status {}",
                    header.status_code
                )));
            }
            let outputs = result.outputs()?;
            let pulled = outputs
                .first()
                .map_or(0, |o| o.accepted_tokens[0].max(0) as usize);
            Ok(pulled.min(hbm_page_ids.len()))
        } else {
            Ok(hbm_page_ids.len())
        }
    }

    fn publish_shared_l2_blocks(&mut self, newly_promoted: &[(i32, [u8; 32])]) -> Result<()> {
        if self.shared_l2.is_none() || newly_promoted.is_empty() {
            return Ok(());
        }
        let max_ops = (self.coordinator.config().geometry.max_step_tokens as usize).max(1);
        let mut pending: Vec<(i32, [u8; 32])> = Vec::new();
        for &(pid, hash) in newly_promoted {
            if !self.shared_l2_published.contains(&hash) {
                pending.push((pid, hash));
            }
        }
        if pending.is_empty() {
            return Ok(());
        }
        for chunk in pending.chunks(max_ops) {
            let hbm_ids: Vec<i32> = chunk.iter().map(|(pid, _)| *pid).collect();
            let mut keys_json = String::from("{\"op\":\"put\",\"keys\":[");
            for (idx, (_, hash)) in chunk.iter().enumerate() {
                if idx > 0 {
                    keys_json.push(',');
                }
                keys_json.push('"');
                keys_json.push_str(&shared_l2_key_hex(hash));
                keys_json.push('"');
            }
            keys_json.push_str("]}");
            let manifest_path =
                self.write_shared_l2_manifest("put", self.step_cursor + 1, &keys_json)?;
            self.execute_shared_l2_transfer(KV_TRANSFER_DIR_L2_PUT, &hbm_ids, &manifest_path)?;
            let mut stored_hashes = Vec::with_capacity(chunk.len());
            for &(_, hash) in chunk {
                self.record_shared_l2_published(hash);
                stored_hashes.push(xe_kv::kv_hash::external_hash(&hash));
            }
            self.shared_l2_stats.put_blocks += chunk.len() as u64;
            if let Some(sink) = self.prefix_event_sink.as_ref() {
                sink(KvCacheEvent::Stored {
                    block_hashes: stored_hashes,
                    medium: KvMedium::L2,
                });
            }
        }
        Ok(())
    }

    fn pull_shared_l2_prefix_into_hbm(
        &mut self,
        request_id: usize,
        prompt_tokens: &[i32],
    ) -> Result<usize> {
        let Some(cfg) = self.shared_l2.clone() else {
            return Ok(0);
        };
        if self.prefix_tree.is_none()
            || prompt_tokens.len() <= 1
            || self.shared_l2_probed_reqs.contains(&request_id)
        {
            return Ok(0);
        }
        let hint_tokens = self.shared_l2_pull_hints.remove(&request_id).unwrap_or(0);
        let (block_tokens, hbm_matched_nodes, hbm_matched_tokens) = {
            let tree = self.prefix_tree.as_ref().expect("checked");
            let bt = tree.block_tokens() as usize;
            let max_nodes = (prompt_tokens.len() - 1) / bt;
            let matched_nodes = tree.peek_full_prefix_bounded(prompt_tokens, max_nodes);
            (bt, matched_nodes, matched_nodes * bt)
        };
        let total_full_blocks = (prompt_tokens.len() - 1) / block_tokens;
        let uncached_full_blocks = total_full_blocks.saturating_sub(hbm_matched_nodes);
        let uncached_tokens = uncached_full_blocks * block_tokens;
        if uncached_tokens < cfg.min_pull_tokens {
            return Ok(0);
        }
        if !cfg.probe_on_miss && hint_tokens < cfg.min_pull_tokens {
            return Ok(0);
        }
        if self.shared_l2_probed_reqs.len() > 4096 {
            self.shared_l2_probed_reqs.clear();
        }
        self.shared_l2_probed_reqs.insert(request_id);
        self.shared_l2_stats.pull_probes += 1;

        let swa_skip_replay_blocks = cfg.swa_skip_replay_blocks;
        if swa_skip_replay_blocks > 0
            && hbm_matched_nodes.saturating_add(uncached_full_blocks) <= swa_skip_replay_blocks
        {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let base_lease = self
            .prefix_tree
            .as_ref()
            .expect("checked")
            .match_full_prefix_bounded(prompt_tokens, hbm_matched_nodes);
        let max_ops = (self.coordinator.config().geometry.max_step_tokens as usize).max(1);
        let max_reclaimable = self.reclaimable_kv_pages().saturating_sub(1);
        let target_pull = uncached_full_blocks.min(max_reclaimable).min(max_ops);
        if target_pull == 0 {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        if self.kv_pool.available() < target_pull {
            self.prepare_hbm_for_pages(target_pull)?;
        }
        let max_pull = target_pull.min(self.kv_pool.available());
        if max_pull == 0 {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let mut hbm_leases = Vec::with_capacity(max_pull);
        for _ in 0..max_pull {
            if let Some(lease) = self.kv_pool.allocate(1) {
                hbm_leases.push(lease);
            } else {
                break;
            }
        }
        if hbm_leases.is_empty() {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let probe_len = (hbm_matched_nodes + hbm_leases.len()) * block_tokens;
        let all_hashes = chained_block_hashes(
            &self.shared_l2_hash_seed,
            &prompt_tokens[..probe_len],
            block_tokens,
        );
        let suffix_hashes = &all_hashes[hbm_matched_nodes..];
        hbm_leases.truncate(suffix_hashes.len());
        if hbm_leases.is_empty() {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let hbm_ids: Vec<i32> = hbm_leases.iter().map(|l| l.ids()[0]).collect();
        let mut payload = format!(
            "{{\"op\":\"pull\",\"hbm_matched_blocks\":{},\"swa_skip_replay_blocks\":{},\"keys\":[",
            hbm_matched_nodes, swa_skip_replay_blocks
        );
        for (idx, hash) in suffix_hashes.iter().enumerate() {
            if idx > 0 {
                payload.push(',');
            }
            payload.push('"');
            payload.push_str(&shared_l2_key_hex(hash));
            payload.push('"');
        }
        payload.push_str("]}");
        let manifest_path =
            self.write_shared_l2_manifest("pull", self.step_cursor + 1, &payload)?;
        let pulled_blocks =
            self.execute_shared_l2_transfer(KV_TRANSFER_DIR_L2_PULL, &hbm_ids, &manifest_path)?;
        hbm_leases.truncate(pulled_blocks);
        if hbm_leases.is_empty() {
            self.shared_l2_stats.pull_misses += 1;
            return Ok(0);
        }
        let pulled_ids: Vec<i32> = hbm_leases
            .iter()
            .flat_map(|l| l.ids().iter().copied())
            .collect();
        self.ledger
            .sync_allocate_private(0, &pulled_ids)
            .map_err(ledger_err)?;
        if let Some(tree) = self.prefix_tree.as_ref() {
            let full_len = hbm_matched_tokens + pulled_blocks * block_tokens;
            let promoted = tree
                .extend_prefix_from_dram(
                    base_lease,
                    &prompt_tokens[hbm_matched_tokens..full_len],
                    hbm_leases,
                    swa_skip_replay_blocks == 0,
                )
                .map_err(|err| EngineError::Protocol(err.to_string()))?;
            let canonical_pages = promoted.block_ids();
            for &old_pid in promoted.replaced_block_ids() {
                self.ledger
                    .release_shared_ref(old_pid)
                    .map_err(ledger_err)?;
            }
            for pid in pulled_ids {
                if canonical_pages.contains(&pid) && !promoted.has_retained_block(pid) {
                    self.ledger.promote_to_shared(pid, 0).map_err(ledger_err)?;
                } else {
                    self.ledger
                        .cancel_private_page(pid, 0)
                        .map_err(ledger_err)?;
                }
            }
        } else {
            for pid in pulled_ids {
                self.ledger
                    .cancel_private_page(pid, 0)
                    .map_err(ledger_err)?;
            }
        }
        for &hash in &suffix_hashes[..pulled_blocks] {
            self.record_shared_l2_published(hash);
        }
        self.shared_l2_stats.pull_hits_blocks += pulled_blocks as u64;
        self.shared_l2_stats.pull_hits_tokens += (pulled_blocks * block_tokens) as u64;
        Ok(pulled_blocks)
    }

    /// Number of HBM KV pages reserved exclusively for DRAM -> HBM reloads (`0` when disabled).
    pub fn loading_area_pages(&self) -> usize {
        self.dram_cache
            .as_ref()
            .map_or(0, DramPrefixCache::loading_area_pages)
    }

    /// Publish and await one [`StepOpcode::EncodeMultimodal`] micro-step across all workers
    /// so every rank runs the Vision Tower (or records the mRoPE delta on APC hit) for `req_slot`
    /// before its prefill chunk is scheduled.
    fn execute_encode_multimodal(
        &mut self,
        req_slot: u32,
        manifest_path: &str,
        cached_prefix_tokens: usize,
    ) -> Result<()> {
        let path_bytes = manifest_path.as_bytes();
        if path_bytes.len() > MM_MANIFEST_PATH_BYTES {
            return Err(EngineError::Protocol(format!(
                "multimodal manifest path length {} exceeds maximum {}",
                path_bytes.len(),
                MM_MANIFEST_PATH_BYTES
            )));
        }
        self.step_cursor += 1;
        let encode_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(encode_sid)?;
            let dst = plan.mm_manifest_path_mut()?;
            if !path_bytes.is_empty() {
                dst[..path_bytes.len()].copy_from_slice(path_bytes);
            }
            if path_bytes.len() < dst.len() {
                dst[path_bytes.len()..].fill(0);
            }
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::EncodeMultimodal as u32,
                num_seqs: req_slot,
                num_encoder_tokens: path_bytes.len() as u32,
                encoder_graph_bucket: 0,
                num_decoder_rows: cached_prefix_tokens as u32,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: STEP_FLAG_MULTIMODAL,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(encode_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(encode_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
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

    /// Admit admissible waiting multimodal requests and run [`Self::execute_encode_multimodal`]
    /// synchronously before allocating the next `NormalStep` `step_id`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors stage_prefill_step admission arguments"
    )]
    fn prepare_admissible_multimodal_requests(
        &mut self,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting_permitted: &mut VecDeque<PendingRequest>,
        max_seqs: usize,
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        now: Instant,
    ) -> Result<()> {
        // Release worker-side GPU multimodal tensors and mRoPE deltas for any slot whose
        // multimodal sequence has finished, cancelled, or been preempted.
        let dirty_len = self.slot_mm_dirty.len().min(slot_to_active.len());
        for (slot_id, &active_idx) in slot_to_active.iter().enumerate().take(dirty_len) {
            if self.slot_mm_dirty[slot_id] && active_idx == usize::MAX {
                self.execute_encode_multimodal(slot_id as u32, "", 0)?;
                self.slot_mm_dirty[slot_id] = false;
            }
        }
        if !waiting_permitted.iter().any(|r| r.multimodal.is_some()) {
            return Ok(());
        }
        while active.len() < max_seqs {
            let Some(sel) = select_next_waiting_candidate(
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
            ) else {
                break;
            };
            if waiting_permitted[sel.index].multimodal.is_none() {
                break;
            }
            let req = waiting_permitted.remove(sel.index).ok_or_else(|| {
                EngineError::Protocol("waiting queue unexpectedly empty".to_owned())
            })?;
            let slot_lease = self.slot_pool.allocate().ok_or_else(|| {
                EngineError::Protocol("SlotPool unexpectedly exhausted".to_owned())
            })?;
            let slot_id = slot_lease.id() as usize;
            let seq = admit_request_into_sequence(
                req,
                slot_lease,
                sel.demand_pages,
                max_pages_per_seq,
                self.prefix_tree.as_mut(),
                self.recurrent_pool.is_some(),
                &mut self.prefix_cache_queries_tokens,
                &mut self.prefix_cache_hits_tokens,
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
            if let Some(mm) = seq.multimodal.as_ref()
                && mm.needs_worker_dispatch(seq.cached_prefix_tokens)
            {
                let path = mm.manifest_path_str().to_owned();
                let cached = seq.cached_prefix_tokens;
                self.execute_encode_multimodal(slot_id as u32, &path, cached)?;
                if let Some(dirty) = self.slot_mm_dirty.get_mut(slot_id) {
                    *dirty = true;
                }
            }
            slot_to_active[slot_id] = active.len();
            active.push(seq);
        }
        Ok(())
    }

    /// Publish and await one or more [`StepOpcode::KvTransfer`] micro-steps across all workers.
    fn execute_kv_transfer(&mut self, ops: &[KvTransferOp]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        let max_ops_per_step = (self.coordinator.config().geometry.max_step_tokens as usize).max(1);
        for chunk in ops.chunks(max_ops_per_step) {
            self.step_cursor += 1;
            let transfer_sid = self.step_cursor;
            {
                let mut plan = self.coordinator.plan_slot_mut(transfer_sid)?;
                {
                    let token_ids = plan.token_ids_mut()?;
                    for (i, op) in chunk.iter().enumerate() {
                        token_ids[i] = op.hbm_page_id;
                    }
                }
                {
                    let positions = plan.positions_mut()?;
                    for (i, op) in chunk.iter().enumerate() {
                        positions[i] = op.dram_slot_id;
                    }
                }
                {
                    let directions = plan.req_slot_ids_mut()?;
                    for (i, op) in chunk.iter().enumerate() {
                        directions[i] = if op.is_h2d {
                            KV_TRANSFER_DIR_H2D
                        } else {
                            KV_TRANSFER_DIR_D2H
                        };
                    }
                }
                *plan.header_mut()? = StepHeader {
                    step_id: AtomicU64::new(0),
                    opcode: StepOpcode::KvTransfer as u32,
                    num_seqs: chunk.len() as u32,
                    num_encoder_tokens: chunk.len() as u32,
                    encoder_graph_bucket: 0,
                    num_decoder_rows: chunk.len() as u32,
                    decoder_graph_bucket: 0,
                    num_sample_rows: 0,
                    is_dspark_verify: 0,
                    flags: 0,
                    _reserved: [0; 3],
                };
            }
            let token = self.ledger.acquire_slot().map_err(ledger_err)?;
            self.coordinator.publish_step(transfer_sid)?;
            if let Err(err) = self.coordinator.wait_step_completed(transfer_sid) {
                self.ledger
                    .quarantine_inflight_pages(QuarantineReason::HardwareFault);
                return Err(err);
            }
            self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
            let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        }
        Ok(())
    }

    /// When HBM free pages are below `needed_pages` and Host DRAM tier is active, demote
    /// unpinned LRU HBM prefix leaves into Exclusive Host DRAM via D2H `KvTransfer` while
    /// keeping their HBM `BlockLease`s pinned until the transfer completes.
    fn prepare_hbm_for_pages(&mut self, needed_pages: usize) -> Result<()> {
        if needed_pages == 0 || self.kv_pool.available() >= needed_pages {
            return Ok(());
        }
        if (self.dram_cache.is_none() && self.shared_l2.is_none()) || self.prefix_tree.is_none() {
            return Ok(());
        }
        let deficit = needed_pages.saturating_sub(self.kv_pool.available());
        let victims = self
            .prefix_tree
            .as_ref()
            .map(|tree| tree.evict_lru_victims(deficit))
            .unwrap_or_default();
        if victims.is_empty() {
            return Ok(());
        }
        let mut ops = Vec::with_capacity(victims.len());
        let mut admitted_hashes = Vec::with_capacity(victims.len());
        if let Some(dram) = self.dram_cache.as_mut() {
            for victim in &victims {
                if let Some(&hbm_page_id) = victim.lease.ids().first()
                    && let Some(op) = dram.admit_victim_meta(
                        victim.block_hash,
                        victim.depth_tokens,
                        victim.soft_pinned,
                        hbm_page_id,
                    )
                {
                    ops.push(op);
                    admitted_hashes.push(victim.block_hash);
                }
            }
        }
        if !ops.is_empty()
            && let Err(err) = self.execute_kv_transfer(&ops)
        {
            if let Some(dram) = self.dram_cache.as_mut() {
                for hash in &admitted_hashes {
                    dram.rollback_failed_offload_hash(*hash);
                }
            }
            for victim in &victims {
                for &pid in victim.lease.ids() {
                    let _ = self.ledger.release_shared_ref(pid);
                }
            }
            drop(victims);
            return Err(err);
        }
        for victim in &victims {
            for &pid in victim.lease.ids() {
                self.ledger.release_shared_ref(pid).map_err(ledger_err)?;
            }
        }
        self.prefix_cache_evictions_pages += victims.len() as u64;
        // Dropping `victims` returns the offloaded HBM `BlockLease`s back to `self.kv_pool`
        // strictly after the worker's D2H transfer has completed.
        drop(victims);
        Ok(())
    }

    /// Reload contiguous DRAM-resident prefix blocks immediately following the current HBM
    /// prefix match into HBM (drawing from the 10% Loading Area / free HBM pool) and promote
    /// them into `PrefixTree` before staging prefill.
    fn reload_dram_prefix_into_hbm(&mut self, prompt_tokens: &[i32]) -> Result<usize> {
        if self.dram_cache.is_none() || self.prefix_tree.is_none() || prompt_tokens.len() <= 1 {
            return Ok(0);
        }
        let (block_tokens, hbm_matched_nodes, hbm_matched_tokens) = {
            let tree = self.prefix_tree.as_ref().expect("checked");
            let bt = tree.block_tokens() as usize;
            let max_nodes = (prompt_tokens.len() - 1) / bt;
            let matched_nodes = tree.peek_full_prefix_bounded(prompt_tokens, max_nodes);
            (bt, matched_nodes, matched_nodes * bt)
        };
        let (avail_dram_blocks, swa_skip_replay_blocks) =
            self.dram_cache.as_ref().map_or((0, 0), |d| {
                (
                    d.peek_continuation_blocks(prompt_tokens, hbm_matched_tokens),
                    d.swa_skip_replay_blocks(),
                )
            });
        if avail_dram_blocks == 0 {
            return Ok(0);
        }
        // When DRAM skips SWA, reloading only pays off when the resulting FULL-KV prefix exceeds
        // the trailing SWA replay backoff (otherwise backing off would discard all reloaded pages).
        if swa_skip_replay_blocks > 0
            && hbm_matched_nodes.saturating_add(avail_dram_blocks) <= swa_skip_replay_blocks
        {
            return Ok(0);
        }
        // Pin the existing HBM prefix first so evicting stale HBM leaves to make room for the
        // DRAM continuation can never evict any ancestor of this prompt.
        let base_lease = self
            .prefix_tree
            .as_ref()
            .expect("checked")
            .match_full_prefix_bounded(prompt_tokens, hbm_matched_nodes);
        let max_reclaimable = self.reclaimable_kv_pages().saturating_sub(1);
        let target_reload = avail_dram_blocks.min(max_reclaimable);
        if target_reload == 0 {
            return Ok(0);
        }
        if self.kv_pool.available() < target_reload {
            self.prepare_hbm_for_pages(target_reload)?;
        }
        let max_reload = target_reload.min(self.kv_pool.available());
        if max_reload == 0 {
            return Ok(0);
        }
        let mut hbm_leases = Vec::with_capacity(max_reload);
        for _ in 0..max_reload {
            if let Some(lease) = self.kv_pool.allocate(1) {
                hbm_leases.push(lease);
            } else {
                break;
            }
        }
        if hbm_leases.is_empty() {
            return Ok(0);
        }
        let taken = self
            .dram_cache
            .as_mut()
            .expect("checked")
            .take_continuation_for_reload(prompt_tokens, hbm_matched_tokens, hbm_leases.len());
        hbm_leases.truncate(taken.len());
        if taken.is_empty() {
            return Ok(0);
        }
        let dram_slots: Vec<i32> = taken.iter().map(|(_, slot)| *slot).collect();
        let h2d_ops: Vec<KvTransferOp> = hbm_leases
            .iter()
            .zip(taken.iter())
            .map(|(lease, (_, dram_slot_id))| KvTransferOp {
                hbm_page_id: lease.ids()[0],
                dram_slot_id: *dram_slot_id,
                is_h2d: true,
            })
            .collect();
        let transfer_res = self.execute_kv_transfer(&h2d_ops);
        if let Some(dram) = self.dram_cache.as_mut() {
            dram.release_dram_slots(&dram_slots);
        }
        transfer_res?;

        let reloaded_blocks = hbm_leases.len();
        let reloaded_ids: Vec<i32> = hbm_leases
            .iter()
            .flat_map(|l| l.ids().iter().copied())
            .collect();
        self.ledger
            .sync_allocate_private(0, &reloaded_ids)
            .map_err(ledger_err)?;
        if let Some(tree) = self.prefix_tree.as_ref() {
            let full_len = hbm_matched_tokens + reloaded_blocks * block_tokens;
            let promoted = tree
                .extend_prefix_from_dram(
                    base_lease,
                    &prompt_tokens[hbm_matched_tokens..full_len],
                    hbm_leases,
                    swa_skip_replay_blocks == 0,
                )
                .map_err(|err| EngineError::Protocol(err.to_string()))?;
            let canonical_pages = promoted.block_ids();
            for &old_pid in promoted.replaced_block_ids() {
                self.ledger
                    .release_shared_ref(old_pid)
                    .map_err(ledger_err)?;
            }
            for pid in reloaded_ids {
                if canonical_pages.contains(&pid) && !promoted.has_retained_block(pid) {
                    self.ledger.promote_to_shared(pid, 0).map_err(ledger_err)?;
                } else {
                    self.ledger
                        .cancel_private_page(pid, 0)
                        .map_err(ledger_err)?;
                }
            }
        } else {
            for pid in reloaded_ids {
                self.ledger
                    .cancel_private_page(pid, 0)
                    .map_err(ledger_err)?;
            }
        }
        Ok(reloaded_blocks)
    }

    /// Pre-step DRAM tier maintenance (executed strictly *before* allocating the next
    /// `NormalStep` `step_id` so `KvTransfer` steps stay strictly monotonic in SHM ring slots).
    fn prepare_dram_tier_for_step(
        &mut self,
        active: &[ActiveSequence],
        waiting_permitted: &VecDeque<PendingRequest>,
        max_seqs: usize,
        page_block_tokens: usize,
        now: Instant,
    ) -> Result<()> {
        if (self.dram_cache.is_none() && self.shared_l2.is_none()) || self.prefix_tree.is_none() {
            return Ok(());
        }
        if waiting_permitted.is_empty() && !self.shared_l2_probed_reqs.is_empty() {
            self.shared_l2_probed_reqs.clear();
        }
        // 1. Demote HBM LRU victims to DRAM if active decode/partial-prefill sequences need new pages.
        let mut needed_hbm_pages = 0usize;
        for seq in active {
            if seq.prefilled_tokens == seq.prompt_tokens.len() {
                let next_pages = (seq.current_seq_len + 1).div_ceil(page_block_tokens);
                needed_hbm_pages += next_pages.saturating_sub(seq.page_ids.len());
            }
        }
        if needed_hbm_pages > 0 {
            self.prepare_hbm_for_pages(needed_hbm_pages)?;
        }
        // 2. If a waiting request is admissible, reload any contiguous DRAM prefix continuation
        //    into HBM (drawing from the 10% Loading Area) and demote victims if needed for its
        //    remaining uncached pages.
        if let Some(sel) = select_next_waiting_candidate(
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
        ) {
            let req_id = waiting_permitted[sel.index].request_id;
            let prompt = waiting_permitted[sel.index].apc_key_tokens();
            let target_output_len = waiting_permitted[sel.index].target_output_len;
            let _ = self.reload_dram_prefix_into_hbm(prompt)?;
            let _ = self.pull_shared_l2_prefix_into_hbm(req_id, prompt)?;
            let (_, _, extra_demand, _) = peek_request_admission_with_mode(
                prompt,
                target_output_len,
                page_block_tokens,
                &self.kv_pool,
                self.prefix_tree.as_ref(),
                self.optimistic_kv_admission,
            );
            let total_needed = needed_hbm_pages.saturating_add(extra_demand);
            if total_needed > 0 {
                self.prepare_hbm_for_pages(total_needed)?;
            }
        }
        Ok(())
    }

    /// Free physical KV pages plus unpinned `PrefixTree` pages reclaimable via LRU eviction.
    pub fn reclaimable_kv_pages(&self) -> usize {
        self.kv_pool.available()
            + self
                .prefix_tree
                .as_ref()
                .map_or(0, PrefixTree::evictable_kv_pages)
    }

    /// Cumulative `(queries_tokens, hits_tokens, evicted_kv_pages)` counters.
    pub fn prefix_cache_counters(&self) -> (u64, u64, u64) {
        (
            self.prefix_cache_queries_tokens,
            self.prefix_cache_hits_tokens,
            self.prefix_cache_evictions_pages,
        )
    }

    /// Snapshot cumulative leaf eviction victim breakdown counters for APC observability.
    pub fn apc_eviction_stats(&self) -> xe_kv::PrefixEvictionStats {
        self.prefix_tree.as_ref().map_or(
            xe_kv::PrefixEvictionStats::default(),
            PrefixTree::eviction_stats,
        )
    }

    /// Snapshot `(used_checkpoints, capacity_checkpoints, internal_reclaims)` for hybrid APC.
    pub fn apc_recurrent_checkpoint_stats(&self) -> (u64, u64, u64) {
        let Some(pool) = self.recurrent_pool.as_ref() else {
            return (0, 0, 0);
        };
        let capacity = pool.capacity() as u64;
        let used = capacity.saturating_sub(pool.available() as u64);
        let reclaims = self
            .prefix_tree
            .as_ref()
            .map_or(0, PrefixTree::internal_aux_reclaims);
        (used, capacity, reclaims)
    }

    fn promote_completed_prefixes(
        &mut self,
        active: &mut [ActiveSequence],
        max_pages_per_seq: usize,
    ) -> Result<()> {
        let l2_seed = self
            .shared_l2
            .as_ref()
            .map(|_| self.shared_l2_hash_seed.as_str());
        let newly_promoted = promote_completed_prefixes_in_batch_with_l2(
            active,
            self.prefix_tree.as_mut(),
            self.recurrent_pool.is_some(),
            self.speculative.method == SpeculativeMethod::Mtp,
            self.pages_per_prefix_node,
            max_pages_per_seq,
            Some(&mut self.ledger),
            &mut self.shadow_page_table,
            &mut self.dirty_pt_slots,
            l2_seed,
        )?;
        if !newly_promoted.is_empty() {
            self.publish_shared_l2_blocks(&newly_promoted)?;
        }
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
        self.idle_burst_gap = inter_arrival_gap;
        self.idle_first_gap = first_gap.min(inter_arrival_gap);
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

    fn stage_decode_or_pp_1f1b(
        &mut self,
        sid: u64,
        active: &mut [ActiveSequence],
        pp_1f1b_split: &mut Option<(usize, bool)>,
        max_ctx: usize,
        has_partial_prefill: bool,
        waiting_admissible: bool,
    ) -> Result<()> {
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let mid = active.len().div_ceil(2);
        let has_prefix_cache = self.has_prefix_cache();
        if self.pp_decode_pipeline
            && !self.speculative.enabled()
            && !has_partial_prefill
            && !waiting_admissible
            && pp_1f1b_cohorts_ready(active, mid, max_ctx, has_prefix_cache)
        {
            self.stage_decode_step(
                sid,
                &mut active[..mid],
                page_block_tokens,
                max_pages_per_seq,
                true,
            )?;
            *pp_1f1b_split = Some((mid, true));
            Ok(())
        } else {
            self.stage_decode_step(sid, active, page_block_tokens, max_pages_per_seq, true)
        }
    }

    fn advance_pp_1f1b_decode(
        &mut self,
        step_id: u64,
        ahead_promise: Option<bool>,
        cohort: (usize, bool),
        limits: (usize, bool),
        active: &mut [ActiveSequence],
        state: Pp1f1bDecodeState<'_>,
    ) -> Result<()> {
        let (mid, next_is_b) = cohort;
        let (max_ctx, waiting_admissible) = limits;
        let Pp1f1bDecodeState {
            steps_out,
            published_ahead,
            pp_1f1b_split,
        } = state;
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let publish_next = match ahead_promise {
            Some(promise) => promise,
            None => {
                self.or_plan_flags(step_id, STEP_FLAG_NEXT_PREPUBLISHED)?;
                self.publish_step_fenced(step_id, active)?;
                *steps_out += 1;
                true
            }
        };
        if publish_next {
            let next_sid = self.step_cursor + 1;
            self.step_cursor = next_sid;
            self.last_generation_schedule.decode_steps += 1;
            let cohort = if next_is_b {
                &mut active[mid..]
            } else {
                &mut active[..mid]
            };
            self.stage_decode_step(next_sid, cohort, page_block_tokens, max_pages_per_seq, true)?;
            let has_prefix_cache = self.has_prefix_cache();
            let next_slice: &[ActiveSequence] = if next_is_b { &*active } else { &active[mid..] };
            let next_promise = !waiting_admissible
                && active.len() >= 4
                && mid > 0
                && mid < active.len()
                && decode_extra_kv_pages_needed(next_slice, page_block_tokens, 1)
                    <= self.reclaimable_kv_pages()
                && next_slice.iter().all(|seq| {
                    seq.prefilled_tokens == seq.prompt_tokens.len()
                        && (!has_prefix_cache
                            || seq.computed_prompt_tokens == seq.prompt_tokens.len())
                        && seq.current_seq_len + 1 < max_ctx
                        && seq.generated_tokens.len() + 2 <= seq.target_output_len
                });
            if next_promise {
                self.or_plan_flags(next_sid, STEP_FLAG_NEXT_PREPUBLISHED)?;
            }
            self.publish_step_fenced(next_sid, active)?;
            *steps_out += 1;
            *published_ahead = Some((next_sid, next_promise));
            *pp_1f1b_split = Some((mid, !next_is_b));
        } else {
            *pp_1f1b_split = None;
        }
        Ok(())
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
                runner_up_token: output.accepted_tokens[1],
                runner_up_logprob_bits: output.accepted_logprobs_bits[1],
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
                    mark_dirty_pt_slot(&mut self.dirty_pt_slots, freed_slot);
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

    fn stage_prefill_step(
        &mut self,
        step_id: u64,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting_permitted: &mut VecDeque<PendingRequest>,
        now: Instant,
    ) -> Result<()> {
        let geometry = self.coordinator.config().geometry;
        let max_seqs = geometry.max_seqs as usize;
        let raw_max_step_tokens = geometry.max_step_tokens as usize;
        let dp_width = self.attention_dp_width.clamp(1, 4);
        let per_dp_step_tokens = if dp_width > 1 {
            raw_max_step_tokens.div_ceil(dp_width)
        } else {
            raw_max_step_tokens
        };
        let has_pending_multimodal = active
            .iter()
            .any(|seq| seq.prefilled_tokens < seq.prompt_tokens.len() && seq.multimodal.is_some());
        let max_step_tokens = if has_pending_multimodal {
            per_dp_step_tokens
        } else {
            raw_max_step_tokens
        };
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let decode_active_count = active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .count();
        let pending_prefill_seqs =
            (active.len() - decode_active_count).saturating_add(waiting_permitted.len());
        let max_prefill_chunk = effective_prefill_chunk_cap(
            decode_active_count,
            pending_prefill_seqs,
            self.coordinator.config().max_prefill_chunk,
            per_dp_step_tokens,
        );

        let mut token_cursor = 0usize;
        let mut dp_tokens = [0usize; 4];
        let mut num_seqs = 0usize;
        let mut num_sample_rows = 0usize;
        let mut any_sampling = false;
        let mut any_penalty = false;
        let mut any_logit_mask = false;
        let mut any_multimodal = false;
        let mut staged_active_indices: Vec<usize> = Vec::new();

        let partial_indices = ordered_partial_prefill_indices(active, self.prefill_policy, now);
        let share_enabled = self.prefill_policy.chunk_share_ratio > 0.0
            && self.prefill_policy.chunk_share_ratio < 1.0
            && self.prefill_policy.chunk_share_allowance > 0.0
            && !waiting_permitted.is_empty()
            && active.len() < max_seqs;
        let waiting_whole_fit_tokens = if share_enabled {
            let max_share_pool = ((max_prefill_chunk.min(max_step_tokens) as f64)
                * (1.0 - self.prefill_policy.chunk_share_ratio))
                .floor() as usize;
            let mut sum = 0usize;
            for req in waiting_permitted.iter() {
                if req.multimodal.is_some() {
                    continue;
                }
                let uncached = if let Some(tree) = self.prefix_tree.as_ref() {
                    let bt = tree.block_tokens() as usize;
                    let max_nodes = req.apc_key_tokens().len().saturating_sub(1) / bt;
                    let (matched, _) = tree.peek_prefix_bounded(req.apc_key_tokens(), max_nodes);
                    req.prompt_tokens.len().saturating_sub(matched * bt)
                } else {
                    req.prompt_tokens.len()
                };
                if uncached > 0 && sum.saturating_add(uncached) <= max_share_pool {
                    sum += uncached;
                }
            }
            sum
        } else {
            0
        };
        let mut share_reserved_remaining = waiting_whole_fit_tokens;

        for active_idx in partial_indices {
            let seq = &mut active[active_idx];
            let dp_r = (seq.slot_lease.id() as usize) % dp_width;
            let step_budget = (max_step_tokens - token_cursor)
                .min(per_dp_step_tokens.saturating_sub(dp_tokens[dp_r]));
            let normal_range = prefill_chunk_range_aligned(
                seq.prompt_tokens.len(),
                seq.prefilled_tokens,
                step_budget,
                max_prefill_chunk,
                self.prefill_chunk_align,
            );
            let Some((chunk_start, normal_end)) = normal_range else {
                continue;
            };
            let normal_len = normal_end - chunk_start;
            let mut chunk_end = normal_end;
            if share_reserved_remaining > 0 && normal_end < seq.prompt_tokens.len() {
                let effective_cap = compute_chunk_share_cap(
                    normal_len,
                    seq.initial_uncached_prompt_tokens,
                    seq.chunk_share_ceded_tokens,
                    share_reserved_remaining,
                    self.prefill_policy.chunk_share_ratio,
                    self.prefill_policy.chunk_share_allowance,
                    self.prefill_chunk_align,
                );
                if effective_cap < normal_len
                    && let Some((_, shared_end)) = prefill_chunk_range_aligned(
                        seq.prompt_tokens.len(),
                        seq.prefilled_tokens,
                        effective_cap,
                        effective_cap,
                        self.prefill_chunk_align,
                    )
                {
                    let ceded = normal_end.saturating_sub(shared_end);
                    if ceded > 0 {
                        chunk_end = shared_end;
                        seq.chunk_share_ceded_tokens =
                            seq.chunk_share_ceded_tokens.saturating_add(ceded);
                        share_reserved_remaining = share_reserved_remaining.saturating_sub(ceded);
                    }
                }
            }
            if seq.multimodal.is_some() {
                any_multimodal = true;
            }
            let sample_row_index = (chunk_end == seq.prompt_tokens.len()).then(|| {
                let row = num_sample_rows;
                num_sample_rows += 1;
                row
            });
            if sample_row_index.is_some() {
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
            }
            if self.stage_prefill_row(
                step_id,
                seq,
                num_seqs,
                token_cursor,
                chunk_start..chunk_end,
                sample_row_index,
            )? {
                any_logit_mask = true;
                any_sampling = true;
            }
            staged_active_indices.push(active_idx);
            let staged_len = chunk_end - chunk_start;
            token_cursor += staged_len;
            dp_tokens[dp_r] += staged_len;
            num_seqs += 1;
        }

        while active.len() < max_seqs && token_cursor < max_step_tokens {
            let avail_by_dp = self.slot_pool.available_by_dp(dp_width);
            let max_dp_rem = (0..dp_width)
                .filter(|&d| avail_by_dp[d] > 0)
                .map(|d| per_dp_step_tokens.saturating_sub(dp_tokens[d]))
                .max()
                .unwrap_or(0);
            let max_rem_budget = (max_step_tokens - token_cursor).min(max_dp_rem);
            if max_rem_budget == 0 {
                break;
            }
            let Some(sel) = select_next_waiting_candidate(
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
                Some((max_rem_budget, max_prefill_chunk, 0)),
            ) else {
                break;
            };
            let prompt_len = waiting_permitted[sel.index].prompt_tokens.len();
            if waiting_permitted[sel.index].multimodal.is_some() {
                break;
            }
            if prompt_len == 0 {
                return Err(EngineError::Protocol(
                    "prompt length must be positive".to_owned(),
                ));
            }
            let chunk_align = self.prefill_chunk_align;
            let rem_global = max_step_tokens - token_cursor;
            let Some(slot_lease) = self.slot_pool.allocate_with_dp_filter(dp_width, |d| {
                let dp_rem = rem_global.min(per_dp_step_tokens.saturating_sub(dp_tokens[d]));
                prefill_chunk_range_aligned(
                    prompt_len,
                    sel.cached_tokens,
                    dp_rem,
                    max_prefill_chunk,
                    chunk_align,
                )
                .is_some()
            }) else {
                break;
            };
            let slot_id = slot_lease.id() as usize;
            let dp_r = slot_id % dp_width;
            let dp_budget = rem_global.min(per_dp_step_tokens.saturating_sub(dp_tokens[dp_r]));
            let Some((chunk_start, chunk_end)) = prefill_chunk_range_aligned(
                prompt_len,
                sel.cached_tokens,
                dp_budget,
                max_prefill_chunk,
                chunk_align,
            ) else {
                break;
            };
            let req = waiting_permitted.remove(sel.index).ok_or_else(|| {
                EngineError::Protocol("waiting queue unexpectedly empty".to_owned())
            })?;
            let mut seq = admit_request_into_sequence(
                req,
                slot_lease,
                sel.demand_pages,
                max_pages_per_seq,
                self.prefix_tree.as_mut(),
                self.recurrent_pool.is_some(),
                &mut self.prefix_cache_queries_tokens,
                &mut self.prefix_cache_hits_tokens,
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
            let sample_row_index = (chunk_end == prompt_len).then(|| {
                let row = num_sample_rows;
                num_sample_rows += 1;
                row
            });
            if sample_row_index.is_some() {
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
            }
            if self.stage_prefill_row(
                step_id,
                &mut seq,
                num_seqs,
                token_cursor,
                chunk_start..chunk_end,
                sample_row_index,
            )? {
                any_logit_mask = true;
                any_sampling = true;
            }
            slot_to_active[slot_id] = active.len();
            staged_active_indices.push(active.len());
            active.push(seq);
            let staged_len = chunk_end - chunk_start;
            token_cursor += staged_len;
            dp_tokens[dp_r] += staged_len;
            num_seqs += 1;
        }

        if num_seqs == 0 {
            return Err(EngineError::Protocol(
                "prefill step scheduled zero sequences".to_owned(),
            ));
        }

        let spec_bypassed = self
            .speculative
            .is_batch_bypassed(active.len().saturating_add(waiting_permitted.len()));
        let non_greedy_blocks_spec = !self.speculative.allow_stochastic_verify
            && (any_sampling
                || any_penalty
                || any_logit_mask
                || staged_active_indices.iter().any(|&idx| {
                    let s = &active[idx];
                    s.sampling.needs_sampler() || s.sampling.has_penalty() || s.constraint.is_some()
                }));
        let is_dspark_verify = self.speculative.method.is_neural()
            && !any_logit_mask
            && !non_greedy_blocks_spec
            && !spec_bypassed;
        if self.speculative.method == SpeculativeMethod::Dspark && !is_dspark_verify {
            for idx in staged_active_indices {
                active[idx].dspark_ctx_valid = false;
                active[idx].pending_draft_tokens.clear();
            }
        }

        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        plan.query_start_loc_mut()?[num_seqs] = token_cursor as i32;
        sync_dirty_page_table_rows(
            &mut plan,
            step_id,
            max_pages_per_seq,
            &self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        let mut flags = 0u32;
        if any_sampling {
            flags |= STEP_FLAG_SAMPLING;
        }
        if any_penalty {
            flags |= STEP_FLAG_PENALTY;
        }
        if any_logit_mask {
            flags |= STEP_FLAG_LOGIT_MASK;
        }
        if any_multimodal {
            flags |= STEP_FLAG_MULTIMODAL;
        }
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: StepOpcode::NormalStep as u32,
            num_seqs: num_seqs as u32,
            num_encoder_tokens: token_cursor as u32,
            encoder_graph_bucket: 0,
            num_decoder_rows: token_cursor as u32,
            decoder_graph_bucket: 0,
            num_sample_rows: num_sample_rows as u32,
            is_dspark_verify: u32::from(is_dspark_verify),
            flags,
            _reserved: [0; 3],
        };
        Ok(())
    }

    fn stage_mixed_step(
        &mut self,
        step_id: u64,
        mixed_cap: usize,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting_permitted: &mut VecDeque<PendingRequest>,
        now: Instant,
    ) -> Result<MixedStepOutcome> {
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let max_seqs = geometry.max_seqs as usize;
        let raw_max_step_tokens = geometry.max_step_tokens as usize;
        let dp_width = self.attention_dp_width.clamp(1, 4);
        let per_dp_step_tokens = if dp_width > 1 {
            raw_max_step_tokens.div_ceil(dp_width)
        } else {
            raw_max_step_tokens
        };
        let has_pending_multimodal = active
            .iter()
            .any(|seq| seq.prefilled_tokens < seq.prompt_tokens.len() && seq.multimodal.is_some());
        let max_step_tokens = if has_pending_multimodal {
            per_dp_step_tokens
        } else {
            raw_max_step_tokens
        };
        let decode_active_count = active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .count();
        let pending_prefill_seqs =
            (active.len() - decode_active_count).saturating_add(waiting_permitted.len());
        let max_prefill_chunk = effective_prefill_chunk_cap(
            decode_active_count,
            pending_prefill_seqs,
            self.coordinator.config().max_prefill_chunk,
            per_dp_step_tokens,
        );
        let continued_chunk = active.iter().any(|seq| {
            seq.prefilled_tokens > seq.cached_prefix_tokens
                && seq.prefilled_tokens < seq.prompt_tokens.len()
        });

        let step_budget = if decode_active_count > 0 {
            let base_budget = mixed_cap.max(decode_active_count + 1).min(max_step_tokens);
            if self.prefill_policy.dynamic_budget_enabled && base_budget < max_step_tokens {
                let backlog_tokens = estimate_prefill_backlog_tokens(
                    active,
                    waiting_permitted,
                    page_block_tokens,
                    &self.kv_pool,
                    self.prefix_tree.as_ref(),
                    self.prefill_policy
                        .backlog_high_tokens
                        .max(self.prefill_policy.backlog_low_tokens),
                );
                compute_dynamic_mixed_step_budget(
                    base_budget,
                    max_step_tokens,
                    backlog_tokens,
                    self.prefill_policy,
                )
            } else {
                base_budget
            }
        } else {
            max_step_tokens
        };

        // Pass 1 (Region 0): Reserve KV pages and stage all prompt-complete active decode
        // sequences first so in-flight decodes never starve. When speculative decoding is
        // active (`spec_mixed_prefill`), stage `1 + num_drafts` tokens per decode sequence.
        let spec_bypassed = self
            .speculative
            .is_batch_bypassed(active.len().saturating_add(waiting_permitted.len()));
        let any_non_greedy_mix = !self.speculative.allow_stochastic_verify
            && (active.iter().any(|s| {
                s.sampling.needs_sampler() || s.sampling.has_penalty() || s.constraint.is_some()
            }) || waiting_permitted.iter().any(|r| {
                r.sampling.needs_sampler() || r.sampling.has_penalty() || r.constraint.is_some()
            }));
        let spec_active = self.speculative.enabled() && !spec_bypassed && !any_non_greedy_mix;
        let max_ctx = self
            .coordinator
            .config()
            .launch
            .max_model_len
            .unwrap_or(max_pages_per_seq * page_block_tokens);
        let eff_spec_tokens = self.speculative.effective_num_tokens(decode_active_count);
        let mut seq_draft_counts: Vec<usize> = Vec::with_capacity(decode_active_count);
        for seq in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            let draft_count = if spec_active
                && !seq.pending_draft_tokens.is_empty()
                && !seq.sampling.needs_sampler()
                && seq.constraint.is_none()
                && seq.generated_tokens.len() + 1 < seq.target_output_len
            {
                let rem_ctx = max_ctx.saturating_sub(seq.current_seq_len + 1);
                let rem_out = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len() + 1);
                seq.pending_draft_tokens
                    .len()
                    .min(eff_spec_tokens)
                    .min(rem_ctx)
                    .min(rem_out)
            } else {
                0
            };
            seq_draft_counts.push(draft_count);
            let max_req_len = seq.prompt_tokens.len() + seq.target_output_len;
            let spec_lookahead = if spec_active { eff_spec_tokens } else { 0 };
            let next_seq_len = (seq.current_seq_len + 1 + draft_count + spec_lookahead)
                .min(max_req_len)
                .min(max_ctx);
            seq.ensure_kv_pages_with_cache(
                next_seq_len,
                page_block_tokens,
                max_pages_per_seq,
                &self.kv_pool,
                self.prefix_tree.as_mut(),
                &mut self.prefix_cache_evictions_pages,
                Some(&mut self.ledger),
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
        }

        let mut token_cursor = 0usize;
        let mut dp_tokens = [0usize; 4];
        let mut num_seqs = 0usize;
        let mut num_sample_rows = 0usize;
        let mut any_sampling = false;
        let mut any_penalty = false;
        let mut any_logit_mask = false;
        let mut any_multimodal = false;
        let mut any_spec_drafts = false;
        let has_recurrent_pool = self.recurrent_pool.is_some();

        if decode_active_count > 0 {
            let max_dec_tokens: usize = seq_draft_counts.iter().map(|&d| 1 + d).sum();
            let mut staged_tokens = Vec::with_capacity(max_dec_tokens);
            let mut staged_positions = Vec::with_capacity(max_dec_tokens);
            let mut staged_slots = Vec::with_capacity(max_dec_tokens);
            let mut staged_lookbacks = Vec::with_capacity(decode_active_count * 3);
            let mut staged_seq_lens = Vec::with_capacity(decode_active_count);
            let mut staged_qsl = Vec::with_capacity(decode_active_count);
            let mut staged_sample_rows = Vec::with_capacity(max_dec_tokens);
            let mut staged_temps = Vec::with_capacity(decode_active_count);
            let mut staged_top_p = Vec::with_capacity(decode_active_count);
            let mut staged_top_k = Vec::with_capacity(decode_active_count);
            let mut staged_seeds = Vec::with_capacity(decode_active_count);
            let mut staged_pres_pen = Vec::with_capacity(decode_active_count);
            let mut staged_freq_pen = Vec::with_capacity(decode_active_count);
            let mut staged_mask_flags = Vec::with_capacity(decode_active_count);
            let mut plan = self.coordinator.plan_slot_mut(step_id)?;
            for (dec_idx, seq) in active
                .iter_mut()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                .enumerate()
            {
                let draft_count = seq_draft_counts[dec_idx];
                let width = 1 + draft_count;
                if draft_count > 0 {
                    any_spec_drafts = true;
                }
                let start_pos = seq.current_seq_len;
                touch_seq_swa_window(
                    self.prefix_tree.as_ref(),
                    &seq.page_ids,
                    start_pos,
                    start_pos + width - 1,
                    page_block_tokens,
                );
                let lookback = seq.lookback_window(start_pos);
                let next_len = (start_pos + width) as i32;
                let step_idx = start_pos.saturating_sub(seq.prompt_tokens.len()) as u64 + 1;
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
                let mut row_masked = 0u8;
                if let Some(constraint) = seq.constraint.as_ref()
                    && stage_decode_mask(
                        &mut plan,
                        num_seqs,
                        constraint.as_ref(),
                        &mut self.decode_mask_scratch,
                    )?
                {
                    row_masked = 1;
                    any_logit_mask = true;
                    any_sampling = true;
                }
                staged_qsl.push(token_cursor as i32);
                staged_lookbacks.extend_from_slice(&lookback);
                staged_seq_lens.push(next_len);
                staged_mask_flags.push(row_masked);
                staged_temps.push(seq.sampling.temperature);
                staged_top_p.push(seq.sampling.top_p);
                staged_top_k.push(seq.sampling.top_k);
                staged_seeds.push(seq.sampling.step_seed(step_idx));
                staged_pres_pen.push(seq.sampling.presence_penalty);
                staged_freq_pen.push(seq.sampling.frequency_penalty);
                let slot_i32 = seq.slot_lease.id() as i32;
                for offset in 0..width {
                    let tok = if offset == 0 {
                        seq.last_token
                    } else {
                        seq.pending_draft_tokens[offset - 1]
                    };
                    staged_tokens.push(tok);
                    staged_positions.push((start_pos + offset) as i32);
                    staged_slots.push(slot_i32);
                    staged_sample_rows.push((token_cursor + offset) as i32);
                }
                if spec_active {
                    seq.staged_verify = Some((start_pos, draft_count));
                }
                seq.current_seq_len = next_len as usize;
                token_cursor += width;
                dp_tokens[(slot_i32 as usize) % dp_width] += width;
                num_seqs += 1;
                num_sample_rows += width;
            }
            plan.token_ids_mut()?[..token_cursor].copy_from_slice(&staged_tokens);
            plan.positions_mut()?[..token_cursor].copy_from_slice(&staged_positions);
            plan.req_slot_ids_mut()?[..token_cursor].copy_from_slice(&staged_slots);
            plan.engram_prev_window_mut()?[..num_seqs * 3].copy_from_slice(&staged_lookbacks);
            plan.seq_lens_mut()?[..num_seqs].copy_from_slice(&staged_seq_lens);
            plan.temperatures_mut()?[..num_seqs].copy_from_slice(&staged_temps);
            plan.top_p_mut()?[..num_seqs].copy_from_slice(&staged_top_p);
            plan.top_k_mut()?[..num_seqs].copy_from_slice(&staged_top_k);
            plan.rng_seeds_mut()?[..num_seqs].copy_from_slice(&staged_seeds);
            plan.presence_penalties_mut()?[..num_seqs].copy_from_slice(&staged_pres_pen);
            plan.frequency_penalties_mut()?[..num_seqs].copy_from_slice(&staged_freq_pen);
            plan.penalty_reset_mask_mut()?[..num_seqs].fill(0);
            plan.logit_mask_row_flags_mut()?[..num_seqs].copy_from_slice(&staged_mask_flags);
            if has_recurrent_pool {
                plan.compressor_slot_ids_mut()?[..num_seqs].fill(-1);
                plan.replay_mask_mut()?[..token_cursor].fill(0xFF);
            }
            plan.sample_row_indices_mut()?[..num_sample_rows].copy_from_slice(&staged_sample_rows);
            plan.query_start_loc_mut()?[..num_seqs].copy_from_slice(&staged_qsl);
        }

        let mut prefill_seqs_staged = 0usize;

        // Pass 2 (Region 2 / 0): Stage partial-prefill continuations (`first_pos > 0`).
        let partial_indices = ordered_partial_prefill_indices(active, self.prefill_policy, now);
        for active_idx in partial_indices {
            if token_cursor >= step_budget {
                break;
            }
            let dp_r = (active[active_idx].slot_lease.id() as usize) % dp_width;
            let seq_budget = (step_budget - token_cursor)
                .min(per_dp_step_tokens.saturating_sub(dp_tokens[dp_r]));
            let prompt_len = active[active_idx].prompt_tokens.len();
            let prefilled = active[active_idx].prefilled_tokens;
            let Some((chunk_start, chunk_end)) = prefill_chunk_range_aligned(
                prompt_len,
                prefilled,
                seq_budget,
                max_prefill_chunk,
                self.prefill_chunk_align,
            ) else {
                continue;
            };
            let needed_pages = chunk_end.div_ceil(page_block_tokens);
            let extra_pages = needed_pages.saturating_sub(active[active_idx].page_ids.len());
            if extra_pages > self.reclaimable_kv_pages() {
                continue;
            }
            let seq = &mut active[active_idx];
            if seq.multimodal.is_some() {
                any_multimodal = true;
            }
            let sample_row_index = (chunk_end == prompt_len).then(|| {
                let row = num_sample_rows;
                num_sample_rows += 1;
                row
            });
            if sample_row_index.is_some() {
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
            }
            if self.stage_prefill_row(
                step_id,
                seq,
                num_seqs,
                token_cursor,
                chunk_start..chunk_end,
                sample_row_index,
            )? {
                any_logit_mask = true;
                any_sampling = true;
            }
            let staged_len = chunk_end - chunk_start;
            token_cursor += staged_len;
            dp_tokens[dp_r] += staged_len;
            num_seqs += 1;
            prefill_seqs_staged += 1;
        }

        // Pass 3 (Region 3 / 1): Admit new waiting requests.
        while active.len() < max_seqs && token_cursor < step_budget {
            let avail_by_dp = self.slot_pool.available_by_dp(dp_width);
            let max_dp_rem = (0..dp_width)
                .filter(|&d| avail_by_dp[d] > 0)
                .map(|d| per_dp_step_tokens.saturating_sub(dp_tokens[d]))
                .max()
                .unwrap_or(0);
            let remaining_budget = (step_budget - token_cursor).min(max_dp_rem);
            if remaining_budget == 0 {
                break;
            }
            let Some(sel) = select_next_waiting_candidate(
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
                Some((remaining_budget, max_prefill_chunk, num_seqs)),
            ) else {
                break;
            };
            let prompt_len = waiting_permitted[sel.index].prompt_tokens.len();
            if waiting_permitted[sel.index].multimodal.is_some() {
                break;
            }
            if prompt_len == 0 {
                return Err(EngineError::Protocol(
                    "prompt length must be positive".to_owned(),
                ));
            }
            let chunk_align = self.prefill_chunk_align;
            let rem_global = step_budget - token_cursor;
            let Some((best_start, best_end)) = prefill_chunk_range_aligned(
                prompt_len,
                sel.cached_tokens,
                remaining_budget,
                max_prefill_chunk,
                chunk_align,
            ) else {
                break;
            };
            let _ = best_start;
            if spec_active && prefill_seqs_staged > 0 && best_end < prompt_len {
                break;
            }
            let Some(slot_lease) = self.slot_pool.allocate_with_dp_filter(dp_width, |d| {
                let dp_rem = rem_global.min(per_dp_step_tokens.saturating_sub(dp_tokens[d]));
                let Some((_, c_end)) = prefill_chunk_range_aligned(
                    prompt_len,
                    sel.cached_tokens,
                    dp_rem,
                    max_prefill_chunk,
                    chunk_align,
                ) else {
                    return false;
                };
                !(spec_active && prefill_seqs_staged > 0 && c_end < prompt_len)
            }) else {
                break;
            };
            let slot_id = slot_lease.id() as usize;
            let dp_r = slot_id % dp_width;
            let dp_budget = rem_global.min(per_dp_step_tokens.saturating_sub(dp_tokens[dp_r]));
            let Some((chunk_start, chunk_end)) = prefill_chunk_range_aligned(
                prompt_len,
                sel.cached_tokens,
                dp_budget,
                max_prefill_chunk,
                chunk_align,
            ) else {
                break;
            };
            let req = waiting_permitted.remove(sel.index).ok_or_else(|| {
                EngineError::Protocol("waiting queue unexpectedly empty".to_owned())
            })?;
            let mut seq = admit_request_into_sequence(
                req,
                slot_lease,
                sel.demand_pages,
                max_pages_per_seq,
                self.prefix_tree.as_mut(),
                self.recurrent_pool.is_some(),
                &mut self.prefix_cache_queries_tokens,
                &mut self.prefix_cache_hits_tokens,
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
            let sample_row_index = (chunk_end == prompt_len).then(|| {
                let row = num_sample_rows;
                num_sample_rows += 1;
                row
            });
            if sample_row_index.is_some() {
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
            }
            if self.stage_prefill_row(
                step_id,
                &mut seq,
                num_seqs,
                token_cursor,
                chunk_start..chunk_end,
                sample_row_index,
            )? {
                any_logit_mask = true;
                any_sampling = true;
            }
            slot_to_active[slot_id] = active.len();
            active.push(seq);
            let staged_len = chunk_end - chunk_start;
            token_cursor += staged_len;
            dp_tokens[dp_r] += staged_len;
            num_seqs += 1;
            prefill_seqs_staged += 1;
        }

        if num_seqs == 0 {
            return Err(EngineError::Protocol(
                "mixed step scheduled zero sequences (KV pool or slots exhausted)".to_owned(),
            ));
        }

        let candidate_decode = prefill_seqs_staged == 0 && decode_active_count == num_seqs;
        let bucket = if candidate_decode && !any_spec_drafts {
            select_graph_bucket(num_seqs as u32, &DECODE_GRAPH_BUCKETS)
        } else {
            0
        };
        let is_pure_decode_fallback = candidate_decode && (bucket > 0 || any_spec_drafts);
        let mut flags = if is_pure_decode_fallback && !any_spec_drafts {
            STEP_FLAG_DECODE_ONLY
        } else {
            0
        };
        if any_sampling {
            flags |= STEP_FLAG_SAMPLING;
        }
        if any_penalty {
            flags |= STEP_FLAG_PENALTY;
        }
        if any_logit_mask {
            flags |= STEP_FLAG_LOGIT_MASK;
        }
        if any_multimodal {
            flags |= STEP_FLAG_MULTIMODAL;
        }

        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        plan.query_start_loc_mut()?[num_seqs] = token_cursor as i32;
        sync_dirty_page_table_rows(
            &mut plan,
            step_id,
            max_pages_per_seq,
            &self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        let mixed_spec_bypassed = self
            .speculative
            .is_batch_bypassed(active.len().saturating_add(waiting_permitted.len()));
        let mixed_is_dspark_verify = self.speculative.method.is_neural()
            && !any_logit_mask
            && !any_non_greedy_mix
            && !mixed_spec_bypassed;
        if self.speculative.method == SpeculativeMethod::Dspark && !mixed_is_dspark_verify {
            for seq in active.iter_mut() {
                seq.dspark_ctx_valid = false;
                seq.pending_draft_tokens.clear();
            }
        }
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: StepOpcode::NormalStep as u32,
            num_seqs: num_seqs as u32,
            num_encoder_tokens: token_cursor as u32,
            encoder_graph_bucket: bucket,
            num_decoder_rows: token_cursor as u32,
            decoder_graph_bucket: bucket,
            num_sample_rows: num_sample_rows as u32,
            is_dspark_verify: u32::from(mixed_is_dspark_verify),
            flags,
            _reserved: [0; 3],
        };

        if is_pure_decode_fallback {
            Ok(MixedStepOutcome::PureDecodeFallback)
        } else {
            let had_chunk = continued_chunk
                || active
                    .iter()
                    .any(|seq| seq.prefilled_tokens < seq.prompt_tokens.len());
            Ok(MixedStepOutcome::MixedOrPrefill {
                had_decodes: decode_active_count > 0,
                had_chunk,
            })
        }
    }

    fn stage_prefill_row(
        &mut self,
        step_id: u64,
        seq: &mut ActiveSequence,
        seq_batch_pos: usize,
        token_cursor: usize,
        chunk: std::ops::Range<usize>,
        sample_row_index: Option<usize>,
    ) -> Result<bool> {
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let chunk_start = chunk.start;
        let chunk_end = chunk.end;
        let max_req_len = seq.prompt_tokens.len() + seq.target_output_len;
        let max_ctx_tokens = max_pages_per_seq * page_block_tokens;
        // Reserve MTP lookahead KV pages on the final prefill chunk so speculative draft steps
        // crossing a 16-token page boundary (e.g. 511 -> 512..513) never alias `dummy_page`.
        let prefill_target_len = if sample_row_index.is_some() && self.speculative.enabled() {
            (chunk_end + self.speculative.num_speculative_tokens)
                .min(max_req_len)
                .min(max_ctx_tokens)
        } else {
            chunk_end
        };
        seq.ensure_kv_pages_with_cache(
            prefill_target_len,
            page_block_tokens,
            max_pages_per_seq,
            &self.kv_pool,
            self.prefix_tree.as_mut(),
            &mut self.prefix_cache_evictions_pages,
            Some(&mut self.ledger),
            &mut self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        touch_seq_swa_window(
            self.prefix_tree.as_ref(),
            &seq.page_ids,
            chunk_start,
            chunk_end.saturating_sub(1),
            page_block_tokens,
        );
        let chunk_len = chunk_end - chunk_start;
        let slot_i32 = seq.slot_lease.id() as i32;
        let lookback = seq.lookback_window(chunk_start);

        let has_recurrent_pool = self.recurrent_pool.is_some();
        let restore_id = if has_recurrent_pool
            && chunk_start == seq.cached_prefix_tokens
            && seq.restore_checkpoint_id >= 0
        {
            let id = seq.restore_checkpoint_id;
            seq.restore_checkpoint_id = -1;
            id
        } else {
            -1
        };
        let _ = self
            .ledger
            .validate_restore_slot(restore_id)
            .map_err(ledger_err)?;

        let mut checkpoint_rows: Vec<(usize, u8)> = Vec::new();
        if let (Some(recurrent_pool), Some(node_tokens)) = (
            self.recurrent_pool.as_ref(),
            self.prefix_tree.as_ref().map(|t| t.block_tokens() as usize),
        ) && !seq.checkpoint_alloc_stopped
        {
            let mut end_tokens = (chunk_start / node_tokens + 1) * node_tokens;
            while end_tokens <= chunk_end {
                if recurrent_pool.available() == 0
                    && let Some(tree) = self.prefix_tree.as_mut()
                {
                    while recurrent_pool.available() == 0 {
                        if tree.reclaim_internal_aux_leases(1) > 0 {
                            continue;
                        }
                        let victims = tree.evict_lru_victims(1);
                        if victims.is_empty() {
                            break;
                        }
                        for victim in &victims {
                            for &pid in victim.lease.ids() {
                                self.ledger.release_shared_ref(pid).map_err(ledger_err)?;
                            }
                        }
                        self.prefix_cache_evictions_pages +=
                            (victims.len() * tree.pages_per_node()) as u64;
                        drop(victims);
                    }
                }
                let Some(ckpt_lease) = recurrent_pool.allocate(1) else {
                    seq.checkpoint_alloc_stopped = true;
                    break;
                };
                let ckpt_id = ckpt_lease.ids()[0];
                if !(0..255).contains(&ckpt_id) {
                    return Err(EngineError::Protocol(format!(
                        "recurrent checkpoint slot {ckpt_id} outside valid uint8 range 0..255"
                    )));
                }
                let rel_row = (end_tokens - 1) - chunk_start;
                checkpoint_rows.push((rel_row, ckpt_id as u8));
                seq.pending_checkpoints.push((end_tokens, ckpt_lease));
                end_tokens += node_tokens;
            }
        }

        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        plan.token_ids_mut()?[token_cursor..token_cursor + chunk_len]
            .copy_from_slice(&seq.prompt_tokens[chunk_start..chunk_end]);
        {
            let positions = &mut plan.positions_mut()?[token_cursor..token_cursor + chunk_len];
            for (offset, dst) in positions.iter_mut().enumerate() {
                *dst = (chunk_start + offset) as i32;
            }
        }
        plan.req_slot_ids_mut()?[token_cursor..token_cursor + chunk_len].fill(slot_i32);
        plan.engram_prev_window_mut()?[seq_batch_pos * 3..seq_batch_pos * 3 + 3]
            .copy_from_slice(&lookback);
        plan.query_start_loc_mut()?[seq_batch_pos] = token_cursor as i32;
        plan.seq_lens_mut()?[seq_batch_pos] = chunk_end as i32;
        if has_recurrent_pool {
            plan.compressor_slot_ids_mut()?[seq_batch_pos] = restore_id;
            let replay_slice = &mut plan.replay_mask_mut()?[token_cursor..token_cursor + chunk_len];
            replay_slice.fill(0xFF);
            for (rel_row, ckpt_u8) in checkpoint_rows {
                replay_slice[rel_row] = ckpt_u8;
            }
        }
        let mut row_has_logit_mask = false;
        if let Some(sample_row) = sample_row_index {
            plan.sample_row_indices_mut()?[sample_row] = (token_cursor + chunk_len - 1) as i32;
            if sample_row < plan.temperatures_mut()?.len() {
                plan.temperatures_mut()?[sample_row] = seq.sampling.temperature;
                plan.top_p_mut()?[sample_row] = seq.sampling.top_p;
                plan.top_k_mut()?[sample_row] = seq.sampling.top_k;
                plan.rng_seeds_mut()?[sample_row] = seq.sampling.step_seed(0);
                plan.presence_penalties_mut()?[sample_row] = seq.sampling.presence_penalty;
                plan.frequency_penalties_mut()?[sample_row] = seq.sampling.frequency_penalty;
                plan.penalty_reset_mask_mut()?[sample_row] = 1;
                if let Some(constraint) = seq.constraint.as_ref() {
                    let base = sample_row * LOGIT_MASK_WORDS;
                    let bits = &mut plan.logit_mask_bits_mut()?[base..base + LOGIT_MASK_WORDS];
                    row_has_logit_mask = constraint.fill_allowed_mask(bits);
                }
                plan.logit_mask_row_flags_mut()?[sample_row] = u8::from(row_has_logit_mask);
            }
        }
        seq.prefilled_tokens = chunk_end;
        seq.current_seq_len = chunk_end;
        Ok(row_has_logit_mask)
    }

    fn stage_speculative_decode_step(
        &mut self,
        step_id: u64,
        active: &mut [ActiveSequence],
        page_block_tokens: usize,
        max_pages_per_seq: usize,
    ) -> Result<()> {
        let decode_count = active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .count();
        let num_spec_tokens = self.speculative.effective_num_tokens(decode_count);
        let mut num_seqs = 0usize;
        let mut total_tokens = 0usize;

        // Pass 1: reserve lookahead KV pages and update SWA LRU without heap allocations.
        for seq in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            let start_pos = seq.current_seq_len;
            let remaining = seq
                .target_output_len
                .saturating_sub(seq.generated_tokens.len());
            let k_eff = seq
                .pending_draft_tokens
                .len()
                .min(num_spec_tokens)
                .min(remaining.saturating_sub(1));
            let row_count = k_eff + 1;
            let target_len = start_pos + row_count;
            let max_req_len = seq.prompt_tokens.len() + seq.target_output_len;
            let lookahead_len = (target_len + num_spec_tokens).min(max_req_len);
            seq.ensure_kv_pages_with_cache(
                lookahead_len,
                page_block_tokens,
                max_pages_per_seq,
                &self.kv_pool,
                self.prefix_tree.as_mut(),
                &mut self.prefix_cache_evictions_pages,
                Some(&mut self.ledger),
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
            touch_seq_swa_window(
                self.prefix_tree.as_ref(),
                &seq.page_ids,
                start_pos,
                target_len.saturating_sub(1),
                page_block_tokens,
            );
            total_tokens += row_count;
            num_seqs += 1;
        }

        if num_seqs == 0 {
            return Err(EngineError::Protocol(
                "speculative decode scheduled zero prompt-complete sequences".to_owned(),
            ));
        }

        // Pass 2: stage directly into SHM plan buffers (zero per-step Vec allocations).
        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        {
            let token_ids = plan.token_ids_mut()?;
            let mut cursor = 0usize;
            for seq in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            {
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let k_eff = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1));
                token_ids[cursor] = seq.last_token;
                cursor += 1;
                token_ids[cursor..cursor + k_eff]
                    .copy_from_slice(&seq.pending_draft_tokens[..k_eff]);
                cursor += k_eff;
            }
        }
        {
            let positions = plan.positions_mut()?;
            let mut cursor = 0usize;
            for seq in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            {
                let start_pos = seq.current_seq_len;
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let row_count = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1))
                    + 1;
                for row in 0..row_count {
                    positions[cursor + row] = (start_pos + row) as i32;
                }
                cursor += row_count;
            }
        }
        {
            let req_slots = plan.req_slot_ids_mut()?;
            let mut cursor = 0usize;
            for seq in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            {
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let row_count = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1))
                    + 1;
                req_slots[cursor..cursor + row_count].fill(seq.slot_lease.id() as i32);
                cursor += row_count;
            }
        }
        {
            let engram_prev = plan.engram_prev_window_mut()?;
            for (seq_idx, seq) in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                .enumerate()
            {
                let lookback = seq.lookback_window(seq.current_seq_len);
                engram_prev[seq_idx * 3..seq_idx * 3 + 3].copy_from_slice(&lookback);
            }
        }
        {
            let seq_lens = plan.seq_lens_mut()?;
            for (seq_idx, seq) in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                .enumerate()
            {
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let row_count = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1))
                    + 1;
                seq_lens[seq_idx] = (seq.current_seq_len + row_count) as i32;
            }
        }
        {
            let query_start_loc = plan.query_start_loc_mut()?;
            query_start_loc[0] = 0;
            let mut cursor = 0usize;
            for (seq_idx, seq) in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                .enumerate()
            {
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let row_count = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1))
                    + 1;
                cursor += row_count;
                query_start_loc[seq_idx + 1] = cursor as i32;
            }
        }
        {
            let sample_rows = plan.sample_row_indices_mut()?;
            for (row, dst) in sample_rows[..total_tokens].iter_mut().enumerate() {
                *dst = row as i32;
            }
        }
        if self.recurrent_pool.is_some() {
            plan.compressor_slot_ids_mut()?[..num_seqs].fill(-1);
            plan.replay_mask_mut()?[..total_tokens].fill(0xFF);
        }
        let any_sampling = active.iter().any(|seq| {
            seq.prefilled_tokens == seq.prompt_tokens.len() && seq.sampling.needs_sampler()
        });
        if any_sampling {
            {
                let temps = plan.temperatures_mut()?;
                for (seq_idx, seq) in active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .enumerate()
                {
                    temps[seq_idx] = seq.sampling.temperature;
                }
            }
            {
                let top_p = plan.top_p_mut()?;
                for (seq_idx, seq) in active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .enumerate()
                {
                    top_p[seq_idx] = seq.sampling.top_p;
                }
            }
            {
                let top_k = plan.top_k_mut()?;
                for (seq_idx, seq) in active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .enumerate()
                {
                    top_k[seq_idx] = seq.sampling.top_k;
                }
            }
            {
                let seeds = plan.rng_seeds_mut()?;
                for (seq_idx, seq) in active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .enumerate()
                {
                    let step_idx =
                        seq.current_seq_len.saturating_sub(seq.prompt_tokens.len()) as u64 + 1;
                    seeds[seq_idx] = seq.sampling.step_seed(step_idx);
                }
            }
        }
        sync_dirty_page_table_rows(
            &mut plan,
            step_id,
            max_pages_per_seq,
            &self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: StepOpcode::NormalStep as u32,
            num_seqs: num_seqs as u32,
            num_encoder_tokens: total_tokens as u32,
            encoder_graph_bucket: 0,
            num_decoder_rows: total_tokens as u32,
            decoder_graph_bucket: 0,
            num_sample_rows: total_tokens as u32,
            is_dspark_verify: 1,
            flags: if any_sampling { STEP_FLAG_SAMPLING } else { 0 },
            _reserved: [0; 3],
        };
        for seq in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            let start_pos = seq.current_seq_len;
            let remaining = seq
                .target_output_len
                .saturating_sub(seq.generated_tokens.len());
            let k_eff = seq
                .pending_draft_tokens
                .len()
                .min(num_spec_tokens)
                .min(remaining.saturating_sub(1));
            seq.staged_verify = Some((start_pos, k_eff));
            seq.current_seq_len = start_pos + k_eff + 1;
        }
        Ok(())
    }

    fn stage_decode_step(
        &mut self,
        step_id: u64,
        active: &mut [ActiveSequence],
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        commit_tokens_immediately: bool,
    ) -> Result<()> {
        let decode_count = active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .count();
        let spec_bypassed = self.speculative.is_batch_bypassed(decode_count);
        let any_constraint = active
            .iter()
            .any(|seq| seq.prefilled_tokens == seq.prompt_tokens.len() && seq.constraint.is_some());
        let any_sampling = any_constraint
            || active.iter().any(|seq| {
                seq.prefilled_tokens == seq.prompt_tokens.len() && seq.sampling.needs_sampler()
            });
        let any_penalty = active.iter().any(|seq| {
            seq.prefilled_tokens == seq.prompt_tokens.len() && seq.sampling.has_penalty()
        });
        let allow_spec_with_sampling =
            self.speculative.allow_stochastic_verify && !any_constraint && !any_penalty;
        let all_dspark_ctx_valid = self.speculative.method != SpeculativeMethod::Dspark
            || active
                .iter()
                .all(|seq| seq.prefilled_tokens != seq.prompt_tokens.len() || seq.dspark_ctx_valid);
        let has_drafts = !spec_bypassed
            && all_dspark_ctx_valid
            && (!any_sampling || allow_spec_with_sampling)
            && active.iter().any(|seq| {
                seq.prefilled_tokens == seq.prompt_tokens.len()
                    && !seq.pending_draft_tokens.is_empty()
                    && seq.generated_tokens.len() + 1 < seq.target_output_len
            });
        if self.speculative.enabled() && !spec_bypassed {
            if !commit_tokens_immediately {
                return Err(EngineError::Protocol(
                    "speculative decode cannot be pre-staged before drafts are harvested"
                        .to_owned(),
                ));
            }
            if has_drafts {
                return self.stage_speculative_decode_step(
                    step_id,
                    active,
                    page_block_tokens,
                    max_pages_per_seq,
                );
            }
        }
        if self.speculative.method == SpeculativeMethod::Dspark {
            for seq in active
                .iter_mut()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            {
                seq.dspark_ctx_valid = false;
                seq.pending_draft_tokens.clear();
            }
        }
        let num_seqs = decode_count;
        if num_seqs == 0 {
            return Err(EngineError::Protocol(
                "decode step scheduled zero prompt-complete sequences".to_owned(),
            ));
        }

        let bucket = select_graph_bucket(num_seqs as u32, &DECODE_GRAPH_BUCKETS);
        if bucket == 0 {
            return Err(EngineError::Protocol(format!(
                "decode batch size {num_seqs} exceeds max decode CUDA Graph bucket ({MAX_DECODE_GRAPH_SEQS})"
            )));
        }

        for seq in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            let next_seq_len = seq.current_seq_len + 1;
            seq.ensure_kv_pages_with_cache(
                next_seq_len,
                page_block_tokens,
                max_pages_per_seq,
                &self.kv_pool,
                self.prefix_tree.as_mut(),
                &mut self.prefix_cache_evictions_pages,
                Some(&mut self.ledger),
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
        }

        let staged = &mut self.decode_scratch;
        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        let mut any_logit_mask = false;
        for (row_idx, seq) in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .enumerate()
        {
            let start_pos = seq.current_seq_len;
            touch_seq_swa_window(
                self.prefix_tree.as_ref(),
                &seq.page_ids,
                start_pos,
                start_pos,
                page_block_tokens,
            );
            let lookback = seq.lookback_window(start_pos);
            let pos = start_pos as i32;
            let next_len = pos + 1;
            if commit_tokens_immediately {
                staged.tokens[row_idx] = seq.last_token;
                seq.current_seq_len = next_len as usize;
            }
            staged.positions[row_idx] = pos;
            staged.slots[row_idx] = seq.slot_lease.id() as i32;
            staged.lookbacks[row_idx * 3..row_idx * 3 + 3].copy_from_slice(&lookback);
            staged.seq_lens[row_idx] = next_len;
            if any_sampling {
                let step_idx = start_pos.saturating_sub(seq.prompt_tokens.len()) as u64 + 1;
                staged.temps[row_idx] = seq.sampling.temperature;
                staged.top_p[row_idx] = seq.sampling.top_p;
                staged.top_k[row_idx] = seq.sampling.top_k;
                staged.seeds[row_idx] = seq.sampling.step_seed(step_idx);
                if any_penalty {
                    staged.pres_pen[row_idx] = seq.sampling.presence_penalty;
                    staged.freq_pen[row_idx] = seq.sampling.frequency_penalty;
                }
            }
            if any_constraint {
                let mut row_masked = 0u8;
                if let Some(constraint) = seq.constraint.as_ref()
                    && stage_decode_mask(
                        &mut plan,
                        row_idx,
                        constraint.as_ref(),
                        &mut self.decode_mask_scratch,
                    )?
                {
                    row_masked = 1;
                    any_logit_mask = true;
                }
                staged.mask_flags[row_idx] = row_masked;
            }
        }
        if commit_tokens_immediately {
            plan.token_ids_mut()?[..num_seqs].copy_from_slice(&staged.tokens[..num_seqs]);
        }
        plan.positions_mut()?[..num_seqs].copy_from_slice(&staged.positions[..num_seqs]);
        plan.req_slot_ids_mut()?[..num_seqs].copy_from_slice(&staged.slots[..num_seqs]);
        plan.engram_prev_window_mut()?[..num_seqs * 3]
            .copy_from_slice(&staged.lookbacks[..num_seqs * 3]);
        plan.seq_lens_mut()?[..num_seqs].copy_from_slice(&staged.seq_lens[..num_seqs]);
        if any_sampling {
            plan.temperatures_mut()?[..num_seqs].copy_from_slice(&staged.temps[..num_seqs]);
            plan.top_p_mut()?[..num_seqs].copy_from_slice(&staged.top_p[..num_seqs]);
            plan.top_k_mut()?[..num_seqs].copy_from_slice(&staged.top_k[..num_seqs]);
            plan.rng_seeds_mut()?[..num_seqs].copy_from_slice(&staged.seeds[..num_seqs]);
            if any_penalty {
                plan.presence_penalties_mut()?[..num_seqs]
                    .copy_from_slice(&staged.pres_pen[..num_seqs]);
                plan.frequency_penalties_mut()?[..num_seqs]
                    .copy_from_slice(&staged.freq_pen[..num_seqs]);
                plan.penalty_reset_mask_mut()?[..num_seqs].fill(0);
            }
            if any_logit_mask {
                plan.logit_mask_row_flags_mut()?[..num_seqs]
                    .copy_from_slice(&staged.mask_flags[..num_seqs]);
            }
        }
        {
            let sample_rows = plan.sample_row_indices_mut()?;
            for (row, dst) in sample_rows[..num_seqs].iter_mut().enumerate() {
                *dst = row as i32;
            }
        }
        {
            let qsl = plan.query_start_loc_mut()?;
            for (row, dst) in qsl[..num_seqs].iter_mut().enumerate() {
                *dst = row as i32;
            }
            qsl[num_seqs] = num_seqs as i32;
        }
        sync_dirty_page_table_rows(
            &mut plan,
            step_id,
            max_pages_per_seq,
            &self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        let mut flags = STEP_FLAG_DECODE_ONLY;
        if any_sampling {
            flags |= STEP_FLAG_SAMPLING;
        }
        if any_penalty {
            flags |= STEP_FLAG_PENALTY;
        }
        if any_logit_mask {
            flags |= STEP_FLAG_LOGIT_MASK;
        }
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: StepOpcode::NormalStep as u32,
            num_seqs: num_seqs as u32,
            num_encoder_tokens: num_seqs as u32,
            encoder_graph_bucket: bucket,
            num_decoder_rows: num_seqs as u32,
            decoder_graph_bucket: bucket,
            num_sample_rows: num_seqs as u32,
            is_dspark_verify: 0,
            flags,
            _reserved: [0; 3],
        };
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

fn touch_seq_swa_window(
    tree: Option<&PrefixTree>,
    page_ids: &[i32],
    pos_min: usize,
    pos_max: usize,
    page_block_tokens: usize,
) {
    let Some(tree) = tree else {
        return;
    };
    if page_ids.is_empty() || page_block_tokens == 0 {
        return;
    }
    let p_lo = pos_min.saturating_sub(127) / page_block_tokens;
    let p_hi = (pos_max / page_block_tokens).min(page_ids.len() - 1);
    if p_lo <= p_hi {
        tree.touch_swa_pages(&page_ids[p_lo..=p_hi]);
    }
}

#[inline]
fn effective_prefill_chunk_cap(
    decode_active_count: usize,
    pending_prefill_seqs: usize,
    max_prefill_chunk: usize,
    max_step_tokens: usize,
) -> usize {
    if decode_active_count == 0 && pending_prefill_seqs <= 1 && max_prefill_chunk >= 2048 {
        max_prefill_chunk.max(max_step_tokens)
    } else {
        max_prefill_chunk
    }
}

fn prefill_chunk_range_aligned(
    prompt_len: usize,
    prefilled_tokens: usize,
    token_budget: usize,
    max_prefill_chunk: usize,
    align: usize,
) -> Option<(usize, usize)> {
    if prefilled_tokens >= prompt_len || token_budget == 0 || max_prefill_chunk == 0 {
        return None;
    }
    let chunk_len = (prompt_len - prefilled_tokens)
        .min(token_budget)
        .min(max_prefill_chunk);
    let raw_end = prefilled_tokens + chunk_len;
    if raw_end == prompt_len || align <= 1 {
        return Some((prefilled_tokens, raw_end));
    }
    // Keep non-final chunk boundaries aligned to `align` (e.g. 4 tokens for DeepSeek-V4.1
    // `kpool` `compress_ratio == 4`) so intermediate mixed-step chunks never split a pool group.
    let aligned_end = (raw_end / align) * align;
    (aligned_end > prefilled_tokens).then_some((prefilled_tokens, aligned_end))
}

#[cfg(test)]
fn prefill_chunk_range(
    prompt_len: usize,
    prefilled_tokens: usize,
    token_budget: usize,
    max_prefill_chunk: usize,
) -> Option<(usize, usize)> {
    prefill_chunk_range_aligned(
        prompt_len,
        prefilled_tokens,
        token_budget,
        max_prefill_chunk,
        1,
    )
}

fn first_token_latency_us(
    permit_time: Instant,
    submit_time: Instant,
    first_token_time: Instant,
) -> (u64, u64) {
    (
        first_token_time.duration_since(permit_time).as_micros() as u64,
        first_token_time.duration_since(submit_time).as_micros() as u64,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "evolith#60 AN-5a: bundle context handle"
)]
fn should_schedule_prefill(
    decode_active_count: usize,
    total_active_count: usize,
    has_partial_prefill: bool,
    max_seqs: usize,
    max_step_tokens: usize,
    max_prefill_chunk: usize,
    waiting_permitted: &VecDeque<PendingRequest>,
    consecutive_prefills: usize,
    max_consecutive_prefills: usize,
    max_prefill_coalesce_wait_ms: u64,
) -> bool {
    if (total_active_count >= max_seqs || waiting_permitted.is_empty()) && !has_partial_prefill {
        return false;
    }
    if decode_active_count > 0
        && max_consecutive_prefills > 0
        && consecutive_prefills >= max_consecutive_prefills
    {
        return false;
    }
    if has_partial_prefill || decode_active_count == 0 {
        return true;
    }
    let first_len = waiting_permitted.front().map_or(1, |req| {
        req.prompt_tokens
            .len()
            .min(max_prefill_chunk)
            .min(max_step_tokens)
            .max(1)
    });
    let full_prefill_batch = (max_step_tokens / first_len).max(1);
    let free_slots = max_seqs - total_active_count;
    if waiting_permitted.len() >= full_prefill_batch.min(free_slots) {
        return true;
    }
    waiting_permitted.front().is_some_and(|req| {
        req.permit_time.elapsed().as_millis() >= u128::from(max_prefill_coalesce_wait_ms)
    })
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
    EngineState, EventSink, LoopEvent, LoopFinishReason, MockScript, OnlineConfig, OnlineMetrics,
    ServeLoopHandle, StepLogprob, StepRooflineSample, StepTopLogprob, SubmitError, SubmitRequest,
    TPOT_BUCKET_BOUNDS_SECS, TTFT_BUCKET_BOUNDS_SECS, compute_step_logprob,
    spawn as spawn_serve_loop, spawn_mock, spawn_with_state as spawn_serve_loop_with_state,
};
