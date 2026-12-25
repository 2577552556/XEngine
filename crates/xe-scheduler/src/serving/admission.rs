// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Request admission, KV demand accounting, preemption, and prefill scheduling policies.

use std::collections::VecDeque;
use std::time::Instant;

use xe_kv::{BlockPool, PrefixTree, XeLedger};

use super::{
    ActiveSequence, DirtyPtSlots, PendingRequest, ShadowPageTableHandle, SlotLease, SlotPool,
    ledger_err, mark_dirty_pt_range,
};
use crate::coordinator::{EngineError, Result};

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

/// Peek prefix-cache reuse and reservation headroom without mutating LRU ticks or pins.
///
/// Returns `(demand_pages, cached_prefix_tokens, extra_demand_pages, reclaimable_after_pin)`.
#[cfg(test)]
pub(super) fn peek_request_admission(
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

pub(super) fn peek_request_admission_with_snapshot(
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

pub(super) fn peek_request_admission_with_mode(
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
pub(super) fn admit_request_into_sequence(
    req: PendingRequest,
    slot_lease: SlotLease,
    demand_pages: usize,
    max_pages_per_seq: usize,
    prefix_tree: Option<&mut PrefixTree>,
    has_recurrent_pool: bool,
    queries_tokens: &mut u64,
    hits_tokens: &mut u64,
    shadow_page_table: &mut [i32],
    dirty_pt_slots: &mut DirtyPtSlots,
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
            mark_dirty_pt_range(dirty_pt_slots, slot_id, 0, page_ids.len());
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
        ngram_index: None,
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
pub(super) fn decode_extra_kv_pages_needed(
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
pub(super) fn step_extra_kv_pages_needed(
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
pub(super) fn select_preemption_victim(active: &[ActiveSequence]) -> Option<usize> {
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
pub(super) fn preempt_active_sequence_for_recompute(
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
pub(super) fn outstanding_reserved_pages(active: &[ActiveSequence]) -> usize {
    active
        .iter()
        .map(|seq| seq.reserved_pages.saturating_sub(seq.page_ids.len()))
        .sum()
}

/// Admit only when the whole request fits next to what earlier admissions were promised,
/// so a running sequence can never run out of KV pages mid-decode.
pub(super) fn kv_demand_fits(
    kv_available: usize,
    outstanding_reserved: usize,
    demand_pages: usize,
) -> bool {
    kv_available.saturating_sub(outstanding_reserved) >= demand_pages
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WaitingSelection {
    pub(super) index: usize,
    pub(super) demand_pages: usize,
    pub(super) cached_tokens: usize,
}

#[inline]
pub(super) fn is_starved(submit_time: Instant, now: Instant, starvation_cap_ms: u64) -> bool {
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

pub(super) fn estimate_prefill_backlog_tokens(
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

pub(super) fn ordered_partial_prefill_indices(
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
pub(super) fn select_next_waiting_candidate(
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
pub(super) fn front_request_admissible_in_pools(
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

pub(super) fn validate_request_kv_demand_with_limits(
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

pub(super) fn touch_seq_swa_window(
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
pub(super) fn effective_prefill_chunk_cap(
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

pub(super) fn prefill_chunk_range_aligned(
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
pub(super) fn prefill_chunk_range(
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

pub(super) fn first_token_latency_us(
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
pub(super) fn should_schedule_prefill(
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
