// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Request slot RAII pool and shadow page-table dirty-row tracking.

use std::sync::{Arc, Mutex};

use xe_wire::MAX_DECODE_GRAPH_SEQS;

use crate::coordinator::Result;

pub(super) struct SlotPoolInner {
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

pub(super) const DIRTY_PT_WORDS: usize = (MAX_DECODE_GRAPH_SEQS as usize).div_ceil(128);
pub(super) type DirtyPtMask = [u128; DIRTY_PT_WORDS];

/// Per-buffer dirty row bitmask and inclusive-exclusive `[lo, hi)` column range for the
/// shadow KV page table, avoiding full-row (`32 KiB`) SHM copies on single-page growth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DirtyPtSlots {
    masks: [DirtyPtMask; 2],
    ranges: [[(u32, u32); MAX_DECODE_GRAPH_SEQS as usize]; 2],
}

impl DirtyPtSlots {
    pub(super) const fn empty() -> Self {
        Self {
            masks: [[0; DIRTY_PT_WORDS]; 2],
            ranges: [[(0, 0); MAX_DECODE_GRAPH_SEQS as usize]; 2],
        }
    }

    #[inline]
    pub(super) fn mark_range(&mut self, slot_id: usize, col_lo: usize, col_hi: usize) {
        if col_lo >= col_hi {
            return;
        }
        let word = slot_id >> 7;
        let bit = 1u128 << (slot_id & 127);
        let lo = col_lo as u32;
        let hi = col_hi as u32;
        for buf in 0..2 {
            if (self.masks[buf][word] & bit) == 0 {
                self.masks[buf][word] |= bit;
                self.ranges[buf][slot_id] = (lo, hi);
            } else {
                let (cur_lo, cur_hi) = self.ranges[buf][slot_id];
                self.ranges[buf][slot_id] = (cur_lo.min(lo), cur_hi.max(hi));
            }
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn is_dirty(&self, buf: usize, slot_id: usize) -> bool {
        (self.masks[buf][slot_id >> 7] & (1u128 << (slot_id & 127))) != 0
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn range(&self, buf: usize, slot_id: usize) -> Option<(usize, usize)> {
        self.is_dirty(buf, slot_id).then(|| {
            let (lo, hi) = self.ranges[buf][slot_id];
            (lo as usize, hi as usize)
        })
    }
}

pub(super) const EMPTY_DIRTY_PT_SLOTS: DirtyPtSlots = DirtyPtSlots::empty();

#[inline]
pub(super) fn dirty_pt_mask_is_empty(words: &DirtyPtMask) -> bool {
    words.iter().fold(0u128, |acc, word| acc | word) == 0
}

#[inline]
pub(super) fn mark_dirty_pt_range(
    dirty_pt_slots: &mut DirtyPtSlots,
    slot_id: usize,
    col_lo: usize,
    col_hi: usize,
) {
    dirty_pt_slots.mark_range(slot_id, col_lo, col_hi);
}

/// Controlled mutable handle coupling shadow page-table writes with atomic dirty-range marking.
///
/// Prevents forgetting `mark_dirty_pt_range(...)` after mutating `shadow_page_table` (Issue #60 AN-5a).
pub(crate) struct ShadowPageTableHandle<'a> {
    shadow_page_table: &'a mut [i32],
    dirty_pt_slots: &'a mut DirtyPtSlots,
    page_block_tokens: usize,
    max_pages_per_seq: usize,
    dummy_page: i32,
}

impl<'a> ShadowPageTableHandle<'a> {
    #[inline]
    pub(crate) fn new(
        shadow_page_table: &'a mut [i32],
        dirty_pt_slots: &'a mut DirtyPtSlots,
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
        if from_col >= to_col {
            return;
        }
        let row_base = slot_id * self.max_pages_per_seq;
        self.shadow_page_table[row_base + from_col..row_base + to_col].fill(self.dummy_page);
        mark_dirty_pt_range(self.dirty_pt_slots, slot_id, from_col, to_col);
    }

    #[inline]
    pub(crate) fn clear_row(&mut self, slot_id: usize) {
        self.clear_suffix(slot_id, 0, self.max_pages_per_seq);
    }
}

pub(super) fn sync_dirty_page_table_slice(
    dst_table: &mut [i32],
    step_id: u64,
    max_pages_per_seq: usize,
    shadow_page_table: &[i32],
    dirty_pt_slots: &mut DirtyPtSlots,
) {
    let slot_idx = (step_id & 1) as usize;
    let words = dirty_pt_slots.masks[slot_idx];
    if dirty_pt_mask_is_empty(&words) {
        return;
    }
    for (word_idx, mut mask) in words.into_iter().enumerate() {
        let base_row = word_idx * 128;
        while mask != 0 {
            let row = base_row + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let (raw_lo, raw_hi) = dirty_pt_slots.ranges[slot_idx][row];
            let lo = (raw_lo as usize).min(max_pages_per_seq);
            let hi = (raw_hi as usize).min(max_pages_per_seq);
            if lo < hi {
                let row_base = row * max_pages_per_seq;
                dst_table[row_base + lo..row_base + hi]
                    .copy_from_slice(&shadow_page_table[row_base + lo..row_base + hi]);
            }
            dirty_pt_slots.ranges[slot_idx][row] = (0, 0);
        }
    }
    dirty_pt_slots.masks[slot_idx] = [0; DIRTY_PT_WORDS];
}

pub(super) fn sync_dirty_page_table_rows(
    plan: &mut xe_shm::StepPlanSlotMut<'_>,
    step_id: u64,
    max_pages_per_seq: usize,
    shadow_page_table: &[i32],
    dirty_pt_slots: &mut DirtyPtSlots,
) -> Result<()> {
    let slot_idx = (step_id & 1) as usize;
    if dirty_pt_mask_is_empty(&dirty_pt_slots.masks[slot_idx]) {
        return Ok(());
    }
    let dst_table = plan.global_kv_page_table_mut()?;
    sync_dirty_page_table_slice(
        dst_table,
        step_id,
        max_pages_per_seq,
        shadow_page_table,
        dirty_pt_slots,
    );
    Ok(())
}
