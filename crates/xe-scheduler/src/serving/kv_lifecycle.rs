// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! KV page allocation/eviction, APC promotion, Host DRAM tier, and Shared L2 KV lifecycle.

use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use xe_kv::{
    BlockLease, BlockPool, CacheGroupKind, DramPrefixCache, DramTierConfig, DramTierStats,
    KvCacheEvent, KvMedium, KvTransferOp, LedgerCounts, PrefixLease, PrefixTree, QuarantineReason,
    SharedL2Config, SharedL2Stats, XeLedger, chained_block_hashes, shared_l2_key_hex,
};
use xe_wire::{
    KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_H2D, KV_TRANSFER_DIR_L2_PULL, KV_TRANSFER_DIR_L2_PUT,
    MM_MANIFEST_PATH_BYTES, StepHeader, StepOpcode,
};

use super::{
    ActiveSequence, DirtyPtSlots, PendingRequest, ServingEngine, ShadowPageTableHandle,
    mark_dirty_pt_range, peek_request_admission_with_mode, preempt_active_sequence_for_recompute,
    select_next_waiting_candidate, select_preemption_victim, step_extra_kv_pages_needed,
};
use crate::coordinator::{EngineError, Result, SpeculativeMethod};

pub(super) fn ledger_err(err: xe_kv::LedgerViolation) -> EngineError {
    EngineError::Protocol(format!("XeLedger safety violation: {err}"))
}

pub(super) fn allocate_kv_pages_with_eviction(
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

pub(super) fn rewind_rejected_suffix_pages(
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

/// Promote newly completed full prompt prefix nodes of `active` into `prefix_tree`.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "evolith#60 AN-5a: bundle context handle"
)]
pub(super) fn promote_completed_prefixes_in_batch(
    active: &mut [ActiveSequence],
    prefix_tree: Option<&mut PrefixTree>,
    has_recurrent_pool: bool,
    hold_incomplete_tail_token: bool,
    pages_per_node: usize,
    max_pages_per_seq: usize,
    ledger: Option<&mut XeLedger>,
    shadow_page_table: &mut [i32],
    dirty_pt_slots: &mut DirtyPtSlots,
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
pub(super) fn promote_completed_prefixes_in_batch_with_l2(
    active: &mut [ActiveSequence],
    mut prefix_tree: Option<&mut PrefixTree>,
    has_recurrent_pool: bool,
    hold_incomplete_tail_token: bool,
    pages_per_node: usize,
    max_pages_per_seq: usize,
    mut ledger: Option<&mut XeLedger>,
    shadow_page_table: &mut [i32],
    dirty_pt_slots: &mut DirtyPtSlots,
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
            mark_dirty_pt_range(dirty_pt_slots, slot_id, 0, canonical_pages.len());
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

impl ServingEngine {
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

    /// Ensure enough KV pages (free + evictable APC) exist for the next step across `active`
    /// (both active decodes and in-progress partial prefills). When optimistic KV admission causes
    /// running sequences to outgrow physical KV capacity, preempts LIFO victim sequence(s) back to
    /// the front of `waiting` for seamless recomputation and returns the number of preempted
    /// sequences.
    pub(super) fn reclaim_kv_for_decode_step(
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

    pub(super) fn record_shared_l2_published(&mut self, hash: [u8; 32]) {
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

    pub(super) fn write_shared_l2_manifest(
        &self,
        tag: &str,
        step_id: u64,
        payload: &str,
    ) -> Result<String> {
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

    pub(super) fn execute_shared_l2_transfer(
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

    pub(super) fn publish_shared_l2_blocks(
        &mut self,
        newly_promoted: &[(i32, [u8; 32])],
    ) -> Result<()> {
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

    pub(super) fn pull_shared_l2_prefix_into_hbm(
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

    /// Publish and await one or more [`StepOpcode::KvTransfer`] micro-steps across all workers.
    pub(super) fn execute_kv_transfer(&mut self, ops: &[KvTransferOp]) -> Result<()> {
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
    pub(super) fn prepare_hbm_for_pages(&mut self, needed_pages: usize) -> Result<()> {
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
    pub(super) fn reload_dram_prefix_into_hbm(&mut self, prompt_tokens: &[i32]) -> Result<usize> {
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
    pub(super) fn prepare_dram_tier_for_step(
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

    pub(super) fn promote_completed_prefixes(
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
}
