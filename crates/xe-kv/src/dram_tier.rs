// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Exclusive Host DRAM KV tier with Victim Chain demotion, 10% HBM Loading Area,
//! chained `sha256_cbor` prefix hashing, `O(log N)` two-tier Soft-Pin Shared Root
//! eviction (`EvolvingInfra` mem-v2.6), and L2 KV event emission.

use std::collections::{BTreeSet, HashMap};

use crate::retention::{SharedKvRetentionTable, hash_key_u64, now_unix_ms};
use crate::{
    DEFAULT_SOFT_PIN_MAX_DEPTH_TOKENS, KvCacheEvent, KvCacheEventSink, KvError, KvMedium, kv_hash,
};

/// Default fraction of total HBM KV pages reserved as the DRAM → HBM Loading Area.
pub const DEFAULT_LOADING_AREA_RATIO: f64 = 0.10;

/// Configuration for the Host DRAM KV cache tier and HBM Loading Area.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DramTierConfig {
    /// Total logical KV blocks allocated in pinned Host DRAM (`0` disables DRAM tier).
    pub num_dram_blocks: usize,
    /// Fraction of total HBM KV pages reserved exclusively for DRAM → HBM reloads
    /// (`(0.0, 0.5]`, default `0.10`). Ignored when `num_dram_blocks == 0`.
    pub loading_area_ratio: f64,
    /// Prefix depth threshold (tokens) below which DRAM blocks are soft-pinned so
    /// ephemeral deep leaves are evicted before shared trie roots (`0` = strict LRU).
    pub soft_pin_max_depth_tokens: usize,
    /// Trailing `block_tokens` pages backed off and replayed on SWA-skipped DRAM reloads
    /// (`0` = DRAM stores exact SWA or model has no SWA; `1` = DeepSeek-V4.1 SWA-skip L2).
    pub swa_skip_replay_blocks: usize,
}

impl Default for DramTierConfig {
    fn default() -> Self {
        Self {
            num_dram_blocks: 0,
            loading_area_ratio: DEFAULT_LOADING_AREA_RATIO,
            soft_pin_max_depth_tokens: DEFAULT_SOFT_PIN_MAX_DEPTH_TOKENS,
            swa_skip_replay_blocks: 0,
        }
    }
}

impl DramTierConfig {
    pub fn disabled() -> Self {
        Self::default()
    }

    pub fn enabled(num_dram_blocks: usize, loading_area_ratio: f64) -> Result<Self, KvError> {
        if num_dram_blocks > 0
            && (!loading_area_ratio.is_finite()
                || loading_area_ratio <= 0.0
                || loading_area_ratio > 0.5)
        {
            return Err(KvError::InvalidGeometry(format!(
                "loading_area_ratio={loading_area_ratio} must be in (0.0, 0.5]"
            )));
        }
        Ok(Self {
            num_dram_blocks,
            loading_area_ratio,
            soft_pin_max_depth_tokens: DEFAULT_SOFT_PIN_MAX_DEPTH_TOKENS,
            swa_skip_replay_blocks: 0,
        })
    }

    pub const fn with_soft_pin_max_depth_tokens(mut self, max_depth_tokens: usize) -> Self {
        self.soft_pin_max_depth_tokens = max_depth_tokens;
        self
    }

    pub const fn with_swa_skip_replay_blocks(mut self, replay_blocks: usize) -> Self {
        self.swa_skip_replay_blocks = replay_blocks;
        self
    }

    #[inline]
    pub fn is_enabled(self) -> bool {
        self.num_dram_blocks > 0
    }

    /// Number of HBM KV pages reserved exclusively for DRAM → HBM reloads.
    /// Returns `0` when the DRAM tier is disabled or `total_hbm_pages <= 1`.
    pub fn loading_area_pages(self, total_hbm_pages: usize) -> usize {
        if !self.is_enabled() || total_hbm_pages <= 1 {
            return 0;
        }
        let raw = ((total_hbm_pages as f64) * self.loading_area_ratio).ceil() as usize;
        raw.clamp(1, (total_hbm_pages / 2).max(1))
    }
}

/// Single physical page transfer between HBM and Host DRAM executed by `StepOpcode::KvTransfer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvTransferOp {
    pub hbm_page_id: i32,
    pub dram_slot_id: i32,
    /// `false` = D2H (HBM → Host DRAM offload), `true` = H2D (Host DRAM → HBM reload).
    pub is_h2d: bool,
}

/// Default minimum uncached prefix length (tokens) before probing cross-node Shared L2.
pub const DEFAULT_SHARED_L2_MIN_PULL_TOKENS: usize = 512;
/// Default Mooncake per-node Host DRAM segment contribution (MiB).
pub const DEFAULT_SHARED_L2_SEGMENT_MB: u64 = 4096;
/// Default Mooncake local registered staging buffer size (MiB).
pub const DEFAULT_SHARED_L2_LOCAL_BUFFER_MB: u64 = 512;

/// Configuration for the cross-node Shared Host DRAM L2 KV cache backend (e.g. Mooncake RDMA).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedL2Config {
    /// Backend selector: `""` (disabled), `"mooncake"`, or `"file_mock"` (deterministic tests).
    pub backend: String,
    /// Mooncake master RPC endpoint (`host:port`) or mock root directory for `"file_mock"`.
    pub master_addr: String,
    /// Mooncake HTTP/etcd metadata server URL (e.g. `http://<master>:8089/metadata`).
    pub metadata_server: String,
    /// Transport protocol (`"rdma"` or `"tcp"`).
    pub protocol: String,
    /// Optional comma-separated RDMA device filter (`""` = auto-discover `mlx5_*`).
    pub rdma_devices: String,
    /// Optional explicit local advertise IP/hostname (`""` = auto-detect).
    pub local_hostname: String,
    /// Per-node segment size mounted into the Shared L2 pool (MiB; `0` = client-only).
    pub segment_mb: u64,
    /// Registered local RDMA staging buffer size (MiB).
    pub local_buffer_mb: u64,
    /// Key namespace isolating distinct models / precisions / block sizes inside one pool.
    pub model_key: String,
    /// Minimum uncached prompt suffix tokens before issuing a remote Shared L2 pull probe.
    pub min_pull_tokens: usize,
    /// Probe Shared L2 on cache misses even when `x-nebula-kv-pull-hint` is absent.
    pub probe_on_miss: bool,
    /// Trailing `block_tokens` pages replayed after remote SWA-skipped L2 pulls (`1` for SWA models).
    pub swa_skip_replay_blocks: usize,
}

impl Default for SharedL2Config {
    fn default() -> Self {
        Self {
            backend: String::new(),
            master_addr: String::new(),
            metadata_server: String::new(),
            protocol: "rdma".to_owned(),
            rdma_devices: String::new(),
            local_hostname: String::new(),
            segment_mb: DEFAULT_SHARED_L2_SEGMENT_MB,
            local_buffer_mb: DEFAULT_SHARED_L2_LOCAL_BUFFER_MB,
            model_key: String::new(),
            min_pull_tokens: DEFAULT_SHARED_L2_MIN_PULL_TOKENS,
            probe_on_miss: true,
            swa_skip_replay_blocks: 0,
        }
    }
}

impl SharedL2Config {
    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.backend.trim().is_empty()
    }

    pub fn validate(&self) -> Result<(), KvError> {
        let backend = self.backend.trim();
        if backend.is_empty() {
            return Ok(());
        }
        if !matches!(backend, "nebula_kv" | "mooncake" | "file_mock") {
            return Err(KvError::InvalidGeometry(format!(
                "unsupported shared_l2 backend `{backend}` (expected `nebula_kv`, `mooncake`, or `file_mock`)"
            )));
        }
        if self.master_addr.trim().is_empty() {
            return Err(KvError::InvalidGeometry(format!(
                "shared_l2 backend `{backend}` requires non-empty master_addr"
            )));
        }
        if backend == "mooncake" && self.metadata_server.trim().is_empty() {
            return Err(KvError::InvalidGeometry(
                "shared_l2 backend `mooncake` requires non-empty metadata_server".to_owned(),
            ));
        }
        let proto = self.protocol.trim();
        if !matches!(proto, "rdma" | "tcp" | "http" | "https") {
            return Err(KvError::InvalidGeometry(format!(
                "unsupported shared_l2 protocol `{proto}` (expected `rdma`, `tcp`, `http`, or `https`)"
            )));
        }
        Ok(())
    }
}

/// Cumulative observability counters for cross-node Shared L2 KV operations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedL2Stats {
    pub put_blocks: u64,
    pub pull_probes: u64,
    pub pull_hits_blocks: u64,
    pub pull_hits_tokens: u64,
    pub pull_misses: u64,
}

/// Compute chained 256-bit `sha256_cbor` hashes for every complete `block_tokens` chunk in `tokens`.
pub fn chained_block_hashes(seed: &str, tokens: &[i32], block_tokens: usize) -> Vec<[u8; 32]> {
    if block_tokens == 0 || tokens.len() < block_tokens {
        return Vec::new();
    }
    let full_blocks = tokens.len() / block_tokens;
    let mut out = Vec::with_capacity(full_blocks);
    let mut parent = kv_hash::none_hash_for_seed(seed);
    for chunk in tokens[..full_blocks * block_tokens].chunks_exact(block_tokens) {
        parent = kv_hash::block_hash(&parent, chunk);
        out.push(parent);
    }
    out
}

/// Format a 256-bit chained block hash into a compact 32-hex-char Shared L2 object key suffix.
pub fn shared_l2_key_hex(hash: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(32);
    for &b in &hash[..16] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Cumulative observability counters for the Host DRAM KV tier.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DramTierStats {
    pub dram_capacity_blocks: usize,
    pub dram_occupied_blocks: usize,
    pub dram_soft_pinned_blocks: usize,
    pub loading_area_pages: usize,
    pub dram_offloads_blocks: u64,
    pub dram_reloads_blocks: u64,
    pub dram_evictions_blocks: u64,
    pub dram_soft_pin_evictions_blocks: u64,
    pub dram_hits_tokens: u64,
}

#[derive(Debug, Clone, Copy)]
struct DramEntry {
    dram_slot_id: i32,
    last_access_tick: u64,
    last_hit_ms: u64,
    soft_pinned: bool,
}

/// Bounded candidate window scanned in Belady $R$-weighted DRAM eviction to preserve $O(1)$ latency.
const DRAM_BELADY_SCAN_WINDOW: usize = 32;

/// Exclusive Host DRAM prefix block index keyed by 256-bit chained `sha256_cbor` hashes
/// with `O(log N)` two-tier Soft-Pin Shared Root LRU eviction and L2 event emission.
pub struct DramPrefixCache {
    block_tokens: usize,
    capacity_blocks: usize,
    loading_area_pages: usize,
    soft_pin_max_depth_tokens: usize,
    swa_skip_replay_blocks: usize,
    root_hash: [u8; 32],
    entries: HashMap<[u8; 32], DramEntry>,
    unpinned_lru: BTreeSet<(u64, [u8; 32])>,
    pinned_lru: BTreeSet<(u64, [u8; 32])>,
    free_slots: Vec<i32>,
    access_clock: u64,
    offloads_blocks: u64,
    reloads_blocks: u64,
    evictions_blocks: u64,
    soft_pin_evictions_blocks: u64,
    hits_tokens: u64,
    event_sink: Option<KvCacheEventSink>,
    retention: Option<SharedKvRetentionTable>,
}

impl DramPrefixCache {
    pub fn new(
        block_tokens: u32,
        total_hbm_pages: usize,
        config: DramTierConfig,
    ) -> Result<Self, KvError> {
        Self::with_seed(
            block_tokens,
            total_hbm_pages,
            config,
            &kv_hash::env_kv_hash_seed(),
        )
    }

    pub fn with_seed(
        block_tokens: u32,
        total_hbm_pages: usize,
        config: DramTierConfig,
        hash_seed: &str,
    ) -> Result<Self, KvError> {
        if block_tokens == 0 {
            return Err(KvError::InvalidGeometry(
                "block_tokens must be positive".to_owned(),
            ));
        }
        if config.num_dram_blocks == 0 {
            return Err(KvError::InvalidGeometry(
                "num_dram_blocks must be positive when constructing DramPrefixCache".to_owned(),
            ));
        }
        let validated = DramTierConfig::enabled(config.num_dram_blocks, config.loading_area_ratio)?;
        let loading_area_pages = validated.loading_area_pages(total_hbm_pages);
        let free_slots = (0..validated.num_dram_blocks as i32).rev().collect();
        Ok(Self {
            block_tokens: block_tokens as usize,
            capacity_blocks: validated.num_dram_blocks,
            loading_area_pages,
            soft_pin_max_depth_tokens: config.soft_pin_max_depth_tokens,
            swa_skip_replay_blocks: config.swa_skip_replay_blocks,
            root_hash: kv_hash::none_hash_for_seed(hash_seed),
            entries: HashMap::with_capacity(validated.num_dram_blocks),
            unpinned_lru: BTreeSet::new(),
            pinned_lru: BTreeSet::new(),
            free_slots,
            access_clock: 0,
            offloads_blocks: 0,
            reloads_blocks: 0,
            evictions_blocks: 0,
            soft_pin_evictions_blocks: 0,
            hits_tokens: 0,
            event_sink: None,
            retention: None,
        })
    }

    /// Attach a shared [`KvRetentionTable`] for Belady $R$-weighted L2 eviction priority.
    pub fn set_retention_table(&mut self, retention: Option<SharedKvRetentionTable>) {
        self.retention = retention;
    }

    /// Attach a non-blocking [`KvCacheEventSink`] for L2 `BlockStored` / `BlockRemoved` events.
    pub fn set_event_sink(&mut self, sink: Option<KvCacheEventSink>) {
        self.event_sink = sink;
    }

    #[inline]
    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    #[inline]
    pub fn loading_area_pages(&self) -> usize {
        self.loading_area_pages
    }

    #[inline]
    pub fn swa_skip_replay_blocks(&self) -> usize {
        self.swa_skip_replay_blocks
    }

    #[inline]
    pub fn occupied_blocks(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn capacity_blocks(&self) -> usize {
        self.capacity_blocks
    }

    pub fn stats(&self) -> DramTierStats {
        DramTierStats {
            dram_capacity_blocks: self.capacity_blocks,
            dram_occupied_blocks: self.entries.len(),
            dram_soft_pinned_blocks: self.pinned_lru.len(),
            loading_area_pages: self.loading_area_pages,
            dram_offloads_blocks: self.offloads_blocks,
            dram_reloads_blocks: self.reloads_blocks,
            dram_evictions_blocks: self.evictions_blocks,
            dram_soft_pin_evictions_blocks: self.soft_pin_evictions_blocks,
            dram_hits_tokens: self.hits_tokens,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.access_clock = self.access_clock.wrapping_add(1);
        self.access_clock
    }

    fn chain_hash_prefix(&self, tokens: &[i32]) -> [u8; 32] {
        let mut h = self.root_hash;
        for chunk in tokens.chunks_exact(self.block_tokens) {
            h = kv_hash::block_hash(&h, chunk);
        }
        h
    }

    fn should_soft_pin(&self, depth_tokens: usize, caller_soft_pin: bool) -> bool {
        self.soft_pin_max_depth_tokens > 0
            && (caller_soft_pin || depth_tokens <= self.soft_pin_max_depth_tokens)
    }

    fn lru_set_mut(&mut self, soft_pinned: bool) -> &mut BTreeSet<(u64, [u8; 32])> {
        if soft_pinned {
            &mut self.pinned_lru
        } else {
            &mut self.unpinned_lru
        }
    }

    fn select_eviction_victim(&self, now_ms: u64) -> Option<([u8; 32], bool)> {
        if let Some(ret) = self.retention.as_ref() {
            let mut rt = ret.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            rt.reap_expired(now_ms);
            let mut best_rank: Option<(u8, i64, u64)> = None;
            let mut best_victim: Option<([u8; 32], bool)> = None;
            for (set, was_pinned) in [(&self.unpinned_lru, false), (&self.pinned_lru, true)] {
                for &(tick, hash) in set.iter().take(DRAM_BELADY_SCAN_WINDOW) {
                    let Some(entry) = self.entries.get(&hash) else {
                        continue;
                    };
                    let age_ms = now_ms.saturating_sub(entry.last_hit_ms);
                    let (tier, neg_belady) =
                        rt.belady_eviction_key(hash_key_u64(&hash), entry.soft_pinned, age_ms);
                    let rank = (tier, neg_belady, tick);
                    if best_rank.is_none_or(|b_rank| rank < b_rank) {
                        best_rank = Some(rank);
                        best_victim = Some((hash, was_pinned));
                    }
                }
            }
            if best_victim.is_some() {
                return best_victim;
            }
        }
        if let Some(&(_, hash)) = self.unpinned_lru.first() {
            return Some((hash, false));
        }
        self.pinned_lru.first().map(|&(_, hash)| (hash, true))
    }

    /// Read-only probe: count contiguous DRAM-resident blocks immediately following
    /// `hbm_matched_tokens`, always leaving at least 1 trailing prompt token uncached
    /// so the model computes final logits.
    pub fn peek_continuation_blocks(
        &self,
        prompt_tokens: &[i32],
        hbm_matched_tokens: usize,
    ) -> usize {
        if prompt_tokens.len() <= hbm_matched_tokens + 1 {
            return 0;
        }
        let max_prefix_len = prompt_tokens.len() - 1;
        let mut h = self.chain_hash_prefix(&prompt_tokens[..hbm_matched_tokens]);
        let mut blocks = 0usize;
        let mut start = hbm_matched_tokens;
        while start + self.block_tokens <= max_prefix_len {
            h = kv_hash::block_hash(&h, &prompt_tokens[start..start + self.block_tokens]);
            if self.entries.contains_key(&h) {
                blocks += 1;
                start += self.block_tokens;
            } else {
                break;
            }
        }
        blocks
    }

    /// Demote an HBM victim block into Exclusive Host DRAM using its precomputed chained hash.
    ///
    /// Returns `Some(KvTransferOp { is_h2d: false, .. })` when a D2H copy is required, or
    /// `None` if the exact prefix block is already resident in DRAM (refreshes LRU tick).
    pub fn admit_victim_meta(
        &mut self,
        block_hash: [u8; 32],
        depth_tokens: usize,
        caller_soft_pin: bool,
        hbm_page_id: i32,
    ) -> Option<KvTransferOp> {
        let tick = self.next_tick();
        let want_soft_pin = self.should_soft_pin(depth_tokens, caller_soft_pin);
        if let Some(existing) = self.entries.get_mut(&block_hash) {
            let old_tick = existing.last_access_tick;
            let old_pin = existing.soft_pinned;
            let new_pin = old_pin || want_soft_pin;
            existing.last_access_tick = tick;
            existing.soft_pinned = new_pin;
            self.lru_set_mut(old_pin).remove(&(old_tick, block_hash));
            self.lru_set_mut(new_pin).insert((tick, block_hash));
            return None;
        }

        let now_ms = if self.retention.is_some() {
            now_unix_ms()
        } else {
            0
        };
        let mut evicted_ext_hash: Option<[u8; 8]> = None;
        let dram_slot_id = if let Some(slot) = self.free_slots.pop() {
            slot
        } else if let Some((victim_hash, was_pinned)) = self.select_eviction_victim(now_ms) {
            let evicted = self.entries.remove(&victim_hash)?;
            self.lru_set_mut(was_pinned)
                .remove(&(evicted.last_access_tick, victim_hash));
            self.evictions_blocks += 1;
            if was_pinned {
                self.soft_pin_evictions_blocks += 1;
            }
            evicted_ext_hash = Some(kv_hash::external_hash(&victim_hash));
            evicted.dram_slot_id
        } else {
            return None;
        };

        self.entries.insert(
            block_hash,
            DramEntry {
                dram_slot_id,
                last_access_tick: tick,
                last_hit_ms: now_ms,
                soft_pinned: want_soft_pin,
            },
        );
        self.lru_set_mut(want_soft_pin).insert((tick, block_hash));
        self.offloads_blocks += 1;

        if let Some(sink) = self.event_sink.as_ref() {
            if let Some(removed_ext) = evicted_ext_hash {
                sink(KvCacheEvent::Removed {
                    block_hashes: vec![removed_ext],
                    medium: KvMedium::L2,
                });
            }
            sink(KvCacheEvent::Stored {
                block_hashes: vec![kv_hash::external_hash(&block_hash)],
                medium: KvMedium::L2,
            });
        }

        Some(KvTransferOp {
            hbm_page_id,
            dram_slot_id,
            is_h2d: false,
        })
    }

    /// Demote an HBM victim block into Exclusive Host DRAM by token path (computes chained hash).
    pub fn admit_victim(&mut self, token_path: Vec<i32>, hbm_page_id: i32) -> Option<KvTransferOp> {
        let depth_tokens = token_path.len();
        let hash = self.chain_hash_prefix(&token_path);
        self.admit_victim_meta(hash, depth_tokens, false, hbm_page_id)
    }

    /// Roll back a DRAM admission by chained hash if the worker's D2H `KvTransfer` fails.
    pub fn rollback_failed_offload_hash(&mut self, block_hash: [u8; 32]) {
        if let Some(removed) = self.entries.remove(&block_hash) {
            self.lru_set_mut(removed.soft_pinned)
                .remove(&(removed.last_access_tick, block_hash));
            self.free_slots.push(removed.dram_slot_id);
            if let Some(sink) = self.event_sink.as_ref() {
                sink(KvCacheEvent::Removed {
                    block_hashes: vec![kv_hash::external_hash(&block_hash)],
                    medium: KvMedium::L2,
                });
            }
        }
    }

    /// Roll back a DRAM admission by token path if the worker's D2H `KvTransfer` fails.
    pub fn rollback_failed_offload(&mut self, token_path: &[i32]) {
        let hash = self.chain_hash_prefix(token_path);
        self.rollback_failed_offload_hash(hash);
    }

    /// Pop up to `max_blocks` contiguous DRAM blocks following `hbm_matched_tokens` for
    /// exclusive reload into HBM (removing them from the DRAM index immediately).
    ///
    /// Caller MUST call [`Self::release_dram_slots`] once the H2D `KvTransfer` completes
    /// (or fails) so the DRAM slot IDs return to the free pool.
    pub fn take_continuation_for_reload(
        &mut self,
        prompt_tokens: &[i32],
        hbm_matched_tokens: usize,
        max_blocks: usize,
    ) -> Vec<([u8; 32], i32)> {
        if max_blocks == 0 || prompt_tokens.len() <= hbm_matched_tokens + 1 {
            return Vec::new();
        }
        let max_prefix_len = prompt_tokens.len() - 1;
        let mut h = self.chain_hash_prefix(&prompt_tokens[..hbm_matched_tokens]);
        let mut taken = Vec::new();
        let mut removed_ext_hashes = Vec::new();
        let mut start = hbm_matched_tokens;
        while taken.len() < max_blocks && start + self.block_tokens <= max_prefix_len {
            h = kv_hash::block_hash(&h, &prompt_tokens[start..start + self.block_tokens]);
            if let Some(entry) = self.entries.remove(&h) {
                self.lru_set_mut(entry.soft_pinned)
                    .remove(&(entry.last_access_tick, h));
                self.reloads_blocks += 1;
                self.hits_tokens += self.block_tokens as u64;
                if self.event_sink.is_some() {
                    removed_ext_hashes.push(kv_hash::external_hash(&h));
                }
                taken.push((h, entry.dram_slot_id));
                start += self.block_tokens;
            } else {
                break;
            }
        }
        if !removed_ext_hashes.is_empty() {
            if let Some(sink) = self.event_sink.as_ref() {
                sink(KvCacheEvent::Removed {
                    block_hashes: removed_ext_hashes,
                    medium: KvMedium::L2,
                });
            }
        }
        taken
    }

    /// Return DRAM slot IDs to the free list after their H2D reload transfer completes.
    pub fn release_dram_slots(&mut self, slots: &[i32]) {
        self.free_slots.extend_from_slice(slots);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    #[test]
    fn loading_area_reserves_ten_percent_and_zero_when_disabled() {
        let disabled = DramTierConfig::disabled();
        assert_eq!(disabled.loading_area_pages(2560), 0);

        let cfg = DramTierConfig::enabled(512, 0.10).expect("valid config");
        assert_eq!(cfg.loading_area_pages(2560), 256);
        assert_eq!(cfg.loading_area_pages(10), 1);
        assert_eq!(cfg.loading_area_pages(15), 2);

        assert!(DramTierConfig::enabled(64, 0.0).is_err());
        assert!(DramTierConfig::enabled(64, 0.6).is_err());
    }

    #[test]
    fn exclusive_dram_victim_demotion_lru_eviction_and_reload() {
        let cfg = DramTierConfig::enabled(2, 0.10)
            .expect("valid")
            .with_soft_pin_max_depth_tokens(0);
        let mut dram = DramPrefixCache::new(4, 20, cfg).expect("dram cache");
        assert_eq!(dram.loading_area_pages(), 2);

        // Demote block A ([1,2,3,4]) and block A->B ([1..8]) into 2-slot DRAM.
        let p_a = vec![1, 2, 3, 4];
        let p_ab = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let op1 = dram.admit_victim(p_a.clone(), 10).expect("op1");
        assert!(!op1.is_h2d);
        assert_eq!(op1.hbm_page_id, 10);
        let op2 = dram.admit_victim(p_ab.clone(), 11).expect("op2");
        assert_ne!(op1.dram_slot_id, op2.dram_slot_id);
        assert_eq!(dram.occupied_blocks(), 2);

        // Duplicate demotion of p_a refreshes LRU tick without triggering D2H.
        assert!(dram.admit_victim(p_a.clone(), 12).is_none());

        // Prompt [1..10] with 0 HBM match sees 2 contiguous DRAM blocks ([1..4], [1..8]).
        let prompt: Vec<i32> = (1..=10).collect();
        assert_eq!(dram.peek_continuation_blocks(&prompt, 0), 2);

        // Exclusive reload takes both blocks out of DRAM and recycles slots on release.
        let taken = dram.take_continuation_for_reload(&prompt, 0, 2);
        assert_eq!(taken.len(), 2);
        assert_eq!(dram.occupied_blocks(), 0);
        let slots: Vec<i32> = taken.iter().map(|(_, s)| *s).collect();
        dram.release_dram_slots(&slots);

        // Re-fill 2 slots, then insert a 3rd block -> must evict oldest LRU block.
        assert!(dram.admit_victim(vec![10, 11, 12, 13], 20).is_some());
        assert!(dram.admit_victim(vec![20, 21, 22, 23], 21).is_some());
        let op3 = dram
            .admit_victim(vec![30, 31, 32, 33], 22)
            .expect("evict lru");
        assert_eq!(dram.occupied_blocks(), 2);
        assert_eq!(dram.stats().dram_evictions_blocks, 1);
        assert_eq!(dram.peek_continuation_blocks(&[10, 11, 12, 13, 99], 0), 0);
        assert_eq!(dram.peek_continuation_blocks(&[30, 31, 32, 33, 99], 0), 1);
        assert!(op3.dram_slot_id >= 0);
    }

    #[test]
    fn soft_pin_shared_roots_evicts_deep_ephemeral_leaves_first() {
        let cfg = DramTierConfig::enabled(2, 0.10)
            .expect("valid")
            .with_soft_pin_max_depth_tokens(4);
        let mut dram = DramPrefixCache::new(4, 16, cfg).expect("dram");

        // Block 1: shallow shared root (depth 4 <= 4) admitted FIRST (older tick!).
        let root_path = vec![1, 2, 3, 4];
        assert!(dram.admit_victim(root_path.clone(), 10).is_some());
        // Block 2: deep ephemeral leaf (depth 8 > 4) admitted SECOND (newer tick!).
        let deep_path = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert!(dram.admit_victim(deep_path.clone(), 11).is_some());
        assert_eq!(dram.stats().dram_soft_pinned_blocks, 1);

        // Insert a 3rd deep leaf -> MUST evict the newer ephemeral leaf, preserving older root!
        let deep_path2 = vec![1, 2, 3, 4, 9, 10, 11, 12];
        assert!(dram.admit_victim(deep_path2.clone(), 12).is_some());
        assert_eq!(dram.stats().dram_evictions_blocks, 1);
        assert_eq!(dram.stats().dram_soft_pin_evictions_blocks, 0);
        assert_eq!(dram.peek_continuation_blocks(&[1, 2, 3, 4, 99], 0), 1);
        assert_eq!(
            dram.peek_continuation_blocks(&[1, 2, 3, 4, 5, 6, 7, 8, 99], 0),
            1
        );
        assert_eq!(
            dram.peek_continuation_blocks(&[1, 2, 3, 4, 9, 10, 11, 12, 99], 0),
            2
        );
    }

    #[test]
    fn emits_l2_stored_and_removed_events() {
        let events: Arc<Mutex<Vec<KvCacheEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&events);
        let cfg = DramTierConfig::enabled(1, 0.10).expect("valid");
        let mut dram = DramPrefixCache::new(4, 16, cfg).expect("dram");
        dram.set_event_sink(Some(Arc::new(move |ev| {
            captured.lock().expect("lock").push(ev);
        })));

        assert!(dram.admit_victim(vec![1, 2, 3, 4], 1).is_some());
        assert!(dram.admit_victim(vec![5, 6, 7, 8], 2).is_some());
        let taken = dram.take_continuation_for_reload(&[5, 6, 7, 8, 9], 0, 1);
        assert_eq!(taken.len(), 1);

        let log = events.lock().expect("lock");
        assert_eq!(log.len(), 4);
        assert!(matches!(
            &log[0],
            KvCacheEvent::Stored {
                medium: KvMedium::L2,
                ..
            }
        ));
        assert!(matches!(
            &log[1],
            KvCacheEvent::Removed {
                medium: KvMedium::L2,
                ..
            }
        ));
        assert!(matches!(
            &log[2],
            KvCacheEvent::Stored {
                medium: KvMedium::L2,
                ..
            }
        ));
        assert!(matches!(
            &log[3],
            KvCacheEvent::Removed {
                medium: KvMedium::L2,
                ..
            }
        ));
    }

    #[test]
    fn partial_hbm_match_plus_dram_continuation_promotes_suffix_into_prefix_tree() {
        use crate::{BlockPool, CacheGroupKind, PrefixTree};

        let hbm_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let tree = PrefixTree::with_pages_per_node(4, 1).expect("prefix tree");
        let cfg = DramTierConfig::enabled(4, 0.10).expect("cfg");
        let mut dram = DramPrefixCache::new(4, 16, cfg).expect("dram");

        // Promote 3 blocks (12 tokens) into HBM PrefixTree, then unpin.
        let prompt: Vec<i32> = (1..=13).collect();
        let init_leases = (0..3)
            .map(|_| hbm_pool.allocate(1).expect("page"))
            .collect();
        let base = tree.match_prefix(&prompt[..12]);
        let promoted = tree
            .extend_prefix(base, &prompt[..12], init_leases)
            .expect("initial promote");
        assert_eq!(promoted.matched_tokens(), 12);
        drop(promoted);

        // Evict the leaf block (tokens 8..12) from HBM into DRAM, leaving blocks 0..8 in HBM.
        let victims = tree.evict_lru_victims(1);
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].token_path, prompt[..12]);
        let op = dram
            .admit_victim_meta(
                victims[0].block_hash,
                victims[0].depth_tokens,
                victims[0].soft_pinned,
                victims[0].lease.ids()[0],
            )
            .expect("d2h op");
        assert!(!op.is_h2d);
        drop(victims);

        // New request matches 8 tokens in HBM and 1 continuation block (4 tokens) in DRAM.
        let hbm_matched_tokens = 8usize;
        assert_eq!(
            dram.peek_continuation_blocks(&prompt, hbm_matched_tokens),
            1
        );
        let taken = dram.take_continuation_for_reload(&prompt, hbm_matched_tokens, 1);
        assert_eq!(taken.len(), 1);
        let reload_leases = vec![hbm_pool.allocate(1).expect("reload page")];
        let full_len = hbm_matched_tokens + reload_leases.len() * 4;
        let base_lease = tree.match_prefix_bounded(&prompt, hbm_matched_tokens / 4);
        assert_eq!(base_lease.matched_tokens(), 8);
        let merged = tree
            .extend_prefix(
                base_lease,
                &prompt[hbm_matched_tokens..full_len],
                reload_leases,
            )
            .expect("suffix promotion must succeed");
        assert_eq!(merged.matched_tokens(), 12);
        dram.release_dram_slots(&[taken[0].1]);
    }

    #[test]
    fn shared_l2_config_validation_and_chained_key_hex_are_deterministic() {
        let disabled = SharedL2Config::default();
        assert!(!disabled.is_enabled());
        assert!(disabled.validate().is_ok());

        let bad_backend = SharedL2Config {
            backend: "redis".to_owned(),
            master_addr: "127.0.0.1:50051".to_owned(),
            ..SharedL2Config::default()
        };
        assert!(bad_backend.validate().is_err());

        let valid_mc = SharedL2Config {
            backend: "mooncake".to_owned(),
            master_addr: "127.0.0.1:50051".to_owned(),
            metadata_server: "http://127.0.0.1:8089/metadata".to_owned(),
            protocol: "rdma".to_owned(),
            ..SharedL2Config::default()
        };
        assert!(valid_mc.is_enabled());
        assert!(valid_mc.validate().is_ok());

        let valid_nebula_kv = SharedL2Config {
            backend: "nebula_kv".to_owned(),
            master_addr: "http://127.0.0.1:9000".to_owned(),
            protocol: "http".to_owned(),
            ..SharedL2Config::default()
        };
        assert!(valid_nebula_kv.is_enabled());
        assert!(valid_nebula_kv.validate().is_ok());

        let nebula_kv_missing_master = SharedL2Config {
            backend: "nebula_kv".to_owned(),
            protocol: "http".to_owned(),
            ..SharedL2Config::default()
        };
        assert!(nebula_kv_missing_master.validate().is_err());

        let toks: Vec<i32> = (1..=10).collect();
        let h1 = chained_block_hashes("42", &toks, 4);
        let h2 = chained_block_hashes("42", &toks, 4);
        assert_eq!(h1.len(), 2);
        assert_eq!(h1, h2);
        let k0 = shared_l2_key_hex(&h1[0]);
        let k1 = shared_l2_key_hex(&h1[1]);
        assert_eq!(k0.len(), 32);
        assert_ne!(k0, k1);
    }
}
