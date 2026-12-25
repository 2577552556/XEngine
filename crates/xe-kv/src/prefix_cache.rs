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

//! Deterministic block-granular Automatic Prefix Cache (APC) with RAII pin leases (`PrefixLease`),
//! optional co-owned recurrent checkpoint slots (`aux_lease`), cascading LRU leaf eviction, and
//! four-group FlatKV request admission (`RequestKvHandle`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::retention::{SharedKvRetentionTable, hash_key_u64, now_unix_ms};
use crate::{
    BlockLease, BlockPool, CacheGroupKind, HybridBlockAliasTable, kv_hash, plan_bounded_replay,
};

/// Storage tier reported in [`KvCacheEvent`] for cross-replica routing (`nebula-router`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMedium {
    /// Device HBM L1 KV cache (`"GPU"`).
    Gpu,
    /// Host DRAM L2 KV cache (`"L2"`).
    L2,
}

impl KvMedium {
    #[inline]
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Gpu => "GPU",
            Self::L2 => "L2",
        }
    }
}

/// Default prefix depth threshold (tokens) below which cached trie roots are soft-pinned
/// during eviction (`EvolvingInfra` mem-v2.6 shared-root protection).
pub const DEFAULT_SOFT_PIN_MAX_DEPTH_TOKENS: usize = 65_536;

/// External KV cache event emitted by [`PrefixTree`] / [`crate::DramPrefixCache`] for
/// cross-replica prefix affinity (`NEBULA_KV_HASH_SEED` / `nebula-indexd`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvCacheEvent {
    Stored {
        block_hashes: Vec<[u8; 8]>,
        medium: KvMedium,
    },
    Removed {
        block_hashes: Vec<[u8; 8]>,
        medium: KvMedium,
    },
    Cleared,
}

/// Non-blocking callback receiving [`KvCacheEvent`] batches outside the [`PrefixTree`] lock.
pub type KvCacheEventSink = Arc<dyn Fn(KvCacheEvent) + Send + Sync>;

/// Eviction ordering policy for unpinned leaves in [`PrefixTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefixEvictionPolicy {
    /// Legacy two-tier soft-pin: protects shallow roots (`depth <= soft_pin_max_depth_tokens`),
    /// shared branch points (`was_branch`), and any historically hit node (`hit_count > 0`).
    LegacySoftPin,
    /// Recency-aware soft-pin: protects shallow roots (`depth <= soft_pin_max_depth_tokens`),
    /// while letting deep leaves (`depth > soft_pin_max_depth_tokens`) compete purely by
    /// recency (`last_access_tick`) so stale completed sessions with `hit_count > 0` cannot
    /// evict newly created active agent tails (`hit_count == 0`).
    #[default]
    RecencySoftPin,
    /// Strict recency LRU across all untracked unpinned leaves (disables heuristic soft-pin
    /// tiers while still honoring explicit control-plane `PinRoot` / `BranchAcquire` entries).
    StrictLru,
}

impl PrefixEvictionPolicy {
    /// Parse CLI flag value (`legacy-soft-pin`, `recency-soft-pin`, `lru`).
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "legacy-soft-pin" | "legacy" => Some(Self::LegacySoftPin),
            "recency-soft-pin" | "recency" => Some(Self::RecencySoftPin),
            "lru" | "strict-lru" => Some(Self::StrictLru),
            _ => None,
        }
    }

    /// Canonical CLI flag representation.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LegacySoftPin => "legacy-soft-pin",
            Self::RecencySoftPin => "recency-soft-pin",
            Self::StrictLru => "lru",
        }
    }
}

/// Cumulative victim breakdown counters recorded by [`PrefixTree::evict_lru_victims`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixEvictionStats {
    /// Evicted leaves with `hit_count == 0` (never reused before eviction; upper-bound signal
    /// covering both unhit active tails and one-shot requests).
    pub unhit_leaves: u64,
    /// Evicted leaves with `hit_count > 0` (previously reused at least once).
    pub reused_leaves: u64,
    /// Evicted leaves that were marked `soft_pinned == true` at eviction time.
    pub soft_pinned_leaves: u64,
}

/// Errors produced during Automatic Prefix Cache admission or block promotion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    /// Block token granularity, pages-per-node, or SWA window parameter is zero or misaligned.
    InvalidGeometry(String),
    /// Physical cache group ran out of free blocks even after evicting unpinned cached leaves.
    OutOfBlocks {
        kind: CacheGroupKind,
        requested: usize,
        available: usize,
    },
    /// Token slice or lease count does not align with the tree's `block_tokens` / `pages_per_node`.
    MisalignedPromotion(String),
}

impl fmt::Display for KvError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGeometry(msg) => write!(formatter, "invalid KV geometry: {msg}"),
            Self::OutOfBlocks {
                kind,
                requested,
                available,
            } => write!(
                formatter,
                "out of {kind:?} blocks: requested {requested}, available {available}"
            ),
            Self::MisalignedPromotion(msg) => {
                write!(formatter, "misaligned block promotion: {msg}")
            }
        }
    }
}

impl std::error::Error for KvError {}

struct PrefixNode {
    parent: usize,
    token_key: Box<[i32]>,
    block_hash: [u8; 32],
    depth_blocks: usize,
    hit_count: u32,
    was_branch: bool,
    swa_valid: bool,
    children: HashMap<Box<[i32]>, usize>,
    lease: Option<BlockLease>,
    aux_lease: Option<BlockLease>,
    pin_count: usize,
    leaf_pin_count: usize,
    last_access_tick: u64,
    last_hit_ms: u64,
    evicted: bool,
}

struct SwaSafeLru {
    capacity: usize,
    clock: u64,
    order: VecDeque<(i32, u64)>,
    latest_clock: HashMap<i32, u64>,
}

impl SwaSafeLru {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            clock: 0,
            order: VecDeque::with_capacity(capacity.min(4096)),
            latest_clock: HashMap::with_capacity(capacity.min(4096)),
        }
    }

    fn touch(&mut self, page_id: i32) {
        if self.capacity == 0 || page_id < 0 {
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        let g = self.clock;
        self.latest_clock.insert(page_id, g);
        self.order.push_back((page_id, g));
        while self.latest_clock.len() > self.capacity {
            if let Some((old_id, old_clock)) = self.order.pop_front() {
                if self.latest_clock.get(&old_id) == Some(&old_clock) {
                    self.latest_clock.remove(&old_id);
                }
            } else {
                break;
            }
        }
        // Periodically compact stale duplicate entries from `order`.
        if self.order.len() > self.capacity.saturating_mul(4).max(1024) {
            let latest = &self.latest_clock;
            self.order.retain(|(id, g)| latest.get(id) == Some(g));
        }
    }

    fn contains(&self, page_id: i32) -> bool {
        self.latest_clock.contains_key(&page_id)
    }
}

struct PrefixTreeInner {
    block_tokens: usize,
    pages_per_node: usize,
    nodes: Vec<PrefixNode>,
    free_node_slots: Vec<usize>,
    cached_blocks: usize,
    evictable_blocks: usize,
    access_clock: u64,
    alias_table: HybridBlockAliasTable,
    event_sink: Option<KvCacheEventSink>,
    swa_safe_lru: Option<SwaSafeLru>,
    soft_pin_max_depth_tokens: usize,
    eviction_policy: PrefixEvictionPolicy,
    eviction_stats: PrefixEvictionStats,
    swa_branch_replay_blocks: usize,
    requires_leaf_aux: bool,
    internal_aux_reclaims: u64,
    retention: Option<SharedKvRetentionTable>,
}

impl PrefixTreeInner {
    #[inline]
    fn is_soft_pinned(&self, node: &PrefixNode) -> bool {
        if self.soft_pin_max_depth_tokens == 0 {
            return false;
        }
        match self.eviction_policy {
            PrefixEvictionPolicy::StrictLru => false,
            PrefixEvictionPolicy::LegacySoftPin => {
                node.was_branch
                    || node.hit_count > 0
                    || node.depth_blocks.saturating_mul(self.block_tokens)
                        <= self.soft_pin_max_depth_tokens
            }
            PrefixEvictionPolicy::RecencySoftPin => {
                node.depth_blocks.saturating_mul(self.block_tokens)
                    <= self.soft_pin_max_depth_tokens
            }
        }
    }

    #[inline]
    fn node_has_valid_swa(&self, node: &PrefixNode) -> bool {
        if !node.swa_valid {
            return false;
        }
        let Some(lru) = self.swa_safe_lru.as_ref() else {
            return true;
        };
        node.lease
            .as_ref()
            .and_then(|l| l.ids().last().copied())
            .is_some_and(|pid| lru.contains(pid))
    }
    fn next_tick(&mut self) -> u64 {
        self.access_clock = self.access_clock.wrapping_add(1);
        self.access_clock
    }

    fn alloc_node(&mut self, node: PrefixNode) -> usize {
        if let Some(slot) = self.free_node_slots.pop() {
            self.nodes[slot] = node;
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(node);
            slot
        }
    }

    fn reconstruct_token_path(&self, leaf_idx: usize) -> Vec<i32> {
        let mut chain = Vec::new();
        let mut cur = leaf_idx;
        while cur != 0 {
            chain.push(cur);
            cur = self.nodes[cur].parent;
        }
        chain.reverse();
        let mut path = Vec::with_capacity(chain.len() * self.block_tokens);
        for idx in chain {
            path.extend_from_slice(&self.nodes[idx].token_key);
        }
        path
    }

    #[inline]
    fn pin_node(&mut self, idx: usize) {
        debug_assert!(idx != 0);
        let node = &mut self.nodes[idx];
        if !node.evicted && node.pin_count == 0 {
            self.evictable_blocks = self.evictable_blocks.saturating_sub(1);
        }
        node.pin_count += 1;
    }

    #[inline]
    fn unpin_node(&mut self, idx: usize) {
        debug_assert!(idx != 0);
        let node = &mut self.nodes[idx];
        if node.pin_count > 0 {
            node.pin_count -= 1;
            if !node.evicted && node.pin_count == 0 {
                self.evictable_blocks += 1;
            }
        }
    }

    fn evict_lru_victims_inner(
        &mut self,
        target_blocks: usize,
        include_token_paths: bool,
    ) -> (Vec<PrefixVictim>, Vec<[u8; 8]>) {
        let mut victims = Vec::with_capacity(target_blocks.min(self.cached_blocks));
        let mut removed_hashes = Vec::new();
        let emit_hashes = self.event_sink.is_some();
        let now_ms = if self.retention.is_some() {
            now_unix_ms()
        } else {
            0
        };
        let mut retention_guard = self
            .retention
            .as_ref()
            .map(|r| r.lock().unwrap_or_else(|poisoned| poisoned.into_inner()));
        if let Some(ref mut rt) = retention_guard {
            rt.reap_expired(now_ms);
        }
        while victims.len() < target_blocks {
            let candidate = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, node)| {
                    !node.evicted && node.pin_count == 0 && node.children.is_empty()
                })
                .min_by_key(|(idx, node)| {
                    let soft_pinned = self.is_soft_pinned(node);
                    if let Some(ref rt) = retention_guard {
                        let hash = hash_key_u64(&node.block_hash);
                        if self.eviction_policy != PrefixEvictionPolicy::LegacySoftPin
                            && !rt.is_pinned_root(hash)
                            && rt.refcount(hash) == 0
                        {
                            return (u8::from(soft_pinned), 0i64, node.last_access_tick, *idx);
                        }
                        let age_ms = now_ms.saturating_sub(node.last_hit_ms);
                        let (tier, neg_belady) = rt.belady_eviction_key(hash, soft_pinned, age_ms);
                        (tier, neg_belady, node.last_access_tick, *idx)
                    } else {
                        (u8::from(soft_pinned), 0i64, node.last_access_tick, *idx)
                    }
                })
                .map(|(idx, _)| idx);

            let Some(victim_idx) = candidate else {
                break;
            };

            let token_path = if include_token_paths {
                self.reconstruct_token_path(victim_idx)
            } else {
                Vec::new()
            };
            let parent_idx = self.nodes[victim_idx].parent;
            let key = std::mem::take(&mut self.nodes[victim_idx].token_key);
            let victim_hash = self.nodes[victim_idx].block_hash;
            let depth_tokens = self.nodes[victim_idx]
                .depth_blocks
                .saturating_mul(self.block_tokens);
            let soft_pinned = self.is_soft_pinned(&self.nodes[victim_idx]);
            let victim_hit_count = self.nodes[victim_idx].hit_count;
            self.nodes[parent_idx].children.remove(&key);
            let lease = self.nodes[victim_idx].lease.take();
            let aux_lease = self.nodes[victim_idx].aux_lease.take();
            if aux_lease.is_some() {
                if let Some(&anchor_block_id) = lease.as_ref().and_then(|kv| kv.ids().first()) {
                    self.alias_table.remove_by_anchor(anchor_block_id);
                }
            }
            self.nodes[victim_idx].evicted = true;
            self.free_node_slots.push(victim_idx);
            self.cached_blocks = self.cached_blocks.saturating_sub(1);
            self.evictable_blocks = self.evictable_blocks.saturating_sub(1);
            if let Some(lease) = lease {
                if victim_hit_count == 0 {
                    self.eviction_stats.unhit_leaves =
                        self.eviction_stats.unhit_leaves.saturating_add(1);
                } else {
                    self.eviction_stats.reused_leaves =
                        self.eviction_stats.reused_leaves.saturating_add(1);
                }
                if soft_pinned {
                    self.eviction_stats.soft_pinned_leaves =
                        self.eviction_stats.soft_pinned_leaves.saturating_add(1);
                }
                if emit_hashes {
                    removed_hashes.push(kv_hash::external_hash(&victim_hash));
                }
                victims.push(PrefixVictim {
                    token_path,
                    block_hash: victim_hash,
                    depth_tokens,
                    soft_pinned,
                    lease,
                    aux_lease,
                });
            } else {
                drop(aux_lease);
            }
        }
        (victims, removed_hashes)
    }
}

/// An unpinned leaf node evicted from [`PrefixTree`], keeping its HBM [`BlockLease`] alive
/// until the caller finishes any D2H offload to Host DRAM (RAII overwrite-WAR protection).
pub struct PrefixVictim {
    pub token_path: Vec<i32>,
    pub block_hash: [u8; 32],
    pub depth_tokens: usize,
    pub soft_pinned: bool,
    pub lease: BlockLease,
    pub aux_lease: Option<BlockLease>,
}

impl PrefixVictim {
    /// Canonical unified Block-ID (the victim node's anchor KV page ID).
    pub fn anchor_block_id(&self) -> Option<i32> {
        self.lease.ids().first().copied()
    }
}

/// Thread-safe block-aligned prefix cache tree over physical KV pages and optional recurrent
/// checkpoint slots.
#[derive(Clone)]
pub struct PrefixTree {
    inner: Arc<Mutex<PrefixTreeInner>>,
    has_swa_lru: Arc<AtomicBool>,
}

impl PrefixTree {
    pub fn new(block_tokens: u32) -> Result<Self, KvError> {
        Self::with_pages_per_node(block_tokens, 1)
    }

    pub fn with_pages_per_node(block_tokens: u32, pages_per_node: usize) -> Result<Self, KvError> {
        Self::with_pages_per_node_and_seed(
            block_tokens,
            pages_per_node,
            &kv_hash::env_kv_hash_seed(),
        )
    }

    pub fn with_pages_per_node_and_seed(
        block_tokens: u32,
        pages_per_node: usize,
        hash_seed: &str,
    ) -> Result<Self, KvError> {
        if block_tokens == 0 {
            return Err(KvError::InvalidGeometry(
                "block_tokens must be positive".to_owned(),
            ));
        }
        if pages_per_node == 0 {
            return Err(KvError::InvalidGeometry(
                "pages_per_node must be positive".to_owned(),
            ));
        }
        if (block_tokens as usize) % pages_per_node != 0 {
            return Err(KvError::InvalidGeometry(format!(
                "block_tokens ({block_tokens}) must be a multiple of pages_per_node ({pages_per_node})"
            )));
        }
        let root = PrefixNode {
            parent: 0,
            token_key: Box::new([]),
            block_hash: kv_hash::none_hash_for_seed(hash_seed),
            depth_blocks: 0,
            hit_count: 0,
            was_branch: false,
            swa_valid: true,
            children: HashMap::new(),
            lease: None,
            aux_lease: None,
            pin_count: 1,
            leaf_pin_count: 0,
            last_access_tick: 0,
            last_hit_ms: 0,
            evicted: false,
        };
        Ok(Self {
            inner: Arc::new(Mutex::new(PrefixTreeInner {
                block_tokens: block_tokens as usize,
                pages_per_node,
                nodes: vec![root],
                free_node_slots: Vec::new(),
                cached_blocks: 0,
                evictable_blocks: 0,
                access_clock: 0,
                alias_table: HybridBlockAliasTable::new(),
                event_sink: None,
                swa_safe_lru: None,
                soft_pin_max_depth_tokens: 0,
                eviction_policy: PrefixEvictionPolicy::default(),
                eviction_stats: PrefixEvictionStats::default(),
                swa_branch_replay_blocks: 0,
                requires_leaf_aux: false,
                internal_aux_reclaims: 0,
                retention: None,
            })),
            has_swa_lru: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Require every matched prefix leaf to hold a live recurrent checkpoint (`aux_lease`).
    ///
    /// Enabled automatically for hybrid GDN/QSA models so internal linear nodes whose
    /// `aux_lease` was reclaimed remain valid KV ancestors for descendant leaves while any
    /// prefix match terminating on a checkpoint-less internal node cleanly rolls back to the
    /// deepest ancestor still holding a live checkpoint.
    pub fn set_requires_leaf_aux(&self, enabled: bool) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.requires_leaf_aux = enabled;
    }

    /// Number of live prefix nodes currently holding a recurrent checkpoint (`aux_lease`).
    pub fn active_aux_count(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.alias_table.len()
    }

    /// Cumulative number of non-branching internal recurrent checkpoints reclaimed to protect
    /// active leaf checkpoints and physical KV pages.
    pub fn internal_aux_reclaims(&self) -> u64 {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.internal_aux_reclaims
    }

    /// Attach a shared [`KvRetentionTable`] for Agent branch refcounting ($R$) and Belady
    /// $R$-weighted eviction ordering.
    pub fn set_retention_table(&self, retention: Option<SharedKvRetentionTable>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.retention = retention;
    }

    /// Enable shared trie root soft-pinning during eviction (`0` disables soft-pinning and
    /// restores strict LRU order).
    pub fn set_soft_pin_max_depth_tokens(&self, max_depth_tokens: usize) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.soft_pin_max_depth_tokens = max_depth_tokens;
    }

    /// Select the leaf eviction ordering policy for this prefix tree.
    pub fn set_eviction_policy(&self, policy: PrefixEvictionPolicy) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.eviction_policy = policy;
    }

    /// Current leaf eviction ordering policy.
    pub fn eviction_policy(&self) -> PrefixEvictionPolicy {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.eviction_policy
    }

    /// Snapshot cumulative victim breakdown counters recorded during eviction.
    pub fn eviction_stats(&self) -> PrefixEvictionStats {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.eviction_stats
    }

    /// Configure SWA branch replay backoff (in `block_tokens` nodes) when a prefix match ends on
    /// a FULL-only node whose SWA window was skipped in L2 or evicted from `swa_safe_lru`.
    pub fn set_swa_branch_replay_blocks(&self, replay_blocks: usize) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.swa_branch_replay_blocks = replay_blocks;
    }

    /// Configure a conservative SWA-resident LRU capacity. When set, prefix matches are
    /// automatically trimmed so the terminal matched page is guaranteed to be resident in
    /// the worker's decoupled SWA page pool.
    pub fn set_swa_safe_capacity(&self, capacity: Option<usize>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.swa_safe_lru = capacity.filter(|&c| c > 0).map(SwaSafeLru::new);
        self.has_swa_lru
            .store(guard.swa_safe_lru.is_some(), Ordering::Release);
    }

    /// Record physical MLA page IDs (0-based) whose SWA windows were touched on the latest step.
    pub fn touch_swa_pages(&self, page_ids: &[i32]) {
        if page_ids.is_empty() || !self.has_swa_lru.load(Ordering::Acquire) {
            return;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(lru) = guard.swa_safe_lru.as_mut() {
            for &pid in page_ids {
                lru.touch(pid);
            }
        }
    }

    /// Attach a non-blocking [`KvCacheEventSink`] for `BlockStored` / `BlockRemoved` notifications.
    pub fn set_event_sink(&self, sink: Option<KvCacheEventSink>) {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.event_sink = sink;
    }

    pub fn block_tokens(&self) -> u32 {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.block_tokens as u32
    }

    pub fn pages_per_node(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.pages_per_node
    }

    /// Total cached prefix nodes currently retained in the tree.
    pub fn cached_blocks(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.cached_blocks
    }

    /// Total physical KV pages currently retained in the tree (`cached_blocks * pages_per_node`).
    pub fn cached_kv_pages(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.cached_blocks * guard.pages_per_node
    }

    /// Number of currently unpinned nodes eligible for LRU eviction (`O(1)`).
    pub fn evictable_blocks(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.evictable_blocks
    }

    /// Number of physical KV pages held by currently unpinned nodes (`evictable_blocks * pages_per_node`, `O(1)`).
    pub fn evictable_kv_pages(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.evictable_blocks * guard.pages_per_node
    }

    /// Inspect raw FULL-KV matched node count (ignoring SWA-window trim) so Host DRAM
    /// continuation lookups start strictly past already-resident HBM FULL blocks.
    pub fn peek_full_prefix_bounded(&self, tokens: &[i32], max_nodes: usize) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let block_tokens = guard.block_tokens;
        let mut current = 0usize;
        let mut matched_nodes = 0usize;
        for chunk in tokens.chunks_exact(block_tokens).take(max_nodes) {
            let Some(&child_idx) = guard.nodes[current].children.get(chunk) else {
                break;
            };
            matched_nodes += 1;
            current = child_idx;
        }
        matched_nodes
    }

    /// Inspect how many nodes and currently-unpinned nodes match up to `max_nodes` full
    /// `block_tokens` chunks without mutating `pin_count` or `last_access_tick`.
    pub fn peek_prefix_bounded(&self, tokens: &[i32], max_nodes: usize) -> (usize, usize) {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let block_tokens = guard.block_tokens;
        let mut current = 0usize;
        let mut matched_nodes = 0usize;
        let mut unpinned_matched_nodes = 0usize;
        let mut chain: Vec<(usize, bool)> = Vec::new();
        let mut saw_swa_invalid = false;
        for chunk in tokens.chunks_exact(block_tokens).take(max_nodes) {
            let Some(&child_idx) = guard.nodes[current].children.get(chunk) else {
                break;
            };
            let child = &guard.nodes[child_idx];
            let was_unpinned = child.pin_count == 0;
            if !child.swa_valid {
                saw_swa_invalid = true;
            }
            matched_nodes += 1;
            if was_unpinned {
                unpinned_matched_nodes += 1;
            }
            if guard.swa_safe_lru.is_some() || saw_swa_invalid || guard.requires_leaf_aux {
                chain.push((child_idx, was_unpinned));
            }
            current = child_idx;
        }
        if let Some(&(leaf_idx, _)) = chain.last() {
            if !guard.node_has_valid_swa(&guard.nodes[leaf_idx]) {
                if guard.swa_branch_replay_blocks > 0 {
                    let drop_n = guard.swa_branch_replay_blocks.min(chain.len());
                    for _ in 0..drop_n {
                        if let Some((_, was_unpinned)) = chain.pop() {
                            matched_nodes -= 1;
                            if was_unpinned {
                                unpinned_matched_nodes -= 1;
                            }
                        }
                    }
                } else {
                    while let Some(&(idx, was_unpinned)) = chain.last() {
                        if guard.node_has_valid_swa(&guard.nodes[idx]) {
                            break;
                        }
                        chain.pop();
                        matched_nodes -= 1;
                        if was_unpinned {
                            unpinned_matched_nodes -= 1;
                        }
                    }
                }
            }
        }
        if guard.requires_leaf_aux {
            while let Some(&(idx, was_unpinned)) = chain.last() {
                if guard.nodes[idx].aux_lease.is_some() {
                    break;
                }
                chain.pop();
                matched_nodes -= 1;
                if was_unpinned {
                    unpinned_matched_nodes -= 1;
                }
            }
        }
        (matched_nodes, unpinned_matched_nodes)
    }

    /// Match as many full `block_tokens` chunks from the start of `tokens` as exist in the tree,
    /// pinning every matched ancestor via the returned RAII [`PrefixLease`].
    pub fn match_prefix(&self, tokens: &[i32]) -> PrefixLease {
        self.match_prefix_bounded(tokens, usize::MAX)
    }

    /// Match up to `max_nodes` full `block_tokens` chunks from the start of `tokens`,
    /// pinning every matched ancestor via the returned RAII [`PrefixLease`].
    pub fn match_prefix_bounded(&self, tokens: &[i32], max_nodes: usize) -> PrefixLease {
        self.match_prefix_bounded_inner(tokens, max_nodes, true)
    }

    /// Match up to `max_nodes` full `block_tokens` chunks ignoring SWA window trimming
    /// (used strictly as the base lease when attaching reloaded Host DRAM blocks).
    pub fn match_full_prefix_bounded(&self, tokens: &[i32], max_nodes: usize) -> PrefixLease {
        self.match_prefix_bounded_inner(tokens, max_nodes, false)
    }

    fn match_prefix_bounded_inner(
        &self,
        tokens: &[i32],
        max_nodes: usize,
        enforce_swa_gate: bool,
    ) -> PrefixLease {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let block_tokens = guard.block_tokens;
        let mut current = 0usize;
        let mut block_ids = Vec::new();
        let mut matched_nodes = 0usize;
        let mut leaf_aux_id = None;
        let mut leaf_anchor_block_id = None;
        let mut matched_chain: Vec<(usize, usize)> = Vec::new();
        let mut saw_swa_invalid = false;

        let now_ms = if guard.retention.is_some() {
            now_unix_ms()
        } else {
            0
        };
        let mut observed_gaps: Vec<u64> = Vec::new();
        for chunk in tokens.chunks_exact(block_tokens).take(max_nodes) {
            let next_idx = guard.nodes[current].children.get(chunk).copied();
            let Some(child_idx) = next_idx else {
                break;
            };
            let tick = guard.next_tick();
            guard.pin_node(child_idx);
            let child = &mut guard.nodes[child_idx];
            child.hit_count = child.hit_count.saturating_add(1);
            child.last_access_tick = tick;
            if now_ms > 0 {
                if child.last_hit_ms > 0 {
                    observed_gaps.push(now_ms.saturating_sub(child.last_hit_ms));
                }
                child.last_hit_ms = now_ms;
            }
            if !child.swa_valid {
                saw_swa_invalid = true;
            }
            let ids = child
                .lease
                .as_ref()
                .expect("live prefix node owns physical KV pages")
                .ids();
            let n_ids = ids.len();
            block_ids.extend_from_slice(ids);
            leaf_anchor_block_id = ids.first().copied();
            leaf_aux_id = child.aux_lease.as_ref().map(|aux| aux.ids()[0]);
            matched_nodes += 1;
            if (enforce_swa_gate && (guard.swa_safe_lru.is_some() || saw_swa_invalid))
                || guard.requires_leaf_aux
            {
                matched_chain.push((child_idx, n_ids));
            }
            current = child_idx;
        }

        if !observed_gaps.is_empty()
            && let Some(ret) = guard.retention.as_ref()
        {
            let mut rt = ret.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            for g in observed_gaps {
                rt.observe_return_gap_ms(g);
            }
        }

        if enforce_swa_gate {
            if let Some(&(leaf_idx, _)) = matched_chain.last() {
                if !guard.node_has_valid_swa(&guard.nodes[leaf_idx]) {
                    if guard.swa_branch_replay_blocks > 0 {
                        let drop_n = guard.swa_branch_replay_blocks.min(matched_chain.len());
                        for _ in 0..drop_n {
                            if let Some((idx, n_ids)) = matched_chain.pop() {
                                guard.unpin_node(idx);
                                block_ids.truncate(block_ids.len() - n_ids);
                                matched_nodes -= 1;
                            }
                        }
                    } else {
                        while let Some(&(idx, n_ids)) = matched_chain.last() {
                            if guard.node_has_valid_swa(&guard.nodes[idx]) {
                                break;
                            }
                            guard.unpin_node(idx);
                            matched_chain.pop();
                            block_ids.truncate(block_ids.len() - n_ids);
                            matched_nodes -= 1;
                        }
                    }
                    if let Some(&(new_leaf, _)) = matched_chain.last() {
                        current = new_leaf;
                        let node = &guard.nodes[new_leaf];
                        leaf_anchor_block_id = node
                            .lease
                            .as_ref()
                            .and_then(|lease| lease.ids().first().copied());
                        leaf_aux_id = node.aux_lease.as_ref().map(|aux| aux.ids()[0]);
                    } else {
                        current = 0;
                        leaf_anchor_block_id = None;
                        leaf_aux_id = None;
                    }
                }
            }
        }

        if guard.requires_leaf_aux && current != 0 && guard.nodes[current].aux_lease.is_none() {
            while let Some(&(idx, n_ids)) = matched_chain.last() {
                if guard.nodes[idx].aux_lease.is_some() {
                    break;
                }
                guard.unpin_node(idx);
                matched_chain.pop();
                block_ids.truncate(block_ids.len() - n_ids);
                matched_nodes -= 1;
            }
            if let Some(&(new_leaf, _)) = matched_chain.last() {
                current = new_leaf;
                let node = &guard.nodes[new_leaf];
                leaf_anchor_block_id = node
                    .lease
                    .as_ref()
                    .and_then(|lease| lease.ids().first().copied());
                leaf_aux_id = node.aux_lease.as_ref().map(|aux| aux.ids()[0]);
            } else {
                current = 0;
                leaf_anchor_block_id = None;
                leaf_aux_id = None;
            }
        }

        if current != 0 {
            guard.nodes[current].leaf_pin_count += 1;
        }

        let matched_tokens = (matched_nodes * block_tokens) as u32;
        PrefixLease {
            tree: Arc::clone(&self.inner),
            leaf_node: current,
            block_ids,
            matched_nodes,
            matched_tokens,
            leaf_aux_id,
            leaf_anchor_block_id,
            retained_blocks: Vec::new(),
            replaced_block_ids: Vec::new(),
        }
    }

    /// Insert or deduplicate full `block_tokens` chunks starting after `existing_lease`,
    /// consuming `new_node_blocks` (one [`BlockLease`] of `pages_per_node` pages per new chunk)
    /// and returning an extended [`PrefixLease`] covering the full prefix.
    ///
    /// If another request concurrently inserted any of the same nodes, the duplicate
    /// [`BlockLease`] in `new_node_blocks` drops immediately and returns its physical IDs
    /// to [`BlockPool`].
    pub fn extend_prefix(
        &self,
        existing_lease: PrefixLease,
        extension_tokens: &[i32],
        new_node_blocks: Vec<BlockLease>,
    ) -> Result<PrefixLease, KvError> {
        self.extend_prefix_with_options(
            existing_lease,
            extension_tokens,
            new_node_blocks,
            None,
            true,
        )
    }

    /// Insert DRAM-reloaded prefix blocks, tagging `swa_valid = false` when Host DRAM skipped
    /// SWA KV pages (`XENGINE_DRAM_SKIP_SWA=1`) so subsequent prefix matches automatically replay
    /// the trailing SWA window.
    pub fn extend_prefix_from_dram(
        &self,
        existing_lease: PrefixLease,
        extension_tokens: &[i32],
        new_node_blocks: Vec<BlockLease>,
        swa_valid: bool,
    ) -> Result<PrefixLease, KvError> {
        self.extend_prefix_with_options(
            existing_lease,
            extension_tokens,
            new_node_blocks,
            None,
            swa_valid,
        )
    }

    /// Insert or deduplicate full `block_tokens` chunks with optional 1:1 auxiliary recurrent
    /// checkpoint leases (`new_aux_leases`).
    pub fn extend_prefix_with_aux(
        &self,
        existing_lease: PrefixLease,
        extension_tokens: &[i32],
        new_node_blocks: Vec<BlockLease>,
        new_aux_leases: Option<Vec<BlockLease>>,
    ) -> Result<PrefixLease, KvError> {
        self.extend_prefix_with_options(
            existing_lease,
            extension_tokens,
            new_node_blocks,
            new_aux_leases,
            true,
        )
    }

    fn extend_prefix_with_options(
        &self,
        existing_lease: PrefixLease,
        extension_tokens: &[i32],
        new_node_blocks: Vec<BlockLease>,
        new_aux_leases: Option<Vec<BlockLease>>,
        new_swa_valid: bool,
    ) -> Result<PrefixLease, KvError> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let block_tokens = guard.block_tokens;
        let pages_per_node = guard.pages_per_node;
        if extension_tokens.len() != new_node_blocks.len() * block_tokens {
            return Err(KvError::MisalignedPromotion(format!(
                "extension_tokens len {} != {} nodes * {}",
                extension_tokens.len(),
                new_node_blocks.len(),
                block_tokens
            )));
        }
        for lease in &new_node_blocks {
            if lease.ids().len() != pages_per_node {
                return Err(KvError::MisalignedPromotion(format!(
                    "each promoted BlockLease must own {pages_per_node} pages, got {}",
                    lease.ids().len()
                )));
            }
        }
        if let Some(ref aux_vec) = new_aux_leases {
            if aux_vec.len() != new_node_blocks.len() {
                return Err(KvError::MisalignedPromotion(format!(
                    "new_aux_leases len {} != new_node_blocks len {}",
                    aux_vec.len(),
                    new_node_blocks.len()
                )));
            }
            let mut seen_anchors = HashSet::with_capacity(new_node_blocks.len());
            let mut seen_slots = HashSet::with_capacity(aux_vec.len());
            for (block_lease, aux) in new_node_blocks.iter().zip(aux_vec.iter()) {
                if aux.ids().len() != 1 {
                    return Err(KvError::MisalignedPromotion(
                        "each promoted aux BlockLease must own exactly 1 slot".to_owned(),
                    ));
                }
                let anchor = block_lease.ids()[0];
                let slot = aux.ids()[0];
                if !seen_anchors.insert(anchor)
                    || !seen_slots.insert(slot)
                    || guard.alias_table.recurrent_slot_for_block(anchor).is_some()
                    || guard.alias_table.anchor_for_recurrent_slot(slot).is_some()
                {
                    return Err(KvError::InvalidGeometry(format!(
                        "hybrid alias collision for anchor_block_id={anchor} / aux_slot={slot}"
                    )));
                }
            }
        }

        let mut current = existing_lease.leaf_node;
        if current != 0 {
            guard.nodes[current].leaf_pin_count =
                guard.nodes[current].leaf_pin_count.saturating_sub(1);
        }
        let mut block_ids = existing_lease.block_ids.clone();
        let mut matched_nodes = existing_lease.matched_nodes;
        let mut leaf_aux_id = existing_lease.leaf_aux_id;
        let mut leaf_anchor_block_id = existing_lease.leaf_anchor_block_id;
        // Consume `existing_lease` without decrementing the ancestor pins we are extending.
        let mut transferred = existing_lease;
        let mut retained_blocks = std::mem::take(&mut transferred.retained_blocks);
        transferred.leaf_node = 0;
        transferred.block_ids.clear();
        drop(transferred);

        let aux_items: Vec<Option<BlockLease>> = match new_aux_leases {
            Some(vec) => vec.into_iter().map(Some).collect(),
            None => (0..new_node_blocks.len()).map(|_| None).collect(),
        };

        let mut stored_hashes = Vec::new();
        let mut replaced_block_ids = Vec::new();
        let emit_hashes = guard.event_sink.is_some();

        for ((chunk, block_lease), aux_lease) in extension_tokens
            .chunks_exact(block_tokens)
            .zip(new_node_blocks)
            .zip(aux_items)
        {
            let existing_child = guard.nodes[current].children.get(chunk).copied();
            if let Some(child_idx) = existing_child {
                let swa_evicted = !guard.node_has_valid_swa(&guard.nodes[child_idx]);
                let can_swap_swa = new_swa_valid
                    && aux_lease.is_none()
                    && guard.nodes[child_idx].aux_lease.is_none();
                let mut kept_exclusive_ids: Option<Vec<i32>> = None;
                if swa_evicted && can_swap_swa {
                    if guard.nodes[child_idx].pin_count == 0 {
                        // Refresh the unpinned SWA-evicted / full-only node with the newly written
                        // SWA-resident block lease so continuations recover full L1 SWA fidelity,
                        // and report the displaced shared page IDs so XeLedger releases them.
                        if let Some(old_lease) = guard.nodes[child_idx].lease.replace(block_lease) {
                            replaced_block_ids.extend_from_slice(old_lease.ids());
                            drop(old_lease);
                        }
                        guard.nodes[child_idx].swa_valid = true;
                    } else {
                        kept_exclusive_ids = Some(block_lease.ids().to_vec());
                        retained_blocks.push(block_lease);
                    }
                } else {
                    drop(block_lease);
                }
                // Heal a previously reclaimed internal checkpoint when a forked or recomputed
                // sequence supplies a fresh `aux_lease` for this existing canonical KV node.
                if kept_exclusive_ids.is_none()
                    && guard.nodes[child_idx].aux_lease.is_none()
                    && let Some(fresh_aux) = aux_lease
                {
                    let tree_ids_owned = guard.nodes[child_idx]
                        .lease
                        .as_ref()
                        .expect("live prefix node owns physical KV pages")
                        .ids()
                        .to_vec();
                    let aux_slot_id = fresh_aux.ids()[0];
                    if guard
                        .alias_table
                        .recurrent_slot_for_block(tree_ids_owned[0])
                        .is_none()
                        && guard
                            .alias_table
                            .anchor_for_recurrent_slot(aux_slot_id)
                            .is_none()
                    {
                        guard
                            .alias_table
                            .insert(&tree_ids_owned, aux_slot_id)
                            .expect("verified unique hybrid alias on checkpoint heal");
                        guard.nodes[child_idx].aux_lease = Some(fresh_aux);
                    }
                }
                let tick = guard.next_tick();
                guard.pin_node(child_idx);
                let child = &mut guard.nodes[child_idx];
                child.hit_count = child.hit_count.saturating_add(1);
                child.last_access_tick = tick;
                let tree_ids = child
                    .lease
                    .as_ref()
                    .expect("live prefix node owns physical KV pages")
                    .ids();
                if let Some(ref ex_ids) = kept_exclusive_ids {
                    block_ids.extend_from_slice(ex_ids);
                    leaf_anchor_block_id = ex_ids.first().copied();
                } else {
                    block_ids.extend_from_slice(tree_ids);
                    leaf_anchor_block_id = tree_ids.first().copied();
                }
                leaf_aux_id = child.aux_lease.as_ref().map(|aux| aux.ids()[0]);
                matched_nodes += 1;
                current = child_idx;
            } else {
                block_ids.extend_from_slice(block_lease.ids());
                leaf_anchor_block_id = block_lease.ids().first().copied();
                leaf_aux_id = aux_lease.as_ref().map(|aux| aux.ids()[0]);
                if let Some(aux_slot_id) = leaf_aux_id {
                    guard
                        .alias_table
                        .insert(block_lease.ids(), aux_slot_id)
                        .expect("pre-flight validated unique hybrid alias");
                }
                let node_hash = kv_hash::block_hash(&guard.nodes[current].block_hash, chunk);
                if emit_hashes {
                    stored_hashes.push(kv_hash::external_hash(&node_hash));
                }
                let depth_blocks = guard.nodes[current].depth_blocks.saturating_add(1);
                let tick = guard.next_tick();
                let hit_ms = if guard.retention.is_some() {
                    now_unix_ms()
                } else {
                    0
                };
                let key: Box<[i32]> = chunk.into();
                let node = PrefixNode {
                    parent: current,
                    token_key: key.clone(),
                    block_hash: node_hash,
                    depth_blocks,
                    hit_count: 0,
                    was_branch: false,
                    swa_valid: new_swa_valid,
                    children: HashMap::new(),
                    lease: Some(block_lease),
                    aux_lease,
                    pin_count: 1,
                    leaf_pin_count: 0,
                    last_access_tick: tick,
                    last_hit_ms: hit_ms,
                    evicted: false,
                };
                let child_idx = guard.alloc_node(node);
                let parent_node = &mut guard.nodes[current];
                parent_node.children.insert(key, child_idx);
                if current != 0 && parent_node.children.len() > 1 {
                    parent_node.was_branch = true;
                }
                guard.cached_blocks += 1;
                matched_nodes += 1;
                current = child_idx;
            }
        }

        if current != 0 {
            guard.nodes[current].leaf_pin_count += 1;
        }
        let sink = guard.event_sink.clone();
        drop(guard);
        if !stored_hashes.is_empty() {
            if let Some(sink) = sink {
                sink(KvCacheEvent::Stored {
                    block_hashes: stored_hashes,
                    medium: KvMedium::Gpu,
                });
            }
        }

        let matched_tokens = (matched_nodes * block_tokens) as u32;
        Ok(PrefixLease {
            tree: Arc::clone(&self.inner),
            leaf_node: current,
            block_ids,
            matched_nodes,
            matched_tokens,
            leaf_aux_id,
            leaf_anchor_block_id,
            retained_blocks,
            replaced_block_ids,
        })
    }

    /// Resolve the GDN recurrent checkpoint slot aliased to a node's anchor KV Block-ID.
    pub fn resolve_aux_for_kv_block(&self, anchor_kv_block_id: i32) -> Option<i32> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .alias_table
            .recurrent_slot_for_block(anchor_kv_block_id)
    }

    /// Resolve the physical KV page IDs aliased to a GDN recurrent checkpoint slot.
    pub fn resolve_kv_pages_for_aux_slot(&self, aux_slot_id: i32) -> Option<Vec<i32>> {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .alias_table
            .kv_pages_for_recurrent_slot(aux_slot_id)
            .map(|ids| ids.to_vec())
    }

    /// Number of active KV ↔ recurrent-state unified Block-ID aliases in this tree.
    pub fn alias_count(&self) -> usize {
        let guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.alias_table.len()
    }

    /// Reclaim up to `target` recurrent checkpoint slots (`aux_lease`) from non-branching
    /// linear internal nodes while keeping their physical KV pages intact.
    ///
    /// Strictly protects:
    /// - all active leaves (`children.is_empty()`), i.e., every agent session's latest tail;
    /// - all shared fork/branch points (`children.len() > 1 || was_branch`);
    /// - any node pinned as the restore/leaf anchor of a live [`PrefixLease`] (`leaf_pin_count > 0`).
    ///
    /// Among eligible linear internal nodes, prefers completely unpinned (`pin_count == 0`)
    /// non-anchor nodes before periodic sparse anchors (`depth_blocks % 8 == 0`), ordered by
    /// ascending `(hit_count, last_access_tick, node_idx)`.
    pub fn reclaim_internal_aux_leases(&self, target: usize) -> usize {
        const SPARSE_ANCHOR_STRIDE: usize = 8;
        if target == 0 {
            return 0;
        }
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut reclaimed = 0usize;
        while reclaimed < target {
            let candidate = guard
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter(|(_, node)| {
                    !node.evicted
                        && node.aux_lease.is_some()
                        && node.leaf_pin_count == 0
                        && node.children.len() == 1
                        && !node.was_branch
                })
                .min_by_key(|(idx, node)| {
                    let is_pinned_ancestor = u8::from(node.pin_count > 0);
                    let is_sparse_anchor = u8::from(node.depth_blocks % SPARSE_ANCHOR_STRIDE == 0);
                    (
                        is_pinned_ancestor,
                        is_sparse_anchor,
                        node.hit_count,
                        node.last_access_tick,
                        *idx,
                    )
                })
                .map(|(idx, _)| idx);
            let Some(victim_idx) = candidate else {
                break;
            };
            let anchor_id = guard.nodes[victim_idx]
                .lease
                .as_ref()
                .and_then(|kv| kv.ids().first().copied());
            let aux_lease = guard.nodes[victim_idx].aux_lease.take();
            if aux_lease.is_some() {
                if let Some(anchor_block_id) = anchor_id {
                    guard.alias_table.remove_by_anchor(anchor_block_id);
                }
                guard.internal_aux_reclaims += 1;
                reclaimed += 1;
                drop(aux_lease);
            }
        }
        reclaimed
    }

    /// Evict up to `target_blocks` unpinned leaf nodes in strict LRU order without allocating
    /// unused token paths.
    pub fn evict_lru(&self, target_blocks: usize) -> usize {
        self.evict_lru_victims_with_paths(target_blocks, false)
            .len()
    }

    /// Evict up to `target_blocks` unpinned leaf nodes in strict LRU order, returning each
    /// victim's full token path and live HBM [`BlockLease`] so callers can safely offload
    /// KV bytes to Host DRAM before dropping the lease back to the HBM pool.
    pub fn evict_lru_victims(&self, target_blocks: usize) -> Vec<PrefixVictim> {
        self.evict_lru_victims_with_paths(target_blocks, true)
    }

    fn evict_lru_victims_with_paths(
        &self,
        target_blocks: usize,
        include_token_paths: bool,
    ) -> Vec<PrefixVictim> {
        let mut guard = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let (victims, removed_hashes) =
            guard.evict_lru_victims_inner(target_blocks, include_token_paths);
        let sink = guard.event_sink.clone();
        drop(guard);
        if !removed_hashes.is_empty() {
            if let Some(sink) = sink {
                sink(KvCacheEvent::Removed {
                    block_hashes: removed_hashes,
                    medium: KvMedium::Gpu,
                });
            }
        }
        victims
    }
}

/// RAII handle pinning a matched chain of prefix nodes inside [`PrefixTree`].
///
/// Dropping `PrefixLease` decrements `pin_count` along the ancestor chain without panicking
/// even if a thread unwinds.
pub struct PrefixLease {
    tree: Arc<Mutex<PrefixTreeInner>>,
    leaf_node: usize,
    block_ids: Vec<i32>,
    matched_nodes: usize,
    matched_tokens: u32,
    leaf_aux_id: Option<i32>,
    leaf_anchor_block_id: Option<i32>,
    retained_blocks: Vec<BlockLease>,
    replaced_block_ids: Vec<i32>,
}

impl PrefixLease {
    pub fn block_ids(&self) -> &[i32] {
        &self.block_ids
    }

    /// Node index of the matched prefix leaf in [`PrefixTree`] (`0` if empty).
    ///
    /// Live leases sharing the same non-zero `leaf_node_id` with `!has_retained_blocks()`
    /// pin the same ancestor chain (`pin_count >= 2`), so their `block_ids()` are identical.
    pub fn leaf_node_id(&self) -> usize {
        self.leaf_node
    }

    pub fn matched_nodes(&self) -> usize {
        self.matched_nodes
    }

    pub fn matched_tokens(&self) -> u32 {
        self.matched_tokens
    }

    pub fn leaf_aux_id(&self) -> Option<i32> {
        self.leaf_aux_id
    }

    /// Canonical unified Block-ID of the matched leaf node (`kv_page_ids[0]` of the leaf),
    /// directly resolving to `leaf_aux_id()` in [`PrefixTree::resolve_aux_for_kv_block`].
    pub fn leaf_anchor_block_id(&self) -> Option<i32> {
        self.leaf_anchor_block_id
    }

    /// Shared KV page IDs displaced and dropped back to `BlockPool` during this `extend_prefix*`
    /// call when an unpinned SWA-evicted / full-only node was refreshed with new SWA-resident pages.
    pub fn replaced_block_ids(&self) -> &[i32] {
        &self.replaced_block_ids
    }

    /// Sequence-exclusive KV page IDs held privately on this lease (not promoted into shared tree
    /// state because the matching node was concurrently pinned by another reader).
    pub fn retained_block_ids(&self) -> Vec<i32> {
        self.retained_blocks
            .iter()
            .flat_map(|lease| lease.ids().iter().copied())
            .collect()
    }

    /// Returns `true` if this lease holds any sequence-exclusive private blocks in `retained_blocks`.
    pub fn has_retained_blocks(&self) -> bool {
        !self.retained_blocks.is_empty()
    }

    /// Returns `true` if `page_id` is held exclusively inside `retained_blocks` on this lease.
    pub fn has_retained_block(&self, page_id: i32) -> bool {
        self.retained_blocks
            .iter()
            .any(|lease| lease.ids().contains(&page_id))
    }
}

impl Drop for PrefixLease {
    fn drop(&mut self) {
        if self.leaf_node == 0 {
            return;
        }
        let mut guard = self
            .tree
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.nodes[self.leaf_node].leaf_pin_count =
            guard.nodes[self.leaf_node].leaf_pin_count.saturating_sub(1);
        let mut cursor = self.leaf_node;
        while cursor != 0 {
            let tick = guard.next_tick();
            let parent = guard.nodes[cursor].parent;
            guard.unpin_node(cursor);
            guard.nodes[cursor].last_access_tick = tick;
            cursor = parent;
        }
        self.leaf_node = 0;
    }
}

/// Prefill replay schedule computed when admitting a prompt against [`KvCacheManager`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillSchedule {
    /// Prefix tokens completely skipped (`0..skipped_tokens` are not executed).
    pub skipped_tokens: u32,
    /// Matched prefix tail tokens (`skipped_tokens..matched_tokens`) re-executed with
    /// `replay_mask = 1` to rebuild private `SwaWindow` and `CompressorTail` state.
    pub replay_tokens: u32,
    /// Uncached prompt suffix tokens (`matched_tokens..prompt_len`) executed with `replay_mask = 0`.
    pub fresh_tokens: u32,
    /// Token IDs scheduled for GPU execution (`prompt[skipped_tokens..]`).
    pub scheduled_tokens: Vec<i32>,
    /// Absolute sequence positions for each entry in `scheduled_tokens`.
    pub scheduled_positions: Vec<i32>,
    /// Per-token replay mask (`1` = SWA/Compressor replay only; `0` = write GlobalAndIndex + SWA).
    pub replay_mask: Vec<u8>,
}

/// Composite RAII handle owning every cache resource for one active request:
/// pinned APC prefix blocks, uncached `GlobalAndIndex` tail blocks, private `SwaWindow`
/// ring pages, and private `CompressorTail` state slot.
pub struct RequestKvHandle {
    prefix_tree: PrefixTree,
    global_pool: BlockPool,
    prefix_lease: Option<PrefixLease>,
    tail_global_blocks: Vec<BlockLease>,
    swa_lease: BlockLease,
    compressor_lease: BlockLease,
    block_tokens: u32,
    schedule: PrefillSchedule,
}

impl RequestKvHandle {
    pub fn schedule(&self) -> &PrefillSchedule {
        &self.schedule
    }

    pub fn matched_prefix_tokens(&self) -> u32 {
        self.prefix_lease
            .as_ref()
            .map_or(0, PrefixLease::matched_tokens)
    }

    /// Assemble the complete ordered `GlobalAndIndex` page table (pinned prefix + tail blocks).
    pub fn global_page_table(&self) -> Vec<i32> {
        let prefix_ids = self
            .prefix_lease
            .as_ref()
            .map_or(&[][..], PrefixLease::block_ids);
        let mut table = Vec::with_capacity(prefix_ids.len() + self.tail_global_blocks.len());
        table.extend_from_slice(prefix_ids);
        for block in &self.tail_global_blocks {
            table.extend_from_slice(block.ids());
        }
        table
    }

    /// Physical `SwaWindow` ring page IDs owned exclusively by this request.
    pub fn swa_page_table(&self) -> &[i32] {
        self.swa_lease.ids()
    }

    /// Exclusive `CompressorTail` slot ID for this request.
    pub fn compressor_slot_id(&self) -> i32 {
        self.compressor_lease.ids()[0]
    }

    /// Allocate additional `GlobalAndIndex` tail blocks as decode grows past the current page
    /// boundary, evicting unpinned prefix cache leaves on demand if needed.
    pub fn ensure_capacity_for_seq_len(&mut self, seq_len_tokens: usize) -> Result<(), KvError> {
        let needed_total = seq_len_tokens.div_ceil(self.block_tokens as usize);
        let current_total = self
            .prefix_lease
            .as_ref()
            .map_or(0, |lease| lease.block_ids().len())
            + self.tail_global_blocks.len();
        if needed_total <= current_total {
            return Ok(());
        }
        let missing = needed_total - current_total;
        let allocated = allocate_with_eviction(&self.global_pool, &self.prefix_tree, missing)?;
        self.tail_global_blocks.extend(allocated.split_individual());
        Ok(())
    }

    /// Promote all newly completed full `block_tokens` chunks from `tail_global_blocks` into the
    /// shared [`PrefixTree`] so subsequent requests can match them.
    pub fn commit_completed_blocks(
        &mut self,
        full_sequence_tokens: &[i32],
    ) -> Result<usize, KvError> {
        let block_tokens = self.block_tokens as usize;
        let prefix_blocks = self
            .prefix_lease
            .as_ref()
            .map_or(0, |lease| lease.block_ids().len());
        let total_full_blocks = full_sequence_tokens.len() / block_tokens;
        if total_full_blocks <= prefix_blocks {
            return Ok(0);
        }
        let promotable = (total_full_blocks - prefix_blocks).min(self.tail_global_blocks.len());
        if promotable == 0 {
            return Ok(0);
        }
        let token_start = prefix_blocks * block_tokens;
        let token_end = (prefix_blocks + promotable) * block_tokens;
        let promoted_blocks: Vec<BlockLease> =
            self.tail_global_blocks.drain(..promotable).collect();
        let previous_lease = self
            .prefix_lease
            .take()
            .expect("RequestKvHandle always holds a PrefixLease");
        match self.prefix_tree.extend_prefix(
            previous_lease,
            &full_sequence_tokens[token_start..token_end],
            promoted_blocks,
        ) {
            Ok(updated_lease) => {
                self.prefix_lease = Some(updated_lease);
                Ok(promotable)
            }
            Err(err) => {
                self.prefix_lease = Some(
                    self.prefix_tree
                        .match_prefix(&full_sequence_tokens[..token_start]),
                );
                Err(err)
            }
        }
    }
}

fn allocate_with_eviction(
    global_pool: &BlockPool,
    prefix_tree: &PrefixTree,
    count: usize,
) -> Result<BlockLease, KvError> {
    if let Some(lease) = global_pool.allocate(count) {
        return Ok(lease);
    }
    let available_before = global_pool.available();
    let deficit_pages = count.saturating_sub(available_before);
    let pages_per_node = prefix_tree.pages_per_node();
    let target_nodes = deficit_pages.div_ceil(pages_per_node);
    prefix_tree.evict_lru(target_nodes);
    global_pool
        .allocate(count)
        .ok_or_else(|| KvError::OutOfBlocks {
            kind: CacheGroupKind::GlobalAndIndex,
            requested: count,
            available: global_pool.available(),
        })
}

/// Unified four-group FlatKV allocator + Automatic Prefix Cache manager.
#[derive(Clone)]
pub struct KvCacheManager {
    global_pool: BlockPool,
    swa_pool: BlockPool,
    compressor_pool: BlockPool,
    prefix_tree: PrefixTree,
    block_tokens: u32,
    swa_window: u32,
    swa_pages_per_seq: usize,
}

impl KvCacheManager {
    pub fn new(
        global_blocks: usize,
        swa_blocks: usize,
        compressor_slots: usize,
        block_tokens: u32,
        swa_window: u32,
        swa_pages_per_seq: usize,
    ) -> Result<Self, KvError> {
        if block_tokens == 0 || swa_window == 0 || swa_pages_per_seq == 0 {
            return Err(KvError::InvalidGeometry(
                "block_tokens, swa_window, and swa_pages_per_seq must all be positive".to_owned(),
            ));
        }
        let min_swa_pages = (swa_window as usize).div_ceil(block_tokens as usize);
        if swa_pages_per_seq < min_swa_pages {
            return Err(KvError::InvalidGeometry(format!(
                "swa_pages_per_seq ({swa_pages_per_seq}) < ceil(swa_window / block_tokens) ({min_swa_pages})"
            )));
        }
        Ok(Self {
            global_pool: BlockPool::new(CacheGroupKind::GlobalAndIndex, global_blocks),
            swa_pool: BlockPool::new(CacheGroupKind::SwaWindow, swa_blocks),
            compressor_pool: BlockPool::new(CacheGroupKind::CompressorTail, compressor_slots),
            prefix_tree: PrefixTree::new(block_tokens)?,
            block_tokens,
            swa_window,
            swa_pages_per_seq,
        })
    }

    pub fn global_pool(&self) -> &BlockPool {
        &self.global_pool
    }

    pub fn swa_pool(&self) -> &BlockPool {
        &self.swa_pool
    }

    pub fn compressor_pool(&self) -> &BlockPool {
        &self.compressor_pool
    }

    pub fn prefix_tree(&self) -> &PrefixTree {
        &self.prefix_tree
    }

    /// Admit a prompt, matching any cached `GlobalAndIndex` prefix, planning the 128-token
    /// SWA/Compressor bounded replay, and acquiring RAII leases across all four cache groups.
    pub fn admit_request(&self, prompt_tokens: &[i32]) -> Result<RequestKvHandle, KvError> {
        if prompt_tokens.is_empty() {
            return Err(KvError::InvalidGeometry(
                "prompt_tokens must not be empty".to_owned(),
            ));
        }
        let prefix_lease = self.prefix_tree.match_prefix(prompt_tokens);
        let matched_blocks = prefix_lease.block_ids().len();
        let total_blocks = prompt_tokens.len().div_ceil(self.block_tokens as usize);
        let uncached_blocks = total_blocks.saturating_sub(matched_blocks);

        // When the entire prompt is an exact multiple of `block_tokens` and matched 100% in the
        // prefix tree (`matched_tokens_raw == prompt_tokens.len()`), `swa_window >= 1` guarantees
        // `replay_tokens = matched_tokens_raw.min(swa_window) >= 1` ending at `prompt_len - 1`,
        // so next-token logits and private SWA/Compressor state are produced with `replay_mask = 1`
        // without ever overwriting any shared `GlobalAndIndex` cached page (`fresh_tokens = 0`).
        let matched_tokens_raw = prefix_lease.matched_tokens();
        let (skipped_tokens, replay_tokens) =
            plan_bounded_replay(matched_tokens_raw, self.swa_window);
        let fresh_tokens = prompt_tokens.len() as u32 - matched_tokens_raw;

        let tail_lease = if uncached_blocks > 0 {
            Some(allocate_with_eviction(
                &self.global_pool,
                &self.prefix_tree,
                uncached_blocks,
            )?)
        } else {
            None
        };

        let swa_lease = self
            .swa_pool
            .allocate(self.swa_pages_per_seq)
            .ok_or_else(|| KvError::OutOfBlocks {
                kind: CacheGroupKind::SwaWindow,
                requested: self.swa_pages_per_seq,
                available: self.swa_pool.available(),
            })?;

        let compressor_lease =
            self.compressor_pool
                .allocate(1)
                .ok_or_else(|| KvError::OutOfBlocks {
                    kind: CacheGroupKind::CompressorTail,
                    requested: 1,
                    available: self.compressor_pool.available(),
                })?;

        let scheduled_start = skipped_tokens as usize;
        let scheduled_tokens = prompt_tokens[scheduled_start..].to_vec();
        let scheduled_positions: Vec<i32> =
            (skipped_tokens as i32..prompt_tokens.len() as i32).collect();
        let mut replay_mask = Vec::with_capacity(scheduled_tokens.len());
        replay_mask.resize(replay_tokens as usize, 1u8);
        replay_mask.resize(scheduled_tokens.len(), 0u8);

        let schedule = PrefillSchedule {
            skipped_tokens,
            replay_tokens,
            fresh_tokens,
            scheduled_tokens,
            scheduled_positions,
            replay_mask,
        };

        let tail_global_blocks = tail_lease
            .map(BlockLease::split_individual)
            .unwrap_or_default();

        Ok(RequestKvHandle {
            prefix_tree: self.prefix_tree.clone(),
            global_pool: self.global_pool.clone(),
            prefix_lease: Some(prefix_lease),
            tail_global_blocks,
            swa_lease,
            compressor_lease,
            block_tokens: self.block_tokens,
            schedule,
        })
    }
}

#[cfg(test)]
mod swa_safe_lru_tests {
    use super::*;

    #[test]
    fn shared_prefix_reuse_after_eight_divergent_decode_tails() {
        let prompt: Vec<i32> = (0..384).collect();
        for (swa_pages, expected) in [(48, 0), (96, 3)] {
            let tree = PrefixTree::new(128).expect("tree");
            tree.set_swa_safe_capacity(Some(swa_pages - 3 * 8));
            let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 64);
            let blocks = (0..3).map(|_| pool.allocate(1).expect("block")).collect();
            let shared = tree
                .extend_prefix(tree.match_prefix(&prompt), &prompt, blocks)
                .expect("shared prefix");
            tree.touch_swa_pages(shared.block_ids());
            drop(shared);
            assert_eq!(tree.match_prefix(&prompt).matched_nodes(), 3);

            // Four 128-token decode pages per branch after leaving the shared window.
            let tails: Vec<_> = (0..8 * 4)
                .map(|_| pool.allocate(1).expect("tail"))
                .collect();
            for page in &tails {
                tree.touch_swa_pages(page.ids());
            }
            assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (expected, expected));
            assert_eq!(tree.match_prefix(&prompt).matched_nodes(), expected);
            assert_eq!(tree.evictable_blocks(), 3);
        }
    }

    #[test]
    fn swa_safe_lru_trims_evicted_terminal_pages_and_restores_pins() {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let tree = PrefixTree::new(4).expect("tree");
        tree.set_swa_safe_capacity(Some(2));

        let prompt: Vec<i32> = (1..=12).collect(); // 3 blocks of 4 tokens
        let empty = tree.match_prefix(&prompt);
        let blocks: Vec<BlockLease> = (0..3).map(|_| pool.allocate(1).expect("block")).collect();
        let pids: Vec<i32> = blocks.iter().map(|b| b.ids()[0]).collect();
        let lease = tree.extend_prefix(empty, &prompt, blocks).expect("extend");
        assert_eq!(lease.matched_nodes(), 3);
        drop(lease);

        // Touch all 3 pages in order: LRU cap=2 retains [pids[1], pids[2]], evicting pids[0].
        tree.touch_swa_pages(&pids);
        assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (3, 3));
        let full = tree.match_prefix(&prompt);
        assert_eq!(full.matched_nodes(), 3);
        drop(full);

        // Touch 2 unrelated pages: evicts pids[1] and pids[2] from SWA safe LRU.
        tree.touch_swa_pages(&[100, 101]);
        assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (0, 0));
        let trimmed = tree.match_prefix(&prompt);
        assert_eq!(trimmed.matched_nodes(), 0);
        drop(trimmed);
        // Trimmed nodes must not leak pin_count (all 3 remain evictable).
        assert_eq!(tree.evictable_blocks(), 3);

        // Re-touch only pids[1] (middle block): match trims node 2 and stops at node 1.
        tree.touch_swa_pages(&[pids[1]]);
        assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (2, 2));
        let partial = tree.match_prefix(&prompt);
        assert_eq!(partial.matched_nodes(), 2);
        assert_eq!(partial.block_ids(), &pids[..2]);
        assert_eq!(tree.evictable_blocks(), 1); // only node 2 is unpinned
        drop(partial);
        assert_eq!(tree.evictable_blocks(), 3);
    }

    #[test]
    fn swa_safe_lru_refreshes_stale_unpinned_node_on_extend() {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let tree = PrefixTree::new(4).expect("tree");
        tree.set_swa_safe_capacity(Some(2));

        let prompt: Vec<i32> = (1..=12).collect(); // 3 blocks of 4 tokens
        let empty = tree.match_prefix(&prompt);
        let blocks: Vec<BlockLease> = (0..3).map(|_| pool.allocate(1).expect("block")).collect();
        let old_pids: Vec<i32> = blocks.iter().map(|b| b.ids()[0]).collect();
        let lease = tree.extend_prefix(empty, &prompt, blocks).expect("extend");
        drop(lease);

        // Evict all 3 pages from SWA safe LRU while leaving them in the prefix tree.
        tree.touch_swa_pages(&[100, 101]);
        let trimmed = tree.match_prefix(&prompt);
        assert_eq!(trimmed.matched_nodes(), 0);

        // Re-prefill chunk 1 (first 2 blocks) into fresh physical pages.
        let new_blocks: Vec<BlockLease> = (0..2)
            .map(|_| pool.allocate(1).expect("new block"))
            .collect();
        let new_pids: Vec<i32> = new_blocks.iter().map(|b| b.ids()[0]).collect();
        assert_ne!(new_pids, old_pids[..2]);
        tree.touch_swa_pages(&new_pids);

        let refreshed = tree
            .extend_prefix(trimmed, &prompt[..8], new_blocks)
            .expect("refresh extend");
        assert_eq!(refreshed.matched_nodes(), 2);
        // Must keep the newly written SWA-resident pages, not swap back to old SWA-evicted pages.
        assert_eq!(refreshed.block_ids(), &new_pids);
        assert_eq!(refreshed.replaced_block_ids(), &old_pids[..2]);
        assert!(refreshed.retained_block_ids().is_empty());
        // Old 2 pages were dropped back to the pool; tree still holds 3 nodes total (new0, new1, old2).
        assert_eq!(pool.available(), 16 - 3);
        drop(refreshed);

        // Subsequent match sees the refreshed SWA-resident prefix up to node 2 (node 3 still stale).
        let after = tree.match_prefix(&prompt);
        assert_eq!(after.matched_nodes(), 2);
        assert_eq!(after.block_ids(), &new_pids);
        drop(after);
        assert_eq!(tree.evictable_blocks(), 3);
    }

    #[test]
    fn swa_safe_lru_keeps_exclusive_lease_when_evicted_node_is_pinned() {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let tree = PrefixTree::new(4).expect("tree");
        tree.set_swa_safe_capacity(Some(2));

        let prompt: Vec<i32> = (1..=8).collect(); // 2 blocks of 4 tokens
        let empty = tree.match_prefix(&prompt);
        let blocks_a: Vec<BlockLease> = (0..2).map(|_| pool.allocate(1).expect("a")).collect();
        let pids_a: Vec<i32> = blocks_a.iter().map(|b| b.ids()[0]).collect();
        let lease_a = tree
            .extend_prefix(empty, &prompt, blocks_a)
            .expect("extend a");

        // Request A remains active (pin_count == 1) while its SWA pages are evicted.
        tree.touch_swa_pages(&[100, 101]);
        let trimmed_b = tree.match_prefix(&prompt[..4]);
        assert_eq!(trimmed_b.matched_nodes(), 0);

        let blocks_b: Vec<BlockLease> = (0..1).map(|_| pool.allocate(1).expect("b")).collect();
        let pids_b: Vec<i32> = blocks_b.iter().map(|b| b.ids()[0]).collect();
        assert_ne!(pids_b[0], pids_a[0]);
        tree.touch_swa_pages(&pids_b);

        let lease_b = tree
            .extend_prefix(trimmed_b, &prompt[..4], blocks_b)
            .expect("extend b");
        assert_eq!(lease_b.matched_nodes(), 1);
        // Must retain Request B's SWA-resident page, NOT swap onto Request A's SWA-evicted page.
        assert_eq!(lease_b.block_ids(), &pids_b);
        assert!(lease_b.replaced_block_ids().is_empty());
        assert_eq!(lease_b.retained_block_ids(), pids_b);
        assert_eq!(pool.available(), 16 - 3);

        // Dropping lease_b returns its exclusive retained block immediately while lease_a stays valid.
        drop(lease_b);
        assert_eq!(pool.available(), 16 - 2);
        assert_eq!(lease_a.block_ids(), &pids_a);
        drop(lease_a);
        assert_eq!(tree.evictable_blocks(), 2);
    }

    #[test]
    fn soft_pin_evicts_ephemeral_leaves_before_shared_roots() {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let tree = PrefixTree::new(4).expect("tree");
        tree.set_soft_pin_max_depth_tokens(4);

        // Insert a shallow shared root A (depth 4 <= 4) FIRST (older tick).
        let root_a = [1, 2, 3, 4];
        let lease_a = tree
            .extend_prefix(
                tree.match_prefix(&root_a),
                &root_a,
                vec![pool.allocate(1).expect("a")],
            )
            .expect("extend a");
        drop(lease_a);

        // Insert a deeper ephemeral chain B1 -> B2 (depth 8 > 4) SECOND (newer tick).
        let deep_b = [10, 11, 12, 13, 14, 15, 16, 17];
        let lease_b = tree
            .extend_prefix(
                tree.match_prefix(&deep_b),
                &deep_b,
                vec![pool.allocate(1).expect("b1"), pool.allocate(1).expect("b2")],
            )
            .expect("extend b");
        drop(lease_b);

        // Evict 1 leaf -> MUST evict newer deep ephemeral leaf B2, preserving older root A!
        let victims = tree.evict_lru_victims(1);
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].token_path, deep_b);
        assert!(!victims[0].soft_pinned);
        assert_eq!(victims[0].depth_tokens, 8);
        assert_eq!(tree.match_prefix(&root_a).matched_nodes(), 1);
    }

    #[test]
    fn dram_full_only_nodes_back_off_one_swa_replay_block() {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let tree = PrefixTree::new(4).expect("tree");
        tree.set_swa_branch_replay_blocks(1);

        // Attach 3 DRAM-reloaded FULL-only blocks (swa_valid = false).
        let prompt: Vec<i32> = (1..=12).collect();
        let blocks: Vec<BlockLease> = (0..3).map(|_| pool.allocate(1).expect("b")).collect();
        let base = tree.match_full_prefix_bounded(&prompt, 0);
        let lease = tree
            .extend_prefix_from_dram(base, &prompt, blocks, false)
            .expect("dram extend");
        assert_eq!(lease.matched_nodes(), 3);
        drop(lease);

        // Full peek sees all 3 MLA blocks, while SWA-gated peek/match backs off 1 replay block -> 2.
        assert_eq!(tree.peek_full_prefix_bounded(&prompt, 3), 3);
        assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (2, 2));
        let matched = tree.match_prefix_bounded(&prompt, 3);
        assert_eq!(matched.matched_nodes(), 2);
        drop(matched);

        // Once the trailing block is computed freshly with swa_valid = true, exact L1 SWA hit returns 3!
        let base2 = tree.match_full_prefix_bounded(&prompt, 2);
        let refreshed = tree
            .extend_prefix(
                base2,
                &prompt[8..12],
                vec![pool.allocate(1).expect("fresh")],
            )
            .expect("refresh trailing");
        assert_eq!(refreshed.matched_nodes(), 3);
        drop(refreshed);
        assert_eq!(tree.peek_prefix_bounded(&prompt, 3), (3, 3));
    }

    #[test]
    fn belady_retention_evicts_compacted_branch_before_live_branch() {
        use crate::retention::{KvRetentionOp, KvRetentionTable};

        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
        let tree = PrefixTree::with_pages_per_node_and_seed(4, 1, "42").expect("tree");
        let ret = KvRetentionTable::new_shared();
        tree.set_retention_table(Some(Arc::clone(&ret)));

        // Insert older live branch A (tokens 1..=4), then newer branch B (tokens 10..=13).
        let live_a = vec![1, 2, 3, 4];
        let compacted_b = vec![10, 11, 12, 13];
        let l_a = tree
            .extend_prefix(
                tree.match_prefix(&live_a),
                &live_a,
                vec![pool.allocate(1).expect("a")],
            )
            .expect("ext a");
        drop(l_a);
        let l_b = tree
            .extend_prefix(
                tree.match_prefix(&compacted_b),
                &compacted_b,
                vec![pool.allocate(1).expect("b")],
            )
            .expect("ext b");
        drop(l_b);

        // Compute external hash for live_a and acquire branch refcount R=1; compacted_b has R=0.
        let seed = kv_hash::none_hash_for_seed("42");
        let h_a = hash_key_u64(&kv_hash::block_hash(&seed, &live_a));
        let h_b = hash_key_u64(&kv_hash::block_hash(&seed, &compacted_b));
        {
            let mut rt = ret.lock().expect("lock");
            rt.apply(
                KvRetentionOp::BranchAcquire {
                    branch_id: "sess:live".to_owned(),
                    block_hashes: vec![h_a],
                    ttl_ms: 60_000,
                },
                now_unix_ms(),
            );
            rt.apply(
                KvRetentionOp::BranchAcquire {
                    branch_id: "sess:compacted".to_owned(),
                    block_hashes: vec![h_b],
                    ttl_ms: 60_000,
                },
                now_unix_ms(),
            );
            // Simulate compaction releasing branch B back to R=0.
            rt.apply(
                KvRetentionOp::BranchRelease {
                    branch_id: "sess:compacted".to_owned(),
                    block_hashes: vec![h_b],
                },
                now_unix_ms(),
            );
        }

        // Evict 1 leaf -> MUST evict newer compacted_b (R=0) before older live_a (R=1)!
        let victims = tree.evict_lru_victims(1);
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].token_path, compacted_b);
        assert_eq!(tree.match_prefix(&live_a).matched_nodes(), 1);
    }

    #[test]
    fn reclaim_internal_aux_leases_protects_leaves_branches_and_leaf_pins() {
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 64);
        let aux_pool = BlockPool::new(CacheGroupKind::RecurrentState, 32);
        let tree = PrefixTree::new(4).expect("valid tree");
        tree.set_requires_leaf_aux(true);

        // Build a 10-node linear chain N1..N10, then fork at N3 with branch B4.
        let mut chain_a = Vec::new();
        for i in 0..10i32 {
            chain_a.extend_from_slice(&[100 + i, 200 + i, 300 + i, 400 + i]);
        }
        let kv_a: Vec<BlockLease> = (0..10).map(|_| kv_pool.allocate(1).expect("kv")).collect();
        let aux_a: Vec<BlockLease> = (0..10)
            .map(|_| aux_pool.allocate(1).expect("aux"))
            .collect();
        let lease_a = tree
            .extend_prefix_with_aux(tree.match_prefix(&[]), &chain_a, kv_a, Some(aux_a))
            .expect("extend chain_a");
        assert_eq!(lease_a.matched_nodes(), 10);
        assert_eq!(tree.active_aux_count(), 10);

        // Fork at N3 (12 tokens) -> marks N3 `was_branch = true`.
        let mut fork_b = chain_a[..12].to_vec();
        fork_b.extend_from_slice(&[901, 902, 903, 904]);
        let base_b = tree.match_prefix(&fork_b);
        assert_eq!(base_b.matched_nodes(), 3);
        let lease_b = tree
            .extend_prefix_with_aux(
                base_b,
                &fork_b[12..],
                vec![kv_pool.allocate(1).expect("kv b")],
                Some(vec![aux_pool.allocate(1).expect("aux b")]),
            )
            .expect("extend fork_b");
        assert_eq!(tree.active_aux_count(), 11);

        // Hold a leaf pin on N5 while dropping lease_a and lease_b.
        let pin_n5 = tree.match_prefix_bounded(&chain_a, 5);
        assert_eq!(pin_n5.matched_nodes(), 5);
        drop(lease_a);
        drop(lease_b);

        // Protected nodes out of 11:
        //   - N3 (branch fork point: children.len() == 2, was_branch == true)
        //   - N5 (leaf_pin_count == 1)
        //   - N10 (leaf of chain_a)
        //   - B4 (leaf of fork_b)
        // Reclaimable linear internal nodes: N1, N2, N4, N6, N7, N8, N9 (7 total).
        let reclaimed = tree.reclaim_internal_aux_leases(100);
        assert_eq!(reclaimed, 7);
        assert_eq!(tree.internal_aux_reclaims(), 7);
        assert_eq!(tree.active_aux_count(), 4);
        assert_eq!(tree.cached_blocks(), 11); // Zero KV pages evicted!
        assert_eq!(aux_pool.available(), 32 - 4);

        // Full chain_a (N10), fork_b (B4), N3 branch, and N5 leaf-pin ALL still hit with live aux!
        let m_a = tree.match_prefix(&chain_a);
        assert_eq!(m_a.matched_nodes(), 10);
        assert!(m_a.leaf_aux_id().is_some());
        let m_b = tree.match_prefix(&fork_b);
        assert_eq!(m_b.matched_nodes(), 4);
        assert!(m_b.leaf_aux_id().is_some());
        let m_n3 = tree.match_prefix_bounded(&chain_a, 3);
        assert_eq!(m_n3.matched_nodes(), 3);
        assert!(m_n3.leaf_aux_id().is_some());
        drop(m_a);
        drop(m_b);
        drop(m_n3);
        drop(pin_n5);

        // Once pin_n5 is dropped, N5 becomes reclaimable (leaving N3 branch + N10 leaf + B4 leaf).
        assert_eq!(tree.reclaim_internal_aux_leases(10), 1);
        assert_eq!(tree.active_aux_count(), 3);
    }

    #[test]
    fn match_prefix_rolls_back_to_deepest_live_aux_and_heals_on_fork_extend() {
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 64);
        let aux_pool = BlockPool::new(CacheGroupKind::RecurrentState, 32);
        let tree = PrefixTree::new(4).expect("valid tree");
        tree.set_requires_leaf_aux(true);

        // Insert 10-node linear chain N1..N10.
        let mut chain = Vec::new();
        for i in 0..10i32 {
            chain.extend_from_slice(&[10 + i, 20 + i, 30 + i, 40 + i]);
        }
        let kv: Vec<BlockLease> = (0..10).map(|_| kv_pool.allocate(1).expect("kv")).collect();
        let aux: Vec<BlockLease> = (0..10)
            .map(|_| aux_pool.allocate(1).expect("aux"))
            .collect();
        let lease = tree
            .extend_prefix_with_aux(tree.match_prefix(&[]), &chain, kv, Some(aux))
            .expect("extend");
        let n10_aux = lease.leaf_aux_id().expect("n10 aux");
        drop(lease);

        // Reclaim 8 non-anchor linear internal nodes (N1..N7 and N9).
        // Sparse anchor N8 (depth_blocks % 8 == 0) and leaf N10 must survive!
        let reclaimed = tree.reclaim_internal_aux_leases(8);
        assert_eq!(reclaimed, 8);
        assert_eq!(tree.active_aux_count(), 2);

        // 1. Full continuation N1..N10 still hits all 10 nodes!
        assert_eq!(tree.peek_prefix_bounded(&chain, 10), (10, 10));
        let full = tree.match_prefix(&chain);
        assert_eq!(full.matched_nodes(), 10);
        assert_eq!(full.leaf_aux_id(), Some(n10_aux));
        drop(full);

        // 2. Prefix ending at N9 (whose aux was reclaimed) rolls back cleanly to sparse anchor N8!
        assert_eq!(tree.peek_prefix_bounded(&chain, 9), (8, 8));
        let at_n9 = tree.match_prefix_bounded(&chain, 9);
        assert_eq!(at_n9.matched_nodes(), 8);
        let n8_anchor = at_n9.leaf_anchor_block_id().expect("n8 anchor");
        let n8_aux = at_n9.leaf_aux_id().expect("n8 aux");
        assert_eq!(tree.resolve_aux_for_kv_block(n8_anchor), Some(n8_aux));

        // 3. Prefix ending at N5 (before sparse anchor N8) rolls back cleanly to 0 (cold fallback)!
        assert_eq!(tree.peek_prefix_bounded(&chain, 5), (0, 0));
        let at_n5 = tree.match_prefix_bounded(&chain, 5);
        assert_eq!(at_n5.matched_nodes(), 0);
        assert!(at_n5.leaf_aux_id().is_none());
        drop(at_n5);

        // 4. Fork from N8 across existing N9 (recomputed) + new child N10_B:
        //    must heal N9's aux_lease onto N9's existing canonical KV page and protect N9 as branch!
        let mut fork_ext = chain[32..36].to_vec(); // N9 tokens
        fork_ext.extend_from_slice(&[777, 778, 779, 780]); // N10_B tokens
        let healed_aux = aux_pool.allocate(1).expect("heal aux");
        let healed_slot = healed_aux.ids()[0];
        let fork_leaf_aux = aux_pool.allocate(1).expect("fork leaf aux");
        let extended = tree
            .extend_prefix_with_aux(
                at_n9,
                &fork_ext,
                vec![
                    kv_pool.allocate(1).expect("dup n9 kv"),
                    kv_pool.allocate(1).expect("new n10b kv"),
                ],
                Some(vec![healed_aux, fork_leaf_aux]),
            )
            .expect("heal and extend fork");
        assert_eq!(extended.matched_nodes(), 10);
        drop(extended);

        // Verify N9 is now directly matchable with `healed_slot` AND protected from reclamation!
        let check_n9 = tree.match_prefix_bounded(&chain, 9);
        assert_eq!(check_n9.matched_nodes(), 9);
        assert_eq!(check_n9.leaf_aux_id(), Some(healed_slot));
        let n9_anchor = check_n9.leaf_anchor_block_id().expect("n9 anchor");
        assert_eq!(tree.resolve_aux_for_kv_block(n9_anchor), Some(healed_slot));
        drop(check_n9);

        // Reclaiming again can reclaim N8 (linear internal) but MUST NOT reclaim N9 (branch) or leaves!
        assert_eq!(tree.reclaim_internal_aux_leases(10), 1);
        assert_eq!(tree.active_aux_count(), 3); // N9 (branch), N10 (leaf), N10_B (leaf)
    }

    #[test]
    fn reclaim_internal_aux_leases_supports_multi_agent_exceeding_checkpoint_pool() {
        // 4 independent 16-node agents (64 total nodes) sharing only 16 recurrent checkpoints:
        // without internal aux reclamation, 64 nodes would thrash and destroy agent tails;
        // with reclamation, all 4 agents complete and re-hit 100% of their 16-node prefixes
        // with ZERO destructive leaf KV evictions!
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 128);
        let aux_pool = BlockPool::new(CacheGroupKind::RecurrentState, 16);
        let tree = PrefixTree::new(4).expect("valid tree");
        tree.set_requires_leaf_aux(true);

        let agents: Vec<Vec<i32>> = (0..4i32)
            .map(|a| {
                (0..16i32)
                    .flat_map(|n| {
                        [
                            a * 1000 + n * 4,
                            a * 1000 + n * 4 + 1,
                            a * 1000 + n * 4 + 2,
                            a * 1000 + n * 4 + 3,
                        ]
                    })
                    .collect()
            })
            .collect();

        // Simulate chunked prefill (4 nodes/chunk) sequentially across 4 independent agents.
        for agent_tokens in &agents {
            let mut lease = tree.match_prefix(&[]);
            for chunk_idx in 0..4usize {
                let mut kv_leases = Vec::new();
                let mut aux_leases = Vec::new();
                for _ in 0..4 {
                    if aux_pool.available() == 0 {
                        let got = tree.reclaim_internal_aux_leases(1);
                        assert!(
                            got > 0,
                            "expected linear internal aux reclaim without KV eviction"
                        );
                    }
                    kv_leases.push(kv_pool.allocate(1).expect("kv"));
                    aux_leases.push(aux_pool.allocate(1).expect("aux"));
                }
                let start = chunk_idx * 16;
                let end = start + 16;
                lease = tree
                    .extend_prefix_with_aux(
                        lease,
                        &agent_tokens[start..end],
                        kv_leases,
                        Some(aux_leases),
                    )
                    .expect("extend chunk");
            }
            drop(lease);
        }

        // All 64 KV nodes survived intact, while active checkpoints <= 16!
        assert_eq!(tree.cached_blocks(), 64);
        assert!(tree.active_aux_count() <= 16);
        assert!(tree.internal_aux_reclaims() >= 48);

        // Round 2: EVERY SINGLE AGENT hits 100% (16/16 nodes) with a valid tail checkpoint!
        for agent_tokens in &agents {
            let m = tree.match_prefix(agent_tokens);
            assert_eq!(m.matched_nodes(), 16);
            let anchor = m.leaf_anchor_block_id().expect("leaf anchor");
            let slot = m.leaf_aux_id().expect("leaf aux");
            assert_eq!(tree.resolve_aux_for_kv_block(anchor), Some(slot));
        }
    }

    #[test]
    fn reclaim_internal_aux_leases_concurrent_interleaved_agents_and_fork_recovery() {
        use std::collections::{HashMap, HashSet};

        // 4 concurrent agents hold live PrefixLeases simultaneously while extending
        // round-robin chunk-by-chunk across 64 total nodes using only 16 aux slots.
        let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 128);
        let aux_pool = BlockPool::new(CacheGroupKind::RecurrentState, 16);
        let tree = PrefixTree::new(4).expect("valid tree");
        tree.set_requires_leaf_aux(true);

        let agents: Vec<Vec<i32>> = (0..4i32)
            .map(|a| {
                (0..16i32)
                    .flat_map(|n| {
                        [
                            a * 1000 + n * 4,
                            a * 1000 + n * 4 + 1,
                            a * 1000 + n * 4 + 2,
                            a * 1000 + n * 4 + 3,
                        ]
                    })
                    .collect()
            })
            .collect();

        let mut leases: Vec<PrefixLease> = (0..4).map(|_| tree.match_prefix(&[])).collect();
        let mut last_owner_by_slot: HashMap<i32, usize> = HashMap::new();
        let mut cross_agent_recycles = 0usize;

        for chunk_idx in 0..4usize {
            for agent_idx in 0..4usize {
                let mut kv_leases = Vec::new();
                let mut aux_leases = Vec::new();
                for _ in 0..4 {
                    if aux_pool.available() == 0 {
                        let got = tree.reclaim_internal_aux_leases(1);
                        assert!(
                            got > 0,
                            "expected linear internal aux reclaim under concurrent pressure"
                        );
                    }
                    let kv = kv_pool.allocate(1).expect("kv");
                    let aux = aux_pool.allocate(1).expect("aux");
                    let slot = aux.ids()[0];
                    if let Some(&prev_owner) = last_owner_by_slot.get(&slot) {
                        if prev_owner != agent_idx {
                            cross_agent_recycles += 1;
                        }
                    }
                    last_owner_by_slot.insert(slot, agent_idx);
                    kv_leases.push(kv);
                    aux_leases.push(aux);
                }
                let start = chunk_idx * 16;
                let end = start + 16;
                let prev = std::mem::replace(&mut leases[agent_idx], tree.match_prefix(&[]));
                leases[agent_idx] = tree
                    .extend_prefix_with_aux(
                        prev,
                        &agents[agent_idx][start..end],
                        kv_leases,
                        Some(aux_leases),
                    )
                    .expect("extend interleaved chunk");

                // Continuous invariant check: active aux pool bounded, and all active leases
                // retain distinct, valid leaf_aux_id <-> KV anchor mappings.
                assert!(tree.active_aux_count() <= 16);
                let mut live_leaf_slots = HashSet::new();
                for live_lease in &leases {
                    if live_lease.matched_nodes() > 0 {
                        let anchor = live_lease.leaf_anchor_block_id().expect("live anchor");
                        let slot = live_lease.leaf_aux_id().expect("live leaf aux");
                        assert_eq!(tree.resolve_aux_for_kv_block(anchor), Some(slot));
                        assert!(
                            live_leaf_slots.insert(slot),
                            "concurrent agents must never alias live leaf aux slots"
                        );
                    }
                }
            }
        }

        assert!(
            cross_agent_recycles > 0,
            "expected reclaimed internal aux slots to recycle across distinct concurrent agents"
        );
        assert_eq!(tree.cached_blocks(), 64);

        // While all 4 agents STILL hold active leases, a 5th concurrent agent forks from
        // Agent 0 at node 10 (an internal node whose aux_lease was reclaimed under pressure).
        // It must roll back to Agent 0's deepest surviving ancestor, recompute through node 10,
        // heal node 10's aux_lease onto its existing canonical KV page, and branch cleanly.
        let mut fork_tokens = agents[0][..40].to_vec(); // 10 nodes of Agent 0
        fork_tokens.extend_from_slice(&[9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008]);
        let base_fork = tree.match_prefix(&fork_tokens);
        let rolled_back_nodes = base_fork.matched_nodes();
        assert!(
            rolled_back_nodes < 10,
            "expected node 10 aux to be reclaimed under 16-slot pressure, got matched={rolled_back_nodes}"
        );
        if rolled_back_nodes > 0 {
            let anc = base_fork.leaf_anchor_block_id().expect("ancestor anchor");
            let slot = base_fork.leaf_aux_id().expect("ancestor aux");
            assert_eq!(tree.resolve_aux_for_kv_block(anc), Some(slot));
        }

        let remaining_nodes = 12 - rolled_back_nodes;
        let mut fork_kv = Vec::new();
        let mut fork_aux = Vec::new();
        for _ in 0..remaining_nodes {
            if aux_pool.available() == 0 {
                let got = tree.reclaim_internal_aux_leases(1);
                assert!(got > 0, "expected reclaim to make room for concurrent fork");
            }
            fork_kv.push(kv_pool.allocate(1).expect("fork kv"));
            fork_aux.push(aux_pool.allocate(1).expect("fork aux"));
        }
        let healed_branch_slot = fork_aux[10 - rolled_back_nodes - 1].ids()[0];
        let fork_lease = tree
            .extend_prefix_with_aux(
                base_fork,
                &fork_tokens[rolled_back_nodes * 4..],
                fork_kv,
                Some(fork_aux),
            )
            .expect("extend concurrent fork");
        assert_eq!(fork_lease.matched_nodes(), 12);

        // All 5 active leases (4 original agents + 1 concurrent fork) hold 5 distinct live leaf slots!
        let mut all_five = HashSet::new();
        for l in leases.iter().chain(std::iter::once(&fork_lease)) {
            let anc = l.leaf_anchor_block_id().expect("anchor");
            let slot = l.leaf_aux_id().expect("aux");
            assert_eq!(tree.resolve_aux_for_kv_block(anc), Some(slot));
            assert!(all_five.insert(slot));
        }
        assert_eq!(all_five.len(), 5);
        assert_eq!(tree.cached_blocks(), 66); // 64 original + 2 new fork KV blocks, 0 evicted!

        drop(leases);
        drop(fork_lease);

        // Aggressive reclamation after all leases drop must preserve all 5 leaves + healed branch N10!
        let _ = tree.reclaim_internal_aux_leases(100);
        assert_eq!(tree.cached_blocks(), 66);

        let check_branch = tree.match_prefix_bounded(&agents[0], 10);
        assert_eq!(check_branch.matched_nodes(), 10);
        assert_eq!(check_branch.leaf_aux_id(), Some(healed_branch_slot));
        assert_eq!(
            tree.resolve_aux_for_kv_block(check_branch.leaf_anchor_block_id().expect("n10 anchor")),
            Some(healed_branch_slot)
        );
        drop(check_branch);

        let mut post_reclaim_leaf_slots = HashSet::new();
        for (idx, tok) in agents
            .iter()
            .chain(std::iter::once(&fork_tokens))
            .enumerate()
        {
            let expected_nodes = if idx < 4 { 16 } else { 12 };
            let m = tree.match_prefix(tok);
            assert_eq!(m.matched_nodes(), expected_nodes);
            let anc = m.leaf_anchor_block_id().expect("post-reclaim anchor");
            let slot = m.leaf_aux_id().expect("post-reclaim aux");
            assert_eq!(tree.resolve_aux_for_kv_block(anc), Some(slot));
            assert!(post_reclaim_leaf_slots.insert(slot));
        }
        assert_eq!(post_reclaim_leaf_slots.len(), 5);
    }

    #[test]
    fn eviction_policies_differentiate_stale_hit_leaves_vs_fresh_active_tails() {
        // Construct identical hot-cache state under LegacySoftPin, RecencySoftPin, and StrictLru:
        //   1. Shallow root R (depth 4 <= soft_pin=4, oldest tick)
        //   2. Stale finished deep chain S (depth 8 > 4, hit_count=1 from an old session)
        //   3. Fresh active agent deep chain A (depth 8 > 4, hit_count=0, brand-new tick)
        let shallow_root = [1, 2, 3, 4];
        let stale_chain = [10, 11, 12, 13, 14, 15, 16, 17];
        let active_chain = [20, 21, 22, 23, 24, 25, 26, 27];

        let run_case = |policy: PrefixEvictionPolicy| -> (Vec<i32>, PrefixEvictionStats) {
            let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
            let tree = PrefixTree::new(4).expect("tree");
            tree.set_soft_pin_max_depth_tokens(4);
            tree.set_eviction_policy(policy);

            let l_r = tree
                .extend_prefix(
                    tree.match_prefix(&shallow_root),
                    &shallow_root,
                    vec![pool.allocate(1).expect("r")],
                )
                .expect("root");
            drop(l_r);

            let l_s = tree
                .extend_prefix(
                    tree.match_prefix(&stale_chain),
                    &stale_chain,
                    vec![pool.allocate(1).expect("s1"), pool.allocate(1).expect("s2")],
                )
                .expect("stale");
            drop(l_s);
            // Simulate old session receiving 1 reuse hit (`hit_count = 1`) before finishing.
            let hit_s = tree.match_prefix(&stale_chain);
            assert_eq!(hit_s.matched_nodes(), 2);
            drop(hit_s);

            // Brand-new active agent leaf (`hit_count = 0`, newest `last_access_tick`).
            let l_a = tree
                .extend_prefix(
                    tree.match_prefix(&active_chain),
                    &active_chain,
                    vec![pool.allocate(1).expect("a1"), pool.allocate(1).expect("a2")],
                )
                .expect("active");
            drop(l_a);

            let victims = tree.evict_lru_victims(1);
            assert_eq!(victims.len(), 1);
            (victims[0].token_path.clone(), tree.eviction_stats())
        };

        // LegacySoftPin: stale hit>0 leaf stays soft-pinned, so the brand-new active leaf is mis-evicted!
        let (v_legacy, st_legacy) = run_case(PrefixEvictionPolicy::LegacySoftPin);
        assert_eq!(v_legacy, active_chain);
        assert_eq!(st_legacy.unhit_leaves, 1);
        assert_eq!(st_legacy.reused_leaves, 0);
        assert_eq!(st_legacy.soft_pinned_leaves, 0);

        // RecencySoftPin: protects shallow root R, evicts stale deep hit>0 leaf S, spares active leaf A!
        let (v_recency, st_recency) = run_case(PrefixEvictionPolicy::RecencySoftPin);
        assert_eq!(v_recency, stale_chain);
        assert_eq!(st_recency.unhit_leaves, 0);
        assert_eq!(st_recency.reused_leaves, 1);
        assert_eq!(st_recency.soft_pinned_leaves, 0);

        // StrictLru: evicts oldest leaf regardless of depth -> shallow root R is evicted first.
        let (v_lru, st_lru) = run_case(PrefixEvictionPolicy::StrictLru);
        assert_eq!(v_lru, shallow_root);
        assert_eq!(st_lru.unhit_leaves, 1);
        assert_eq!(st_lru.soft_pinned_leaves, 0);
    }

    #[test]
    fn retention_table_attached_never_inverts_eviction_to_mru() {
        let retention = crate::KvRetentionTable::new_shared();
        {
            let mut rt = retention.lock().unwrap_or_else(|p| p.into_inner());
            for _ in 0..32 {
                rt.observe_return_gap_ms(4_000);
            }
        }
        for policy in [
            PrefixEvictionPolicy::LegacySoftPin,
            PrefixEvictionPolicy::RecencySoftPin,
            PrefixEvictionPolicy::StrictLru,
        ] {
            let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
            let tree = PrefixTree::new(4).expect("tree");
            tree.set_retention_table(Some(Arc::clone(&retention)));
            tree.set_soft_pin_max_depth_tokens(4);
            tree.set_eviction_policy(policy);

            // Older deep chain (simulating finished session from 120s ago).
            let old_chain = [100, 101, 102, 103, 104, 105, 106, 107];
            let l_old = tree
                .extend_prefix(
                    tree.match_prefix(&old_chain),
                    &old_chain,
                    vec![pool.allocate(1).expect("o1"), pool.allocate(1).expect("o2")],
                )
                .expect("old");
            drop(l_old);
            {
                let mut inner = tree.inner.lock().unwrap_or_else(|p| p.into_inner());
                for node in inner.nodes.iter_mut().skip(1) {
                    node.last_hit_ms = node.last_hit_ms.saturating_sub(120_000);
                }
            }

            // Fresh active deep chain (just created 0ms ago).
            let fresh_chain = [200, 201, 202, 203, 204, 205, 206, 207];
            let l_fresh = tree
                .extend_prefix(
                    tree.match_prefix(&fresh_chain),
                    &fresh_chain,
                    vec![pool.allocate(1).expect("f1"), pool.allocate(1).expect("f2")],
                )
                .expect("fresh");
            drop(l_fresh);

            let victims = tree.evict_lru_victims(1);
            assert_eq!(victims.len(), 1);
            assert_eq!(
                victims[0].token_path, old_chain,
                "policy {policy:?} with KvRetentionTable must evict 120s-old leaf, never fresh active leaf"
            );
        }

        // Verify StrictLru still honors explicit control-plane PinRoot even while ignoring
        // heuristic soft-pin depth/hit tiers.
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
        let tree = PrefixTree::new(4).expect("tree");
        let pin_tbl = crate::KvRetentionTable::new_shared();
        tree.set_retention_table(Some(Arc::clone(&pin_tbl)));
        tree.set_soft_pin_max_depth_tokens(65_536);
        tree.set_eviction_policy(PrefixEvictionPolicy::StrictLru);

        let pinned_root = [301, 302, 303, 304];
        let l_pin = tree
            .extend_prefix(
                tree.match_prefix(&pinned_root),
                &pinned_root,
                vec![pool.allocate(1).expect("p1")],
            )
            .expect("pin");
        drop(l_pin);
        let root_hash = {
            let inner = tree.inner.lock().unwrap_or_else(|p| p.into_inner());
            hash_key_u64(&inner.nodes[1].block_hash)
        };
        {
            let mut rt = pin_tbl.lock().unwrap_or_else(|p| p.into_inner());
            rt.apply(
                crate::KvRetentionOp::PinRoot {
                    block_hashes: vec![root_hash],
                },
                1_000,
            );
        }

        let unpinned_leaf = [401, 402, 403, 404];
        let l_unp = tree
            .extend_prefix(
                tree.match_prefix(&unpinned_leaf),
                &unpinned_leaf,
                vec![pool.allocate(1).expect("u1")],
            )
            .expect("unp");
        drop(l_unp);

        let victims = tree.evict_lru_victims(1);
        assert_eq!(victims.len(), 1);
        assert_eq!(
            victims[0].token_path, unpinned_leaf,
            "StrictLru must still protect explicit control-plane PinRoot"
        );
    }

    #[test]
    fn branch_acquire_outranks_heuristic_soft_pin_and_demotes_on_ttl_expiry() {
        for policy in [
            PrefixEvictionPolicy::LegacySoftPin,
            PrefixEvictionPolicy::RecencySoftPin,
            PrefixEvictionPolicy::StrictLru,
        ] {
            let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
            let tree = PrefixTree::new(4).expect("tree");
            let tbl = crate::KvRetentionTable::new_shared();
            tree.set_retention_table(Some(Arc::clone(&tbl)));
            tree.set_soft_pin_max_depth_tokens(4);
            tree.set_eviction_policy(policy);

            // 1. Shallow heuristic soft-pinned leaf A (depth 4 <= 4, hit_count=2, R=0).
            let soft_a = [11, 12, 13, 14];
            let la = tree
                .extend_prefix(
                    tree.match_prefix(&soft_a),
                    &soft_a,
                    vec![pool.allocate(1).expect("a")],
                )
                .expect("extend a");
            drop(la);
            for _ in 0..2 {
                let h = tree.match_prefix(&soft_a);
                assert_eq!(h.matched_nodes(), 1);
                drop(h);
            }

            // 2. Deeper explicit BranchAcquire active branch B (depth 8 > 4, R=1, TTL=10s).
            let branch_b = [21, 22, 23, 24, 25, 26, 27, 28];
            let lb = tree
                .extend_prefix(
                    tree.match_prefix(&branch_b),
                    &branch_b,
                    vec![pool.allocate(1).expect("b1"), pool.allocate(1).expect("b2")],
                )
                .expect("extend b");
            drop(lb);
            let b_leaf_hash = {
                let inner = tree.inner.lock().unwrap_or_else(|p| p.into_inner());
                let leaf_idx = inner
                    .nodes
                    .iter()
                    .enumerate()
                    .skip(1)
                    .find(|(_, n)| !n.evicted && n.token_key.as_ref() == [25, 26, 27, 28])
                    .map(|(i, _)| i)
                    .expect("b leaf");
                hash_key_u64(&inner.nodes[leaf_idx].block_hash)
            };
            let now_ms = crate::now_unix_ms();
            {
                let mut rt = tbl.lock().unwrap_or_else(|p| p.into_inner());
                for _ in 0..16 {
                    rt.observe_return_gap_ms(4_000);
                }
                rt.apply(
                    crate::KvRetentionOp::BranchAcquire {
                        branch_id: "active-agent-branch".to_owned(),
                        block_hashes: vec![b_leaf_hash],
                        ttl_ms: 60_000,
                    },
                    now_ms,
                );
            }

            // Active BranchAcquire (tier 2) MUST outrank heuristic soft-pinned leaf A (tier 1 or 0)
            // under ALL policies, including RecencySoftPin and LegacySoftPin!
            let v1 = tree.evict_lru_victims(1);
            assert_eq!(v1.len(), 1);
            assert_eq!(
                v1[0].token_path, soft_a,
                "policy {policy:?}: heuristic soft-pin A must be evicted before active BranchAcquire B"
            );

            // 3. Expire BranchAcquire TTL and add a fresh unhit deep leaf C (newer tick, R=0):
            //    once B's TTL expires, B drops to R=0 and MUST be evicted before newer fresh leaf C!
            {
                let mut rt = tbl.lock().unwrap_or_else(|p| p.into_inner());
                let reaped = rt.reap_expired(now_ms.saturating_add(120_000));
                assert_eq!(reaped, 1);
                assert_eq!(rt.refcount(b_leaf_hash), 0);
            }
            {
                let mut inner = tree.inner.lock().unwrap_or_else(|p| p.into_inner());
                for node in inner.nodes.iter_mut().skip(1) {
                    if !node.evicted {
                        node.last_hit_ms = node.last_hit_ms.saturating_sub(120_000);
                    }
                }
            }
            let fresh_c = [31, 32, 33, 34, 35, 36, 37, 38];
            let lc = tree
                .extend_prefix(
                    tree.match_prefix(&fresh_c),
                    &fresh_c,
                    vec![pool.allocate(1).expect("c1"), pool.allocate(1).expect("c2")],
                )
                .expect("extend c");
            drop(lc);

            let v2 = tree.evict_lru_victims(1);
            assert_eq!(v2.len(), 1);
            assert_eq!(
                v2[0].token_path, branch_b,
                "policy {policy:?}: TTL-expired branch B must demote and evict before newer fresh leaf C"
            );
        }
    }

    #[test]
    fn evictable_blocks_o1_counter_matches_scan_across_lifecycle() {
        let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
        let tree = PrefixTree::new(4).expect("tree");

        let assert_parity = |t: &PrefixTree, label: &str| {
            let scanned = {
                let g = t.inner.lock().unwrap_or_else(|p| p.into_inner());
                g.nodes
                    .iter()
                    .skip(1)
                    .filter(|n| !n.evicted && n.pin_count == 0)
                    .count()
            };
            assert_eq!(
                t.evictable_blocks(),
                scanned,
                "O(1) evictable_blocks mismatch at {label}"
            );
        };

        assert_parity(&tree, "empty");
        let toks_a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let lease_a = tree
            .extend_prefix(
                tree.match_prefix(&toks_a),
                &toks_a,
                vec![
                    pool.allocate(1).expect("a1"),
                    pool.allocate(1).expect("a2"),
                    pool.allocate(1).expect("a3"),
                ],
            )
            .expect("extend a");
        assert_eq!(tree.evictable_blocks(), 0);
        assert_parity(&tree, "pinned a");

        // Grab physical page IDs before dropping so we can exercise SWA-safe LRU trimming.
        let pids = lease_a.block_ids().to_vec();
        // Second reader pins the same chain.
        let lease_a2 = tree.match_prefix(&toks_a);
        assert_eq!(tree.evictable_blocks(), 0);
        assert_parity(&tree, "double pinned a");

        // Drop one lease: still pinned by lease_a2.
        drop(lease_a);
        assert_eq!(tree.evictable_blocks(), 0);
        assert_parity(&tree, "single pinned a");

        // Drop second lease: all 3 blocks become evictable.
        drop(lease_a2);
        assert_eq!(tree.evictable_blocks(), 3);
        assert_parity(&tree, "unpinned a");

        // Enable SWA safe LRU to test trim-unpin accounting (only pids[0] is SWA-resident,
        // so matching `toks_a` pins all 3 nodes then trims blocks 1 and 2 back to unpinned).
        tree.set_swa_safe_capacity(Some(1));
        tree.touch_swa_pages(&[pids[0]]);
        let trimmed = tree.match_prefix(&toks_a);
        assert_eq!(trimmed.matched_nodes(), 1);
        assert_eq!(tree.evictable_blocks(), 2);
        assert_parity(&tree, "swa trimmed match");
        drop(trimmed);
        assert_eq!(tree.evictable_blocks(), 3);
        assert_parity(&tree, "after trimmed drop");

        // Evict 2 blocks via fast `evict_lru`.
        assert_eq!(tree.evict_lru(2), 2);
        assert_eq!(tree.evictable_blocks(), 1);
        assert_parity(&tree, "after evict_lru(2)");
    }
}
