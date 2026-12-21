// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Agent branch reference counting ($R$), online return-gap hazard estimation
//! $m(\tau) = \mathbb{E}[G - \tau \mid G \ge \tau]$, and Belady $R$-weighted
//! cache eviction priority shared by `PrefixTree` (HBM L1) and `DramPrefixCache` (L2).

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::kv_hash;

/// Default prior return gap (10 seconds) before enough empirical re-hits are observed.
pub const DEFAULT_PRIOR_RETURN_GAP_MS: f64 = 10_000.0;
/// Default branch lease TTL (5 minutes) to automatically reap crashed agents.
pub const DEFAULT_BRANCH_TTL_MS: u64 = 300_000;
/// Number of log2-spaced millisecond buckets (`0` = <1ms, `k` = [2^(k-1), 2^k) ms).
const GAP_BUCKETS: usize = 32;
/// Decay trigger to keep the return-gap histogram adaptive to workload shifts.
const GAP_DECAY_TRIGGER_WEIGHT: f64 = 4096.0;
/// Maximum number of active branch leases retained before pruning expired/oldest entries.
const MAX_ACTIVE_BRANCHES: usize = 16_384;

/// Canonical 64-bit external block hash (`hash[24..32]` big-endian), matching Nebula `kv_hash::external`.
#[inline]
pub fn hash_key_u64(full_hash: &[u8; 32]) -> u64 {
    u64::from_be_bytes(kv_hash::external_hash(full_hash))
}

/// Parse an external block hash supplied over HTTP/admin control APIs.
///
/// Accepts:
/// - 16-char hex string (Nebula 8-byte external hash, optional `0x` prefix)
/// - 64-char hex string (full 32-byte `sha256_cbor` hash; extracts trailing 8 bytes)
pub fn parse_external_hash_hex(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    match hex.len() {
        16 => u64::from_str_radix(hex, 16).ok(),
        64 => {
            // Reject an invalid first byte cheaply, then let LLVM vectorize the full block.
            let valid = hex.as_bytes()[0].is_ascii_hexdigit()
                && hex.bytes().fold(true, |acc, b| acc & b.is_ascii_hexdigit());
            if !valid {
                return None;
            }
            u64::from_str_radix(&hex[48..64], 16).ok()
        }
        _ => None,
    }
}

/// Current monotonic-friendly wall clock in milliseconds since UNIX epoch.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Online empirical return-gap hazard estimator:
/// $m(\tau) = \mathbb{E}[G - \tau \mid G \ge \tau]$.
#[derive(Debug, Clone)]
pub struct ReturnGapEstimator {
    weights: [f64; GAP_BUCKETS],
    total_weight: f64,
    prior_gap_ms: f64,
}

impl Default for ReturnGapEstimator {
    fn default() -> Self {
        Self::new(DEFAULT_PRIOR_RETURN_GAP_MS)
    }
}

impl ReturnGapEstimator {
    pub fn new(prior_gap_ms: f64) -> Self {
        Self {
            weights: [0.0; GAP_BUCKETS],
            total_weight: 0.0,
            prior_gap_ms: prior_gap_ms.max(1.0),
        }
    }

    #[inline]
    fn bucket_index(gap_ms: u64) -> usize {
        if gap_ms == 0 {
            0
        } else {
            let bits = (u64::BITS - gap_ms.leading_zeros()) as usize;
            bits.min(GAP_BUCKETS - 1)
        }
    }

    #[inline]
    fn bucket_midpoint_ms(idx: usize) -> f64 {
        if idx == 0 {
            0.5
        } else {
            let lo = (1u64 << (idx - 1)) as f64;
            let hi = (1u64 << idx) as f64;
            0.5 * (lo + hi)
        }
    }

    /// Record one observed inter-hit return gap `G` in milliseconds.
    pub fn observe_gap_ms(&mut self, gap_ms: u64) {
        let idx = Self::bucket_index(gap_ms);
        self.weights[idx] += 1.0;
        self.total_weight += 1.0;
        if self.total_weight >= GAP_DECAY_TRIGGER_WEIGHT {
            let mut sum = 0.0;
            for w in &mut self.weights {
                *w *= 0.5;
                sum += *w;
            }
            self.total_weight = sum;
        }
    }

    /// Expected remaining time until next reuse given current idle age `age_ms` ($\tau$).
    ///
    /// Blends empirical tail expectation with a lightweight cold-start prior so early
    /// observations stay smooth and strictly positive (`>= 1.0`).
    pub fn expected_remaining_ms(&self, age_ms: u64) -> f64 {
        let tau = age_ms as f64;
        let start_bucket = Self::bucket_index(age_ms);
        let mut tail_weight = 0.0;
        let mut tail_weighted_rem = 0.0;
        for (idx, &w) in self.weights.iter().enumerate().skip(start_bucket) {
            if w <= 0.0 {
                continue;
            }
            let mid = Self::bucket_midpoint_ms(idx);
            let rem = (mid - tau).max(1.0);
            tail_weight += w;
            tail_weighted_rem += w * rem;
        }
        // Model finite-lifetime sessions honestly: if a block has been idle for `tau` with
        // dwindling empirical survival mass `tail_weight`, it is increasingly likely that the
        // session has already ended, so expected wait until next reuse grows with `tau`
        // (`prior_gap_ms + tau`) rather than shrinking toward zero (which inverted LRU into MRU).
        let prior_rem = self.prior_gap_ms + tau;
        let est = (tail_weighted_rem + prior_rem) / (tail_weight + 1.0);
        est.max(1.0)
    }

    pub fn total_weight(&self) -> f64 {
        self.total_weight
    }
}

/// Control-plane retention mutation applied to `KvRetentionTable` (driven by Nebula
/// `POST /admin/kv/retention` or local scheduler hooks).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvRetentionOp {
    /// Explicitly pin shared system/tool roots so they stay in the highest retention tier.
    PinRoot { block_hashes: Vec<u64> },
    /// Release explicit root pins.
    UnpinRoot { block_hashes: Vec<u64> },
    /// Acquire (or atomically update) branch `branch_id`'s live reference set with TTL.
    ///
    /// Idempotent per `branch_id`: if `branch_id` previously held a different set of blocks,
    /// blocks dropped from the new set automatically have their refcount decremented.
    BranchAcquire {
        branch_id: String,
        block_hashes: Vec<u64>,
        ttl_ms: u64,
    },
    /// Release branch `branch_id`'s reference on `block_hashes` (e.g. compaction diff
    /// $\pi_{\text{old}} \setminus \pi_{\text{new}}$). If `block_hashes` is empty, releases
    /// the entire branch (e.g. `x-agent-branch-finish: true`).
    BranchRelease {
        branch_id: String,
        block_hashes: Vec<u64>,
    },
}

/// Summary returned after applying a [`KvRetentionOp`] or querying retention state.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvRetentionSummary {
    pub affected_hashes: usize,
    pub active_branches: usize,
    pub tracked_hashes: usize,
    pub pinned_roots: usize,
}

#[derive(Debug, Clone)]
struct BranchLease {
    hashes: HashSet<u64>,
    expires_at_ms: u64,
}

/// Shared retention state tracking per-block active branch refcounts ($R_b$),
/// explicit root pins, and the empirical return-gap hazard estimator $m(\tau)$.
#[derive(Debug, Default)]
pub struct KvRetentionTable {
    refcounts: HashMap<u64, u32>,
    branches: HashMap<String, BranchLease>,
    pinned_roots: HashSet<u64>,
    gap_estimator: ReturnGapEstimator,
}

/// Thread-safe handle shared between `xe-server`, `PrefixTree`, and `DramPrefixCache`.
pub type SharedKvRetentionTable = Arc<Mutex<KvRetentionTable>>;

impl KvRetentionTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_shared() -> SharedKvRetentionTable {
        Arc::new(Mutex::new(Self::new()))
    }

    /// Record an observed return gap (in milliseconds) on a cache re-hit.
    pub fn observe_return_gap_ms(&mut self, gap_ms: u64) {
        self.gap_estimator.observe_gap_ms(gap_ms);
    }

    /// Reap expired branch leases whose TTL has elapsed (`expires_at_ms <= now_ms`).
    pub fn reap_expired(&mut self, now_ms: u64) -> usize {
        let expired: Vec<String> = self
            .branches
            .iter()
            .filter(|(_, lease)| lease.expires_at_ms <= now_ms)
            .map(|(k, _)| k.clone())
            .collect();
        let mut released_hashes = 0usize;
        for branch_id in expired {
            if let Some(lease) = self.branches.remove(&branch_id) {
                for h in lease.hashes {
                    Self::dec_ref(&mut self.refcounts, h);
                    released_hashes += 1;
                }
            }
        }
        released_hashes
    }

    fn inc_ref(refcounts: &mut HashMap<u64, u32>, hash: u64) {
        let entry = refcounts.entry(hash).or_insert(0);
        *entry = entry.saturating_add(1);
    }

    fn dec_ref(refcounts: &mut HashMap<u64, u32>, hash: u64) {
        if let Some(cnt) = refcounts.get_mut(&hash) {
            if *cnt <= 1 {
                refcounts.remove(&hash);
            } else {
                *cnt -= 1;
            }
        }
    }

    /// Apply a retention control operation at timestamp `now_ms`.
    pub fn apply(&mut self, op: KvRetentionOp, now_ms: u64) -> KvRetentionSummary {
        self.reap_expired(now_ms);
        let affected_hashes = match op {
            KvRetentionOp::PinRoot { block_hashes } => {
                let mut n = 0usize;
                for h in block_hashes {
                    if self.pinned_roots.insert(h) {
                        n += 1;
                    }
                }
                n
            }
            KvRetentionOp::UnpinRoot { block_hashes } => {
                let mut n = 0usize;
                for h in block_hashes {
                    if self.pinned_roots.remove(&h) {
                        n += 1;
                    }
                }
                n
            }
            KvRetentionOp::BranchAcquire {
                branch_id,
                block_hashes,
                ttl_ms,
            } => {
                let eff_ttl = if ttl_ms == 0 {
                    DEFAULT_BRANCH_TTL_MS
                } else {
                    ttl_ms
                };
                let expires_at_ms = now_ms.saturating_add(eff_ttl);
                let new_set: HashSet<u64> = block_hashes.into_iter().collect();
                let mut changed = 0usize;
                if let Some(existing) = self.branches.get_mut(&branch_id) {
                    let removed: Vec<u64> = existing
                        .hashes
                        .iter()
                        .copied()
                        .filter(|h| !new_set.contains(h))
                        .collect();
                    let added: Vec<u64> = new_set
                        .iter()
                        .copied()
                        .filter(|h| !existing.hashes.contains(h))
                        .collect();
                    for h in removed {
                        existing.hashes.remove(&h);
                        Self::dec_ref(&mut self.refcounts, h);
                        changed += 1;
                    }
                    for h in added {
                        existing.hashes.insert(h);
                        Self::inc_ref(&mut self.refcounts, h);
                        changed += 1;
                    }
                    existing.expires_at_ms = expires_at_ms;
                } else {
                    if self.branches.len() >= MAX_ACTIVE_BRANCHES
                        && let Some(oldest_id) = self
                            .branches
                            .iter()
                            .min_by_key(|(_, l)| l.expires_at_ms)
                            .map(|(k, _)| k.clone())
                        && let Some(old_lease) = self.branches.remove(&oldest_id)
                    {
                        for h in old_lease.hashes {
                            Self::dec_ref(&mut self.refcounts, h);
                        }
                    }
                    for &h in &new_set {
                        Self::inc_ref(&mut self.refcounts, h);
                        changed += 1;
                    }
                    self.branches.insert(
                        branch_id,
                        BranchLease {
                            hashes: new_set,
                            expires_at_ms,
                        },
                    );
                }
                changed
            }
            KvRetentionOp::BranchRelease {
                branch_id,
                block_hashes,
            } => {
                let mut released = 0usize;
                if block_hashes.is_empty() {
                    if let Some(lease) = self.branches.remove(&branch_id) {
                        for h in lease.hashes {
                            Self::dec_ref(&mut self.refcounts, h);
                            released += 1;
                        }
                    }
                } else if let Some(lease) = self.branches.get_mut(&branch_id) {
                    for h in block_hashes {
                        if lease.hashes.remove(&h) {
                            Self::dec_ref(&mut self.refcounts, h);
                            released += 1;
                        }
                    }
                    if lease.hashes.is_empty() {
                        self.branches.remove(&branch_id);
                    }
                }
                released
            }
        };
        KvRetentionSummary {
            affected_hashes,
            active_branches: self.branches.len(),
            tracked_hashes: self.refcounts.len(),
            pinned_roots: self.pinned_roots.len(),
        }
    }

    pub fn summary(&self) -> KvRetentionSummary {
        KvRetentionSummary {
            affected_hashes: 0,
            active_branches: self.branches.len(),
            tracked_hashes: self.refcounts.len(),
            pinned_roots: self.pinned_roots.len(),
        }
    }

    #[inline]
    pub fn refcount(&self, hash: u64) -> u32 {
        self.refcounts.get(&hash).copied().unwrap_or(0)
    }

    #[inline]
    pub fn is_pinned_root(&self, hash: u64) -> bool {
        self.pinned_roots.contains(&hash)
    }

    /// Unified 4-tier Belady $R$-weighted eviction priority key `(tier, secondary_score)`:
    /// **smaller key = evicted FIRST**.
    ///
    /// - `tier = 0`: untracked normal leaf (`R == 0 && !soft_pinned && !pinned_root`), ranked by
    ///   `-age_ms` (strict monotone LRU).
    /// - `tier = 1`: untracked heuristic soft-pinned leaf (`R == 0 && soft_pinned && !pinned_root`),
    ///   ranked by `-age_ms` (strict monotone LRU, never outranking explicit `BranchAcquire`).
    /// - `tier = 2`: explicit active branch (`R > 0 && !pinned_root`), ranked by
    ///   $-\frac{m(\tau)}{R_{\text{eff}}}$ in centi-milliseconds (unified Belady scale; higher $R$
    ///   and fresher branches survive longer).
    /// - `tier = 3`: explicitly pinned system/tool root (`PinRoot`).
    #[inline]
    pub fn belady_eviction_key(&self, hash: u64, soft_pinned: bool, age_ms: u64) -> (u8, i64) {
        let r = self.refcount(hash);
        let pinned_root = self.is_pinned_root(hash);
        let tier = if pinned_root {
            3u8
        } else if r > 0 {
            2u8
        } else if soft_pinned {
            1u8
        } else {
            0u8
        };
        if r == 0 && !pinned_root {
            // Untracked sessions (`R == 0`) have no active-branch liveness guarantee:
            // rank monotonically by `-age_ms` (older idle block = smaller key = evicted first)
            // so stale finished sessions never outrank freshly created active agent tails.
            let neg_age = -(age_ms.min((i64::MAX / 2) as u64) as i64);
            return (tier, neg_age);
        }
        let m_tau = self.gap_estimator.expected_remaining_ms(age_ms);
        let r_eff = (r as f64) + if soft_pinned { 1.0 } else { 0.0 };
        let denom = r_eff.max(1.0);
        // Negate so larger expected wait (m(tau)/R) -> smaller key -> evicted earlier.
        let neg_score = (-(m_tau / denom) * 100.0).clamp(i64::MIN as f64 / 2.0, 0.0) as i64;
        (tier, neg_score)
    }

    pub fn expected_remaining_ms(&self, age_ms: u64) -> f64 {
        self.gap_estimator.expected_remaining_ms(age_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_external_hash_accepts_16_and_64_hex_and_matches_u64() {
        let seed = kv_hash::none_hash_for_seed("42");
        let full = kv_hash::block_hash(&seed, &[1, 2, 3, 4]);
        let key = hash_key_u64(&full);
        let hex16 = format!("{key:016x}");
        let hex64: String = full.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(parse_external_hash_hex(&hex16), Some(key));
        assert_eq!(parse_external_hash_hex(&format!("0x{hex16}")), Some(key));
        assert_eq!(parse_external_hash_hex(&hex64), Some(key));
        assert_eq!(parse_external_hash_hex("not-hex"), None);
        assert_eq!(parse_external_hash_hex("abcd"), None);
    }

    #[test]
    fn full_external_hash_validates_every_byte_before_slicing() {
        let hex = format!("{}0123456789aBcDeF", "A".repeat(48));
        assert_eq!(
            parse_external_hash_hex(&format!(" 0X{hex} ")),
            Some(0x0123_4567_89ab_cdef)
        );
        for i in 0..64 {
            let mut invalid = hex.clone();
            invalid.replace_range(i..=i, "g");
            assert_eq!(parse_external_hash_hex(&invalid), None, "byte {i}");
        }
        let mut split = hex;
        split.replace_range(47..49, "é");
        assert_eq!(parse_external_hash_hex(&split), None);
    }

    #[test]
    fn branch_acquire_is_idempotent_and_compaction_release_zeros_stale_diff() {
        let mut tbl = KvRetentionTable::new();
        let s1 = tbl.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "sess1:b0".to_owned(),
                block_hashes: vec![10, 20, 30],
                ttl_ms: 60_000,
            },
            1_000,
        );
        assert_eq!(s1.active_branches, 1);
        assert_eq!(tbl.refcount(10), 1);
        assert_eq!(tbl.refcount(20), 1);
        assert_eq!(tbl.refcount(30), 1);

        // Idempotent retry must not double-count.
        tbl.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "sess1:b0".to_owned(),
                block_hashes: vec![10, 20, 30],
                ttl_ms: 60_000,
            },
            2_000,
        );
        assert_eq!(tbl.refcount(10), 1);

        // Second sub-branch shares root 10 and diverges at 40.
        tbl.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "sess1:b1".to_owned(),
                block_hashes: vec![10, 40],
                ttl_ms: 60_000,
            },
            2_500,
        );
        assert_eq!(tbl.refcount(10), 2);
        assert_eq!(tbl.refcount(40), 1);

        // Compaction on b0 drops stale diff [20, 30] while preserving shared root 10.
        tbl.apply(
            KvRetentionOp::BranchRelease {
                branch_id: "sess1:b0".to_owned(),
                block_hashes: vec![20, 30],
            },
            3_000,
        );
        assert_eq!(tbl.refcount(20), 0);
        assert_eq!(tbl.refcount(30), 0);
        assert_eq!(tbl.refcount(10), 2);

        // Finish b1 releases all its blocks; root 10 drops 2 -> 1.
        tbl.apply(
            KvRetentionOp::BranchRelease {
                branch_id: "sess1:b1".to_owned(),
                block_hashes: Vec::new(),
            },
            3_500,
        );
        assert_eq!(tbl.refcount(40), 0);
        assert_eq!(tbl.refcount(10), 1);
    }

    #[test]
    fn belady_eviction_key_evicts_compacted_zero_ref_before_live_and_prefers_high_r() {
        let mut tbl = KvRetentionTable::new();
        for _ in 0..32 {
            tbl.observe_return_gap_ms(4_000);
        }
        tbl.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "b1".to_owned(),
                block_hashes: vec![100, 200],
                ttl_ms: 60_000,
            },
            1_000,
        );
        tbl.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "b2".to_owned(),
                block_hashes: vec![100],
                ttl_ms: 60_000,
            },
            1_000,
        );
        tbl.apply(
            KvRetentionOp::PinRoot {
                block_hashes: vec![999],
            },
            1_000,
        );

        let k_compacted = tbl.belady_eviction_key(300, false, 500);
        let k_single_branch = tbl.belady_eviction_key(200, false, 500);
        let k_shared_branch = tbl.belady_eviction_key(100, false, 500);
        let k_pinned_root = tbl.belady_eviction_key(999, false, 500);

        // Strict Belady ordering (smaller key = evicted first):
        // compacted (R=0) < single branch (R=1) < shared branch (R=2) < explicit PinRoot.
        assert!(k_compacted < k_single_branch);
        assert!(k_single_branch < k_shared_branch);
        assert!(k_shared_branch < k_pinned_root);
    }

    #[test]
    fn branch_ttl_expiry_reaps_crashed_agent_refcounts() {
        let mut tbl = KvRetentionTable::new();
        tbl.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "crashed:b0".to_owned(),
                block_hashes: vec![77, 88],
                ttl_ms: 5_000,
            },
            10_000,
        );
        assert_eq!(tbl.refcount(77), 1);
        assert_eq!(tbl.reap_expired(14_999), 0);
        assert_eq!(tbl.refcount(77), 1);
        assert_eq!(tbl.reap_expired(15_000), 2);
        assert_eq!(tbl.refcount(77), 0);
        assert_eq!(tbl.refcount(88), 0);
    }

    #[test]
    fn belady_eviction_key_never_inverts_to_mru_for_untracked_or_stale_blocks() {
        let mut tbl = KvRetentionTable::new();
        for _ in 0..32 {
            tbl.observe_return_gap_ms(4_000);
        }
        // Untracked blocks (`R == 0`): older dead session (120s idle) MUST be evicted before
        // a freshly created active agent tail (10ms idle) at both tier=0 and tier=1!
        assert!(
            tbl.belady_eviction_key(10, false, 120_000) < tbl.belady_eviction_key(20, false, 10)
        );
        assert!(tbl.belady_eviction_key(10, true, 120_000) < tbl.belady_eviction_key(20, true, 10));
        // Even for tracked branches (`R == 1`), a stale branch well beyond observed return gaps
        // must have higher expected remaining wait and be evicted before a fresh branch!
        tbl.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "b_stale".to_owned(),
                block_hashes: vec![101],
                ttl_ms: 300_000,
            },
            1_000,
        );
        tbl.apply(
            KvRetentionOp::BranchAcquire {
                branch_id: "b_fresh".to_owned(),
                block_hashes: vec![102],
                ttl_ms: 300_000,
            },
            1_000,
        );
        assert!(
            tbl.belady_eviction_key(101, false, 120_000) < tbl.belady_eviction_key(102, false, 10)
        );
        // Unified 4-tier hierarchy: untracked (0) < heuristic soft-pin (1) < BranchAcquire (2) < PinRoot (3).
        let k_untracked = tbl.belady_eviction_key(300, false, 10);
        let k_soft_pin = tbl.belady_eviction_key(301, true, 10);
        let k_branch = tbl.belady_eviction_key(102, false, 10);
        tbl.apply(
            KvRetentionOp::PinRoot {
                block_hashes: vec![999],
            },
            1_000,
        );
        let k_pin = tbl.belady_eviction_key(999, false, 120_000);
        assert_eq!(k_untracked.0, 0);
        assert_eq!(k_soft_pin.0, 1);
        assert_eq!(k_branch.0, 2);
        assert_eq!(k_pin.0, 3);
        assert!(k_untracked < k_soft_pin);
        assert!(k_soft_pin < k_branch);
        assert!(k_branch < k_pin);
    }
}
