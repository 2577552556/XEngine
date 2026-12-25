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

//! Locked VS-1 safety ledger (`XeLedger`) for physical KV pages, double-buffer
//! `(slot, generation)` fences, and zero-init SHM restore-slot sentinels.
//!
//! Closes the `DelayedAccess ∧ LocalPolicy` impossibility trap before enabling
//! asynchronous ping-pong overlap (T2-1) or asynchronous DRAM KV transfers (T2-4):
//! cancelling a request whose physical KV pages are still referenced by an
//! in-flight GPU/DMA step transitions those pages into `KvPageState::Draining`
//! bound to the active `SlotToken`, rather than returning them immediately to
//! `Free`. Pages re-enter `Free` strictly after `finish_slot(token)` proves the
//! asynchronous step has retired.

use std::collections::VecDeque;
use std::fmt;

/// Generation-stamped double-buffer slot fence `(slot, generation)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotToken {
    pub slot: u8,
    pub generation: u64,
}

/// Lifecycle state of a single double-buffer ring slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Free { last_generation: u64 },
    InflightGpu { generation: u64 },
    AwaitFinish { generation: u64 },
}

/// Reason a physical KV page was permanently quarantined rather than freed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuarantineReason {
    TimeoutUnverified,
    HardwareFault,
    ProtocolAbort,
}

impl QuarantineReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TimeoutUnverified => "timeout_unverified",
            Self::HardwareFault => "hardware_fault",
            Self::ProtocolAbort => "protocol_abort",
        }
    }
}

/// 5-state physical KV page ownership & isolation state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPageState {
    /// Available for fresh allocation; zero owners, zero readers, zero in-flight fences.
    Free,
    /// Exclusively owned by `owner_req`; if `inflight_fence` is `Some`, an async
    /// GPU/DMA step is currently writing/reading this page.
    Private {
        owner_req: u64,
        inflight_fence: Option<SlotToken>,
    },
    /// Promoted to Automatic Prefix Cache; immutable and shared across readers.
    Shared {
        ref_count: u32,
        inflight_readers: u32,
    },
    /// Request cancelled/evicted while `fence` was still in-flight; MUST NOT be
    /// reallocated until `finish_slot(fence)` completes.
    Draining { fence: SlotToken },
    /// Permanently fenced off on unverified timeout or fault; never returns to `Free`.
    Quarantined { reason: QuarantineReason },
}

/// Fatal production-grade precondition or invariant violation in [`XeLedger`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LedgerViolation {
    InvalidConfig {
        detail: String,
    },
    PageOutOfBounds {
        page_id: i32,
        capacity: usize,
    },
    IllegalPageTransition {
        page_id: i32,
        from: &'static str,
        action: &'static str,
    },
    OwnerMismatch {
        page_id: i32,
        expected_req: u64,
        got_req: u64,
    },
    PrematureFreeWhileInflight {
        page_id: i32,
        fence: SlotToken,
    },
    SlotWarHazard {
        slot: u8,
        active_generation: u64,
    },
    StaleSlotGeneration {
        slot: u8,
        expected_generation: u64,
        got_generation: u64,
    },
    ZeroInitRestoreSentinelCollision {
        raw_slot: i32,
    },
    ConservationBroken {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for LedgerViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { detail } => write!(f, "LedgerViolation::InvalidConfig({detail})"),
            Self::PageOutOfBounds { page_id, capacity } => {
                write!(
                    f,
                    "LedgerViolation::PageOutOfBounds(page_id={page_id}, capacity={capacity})"
                )
            }
            Self::IllegalPageTransition {
                page_id,
                from,
                action,
            } => write!(
                f,
                "LedgerViolation::IllegalPageTransition(page_id={page_id}, from={from}, action={action})"
            ),
            Self::OwnerMismatch {
                page_id,
                expected_req,
                got_req,
            } => write!(
                f,
                "LedgerViolation::OwnerMismatch(page_id={page_id}, expected_req={expected_req}, got_req={got_req})"
            ),
            Self::PrematureFreeWhileInflight { page_id, fence } => write!(
                f,
                "LedgerViolation::PrematureFreeWhileInflight(page_id={page_id}, slot={}, gen={})",
                fence.slot, fence.generation
            ),
            Self::SlotWarHazard {
                slot,
                active_generation,
            } => write!(
                f,
                "LedgerViolation::SlotWarHazard(slot={slot}, active_gen={active_generation})"
            ),
            Self::StaleSlotGeneration {
                slot,
                expected_generation,
                got_generation,
            } => write!(
                f,
                "LedgerViolation::StaleSlotGeneration(slot={slot}, expected_gen={expected_generation}, got_gen={got_generation})"
            ),
            Self::ZeroInitRestoreSentinelCollision { raw_slot } => write!(
                f,
                "LedgerViolation::ZeroInitRestoreSentinelCollision(raw_slot={raw_slot})"
            ),
            Self::ConservationBroken { expected, actual } => write!(
                f,
                "LedgerViolation::ConservationBroken(expected={expected}, actual={actual})"
            ),
        }
    }
}

impl std::error::Error for LedgerViolation {}

/// Snapshot counts across the 5 physical KV page states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LedgerCounts {
    pub free: usize,
    pub private: usize,
    pub shared: usize,
    pub draining: usize,
    pub quarantined: usize,
    pub capacity: usize,
}

/// Structured trace record emitted by [`XeLedger`] for external trace validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerTraceEvent {
    pub trace_id: String,
    pub seq: u64,
    pub action: String,
    pub page_id: Option<i32>,
    pub req_id: Option<u64>,
    pub slot: Option<u8>,
    pub generation: Option<u64>,
    pub apc_enabled: bool,
    pub raw_restore_slot: i32,
    pub inflight_slots: usize,
    pub num_slots: usize,
    pub counts: LedgerCounts,
}

impl LedgerTraceEvent {
    /// Serialize as a single-line JSON record prefixed with `XE_LEDGER_TRACE_JSON:`.
    pub fn to_prefixed_json(&self) -> String {
        let opt_i32 = |v: Option<i32>| match v {
            Some(x) => x.to_string(),
            None => "null".to_string(),
        };
        let opt_u64 = |v: Option<u64>| match v {
            Some(x) => x.to_string(),
            None => "null".to_string(),
        };
        let opt_u8 = |v: Option<u8>| match v {
            Some(x) => x.to_string(),
            None => "null".to_string(),
        };
        format!(
            "XE_LEDGER_TRACE_JSON:{{\"trace_id\":\"{}\",\"seq\":{},\"action\":\"{}\",\"page_id\":{},\"req_id\":{},\"slot\":{},\"generation\":{},\"apc_enabled\":{},\"raw_restore_slot\":{},\"inflight_slots\":{},\"num_slots\":{},\"free\":{},\"private\":{},\"shared\":{},\"draining\":{},\"quarantined\":{},\"capacity\":{}}}",
            self.trace_id,
            self.seq,
            self.action,
            opt_i32(self.page_id),
            opt_u64(self.req_id),
            opt_u8(self.slot),
            opt_u64(self.generation),
            if self.apc_enabled { "true" } else { "false" },
            self.raw_restore_slot,
            self.inflight_slots,
            self.num_slots,
            self.counts.free,
            self.counts.private,
            self.counts.shared,
            self.counts.draining,
            self.counts.quarantined,
            self.counts.capacity,
        )
    }
}

/// Authoritative VS-1 safety ledger unifying physical KV page states, double-buffer
/// `(slot, generation)` fences, and zero-init SHM restore-slot sentinel validation.
#[derive(Debug, Clone)]
pub struct XeLedger {
    pages: Vec<KvPageState>,
    free_queue: VecDeque<i32>,
    in_free_queue: Vec<bool>,
    scratch_release_counts: Vec<u32>,
    counts: LedgerCounts,
    slots: Vec<SlotState>,
    slot_bound_pages: Vec<Vec<i32>>,
    next_slot_cursor: usize,
    apc_enabled: bool,
    last_restore_slot: i32,
    trace_id: Option<String>,
    trace_seq: u64,
    traces: Vec<LedgerTraceEvent>,
}

impl XeLedger {
    /// Construct a new locked [`XeLedger`] with `capacity` physical KV pages and
    /// `num_slots` double-buffer slots (`num_slots >= 1`, `<= 16`).
    pub fn new(
        capacity: usize,
        num_slots: usize,
        apc_enabled: bool,
    ) -> Result<Self, LedgerViolation> {
        if num_slots == 0 || num_slots > 16 {
            return Err(LedgerViolation::InvalidConfig {
                detail: format!("num_slots must be in 1..=16, got {num_slots}"),
            });
        }
        let pages = vec![KvPageState::Free; capacity];
        let free_queue: VecDeque<i32> = (0..capacity as i32).collect();
        let in_free_queue = vec![true; capacity];
        let scratch_release_counts = vec![0u32; capacity];
        let slots = vec![SlotState::Free { last_generation: 0 }; num_slots];
        let slot_bound_pages = vec![Vec::new(); num_slots];
        let counts = LedgerCounts {
            free: capacity,
            private: 0,
            shared: 0,
            draining: 0,
            quarantined: 0,
            capacity,
        };
        Ok(Self {
            pages,
            free_queue,
            in_free_queue,
            scratch_release_counts,
            counts,
            slots,
            slot_bound_pages,
            next_slot_cursor: 0,
            apc_enabled,
            last_restore_slot: -1,
            trace_id: None,
            trace_seq: 0,
            traces: Vec::new(),
        })
    }

    /// Enable structured trace recording under `trace_id`.
    pub fn with_tracing(mut self, trace_id: impl Into<String>) -> Self {
        self.trace_id = Some(trace_id.into());
        self
    }

    /// Update APC mode (e.g. when `ServingEngine::enable_prefix_caching` runs after launch).
    pub fn set_apc_enabled(&mut self, apc_enabled: bool) {
        self.apc_enabled = apc_enabled;
    }

    pub fn capacity(&self) -> usize {
        self.pages.len()
    }

    pub fn free_queue_len(&self) -> usize {
        self.free_queue.len()
    }

    #[inline]
    fn push_free_queue(&mut self, page_id: i32, idx: usize) {
        if !self.in_free_queue[idx] {
            self.in_free_queue[idx] = true;
            self.free_queue.push_back(page_id);
        }
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn apc_enabled(&self) -> bool {
        self.apc_enabled
    }

    pub fn trace_events(&self) -> &[LedgerTraceEvent] {
        &self.traces
    }

    pub fn inflight_slots(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| !matches!(s, SlotState::Free { .. }))
            .count()
    }

    pub fn slot_state(&self, slot: u8) -> Result<SlotState, LedgerViolation> {
        self.slots
            .get(usize::from(slot))
            .copied()
            .ok_or(LedgerViolation::InvalidConfig {
                detail: format!("slot {slot} out of range (num_slots={})", self.slots.len()),
            })
    }

    pub fn page_state(&self, page_id: i32) -> Result<KvPageState, LedgerViolation> {
        let idx = self.page_index(page_id)?;
        Ok(self.pages[idx])
    }

    /// O(1) snapshot across all 5 physical KV page states.
    pub fn counts(&self) -> LedgerCounts {
        self.counts
    }

    fn set_page_state(&mut self, idx: usize, next: KvPageState) {
        match self.pages[idx] {
            KvPageState::Free => self.counts.free -= 1,
            KvPageState::Private { .. } => self.counts.private -= 1,
            KvPageState::Shared { .. } => self.counts.shared -= 1,
            KvPageState::Draining { .. } => self.counts.draining -= 1,
            KvPageState::Quarantined { .. } => self.counts.quarantined -= 1,
        }
        match next {
            KvPageState::Free => self.counts.free += 1,
            KvPageState::Private { .. } => self.counts.private += 1,
            KvPageState::Shared { .. } => self.counts.shared += 1,
            KvPageState::Draining { .. } => self.counts.draining += 1,
            KvPageState::Quarantined { .. } => self.counts.quarantined += 1,
        }
        self.pages[idx] = next;
    }

    /// Production-grade O(1) conservation invariant check executed after every mutation.
    pub fn assert_conservation(&self) -> Result<(), LedgerViolation> {
        let c = self.counts;
        let sum = c.free + c.private + c.shared + c.draining + c.quarantined;
        if sum != c.capacity {
            return Err(LedgerViolation::ConservationBroken {
                expected: c.capacity,
                actual: sum,
            });
        }
        Ok(())
    }

    /// Full O(capacity) scan verifying tracked counts match every physical page entry.
    pub fn verify_full_conservation(&self) -> Result<(), LedgerViolation> {
        let mut free = 0usize;
        let mut private = 0usize;
        let mut shared = 0usize;
        let mut draining = 0usize;
        let mut quarantined = 0usize;
        for state in &self.pages {
            match state {
                KvPageState::Free => free += 1,
                KvPageState::Private { .. } => private += 1,
                KvPageState::Shared { .. } => shared += 1,
                KvPageState::Draining { .. } => draining += 1,
                KvPageState::Quarantined { .. } => quarantined += 1,
            }
        }
        let actual = free + private + shared + draining + quarantined;
        if actual != self.pages.len()
            || free != self.counts.free
            || private != self.counts.private
            || shared != self.counts.shared
            || draining != self.counts.draining
            || quarantined != self.counts.quarantined
        {
            return Err(LedgerViolation::ConservationBroken {
                expected: self.pages.len(),
                actual,
            });
        }
        Ok(())
    }

    /// Acquire the next double-buffer slot in ring order, returning a monotonic
    /// `(slot, generation)` fence token. Fails with `SlotWarHazard` if the slot
    /// is still busy (`InflightGpu` or `AwaitFinish`).
    pub fn acquire_slot(&mut self) -> Result<SlotToken, LedgerViolation> {
        let slot_idx = self.next_slot_cursor % self.slots.len();
        let token = match self.slots[slot_idx] {
            SlotState::Free { last_generation } => SlotToken {
                slot: slot_idx as u8,
                generation: last_generation + 1,
            },
            SlotState::InflightGpu { generation } | SlotState::AwaitFinish { generation } => {
                return Err(LedgerViolation::SlotWarHazard {
                    slot: slot_idx as u8,
                    active_generation: generation,
                });
            }
        };
        self.slots[slot_idx] = SlotState::InflightGpu {
            generation: token.generation,
        };
        self.next_slot_cursor = self.next_slot_cursor.wrapping_add(1);
        self.assert_conservation()?;
        self.record_event("acquire_slot", None, None, Some(token));
        Ok(token)
    }

    /// Transition an `InflightGpu` slot fence to `AwaitFinish`.
    pub fn mark_gpu_done(&mut self, token: SlotToken) -> Result<(), LedgerViolation> {
        let idx = usize::from(token.slot);
        let cur = *self.slots.get(idx).ok_or(LedgerViolation::InvalidConfig {
            detail: format!("slot {} out of range", token.slot),
        })?;
        match cur {
            SlotState::InflightGpu { generation } if generation == token.generation => {
                self.slots[idx] = SlotState::AwaitFinish { generation };
            }
            SlotState::InflightGpu { generation }
            | SlotState::AwaitFinish { generation }
            | SlotState::Free {
                last_generation: generation,
            } => {
                return Err(LedgerViolation::StaleSlotGeneration {
                    slot: token.slot,
                    expected_generation: generation,
                    got_generation: token.generation,
                });
            }
        }
        self.assert_conservation()?;
        self.record_event("gpu_done", None, None, Some(token));
        Ok(())
    }

    /// Retire an `AwaitFinish` slot back to `Free`, clearing fences on live
    /// `Private` pages bound to `token` and draining all `Draining { fence }`
    /// pages bound to `token` back to `Free`.
    pub fn finish_slot(&mut self, token: SlotToken) -> Result<Vec<i32>, LedgerViolation> {
        let idx = usize::from(token.slot);
        let cur = *self.slots.get(idx).ok_or(LedgerViolation::InvalidConfig {
            detail: format!("slot {} out of range", token.slot),
        })?;
        match cur {
            SlotState::AwaitFinish { generation } if generation == token.generation => {
                self.slots[idx] = SlotState::Free {
                    last_generation: generation,
                };
            }
            SlotState::InflightGpu { generation }
            | SlotState::AwaitFinish { generation }
            | SlotState::Free {
                last_generation: generation,
            } => {
                return Err(LedgerViolation::StaleSlotGeneration {
                    slot: token.slot,
                    expected_generation: generation,
                    got_generation: token.generation,
                });
            }
        }

        let bound_len = self.slot_bound_pages[idx].len();
        let mut drained_pages = Vec::new();
        for i in 0..bound_len {
            let pid = self.slot_bound_pages[idx][i];
            let pid_usize = self.page_index(pid)?;
            match self.pages[pid_usize] {
                KvPageState::Private {
                    owner_req,
                    inflight_fence: Some(f),
                } if f == token => {
                    self.pages[pid_usize] = KvPageState::Private {
                        owner_req,
                        inflight_fence: None,
                    };
                }
                KvPageState::Draining { fence } if fence == token => {
                    self.set_page_state(pid_usize, KvPageState::Free);
                    self.push_free_queue(pid, pid_usize);
                    drained_pages.push(pid);
                }
                _ => {}
            }
        }
        self.slot_bound_pages[idx].clear();
        self.assert_conservation()?;
        self.record_event("finish_slot", None, None, Some(token));
        for &pid in &drained_pages {
            self.record_event("drained_to_free", Some(pid), None, Some(token));
        }
        Ok(drained_pages)
    }

    /// Allocate `count` physical KV pages exclusively to `req_id` (`Free -> Private`).
    pub fn allocate_private(
        &mut self,
        req_id: u64,
        count: usize,
    ) -> Result<Vec<i32>, LedgerViolation> {
        if self.counts.free < count {
            return Err(LedgerViolation::IllegalPageTransition {
                page_id: -1,
                from: "pool_exhausted",
                action: "allocate_private",
            });
        }
        let mut allocated = Vec::with_capacity(count);
        while allocated.len() < count {
            let pid = self
                .free_queue
                .pop_front()
                .ok_or(LedgerViolation::ConservationBroken {
                    expected: count,
                    actual: allocated.len(),
                })?;
            let idx = self.page_index(pid)?;
            self.in_free_queue[idx] = false;
            if !matches!(self.pages[idx], KvPageState::Free) {
                continue;
            }
            self.set_page_state(
                idx,
                KvPageState::Private {
                    owner_req: req_id,
                    inflight_fence: None,
                },
            );
            allocated.push(pid);
            self.record_event("allocate_private", Some(pid), Some(req_id), None);
        }
        self.assert_conservation()?;
        Ok(allocated)
    }

    /// Synchronize specific physical page IDs allocated by an external `BlockPool`
    /// (`Free -> Private { owner_req }`). Fails closed if any page is not `Free`.
    pub fn sync_allocate_private(
        &mut self,
        req_id: u64,
        page_ids: &[i32],
    ) -> Result<(), LedgerViolation> {
        for &pid in page_ids {
            let idx = self.page_index(pid)?;
            if !matches!(self.pages[idx], KvPageState::Free) {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id: pid,
                    from: Self::state_label(self.pages[idx]),
                    action: "sync_allocate_private",
                });
            }
            self.set_page_state(
                idx,
                KvPageState::Private {
                    owner_req: req_id,
                    inflight_fence: None,
                },
            );
            self.record_event("allocate_private", Some(pid), Some(req_id), None);
        }
        self.assert_conservation()?;
        Ok(())
    }

    /// Register a single physical `page_id` allocated by an external `BlockPool`
    /// (`Free -> Private { owner_req, inflight_fence: None }`). Fails closed if
    /// `page_id` is not currently `Free`.
    pub fn allocate_private_page(
        &mut self,
        page_id: i32,
        req_id: u64,
    ) -> Result<(), LedgerViolation> {
        self.sync_allocate_private(req_id, &[page_id])
    }

    /// Bind an owned `Private` page to an active `InflightGpu` slot fence.
    pub fn bind_private_to_fence(
        &mut self,
        page_id: i32,
        req_id: u64,
        fence: SlotToken,
    ) -> Result<(), LedgerViolation> {
        self.bind_private_to_fence_batch(&[page_id], req_id, fence)
    }

    /// Atomically bind a slice of owned `Private` pages to an active `InflightGpu` slot fence.
    ///
    /// Validates the slot fence and every page before mutating any state or recording trace
    /// events, so mid-batch failures leave the ledger completely unchanged.
    pub fn bind_private_to_fence_batch(
        &mut self,
        page_ids: &[i32],
        req_id: u64,
        fence: SlotToken,
    ) -> Result<(), LedgerViolation> {
        if page_ids.is_empty() {
            return Ok(());
        }
        match self.slot_state(fence.slot)? {
            SlotState::InflightGpu { generation } if generation == fence.generation => {}
            SlotState::InflightGpu { generation }
            | SlotState::AwaitFinish { generation }
            | SlotState::Free {
                last_generation: generation,
            } => {
                return Err(LedgerViolation::StaleSlotGeneration {
                    slot: fence.slot,
                    expected_generation: generation,
                    got_generation: fence.generation,
                });
            }
        }
        // Pass 1: validate every page before applying any mutation.
        for &page_id in page_ids {
            let idx = self.page_index(page_id)?;
            match self.pages[idx] {
                KvPageState::Private { owner_req, .. } if owner_req == req_id => {}
                KvPageState::Private { owner_req, .. } => {
                    return Err(LedgerViolation::OwnerMismatch {
                        page_id,
                        expected_req: owner_req,
                        got_req: req_id,
                    });
                }
                other => {
                    return Err(LedgerViolation::IllegalPageTransition {
                        page_id,
                        from: Self::state_label(other),
                        action: "bind_private_to_fence",
                    });
                }
            }
        }
        // Pass 2: infallible commit (Private -> Private keeps owner_req invariant even for duplicates).
        let slot_idx = usize::from(fence.slot);
        let tracing = self.trace_id.is_some();
        for &page_id in page_ids {
            let idx = page_id as usize;
            self.pages[idx] = KvPageState::Private {
                owner_req: req_id,
                inflight_fence: Some(fence),
            };
            self.slot_bound_pages[slot_idx].push(page_id);
            if tracing {
                self.record_event("bind_fence", Some(page_id), Some(req_id), Some(fence));
            }
        }
        self.assert_conservation()?;
        Ok(())
    }

    /// Promote a quiescent `Private` page (no active write fence) to `Shared` APC state.
    pub fn promote_to_shared(&mut self, page_id: i32, req_id: u64) -> Result<(), LedgerViolation> {
        let idx = self.page_index(page_id)?;
        match self.pages[idx] {
            KvPageState::Private {
                owner_req,
                inflight_fence: None,
            } if owner_req == req_id => {
                self.set_page_state(
                    idx,
                    KvPageState::Shared {
                        ref_count: 1,
                        inflight_readers: 0,
                    },
                );
            }
            KvPageState::Private {
                owner_req,
                inflight_fence: Some(fence),
            } if owner_req == req_id => {
                return Err(LedgerViolation::PrematureFreeWhileInflight { page_id, fence });
            }
            KvPageState::Private { owner_req, .. } => {
                return Err(LedgerViolation::OwnerMismatch {
                    page_id,
                    expected_req: owner_req,
                    got_req: req_id,
                });
            }
            other => {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: Self::state_label(other),
                    action: "promote_to_shared",
                });
            }
        }
        self.assert_conservation()?;
        self.record_event("promote_shared", Some(page_id), Some(req_id), None);
        Ok(())
    }

    /// Increment shared reader count on a `Shared` APC page.
    pub fn acquire_shared_reader(&mut self, page_id: i32) -> Result<(), LedgerViolation> {
        self.acquire_shared_readers_batch(&[page_id])
    }

    /// Atomically increment shared reader counts across a slice of `Shared` APC pages.
    ///
    /// Validates every page before mutating any state or recording trace events, so mid-batch
    /// failures never leak `inflight_readers` on earlier pages.
    pub fn acquire_shared_readers_batch(
        &mut self,
        page_ids: &[i32],
    ) -> Result<(), LedgerViolation> {
        if page_ids.is_empty() {
            return Ok(());
        }
        // Pass 1: validate every page before applying any mutation.
        for &page_id in page_ids {
            let idx = self.page_index(page_id)?;
            if !matches!(self.pages[idx], KvPageState::Shared { .. }) {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: Self::state_label(self.pages[idx]),
                    action: "acquire_shared_reader",
                });
            }
        }
        // Pass 2: infallible commit (Shared -> Shared stays valid even for duplicates).
        let tracing = self.trace_id.is_some();
        for &page_id in page_ids {
            let idx = page_id as usize;
            if let KvPageState::Shared {
                ref_count,
                inflight_readers,
            } = self.pages[idx]
            {
                self.pages[idx] = KvPageState::Shared {
                    ref_count,
                    inflight_readers: inflight_readers + 1,
                };
            }
            if tracing {
                self.record_event("acquire_shared_reader", Some(page_id), None, None);
            }
        }
        self.assert_conservation()?;
        Ok(())
    }

    /// Decrement shared reader count on a `Shared` APC page.
    pub fn release_shared_reader(&mut self, page_id: i32) -> Result<(), LedgerViolation> {
        self.release_shared_readers_batch(&[page_id])
    }

    /// Atomically decrement shared reader counts across a slice of `Shared` APC pages,
    /// reclaiming any unreferenced page (`ref_count == 0 && inflight_readers == 0`) to `Free`.
    ///
    /// Pre-validates every page's cumulative release count against `inflight_readers` before
    /// mutating any state, so invalid batches (including duplicate over-releases under
    /// `sync_allocate_private`) fail closed with zero state, `free_queue`, or trace mutation.
    pub fn release_shared_readers_batch(
        &mut self,
        page_ids: &[i32],
    ) -> Result<(), LedgerViolation> {
        if page_ids.is_empty() {
            return Ok(());
        }
        // Pass 1: validate every page and its cumulative release count before any mutation.
        let mut validation_err: Option<LedgerViolation> = None;
        let mut checked = 0usize;
        for &page_id in page_ids {
            let idx = match self.page_index(page_id) {
                Ok(idx) => idx,
                Err(err) => {
                    validation_err = Some(err);
                    break;
                }
            };
            match self.pages[idx] {
                KvPageState::Shared {
                    ref_count,
                    inflight_readers,
                } => {
                    let seen = self.scratch_release_counts[idx];
                    if seen >= inflight_readers {
                        let from = if seen > 0 && ref_count == 0 {
                            "free"
                        } else {
                            "shared"
                        };
                        validation_err = Some(LedgerViolation::IllegalPageTransition {
                            page_id,
                            from,
                            action: "release_shared_reader",
                        });
                        break;
                    }
                    self.scratch_release_counts[idx] = seen + 1;
                    checked += 1;
                }
                other => {
                    validation_err = Some(LedgerViolation::IllegalPageTransition {
                        page_id,
                        from: Self::state_label(other),
                        action: "release_shared_reader",
                    });
                    break;
                }
            }
        }
        for &page_id in &page_ids[..checked] {
            self.scratch_release_counts[page_id as usize] = 0;
        }
        if let Some(err) = validation_err {
            return Err(err);
        }

        // Pass 2: infallible commit (cumulative count <= inflight_readers for every page).
        let tracing = self.trace_id.is_some();
        for &page_id in page_ids {
            let idx = page_id as usize;
            if let KvPageState::Shared {
                ref_count,
                inflight_readers,
            } = self.pages[idx]
            {
                let next_readers = inflight_readers - 1;
                if ref_count == 0 && next_readers == 0 {
                    self.set_page_state(idx, KvPageState::Free);
                    self.push_free_queue(page_id, idx);
                } else {
                    self.pages[idx] = KvPageState::Shared {
                        ref_count,
                        inflight_readers: next_readers,
                    };
                }
            }
            if tracing {
                self.record_event("release_shared_reader", Some(page_id), None, None);
            }
        }
        self.assert_conservation()?;
        Ok(())
    }

    /// Drop one cache reference to a `Shared` APC page; reclaims to `Free` only when
    /// both `ref_count == 0` and `inflight_readers == 0`.
    pub fn release_shared_ref(&mut self, page_id: i32) -> Result<(), LedgerViolation> {
        let idx = self.page_index(page_id)?;
        match self.pages[idx] {
            KvPageState::Shared {
                ref_count,
                inflight_readers,
            } if ref_count > 0 => {
                let next_ref = ref_count - 1;
                if next_ref == 0 && inflight_readers == 0 {
                    self.set_page_state(idx, KvPageState::Free);
                    self.push_free_queue(page_id, idx);
                } else {
                    self.set_page_state(
                        idx,
                        KvPageState::Shared {
                            ref_count: next_ref,
                            inflight_readers,
                        },
                    );
                }
            }
            other => {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: Self::state_label(other),
                    action: "release_shared_ref",
                });
            }
        }
        self.assert_conservation()?;
        self.record_event("release_shared_ref", Some(page_id), None, None);
        Ok(())
    }

    /// Release/cancel a `Private` page owned by `req_id`.
    ///
    /// VS-1 safety guarantee:
    /// - If `inflight_fence` is `None`, the page is quiescent and returns to `Free`.
    /// - If `inflight_fence` is `Some(fence)`, the page transitions to
    ///   `KvPageState::Draining { fence }` and CANNOT be reallocated until
    ///   `finish_slot(fence)` retires the asynchronous GPU/DMA step.
    pub fn cancel_private_page(
        &mut self,
        page_id: i32,
        req_id: u64,
    ) -> Result<KvPageState, LedgerViolation> {
        let idx = self.page_index(page_id)?;
        let (next_state, action_name, fence_opt) = match self.pages[idx] {
            KvPageState::Private {
                owner_req,
                inflight_fence: None,
            } if owner_req == req_id => {
                self.set_page_state(idx, KvPageState::Free);
                self.push_free_queue(page_id, idx);
                (KvPageState::Free, "cancel_quiescent", None)
            }
            KvPageState::Private {
                owner_req,
                inflight_fence: Some(fence),
            } if owner_req == req_id => {
                let st = KvPageState::Draining { fence };
                self.set_page_state(idx, st);
                (st, "cancel_inflight", Some(fence))
            }
            KvPageState::Private { owner_req, .. } => {
                return Err(LedgerViolation::OwnerMismatch {
                    page_id,
                    expected_req: owner_req,
                    got_req: req_id,
                });
            }
            other => {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: Self::state_label(other),
                    action: "cancel_private_page",
                });
            }
        };
        self.assert_conservation()?;
        self.record_event(action_name, Some(page_id), Some(req_id), fence_opt);
        Ok(next_state)
    }

    /// Permanently quarantine a page on unverified timeout or hardware fault.
    /// Quarantined pages never silently re-enter `Free`.
    pub fn quarantine_page(
        &mut self,
        page_id: i32,
        reason: QuarantineReason,
    ) -> Result<(), LedgerViolation> {
        let idx = self.page_index(page_id)?;
        match self.pages[idx] {
            KvPageState::Free => {
                self.free_queue.retain(|&id| id != page_id);
            }
            KvPageState::Quarantined { .. } => {
                return Err(LedgerViolation::IllegalPageTransition {
                    page_id,
                    from: "quarantined",
                    action: "quarantine_page",
                });
            }
            KvPageState::Private { .. }
            | KvPageState::Shared { .. }
            | KvPageState::Draining { .. } => {}
        }
        self.set_page_state(idx, KvPageState::Quarantined { reason });
        self.assert_conservation()?;
        self.record_event("quarantine_page", Some(page_id), None, None);
        Ok(())
    }

    /// Quarantine every page currently bound to an active GPU/DMA fence (used on
    /// unverified step timeout or worker fault). Returns the number of pages quarantined.
    pub fn quarantine_inflight_pages(&mut self, reason: QuarantineReason) -> usize {
        let to_quarantine: Vec<i32> = self
            .pages
            .iter()
            .enumerate()
            .filter_map(|(idx, st)| {
                matches!(
                    st,
                    KvPageState::Private {
                        inflight_fence: Some(_),
                        ..
                    } | KvPageState::Draining { .. }
                )
                .then_some(idx as i32)
            })
            .collect();
        let mut quarantined = 0usize;
        for pid in to_quarantine {
            if self.quarantine_page(pid, reason).is_ok() {
                quarantined += 1;
            }
        }
        quarantined
    }

    /// Stateless SHM `restore_slot_id` sentinel check (`restore_slot == -1` required
    /// whenever APC is disabled; negative values below `-1` are always rejected).
    pub fn check_restore_slot(
        raw_restore_slot: i32,
        apc_enabled: bool,
    ) -> Result<Option<u32>, LedgerViolation> {
        if raw_restore_slot == -1 {
            return Ok(None);
        }
        if raw_restore_slot < -1 || !apc_enabled {
            return Err(LedgerViolation::ZeroInitRestoreSentinelCollision {
                raw_slot: raw_restore_slot,
            });
        }
        Ok(Some(raw_restore_slot as u32))
    }

    /// Validate SHM `restore_slot_id` against the zero-init sentinel invariant
    /// (`restore_slot == -1` required whenever APC is disabled).
    pub fn validate_restore_slot(
        &mut self,
        raw_restore_slot: i32,
    ) -> Result<Option<u32>, LedgerViolation> {
        let parsed = Self::check_restore_slot(raw_restore_slot, self.apc_enabled)?;
        self.last_restore_slot = raw_restore_slot;
        self.record_event("restore_slot_guard", None, None, None);
        Ok(parsed)
    }

    fn page_index(&self, page_id: i32) -> Result<usize, LedgerViolation> {
        if page_id < 0 || (page_id as usize) >= self.pages.len() {
            return Err(LedgerViolation::PageOutOfBounds {
                page_id,
                capacity: self.pages.len(),
            });
        }
        Ok(page_id as usize)
    }

    fn state_label(state: KvPageState) -> &'static str {
        match state {
            KvPageState::Free => "free",
            KvPageState::Private { .. } => "private",
            KvPageState::Shared { .. } => "shared",
            KvPageState::Draining { .. } => "draining",
            KvPageState::Quarantined { .. } => "quarantined",
        }
    }

    fn record_event(
        &mut self,
        action: &str,
        page_id: Option<i32>,
        req_id: Option<u64>,
        fence: Option<SlotToken>,
    ) {
        let Some(ref trace_id) = self.trace_id else {
            return;
        };
        let ev = LedgerTraceEvent {
            trace_id: trace_id.clone(),
            seq: self.trace_seq,
            action: action.to_string(),
            page_id,
            req_id,
            slot: fence.map(|f| f.slot),
            generation: fence.map(|f| f.generation),
            apc_enabled: self.apc_enabled,
            raw_restore_slot: self.last_restore_slot,
            inflight_slots: self.inflight_slots(),
            num_slots: self.slots.len(),
            counts: self.counts(),
        };
        self.trace_seq += 1;
        self.traces.push(ev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xe_ledger_async_cancel_drains_until_slot_fence_retires() {
        let mut ledger = XeLedger::new(4, 2, true).expect("valid ledger");
        let slot0 = ledger.acquire_slot().expect("slot 0");
        assert_eq!(
            slot0,
            SlotToken {
                slot: 0,
                generation: 1
            }
        );

        let pages = ledger.allocate_private(101, 2).expect("alloc 2");
        ledger
            .bind_private_to_fence(pages[0], 101, slot0)
            .expect("bind page 0");
        ledger
            .bind_private_to_fence(pages[1], 101, slot0)
            .expect("bind page 1");

        // Cancel req 101 mid-flight: pages MUST enter Draining, NOT Free!
        let st0 = ledger
            .cancel_private_page(pages[0], 101)
            .expect("cancel page 0");
        let st1 = ledger
            .cancel_private_page(pages[1], 101)
            .expect("cancel page 1");
        assert_eq!(st0, KvPageState::Draining { fence: slot0 });
        assert_eq!(st1, KvPageState::Draining { fence: slot0 });
        assert_eq!(ledger.counts().free, 2);
        assert_eq!(ledger.counts().draining, 2);

        // Another request can only allocate the 2 genuinely Free pages, NEVER the Draining ones.
        let req2_pages = ledger.allocate_private(202, 2).expect("alloc remaining 2");
        assert!(!req2_pages.contains(&pages[0]));
        assert!(!req2_pages.contains(&pages[1]));
        assert!(ledger.allocate_private(303, 1).is_err());

        // Retire slot 0 fence -> Draining pages atomically drain back to Free.
        ledger.mark_gpu_done(slot0).expect("gpu done");
        let drained = ledger.finish_slot(slot0).expect("finish slot");
        assert_eq!(drained, pages);
        assert_eq!(ledger.counts().free, 2);
        assert_eq!(ledger.counts().draining, 0);
    }

    #[test]
    fn xe_ledger_double_buffer_war_and_stale_generation_fail_closed() {
        let mut ledger = XeLedger::new(2, 2, true).expect("valid ledger");
        let s0 = ledger.acquire_slot().expect("s0");
        let s1 = ledger.acquire_slot().expect("s1");
        assert_eq!(s0.slot, 0);
        assert_eq!(s1.slot, 1);

        // Third acquire while both slots busy MUST fail with SlotWarHazard.
        let err = ledger.acquire_slot().expect_err("must reject WAR");
        assert_eq!(
            err,
            LedgerViolation::SlotWarHazard {
                slot: 0,
                active_generation: 1
            }
        );

        // Stale generation on mark_gpu_done / finish_slot MUST fail closed.
        let stale = SlotToken {
            slot: 0,
            generation: 99,
        };
        assert!(matches!(
            ledger.mark_gpu_done(stale),
            Err(LedgerViolation::StaleSlotGeneration { .. })
        ));
        ledger.mark_gpu_done(s0).expect("gpu done s0");
        let drained = ledger.finish_slot(s0).expect("finish s0");
        assert!(drained.is_empty());

        // Next acquisition on slot 0 increments generation to 2.
        let s0_next = ledger.acquire_slot().expect("s0 gen2");
        assert_eq!(
            s0_next,
            SlotToken {
                slot: 0,
                generation: 2
            }
        );
    }

    #[test]
    fn xe_ledger_quarantine_and_restore_slot_sentinel_guards() {
        let mut ledger_no_apc = XeLedger::new(3, 2, false).expect("valid ledger");
        assert_eq!(ledger_no_apc.validate_restore_slot(-1), Ok(None));
        assert_eq!(
            ledger_no_apc.validate_restore_slot(0),
            Err(LedgerViolation::ZeroInitRestoreSentinelCollision { raw_slot: 0 })
        );

        let p = ledger_no_apc.allocate_private(1, 1).expect("alloc")[0];
        ledger_no_apc
            .quarantine_page(p, QuarantineReason::TimeoutUnverified)
            .expect("quarantine");
        assert_eq!(ledger_no_apc.counts().quarantined, 1);
        assert_eq!(ledger_no_apc.counts().free, 2);
        // Double quarantine fails closed; page never re-enters Free.
        assert!(
            ledger_no_apc
                .quarantine_page(p, QuarantineReason::HardwareFault)
                .is_err()
        );
    }

    #[test]
    fn xe_ledger_emit_verification_traces() {
        // Trace 1: Async ping-pong overlap + mid-flight cancel -> draining -> finish -> reuse
        let mut t1 = XeLedger::new(4, 2, true)
            .expect("t1")
            .with_tracing("async_cancel_drain");
        let _ = t1.validate_restore_slot(-1).expect("sentinel ok");
        let _ = t1.validate_restore_slot(0).expect("apc restore ok");
        let s0 = t1.acquire_slot().expect("s0");
        let p = t1.allocate_private(1, 2).expect("alloc");
        t1.bind_private_to_fence(p[0], 1, s0).expect("bind0");
        t1.bind_private_to_fence(p[1], 1, s0).expect("bind1");
        let _ = t1.cancel_private_page(p[0], 1).expect("cancel0");
        let _ = t1.cancel_private_page(p[1], 1).expect("cancel1");
        let p2 = t1.allocate_private(2, 1).expect("alloc req2");
        t1.promote_to_shared(p2[0], 2).expect("promote");
        t1.acquire_shared_reader(p2[0]).expect("reader+");
        t1.mark_gpu_done(s0).expect("gpu done");
        let _ = t1.finish_slot(s0).expect("finish");
        t1.release_shared_reader(p2[0]).expect("reader-");
        t1.release_shared_ref(p2[0]).expect("ref-");

        // Trace 2: Timeout quarantine + APC-off zero-init sentinel guard
        let mut t2 = XeLedger::new(4, 2, false)
            .expect("t2")
            .with_tracing("quarantine_and_sentinel");
        let _ = t2.validate_restore_slot(-1).expect("apc off sentinel -1");
        assert!(t2.validate_restore_slot(0).is_err());
        let qp = t2.allocate_private(10, 1).expect("alloc")[0];
        t2.quarantine_page(qp, QuarantineReason::TimeoutUnverified)
            .expect("quarantine");

        // Trace 3: Deterministic 80-step multi-request interleaved stress trace
        let mut t3 = XeLedger::new(6, 2, true)
            .expect("t3")
            .with_tracing("interleaved_stress");
        let mut rng_state: u64 = 0x2026_1201_CAFE_BABEu64;
        let mut next_u64 = || {
            rng_state ^= rng_state << 13;
            rng_state ^= rng_state >> 7;
            rng_state ^= rng_state << 17;
            rng_state
        };
        let mut active_slots: Vec<SlotToken> = Vec::new();
        let mut gpu_done_slots: Vec<SlotToken> = Vec::new();
        let mut owned: Vec<(i32, u64)> = Vec::new();
        let mut shared: Vec<i32> = Vec::new();
        let mut next_req = 100u64;

        for _ in 0..80 {
            let pick = next_u64() % 7;
            match pick {
                0 => {
                    if let Ok(tok) = t3.acquire_slot() {
                        active_slots.push(tok);
                    }
                }
                1 => {
                    if let Some(tok) = active_slots.first().copied() {
                        if t3.mark_gpu_done(tok).is_ok() {
                            active_slots.remove(0);
                            gpu_done_slots.push(tok);
                        }
                    }
                }
                2 => {
                    if let Some(tok) = gpu_done_slots.first().copied() {
                        if t3.finish_slot(tok).is_ok() {
                            gpu_done_slots.remove(0);
                        }
                    }
                }
                3 => {
                    next_req += 1;
                    if let Ok(ps) = t3.allocate_private(next_req, 1) {
                        let pid = ps[0];
                        if let Some(&tok) = active_slots.first() {
                            let _ = t3.bind_private_to_fence(pid, next_req, tok);
                        }
                        owned.push((pid, next_req));
                    }
                }
                4 => {
                    if let Some((pid, req)) = owned.pop() {
                        let _ = t3.cancel_private_page(pid, req);
                    }
                }
                5 => {
                    if let Some((pid, req)) = owned.pop() {
                        if t3.promote_to_shared(pid, req).is_ok() {
                            shared.push(pid);
                        } else {
                            owned.push((pid, req));
                        }
                    }
                }
                _ => {
                    if let Some(pid) = shared.pop() {
                        let _ = t3.release_shared_ref(pid);
                    }
                }
            }
        }
        // Drain remaining slots so stress trace concludes cleanly.
        for tok in active_slots {
            let _ = t3.mark_gpu_done(tok);
            gpu_done_slots.push(tok);
        }
        for tok in gpu_done_slots {
            let _ = t3.finish_slot(tok);
        }

        for ev in t1
            .trace_events()
            .iter()
            .chain(t2.trace_events().iter())
            .chain(t3.trace_events().iter())
        {
            println!("{}", ev.to_prefixed_json());
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum LedgerOp {
        AcquireSlot,
        MarkGpuDone,
        FinishSlot,
        AllocPrivate,
        BindFence,
        CancelPrivate,
        PromoteShared,
        AcquireReader,
        ReleaseReader,
        ReleaseSharedRef,
        Quarantine,
        CheckRestoreSentinel(i32),
    }

    fn run_ledger_ops(
        capacity: usize,
        num_slots: usize,
        apc: bool,
        ops: &[LedgerOp],
    ) -> Result<(), String> {
        let mut ledger =
            XeLedger::new(capacity, num_slots, apc).map_err(|e| format!("init failed: {e}"))?;
        let mut inflight: Vec<SlotToken> = Vec::new();
        let mut gpu_done: Vec<SlotToken> = Vec::new();
        let mut owned: Vec<(i32, u64)> = Vec::new();
        let mut shared: Vec<i32> = Vec::new();
        let mut readers: Vec<i32> = Vec::new();
        let mut quarantined_set: Vec<i32> = Vec::new();
        let mut next_req: u64 = 1;

        for (step_idx, &op) in ops.iter().enumerate() {
            match op {
                LedgerOp::AcquireSlot => {
                    if let Ok(tok) = ledger.acquire_slot() {
                        inflight.push(tok);
                    }
                }
                LedgerOp::MarkGpuDone => {
                    if !inflight.is_empty() {
                        let tok = inflight.remove(0);
                        ledger
                            .mark_gpu_done(tok)
                            .map_err(|e| format!("step {step_idx} mark_gpu_done: {e}"))?;
                        gpu_done.push(tok);
                    }
                }
                LedgerOp::FinishSlot => {
                    if !gpu_done.is_empty() {
                        let tok = gpu_done.remove(0);
                        ledger
                            .finish_slot(tok)
                            .map_err(|e| format!("step {step_idx} finish_slot: {e}"))?;
                    }
                }
                LedgerOp::AllocPrivate => {
                    next_req += 1;
                    if let Ok(pids) = ledger.allocate_private(next_req, 1) {
                        let pid = pids[0];
                        if quarantined_set.contains(&pid) {
                            return Err(format!(
                                "step {step_idx}: quarantined page {pid} was reallocated!"
                            ));
                        }
                        owned.push((pid, next_req));
                    }
                }
                LedgerOp::BindFence => {
                    if let (Some(&(pid, req)), Some(&tok)) = (owned.last(), inflight.last()) {
                        let _ = ledger.bind_private_to_fence(pid, req, tok);
                    }
                }
                LedgerOp::CancelPrivate => {
                    if let Some((pid, req)) = owned.pop() {
                        let was_bound = matches!(
                            ledger.page_state(pid),
                            Ok(KvPageState::Private {
                                inflight_fence: Some(_),
                                ..
                            })
                        );
                        if let Ok(next_st) = ledger.cancel_private_page(pid, req) {
                            if was_bound && matches!(next_st, KvPageState::Free) {
                                return Err(format!(
                                    "step {step_idx}: in-flight page {pid} freed prematurely!"
                                ));
                            }
                        }
                    }
                }
                LedgerOp::PromoteShared => {
                    if let Some((pid, req)) = owned.pop() {
                        if ledger.promote_to_shared(pid, req).is_ok() {
                            shared.push(pid);
                        } else {
                            owned.push((pid, req));
                        }
                    }
                }
                LedgerOp::AcquireReader => {
                    if let Some(&pid) = shared.last() {
                        if ledger.acquire_shared_reader(pid).is_ok() {
                            readers.push(pid);
                        }
                    }
                }
                LedgerOp::ReleaseReader => {
                    if let Some(pid) = readers.pop() {
                        let _ = ledger.release_shared_reader(pid);
                    }
                }
                LedgerOp::ReleaseSharedRef => {
                    if let Some(pid) = shared.pop() {
                        let _ = ledger.release_shared_ref(pid);
                    }
                }
                LedgerOp::Quarantine => {
                    if let Some((pid, _)) = owned.pop() {
                        if ledger
                            .quarantine_page(pid, QuarantineReason::TimeoutUnverified)
                            .is_ok()
                        {
                            quarantined_set.push(pid);
                        }
                    }
                }
                LedgerOp::CheckRestoreSentinel(raw) => {
                    let res = ledger.validate_restore_slot(raw);
                    if !apc && raw >= 0 && res.is_ok() {
                        return Err(format!(
                            "step {step_idx}: non-negative restore slot {raw} accepted with apc=false"
                        ));
                    }
                    if raw < -1 && res.is_ok() {
                        return Err(format!(
                            "step {step_idx}: invalid negative restore slot {raw} accepted"
                        ));
                    }
                }
            }
            ledger
                .assert_conservation()
                .map_err(|e| format!("step {step_idx} conservation: {e}"))?;
            if ledger.inflight_slots() > ledger.num_slots() {
                return Err(format!(
                    "step {step_idx}: inflight_slots {} > num_slots {}",
                    ledger.inflight_slots(),
                    ledger.num_slots()
                ));
            }
        }
        Ok(())
    }

    fn shrink_failing_ops(
        capacity: usize,
        num_slots: usize,
        apc: bool,
        ops: &[LedgerOp],
    ) -> Vec<LedgerOp> {
        let mut best = ops.to_vec();
        let mut improved = true;
        while improved && best.len() > 1 {
            improved = false;
            for i in 0..best.len() {
                let mut candidate = best.clone();
                candidate.remove(i);
                if run_ledger_ops(capacity, num_slots, apc, &candidate).is_err() {
                    best = candidate;
                    improved = true;
                    break;
                }
            }
        }
        best
    }

    #[test]
    fn pbt_xe_ledger_random_interleaving_with_shrink() {
        let mut rng: u64 = 0x5A57_E91E_D6E2_0001;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        for trial in 0..200usize {
            let cap = 3 + (next_u64(&mut rng) as usize % 10);
            let slots = 1 + (next_u64(&mut rng) as usize % 3);
            let apc = (next_u64(&mut rng) & 1) == 1;
            let len = 10 + (next_u64(&mut rng) as usize % 35);
            let mut ops = Vec::with_capacity(len);
            for _ in 0..len {
                let tag = next_u64(&mut rng) % 12;
                let op = match tag {
                    0 => LedgerOp::AcquireSlot,
                    1 => LedgerOp::MarkGpuDone,
                    2 => LedgerOp::FinishSlot,
                    3 => LedgerOp::AllocPrivate,
                    4 => LedgerOp::BindFence,
                    5 => LedgerOp::CancelPrivate,
                    6 => LedgerOp::PromoteShared,
                    7 => LedgerOp::AcquireReader,
                    8 => LedgerOp::ReleaseReader,
                    9 => LedgerOp::ReleaseSharedRef,
                    10 => LedgerOp::Quarantine,
                    _ => {
                        let raw = match next_u64(&mut rng) % 4 {
                            0 => -1,
                            1 => 0,
                            2 => 3,
                            _ => -2,
                        };
                        LedgerOp::CheckRestoreSentinel(raw)
                    }
                };
                ops.push(op);
            }
            if let Err(err) = run_ledger_ops(cap, slots, apc, &ops) {
                let shrunk = shrink_failing_ops(cap, slots, apc, &ops);
                panic!(
                    "PBT trial {trial} failed (cap={cap}, slots={slots}, apc={apc}): {err}; \
                     shrunk sequence ({} -> {} ops): {:?}",
                    ops.len(),
                    shrunk.len(),
                    shrunk
                );
            }
        }
    }

    #[test]
    fn allocate_private_page_rejects_non_free_pages() {
        let mut ledger = XeLedger::new(4, 2, true).expect("ledger");
        let tok = ledger.acquire_slot().expect("slot");
        ledger.allocate_private_page(2, 10).expect("alloc page 2");
        assert_eq!(ledger.counts().free, 3);
        assert_eq!(ledger.counts().private, 1);
        // Double-allocating page 2 fails closed.
        assert!(matches!(
            ledger.allocate_private_page(2, 11),
            Err(LedgerViolation::IllegalPageTransition { page_id: 2, .. })
        ));
        // Draining page cannot be externally reallocated until finish_slot.
        ledger.bind_private_to_fence(2, 10, tok).expect("bind");
        ledger.cancel_private_page(2, 10).expect("cancel");
        assert!(matches!(
            ledger.allocate_private_page(2, 12),
            Err(LedgerViolation::IllegalPageTransition {
                page_id: 2,
                from: "draining",
                ..
            })
        ));
        ledger.mark_gpu_done(tok).expect("done");
        ledger.finish_slot(tok).expect("finish");
        ledger
            .allocate_private_page(2, 12)
            .expect("realloc after finish_slot");
    }

    #[test]
    fn sync_allocate_private_and_cancel_never_leaks_free_queue() {
        let cap = 8usize;
        let mut ledger = XeLedger::new(cap, 2, true).expect("ledger");
        for round in 0..2_000u64 {
            let req_id = round + 1;
            let pid = (round % cap as u64) as i32;
            ledger
                .sync_allocate_private(req_id, &[pid])
                .expect("sync alloc");
            if round % 3 == 0 {
                let tok = ledger.acquire_slot().expect("slot");
                ledger
                    .bind_private_to_fence(pid, req_id, tok)
                    .expect("bind");
                ledger.cancel_private_page(pid, req_id).expect("cancel");
                ledger.mark_gpu_done(tok).expect("done");
                ledger.finish_slot(tok).expect("finish");
            } else {
                ledger.cancel_private_page(pid, req_id).expect("cancel");
            }
            assert!(
                ledger.free_queue_len() <= cap,
                "free_queue leaked to {} > capacity {} at round {round}",
                ledger.free_queue_len(),
                cap
            );
        }
        // Interleaved internal `allocate_private` still works cleanly after thousands of external cycles.
        let pages = ledger.allocate_private(99_999, cap).expect("alloc all");
        assert_eq!(pages.len(), cap);
        assert_eq!(ledger.free_queue_len(), 0);
        for pid in pages {
            ledger.cancel_private_page(pid, 99_999).expect("cancel");
        }
        assert_eq!(ledger.free_queue_len(), cap);
        ledger.verify_full_conservation().expect("conservation");
    }

    #[test]
    fn batch_fence_and_shared_reader_ops_match_per_page_semantics_and_traces() {
        let mut ledger = XeLedger::new(8, 2, true)
            .expect("ledger")
            .with_tracing("batch_parity");
        let priv_pages = ledger.allocate_private(7, 3).expect("alloc priv");
        let shared_pages = ledger.allocate_private(8, 3).expect("alloc shared");
        for &pid in &shared_pages {
            ledger.promote_to_shared(pid, 8).expect("promote");
        }
        let tok = ledger.acquire_slot().expect("slot");
        ledger
            .bind_private_to_fence_batch(&priv_pages, 7, tok)
            .expect("bind batch");
        ledger
            .acquire_shared_readers_batch(&shared_pages)
            .expect("acquire batch");
        for &pid in &priv_pages {
            assert_eq!(
                ledger.page_state(pid).expect("priv state"),
                KvPageState::Private {
                    owner_req: 7,
                    inflight_fence: Some(tok),
                }
            );
        }
        for &pid in &shared_pages {
            assert_eq!(
                ledger.page_state(pid).expect("shared state"),
                KvPageState::Shared {
                    ref_count: 1,
                    inflight_readers: 1,
                }
            );
        }
        // Dropping the shared cache ref while in-flight keeps the page Shared until release_batch.
        ledger
            .release_shared_ref(shared_pages[0])
            .expect("drop ref while reading");
        assert_eq!(
            ledger.page_state(shared_pages[0]).expect("still shared"),
            KvPageState::Shared {
                ref_count: 0,
                inflight_readers: 1,
            }
        );
        ledger
            .release_shared_readers_batch(&shared_pages)
            .expect("release batch");
        assert_eq!(
            ledger.page_state(shared_pages[0]).expect("reclaimed"),
            KvPageState::Free
        );
        for &pid in &shared_pages[1..] {
            assert_eq!(
                ledger.page_state(pid).expect("idle shared"),
                KvPageState::Shared {
                    ref_count: 1,
                    inflight_readers: 0,
                }
            );
        }
        ledger.mark_gpu_done(tok).expect("done");
        ledger.finish_slot(tok).expect("finish");
        ledger.verify_full_conservation().expect("conservation");

        let bind_traces = ledger
            .trace_events()
            .iter()
            .filter(|e| e.action == "bind_fence")
            .count();
        let acq_traces = ledger
            .trace_events()
            .iter()
            .filter(|e| e.action == "acquire_shared_reader")
            .count();
        let rel_traces = ledger
            .trace_events()
            .iter()
            .filter(|e| e.action == "release_shared_reader")
            .count();
        assert_eq!(bind_traces, 3);
        assert_eq!(acq_traces, 3);
        assert_eq!(rel_traces, 3);

        // Error paths still fail closed with exact violations.
        assert!(matches!(
            ledger.acquire_shared_readers_batch(&[priv_pages[0]]),
            Err(LedgerViolation::IllegalPageTransition {
                from: "private",
                action: "acquire_shared_reader",
                ..
            })
        ));
        let tok2 = ledger.acquire_slot().expect("slot2");
        assert!(matches!(
            ledger.bind_private_to_fence_batch(&priv_pages, 999, tok2),
            Err(LedgerViolation::OwnerMismatch {
                expected_req: 7,
                got_req: 999,
                ..
            })
        ));
    }

    #[test]
    fn batch_ops_are_atomic_on_mid_batch_and_duplicate_failures() {
        let mut ledger = XeLedger::new(8, 2, true)
            .expect("ledger")
            .with_tracing("batch_atomic");
        let priv_a = ledger.allocate_private(10, 1).expect("priv_a")[0];
        let priv_b = ledger.allocate_private(20, 1).expect("priv_b")[0];
        let shared_a = ledger.allocate_private(30, 1).expect("shared_a")[0];
        let shared_b = ledger.allocate_private(30, 1).expect("shared_b")[0];
        ledger.promote_to_shared(shared_a, 30).expect("promote a");
        ledger.promote_to_shared(shared_b, 30).expect("promote b");

        // 1) acquire_shared_readers_batch mid-batch failure leaves shared_a at inflight_readers=0.
        let traces_before = ledger.trace_events().len();
        assert!(matches!(
            ledger.acquire_shared_readers_batch(&[shared_a, priv_a]),
            Err(LedgerViolation::IllegalPageTransition {
                page_id,
                from: "private",
                action: "acquire_shared_reader",
            }) if page_id == priv_a
        ));
        assert_eq!(
            ledger.page_state(shared_a).expect("shared_a"),
            KvPageState::Shared {
                ref_count: 1,
                inflight_readers: 0,
            }
        );
        assert_eq!(ledger.trace_events().len(), traces_before);

        // 2) bind_private_to_fence_batch mid-batch failure leaves priv_a unfenced and slot unbound.
        let tok = ledger.acquire_slot().expect("slot");
        let traces_before = ledger.trace_events().len();
        assert!(matches!(
            ledger.bind_private_to_fence_batch(&[priv_a, priv_b], 10, tok),
            Err(LedgerViolation::OwnerMismatch {
                page_id,
                expected_req: 20,
                got_req: 10,
            }) if page_id == priv_b
        ));
        assert_eq!(
            ledger.page_state(priv_a).expect("priv_a"),
            KvPageState::Private {
                owner_req: 10,
                inflight_fence: None,
            }
        );
        assert!(ledger.slot_bound_pages[usize::from(tok.slot)].is_empty());
        assert_eq!(ledger.trace_events().len(), traces_before);

        // 3) release_shared_readers_batch mid-batch failure leaves shared_a untouched.
        ledger
            .acquire_shared_readers_batch(&[shared_a])
            .expect("acquire shared_a");
        let traces_before = ledger.trace_events().len();
        assert!(matches!(
            ledger.release_shared_readers_batch(&[shared_a, shared_b]),
            Err(LedgerViolation::IllegalPageTransition {
                page_id,
                from: "shared",
                action: "release_shared_reader",
            }) if page_id == shared_b
        ));
        assert_eq!(
            ledger.page_state(shared_a).expect("shared_a still reading"),
            KvPageState::Shared {
                ref_count: 1,
                inflight_readers: 1,
            }
        );
        assert_eq!(ledger.trace_events().len(), traces_before);

        // 4) release_shared_readers_batch duplicate over-release (including ref_count==0 reclaim)
        // rolls back page state, counts, free_queue, and emits zero trace events.
        ledger
            .release_shared_ref(shared_a)
            .expect("drop ref while inflight");
        let free_len_before = ledger.free_queue_len();
        let counts_before = ledger.counts();
        let traces_before = ledger.trace_events().len();
        assert!(matches!(
            ledger.release_shared_readers_batch(&[shared_a, shared_a]),
            Err(LedgerViolation::IllegalPageTransition {
                page_id,
                from: "free",
                action: "release_shared_reader",
            }) if page_id == shared_a
        ));
        assert_eq!(
            ledger.page_state(shared_a).expect("shared_a rolled back"),
            KvPageState::Shared {
                ref_count: 0,
                inflight_readers: 1,
            }
        );
        assert_eq!(ledger.free_queue_len(), free_len_before);
        assert_eq!(ledger.counts(), counts_before);
        assert_eq!(ledger.trace_events().len(), traces_before);

        // Releasing once now reclaims cleanly to Free.
        ledger
            .release_shared_readers_batch(&[shared_a])
            .expect("release shared_a cleanly");
        assert_eq!(
            ledger.page_state(shared_a).expect("shared_a freed"),
            KvPageState::Free
        );
        ledger.verify_full_conservation().expect("conservation");
    }

    #[test]
    fn release_shared_readers_batch_preserves_free_queue_under_sync_allocate_private() {
        let cap = 8usize;
        let mut ledger = XeLedger::new(cap, 2, true)
            .expect("ledger")
            .with_tracing("sync_alloc_dup_release");
        // Production BlockPool path: `sync_allocate_private` leaves `in_free_queue[pid] == true`.
        let p0 = 2i32;
        let p1 = 5i32;
        ledger
            .sync_allocate_private(100, &[p0, p1])
            .expect("sync alloc");
        ledger.promote_to_shared(p0, 100).expect("promote p0");
        ledger.promote_to_shared(p1, 100).expect("promote p1");
        ledger
            .acquire_shared_readers_batch(&[p0, p1])
            .expect("acquire readers");
        // Drop cache refs while readers are in flight so a valid release transitions to Free.
        ledger.release_shared_ref(p0).expect("drop ref p0");
        ledger.release_shared_ref(p1).expect("drop ref p1");

        let queue_before = ledger.free_queue.clone();
        let in_queue_before = ledger.in_free_queue.clone();
        let counts_before = ledger.counts();
        let traces_before = ledger.trace_events().len();

        // Duplicate over-release `[p0, p1, p0]` must reject up front without touching `free_queue`.
        assert!(matches!(
            ledger.release_shared_readers_batch(&[p0, p1, p0]),
            Err(LedgerViolation::IllegalPageTransition {
                page_id,
                from: "free",
                action: "release_shared_reader",
            }) if page_id == p0
        ));
        assert_eq!(ledger.free_queue, queue_before);
        assert_eq!(ledger.in_free_queue, in_queue_before);
        assert_eq!(ledger.counts(), counts_before);
        assert_eq!(ledger.trace_events().len(), traces_before);
        assert_eq!(
            ledger.page_state(p0).expect("p0 unchanged"),
            KvPageState::Shared {
                ref_count: 0,
                inflight_readers: 1,
            }
        );
        assert_eq!(
            ledger.page_state(p1).expect("p1 unchanged"),
            KvPageState::Shared {
                ref_count: 0,
                inflight_readers: 1,
            }
        );

        // Legitimate multi-release works cleanly when readers >= occurrences.
        ledger.acquire_shared_reader(p0).expect("second reader p0");
        ledger
            .release_shared_readers_batch(&[p0, p1, p0])
            .expect("valid release with 2 readers on p0 and 1 on p1");
        assert_eq!(ledger.page_state(p0).expect("p0 free"), KvPageState::Free);
        assert_eq!(ledger.page_state(p1).expect("p1 free"), KvPageState::Free);

        // Exhausting all `cap` pages via `allocate_private` proves zero free_queue corruption.
        let all = ledger.allocate_private(200, cap).expect("allocate all cap");
        assert_eq!(all.len(), cap);
        assert_eq!(ledger.free_queue_len(), 0);
        ledger.verify_full_conservation().expect("conservation");
    }
}
