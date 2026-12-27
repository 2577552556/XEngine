# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""KV offload admission policy, discovery/commit split, Mamba/GDN boundary state offload,
fatal copy-engine error containment, and deterministic KV + recurrent state checksums.

Pure Python + NumPy with zero top-level PyTorch or hardware-backend imports so CPU CI
verifies all invariants deterministically without GPU stacks.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import hashlib
import hmac
import struct
import time
from typing import Any

import numpy as np

SUPPORTED_CHECKSUM_ALGORITHMS: frozenset[str] = frozenset({"blake2b", "sha256"})

STORE_TRIGGER_ON_BOUNDARY: str = "on_boundary"
STORE_TRIGGER_ON_PREEMPTION: str = "on_preemption"
VALID_STORE_TRIGGERS: frozenset[str] = frozenset(
    {STORE_TRIGGER_ON_BOUNDARY, STORE_TRIGGER_ON_PREEMPTION}
)

INVARIANT_EXCEPTION_TYPES: tuple[type[BaseException], ...] = (
    AssertionError,
    ValueError,
    TypeError,
    IndexError,
    KeyError,
)


class DramKvTransferError(RuntimeError):
    """Fail-stop exception raised when a Host DRAM KV transfer fails or hits a degraded/quarantined tier."""

    def __init__(
        self,
        message: str,
        *,
        direction: str = "mixed",
        slot_ids: Sequence[int] = (),
        event: OffloadErrorEvent | None = None,
    ) -> None:
        super().__init__(message)
        self.direction: str = direction
        self.slot_ids: tuple[int, ...] = tuple(int(s) for s in slot_ids)
        self.event: OffloadErrorEvent | None = event


class DramKvChecksumError(DramKvTransferError):
    """Fail-stop exception raised when Host DRAM KV page checksum/CRC verification fails."""


class HitStatus(str, Enum):
    """Per-key status returned by discovery-only `lookup()`."""

    HIT_PRIMARY = "hit_primary"
    HIT_SECONDARY = "hit_secondary"
    HIT_PENDING = "hit_pending"
    MISS = "miss"
    QUARANTINED = "quarantined"


def _as_readonly_bytes(buf: Any) -> memoryview:
    """Convert bytes, bytearray, memoryview, ndarray, or CPU buffer-like object to 1D uint8 view."""
    if isinstance(buf, memoryview):
        return buf.cast("B")
    if isinstance(buf, bytes | bytearray):
        return memoryview(buf)
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf)
        return memoryview(arr).cast("B")
    numpy_fn = getattr(buf, "numpy", None)
    if callable(numpy_fn):
        arr = np.ascontiguousarray(numpy_fn())
        return memoryview(arr).cast("B")
    raise TypeError(f"Unsupported buffer type for checksum: {type(buf).__name__}")


def _new_hasher(algorithm: str) -> Any:
    algo = algorithm.strip().lower()
    if algo == "blake2b":
        return hashlib.blake2b(digest_size=16)
    if algo == "sha256":
        return hashlib.sha256()
    raise ValueError(
        f"Unsupported checksum algorithm={algorithm!r}; "
        f"expected one of {sorted(SUPPORTED_CHECKSUM_ALGORITHMS)}"
    )


def compute_layer_group_fingerprint(layer_specs: Sequence[Mapping[str, Any]]) -> str:
    """Compute a TP-invariant canonical structural fingerprint across a KV/Mamba layer group."""
    hasher = hashlib.sha256()
    hasher.update(b"xengine.layer_group.v1\0")
    canonical_items: list[tuple[str, str, int, int, str]] = []
    for spec in layer_specs:
        canonical_items.append(
            (
                str(spec.get("layer_name", "")),
                str(spec.get("kind", "attention")),
                int(spec.get("global_heads", 0)),
                int(spec.get("state_bytes", 0)),
                str(spec.get("dtype", "bf16")),
            )
        )
    for item in sorted(canonical_items):
        hasher.update(repr(item).encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()[:16]


def compute_kv_page_checksum(
    payload: Any,
    *,
    algorithm: str = "blake2b",
    layer_fingerprint: str = "",
    quant_slice_bytes: int | None = None,
) -> str:
    """Compute a deterministic digest for a raw or quantized KV page buffer."""
    if quant_slice_bytes is not None and quant_slice_bytes <= 0:
        raise ValueError(f"quant_slice_bytes must be > 0 (got {quant_slice_bytes})")
    view = _as_readonly_bytes(payload)
    total_len = len(view)
    hasher = _new_hasher(algorithm)
    hasher.update(b"xengine.kv_page.v1\0")
    hasher.update(layer_fingerprint.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(struct.pack("<QQ", total_len, quant_slice_bytes or 0))
    if quant_slice_bytes is not None and total_len > 2 * quant_slice_bytes:
        hasher.update(view[:quant_slice_bytes])
        mid = total_len // 2
        half = max(1, quant_slice_bytes // 2)
        hasher.update(view[mid - half : mid + half])
        hasher.update(view[-quant_slice_bytes:])
    else:
        hasher.update(view)
    return f"{algorithm.strip().lower()}:{hasher.hexdigest()}"


def verify_kv_page_checksum(
    payload: Any,
    expected_checksum: str,
    *,
    algorithm: str = "blake2b",
    layer_fingerprint: str = "",
    quant_slice_bytes: int | None = None,
) -> bool:
    """Verify a KV page buffer against its expected deterministic checksum."""
    actual = compute_kv_page_checksum(
        payload,
        algorithm=algorithm,
        layer_fingerprint=layer_fingerprint,
        quant_slice_bytes=quant_slice_bytes,
    )
    return hmac.compare_digest(actual, expected_checksum)


def compute_recurrent_state_checksum(
    conv_state: Any,
    ssm_state: Any,
    *,
    conv_shape: tuple[int, ...] = (),
    ssm_shape: tuple[int, ...] = (),
    dtype: str = "bf16",
    layer_group: int = 0,
    algorithm: str = "blake2b",
) -> str:
    """Compute a domain-separated deterministic checksum for GDN/Mamba `(conv_state, ssm_state)`."""
    conv_view = _as_readonly_bytes(conv_state)
    ssm_view = _as_readonly_bytes(ssm_state)
    hasher = _new_hasher(algorithm)
    hasher.update(b"xengine.recurrent_state.v1\0")
    meta = (int(layer_group), str(dtype), tuple(int(x) for x in conv_shape), tuple(int(x) for x in ssm_shape))
    hasher.update(repr(meta).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(struct.pack("<QQ", len(conv_view), len(ssm_view)))
    hasher.update(conv_view)
    hasher.update(ssm_view)
    return f"{algorithm.strip().lower()}:{hasher.hexdigest()}"


def verify_recurrent_state_checksum(
    conv_state: Any,
    ssm_state: Any,
    expected_checksum: str,
    *,
    conv_shape: tuple[int, ...] = (),
    ssm_shape: tuple[int, ...] = (),
    dtype: str = "bf16",
    layer_group: int = 0,
    algorithm: str = "blake2b",
) -> bool:
    """Verify GDN/Mamba `(conv_state, ssm_state)` bytes against their stored checksum."""
    actual = compute_recurrent_state_checksum(
        conv_state,
        ssm_state,
        conv_shape=conv_shape,
        ssm_shape=ssm_shape,
        dtype=dtype,
        layer_group=layer_group,
        algorithm=algorithm,
    )
    return hmac.compare_digest(actual, expected_checksum)


@dataclass(frozen=True)
class OffloadErrorEvent:
    """Structured error event emitted when a copy engine or checksum verification fails."""

    error_kind: str
    direction: str
    slot_ids: tuple[int, ...]
    message: str
    exception_type: str
    fatal: bool
    timestamp_ns: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_kind": self.error_kind,
            "direction": self.direction,
            "slot_ids": list(self.slot_ids),
            "message": self.message,
            "exception_type": self.exception_type,
            "fatal": self.fatal,
            "timestamp_ns": self.timestamp_ns,
        }


@dataclass(frozen=True)
class OffloadHealthStatus:
    """Snapshot of offload transfer engine health, degradation, and quarantine state."""

    degraded: bool
    d2h_disabled: bool
    h2d_disabled: bool
    quarantined_slots: tuple[int, ...]
    fatal_errors: int
    transient_errors: int
    checksum_errors: int
    skipped_ops_while_degraded: int
    event_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "degraded": self.degraded,
            "d2h_disabled": self.d2h_disabled,
            "h2d_disabled": self.h2d_disabled,
            "quarantined_slots": list(self.quarantined_slots),
            "fatal_errors": self.fatal_errors,
            "transient_errors": self.transient_errors,
            "checksum_errors": self.checksum_errors,
            "skipped_ops_while_degraded": self.skipped_ops_while_degraded,
            "event_count": self.event_count,
        }


@dataclass(frozen=True)
class TransferOutcome:
    """Structured outcome returned by error-contained offload execution."""

    succeeded: bool
    degraded: bool
    skipped: bool
    ops_executed: int = 0
    error_event: OffloadErrorEvent | None = None


@dataclass(frozen=True)
class TransferBatchOutcome:
    """Structured outcome returned by explicit opt-in `HostDramKvTier.try_transfer()`."""

    succeeded: bool
    degraded: bool
    skipped: bool
    ops_executed: int = 0
    failed_slots: tuple[int, ...] = ()
    error_event: OffloadErrorEvent | None = None


class CopyEngineErrorContainment:
    """Contains backend copy-engine exceptions while letting invariant violations assert.

    Quarantines DRAM slots touched by a fatal DMA failure so async copies that
    may still land never corrupt recycled slots, and records structured
    `OffloadErrorEvent` telemetry instead of crashing the worker loop.
    """

    def __init__(self, *, max_events: int = 256) -> None:
        if max_events <= 0:
            raise ValueError(f"max_events must be > 0 (got {max_events})")
        self._events: deque[OffloadErrorEvent] = deque(maxlen=max_events)
        self._quarantined_slots: set[int] = set()
        self.degraded: bool = False
        self.d2h_disabled: bool = False
        self.h2d_disabled: bool = False
        self.fatal_errors: int = 0
        self.transient_errors: int = 0
        self.checksum_errors: int = 0
        self.skipped_ops_while_degraded: int = 0

    @property
    def quarantined_slots(self) -> frozenset[int]:
        return frozenset(self._quarantined_slots)

    @property
    def events(self) -> tuple[OffloadErrorEvent, ...]:
        return tuple(self._events)

    def is_slot_quarantined(self, slot_id: int) -> bool:
        return int(slot_id) in self._quarantined_slots

    def is_direction_disabled(self, direction: str) -> bool:
        if self.degraded:
            return True
        norm = direction.strip().lower()
        if norm in ("d2h", "recurrent_store"):
            return self.d2h_disabled
        if norm in ("h2d", "recurrent_restore"):
            return self.h2d_disabled
        return False

    def quarantine_slots(self, slot_ids: Sequence[int]) -> None:
        for sid in slot_ids:
            self._quarantined_slots.add(int(sid))

    def record_skipped_op(self, count: int = 1) -> None:
        self.skipped_ops_while_degraded += int(count)

    def record_error(
        self,
        *,
        error_kind: str,
        direction: str,
        slot_ids: Sequence[int],
        exc_or_message: BaseException | str,
        fatal: bool = True,
        quarantine_slots: bool = True,
    ) -> OffloadErrorEvent:
        norm_slots = tuple(int(s) for s in slot_ids)
        if isinstance(exc_or_message, BaseException):
            exc_type = type(exc_or_message).__name__
            msg = str(exc_or_message)
        else:
            exc_type = "OffloadError"
            msg = str(exc_or_message)

        event = OffloadErrorEvent(
            error_kind=error_kind,
            direction=direction,
            slot_ids=norm_slots,
            message=msg,
            exception_type=exc_type,
            fatal=bool(fatal),
            timestamp_ns=time.time_ns(),
        )
        self._events.append(event)
        if quarantine_slots and norm_slots:
            self.quarantine_slots(norm_slots)
        if error_kind == "checksum_mismatch":
            self.checksum_errors += 1
        elif fatal:
            self.fatal_errors += 1
            self.degraded = True
            norm_dir = direction.strip().lower()
            if norm_dir in ("d2h", "recurrent_store"):
                self.d2h_disabled = True
            elif norm_dir in ("h2d", "recurrent_restore"):
                self.h2d_disabled = True
            else:
                self.d2h_disabled = True
                self.h2d_disabled = True
        else:
            self.transient_errors += 1
        return event

    def run_contained(
        self,
        fn: Callable[[], int | None],
        *,
        direction: str,
        slot_ids: Sequence[int] = (),
        contain_errors: bool = True,
    ) -> TransferOutcome:
        """Execute a copy-engine callable, containing backend failures without hiding bugs."""
        if self.is_direction_disabled(direction):
            self.record_skipped_op(max(1, len(slot_ids)))
            return TransferOutcome(
                succeeded=False,
                degraded=True,
                skipped=True,
                ops_executed=0,
                error_event=None,
            )
        try:
            ops = fn()
            return TransferOutcome(
                succeeded=True,
                degraded=self.degraded,
                skipped=False,
                ops_executed=int(ops) if ops is not None else len(slot_ids),
                error_event=None,
            )
        except INVARIANT_EXCEPTION_TYPES:
            raise
        except Exception as exc:
            if not contain_errors:
                raise
            event = self.record_error(
                error_kind="copy_engine_fatal",
                direction=direction,
                slot_ids=slot_ids,
                exc_or_message=exc,
                fatal=True,
                quarantine_slots=True,
            )
            return TransferOutcome(
                succeeded=False,
                degraded=True,
                skipped=False,
                ops_executed=0,
                error_event=event,
            )

    def drain_events(self) -> list[OffloadErrorEvent]:
        drained = list(self._events)
        self._events.clear()
        return drained

    def status(self) -> OffloadHealthStatus:
        return OffloadHealthStatus(
            degraded=self.degraded,
            d2h_disabled=self.d2h_disabled,
            h2d_disabled=self.h2d_disabled,
            quarantined_slots=tuple(sorted(self._quarantined_slots)),
            fatal_errors=self.fatal_errors,
            transient_errors=self.transient_errors,
            checksum_errors=self.checksum_errors,
            skipped_ops_while_degraded=self.skipped_ops_while_degraded,
            event_count=len(self._events),
        )

    def reset(self, *, force: bool = False) -> None:
        """Reset error status; refuses to drop quarantined slots unless `force=True`."""
        if not force:
            assert not self._quarantined_slots, (
                "Cannot reset CopyEngineErrorContainment with quarantined slots: "
                "a failed async transfer may still land on them"
            )
        self._quarantined_slots.clear()
        self._events.clear()
        self.degraded = False
        self.d2h_disabled = False
        self.h2d_disabled = False
        self.fatal_errors = 0
        self.transient_errors = 0
        self.checksum_errors = 0
        self.skipped_ops_while_degraded = 0


@dataclass(frozen=True)
class LookupResult:
    """Result of a strictly discovery-only prefix availability probe."""

    num_hits: int
    primary_hits: int
    secondary_hits: int
    statuses: tuple[HitStatus, ...]
    matched_keys: tuple[str, ...]


@dataclass(frozen=True)
class CommitHitsResult:
    """Result of an all-or-nothing transactional `commit_hits()` call."""

    committed: bool
    committed_keys: tuple[str, ...]
    promoted_keys: tuple[str, ...]
    released_keys: tuple[str, ...]
    reason: str = ""


@dataclass
class _PrimaryEntry:
    key: str
    slot_id: int
    ref_count: int = 0
    checksum: str = ""


class DramKvOffloadIndex:
    """PROTOTYPE / UNWIRED: Python reference index enforcing discovery-only lookup + commit_hits split.

    Not wired into XEngine's production Rust Master <-> Worker SHM hot path: live Host DRAM
    prefix indexing, eviction, and reload planning are owned by Rust `xe-kv::DramPrefixCache`
    (`crates/xe-kv/src/dram_tier.rs`) and `xe-scheduler` (`crates/xe-scheduler/src/serving/kv_lifecycle.rs`),
    which dispatch raw `(hbm_page_id, dram_slot_id, direction)` transfers over `StepOpcode::KvTransfer`.

    - `lookup(keys)` only probes availability and returns prefix hit count without mutating
      LRU recency, pin/ref counts, or triggering secondary-tier promotion.
    - `commit_hits(req_id, keys)` performs all-or-nothing pinning, LRU touch, and
      secondary-to-primary promotion only when the scheduler commits the request.
    """

    def __init__(
        self,
        capacity: int,
        *,
        containment: CopyEngineErrorContainment | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"DramKvOffloadIndex capacity must be > 0 (got {capacity})")
        self.capacity: int = int(capacity)
        self.containment: CopyEngineErrorContainment = (
            containment if containment is not None else CopyEngineErrorContainment()
        )
        self._primary: OrderedDict[str, _PrimaryEntry] = OrderedDict()
        self._slot_to_key: dict[int, str] = {}
        self._free_slots: deque[int] = deque(range(self.capacity))
        self._secondary: dict[str, str] = {}
        self._req_plans: dict[str, tuple[str, ...]] = {}
        self.promotions_performed: int = 0
        self.evictions_performed: int = 0

    def _evict_one_unpinned(self, protected_keys: frozenset[str] = frozenset()) -> int | None:
        for key, entry in list(self._primary.items()):
            if entry.ref_count > 0 or key in protected_keys:
                continue
            self._primary.pop(key)
            self._slot_to_key.pop(entry.slot_id, None)
            self.evictions_performed += 1
            if self.containment.is_slot_quarantined(entry.slot_id):
                continue
            return entry.slot_id
        return None

    def _acquire_slot(self, protected_keys: frozenset[str] = frozenset()) -> int | None:
        while self._free_slots:
            slot_id = self._free_slots.popleft()
            if not self.containment.is_slot_quarantined(slot_id):
                return slot_id
        return self._evict_one_unpinned(protected_keys=protected_keys)

    def insert_primary(self, key: str, *, checksum: str = "") -> int | None:
        """Insert or update a primary-tier resident block, evicting an unpinned LRU victim if full."""
        if not key:
            raise ValueError("Offload key must be non-empty")
        existing = self._primary.get(key)
        if existing is not None:
            if self.containment.is_slot_quarantined(existing.slot_id):
                self._primary.pop(key)
                self._slot_to_key.pop(existing.slot_id, None)
            else:
                existing.checksum = checksum or existing.checksum
                self._primary.move_to_end(key)
                return existing.slot_id
        slot_id = self._acquire_slot()
        if slot_id is None:
            return None
        self._primary[key] = _PrimaryEntry(key=key, slot_id=slot_id, ref_count=0, checksum=checksum)
        self._slot_to_key[slot_id] = key
        self._secondary.pop(key, None)
        return slot_id

    def insert_secondary(self, key: str, *, checksum: str = "") -> None:
        """Register a key residing in a secondary tier (eligible for promotion only on `commit_hits`)."""
        if not key:
            raise ValueError("Offload key must be non-empty")
        if key not in self._primary:
            self._secondary[key] = checksum

    def lookup(self, keys: Sequence[str]) -> LookupResult:
        """Discovery-only prefix probe: ZERO LRU mutation, ZERO pinning, ZERO promotion."""
        statuses: list[HitStatus] = []
        matched: list[str] = []
        primary_hits = 0
        secondary_hits = 0
        prefix_open = True

        for key in keys:
            entry = self._primary.get(key)
            if entry is not None:
                if self.containment.is_slot_quarantined(entry.slot_id):
                    statuses.append(HitStatus.QUARANTINED)
                    prefix_open = False
                else:
                    statuses.append(HitStatus.HIT_PRIMARY)
                    if prefix_open:
                        matched.append(key)
                        primary_hits += 1
            elif key in self._secondary:
                statuses.append(HitStatus.HIT_SECONDARY)
                if prefix_open:
                    matched.append(key)
                    secondary_hits += 1
            else:
                statuses.append(HitStatus.MISS)
                prefix_open = False

        return LookupResult(
            num_hits=len(matched),
            primary_hits=primary_hits,
            secondary_hits=secondary_hits,
            statuses=tuple(statuses),
            matched_keys=tuple(matched),
        )

    def _release_plan_keys(self, req_id: str) -> tuple[str, ...]:
        prev = self._req_plans.pop(req_id, ())
        for key in prev:
            entry = self._primary.get(key)
            if entry is not None:
                assert entry.ref_count > 0, (
                    f"Refcount underflow releasing key={key!r} for req_id={req_id!r}"
                )
                entry.ref_count -= 1
        return prev

    def release_request(self, req_id: str) -> tuple[str, ...]:
        """Release all committed pins held by `req_id`."""
        return self._release_plan_keys(req_id)

    def commit_hits(self, req_id: str, keys: Sequence[str]) -> CommitHitsResult:
        """Atomically pin and promote `keys` when the scheduler commits `req_id`.

        - Passing an empty `keys` sequence releases any prior plan for `req_id`.
        - All-or-nothing: if any requested key is missing, quarantined, or cannot be
          promoted due to pinned capacity exhaustion, no pins or promotions are mutated.
        """
        if not req_id:
            raise ValueError("req_id must be non-empty")
        unique_keys = tuple(dict.fromkeys(keys))
        if not unique_keys:
            released = self._release_plan_keys(req_id)
            return CommitHitsResult(
                committed=True,
                committed_keys=(),
                promoted_keys=(),
                released_keys=released,
            )

        if self.containment.degraded:
            return CommitHitsResult(
                committed=False,
                committed_keys=(),
                promoted_keys=(),
                released_keys=(),
                reason="copy_engine_degraded",
            )

        prev_keys = self._req_plans.get(req_id, ())
        prev_set = frozenset(prev_keys)
        requested_set = frozenset(unique_keys)

        to_promote: list[str] = []
        for key in unique_keys:
            entry = self._primary.get(key)
            if entry is not None:
                if self.containment.is_slot_quarantined(entry.slot_id):
                    return CommitHitsResult(
                        committed=False,
                        committed_keys=(),
                        promoted_keys=(),
                        released_keys=(),
                        reason=f"slot_quarantined:{key}",
                    )
            elif key in self._secondary:
                to_promote.append(key)
            else:
                return CommitHitsResult(
                    committed=False,
                    committed_keys=(),
                    promoted_keys=(),
                    released_keys=(),
                    reason=f"key_missing:{key}",
                )

        if to_promote:
            usable_free = sum(
                1 for sid in self._free_slots if not self.containment.is_slot_quarantined(sid)
            )
            evictable = sum(
                1
                for k, e in self._primary.items()
                if k not in requested_set
                and (e.ref_count == 0 or (e.ref_count == 1 and k in prev_set))
            )
            if usable_free + evictable < len(to_promote):
                return CommitHitsResult(
                    committed=False,
                    committed_keys=(),
                    promoted_keys=(),
                    released_keys=(),
                    reason="insufficient_primary_capacity_for_promotion",
                )

        # Validation succeeded: release prior plan, promote secondary hits, touch LRU, and pin.
        released = self._release_plan_keys(req_id)
        promoted: list[str] = []
        for key in to_promote:
            slot_id = self._acquire_slot(protected_keys=requested_set)
            assert slot_id is not None, (
                f"Expected available slot during validated promotion of key={key!r}"
            )
            checksum = self._secondary.pop(key)
            self._primary[key] = _PrimaryEntry(
                key=key, slot_id=slot_id, ref_count=0, checksum=checksum
            )
            self._slot_to_key[slot_id] = key
            promoted.append(key)
            self.promotions_performed += 1

        for key in unique_keys:
            entry = self._primary[key]
            entry.ref_count += 1
            self._primary.move_to_end(key)

        self._req_plans[req_id] = unique_keys
        return CommitHitsResult(
            committed=True,
            committed_keys=unique_keys,
            promoted_keys=tuple(promoted),
            released_keys=released,
        )

    def quarantine_slot(self, slot_id: int) -> str | None:
        """Remove any readable key mapped to `slot_id` and quarantine the slot permanently."""
        sid = int(slot_id)
        self.containment.quarantine_slots((sid,))
        key = self._slot_to_key.pop(sid, None)
        if key is not None:
            self._primary.pop(key, None)
        return key

    def slot_for_key(self, key: str) -> int | None:
        entry = self._primary.get(key)
        return entry.slot_id if entry is not None else None

    def pin_count(self, key: str) -> int:
        entry = self._primary.get(key)
        return entry.ref_count if entry is not None else 0

    def lru_order(self) -> tuple[str, ...]:
        """Return primary keys from least-recently-used to most-recently-used."""
        return tuple(self._primary.keys())

    def secondary_keys(self) -> frozenset[str]:
        return frozenset(self._secondary.keys())


def select_last_retained_decode_boundary(
    *,
    num_prompt_tokens: int,
    num_computed_tokens: int,
    num_in_flight_tokens: int,
    block_size: int,
    scheduler_block_size: int | None = None,
    max_offloadable_tokens: int | None = None,
    num_preemptions: int = 0,
    resumable: bool = False,
    is_finished: bool = True,
) -> int | None:
    """PROTOTYPE / UNWIRED: Select the last aligned decode token boundary for Mamba/GDN recurrent state offload.

    Not wired into XEngine's production scheduler (`xe-scheduler` drives preemption and APC
    checkpoint promotion in Rust; SHM wire protocol does not yet carry recurrent-state offload opcodes).

    Mirrors vLLM #69873 (`collect_finished_decode_states`):
    - Excludes in-flight tokens (`confirmed = num_computed_tokens - num_in_flight_tokens`).
    - Aligns down to the common scheduler grid (`scheduler_block_size`) and verifies
      alignment to the recurrent `block_size`.
    - Requires strictly decoding past `num_prompt_tokens` (`num_prompt_tokens < boundary`).
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0 (got {block_size})")
    grid = block_size if scheduler_block_size is None else int(scheduler_block_size)
    if grid <= 0:
        raise ValueError(f"scheduler_block_size must be > 0 (got {grid})")
    if num_preemptions > 0 or resumable or not is_finished:
        return None
    confirmed_tokens = max(0, int(num_computed_tokens) - int(num_in_flight_tokens))
    max_boundary = (
        confirmed_tokens
        if max_offloadable_tokens is None
        else min(confirmed_tokens, int(max_offloadable_tokens))
    )
    common_boundary = (confirmed_tokens // grid) * grid
    if common_boundary <= 0 or (common_boundary % block_size) != 0:
        return None
    if not (int(num_prompt_tokens) < common_boundary <= max_boundary):
        return None
    return common_boundary


def select_preemption_boundary(
    *,
    num_prompt_tokens: int,
    num_tokens: int,
    last_computed_tokens: int,
    block_size: int,
    enable_preemption_trigger: bool = False,
    has_in_flight_transfers: bool = False,
    is_same_step_reload: bool = False,
) -> int | None:
    """PROTOTYPE / UNWIRED: Select committed token boundary for opt-in `on_preemption` offload (vLLM #74021).

    Not wired into XEngine's production scheduler: live sequence preemption is driven by Rust
    `xe-scheduler` (`reclaim_kv_for_decode_step`), and recurrent-state offload on preemption
    requires a future Rust Master <-> Worker SHM wire-protocol extension.

    Bounds to `committed_cap = max(num_prompt_tokens, num_tokens - 1)` so rejected
    speculative drafts or unconfirmed sampled slots are never stored.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0 (got {block_size})")
    if not enable_preemption_trigger or has_in_flight_transfers or is_same_step_reload:
        return None
    committed_cap = max(int(num_prompt_tokens), int(num_tokens) - 1)
    committed_tokens = min(int(last_computed_tokens), committed_cap)
    if committed_tokens <= 0:
        return None
    boundary = (committed_tokens // block_size) * block_size
    return boundary if boundary > 0 else None


@dataclass(frozen=True)
class RecurrentStateSlot:
    """Host-CPU offloaded Mamba/GDN recurrent checkpoint `(conv_state, ssm_state)`."""

    block_hash: str
    token_boundary: int
    layer_group: int
    conv_state: bytes
    ssm_state: bytes
    conv_shape: tuple[int, ...] = ()
    ssm_shape: tuple[int, ...] = ()
    dtype: str = "bf16"
    trigger: str = STORE_TRIGGER_ON_BOUNDARY
    checksum: str = ""
    checksum_algorithm: str = "blake2b"

    def verify_checksum(self) -> bool:
        return verify_recurrent_state_checksum(
            self.conv_state,
            self.ssm_state,
            self.checksum,
            conv_shape=self.conv_shape,
            ssm_shape=self.ssm_shape,
            dtype=self.dtype,
            layer_group=self.layer_group,
            algorithm=self.checksum_algorithm,
        )


@dataclass
class _RecurrentEntry:
    slot: RecurrentStateSlot
    ref_count: int = 0


class BoundaryRecurrentOffloadStore:
    """PROTOTYPE / UNWIRED: Bounded CPU store for Mamba/GDN `(conv_state, ssm_state)` keyed by `(block_hash, layer_group)`.

    Not wired into XEngine's production SHM transfer path: `deepseek_v41_sm120.py` and
    `deepseek_v41_ascend.py` leave `recurrent_offload_slots=0`, and Rust `StepOpcode::KvTransfer`
    only transfers attention KV pages. Wiring recurrent-state CPU offload requires a future
    SHM wire-protocol extension.

    Enforces:
    - Explicit `on_boundary` (default enabled) and opt-in `on_preemption` triggers.
    - Discovery-only `lookup_state()` + transactional `commit_state_hit()` pinning.
    - Deterministic checksums on store and restore, immediately evicting corrupted slots.
    """

    def __init__(
        self,
        max_slots: int,
        *,
        enable_boundary_trigger: bool = True,
        enable_preemption_trigger: bool = False,
        checksum_algorithm: str = "blake2b",
        containment: CopyEngineErrorContainment | None = None,
    ) -> None:
        if max_slots <= 0:
            raise ValueError(f"BoundaryRecurrentOffloadStore max_slots must be > 0 (got {max_slots})")
        if checksum_algorithm.strip().lower() not in SUPPORTED_CHECKSUM_ALGORITHMS:
            raise ValueError(f"Unsupported checksum_algorithm={checksum_algorithm!r}")
        self.max_slots: int = int(max_slots)
        self.enable_boundary_trigger: bool = bool(enable_boundary_trigger)
        self.enable_preemption_trigger: bool = bool(enable_preemption_trigger)
        self.checksum_algorithm: str = checksum_algorithm.strip().lower()
        self.containment: CopyEngineErrorContainment = (
            containment if containment is not None else CopyEngineErrorContainment()
        )
        self._entries: OrderedDict[tuple[str, int], _RecurrentEntry] = OrderedDict()
        self._req_pins: dict[str, set[tuple[str, int]]] = {}
        self.stores_completed: int = 0
        self.stores_skipped_by_trigger: int = 0
        self.restores_completed: int = 0
        self.checksum_mismatches: int = 0

    def _trigger_enabled(self, trigger: str) -> bool:
        if trigger not in VALID_STORE_TRIGGERS:
            raise ValueError(
                f"Unsupported recurrent store trigger={trigger!r}; "
                f"expected one of {sorted(VALID_STORE_TRIGGERS)}"
            )
        if trigger == STORE_TRIGGER_ON_BOUNDARY:
            return self.enable_boundary_trigger
        return self.enable_preemption_trigger

    def _evict_one_unpinned(self) -> bool:
        for key, entry in list(self._entries.items()):
            if entry.ref_count > 0:
                continue
            self._entries.pop(key)
            return True
        return False

    def store_state(
        self,
        block_hash: str,
        *,
        token_boundary: int,
        conv_state: Any,
        ssm_state: Any,
        layer_group: int = 0,
        conv_shape: tuple[int, ...] = (),
        ssm_shape: tuple[int, ...] = (),
        dtype: str = "bf16",
        trigger: str = STORE_TRIGGER_ON_BOUNDARY,
    ) -> RecurrentStateSlot | None:
        """Store a boundary or preemption Mamba/GDN recurrent state snapshot with checksum."""
        if not block_hash:
            raise ValueError("block_hash must be non-empty")
        if token_boundary <= 0:
            raise ValueError(f"token_boundary must be > 0 (got {token_boundary})")
        if not self._trigger_enabled(trigger):
            self.stores_skipped_by_trigger += 1
            return None
        if self.containment.is_direction_disabled("recurrent_store"):
            self.containment.record_skipped_op(1)
            return None

        conv_bytes = bytes(_as_readonly_bytes(conv_state))
        ssm_bytes = bytes(_as_readonly_bytes(ssm_state))
        checksum = compute_recurrent_state_checksum(
            conv_bytes,
            ssm_bytes,
            conv_shape=conv_shape,
            ssm_shape=ssm_shape,
            dtype=dtype,
            layer_group=layer_group,
            algorithm=self.checksum_algorithm,
        )
        slot = RecurrentStateSlot(
            block_hash=block_hash,
            token_boundary=int(token_boundary),
            layer_group=int(layer_group),
            conv_state=conv_bytes,
            ssm_state=ssm_bytes,
            conv_shape=tuple(int(x) for x in conv_shape),
            ssm_shape=tuple(int(x) for x in ssm_shape),
            dtype=str(dtype),
            trigger=trigger,
            checksum=checksum,
            checksum_algorithm=self.checksum_algorithm,
        )
        store_key = (block_hash, int(layer_group))
        existing = self._entries.get(store_key)
        if existing is not None:
            existing.slot = slot
            self._entries.move_to_end(store_key)
        else:
            if len(self._entries) >= self.max_slots and not self._evict_one_unpinned():
                return None
            self._entries[store_key] = _RecurrentEntry(slot=slot, ref_count=0)
        self.stores_completed += 1
        return slot

    def lookup_state(self, block_hash: str, *, layer_group: int = 0) -> bool:
        """Discovery-only presence probe: zero LRU mutation and zero pinning."""
        if self.containment.is_direction_disabled("recurrent_restore"):
            return False
        return (block_hash, int(layer_group)) in self._entries

    def commit_state_hit(self, req_id: str, block_hash: str, *, layer_group: int = 0) -> bool:
        """Pin and touch LRU for a resident recurrent state when a request commits."""
        if not req_id:
            raise ValueError("req_id must be non-empty")
        if self.containment.is_direction_disabled("recurrent_restore"):
            return False
        store_key = (block_hash, int(layer_group))
        entry = self._entries.get(store_key)
        if entry is None:
            return False
        pinned = self._req_pins.setdefault(req_id, set())
        if store_key not in pinned:
            pinned.add(store_key)
            entry.ref_count += 1
        self._entries.move_to_end(store_key)
        return True

    def release_request(self, req_id: str) -> int:
        """Release all recurrent state pins held by `req_id`."""
        pinned = self._req_pins.pop(req_id, set())
        for store_key in pinned:
            entry = self._entries.get(store_key)
            if entry is not None:
                assert entry.ref_count > 0, (
                    f"Recurrent state refcount underflow for {store_key!r} (req_id={req_id!r})"
                )
                entry.ref_count -= 1
        return len(pinned)

    def restore_state(
        self,
        block_hash: str,
        *,
        layer_group: int = 0,
        verify_checksum: bool = True,
    ) -> RecurrentStateSlot | None:
        """Restore a stored `(conv_state, ssm_state)` snapshot, verifying its checksum."""
        if self.containment.is_direction_disabled("recurrent_restore"):
            self.containment.record_skipped_op(1)
            return None
        store_key = (block_hash, int(layer_group))
        entry = self._entries.get(store_key)
        if entry is None:
            return None
        slot = entry.slot
        if verify_checksum and not slot.verify_checksum():
            # A corrupted entry must never remain valid in the index.
            self._entries.pop(store_key, None)
            self.checksum_mismatches += 1
            self.containment.record_error(
                error_kind="checksum_mismatch",
                direction="recurrent_restore",
                slot_ids=(),
                exc_or_message=(
                    f"Recurrent state checksum mismatch for block_hash={block_hash!r}, "
                    f"layer_group={layer_group}"
                ),
                fatal=False,
                quarantine_slots=False,
            )
            return None
        self.restores_completed += 1
        return slot

    def lru_order(self) -> tuple[tuple[str, int], ...]:
        return tuple(self._entries.keys())

    def __len__(self) -> int:
        return len(self._entries)
