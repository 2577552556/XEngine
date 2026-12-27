# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU unit tests for KV offload discovery/commit split, Mamba/GDN boundary state offload,
fatal copy-engine error containment, and deterministic KV + recurrent state checksums."""

from __future__ import annotations

import numpy as np
import pytest

from xengine_worker.kv_offload_policy import (
    STORE_TRIGGER_ON_BOUNDARY,
    STORE_TRIGGER_ON_PREEMPTION,
    BoundaryRecurrentOffloadStore,
    CopyEngineErrorContainment,
    DramKvOffloadIndex,
    HitStatus,
    compute_kv_page_checksum,
    compute_layer_group_fingerprint,
    compute_recurrent_state_checksum,
    select_last_retained_decode_boundary,
    select_preemption_boundary,
    verify_kv_page_checksum,
    verify_recurrent_state_checksum,
)


def test_lookup_is_strictly_discovery_only_and_commit_hits_promotes_and_pins() -> None:
    idx = DramKvOffloadIndex(capacity=3)
    idx.insert_primary("k0")
    idx.insert_primary("k1")
    idx.insert_primary("k2")
    idx.insert_secondary("k3", checksum="blake2b:sec3")

    before_lru = idx.lru_order()
    assert before_lru == ("k0", "k1", "k2")

    # Repeated lookup() calls must NOT mutate LRU, pins, or promote secondary entries.
    for _ in range(3):
        res = idx.lookup(["k0", "k3", "missing", "k1"])
        assert res.num_hits == 2
        assert res.primary_hits == 1
        assert res.secondary_hits == 1
        assert res.matched_keys == ("k0", "k3")
        assert res.statuses == (
            HitStatus.HIT_PRIMARY,
            HitStatus.HIT_SECONDARY,
            HitStatus.MISS,
            HitStatus.HIT_PRIMARY,
        )
        assert idx.lru_order() == before_lru
        assert idx.pin_count("k0") == 0
        assert idx.pin_count("k3") == 0
        assert "k3" in idx.secondary_keys()
        assert idx.promotions_performed == 0

    # commit_hits() promotes k3 (evicting unpinned LRU k1, since k0 is protected by the commit!),
    # pins both k0 and k3, and touches LRU recency.
    commit = idx.commit_hits("req-1", ["k0", "k3"])
    assert commit.committed is True
    assert commit.committed_keys == ("k0", "k3")
    assert commit.promoted_keys == ("k3",)
    assert idx.promotions_performed == 1
    assert "k3" not in idx.secondary_keys()
    assert idx.pin_count("k0") == 1
    assert idx.pin_count("k3") == 1
    assert idx.lru_order() == ("k2", "k0", "k3")

    # Empty commit_hits() acts as explicit release (unpinning req-1's plan).
    rel = idx.commit_hits("req-1", [])
    assert rel.committed is True
    assert rel.released_keys == ("k0", "k3")
    assert idx.pin_count("k0") == 0
    assert idx.pin_count("k3") == 0


def test_commit_hits_is_all_or_nothing_on_missing_or_capacity_exhaustion() -> None:
    idx = DramKvOffloadIndex(capacity=2)
    idx.insert_primary("a")
    idx.insert_primary("b")
    idx.insert_secondary("c")

    # Pin both primary slots under req-1 so no slot can be evicted for promotion.
    c1 = idx.commit_hits("req-1", ["a", "b"])
    assert c1.committed is True

    # req-2 tries to commit ["a", "c"] -> promotion of "c" cannot evict pinned "b".
    c2 = idx.commit_hits("req-2", ["a", "c"])
    assert c2.committed is False
    assert c2.reason == "insufficient_primary_capacity_for_promotion"
    # No partial pins leaked on "a", and "c" remains in secondary.
    assert idx.pin_count("a") == 1
    assert idx.pin_count("b") == 1
    assert "c" in idx.secondary_keys()

    # Partial missing key also commits nothing.
    c3 = idx.commit_hits("req-3", ["a", "nonexistent"])
    assert c3.committed is False
    assert c3.reason == "key_missing:nonexistent"
    assert idx.pin_count("a") == 1

    # Releasing req-1 allows req-2 to promote "c" and commit cleanly.
    idx.release_request("req-1")
    c4 = idx.commit_hits("req-2", ["a", "c"])
    assert c4.committed is True
    assert c4.promoted_keys == ("c",)
    assert idx.pin_count("a") == 1
    assert idx.pin_count("c") == 1


def test_boundary_and_preemption_recurrent_state_boundary_selection() -> None:
    # Finished decode request with prompt=64, computed=300, in_flight=12 -> confirmed=288.
    # With block_size=128, last aligned decode boundary is 256 (> prompt 64).
    assert (
        select_last_retained_decode_boundary(
            num_prompt_tokens=64,
            num_computed_tokens=300,
            num_in_flight_tokens=12,
            block_size=128,
            is_finished=True,
        )
        == 256
    )
    # In-flight tokens prevent overshooting unfinalized boundary.
    assert (
        select_last_retained_decode_boundary(
            num_prompt_tokens=64,
            num_computed_tokens=260,
            num_in_flight_tokens=8,
            block_size=128,
            is_finished=True,
        )
        == 128
    )
    # Preempted, resumable, or unfinished requests return None for finished-boundary trigger.
    assert (
        select_last_retained_decode_boundary(
            num_prompt_tokens=64,
            num_computed_tokens=300,
            num_in_flight_tokens=0,
            block_size=128,
            num_preemptions=1,
            is_finished=True,
        )
        is None
    )
    assert (
        select_last_retained_decode_boundary(
            num_prompt_tokens=64,
            num_computed_tokens=300,
            num_in_flight_tokens=0,
            block_size=128,
            resumable=True,
            is_finished=True,
        )
        is None
    )

    # Opt-in preemption trigger: disabled by default -> None.
    assert (
        select_preemption_boundary(
            num_prompt_tokens=128,
            num_tokens=260,
            last_computed_tokens=260,
            block_size=128,
            enable_preemption_trigger=False,
        )
        is None
    )
    # Enabled preemption trigger caps to committed horizon max(prompt, num_tokens - 1).
    assert (
        select_preemption_boundary(
            num_prompt_tokens=128,
            num_tokens=256,
            last_computed_tokens=260,
            block_size=128,
            enable_preemption_trigger=True,
        )
        == 128
    )
    assert (
        select_preemption_boundary(
            num_prompt_tokens=128,
            num_tokens=257,
            last_computed_tokens=256,
            block_size=128,
            enable_preemption_trigger=True,
        )
        == 256
    )
    # Skips when in-flight transfer or same-step cache-reset reload is active.
    assert (
        select_preemption_boundary(
            num_prompt_tokens=128,
            num_tokens=257,
            last_computed_tokens=256,
            block_size=128,
            enable_preemption_trigger=True,
            has_in_flight_transfers=True,
        )
        is None
    )
    assert (
        select_preemption_boundary(
            num_prompt_tokens=128,
            num_tokens=257,
            last_computed_tokens=256,
            block_size=128,
            enable_preemption_trigger=True,
            is_same_step_reload=True,
        )
        is None
    )


def test_boundary_recurrent_offload_store_roundtrip_triggers_and_corruption_eviction() -> None:
    store = BoundaryRecurrentOffloadStore(
        max_slots=2,
        enable_boundary_trigger=True,
        enable_preemption_trigger=False,
        checksum_algorithm="sha256",
    )
    conv = np.arange(32, dtype=np.uint8)
    ssm = np.arange(64, dtype=np.uint8)

    # Preemption trigger is opt-in and skipped when disabled.
    skipped = store.store_state(
        "blk-preempt",
        token_boundary=128,
        conv_state=conv,
        ssm_state=ssm,
        conv_shape=(4, 8),
        ssm_shape=(8, 8),
        trigger=STORE_TRIGGER_ON_PREEMPTION,
    )
    assert skipped is None
    assert store.stores_skipped_by_trigger == 1

    # Boundary trigger stores and checksums deterministically.
    stored = store.store_state(
        "blk-256",
        token_boundary=256,
        conv_state=conv,
        ssm_state=ssm,
        conv_shape=(4, 8),
        ssm_shape=(8, 8),
        trigger=STORE_TRIGGER_ON_BOUNDARY,
    )
    assert stored is not None
    assert stored.checksum.startswith("sha256:")
    assert stored.verify_checksum() is True

    # Discovery-only lookup does not mutate LRU or pins; commit_state_hit pins it.
    assert store.lookup_state("blk-256") is True
    assert store.commit_state_hit("req-1", "blk-256") is True

    # Fill capacity and verify pinned blk-256 is not evicted.
    store.store_state("blk-512", token_boundary=512, conv_state=conv, ssm_state=ssm)
    store.store_state("blk-768", token_boundary=768, conv_state=conv, ssm_state=ssm)
    assert store.lookup_state("blk-256") is True
    assert store.lookup_state("blk-512") is False
    assert store.lookup_state("blk-768") is True

    restored = store.restore_state("blk-256", verify_checksum=True)
    assert restored is not None
    assert restored.conv_state == conv.tobytes()
    assert restored.ssm_state == ssm.tobytes()
    assert store.restores_completed == 1

    # Simulate silent host DRAM bit-flip on blk-768: restore must detect checksum mismatch,
    # evict the corrupted slot from the index, record an OffloadErrorEvent, and return None.
    corrupt_entry = store._entries[("blk-768", 0)]
    bad_ssm = bytearray(corrupt_entry.slot.ssm_state)
    bad_ssm[-1] ^= 0x01
    corrupt_entry.slot = type(corrupt_entry.slot)(
        block_hash=corrupt_entry.slot.block_hash,
        token_boundary=corrupt_entry.slot.token_boundary,
        layer_group=corrupt_entry.slot.layer_group,
        conv_state=corrupt_entry.slot.conv_state,
        ssm_state=bytes(bad_ssm),
        conv_shape=corrupt_entry.slot.conv_shape,
        ssm_shape=corrupt_entry.slot.ssm_shape,
        dtype=corrupt_entry.slot.dtype,
        trigger=corrupt_entry.slot.trigger,
        checksum=corrupt_entry.slot.checksum,
        checksum_algorithm=corrupt_entry.slot.checksum_algorithm,
    )
    assert store.restore_state("blk-768", verify_checksum=True) is None
    assert store.checksum_mismatches == 1
    assert store.lookup_state("blk-768") is False
    events = store.containment.drain_events()
    assert len(events) == 1
    assert events[0].error_kind == "checksum_mismatch"
    assert events[0].direction == "recurrent_restore"
    assert events[0].fatal is False


def test_copy_engine_error_containment_contains_backend_errors_and_propagates_invariants() -> None:
    containment = CopyEngineErrorContainment()

    # Invariant bugs MUST assert/raise and never mark degraded.
    with pytest.raises(AssertionError, match="invariant broken"):
        containment.run_contained(
            lambda: (_ for _ in ()).throw(AssertionError("invariant broken")),
            direction="d2h",
            slot_ids=(1,),
        )
    with pytest.raises(ValueError, match="bad slot"):
        containment.run_contained(
            lambda: (_ for _ in ()).throw(ValueError("bad slot")),
            direction="h2d",
            slot_ids=(2,),
        )
    assert containment.degraded is False
    assert containment.quarantined_slots == frozenset()

    # Backend copy-engine failure (e.g. OSError / RuntimeError) is contained cleanly.
    outcome = containment.run_contained(
        lambda: (_ for _ in ()).throw(RuntimeError("DMA copy engine timeout")),
        direction="d2h",
        slot_ids=(3, 5),
    )
    assert outcome.succeeded is False
    assert outcome.degraded is True
    assert outcome.skipped is False
    assert outcome.error_event is not None
    assert outcome.error_event.error_kind == "copy_engine_fatal"
    assert outcome.error_event.slot_ids == (3, 5)
    assert containment.degraded is True
    assert containment.quarantined_slots == frozenset({3, 5})

    # Subsequent operations cleanly skip without invoking the failed backend.
    called = False

    def _should_not_run() -> int:
        nonlocal called
        called = True
        return 1

    follow_up = containment.run_contained(_should_not_run, direction="d2h", slot_ids=(7,))
    assert called is False
    assert follow_up.succeeded is False
    assert follow_up.degraded is True
    assert follow_up.skipped is True
    assert containment.status().skipped_ops_while_degraded == 1

    # Reset refuses to release quarantined slots unless force=True.
    with pytest.raises(AssertionError, match="quarantined slots"):
        containment.reset()
    containment.reset(force=True)
    assert containment.degraded is False
    assert containment.quarantined_slots == frozenset()


def test_deterministic_kv_and_recurrent_checksums_and_tp_invariant_fingerprint() -> None:
    fp_a = compute_layer_group_fingerprint(
        [
            {"layer_name": "layer.0.mamba", "kind": "mamba", "global_heads": 64, "state_bytes": 2048, "dtype": "bf16"},
            {"layer_name": "layer.1.attn", "kind": "attention", "global_heads": 8, "state_bytes": 4096, "dtype": "fp8"},
        ]
    )
    fp_b = compute_layer_group_fingerprint(
        [
            {"layer_name": "layer.1.attn", "kind": "attention", "global_heads": 8, "state_bytes": 4096, "dtype": "fp8"},
            {"layer_name": "layer.0.mamba", "kind": "mamba", "global_heads": 64, "state_bytes": 2048, "dtype": "bf16"},
        ]
    )
    assert fp_a == fp_b

    page = np.arange(4096, dtype=np.uint8)
    for algo in ("blake2b", "sha256"):
        digest = compute_kv_page_checksum(page, algorithm=algo, layer_fingerprint=fp_a)
        assert verify_kv_page_checksum(page, digest, algorithm=algo, layer_fingerprint=fp_a) is True
        tampered = page.copy()
        tampered[2048] ^= 0x80
        assert (
            verify_kv_page_checksum(tampered, digest, algorithm=algo, layer_fingerprint=fp_a)
            is False
        )

    # Quantized slice checksum mode catches head, mid, and tail bit flips deterministically.
    q_digest = compute_kv_page_checksum(page, algorithm="blake2b", quant_slice_bytes=64)
    assert verify_kv_page_checksum(page, q_digest, algorithm="blake2b", quant_slice_bytes=64) is True
    tail_flip = page.copy()
    tail_flip[-1] ^= 0x01
    assert (
        verify_kv_page_checksum(tail_flip, q_digest, algorithm="blake2b", quant_slice_bytes=64)
        is False
    )

    # Domain separation for recurrent states: swapping conv_state and ssm_state changes checksum.
    conv = b"\x01\x02\x03\x04"
    ssm = b"\x05\x06\x07\x08"
    c1 = compute_recurrent_state_checksum(conv, ssm, conv_shape=(2, 2), ssm_shape=(2, 2))
    c2 = compute_recurrent_state_checksum(ssm, conv, conv_shape=(2, 2), ssm_shape=(2, 2))
    assert c1 != c2
    assert verify_recurrent_state_checksum(conv, ssm, c1, conv_shape=(2, 2), ssm_shape=(2, 2))


def _import_host_dram_kv_tier_for_cpu_test():
    """Import real `HostDramKvTier` on CPU CI (uses real torch if installed, else a minimal NumPy stub)."""
    import importlib
    import sys
    import types

    if "torch" in sys.modules:
        import torch as real_torch

        mod = importlib.import_module("xengine_worker.kv_dram_tier")
        return mod, real_torch, None

    try:
        import torch as real_torch

        mod = importlib.import_module("xengine_worker.kv_dram_tier")
        return mod, real_torch, None
    except ModuleNotFoundError:
        pass

    torch_stub = types.ModuleType("torch")

    class _StubTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.ascontiguousarray(arr)

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        def is_contiguous(self) -> bool:
            return True

        def view(self, *args: object) -> _StubTensor:
            if len(args) == 1 and args[0] is torch_stub.uint8:
                return _StubTensor(self._arr.view(np.uint8))
            return _StubTensor(self._arr.reshape(*args))

        def is_pinned(self) -> bool:
            return False

        def data_ptr(self) -> int:
            return int(self._arr.ctypes.data)

        def numel(self) -> int:
            return int(self._arr.size)

        def numpy(self) -> np.ndarray:
            return self._arr

        def copy_(self, src: _StubTensor, non_blocking: bool = False) -> _StubTensor:
            self._arr[...] = src._arr
            return self

        def fill_(self, val: int) -> _StubTensor:
            self._arr.fill(val)
            return self

        def __getitem__(self, idx: object) -> object:
            out = self._arr[idx]
            return _StubTensor(out) if isinstance(out, np.ndarray) else out

        def __setitem__(self, idx: object, val: object) -> None:
            self._arr[idx] = val._arr if isinstance(val, _StubTensor) else val

    class _StubDevice:
        def __init__(self, typ: str) -> None:
            self.type = typ

    torch_stub.Tensor = _StubTensor
    torch_stub.uint8 = np.uint8
    torch_stub.int32 = np.int32
    torch_stub.device = _StubDevice
    torch_stub.empty = lambda shape, dtype=np.uint8, pin_memory=False, device=None: _StubTensor(
        np.zeros(shape, dtype=dtype)
    )
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_stub.version = types.SimpleNamespace(hip=None)

    sys.modules["torch"] = torch_stub
    sys.modules.pop("xengine_worker.kv_dram_tier", None)
    mod = importlib.import_module("xengine_worker.kv_dram_tier")

    def _cleanup() -> None:
        sys.modules.pop("xengine_worker.kv_dram_tier", None)
        if sys.modules.get("torch") is torch_stub:
            sys.modules.pop("torch", None)

    return mod, torch_stub, _cleanup


def test_host_dram_kv_tier_fail_stop_on_h2d_d2h_partial_and_checksum_errors_cpu() -> None:
    """Issue #221 Finding #01 regression (CPU CI): strict fail-stop & atomic checksum abort."""
    from xengine_worker.kv_offload_policy import (
        DramKvChecksumError,
        DramKvTransferError,
        TransferBatchOutcome,
    )

    mod, torch_like, cleanup = _import_host_dram_kv_tier_for_cpu_test()
    try:
        kv_d2h = mod.KV_TRANSFER_DIR_D2H
        kv_h2d = mod.KV_TRANSFER_DIR_H2D
        tier_cls = mod.HostDramKvTier

        def _make_buf(arr: np.ndarray):
            if hasattr(torch_like, "from_numpy"):
                return torch_like.from_numpy(arr.copy())
            return torch_like.Tensor(arr.copy())

        # 1. H2D failure propagates DramKvTransferError immediately; follow-up H2D also raises
        #    without invoking the failed copy backend a second time.
        buf = _make_buf(np.arange(4 * 32, dtype=np.uint8).reshape(4, 32))
        tier = tier_cls(
            [buf],
            total_hbm_blocks=4,
            num_dram_blocks=4,
            device=torch_like.device("cpu"),
        )
        assert tier.contain_transfer_errors is False

        calls = 0

        def _fail_h2d(*_args: object, **_kwargs: object) -> None:
            nonlocal calls
            calls += 1
            raise RuntimeError("simulated H2D DMA error")

        tier._dispatch_validated_copies = _fail_h2d

        with pytest.raises(DramKvTransferError, match="simulated H2D DMA error") as exc_info:
            tier.execute_transfers(
                np.array([1], dtype=np.int32),
                np.array([0], dtype=np.int32),
                np.array([kv_h2d], dtype=np.int32),
                1,
            )
        assert isinstance(exc_info.value, RuntimeError)
        assert exc_info.value.slot_ids == (0,)
        assert tier.degraded is True
        assert 0 in tier.quarantined_slots
        assert calls == 1

        # Second H2D on another slot MUST ALSO fail-stop (never silently return None).
        with pytest.raises(DramKvTransferError, match="degraded"):
            tier.execute_transfers(
                np.array([2], dtype=np.int32),
                np.array([1], dtype=np.int32),
                np.array([kv_h2d], dtype=np.int32),
                1,
            )
        assert calls == 1
        assert tier.health_status().skipped_ops_while_degraded == 1

        # Explicit opt-in try_transfer returns TransferBatchOutcome without crashing.
        outcome = tier.try_transfer(
            np.array([2], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([kv_h2d], dtype=np.int32),
            1,
        )
        assert isinstance(outcome, TransferBatchOutcome)
        assert outcome.succeeded is False
        assert outcome.degraded is True
        assert outcome.skipped is True
        assert calls == 1
        tier.close()

        # 2. D2H partial batch failure quarantines all touched DRAM slots and raises.
        buf_d2h = _make_buf(np.arange(4 * 32, dtype=np.uint8).reshape(4, 32))
        tier_d2h = tier_cls(
            [buf_d2h],
            total_hbm_blocks=4,
            num_dram_blocks=4,
            device=torch_like.device("cpu"),
        )
        partial_calls = 0

        def _fail_second_op(ops: list[tuple[int, int, int]], *, non_blocking: bool) -> None:
            nonlocal partial_calls
            partial_calls += 1
            raise OSError(f"DMA fault mid-batch on {len(ops)} ops (non_blocking={non_blocking})")

        tier_d2h._dispatch_validated_copies = _fail_second_op
        with pytest.raises(DramKvTransferError, match="DMA fault mid-batch"):
            tier_d2h.execute_transfers(
                np.array([0, 1], dtype=np.int32),
                np.array([2, 3], dtype=np.int32),
                np.array([kv_d2h, kv_d2h], dtype=np.int32),
                2,
            )
        assert partial_calls == 1
        assert tier_d2h.degraded is True
        assert {2, 3}.issubset(tier_d2h.quarantined_slots)
        events = tier_d2h.drain_error_events()
        assert len(events) == 1
        assert events[0].error_kind == "copy_engine_fatal"
        assert events[0].direction == "d2h"
        assert events[0].slot_ids == (2, 3)
        tier_d2h.close()

        # 3. Checksum mismatch in multi-page H2D batch MUST abort ENTIRE batch atomically
        #    BEFORE writing ANY page (never silently filtering out corrupted pages!).
        buf_ck = _make_buf(np.arange(4 * 32, dtype=np.uint8).reshape(4, 32))
        tier_ck = tier_cls(
            [buf_ck],
            total_hbm_blocks=4,
            num_dram_blocks=4,
            device=torch_like.device("cpu"),
            verify_checksums=True,
        )
        tier_ck.execute_transfers(
            np.array([0, 1], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            np.array([kv_d2h, kv_d2h], dtype=np.int32),
            2,
        )
        # Corrupt slot 0, leave slot 1 valid; paint HBM targets 2 and 3 with sentinel 0xAA.
        tier_ck.dram_arena.numpy()[0, 5] ^= 0xFF
        buf_ck.numpy()[2].fill(0xAA)
        buf_ck.numpy()[3].fill(0xAA)

        with pytest.raises(DramKvChecksumError, match="checksum mismatch") as ck_exc:
            tier_ck.execute_transfers(
                np.array([2, 3], dtype=np.int32),
                np.array([0, 1], dtype=np.int32),
                np.array([kv_h2d, kv_h2d], dtype=np.int32),
                2,
            )
        assert isinstance(ck_exc.value, DramKvTransferError)
        assert ck_exc.value.slot_ids == (0,)
        assert tier_ck.kv_checksum_mismatches == 1
        assert tier_ck.reload_ops == 0
        assert 0 in tier_ck.quarantined_slots
        assert 1 not in tier_ck.quarantined_slots
        # Atomic abort: NEITHER HBM[2] NOR sibling HBM[3] was written!
        assert bool(np.all(buf_ck.numpy()[2] == 0xAA))
        assert bool(np.all(buf_ck.numpy()[3] == 0xAA))

        # Quarantined slot 0 remains permanently unreadable via execute_transfers AND try_transfer.
        with pytest.raises(DramKvTransferError, match="quarantined"):
            tier_ck.execute_transfers(
                np.array([2], dtype=np.int32),
                np.array([0], dtype=np.int32),
                np.array([kv_h2d], dtype=np.int32),
                1,
            )
        q_outcome = tier_ck.try_transfer(
            np.array([2], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([kv_h2d], dtype=np.int32),
            1,
        )
        assert q_outcome.succeeded is False
        assert q_outcome.failed_slots == (0,)
        assert q_outcome.error_event is not None
        assert q_outcome.error_event.error_kind == "slot_quarantined"

        # Uncorrupted slot 1 alone can still reload cleanly because checksum error is non-fatal to tier.
        tier_ck.execute_transfers(
            np.array([3], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([kv_h2d], dtype=np.int32),
            1,
        )
        assert tier_ck.reload_ops == 1
        assert np.array_equal(buf_ck.numpy()[3], buf_ck.numpy()[1])

        # Invariant errors (out-of-bounds slot) still raise ValueError even through try_transfer.
        with pytest.raises(ValueError, match="dram_slot_id"):
            tier_ck.try_transfer(
                np.array([0], dtype=np.int32),
                np.array([99], dtype=np.int32),
                np.array([kv_h2d], dtype=np.int32),
                1,
            )
        tier_ck.close()
    finally:
        if cleanup is not None:
            cleanup()
