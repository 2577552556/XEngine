# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU unit tests for `xengine_worker.graph_lifecycle`."""

from __future__ import annotations

import pytest

from xengine_worker.graph_lifecycle import (
    GraphLifecycleRegistry,
    clear_named_graph_dicts,
    select_graph_bucket,
)


def test_select_graph_bucket_matches_scheduler_contract() -> None:
    buckets = (1, 2, 4, 8, 16, 32)
    assert select_graph_bucket(0, buckets) is None
    assert select_graph_bucket(-3, buckets) is None
    assert select_graph_bucket(1, buckets) == 1
    assert select_graph_bucket(3, buckets) == 4
    assert select_graph_bucket(16, buckets) == 16
    assert select_graph_bucket(32, buckets) == 32
    assert select_graph_bucket(33, buckets) is None
    assert select_graph_bucket(1, ()) is None


def test_graph_lifecycle_registry_recapture_order_and_active_stages() -> None:
    events: list[str] = []
    decode_graphs: dict[int, str] = {1: "g1", 2: "g2"}
    verify_graphs: dict[int, str] = {4: "v4"}
    aux_meta: set[int] = {10, 20}
    drafter_flag = {"cleared": 0, "active": True}

    reg = GraphLifecycleRegistry()
    reg.register_auxiliary([aux_meta], on_clear=lambda: events.append("aux_clear"))
    reg.register_stage("decode", [decode_graphs])
    reg.register_stage("verify", [verify_graphs])
    reg.register_stage(
        "drafter",
        on_clear=lambda: (
            drafter_flag.__setitem__("cleared", drafter_flag["cleared"] + 1),
            events.append("drafter_clear"),
        ),
        is_active=lambda: bool(drafter_flag["active"]),
    )

    def _capture() -> None:
        events.append("capture")
        assert decode_graphs == {}
        assert verify_graphs == {}
        assert aux_meta == set()
        decode_graphs[1] = "g1_new"
        # Leave verify_graphs empty to verify active_stages reflects post-capture state.

    stages = reg.recapture(
        sync_fn=lambda: events.append("sync"),
        barrier_fn=lambda: events.append("barrier"),
        empty_cache_fn=lambda: events.append("empty_cache"),
        pre_capture_fn=lambda: events.append("pre_capture"),
        capture_fn=_capture,
        post_barrier_fn=lambda: events.append("post_barrier"),
    )

    assert events == [
        "sync",
        "barrier",
        "aux_clear",
        "drafter_clear",
        "empty_cache",
        "pre_capture",
        "capture",
        "post_barrier",
    ]
    assert drafter_flag["cleared"] == 1
    assert stages == ["decode", "drafter"]

    cleared_count = reg.clear_all()
    assert cleared_count == 3
    assert decode_graphs == {}
    assert drafter_flag["cleared"] == 2


def test_graph_lifecycle_registry_cleans_partial_capture_on_failure() -> None:
    """Mid-capture failure (e.g. OOM after decode graphs were populated) must wipe all
    partially captured graphs, auxiliary state, and flush allocator memory."""
    decode_graphs: dict[int, str] = {1: "stale_decode"}
    verify_graphs: dict[int, str] = {2: "stale_verify"}
    aux_meta: set[int] = {99}
    drafter_clears = 0
    empty_cache_calls = 0

    def _clear_drafter() -> None:
        nonlocal drafter_clears
        drafter_clears += 1

    def _empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    reg = GraphLifecycleRegistry()
    reg.register_auxiliary([aux_meta])
    reg.register_stage("decode", [decode_graphs])
    reg.register_stage("verify", [verify_graphs])
    reg.register_stage("drafter", on_clear=_clear_drafter, is_active=lambda: False)

    def _partial_oom() -> None:
        decode_graphs[1] = "new_decode_before_oom"
        aux_meta.add(7)
        raise RuntimeError("CUDA out of memory while capturing verify stage")

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        reg.recapture(
            sync_fn=lambda: None,
            empty_cache_fn=_empty_cache,
            capture_fn=_partial_oom,
        )

    assert decode_graphs == {}
    assert verify_graphs == {}
    assert aux_meta == set()
    assert reg.active_stages() == []
    # Pre-capture clear + rollback clear; pre-capture flush + rollback flush.
    assert drafter_clears == 2
    assert empty_cache_calls == 2


def test_graph_lifecycle_registry_preserves_original_error_if_rollback_cleanup_fails() -> None:
    """A secondary error during rollback empty_cache() must not mask the root capture failure."""
    decode_graphs: dict[int, str] = {}
    calls = 0

    def _flaky_empty_cache() -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise RuntimeError("sticky CUDA device error in empty_cache")

    reg = GraphLifecycleRegistry()
    reg.register_stage("decode", [decode_graphs])

    def _partial_fail() -> None:
        decode_graphs[1] = "partial"
        raise ValueError("root capture error")

    with pytest.raises(ValueError, match="root capture error"):
        reg.recapture(
            sync_fn=lambda: None,
            empty_cache_fn=_flaky_empty_cache,
            capture_fn=_partial_fail,
        )

    assert decode_graphs == {}
    assert reg.active_stages() == []
    assert calls == 2


def test_clear_named_graph_dicts_handles_missing_and_non_containers() -> None:
    class _DummyDrafter:
        def __init__(self) -> None:
            self.mtp_full_graphs = {1: "a", 2: "b"}
            self.mtp_tail_graphs = [1, 2]
            self.non_container = 42

    d = _DummyDrafter()
    assert clear_named_graph_dicts(None, ("mtp_full_graphs",)) == 0
    cleared = clear_named_graph_dicts(
        d, ("mtp_full_graphs", "mtp_tail_graphs", "non_container", "absent_attr")
    )
    assert cleared == 2
    assert d.mtp_full_graphs == {}
    assert d.mtp_tail_graphs == []
