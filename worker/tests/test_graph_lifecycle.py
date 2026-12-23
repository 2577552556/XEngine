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


def test_graph_lifecycle_registry_propagates_capture_failure_cleanly() -> None:
    decode_graphs: dict[int, str] = {1: "stale"}
    reg = GraphLifecycleRegistry()
    reg.register_stage("decode", [decode_graphs])

    def _boom() -> None:
        raise RuntimeError("capture OOM")

    with pytest.raises(RuntimeError, match="capture OOM"):
        reg.recapture(
            sync_fn=lambda: None,
            empty_cache_fn=lambda: None,
            capture_fn=_boom,
        )
    # Stale graph must not remain after capture failure.
    assert decode_graphs == {}
    assert reg.active_stages() == []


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
