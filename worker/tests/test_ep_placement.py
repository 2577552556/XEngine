# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.ep_placement import (
    OnlineExpertLoadTracker,
    build_ep_dispatch_lut,
    compute_node_scoped_ep_plan,
    remap_dispatch_slots_zero_migration,
)


def test_node_scoped_ep_plan_covers_all_experts_and_remaps_with_zero_migration() -> None:
    hot_weights = [1.0] * 16
    hot_weights[3] = 50.0
    hot_weights[7] = 40.0

    plan = compute_node_scoped_ep_plan(
        num_experts=16,
        gpus_per_node=8,
        extra_slots_per_gpu=2,
        hot_expert_weights=hot_weights,
    )
    assert plan.slots_per_gpu == 4

    # Every expert appears exactly once in the node's disjoint base shard.
    all_base = [eid for shard in plan.rank_base_experts for eid in shard]
    assert sorted(all_base) == list(range(16))

    # Prefill mode (1 node, 0 active extra replicas): 1 target per expert, 0 weight migration.
    prefill_remap = remap_dispatch_slots_zero_migration(
        plan,
        participating_nodes=1,
        active_extra_replicas=0,
    )
    assert prefill_remap.migrated_weight_bytes == 0
    assert all(len(locs) == 1 for locs in prefill_remap.expert_targets.values())

    # Decode mode (3 nodes wide EP, 2 active extra replicas): 0 weight migration, hot experts fanned out.
    decode_remap = remap_dispatch_slots_zero_migration(
        plan,
        participating_nodes=3,
        active_extra_replicas=2,
    )
    assert decode_remap.migrated_weight_bytes == 0
    assert len(decode_remap.expert_targets[3]) > 3
    assert len(decode_remap.expert_targets[7]) > 3
    # Every target references a resident local slot on its node.
    for eid, locs in decode_remap.expert_targets.items():
        for global_rank, slot_idx in locs:
            local_rank = global_rank % plan.gpus_per_node
            assert plan.resident_experts(local_rank)[slot_idx] == eid


def test_node_scoped_ep_rejects_out_of_range_extra_replicas() -> None:
    plan = compute_node_scoped_ep_plan(num_experts=8, gpus_per_node=4, extra_slots_per_gpu=1)
    with pytest.raises(ValueError, match="active_extra_replicas"):
        remap_dispatch_slots_zero_migration(plan, participating_nodes=2, active_extra_replicas=2)


def test_env_config_parses_node_scoped_ep_knobs() -> None:
    cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_EP_PLACEMENT_SCOPE": "node",
            "XENGINE_EP_ACTIVE_EXTRA_REPLICAS": "2",
        }
    )
    assert cfg.ep_placement_scope == "node"
    assert cfg.ep_active_extra_replicas == 2
    assert "ep_scope=node(extra=2)" in cfg.format_log_line()


def test_ep_dispatch_lut_single_owner_invariant_and_hot_expert_skew_reduction() -> None:
    hot_weights = [1.0] * 32
    hot_weights[0] = 100.0  # heavily skewed expert on rank 0
    plan = compute_node_scoped_ep_plan(
        num_experts=32,
        gpus_per_node=8,
        extra_slots_per_gpu=1,
        hot_expert_weights=hot_weights,
    )
    remap_base = remap_dispatch_slots_zero_migration(
        plan, participating_nodes=1, active_extra_replicas=0
    )
    remap_extra = remap_dispatch_slots_zero_migration(
        plan, participating_nodes=1, active_extra_replicas=1
    )
    lut_base = build_ep_dispatch_lut(remap_base, num_experts=32, max_replicas_cap=2)
    lut_extra = build_ep_dispatch_lut(remap_extra, num_experts=32, max_replicas_cap=2)
    assert lut_base.max_replicas == 2 and lut_extra.max_replicas == 2
    assert lut_base.migrated_weight_bytes == 0 and lut_extra.migrated_weight_bytes == 0
    assert lut_extra.replica_counts[0] == 2

    # Every (row, k) pair must be owned by EXACTLY one rank across 0..7!
    for lut in (lut_base, lut_extra):
        for row in range(16):
            for k in range(6):
                eid = (row * 7 + k * 3) % 32
                n_rep = lut.replica_counts[eid]
                rep_idx = (row + k) % n_rep
                owners = [
                    r
                    for r in range(8)
                    if lut.owner_ranks[eid][rep_idx] == r
                ]
                assert len(owners) == 1
                owner = owners[0]
                slot = lut.local_slots[eid][rep_idx]
                assert plan.resident_experts(owner)[slot] == eid

    # Verify OnlineExpertLoadTracker measures lower imbalance with extra hot-expert replica active.
    tracker = OnlineExpertLoadTracker(32)
    tracker.observe([0] * 200 + list(range(32)) * 2)
    skew_base = tracker.rank_imbalance_ratio(remap_base, num_ranks=8)
    skew_extra = tracker.rank_imbalance_ratio(remap_extra, num_ranks=8)
    assert skew_extra < skew_base * 0.65, f"expected skew drop: base={skew_base:.2f}, extra={skew_extra:.2f}"


def test_runtime_loop_update_ep_replicas_opcode_matches_xe_wire() -> None:
    from xengine_worker.runtime_loop import OPCODE_UPDATE_EP_REPLICAS

    assert OPCODE_UPDATE_EP_REPLICAS == 6
