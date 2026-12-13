# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Node-scoped Wide Expert Parallelism (EP) placement with zero weight migration.

Phase 3 of the Agent-Adaptive Serving plan:
By scoping MoE expert weight placement (`--ep-placement-scope node`) to each
node's local GPU set (base partition + optional hot-expert redundant slots),
every node owns a complete, self-contained expert weight image. Dynamic P/D
role switches (`POST /admin/pd-role`) and EP group resizing activate or mask
resident local slots (`ep_active_extra_replicas`) with **zero cross-node weight
migration** (`migrated_weight_bytes == 0`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class NodeScopedEpPlan:
    """Immutable resident MoE expert layout for one physical node."""

    num_experts: int
    gpus_per_node: int
    extra_slots_per_gpu: int
    # rank -> tuple of resident logical expert ids (base experts first, then extra slots).
    rank_base_experts: tuple[tuple[int, ...], ...]
    rank_extra_experts: tuple[tuple[int, ...], ...]

    @property
    def slots_per_gpu(self) -> int:
        if not self.rank_base_experts:
            return 0
        return len(self.rank_base_experts[0]) + self.extra_slots_per_gpu

    def resident_experts(self, local_rank: int) -> tuple[int, ...]:
        """Return all resident logical expert ids on `local_rank` (base + extra)."""
        return self.rank_base_experts[local_rank] + self.rank_extra_experts[local_rank]


@dataclass(frozen=True)
class EpDispatchRemap:
    """Active dispatch table after changing P/D role or EP group membership."""

    participating_nodes: int
    active_extra_replicas: int
    # logical_expert_id -> tuple of `(global_rank, local_slot)` targets active for dispatch.
    expert_targets: dict[int, tuple[tuple[int, int], ...]]
    migrated_weight_bytes: int


def compute_node_scoped_ep_plan(
    *,
    num_experts: int,
    gpus_per_node: int,
    extra_slots_per_gpu: int = 0,
    hot_expert_weights: Sequence[float] | None = None,
) -> NodeScopedEpPlan:
    """Compute a deterministic node-local MoE expert placement.

    Every GPU in the node stores a disjoint base shard (`num_experts // gpus_per_node`
    plus remainder on low ranks) plus `extra_slots_per_gpu` redundant hot-expert
    replicas assigned to ranks that do not already own that expert in their base shard
    when possible. Because every node holds the identical complete expert set,
    adding or removing nodes from a Prefill or Decode EP group requires zero weight copies.
    """
    if num_experts <= 0:
        raise ValueError(f"num_experts must be > 0 (got {num_experts})")
    if gpus_per_node <= 0:
        raise ValueError(f"gpus_per_node must be > 0 (got {gpus_per_node})")
    if extra_slots_per_gpu < 0:
        raise ValueError(f"extra_slots_per_gpu must be >= 0 (got {extra_slots_per_gpu})")

    # 1. Disjoint base shard covering all `num_experts` inside the node.
    base_lists: list[list[int]] = [[] for _ in range(gpus_per_node)]
    for expert_id in range(num_experts):
        base_lists[expert_id % gpus_per_node].append(expert_id)

    # 2. Rank experts by descending popularity (tie-break by expert_id).
    if hot_expert_weights is not None:
        if len(hot_expert_weights) != num_experts:
            raise ValueError(
                f"hot_expert_weights length ({len(hot_expert_weights)}) must equal num_experts ({num_experts})"
            )
        ranked_experts = sorted(
            range(num_experts),
            key=lambda eid: (-float(hot_expert_weights[eid]), eid),
        )
    else:
        ranked_experts = list(range(num_experts))

    # 3. Assign extra redundant slots greedily across ranks, preferring ranks
    # that do not already hold the expert so hot experts gain intra-node fanout.
    extra_lists: list[list[int]] = [[] for _ in range(gpus_per_node)]
    total_extra = gpus_per_node * extra_slots_per_gpu
    if total_extra > 0:
        assigned_per_rank = [0] * gpus_per_node
        for slot_idx in range(total_extra):
            eid = ranked_experts[slot_idx % num_experts]
            candidates = [
                r for r in range(gpus_per_node) if assigned_per_rank[r] < extra_slots_per_gpu
            ]
            non_owners = [
                r for r in candidates if eid not in base_lists[r] and eid not in extra_lists[r]
            ]
            pool = non_owners if non_owners else candidates
            chosen_rank = min(pool, key=lambda r: (assigned_per_rank[r], r))
            extra_lists[chosen_rank].append(eid)
            assigned_per_rank[chosen_rank] += 1

    return NodeScopedEpPlan(
        num_experts=num_experts,
        gpus_per_node=gpus_per_node,
        extra_slots_per_gpu=extra_slots_per_gpu,
        rank_base_experts=tuple(tuple(xs) for xs in base_lists),
        rank_extra_experts=tuple(tuple(xs) for xs in extra_lists),
    )


def remap_dispatch_slots_zero_migration(
    plan: NodeScopedEpPlan,
    *,
    participating_nodes: int,
    active_extra_replicas: int,
) -> EpDispatchRemap:
    """Recompute active Wide-EP dispatch targets after a role or group-size change.

    Only activates resident local slots (`0..active_extra_replicas`) across the
    currently participating nodes, guaranteeing `migrated_weight_bytes == 0`.
    """
    if participating_nodes <= 0:
        raise ValueError(f"participating_nodes must be > 0 (got {participating_nodes})")
    if not 0 <= active_extra_replicas <= plan.extra_slots_per_gpu:
        raise ValueError(
            f"active_extra_replicas ({active_extra_replicas}) must be in "
            f"0..={plan.extra_slots_per_gpu}"
        )

    targets: dict[int, list[tuple[int, int]]] = {eid: [] for eid in range(plan.num_experts)}
    for node_idx in range(participating_nodes):
        rank_offset = node_idx * plan.gpus_per_node
        for local_rank in range(plan.gpus_per_node):
            global_rank = rank_offset + local_rank
            base = plan.rank_base_experts[local_rank]
            for slot_idx, eid in enumerate(base):
                targets[eid].append((global_rank, slot_idx))
            extra = plan.rank_extra_experts[local_rank][:active_extra_replicas]
            base_len = len(base)
            for extra_idx, eid in enumerate(extra):
                targets[eid].append((global_rank, base_len + extra_idx))

    return EpDispatchRemap(
        participating_nodes=participating_nodes,
        active_extra_replicas=active_extra_replicas,
        expert_targets={eid: tuple(locs) for eid, locs in targets.items()},
        migrated_weight_bytes=0,
    )


@dataclass(frozen=True)
class EpDispatchLut:
    """Compact deterministic lookup tables backing GPU `ep_remap_topk_sm120`.

    All arrays are `int32`-compatible row-major lists so CPU-only CI stays torch-free:
    - `replica_counts[eid]`: active replica count (`>= 1`) for logical expert `eid`.
    - `owner_ranks[eid][j]`: global EP rank owning replica `j` (`-1` when unused).
    - `local_slots[eid][j]`: local MoE slot index `0..slots_per_gpu-1` (`-1` when unused).
    """

    num_experts: int
    max_replicas: int
    replica_counts: tuple[int, ...]
    owner_ranks: tuple[tuple[int, ...], ...]
    local_slots: tuple[tuple[int, ...], ...]
    migrated_weight_bytes: int = 0


def build_ep_dispatch_lut(
    remap: EpDispatchRemap,
    *,
    num_experts: int,
    max_replicas_cap: int | None = None,
) -> EpDispatchLut:
    """Materialize an [`EpDispatchRemap`] into padded static LUTs for zero-sync GPU dispatch.

    When `max_replicas_cap` is provided (e.g. `participating_nodes * (1 + extra_slots_per_gpu)`),
    the LUT shape stays immutable across runtime `active_extra_replicas` toggles so live
    captured CUDA Graphs can update the GPU LUT buffers in-place without recapturing.
    """
    if num_experts <= 0:
        raise ValueError(f"num_experts must be > 0 (got {num_experts})")
    actual_max = max((len(remap.expert_targets.get(eid, ())) for eid in range(num_experts)), default=1)
    max_rep = max(1, actual_max if max_replicas_cap is None else max(actual_max, int(max_replicas_cap)))

    counts: list[int] = []
    owners: list[tuple[int, ...]] = []
    slots: list[tuple[int, ...]] = []
    for eid in range(num_experts):
        locs = remap.expert_targets.get(eid, ())
        if not locs:
            raise ValueError(f"logical expert {eid} has no active dispatch target in EpDispatchRemap")
        counts.append(len(locs))
        o_row = [-1] * max_rep
        s_row = [-1] * max_rep
        for j, (g_rank, l_slot) in enumerate(locs):
            o_row[j] = int(g_rank)
            s_row[j] = int(l_slot)
        owners.append(tuple(o_row))
        slots.append(tuple(s_row))

    return EpDispatchLut(
        num_experts=num_experts,
        max_replicas=max_rep,
        replica_counts=tuple(counts),
        owner_ranks=tuple(owners),
        local_slots=tuple(slots),
        migrated_weight_bytes=remap.migrated_weight_bytes,
    )


class OnlineExpertLoadTracker:
    """Lightweight sliding expert activation counter for EPLB skew telemetry & hot ranking."""

    def __init__(self, num_experts: int) -> None:
        if num_experts <= 0:
            raise ValueError(f"num_experts must be > 0 (got {num_experts})")
        self.num_experts = int(num_experts)
        self._counts: list[int] = [0] * self.num_experts

    def observe(self, expert_ids: Sequence[int]) -> None:
        for raw_id in expert_ids:
            eid = int(raw_id)
            if 0 <= eid < self.num_experts:
                self._counts[eid] += 1

    def hot_expert_weights(self) -> tuple[float, ...]:
        return tuple(float(c) for c in self._counts)

    def rank_imbalance_ratio(self, remap: EpDispatchRemap, num_ranks: int) -> float:
        """Compute `max_rank_load / mean_rank_load` assuming round-robin split across replicas."""
        if num_ranks <= 0:
            return 1.0
        loads = [0.0] * num_ranks
        for eid, cnt in enumerate(self._counts):
            if cnt <= 0:
                continue
            locs = remap.expert_targets.get(eid, ())
            if not locs:
                continue
            share = float(cnt) / float(len(locs))
            for g_rank, _slot in locs:
                if 0 <= g_rank < num_ranks:
                    loads[g_rank] += share
        total = sum(loads)
        if total <= 0.0:
            return 1.0
        mean = total / float(num_ranks)
        return max(loads) / mean

    def reset(self) -> None:
        for i in range(self.num_experts):
            self._counts[i] = 0
