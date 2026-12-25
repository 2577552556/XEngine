# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Backend-neutral Qwen4-35B-A3B runtime sizing & speculative MTP policy helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE: int = 64
QWEN4_DECODE_GRAPH_BUCKETS: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
)
QWEN4_VERIFY_GRAPH_BUCKETS: tuple[int, ...] = (
    1,
    2,
    3,
    4,
    6,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
)
QWEN4_PREFILL_GRAPH_BUCKETS: tuple[tuple[int, int], ...] = (
    (64, 1),
    (128, 2),
    (208, 4),
    (256, 4),
    (416, 8),
    (512, 8),
)
QWEN4_LONGCTX_PREFILL_GRAPH_BUCKETS: tuple[tuple[int, int], ...] = (
    (128, 1),
    (256, 1),
)


def select_qwen4_decode_bucket(num_seqs: int, max_seqs: int) -> int:
    """Return smallest decode graph bucket >= `num_seqs` and <= `max_seqs`, or 0."""
    if num_seqs <= 0:
        return 0
    for b in QWEN4_DECODE_GRAPH_BUCKETS:
        if num_seqs <= b <= max_seqs:
            return b
    return 0


def select_qwen4_verify_bucket(num_seqs: int, captured_buckets: Mapping[int, object]) -> int:
    """Return smallest captured verify bucket >= `num_seqs`, or 0."""
    if num_seqs <= 0 or not captured_buckets:
        return 0
    for b in QWEN4_VERIFY_GRAPH_BUCKETS:
        if num_seqs <= b and b in captured_buckets:
            return b
    return 0


def select_qwen4_prefill_bucket(
    total_tokens: int,
    num_seqs: int,
    captured_buckets: Mapping[tuple[int, int], object],
) -> tuple[int, int] | None:
    """Return smallest captured `(rows_bucket, seq_bucket)` prefill graph that can safely
    pad `total_tokens` across `num_seqs` (reserving 1 token per padded FIA TND sequence),
    or `None` when eager prefill must run.
    """
    if total_tokens <= 0 or num_seqs <= 0 or not captured_buckets:
        return None
    for key in QWEN4_PREFILL_GRAPH_BUCKETS:
        rows_b, seq_b = key
        if (
            key in captured_buckets
            and num_seqs <= seq_b
            and total_tokens + (seq_b - num_seqs) <= rows_b
        ):
            return key
    return None


def select_qwen4_longctx_prefill_bucket(
    total_tokens: int,
    num_seqs: int,
    lc_tier: int,
    captured_buckets: Mapping[tuple[int, int, int], object],
) -> tuple[int, int, int] | None:
    """Return smallest captured `(tier, rows_bucket, seq_bucket)` long-context prefill graph
    for single-sequence warm suffix prefills (`rows_bucket % num_seqs == 0`), or `None`.
    """
    if total_tokens <= 0 or num_seqs != 1 or lc_tier <= 0 or not captured_buckets:
        return None
    for rows_b, seq_b in QWEN4_LONGCTX_PREFILL_GRAPH_BUCKETS:
        key = (lc_tier, rows_b, seq_b)
        if key in captured_buckets and num_seqs == seq_b and total_tokens <= rows_b:
            return key
    return None


def select_qwen4_mtp_full_bucket(
    *,
    num_active: int,
    max_m: int,
    max_last_pos: int,
    num_draft_tokens: int,
    max_ctx: int,
    captured_buckets: Mapping[int, object],
    short_kv_cap: int = 0,
) -> int:
    """Return smallest captured single-replay MTP full-graph bucket, or 0 for eager."""
    if num_active <= 0 or not captured_buckets:
        return 0
    if max_m <= 0 or max_m > num_draft_tokens + 1:
        return 0
    if max_last_pos + num_draft_tokens >= max_ctx:
        return 0
    if short_kv_cap > 0 and max_last_pos + num_draft_tokens > short_kv_cap:
        return 0
    for b in QWEN4_VERIFY_GRAPH_BUCKETS:
        if num_active <= b and b in captured_buckets:
            return b
    return 0


def classify_qwen4_mtp_tail_regime(
    *,
    max_last_pos: int,
    num_draft_tokens: int,
    max_ctx: int,
    indexer_budget: int = 2048,
    disable_sparse_indexer: bool = False,
    short_kv_cap: int = 0,
) -> bool | None:
    """Classify post-prefill MTP tail steps `1..K-1` as short-ctx (`False`), long-ctx (`True`),
    or eager-only (`None`) when context bounds or the sparse-indexer threshold would change mid-tail.
    """
    if num_draft_tokens <= 1 or max_last_pos + num_draft_tokens >= max_ctx:
        return None
    if disable_sparse_indexer:
        if short_kv_cap > 0 and max_last_pos + num_draft_tokens > short_kv_cap:
            return None
        return False
    threshold = indexer_budget + 3
    first_lc = (max_last_pos + 2) > threshold
    last_lc = (max_last_pos + num_draft_tokens) > threshold
    if first_lc != last_lc:
        return None
    if not last_lc and short_kv_cap > 0 and max_last_pos + num_draft_tokens > short_kv_cap:
        return None
    return last_lc


def select_qwen4_mtp_tail_bucket(
    *,
    num_active: int,
    max_last_pos: int,
    num_draft_tokens: int,
    max_ctx: int,
    captured_buckets: Mapping[int, object],
) -> int:
    """Return smallest captured post-prefill MTP tail-graph bucket, or 0 for eager."""
    if num_active <= 0 or num_draft_tokens <= 1 or not captured_buckets:
        return 0
    if max_last_pos + num_draft_tokens >= max_ctx:
        return 0
    for b in QWEN4_VERIFY_GRAPH_BUCKETS:
        if num_active <= b and b in captured_buckets:
            return b
    return 0


QWEN4_FUSED_VERIFY_MAX_MTP_K = 4


def classify_qwen4_fused_verify_mtp_regime(
    *,
    min_pos: int,
    min_last_pos: int,
    max_last_pos_ub: int,
    num_draft_tokens: int,
    max_ctx: int,
    indexer_budget: int = 2048,
    disable_sparse_indexer: bool = False,
    longctx_tiers: Sequence[int] = (),
    short_kv_cap: int = 0,
) -> tuple[bool, int] | None:
    """Return `(is_longctx, lc_tier)` when the MTP full-graph regime is invariant
    across every possible greedy acceptance length `1..q_len`, else `None` (CPU fallback).
    """
    if (
        num_draft_tokens <= 0
        or num_draft_tokens > QWEN4_FUSED_VERIFY_MAX_MTP_K
        or min_pos < 0
        or max_last_pos_ub < min_last_pos
        or max_last_pos_ub + num_draft_tokens >= max_ctx
    ):
        return None
    if disable_sparse_indexer:
        if short_kv_cap > 0 and max_last_pos_ub + num_draft_tokens > short_kv_cap:
            return None
        return (False, 0)
    threshold = indexer_budget + 3
    min_lc = (min_last_pos + num_draft_tokens) > threshold
    max_lc = (max_last_pos_ub + num_draft_tokens) > threshold
    if min_lc != max_lc:
        return None
    if not max_lc:
        if short_kv_cap > 0 and max_last_pos_ub + num_draft_tokens > short_kv_cap:
            return None
        return (False, 0)
    tier_min = next(
        (int(t) for t in longctx_tiers if min_last_pos + num_draft_tokens + 1 <= int(t)),
        0,
    )
    tier_max = next(
        (int(t) for t in longctx_tiers if max_last_pos_ub + num_draft_tokens + 1 <= int(t)),
        0,
    )
    if tier_min <= 0 or tier_min != tier_max:
        return None
    return (True, tier_max)


def classify_qwen4_fused_prefill_mtp_regime(
    *,
    min_pos: int,
    max_last_pos: int,
    num_draft_tokens: int,
    max_ctx: int,
    is_longctx: bool,
    lc_tier: int = 0,
    indexer_budget: int = 2048,
    disable_sparse_indexer: bool = False,
    short_kv_cap: int = 0,
) -> tuple[bool, int] | None:
    """Return `(is_longctx, lc_tier)` when post-prefill MTP Step 0 and Tail `1..K-1`
    stay cleanly inside a single captured short-ctx or long-ctx prefill MTP NPUGraph regime,
    else `None` (fallback to standard CPU `draft()`).
    """
    if (
        num_draft_tokens <= 0
        or min_pos < 0
        or max_last_pos < min_pos
        or max_last_pos + num_draft_tokens >= max_ctx
    ):
        return None
    if disable_sparse_indexer:
        if short_kv_cap > 0 and max_last_pos + num_draft_tokens > short_kv_cap:
            return None
        return (False, 0)
    threshold = indexer_budget + 3
    if not is_longctx:
        if (max_last_pos + num_draft_tokens) > threshold:
            return None
        if short_kv_cap > 0 and max_last_pos + num_draft_tokens > short_kv_cap:
            return None
        return (False, 0)
    if min_pos < indexer_budget + 4 or lc_tier <= 0:
        return None
    if (max_last_pos + num_draft_tokens + 1) > int(lc_tier):
        return None
    return (True, int(lc_tier))


def update_qwen4_mtp_bypass_slots(
    *,
    step_slots: Sequence[int],
    start_positions: Sequence[int],
    verified_slots: Iterable[int],
    bypassed_slots: set[int],
    max_batch_size: int = DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE,
    restored_slots: Iterable[int] = (),
) -> set[int]:
    """Track per-slot MTP bypass state safely so bypassed sequences never corrupt MTP KV."""
    restored_set = {int(s) for s in restored_slots}
    for slot, spos in zip(step_slots, start_positions, strict=True):
        if int(spos) == 0 or int(slot) in restored_set:
            bypassed_slots.discard(int(slot))
    cap = max(int(max_batch_size), 1)
    active_count = len(step_slots)
    if active_count > cap:
        for slot in step_slots:
            bypassed_slots.add(int(slot))
    step_set = {int(s) for s in step_slots}
    # Keep track of active bypassed slots in this step
    _ = verified_slots
    return step_set & bypassed_slots


def compute_qwen4_sample_capacity(
    max_seqs: int,
    max_step_tokens: int,
    mtp_k: int,
) -> int:
    """Return sampling/logit staging row capacity safe for speculative verify concurrency."""
    spec_rows = max(int(max_seqs), 1) * (1 + max(int(mtp_k), 0))
    return min(max(int(max_step_tokens), 1), max(spec_rows, max(int(max_seqs), 1), 128))


def compute_qwen4_active_pages(
    max_pos_or_len: int,
    extra_tokens: int,
    max_pages_per_seq: int,
    *,
    page_block_tokens: int = 16,
) -> int:
    """Compute tight active page-table column prefix needed for H2D staging."""
    if max_pages_per_seq <= 0:
        return 0
    needed = (max(int(max_pos_or_len), 0) + max(int(extra_tokens), 0)) // page_block_tokens + 2
    return min(int(max_pages_per_seq), max(1, needed))


def is_qwen4_verify_graph_eligible(q_lens: Sequence[int], width: int) -> bool:
    """Return True when every sequence in the batch fits inside a width-`W` verify graph."""
    if width <= 0 or len(q_lens) == 0:
        return False
    return all(1 <= int(ql) <= int(width) for ql in q_lens)


def resolve_qwen4_effective_mtp_k(
    num_seqs: int,
    num_spec_tokens: int,
    high_batch_threshold: int = 0,
    high_batch_tokens: int = 0,
) -> int:
    """Match Rust `SpeculativeConfig::effective_num_tokens(active_batch_size)`."""
    k = int(num_spec_tokens)
    if k <= 0:
        return 0
    thr = int(high_batch_threshold)
    hi_k = int(high_batch_tokens)
    if thr > 0 and 0 < hi_k < k and int(num_seqs) >= thr:
        return hi_k
    return k


def select_qwen4_verify_graph_plan(
    q_lens: Sequence[int],
    num_seqs: int,
    *,
    low_width: int,
    low_graphs: Mapping[int, object],
    high_width: int = 0,
    high_graphs: Mapping[int, object] | None = None,
) -> tuple[int, int]:
    """Select `(verify_width, bucket)` preferring the tighter high-batch width when it fits.

    Returns `(0, 0)` when eager verify must run. Preferring `high_width` whenever
    `max(q_lens) <= high_width` keeps high-concurrency steps (`B >= threshold`) and
    batch-dropoff transition steps (surviving sequences carrying `high_width - 1` drafts)
    on the smaller verify NPUGraph without eager fallback.
    """
    if num_seqs <= 0 or len(q_lens) == 0:
        return (0, 0)
    if any(int(ql) <= 0 for ql in q_lens):
        return (0, 0)
    max_q = max(int(ql) for ql in q_lens)
    if high_width > 0 and high_graphs and max_q <= int(high_width):
        hb = select_qwen4_verify_bucket(num_seqs, high_graphs)
        if hb > 0:
            return (int(high_width), hb)
    if low_width > 0 and low_graphs and max_q <= int(low_width):
        lb = select_qwen4_verify_bucket(num_seqs, low_graphs)
        if lb > 0:
            return (int(low_width), lb)
    return (0, 0)


def update_qwen4_mtp_bypass_state(
    active_seqs: int,
    currently_bypassed: bool,
    max_batch_size: int = DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE,
) -> bool:
    """KV-safe concurrency bypass state machine with hysteresis."""
    cap = max(int(max_batch_size), 1)
    if active_seqs > cap:
        return True
    if currently_bypassed and active_seqs <= max(1, (cap * 3) // 4):
        return False
    return currently_bypassed


def choose_qwen4_gdn_v_splits(
    num_seqs: int,
    n_v: int,
    aiv_cores: int = 40,
    *,
    rows: int = 0,
) -> int:
    """Choose Dv=128 split factor in `{1, 2, 4, 8}` for Ascend GDN delta recurrence.

    Always selects the largest single-wave split (`num_seqs * n_v * vs <= aiv_cores`),
    which strictly cuts per-core Dv rows with zero extra wave loop overhead.
    For multi-wave prefill (`rows >= num_seqs * 16` and `num_seqs * n_v > aiv_cores`),
    also allows `v_splits=2` when it trims bottleneck row-waves by at least 20%
    (e.g., B=8 n_v=6 on 40 cores: 3x64=192 vs 2x128=256 rows/core).
    """
    if num_seqs <= 0 or n_v <= 0 or n_v > 32 or aiv_cores <= 1:
        return 1
    base_heads = int(num_seqs) * int(n_v)
    best_vs = 1
    for vs in (2, 4, 8):
        if base_heads * vs <= aiv_cores:
            best_vs = vs
    if best_vs == 1 and rows >= int(num_seqs) * 16 and base_heads > aiv_cores:
        base_cost = ((base_heads + aiv_cores - 1) // aiv_cores) * 128
        split2_cost = ((base_heads * 2 + aiv_cores - 1) // aiv_cores) * 64
        if split2_cost * 100 <= base_cost * 80:
            return 2
    return best_vs


QWEN4_ASCEND_950_P2P_AR_MAX_TOTAL_BYTES: int = 192 * 1024  # M<=12 @ TP4/H=2048
QWEN4_ASCEND_950_MC_P2P_AG_MAX_CHUNK_BYTES: int = 128 * 1024  # M<=128 @ TP4/H=2048
QWEN4_ASCEND_950_MC_P2P_RS_MAX_CHUNK_BYTES: int = 128 * 1024  # M<=128 @ TP4/H=2048


def select_qwen4_p2p_ar_mode(
    rows: int,
    hidden_size: int,
    world_size: int,
    *,
    p2p_enabled: bool,
    is_atlas_a2: bool = False,
    is_ascend_950: bool = False,
    is_moe: bool = False,
) -> str:
    """Select AllReduce transport mode: `"p2p"` (fused HCCS P2P) or `"hccl"` (HCCL ring/CCU).

    Atlas A2 (`Ascend910B*`) has narrower per-link HCCS bandwidth than Atlas A3 (`910C`), so
    HCCL AIV ring AllReduce (`1.75x` link traffic) outperforms all-to-all P2P (`7x` traffic)
    above 320 KiB total for Attention (`T <= 8` at TP8/H=2560) and 1280 KiB total for fused
    40-core MoE Stage 5b (`T <= 32`).
    Ascend 950 (`Ascend950*`, `HCCL_OP_EXPANSION_MODE=CCU_SCHED`) offloads larger collectives to
    hardware CCU; paired with 4-stream row-owned `qwen4_hc_combine_and_rmsnorm_prefill`, HCCL+HC
    beats 4-core AIV P2P above 192 KiB total (`T > 12` at TP4/H=2048).
    """
    if rows <= 0 or hidden_size <= 0 or world_size <= 1 or not p2p_enabled:
        return "hccl"
    if (hidden_size & 63) != 0:
        return "hccl"
    total_bytes = int(world_size) * int(rows) * int(hidden_size) * 2
    if is_ascend_950:
        cap = QWEN4_ASCEND_950_P2P_AR_MAX_TOTAL_BYTES
    elif is_atlas_a2:
        cap = (1280 if is_moe else 320) * 1024
    else:
        cap = 8 * 1024 * 1024
    return "p2p" if total_bytes <= cap else "hccl"


QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES: int = 1536 * 1024  # 1.5 MiB/rank (12 MiB @ TP8)


def select_qwen4_p2p_ag_mode(
    chunk_bytes: int,
    world_size: int,
    *,
    p2p_mc_enabled: bool,
    is_atlas_a2: bool = False,
    is_ascend_950: bool = False,
    has_hccl_group: bool = True,
) -> str:
    """Select SP-HC AllGather transport: `"p2p_mc"` or `"hccl"` (0-ULP bit-exact copy).

    Measured on 8x Ascend 910B4-1 (Atlas A2): 32-core MC-P2P beats HCCL up through
    1.5 MiB/rank (T<=2048 at TP8/H=2560), while pre-warmed HCCL AllGather (0-ULP exact)
    beats MC-P2P for T>=2816 (-3.35 ms @ T=2816, -2.52 ms @ T=4096). ReduceScatter stays
    on FP32-accumulated MC-P2P to avoid CANN HCCL BF16 ring-hop rounding (0.125 max_diff).
    On 4x Ascend 950 (`CCU_SCHED`), hardware CCU beats MC-P2P above 128 KiB/rank (`T > 128`).
    """
    if chunk_bytes <= 0 or world_size <= 1 or not p2p_mc_enabled:
        return "hccl"
    if not has_hccl_group:
        return "p2p_mc"
    if is_ascend_950:
        return (
            "p2p_mc"
            if int(chunk_bytes) <= QWEN4_ASCEND_950_MC_P2P_AG_MAX_CHUNK_BYTES
            else "hccl"
        )
    if is_atlas_a2:
        return "p2p_mc" if int(chunk_bytes) <= QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES else "hccl"
    return "p2p_mc" if int(world_size) * int(chunk_bytes) <= 32 * 1024 * 1024 else "hccl"


QWEN4_P2P_RS_HC_MC_MAX_HIDDEN: int = 2560
QWEN4_P2P_RS_HC_MC_MIN_SLICE_ELEMS: int = 32768
QWEN4_P2P_RS_HC_MC_SYM_SLOT_BYTES: int = 32 * 1024 * 1024


def should_use_qwen4_p2p_rs_hc_mc(
    local_rows: int,
    hidden_size: int,
    world_size: int,
    *,
    p2p_mc_enabled: bool,
    rs_chunk_cap_bytes: int | None = None,
    has_hccl_group: bool = True,
) -> bool:
    """Return True when SP-HC ReduceScatter + HC combine + RMSNorm can run in fused MC-P2P.

    Matches `AscendHcclCollectives.reduce_scatter_bf16` MC-P2P bounds (world_size in {4, 8},
    slice_elems > 32768, 64-aligned H <= 2560 fitting the 164 KB UB arena, total payload
    <= 32 MiB symmetric ring slot) with 0-ULP ascending FP32 reduction parity.
    """
    if (
        not p2p_mc_enabled
        or world_size not in (4, 8)
        or local_rows <= 0
        or hidden_size <= 0
        or hidden_size > QWEN4_P2P_RS_HC_MC_MAX_HIDDEN
        or (hidden_size & 63) != 0
    ):
        return False
    slice_elems = int(local_rows) * int(hidden_size)
    if slice_elems <= QWEN4_P2P_RS_HC_MC_MIN_SLICE_ELEMS:
        return False
    slice_bytes = slice_elems * 2
    if int(world_size) * slice_bytes > QWEN4_P2P_RS_HC_MC_SYM_SLOT_BYTES:
        return False
    if has_hccl_group and rs_chunk_cap_bytes is not None and slice_bytes > rs_chunk_cap_bytes:
        return False
    return True


def has_nvfp4_experts(weight_map: Mapping[str, str], mlp_prefix: str) -> bool:
    """ModelOpt mixed-precision exports may omit config_groups entirely."""
    return f"{mlp_prefix}experts.0.gate_proj.weight_scale_2" in weight_map


QWEN4_PACKED_H2D_MAX_ROWS: int = 1024
QWEN4_PACKED_H2D_MAX_SEQS: int = 128
QWEN4_PACKED_H2D_MAX_PAGES: int = 2048
QWEN4_PACKED_D2H_MAX_ROWS: int = 1024
QWEN4_PACKED_D2H_MAX_SEQS: int = 128
QWEN4_PACKED_D2H_MAX_K: int = 7


def compute_qwen4_h2d_pack_layout(
    *,
    total_tokens: int,
    copy_rows: int,
    num_seqs: int,
    copy_seqs: int,
    active_pages: int,
    num_sample_pack: int = 0,
    use_dev_tok: bool = False,
    has_qsl: bool = True,
) -> tuple[int, int, int, int, int, int, int, int] | None:
    """Return `(off_tok, off_pos, off_rs, off_qsl, off_sr, off_bt, bt_pack_stride, total_i32)`
    for single-copy contiguous H2D staging into `qwen4_unpack_step_inputs`, or `None` if
    the step exceeds kernel UB limits.

    `off_bt` and `bt_pack_stride` are aligned to 8 `int32` elements (32 bytes) so every
    GM->UB `DataCopyPad` read in `qwen4_unpack_step_inputs` is 32-byte aligned.
    """
    if (
        total_tokens <= 0
        or copy_rows < total_tokens
        or copy_rows > QWEN4_PACKED_H2D_MAX_ROWS
        or num_seqs <= 0
        or copy_seqs < num_seqs
        or copy_seqs > QWEN4_PACKED_H2D_MAX_SEQS
        or active_pages <= 0
        or active_pages > QWEN4_PACKED_H2D_MAX_PAGES
        or num_sample_pack < 0
        or num_sample_pack > copy_seqs
    ):
        return None
    off_tok = 0
    off_pos = 0 if use_dev_tok else int(total_tokens)
    off_rs = off_pos + int(total_tokens)
    off_qsl = off_rs + int(num_seqs)
    qsl_len = (int(num_seqs) + 1) if has_qsl else 0
    off_sr = off_qsl + qsl_len
    off_bt_raw = off_sr + int(num_sample_pack)
    off_bt = (off_bt_raw + 7) & ~7
    bt_pack_stride = (int(active_pages) + 7) & ~7
    total_i32 = off_bt + int(num_seqs) * bt_pack_stride
    return (off_tok, off_pos, off_rs, off_qsl, off_sr, off_bt, bt_pack_stride, total_i32)


def compute_qwen4_d2h_pack_len(
    *,
    num_out: int,
    num_seqs: int,
    k_draft: int,
) -> int | None:
    """Return flat `int32` element count for `qwen4_pack_step_outputs`, or `None` if outside
    kernel UB limits."""
    if (
        num_out <= 0
        or num_out > QWEN4_PACKED_D2H_MAX_ROWS
        or num_seqs <= 0
        or num_seqs > QWEN4_PACKED_D2H_MAX_SEQS
        or k_draft <= 0
        or k_draft > QWEN4_PACKED_D2H_MAX_K
    ):
        return None
    return 2 * int(num_out) + int(k_draft) * int(num_seqs)


QWEN4_HC_PREFILL_MIN_ROWS: int = 64
QWEN4_APC_GDN_NODE_TOKENS: int = 128
QWEN4_APC_GDN_GRAPH_SEG_COUNTS: tuple[int, ...] = (32, 24, 16, 8, 4, 2, 1)
QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS: tuple[int, ...] = (40, 36, 32, 24, 16, 12, 8, 5, 4, 2, 1)
QWEN4_WY_PREFILL_SHORT_SCAN_LIMIT: int = 8
QWEN4_SHORT_KV_GQA_MAX_LEN: int = 512
QWEN4_LONGCTX_PREFILL_TILE_M: int = 128


def plan_qwen4_longctx_prefill_tiles(
    total_tokens: int,
    rows_bucket: int,
    positions: Sequence[int],
    *,
    tile_m: int = QWEN4_LONGCTX_PREFILL_TILE_M,
    indexer_budget: int = 2048,
    compress_ratio: int = 4,
) -> tuple[list[int], list[int]]:
    """Compute per-tile `(q_lens, kv_lens)` for tiled-BSND long-context prefill NPUGraphs.

    Each `tile_m`-token tile shares one gathered `[budget + open_tail]` KV window sorted
    ascending with local blocks forced to the tail, matching eager `qwen4_qsa_prefill_sparse_fia`
    bit-for-bit while cutting sparse KV gather HBM traffic by `tile_m`x.
    """
    if tile_m <= 0 or rows_bucket <= 0 or rows_bucket % tile_m != 0:
        raise ValueError(f"rows_bucket={rows_bucket} must be a positive multiple of tile_m={tile_m}")
    if total_tokens <= 0 or total_tokens > rows_bucket:
        raise ValueError(f"total_tokens={total_tokens} out of range for rows_bucket={rows_bucket}")
    if len(positions) < total_tokens:
        raise ValueError(f"positions length {len(positions)} < total_tokens={total_tokens}")
    n_tiles = rows_bucket // tile_m
    rem_mask = compress_ratio - 1
    q_lens: list[int] = []
    kv_lens: list[int] = []
    for t in range(n_tiles):
        t_beg = t * tile_m
        if t_beg < total_tokens:
            q_len = min(tile_m, total_tokens - t_beg)
            last_idx = t_beg + q_len - 1
        else:
            q_len = 1
            last_idx = total_tokens - 1
        vis_max = int(positions[last_idx]) + 1
        kv_len = (
            indexer_budget + (vis_max & rem_mask)
            if vis_max >= indexer_budget + compress_ratio
            else max(1, vis_max)
        )
        q_lens.append(q_len)
        kv_lens.append(kv_len)
    return q_lens, kv_lens


def select_qwen4_verify_short_kv_gqa_splits(
    rows: int,
    max_kv_len: int,
    aiv_cores: int = 40,
) -> int:
    """Return split-K factor for zero-FIA `qsa_paged_gqa_gated` verify graphs, or 0 for FIA.

    On `B=1` short-context verify steps (`rows <= 5`, `max_kv_len <= 512`), 8-way Split-K
    `qsa_paged_gqa_gated` runs in a single wave across 32/40 AIV cores (`0.23-0.35ms` for 12L)
    and eliminates all 12 FIA `ExternalEvent` waits and `fia_update_stream` host launches.
    """
    if rows <= 0 or rows > 5 or max_kv_len <= 0 or max_kv_len > QWEN4_SHORT_KV_GQA_MAX_LEN:
        return 0
    if aiv_cores < 32:
        return 0
    return 8


def should_prune_qwen4_mtp_step0_rows(rows: int, num_seqs: int) -> bool:
    """Return True when MTP Step 0 can prune post-`qsa_prologue` rows from `rows` down to `num_seqs`.

    MTP has a single QSA+MoE layer with no GDN/PLE recurrence: once `qsa_prologue` scatters
    `K`, `V`, and `idx_k` for all `rows` tokens into MTP caches, attention/w_o/AR/HC/MoE/final_hc
    are strictly row-independent and only the `num_seqs` last rows per sequence feed `lm_head`
    and tail steps `1..K-1`.
    """
    return int(num_seqs) > 0 and int(rows) > int(num_seqs)


def build_qwen4_fused_spec_results(
    *,
    preds_list: Sequence[int],
    lps_list: Sequence[int],
    toks_list: Sequence[int],
    q_start_list: Sequence[int],
    seq_slots_list: Sequence[int],
    drafts_flat: Sequence[int],
    num_seqs: int,
    k_draft: int,
    is_prefill_last_only: bool,
) -> tuple[list[tuple[int, list[int], list[int], list[int]]], int, int]:
    """Fast-path greedy verification + draft pairing for fused verify/prefill MTP steps.

    Returns `(records, verify_seq_steps, verify_accepted_tokens)` where each record is
    `(req_slot, accepted_tokens, accepted_logprobs_bits, next_draft_tokens)`.
    """
    records: list[tuple[int, list[int], list[int], list[int]]] = []
    verify_seq_steps = 0
    verify_accepted = 0
    if is_prefill_last_only:
        for s in range(num_seqs):
            tok0 = int(preds_list[s])
            lp0 = int(lps_list[s]) & 0xFFFF_FFFF
            drafts = [int(drafts_flat[step_i * num_seqs + s]) for step_i in range(k_draft)]
            records.append((int(seq_slots_list[s]), [tok0], [lp0], drafts))
        return records, 0, 0

    for s in range(num_seqs):
        beg = int(q_start_list[s])
        end = int(q_start_list[s + 1])
        if end <= beg:
            continue
        acc = [int(preds_list[beg])]
        lps = [int(lps_list[beg]) & 0xFFFF_FFFF]
        for row in range(beg + 1, end):
            if int(preds_list[row - 1]) != int(toks_list[row]):
                break
            acc.append(int(preds_list[row]))
            lps.append(int(lps_list[row]) & 0xFFFF_FFFF)
        drafts = [int(drafts_flat[step_i * num_seqs + s]) for step_i in range(k_draft)]
        records.append((int(seq_slots_list[s]), acc, lps, drafts))
        if end - beg > 1:
            verify_seq_steps += 1
            verify_accepted += len(acc)
    return records, verify_seq_steps, verify_accepted


def select_qwen4_hc_prefill_fastpath(rows: int) -> bool:
    """Return True when HC vector ops should use the prefill-only double-buffered kernels.

    Strictly gates on `rows >= 64` so decode/verify steps (`T <= 32`) continue executing
    the exact incumbent kernels with zero register/UB or timing perturbation.
    """
    return int(rows) >= QWEN4_HC_PREFILL_MIN_ROWS


def plan_qwen4_apc_gdn_segment_chunks(
    seg_lens: Sequence[int],
    seg_ckpt_ids: Sequence[int],
    *,
    node_tokens: int = QWEN4_APC_GDN_NODE_TOKENS,
    graph_ks: Sequence[int] = QWEN4_APC_GDN_GRAPH_SEG_COUNTS,
) -> list[tuple[str, int, int]]:
    """Greedily partition APC GDN segments into multi-segment NPUGraph replays and eager tails.

    Returns a list of `(mode, start_seg_idx, count)` tuples where:
      - `mode == "graph"`: replay the captured `count`-segment NPUGraph covering `count`
        consecutive full `node_tokens`-length checkpoint segments starting at `start_seg_idx`.
      - `mode == "eager"`: run a single eager `npu_chunk_gated_delta_rule` segment (`count == 1`).
    """
    n = len(seg_lens)
    if n != len(seg_ckpt_ids):
        raise ValueError("seg_lens and seg_ckpt_ids must have the same length")
    ks = sorted((int(k) for k in graph_ks if int(k) > 0), reverse=True)
    plan: list[tuple[str, int, int]] = []
    i = 0
    while i < n:
        if ks and int(seg_lens[i]) == int(node_tokens) and int(seg_ckpt_ids[i]) >= 0:
            run_end = i
            while (
                run_end < n
                and int(seg_lens[run_end]) == int(node_tokens)
                and int(seg_ckpt_ids[run_end]) >= 0
            ):
                run_end += 1
            rem = run_end - i
            while rem > 0:
                chosen = next((k for k in ks if k <= rem), 0)
                if chosen > 0:
                    plan.append(("graph", i, chosen))
                    i += chosen
                    rem -= chosen
                else:
                    plan.append(("eager", i, 1))
                    i += 1
                    rem -= 1
        else:
            plan.append(("eager", i, 1))
            i += 1
    return plan


def plan_qwen4_apc_gdn_wy_padded_chunks(
    seg_lens: Sequence[int],
    seg_ckpt_ids: Sequence[int],
    *,
    node_tokens: int = QWEN4_APC_GDN_NODE_TOKENS,
    graph_ks: Sequence[int] = QWEN4_APC_GDN_GRAPH_SEG_COUNTS,
) -> list[tuple[str, int, int, int]]:
    """Partition APC GDN segments into Parallel-Scan WY-128 NPUGraph replays with tail padding.

    Returns a list of `(mode, start_seg_idx, seg_count, graph_k)` tuples where:
      - `mode == "wy"`: replay `graphs[graph_k]` across `seg_count <= graph_k` consecutive
        segments (full `node_tokens` checkpoint segments plus an optional trailing partial
        non-checkpoint segment `1 <= tail_len <= node_tokens`, zero-padded in-kernel to an
        exact state identity).
      - `mode == "eager"`: run a single eager `npu_chunk_gated_delta_rule` segment (`graph_k == 0`).
    """
    n = len(seg_lens)
    if n != len(seg_ckpt_ids):
        raise ValueError("seg_lens and seg_ckpt_ids must have the same length")
    ks_desc = sorted((int(k) for k in graph_ks if int(k) > 0), reverse=True)
    if not ks_desc:
        return [("eager", i, 1, 0) for i in range(n)]
    ks_asc = list(reversed(ks_desc))
    max_k = ks_desc[0]
    plan: list[tuple[str, int, int, int]] = []
    i = 0
    while i < n:
        run_end = i
        while (
            run_end < n
            and int(seg_lens[run_end]) == int(node_tokens)
            and int(seg_ckpt_ids[run_end]) >= 0
        ):
            run_end += 1
        if (
            run_end < n
            and 0 < int(seg_lens[run_end]) <= int(node_tokens)
            and int(seg_ckpt_ids[run_end]) < 0
        ):
            run_end += 1
        if run_end > i:
            rem = run_end - i
            while rem > max_k:
                plan.append(("wy", i, max_k, max_k))
                i += max_k
                rem -= max_k
            chosen_k = next(k for k in ks_asc if k >= rem)
            plan.append(("wy", i, rem, chosen_k))
            i = run_end
        else:
            plan.append(("eager", i, 1, 0))
            i += 1
    return plan


def plan_qwen4_wy_prefill_groups(
    req_slots: Sequence[int],
    q_lens: Sequence[int],
    start_pos: Sequence[int],
    *,
    graph_ks: Sequence[int] = QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS,
    chunk_tokens: int = QWEN4_APC_GDN_NODE_TOKENS,
) -> list[
    tuple[
        int,
        int,
        int,
        int,
        bool,
        list[int],
        list[float],
        list[int],
        list[int],
        int,
    ]
]:
    """Partition prefill sequences into batched multi-sequence WY-128 graph groups.

    Each returned group tuple is:
      `(graph_k, used_chunks, max_seq_chunks, init_slot, init_from_state,
        chunk_meta_flat, keep_mask_list, save_slots, save_chunk_indices, group_valid_tokens)`.

    Within a group, sequence 0 may start from an existing recurrent state (`init_from_state=True`
    when `start_pos > 0`), while all subsequent sequences in the same group have `start_pos == 0`
    and are isolated by `keep_mask_list[c0] = 0.0` so one Hillis-Steele parallel prefix scan
    processes all sequences simultaneously with zero cross-sequence leakage. Sequences longer
    than `max(graph_ks) * chunk_tokens` are split into chained `max_k`-chunk segments.
    """
    n_seqs = len(req_slots)
    if n_seqs != len(q_lens) or n_seqs != len(start_pos):
        raise ValueError("req_slots, q_lens, and start_pos must have equal length")
    ks_asc = sorted(int(k) for k in graph_ks if int(k) > 0)
    if not ks_asc:
        raise ValueError("graph_ks must contain at least one positive chunk count")
    max_k = ks_asc[-1]
    ct = int(chunk_tokens)
    groups: list[
        tuple[int, int, int, int, bool, list[int], list[float], list[int], list[int], int]
    ] = []

    cur_init_slot = -1
    cur_init_from_state = False
    cur_meta: list[int] = []
    cur_keep: list[float] = []
    cur_save_slots: list[int] = []
    cur_save_chunks: list[int] = []
    cur_used = 0
    cur_max_seq_c = 0
    cur_valid_toks = 0

    def _flush() -> None:
        nonlocal cur_init_slot, cur_init_from_state, cur_meta, cur_keep
        nonlocal cur_save_slots, cur_save_chunks, cur_used, cur_max_seq_c, cur_valid_toks
        if cur_used <= 0:
            return
        chosen_k = next(k for k in ks_asc if k >= cur_used)
        pad_c = chosen_k - cur_used
        if pad_c > 0:
            cur_meta.extend([0, 0] * pad_c)
            cur_keep.extend([1.0] * pad_c)
        groups.append(
            (
                chosen_k,
                cur_used,
                cur_max_seq_c,
                cur_init_slot,
                cur_init_from_state,
                cur_meta,
                cur_keep,
                cur_save_slots,
                cur_save_chunks,
                cur_valid_toks,
            )
        )
        cur_init_slot = -1
        cur_init_from_state = False
        cur_meta = []
        cur_keep = []
        cur_save_slots = []
        cur_save_chunks = []
        cur_used = 0
        cur_max_seq_c = 0
        cur_valid_toks = 0

    tok_beg = 0
    for si in range(n_seqs):
        slot = int(req_slots[si])
        q_len = int(q_lens[si])
        spos = int(start_pos[si])
        if q_len <= 0:
            continue
        nc_s = (q_len + ct - 1) // ct
        if nc_s > max_k:
            _flush()
            seg_off = 0
            seg_spos = spos
            while seg_off < q_len:
                seg_len = min(max_k * ct, q_len - seg_off)
                seg_nc = (seg_len + ct - 1) // ct
                cur_init_slot = slot
                cur_init_from_state = seg_spos > 0
                for c in range(seg_nc):
                    c_t0 = tok_beg + seg_off + c * ct
                    c_val = min(ct, seg_len - c * ct)
                    cur_meta.extend((c_t0, c_val))
                    cur_keep.append(1.0)
                cur_save_slots.append(slot)
                cur_save_chunks.append(seg_nc - 1)
                cur_used = seg_nc
                cur_max_seq_c = seg_nc
                cur_valid_toks = seg_len
                _flush()
                seg_off += seg_len
                seg_spos += seg_len
            tok_beg += q_len
            continue

        if cur_used > 0 and (spos > 0 or cur_used + nc_s > max_k):
            _flush()
        if cur_used == 0:
            cur_init_slot = slot
            cur_init_from_state = spos > 0
            first_keep = 1.0
        else:
            first_keep = 0.0
        for c in range(nc_s):
            c_t0 = tok_beg + c * ct
            c_val = min(ct, q_len - c * ct)
            cur_meta.extend((c_t0, c_val))
            cur_keep.append(first_keep if c == 0 else 1.0)
        cur_save_slots.append(slot)
        cur_save_chunks.append(cur_used + nc_s - 1)
        cur_used += nc_s
        if nc_s > cur_max_seq_c:
            cur_max_seq_c = nc_s
        cur_valid_toks += q_len
        tok_beg += q_len

    _flush()
    return groups


def plan_qwen4_qsa_prefill_sparse_split(
    q_lens: Sequence[int],
    start_pos: Sequence[int],
    *,
    topk_blocks: int = 512,
    tile_m: int = QWEN4_LONGCTX_PREFILL_TILE_M,
) -> tuple[
    list[tuple[int, int, int, int]],
    list[tuple[int, int, int, int, int, int]],
]:
    """Partition eager long-context QSA prefill tokens into dense prefix spans and sparse tiles.

    Tokens with `pos < topk_blocks * 4` (`budget_toks = 2048`) see at most `budget_toks`
    causal KV positions, so sparse attention equals exact dense causal attention and runs
    directly via paged TND FIA without indexer scoring, sorting, or KV gathering.
    Only tokens with `pos >= budget_toks` are grouped into `tile_m`-token sparse tiles.

    Returns `(dense_spans, sparse_tiles)` where:
      - `dense_spans`: list of `(seq_idx, tok_beg, dense_cnt, dense_kv_len)`
      - `sparse_tiles`: list of `(seq_idx, tok_beg, cnt, min_pos, max_pos, kv_len)`
    """
    if len(q_lens) != len(start_pos):
        raise ValueError("q_lens and start_pos must have the same length")
    if topk_blocks <= 0 or tile_m <= 0:
        raise ValueError("topk_blocks and tile_m must be positive")

    budget_toks = int(topk_blocks) * 4
    dense_spans: list[tuple[int, int, int, int]] = []
    sparse_tiles: list[tuple[int, int, int, int, int, int]] = []
    tok_off = 0
    for seq_i, (ql_raw, spos_raw) in enumerate(zip(q_lens, start_pos, strict=True)):
        ql = int(ql_raw)
        spos = int(spos_raw)
        if ql <= 0:
            continue
        dense_cnt = max(0, min(ql, budget_toks - spos))
        if dense_cnt > 0:
            dense_spans.append((seq_i, tok_off, dense_cnt, spos + dense_cnt))
        sparse_rel = dense_cnt
        while sparse_rel < ql:
            cnt = min(int(tile_m), ql - sparse_rel)
            t_beg = tok_off + sparse_rel
            min_p = spos + sparse_rel
            max_p = min_p + cnt - 1
            vis_max = max_p + 1
            kv_len = (
                budget_toks + (vis_max & 3)
                if vis_max >= budget_toks + 4
                else max(1, vis_max)
            )
            sparse_tiles.append((seq_i, t_beg, cnt, min_p, max_p, kv_len))
            sparse_rel += cnt
        tok_off += ql
    return dense_spans, sparse_tiles


QWEN4_QSA_CUBE_IDX_SCORE_MIN_BLKS: int = 2048


def should_use_qwen4_qsa_cube_idx_score(
    *,
    num_sparse_seqs: int,
    sparse_max_blks: int,
) -> bool:
    """Return True when single-sequence sparse QSA indexer scoring should use Cube matmul.

    On Ascend 910B4-1 (20 AIC / 40 AIV), with the fused Ascend C `qsa_cube_idx_score_epilogue`
    and pre-allocated `index_select`/`torch.mm` output buffers, Cube BF16 matmul overtakes the
    pure-AIV paged `qsa_idx_score` kernel starting at 2048 blocks (8K context: ~0.9ms vs 1.53ms
    AIV across 12 QSA layers; 12K: ~0.85ms vs 2.27ms; 28K: ~1.0ms vs 5.38ms).
    """
    return int(num_sparse_seqs) == 1 and int(sparse_max_blks) >= QWEN4_QSA_CUBE_IDX_SCORE_MIN_BLKS


def should_use_ascend_async_taskq(
    *,
    has_symbol: bool,
    native_ready: bool,
    no_aclnn: bool = False,
) -> bool:
    """Return True when C-ABI Ascend C kernels should dispatch via torch_npu's async TaskQueue.

    Passing `stream=0` to wrapped C-ABI launchers lets `torch_bridge.cpp` enqueue directly into
    `at_npu::native::OpCommand::RunOpApiV2` using `NPUStream::stream(false)`, preserving strict
    FIFO ordering with `torch.matmul`/HCCL and NPUGraph capture while eliminating per-op
    `torch.npu.current_stream().npu_stream` TaskQueue drains.
    """
    return bool(has_symbol) and bool(native_ready) and not bool(no_aclnn)


def align_qwen4_hc_down_rows(rows: int, *, has_inject: bool, capacity: int) -> int:
    """Return 16-aligned GEMM M for `hc.w_down` when `transB=True` NZ avoids a non-aligned cliff.

    On Ascend 910B4-1 CANN 9.2.1, `[N=352, K=10240]` FRACTAL_NZ (`transB=True`) is 0-ULP
    bit-exact and faster than `[K, N]` NZ across M<=16 (-0.32..-0.47ms/96L) and M>=128
    (-0.21..-2.40ms/96L), but hits a tiling cliff at non-16-aligned 16 < M < 64 (e.g. B=6
    verify M=24: 3.28ms vs 1.94ms at M=32). Padding M up to the next multiple of 16 within
    the pre-allocated workspace avoids the cliff while keeping output rows `0..rows-1` exact.
    """
    r = int(rows)
    if has_inject and 16 < r < 64 and (r & 15) != 0:
        aligned = (r + 15) & ~15
        if aligned <= int(capacity):
            return aligned
    return r


QWEN4_MIX_MOE_PREFILL_MIN_TOKENS: int = 513


def should_use_qwen4_mix_moe_prefill(
    *,
    rows: int,
    hidden_size: int,
    inter_size: int,
    do_p2p_ar: bool,
    has_prefill_kernel: bool,
) -> bool:
    """Return True when MoE should dispatch to the dedicated prefill-only MIX W8A8 kernel.

    Strictly gates on `rows >= 513` and `not do_p2p_ar` so decode/verify (`T <= 32`) and
    captured short/warm prefill graphs (`T <= 512`) continue running the untouched
    `qwen4_mix_w8a8_moe` binary with zero perturbation, while long prefills (`T=2810`, `T=4096`)
    benefit from wide-group NT=128 MAX_SUB=8 2-deep L0C Cube GMMs and 40-core slot-parallel
    routing/gather/SwiGLU stages.
    """
    return (
        bool(has_prefill_kernel)
        and not bool(do_p2p_ar)
        and int(rows) >= QWEN4_MIX_MOE_PREFILL_MIN_TOKENS
        and int(hidden_size) % 256 == 0
        and int(inter_size) % 128 == 0
    )


def should_use_qwen4_fused_apc_gdn_conv_save(
    *,
    gdn_conv_fast: bool,
    has_kernel: bool,
    is_decode: bool,
    is_verify: bool,
    rows: int,
    num_seqs: int,
    num_ckpts: int,
) -> bool:
    """Return True when GDN APC conv checkpoint saves fuse into `qwen4_gdn_conv1d_prefill_state`.

    Eliminates 36L per-layer strided `index_select` + `index_copy_` (~4.2-4.5 ms/chunk across
    T=128..4096) by copying each checkpoint's 3 contiguous rows directly inside the 40-core
    wide-chunk state kernel whenever every checkpoint has `rel >= 2` (`gdn_conv_fast`).
    """
    return (
        bool(gdn_conv_fast)
        and bool(has_kernel)
        and not bool(is_decode)
        and not bool(is_verify)
        and int(rows) >= 32
        and 0 < int(num_seqs) <= 512
        and int(num_ckpts) > 0
    )


def select_qwen4_lcp_single_apc_save(
    apc_save_ids: Sequence[int],
    *,
    num_seqs: int,
    total_tokens: int,
    num_recurrent_checkpoints: int,
    positions: Sequence[int] | None = None,
    compress_ratio: int = 4,
    min_rel_row: int = 8,
) -> tuple[int, int] | None:
    """Return `(rel_row, ckpt_id)` when a single-sequence warm-suffix prefill saves
    exactly one APC recurrent checkpoint whose PLE/GDN history windows (`rel_row >= 8`)
    lie strictly inside the current step and whose boundary aligns with the QSA Block-4
    indexer compression cadence (`(pos + 1) % compress_ratio == 0`), enabling single-replay
    captured long-context prefill NPUGraphs with in-graph APC checkpoint capture.
    """
    if num_seqs != 1 or total_tokens <= min_rel_row or num_recurrent_checkpoints <= 0:
        return None
    limit = min(int(total_tokens), len(apc_save_ids))
    found_rel = -1
    found_cid = -1
    for rel in range(limit):
        cid = int(apc_save_ids[rel])
        if cid >= 0:
            if found_rel >= 0:
                return None
            found_rel = rel
            found_cid = cid
    if (
        found_rel < int(min_rel_row)
        or found_cid < 0
        or found_cid >= int(num_recurrent_checkpoints)
    ):
        return None
    if positions is not None and compress_ratio > 1:
        if found_rel >= len(positions):
            return None
        if (int(positions[found_rel]) + 1) % int(compress_ratio) != 0:
            return None
    return (found_rel, found_cid)


class _RecordableEvent(Protocol):
    def record(self) -> object: ...


class _EventWaitingStream(Protocol):
    def wait_event(self, event: _RecordableEvent) -> object: ...


class Qwen4AscendPipelineSyncState:
    """Tracks depth-1 pipelined NPU step residency and cross-stream FIA ordering.

    Under `STEP_FLAG_NEXT_PREPUBLISHED`, `launch(N+1)` queues on the default stream
    before `finish(N)` synchronizes `end_events[N & 1]`. Clearing `queue_drained` or
    `fia_has_prev` while `in_flight_steps > 0` lets `launch(N+2)` bypass `torch_npu`'s
    TaskQueue or fire `fia_update_stream` before step `N+1` finishes its `ExternalEvent`
    waits/resets, causing lost-signal deadlocks on Ascend 910B/910C NPUGraph replay.
    """

    def __init__(self, fia_prev_done_events: Sequence[_RecordableEvent]) -> None:
        if len(fia_prev_done_events) != 2:
            raise ValueError("fia_prev_done_events must contain exactly 2 double-buffered events")
        self._fia_prev_done_events = (fia_prev_done_events[0], fia_prev_done_events[1])
        self._fia_prev_done_idx = 0
        self.fia_has_prev = False
        self.queue_drained = False
        self.in_flight_steps = 0

    def begin_launch(self) -> bool:
        was_drained = self.queue_drained
        self.queue_drained = False
        return was_drained

    def complete_launch(self) -> None:
        self.in_flight_steps += 1

    def wait_fia_prev_done(self, update_stream: _EventWaitingStream) -> None:
        if self.fia_has_prev:
            update_stream.wait_event(self._fia_prev_done_events[self._fia_prev_done_idx])

    def record_fia_prev_done(self) -> None:
        next_idx = self._fia_prev_done_idx ^ 1
        self._fia_prev_done_events[next_idx].record()
        self._fia_prev_done_idx = next_idx
        self.fia_has_prev = True

    def on_step_finished(self) -> bool:
        if self.in_flight_steps > 0:
            self.in_flight_steps -= 1
        if self.in_flight_steps == 0:
            self.queue_drained = True
            self.fia_has_prev = False
            return True
        return False

    def mark_device_drained(self) -> None:
        self.in_flight_steps = 0
        self.queue_drained = True
        self.fia_has_prev = False
