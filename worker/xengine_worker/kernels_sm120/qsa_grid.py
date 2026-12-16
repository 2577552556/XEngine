# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SM120 Block-4 QSA score grid and bounded workspace planning."""

from __future__ import annotations

QSA_PREFILL_SCORE_TILE_ROWS: int = 256
_QSA_PREFILL_COL_BUCKETS: tuple[int, ...] = (4096, 8192, 16384, 32768)


def compute_qsa_score_workspace_rows(
    max_step_tokens: int,
    decode_capacity: int,
    *,
    prefill_tile_rows: int = QSA_PREFILL_SCORE_TILE_ROWS,
) -> int:
    """Compute bounded row count for `qsa_scores_buf` (`[rows, max_blocks_per_seq]` FP32).

    Decode/verify requires at least `decode_capacity` contiguous rows for single-launch CUDA
    Graphs, while long-context prefill dynamically reshapes the fixed FP32 workspace budget
    into `(dyn_rows, eff_cols)` based on `max_kv_len` (saving 937.5 MiB/GPU at 256K /
    `max_step_tokens=4096` without mid/short-context tile launch overhead).
    """
    mt = max(1, int(max_step_tokens))
    dc = max(1, int(decode_capacity))
    tile = max(16, int(prefill_tile_rows))
    return max(dc, min(mt, tile))


def plan_qsa_prefill_score_view(
    rows: int,
    max_kv_len: int,
    buf_rows: int,
    buf_cols: int,
    *,
    is_contiguous: bool = True,
) -> tuple[int, int]:
    """Return `(tile_rows, eff_cols)` reshaping a fixed FP32 workspace to active KV blocks.

    Snaps `eff_cols` to a small power-of-2 bucket `(4096, 8192, 16384, 32768, buf_cols)` so
    FlashInfer CuTe-DSL caches at most 5 widths while letting `16K..128K` prefills use `4000`
    down to `500` rows/tile inside the same 62.5 MiB buffer.
    """
    r = max(1, int(rows))
    br = max(1, int(buf_rows))
    bc = max(1, int(buf_cols))
    if not is_contiguous or max_kv_len <= 0:
        return min(r, br), bc
    needed_blocks = max(512, int(max_kv_len) // 4)
    eff_cols = bc
    for bucket in _QSA_PREFILL_COL_BUCKETS:
        if bucket >= needed_blocks and bucket < bc:
            eff_cols = bucket
            break
    total_elems = br * bc
    dyn_rows = max(1, total_elems // eff_cols)
    return min(r, dyn_rows), eff_cols


def decode_score_splits(rows: int, score_capacity: int) -> int:
    """Select Split-K blocks for `_qsa_score_decode_splitk_kernel` using static capture shape."""
    if rows == 4 and score_capacity >= 16384:
        return 128
    return 64 if rows <= 4 else 32


def verify_score_splits(num_seqs: int, score_capacity: int) -> int:
    """Select Split-K blocks for `_qsa_score_prefill_tiled_kernel` on MTP verify paths.

    SM120 locked-clock sweeps on `_qsa_score_prefill_tiled_kernel` (c=1,2,4 x 16K..256K)
    vs legacy `64 if num_seqs <= 2 else 32` show 128 splits delivers -3.4% at c=2 256K
    (26.93 -> 26.01 us) and -31.3% at c=4 256K (51.30 -> 35.22 us when max_spec_batch_size>=4),
    with minor noise/tradeoff at c=1 256K (+1.2%) and c=2 64K (+1.6%).
    """
    if score_capacity >= 16384 and num_seqs <= 4:
        return 128
    return 64 if num_seqs <= 2 else 32


def prefill_score_splits(rows: int, max_kv_len: int) -> int:
    """Select Split-K blocks for `_qsa_score_prefill_tiled_kernel`."""
    if rows >= 4096 and 0 < max_kv_len <= 65536:
        return 16
    return 32
