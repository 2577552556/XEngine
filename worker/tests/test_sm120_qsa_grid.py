# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU invariants for SM120 Block-4 QSA score grid, tile ownership, and bounded workspace."""

import ast
from pathlib import Path

import pytest

from xengine_worker.kernels_sm120.qsa_grid import (
    QSA_PREFILL_SCORE_TILE_ROWS,
    compute_qsa_score_workspace_rows,
    decode_score_splits,
    plan_qsa_prefill_score_view,
    prefill_score_splits,
    verify_score_splits,
)


@pytest.mark.parametrize(
    ("max_step_tokens", "decode_capacity", "expected"),
    [
        (4096, 20, 256),
        (4096, 64, 256),
        (4096, 256, 256),
        (4096, 512, 512),
        (128, 20, 128),
        (128, 256, 256),
    ],
)
def test_qsa_score_workspace_rows_bounded_and_safe(
    max_step_tokens: int, decode_capacity: int, expected: int
) -> None:
    rows = compute_qsa_score_workspace_rows(max_step_tokens, decode_capacity)
    assert rows == expected
    assert rows >= decode_capacity
    # At 256K (64000 blocks/seq, FP32) and mt=4096 / max_seqs=5 (sc=20), bounded tile=256
    # consumes 62.5 MiB instead of 1000 MiB (937.5 MiB/GPU saved).
    if max_step_tokens == 4096 and decode_capacity <= QSA_PREFILL_SCORE_TILE_ROWS:
        full_mib = (4096 * 64000 * 4) / (1024 * 1024)
        bounded_mib = (rows * 64000 * 4) / (1024 * 1024)
        assert full_mib - bounded_mib == pytest.approx(937.5)


@pytest.mark.parametrize(
    ("rows", "capacity", "expected"),
    [(1, 65536, 64), (4, 16383, 64), (4, 16384, 128), (4, 65536, 128), (5, 65536, 32)],
)
def test_decode_uses_static_capture_capacity(rows: int, capacity: int, expected: int) -> None:
    assert decode_score_splits(rows, capacity) == expected


@pytest.mark.parametrize(
    ("rows", "max_kv_len", "expected"),
    [
        (4096, 16384, (4000, 4096)),
        (4096, 16387, (4000, 4096)),
        (4096, 16388, (2000, 8192)),
        (4096, 32768, (2000, 8192)),
        (4096, 65536, (1000, 16384)),
        (4096, 131072, (500, 32768)),
        (4096, 256000, (256, 64000)),
        (4096, 0, (256, 64000)),
        (512, 16384, (512, 4096)),
        (128, 256000, (128, 64000)),
    ],
)
def test_plan_qsa_prefill_score_view_preserves_budget(
    rows: int, max_kv_len: int, expected: tuple[int, int]
) -> None:
    buf_rows, buf_cols = 256, 64000
    tile_rows, eff_cols = plan_qsa_prefill_score_view(rows, max_kv_len, buf_rows, buf_cols)
    assert (tile_rows, eff_cols) == expected
    assert tile_rows * eff_cols <= buf_rows * buf_cols
    if max_kv_len > 0:
        assert eff_cols >= max_kv_len // 4
    # Non-contiguous buffers fall back cleanly to the static 2D shape.
    assert plan_qsa_prefill_score_view(
        rows, max_kv_len, buf_rows, buf_cols, is_contiguous=False
    ) == (min(rows, buf_rows), buf_cols)


@pytest.mark.parametrize(
    ("num_seqs", "capacity", "expected"),
    [
        (1, 64000, 128),
        (2, 64000, 128),
        (4, 16384, 128),
        (5, 64000, 32),
        (1, 8192, 64),
        (2, 8192, 64),
        (3, 8192, 32),
    ],
)
def test_verify_score_splits_and_dispatch_wiring(
    num_seqs: int, capacity: int, expected: int
) -> None:
    assert verify_score_splits(num_seqs, capacity) == expected
    src = Path(__file__).parents[1] / "xengine_worker/kernels_sm120/qwen4_ops.py"
    fn = next(
        n
        for n in ast.parse(src.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "paged_qsa_decode_gated"
    )
    calls = {
        node.func.id
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert {"decode_score_splits", "verify_score_splits"} <= calls


@pytest.mark.parametrize(
    ("rows", "ctx", "expected"),
    [(256, 131072, 32), (2048, 8192, 32), (4096, 0, 32), (4096, 8192, 16), (4096, 65536, 16), (4096, 65537, 32)],
)
def test_prefill_grid(rows: int, ctx: int, expected: int) -> None:
    assert prefill_score_splits(rows, ctx) == expected


@pytest.mark.parametrize(
    ("name", "tile", "axis", "limit"),
    [
        ("_qsa_score_decode_splitk_kernel", 4, 1, "num_pages"),
        ("_qsa_score_prefill_tiled_kernel", 8, 2, "max_num_pages"),
    ],
)
def test_qsa_tile_grid_whole_tile_ownership(name: str, tile: int, axis: int, limit: str) -> None:
    src = Path(__file__).parents[1] / "xengine_worker/kernels_sm120/qwen4_ops.py"
    fn = next(
        n
        for n in ast.parse(src.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == name
    )
    statements = {
        ast.unparse(node).splitlines()[0]
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign | ast.For)
    }
    required = {
        f"split_id = tl.program_id({axis}).to(tl.int64)",
        f"p_start = split_id * {tile}",
        f"p_stride = tl.num_programs({axis}) * {tile}",
        f"for p_base in range(p_start, {limit}, p_stride):",
        f"p_valid = p_idx < {limit}",
        f"offs_p{tile} = tl.arange(0, {tile})",
    }
    assert required <= statements, (
        f"[XEngine-QSA-01] {name} lost whole-tile ownership {required - statements} | "
        "partial interior tiles race on scores from masked page 0 | "
        "Fix: stride in whole page tiles across the split grid"
    )

    # Verify mathematically that every block in 513..65536 is written exactly once with zero overlap.
    assert (129 + 63) // 64 < tile
    for splits in (16, 32, 64, 128):
        for blocks in (513, 514, 515, 516, 517, 2049, 4095, 5548, 32768, 65535, 65536):
            pages = (blocks + 3) // 4
            seen = bytearray(blocks)
            for split in range(splits):
                for page in range(split * tile, pages, splits * tile):
                    start = page * 4
                    end = min(start + tile * 4, blocks)
                    assert not any(seen[start:end])
                    seen[start:end] = bytes([1]) * (end - start)
            assert all(seen)


def test_qsa_prefill_tiled_kernel_clips_row_tile_bounds() -> None:
    """[XEngine-QSA-02] Verify prefill scoring clips `[q_start, q_end)` to `[tile_start, tile_end)`."""
    src = Path(__file__).parents[1] / "xengine_worker/kernels_sm120/qwen4_ops.py"
    fn = next(
        n
        for n in ast.parse(src.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_qsa_score_prefill_tiled_kernel"
    )
    statements = {
        ast.unparse(node).splitlines()[0]
        for node in ast.walk(fn)
        if isinstance(node, ast.Assign)
    }
    required = {
        "eff_start = tl.maximum(q_start, t_start)",
        "eff_end = tl.minimum(q_end, t_end)",
        "local_score_rows = safe_rows - t_start",
    }
    assert required <= statements, (
        f"[XEngine-QSA-02] _qsa_score_prefill_tiled_kernel missing tile bounds {required - statements} | "
        "bounded qsa_scores_buf requires local row indexing `safe_rows - t_start` | "
        "Fix: intersect sequence [q_start, q_end) with [tile_start, tile_end) and index locally"
    )


def test_qsa_prologue_never_reads_output_buffers() -> None:
    path = Path(__file__).parents[1] / "xengine_worker/kernels_sm120/qwen4_ops.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    kernel = next(
        fn
        for fn in tree.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "_qwen4_qsa_qkv_and_idxq_prologue_kernel"
    )
    outputs = {"q_out_ptr", "idx_q_out_ptr", "k_cache_ptr", "v_cache_ptr", "gate_out_ptr"}
    for node in ast.walk(kernel):
        if isinstance(node, ast.Assign) and any(
            isinstance(n, ast.Name) and n.id in outputs for n in ast.walk(node.value)
        ):
            outputs.update(t.id for t in node.targets if isinstance(t, ast.Name))
    for node in ast.walk(kernel):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "tl.load":
            assert not any(
                isinstance(n, ast.Name) and n.id in outputs for n in ast.walk(node.args[0])
            ), (
                "[QSA-RoPE-01] Keep QSA destinations write-only | "
                "a narrower load may race another warp's RMSNorm store | "
                "Fix: compute BF16-rounded RoPE lanes from the input"
            )
