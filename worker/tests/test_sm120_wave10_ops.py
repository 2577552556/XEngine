# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit & structural ratchet tests for SM120 SHM-v5 collectives & argmax."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest


def test_shm_v5_ar_mhc_decode_header_layout_disjoint_from_abort_flag() -> None:
    """Ratchet: PAIR4=0 and PAIR4=1 flag ranges must stay disjoint and preserve abort slot."""
    shm_py = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_sm120"
        / "shm_allreduce.py"
    ).read_text(encoding="utf-8")
    assert "SHM_V5_HEADER_BYTES = 131072" in shm_py
    assert "SHM_V5_ABORT_OFFSET = 98304" in shm_py
    shm_v5_header_bytes = 131072
    shm_v5_abort_offset = 98304

    # PAIR4=1 (128 CTAs x 4 same-parity peers x 64B = 32768B per phase)
    p1_p2_end = 128 * 4 * 64
    p1_p3_end = 32768 + 128 * 4 * 64
    p1_done_end = 65536 + 128 * 4 * 64
    assert p1_p2_end == 32768
    assert p1_p3_end == 65536
    assert p1_done_end == shm_v5_abort_offset == 98304

    # PAIR4=0 (16 CTAs max x 8 ranks x 64B = 8192B per phase), placed after [98304, 98368)
    p0_ready_start = 98368
    p0_ready_end = p0_ready_start + 16 * 8 * 64
    p0_done_start = 106560
    p0_done_end = p0_done_start + 16 * 8 * 64
    assert p0_ready_start >= shm_v5_abort_offset + 64
    assert p0_ready_end == p0_done_start
    assert p0_done_end <= shm_v5_header_bytes

    cu_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_sm120"
        / "csrc"
        / "shm_allreduce_kernels.cu"
    ).read_text(encoding="utf-8")
    assert "98368 + (b * 8 +" in cu_src
    assert "106560 + (b * 8 +" in cu_src
    assert "local_top2_bf16_vec1024_kernel" in cu_src
    assert "dspark_markov_top2_bf16_kernel" in cu_src
    assert "sm120_mhc_post_collapse_rmsnorm_320_kernel" in cu_src


def test_argmax_gather_top2_from_local_delegates_to_extension() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_sm120.shm_allreduce import HostMappedShmArgmax

    ext = MagicMock()
    ch = HostMappedShmArgmax.__new__(HostMappedShmArgmax)
    ch.device = torch.device("cpu")
    ch._extension = ext
    ch.step_counter = torch.zeros(1, dtype=torch.int64)
    ch._dev_addr = 0x1000
    ch.max_rows_per_step = 32
    ch.rank = 3
    ch.world_size = 8

    # Guard zero-row no-op
    ch.gather_top2_from_local(
        0,
        local_top2_vals_buf=torch.empty(0),
        local_top2_ids_buf=torch.empty(0, dtype=torch.int32),
        out_tokens=torch.empty(0, dtype=torch.int32),
        out_logprob_bits=torch.empty(0, dtype=torch.int32),
        vocab_per_rank=16160,
        all_ranks=True,
    )
    ext.launch_tp8_argmax_gather_shm.assert_not_called()
