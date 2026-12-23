# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Packet ownership for the SM120 DeepSeek V4.1 BFP prefill collective."""

import numpy as np

BASE_BLOCKS = 8
PIPE_BLOCKS = 56
HIDDEN = 5120
ENGRAM_HIDDEN = 6144
UNIT = 128
OWNERS = 8
MIN_ROWS = 512
MAX_ROWS = 2048
PIPE_MIN_ROWS = 256
PIPE_MAX_ROWS = 4096


def default_shm_max_ar_numel(
    *, pxb_enabled: bool, max_step_tokens: int, hidden_size: int
) -> int:
    """Default SHM/PXB AllReduce element cap for DeepSeek-V4.1 SM120 steps."""
    if not pxb_enabled:
        return 384 * hidden_size
    rows = max(MAX_ROWS, min(max_step_tokens, PIPE_MAX_ROWS))
    return rows * max(hidden_size, ENGRAM_HIDDEN)


def select_prefill_ar_route(
    *,
    has_prefill_ar: bool,
    owner_preserving: bool,
    prefill_capacity_elements: int,
    max_step_tokens: int,
    hidden_size: int,
    shape: tuple[int, ...],
    numel: int,
    is_bf16_contiguous: bool,
    is_capturing: bool,
) -> str:
    """Select the SM120 SHM/PXB AllReduce route (`owner_prefill`, `pipe56`, or `base`)."""
    if not has_prefill_ar or not is_bf16_contiguous:
        return "base"
    if owner_preserving:
        if (
            not is_capturing
            and len(shape) == 2
            and shape[1] == HIDDEN
            and MIN_ROWS <= shape[0] <= min(max_step_tokens, MAX_ROWS)
        ):
            return "owner_prefill"
        return "base"
    if (
        numel > PIPE_MIN_ROWS * hidden_size
        and numel <= prefill_capacity_elements
        and (numel % UNIT) == 0
    ):
        return "pipe56"
    return "base"


def owner_indices(rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Map each pipeline sub-block to its original parity and rank pair."""
    if not MIN_ROWS <= rows <= MAX_ROWS:
        raise ValueError("PXB prefill layout requires 512..2048 rows")
    # BFP mode 1 partitions 128 uint4 vectors at a time, parity first,
    # then four rank pairs. Eight owners each receive 128 BF16 elements.
    groups = rows * HIDDEN // (UNIT * OWNERS)
    forward = np.empty(groups * OWNERS, dtype=np.int64)
    for block in range(PIPE_BLOCKS):
        start = groups * block // PIPE_BLOCKS
        stop = groups * (block + 1) // PIPE_BLOCKS
        parent = block // (PIPE_BLOCKS // BASE_BLOCKS)
        base = groups * parent // BASE_BLOCKS
        span = groups * (parent + 1) // BASE_BLOCKS - base
        for owner in range(OWNERS):
            src = base * OWNERS + owner * span + start - base
            dst = start * OWNERS + owner * (stop - start)
            forward[dst : dst + stop - start] = np.arange(src, src + stop - start)
    inverse = np.empty_like(forward)
    inverse[forward] = np.arange(forward.size)
    return forward, inverse
