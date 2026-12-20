# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Packet ownership for the SM120 DeepSeek V4.1 BFP prefill collective."""

import numpy as np

BASE_BLOCKS = 8
PIPE_BLOCKS = 56
HIDDEN = 5120
UNIT = 128
OWNERS = 8
MIN_ROWS = 512
MAX_ROWS = 2048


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
