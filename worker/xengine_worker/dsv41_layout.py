# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import triton
import triton.language as tl


@triton.jit
def _copy(x, y, groups, PACK: tl.constexpr, TILE: tl.constexpr):
    idx = tl.program_id(0) * TILE + tl.arange(0, TILE)
    unit = idx // 128
    # Invert the floor-partitioned boundaries at eight-owner group granularity.
    block = tl.minimum(((unit // 8 + 1) * 56 - 1) // groups, 55)
    start = groups * block // 56
    width = groups * (block + 1) // 56 - start
    parent = block // 7
    base = groups * parent // 8
    span = groups * (parent + 1) // 8 - base
    local = unit - start * 8
    owner = local // width
    orig = (base * 8 + owner * span + start - base + local - owner * width) * 128 + idx % 128
    valid = idx < groups * 1024
    if PACK:
        tl.store(y + idx, tl.load(x + orig, mask=valid), mask=valid)
    else:
        tl.store(y + orig, tl.load(x + idx, mask=valid), mask=valid)


def copy_layout(src, dst, *, pack: bool) -> None:
    groups = src.numel() // 1024
    _copy[(groups,)](src, dst, groups, pack, 1024, num_warps=4)
