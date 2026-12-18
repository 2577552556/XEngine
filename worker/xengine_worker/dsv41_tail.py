# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Shape admission for single-sequence DSpark text prefill."""

from __future__ import annotations

from collections import deque
from typing import TypeVar

TailKey = tuple[int, int, int]
_Graph = TypeVar("_Graph")


def prefill_tail_key(
    *, rows: int, sequences: int, sample_rows: int, start: int, length: int,
    limit: int, decode: bool, multimodal: bool,
) -> TailKey | None:
    # DSpark also marks final prefill as verify. A true multi-token verification
    # samples every row. The compressor ring depends on the first position parity.
    if (
        decode or multimodal or sequences != 1 or sample_rows != 1
        or not 1 < rows <= 128 or start <= 0 or start + rows != length or length > limit
    ):
        return None
    # For page-aligned continuations the compressor starts on an even
    # position. The indexer masks columns beyond each row's actual position.
    # An exact unaligned length can equal another request's rounded bound.
    offset = start % 128
    if offset == 0 and length >= 4096:
        bound = min(limit, ((length + 2047) // 2048) * 2048)
        upper = min(limit, 1 << (length - 1).bit_length())
        if upper <= length + length // 2:
            bound = upper
        return rows, bound, offset
    return rows, length, offset


def admit_tail(seen: dict[TailKey, int], key: TailKey) -> bool:
    """Reserve graph slots for shapes seen beyond a cold/warm pair."""
    count = seen.pop(key, 0)
    if count >= 2:
        return True
    if len(seen) >= 1024:
        del seen[next(iter(seen))]
    seen[key] = count + 1
    return False


def reserve_tail(
    graphs: dict[TailKey, _Graph], seen: dict[TailKey, int], recent: deque[TailKey],
    key: TailKey, budget: int,
) -> bool:
    """Reserve a slot for a repeated miss without displacing recently used graphs."""
    recent.append(key)
    if key in graphs or budget <= 0 or not admit_tail(seen, key):
        return False
    if len(graphs) < budget:
        return True
    # Ranks see the same ordered keys. Wall-clock expiry could diverge across ranks.
    victim = next((old for old in graphs if old not in recent), None)
    if victim is None:
        return False
    del graphs[victim]
    return True
