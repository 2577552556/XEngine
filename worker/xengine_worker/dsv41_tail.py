# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Shape admission for single-sequence DSpark text prefill."""

from __future__ import annotations


def prefill_tail_key(
    *, rows: int, sequences: int, sample_rows: int, start: int, length: int,
    limit: int, decode: bool, multimodal: bool,
) -> tuple[int, int] | None:
    # DSpark also marks final prefill as verify. A true multi-token verification
    # samples every row. The compressor ring depends on the first position parity.
    if (
        decode or multimodal or sequences != 1 or sample_rows != 1
        or not 1 < rows <= 128 or start <= 0 or start + rows != length or length > limit
    ):
        return None
    return rows, length


def admit_tail(seen: dict[tuple[int, int], int], key: tuple[int, int]) -> bool:
    """Reserve graph slots for shapes seen beyond a cold/warm pair."""
    count = seen.pop(key, 0)
    if count >= 2:
        return True
    if len(seen) >= 1024:
        del seen[next(iter(seen))]
    seen[key] = count + 1
    return False
