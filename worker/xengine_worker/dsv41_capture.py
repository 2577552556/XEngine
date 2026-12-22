"""Startup-only b12x cluster limits and tiered long-context graph planning for SM120."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TypeVar

_GraphT = TypeVar("_GraphT")

DEFAULT_LONG_DECODE_TIER_LEN: int = 32768
MAX_AUTO_LONG_DECODE_TIER_LEN: int = 131072
EXTRA_LONG_DECODE_TIERS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (65536, (1, 2, 4, 8, 16)),
    (131072, (1, 2, 4, 8)),
)


def _select_tier_buckets(
    available_buckets: Sequence[int],
    preferred_buckets: Sequence[int],
) -> tuple[int, ...]:
    avail = sorted({int(b) for b in available_buckets if int(b) > 0})
    if not avail:
        return ()
    avail_set = set(avail)
    matched = tuple(int(b) for b in preferred_buckets if int(b) in avail_set)
    if matched:
        return matched
    max_pref = max(int(b) for b in preferred_buckets)
    bounded = tuple(b for b in avail if b <= max_pref)
    return bounded if bounded else (avail[0],)


def plan_long_decode_tiers(
    *,
    decode_graph_max_seq_len: int,
    base_long_max_seq_len: int,
    max_model_len: int,
    decode_buckets: Sequence[int],
    explicit_graph_max_len: bool,
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Plan ascending `(max_seq_len, buckets)` tiers above `decode_graph_max_seq_len`.

    Preserves the full-bucket `32768` tier unchanged for `4K..32K` requests while adding
    bounded `64K` and `128K` tiers when `max_model_len > 32768` so long-context decode
    never falls back to eager Python dispatch.
    """
    all_buckets = tuple(sorted({int(b) for b in decode_buckets if int(b) > 0}))
    if not all_buckets or max_model_len <= decode_graph_max_seq_len:
        return ()

    ceiling = (
        min(int(max_model_len), int(base_long_max_seq_len))
        if explicit_graph_max_len
        else min(int(max_model_len), MAX_AUTO_LONG_DECODE_TIER_LEN)
    )
    if ceiling <= decode_graph_max_seq_len:
        return ()

    tiers: list[tuple[int, tuple[int, ...]]] = []
    base_limit = min(ceiling, DEFAULT_LONG_DECODE_TIER_LEN)
    if base_limit > decode_graph_max_seq_len:
        tiers.append((base_limit, all_buckets))

    prev_limit = tiers[-1][0] if tiers else decode_graph_max_seq_len
    for target_len, preferred in EXTRA_LONG_DECODE_TIERS:
        if ceiling <= prev_limit:
            break
        tier_len = min(ceiling, target_len)
        if tier_len <= prev_limit:
            continue
        tier_buckets = _select_tier_buckets(all_buckets, preferred)
        if tier_buckets:
            tiers.append((tier_len, tier_buckets))
            prev_limit = tier_len
    return tuple(tiers)


def plan_long_verify_tiers(
    long_decode_tiers: Sequence[tuple[int, tuple[int, ...]]],
    verify_buckets: Sequence[int],
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Plan ascending long-context verify graph tiers bounded to valid `verify_buckets`."""
    vset = sorted({int(b) for b in verify_buckets if int(b) > 0})
    if not vset:
        return ()
    out: list[tuple[int, tuple[int, ...]]] = []
    for tier_len, _ in long_decode_tiers:
        if tier_len <= DEFAULT_LONG_DECODE_TIER_LEN:
            preferred: tuple[int, ...] = (1, 2, 4, 8)
        elif tier_len <= 65536:
            preferred = (1, 2, 4)
        else:
            preferred = (1, 2)
        buckets = _select_tier_buckets(vset, preferred)
        if buckets:
            out.append((int(tier_len), buckets))
    return tuple(out)


def select_tiered_graph(
    tiers: Sequence[tuple[int, Mapping[int, _GraphT]]],
    *,
    seq_len: int,
    num_seqs: int,
) -> tuple[int, _GraphT | None]:
    """Select the tightest `(bucket, graph)` covering `(seq_len, num_seqs)`."""
    if num_seqs <= 0:
        return 0, None
    for tier_len, tier_graphs in tiers:
        if seq_len <= tier_len:
            if not tier_graphs:
                return 0, None
            cand = min((b for b in tier_graphs if b >= num_seqs), default=0)
            if cand > 0:
                return cand, tier_graphs[cand]
            return 0, None
    return 0, None


@contextmanager
def decode_cluster_limit(
    cache: dict[tuple[int, str], int], device: int, limit: int
) -> Iterator[None]:
    """Temporarily lower the device's warmed dynamic grid during graph capture."""
    key = (device, "dynamic")
    resident = cache.get(key)
    if not isinstance(resident, int) or resident <= 0:
        raise RuntimeError("Expected a warmed b12x dynamic grid before decode capture")
    # The persistent grid barrier requires every cluster to be resident at once.
    cache[key] = min(limit, resident)
    try:
        yield
    finally:
        cache[key] = resident
