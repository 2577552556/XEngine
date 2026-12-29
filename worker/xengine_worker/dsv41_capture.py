"""Startup-only b12x cluster limits and tiered long-context graph planning for SM120."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TypeVar

from xengine_worker.warmup_regime import CaptureDescriptor

_GraphT = TypeVar("_GraphT")

DEFAULT_LONG_DECODE_TIER_LEN: int = 32768
MAX_AUTO_LONG_DECODE_TIER_LEN: int = 524288
EXTRA_LONG_DECODE_TIERS: tuple[tuple[int, tuple[int, ...]], ...] = (
    (65536, (1, 2, 4, 8, 16)),
    (131072, (1, 2, 4, 8)),
    (262144, (1, 2, 4)),
    (524288, (1, 2)),
)
PREFILL_ALL_KEYS_ROW_BUCKETS: tuple[int, ...] = (
    16,
    64,
    160,
    320,
    640,
    1024,
    1536,
    2048,
)
PREFILL_BASE_ROW_BUCKETS: tuple[int, ...] = (
    16,
    64,
    160,
    320,
    640,
    1024,
    1536,
    2048,
    2560,
    3072,
    3584,
    4096,
)
PREFILL_8K_ROW_BUCKETS: tuple[int, ...] = (
    16,
    64,
    256,
    2048,
    3072,
    4096,
)
PREFILL_MID_LONG_ROW_BUCKETS: tuple[int, ...] = (
    16,
    64,
    256,
    4096,
)
PREFILL_LONG_ROW_BUCKETS: tuple[int, ...] = (
    16,
    64,
    256,
)
PREFILL_8K_TIER_LEN: int = 8192
PREFILL_MID_LONG_TIER_LEN: int = 16384
PREFILL_SMALL_ALWAYS_GRAPH_MAX_TOKENS: int = 640
PREFILL_MEDIUM_MAX_PAD_ROWS: int = 512
PREFILL_MEDIUM_MAX_TOKENS: int = 2048
PREFILL_LARGE_MAX_PAD_ROWS: int = 128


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
    bounded `64K`, `128K`, `256K`, and `512K` tiers when `max_model_len > 32768` so
    long-context decode never falls back to eager Python dispatch.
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


def plan_prefill_graph_tiers(
    *,
    max_step_tokens: int,
    all_keys_bound: int,
    decode_graph_max_seq_len: int,
    long_decode_tiers: Sequence[tuple[int, Sequence[int]]],
    dspark_enabled: bool,
    max_prefill_rows_cap: int | None = None,
) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Plan ascending `(max_seq_len, row_buckets)` tiers for varlen prefill CUDA Graphs."""
    row_cap = int(max_step_tokens)
    if max_prefill_rows_cap is not None:
        row_cap = min(row_cap, int(max_prefill_rows_cap))
    if row_cap <= 0 or decode_graph_max_seq_len <= 0:
        return ()

    def _fit(buckets: Sequence[int]) -> tuple[int, ...]:
        return tuple(int(b) for b in buckets if 0 < int(b) <= row_cap)

    tiers: list[tuple[int, tuple[int, ...]]] = []
    if not dspark_enabled and 0 < all_keys_bound < decode_graph_max_seq_len:
        ak_buckets = _fit(PREFILL_ALL_KEYS_ROW_BUCKETS)
        if ak_buckets:
            tiers.append((int(all_keys_bound), ak_buckets))

    base_buckets = _fit(PREFILL_BASE_ROW_BUCKETS)
    if base_buckets:
        tiers.append((int(decode_graph_max_seq_len), base_buckets))

    long_limits = sorted({int(tl) for tl, _ in long_decode_tiers if int(tl) > decode_graph_max_seq_len})
    if long_limits:
        if decode_graph_max_seq_len < PREFILL_8K_TIER_LEN < long_limits[0]:
            b_8k = _fit(PREFILL_8K_ROW_BUCKETS)
            if b_8k:
                tiers.append((PREFILL_8K_TIER_LEN, b_8k))
        if decode_graph_max_seq_len < PREFILL_MID_LONG_TIER_LEN < long_limits[0]:
            mid_buckets = _fit(PREFILL_MID_LONG_ROW_BUCKETS)
            if mid_buckets:
                tiers.append((PREFILL_MID_LONG_TIER_LEN, mid_buckets))
        for tier_len in long_limits:
            if tier_len <= PREFILL_8K_TIER_LEN:
                raw = PREFILL_8K_ROW_BUCKETS
            elif tier_len <= DEFAULT_LONG_DECODE_TIER_LEN:
                raw = PREFILL_MID_LONG_ROW_BUCKETS
            else:
                raw = PREFILL_LONG_ROW_BUCKETS
            fit_b = _fit(raw)
            if fit_b:
                tiers.append((tier_len, fit_b))
    return tuple(tiers)


def select_prefill_graph(
    tiers: Sequence[tuple[int, Mapping[int, _GraphT]]],
    *,
    seq_len: int,
    num_tokens: int,
) -> tuple[int, _GraphT | None]:
    """Select the tightest prefill `(row_bucket, graph)` when padding stays within break-even."""
    if num_tokens <= 0 or seq_len <= 0:
        return 0, None
    for tier_len, tier_graphs in tiers:
        if seq_len <= tier_len:
            if not tier_graphs:
                return 0, None
            cand = min((b for b in tier_graphs if b >= num_tokens), default=0)
            if cand <= 0:
                return 0, None
            pad = cand - num_tokens
            if num_tokens <= PREFILL_SMALL_ALWAYS_GRAPH_MAX_TOKENS:
                return cand, tier_graphs[cand]
            if num_tokens <= PREFILL_MEDIUM_MAX_TOKENS and pad <= PREFILL_MEDIUM_MAX_PAD_ROWS:
                return cand, tier_graphs[cand]
            if pad <= PREFILL_LARGE_MAX_PAD_ROWS:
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


def plan_capture_descriptors(
    *,
    decode_graph_max_seq_len: int,
    decode_buckets: Sequence[int],
    long_decode_tiers: Sequence[tuple[int, Sequence[int]]] = (),
    verify_buckets: Sequence[int] = (),
    long_verify_tiers: Sequence[tuple[int, Sequence[int]]] = (),
    prefill_tiers: Sequence[tuple[int, Sequence[int]]] = (),
    spec_width: int = 0,
    dtype: str = "bf16",
    backend: str = "sm120",
) -> list[CaptureDescriptor]:
    """Build widest-first `CaptureDescriptor`s across decode, verify, and prefill tiers."""
    descs: list[CaptureDescriptor] = []

    def _desc_buckets(buckets: Sequence[int]) -> list[int]:
        return sorted({int(b) for b in buckets if int(b) > 0}, reverse=True)

    for b in _desc_buckets(decode_buckets):
        descs.append(
            CaptureDescriptor(
                num_tokens=b,
                num_reqs=b,
                graph_mode="full",
                phase="decode",
                uniform_token_count=1,
                max_query_len=1,
                seq_len_tier=int(decode_graph_max_seq_len),
                dtype=dtype,
                backend=backend,
            )
        )
    for tier_len, tier_buckets in long_decode_tiers:
        for b in _desc_buckets(tier_buckets):
            descs.append(
                CaptureDescriptor(
                    num_tokens=b,
                    num_reqs=b,
                    graph_mode="full",
                    phase="decode",
                    uniform_token_count=1,
                    max_query_len=1,
                    seq_len_tier=int(tier_len),
                    dtype=dtype,
                    backend=backend,
                )
            )

    verify_q = max(1, int(spec_width) + 1)
    for b in _desc_buckets(verify_buckets):
        descs.append(
            CaptureDescriptor(
                num_tokens=b * verify_q,
                num_reqs=b,
                graph_mode="full",
                phase="verify",
                uniform_token_count=verify_q,
                max_query_len=verify_q,
                spec_width=int(spec_width),
                seq_len_tier=int(decode_graph_max_seq_len),
                dtype=dtype,
                backend=backend,
            )
        )
    for tier_len, tier_buckets in long_verify_tiers:
        for b in _desc_buckets(tier_buckets):
            descs.append(
                CaptureDescriptor(
                    num_tokens=b * verify_q,
                    num_reqs=b,
                    graph_mode="full",
                    phase="verify",
                    uniform_token_count=verify_q,
                    max_query_len=verify_q,
                    spec_width=int(spec_width),
                    seq_len_tier=int(tier_len),
                    dtype=dtype,
                    backend=backend,
                )
            )

    for tier_len, row_buckets in prefill_tiers:
        for rows in _desc_buckets(row_buckets):
            descs.append(
                CaptureDescriptor(
                    num_tokens=rows,
                    num_reqs=1,
                    graph_mode="piecewise",
                    phase="prefill",
                    uniform_token_count=None,
                    max_query_len=rows,
                    seq_len_tier=int(tier_len),
                    dtype=dtype,
                    backend=backend,
                )
            )
    return descs
