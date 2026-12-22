"""Startup-only b12x cluster limits for SM120 decode graphs."""

from collections.abc import Iterator
from contextlib import contextmanager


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
