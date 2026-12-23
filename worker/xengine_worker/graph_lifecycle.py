# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Backend-agnostic CUDA/NPU/HIP Graph cache registry and transactional recapture lifecycle.

Model runners register their existing graph dictionaries (e.g. ``decode_graphs``,
``verify_graphs``, ``prefill_graphs``) and auxiliary metadata caches once at init time
so both ``recapture_graphs()`` and ``close()`` share a single source of truth for cache
teardown without adding any indirection to the per-step ``.replay()`` hot path.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import gc
import logging
from typing import Any

_LOG = logging.getLogger(__name__)


def select_graph_bucket(active_rows: int, sorted_buckets: Sequence[int]) -> int | None:
    """Return the smallest captured bucket ``>= active_rows``, or ``None`` for eager execution."""
    if active_rows <= 0:
        return None
    for bucket in sorted_buckets:
        if bucket >= active_rows:
            return int(bucket)
    return None


def clear_named_graph_dicts(obj: Any, attr_names: Sequence[str]) -> int:
    """Clear every dict/list/set attribute listed in ``attr_names`` on ``obj`` if present."""
    if obj is None:
        return 0
    cleared = 0
    for attr in attr_names:
        container = getattr(obj, attr, None)
        if isinstance(container, dict | list | set):
            container.clear()
            cleared += 1
    return cleared


@dataclass
class _RegisteredStage:
    name: str
    caches: tuple[Any, ...]
    on_clear: Callable[[], None] | None
    is_active: Callable[[], bool] | None


@dataclass
class _RegisteredAuxiliary:
    caches: tuple[Any, ...]
    on_clear: Callable[[], None] | None


class GraphLifecycleRegistry:
    """Single source of truth for runner graph caches across ``recapture_graphs()`` and ``close()``."""

    def __init__(self) -> None:
        self._stages: list[_RegisteredStage] = []
        self._auxiliary: list[_RegisteredAuxiliary] = []

    def register_stage(
        self,
        name: str,
        caches: Sequence[Any] = (),
        *,
        on_clear: Callable[[], None] | None = None,
        is_active: Callable[[], bool] | None = None,
    ) -> None:
        """Register a named graph stage (e.g. ``'decode'``, ``'verify'``, ``'mtp'``)."""
        self._stages.append(
            _RegisteredStage(
                name=name,
                caches=tuple(caches),
                on_clear=on_clear,
                is_active=is_active,
            )
        )

    def register_auxiliary(
        self,
        caches: Sequence[Any] = (),
        *,
        on_clear: Callable[[], None] | None = None,
    ) -> None:
        """Register graph-coupled auxiliary caches cleared alongside all graph stages."""
        self._auxiliary.append(_RegisteredAuxiliary(caches=tuple(caches), on_clear=on_clear))

    def clear_all(self) -> int:
        """Clear every registered graph container and invoke registered ``on_clear`` hooks."""
        cleared = 0
        for aux in self._auxiliary:
            for container in aux.caches:
                container.clear()
                cleared += 1
            if aux.on_clear is not None:
                aux.on_clear()
        for stage in self._stages:
            for container in stage.caches:
                container.clear()
                cleared += 1
            if stage.on_clear is not None:
                stage.on_clear()
        return cleared

    def active_stages(self) -> list[str]:
        """Return ordered names of stages that currently hold captured graphs."""
        stages: list[str] = []
        for stage in self._stages:
            active = (
                bool(stage.is_active())
                if stage.is_active is not None
                else any(bool(container) for container in stage.caches)
            )
            if active:
                stages.append(stage.name)
        return stages

    def recapture(
        self,
        *,
        sync_fn: Callable[[], None],
        empty_cache_fn: Callable[[], None],
        capture_fn: Callable[[], None],
        barrier_fn: Callable[[], None] | None = None,
        pre_capture_fn: Callable[[], None] | None = None,
        post_barrier_fn: Callable[[], None] | None = None,
    ) -> list[str]:
        """Execute canonical graph teardown, GC/allocator flush, and recapture in order.

        Guarantees all-or-nothing cache hygiene: if ``pre_capture_fn``, ``capture_fn``,
        or ``post_barrier_fn`` raises after partially populating graph caches, every
        registered cache is cleared and allocator memory is flushed before re-raising
        the original exception.
        """
        sync_fn()
        if barrier_fn is not None:
            barrier_fn()
        self.clear_all()
        gc.collect()
        empty_cache_fn()
        try:
            if pre_capture_fn is not None:
                pre_capture_fn()
            capture_fn()
            if post_barrier_fn is not None:
                post_barrier_fn()
        except BaseException:
            try:
                self.clear_all()
            except Exception:
                _LOG.warning(
                    "GraphLifecycleRegistry.clear_all() failed during recapture rollback",
                    exc_info=True,
                )
            gc.collect()
            try:
                empty_cache_fn()
            except Exception:
                _LOG.warning(
                    "GraphLifecycleRegistry empty_cache_fn() failed during recapture rollback",
                    exc_info=True,
                )
            raise
        return self.active_stages()
