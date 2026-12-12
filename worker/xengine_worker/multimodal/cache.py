# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Bounded CPU LRU cache for cross-request ViT / multimodal tower embeddings.

Reuses vision encoder outputs across requests that share the same image/video bytes
and grid geometry (keyed by ``(architecture, modality, content_hash, grid_thw, llm_grid_hw)``),
even when prompt text diverges and APC KV-prefix reuse misses.

Stored on host CPU memory under a strict byte budget (default ``256 MiB``, configurable via
``XENGINE_VISION_CACHE_MAX_MIB``; set ``0`` to disable) so device HBM is never consumed by
idle cached vision features.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import os
import threading
from typing import TYPE_CHECKING

from xengine_worker.multimodal.payload import MultimodalManifestItem

if TYPE_CHECKING:
    import torch

DEFAULT_VISION_CACHE_MAX_MIB: int = 256
ENV_VISION_CACHE_MAX_MIB: str = "XENGINE_VISION_CACHE_MAX_MIB"

VisionCacheKey = tuple[str, str, int, tuple[int, int, int], tuple[int, int]]


def compute_item_content_hash(item: MultimodalManifestItem) -> int:
    """Return a deterministic 64-bit media digest (prefers Rust-staged ``content_hash``)."""
    if item.content_hash:
        return int(item.content_hash)
    h = hashlib.blake2b(digest_size=8)
    h.update(item.modality.encode("ascii", errors="ignore"))
    for frame in item.frames:
        h.update(len(frame).to_bytes(8, "little"))
        h.update(frame)
    return int.from_bytes(h.digest(), "little")


def make_vision_cache_key(architecture: str, item: MultimodalManifestItem) -> VisionCacheKey:
    return (
        architecture,
        item.modality,
        compute_item_content_hash(item),
        item.grid_thw,
        item.llm_grid_hw,
    )


@dataclass(frozen=True)
class CachedVisionFeatures:
    """Host-CPU cached embeddings for one image/video item."""

    embeds_cpu: torch.Tensor
    deepstack_cpu: torch.Tensor | None
    nbytes: int


def _tensor_nbytes(tensor: torch.Tensor | None) -> int:
    if tensor is None:
        return 0
    return int(tensor.numel() * tensor.element_size())


class VisionFeatureCache:
    """Thread-safe, byte-bounded host-CPU LRU cache for vision tower outputs."""

    def __init__(self, *, max_bytes: int = DEFAULT_VISION_CACHE_MAX_MIB * 1024 * 1024) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: OrderedDict[VisionCacheKey, CachedVisionFeatures] = OrderedDict()
        self._used_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @classmethod
    def from_env(cls) -> VisionFeatureCache:
        raw = os.environ.get(ENV_VISION_CACHE_MAX_MIB)
        if raw is None or not raw.strip():
            mib = DEFAULT_VISION_CACHE_MAX_MIB
        else:
            try:
                mib = max(0, int(raw.strip()))
            except ValueError:
                mib = DEFAULT_VISION_CACHE_MAX_MIB
        return cls(max_bytes=mib * 1024 * 1024)

    @property
    def enabled(self) -> bool:
        return self.max_bytes > 0

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._used_bytes = 0

    def get(
        self,
        key: VisionCacheKey,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if not self.enabled:
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
        embeds = entry.embeds_cpu.to(device=device, non_blocking=True)
        deepstack = (
            entry.deepstack_cpu.to(device=device, non_blocking=True)
            if entry.deepstack_cpu is not None
            else None
        )
        return embeds, deepstack

    def put(
        self,
        key: VisionCacheKey,
        embeds: torch.Tensor,
        deepstack: torch.Tensor | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        embeds_cpu = embeds.detach().to(device="cpu").contiguous()
        ds_cpu = (
            deepstack.detach().to(device="cpu").contiguous()
            if deepstack is not None
            else None
        )
        nbytes = _tensor_nbytes(embeds_cpu) + _tensor_nbytes(ds_cpu)
        if nbytes <= 0 or nbytes > self.max_bytes:
            return False
        entry = CachedVisionFeatures(
            embeds_cpu=embeds_cpu,
            deepstack_cpu=ds_cpu,
            nbytes=nbytes,
        )
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._used_bytes -= existing.nbytes
            while self._entries and (self._used_bytes + nbytes) > self.max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._used_bytes -= evicted.nbytes
                self.evictions += 1
            self._entries[key] = entry
            self._used_bytes += nbytes
        return True
