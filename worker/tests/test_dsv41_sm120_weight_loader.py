# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for SM120 DeepSeek-V4.1 exact-pinned and zero-mmap Engram weight helpers."""

from __future__ import annotations

import json
import mmap
import struct
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")


class _FakeHmExt:
    def __init__(self, *, fail_register: bool = False) -> None:
        self.fail_register = fail_register
        self.registered: list[tuple[int, int]] = []
        self.unregistered: list[int] = []

    def register_mapped_host(self, ptr: int, aligned_bytes: int) -> int:
        if self.fail_register:
            raise RuntimeError("cudaHostRegister failed")
        self.registered.append((ptr, aligned_bytes))
        return ptr

    def unregister_mapped_host(self, ptr: int) -> None:
        self.unregistered.append(ptr)


def test_alloc_exact_pinned_uses_4k_page_alignment_and_releases() -> None:
    from xengine_worker.models._deepseek_v41_sm120_weights import (
        _alloc_exact_pinned,
        release_exact_pinned_allocs,
    )

    ext = _FakeHmExt()
    registry: list[tuple[int, mmap.mmap]] = []
    # Shape chosen so power-of-2 rounding would nearly double memory (5 MiB -> 8 MiB)
    shape = (20480, 256)
    expected_bytes = 20480 * 256
    expected_aligned = (expected_bytes + 4095) & ~4095

    with patch("torch.cuda.device", return_value=nullcontext()):
        tensor = _alloc_exact_pinned(
            shape,
            torch.uint8,
            device=torch.device("cpu"),
            hm_ext=ext,
            registry=registry,
        )

    assert tensor.shape == shape
    assert tensor.dtype == torch.uint8
    assert len(ext.registered) == 1
    assert ext.registered[0] == (tensor.data_ptr(), expected_aligned)
    assert len(registry) == 1
    mm = registry[0][1]
    assert len(mm) == expected_aligned

    ptr = tensor.data_ptr()
    del tensor
    release_exact_pinned_allocs(registry, hm_ext=ext)
    assert ext.unregistered == [ptr]
    assert registry == []
    assert mm.closed


def test_alloc_exact_pinned_closes_mmap_on_register_error() -> None:
    from xengine_worker.models._deepseek_v41_sm120_weights import _alloc_exact_pinned

    ext = _FakeHmExt(fail_register=True)
    registry: list[tuple[int, mmap.mmap]] = []
    with patch("torch.cuda.device", return_value=nullcontext()):
        with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
            _alloc_exact_pinned(
                (16, 256),
                torch.uint8,
                device=torch.device("cpu"),
                hm_ext=ext,
                registry=registry,
            )
    assert registry == []


def test_stream_engram_slice_into_reads_exact_bytes(tmp_path: Path) -> None:
    from xengine_worker.models._deepseek_v41_sm120_weights import _stream_engram_slice_into

    safetensors_torch = pytest.importorskip("safetensors.torch")
    w = torch.randint(0, 256, (100, 256), dtype=torch.uint8)
    s = torch.randint(0, 256, (100, 8), dtype=torch.uint8)
    shard_path = tmp_path / "engram.safetensors"
    safetensors_torch.save_file({"embed.weight": w, "embed.scale": s}, str(shard_path))

    dst_w = torch.empty((35, 256), dtype=torch.uint8)
    dst_s = torch.empty((35, 8), dtype=torch.uint8)
    with open(shard_path, "rb", buffering=0) as rf:
        hlen = struct.unpack("<Q", rf.read(8))[0]
        hdr = json.loads(rf.read(hlen))
        _stream_engram_slice_into(
            rf, header=hdr, header_len=hlen, key="embed.weight", lo_row=25, hi_row=60, dst=dst_w
        )
        _stream_engram_slice_into(
            rf, header=hdr, header_len=hlen, key="embed.scale", lo_row=25, hi_row=60, dst=dst_s
        )
    assert torch.equal(dst_w, w[25:60])
    assert torch.equal(dst_s, s[25:60])

    # Mismatched row width must raise loudly instead of silently reading misaligned bytes.
    bad_dst = torch.empty((10, 128), dtype=torch.uint8)
    with open(shard_path, "rb", buffering=0) as rf:
        hlen = struct.unpack("<Q", rf.read(8))[0]
        hdr = json.loads(rf.read(hlen))
        with pytest.raises(ValueError, match="Unexpected byte size"):
            _stream_engram_slice_into(
                rf, header=hdr, header_len=hlen, key="embed.weight", lo_row=0, hi_row=10, dst=bad_dst
            )
