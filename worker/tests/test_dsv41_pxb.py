# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

from xengine_worker.dsv41_pxb import (
    ENGRAM_HIDDEN,
    HIDDEN,
    default_shm_max_ar_numel,
    owner_indices,
    select_prefill_ar_route,
)
from xengine_worker.env_config import WorkerRuntimeConfig


def test_opt_in():
    assert not WorkerRuntimeConfig.from_env({}).dsv41_pxb_prefill
    assert WorkerRuntimeConfig.from_env({"XENGINE_DSV41_PXB_PREFILL": "1"}).dsv41_pxb_prefill
    with pytest.raises(ValueError, match="XENGINE_DSV41_PXB_PREFILL"):
        WorkerRuntimeConfig.from_env({"XENGINE_DSV41_PXB_PREFILL": "2"})


def test_default_shm_max_ar_numel():
    assert default_shm_max_ar_numel(pxb_enabled=False, max_step_tokens=4096, hidden_size=HIDDEN) == (
        384 * HIDDEN
    )
    assert default_shm_max_ar_numel(pxb_enabled=True, max_step_tokens=4096, hidden_size=HIDDEN) == (
        4096 * ENGRAM_HIDDEN
    )
    assert default_shm_max_ar_numel(pxb_enabled=True, max_step_tokens=1024, hidden_size=HIDDEN) == (
        2048 * ENGRAM_HIDDEN
    )
    assert default_shm_max_ar_numel(pxb_enabled=True, max_step_tokens=8192, hidden_size=HIDDEN) == (
        4096 * ENGRAM_HIDDEN
    )


def test_select_prefill_ar_route():
    cap = 4096 * ENGRAM_HIDDEN
    # Decode / small buckets (<= 256 rows) stay on base 8-block channel
    assert (
        select_prefill_ar_route(
            has_prefill_ar=True,
            owner_preserving=False,
            prefill_capacity_elements=cap,
            max_step_tokens=4096,
            hidden_size=HIDDEN,
            shape=(128, HIDDEN),
            numel=128 * HIDDEN,
            is_bf16_contiguous=True,
            is_capturing=False,
        )
        == "base"
    )
    assert (
        select_prefill_ar_route(
            has_prefill_ar=True,
            owner_preserving=False,
            prefill_capacity_elements=cap,
            max_step_tokens=4096,
            hidden_size=HIDDEN,
            shape=(256, HIDDEN),
            numel=256 * HIDDEN,
            is_bf16_contiguous=True,
            is_capturing=False,
        )
        == "base"
    )
    # Prefill payloads > 256 rows (including 4096-row attention/MoE and Engram) use pipe56
    for rows, width in ((257, HIDDEN), (512, HIDDEN), (2048, HIDDEN), (4096, HIDDEN), (4096, ENGRAM_HIDDEN)):
        assert (
            select_prefill_ar_route(
                has_prefill_ar=True,
                owner_preserving=False,
                prefill_capacity_elements=cap,
                max_step_tokens=4096,
                hidden_size=HIDDEN,
                shape=(rows, width),
                numel=rows * width,
                is_bf16_contiguous=True,
                is_capturing=False,
            )
            == "pipe56"
        )
    # CUDA graph capture keeps <=256 rows on base and allows pipe56 for >256-row prefill graphs
    assert (
        select_prefill_ar_route(
            has_prefill_ar=True,
            owner_preserving=False,
            prefill_capacity_elements=cap,
            max_step_tokens=4096,
            hidden_size=HIDDEN,
            shape=(256, HIDDEN),
            numel=256 * HIDDEN,
            is_bf16_contiguous=True,
            is_capturing=True,
        )
        == "base"
    )
    assert (
        select_prefill_ar_route(
            has_prefill_ar=True,
            owner_preserving=False,
            prefill_capacity_elements=cap,
            max_step_tokens=4096,
            hidden_size=HIDDEN,
            shape=(512, HIDDEN),
            numel=512 * HIDDEN,
            is_bf16_contiguous=True,
            is_capturing=True,
        )
        == "pipe56"
    )
    assert (
        select_prefill_ar_route(
            has_prefill_ar=True,
            owner_preserving=True,
            prefill_capacity_elements=2048 * HIDDEN,
            max_step_tokens=4096,
            hidden_size=HIDDEN,
            shape=(1024, HIDDEN),
            numel=1024 * HIDDEN,
            is_bf16_contiguous=True,
            is_capturing=True,
        )
        == "base"
    )
    # Explicit owner-preserving opt-in retains 512..2048 H=5120 bounds
    assert (
        select_prefill_ar_route(
            has_prefill_ar=True,
            owner_preserving=True,
            prefill_capacity_elements=2048 * HIDDEN,
            max_step_tokens=4096,
            hidden_size=HIDDEN,
            shape=(1024, HIDDEN),
            numel=1024 * HIDDEN,
            is_bf16_contiguous=True,
            is_capturing=False,
        )
        == "owner_prefill"
    )
    assert (
        select_prefill_ar_route(
            has_prefill_ar=True,
            owner_preserving=True,
            prefill_capacity_elements=2048 * HIDDEN,
            max_step_tokens=4096,
            hidden_size=HIDDEN,
            shape=(2049, HIDDEN),
            numel=2049 * HIDDEN,
            is_bf16_contiguous=True,
            is_capturing=False,
        )
        == "base"
    )


@pytest.mark.parametrize("rows", [0, 511, 2049])
def test_unsupported_lengths(rows):
    with pytest.raises(ValueError):
        owner_indices(rows)


def owners(rows, blocks):
    boundaries = np.arange(blocks + 1) * (rows * 5) // blocks
    return np.repeat(np.tile(np.arange(8), blocks), np.repeat(np.diff(boundaries), 8))


def test_preserve_bfp_owners_and_invert():
    for rows in range(512, 2049):
        forward, inverse = owner_indices(rows)
        assert np.array_equal(forward[inverse], np.arange(rows * 40)), rows
        assert np.array_equal(owners(rows, 8)[forward], owners(rows, 56)), rows


def test_ar_mhc_channel_routing_and_guards():
    torch = pytest.importorskip("torch")
    from evokernels.sm120.shm_allreduce import HostMappedShmArMhc

    ch = HostMappedShmArMhc.__new__(HostMappedShmArMhc)
    ch._closed = False
    ch._pxb_enabled = True
    assert ch.route_name(1) == "shm_pxb_ar_mhc_cluster8"
    assert ch.route_name(2) == "shm_pxb_ar_mhc_cluster8"
    assert ch.route_name(3) == "shm_pxb_ar_mhc_decode"
    assert ch.route_name(16) == "shm_pxb_ar_mhc_decode"
    assert ch.route_name(128) == "shm_pxb_ar_mhc_decode"

    for rows in (1, 2, 3, 16, 128):
        assert ch.can_fuse(torch.empty((rows, HIDDEN), dtype=torch.bfloat16))
    assert not ch.can_fuse(torch.empty((129, HIDDEN), dtype=torch.bfloat16))
    assert not ch.can_fuse(torch.empty((8, 6144), dtype=torch.bfloat16))
    assert not ch.can_fuse(torch.empty((8, HIDDEN), dtype=torch.float32))
    ch._closed = True
    assert not ch.can_fuse(torch.empty((8, HIDDEN), dtype=torch.bfloat16))
