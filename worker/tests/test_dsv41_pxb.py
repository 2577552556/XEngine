# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

from xengine_worker.dsv41_pxb import owner_indices
from xengine_worker.env_config import WorkerRuntimeConfig


def test_opt_in():
    assert not WorkerRuntimeConfig.from_env({}).dsv41_pxb_prefill
    assert WorkerRuntimeConfig.from_env({"XENGINE_DSV41_PXB_PREFILL": "1"}).dsv41_pxb_prefill
    with pytest.raises(ValueError, match="XENGINE_DSV41_PXB_PREFILL"):
        WorkerRuntimeConfig.from_env({"XENGINE_DSV41_PXB_PREFILL": "2"})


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
