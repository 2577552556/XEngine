# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import pytest

from xengine_worker.dsv41_tail import admit_tail, prefill_tail_key
from xengine_worker.env_config import WorkerRuntimeConfig


def test_tail_graph_budget() -> None:
    key = "XENGINE_DSV41_TAIL_GRAPHS"
    assert WorkerRuntimeConfig.from_env({}).dsv41_tail_graphs == 0
    assert WorkerRuntimeConfig.from_env({key: "8"}).dsv41_tail_graphs == 8
    for bad in ("9", "-1"):
        with pytest.raises(ValueError, match=key):
            WorkerRuntimeConfig.from_env({key: bad})


def test_tail_graph_shape_is_exact() -> None:
    args = dict(rows=124, length=12028, start=11904, sample_rows=1, sequences=1,
                decode=False, multimodal=False, limit=65536)
    assert prefill_tail_key(**args) == (124, 12028)
    assert prefill_tail_key(**(args | dict(length=12029, start=11905))) == (124, 12029)
    assert prefill_tail_key(**(args | dict(rows=128, start=65408, length=65536))) == (128, 65536)
    for reject in (
        dict(rows=129, length=12033), dict(rows=1, length=11905),
        dict(start=0, length=124), dict(sample_rows=124), dict(sample_rows=0),
        dict(sequences=2), dict(start=11905), dict(limit=12027), dict(decode=True),
        dict(multimodal=True),
    ):
        assert prefill_tail_key(**(args | reject)) is None


def test_tail_admission_reserves_capacity_for_repeated_shapes() -> None:
    seen = {}
    for _ in range(2):
        for rows in range(2, 128):
            assert not admit_tail(seen, (rows, 4096 + rows))
    assert admit_tail(seen, (124, 4220))
    assert (124, 4220) not in seen
    for i in range(2000):
        assert not admit_tail(seen, (29, i + 8192))
    assert len(seen) == 1024
    assert not admit_tail(seen, (29, 8192))
