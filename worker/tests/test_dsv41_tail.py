# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

from collections import deque

import pytest

from xengine_worker.dsv41_tail import admit_tail, prefill_tail_key, reserve_tail
from xengine_worker.env_config import WorkerRuntimeConfig


def test_tail_graph_budget() -> None:
    key = "XENGINE_DSV41_TAIL_GRAPHS"
    assert WorkerRuntimeConfig.from_env({}).dsv41_tail_graphs == 0
    assert WorkerRuntimeConfig.from_env({key: "8"}).dsv41_tail_graphs == 8
    for bad in ("9", "-1"):
        with pytest.raises(ValueError, match=key):
            WorkerRuntimeConfig.from_env({key: bad})


def test_tail_graph_shape_preserves_rows_and_parity() -> None:
    args = dict(rows=124, length=12028, start=11904, sample_rows=1, sequences=1,
                decode=False, multimodal=False, limit=65536)
    assert prefill_tail_key(**args) == (124, 16384, 0)
    assert prefill_tail_key(**(args | dict(length=12029, start=11905))) == (124, 12029, 1)
    assert prefill_tail_key(**(args | dict(rows=128, start=65408, length=65536))) == (128, 65536, 0)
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
            assert not admit_tail(seen, (rows, 4096 + rows, 0))
    assert admit_tail(seen, (124, 4220, 0))
    assert (124, 4220, 0) not in seen
    for i in range(2000):
        assert not admit_tail(seen, (29, i + 8192, 0))
    assert len(seen) == 1024
    assert not admit_tail(seen, (29, 8192, 0))


def test_tail_bound_never_truncates_or_crosses_the_graph_limit() -> None:
    for limit in (8193, 32768, 65536):
        for start in range(128, limit, 128):
            for rows in range(2, 129):
                length = start + rows
                key = prefill_tail_key(
                    rows=rows, start=start, length=length, limit=limit,
                    sequences=1, sample_rows=1, decode=False, multimodal=False,
                )
                if length > limit:
                    assert key is None
                else:
                    assert key is not None and key[0] == rows and key[2] == 0
                    assert length <= key[1] <= min(limit, length + length // 2)


def test_unaligned_exact_length_cannot_alias_a_rounded_graph() -> None:
    args = dict(rows=124, sequences=1, sample_rows=1, limit=65536, decode=False, multimodal=False)
    a = prefill_tail_key(**args, start=11904, length=12028)
    b = prefill_tail_key(**args, start=12032, length=12156)
    exact = prefill_tail_key(**args, start=16260, length=16384)
    assert a == b == (124, 16384, 0)
    assert exact == (124, 16384, 4)


def test_tail_slots_follow_a_workload_change_without_evicting_hot_keys() -> None:
    a, b, c = ((rows, 16384, 0) for rows in (20, 60, 124))
    graphs = {a: 1, b: 2}
    seen = {}
    recent = deque(maxlen=4)
    for key in (a, b, c, a, b, c, c):
        assert not reserve_tail(graphs, seen, recent, key, 2)
    assert graphs == {a: 1, b: 2}
    for key in (a, c, c):
        assert not reserve_tail(graphs, seen, recent, key, 2)
    assert reserve_tail(graphs, seen, recent, c, 2)
    assert graphs == {a: 1}
    graphs[c] = 3
    for key in (c, a) * 10:
        assert not reserve_tail(graphs, seen, recent, key, 2)
    assert graphs == {a: 1, c: 3}


def test_tail_slot_count_stays_bounded_through_replacements() -> None:
    for budget in (0, 1, 4, 8):
        graphs, seen, recent = {}, {}, deque(maxlen=2 * budget)
        for rows in range(2, 129):
            key = (rows, 8192, 0)
            for _ in range(4):
                if reserve_tail(graphs, seen, recent, key, budget):
                    assert key not in graphs
                    graphs[key] = rows
                assert len(graphs) <= budget
        assert len(graphs) == budget
