# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for SM120 tiered long-context CUDA Graph planning and selection."""

from __future__ import annotations

from xengine_worker.dsv41_capture import (
    plan_long_decode_tiers,
    plan_long_verify_tiers,
    select_tiered_graph,
)
from xengine_worker.env_config import WorkerRuntimeConfig

ALL_128_BUCKETS = (1, 2, 4, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128)


def test_plan_long_decode_tiers_auto_128k() -> None:
    tiers = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=32768,
        max_model_len=131072,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=False,
    )
    assert tiers == (
        (32768, ALL_128_BUCKETS),
        (65536, (1, 2, 4, 8, 16)),
        (131072, (1, 2, 4, 8)),
    )


def test_plan_long_decode_tiers_32k_and_short_models() -> None:
    tiers_32k = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=32768,
        max_model_len=32768,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=False,
    )
    assert tiers_32k == ((32768, ALL_128_BUCKETS),)

    tiers_4k = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=32768,
        max_model_len=4096,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=False,
    )
    assert tiers_4k == ()


def test_plan_long_decode_tiers_respects_explicit_limit() -> None:
    tiers_cap_32k = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=32768,
        max_model_len=131072,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=True,
    )
    assert tiers_cap_32k == ((32768, ALL_128_BUCKETS),)

    tiers_cap_64k = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=65536,
        max_model_len=131072,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=True,
    )
    assert tiers_cap_64k == (
        (32768, ALL_128_BUCKETS),
        (65536, (1, 2, 4, 8, 16)),
    )

    tiers_5090_128k = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=131072,
        max_model_len=131072,
        decode_buckets=(1, 2, 4, 8),
        explicit_graph_max_len=True,
    )
    assert tiers_5090_128k == (
        (32768, (1, 2, 4, 8)),
        (65536, (1, 2, 4, 8)),
        (131072, (1, 2, 4, 8)),
    )


def test_plan_long_decode_tiers_non_power_of_two_max_len() -> None:
    tiers = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=32768,
        max_model_len=98304,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=False,
    )
    assert tiers == (
        (32768, ALL_128_BUCKETS),
        (65536, (1, 2, 4, 8, 16)),
        (98304, (1, 2, 4, 8)),
    )


def test_plan_long_verify_tiers() -> None:
    decode_tiers = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=32768,
        max_model_len=131072,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=False,
    )
    verify_tiers = plan_long_verify_tiers(decode_tiers, (1, 2, 4, 8, 10, 12, 16, 20, 24, 32))
    assert verify_tiers == (
        (32768, (1, 2, 4, 8)),
        (65536, (1, 2, 4)),
        (131072, (1, 2)),
    )


def test_select_tiered_graph() -> None:
    tiers = [
        (32768, {1: "g32_1", 8: "g32_8", 32: "g32_32"}),
        (65536, {1: "g64_1", 2: "g64_2", 4: "g64_4", 8: "g64_8", 16: "g64_16"}),
        (131072, {1: "g128_1", 2: "g128_2", 4: "g128_4", 8: "g128_8"}),
    ]
    assert select_tiered_graph(tiers, seq_len=16384, num_seqs=1) == (1, "g32_1")
    assert select_tiered_graph(tiers, seq_len=32768, num_seqs=20) == (32, "g32_32")
    assert select_tiered_graph(tiers, seq_len=32769, num_seqs=1) == (1, "g64_1")
    assert select_tiered_graph(tiers, seq_len=32904, num_seqs=10) == (16, "g64_16")
    assert select_tiered_graph(tiers, seq_len=65536, num_seqs=17) == (0, None)
    assert select_tiered_graph(tiers, seq_len=65672, num_seqs=1) == (1, "g128_1")
    assert select_tiered_graph(tiers, seq_len=123000, num_seqs=4) == (4, "g128_4")
    assert select_tiered_graph(tiers, seq_len=123000, num_seqs=8) == (8, "g128_8")
    assert select_tiered_graph(tiers, seq_len=123000, num_seqs=9) == (0, None)
    assert select_tiered_graph(tiers, seq_len=131073, num_seqs=1) == (0, None)


def test_env_config_tracks_explicit_graph_max_len() -> None:
    default_cfg = WorkerRuntimeConfig.from_env({})
    assert default_cfg.dsv41_sm120_graph_max_len == 32768
    assert not default_cfg.explicit_dsv41_sm120_graph_max_len

    explicit_cfg = WorkerRuntimeConfig.from_env({"XENGINE_DSV41_SM120_GRAPH_MAX_LEN": "32768"})
    assert explicit_cfg.dsv41_sm120_graph_max_len == 32768
    assert explicit_cfg.explicit_dsv41_sm120_graph_max_len
