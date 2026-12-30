# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for SM120 tiered long-context CUDA Graph planning and selection."""

from __future__ import annotations

from xengine_worker.dsv41_capture import (
    plan_long_decode_tiers,
    plan_long_verify_tiers,
    plan_prefill_graph_tiers,
    select_prefill_graph,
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


def test_plan_prefill_graph_tiers_non_spec_and_dspark() -> None:
    long_tiers = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=32768,
        max_model_len=131072,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=False,
    )
    non_spec = plan_prefill_graph_tiers(
        max_step_tokens=4096,
        all_keys_bound=512,
        decode_graph_max_seq_len=4096,
        long_decode_tiers=long_tiers,
        dspark_enabled=False,
    )
    assert [tl for tl, _ in non_spec] == [512, 4096, 8192, 16384, 32768, 65536, 131072]
    assert non_spec[0][1] == (16, 64, 160, 320, 640, 1024, 1536, 2048)
    assert non_spec[1][1] == (16, 64, 160, 320, 640, 1024, 1536, 2048, 2560, 3072, 3584, 4096)
    assert non_spec[2][1] == (16, 64, 256, 2048, 3072, 4096)
    assert non_spec[3][1] == (16, 64, 256, 4096)
    assert non_spec[4][1] == (16, 64, 256, 4096)
    assert non_spec[5][1] == (16, 64, 256)
    assert non_spec[6][1] == (16, 64, 256)

    dspark = plan_prefill_graph_tiers(
        max_step_tokens=4096,
        all_keys_bound=512,
        decode_graph_max_seq_len=4096,
        long_decode_tiers=long_tiers,
        dspark_enabled=True,
    )
    assert [tl for tl, _ in dspark] == [4096, 8192, 16384, 32768, 65536, 131072]

    capped = plan_prefill_graph_tiers(
        max_step_tokens=4096,
        all_keys_bound=512,
        decode_graph_max_seq_len=4096,
        long_decode_tiers=long_tiers,
        dspark_enabled=False,
        max_prefill_rows_cap=512,
    )
    assert capped[0][1] == (16, 64, 160, 320)
    assert capped[1][1] == (16, 64, 160, 320)
    assert capped[-1][1] == (16, 64, 256)


def test_select_prefill_graph_padding_guard() -> None:
    tiers = [
        (512, {16: "ak16", 64: "ak64", 160: "ak160", 640: "ak640", 1024: "ak1024"}),
        (
            4096,
            {
                16: "b16",
                64: "b64",
                160: "b160",
                640: "b640",
                1024: "b1024",
                1536: "b1536",
                2048: "b2048",
                2560: "b2560",
                3072: "b3072",
                3584: "b3584",
                4096: "b4096",
            },
        ),
        (8192, {16: "m8_16", 64: "m8_64", 256: "m8_256", 2048: "m8_2048", 3072: "m8_3072", 4096: "m8_4096"}),
        (131072, {16: "l16", 64: "l64", 256: "l256"}),
    ]
    # Short prompts & remainder chunks always map to tightest bucket
    assert select_prefill_graph(tiers, seq_len=48, num_tokens=48) == (64, "ak64")
    assert select_prefill_graph(tiers, seq_len=132, num_tokens=132) == (160, "ak160")
    assert select_prefill_graph(tiers, seq_len=516, num_tokens=516) == (640, "b640")
    assert select_prefill_graph(tiers, seq_len=4100, num_tokens=4) == (16, "m8_16")
    assert select_prefill_graph(tiers, seq_len=65544, num_tokens=8) == (16, "l16")
    # Medium batches accept <= 512 pad rows
    assert select_prefill_graph(tiers, seq_len=516, num_tokens=1376) == (1536, "b1536")
    assert select_prefill_graph(tiers, seq_len=516, num_tokens=1548) == (2048, "b2048")
    # Large batches (> 2048) reject excessive padding (> 128 rows) to avoid GPU compute regression
    assert select_prefill_graph(tiers, seq_len=516, num_tokens=2064) == (0, None)
    assert select_prefill_graph(tiers, seq_len=516, num_tokens=2450) == (2560, "b2560")
    assert select_prefill_graph(tiers, seq_len=4096, num_tokens=3072) == (3072, "b3072")
    assert select_prefill_graph(tiers, seq_len=4096, num_tokens=4096) == (4096, "b4096")
    assert select_prefill_graph(tiers, seq_len=8192, num_tokens=3000) == (3072, "m8_3072")
    assert select_prefill_graph(tiers, seq_len=8192, num_tokens=4096) == (4096, "m8_4096")
    assert select_prefill_graph(tiers, seq_len=65536, num_tokens=4096) == (0, None)
    assert select_prefill_graph(tiers, seq_len=131073, num_tokens=16) == (0, None)


def test_plan_long_decode_and_verify_tiers_500k() -> None:
    tiers = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=512000,
        max_model_len=512000,
        decode_buckets=(1, 2, 4, 8),
        explicit_graph_max_len=True,
    )
    assert tiers == (
        (32768, (1, 2, 4, 8)),
        (65536, (1, 2, 4, 8)),
        (131072, (1, 2, 4, 8)),
        (262144, (1, 2, 4)),
        (512000, (1, 2)),
    )
    auto_tiers = plan_long_decode_tiers(
        decode_graph_max_seq_len=4096,
        base_long_max_seq_len=32768,
        max_model_len=524288,
        decode_buckets=ALL_128_BUCKETS,
        explicit_graph_max_len=False,
    )
    assert auto_tiers == (
        (32768, ALL_128_BUCKETS),
        (65536, (1, 2, 4, 8, 16)),
        (131072, (1, 2, 4, 8)),
        (262144, (1, 2, 4)),
        (524288, (1, 2)),
    )
    verify_tiers = plan_long_verify_tiers(auto_tiers, (1, 2, 4, 8))
    assert verify_tiers == (
        (32768, (1, 2, 4, 8)),
        (65536, (1, 2, 4)),
        (131072, (1, 2)),
        (262144, (1, 2)),
        (524288, (1, 2)),
    )
    prefill_tiers = plan_prefill_graph_tiers(
        max_step_tokens=2048,
        all_keys_bound=512,
        decode_graph_max_seq_len=4096,
        long_decode_tiers=tiers,
        dspark_enabled=True,
    )
    assert [tl for tl, _ in prefill_tiers] == [4096, 8192, 16384, 32768, 65536, 131072, 262144, 512000]
    assert prefill_tiers[-1][1] == (16, 64, 256)
