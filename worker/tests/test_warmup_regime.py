# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU unit tests for structured warmup regimes, kernel warmup registry, null-block
write isolation, and WarmupCoverageManifest JSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from xengine_worker.dsv41_capture import plan_capture_descriptors
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.graph_lifecycle import GraphLifecycleRegistry, select_warmup_descriptors
from xengine_worker.shm_bridge import STEP_FLAG_DECODE_ONLY, StepHeader
from xengine_worker.warmup_regime import (
    DEFAULT_KERNEL_WARMUP_REGISTRY,
    OBSERVATION_SOURCE_DIRECT,
    OBSERVATION_SOURCE_STEP_HEADER,
    WARMUP_MANIFEST_SCHEMA_VERSION,
    CaptureDescriptor,
    CompileRange,
    KernelSpecializationSpec,
    KernelWarmupRegistry,
    NullBlockKvTarget,
    WarmupCoverageManifest,
    WarmupExecutionReceipt,
    WarmupRegime,
    preserve_serving_state,
    record_step_warmup_observation,
    register_kernel_warmup,
    run_and_export_warmup_manifest,
    select_descs_to_warm,
    warmup_regime_for,
)


def test_select_descs_to_warm_picks_widest_per_regime_preserving_order() -> None:
    descs = [
        # Regime A (decode full, uniform=1): ascending order -> widest is num_tokens=32
        CaptureDescriptor(
            num_tokens=4, num_reqs=4, graph_mode="full", phase="decode", uniform_token_count=1
        ),
        CaptureDescriptor(
            num_tokens=32, num_reqs=32, graph_mode="full", phase="decode", uniform_token_count=1
        ),
        CaptureDescriptor(
            num_tokens=8, num_reqs=8, graph_mode="full", phase="decode", uniform_token_count=1
        ),
        # Regime B (verify full, uniform=4, spec_width=3): widest is num_tokens=16
        CaptureDescriptor(
            num_tokens=16,
            num_reqs=4,
            graph_mode="full",
            phase="verify",
            uniform_token_count=4,
            spec_width=3,
        ),
        CaptureDescriptor(
            num_tokens=8,
            num_reqs=2,
            graph_mode="full",
            phase="verify",
            uniform_token_count=4,
            spec_width=3,
        ),
        # Regime C (piecewise prefill): widest is num_tokens=2048
        CaptureDescriptor(
            num_tokens=128,
            num_reqs=1,
            graph_mode="piecewise",
            phase="prefill",
            max_query_len=128,
        ),
        CaptureDescriptor(
            num_tokens=2048,
            num_reqs=1,
            graph_mode="piecewise",
            phase="prefill",
            max_query_len=2048,
        ),
    ]

    selected = select_descs_to_warm(descs, max_num_reqs=64)
    # Regime C has distinct max_query_len (128 vs 2048) so both are distinct regimes.
    assert [(d.phase, d.num_tokens) for d in selected] == [
        ("decode", 32),
        ("verify", 16),
        ("prefill", 128),
        ("prefill", 2048),
    ]

    # When warmup_once_per_regime=False, every descriptor is warmed in capture order.
    all_selected = select_descs_to_warm(descs, max_num_reqs=64, warmup_once_per_regime=False)
    assert all_selected == descs


def test_warmup_regime_unbounded_full_and_compile_ranges_and_dbo() -> None:
    unbounded_small = CaptureDescriptor(
        num_tokens=16, graph_mode="full", phase="mixed", uniform_token_count=None, max_query_len=None
    )
    unbounded_large = CaptureDescriptor(
        num_tokens=64, graph_mode="full", phase="mixed", uniform_token_count=None, max_query_len=None
    )
    assert warmup_regime_for(unbounded_small, max_num_reqs=32) is None
    assert warmup_regime_for(unbounded_large, max_num_reqs=32) is None
    assert select_descs_to_warm([unbounded_small, unbounded_large], max_num_reqs=32) == [
        unbounded_small,
        unbounded_large,
    ]

    # Compile ranges split regimes across boundaries.
    ranges = (CompileRange(1, 16), CompileRange(17, 128))
    d4 = CaptureDescriptor(num_tokens=4, num_reqs=4, graph_mode="full", uniform_token_count=1)
    d16 = CaptureDescriptor(num_tokens=16, num_reqs=16, graph_mode="full", uniform_token_count=1)
    d32 = CaptureDescriptor(num_tokens=32, num_reqs=32, graph_mode="full", uniform_token_count=1)
    d64 = CaptureDescriptor(num_tokens=64, num_reqs=64, graph_mode="full", uniform_token_count=1)
    r16 = warmup_regime_for(d16, max_num_reqs=64, compile_ranges=ranges, compile_mode="compiled")
    r32 = warmup_regime_for(d32, max_num_reqs=64, compile_ranges=ranges, compile_mode="compiled")
    assert isinstance(r16, WarmupRegime) and isinstance(r32, WarmupRegime)
    assert r16.compile_range == CompileRange(1, 16)
    assert r32.compile_range == CompileRange(17, 128)
    assert r16 != r32

    selected = select_descs_to_warm(
        [d64, d32, d16, d4],
        max_num_reqs=64,
        compile_ranges=ranges,
        compile_mode="compiled",
    )
    assert selected == [d64, d16]

    # DBO (num_ubatches > 1) and external compiler mode never dedup.
    dbo = CaptureDescriptor(
        num_tokens=32, num_reqs=32, graph_mode="full", uniform_token_count=1, num_ubatches=2
    )
    assert warmup_regime_for(dbo, max_num_reqs=64, compile_mode="compiled") is None
    assert warmup_regime_for(d16, max_num_reqs=64, compile_mode="external") is None


def test_warmup_regime_distinguishes_one_token_per_req_vs_multi_token_per_req() -> None:
    # With max_num_reqs=4, num_tokens=4 gives effective_num_reqs=4 (one_token_per_req=True),
    # whereas num_tokens=8 gives effective_num_reqs=4 (one_token_per_req=False).
    d_one = CaptureDescriptor(num_tokens=4, graph_mode="piecewise", phase="mixed")
    d_multi = CaptureDescriptor(num_tokens=8, graph_mode="piecewise", phase="mixed")
    d_multi_big = CaptureDescriptor(num_tokens=16, graph_mode="piecewise", phase="mixed")

    r_one = warmup_regime_for(d_one, max_num_reqs=4)
    r_multi = warmup_regime_for(d_multi, max_num_reqs=4)
    r_multi_big = warmup_regime_for(d_multi_big, max_num_reqs=4)
    assert r_one is not None and r_one.one_token_per_req is True
    assert r_multi is not None and r_multi.one_token_per_req is False
    assert r_multi == r_multi_big
    assert select_descs_to_warm([d_multi, d_one, d_multi_big], max_num_reqs=4) == [
        d_one,
        d_multi_big,
    ]


def test_dsv41_plan_capture_descriptors_dedups_per_tier_and_phase() -> None:
    descs = plan_capture_descriptors(
        decode_graph_max_seq_len=4096,
        decode_buckets=(1, 2, 4, 8, 16, 32),
        long_decode_tiers=((32768, (1, 4, 8)), (65536, (1, 4))),
        verify_buckets=(1, 2, 4, 8),
        long_verify_tiers=((32768, (1, 2, 4)),),
        spec_width=3,
    )
    warmed = select_warmup_descriptors(descs, max_num_reqs=32)
    assert len(descs) == 6 + 3 + 2 + 4 + 3
    # One widest descriptor per (phase, seq_len_tier):
    # decode@4096 (32), decode@32768 (8), decode@65536 (4), verify@4096 (32), verify@32768 (16)
    assert [(d.phase, d.seq_len_tier, d.num_tokens) for d in warmed] == [
        ("decode", 4096, 32),
        ("decode", 32768, 8),
        ("decode", 65536, 4),
        ("verify", 4096, 32),
        ("verify", 32768, 16),
    ]


def test_builtin_kernel_warmup_registry_covers_qwen4_gdn_qsa_and_moe_per_backend() -> None:
    for backend in ("sm120", "sail", "ascend", "dcu"):
        specs = DEFAULT_KERNEL_WARMUP_REGISTRY.collect_specs(
            backend=backend, model_family="qwen4"
        )
        names = {s.kernel_name for s in specs}
        assert "qwen4_gdn_decode" in names
        assert "qwen4_gdn_grouped_prefill" in names
        assert "qwen4_gdn_spec_verify" in names
        assert "qwen4_qsa_indexer_decode" in names
        assert "qwen4_qsa_gvr2_topk" in names
        assert "qwen4_qsa_sparse_paged_attn" in names
        assert "moe_fused_gemv_decode" in names
        assert "moe_grouped_gemm_prefill" in names
        assert all(s.backend == backend for s in specs)

    # SM120 Qwen4 GDN includes both 16-aligned and unaligned grouped prefill + aux states.
    sm120_gdn = [
        s
        for s in DEFAULT_KERNEL_WARMUP_REGISTRY.collect_specs(backend="sm120", model_family="qwen4")
        if s.kernel_name == "qwen4_gdn_grouped_prefill"
    ]
    assert {s.alignment for s in sm120_gdn} == {1, 16}
    assert all(s.has_aux_save_states for s in sm120_gdn)

    # SM120 QSA warms both bf16 and nvfp4 KV dtypes.
    sm120_qsa_dtypes = {
        s.dtype
        for s in DEFAULT_KERNEL_WARMUP_REGISTRY.collect_specs(backend="sm120", model_family="qwen4")
        if s.kernel_name == "qwen4_qsa_sparse_paged_attn"
    }
    assert sm120_qsa_dtypes == {"bf16", "nvfp4"}


def test_register_kernel_warmup_decorator_and_manifest_gap_discovery(tmp_path: Path) -> None:
    reg = KernelWarmupRegistry()
    invoked: list[tuple[str, int]] = []

    spec_aligned = KernelSpecializationSpec(
        backend="sm120",
        kernel_name="custom_gdn_grouped",
        dtype="bf16",
        shape_bucket="rows>=128_aligned16",
        alignment=16,
        has_aux_save_states=True,
        mixed_step=False,
        spec_width=0,
        graph_mode="eager",
    )
    spec_unaligned = KernelSpecializationSpec(
        backend="sm120",
        kernel_name="custom_gdn_grouped",
        dtype="bf16",
        shape_bucket="rows>=128_unaligned",
        alignment=1,
        has_aux_save_states=True,
        mixed_step=False,
        spec_width=0,
        graph_mode="eager",
    )
    spec_runtime_surprise = KernelSpecializationSpec(
        backend="sm120",
        kernel_name="custom_gdn_grouped",
        dtype="bf16",
        shape_bucket="verify_q8",
        alignment=1,
        has_aux_save_states=True,
        mixed_step=True,
        spec_width=7,
        graph_mode="full",
    )

    @register_kernel_warmup(
        "custom_gdn_sm120",
        backend="sm120",
        model_family="qwen4",
        specs=(spec_aligned, spec_unaligned),
        registry=reg,
    )
    def _warm_custom_gdn(
        specs: tuple[KernelSpecializationSpec, ...], ctx: Any
    ) -> WarmupExecutionReceipt:
        invoked.append((str(ctx), len(specs)))
        return WarmupExecutionReceipt(
            executed=True,
            verified=True,
            verifier="custom_gdn_verifier",
            compile_count_delta=len(specs),
        )

    manifest = WarmupCoverageManifest(backend="sm120", model_family="qwen4")
    summary = reg.run_warmups(
        backend="sm120", model_family="qwen4", context="runner0", manifest=manifest
    )
    assert invoked == [("runner0", 2)]
    assert summary.executed_entries == ("custom_gdn_sm120",)
    assert len(summary.warmed_specs) == 2

    # Record capture dedup plan and runtime dispatches (one pre-warmed, one gap).
    all_descs = [
        CaptureDescriptor(num_tokens=16, num_reqs=16, graph_mode="full", uniform_token_count=1),
        CaptureDescriptor(num_tokens=4, num_reqs=4, graph_mode="full", uniform_token_count=1),
    ]
    warmed_descs = select_descs_to_warm(all_descs, max_num_reqs=32)
    manifest.record_capture_plan(all_descs, warmed_descs)
    manifest.record_observed(spec_aligned, count=12)
    assert manifest.warmup_gaps() == []
    assert manifest.zero_runtime_jit_ok is True
    assert manifest.overwarmed_specs() == [spec_unaligned.canonical_key()]

    # Now observe an unwarmed specialization + runtime JIT event.
    manifest.record_observed(spec_runtime_surprise, count=3)
    manifest.record_runtime_jit("custom_gdn_grouped", count=1)
    assert manifest.warmup_gaps() == [spec_runtime_surprise.canonical_key()]
    assert manifest.coverage_ratio == 0.5
    assert manifest.zero_runtime_jit_ok is False

    out_file = manifest.export_json(tmp_path / "warmup_manifest.json")
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    assert raw["schema_version"] == WARMUP_MANIFEST_SCHEMA_VERSION
    assert raw["capture_plan"]["total_descriptors"] == 2
    assert raw["capture_plan"]["warmed_descriptors"] == 1
    assert raw["capture_plan"]["deduped_descriptors"] == 1
    assert raw["unwarmed_runtime_dispatches"] == [spec_runtime_surprise.canonical_key()]

    reloaded = WarmupCoverageManifest.load_json(out_file)
    assert reloaded.to_dict() == manifest.to_dict()

    # ExecutionPathAuditor attaches warmup_coverage cleanly without breaking base schema.
    auditor = ExecutionPathAuditor(out_path=str(tmp_path / "audit"))
    assert "warmup_coverage" not in auditor.build_report()
    auditor.attach_warmup_manifest(manifest)
    report = auditor.build_report()
    assert report["warmup_coverage"]["schema_version"] == WARMUP_MANIFEST_SCHEMA_VERSION
    assert report["warmup_coverage"]["unwarmed_runtime_dispatches"] == [
        spec_runtime_surprise.canonical_key()
    ]


def test_preserve_serving_state_isolates_kv_writes_and_restores_on_normal_and_error_exit() -> None:
    page_table = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    orig_pt = page_table.copy()
    kv_buf = np.arange(8 * 16, dtype=np.uint8).reshape(8, 16)
    kv_buf[0].fill(0)
    orig_live_pages = kv_buf[1:].copy()

    target = NullBlockKvTarget(
        page_table=page_table,
        kv_buffers=[kv_buf],
        active_requests=["parked_req_0"],
    )

    with preserve_serving_state(target, null_block_id=0) as report:
        assert target.redirect_writes_to_null_block is True
        assert np.all(target.page_table == 0)
        assert target.active_requests == []
        # Simulate warmup writing garbage through redirected page table into block 0.
        target.active_requests.append("_warmup_req_")
        for slot_block in target.page_table.flat:
            kv_buf[int(slot_block)].fill(0xAB)

    assert report.requests_drained_before == 1
    assert report.requests_drained_after == 1
    assert report.redirect_enabled is True
    assert report.redirect_restored is True
    assert report.page_table_redirected is True
    assert report.page_table_restored is True
    assert report.null_blocks_zeroed == (0,)
    assert target.redirect_writes_to_null_block is False
    assert target.active_requests == []
    assert np.array_equal(target.page_table, orig_pt)
    assert np.all(kv_buf[0] == 0)
    assert np.array_equal(kv_buf[1:], orig_live_pages)

    # Exception during warmup must still restore page table, flags, and zero null block.
    with pytest.raises(RuntimeError, match="synthetic warmup oom"):
        with preserve_serving_state(target, null_block_id=0):
            kv_buf[int(target.page_table[0, 0])].fill(0xCD)
            raise RuntimeError("synthetic warmup oom")

    assert target.redirect_writes_to_null_block is False
    assert np.array_equal(target.page_table, orig_pt)
    assert np.all(kv_buf[0] == 0)
    assert np.array_equal(kv_buf[1:], orig_live_pages)


def test_graph_lifecycle_recapture_runs_under_preserve_serving_state() -> None:
    page_table = np.array([[2, 3]], dtype=np.int32)
    kv_buf = np.full((4, 8), 7, dtype=np.uint8)
    kv_buf[0].fill(0)
    target = NullBlockKvTarget(page_table=page_table, kv_buffers=[kv_buf])

    decode_graphs: dict[int, str] = {}
    reg = GraphLifecycleRegistry()
    reg.register_stage("decode", [decode_graphs])

    observed_redirect: list[bool] = []

    def _capture() -> None:
        observed_redirect.append(target.redirect_writes_to_null_block)
        assert np.all(target.page_table == 0)
        kv_buf[int(target.page_table[0, 0])].fill(0xEE)
        decode_graphs[1] = "g1"

    stages = reg.recapture(
        sync_fn=lambda: None,
        empty_cache_fn=lambda: None,
        capture_fn=_capture,
        warmup_isolation_target=target,
        null_block_id=0,
    )
    assert stages == ["decode"]
    assert observed_redirect == [True]
    assert target.redirect_writes_to_null_block is False
    assert np.array_equal(target.page_table, np.array([[2, 3]], dtype=np.int32))
    assert np.all(kv_buf[0] == 0)
    assert np.all(kv_buf[1:] == 7)


def test_env_config_warmup_and_kv_offload_knobs() -> None:
    default_cfg = WorkerRuntimeConfig.from_env({})
    assert default_cfg.kv_offload_contain_errors is False

    cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_WARMUP_ONCE_PER_REGIME": "0",
            "XENGINE_WARMUP_MANIFEST_PATH": " /tmp/warmup.json ",
            "XENGINE_KV_OFFLOAD_VERIFY_CHECKSUMS": "1",
            "XENGINE_KV_OFFLOAD_ON_PREEMPTION": "true",
            "XENGINE_KV_OFFLOAD_CONTAIN_ERRORS": "1",
        }
    )
    assert cfg.warmup_once_per_regime is False
    assert cfg.warmup_manifest_path == "/tmp/warmup.json"
    assert cfg.kv_offload_verify_checksums is True
    assert cfg.kv_offload_on_preemption is True
    assert cfg.kv_offload_contain_errors is True


def test_real_worker_startup_and_graph_recapture_export_warmup_manifest(tmp_path: Path) -> None:
    """Issue #221 Finding #12: real RuntimeLoop startup + GraphLifecycleRegistry recapture populate & export manifest."""
    from xengine_worker.runtime_loop import _finalize_runner_warmup_and_audit

    manifest_file = tmp_path / "startup_warmup_manifest.json"
    audit_prefix = tmp_path / "exec_audit"
    cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_WARMUP_MANIFEST_PATH": str(manifest_file),
            "XENGINE_WARMUP_ONCE_PER_REGIME": "1",
        }
    )

    class _FakeRunner:
        backend_name = "sm120"
        model_type = "qwen4_moe"
        rank = 0

        def __init__(self) -> None:
            self.runtime_config = cfg
            self.exec_auditor = ExecutionPathAuditor(out_path=str(audit_prefix), rank=0, world_size=1)
            self.decode_graphs: dict[int, str] = {1: "g1", 4: "g4", 16: "g16"}
            self.verify_graphs: dict[tuple[int, int], str] = {(1, 3): "v1_3", (4, 3): "v4_3"}
            self.warmed_specs_seen: list[str] = []

        def warm_spec(self, spec: KernelSpecializationSpec) -> WarmupExecutionReceipt:
            self.warmed_specs_seen.append(spec.canonical_key())
            return WarmupExecutionReceipt(
                executed=True,
                verified=True,
                verifier="fake_runner_verifier",
                compile_count_delta=1,
            )

    runner = _FakeRunner()
    manifest = _finalize_runner_warmup_and_audit(
        runner=runner,
        runtime_config=cfg,
        model_type="qwen4_moe",
        backend="sm120",
        rank=0,
    )

    assert manifest_file.is_file()
    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert raw["schema_version"] == WARMUP_MANIFEST_SCHEMA_VERSION
    assert raw["backend"] == "sm120"
    assert raw["model_family"] == "qwen4"
    assert raw["runner_present"] is True
    assert len(raw["declared_specs"]) == 15
    assert len(raw["invoked_specs"]) == 15
    assert len(raw["executed_specs"]) == 15
    assert len(raw["verified_specs"]) == 15
    assert len(raw["warmed_specs"]) == 15
    assert raw["failed_specs"] == []
    assert raw["coverage_ratio"] is None
    assert raw["zero_runtime_jit_ok"] is False
    assert raw["evidence_status"] == "no_runtime_observations"
    assert len(runner.warmed_specs_seen) == len(raw["warmed_specs"])
    assert raw["capture_plan"]["total_descriptors"] == 5
    assert raw["capture_plan"]["warmed_descriptors"] < 5
    assert runner.exec_auditor.stage == "serving"

    report = runner.exec_auditor.build_report()
    assert "warmup_coverage" in report
    assert report["warmup_coverage"]["schema_version"] == WARMUP_MANIFEST_SCHEMA_VERSION
    assert len(report["warmup_coverage"]["warmed_specs"]) == len(raw["warmed_specs"])
    assert getattr(runner, "warmup_manifest", None) is manifest

    # Now exercise GraphLifecycleRegistry.recapture() on the same runner with updated buckets.
    recap_manifest_file = tmp_path / "recapture_warmup_manifest.json"
    reg = GraphLifecycleRegistry(owner=runner)
    reg.register_stage("decode", ["decode_graphs"])
    reg.register_stage("verify", ["verify_graphs"])

    def _recapture() -> None:
        runner.decode_graphs[1] = "g1_v2"
        runner.decode_graphs[8] = "g8_v2"
        runner.decode_graphs[32] = "g32_v2"

    stages = reg.recapture(
        sync_fn=lambda: None,
        empty_cache_fn=lambda: None,
        capture_fn=_recapture,
        warmup_manifest_path=str(recap_manifest_file),
    )
    assert stages == ["decode"]
    assert recap_manifest_file.is_file()
    recap_raw = json.loads(recap_manifest_file.read_text(encoding="utf-8"))
    assert recap_raw["schema_version"] == WARMUP_MANIFEST_SCHEMA_VERSION
    assert len(recap_raw["warmed_specs"]) == 15
    assert recap_raw["coverage_ratio"] is None
    assert recap_raw["evidence_status"] == "no_runtime_observations"
    assert recap_raw["capture_plan"]["total_descriptors"] == 3
    assert runner.exec_auditor.build_report()["warmup_coverage"]["capture_plan"]["total_descriptors"] == 3


def test_warmup_manifest_r18_declaration_only_failure_observation_and_jit_evidence(
    tmp_path: Path,
) -> None:
    """Issue #221 R18: strictly separate declared/executed/verified/failed/observed with zero fake coverage."""
    from xengine_worker.runtime_loop import RuntimeLoop

    # 1. runner=None: declaration-only -> 15 declared, 0 executed/verified/warmed, coverage_ratio=None, ok=False.
    no_runner_manifest = run_and_export_warmup_manifest(
        runner=None,
        backend="sm120",
        model_family="qwen4",
    )
    no_runner = no_runner_manifest.to_dict()
    assert no_runner["runner_present"] is False
    assert len(no_runner["declared_specs"]) == 15
    assert len(no_runner["invoked_specs"]) == 0
    assert len(no_runner["executed_specs"]) == 0
    assert len(no_runner["verified_specs"]) == 0
    assert len(no_runner["warmed_specs"]) == 0
    assert len(no_runner["failed_specs"]) == 0
    assert len(no_runner["observed_dispatches"]) == 0
    assert no_runner["coverage_ratio"] is None
    assert no_runner["zero_runtime_jit_ok"] is False
    assert no_runner["evidence_status"] == "unexecuted_declaration_only"
    assert WarmupCoverageManifest.from_dict(no_runner).to_dict() == no_runner

    # 1b. Live runner object lacking `warm_spec` is ALSO declaration-only (never fake warmed).
    class _DeclarationOnlyRunner:
        backend_name = "sm120"
        model_type = "qwen4_moe"

    decl_only = run_and_export_warmup_manifest(
        runner=_DeclarationOnlyRunner(),
        backend="sm120",
        model_family="qwen4",
    ).to_dict()
    assert decl_only["runner_present"] is True
    assert len(decl_only["declared_specs"]) == 15
    assert len(decl_only["invoked_specs"]) == 0
    assert len(decl_only["executed_specs"]) == 0
    assert len(decl_only["verified_specs"]) == 0
    assert len(decl_only["warmed_specs"]) == 0
    assert decl_only["coverage_ratio"] is None
    assert decl_only["zero_runtime_jit_ok"] is False
    assert decl_only["evidence_status"] == "unexecuted_declaration_only"

    # 1c. R28: Dummy no-op `def warm_spec(self, spec): pass` MUST NOT produce executed/verified/warmed specs.
    class _DummyNoopRunner:
        def warm_spec(self, spec: KernelSpecializationSpec) -> None:
            pass

    noop_dict = run_and_export_warmup_manifest(
        runner=_DummyNoopRunner(),
        backend="sm120",
        model_family="qwen4",
    ).to_dict()
    assert noop_dict["runner_present"] is True
    assert len(noop_dict["declared_specs"]) == 15
    assert len(noop_dict["invoked_specs"]) == 15
    assert len(noop_dict["executed_specs"]) == 0
    assert len(noop_dict["verified_specs"]) == 0
    assert len(noop_dict["warmed_specs"]) == 0
    assert len(noop_dict["failed_specs"]) == 0
    assert noop_dict["coverage_ratio"] is None
    assert noop_dict["zero_runtime_jit_ok"] is False
    assert noop_dict["evidence_status"] == "unverified_noop_execution"
    assert WarmupCoverageManifest.from_dict(noop_dict).to_dict() == noop_dict

    # 1d. R28: Bare `return True` without independent verifier yields executed_specs=15, verified_specs=0.
    class _ExecutedUnverifiedRunner:
        def warm_spec(self, spec: KernelSpecializationSpec) -> bool:
            return True

    exec_unverified = run_and_export_warmup_manifest(
        runner=_ExecutedUnverifiedRunner(),
        backend="sm120",
        model_family="qwen4",
    ).to_dict()
    assert exec_unverified["runner_present"] is True
    assert len(exec_unverified["declared_specs"]) == 15
    assert len(exec_unverified["invoked_specs"]) == 15
    assert len(exec_unverified["executed_specs"]) == 15
    assert len(exec_unverified["verified_specs"]) == 0
    assert len(exec_unverified["warmed_specs"]) == 0
    assert exec_unverified["coverage_ratio"] is None
    assert exec_unverified["zero_runtime_jit_ok"] is False
    assert exec_unverified["evidence_status"] == "executed_unverified"
    assert WarmupCoverageManifest.from_dict(exec_unverified).to_dict() == exec_unverified

    # 2. Partial warmup failure -> failed_specs non-empty, zero_runtime_jit_ok=False, partial_warmup_failure.
    class _PartiallyFailingRunner:
        backend_name = "sm120"
        model_type = "qwen4_moe"

        def warm_spec(self, spec: KernelSpecializationSpec) -> WarmupExecutionReceipt:
            if spec.kernel_name == "qwen4_gdn_spec_verify":
                raise RuntimeError("synthetic cubin compile failure")
            return WarmupExecutionReceipt(
                executed=True,
                verified=True,
                verifier="partial_runner_verifier",
                compile_count_delta=1,
            )

    partial_manifest = run_and_export_warmup_manifest(
        runner=_PartiallyFailingRunner(),
        backend="sm120",
        model_family="qwen4",
    )
    partial = partial_manifest.to_dict()
    assert partial["runner_present"] is True
    assert len(partial["declared_specs"]) == 15
    assert len(partial["invoked_specs"]) == 15
    assert len(partial["executed_specs"]) == 14
    assert len(partial["verified_specs"]) == 14
    assert len(partial["warmed_specs"]) == 14
    assert len(partial["failed_specs"]) == 1
    assert "synthetic cubin compile failure" in partial["failed_specs"][0]["error"]
    assert partial["zero_runtime_jit_ok"] is False
    assert partial["evidence_status"] == "partial_warmup_failure"
    assert WarmupCoverageManifest.from_dict(partial).to_dict() == partial

    # 3. Live runner executes & independently verifies warmup with 0 runtime observations -> no_runtime_observations.
    class _HealthyRunner:
        backend_name = "sm120"
        model_type = "qwen4_moe"

        def __init__(self) -> None:
            self.warmed: list[str] = []
            self.verified_receipts: list[WarmupExecutionReceipt] = []

        def warm_spec(self, spec: KernelSpecializationSpec) -> WarmupExecutionReceipt:
            self.warmed.append(spec.canonical_key())
            return WarmupExecutionReceipt(executed=True, compile_count_delta=1)

        def verify_warm_spec(
            self,
            spec: KernelSpecializationSpec,
            receipt: WarmupExecutionReceipt,
        ) -> bool:
            self.verified_receipts.append(receipt)
            return receipt.executed and spec.canonical_key() in self.warmed

    healthy_runner = _HealthyRunner()
    live_manifest = run_and_export_warmup_manifest(
        runner=healthy_runner,
        backend="sm120",
        model_family="qwen4",
    )
    before_obs = live_manifest.to_dict()
    assert before_obs["runner_present"] is True
    assert len(before_obs["declared_specs"]) == 15
    assert len(before_obs["invoked_specs"]) == 15
    assert len(before_obs["executed_specs"]) == 15
    assert len(before_obs["verified_specs"]) == 15
    assert len(before_obs["warmed_specs"]) == 15
    assert len(healthy_runner.verified_receipts) == 15
    assert before_obs["coverage_ratio"] is None
    assert before_obs["zero_runtime_jit_ok"] is False
    assert before_obs["evidence_status"] == "no_runtime_observations"

    # 4a. Step-header inferred observations alone stay tagged `step_header_inferred` and CANNOT claim `verified_full`.
    step_cache: dict[tuple[object, ...], tuple[str, KernelSpecializationSpec]] = {}
    decode_hdr = StepHeader(
        step_id=1,
        opcode=1,
        num_seqs=4,
        num_encoder_tokens=4,
        encoder_graph_bucket=4,
        num_decoder_rows=4,
        decoder_graph_bucket=4,
        num_sample_rows=4,
        is_dspark_verify=0,
        flags=STEP_FLAG_DECODE_ONLY,
    )
    verify_k3_hdr = StepHeader(
        step_id=2,
        opcode=1,
        num_seqs=2,
        num_encoder_tokens=8,
        encoder_graph_bucket=8,
        num_decoder_rows=8,
        decoder_graph_bucket=8,
        num_sample_rows=2,
        is_dspark_verify=1,
        flags=STEP_FLAG_DECODE_ONLY,
    )
    k1 = record_step_warmup_observation(live_manifest, header=decode_hdr, cache=step_cache)
    k2 = record_step_warmup_observation(live_manifest, header=decode_hdr, cache=step_cache)
    k3 = record_step_warmup_observation(live_manifest, header=verify_k3_hdr, cache=step_cache)
    assert k1 == k2
    assert k3 != k1
    assert len(step_cache) == 2

    inferred_only = live_manifest.to_dict()
    assert inferred_only["coverage_ratio"] == 1.0
    assert inferred_only["zero_runtime_jit_ok"] is False
    assert inferred_only["evidence_status"] == "step_header_inferred_only"
    assert len(inferred_only["observed_dispatches"]) == 2
    assert all(
        item["observation_source"] == OBSERVATION_SOURCE_STEP_HEADER
        for item in inferred_only["observed_dispatches"]
    )
    assert inferred_only["unwarmed_runtime_dispatches"] == []
    assert WarmupCoverageManifest.from_dict(inferred_only).to_dict() == inferred_only

    # 4b. Direct kernel dispatch observation matching verified specs with 0 JIT reaches `verified_full`.
    direct_decode_spec = KernelSpecializationSpec(
        backend="sm120",
        kernel_name="qwen4_gdn_decode",
        dtype="bf16",
        shape_bucket="decode_q1",
        alignment=1,
        has_aux_save_states=False,
        mixed_step=False,
        spec_width=0,
        graph_mode="full",
    )
    record_step_warmup_observation(
        live_manifest,
        spec=direct_decode_spec,
        observation_source=OBSERVATION_SOURCE_DIRECT,
        cache=step_cache,
    )
    covered = live_manifest.to_dict()
    assert covered["coverage_ratio"] == 1.0
    assert covered["zero_runtime_jit_ok"] is True
    assert covered["evidence_status"] == "verified_full"
    obs_by_key = {item["key"]: item for item in covered["observed_dispatches"]}
    assert obs_by_key[direct_decode_spec.canonical_key()]["observation_source"] == OBSERVATION_SOURCE_DIRECT
    assert covered["unwarmed_runtime_dispatches"] == []

    # 5a. First unwarmed runtime specialization (spec_width=5 verify) -> warmup_gaps_detected.
    unwarmed_hdr = StepHeader(
        step_id=3,
        opcode=1,
        num_seqs=2,
        num_encoder_tokens=12,
        encoder_graph_bucket=16,
        num_decoder_rows=12,
        decoder_graph_bucket=16,
        num_sample_rows=2,
        is_dspark_verify=1,
        flags=STEP_FLAG_DECODE_ONLY,
    )
    record_step_warmup_observation(live_manifest, header=unwarmed_hdr, cache=step_cache)
    with_gap = live_manifest.to_dict()
    assert with_gap["coverage_ratio"] is not None
    assert with_gap["coverage_ratio"] < 1.0
    assert with_gap["zero_runtime_jit_ok"] is False
    assert with_gap["evidence_status"] == "warmup_gaps_detected"
    assert len(with_gap["unwarmed_runtime_dispatches"]) == 1

    # 5b. Runtime Triton JIT recompilation delta via RuntimeLoop._observe_step_warmup -> runtime_jit_detected.
    class _Spy:
        def __init__(self, count: int) -> None:
            self.call_count = count

    class _FakeLoop:
        _collect_triton_recomp_deltas = staticmethod(RuntimeLoop._collect_triton_recomp_deltas)
        _observe_step_warmup = RuntimeLoop._observe_step_warmup

        def __init__(self, manifest: WarmupCoverageManifest) -> None:
            self._warmup_manifest = manifest

    fake_loop = _FakeLoop(live_manifest)
    spy = _Spy(0)
    prev_recomps: dict[str, int] = {}
    fake_loop._observe_step_warmup(decode_hdr, [("qwen4_gdn_spec_verify", spy)], [], step_cache, prev_recomps)
    assert live_manifest.total_runtime_jit_compilations == 0

    spy.call_count = 2
    fake_loop._observe_step_warmup(decode_hdr, [("qwen4_gdn_spec_verify", spy)], [], step_cache, prev_recomps)
    after_jit = live_manifest.to_dict()
    assert after_jit["total_runtime_jit_compilations"] == 2
    assert after_jit["runtime_jit_compilations"] == {"qwen4_gdn_spec_verify": 2}
    assert after_jit["zero_runtime_jit_ok"] is False
    assert after_jit["evidence_status"] == "runtime_jit_detected"

    out_path = live_manifest.export_json(tmp_path / "r18_final.json")
    assert WarmupCoverageManifest.load_json(out_path).to_dict() == after_jit
