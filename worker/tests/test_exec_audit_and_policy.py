# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Tests for fingerprinted policy artifacts, safe fallback, and execution-path auditing."""

from __future__ import annotations

import json
from pathlib import Path

from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.exec_audit import (
    EXEC_AUDIT_SCHEMA_VERSION,
    ExecutionPathAuditor,
    merge_rank_audit_reports,
)
from xengine_worker.policy_artifact import (
    POLICY_SCHEMA_VERSION,
    RuntimeEnvironmentFingerprint,
    compute_worker_source_fingerprint,
    load_policy_file,
    validate_policy_artifact,
)
from xengine_worker.sail_config import SailRuntimeConfig
from xengine_worker.sm120_config import Sm120RuntimeConfig


def _sample_env() -> RuntimeEnvironmentFingerprint:
    return RuntimeEnvironmentFingerprint(
        model="deepseek_v4",
        precision="mxfp4_bfloat16",
        device="PPU-ZW810E",
        world_size=8,
        interconnect="icn_p2p",
        runtime_sdk="2.2.1",
        compiler_version="13.3",
        source_fingerprint="src-abcdef0123456789",
    )


def _sample_fingerprinted_policy() -> dict[str, object]:
    return {
        "schema_version": POLICY_SCHEMA_VERSION,
        "policy_id": "dsv41-810e-tp8-gen7",
        "target_backend": "sail",
        "fingerprint": {
            "model": "deepseek_v4",
            "precision": "mxfp4_bfloat16",
            "device": "PPU-ZW810E",
            "topology": {"world_size": 8, "interconnect": "icn_p2p"},
            "runtime": {"sdk": "2.2.1", "compiler": "13.3"},
            "source_fingerprint": "src-abcdef0123456789",
        },
        "policy": {
            "ar_blocks": 16,
            "ar_algo": "ring4_icn",
            "sparse_attn_backend": "triton_splitk_fast",
            "qkv_fusion_mode": "fused_epilogue_exact",
            "engram_indexer_backend": "fused_hggc_ozaki_tc",
            "mhc_backend": "vec_1pass_ozaki",
            "moe_router_mode": "ozaki_fast_fp4",
        },
        "piecewise_rules": [
            {
                "op_name": "sparse_attn_tp8",
                "phase": "decode",
                "seq_len": 2048,
                "min_batch_tokens": 1,
                "max_batch_tokens": 16,
                "selected_backend": "triton_splitk_fast",
                "geomean_speedup_vs_incumbent": 1.18,
            },
            {
                "op_name": "sparse_attn_tp8",
                "phase": "decode",
                "seq_len": 2048,
                "min_batch_tokens": 17,
                "max_batch_tokens": 128,
                "selected_backend": "hggc_tp8",
                "geomean_speedup_vs_incumbent": 1.11,
            },
        ],
    }


def test_fingerprinted_policy_applies_on_exact_match(tmp_path: Path) -> None:
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(
        json.dumps(_sample_fingerprinted_policy(), indent=2), encoding="utf-8"
    )
    cfg = WorkerRuntimeConfig.from_env(
        {"XENGINE_SAIL_POLICY_PATH": str(policy_file)},
        current_env=_sample_env(),
    )
    assert cfg.sail_policy_load_result is not None
    assert cfg.sail_policy_load_result.applied is True
    assert cfg.sail_policy_load_result.is_fingerprinted is True
    assert cfg.sail_policy_load_result.policy_id == "dsv41-810e-tp8-gen7"
    assert cfg.sail_ar_blocks == 16
    assert cfg.sail_ar_algo == "ring4_icn"
    assert cfg.sail_sparse_attn_backend == "triton_splitk_fast"
    assert cfg.sail_qkv_fusion_mode == "fused_epilogue_exact"
    assert cfg.sail_engram_indexer_backend == "fused_hggc_ozaki_tc"
    assert cfg.sail_mhc_backend == "vec_1pass_ozaki"
    assert cfg.sail_moe_router_mode == "ozaki_fast_fp4"

    # Piecewise rule resolution
    res = cfg.sail_policy_load_result
    assert (
        res.resolve_piecewise_backend(
            op_name="sparse_attn_tp8",
            phase="decode",
            batch_tokens=8,
            seq_len=2048,
            default_backend="auto",
        )
        == "triton_splitk_fast"
    )
    assert (
        res.resolve_piecewise_backend(
            op_name="sparse_attn_tp8",
            phase="decode",
            batch_tokens=64,
            seq_len=2048,
            default_backend="auto",
        )
        == "hggc_tp8"
    )
    # Out-of-range batch falls back safely to default
    assert (
        res.resolve_piecewise_backend(
            op_name="sparse_attn_tp8",
            phase="decode",
            batch_tokens=512,
            seq_len=2048,
            default_backend="auto",
        )
        == "auto"
    )


def test_fingerprinted_policy_safe_fallback_on_mismatch(tmp_path: Path) -> None:
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(
        json.dumps(_sample_fingerprinted_policy(), indent=2), encoding="utf-8"
    )
    mismatched_env = RuntimeEnvironmentFingerprint(
        model="qwen4_exp",
        precision="bfloat16",
        device="NVIDIA RTX PRO 6000",
        world_size=4,
        interconnect="pcie_p2p",
        runtime_sdk="12.8",
        compiler_version="12.8",
        source_fingerprint="src-9999999999999999",
    )
    cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_SAIL_POLICY_PATH": str(policy_file),
            # Explicit user env override must still be respected even during policy fallback
            "XENGINE_SAIL_AR_BLOCKS": "12",
        },
        current_env=mismatched_env,
    )
    res = cfg.sail_policy_load_result
    assert res is not None
    assert res.applied is False
    assert res.is_fingerprinted is True
    assert "fingerprint_mismatch" in res.fallback_reason
    assert len(res.mismatches) == 8
    # Policy knobs must NOT be applied; defaults remain active
    assert cfg.sail_ar_algo == "flat"
    assert cfg.sail_sparse_attn_backend == "auto"
    assert cfg.sail_qkv_fusion_mode == "separate"
    assert cfg.sail_engram_indexer_backend == "eager_py"
    # Explicit env override still honored
    assert cfg.sail_ar_blocks == 12
    # Piecewise lookup returns default when not applied
    assert (
        res.resolve_piecewise_backend(
            op_name="sparse_attn_tp8",
            phase="decode",
            batch_tokens=8,
            seq_len=2048,
            default_backend="auto",
        )
        == "auto"
    )


def test_legacy_flat_policy_remains_backward_compatible(tmp_path: Path) -> None:
    legacy_sail = tmp_path / "legacy_sail.json"
    legacy_sail.write_text(
        json.dumps({"ar_blocks": 24, "ar_algo": "ring4_icn"}), encoding="utf-8"
    )
    sail_cfg = SailRuntimeConfig.from_env(
        {"XENGINE_SAIL_POLICY_PATH": str(legacy_sail)},
        current_env=_sample_env(),
    )
    assert sail_cfg.policy_load_result is not None
    assert sail_cfg.policy_load_result.applied is True
    assert sail_cfg.policy_load_result.is_fingerprinted is False
    assert sail_cfg.ar_blocks == 24
    assert sail_cfg.ar_algo == "ring4_icn"

    legacy_sm120 = tmp_path / "legacy_sm120.json"
    legacy_sm120.write_text(
        json.dumps({"prefill_tbo_min_tokens": 4096, "nvfp4_act_mode": "a8"}),
        encoding="utf-8",
    )
    sm120_cfg = Sm120RuntimeConfig.from_env(
        {"XENGINE_SM120_POLICY_PATH": str(legacy_sm120)},
        current_env=_sample_env(),
    )
    assert sm120_cfg.policy_load_result is not None
    assert sm120_cfg.policy_load_result.applied is True
    assert sm120_cfg.prefill_tbo_min_tokens == 4096
    assert sm120_cfg.nvfp4_act_mode == "a8"


def test_source_fingerprint_is_deterministic_and_non_strict_allows_source_drift() -> None:
    fp1 = compute_worker_source_fingerprint()
    fp2 = compute_worker_source_fingerprint()
    assert fp1 == fp2
    assert fp1.startswith("src-")
    assert len(fp1) == 20

    raw = _sample_fingerprinted_policy()
    drifted_env = RuntimeEnvironmentFingerprint(
        model="deepseek_v4",
        precision="mxfp4_bfloat16",
        device="PPU-ZW810E",
        world_size=8,
        interconnect="icn_p2p",
        runtime_sdk="2.2.1",
        compiler_version="13.3",
        source_fingerprint="src-different0000000",
    )
    strict_res = validate_policy_artifact(raw, current_env=drifted_env, strict_source=True)
    assert strict_res.applied is False
    assert any("source_fingerprint" in m for m in strict_res.mismatches)

    relaxed_res = validate_policy_artifact(raw, current_env=drifted_env, strict_source=False)
    assert relaxed_res.applied is True


def test_execution_path_auditor_records_routes_fallbacks_and_merges(tmp_path: Path) -> None:
    out_base = tmp_path / "exec_audit"
    policy_res = validate_policy_artifact(
        _sample_fingerprinted_policy(),
        policy_path="/tmp/policy.json",
        current_env=_sample_env(),
    )
    auditor_r0 = ExecutionPathAuditor(
        out_path=str(out_base),
        rank=0,
        world_size=2,
        environment=_sample_env(),
        policy_result=policy_res,
    )
    auditor_r0.set_captured_buckets([1, 2, 4, 8, 16, 32, 64])
    auditor_r0.record_route(
        "sparse_attn_tp8",
        "triton_splitk_fast",
        "triton_splitk_fast",
        phase="decode",
        bucket=8,
        calls=10,
    )
    # Simulated "configured optimization silently fell back" case
    auditor_r0.record_route(
        "engram_compressor_indexer",
        "fused_hggc_ozaki_tc",
        "eager_py",
        phase="decode",
        fallback_reason="missing_hggc_symbol",
        calls=3,
    )
    auditor_r0.record_graph_step(phase="decode", num_tokens=8, bucket=8, used_graph=True)
    auditor_r0.record_graph_step(phase="decode", num_tokens=8, bucket=8, used_graph=True)
    auditor_r0.record_graph_step(
        phase="decode",
        num_tokens=40,
        bucket=0,
        used_graph=False,
        fallback_reason="longctx_exceeds_graph_tier",
    )
    auditor_r0.record_collective(
        "icn_allreduce",
        algo_configured="ring4_icn",
        algo_executed="oneshot_icn",
        payload_bytes=98_304,
        is_fallback=False,
        calls=20,
    )
    r0_path = auditor_r0.flush_json()
    assert r0_path is not None and r0_path.is_file()

    report_r0 = json.loads(r0_path.read_text(encoding="utf-8"))
    assert report_r0["schema_version"] == EXEC_AUDIT_SCHEMA_VERSION
    assert report_r0["policy_audit"]["applied"] is True
    assert report_r0["graph_audit"]["graph_hits"] == 2
    assert report_r0["graph_audit"]["eager_fallbacks"] == 1
    assert report_r0["graph_audit"]["eager_fallback_reasons"] == {
        "longctx_exceeds_graph_tier": 1
    }
    assert len(report_r0["bypassed_optimizations"]) == 1
    assert report_r0["bypassed_optimizations"][0]["op_name"] == "engram_compressor_indexer"
    assert report_r0["bypassed_optimizations"][0]["fallback_reason"] == "missing_hggc_symbol"
    assert len(report_r0["dispatch_observations"]) == 3

    report_r1 = dict(report_r0, rank=1)
    merged = merge_rank_audit_reports([report_r0, report_r1])
    assert merged["rank_coverage_complete"] is True
    assert merged["ranks_merged"] == [0, 1]
    assert merged["graph_audit"]["total_steps"] == 6
    assert merged["graph_audit"]["graph_hits"] == 4
    assert merged["bypassed_optimizations"][0]["calls"] == 6
    assert merged["bypassed_optimizations"][0]["ranks"] == [0, 1]

    # Verify fail-open IO error path
    bad_res = load_policy_file(tmp_path / "does_not_exist.json", fail_open_on_io_error=True)
    assert bad_res.applied is False
    assert "policy_read_error" in bad_res.fallback_reason


def test_instantiate_step_runner_forwards_runtime_config_to_sm120(monkeypatch, tmp_path: Path):
    import xengine_worker.models as models_mod

    captured: dict[str, object] = {}

    class _FakeSm120Runner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(models_mod, "__getattr__", lambda _name: _FakeSm120Runner)
    cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_BACKEND": "sm120",
            "XENGINE_EXEC_AUDIT_PATH": str(tmp_path / "sm120_audit.json"),
        }
    )
    models_mod.instantiate_step_runner(
        model_type="deepseek_v41",
        model_dir=tmp_path,
        rank=0,
        bridge=object(),
        dist_init_file=str(tmp_path / "dist"),
        allreduce_name="test_ar",
        allreduce_blocks=16,
        allreduce_threads=256,
        num_kv_pages=64,
        runtime_config=cfg,
    )
    assert captured["runtime_config"] is cfg


def test_sm120_runners_wire_exec_auditor_lifecycle_and_routes():
    import ast

    models_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    for filename in ("deepseek_v41_sm120.py", "qwen35_moe.py"):
        src = (models_dir / filename).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=filename)
        assert "ExecutionPathAuditor" in src, f"{filename} must initialize ExecutionPathAuditor"
        assert "record_graph_step(" in src, f"{filename} must record graph/eager steps"
        assert "record_collective(" in src, f"{filename} must record collective transport"
        assert "_register_static_audit_routes" in src, f"{filename} must register static routes"
        assert "exec_auditor.flush_json()" in src, f"{filename} must flush audit JSON on close()"
        init_fns = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        ]
        assert any(
            any(arg.arg == "runtime_config" for arg in fn.args.kwonlyargs)
            for fn in init_fns
        ), f"{filename} StepRunner.__init__ must accept keyword-only runtime_config"
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr
                in ("effective_shm_max_ar_numel", "effective_shm_max_ag_numel")
            ):
                bad_kws = [kw.arg for kw in node.keywords if kw.arg != "default_numel"]
                assert not bad_kws, (
                    f"{filename}:{node.lineno} passes invalid kwargs {bad_kws} to {node.func.attr}"
                )
                assert len(node.args) + len(node.keywords) == 1, (
                    f"{filename}:{node.lineno} must pass default_numel to {node.func.attr}"
                )


def test_disabled_exec_auditor_short_circuits_without_allocating_records():
    auditor = ExecutionPathAuditor(out_path="", rank=0, world_size=1)
    assert auditor.enabled is False
    auditor.record_route("gemm", "auto", "cutlass", phase="decode", bucket=8)
    auditor.record_graph_step(phase="decode", num_tokens=1, bucket=1, used_graph=True)
    auditor.record_collective(
        "allreduce", algo_configured="auto", algo_executed="pxb", payload_bytes=4096
    )
    auditor.record_policy_resolution(
        "moe",
        phase="decode",
        regime="m1",
        rule_matched=True,
        resolved_backend="b12x",
        default_backend="triton",
        executed_backend="b12x",
    )
    report = auditor.build_report()
    assert report["kernel_routes"] == []
    assert report["collective_routes"] == []
    assert report["policy_resolutions"] == []
    assert report["graph_audit"]["total_steps"] == 0
    assert report["graph_audit"]["graph_hits"] == 0
    assert report["graph_audit"]["eager_fallbacks"] == 0
