# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from xengine_worker.env_config import (
    DEFAULT_MIN_PXB_BI_GBPS,
    WorkerRuntimeConfig,
    parse_pxb_bfp_mode,
    parse_qwen_fused_gdn_enabled,
    parse_qwen_gdn_decode_mode,
)


@pytest.mark.parametrize("value,enabled", [(" ON ", True), ("0", False), ("", False)])
def test_qwen4_stable_bfp_rows(value: str, enabled: bool) -> None:
    cfg = WorkerRuntimeConfig.from_env({"XENGINE_QWEN4_STABLE_BFP_ROWS": value})
    assert cfg.qwen4_stable_bfp_rows is enabled
    assert cfg.shm_pxb_bfp_mode == 1
    assert f"qwen4_stable_bfp_rows={int(enabled)} " in cfg.format_log_line()


def test_worker_runtime_config_defaults_and_summary() -> None:
    cfg = WorkerRuntimeConfig.from_env({})
    assert cfg.qwen4_stable_bfp_rows is False
    assert cfg.spec_method == "none"
    assert cfg.num_spec_tokens == 0
    assert cfg.max_model_len == 32768
    assert cfg.num_recurrent_checkpoints == 0
    assert cfg.disable_verify_graphs is False
    assert cfg.disable_draft_graphs is False
    assert cfg.p2p_mode == "auto"
    assert cfg.p2p_min_pxb_bi_gbps == DEFAULT_MIN_PXB_BI_GBPS
    assert cfg.shm_enable_pxb_p2p is True
    assert cfg.shm_pxb_bfp_mode == 1
    assert cfg.effective_shm_max_ar_numel(1234) == 1234
    assert cfg.effective_shm_max_ag_numel(5678) == 5678
    assert cfg.enable_b12x is True
    assert cfg.explicit_enable_b12x is False
    assert cfg.require_b12x is False
    assert cfg.require_sm120_exp is False
    assert cfg.enable_sm120_dsa_decode is True
    assert cfg.enable_sm120_candidate_mqa is True
    assert cfg.enable_sm12x_mega_gate is True
    assert cfg.mega_gate_min_tokens == 1
    assert cfg.mega_gate_enable_pdl is False
    assert cfg.enable_sm120_mhc_overlap is True
    assert cfg.enable_sm120_fuse_mhc_ar is True
    assert cfg.b12x_compat_dir == ""
    assert cfg.b12x_cache_dir is None
    assert cfg.b12x_autotune is True
    assert cfg.qwen_enable_fused_gdn is True
    assert cfg.qwen_gdn_decode_mode == "auto"
    assert cfg.enable_driver_batch_memcpy is True
    assert cfg.enable_vmm_peer_arena is False
    assert cfg.kv_dram_codec == "none"
    assert cfg.nvfp4_act_mode == "a4"
    assert cfg.prefill_runahead_depth == 2
    assert cfg.swa_kv_pages == 0

    line = cfg.format_log_line()
    assert line.startswith("xengine_worker_config ")
    assert "spec=none:0" in line
    assert "pxb_bfp=1" in line
    assert "mhc_overlap=1(fuse_ar=1)" in line
    assert "shm_max_ar=auto" in line
    assert "prefill_runahead=2" in line
    assert "driver_batch_memcpy=1" in line
    assert "kv_codec=none" in line
    assert "vmm_arena=0" in line
    assert "nvfp4_act=a4" in line


def test_worker_runtime_config_overrides_and_helpers() -> None:
    env = {
        "XENGINE_SPEC_METHOD": "dspark",
        "XENGINE_NUM_SPEC_TOKENS": "3",
        "XENGINE_MAX_SPEC_BATCH_SIZE": "2",
        "XENGINE_MAX_MODEL_LEN": "16384",
        "XENGINE_NUM_RECURRENT_CHECKPOINTS": "64",
        "XENGINE_DISABLE_VERIFY_GRAPHS": "1",
        "XENGINE_DISABLE_DRAFT_GRAPHS": "true",
        "XENGINE_P2P_MODE": "OFF",
        "XENGINE_P2P_MIN_PXB_BI_GBPS": "55.5",
        "XENGINE_SHM_ENABLE_PXB_P2P": "0",
        "XENGINE_SHM_ENABLE_PXB_BFP": "2",
        "XENGINE_SHM_MAX_AR_NUMEL": "65536",
        "XENGINE_SHM_MAX_AG_NUMEL": "131072",
        "XENGINE_ENABLE_B12X": "off",
        "XENGINE_REQUIRE_B12X": "1",
        "XENGINE_REQUIRE_SM120_EXP": "1",
        "XENGINE_ENABLE_SM120_DSA_DECODE": "false",
        "XENGINE_ENABLE_SM120_CANDIDATE_MQA": "0",
        "XENGINE_ENABLE_SM12X_MEGA_GATE": "no",
        "XENGINE_MEGA_GATE_MIN_TOKENS": "8",
        "XENGINE_MEGA_GATE_ENABLE_PDL": "1",
        "XENGINE_ENABLE_SM120_MHC_OVERLAP": "0",
        "XENGINE_ENABLE_SM120_FUSE_MHC_AR": "0",
        "XENGINE_B12X_COMPAT_DIR": " /opt/b12x ",
        "XENGINE_B12X_CACHE_DIR": " /tmp/b12x_cache ",
        "XENGINE_B12X_AUTOTUNE": "0",
        "XENGINE_QWEN_ENABLE_FUSED_GDN": "0",
        "XENGINE_QWEN_GDN_DECODE_MODE": "cluster2",
        "XENGINE_ENABLE_DRIVER_BATCH_MEMCPY": "0",
        "XENGINE_ENABLE_VMM_PEER_ARENA": "1",
        "XENGINE_KV_DRAM_CODEC": "rans_gpu",
        "XENGINE_NVFP4_ACT_MODE": "A8",
        "XENGINE_PREFILL_RUNAHEAD_DEPTH": "4",
        "XENGINE_SWA_KV_PAGES": "2048",
    }
    cfg = WorkerRuntimeConfig.from_env(env)
    assert cfg.spec_method == "dspark"
    assert cfg.num_spec_tokens == 3
    assert cfg.max_spec_batch_size == 2
    assert cfg.max_model_len == 16384
    assert cfg.num_recurrent_checkpoints == 64
    assert cfg.disable_verify_graphs is True
    assert cfg.disable_draft_graphs is True
    assert cfg.p2p_mode == "off"
    assert cfg.p2p_min_pxb_bi_gbps == 55.5
    assert cfg.shm_enable_pxb_p2p is False
    assert cfg.shm_pxb_bfp_mode == 2
    assert parse_pxb_bfp_mode({"XENGINE_SHM_ENABLE_PXB_BFP": "false"}) == 0
    assert parse_pxb_bfp_mode({"XENGINE_SHM_ENABLE_PXB_BFP": "true"}) == 1
    assert cfg.effective_shm_max_ar_numel(1234) == 65536
    assert cfg.effective_shm_max_ag_numel(5678) == 131072
    assert cfg.enable_b12x is False
    assert cfg.explicit_enable_b12x is True
    assert cfg.require_b12x is True
    assert cfg.require_sm120_exp is True
    assert cfg.enable_sm120_dsa_decode is False
    assert cfg.enable_sm120_candidate_mqa is False
    assert cfg.enable_sm12x_mega_gate is False
    assert cfg.mega_gate_min_tokens == 8
    assert cfg.mega_gate_enable_pdl is True
    assert cfg.enable_sm120_mhc_overlap is False
    assert cfg.enable_sm120_fuse_mhc_ar is False
    assert cfg.b12x_compat_dir == "/opt/b12x"
    assert cfg.b12x_cache_dir == "/tmp/b12x_cache"
    assert cfg.b12x_autotune is False
    assert parse_qwen_fused_gdn_enabled(env) is False
    assert parse_qwen_gdn_decode_mode(env) == "cluster2"
    assert cfg.enable_driver_batch_memcpy is False
    assert cfg.enable_vmm_peer_arena is True
    assert cfg.kv_dram_codec == "rans_gpu"
    assert cfg.nvfp4_act_mode == "a8"
    assert cfg.prefill_runahead_depth == 4
    assert cfg.swa_kv_pages == 2048
    assert cfg.prefill_tbo_min_tokens == 6144
    assert cfg.prefill_tbo_min_ctx == 0
    assert cfg.prefill_tbo_ar_blocks == 24

    tbo_cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_PREFILL_TBO_MIN_TOKENS": "0",
            "XENGINE_PREFILL_TBO_MIN_CTX": "65536",
            "XENGINE_PREFILL_TBO_AR_BLOCKS": "16",
            "XENGINE_PIPELINE_PARALLEL_SIZE": "2",
            "XENGINE_PP_PREFILL_MICROBATCHES": "32",
            "XENGINE_PP_ENGRAM_GPU_LAYERS": "1",
        }
    )
    assert tbo_cfg.prefill_tbo_min_tokens == 0
    assert tbo_cfg.prefill_tbo_min_ctx == 65536
    assert tbo_cfg.prefill_tbo_ar_blocks == 16
    assert tbo_cfg.pipeline_parallel_size == 2
    assert tbo_cfg.pp_prefill_microbatches == 32
    assert tbo_cfg.pp_engram_gpu_layers == 1


def test_worker_runtime_config_sail_policy_and_env_precedence(tmp_path) -> None:
    policy_file = tmp_path / "approved-sail-policy.json"
    policy_file.write_text(
        '{"ar_blocks": 16, "ar_threads": 128, "moe_gemv_max_rows": 64, '
        '"moe_prefill_backend": "dequant_acblas", '
        '"sparse_attn_backend": "hggc_tp8", '
        '"qkv_fusion_mode": "fused_qkv_epilogue", '
        '"engram_indexer_backend": "fused_hggc", '
        '"lm_head_dtype": "bf16"}',
        encoding="utf-8",
    )
    cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_BACKEND": "sail",
            "XENGINE_SAIL_POLICY_PATH": str(policy_file),
            "XENGINE_SAIL_AR_BLOCKS": "24",
        }
    )
    assert cfg.backend == "sail"
    assert cfg.sail_ar_blocks == 24
    assert cfg.sail_ar_threads == 128
    assert cfg.sail_moe_gemv_max_rows == 64
    assert cfg.sail_moe_prefill_backend == "dequant_acblas"
    assert cfg.sail_sparse_attn_backend == "hggc_tp8"
    assert cfg.sail_mhc_split_k == 1
    assert cfg.sail_mhc_fused_max_rows == 16
    assert cfg.sail_qkv_fusion_mode == "fused_qkv_epilogue"
    assert cfg.sail_engram_indexer_backend == "fused_hggc"
    assert cfg.sail_lm_head_dtype == "bf16"
    assert (
        "sail=sail(ar=24x128,os=131072,pccl=67108864,moe_gemv<=64@256,"
        "bm=32w4:dequant_acblas,attn=hggc_tp8,mhc=1r16,"
        "qkv=fused_qkv_epilogue,ei=fused_hggc,head=bf16)" in cfg.format_log_line()
    )
    assert "sail_v4=(fmp=0,rtr=fp32,mhc_bk=legacy_2pass)" in cfg.format_log_line()
    assert "sail_v5=(lcg=0,ar_algo=flat)" in cfg.format_log_line()


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({"XENGINE_SPEC_METHOD": "medusa"}, "XENGINE_SPEC_METHOD"),
        ({"XENGINE_PREFILL_RUNAHEAD_DEPTH": "-1"}, "XENGINE_PREFILL_RUNAHEAD_DEPTH"),
        ({"XENGINE_SPEC_METHOD": "ngram", "XENGINE_NUM_SPEC_TOKENS": "0"}, "1..=7"),
        ({"XENGINE_SPEC_METHOD": "mtp", "XENGINE_NUM_SPEC_TOKENS": "8"}, "1..=7"),
        ({"XENGINE_MAX_SPEC_BATCH_SIZE": "-1"}, "XENGINE_MAX_SPEC_BATCH_SIZE"),
        ({"XENGINE_MAX_MODEL_LEN": "0"}, "XENGINE_MAX_MODEL_LEN"),
        ({"XENGINE_NUM_RECURRENT_CHECKPOINTS": "256"}, "XENGINE_NUM_RECURRENT_CHECKPOINTS"),
        ({"XENGINE_P2P_MODE": "bogus"}, "XENGINE_P2P_MODE"),
        ({"XENGINE_P2P_MIN_PXB_BI_GBPS": "-1.0"}, "XENGINE_P2P_MIN_PXB_BI_GBPS"),
        ({"XENGINE_QWEN4_STABLE_BFP_ROWS": "2"}, "XENGINE_QWEN4_STABLE_BFP_ROWS"),
        ({"XENGINE_SHM_ENABLE_PXB_BFP": "3"}, "XENGINE_SHM_ENABLE_PXB_BFP"),
        ({"XENGINE_SHM_ENABLE_PXB_BFP": "bogus"}, "XENGINE_SHM_ENABLE_PXB_BFP"),
        ({"XENGINE_SHM_MAX_AR_NUMEL": "-4"}, "XENGINE_SHM_MAX_AR_NUMEL"),
        ({"XENGINE_QWEN_GDN_DECODE_MODE": "invalid_mode"}, "XENGINE_QWEN_GDN_DECODE_MODE"),
        ({"XENGINE_SWA_KV_PAGES": "-1"}, "XENGINE_SWA_KV_PAGES"),
        ({"XENGINE_PREFILL_TBO_MIN_TOKENS": "-1"}, "XENGINE_PREFILL_TBO_MIN_TOKENS"),
        ({"XENGINE_PREFILL_TBO_MIN_CTX": "-1"}, "XENGINE_PREFILL_TBO_MIN_CTX"),
        ({"XENGINE_PREFILL_TBO_AR_BLOCKS": "0"}, "XENGINE_PREFILL_TBO_AR_BLOCKS"),
        ({"XENGINE_PREFILL_TBO_AR_BLOCKS": "65"}, "XENGINE_PREFILL_TBO_AR_BLOCKS"),
        ({"XENGINE_PIPELINE_PARALLEL_SIZE": "0"}, "XENGINE_PIPELINE_PARALLEL_SIZE"),
        ({"XENGINE_PIPELINE_PARALLEL_SIZE": "3"}, "XENGINE_PIPELINE_PARALLEL_SIZE"),
        ({"XENGINE_PP_PREFILL_MICROBATCHES": "0"}, "XENGINE_PP_PREFILL_MICROBATCHES"),
        ({"XENGINE_PP_ENGRAM_GPU_LAYERS": "-1"}, "XENGINE_PP_ENGRAM_GPU_LAYERS"),
        ({"XENGINE_KV_DRAM_CODEC": "snappy"}, "XENGINE_KV_DRAM_CODEC"),
        ({"XENGINE_NVFP4_ACT_MODE": "a16"}, "XENGINE_NVFP4_ACT_MODE"),
        ({"XENGINE_EP_PLACEMENT_SCOPE": "rack"}, "XENGINE_EP_PLACEMENT_SCOPE"),
        ({"XENGINE_EP_ACTIVE_EXTRA_REPLICAS": "-1"}, "XENGINE_EP_ACTIVE_EXTRA_REPLICAS"),
    ],
)
def test_worker_runtime_config_rejects_invalid_values(env: dict[str, str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        WorkerRuntimeConfig.from_env(env)


def test_export_nebula_bundle_sail_and_sm120(tmp_path) -> None:
    import importlib.util
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "export_nebula_bundle.py"
    spec = importlib.util.spec_from_file_location("export_nebula_bundle", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sail_policy = repo_root / "docs" / "benchmarks" / "sail_zw810e_dsv41_approved_policy.json"
    out_sail = tmp_path / "sail_bundle"
    written = mod.export_bundle(
        backend="sail",
        image="xengine:sail-zw810e-gen3",
        model_uid="deepseek-v4.1-flash",
        model_dir="/model/DeepSeek-V4.1-Flash",
        output_dir=out_sail,
        policy_path=sail_policy,
        world_size=8,
        speculative_method="dspark",
        num_speculative_tokens=5,
    )
    assert written["policy_env"].is_file()
    assert written["nebula_deployment"].is_file()
    assert written["docker_build"].is_file()

    deployment = json.loads(written["nebula_deployment"].read_text(encoding="utf-8"))
    assert deployment["engine_type"] == "xengine"
    assert deployment["docker_image"] == "xengine:sail-zw810e-gen3"
    assert deployment["env"]["XENGINE_BACKEND"] == "sail"
    assert deployment["env"]["XENGINE_SAIL_AR_BLOCKS"] == "64"
    assert "--speculative-method" in deployment["extra_args"]
    assert "dspark" in deployment["extra_args"]

    # Reject unknown SAIL policy keys
    bad_policy = tmp_path / "bad.json"
    bad_policy.write_text(json.dumps({"not_a_sail_key": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown SAIL policy keys"):
        mod.export_bundle(
            backend="sail",
            image="xengine:bad",
            model_uid="m",
            model_dir="/model/m",
            output_dir=tmp_path / "bad_out",
            policy_path=bad_policy,
        )

    # Verify Dockerfiles expose Nebula-compatible entrypoint and worker root
    for name in ("Dockerfile.sm120", "Dockerfile.sail"):
        text = (repo_root / "deploy" / "docker" / name).read_text(encoding="utf-8")
        assert 'ENTRYPOINT ["xe-server"]' in text
        assert "XENGINE_WORKER_ROOT=/opt/xengine/worker" in text


def test_sail_runtime_config_single_source_of_truth() -> None:
    from xengine_worker.sail_config import SailRuntimeConfig

    env = {
        "XENGINE_BACKEND": "sail",
        "XENGINE_SAIL_AR_BLOCKS": "64",
        "XENGINE_SAIL_AR_FUSE_MHC_POST": "1",
        "XENGINE_SAIL_MOE_ROUTER_MODE": "ozaki_fast_fp4",
        "XENGINE_SAIL_MOE_PREFILL_BACKEND": "dequant_acblas_exact",
        "XENGINE_SAIL_ENGRAM_INDEXER_BACKEND": "fused_hggc_ozaki_tc",
        "XENGINE_SAIL_MHC_BACKEND": "vec_1pass_ozaki",
        "XENGINE_SAIL_LONGCTX_GRAPHS": "1",
        "XENGINE_SAIL_AR_ALGO": "ring4_icn",
        "XENGINE_SAIL_GDN_STATE_DTYPE": "bf16",
        "XENGINE_QWEN4_PLE_OFFLOAD": "1",
    }
    cfg = WorkerRuntimeConfig.from_env(env)
    assert cfg.sail == SailRuntimeConfig.from_env(env)
    assert cfg.sail_moe_prefill_backend == "dequant_acblas_exact"
    assert cfg.sail_engram_indexer_backend == "fused_hggc_ozaki_tc"
    assert cfg.sail_longctx_graphs == 1
    assert cfg.sail_ar_algo == "ring4_icn"
    assert cfg.sail_gdn_state_dtype == "bf16"
    assert cfg.qwen4_ple_offload == "on"
    assert "sail_v5=(lcg=1,ar_algo=ring4_icn)" in cfg.format_log_line()
    assert "gdn_dt=bf16" in cfg.format_log_line()
    policy_map = SailRuntimeConfig.policy_env_map()
    assert policy_map["ar_blocks"] == "XENGINE_SAIL_AR_BLOCKS"
    assert policy_map["ar_fuse_mhc_post"] == "XENGINE_SAIL_AR_FUSE_MHC_POST"
    assert policy_map["moe_router_mode"] == "XENGINE_SAIL_MOE_ROUTER_MODE"
    assert policy_map["mhc_backend"] == "XENGINE_SAIL_MHC_BACKEND"
    assert policy_map["longctx_graphs"] == "XENGINE_SAIL_LONGCTX_GRAPHS"
    assert policy_map["gdn_state_dtype"] == "XENGINE_SAIL_GDN_STATE_DTYPE"
    assert "policy_path" not in policy_map
    assert "observe_path" not in policy_map


def test_sail_cuda_kernel_sources_assemble_cleanly() -> None:
    from pathlib import Path

    kernels_dir = (
        Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_sail" / "csrc" / "kernels"
    )
    expected_files = (
        "00_common.cuh",
        "10_icn_collectives.cu",
        "20_norm_mhc_rope.cu",
        "30_moe_engram_attn.cu",
        "40_gen4_ozaki_dspark.cu",
        "50_launchers.cu",
    )
    combined = "\n".join((kernels_dir / f).read_text(encoding="utf-8") for f in expected_files)
    assert "__global__ void icn_allreduce_bf16_kernel(" in combined
    assert "__global__ void mxfp4_moe_gemv_gate_up_fast_kernel(" in combined
    assert "__global__ void dspark_sail_verify_prep_kernel(" in combined
    assert "__global__ void indexer_candidate_blocks_kernel(" in combined
    assert "__global__ void indexer_longctx_topk512_slots_kernel(" in combined
    assert "void launch_icn_allreduce_bf16_cuda(" in combined
    assert "void launch_indexer_candidate_blocks_cuda(" in combined
    assert "void launch_indexer_longctx_topk512_slots_cuda(" in combined


def test_sm120_runtime_config_nebula_export_and_runner_dispatch(tmp_path) -> None:
    import importlib.util
    import json
    from pathlib import Path

    from xengine_worker.models import resolve_step_runner_spec
    from xengine_worker.sm120_config import Sm120RuntimeConfig

    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "export_nebula_bundle.py"
    spec = importlib.util.spec_from_file_location("export_nebula_bundle", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sm120_json = tmp_path / "sm120_policy.json"
    sm120_json.write_text(
        json.dumps(
            {
                "version": 1,
                "mega_gate_min_tokens": 16,
                "qwen_gdn_decode_mode": "cluster2",
                "sm120_fp8_fmha_score_recycling": 1,
            }
        ),
        encoding="utf-8",
    )
    cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_BACKEND": "cuda",
            "XENGINE_SM120_POLICY_PATH": str(sm120_json),
            "XENGINE_MEGA_GATE_MIN_TOKENS": "8",
        }
    )
    assert cfg.backend == "cuda"
    assert cfg.is_sail_backend((12, 0)) is False
    assert cfg.sm120 == Sm120RuntimeConfig.from_env(
        {
            "XENGINE_SM120_POLICY_PATH": str(sm120_json),
            "XENGINE_MEGA_GATE_MIN_TOKENS": "8",
        }
    )
    assert cfg.sm120.mega_gate_min_tokens == 8
    assert cfg.sm120.qwen_gdn_decode_mode == "cluster2"
    assert cfg.sm120.fp8_fmha_score_recycling is True

    written_sm120 = mod.export_bundle(
        backend="sm120",
        image="xengine:sm120-6000d",
        model_uid="deepseek-v4.1-flash",
        model_dir="/models/DeepSeek-V4.1-Flash",
        output_dir=tmp_path / "sm120_bundle",
        policy_path=sm120_json,
    )
    sm120_dep = json.loads(written_sm120["nebula_deployment"].read_text(encoding="utf-8"))
    assert sm120_dep["env"]["XENGINE_BACKEND"] == "sm120"
    assert sm120_dep["env"]["XENGINE_MEGA_GATE_MIN_TOKENS"] == "16"
    assert sm120_dep["env"]["PRIMS_FMHA_ENABLE_CROSS_TILE_SCORE_RECYCLING"] == "1"

    bad_sm120 = tmp_path / "bad_sm120.json"
    bad_sm120.write_text(json.dumps({"not_an_sm120_key": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown SM120 policy keys"):
        mod.export_bundle(
            backend="sm120",
            image="xengine:bad",
            model_uid="m",
            model_dir="/model/m",
            output_dir=tmp_path / "bad_sm120_out",
            policy_path=bad_sm120,
        )

    lossy_sm120 = tmp_path / "lossy_sm120.json"
    lossy_sm120.write_text(
        json.dumps({"precision_track": "calibrated_lossy", "sm120_nvfp4_attention_enabled": True}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="calibrated_lossy"):
        mod.export_bundle(
            backend="sm120",
            image="xengine:lossy",
            model_uid="m",
            model_dir="/model/m",
            output_dir=tmp_path / "lossy_rejected",
            policy_path=lossy_sm120,
        )
    mod.export_bundle(
        backend="sm120",
        image="xengine:lossy",
        model_uid="m",
        model_dir="/model/m",
        output_dir=tmp_path / "lossy_allowed",
        policy_path=lossy_sm120,
        allow_calibrated_lossy=True,
    )

    assert resolve_step_runner_spec("deepseek_v41", cfg) == (
        "sm120",
        "DeepSeekV41Sm120StepRunner",
    )
    assert resolve_step_runner_spec("qwen35_moe", cfg) == ("sm120", "Qwen35MoeStepRunner")
    sail_cfg = WorkerRuntimeConfig.from_env({"XENGINE_BACKEND": "sail"})
    assert resolve_step_runner_spec("deepseek_v41", sail_cfg) == (
        "sail",
        "DeepSeekV41SailStepRunner",
    )
    with pytest.raises(RuntimeError, match="SAIL backend does not support"):
        resolve_step_runner_spec("qwen35_moe", sail_cfg)


def test_ascend_runtime_config_roundtrip_all_fields() -> None:
    """Every AscendRuntimeConfig field must survive WorkerRuntimeConfig.from_env().ascend."""
    import dataclasses

    from xengine_worker.ascend_config import AscendRuntimeConfig

    non_default_env = {
        "XENGINE_BACKEND": "ascend",
        "XENGINE_ASCEND_ENABLE_NPUGRAPH": "0",
        "XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE": "HOST",
        "XENGINE_ASCEND_SPARSE_ATTN_BACKEND": "eager_bf16",
        "XENGINE_ASCEND_MOE_BACKEND": "grouped_matmul",
        "XENGINE_ASCEND_USE_NZ_WEIGHTS": "0",
        "XENGINE_ASCEND_W8A8_ATTN": "1",
        "XENGINE_ASCEND_ENABLE_ASCENDC_OPS": "0",
        "XENGINE_ASCEND_MIX_MLA": "0",
        "XENGINE_ASCEND_MIX_SPARSE_PREFILL": "0",
        "XENGINE_ASCEND_INDEXER_TOPK": "0",
        "XENGINE_ASCEND_DP_ATTN": "0",
        "XENGINE_ASCEND_DP_SIZE": "4",
        "XENGINE_ASCEND_MEGA_MOE": "0",
        "XENGINE_ASCEND_MEGA_W4A8": "0",
        "XENGINE_ASCEND_MEGA_SHARED_FUSION": "0",
        "XENGINE_ASCEND_MXFP8_DENSE": "0",
        "XENGINE_ASCEND_MXFP4_GMM": "0",
        "XENGINE_ASCEND_EP8_SP_MOE": "0",
        "XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS": "64",
        "XENGINE_ASCEND_KV_FP8": "1",
        "XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD": "1",
        "XENGINE_ASCEND_AUX_AIV_CAP": "32",
        "XENGINE_ASCEND_CUBE_MOE": "1",
        "XENGINE_ASCEND_W4A8_MOE": "1",
        "XENGINE_ASCEND_EP_SIZE": "8",
        "XENGINE_ASCEND_FLASH_HOT_PAGES": "64",
        "XENGINE_ASCEND_ALLOW_SYNTHETIC_WEIGHTS": "1",
        "XENGINE_ASCEND_OBSERVE_PATH": "/tmp/obs_test.json",
        "XENGINE_ASCEND_GRAPH_TIERS": "512,4096",
        "XENGINE_ASCEND_NO_ACLNN": "1",
        "XENGINE_ASCEND_DISABLE_FIA": "1",
        "XENGINE_ASCEND_AOT_OPS_LIB": "/opt/xengine/libxengine_ascend_ops.so",
        "XENGINE_ASCEND_P2P_BOOTSTRAP": "file",
        "XENGINE_SCHEDULER_ATTENTION_DP_WIDTH": "2",
    }
    defaults = AscendRuntimeConfig()
    direct = AscendRuntimeConfig.from_env(non_default_env)
    via_worker = WorkerRuntimeConfig.from_env(non_default_env).ascend

    # Guard against future fields added to AscendRuntimeConfig without updating this test
    for f in dataclasses.fields(AscendRuntimeConfig):
        assert getattr(direct, f.name) != getattr(defaults, f.name), (
            f"AscendRuntimeConfig.{f.name} is still at its default in non_default_env; "
            "add an override so WorkerRuntimeConfig.ascend forwarding is verified."
        )
    assert via_worker == direct


def test_ascend_runtime_config_thin_aot_knobs() -> None:
    from xengine_worker.ascend_config import AscendRuntimeConfig

    default_cfg = WorkerRuntimeConfig.from_env({}).ascend
    assert default_cfg == AscendRuntimeConfig.from_env({})
    assert default_cfg.no_aclnn is False
    assert default_cfg.aot_ops_lib == ""
    assert default_cfg.p2p_bootstrap_mode == "auto"

    env = {
        "XENGINE_ASCEND_NO_ACLNN": "1",
        "XENGINE_ASCEND_AOT_OPS_LIB": " /opt/xengine/libxengine_ascend_ops.so ",
        "XENGINE_ASCEND_P2P_BOOTSTRAP": "FILE",
        "XENGINE_ASCEND_W8A8_ATTN": "1",
        "XENGINE_ASCEND_MIX_MLA": "0",
        "XENGINE_ASCEND_MIX_SPARSE_PREFILL": "0",
    }
    custom_cfg = WorkerRuntimeConfig.from_env(env).ascend
    assert custom_cfg == AscendRuntimeConfig.from_env(env)
    assert custom_cfg.no_aclnn is True
    assert custom_cfg.aot_ops_lib == "/opt/xengine/libxengine_ascend_ops.so"
    assert custom_cfg.p2p_bootstrap_mode == "file"
    frag = custom_cfg.format_log_fragment()
    assert "ascend_no_aclnn=1" in frag
    assert "ascend_p2p_boot=file" in frag

    with pytest.raises(ValueError, match="XENGINE_ASCEND_P2P_BOOTSTRAP"):
        WorkerRuntimeConfig.from_env({"XENGINE_ASCEND_P2P_BOOTSTRAP": "invalid"})


def test_sail_allreduce_grid_precedence_logging_and_runner_ratchet(tmp_path) -> None:
    """Guard Issue #200: SAIL runners & logs must agree on AR grid across policy, env, and CLI."""
    import argparse
    import json
    from pathlib import Path

    from xengine_worker.env_config import resolve_sail_allreduce_grid
    from xengine_worker.runtime_loop import _apply_sail_ar_cli_overrides

    # 1. Policy JSON sets 64x512; default (non-explicit) CLI 8x256 must NOT override it.
    policy_file = tmp_path / "sail_policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "schema_version": "xengine.policy.v1",
                "policy_id": "test-sail-ar-64x512",
                "target_backend": "sail",
                "fingerprint": {
                    "model": "",
                    "precision": "",
                    "device": "",
                    "topology": {},
                    "runtime": {},
                    "source_fingerprint": "",
                },
                "policy": {"ar_blocks": 64, "ar_threads": 512, "ar_algo": "ring4_icn"},
            }
        ),
        encoding="utf-8",
    )
    cfg_policy = WorkerRuntimeConfig.from_env(
        {"XENGINE_BACKEND": "sail", "XENGINE_SAIL_POLICY_PATH": str(policy_file)}
    )
    assert cfg_policy.sail_policy_load_result is not None
    assert cfg_policy.sail_policy_load_result.applied is True
    args_default = argparse.Namespace(
        allreduce_blocks=8,
        allreduce_threads=256,
        allreduce_blocks_explicit=False,
        allreduce_threads_explicit=False,
    )
    eff_policy = _apply_sail_ar_cli_overrides(cfg_policy, args_default, is_sail=True)
    assert resolve_sail_allreduce_grid(eff_policy, allreduce_blocks=8, allreduce_threads=256) == (
        64,
        512,
    )
    assert "sail=sail(ar=64x512," in eff_policy.format_log_line()

    # 2. Env XENGINE_SAIL_AR_BLOCKS=64 / THREADS=512 with non-explicit CLI 8x256 stays 64x512.
    cfg_env = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_BACKEND": "sail",
            "XENGINE_SAIL_AR_BLOCKS": "64",
            "XENGINE_SAIL_AR_THREADS": "512",
        }
    )
    eff_env = _apply_sail_ar_cli_overrides(cfg_env, args_default, is_sail=True)
    assert resolve_sail_allreduce_grid(eff_env, allreduce_blocks=8, allreduce_threads=256) == (
        64,
        512,
    )
    assert "sail=sail(ar=64x512," in eff_env.format_log_line()

    # 3. Explicit CLI --allreduce-blocks 8 --allreduce-threads 256 overrides env/policy 64x512
    #    AND updates the logged ar=BxT fragment to match what PpuIcnCollectives launches.
    args_explicit_both = argparse.Namespace(
        allreduce_blocks=8,
        allreduce_threads=256,
        allreduce_blocks_explicit=True,
        allreduce_threads_explicit=True,
    )
    eff_cli_both = _apply_sail_ar_cli_overrides(cfg_env, args_explicit_both, is_sail=True)
    assert resolve_sail_allreduce_grid(eff_cli_both, allreduce_blocks=8, allreduce_threads=256) == (
        8,
        256,
    )
    assert "sail=sail(ar=8x256," in eff_cli_both.format_log_line()

    # 4. Partial explicit CLI (--allreduce-blocks 16 only) overrides blocks while keeping threads=512.
    args_explicit_blocks = argparse.Namespace(
        allreduce_blocks=16,
        allreduce_threads=256,
        allreduce_blocks_explicit=True,
        allreduce_threads_explicit=False,
    )
    eff_cli_blocks = _apply_sail_ar_cli_overrides(cfg_env, args_explicit_blocks, is_sail=True)
    assert resolve_sail_allreduce_grid(
        eff_cli_blocks, allreduce_blocks=16, allreduce_threads=256
    ) == (16, 512)
    assert "sail=sail(ar=16x512," in eff_cli_blocks.format_log_line()

    # 5. Invalid explicit SAIL grid fails fast; non-SAIL backend is unaffected by SAIL bounds.
    args_invalid = argparse.Namespace(
        allreduce_blocks=128,
        allreduce_threads=256,
        allreduce_blocks_explicit=True,
        allreduce_threads_explicit=False,
    )
    with pytest.raises(ValueError, match="sail_ar_blocks must be in 1..=64"):
        _apply_sail_ar_cli_overrides(cfg_env, args_invalid, is_sail=True)
    eff_sm120 = _apply_sail_ar_cli_overrides(cfg_env, args_invalid, is_sail=False)
    assert eff_sm120.sail_ar_blocks == 64

    # 6. Source ratchet: BOTH SAIL step runners must use resolve_sail_allreduce_grid
    #    and never fall back to `int(allreduce_blocks) if allreduce_blocks > 0`.
    models_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    for fname in ("qwen4_exp_sail.py", "deepseek_v41_sail.py"):
        src = (models_dir / fname).read_text(encoding="utf-8")
        assert "resolve_sail_allreduce_grid(" in src, (
            f"[SAIL-AR-GRID] {fname} must resolve PpuIcnCollectives grid via "
            "resolve_sail_allreduce_grid() so XENGINE_SAIL_AR_* and policy JSON are honored. "
            "Fix: replace raw allreduce_blocks/allreduce_threads logic with resolve_sail_allreduce_grid()."
        )
        assert "int(allreduce_blocks) if allreduce_blocks > 0" not in src


def test_disable_vision_env_flag_parsing() -> None:
    assert WorkerRuntimeConfig.from_env({}).disable_vision is False
    assert WorkerRuntimeConfig.from_env({"XENGINE_DISABLE_VISION": "1"}).disable_vision is True
    assert WorkerRuntimeConfig.from_env({"XENGINE_DISABLE_VISION": "true"}).disable_vision is True
    assert WorkerRuntimeConfig.from_env({"XENGINE_DISABLE_VISION": "0"}).disable_vision is False
    assert WorkerRuntimeConfig.from_env({"XENGINE_DISABLE_VISION": "off"}).disable_vision is False


def test_dsv41_host_expert_layers_opt_in() -> None:
    key = "XENGINE_DSV41_HOST_EXPERT_LAYERS"
    assert WorkerRuntimeConfig.from_env({}).dsv41_host_expert_layers == 0
    assert WorkerRuntimeConfig.from_env({key: "14"}).dsv41_host_expert_layers == 14
    with pytest.raises(ValueError, match=key):
        WorkerRuntimeConfig.from_env({key: "-1"})


def test_dsv41_stage_min_rows_opt_in() -> None:
    key = "XENGINE_DSV41_STAGE_MIN_ROWS"
    assert WorkerRuntimeConfig.from_env({}).dsv41_stage_min_rows == 0
    assert WorkerRuntimeConfig.from_env({key: "256"}).dsv41_stage_min_rows == 256
    with pytest.raises(ValueError, match=key):
        WorkerRuntimeConfig.from_env({key: "-1"})


def test_dsv41_host_embedding_is_opt_in() -> None:
    key = "XENGINE_DSV41_HOST_EMBEDDING"
    assert not WorkerRuntimeConfig.from_env({}).dsv41_host_embedding
    assert not WorkerRuntimeConfig.from_env({key: "0"}).dsv41_host_embedding
    assert WorkerRuntimeConfig.from_env({key: "1"}).dsv41_host_embedding
    for invalid in ("-1", "2", "maybe"):
        with pytest.raises(ValueError, match=key):
            WorkerRuntimeConfig.from_env({key: invalid})


def test_dsv41_sm120_long_graph_limit() -> None:
    key = "XENGINE_DSV41_SM120_GRAPH_MAX_LEN"
    assert WorkerRuntimeConfig.from_env({}).dsv41_sm120_graph_max_len == 32768
    for limit in (32768, 65536, 131072, 262144, 512000, 524288):
        assert WorkerRuntimeConfig.from_env({key: str(limit)}).dsv41_sm120_graph_max_len == limit
    for invalid in ("", "-1", "65537", "131071", "131073", "1048576", "auto"):
        with pytest.raises(ValueError, match=key):
            WorkerRuntimeConfig.from_env({key: invalid})


def test_dsv41_load_workers_opt_in() -> None:
    key = "XENGINE_DSV41_LOAD_WORKERS"
    assert WorkerRuntimeConfig.from_env({}).dsv41_load_workers == 0
    assert WorkerRuntimeConfig.from_env({key: "1"}).dsv41_load_workers == 1
    assert WorkerRuntimeConfig.from_env({key: "4"}).dsv41_load_workers == 4
    with pytest.raises(ValueError, match=key):
        WorkerRuntimeConfig.from_env({key: "-1"})


def test_dsv41_decode_cluster_limit_requires_deterministic_moe():
    key = "XENGINE_DSV41_DECODE_CLUSTERS"
    assert WorkerRuntimeConfig.from_env({}).dsv41_decode_clusters == 0
    for value in ("-1", "64"):
        with pytest.raises(ValueError, match=key):
            WorkerRuntimeConfig.from_env({key: value})
    cfg = WorkerRuntimeConfig.from_env({key: "64", "B12X_DYNAMIC_DETERMINISTIC_OUTPUT": "1"})
    assert cfg.dsv41_decode_clusters == 64


def test_decode_grid_restored_after_capture_failure():
    from xengine_worker.dsv41_capture import decode_cluster_limit

    cache = {(0, "dynamic"): 170, (1, "dynamic"): 32}
    original = cache.copy()
    with pytest.raises(RuntimeError, match="capture failed"):
        with decode_cluster_limit(cache, 0, 64):
            assert cache == {(0, "dynamic"): 64, (1, "dynamic"): 32}
            raise RuntimeError("capture failed")
    assert cache == original
    with decode_cluster_limit(cache, 1, 64):
        assert cache == original
    with pytest.raises(RuntimeError, match="warmed"):
        with decode_cluster_limit(cache, 2, 64):
            pytest.fail("unexpected cold capture")


def test_stable_prefill_requires_ordered_moe():
    key = "XENGINE_DSV41_STABLE_PREFILL"
    assert not WorkerRuntimeConfig.from_env({}).dsv41_stable_prefill
    for value in ("1", "2"):
        with pytest.raises(ValueError, match=key):
            WorkerRuntimeConfig.from_env({key: value})


def test_sm120_and_dcu_runtime_config_roundtrip_all_fields() -> None:
    """Every Sm120RuntimeConfig and DcuRuntimeConfig field must survive WorkerRuntimeConfig.from_env()."""
    env = {
        "XENGINE_QWEN_GDN_PREFILL_MODE": "triton_wy",
        "XENGINE_QWEN_GDN_STATE_DTYPE": "bf16",
        "XENGINE_SM120_ENABLE_CERTIFIED_LM_HEAD": "1",
        "XENGINE_SM120_ENABLE_TREE_GDN_WY": "1",
        "XENGINE_SM120_DSPARK_TREE_WIDTH": "4",
        "XENGINE_SM120_ENABLE_KEYED_SPEC_SAMPLING": "1",
        "XENGINE_DCU_MOE_W8A16": "1",
    }
    cfg = WorkerRuntimeConfig.from_env(env)
    # Zero per-access allocation: structured backend configs are stored directly.
    assert cfg.sm120 is cfg.sm120
    assert cfg.dcu is cfg.dcu
    assert cfg.sail is cfg.sail
    assert cfg.ascend is cfg.ascend

    assert cfg.sm120.qwen_gdn_prefill_mode == "triton_wy"
    assert cfg.qwen_gdn_prefill_mode == "triton_wy"
    assert cfg.sm120.qwen_gdn_state_dtype == "bf16"
    assert cfg.qwen_gdn_state_dtype == "bf16"
    assert cfg.sm120.enable_certified_lm_head is True
    assert cfg.enable_certified_lm_head is True
    assert cfg.sm120.enable_tree_gdn_wy is True
    assert cfg.enable_tree_gdn_wy is True
    assert cfg.sm120.dspark_tree_width == 4
    assert cfg.dspark_tree_width == 4
    assert cfg.sm120.enable_keyed_spec_sampling is True
    assert cfg.enable_keyed_spec_sampling is True
    assert cfg.dcu.moe_w8a16 is True
    assert cfg.dcu_moe_w8a16 is True


def test_parse_vision_cache_max_mib() -> None:
    from xengine_worker.env_config import (
        DEFAULT_VISION_CACHE_MAX_MIB,
        parse_vision_cache_max_mib,
    )

    assert parse_vision_cache_max_mib({}) == DEFAULT_VISION_CACHE_MAX_MIB
    assert parse_vision_cache_max_mib({"XENGINE_VISION_CACHE_MAX_MIB": ""}) == DEFAULT_VISION_CACHE_MAX_MIB
    assert parse_vision_cache_max_mib({"XENGINE_VISION_CACHE_MAX_MIB": "512"}) == 512
    assert parse_vision_cache_max_mib({"XENGINE_VISION_CACHE_MAX_MIB": "0"}) == 0
    assert parse_vision_cache_max_mib({"XENGINE_VISION_CACHE_MAX_MIB": "-8"}) == 0
    assert (
        parse_vision_cache_max_mib({"XENGINE_VISION_CACHE_MAX_MIB": "not_an_int"})
        == DEFAULT_VISION_CACHE_MAX_MIB
    )
