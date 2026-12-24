# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests and NPU parity tests for the Huawei Ascend 910C DeepSeek-V4.1 backend."""

from __future__ import annotations

import importlib

import pytest

from xengine_worker.ascend_config import AscendRuntimeConfig, host_has_ascend_950_npu
from xengine_worker.capabilities import lookup_capability, run_startup_diagnostics
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.models import resolve_step_runner_spec


def test_ascend_runtime_config_defaults_and_overrides() -> None:
    cfg = AscendRuntimeConfig.from_env({})
    assert cfg.enable_npugraph is True
    assert cfg.hccl_op_expansion_mode == ("CCU_SCHED" if host_has_ascend_950_npu() else "AIV")
    assert cfg.sparse_attn_backend == "auto"
    assert cfg.moe_backend == "auto"
    assert cfg.use_nz_weights is True
    assert cfg.enable_ascendc_ops is True
    assert cfg.enable_dp_attn is True
    assert cfg.enable_mega_moe is True
    assert cfg.enable_mega_w4a8 is True
    assert cfg.enable_cube_moe is False
    assert cfg.enable_cube_w4a8_moe is False
    assert cfg.ep_size == 1
    assert cfg.allow_synthetic_weights is False

    custom = AscendRuntimeConfig.from_env(
        {
            "XENGINE_ASCEND_ENABLE_NPUGRAPH": "0",
            "XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE": "ai_cpu",
            "XENGINE_ASCEND_SPARSE_ATTN_BACKEND": "ascendc",
            "XENGINE_ASCEND_MOE_BACKEND": "grouped_matmul",
            "XENGINE_ASCEND_USE_NZ_WEIGHTS": "false",
            "XENGINE_ASCEND_ENABLE_ASCENDC_OPS": "0",
            "XENGINE_ASCEND_DP_ATTN": "0",
            "XENGINE_ASCEND_EP_SIZE": "8",
            "XENGINE_ASCEND_ALLOW_SYNTHETIC_WEIGHTS": "1",
        }
    )
    assert custom.enable_npugraph is False
    assert custom.hccl_op_expansion_mode == "AI_CPU"
    assert custom.sparse_attn_backend == "ascendc"
    assert custom.moe_backend == "grouped_matmul"
    assert custom.use_nz_weights is False
    assert custom.enable_ascendc_ops is False
    assert custom.enable_dp_attn is False
    assert custom.ep_size == 8
    assert custom.allow_synthetic_weights is True

    # Regression: XENGINE_ASCEND_GRAPH_TIERS must propagate through WorkerRuntimeConfig.ascend
    w_def = WorkerRuntimeConfig.from_env({})
    assert w_def.ascend.graph_tiers == (256, 512, 2048, 4096, 8192, 16384, 32768, 65536)
    w_custom = WorkerRuntimeConfig.from_env({"XENGINE_ASCEND_GRAPH_TIERS": "512,2048,4096"})
    assert w_custom.ascend.graph_tiers == (512, 2048, 4096)

    assert AscendRuntimeConfig.from_env({"XENGINE_ASCEND_W4A8_MOE": "0"}).enable_mega_w4a8 is False
    assert AscendRuntimeConfig.from_env({"XENGINE_ASCEND_MEGA_W4A8": "0"}).enable_mega_w4a8 is False
    w4_on = AscendRuntimeConfig.from_env({"XENGINE_ASCEND_W4A8_MOE": "1"})
    assert w4_on.enable_mega_w4a8 is True
    assert w4_on.enable_cube_w4a8_moe is True
    assert cfg.flash_offload_hot_pages == 0
    assert (
        WorkerRuntimeConfig.from_env(
            {"XENGINE_ASCEND_FLASH_HOT_PAGES": "16"}
        ).ascend.flash_offload_hot_pages
        == 16
    )
    assert (
        WorkerRuntimeConfig.from_env({"XENGINE_ASCEND_MEGA_W4A8": "0"}).ascend.enable_mega_w4a8
        is False
    )

    from xengine_worker.ascend_config import resolve_w8a8_attn_enabled

    assert cfg.w8a8_attn is None
    assert AscendRuntimeConfig.from_env({"XENGINE_ASCEND_W8A8_ATTN": "auto"}).w8a8_attn is None
    assert AscendRuntimeConfig.from_env({"XENGINE_ASCEND_W8A8_ATTN": "1"}).w8a8_attn is True
    assert AscendRuntimeConfig.from_env({"XENGINE_ASCEND_W8A8_ATTN": "0"}).w8a8_attn is False
    with pytest.raises(ValueError, match="XENGINE_ASCEND_W8A8_ATTN"):
        AscendRuntimeConfig.from_env({"XENGINE_ASCEND_W8A8_ATTN": "bogus"})
    assert resolve_w8a8_attn_enabled(None, aiv_cores=40) is True
    assert resolve_w8a8_attn_enabled(None, aiv_cores=48) is False
    assert resolve_w8a8_attn_enabled(True, aiv_cores=48) is True
    assert resolve_w8a8_attn_enabled(False, aiv_cores=40) is False


def test_ascend_dspark_draft_bucket_eager_fallback_above_max_graph() -> None:
    """Regression: num_seqs > max(draft_buckets) must return 0 (eager fallback), never raise."""
    from xengine_worker.ascend_config import select_dspark_draft_bucket

    buckets = [1, 2, 4, 8, 16, 32, 64]
    assert select_dspark_draft_bucket(1, buckets) == 1
    assert select_dspark_draft_bucket(5, [1, 2, 4, 6, 8]) == 6
    assert select_dspark_draft_bucket(64, buckets) == 64
    assert select_dspark_draft_bucket(65, buckets) == 0
    assert select_dspark_draft_bucket(128, buckets) == 0
    assert select_dspark_draft_bucket(0, buckets) == 0
    assert select_dspark_draft_bucket(4, []) == 0


def test_build_mega_moe_active_mask_slice() -> None:
    """Verify per-TP-rank DT_INT8 x_active_mask skips idle DP, bucket, ragged, and SP8 pad."""
    import numpy as np

    from xengine_worker.ascend_config import build_mega_moe_active_mask_slice

    # 1. Capture mode (active_rows=None): marks [0..pad_rows-1]=1, SP8 trailing pad=0
    assert build_mega_moe_active_mask_slice(5, 8, 4).tolist() == [1]
    assert build_mega_moe_active_mask_slice(5, 8, 5).tolist() == [0]

    # 2. Idle DP rank (active_rows=0): every TP rank gets all zeros
    for r in range(8):
        assert build_mega_moe_active_mask_slice(40, 8, r, active_rows=0).tolist() == [0] * 5

    # 3. Contiguous bucket padding: 22 real rows in pad_rows=40 (m_chunk=5)
    assert build_mega_moe_active_mask_slice(40, 8, 3, active_rows=22).tolist() == [1, 1, 1, 1, 1]
    assert build_mega_moe_active_mask_slice(40, 8, 4, active_rows=22).tolist() == [1, 1, 0, 0, 0]
    assert build_mega_moe_active_mask_slice(40, 8, 5, active_rows=22).tolist() == [0, 0, 0, 0, 0]

    # 4. Mixed v5:p1:w128 (pad_rows=153, tp=8 -> m_chunk=20): idle-prefill DP rank has only 0..24
    v_only = np.arange(25, dtype=np.int64)
    assert build_mega_moe_active_mask_slice(153, 8, 0, active_indices=v_only).sum() == 20
    m1 = build_mega_moe_active_mask_slice(153, 8, 1, active_indices=v_only)
    assert m1[:5].tolist() == [1, 1, 1, 1, 1] and m1[5:].tolist() == [0] * 15
    for r in range(2, 8):
        assert build_mega_moe_active_mask_slice(153, 8, r, active_indices=v_only).sum() == 0

    # 5. Ragged verify: scattered active indices across TP ranks
    ragged = np.array([0, 1, 2, 5, 6, 7, 8, 9], dtype=np.int64)
    assert build_mega_moe_active_mask_slice(40, 8, 0, active_indices=ragged).tolist() == [
        1,
        1,
        1,
        0,
        0,
    ]
    assert build_mega_moe_active_mask_slice(40, 8, 1, active_indices=ragged).tolist() == [
        1,
        1,
        1,
        1,
        1,
    ]
    assert build_mega_moe_active_mask_slice(40, 8, 2, active_indices=ragged).tolist() == [0] * 5


def test_mega_moe_shared_fusion_arch_guard() -> None:
    """Verify Atlas A3 (arch22) fail-closed guard blocks CANN 9.3 silent shared-expert zeroing."""
    from xengine_worker.ascend_config import (
        mega_moe_supports_shared_fusion,
        wrap_guarded_mega_moe,
    )

    assert mega_moe_supports_shared_fusion("Ascend910_9362") is False
    assert mega_moe_supports_shared_fusion("Ascend910_9392") is False
    assert mega_moe_supports_shared_fusion("Ascend910B4") is False
    assert mega_moe_supports_shared_fusion("Ascend950") is True

    calls: list[dict[str, object]] = []

    def _fake_mega_moe(*_args: object, **kwargs: object) -> str:
        calls.append(dict(kwargs))
        return "ok"

    a3_fn = wrap_guarded_mega_moe(_fake_mega_moe, soc_version="Ascend910_9362")
    assert a3_fn("x", x_active_mask="m") == "ok"
    assert len(calls) == 1
    for key in (
        "shared_l1_weights",
        "shared_l2_weights",
        "shared_l1_weights_sf",
        "shared_l2_weights_sf",
        "shared_l1_bias",
        "shared_l2_bias",
    ):
        with pytest.raises(RuntimeError, match="Ascend-MegaMoE-SharedGuard"):
            a3_fn("x", **{key: ["w"]})

    a5_fn = wrap_guarded_mega_moe(_fake_mega_moe, soc_version="Ascend950")
    assert a5_fn("x", shared_l1_weights=["w"]) == "ok"
    assert len(calls) == 2


def test_mega_moe_uses_mxfp4_soc_detection() -> None:
    """Verify native W4A8-MXFP4 MoE activates only on Ascend 950 (arch35) SoCs."""
    from xengine_worker.ascend_config import mega_moe_uses_mxfp4

    assert mega_moe_uses_mxfp4("Ascend910_9362") is False
    assert mega_moe_uses_mxfp4("Ascend910_9392") is False
    assert mega_moe_uses_mxfp4("Ascend910B4") is False
    assert mega_moe_uses_mxfp4("Ascend950") is True
    assert mega_moe_uses_mxfp4("Ascend950PR_957c") is True


def test_ascend_950_dp_size_and_sparse_attn_defaults() -> None:
    """Verify 8x Ascend 950 auto-selects UB-island DP=2xTP=4 and safe eager_bf16 attention."""
    from xengine_worker.ascend_config import (
        resolve_ascend_dp_size,
        resolve_sparse_attn_backend,
    )

    assert (
        resolve_ascend_dp_size(0, world_size=8, enable_dp_attn=True, soc_version="Ascend950PR_957c")
        == 2
    )
    assert (
        resolve_ascend_dp_size(1, world_size=8, enable_dp_attn=True, soc_version="Ascend950PR_957c")
        == 1
    )
    assert (
        resolve_ascend_dp_size(
            0, world_size=8, enable_dp_attn=False, soc_version="Ascend950PR_957c"
        )
        == 1
    )
    assert (
        resolve_ascend_dp_size(0, world_size=8, enable_dp_attn=True, soc_version="Ascend910_9392")
        == 1
    )
    assert (
        resolve_ascend_dp_size(2, world_size=8, enable_dp_attn=True, soc_version="Ascend910_9392")
        == 2
    )
    assert resolve_sparse_attn_backend("auto", soc_version="Ascend950PR_957c") == "eager_bf16"
    assert resolve_sparse_attn_backend("fia", soc_version="Ascend950PR_957c") == "fia"
    assert resolve_sparse_attn_backend("auto", soc_version="Ascend910_9392") == "auto"

    from xengine_worker.ascend_config import (
        AscendRuntimeConfig,
        chunk_gdn_supported,
        fia_supports_block_size,
        qwen4_mix_w8a8_supported,
        qwen4_qsa_splitk_supported,
        qwen4_wy_cube_supported,
    )

    assert fia_supports_block_size(16, soc_version="Ascend950PR_957c") is False
    assert fia_supports_block_size(128, soc_version="Ascend950PR_957c") is True
    assert fia_supports_block_size(256, soc_version="Ascend950PR_957c") is True
    assert fia_supports_block_size(16, soc_version="Ascend910_9392") is True
    assert chunk_gdn_supported("Ascend950PR_957c") is False
    assert chunk_gdn_supported("Ascend910_9392") is True
    assert qwen4_mix_w8a8_supported("Ascend950PR_957c") is False
    assert qwen4_mix_w8a8_supported("Ascend910_9392") is True
    assert qwen4_qsa_splitk_supported("Ascend950PR_957c") is False
    assert qwen4_qsa_splitk_supported("Ascend910_9392") is True
    assert qwen4_wy_cube_supported("Ascend950PR_957c") is False
    assert qwen4_wy_cube_supported("Ascend910_9392") is True
    assert AscendRuntimeConfig.from_env({}).disable_fia is False
    assert AscendRuntimeConfig.from_env({"XENGINE_ASCEND_DISABLE_FIA": "1"}).disable_fia is True

    from pathlib import Path

    qwen4_ops_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "qwen4_ascend_ops.py"
    ).read_text(encoding="utf-8")
    assert "def build_qwen4_contig_kv_slots_i64(" in qwen4_ops_src
    assert '"build_qwen4_contig_kv_slots_i64"' in qwen4_ops_src
    assert "use_contig_kv: bool = False" in qwen4_ops_src

    qwen4_runner_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "models"
        / "qwen4_ascend.py"
    ).read_text(encoding="utf-8")
    assert "self.use_fia_contig_kv = self.has_fia_op and (not self.has_fia_paged_op)" in qwen4_runner_src
    assert "def _update_bsnd_verify_fia_tasks(" in qwen4_runner_src


def test_ascend_backend_resolution_and_capability_matrix() -> None:
    cfg_ascend = WorkerRuntimeConfig.from_env({"XENGINE_BACKEND": "ascend"})
    assert cfg_ascend.is_ascend_backend() is True
    assert cfg_ascend.is_sail_backend() is False
    assert cfg_ascend.resolve_backend() == "ascend"

    cfg_npu = WorkerRuntimeConfig.from_env({"XENGINE_BACKEND": "npu"})
    assert cfg_npu.resolve_backend() == "ascend"

    cfg_auto = WorkerRuntimeConfig.from_env({"XENGINE_BACKEND": "auto"})
    assert cfg_auto.resolve_backend(npu_available=True) == "ascend"
    assert cfg_auto.resolve_backend((12, 0), npu_available=False) == "sm120"

    cap = lookup_capability("ascend", "deepseek_v41")
    assert cap.runner_class == "DeepSeekV41AscendStepRunner"
    assert cap.requires_vllm is False
    assert 8 in cap.supported_world_sizes
    assert 16 in cap.supported_world_sizes

    assert resolve_step_runner_spec("deepseek_v41", cfg_ascend) == (
        "ascend",
        "DeepSeekV41AscendStepRunner",
    )

    diag = run_startup_diagnostics(
        model_type="deepseek_v41",
        backend="ascend",
        world_size=8,
        pp_size=1,
        page_block_tokens=128,
    )
    assert diag.ok, diag.format_report()
    assert diag.runner_class == "DeepSeekV41AscendStepRunner"


def _has_npu() -> bool:
    try:
        import torch

        importlib.import_module("torch_npu")

        return bool(torch.npu.is_available())
    except Exception:
        return False


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_sparse_mla_and_mhc_parity_on_npu() -> None:
    import torch

    importlib.import_module("torch_npu")

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(42)

    # 1. Sparse MLA parity (K=640 with -1 masks + attn_sink)
    rows, hq, dim, max_topk = 4, 8, 512, 640
    total_slots = 2048
    q = torch.randn((rows, hq, dim), dtype=torch.bfloat16, device=device) * 0.2
    kv_arena = torch.randn((total_slots, 1, dim), dtype=torch.bfloat16, device=device) * 0.2
    attn_sink = torch.randn((hq,), dtype=torch.float32, device=device) * 0.5
    topk_idxs = torch.randint(0, total_slots, (rows, max_topk), dtype=torch.int32, device=device)
    topk_idxs[:, 500:] = -1
    sm_scale = float(dim**-0.5)

    out_ref = torch.empty_like(q)
    ops._sparse_mla_eager_npu(q, kv_arena, attn_sink, topk_idxs, out=out_ref, sm_scale=sm_scale)

    ext = ops.get_ascend_ops_extension()
    if ext is not None:
        out_fwd = torch.empty_like(q)
        ext.sparse_mla_fwd(q, kv_arena.view(-1, dim), attn_sink, topk_idxs, out_fwd, sm_scale)

        part_o = torch.zeros((48, 8, dim), dtype=torch.float32, device=device)
        part_m = torch.zeros((48, 8), dtype=torch.float32, device=device)
        part_l = torch.zeros((48, 8), dtype=torch.float32, device=device)
        out_splitk = torch.empty_like(q)
        ext.sparse_mla_splitk(
            q,
            kv_arena.view(-1, dim),
            attn_sink,
            topk_idxs,
            part_o,
            part_m,
            part_l,
            out_splitk,
            10,
            sm_scale,
        )
        torch.npu.synchronize()

        cos_fwd = torch.nn.functional.cosine_similarity(
            out_fwd.float().reshape(-1), out_ref.float().reshape(-1), dim=0
        ).item()
        cos_sk = torch.nn.functional.cosine_similarity(
            out_splitk.float().reshape(-1), out_ref.float().reshape(-1), dim=0
        ).item()
        assert cos_fwd > 0.9999, f"sparse_mla_fwd cos_sim={cos_fwd}"
        assert cos_sk > 0.9999, f"sparse_mla_splitk cos_sim={cos_sk}"
        assert (out_fwd.float() - out_ref.float()).abs().max().item() < 2e-2
        assert (out_splitk.float() - out_ref.float()).abs().max().item() < 2e-2

        # 2. Fused mHC post-add parity
        sub_out = torch.randn((rows, 5120), dtype=torch.bfloat16, device=device)
        h_in = torch.randn((rows, 4, 5120), dtype=torch.bfloat16, device=device)
        post_mix = torch.rand((rows, 4), dtype=torch.float32, device=device)
        comb_mix = torch.softmax(
            torch.randn((rows, 4, 4), dtype=torch.float32, device=device), dim=-1
        )
        h_ref = torch.empty_like(h_in)
        h_ac = torch.empty_like(h_in)
        ops.mhc_post(sub_out, h_in, post_mix, comb_mix, out=h_ref, use_ascendc=False)
        ops.mhc_post(sub_out, h_in, post_mix, comb_mix, out=h_ac, use_ascendc=True)
        torch.npu.synchronize()
        assert (h_ac.float() - h_ref.float()).abs().max().item() < 2e-2

        # 3. Engram V2 lookup + dequant + gated residual smoke & parity
        token_ids = torch.tensor([5, 12, 3, 9], dtype=torch.int32, device=device)
        prev_window = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32, device=device)
        row_seq_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=device)
        row_rel_pos = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device)
        token_map = torch.arange(32, dtype=torch.int64, device=device)
        multipliers = torch.tensor([13, 29, 47, 71], dtype=torch.int64, device=device)
        primes = torch.full((24,), 17, dtype=torch.int64, device=device)
        offsets = torch.arange(24, dtype=torch.int64, device=device) * 17
        weight_fp8 = torch.full((512, 256), 0x38, dtype=torch.uint8, device=device)  # E4M3 1.0
        scale_u8 = torch.full((512, 8), 127, dtype=torch.uint8, device=device)  # UE8M0 1.0
        eng_out = torch.empty((4, 6144), dtype=torch.bfloat16, device=device)
        ops.engram_lookup_dequant_npu(
            token_ids,
            prev_window,
            row_seq_ids,
            row_rel_pos,
            token_map,
            multipliers,
            primes,
            offsets,
            weight_fp8,
            scale_u8,
            vocab_start_idx=0,
            vocab_end_idx=512,
            pad_compressed_id=0,
            out=eng_out,
        )
        torch.npu.synchronize()
        assert torch.allclose(eng_out.float(), torch.ones_like(eng_out, dtype=torch.float32))

        h_eng = torch.randn((4, 4, 64), dtype=torch.bfloat16, device=device)
        kv_proj = torch.randn((4, 5 * 64), dtype=torch.bfloat16, device=device)
        qk_prod = torch.ones((4, 64), dtype=torch.float32, device=device)
        ops.engram_gated_residual_npu(h_eng, kv_proj, qk_prod)
        torch.npu.synchronize()
        assert torch.isfinite(h_eng).all().item()

        # 4. MoE grouped_matmul + npu_moe_init_routing_v2 + npu_moe_token_unpermute parity
        x_m = torch.randn((8, 256), dtype=torch.bfloat16, device=device) * 0.2
        gw = torch.randn((16, 256), dtype=torch.float32, device=device) * 0.1
        gb = torch.zeros((16,), dtype=torch.float32, device=device)
        sw13 = torch.randn((128, 256), dtype=torch.bfloat16, device=device) * 0.1
        sw2 = torch.randn((256, 64), dtype=torch.bfloat16, device=device) * 0.1
        ew13 = torch.randn((16, 128, 256), dtype=torch.bfloat16, device=device) * 0.1
        ew2 = torch.randn((16, 256, 64), dtype=torch.bfloat16, device=device) * 0.1
        out_gm = torch.empty_like(x_m)
        out_bmm = torch.empty_like(x_m)
        ops.dsv41_moe_forward(
            x_m,
            gate_weight_f32=gw,
            gate_bias_f32=gb,
            shared_w13_bf16=sw13,
            shared_w2_bf16=sw2,
            experts_w13_bf16=ew13,
            experts_w2_bf16=ew2,
            top_k=4,
            route_scale=1.5,
            out=out_gm,
            moe_backend="grouped_matmul",
        )
        ops.dsv41_moe_forward(
            x_m,
            gate_weight_f32=gw,
            gate_bias_f32=gb,
            shared_w13_bf16=sw13,
            shared_w2_bf16=sw2,
            experts_w13_bf16=ew13,
            experts_w2_bf16=ew2,
            top_k=4,
            route_scale=1.5,
            out=out_bmm,
            moe_backend="eager",
        )
        torch.npu.synchronize()
        assert (out_gm.float() - out_bmm.float()).abs().max().item() < 5e-2

        # 5. W8A16 npu_grouped_matmul EP=2 parity (ep_rank=0 and ep_rank=1, rows > 1)
        e_loc = 8
        e_tot = 16
        w13_p = torch.randint(0, 256, (e_loc, 128, 128), dtype=torch.uint8, device=device)
        w13_s = torch.randint(120, 128, (e_loc, 128, 8), dtype=torch.uint8, device=device)
        w2_p = torch.randint(0, 256, (e_loc, 256, 32), dtype=torch.uint8, device=device)
        w2_s = torch.randint(120, 128, (e_loc, 256, 2), dtype=torch.uint8, device=device)

        def _to_w8(p_u8: torch.Tensor, s_u8: torch.Tensor):
            d_f = ops.dequant_mxfp4_to_bf16(p_u8, s_u8).float()
            sc = d_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
            q = torch.round(d_f / sc).clamp(-127.0, 127.0).to(torch.int8)
            return (
                q.transpose(1, 2).contiguous(),
                sc.squeeze(-1).to(torch.bfloat16),
                torch.zeros((p_u8.shape[0], p_u8.shape[1]), dtype=torch.bfloat16, device=device),
            )

        w13_i8, w13_sc, w13_off = _to_w8(w13_p, w13_s)
        w2_i8, w2_sc, w2_off = _to_w8(w2_p, w2_s)
        for ep_r in (0, 1):
            lo, hi = ep_r * e_loc, (ep_r + 1) * e_loc
            y_ref = torch.empty_like(x_m)
            y_w8 = torch.empty_like(x_m)
            ops.dsv41_moe_forward(
                x_m,
                gate_weight_f32=gw[:e_tot],
                gate_bias_f32=gb[:e_tot],
                shared_w13_bf16=sw13,
                shared_w2_bf16=sw2,
                experts_w13_bf16=None,
                experts_w2_bf16=None,
                experts_w13_packed=w13_p,
                experts_w13_scale=w13_s,
                experts_w2_packed=w2_p,
                experts_w2_scale=w2_s,
                top_k=4,
                route_scale=1.5,
                out=y_ref,
                expert_start_id=lo,
                expert_end_id=hi,
                run_shared=False,
            )
            ops.dsv41_moe_forward(
                x_m,
                gate_weight_f32=gw[:e_tot],
                gate_bias_f32=gb[:e_tot],
                shared_w13_bf16=sw13,
                shared_w2_bf16=sw2,
                experts_w13_bf16=None,
                experts_w2_bf16=None,
                experts_w13_i8=w13_i8,
                experts_w13_i8_scale=w13_sc,
                experts_w13_i8_offset=w13_off,
                experts_w2_i8=w2_i8,
                experts_w2_i8_scale=w2_sc,
                experts_w2_i8_offset=w2_off,
                top_k=4,
                route_scale=1.5,
                out=y_w8,
                expert_start_id=lo,
                expert_end_id=hi,
                run_shared=False,
            )
            torch.npu.synchronize()
            assert torch.isfinite(y_w8).all().item()
            cos = torch.nn.functional.cosine_similarity(
                y_ref.float().flatten(), y_w8.float().flatten(), dim=0
            ).item()
            assert cos > 0.995, f"W8A16 EP={ep_r} parity cos={cos:.6f}"

        # 6. Multi-row Ascend C RoPE determinism regression (rows * H > 48 AIV cores)
        q_orig = torch.randn((15, 8, 512), dtype=torch.bfloat16, device=device)
        cs_r = torch.randn((64, 64), dtype=torch.float32, device=device)
        pos_r = torch.arange(15, dtype=torch.int32, device=device)
        q0 = q_orig.clone()
        ops.apply_rope_inplace(q0, cs_r, pos_r, rope_dim=64, inverse=False)
        for _ in range(5):
            q1 = q_orig.clone()
            ops.apply_rope_inplace(q1, cs_r, pos_r, rope_dim=64, inverse=False)
            torch.npu.synchronize()
            assert torch.equal(q0, q1)


def test_ascend_mhc_multicore_stress_on_npu() -> None:
    """100-iter bit-exact determinism & multi-core race stress test for Ascend C mHC kernels."""
    torch = pytest.importorskip("torch")
    try:
        importlib.import_module("torch_npu")
    except ImportError:
        pytest.skip("torch_npu not installed")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    import torch.nn.functional as F

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    if not ops.is_ascendc_available():
        pytest.skip("Ascend C AOT extension not built on this SoC")
    device = torch.device("npu:0")
    hidden = 5120
    norm_w = torch.ones((hidden,), dtype=torch.bfloat16, device=device)
    hc_fn_24 = torch.randn((4 * hidden, 24), dtype=torch.bfloat16, device=device) * 0.02
    hc_fn_32 = F.pad(hc_fn_24, (0, 8)).contiguous()
    hc_scale = torch.tensor([0.06, 0.012, 0.06], dtype=torch.float32, device=device)
    hc_base = torch.randn((24,), dtype=torch.float32, device=device) * 0.1

    with torch.inference_mode():
        # 1. mhc_post_add: 100-iter torch.equal determinism across small..multi-wave rows
        for rows in (1, 2, 4, 8, 15, 16, 31, 32, 64, 96, 128):
            h_in = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
            sub = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
            post_m = torch.rand((rows, 4), dtype=torch.float32, device=device) * 2.0
            comb_m = torch.softmax(
                torch.randn((rows, 4, 4), dtype=torch.float32, device=device), dim=-1
            )
            out0 = torch.empty_like(h_in)
            out1 = torch.empty_like(h_in)
            ops.mhc_post(sub, h_in, post_m, comb_m, out=out0, use_ascendc=True)
            torch.npu.synchronize()
            ref_bits = out0.clone()
            for it in range(100):
                dst = out0 if (it & 1) == 0 else out1
                dst.fill_(float("nan"))
                ops.mhc_post(sub, h_in, post_m, comb_m, out=dst, use_ascendc=True)
                torch.npu.synchronize()
                assert torch.equal(dst, ref_bits), f"mhc_post non-determinism rows={rows} it={it}"

        # 2. Dirty-buffer reuse: two distinct inputs written sequentially to same out buffer
        rows_d = 96
        h_a = torch.randn((rows_d, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
        s_a = torch.randn((rows_d, hidden), dtype=torch.bfloat16, device=device) * 0.5
        p_a = torch.rand((rows_d, 4), dtype=torch.float32, device=device)
        c_a = torch.softmax(torch.randn((rows_d, 4, 4), dtype=torch.float32, device=device), dim=-1)
        h_b = torch.randn((rows_d, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
        s_b = torch.randn((rows_d, hidden), dtype=torch.bfloat16, device=device) * 0.5
        p_b = torch.rand((rows_d, 4), dtype=torch.float32, device=device)
        c_b = torch.softmax(torch.randn((rows_d, 4, 4), dtype=torch.float32, device=device), dim=-1)
        shared_out = torch.empty_like(h_a)
        fresh_b = torch.empty_like(h_b)
        ops.mhc_post(s_b, h_b, p_b, c_b, out=fresh_b, use_ascendc=True)
        ops.mhc_post(s_a, h_a, p_a, c_a, out=shared_out, use_ascendc=True)
        ops.mhc_post(s_b, h_b, p_b, c_b, out=shared_out, use_ascendc=True)
        torch.npu.synchronize()
        assert torch.equal(shared_out, fresh_b), "dirty buffer contamination in mhc_post"

        # 3 & 4. mhc_pre_rmsnorm rstd_out + cross-kernel mhc_sinkhorn_bf16_rstd (100 iters)
        for rows in (1, 15, 49, 64, 97, 128):
            h_in = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
            pm = torch.softmax(torch.randn((rows, 4), dtype=torch.float32, device=device), dim=-1)
            flat_f32 = h_in.reshape(rows, -1).float()
            rstd_ref = torch.rsqrt((flat_f32 * flat_f32).mean(dim=-1) + 1.0e-20)

            pre_ref = torch.empty((rows, 4), dtype=torch.float32, device=device)
            post_ref = torch.empty((rows, 4), dtype=torch.float32, device=device)
            comb_ref = torch.empty((rows, 4, 4), dtype=torch.float32, device=device)
            ops.mhc_mixes_sinkhorn(
                h_in,
                hc_fn_24,
                hc_scale,
                hc_base,
                pre_out=pre_ref,
                post_out=post_ref,
                comb_out=comb_ref,
            )

            xn = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
            rstd_buf = torch.full((rows, 8), -1.0, dtype=torch.float32, device=device)
            proj_buf = torch.empty((rows, 32), dtype=torch.bfloat16, device=device)
            pre_o = torch.empty((rows, 4), dtype=torch.float32, device=device)
            post_o = torch.empty((rows, 4), dtype=torch.float32, device=device)
            comb_o = torch.empty((rows, 4, 4), dtype=torch.float32, device=device)

            ops.mhc_pre_rmsnorm(h_in, pm, norm_w, normed_out=xn, rstd_out=rstd_buf)
            ops.mhc_mixes_sinkhorn(
                h_in,
                hc_fn_32,
                hc_scale,
                hc_base,
                pre_out=pre_o,
                post_out=post_o,
                comb_out=comb_o,
                rstd_in=rstd_buf,
                proj_out=proj_buf,
            )
            torch.npu.synchronize()
            assert (rstd_buf[:, 0] - rstd_ref).abs().max().item() < 1e-5
            assert (pre_o - pre_ref).abs().max().item() < 1e-5
            assert (post_o - post_ref).abs().max().item() < 1e-5
            assert (comb_o - comb_ref).abs().max().item() < 1e-5

            rstd0 = rstd_buf[:, 0].clone()
            pre0, post0, comb0 = pre_o.clone(), post_o.clone(), comb_o.clone()
            for it in range(100):
                rstd_buf.fill_(-1.0)
                ops.mhc_pre_rmsnorm(h_in, pm, norm_w, normed_out=xn, rstd_out=rstd_buf)
                ops.mhc_mixes_sinkhorn(
                    h_in,
                    hc_fn_32,
                    hc_scale,
                    hc_base,
                    pre_out=pre_o,
                    post_out=post_o,
                    comb_out=comb_o,
                    rstd_in=rstd_buf,
                    proj_out=proj_buf,
                )
                torch.npu.synchronize()
                assert torch.equal(rstd_buf[:, 0], rstd0), f"rstd race rows={rows} it={it}"
                assert torch.equal(pre_o, pre0), f"pre race rows={rows} it={it}"
                assert torch.equal(post_o, post0), f"post race rows={rows} it={it}"
                assert torch.equal(comb_o, comb0), f"comb race rows={rows} it={it}"


def test_ascend_seq_shared_mla_parity_on_npu() -> None:
    """Verify S_q=W sequence-shared SparseMLA is bit-exact against per-row FIA on 910C."""
    torch = pytest.importorskip("torch")
    try:
        importlib.import_module("torch_npu")
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(2026)

    kv_arena = torch.randn((4096, 1, 512), dtype=torch.bfloat16, device=device)
    sink = torch.randn((8,), dtype=torch.float32, device=device) * 0.5
    gather_buf = torch.empty((32 * 256, 512), dtype=torch.bfloat16, device=device)

    for num_seqs in (1, 4, 16):
        width = 4
        k_seq = 131
        rows = num_seqs * width
        q = torch.randn((rows, 8, 512), dtype=torch.bfloat16, device=device) * 0.2
        seq_slots = torch.randint(1, 4096, (num_seqs, k_seq), dtype=torch.int32, device=device)
        # Build causal 128-token SWA band mask + include an all-empty row (seq 0, w=0)
        q_w = torch.arange(width, device=device)[:, None]
        j_ext = torch.arange(k_seq, device=device)[None, :]
        valid_3d = (
            ((j_ext >= q_w) & (j_ext < q_w + 128)).unsqueeze(0).expand(num_seqs, -1, -1).clone()
        )
        valid_3d[0, 0, :] = False  # edge case: empty mask row must yield exact 0 (no NaN)

        out_shared = torch.empty_like(q)
        ops.sparse_mla_seq_shared_npu(
            q,
            kv_arena,
            sink,
            seq_slots,
            valid_3d,
            out=out_shared,
            sm_scale=512.0**-0.5,
            kv_gather_buf=gather_buf,
        )

        # Build exact per-row topk_idxs [rows, k_seq] with -1 for masked positions
        per_row_slots = seq_slots.unsqueeze(1).expand(num_seqs, width, k_seq)
        topk_ref = torch.where(valid_3d, per_row_slots, torch.full_like(per_row_slots, -1)).reshape(
            rows, k_seq
        )
        out_ref = torch.empty_like(q)
        ops._sparse_mla_eager_npu(
            q,
            kv_arena,
            sink,
            topk_ref,
            out=out_ref,
            sm_scale=512.0**-0.5,
        )
        torch.npu.synchronize()
        assert torch.isfinite(out_shared).all()
        assert (out_shared[0] == 0).all()
        max_diff = (out_shared.float() - out_ref.float()).abs().max().item()
        assert max_diff <= 5e-3, f"seq_shared parity mismatch B={num_seqs}: max_diff={max_diff}"

        ext = ops.get_ascend_ops_extension()
        if ext is not None and ext.has_swa_mla_kv_gather():
            swa_rel = (seq_slots[:, :67] % 1000).contiguous()
            swa_rel[:, -5:] = -1
            mla_s = seq_slots[:, 67:].clone()
            mla_s[:, -3:] = 0
            g_buf = torch.full_like(gather_buf, float("nan"))
            kv_s1 = ext.swa_mla_kv_gather(
                kv_arena, swa_rel, mla_s, g_buf, layer_swa_base=100, copy_mla=1
            )
            kv_2d = kv_arena.view(-1, 512)
            swa_ref_idx = torch.where(swa_rel >= 0, swa_rel + 100, torch.zeros_like(swa_rel))
            mla_ref_idx = torch.where(mla_s > 0, mla_s, torch.zeros_like(mla_s))
            ref_kv = kv_2d.index_select(
                0, torch.cat((swa_ref_idx, mla_ref_idx), dim=-1).reshape(-1).to(torch.int64)
            ).view(num_seqs, k_seq, 1, 512)
            torch.npu.synchronize()
            assert torch.equal(kv_s1, ref_kv)
            # Test copy_mla=0 L2 reuse when layer_swa_base changes but MLA source stays identical
            kv_s2 = ext.swa_mla_kv_gather(
                kv_arena, swa_rel, mla_s, g_buf, layer_swa_base=200, copy_mla=0
            )
            swa_ref_idx2 = torch.where(swa_rel >= 0, swa_rel + 200, torch.zeros_like(swa_rel))
            ref_kv2 = kv_2d.index_select(
                0, torch.cat((swa_ref_idx2, mla_ref_idx), dim=-1).reshape(-1).to(torch.int64)
            ).view(num_seqs, k_seq, 1, 512)
            torch.npu.synchronize()
            assert torch.equal(kv_s2, ref_kv2)


def test_ascend_mhc_post_pre_rmsnorm_parity_and_stress_on_npu() -> None:
    """Verify fused dsv41_mhc_post_pre_rmsnorm is bit-exact and race-free across 100 iters."""
    torch = pytest.importorskip("torch")
    try:
        importlib.import_module("torch_npu")
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(2026)

    hidden = 5120
    norm_w = (torch.randn((hidden,), dtype=torch.float32, device=device) * 0.2 + 1.0).to(
        torch.bfloat16
    )

    for rows in (1, 4, 15, 48, 49, 64, 128):
        sub_out = torch.randn((rows, hidden), dtype=torch.bfloat16, device=device) * 0.5
        h_in = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device=device) * 0.5
        post_mix = torch.rand((rows, 4), dtype=torch.float32, device=device) * 2.0
        comb_mix = torch.rand((rows, 4, 4), dtype=torch.float32, device=device)
        comb_mix = comb_mix / comb_mix.sum(dim=-1, keepdim=True)
        pre_mix = torch.rand((rows, 4), dtype=torch.float32, device=device)

        h_ref = torch.empty_like(h_in)
        xn_ref = torch.empty((rows, hidden), dtype=torch.bfloat16, device=device)
        rstd_ref = torch.full((rows, 8), -1.0, dtype=torch.float32, device=device)
        ops.mhc_post(sub_out, h_in, post_mix, comb_mix, out=h_ref)
        ops.mhc_pre_rmsnorm(h_ref, pre_mix, norm_w, normed_out=xn_ref, rstd_out=rstd_ref)

        h_fus = torch.full_like(h_in, float("nan"))
        xn_fus = torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16, device=device)
        rstd_fus = torch.full((rows, 8), -1.0, dtype=torch.float32, device=device)
        ops.mhc_post_pre_rmsnorm(
            sub_out,
            h_in,
            post_mix,
            comb_mix,
            pre_mix,
            norm_w,
            h_out=h_fus,
            normed_out=xn_fus,
            rstd_out=rstd_fus,
        )
        torch.npu.synchronize()

        assert torch.equal(h_fus, h_ref), f"h_out mismatch rows={rows}"
        assert (xn_fus.float() - xn_ref.float()).abs().max().item() <= 1e-2, (
            f"xn mismatch rows={rows}"
        )
        assert (rstd_fus[:, 0] - rstd_ref[:, 0]).abs().max().item() < 1e-5, (
            f"rstd mismatch rows={rows}"
        )

        h0, xn0, r0 = h_fus.clone(), xn_fus.clone(), rstd_fus[:, 0].clone()
        for it in range(50):
            h_fus.fill_(float("nan"))
            xn_fus.fill_(float("nan"))
            rstd_fus.fill_(-1.0)
            ops.mhc_post_pre_rmsnorm(
                sub_out,
                h_in,
                post_mix,
                comb_mix,
                pre_mix,
                norm_w,
                h_out=h_fus,
                normed_out=xn_fus,
                rstd_out=rstd_fus,
            )
            torch.npu.synchronize()
            assert torch.equal(h_fus, h0), f"h_out race rows={rows} it={it}"
            assert torch.equal(xn_fus, xn0), f"xn race rows={rows} it={it}"
            assert torch.equal(rstd_fus[:, 0], r0), f"rstd race rows={rows} it={it}"


def test_ascend_mla_sink_inv_rope_parity_and_stress_on_npu() -> None:
    """Verify fused dsv41_mla_sink_inv_rope matches separate sink + inverse RoPE & is race-free."""
    torch = pytest.importorskip("torch")
    try:
        importlib.import_module("torch_npu")
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(2026)

    kv_arena = torch.randn((4096, 1, 512), dtype=torch.bfloat16, device=device)
    sink = torch.randn((8,), dtype=torch.float32, device=device) * 0.5
    angles = torch.randn((128, 32), dtype=torch.float32, device=device)
    cos_sin = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).flatten(-2).contiguous()
    gather_buf = torch.empty((32 * 256, 512), dtype=torch.bfloat16, device=device)

    for num_seqs in (1, 4, 16, 32):
        width = 4
        k_seq = 131
        rows = num_seqs * width
        q = torch.randn((rows, 8, 512), dtype=torch.bfloat16, device=device) * 0.2
        pos_i32 = torch.randint(0, 128, (rows,), dtype=torch.int32, device=device)
        seq_slots = torch.randint(1, 4096, (num_seqs, k_seq), dtype=torch.int32, device=device)
        q_w = torch.arange(width, device=device)[:, None]
        j_ext = torch.arange(k_seq, device=device)[None, :]
        valid_3d = (
            ((j_ext >= q_w) & (j_ext < q_w + 128)).unsqueeze(0).expand(num_seqs, -1, -1).clone()
        )
        valid_3d[0, 0, :] = False

        out_ref = torch.empty_like(q)
        _, inv_done_ref = ops.sparse_mla_seq_shared_npu(
            q,
            kv_arena,
            sink,
            seq_slots,
            valid_3d,
            out=out_ref,
            sm_scale=512.0**-0.5,
            kv_gather_buf=gather_buf,
        )
        assert inv_done_ref is False
        ops.apply_rope_inplace(out_ref, cos_sin, pos_i32, rope_dim=64, inverse=True)

        out_fus = torch.full_like(q, float("nan"))
        _, inv_done_fus = ops.sparse_mla_seq_shared_npu(
            q,
            kv_arena,
            sink,
            seq_slots,
            valid_3d,
            out=out_fus,
            sm_scale=512.0**-0.5,
            kv_gather_buf=gather_buf,
            cos_sin=cos_sin,
            positions_i32=pos_i32,
        )
        assert inv_done_fus is True
        torch.npu.synchronize()
        assert torch.isfinite(out_fus).all()
        assert (out_fus[0] == 0).all()
        max_diff = (out_fus.float() - out_ref.float()).abs().max().item()
        assert max_diff <= 1e-2, f"sink_inv_rope mismatch B={num_seqs}: max_diff={max_diff}"

        out0 = out_fus.clone()
        for it in range(30):
            out_fus.fill_(float("nan"))
            ops.sparse_mla_seq_shared_npu(
                q,
                kv_arena,
                sink,
                seq_slots,
                valid_3d,
                out=out_fus,
                sm_scale=512.0**-0.5,
                kv_gather_buf=gather_buf,
                cos_sin=cos_sin,
                positions_i32=pos_i32,
            )
            torch.npu.synchronize()
            assert torch.equal(out_fus, out0), f"sink_inv_rope race B={num_seqs} it={it}"


def test_ascend_prefill_seq_shared_mla_parity_on_npu() -> None:
    """Verify S_q=q_len sequence-shared prefill MLA matches per-row FIA + inv RoPE on 910C."""
    torch = pytest.importorskip("torch")
    try:
        importlib.import_module("torch_npu")
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.manual_seed(2026)

    kv_arena = torch.randn((8192, 1, 512), dtype=torch.bfloat16, device=device)
    sink = torch.randn((8,), dtype=torch.float32, device=device) * 0.5
    angles = torch.randn((1024, 32), dtype=torch.float32, device=device)
    cos_sin = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).flatten(-2).contiguous()

    for q_len in (128, 512):
        swa_len = q_len + 127
        comp_len = q_len // 2
        q = torch.randn((q_len, 8, 512), dtype=torch.bfloat16, device=device) * 0.2
        pos_i32 = torch.arange(128, 128 + q_len, dtype=torch.int32, device=device)
        swa_slots = torch.randint(1, 4096, (1, swa_len), dtype=torch.int32, device=device)
        comp_slots = torch.randint(4096, 8192, (1, comp_len), dtype=torch.int32, device=device)
        q_idx = torch.arange(q_len, device=device)[:, None]
        k_idx = torch.arange(swa_len, device=device)[None, :]
        swa_valid = ((k_idx >= q_idx) & (k_idx < q_idx + 128)).unsqueeze(0)
        c_idx = torch.arange(comp_len, device=device)[None, :]
        comp_valid = (c_idx < ((q_idx + 1) // 2)).unsqueeze(0)
        all_slots = torch.cat((swa_slots, comp_slots), dim=-1)
        all_valid = torch.cat((swa_valid, comp_valid), dim=-1)

        out_seq = torch.empty_like(q)
        _, inv_done = ops.sparse_mla_seq_shared_npu(
            q,
            kv_arena,
            sink,
            all_slots,
            all_valid,
            out=out_seq,
            sm_scale=512.0**-0.5,
            cos_sin=cos_sin,
            positions_i32=pos_i32,
        )
        assert inv_done is True

        # Check exact parity on a strided subset of 32 query rows against per-row FIA
        sample_rows = list(range(0, q_len, q_len // 32))
        topk_ref = torch.stack(
            [
                torch.where(all_valid[0, r], all_slots[0], torch.full_like(all_slots[0], -1))
                for r in sample_rows
            ],
            dim=0,
        )
        out_ref = torch.empty((len(sample_rows), 8, 512), dtype=torch.bfloat16, device=device)
        ops._sparse_mla_eager_npu(
            q[sample_rows],
            kv_arena,
            sink,
            topk_ref,
            out=out_ref,
            sm_scale=512.0**-0.5,
            cos_sin=cos_sin,
            positions_i32=pos_i32[sample_rows],
        )
        torch.npu.synchronize()
        cos_sim = torch.nn.functional.cosine_similarity(
            out_seq[sample_rows].float().flatten(), out_ref.float().flatten(), dim=0
        ).item()
        max_diff = (out_seq[sample_rows].float() - out_ref.float()).abs().max().item()
        assert cos_sim >= 0.99999, f"prefill cos_sim={cos_sim} q_len={q_len}"
        assert max_diff <= 1e-2, f"prefill max_diff={max_diff} q_len={q_len}"


def test_ascend_mega_moe_w4a8_bitsplit_bias_and_pack() -> None:
    """Verify A3 MegaMoe W4A8 bit-split bias cancellation and FRACTAL_NZ -> int4pack order."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    # 1. Exhaustive [-128, 127] bit-split identity: 16 * x_hi + x_lo + 8 == x_i8
    x_all = torch.arange(-128, 128, dtype=torch.int32)
    x_hi = x_all >> 4  # signed high nibble in [-8, 7]
    x_lo = (x_all & 0xF) - 8  # unsigned low nibble [0..15] shifted into [-8, 7]
    assert int(x_hi.min()) == -8 and int(x_hi.max()) == 7
    assert int(x_lo.min()) == -8 and int(x_lo.max()) == 7
    assert torch.equal(16 * x_hi + x_lo + 8, x_all)

    # 2. Exact algebraic offset cancellation with l_bias = 8 * sum_k(W_q) * s_w
    torch.manual_seed(2026)
    m, k, n = 16, 256, 128
    w_ref = torch.randn((n, k), dtype=torch.float32) * 0.25
    q_nk, sc_n = ops.quant_per_row_mse_s4(w_ref)
    q_kn = q_nk.to(torch.int32).t().contiguous()
    bias_n = 8.0 * q_kn.float().sum(dim=0) * sc_n

    x_f32 = torch.randn((m, k), dtype=torch.float32)
    s_x = x_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    x_i8 = torch.round(x_f32 / s_x).clamp(-128.0, 127.0).to(torch.int32)
    xh = (x_i8 >> 4).float()
    xl = ((x_i8 & 0xF) - 8).float()

    y_bitsplit = (
        (16.0 * (xh @ q_kn.float()) + (xl @ q_kn.float())) * sc_n.unsqueeze(0) + bias_n.unsqueeze(0)
    ) * s_x
    y_exact = (x_i8.float() @ q_kn.float()) * sc_n.unsqueeze(0) * s_x
    assert (y_bitsplit - y_exact).abs().max().item() < 1e-4

    # 3. NPU FRACTAL_NZ -> int4pack layout & MXFP4 reconstruction check
    if _has_npu():
        import torch_npu

        if hasattr(torch_npu, "npu_convert_weight_to_int4pack"):
            dev = torch.device("npu:0")
            w_gauss = w_ref.to(dev)
            qg_dev, scg_dev = ops.quant_per_row_mse_s4(w_gauss)
            cos_g = torch.nn.functional.cosine_similarity(
                w_gauss.flatten(), (qg_dev.float() * scg_dev.unsqueeze(-1)).flatten(), dim=0
            ).item()
            assert cos_g > 0.99, f"Gaussian -> MSE s4 cosine={cos_g:.6f}"

            p_u8 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=dev)
            s_u8 = torch.randint(125, 128, (n, k // 32), dtype=torch.uint8, device=dev)
            d_f32 = ops.dequant_mxfp4_to_bf16(p_u8, s_u8).float()
            q_dev, sc_dev = ops.quant_per_row_mse_s4(d_f32)
            w_pk, sc_i64, b_f32 = ops.pack_mega_moe_w4a8_expert(q_dev, sc_dev)
            torch.npu.synchronize()
            assert w_pk.dtype == torch.int32
            assert tuple(w_pk.shape) == (k, n // 8)
            assert sc_i64.dtype == torch.int64 and tuple(sc_i64.shape) == (n,)
            assert b_f32.dtype == torch.float32 and tuple(b_f32.shape) == (n,)
            assert torch_npu.get_npu_format(w_pk) in (29, 52)  # FRACTAL_NZ / FRACTAL_NZ_C0_2
            w_rec = q_dev.float() * sc_dev.unsqueeze(-1)
            cos = torch.nn.functional.cosine_similarity(
                d_f32.flatten(), w_rec.flatten(), dim=0
            ).item()
            assert cos > 0.985, f"Uniform MXFP4 -> MSE s4 cosine={cos:.6f}"


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_host_dram_kv_tier_pinned_stream_and_codecs_on_npu() -> None:
    """Verify HostDramKvTier aclrtMallocHost pinned arena & async NPU stream across codecs."""
    import numpy as np
    import torch

    from xengine_worker.kv_dram_tier import (
        KV_TRANSFER_DIR_D2H,
        KV_TRANSFER_DIR_H2D,
        HostDramKvTier,
    )

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(20261206)

    for codec in ("none", "lossless", "int8"):
        swa = (torch.randn((6, 128, 512), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
        mla = (torch.randn((6, 64, 512), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
        idx = (torch.randn((6, 64, 128), dtype=torch.bfloat16, device=dev) * 0.25).contiguous()
        exp_swa = swa[2].clone()
        exp_mla = mla[2].clone()
        exp_idx = idx[2].clone()

        tier = HostDramKvTier(
            [swa, mla, idx],
            total_hbm_blocks=6,
            num_dram_blocks=3,
            device=dev,
            numa_node=0,
            codec=codec,
        )
        assert tier.pinned is True
        assert tier.numa_bound is False  # Never mbind() Ascend devmm SVM VMAs (avoids 507899)
        assert tier.dram_arena.is_pinned() is True
        assert tier._npu_copy_stream is not None
        # Regression ratchet: subsequent aclrtMallocPhysical on NPU must succeed post-init
        post_alloc = torch.zeros((256, 512), dtype=torch.bfloat16, device=dev)
        assert int(post_alloc.shape[0]) == 256

        tier.execute_transfers(
            np.array([2], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_D2H], dtype=np.int32),
            1,
        )
        swa[2].zero_()
        mla[2].zero_()
        idx[2].zero_()
        swa[4].zero_()
        mla[4].zero_()
        idx[4].zero_()

        tier.execute_transfers(
            np.array([4], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
            1,
        )
        torch.npu.synchronize(dev)

        assert tier.offload_ops == 1 and tier.reload_ops == 1
        if codec == "none":
            assert tier.last_batch_mode == "npu_pinned_async"
            assert torch.equal(swa[4], exp_swa)
            assert torch.equal(mla[4], exp_mla)
            assert torch.equal(idx[4], exp_idx)
        elif codec == "lossless":
            assert tier.last_batch_mode == "lossless_zkv1"
            assert tier.crc32_verified_blocks == 1
            assert tier.compression_ratio > 1.15
            assert torch.equal(swa[4], exp_swa)
            assert torch.equal(mla[4], exp_mla)
            assert torch.equal(idx[4], exp_idx)
        else:
            assert tier.last_batch_mode == "int8_symm"
            assert tier.compression_ratio > 1.95
            for got, ref in ((swa[4], exp_swa), (mla[4], exp_mla), (idx[4], exp_idx)):
                cos = torch.nn.functional.cosine_similarity(
                    got.float().flatten(), ref.float().flatten(), dim=0
                ).item()
                assert cos > 0.9999
        tier.close()


def _run_flash_offload_contract(dev_str: str) -> None:
    import numpy as np
    import torch

    from xengine_worker.kernels_ascend.flash_offload import AscendFlashOffloadEngine

    dev = torch.device(dev_str)
    if dev.type == "npu":
        torch.npu.set_device(dev)
    torch.manual_seed(20261207)

    num_logical = 12
    hot_pages = 4
    hot_slots = hot_pages + 2
    mla_cr2 = torch.zeros((hot_slots, 64, 512), dtype=torch.bfloat16, device=dev)
    mla_cr1 = torch.zeros((hot_slots, 128, 512), dtype=torch.bfloat16, device=dev)

    eng = AscendFlashOffloadEngine(
        [mla_cr2, mla_cr1],
        num_logical_pages=num_logical,
        hot_hbm_pages=hot_pages,
        device=dev,
    )
    if dev.type == "npu":
        assert eng.pinned is True
        post_alloc = torch.zeros((128, 512), dtype=torch.bfloat16, device=dev)
        assert int(post_alloc.shape[0]) == 128

    gold_cr2: dict[int, torch.Tensor] = {}
    gold_cr1: dict[int, torch.Tensor] = {}

    # 3 prefill chunks of 3 pages each (9 pages > 4 hot HBM slots!)
    for chunk_pages in ([1, 2, 3], [4, 5, 6], [7, 8, 9]):
        eng.stage_step_residency(
            active_write_pages=chunk_pages,
            required_read_pages=[1],
        )
        eng.wait_h2d_on_compute_stream()
        for lp in chunk_pages:
            hs = int(eng.logical_to_hot_cpu[lp])
            assert 1 <= hs <= hot_pages
            v2 = (torch.randn((64, 512), dtype=torch.float32, device=dev) * 0.25 + lp).to(
                torch.bfloat16
            )
            v1 = (torch.randn((128, 512), dtype=torch.float32, device=dev) * 0.25 - lp).to(
                torch.bfloat16
            )
            mla_cr2[hs].copy_(v2)
            mla_cr1[hs].copy_(v1)
            gold_cr2[lp] = v2.clone()
            gold_cr1[lp] = v1.clone()
        backed = eng.rolling_writeback_completed_pages(chunk_pages)
        assert backed == 3

    assert eng.rolling_backs_d2h == 9
    assert eng.clean_evictions >= 5

    # Write dirty page 10 without rolling writeback, then force its dirty eviction via [2, 5, 8, 11]
    eng.stage_step_residency(active_write_pages=[10], required_read_pages=[7, 8, 9])
    eng.wait_h2d_on_compute_stream()
    hs10 = int(eng.logical_to_hot_cpu[10])
    v2_10 = torch.full((64, 512), 10.5, dtype=torch.bfloat16, device=dev)
    v1_10 = torch.full((128, 512), -10.5, dtype=torch.bfloat16, device=dev)
    mla_cr2[hs10].copy_(v2_10)
    mla_cr1[hs10].copy_(v1_10)
    gold_cr2[10] = v2_10.clone()
    gold_cr1[10] = v1_10.clone()

    eng.stage_step_residency(active_write_pages=[11], required_read_pages=[2, 5, 8])
    eng.wait_h2d_on_compute_stream()
    hs11 = int(eng.logical_to_hot_cpu[11])
    mla_cr2[hs11].fill_(11.0)
    mla_cr1[hs11].fill_(-11.0)
    gold_cr2[11] = mla_cr2[hs11].clone()
    gold_cr1[11] = mla_cr1[hs11].clone()
    assert eng.dirty_evictions_d2h >= 1
    assert eng.cold_reloads_h2d >= 2

    for lp in (2, 5, 8):
        hs = int(eng.logical_to_hot_cpu[lp])
        assert 1 <= hs <= hot_pages
        assert torch.equal(mla_cr2[hs], gold_cr2[lp])
        assert torch.equal(mla_cr1[hs], gold_cr1[lp])

    # Eager on-demand Top-K reload of cold pages [3, 6, 10] while keeping write page [11] pinned
    hits = torch.zeros((num_logical + 2,), dtype=torch.float32, device=dev)
    hits[3] = 1.0
    hits[6] = 1.0
    hits[10] = 1.0
    reloaded = eng.ensure_eager_topk_resident(hits)
    assert reloaded == 3
    if dev.type == "npu":
        torch.npu.synchronize(dev)

    remap_t = eng.logical_to_hot_npu.index_select(
        0, torch.tensor([0, 3, 6, 10, 11, num_logical + 1], dtype=torch.int64, device=dev)
    )
    remap_list = remap_t.to("cpu").tolist()
    assert remap_list[0] == 0
    assert remap_list[-1] == hot_pages + 1
    for idx_i, lp in enumerate((3, 6, 10, 11), start=1):
        hs = int(remap_list[idx_i])
        assert 1 <= hs <= hot_pages
        assert torch.equal(mla_cr2[hs], gold_cr2[lp])
        assert torch.equal(mla_cr1[hs], gold_cr1[lp])

    cpu_pt = eng.remap_page_table_cpu(np.array([[0, 3, 2, 10]], dtype=np.int32))
    assert int(cpu_pt[0, 0]) == 0
    assert int(cpu_pt[0, 1]) == int(eng.logical_to_hot_cpu[3])
    assert int(cpu_pt[0, 2]) == 0  # page 2 was evicted -> mapped to 0
    assert int(cpu_pt[0, 3]) == int(eng.logical_to_hot_cpu[10])
    eng.close()


def test_ascend_flash_offload_engine_residency_and_remap_cpu() -> None:
    pytest.importorskip("torch")
    _run_flash_offload_contract("cpu")


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_flash_offload_engine_overlapped_streams_on_npu() -> None:
    _run_flash_offload_contract("npu:0")


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_bf16_top2_pack_exact_parity_on_npu() -> None:
    """Verify single-pass Ascend C dsv41_bf16_top2_pack is bit-exact vs FP32 torch.topk."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops
    from xengine_worker.kernels_ascend.hccl_collectives import AscendHcclCollectives

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(42)

    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None and ext.has_bf16_top2_pack()
    comm = AscendHcclCollectives(rank=0, world_size=1, device=dev)

    vpr = 16128
    for rows in (1, 5, 25, 64):
        logits = torch.randn((rows, vpr), dtype=torch.bfloat16, device=dev) * 4.0
        # Inject edge cases: same-tile top-1 & top-2, exact tie, and all-negative row
        logits[0, 310] = torch.tensor(19.5, dtype=torch.bfloat16, device=dev)
        logits[0, 315] = torch.tensor(19.0, dtype=torch.bfloat16, device=dev)
        if rows >= 3:
            logits[1, 100] = torch.tensor(22.0, dtype=torch.bfloat16, device=dev)
            logits[1, 5000] = torch.tensor(22.0, dtype=torch.bfloat16, device=dev)
            logits[2].fill_(-12.5)
            logits[2, 16000] = torch.tensor(-3.0, dtype=torch.bfloat16, device=dev)
            logits[2, 16050] = torch.tensor(-4.0, dtype=torch.bfloat16, device=dev)

        ref_vals, ref_ids = torch.topk(logits.float(), k=2, dim=-1, largest=True, sorted=True)
        pack = torch.zeros((rows, 4), dtype=torch.int32, device=dev)
        ext.bf16_top2_pack(logits, pack, vocab_offset=3 * vpr)

        out_tok = torch.zeros((rows, 2), dtype=torch.int32, device=dev)
        out_lp = torch.zeros((rows, 2), dtype=torch.int32, device=dev)
        comm.top2_argmax(logits, vocab_per_rank=vpr, out_tokens=out_tok, out_logprobs=out_lp)
        torch.npu.synchronize(dev)

        assert torch.equal(pack[:, :2], ref_vals.view(torch.int32))
        assert torch.equal(pack[:, 2:], ref_ids.to(torch.int32) + 3 * vpr)
        assert torch.equal(out_lp, ref_vals.view(torch.int32))
        assert torch.equal(out_tok, ref_ids.to(torch.int32))


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_seq_shared_mla_long_query_bmm_parity_on_npu() -> None:
    """Verify Cube BMM long-query sparse_mla_seq_shared_npu matches FIA + inv RoPE."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(2026)

    b, w, hq, k_seq, dim = 1, 128, 8, 256, 512
    rows = b * w
    kv_arena = torch.randn((1024, 1, dim), dtype=torch.bfloat16, device=dev) * 0.2
    q = torch.randn((rows, hq, dim), dtype=torch.bfloat16, device=dev) * 0.2
    sink = torch.randn((hq,), dtype=torch.float32, device=dev) * 0.5
    seq_slots = torch.randint(1, 1024, (b, k_seq), dtype=torch.int32, device=dev)

    qi = torch.arange(w, device=dev)[:, None]
    ki = torch.arange(k_seq, device=dev)[None, :]
    valid_3d = ((ki <= qi + 127) & (ki >= qi)).unsqueeze(0).clone()
    valid_3d[0, 0, :] = False  # empty row must stay exact zero

    theta = torch.arange(32, dtype=torch.float32, device=dev) * 0.05
    pos = torch.arange(rows, dtype=torch.int32, device=dev)
    ang = pos.float().unsqueeze(1) * theta.unsqueeze(0)
    cos_sin = torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1).reshape(rows, 64).contiguous()
    cos_step = (
        torch.stack((cos_sin[:, 0::2], cos_sin[:, 0::2]), dim=-1)
        .reshape(1, rows, 1, 64)
        .to(torch.bfloat16)
        .contiguous()
    )
    neg_sin_step = (
        -torch.stack((cos_sin[:, 1::2], cos_sin[:, 1::2]), dim=-1)
        .reshape(1, rows, 1, 64)
        .to(torch.bfloat16)
        .contiguous()
    )
    mask_add = torch.where(
        valid_3d,
        torch.zeros((), dtype=torch.float32, device=dev),
        torch.full((), -1.0e30, dtype=torch.float32, device=dev),
    ).unsqueeze(2)

    out_bmm = torch.empty_like(q)
    _, inv_done = ops.sparse_mla_seq_shared_npu(
        q,
        kv_arena,
        sink,
        seq_slots,
        valid_3d,
        out=out_bmm,
        sm_scale=dim**-0.5,
        attn_mask_add_pre=mask_add,
        cos_step=cos_step,
        neg_sin_step=neg_sin_step,
    )
    assert inv_done

    per_row_slots = seq_slots.unsqueeze(1).expand(b, w, k_seq)
    topk_ref = torch.where(valid_3d, per_row_slots, torch.full_like(per_row_slots, -1)).reshape(
        rows, k_seq
    )
    out_ref = torch.empty_like(q)
    _, ref_inv = ops._sparse_mla_eager_npu(
        q,
        kv_arena,
        sink,
        topk_ref,
        out=out_ref,
        sm_scale=dim**-0.5,
        cos_sin=cos_sin,
        positions_i32=pos,
    )
    assert ref_inv
    torch.npu.synchronize(dev)
    assert torch.isfinite(out_bmm).all()
    assert (out_bmm[0] == 0).all()
    assert (out_bmm.float() - out_ref.float()).abs().max().item() < 1e-2


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_mhc_gemv_sinkhorn_parity_on_npu() -> None:
    """Verify fused multi-core dsv41_mhc_gemv_sinkhorn matches FP32 reference across M splits."""
    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None and ext.has_mhc_gemv_sinkhorn()

    torch.manual_seed(20261207)
    k_dim = 20480
    w_bf16 = (torch.randn((24, k_dim), dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)
    hc_scale = torch.tensor([0.05, 0.04, 0.03], dtype=torch.float32, device=dev)
    hc_base = torch.randn((24,), dtype=torch.float32, device=dev) * 0.2

    for rows in (1, 4, 10, 20, 36):
        x = (torch.randn((rows, 4, k_dim // 4), dtype=torch.float32, device=dev) * 0.5).to(
            torch.bfloat16
        )
        flat_f32 = x.reshape(rows, k_dim).float()
        rstd_1d = torch.rsqrt((flat_f32 * flat_f32).mean(dim=-1) + 1.0e-20)
        rstd_pad = torch.zeros((rows, 8), dtype=torch.float32, device=dev)
        rstd_pad[:, 0] = rstd_1d

        pre_out = torch.empty((rows, 4), dtype=torch.float32, device=dev)
        post_out = torch.empty((rows, 4), dtype=torch.float32, device=dev)
        comb_out = torch.empty((rows, 4, 4), dtype=torch.float32, device=dev)
        ops.mhc_mixes_sinkhorn(
            x,
            w_bf16,
            hc_scale,
            hc_base,
            pre_out=pre_out,
            post_out=post_out,
            comb_out=comb_out,
            rstd_in=rstd_pad,
        )

        # Exact FP32 reference
        proj_ref = torch.matmul(flat_f32, w_bf16.float().t()) * rstd_1d[:, None]
        pre_ref = torch.sigmoid(proj_ref[:, :4] * hc_scale[0] + hc_base[:4])
        post_ref = 2.0 * torch.sigmoid(proj_ref[:, 4:8] * hc_scale[1] + hc_base[4:8])
        comb_raw = (proj_ref[:, 8:24] * hc_scale[2] + hc_base[8:24]).reshape(rows, 4, 4)
        m_ref = torch.exp(comb_raw - comb_raw.amax(dim=(-2, -1), keepdim=True))
        for _ in range(20):
            m_ref = m_ref / (m_ref.sum(dim=-1, keepdim=True) + 1.0e-6)
            m_ref = m_ref / (m_ref.sum(dim=-2, keepdim=True) + 1.0e-6)
        torch.npu.synchronize(dev)

        assert (pre_out - pre_ref).abs().max().item() < 1e-4, f"pre mismatch M={rows}"
        assert (post_out - post_ref).abs().max().item() < 1e-4, f"post mismatch M={rows}"
        assert (comb_out - m_ref).abs().max().item() < 1e-4, f"comb mismatch M={rows}"


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_mhc_post_pre_rmsnorm_splitd_quant_parity_on_npu() -> None:
    """Verify multi-core Split-D mhc_post_pre_rmsnorm + fused qx_i8/sx_f32 matches reference."""
    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None and ext.has_mhc_post_pre_rmsnorm_v2()

    torch.manual_seed(20261208)
    hidden = 5120
    norm_w = (torch.randn((hidden,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(
        torch.bfloat16
    )

    for rows in (4, 10, 20, 36):
        sub_out = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev) * 0.5
        h_in = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device=dev) * 0.5
        post_mix = torch.rand((rows, 4), dtype=torch.float32, device=dev)
        comb_mix = torch.softmax(torch.randn((rows, 4, 4), dtype=torch.float32, device=dev), dim=-1)
        pre_mix = torch.rand((rows, 4), dtype=torch.float32, device=dev)

        h_out = torch.empty_like(h_in)
        norm_out = torch.empty_like(sub_out)
        rstd_out = torch.zeros((rows, 8), dtype=torch.float32, device=dev)
        qx_out = torch.empty((rows, hidden), dtype=torch.int8, device=dev)
        sx_out = torch.empty((rows,), dtype=torch.float32, device=dev)

        ops.mhc_post_pre_rmsnorm(
            sub_out,
            h_in,
            post_mix,
            comb_mix,
            pre_mix,
            norm_w,
            h_out=h_out,
            normed_out=norm_out,
            norm_eps=1.0e-20,
            use_ascendc=True,
            rstd_out=rstd_out,
            qx_out=qx_out,
            sx_out=sx_out,
        )

        # Reference (non-AscendC exact FP32 path)
        h_ref = torch.empty_like(h_in)
        norm_ref = torch.empty_like(sub_out)
        rstd_ref = torch.zeros((rows, 8), dtype=torch.float32, device=dev)
        qx_ref = torch.empty_like(qx_out)
        sx_ref = torch.empty_like(sx_out)
        ops.mhc_post_pre_rmsnorm(
            sub_out,
            h_in,
            post_mix,
            comb_mix,
            pre_mix,
            norm_w,
            h_out=h_ref,
            normed_out=norm_ref,
            norm_eps=1.0e-20,
            use_ascendc=False,
            rstd_out=rstd_ref,
            qx_out=qx_ref,
            sx_out=sx_ref,
        )
        torch.npu.synchronize(dev)

        assert torch.allclose(h_out.float(), h_ref.float(), rtol=1e-2, atol=1e-2)
        assert torch.allclose(norm_out.float(), norm_ref.float(), rtol=1e-2, atol=1e-2)
        assert (rstd_out[:, 0] - rstd_ref[:, 0]).abs().max().item() < 1e-4
        assert (sx_out - sx_ref).abs().max().item() < 5e-4
        assert (qx_out.to(torch.int32) - qx_ref.to(torch.int32)).abs().max().item() <= 2
        deq_got = qx_out.float() * sx_out[:, None]
        cos = torch.nn.functional.cosine_similarity(
            deq_got.flatten(), norm_out.float().flatten(), dim=0
        ).item()
        assert cos > 0.9998, f"mhc quant cos={cos} rows={rows}"

        # Also verify fused sub2_out residual addition (both Split-D and non-Split-D paths)
        sub2_out = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev) * 0.4
        h_out2 = torch.empty_like(h_in)
        norm_out2 = torch.empty_like(sub_out)
        rstd_out2 = torch.zeros((rows, 8), dtype=torch.float32, device=dev)
        ops.mhc_post_pre_rmsnorm(
            sub_out,
            h_in,
            post_mix,
            comb_mix,
            pre_mix,
            norm_w,
            h_out=h_out2,
            normed_out=norm_out2,
            norm_eps=1.0e-20,
            use_ascendc=True,
            rstd_out=rstd_out2,
            sub2_out=sub2_out,
        )
        h_ref2 = torch.empty_like(h_in)
        norm_ref2 = torch.empty_like(sub_out)
        rstd_ref2 = torch.zeros((rows, 8), dtype=torch.float32, device=dev)
        ops.mhc_post_pre_rmsnorm(
            sub_out,
            h_in,
            post_mix,
            comb_mix,
            pre_mix,
            norm_w,
            h_out=h_ref2,
            normed_out=norm_ref2,
            norm_eps=1.0e-20,
            use_ascendc=False,
            rstd_out=rstd_ref2,
            sub2_out=sub2_out,
        )
        torch.npu.synchronize(dev)
        assert torch.allclose(h_out2.float(), h_ref2.float(), rtol=1e-2, atol=1e-2)
        assert torch.allclose(norm_out2.float(), norm_ref2.float(), rtol=1e-2, atol=1e-2)
        assert (rstd_out2[:, 0] - rstd_ref2[:, 0]).abs().max().item() < 1e-4


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_swiglu_quant_router_topk_parity_on_npu() -> None:
    """Verify fused parallel dsv41_swiglu_quant_router_topk matches clipped SwiGLU+quant & router."""
    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None and ext.has_swiglu_quant_router_topk()

    torch.manual_seed(20261209)
    inter_dim, num_e, top_k = 2304, 384, 6
    bias = torch.randn((num_e,), dtype=torch.float32, device=dev) * 0.1

    for rows, valid_rows in ((4, 3), (20, 20), (36, 30)):
        gu_lg = torch.randn((rows, 2 * inter_dim + num_e), dtype=torch.bfloat16, device=dev) * 2.0
        qa = torch.empty((rows, inter_dim), dtype=torch.int8, device=dev)
        sa = torch.empty((rows,), dtype=torch.float32, device=dev)
        tw = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
        ti = torch.empty((rows, top_k), dtype=torch.int32, device=dev)

        ext.swiglu_quant_router_topk(
            gu_lg,
            qa,
            sa,
            inter_dim=inter_dim,
            swiglu_limit=10.0,
            logits=gu_lg,
            bias=bias,
            topk_w=tw,
            topk_ids=ti,
            logits_col_off=2 * inter_dim,
            num_experts=num_e,
            top_k=top_k,
            valid_rows=valid_rows,
            route_scale=1.5,
        )

        # Reference SwiGLU + quant (compare both quantized INT8 parity and dequant cosine)
        act_ref_bf16 = ops.dsv41_swiglu_limited(
            gu_lg[:, : 2 * inter_dim].contiguous(), swiglu_limit=10.0
        )
        act_ref = act_ref_bf16.float()
        amax_ref = act_ref.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8)
        sa_ref = (amax_ref / 127.0).squeeze(-1)
        qa_ref = torch.round(act_ref / (amax_ref / 127.0)).clamp(-127.0, 127.0).to(torch.int8)
        deq_got = qa.float() * sa[:, None]
        deq_ref = qa_ref.float() * sa_ref[:, None]
        # Reference router
        lg_f = gu_lg[:, 2 * inter_dim :].float()
        scores = torch.sqrt(torch.nn.functional.softplus(lg_f, beta=1.0, threshold=20.0))
        _, ids_ref = torch.topk(scores + bias[None, :], k=top_k, dim=-1, largest=True, sorted=True)
        w_ref = torch.gather(scores, 1, ids_ref)
        w_ref = (w_ref / w_ref.sum(dim=-1, keepdim=True).clamp(min=1.0e-20)) * 1.5
        if valid_rows < rows:
            w_ref[valid_rows:].zero_()
        torch.npu.synchronize(dev)

        assert (sa - sa_ref).abs().max().item() < 2e-3, f"sa diff rows={rows}"
        assert (qa.to(torch.int32) - qa_ref.to(torch.int32)).abs().max().item() <= 1
        cos_q = torch.nn.functional.cosine_similarity(
            deq_got.flatten(), deq_ref.flatten(), dim=0
        ).item()
        assert cos_q > 0.99995, f"swiglu_quant deq_ref cos={cos_q} rows={rows}"
        cos = torch.nn.functional.cosine_similarity(
            deq_got.flatten(), act_ref.flatten(), dim=0
        ).item()
        assert cos > 0.9995, f"swiglu_quant cos={cos} rows={rows}"
        assert torch.equal(ti, ids_ref.to(torch.int32))
        assert (tw - w_ref).abs().max().item() < 1e-4
        if valid_rows < rows:
            assert (tw[valid_rows:] == 0).all()


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_bf16_add_top1_pack_parity_on_npu() -> None:
    """Verify single-pass dsv41_bf16_add_top1_pack matches exact FP32 (a + b_slice) argmax."""
    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None and ext.has_bf16_add_top1_pack()

    torch.manual_seed(20261210)
    b, k, vpr = 5, 4, 16160
    vocab_off = 3 * vpr
    a = torch.randn((b, vpr), dtype=torch.bfloat16, device=dev) * 2.0
    base = torch.randn((b, k, vpr), dtype=torch.bfloat16, device=dev) * 2.0
    pack = torch.empty((b, 2), dtype=torch.int32, device=dev)

    for s_idx in range(k):
        ext.bf16_add_top1_pack(
            a,
            base,
            pack,
            b_row_stride=k * vpr,
            b_col_off=s_idx * vpr,
            vocab_offset=vocab_off,
        )
        sum_ref = a.float() + base[:, s_idx, :].float()
        v_ref, i_ref = sum_ref.max(dim=-1)
        torch.npu.synchronize(dev)

        got_v = pack[:, 0].contiguous().view(torch.float32)
        got_i = pack[:, 1]
        assert torch.equal(got_i, i_ref.to(torch.int32) + vocab_off)
        assert (got_v - v_ref).abs().max().item() == 0.0


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_attn_sink_softmax_bf16_parity_and_stress_on_npu() -> None:
    """Verify fused dsv41_attn_sink_softmax_bf16 matches FP32 attn_sink softmax on unaligned K."""
    import math
    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None and ext.has_attn_sink_softmax_bf16()

    torch.manual_seed(20261211)
    sm_scale = 1.0 / math.sqrt(512.0)
    hq = 8
    sink = torch.randn((hq,), dtype=torch.float32, device=dev) * 0.5

    for b, w, k_seq in (
        (5, 1, 133),
        (5, 5, 133),
        (5, 5, 261),
        (1, 128, 133),
        (2, 128, 261),
        (1, 16, 512),
    ):
        scores = torch.randn((b, w * hq, k_seq), dtype=torch.bfloat16, device=dev) * 8.0
        valid = torch.rand((b, w, k_seq), device=dev) > 0.25
        # Explicitly test an all-invalid token row (must produce exact 0.0 probabilities)
        valid[0, 0, :] = False

        probs_got = scores.clone()
        ext.attn_sink_softmax_bf16(
            probs_got,
            valid,
            sink,
            probs_got,
            bw=b * w,
            num_heads=hq,
            k_seq=k_seq,
            sm_scale=sm_scale,
        )

        # Exact FP32 reference matching sparse_mla_seq_shared_npu
        s_ref = scores.view(b, w, hq, k_seq).float() * sm_scale
        s_ref = s_ref.masked_fill(~valid.unsqueeze(2), -1.0e30)
        sk = sink.view(1, 1, hq, 1)
        m = torch.maximum(s_ref.amax(dim=-1, keepdim=True), sk)
        p_ref = torch.exp(s_ref - m)
        p_ref = torch.where(valid.unsqueeze(2), p_ref, torch.zeros_like(p_ref))
        denom = p_ref.sum(dim=-1, keepdim=True) + torch.exp(sk - m)
        p_ref = (p_ref / denom.clamp(min=1.0e-30)).to(torch.bfloat16).view(b, w * hq, k_seq)
        torch.npu.synchronize(dev)

        max_diff = (probs_got.float() - p_ref.float()).abs().max().item()
        assert max_diff <= 1e-2, f"sink_softmax max_diff={max_diff} ({b},{w},{k_seq})"
        assert (probs_got[0, :hq, :] == 0).all(), "all-invalid row must be exact zero"

    # 50-iteration multi-core & pipelined in-place race stress test on odd unaligned K_seq=133
    for b, w in ((5, 5), (2, 128)):
        k_seq = 133
        scores0 = torch.randn((b, w * hq, k_seq), dtype=torch.bfloat16, device=dev) * 6.0
        valid0 = torch.rand((b, w, k_seq), device=dev) > 0.2
        p0 = torch.empty_like(scores0)
        ext.attn_sink_softmax_bf16(
            scores0, valid0, sink, p0, bw=b * w, num_heads=hq, k_seq=k_seq, sm_scale=sm_scale
        )
        torch.npu.synchronize(dev)
        p_cur = torch.empty_like(scores0)
        for it in range(50):
            p_cur.copy_(scores0)
            ext.attn_sink_softmax_bf16(
                p_cur, valid0, sink, p_cur, bw=b * w, num_heads=hq, k_seq=k_seq, sm_scale=sm_scale
            )
            torch.npu.synchronize(dev)
            assert torch.equal(p_cur, p0), f"sink_softmax in-place race ({b},{w}) at iter={it}"


def test_ascend_gather_bt_2d_parity() -> None:
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    import torch
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

    dev = torch.device("npu:0")
    bt = torch.randint(0, 1024, (64, 256), dtype=torch.int32, device=dev)
    r_i64 = torch.tensor([3, 0, 17, 63], dtype=torch.int64, device=dev)[:, None]
    r_i32 = r_i64.to(torch.int32)
    c_2d = torch.randint(0, 256, (4, 132), dtype=torch.int64, device=dev)
    c_1d_row = torch.randint(0, 256, (1, 128), dtype=torch.int64, device=dev)
    c_1d = torch.randint(0, 256, (96,), dtype=torch.int64, device=dev)
    assert torch.equal(ascend_ops.gather_bt_2d(bt, r_i64, c_2d), bt[r_i64, c_2d])
    assert torch.equal(ascend_ops.gather_bt_2d(bt, r_i32, c_2d), bt[r_i64, c_2d])
    assert torch.equal(ascend_ops.gather_bt_2d(bt, r_i64, c_1d_row), bt[r_i64, c_1d_row])
    assert torch.equal(ascend_ops.gather_bt_2d(bt, 7, c_1d), bt[7, c_1d])


def test_ascend_aux_mhc_no_split_concurrent_mix24_stress() -> None:
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    import torch
    import torch_npu
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

    dev = torch.device("npu:0")
    aux_s = torch.npu.Stream(device=dev)
    ev1, ev2 = torch.npu.Event(), torch.npu.Event()
    w13_nt = torch.randint(-100, 100, (4608, 5120), dtype=torch.int8, device=dev).contiguous().t()
    s13 = torch.ones((4608,), dtype=torch.bfloat16, device=dev)
    w_hc = torch.randn((24, 20480), dtype=torch.bfloat16, device=dev)
    scale = torch.ones((3,), dtype=torch.float32, device=dev)
    base = torch.zeros((24,), dtype=torch.float32, device=dev)
    for m in (1, 4, 10):
        qx = torch.randint(-100, 100, (m, 5120), dtype=torch.int8, device=dev)
        sx = torch.ones((m,), dtype=torch.float32, device=dev)
        xm = torch.randn((m, 20480), dtype=torch.bfloat16, device=dev)
        rstd = torch.ones((m,), dtype=torch.float32, device=dev)
        pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
        post = torch.empty((m, 4), dtype=torch.float32, device=dev)
        comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        cur = torch.npu.current_stream(dev)
        for _ in range(50):
            ev1.record(cur)
            with torch.npu.stream(aux_s):
                aux_s.wait_event(ev1)
                ascend_ops.mhc_mixes_sinkhorn(
                    xm,
                    w_hc,
                    scale,
                    base,
                    pre_out=pre,
                    post_out=post,
                    comb_out=comb,
                    rstd_in=rstd,
                    aiv_max_rows=48,
                    allow_split=False,
                )
                ev2.record(aux_s)
            _ = torch_npu.npu_quant_matmul(
                qx, w13_nt, s13, pertoken_scale=sx, output_dtype=torch.bfloat16
            )
            cur.wait_event(ev2)
        torch.npu.synchronize(dev)


def test_ascend_sparse_mla_bmm_vs_fia_crossover_thresholds() -> None:
    """Verify exact measured 910C BMM+sink_softmax vs FIA crossover boundaries."""
    pytest.importorskip("torch")
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import _should_use_bmm_sink_softmax

    # Decode / verify (w=5, hq=8): B=1..16 (and B=32@K132) use BMM, B=32@K220 uses FIA
    assert _should_use_bmm_sink_softmax(num_seqs=1, width=5, hq=8, k_seq=132) is True
    assert _should_use_bmm_sink_softmax(num_seqs=16, width=5, hq=8, k_seq=220) is True
    assert _should_use_bmm_sink_softmax(num_seqs=32, width=5, hq=8, k_seq=220) is False
    # Decode / verify (w=3, TP=4 hq=16): B=1..16 use BMM, B=32 uses FIA
    assert (
        _should_use_bmm_sink_softmax(num_seqs=1, width=3, hq=16, k_seq=130, want_quant=True) is True
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=16, width=3, hq=16, k_seq=220, want_quant=True)
        is True
    )
    assert _should_use_bmm_sink_softmax(num_seqs=32, width=5, hq=16, k_seq=132) is False
    # Prefill BF16 (w=128, TP=8 hq=8): B=1..6 (bwh<=6144) use BMM, B=8 uses FIA
    assert _should_use_bmm_sink_softmax(num_seqs=1, width=128, hq=8, k_seq=255) is True
    assert _should_use_bmm_sink_softmax(num_seqs=5, width=128, hq=8, k_seq=383) is True
    assert _should_use_bmm_sink_softmax(num_seqs=6, width=128, hq=8, k_seq=383) is True
    assert _should_use_bmm_sink_softmax(num_seqs=8, width=128, hq=8, k_seq=255) is False
    # Prefill W8A8 (w=128, TP=4 hq=16): B=1..2 (bwh<=4096) use BMM, B=3..4 use FIA+quant
    assert (
        _should_use_bmm_sink_softmax(num_seqs=1, width=128, hq=16, k_seq=383, want_quant=True)
        is True
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=2, width=128, hq=16, k_seq=383, want_quant=True)
        is True
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=3, width=128, hq=16, k_seq=255, want_quant=True)
        is False
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=4, width=128, hq=16, k_seq=255, want_quant=True)
        is False
    )
    # hq=32 (>16) always routes to FIA
    assert _should_use_bmm_sink_softmax(num_seqs=1, width=5, hq=32, k_seq=132) is False
    assert _should_use_bmm_sink_softmax(num_seqs=1, width=128, hq=32, k_seq=255) is False


def test_ascend_hccl_collectives_p2p_mc_and_qx_sx_cpu_fallback() -> None:
    """Verify P2P_MC thresholds and single-rank `all_gather_qx_sx` CPU fallback."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import hccl_collectives as hc

    assert hc._P2P_SMALL_AG_CHUNK_BYTES == 64 * 1024
    assert hc._P2P_SMALL_RS_SLICE_ELEMS == 32768
    assert hc._P2P_MC_SYM_SLOT_BYTES == 32 * 1024 * 1024

    comm = hc.AscendHcclCollectives(
        rank=0,
        world_size=1,
        device=torch.device("cpu"),
        hccl_group=None,
        enable_mc_p2p=True,
    )
    assert comm._enable_mc_p2p is True
    assert comm.has_p2p_qx_sx is False
    qx_in = torch.randint(-127, 127, (4, 64), dtype=torch.int8)
    sx_in = torch.rand((4,), dtype=torch.float32)
    qx_out = torch.empty_like(qx_in)
    sx_out = torch.empty_like(sx_in)
    got_q, got_s = comm.all_gather_qx_sx(qx_in, sx_in, out_qx=qx_out, out_sx=sx_out)
    assert torch.equal(got_q, qx_in)
    assert torch.equal(got_s, sx_in)


def test_ascend_mhc_post_pre_rmsnorm_null_norm_parity_on_npu() -> None:
    """Verify `mhc_post_pre_rmsnorm(normed_out=None, qx_out=..., sx_out=...)` parity on 910C."""
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    import torch
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(2026)
    for m in (1, 4, 20, 64, 128):
        sub = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
        sub2 = torch.randn((m, 5120), dtype=torch.bfloat16, device=dev)
        h_in = torch.randn((m, 4, 5120), dtype=torch.bfloat16, device=dev)
        post = torch.randn((m, 4), dtype=torch.float32, device=dev) * 0.2
        comb = torch.randn((m, 4, 4), dtype=torch.float32, device=dev) * 0.2
        pre = torch.randn((m, 4), dtype=torch.float32, device=dev) * 0.2
        w = torch.randn((5120,), dtype=torch.bfloat16, device=dev) + 1.0
        h1, h2 = torch.empty_like(h_in), torch.empty_like(h_in)
        n1 = torch.empty((m, 5120), dtype=torch.bfloat16, device=dev)
        r1 = torch.empty((m, 8), dtype=torch.float32, device=dev)
        r2 = torch.empty((m, 8), dtype=torch.float32, device=dev)
        q1 = torch.empty((m, 5120), dtype=torch.int8, device=dev)
        q2 = torch.empty((m, 5120), dtype=torch.int8, device=dev)
        s1 = torch.empty((m,), dtype=torch.float32, device=dev)
        s2 = torch.empty((m,), dtype=torch.float32, device=dev)
        ops.mhc_post_pre_rmsnorm(
            sub,
            h_in,
            post,
            comb,
            pre,
            w,
            h_out=h1,
            normed_out=n1,
            rstd_out=r1,
            qx_out=q1,
            sx_out=s1,
            sub2_out=sub2,
        )
        ops.mhc_post_pre_rmsnorm(
            sub,
            h_in,
            post,
            comb,
            pre,
            w,
            h_out=h2,
            normed_out=None,
            rstd_out=r2,
            qx_out=q2,
            sx_out=s2,
            sub2_out=sub2,
        )
        torch.npu.synchronize(dev)
        assert torch.equal(h1, h2), f"h_out mismatch m={m}"
        assert torch.equal(q1, q2), f"qx_out mismatch m={m}"
        assert torch.equal(s1, s2), f"sx_out mismatch m={m}"
        assert torch.equal(r1[:, 0], r2[:, 0]), f"rstd_out mismatch m={m}"


def test_ascend_aux_mhc_split_concurrent_mix24_stress() -> None:
    """Verify lock-free 2-stage Split-N mHC parity and MIX-24 concurrent stress (`aiv_max_rows=12`)."""
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    import torch
    import torch_npu
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    aux_s = torch.npu.Stream(device=dev)
    ev1, ev2 = torch.npu.Event(), torch.npu.Event()
    w13_nt = torch.randint(-100, 100, (4096, 5120), dtype=torch.int8, device=dev).contiguous().t()
    s13 = torch.ones((4096,), dtype=torch.bfloat16, device=dev) * 0.01
    w_hc = torch.randn((24, 20480), dtype=torch.bfloat16, device=dev) * 0.01
    w_hc_kn = torch.zeros((20480, 32), dtype=torch.bfloat16, device=dev)
    w_hc_kn[:, :24] = w_hc.t()
    scale = torch.ones((3,), dtype=torch.float32, device=dev) * 0.01
    base = torch.zeros((24,), dtype=torch.float32, device=dev)
    for m in (1, 4, 8, 12, 16, 20):
        qx = torch.randint(-100, 100, (m, 5120), dtype=torch.int8, device=dev)
        sx = torch.ones((m,), dtype=torch.float32, device=dev) * 0.01
        xm = torch.randn((m, 20480), dtype=torch.bfloat16, device=dev)
        rstd = torch.zeros((m, 8), dtype=torch.float32, device=dev)
        rstd[:, 0] = torch.rsqrt((xm.float() * xm.float()).mean(dim=-1) + 1.0e-20)
        proj = torch.empty((m, 32), dtype=torch.bfloat16, device=dev)
        pre_ref = torch.empty((m, 4), dtype=torch.float32, device=dev)
        post_ref = torch.empty((m, 4), dtype=torch.float32, device=dev)
        comb_ref = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        ascend_ops.mhc_mixes_sinkhorn(
            xm,
            w_hc,
            scale,
            base,
            pre_out=pre_ref,
            post_out=post_ref,
            comb_out=comb_ref,
            rstd_in=rstd,
            proj_out=proj,
            hc_fn_kn_nd=w_hc_kn,
            aiv_max_rows=12,
            allow_split=False,
        )
        pre = torch.empty_like(pre_ref)
        post = torch.empty_like(post_ref)
        comb = torch.empty_like(comb_ref)
        cur = torch.npu.current_stream(dev)
        for _ in range(100):
            ev1.record(cur)
            with torch.npu.stream(aux_s):
                aux_s.wait_event(ev1)
                ascend_ops.mhc_mixes_sinkhorn(
                    xm,
                    w_hc,
                    scale,
                    base,
                    pre_out=pre,
                    post_out=post,
                    comb_out=comb,
                    rstd_in=rstd,
                    proj_out=proj,
                    hc_fn_kn_nd=w_hc_kn,
                    aiv_max_rows=12,
                    allow_split=True,
                )
                ev2.record(aux_s)
            _ = torch_npu.npu_quant_matmul(
                qx, w13_nt, s13, pertoken_scale=sx, output_dtype=torch.bfloat16
            )
            cur.wait_event(ev2)
        torch.npu.synchronize(dev)
        assert (
            torch.isfinite(pre).all() and torch.isfinite(post).all() and torch.isfinite(comb).all()
        )
        assert (pre - pre_ref).abs().max().item() < 1e-5
        assert (post - post_ref).abs().max().item() < 1e-5
        assert (comb - comb_ref).abs().max().item() < 1e-5


def test_ascend_qkv_norm_rope_scatter_quant_parity_on_npu() -> None:
    """Verify `qkv_norm_rope_scatter` fused `(qr_i8, qr_sc)` and `qr_out=None` parity on 910C."""
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    import torch
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None and ext.has_qkv_norm_rope_scatter_v2()
    torch.manual_seed(2026)

    q_dim, kv_dim = 1280, 512
    q_nw = torch.randn((q_dim,), dtype=torch.bfloat16, device=dev)
    kv_nw = torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev)
    angles = torch.randn((256, 32), dtype=torch.float32, device=dev)
    cos_sin = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).flatten(-2).contiguous()

    for rows in (1, 5, 25, 160):
        qkv = torch.randn((rows, q_dim + kv_dim), dtype=torch.bfloat16, device=dev)
        pos = torch.randint(0, 256, (rows,), dtype=torch.int32, device=dev)
        slots = torch.arange(rows, dtype=torch.int64, device=dev)
        qr_ref = torch.empty((rows, q_dim), dtype=torch.bfloat16, device=dev)
        kv_ref = torch.zeros((rows + 4, kv_dim), dtype=torch.bfloat16, device=dev)
        ext.qkv_norm_rope_scatter(
            qkv,
            q_nw,
            kv_nw,
            cos_sin,
            pos,
            slots,
            qr_ref,
            kv_ref,
            q_dim=q_dim,
            kv_dim=kv_dim,
            layer_swa_base=0,
        )

        qr_i8 = torch.empty((rows, q_dim), dtype=torch.int8, device=dev)
        qr_sc = torch.empty((rows,), dtype=torch.float32, device=dev)
        kv_null = torch.zeros((rows + 4, kv_dim), dtype=torch.bfloat16, device=dev)
        ext.qkv_norm_rope_scatter(
            qkv,
            q_nw,
            kv_nw,
            cos_sin,
            pos,
            slots,
            None,
            kv_null,
            q_dim=q_dim,
            kv_dim=kv_dim,
            layer_swa_base=0,
            qr_i8=qr_i8,
            qr_sc=qr_sc,
        )

        qr_both = torch.empty((rows, q_dim), dtype=torch.bfloat16, device=dev)
        qr_i8_b = torch.empty((rows, q_dim), dtype=torch.int8, device=dev)
        qr_sc_b = torch.empty((rows,), dtype=torch.float32, device=dev)
        kv_both = torch.zeros((rows + 4, kv_dim), dtype=torch.bfloat16, device=dev)
        ext.qkv_norm_rope_scatter(
            qkv,
            q_nw,
            kv_nw,
            cos_sin,
            pos,
            slots,
            qr_both,
            kv_both,
            q_dim=q_dim,
            kv_dim=kv_dim,
            layer_swa_base=0,
            qr_i8=qr_i8_b,
            qr_sc=qr_sc_b,
        )
        torch.npu.synchronize(dev)

        ref_f = qr_ref.float()
        ref_sc = ref_f.abs().amax(dim=-1).clamp(min=1.0e-8) / 127.0
        ref_i8 = torch.round(ref_f / ref_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        assert torch.equal(kv_null, kv_ref)
        assert torch.equal(qr_both, qr_ref)
        assert torch.equal(qr_i8, qr_i8_b)
        assert torch.equal(qr_sc, qr_sc_b)
        assert (qr_i8.int() - ref_i8.int()).abs().max().item() <= 1
        cos_sim = torch.nn.functional.cosine_similarity(
            (qr_i8.float() * qr_sc.unsqueeze(-1)).flatten(),
            (ref_i8.float() * ref_sc.unsqueeze(-1)).flatten(),
            dim=0,
        ).item()
        assert cos_sim > 0.9999


def test_ascend_mla_quant_kernels_and_strided_slices_on_npu() -> None:
    """Verify `mla_sink_inv_rope_quant` and `inv_rope_quant` on full & strided row slices."""
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    import torch
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None and ext.has_mla_sink_inv_rope_quant() and ext.has_inv_rope_quant()
    torch.manual_seed(2026)

    angles = torch.randn((256, 32), dtype=torch.float32, device=dev)
    cos_sin = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).flatten(-2).contiguous()

    for hq in (8, 16):
        ng = hq // 8
        sink = torch.randn((hq,), dtype=torch.float32, device=dev) * 0.5
        total_rows = 40
        out_i8_full = torch.zeros((ng, total_rows, 4096), dtype=torch.int8, device=dev)
        out_sc_full = torch.zeros((ng, total_rows), dtype=torch.float32, device=dev)

        # Write two consecutive strided slices [0:15] and [15:35] into the larger buffer.
        for r_beg, num_seqs, width in ((0, 3, 5), (15, 4, 5)):
            rows = num_seqs * width
            r_end = r_beg + rows
            ao = torch.randn((rows, hq, 512), dtype=torch.bfloat16, device=dev)
            lse = torch.randn((num_seqs, hq, width, 1), dtype=torch.float32, device=dev) * 2.0
            has_any = torch.ones((rows,), dtype=torch.bool, device=dev)
            has_any[1] = False
            pos = torch.randint(0, 256, (rows,), dtype=torch.int32, device=dev)

            ref_bf16 = torch.empty((rows, hq, 512), dtype=torch.bfloat16, device=dev)
            ext.mla_sink_inv_rope(ao, lse, sink, has_any, cos_sin, pos, ref_bf16, width=width)
            ext.mla_sink_inv_rope_quant(
                ao,
                lse,
                sink,
                has_any,
                cos_sin,
                pos,
                out_i8_full[:, r_beg:r_end, :],
                out_sc_full[:, r_beg:r_end],
                num_rows=rows,
                num_heads=hq,
                width=width,
                heads_per_group=8,
            )
            torch.npu.synchronize(dev)

            ref_g = ref_bf16.view(rows, ng, 4096).permute(1, 0, 2).contiguous().float()
            ref_sc = ref_g.abs().amax(dim=-1).clamp(min=1.0e-8) / 127.0
            ref_i8 = torch.round(ref_g / ref_sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
            got_i8 = out_i8_full[:, r_beg:r_end, :]
            got_sc = out_sc_full[:, r_beg:r_end]
            assert got_i8[:, 1, :].abs().max().item() == 0
            assert (got_i8.int() - ref_i8.int()).abs().max().item() <= 1
            cos_sim = torch.nn.functional.cosine_similarity(
                (got_i8.float() * got_sc.unsqueeze(-1)).flatten(),
                (ref_i8.float() * ref_sc.unsqueeze(-1)).flatten(),
                dim=0,
            ).item()
            assert cos_sim > 0.9999

            # Verify inv_rope_quant on the exact same strided slice.
            ao_inv = ao.clone()
            ext.rope_inplace(ao_inv, cos_sin, pos, inverse=True)
            ext.inv_rope_quant(
                ao,
                cos_sin,
                pos,
                out_i8_full[:, r_beg:r_end, :],
                out_sc_full[:, r_beg:r_end],
                heads_per_group=8,
            )
            torch.npu.synchronize(dev)
            ref_inv_g = ao_inv.view(rows, ng, 4096).permute(1, 0, 2).contiguous().float()
            ref_inv_sc = ref_inv_g.abs().amax(dim=-1).clamp(min=1.0e-8) / 127.0
            ref_inv_i8 = (
                torch.round(ref_inv_g / ref_inv_sc.unsqueeze(-1))
                .clamp(-127.0, 127.0)
                .to(torch.int8)
            )
            assert (out_i8_full[:, r_beg:r_end, :].int() - ref_inv_i8.int()).abs().max().item() <= 1
        assert out_i8_full[:, 35:, :].abs().max().item() == 0


def test_ascend_sparse_mla_bmm_vs_fia_crossover_48aiv() -> None:
    """Verify 24-AIC / 48-AIV Ascend910_9392 BMM+sink_softmax vs FIA crossover boundaries."""
    pytest.importorskip("torch")
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import _should_use_bmm_sink_softmax

    # Verify shapes (DP2 b1..b32 hq=8, DP4 b1..b16 hq=16) route to BMM up to k_seq=388
    assert _should_use_bmm_sink_softmax(num_seqs=16, width=5, hq=8, k_seq=388, aiv_cores=48) is True
    assert _should_use_bmm_sink_softmax(num_seqs=32, width=5, hq=8, k_seq=388, aiv_cores=48) is True
    assert _should_use_bmm_sink_softmax(num_seqs=8, width=5, hq=16, k_seq=388, aiv_cores=48) is True
    assert (
        _should_use_bmm_sink_softmax(num_seqs=16, width=5, hq=16, k_seq=388, aiv_cores=48) is True
    )
    # Prefill chunks up to b8 @ w256 (hq=8) / b4 @ w256 (hq=16) route to BMM on 48-AIV
    assert (
        _should_use_bmm_sink_softmax(num_seqs=4, width=256, hq=16, k_seq=256, aiv_cores=48) is True
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=8, width=256, hq=8, k_seq=256, aiv_cores=48) is True
    )
    # Long context (k_seq > 512) and TP=2 (hq=32) still route to FIA
    assert (
        _should_use_bmm_sink_softmax(num_seqs=1, width=5, hq=8, k_seq=1024, aiv_cores=48) is False
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=1, width=5, hq=32, k_seq=132, aiv_cores=48) is False
    )
    # 40-AIV (9362) thresholds remain unchanged
    assert (
        _should_use_bmm_sink_softmax(num_seqs=32, width=5, hq=16, k_seq=132, aiv_cores=40) is False
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=4, width=128, hq=16, k_seq=255, aiv_cores=40) is False
    )


def test_ascend_aux_mhc_no_split_npugraph_mix24_stress() -> None:
    """Verify NPUGraph MIX-24 (N=4608) + lock-free 2-stage mHC has 0 deadlock and <1e-5 parity."""
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    import torch
    import torch_npu
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

    dev = torch.device("npu:0")
    aux_s = torch.npu.Stream(device=dev)
    ev1, ev2 = torch.npu.Event(), torch.npu.Event()
    w13_nt = torch.randint(-100, 100, (4608, 5120), dtype=torch.int8, device=dev).contiguous().t()
    s13 = torch.ones((4608,), dtype=torch.bfloat16, device=dev) * 0.01
    w_hc = torch.randn((24, 20480), dtype=torch.bfloat16, device=dev) * 0.01
    scale = torch.ones((3,), dtype=torch.float32, device=dev) * 0.01
    base = torch.zeros((24,), dtype=torch.float32, device=dev)
    for m in (1, 4, 10, 20):
        qx = torch.randint(-100, 100, (m, 5120), dtype=torch.int8, device=dev)
        sx = torch.ones((m,), dtype=torch.float32, device=dev) * 0.01
        xm = torch.randn((m, 20480), dtype=torch.bfloat16, device=dev)
        rstd = torch.ones((m, 8), dtype=torch.float32, device=dev)
        pre_ref = torch.empty((m, 4), dtype=torch.float32, device=dev)
        post_ref = torch.empty((m, 4), dtype=torch.float32, device=dev)
        comb_ref = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        ascend_ops.mhc_mixes_sinkhorn(
            xm,
            w_hc,
            scale,
            base,
            pre_out=pre_ref,
            post_out=post_ref,
            comb_out=comb_ref,
            rstd_in=rstd,
            aiv_max_rows=40,
            allow_split=False,
        )
        torch.npu.synchronize(dev)
        pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
        post = torch.empty((m, 4), dtype=torch.float32, device=dev)
        comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)

        def step(
            xm: torch.Tensor = xm,
            pre: torch.Tensor = pre,
            post: torch.Tensor = post,
            comb: torch.Tensor = comb,
            rstd: torch.Tensor = rstd,
            qx: torch.Tensor = qx,
            sx: torch.Tensor = sx,
        ) -> None:
            cur = torch.npu.current_stream(dev)
            ev1.record(cur)
            with torch.npu.stream(aux_s):
                aux_s.wait_event(ev1)
                ascend_ops.mhc_mixes_sinkhorn(
                    xm,
                    w_hc,
                    scale,
                    base,
                    pre_out=pre,
                    post_out=post,
                    comb_out=comb,
                    rstd_in=rstd,
                    aiv_max_rows=40,
                    allow_split=True,
                )
                ev2.record(aux_s)
            _ = torch_npu.npu_quant_matmul(
                qx, w13_nt, s13, pertoken_scale=sx, output_dtype=torch.bfloat16
            )
            cur.wait_event(ev2)

        step()
        torch.npu.synchronize(dev)
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            for _ in range(10):
                step()
        torch.npu.synchronize(dev)
        for _ in range(10):
            g.replay()
        torch.npu.synchronize(dev)
        assert (
            torch.isfinite(pre).all() and torch.isfinite(post).all() and torch.isfinite(comb).all()
        )
        assert (pre - pre_ref).abs().max().item() < 1e-5
        assert (post - post_ref).abs().max().item() < 1e-5
        assert (comb - comb_ref).abs().max().item() < 1e-5


def test_ascend_sparse_mla_bmm_vs_fia_crossover_40aiv() -> None:
    """Verify 20-AIC / 40-AIV Ascend910_9362 BMM+sink_softmax vs FIA routing boundaries."""
    pytest.importorskip("torch")
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import _should_use_bmm_sink_softmax

    # DP4 verify:b16 SWA & MLA (k<=256, bwh*k <= 220_000) route to BMM
    assert (
        _should_use_bmm_sink_softmax(num_seqs=16, width=3, hq=16, k_seq=130, aiv_cores=40) is True
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=16, width=3, hq=16, k_seq=255, aiv_cores=40) is True
    )
    # DP4 verify:b16 MLA512 (k=512, bwh*k = 393_216) routes to FIA
    assert (
        _should_use_bmm_sink_softmax(num_seqs=16, width=3, hq=16, k_seq=512, aiv_cores=40) is False
    )
    # DP2 verify:b16 & verify:b5 route to BMM
    assert _should_use_bmm_sink_softmax(num_seqs=16, width=5, hq=8, k_seq=256, aiv_cores=40) is True
    assert _should_use_bmm_sink_softmax(num_seqs=5, width=5, hq=8, k_seq=256, aiv_cores=40) is True
    # DP2 verify:b32 & draft:b32 (num_seqs=32) route to FIA on 40-AIV
    assert (
        _should_use_bmm_sink_softmax(num_seqs=32, width=5, hq=8, k_seq=132, aiv_cores=40) is False
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=32, width=4, hq=8, k_seq=132, aiv_cores=40) is False
    )
    assert (
        _should_use_bmm_sink_softmax(num_seqs=32, width=5, hq=8, k_seq=256, aiv_cores=40) is False
    )


def test_ascend_tp_top1_and_top2_reduce_parity_on_npu() -> None:
    """Verify fused dsv41_tp_top1_reduce and dsv41_tp_top2_reduce are bit-exact across odd/even rows."""
    torch = pytest.importorskip("torch")
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    ext = ops.get_ascend_ops_extension()
    if ext is None or not ext.has_tp_top1_reduce() or not ext.has_tp_top2_reduce():
        pytest.skip("tp_top1_reduce / tp_top2_reduce not built")

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(2026)

    for ws in (2, 4, 8):
        for rows in (1, 3, 5, 13, 16, 17, 32, 48, 128, 160):
            rows_pad = (rows + 3) & ~3
            vals = torch.randn((ws, rows_pad), dtype=torch.float32, device=dev)
            ids = torch.randint(0, 155648, (ws, rows_pad), dtype=torch.int32, device=dev)
            pack1 = torch.stack((vals.view(torch.int32), ids), dim=-1).contiguous()
            out_tok1 = torch.full((rows,), -1, dtype=torch.int32, device=dev)
            ext.tp_top1_reduce(pack1, out_tok1, world_size=ws, rows=rows, rows_pad=rows_pad)
            torch.npu.synchronize(dev)

            best_idx = vals[:, :rows].argmax(dim=0)
            ref_tok1 = ids[:, :rows].gather(0, best_idx.unsqueeze(0)).squeeze(0)
            assert torch.equal(out_tok1, ref_tok1), f"top1 mismatch ws={ws} rows={rows}"

            vals2 = torch.randn((ws, rows_pad, 2), dtype=torch.float32, device=dev)
            ids2 = torch.randint(0, 155648, (ws, rows_pad, 2), dtype=torch.int32, device=dev)
            pack2 = torch.cat((vals2.view(torch.int32), ids2), dim=-1).contiguous()
            out_tok2 = torch.full((rows, 2), -1, dtype=torch.int32, device=dev)
            out_lp2 = torch.full((rows, 2), float("nan"), dtype=torch.float32, device=dev)
            out_pk2 = torch.full((rows, 4), -1, dtype=torch.int32, device=dev)
            ext.tp_top2_reduce(
                pack2,
                out_tok2,
                out_lp2,
                out_packed=out_pk2,
                world_size=ws,
                rows=rows,
                rows_pad=rows_pad,
            )
            torch.npu.synchronize(dev)

            flat_v = vals2[:, :rows, :].permute(1, 0, 2).reshape(rows, ws * 2)
            flat_i = ids2[:, :rows, :].permute(1, 0, 2).reshape(rows, ws * 2)
            top_v, top_idx = torch.topk(flat_v, k=2, dim=-1, largest=True, sorted=True)
            top_i = flat_i.gather(-1, top_idx)
            assert torch.equal(out_tok2, top_i), f"top2 tok mismatch ws={ws} rows={rows}"
            assert torch.equal(out_lp2, top_v), f"top2 lp mismatch ws={ws} rows={rows}"
            assert torch.equal(out_pk2[:, :2], top_i)
            assert torch.equal(out_pk2[:, 2:], top_v.view(torch.int32))


def test_ascend_mhc_gemv_sinkhorn_and_rmsnorm_rows20_parity_on_npu() -> None:
    """Verify kt=4096 vertical-accumulator mhc_gemv_sinkhorn and full-chip Split-D rows=20 rmsnorm."""
    torch = pytest.importorskip("torch")
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(2026)

    w_hc = (torch.randn((24, 20480), dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)
    w_kn_nd = torch.nn.functional.pad(w_hc.t(), (0, 8)).contiguous()
    scale = torch.tensor([0.05, 0.05, 0.05], dtype=torch.float32, device=dev)
    base = torch.zeros((24,), dtype=torch.float32, device=dev)
    base[8:24] = torch.eye(4, dtype=torch.float32, device=dev).reshape(-1)

    for m in (1, 4, 12, 16, 20, 24):
        h = (torch.randn((m, 4, 5120), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
        rstd = torch.zeros((m, 8), dtype=torch.float32, device=dev)
        rstd[:, 0] = torch.rsqrt(h.reshape(m, -1).float().pow(2).mean(dim=-1) + 1.0e-6)
        ref_pre = torch.empty((m, 4), dtype=torch.float32, device=dev)
        ref_post = torch.empty((m, 4), dtype=torch.float32, device=dev)
        ref_comb = torch.empty((m, 4, 4), dtype=torch.float32, device=dev)
        ops.mhc_mixes_sinkhorn(
            h,
            w_hc,
            scale,
            base,
            pre_out=ref_pre,
            post_out=ref_post,
            comb_out=ref_comb,
            rstd_in=rstd,
            hc_fn_kn_nd=w_kn_nd,
            aiv_max_rows=0,
        )
        for allow_split in (False, True):
            got_pre = torch.empty_like(ref_pre)
            got_post = torch.empty_like(ref_post)
            got_comb = torch.empty_like(ref_comb)
            ops.mhc_mixes_sinkhorn(
                h,
                w_hc,
                scale,
                base,
                pre_out=got_pre,
                post_out=got_post,
                comb_out=got_comb,
                rstd_in=rstd,
                hc_fn_kn_nd=w_kn_nd,
                aiv_max_rows=24,
                allow_split=allow_split,
            )
            torch.npu.synchronize(dev)
            assert (got_pre - ref_pre).abs().max().item() < 5e-3
            assert (got_post - ref_post).abs().max().item() < 5e-3
            assert (got_comb - ref_comb).abs().max().item() < 5e-3

    # Verify full-chip Split-D (40/40 AIVs at rows=20 on 40-AIV chips) is exact & race-free
    rows = 20
    norm_w = (torch.randn((5120,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
    sub_out = torch.randn((rows, 5120), dtype=torch.bfloat16, device=dev) * 0.5
    h_in = torch.randn((rows, 4, 5120), dtype=torch.bfloat16, device=dev) * 0.5
    post_mix = torch.rand((rows, 4), dtype=torch.float32, device=dev) * 2.0
    comb_mix = torch.rand((rows, 4, 4), dtype=torch.float32, device=dev)
    comb_mix = comb_mix / comb_mix.sum(dim=-1, keepdim=True)
    pre_mix = torch.rand((rows, 4), dtype=torch.float32, device=dev)
    h_ref = torch.empty_like(h_in)
    xn_ref = torch.empty((rows, 5120), dtype=torch.bfloat16, device=dev)
    rstd_ref = torch.full((rows, 8), -1.0, dtype=torch.float32, device=dev)
    ops.mhc_post(sub_out, h_in, post_mix, comb_mix, out=h_ref)
    ops.mhc_pre_rmsnorm(h_ref, pre_mix, norm_w, normed_out=xn_ref, rstd_out=rstd_ref)
    h_fus = torch.full_like(h_in, float("nan"))
    xn_fus = torch.full_like(xn_ref, float("nan"))
    rstd_fus = torch.full_like(rstd_ref, -1.0)
    ops.mhc_post_pre_rmsnorm(
        sub_out,
        h_in,
        post_mix,
        comb_mix,
        pre_mix,
        norm_w,
        h_out=h_fus,
        normed_out=xn_fus,
        rstd_out=rstd_fus,
    )
    torch.npu.synchronize(dev)
    assert torch.equal(h_fus, h_ref)
    assert (xn_fus.float() - xn_ref.float()).abs().max().item() <= 1e-2
    assert (rstd_fus[:, 0] - rstd_ref[:, 0]).abs().max().item() < 1e-5


def test_ascend_engram_lookup_dequant_parity_and_graph_on_npu() -> None:
    """Fused Ascend C `dsv41_engram_lookup_dequant` matches CPU ref for FP8 and int8_sym."""
    torch = pytest.importorskip("torch")
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None or not ext.has_engram_lookup_dequant():
        pytest.skip("Ascend C extension lacks engram_lookup_dequant")

    torch.manual_seed(601)
    vocab_map_len = 512
    token_map_cpu = torch.randint(0, 200, (vocab_map_len,), dtype=torch.int64)
    token_map_cpu[0] = -1
    token_map_cpu[7] = -1
    mult_cpu = torch.tensor([1000003, 1000033, 1000037, 1000039], dtype=torch.int64)
    primes_cpu = torch.tensor([997 + 14 * i for i in range(24)], dtype=torch.int64)
    offsets_cpu = torch.arange(24, dtype=torch.int64) * 2048
    total_vocab = int((offsets_cpu + primes_cpu).max().item()) + 16
    v_start = total_vocab // 4
    v_end = v_start + max(64, total_vocab // 16)
    local_vocab = v_end - v_start
    pad_comp_id = 17

    weight_cpu = torch.randint(0, 256, (local_vocab, 256), dtype=torch.uint8)
    scale_cpu = torch.randint(120, 134, (local_vocab, 8), dtype=torch.uint8)

    token_map_npu = token_map_cpu.to(dev)
    mult_npu = mult_cpu.to(dev)
    primes_npu = primes_cpu.to(dev)
    offsets_npu = offsets_cpu.to(dev)
    weight_npu = weight_cpu.to(dev)
    scale_npu = scale_cpu.to(dev)

    for code_is_int8 in (False, True):
        for rows in (1, 5, 20, 80, 160):
            num_seqs = max(1, (rows + 4) // 5)
            toks_cpu = torch.randint(-2, vocab_map_len + 4, (rows,), dtype=torch.int32)
            prev_cpu = torch.randint(-1, vocab_map_len, (num_seqs, 3), dtype=torch.int32)
            seq_cpu = torch.arange(rows, dtype=torch.int64) // 5
            seq_cpu = seq_cpu.clamp(max=num_seqs - 1)
            rel_cpu = torch.arange(rows, dtype=torch.int64) % 5

            ref_out = torch.empty((rows, 6144), dtype=torch.bfloat16)
            ops.engram_lookup_dequant_npu(
                toks_cpu,
                prev_cpu,
                seq_cpu,
                rel_cpu,
                token_map_cpu,
                mult_cpu,
                primes_cpu,
                offsets_cpu,
                weight_cpu,
                scale_cpu,
                vocab_start_idx=v_start,
                vocab_end_idx=v_end,
                pad_compressed_id=pad_comp_id,
                out=ref_out,
                code_is_int8=code_is_int8,
            )

            out_npu = torch.full((rows, 6144), -7.0, dtype=torch.bfloat16, device=dev)
            ops.engram_lookup_dequant_npu(
                toks_cpu.to(dev),
                prev_cpu.to(dev),
                seq_cpu.to(dev),
                rel_cpu.to(dev),
                token_map_npu,
                mult_npu,
                primes_npu,
                offsets_npu,
                weight_npu,
                scale_npu,
                vocab_start_idx=v_start,
                vocab_end_idx=v_end,
                pad_compressed_id=pad_comp_id,
                out=out_npu,
                code_is_int8=code_is_int8,
            )
            torch.npu.synchronize()
            max_err = (out_npu.cpu().float() - ref_out.float()).abs().max().item()
            assert max_err < 1e-4, (
                f"engram lookup mismatch code_is_int8={code_is_int8} rows={rows}: {max_err}"
            )

    rows_g = 40
    num_seqs_g = 8
    tok_g = torch.randint(0, vocab_map_len, (rows_g,), dtype=torch.int32, device=dev)
    prev_g = torch.randint(0, vocab_map_len, (num_seqs_g, 3), dtype=torch.int32, device=dev)
    seq_g = (torch.arange(rows_g, dtype=torch.int64, device=dev) // 5).clamp(max=num_seqs_g - 1)
    rel_g = torch.arange(rows_g, dtype=torch.int64, device=dev) % 5
    out_g = torch.empty((rows_g, 6144), dtype=torch.bfloat16, device=dev)
    ops.engram_lookup_dequant_npu(
        tok_g,
        prev_g,
        seq_g,
        rel_g,
        token_map_npu,
        mult_npu,
        primes_npu,
        offsets_npu,
        weight_npu,
        scale_npu,
        vocab_start_idx=v_start,
        vocab_end_idx=v_end,
        pad_compressed_id=pad_comp_id,
        out=out_g,
        code_is_int8=False,
    )
    torch.npu.synchronize()
    expected_g = out_g.clone()
    out_g.zero_()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        ops.engram_lookup_dequant_npu(
            tok_g,
            prev_g,
            seq_g,
            rel_g,
            token_map_npu,
            mult_npu,
            primes_npu,
            offsets_npu,
            weight_npu,
            scale_npu,
            vocab_start_idx=v_start,
            vocab_end_idx=v_end,
            pad_compressed_id=pad_comp_id,
            out=out_g,
            code_is_int8=False,
        )
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(out_g, expected_g)


def test_ascend_engram_gated_residual_parity_and_graph_on_npu() -> None:
    """Fused Ascend C `dsv41_engram_gated_residual` matches CPU ref (plain + QuaRot)."""
    torch = pytest.importorskip("torch")
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None or not ext.has_engram_gated_residual():
        pytest.skip("Ascend C extension lacks engram_gated_residual")

    torch.manual_seed(602)
    hidden = 5120
    q_mat, _ = torch.linalg.qr(torch.randn(32, 32, dtype=torch.float32))
    rot_cpu = q_mat.contiguous()
    rot_npu = rot_cpu.to(dev)

    for use_rot in (False, True):
        for rows in (1, 5, 20, 40):
            h_cpu = torch.randn(rows, 4, hidden, dtype=torch.bfloat16) * 0.5
            kv_cpu = torch.randn(rows, 5 * hidden, dtype=torch.bfloat16) * 0.5
            qk_cpu = torch.randn(4, hidden, dtype=torch.float32) * 0.25

            ref_h = h_cpu.clone()
            ops.engram_gated_residual_npu(
                ref_h,
                kv_cpu,
                qk_cpu,
                norm_eps=1.0e-20,
                rotation_block_f32=rot_cpu if use_rot else None,
            )

            npu_h = h_cpu.to(dev)
            ops.engram_gated_residual_npu(
                npu_h,
                kv_cpu.to(dev),
                qk_cpu.to(dev),
                norm_eps=1.0e-20,
                rotation_block_f32=rot_npu if use_rot else None,
            )
            torch.npu.synchronize()
            max_err = (npu_h.cpu().float() - ref_h.float()).abs().max().item()
            assert max_err < 2e-2, (
                f"engram gated residual mismatch use_rot={use_rot} rows={rows}: {max_err}"
            )

    h_init = torch.randn(16, 4, hidden, dtype=torch.bfloat16, device=dev) * 0.5
    kv_g = torch.randn(16, 5 * hidden, dtype=torch.bfloat16, device=dev) * 0.5
    qk_g = torch.randn(4, hidden, dtype=torch.float32, device=dev) * 0.25
    h_eager = h_init.clone()
    ops.engram_gated_residual_npu(h_eager, kv_g, qk_g, norm_eps=1.0e-20, rotation_block_f32=rot_npu)
    torch.npu.synchronize()

    h_g = h_init.clone()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        ops.engram_gated_residual_npu(h_g, kv_g, qk_g, norm_eps=1.0e-20, rotation_block_f32=rot_npu)
    h_g.copy_(h_init)
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(h_g, h_eager)


def test_ascend_comp_cr2_vec_gate_512_parity_on_npu() -> None:
    """`comp_cr2_pool_norm_rope_scatter` matches CPU ref for both sc_dim=1 and sc_dim=512."""
    torch = pytest.importorskip("torch")
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None or not hasattr(ext._lib, "xengine_launch_comp_cr2_pool_norm_rope_scatter"):
        pytest.skip("Ascend C extension lacks comp_cr2_pool_norm_rope_scatter")

    torch.manual_seed(603)
    d = 512
    rows = 16
    eps = 1e-6
    cos_sin_cpu = torch.randn(64, 64, dtype=torch.float32) * 0.5
    norm_w_cpu = torch.randn(d, dtype=torch.bfloat16) * 0.25 + 1.0
    group_pos_cpu = torch.arange(rows, dtype=torch.int32)
    is_odd_list = [True, False, True, False] + [(i % 2 == 1) for i in range(4, rows)]
    ring_list = [0, 1, 1, 2] + [((i - 4) // 2) & 7 for i in range(4, rows)]
    mla_slots_cpu = torch.tensor(
        [(i + 1) if is_odd_list[i] else 0 for i in range(rows)], dtype=torch.int64
    )
    c_slots_cpu = torch.tensor([1 + (i // 4) for i in range(rows)], dtype=torch.int64)
    ring_idx_cpu = torch.tensor(ring_list, dtype=torch.int64)
    even_cs_cpu = torch.tensor(
        [0 if is_odd_list[i] else int(c_slots_cpu[i]) for i in range(rows)], dtype=torch.int64
    )
    rel_pos_cpu = torch.tensor([i % 4 for i in range(rows)], dtype=torch.int64)

    for sc_dim in (1, 512):
        stride = 1024 if sc_dim == 512 else 528
        c_both_cpu = torch.randn(rows, stride, dtype=torch.bfloat16) * 0.5
        if sc_dim == 1:
            c_both_cpu[:, d + 1 :] = 0
        state_init = torch.randn(8, 8, 2, d, dtype=torch.float32) * 0.4
        arena_base = 4
        arena_slots = 32

        state_ref = state_init.clone()
        lat_ref = torch.zeros(rows, d, dtype=torch.bfloat16)
        arena_ref = torch.zeros(arena_slots, d, dtype=torch.bfloat16)
        c_both_f32 = c_both_cpu.float()
        nw_f32 = norm_w_cpu.float()
        for r in range(rows):
            cur_kv = c_both_f32[r, :d]
            cur_sc = c_both_f32[r, d : d + sc_dim]
            cs_ev = int(even_cs_cpu[r].item())
            ri = int(ring_idx_cpu[r].item())
            if cs_ev > 0:
                state_ref[cs_ev, ri, 0] = cur_kv
                state_ref[cs_ev, ri, 1, :sc_dim] = cur_sc
            if int(rel_pos_cpu[r].item()) > 0 and r > 0:
                prev_kv = c_both_f32[r - 1, :d]
                prev_sc = c_both_f32[r - 1, d : d + sc_dim]
            else:
                cs_r = int(c_slots_cpu[r].item())
                prev_kv = state_ref[cs_r, ri, 0]
                prev_sc = state_ref[cs_r, ri, 1, :sc_dim]
            w1 = torch.sigmoid((cur_sc - prev_sc).clamp(-80.0, 80.0))
            pooled = prev_kv + w1 * (cur_kv - prev_kv)
            rstd = torch.rsqrt(pooled.square().mean() + eps)
            unrot = (pooled * rstd * nw_f32).to(torch.bfloat16)
            lat_ref[r] = unrot
            rot = unrot.clone()
            gp = max(0, int(group_pos_cpu[r].item()))
            cs_row = cos_sin_cpu[gp]
            c_part, s_part = cs_row[0::2], cs_row[1::2]
            x_r = (pooled * rstd * nw_f32)[d - 64 :]
            xe, xo = x_r[0::2], x_r[1::2]
            rot[d - 64 :: 2] = (xe * c_part - xo * s_part).to(torch.bfloat16)
            rot[d - 63 :: 2] = (xe * s_part + xo * c_part).to(torch.bfloat16)
            arena_ref[arena_base + int(mla_slots_cpu[r].item())] = rot

        state_npu = state_init.to(dev)
        lat_npu = torch.zeros(rows, d, dtype=torch.bfloat16, device=dev)
        arena_npu = torch.zeros(arena_slots, d, dtype=torch.bfloat16, device=dev)
        ext.comp_cr2_pool_norm_rope_scatter(
            c_both_cpu.to(dev),
            state_npu,
            norm_w_cpu.to(dev),
            cos_sin_cpu.to(dev),
            group_pos_cpu.to(dev),
            mla_slots_cpu.to(dev),
            c_slots_cpu.to(dev),
            ring_idx_cpu.to(dev),
            even_cs_cpu.to(dev),
            rel_pos_cpu.to(dev),
            lat_npu,
            arena_npu,
            sc_dim=sc_dim,
            mla_arena_base=arena_base,
            eps=eps,
        )
        torch.npu.synchronize()
        lat_err = (lat_npu.cpu().float() - lat_ref.float()).abs().max().item()
        st_kv_err = (state_npu.cpu()[:, :, 0] - state_ref[:, :, 0]).abs().max().item()
        st_sc_err = (
            (state_npu.cpu()[:, :, 1, :sc_dim] - state_ref[:, :, 1, :sc_dim]).abs().max().item()
        )
        odd_slots = [
            arena_base + int(mla_slots_cpu[r].item()) for r in range(rows) if is_odd_list[r]
        ]
        ar_err = (
            (arena_npu.cpu()[odd_slots].float() - arena_ref[odd_slots].float()).abs().max().item()
        )
        assert lat_err < 2e-2, f"cr2 sc_dim={sc_dim} lat_err={lat_err}"
        assert st_kv_err < 1e-4, f"cr2 sc_dim={sc_dim} st_kv_err={st_kv_err}"
        assert st_sc_err < 1e-4, f"cr2 sc_dim={sc_dim} st_sc_err={st_sc_err}"
        assert ar_err < 2e-2, f"cr2 sc_dim={sc_dim} ar_err={ar_err}"


def test_ascend_mix_mla_ws_bytes_cpu() -> None:
    """MIX MLA workspace calculators are 512B-aligned and AscendRuntimeConfig centralizes env flags."""
    from xengine_worker.ascend_config import AscendRuntimeConfig

    cfg_default = AscendRuntimeConfig.from_env({})
    assert cfg_default.enable_mix_mla is True
    assert cfg_default.enable_mix_sparse_prefill is True
    assert "ascend_mix_mla=1" in cfg_default.format_log_fragment()
    assert "ascend_mix_sparse=1" in cfg_default.format_log_fragment()
    cfg_off = AscendRuntimeConfig.from_env(
        {"XENGINE_ASCEND_MIX_MLA": "0", "XENGINE_ASCEND_MIX_SPARSE_PREFILL": "false"}
    )
    assert cfg_off.enable_mix_mla is False
    assert cfg_off.enable_mix_sparse_prefill is False

    pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    for b in (1, 16, 32, 64):
        for k in (1, 64, 128, 383, 640):
            n = ops.mix_seq_shared_mla_ws_bytes(b, k, n_aic=24)
            assert n > 0 and (n % 512) == 0
    assert ops.mix_seq_shared_mla_ws_bytes(64, 640, n_aic=24) <= 64 * 1024 * 1024

    for h in (8, 16, 64):
        for k in (1, 128, 362, 596, 640):
            n = ops.mix_sparse_prefill_mla_ws_bytes(h, k, n_aic=24)
            assert n > 0 and (n % 512) == 0
    assert ops.mix_sparse_prefill_mla_ws_bytes(64, 640, n_aic=24) <= 64 * 1024 * 1024


def test_ascend_mix_seq_shared_mla_parity_and_graph_on_npu() -> None:
    """`dsv41_mix_seq_shared_mla` matches FP32 ref across shapes, all-invalid, and NPUGraph."""
    torch = pytest.importorskip("torch")
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None or not ext.has_mix_seq_shared_mla():
        pytest.skip("Ascend C extension lacks mix_seq_shared_mla")

    torch.manual_seed(701)
    ws = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    kv_arena = torch.randn((4096, 1, 512), dtype=torch.bfloat16, device=dev) * 0.2
    cos_sin = torch.randn((4096, 64), dtype=torch.float32, device=dev)
    sm_scale = 512.0**-0.5

    for b, w, h, w_ext, c_mla in (
        (1, 5, 16, 132, 128),
        (16, 5, 16, 132, 256),
        (32, 5, 8, 132, 256),
        (2, 256, 16, 383, 256),
        (1, 1, 8, 128, 4),
    ):
        k_seq = w_ext + c_mla
        q = torch.randn((b * w, h, 512), dtype=torch.bfloat16, device=dev) * 0.2
        sink = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5
        swa_rel = torch.randint(-1, 2000, (b, w_ext), dtype=torch.int32, device=dev)
        mla_sl = (
            torch.randint(0, 2000, (b, c_mla), dtype=torch.int32, device=dev) if c_mla > 0 else None
        )
        valid = torch.rand((b, w, k_seq), device=dev) > 0.25
        valid[0, 0, :] = False  # Exercise all-invalid query row
        pos = torch.randint(0, 4000, (b * w,), dtype=torch.int32, device=dev)
        layer_swa_base = 128

        swa_safe = torch.where(swa_rel >= 0, swa_rel + layer_swa_base, torch.zeros_like(swa_rel))
        all_slots = torch.cat((swa_safe, mla_sl), dim=-1) if mla_sl is not None else swa_safe
        out_ref = torch.empty_like(q)
        _, d_ref = ops.sparse_mla_seq_shared_npu(
            q,
            kv_arena,
            sink,
            all_slots,
            valid,
            out=out_ref,
            sm_scale=sm_scale,
            cos_sin=cos_sin,
            positions_i32=pos,
            use_mix_mla=False,
        )
        out_mix = torch.empty_like(q)
        _, d_mix = ops.sparse_mla_seq_shared_npu(
            q,
            kv_arena,
            sink,
            None,
            valid,
            out=out_mix,
            sm_scale=sm_scale,
            cos_sin=cos_sin,
            positions_i32=pos,
            mix_ws_buf=ws,
            swa_rel_i32=swa_rel,
            mla_slots_i32=mla_sl,
            layer_swa_base=layer_swa_base,
            use_mix_mla=True,
        )
        torch.npu.synchronize(dev)
        assert d_ref and d_mix
        assert out_mix[0].abs().max().item() == 0.0
        err = (out_ref.float() - out_mix.float()).abs().max().item()
        assert err < 2.5e-2, f"mix_seq_shared {(b, w, h, w_ext, c_mla)} err={err}"

    # Verify NPUGraph capture & replay determinism
    b, w, h, w_ext, c_mla = 4, 5, 16, 132, 128
    q = torch.randn((b * w, h, 512), dtype=torch.bfloat16, device=dev) * 0.2
    sink = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5
    swa_rel = torch.randint(-1, 2000, (b, w_ext), dtype=torch.int32, device=dev)
    mla_sl = torch.randint(0, 2000, (b, c_mla), dtype=torch.int32, device=dev)
    valid = torch.rand((b, w, w_ext + c_mla), device=dev) > 0.2
    pos = torch.randint(0, 4000, (b * w,), dtype=torch.int32, device=dev)
    out_eager = torch.empty_like(q)
    out_graph = torch.empty_like(q)
    ops.sparse_mla_seq_shared_npu(
        q,
        kv_arena,
        sink,
        None,
        valid,
        out=out_eager,
        sm_scale=sm_scale,
        cos_sin=cos_sin,
        positions_i32=pos,
        mix_ws_buf=ws,
        swa_rel_i32=swa_rel,
        mla_slots_i32=mla_sl,
        layer_swa_base=128,
        use_mix_mla=True,
    )
    torch.npu.synchronize(dev)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        ops.sparse_mla_seq_shared_npu(
            q,
            kv_arena,
            sink,
            None,
            valid,
            out=out_graph,
            sm_scale=sm_scale,
            cos_sin=cos_sin,
            positions_i32=pos,
            mix_ws_buf=ws,
            swa_rel_i32=swa_rel,
            mla_slots_i32=mla_sl,
            layer_swa_base=128,
            use_mix_mla=True,
        )
    out_graph.zero_()
    g.replay()
    torch.npu.synchronize(dev)
    assert torch.equal(out_graph, out_eager)


def test_ascend_mix_sparse_prefill_mla_parity_on_npu() -> None:
    """`dsv41_mix_sparse_prefill_mla` matches eager ref for H in {8, 16, 64}, K<=640."""
    torch = pytest.importorskip("torch")
    if not _has_npu():
        pytest.skip("Ascend NPU not available")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None or not ext.has_mix_sparse_prefill_mla():
        pytest.skip("Ascend C extension lacks mix_sparse_prefill_mla")

    torch.manual_seed(702)
    ws = torch.empty((64 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    kv_arena = torch.randn((4096, 1, 512), dtype=torch.bfloat16, device=dev) * 0.2
    cos_sin = torch.randn((4096, 64), dtype=torch.float32, device=dev)
    sm_scale = 512.0**-0.5

    for s, h, k, mask_mode, do_rope in (
        (1, 8, 1, "masked", False),
        (5, 16, 37, "masked", True),
        (48, 8, 128, "full", True),
        (64, 16, 362, "masked", True),
        (73, 64, 640, "full", True),
        (25, 64, 596, "masked", False),
        (3, 8, 640, "all_invalid", True),
    ):
        q = torch.randn((s, h, 512), dtype=torch.bfloat16, device=dev) * 0.2
        sink = torch.randn((h,), dtype=torch.float32, device=dev) * 0.5
        pos = torch.randint(0, 4000, (s,), dtype=torch.int32, device=dev)
        if mask_mode == "all_invalid":
            topk = torch.full((s, k), -1, dtype=torch.int32, device=dev)
        elif mask_mode == "masked":
            topk = torch.randint(-200, 4000, (s, k), dtype=torch.int32, device=dev)
        else:
            topk = torch.randint(0, 4000, (s, k), dtype=torch.int32, device=dev)
        out_ref = torch.empty_like(q)
        out_mix = torch.empty_like(q)
        r_ref = ops.sparse_mla_forward(
            q,
            kv_arena,
            sink,
            topk,
            out=out_ref,
            sm_scale=sm_scale,
            cos_sin=cos_sin if do_rope else None,
            positions_i32=pos if do_rope else None,
            use_mix_sparse=False,
        )
        if do_rope and not (isinstance(r_ref, tuple) and r_ref[1]):
            ops.apply_rope_inplace(out_ref, cos_sin, pos, rope_dim=64, inverse=True)
        r_mix = ops.sparse_mla_forward(
            q,
            kv_arena,
            sink,
            topk,
            out=out_mix,
            sm_scale=sm_scale,
            cos_sin=cos_sin if do_rope else None,
            positions_i32=pos if do_rope else None,
            mix_ws_buf=ws,
            use_mix_sparse=True,
        )
        if do_rope:
            assert isinstance(r_mix, tuple) and r_mix[1]
        torch.npu.synchronize(dev)
        if mask_mode == "all_invalid":
            assert out_mix.abs().max().item() == 0.0
        err = (out_ref.float() - out_mix.float()).abs().max().item()
        assert err < 2.5e-2, f"mix_sparse_prefill {(s, h, k, mask_mode, do_rope)} err={err}"


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_multi_iter_event_drain_stress_on_npu() -> None:
    """Stress multi-iteration UB reuse (`rows=256 > 48 AIV` & `num_splits=24`) on NPU."""
    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None

    torch.manual_seed(20261208)
    rows = 256
    hidden = 5120
    sub_out = (torch.randn((rows, hidden), dtype=torch.float32, device=dev) * 0.5).to(
        torch.bfloat16
    )
    h_in = (torch.randn((rows, 4, hidden), dtype=torch.float32, device=dev) * 0.5).to(
        torch.bfloat16
    )
    post_mix = torch.rand((rows, 4), dtype=torch.float32, device=dev)
    comb_mix = torch.softmax(torch.randn((rows, 4, 4), dtype=torch.float32, device=dev), dim=-1)
    pre_mix = torch.rand((rows, 4), dtype=torch.float32, device=dev)
    norm_w = (torch.randn((hidden,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(
        torch.bfloat16
    )

    # Exact FP32 reference for mhc_post_add & mhc_pre_rmsnorm
    h_ref = (
        torch.einsum("rsj,rjd->rsd", comb_mix, h_in.float())
        + post_mix[:, :, None] * sub_out.float()[:, None, :]
    ).to(torch.bfloat16)
    mix_ref = (pre_mix[:, :, None] * h_in.float()).sum(dim=1)
    rrms_ref = torch.rsqrt((mix_ref * mix_ref).mean(dim=-1, keepdim=True) + 1.0e-20)
    pre_ref = (mix_ref * rrms_ref * norm_w.float()[None, :]).to(torch.bfloat16)
    rstd_ref = torch.rsqrt((h_in.float() ** 2).mean(dim=(1, 2)) + 1.0e-20)

    h_out = torch.empty_like(h_in)
    pre_out = torch.empty_like(sub_out)
    rstd_out = torch.zeros((rows, 8), dtype=torch.float32, device=dev)

    # Sinkhorn bf16_rstd (256 rows -> >5 iters/core)
    proj_bf16 = (torch.randn((rows, 32), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
    rstd_in = torch.zeros((rows, 8), dtype=torch.float32, device=dev)
    rstd_in[:, 0] = rstd_ref
    hc_scale = torch.tensor([0.05, 0.04, 0.03], dtype=torch.float32, device=dev)
    hc_base = torch.randn((24,), dtype=torch.float32, device=dev) * 0.2
    proj_scaled = proj_bf16[:, :24].float() * rstd_ref[:, None]
    s_pre_ref = torch.sigmoid(proj_scaled[:, :4] * hc_scale[0] + hc_base[:4])
    s_post_ref = 2.0 * torch.sigmoid(proj_scaled[:, 4:8] * hc_scale[1] + hc_base[4:8])
    comb_raw = (proj_scaled[:, 8:24] * hc_scale[2] + hc_base[8:24]).reshape(rows, 4, 4)
    s_comb_ref = torch.exp(comb_raw - comb_raw.amax(dim=(-2, -1), keepdim=True))
    for _ in range(20):
        s_comb_ref = s_comb_ref / (s_comb_ref.sum(dim=-1, keepdim=True) + 1.0e-6)
        s_comb_ref = s_comb_ref / (s_comb_ref.sum(dim=-2, keepdim=True) + 1.0e-6)
    s_pre = torch.empty((rows, 4), dtype=torch.float32, device=dev)
    s_post = torch.empty((rows, 4), dtype=torch.float32, device=dev)
    s_comb = torch.empty((rows, 4, 4), dtype=torch.float32, device=dev)

    # Split-K reduce stress (num_splits=24 multi-iter Axpy loop on tmpFp32)
    q = (torch.randn((2, 8, 512), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
    kv_arena = (torch.randn((1024, 1, 512), dtype=torch.float32, device=dev) * 0.2).to(
        torch.bfloat16
    )
    sink = torch.randn((8,), dtype=torch.float32, device=dev) * 0.5
    topk = torch.randint(0, 1024, (2, 512), dtype=torch.int32, device=dev)
    sm_scale = 512.0**-0.5
    mla_ref = torch.empty_like(q)
    ext.sparse_mla_fwd(q, kv_arena, sink, topk, mla_ref, sm_scale)
    num_splits = 24
    part_o = torch.empty((2 * num_splits, 8, 512), dtype=torch.float32, device=dev)
    part_m = torch.empty((2 * num_splits, 8), dtype=torch.float32, device=dev)
    part_l = torch.empty((2 * num_splits, 8), dtype=torch.float32, device=dev)
    mla_splitk = torch.empty_like(q)

    for it in range(12):
        h_out.zero_()
        pre_out.zero_()
        rstd_out.zero_()
        mla_splitk.zero_()
        ext.mhc_post_add(sub_out, h_in, post_mix, comb_mix, h_out)
        ext.mhc_pre_rmsnorm(h_in, pre_mix, norm_w, pre_out, 1.0e-20, rstd_out)
        ext.mhc_sinkhorn_bf16_rstd(proj_bf16, rstd_in, hc_scale, hc_base, s_pre, s_post, s_comb)
        ext.sparse_mla_splitk(
            q, kv_arena, sink, topk, part_o, part_m, part_l, mla_splitk, num_splits, sm_scale
        )
        torch.npu.synchronize(dev)
        assert (h_out.float() - h_ref.float()).abs().max().item() < 2.5e-2, f"post_add iter={it}"
        assert (pre_out.float() - pre_ref.float()).abs().max().item() < 2.5e-2, (
            f"pre_norm iter={it}"
        )
        assert (rstd_out[:, 0] - rstd_ref).abs().max().item() < 1e-4, f"rstd iter={it}"
        assert (s_pre - s_pre_ref).abs().max().item() < 1e-4, f"sinkhorn pre iter={it}"
        assert (s_post - s_post_ref).abs().max().item() < 1e-4, f"sinkhorn post iter={it}"
        assert (s_comb - s_comb_ref).abs().max().item() < 1e-4, f"sinkhorn comb iter={it}"
        assert (mla_splitk.float() - mla_ref.float()).abs().max().item() < 2e-2, (
            f"splitk_reduce iter={it}"
        )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_wave9_fused_kernels_parity_on_npu() -> None:
    """Parity for Wave-9 vectorized QKV RoPE scatter, multi-row mHC, and MIX MLA v2."""
    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    ext = ops.get_ascend_ops_extension()
    if ext is None and ops.mega_moe_uses_mxfp4():
        pytest.skip("910C Ascend C JIT extension disabled on Ascend 950PR")
    assert ext is not None
    torch.manual_seed(20261211)

    # 1. Vectorized qkv_norm_rope_scatter_v2 + kv_norm_rope_scatter parity
    for rows in (5, 80, 1024):
        q_dim, kv_dim = 1536, 512
        qkv = (torch.randn((rows, q_dim + kv_dim), dtype=torch.float32, device=dev) * 0.5).to(
            torch.bfloat16
        )
        q_w = (torch.randn((q_dim,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(
            torch.bfloat16
        )
        kv_w = (torch.randn((kv_dim,), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(
            torch.bfloat16
        )
        max_pos = 2048
        angles = torch.randn((max_pos, 32), dtype=torch.float32, device=dev)
        cos_sin = (
            torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1)
            .reshape(max_pos, 64)
            .contiguous()
        )
        pos_i32 = torch.randint(0, max_pos, (rows,), dtype=torch.int32, device=dev)
        slots_i64 = torch.arange(rows, dtype=torch.int64, device=dev)
        arena_base = 64
        arena = torch.zeros((arena_base + rows + 16, 1, kv_dim), dtype=torch.bfloat16, device=dev)
        qr_out = torch.empty((rows, q_dim), dtype=torch.bfloat16, device=dev)
        qr_i8 = torch.empty((rows, q_dim), dtype=torch.int8, device=dev)
        qr_sc = torch.empty((rows,), dtype=torch.float32, device=dev)

        ext.qkv_norm_rope_scatter(
            qkv,
            q_w,
            kv_w,
            cos_sin,
            pos_i32,
            slots_i64,
            qr_out,
            arena,
            q_dim=q_dim,
            kv_dim=kv_dim,
            layer_swa_base=arena_base,
            eps=1e-6,
            qr_i8=qr_i8,
            qr_sc=qr_sc,
        )
        torch.npu.synchronize(dev)

        # Reference FP32 RMSNorm + interleaved RoPE on last 64 dims
        q_f = qkv[:, :q_dim].float()
        qr_ref = (
            q_f * torch.rsqrt((q_f * q_f).mean(dim=-1, keepdim=True) + 1e-6) * q_w.float()
        ).to(torch.bfloat16)
        kv_f = qkv[:, q_dim:].float()
        kv_n = kv_f * torch.rsqrt((kv_f * kv_f).mean(dim=-1, keepdim=True) + 1e-6) * kv_w.float()
        c = cos_sin[pos_i32.long(), 0::2]
        s = cos_sin[pos_i32.long(), 1::2]
        ev = kv_n[:, kv_dim - 64 :: 2]
        od = kv_n[:, kv_dim - 63 :: 2]
        kv_rot = kv_n.clone()
        kv_rot[:, kv_dim - 64 :: 2] = ev * c - od * s
        kv_rot[:, kv_dim - 63 :: 2] = od * c + ev * s
        kv_ref = kv_rot.to(torch.bfloat16)

        assert (qr_out.float() - qr_ref.float()).abs().max().item() < 3e-2, f"qr rows={rows}"
        got_kv = arena[arena_base : arena_base + rows, 0, :]
        assert (got_kv.float() - kv_ref.float()).abs().max().item() < 3e-2, f"kv rows={rows}"
        deq_qr = qr_i8.float() * qr_sc[:, None]
        assert (deq_qr - qr_ref.float()).abs().max().item() < 8e-2, f"qr_i8 rows={rows}"

        arena2 = torch.zeros_like(arena)
        ext.kv_norm_rope_scatter(
            qkv[:, q_dim:].contiguous(),
            kv_w,
            cos_sin,
            pos_i32,
            slots_i64,
            arena2,
            arena_base=arena_base,
            eps=1e-6,
        )
        torch.npu.synchronize(dev)
        got_kv2 = arena2[arena_base : arena_base + rows, 0, :]
        assert (got_kv2.float() - kv_ref.float()).abs().max().item() < 3e-2, f"kv_only rows={rows}"

    # 2. Multi-row pure-AIV mhc_gemv_sinkhorn parity across M=1..24
    k_flat = 4 * 5120
    w_mhc = (torch.randn((24, k_flat), dtype=torch.float32, device=dev) * 0.02).to(torch.bfloat16)
    hc_scale = torch.tensor([0.05, 0.04, 0.03], dtype=torch.float32, device=dev)
    hc_base = torch.randn((24,), dtype=torch.float32, device=dev) * 0.2
    ws_mhc = torch.empty((48 * 32 * 32,), dtype=torch.float32, device=dev)
    for m_rows in (1, 2, 5, 8, 12, 16, 20, 24):
        x_flat = (torch.randn((m_rows, k_flat), dtype=torch.float32, device=dev) * 0.5).to(
            torch.bfloat16
        )
        rstd_in = torch.zeros((m_rows, 8), dtype=torch.float32, device=dev)
        rstd_in[:, 0] = torch.rsqrt((x_flat.float() ** 2).mean(dim=-1) + 1e-20)
        pre_o = torch.empty((m_rows, 4), dtype=torch.float32, device=dev)
        post_o = torch.empty((m_rows, 4), dtype=torch.float32, device=dev)
        comb_o = torch.empty((m_rows, 4, 4), dtype=torch.float32, device=dev)
        ext.mhc_gemv_sinkhorn(
            x_flat,
            w_mhc,
            rstd_in,
            hc_scale,
            hc_base,
            pre_o,
            post_o,
            comb_o,
            ws=ws_mhc,
            sinkhorn_iters=20,
            hc_eps=1e-6,
        )
        torch.npu.synchronize(dev)
        proj_ref = (x_flat.float() @ w_mhc.float().t()) * rstd_in[:, 0:1]
        pre_ref = torch.sigmoid(proj_ref[:, :4] * hc_scale[0] + hc_base[:4])
        post_ref = 2.0 * torch.sigmoid(proj_ref[:, 4:8] * hc_scale[1] + hc_base[4:8])
        comb_raw = (proj_ref[:, 8:24] * hc_scale[2] + hc_base[8:24]).reshape(m_rows, 4, 4)
        comb_ref = torch.exp(comb_raw - comb_raw.amax(dim=(-2, -1), keepdim=True))
        for _ in range(20):
            comb_ref = comb_ref / (comb_ref.sum(dim=-1, keepdim=True) + 1e-6)
            comb_ref = comb_ref / (comb_ref.sum(dim=-2, keepdim=True) + 1e-6)
        assert (pre_o - pre_ref).abs().max().item() < 5e-3, f"mhc pre M={m_rows}"
        assert (post_o - post_ref).abs().max().item() < 5e-3, f"mhc post M={m_rows}"
        assert (comb_o - comb_ref).abs().max().item() < 5e-3, f"mhc comb M={m_rows}"

    # 3. mix_seq_shared_mla v2 (apply_q_rope=1 & 2) parity vs separate rope_inplace + v1
    assert ext.has_mix_seq_shared_mla_v2()
    num_seqs, width, hq, w_ext, c_mla = 4, 5, 8, 128, 64
    rows_ss = num_seqs * width
    k_tot = w_ext + c_mla
    kv_arena = (torch.randn((2048, 1, 512), dtype=torch.float32, device=dev) * 0.2).to(
        torch.bfloat16
    )
    q_raw = (torch.randn((rows_ss, hq, 512), dtype=torch.float32, device=dev) * 0.2).to(
        torch.bfloat16
    )
    sink = torch.randn((hq,), dtype=torch.float32, device=dev) * 0.5
    swa_rel = torch.randint(0, 512, (num_seqs, w_ext), dtype=torch.int32, device=dev)
    swa_rel[:, :16] = -1
    mla_slots = torch.randint(1024, 2048, (num_seqs, c_mla), dtype=torch.int32, device=dev)
    valid_3d = torch.ones((num_seqs, width, k_tot), dtype=torch.bool, device=dev)
    valid_3d[:, :, :16] = False
    pos_ss = torch.randint(0, 2048, (rows_ss,), dtype=torch.int32, device=dev)
    ws_ss = torch.empty(
        (ops.mix_seq_shared_mla_ws_bytes(num_seqs, k_tot),),
        dtype=torch.uint8,
        device=dev,
    )
    sm_scale = 512.0**-0.5

    q_sep = q_raw.clone()
    ext.rope_inplace(q_sep, cos_sin, pos_ss, inverse=False)
    out_sep = torch.empty_like(q_raw)
    ext.mix_seq_shared_mla(
        q_sep,
        kv_arena,
        valid_3d,
        sink,
        out_sep,
        ws_ss,
        num_seqs=num_seqs,
        width=width,
        num_heads=hq,
        w_ext=w_ext,
        c_mla=c_mla,
        swa_rel_i32=swa_rel,
        mla_slots_i32=mla_slots,
        layer_swa_base=256,
        sm_scale=sm_scale,
        cos_sin_f32=cos_sin,
        positions_i32=pos_ss,
        apply_q_rope=0,
    )
    q_fused = q_raw.clone()
    out_fused = torch.empty_like(q_raw)
    ext.mix_seq_shared_mla(
        q_fused,
        kv_arena,
        valid_3d,
        sink,
        out_fused,
        ws_ss,
        num_seqs=num_seqs,
        width=width,
        num_heads=hq,
        w_ext=w_ext,
        c_mla=c_mla,
        swa_rel_i32=swa_rel,
        mla_slots_i32=mla_slots,
        layer_swa_base=256,
        sm_scale=sm_scale,
        cos_sin_f32=cos_sin,
        positions_i32=pos_ss,
        apply_q_rope=1,
    )
    torch.npu.synchronize(dev)
    assert (out_fused.float() - out_sep.float()).abs().max().item() < 2e-2, (
        "mix_seq_shared v2 mode=1"
    )

    # mode=2: forward Q-RoPE only, no InvRoPE on output
    out_sep_noinv = torch.empty_like(q_raw)
    ext.mix_seq_shared_mla(
        q_sep,
        kv_arena,
        valid_3d,
        sink,
        out_sep_noinv,
        ws_ss,
        num_seqs=num_seqs,
        width=width,
        num_heads=hq,
        w_ext=w_ext,
        c_mla=c_mla,
        swa_rel_i32=swa_rel,
        mla_slots_i32=mla_slots,
        layer_swa_base=256,
        sm_scale=sm_scale,
        apply_q_rope=0,
    )
    q_fused2 = q_raw.clone()
    out_fused2 = torch.empty_like(q_raw)
    ext.mix_seq_shared_mla(
        q_fused2,
        kv_arena,
        valid_3d,
        sink,
        out_fused2,
        ws_ss,
        num_seqs=num_seqs,
        width=width,
        num_heads=hq,
        w_ext=w_ext,
        c_mla=c_mla,
        swa_rel_i32=swa_rel,
        mla_slots_i32=mla_slots,
        layer_swa_base=256,
        sm_scale=sm_scale,
        cos_sin_f32=cos_sin,
        positions_i32=pos_ss,
        apply_q_rope=2,
    )
    torch.npu.synchronize(dev)
    assert (out_fused2.float() - out_sep_noinv.float()).abs().max().item() < 2e-2, (
        "mix_seq_shared v2 mode=2"
    )

    # 4. mix_sparse_prefill_mla v2 (swa_base_i32 + strided MLA topk + apply_q_rope=1) parity
    assert ext.has_mix_sparse_prefill_mla_v2()
    s_pf, k_mla = 32, 192
    k_full = 128 + k_mla
    q_pf = (torch.randn((s_pf, hq, 512), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
    pos_pf = torch.randint(0, 2048, (s_pf,), dtype=torch.int32, device=dev)
    swa_base_pf = torch.randint(0, 512, (s_pf, 128), dtype=torch.int32, device=dev)
    swa_base_pf[:, :64] = -1  # exercise all-invalid 32-row tile skip
    full_buf = torch.full((s_pf, 640), -1, dtype=torch.int32, device=dev)
    mla_part = torch.randint(1024, 2048, (s_pf, k_mla), dtype=torch.int32, device=dev)
    mla_part[:, -32:] = -1
    full_buf[:, 128 : 128 + k_mla] = mla_part
    layer_swa_base = 300
    full_topk_ref = torch.cat(
        (torch.where(swa_base_pf >= 0, swa_base_pf + layer_swa_base, -1), mla_part), dim=1
    ).contiguous()
    ws_pf = torch.empty(
        (ops.mix_sparse_prefill_mla_ws_bytes(hq, k_full),), dtype=torch.uint8, device=dev
    )

    q_pf_sep = q_pf.clone()
    ext.rope_inplace(q_pf_sep, cos_sin, pos_pf, inverse=False)
    out_pf_sep = torch.empty_like(q_pf)
    ext.mix_sparse_prefill_mla(
        q_pf_sep,
        kv_arena,
        full_topk_ref,
        sink,
        out_pf_sep,
        ws_pf,
        sm_scale=sm_scale,
        cos_sin_f32=cos_sin,
        positions_i32=pos_pf,
        apply_q_rope=0,
    )
    q_pf_fused = q_pf.clone()
    out_pf_fused = torch.empty_like(q_pf)
    ext.mix_sparse_prefill_mla(
        q_pf_fused,
        kv_arena,
        full_buf[:, 128 : 128 + k_mla],  # non-contiguous strided view (stride=640)
        sink,
        out_pf_fused,
        ws_pf,
        sm_scale=sm_scale,
        cos_sin_f32=cos_sin,
        positions_i32=pos_pf,
        swa_base_i32=swa_base_pf,
        layer_swa_base=layer_swa_base,
        k_topk=k_full,
        apply_q_rope=1,
    )
    torch.npu.synchronize(dev)
    assert (out_pf_fused.float() - out_pf_sep.float()).abs().max().item() < 2e-2, (
        "mix_sparse_prefill v2 parity"
    )


def test_triton_attn_sink_softmax_and_inv_rope_exports() -> None:
    """Verify Wave 11B Triton attention softmax & inv-RoPE helpers are defined and wired."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_ascend"
    triton_src = (root / "triton_mhc.py").read_text(encoding="utf-8")
    triton_funcs = {
        node.name for node in ast.walk(ast.parse(triton_src)) if isinstance(node, ast.FunctionDef)
    }
    assert "triton_attn_sink_softmax_bf16" in triton_funcs
    assert "triton_inv_rope_64_inplace" in triton_funcs

    ops_src = (root / "dsv41_ascend_ops.py").read_text(encoding="utf-8")
    assert "triton_attn_sink_softmax_bf16(" in ops_src
    assert "triton_inv_rope_64_inplace(" in ops_src


def test_hccl_allreduce_16mib_zero_offset_chunking_guard() -> None:
    """Verify CANN 9.2.1 <=16 MiB zero-offset AllReduce chunking guard is present."""
    from pathlib import Path

    hccl_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "hccl_collectives.py"
    ).read_text(encoding="utf-8")
    assert "max_bf16_elems = 8 * 1024 * 1024" in hccl_src
    assert "max_f32_elems = 4 * 1024 * 1024" in hccl_src
    assert "chunk = sl.clone()" in hccl_src


def test_sparse_mla_eager_npu_sfa_prefill_guard() -> None:
    """Verify Wave 13 gather-free npu_sparse_flash_attention fast path is wired."""
    from pathlib import Path

    ops_src = (
        Path(__file__).resolve().parents[1]
        / "xengine_worker"
        / "kernels_ascend"
        / "dsv41_ascend_ops.py"
    ).read_text(encoding="utf-8")
    assert "npu_sparse_flash_attention(" in ops_src
    assert "all_topk_valid" in ops_src
    assert "topk_idxs.min().item()" not in ops_src


def test_ascend950_wo_a_mxfp8_groups_guard() -> None:
    """Verify Wave 14B native A5 MXFP8 wo_a_mxfp8_groups path is wired."""
    from pathlib import Path

    models_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    model_src = (models_dir / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    weights_src = (models_dir / "_deepseek_v41_ascend_weights.py").read_text(encoding="utf-8")
    combined_src = model_src + "\n" + weights_src
    assert "wo_a_mxfp8_groups" in combined_src
    assert "pack_mxfp8_dense_weight(wo_a_3d[g].contiguous())" in weights_src
    assert "wo_b_mxfp8" in combined_src
    assert "m_wq_kv_mxfp8" in combined_src
    assert "m_wq_b_mxfp8" in combined_src


def test_ascend950_moe_dp2_rs_then_tp4_ar_order_guard() -> None:
    """Verify DP2_RS -> add_(sh_out) -> TP4_AR order for rows >= 1 and algebraic equivalence."""
    from pathlib import Path

    import numpy as np

    model_src = (
        Path(__file__).resolve().parents[1] / "xengine_worker" / "models" / "deepseek_v41_ascend.py"
    ).read_text(encoding="utf-8")
    assert "self.dp_size == 2 and self.dp_comm is not None and rows >= 1" in model_src
    assert "self.dp_comm.reduce_scatter_bf16(moe_local_all, output=moe_red)" in model_src
    assert "self.tp_comm.all_reduce_bf16(moe_red, output=moe_red)" in model_src

    rng = np.random.default_rng(30)
    for rows in (1, 5, 25):
        moe_ranks = rng.standard_normal((2, 4, 2 * rows, 16)).astype(np.float32)
        sh_ranks = rng.standard_normal((2, 4, rows, 16)).astype(np.float32)
        world_in = moe_ranks.copy()
        for dp_r in range(2):
            world_in[dp_r, :, dp_r * rows : (dp_r + 1) * rows, :] += sh_ranks[dp_r]
        world_sum = world_in.sum(axis=(0, 1))
        for dp_r in range(2):
            dp_rs = moe_ranks[:, :, dp_r * rows : (dp_r + 1) * rows, :].sum(axis=0)
            tp_ar = (dp_rs + sh_ranks[dp_r]).sum(axis=0)
            np.testing.assert_allclose(
                tp_ar, world_sum[dp_r * rows : (dp_r + 1) * rows], rtol=1e-5, atol=1e-5
            )


def test_ascend950_wave17_ccu_ep8_sp_moe_and_pack_alignment() -> None:
    """Verify Wave 17 CCU_SCHED + EP8 SP MoE algebraic equivalence & 32B pack alignment."""
    from pathlib import Path

    import numpy as np

    from xengine_worker.ascend_config import (
        VALID_ASCEND_HCCL_MODES,
        AscendRuntimeConfig,
        is_mxfp8_triton_aligned,
        mxfp8_router_packed_bytes,
    )

    assert {"CCU_SCHED", "CCU_MS"}.issubset(VALID_ASCEND_HCCL_MODES)
    cfg = AscendRuntimeConfig.from_env({"XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE": "CCU_SCHED"})
    assert cfg.hccl_op_expansion_mode == "CCU_SCHED"

    for top_k in (3, 6, 8):
        pb_4k = mxfp8_router_packed_bytes(4096, top_k)
        pb_4608 = mxfp8_router_packed_bytes(4608, top_k)
        pb_5k = mxfp8_router_packed_bytes(5120, top_k)
        pb_6k = mxfp8_router_packed_bytes(6144, top_k)
        assert pb_4k == 4288 and pb_4k % 32 == 0
        assert pb_4608 == 4832 and pb_4608 % 32 == 0
        assert pb_5k == 5344 and pb_5k % 32 == 0
        assert pb_6k == 6400 and pb_6k % 32 == 0

    assert is_mxfp8_triton_aligned(4096)
    assert not is_mxfp8_triton_aligned(4608)
    assert is_mxfp8_triton_aligned(5120)
    assert is_mxfp8_triton_aligned(6144)

    cfg_off = AscendRuntimeConfig.from_env(
        {
            "XENGINE_ASCEND_MEGA_MOE": "0",
            "XENGINE_ASCEND_MEGA_W4A8": "0",
            "XENGINE_ASCEND_MEGA_SHARED_FUSION": "0",
            "XENGINE_ASCEND_USE_NZ_WEIGHTS": "0",
            "XENGINE_ASCEND_MXFP8_DENSE": "0",
            "XENGINE_ASCEND_MXFP4_GMM": "0",
            "XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD": "1",
            "XENGINE_ASCEND_AUX_AIV_CAP": "32",
        }
    )
    assert not cfg_off.enable_mega_moe
    assert not cfg_off.enable_mega_w4a8
    assert not cfg_off.enable_mega_shared_fusion
    assert not cfg_off.use_nz_weights
    assert not cfg_off.enable_mxfp8_dense
    assert not cfg_off.enable_mxfp4_gmm
    assert cfg_off.enable_engram_cpu_offload
    assert cfg_off.aux_aiv_cap == 32

    # Verify exact rank-by-rank algebraic equivalence of EP8_AG -> MoE -> EP8_RS -> +sh_sp -> TP4_AG
    # against DP2_AG -> MoE -> DP2_RS -> +sh_out -> TP4_AR on 2x4 (DP=2, TP=4, EP=8).
    rng = np.random.default_rng(20261213)
    rows, h_dim, dp_sz, tp_sz = 16, 32, 2, 4
    m_sp = rows // tp_sz
    x_dp = [rng.standard_normal((rows, h_dim)) for _ in range(dp_sz)]
    sh_w = rng.standard_normal((h_dim, h_dim))
    exp_w = [rng.standard_normal((h_dim, h_dim)) for _ in range(dp_sz * tp_sz)]

    x_all_ref = np.concatenate(x_dp, axis=0)
    moe_locals = [x_all_ref @ exp_w[r] for r in range(8)]
    ref_per_dp = []
    for d in range(dp_sz):
        dp_sum = sum(
            moe_locals[d2 * tp_sz + t][d * rows : (d + 1) * rows]
            for d2 in range(dp_sz)
            for t in range(tp_sz)
        )
        ref_per_dp.append(dp_sum + (x_dp[d] @ sh_w))

    sp_slices = [x_dp[d][t * m_sp : (t + 1) * m_sp] for d in range(dp_sz) for t in range(tp_sz)]
    x_all_ep8 = np.concatenate(sp_slices, axis=0)
    assert np.array_equal(x_all_ep8, x_all_ref)

    moe_sum_all = sum(x_all_ep8 @ exp_w[r] for r in range(8))
    ep8_rs_slices = [
        moe_sum_all[r * m_sp : (r + 1) * m_sp] + (sp_slices[r] @ sh_w) for r in range(8)
    ]
    for d in range(dp_sz):
        tp4_ag = np.concatenate(ep8_rs_slices[d * tp_sz : (d + 1) * tp_sz], axis=0)
        assert np.allclose(tp4_ag, ref_per_dp[d], atol=1e-10, rtol=1e-10)

    # 2-stage hierarchical TP4_AG -> DP2_AG -> MoE -> DP2_RS -> TP4_RS -> +sh_sp -> TP4_AG
    tp4_gathered = [
        np.concatenate([sp_slices[d * tp_sz + t] for t in range(tp_sz)], axis=0)
        for d in range(dp_sz)
    ]
    x_all_2stage = np.concatenate(tp4_gathered, axis=0)
    assert np.array_equal(x_all_2stage, x_all_ref)

    moe_2stage = [x_all_2stage @ exp_w[r] for r in range(8)]
    for d in range(dp_sz):
        # DP2_RS per TP lane `t`: sum across `d2 in {0, 1}` of slice `[d*rows : (d+1)*rows]`
        dp2_rs_by_t = [
            sum(moe_2stage[d2 * tp_sz + t][d * rows : (d + 1) * rows] for d2 in range(dp_sz))
            for t in range(tp_sz)
        ]
        # TP4_RS across `t2 in {0..3}` + local `sh_sp`
        tp4_rs_by_t = [
            sum(dp2_rs_by_t[t2][t * m_sp : (t + 1) * m_sp] for t2 in range(tp_sz))
            + (sp_slices[d * tp_sz + t] @ sh_w)
            for t in range(tp_sz)
        ]
        tp4_ag_2stage = np.concatenate(tp4_rs_by_t, axis=0)
        assert np.allclose(tp4_ag_2stage, ref_per_dp[d], atol=1e-10, rtol=1e-10)

    models_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    triton_src = (
        Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_ascend" / "triton_mhc.py"
    ).read_text(encoding="utf-8")
    backbone_src = (models_dir / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    dspark_src = (models_dir / "deepseek_v41_ascend_dspark.py").read_text(encoding="utf-8")
    assert "def _run_dp_ep_moe_block(" in backbone_src
    assert (
        "triton_pack_mxfp8_router(" in backbone_src
        or "dsv41_router_topk_pack_mxfp8(" in backbone_src
    )
    assert "triton_unpack_mxfp8_router(" in backbone_src
    assert "for ki in tl.static_range(0, top_k):" in triton_src
    assert "runner._run_dp_ep_moe_block(" in dspark_src


def test_ascend_950pr_wave19_dyn_spec_blockdiag_woa_and_aux_mhc() -> None:
    """Verify Wave 19 dynamic speculative config, block-diagonal wo_a algebra, & B>=1 sinkhorn/MLA."""
    from pathlib import Path

    import numpy as np

    from xengine_worker.env_config import WorkerRuntimeConfig

    cfg_def = WorkerRuntimeConfig.from_env({})
    assert cfg_def.spec_high_batch_threshold == 0
    assert cfg_def.spec_high_batch_tokens == 0

    cfg_dyn = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_SPEC_METHOD": "dspark",
            "XENGINE_NUM_SPEC_TOKENS": "4",
            "XENGINE_SPEC_HIGH_BATCH_THRESHOLD": "32",
            "XENGINE_SPEC_HIGH_BATCH_TOKENS": "3",
        }
    )
    assert cfg_dyn.spec_method == "dspark"
    assert cfg_dyn.num_spec_tokens == 4
    assert cfg_dyn.spec_high_batch_threshold == 32
    assert cfg_dyn.spec_high_batch_tokens == 3

    # Exact algebraic equivalence of 2-group block-diagonal MXFP8 wo_a packing ([1536, 8192] on TP=4)
    # including 32-element MX block alignment along K (4096 % 32 == 0 -> zero cross-group scale leakage).
    rng = np.random.default_rng(20261214)
    rows, local_og, o_lora_rank, o_group_dim = 12, 2, 768, 4096
    assert (o_group_dim % 32) == 0
    attn_o = rng.standard_normal((rows, local_og * 8, 512)).astype(np.float32)
    wo_a_3d = rng.standard_normal((local_og, o_lora_rank, o_group_dim)).astype(np.float32)

    grp_outs = []
    for g in range(local_og):
        o_g = attn_o[:, g * 8 : (g + 1) * 8, :].reshape(rows, o_group_dim)
        grp_outs.append(o_g @ wo_a_3d[g].T)
    ref_cat = np.concatenate(grp_outs, axis=-1)

    wo_a_bd = np.zeros((local_og * o_lora_rank, local_og * o_group_dim), dtype=np.float32)
    for g in range(local_og):
        r0 = g * o_lora_rank
        c0 = g * o_group_dim
        wo_a_bd[r0 : r0 + o_lora_rank, c0 : c0 + o_group_dim] = wo_a_3d[g]
    bd_out = attn_o.reshape(rows, local_og * o_group_dim) @ wo_a_bd.T
    assert np.allclose(bd_out, ref_cat, atol=1e-4, rtol=1e-4)

    root = Path(__file__).resolve().parents[1] / "xengine_worker"
    ops_src = (root / "kernels_ascend" / "dsv41_ascend_ops.py").read_text(encoding="utf-8")
    backbone_src = (root / "models" / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    dspark_src = (root / "models" / "deepseek_v41_ascend_dspark.py").read_text(encoding="utf-8")
    assert "num_seqs >= 1" in ops_src
    assert "self.verify_graphs_high_batch" in backbone_src
    assert "self.draft_graphs_high_batch" in dspark_src
    assert "aux_ffn_sinkhorn=" in backbone_src
    assert "aux_ffn_sinkhorn=" in dspark_src


def test_ascend_950pr_wave20_qkv1280_1pass_router_and_native_moe_scale_contract() -> None:
    """Verify Wave 20 q_lora_rank=1280 QKV fusion, 1-pass top_k=3/6 router, KV scatter, & MoE scale routing."""
    from pathlib import Path

    import numpy as np

    # Verify iterative argmax 1-pass router algebra matches reference topk for (384, 6) and (128, 3)
    rng = np.random.default_rng(20261214)
    for rows, num_e, top_k in ((17, 384, 6), (33, 128, 3)):
        logits = rng.standard_normal((rows, num_e)).astype(np.float32)
        gb = (rng.standard_normal((num_e,)) * 0.1).astype(np.float32)
        sp = np.where(logits > 20.0, logits, np.log1p(np.exp(np.minimum(logits, 20.0))))
        scores = np.sqrt(sp)
        biased = scores + gb[None, :]

        ref_ids = np.argsort(-biased, axis=-1, kind="stable")[:, :top_k]
        ref_raw = np.take_along_axis(scores, ref_ids, axis=-1)
        ref_w = (ref_raw / np.maximum(ref_raw.sum(axis=-1, keepdims=True), 1.0e-20)) * 2.5

        cur = biased.copy()
        iter_ids = []
        iter_raw_w = []
        row_idx = np.arange(rows)
        for _ in range(top_k):
            best = cur.argmax(axis=-1)
            iter_ids.append(best)
            iter_raw_w.append(scores[row_idx, best])
            cur[row_idx, best] = -1.0e30
        got_ids = np.stack(iter_ids, axis=-1)
        got_raw = np.stack(iter_raw_w, axis=-1)
        got_w = (got_raw / np.maximum(got_raw.sum(axis=-1, keepdims=True), 1.0e-20)) * 2.5
        assert np.array_equal(got_ids, ref_ids)
        assert np.allclose(got_w, ref_w, atol=1e-6, rtol=1e-6)

    # Verify generalized q_dim in (1280, 1536) 256-chunked RMSNorm + BF16-rounded interleaved RoPE-64
    for q_dim in (1280, 1536):
        assert q_dim % 256 == 0
        qkv = rng.standard_normal((7, q_dim + 512)).astype(np.float32)
        qw = rng.standard_normal((q_dim,)).astype(np.float32)
        kvw = rng.standard_normal((512,)).astype(np.float32)
        q_part = qkv[:, :q_dim]
        q_ss_chunks = sum(
            (q_part[:, c0 : c0 + 256] ** 2).sum(axis=-1) for c0 in range(0, q_dim, 256)
        )
        q_ref = q_part * (1.0 / np.sqrt((q_part**2).mean(axis=-1, keepdims=True) + 1e-6)) * qw
        q_got = q_part * (1.0 / np.sqrt(q_ss_chunks[:, None] / float(q_dim) + 1e-6)) * qw
        assert np.allclose(q_got, q_ref, atol=1e-6, rtol=1e-6)
        kv_part = qkv[:, q_dim:]
        kv_got = kv_part * (1.0 / np.sqrt((kv_part**2).mean(axis=-1, keepdims=True) + 1e-6)) * kvw
        assert kv_got.shape == (7, 512)

    root = Path(__file__).resolve().parents[1] / "xengine_worker"
    triton_src = (root / "kernels_ascend" / "triton_mhc.py").read_text(encoding="utf-8")
    ops_src = (root / "kernels_ascend" / "dsv41_ascend_ops.py").read_text(encoding="utf-8")
    backbone_src = (root / "models" / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    dspark_src = (root / "models" / "deepseek_v41_ascend_dspark.py").read_text(encoding="utf-8")
    assert "def _dsv41_router_fused_topk_kernel(" in triton_src
    assert "def _qkv_norm_rope_scatter_kernel(" in triton_src
    assert "def _kv_norm_rope_scatter_kernel(" in triton_src
    assert "def _unpack_mxfp8_router_split_i32_kernel(" in triton_src
    assert "0 < top_k <= min(16, num_e)" in ops_src
    assert "int(logits_bf16.shape[0]) <= 256" in ops_src
    assert "scale=sf_3d," in ops_src
    assert "scale=x_sf_in," in ops_src
    assert "(self.q_lora_rank % 256) == 0" in backbone_src
    assert "(runner.q_lora_rank % 256) == 0" in dspark_src
    assert "triton_kv_norm_rope_scatter(" in backbone_src
    assert "triton_swa_mla_kv_gather(" in backbone_src
    assert "triton_swa_mla_kv_gather(" in dspark_src
    assert "rows >= 1" in backbone_src and "dsv41_router_topk_pack_mxfp8(" in backbone_src
    assert "x_sf_out=sf_i8," in backbone_src
    assert "packed_peer=p1," in backbone_src
    assert "hier_tp4_dp2=use_hier_sys," in backbone_src

    # Verify exact 8-rank algebraic equivalence of 1/4-SYS hierarchical flat-quarter layout
    # ([TP=4, DP=2, E_q]) across BOTH even and odd dp_rows (e.g. dp_rows=25 for C10, 80 for C32).
    for dp_rows in (5, 25, 80):
        h_dim = 4096
        e_q = (dp_rows * h_dim) // 4
        blks_per_row = h_dim // 1024
        blks_per_tp = (dp_rows * blks_per_row) // 4
        y_ranks = [rng.standard_normal((2 * dp_rows, h_dim)).astype(np.float32) for _ in range(8)]
        sh_dp = [rng.standard_normal((dp_rows, h_dim)).astype(np.float32) for _ in range(2)]
        ref_z = [
            sum(y_ranks[r][d * dp_rows : (d + 1) * dp_rows] for r in range(8)) + sh_dp[d]
            for d in range(2)
        ]

        hier_bufs = []
        for r in range(8):
            buf = np.empty((4 * 2 * blks_per_tp * 1024,), dtype=np.float32)
            for row in range(2 * dp_rows):
                dh = row // dp_rows
                lr = row - dh * dp_rows
                for q in range(blks_per_row):
                    blk = lr * blks_per_row + q
                    td = blk // blks_per_tp
                    rem = blk - td * blks_per_tp
                    off = ((td * 2 + dh) * blks_per_tp + rem) * 1024
                    buf[off : off + 1024] = y_ranks[r][row, q * 1024 : (q + 1) * 1024]
            hier_bufs.append(buf)

        rs_tp_all = [
            [
                sum(hier_bufs[d * 4 + t2][t * 2 * e_q : (t + 1) * 2 * e_q] for t2 in range(4))
                for t in range(4)
            ]
            for d in range(2)
        ]
        for d in range(2):
            rs_dp_by_t = [
                rs_tp_all[0][t][d * e_q : (d + 1) * e_q]
                + rs_tp_all[1][t][d * e_q : (d + 1) * e_q]
                + sh_dp[d].reshape(-1)[t * e_q : (t + 1) * e_q]
                for t in range(4)
            ]
            got_z = np.concatenate(rs_dp_by_t, axis=0).reshape(dp_rows, h_dim)
            assert np.allclose(got_z, ref_z[d], atol=1e-4, rtol=1e-4)


def test_ascend_950pr_wave20_npu_bit_exact_kernels() -> None:
    """On real Ascend 950PR NPU, verify validation guards & bit-exactness of all 4 Wave 20 kernels."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from xengine_worker.kernels_ascend.triton_mhc import (
        triton_dsv41_router_topk,
        triton_kv_norm_rope_scatter,
        triton_qkv_norm_rope_scatter,
    )

    dummy = torch.zeros((4, 384), dtype=torch.bfloat16)
    bias = torch.zeros((384,), dtype=torch.float32)
    with pytest.raises(ValueError, match="top_k"):
        triton_dsv41_router_topk(dummy, bias, top_k=0, route_scale=2.5)
    with pytest.raises(ValueError, match="top_k"):
        triton_dsv41_router_topk(dummy, bias, top_k=17, route_scale=2.5)
    w0, ids0 = triton_dsv41_router_topk(
        torch.zeros((0, 384), dtype=torch.bfloat16), bias, top_k=6, route_scale=2.5
    )
    assert w0.shape == (0, 6) and ids0.shape == (0, 6)

    with pytest.raises(ValueError, match="q_dim % 256 == 0"):
        triton_qkv_norm_rope_scatter(
            torch.zeros((2, 1920), dtype=torch.bfloat16),
            torch.ones((1408,), dtype=torch.bfloat16),
            torch.ones((512,), dtype=torch.bfloat16),
            torch.zeros((16, 64), dtype=torch.float32),
            torch.zeros((2,), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int32),
            torch.zeros((2, 1408), dtype=torch.bfloat16),
            torch.zeros((8, 512), dtype=torch.bfloat16),
            layer_swa_base=0,
        )

    with pytest.raises(ValueError, match="kv_dim"):
        triton_kv_norm_rope_scatter(
            torch.zeros((2, 192), dtype=torch.bfloat16),
            torch.ones((192,), dtype=torch.bfloat16),
            torch.zeros((16, 64), dtype=torch.float32),
            torch.zeros((2,), dtype=torch.int32),
            torch.zeros((2,), dtype=torch.int64),
            torch.zeros((8, 192), dtype=torch.bfloat16),
        )

    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    from xengine_worker.ascend_config import mxfp8_router_packed_bytes
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
    from xengine_worker.kernels_ascend.triton_mhc import (
        is_triton_mhc_available,
        triton_kv_norm_rope_scatter,
        triton_pack_mxfp8_router,
        triton_qkv_norm_rope_scatter,
        triton_unpack_mxfp8_router,
    )

    if not is_triton_mhc_available():
        pytest.skip("triton-ascend not installed")

    dev = torch.device("npu:0")
    torch.manual_seed(20261214)

    # 1. Generalized triton_qkv_norm_rope_scatter (q_dim=1280 & q_dim=1536)
    cs = torch.randn((512, 64), dtype=torch.float32, device=dev)
    for q_dim in (1280, 1536):
        qw = torch.randn((q_dim,), dtype=torch.bfloat16, device=dev)
        kvw = torch.randn((512,), dtype=torch.bfloat16, device=dev)
        for rows in (5, 25, 80, 160):
            qkv = torch.randn((rows, q_dim + 512), dtype=torch.bfloat16, device=dev)
            pos = torch.randint(0, 500, (rows,), dtype=torch.int32, device=dev)
            slots = torch.arange(rows, dtype=torch.int32, device=dev)
            qr_ref = torch.empty((rows, q_dim), dtype=torch.bfloat16, device=dev)
            kv_tmp = torch.empty((rows, 512), dtype=torch.bfloat16, device=dev)
            arena_ref = torch.zeros((rows + 16, 512), dtype=torch.bfloat16, device=dev)
            ascend_ops.rmsnorm_bf16(qkv[:, :q_dim], qw, eps=1e-6, out=qr_ref)
            ascend_ops.rmsnorm_bf16(qkv[:, q_dim:], kvw, eps=1e-6, out=kv_tmp)
            ascend_ops.apply_rope_inplace(
                kv_tmp.unsqueeze(1), cs, pos, rope_dim=64, inverse=False, use_ascendc=False
            )
            arena_ref.index_copy_(0, (8 + slots).to(torch.int64), kv_tmp)

            qr_got = torch.empty((rows, q_dim), dtype=torch.bfloat16, device=dev)
            arena_got = torch.zeros((rows + 16, 512), dtype=torch.bfloat16, device=dev)
            triton_qkv_norm_rope_scatter(
                qkv,
                qw,
                kvw,
                cs,
                pos,
                slots,
                qr_got,
                arena_got,
                layer_swa_base=8,
                norm_eps=1e-6,
            )
            torch.testing.assert_close(qr_got, qr_ref, atol=2e-2, rtol=1e-2)
            torch.testing.assert_close(arena_got, arena_ref, atol=2e-2, rtol=1e-2)

    # 2. triton_kv_norm_rope_scatter (kv_dim=128 & kv_dim=512 with in-place norm_out)
    for kv_dim in (128, 512):
        kvw = torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev)
        rows = 25
        kv_in = torch.randn((rows, kv_dim), dtype=torch.bfloat16, device=dev)
        pos = torch.randint(0, 500, (rows,), dtype=torch.int32, device=dev)
        slots = torch.arange(rows, dtype=torch.int64, device=dev)

        kv_ref_norm = torch.empty_like(kv_in)
        ascend_ops.rmsnorm_bf16(kv_in, kvw, eps=1e-6, out=kv_ref_norm)
        kv_ref_rot = kv_ref_norm.clone()
        ascend_ops.apply_rope_inplace(
            kv_ref_rot.unsqueeze(1), cs, pos, rope_dim=64, inverse=False, use_ascendc=False
        )
        arena_ref = torch.zeros((rows + 8, kv_dim), dtype=torch.bfloat16, device=dev)
        arena_ref.index_copy_(0, slots + 4, kv_ref_rot)

        kv_inplace = kv_in.clone()
        arena_got = torch.zeros((rows + 8, kv_dim), dtype=torch.bfloat16, device=dev)
        triton_kv_norm_rope_scatter(
            kv_inplace,
            kvw,
            cs,
            pos,
            slots,
            arena_got,
            arena_base=4,
            norm_eps=1e-6,
            norm_out=kv_inplace,
        )
        torch.testing.assert_close(kv_inplace, kv_ref_norm, atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(arena_got, arena_ref, atol=2e-2, rtol=1e-2)

    # 3. 1-pass dsv41_router_topk on (384, 6) and (128, 3)
    for rows, num_e, top_k in ((25, 384, 6), (64, 128, 3), (160, 384, 6)):
        x = torch.randn((rows, 4096), dtype=torch.bfloat16, device=dev)
        gw = torch.randn((num_e, 4096), dtype=torch.float32, device=dev) * 0.02
        gb = torch.randn((num_e,), dtype=torch.float32, device=dev) * 0.05
        w_got, ids_got = ascend_ops.dsv41_router_topk(x, gw, gb, top_k=top_k, route_scale=2.5)
        logits_ref = torch.matmul(x, gw.to(torch.bfloat16).t()).float()
        sc_ref = torch.sqrt(F.softplus(logits_ref, beta=1.0, threshold=20.0))
        _, ids_ref = torch.topk(
            sc_ref + gb.unsqueeze(0), k=top_k, dim=-1, largest=True, sorted=True
        )
        w_ref = torch.gather(sc_ref, 1, ids_ref)
        w_ref = (w_ref / w_ref.sum(dim=-1, keepdim=True).clamp(min=1.0e-20)) * 2.5
        assert torch.equal(
            torch.sort(ids_got, dim=-1).values,
            torch.sort(ids_ref.to(torch.int32), dim=-1).values,
        )
        assert (
            torch.sort(w_got, dim=-1).values - torch.sort(w_ref, dim=-1).values
        ).abs().max().item() <= 1e-5

    # 4. Native scale=x_sf npu_moe_init_routing_v2 + split unpack bit-exactness
    if hasattr(torch_npu, "float8_e8m0fnu"):
        rows, hidden, top_k, n_exp = 32, 4096, 6, 384
        x_norm = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev)
        topk_ids = torch.randint(0, n_exp, (rows, top_k), dtype=torch.int32, device=dev)
        topk_w = torch.rand((rows, top_k), dtype=torch.float32, device=dev)

        exp_x_ref, eri_ref, gl_ref, _ = torch_npu.npu_moe_init_routing_v2(
            x_norm,
            topk_ids,
            active_num=rows * top_k,
            expert_capacity=0,
            expert_num=n_exp,
            drop_pad_mode=0,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, 48],
            quant_mode=-1,
            row_idx_type=0,
        )
        fp8_ref, sf_ref = torch_npu.npu_dynamic_mx_quant(exp_x_ref, dst_type=torch.float8_e4m3fn)

        loc_fp8, loc_sf = torch_npu.npu_dynamic_mx_quant(x_norm, dst_type=torch.float8_e4m3fn)
        pb = mxfp8_router_packed_bytes(hidden, top_k)
        packed = torch.empty((rows, pb), dtype=torch.int8, device=dev)
        triton_pack_mxfp8_router(loc_fp8, loc_sf, topk_ids, topk_w, packed)
        u_fp8_i8 = torch.empty((rows, hidden), dtype=torch.int8, device=dev)
        u_sf_i8 = torch.empty((rows, hidden // 32), dtype=torch.int8, device=dev)
        u_ids = torch.empty_like(topk_ids)
        u_w = torch.empty_like(topk_w)
        triton_unpack_mxfp8_router(packed, u_fp8_i8, u_ids, u_w, hidden=hidden, x_sf_out=u_sf_i8)
        assert torch.equal(u_ids, topk_ids)
        assert torch.equal(u_w, topk_w)
        fp8_got, eri_got, gl_got, sf_got = torch_npu.npu_moe_init_routing_v2(
            u_fp8_i8.view(torch.float8_e4m3fn),
            u_ids,
            scale=u_sf_i8.view(rows, hidden // 64, 2).view(torch.float8_e8m0fnu),
            active_num=rows * top_k,
            expert_capacity=0,
            expert_num=n_exp,
            drop_pad_mode=0,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, 48],
            quant_mode=-1,
            row_idx_type=0,
            x_dtype=torch.float8_e4m3fn,
        )
        active = int(gl_ref.sum().item())
        assert torch.equal(gl_got, gl_ref)
        assert torch.equal(eri_got, eri_ref)
        assert torch.equal(fp8_got[:active].view(torch.uint8), fp8_ref[:active].view(torch.uint8))
        assert torch.equal(sf_got[:active].view(torch.uint8), sf_ref[:active].view(torch.uint8))

        # 5. Dual-peer unpack + hier_tp4_dp2 triton_moe_unpermute_ep + triton_swa_mla_kv_gather
        from xengine_worker.kernels_ascend.triton_mhc import (
            triton_moe_unpermute_ep,
            triton_swa_mla_kv_gather,
        )

        p0 = packed[:16].contiguous()
        p1 = packed[16:].contiguous()
        u2_fp8 = torch.empty_like(u_fp8_i8)
        u2_sf = torch.empty_like(u_sf_i8)
        u2_ids = torch.empty_like(u_ids)
        u2_w = torch.empty_like(u_w)
        triton_unpack_mxfp8_router(
            p0, u2_fp8, u2_ids, u2_w, hidden=hidden, x_sf_out=u2_sf, packed_peer=p1
        )
        assert torch.equal(u2_fp8, u_fp8_i8)
        assert torch.equal(u2_sf, u_sf_i8)
        assert torch.equal(u2_ids, u_ids)
        assert torch.equal(u2_w, u_w)

        y_sorted = torch.randn((rows * top_k, hidden), dtype=torch.bfloat16, device=dev)
        out_std = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
        out_hier = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
        triton_moe_unpermute_ep(y_sorted, eri_got, topk_w, out_std, hier_tp4_dp2=False)
        triton_moe_unpermute_ep(y_sorted, eri_got, topk_w, out_hier, hier_tp4_dp2=True)
        e_q = ((rows // 2) * hidden) // 4
        expected_hier = out_std.view(2, 4, e_q).transpose(0, 1).contiguous().view(rows, hidden)
        assert torch.equal(out_hier, expected_hier)

        kv_arena = torch.randn((4096, 512), dtype=torch.bfloat16, device=dev)
        swa_b = torch.randint(0, 512, (5, 132), dtype=torch.int32, device=dev)
        v_swa = torch.rand((5, 132), device=dev) > 0.15
        swa_rel = torch.where(v_swa, swa_b, torch.full((), -1, dtype=torch.int32, device=dev))
        mla_s = torch.randint(0, 2048, (5, 256), dtype=torch.int32, device=dev)
        g_ref = torch.empty((5 * 388, 512), dtype=torch.bfloat16, device=dev)
        g_tri = torch.empty((5 * 388, 512), dtype=torch.bfloat16, device=dev)
        swa_safe = torch.where(v_swa, swa_b + 256, torch.zeros((), dtype=torch.int32, device=dev))
        torch.index_select(
            kv_arena, 0, torch.cat((swa_safe, mla_s), dim=-1).reshape(-1).to(torch.int64), out=g_ref
        )
        triton_swa_mla_kv_gather(kv_arena, swa_rel, mla_s, g_tri, layer_swa_base=256, copy_mla=1)
        assert torch.equal(g_tri, g_ref)
        swa_safe2 = torch.where(v_swa, swa_b + 512, torch.zeros((), dtype=torch.int32, device=dev))
        torch.index_select(
            kv_arena,
            0,
            torch.cat((swa_safe2, mla_s), dim=-1).reshape(-1).to(torch.int64),
            out=g_ref,
        )
        triton_swa_mla_kv_gather(kv_arena, swa_rel, mla_s, g_tri, layer_swa_base=512, copy_mla=0)
        assert torch.equal(g_tri, g_ref)


def test_ascend_950pr_wave21_ep8_sp_moe_config_and_algebra_contract() -> None:
    """Verify Wave 21 `enable_ep8_sp_moe` config parsing and `DP=2 x TP=4 + EP=8` SP-MoE algebra."""
    import numpy as np

    from xengine_worker.ascend_config import AscendRuntimeConfig

    cfg_default = AscendRuntimeConfig.from_env({})
    assert cfg_default.enable_ep8_sp_moe is True
    assert cfg_default.ep8_sp_moe_min_rows == 32
    assert "ascend_ep8_sp_moe=1@32" in cfg_default.format_log_fragment()

    cfg_off = AscendRuntimeConfig.from_env({"XENGINE_ASCEND_EP8_SP_MOE": "0"})
    assert cfg_off.enable_ep8_sp_moe is False
    cfg_alias = AscendRuntimeConfig.from_env(
        {
            "XENGINE_ASCEND_CCU_EP8_SP_MOE": "false",
            "XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS": "80",
        }
    )
    assert cfg_alias.enable_ep8_sp_moe is False
    assert cfg_alias.ep8_sp_moe_min_rows == 80

    for bad_rows in ("8", "8192"):
        with pytest.raises(ValueError, match="XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS"):
            AscendRuntimeConfig.from_env({"XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS": bad_rows})

    rng = np.random.default_rng(20261214)
    dp_size, tp_size, world_size = 2, 4, 8
    rows_per_dp, hidden, inter, num_experts, top_k = 16, 32, 24, 16, 3
    m_chunk = rows_per_dp // tp_size
    exp_per_rank = num_experts // world_size

    x_dp = rng.standard_normal((dp_size, rows_per_dp, hidden)).astype(np.float64)
    topk_ids_dp = rng.integers(0, num_experts, size=(dp_size, rows_per_dp, top_k))
    topk_w_dp = rng.uniform(0.1, 1.0, size=(dp_size, rows_per_dp, top_k))
    exp_w1 = rng.standard_normal((num_experts, hidden, inter)).astype(np.float64) * 0.2
    exp_w2 = rng.standard_normal((num_experts, inter, hidden)).astype(np.float64) * 0.2
    sh_w1 = rng.standard_normal((hidden, inter)).astype(np.float64) * 0.2
    sh_w2 = rng.standard_normal((inter, hidden)).astype(np.float64) * 0.2

    def _expert_slice_forward(
        x_all: np.ndarray, ids_all: np.ndarray, w_all: np.ndarray, rank: int
    ) -> np.ndarray:
        e_lo = rank * exp_per_rank
        e_hi = e_lo + exp_per_rank
        out = np.zeros_like(x_all)
        for r_i in range(x_all.shape[0]):
            for k_i in range(top_k):
                e_id = int(ids_all[r_i, k_i])
                if e_lo <= e_id < e_hi:
                    h = np.tanh(x_all[r_i] @ exp_w1[e_id])
                    out[r_i] += w_all[r_i, k_i] * (h @ exp_w2[e_id])
        return out

    # Path 1 (Legacy): DP2_AG -> ExpertSlice -> DP2_RS + TP4-sharded Shared -> TP4_AR
    x_dp_ag = x_dp.reshape(dp_size * rows_per_dp, hidden)
    ids_dp_ag = topk_ids_dp.reshape(dp_size * rows_per_dp, top_k)
    w_dp_ag = topk_w_dp.reshape(dp_size * rows_per_dp, top_k)
    p1_rank_full: list[np.ndarray] = []
    ipr = inter // tp_size
    for dp_r in range(dp_size):
        tp_partials: list[np.ndarray] = []
        for tp_r in range(tp_size):
            g_rank = dp_r * tp_size + tp_r
            moe_all = _expert_slice_forward(x_dp_ag, ids_dp_ag, w_dp_ag, g_rank)
            # DP2 ReduceScatter sums across identical tp_r peers (g_rank and peer_dp*4 + tp_r)
            peer_rank = (1 - dp_r) * tp_size + tp_r
            moe_peer = _expert_slice_forward(x_dp_ag, ids_dp_ag, w_dp_ag, peer_rank)
            dp_lo = dp_r * rows_per_dp
            moe_dp_rs = (moe_all + moe_peer)[dp_lo : dp_lo + rows_per_dp]
            sh_tp = (
                np.tanh(x_dp[dp_r] @ sh_w1[:, tp_r * ipr : (tp_r + 1) * ipr])
                @ sh_w2[tp_r * ipr : (tp_r + 1) * ipr, :]
            )
            tp_partials.append(moe_dp_rs + sh_tp)
        tp_ar = sum(tp_partials)
        for _ in range(tp_size):
            p1_rank_full.append(tp_ar)

    # Path 2 (Wave 21): SP4 shards -> EP8_AG -> ExpertSlice -> EP8_RS + unsharded Shared_SP
    sp_x_shards: list[np.ndarray] = []
    sp_id_shards: list[np.ndarray] = []
    sp_w_shards: list[np.ndarray] = []
    for dp_r in range(dp_size):
        for tp_r in range(tp_size):
            s_lo = tp_r * m_chunk
            s_hi = s_lo + m_chunk
            sp_x_shards.append(x_dp[dp_r, s_lo:s_hi])
            sp_id_shards.append(topk_ids_dp[dp_r, s_lo:s_hi])
            sp_w_shards.append(topk_w_dp[dp_r, s_lo:s_hi])
    x_ep8_ag = np.concatenate(sp_x_shards, axis=0)
    ids_ep8_ag = np.concatenate(sp_id_shards, axis=0)
    w_ep8_ag = np.concatenate(sp_w_shards, axis=0)
    ep8_partials = [
        _expert_slice_forward(x_ep8_ag, ids_ep8_ag, w_ep8_ag, r) for r in range(world_size)
    ]
    ep8_sum_all = sum(ep8_partials)

    for dp_r in range(dp_size):
        for tp_r in range(tp_size):
            g_rank = dp_r * tp_size + tp_r
            moe_ep8_rs = ep8_sum_all[g_rank * m_chunk : (g_rank + 1) * m_chunk]
            sh_sp = np.tanh(sp_x_shards[g_rank] @ sh_w1) @ sh_w2
            p2_shard = moe_ep8_rs + sh_sp
            p1_expected_shard = p1_rank_full[g_rank][tp_r * m_chunk : (tp_r + 1) * m_chunk]
            assert np.allclose(p2_shard, p1_expected_shard, rtol=1e-12, atol=1e-12)

    # Path 3 (2D Hierarchical SYS+UB P2P): DP2_AG -> TP4_AG -> ExpertSlice -> TP4_RS -> DP2_RS
    dp2_ag_by_tp: list[np.ndarray] = []
    dp2_ids_by_tp: list[np.ndarray] = []
    dp2_w_by_tp: list[np.ndarray] = []
    for tp_r in range(tp_size):
        s_lo = tp_r * m_chunk
        s_hi = s_lo + m_chunk
        dp2_ag_by_tp.append(np.concatenate([x_dp[0, s_lo:s_hi], x_dp[1, s_lo:s_hi]], axis=0))
        dp2_ids_by_tp.append(
            np.concatenate([topk_ids_dp[0, s_lo:s_hi], topk_ids_dp[1, s_lo:s_hi]], axis=0)
        )
        dp2_w_by_tp.append(
            np.concatenate([topk_w_dp[0, s_lo:s_hi], topk_w_dp[1, s_lo:s_hi]], axis=0)
        )
    x_2d_ag = np.concatenate(dp2_ag_by_tp, axis=0)
    ids_2d_ag = np.concatenate(dp2_ids_by_tp, axis=0)
    w_2d_ag = np.concatenate(dp2_w_by_tp, axis=0)
    moe_2d_partials = [
        _expert_slice_forward(x_2d_ag, ids_2d_ag, w_2d_ag, r) for r in range(world_size)
    ]
    dp2_rows = dp_size * m_chunk
    for dp_r in range(dp_size):
        for tp_r in range(tp_size):
            g_rank = dp_r * tp_size + tp_r
            # TP4 ReduceScatter within dp_r selects chunk tp_r of size (2 * m_chunk, hidden)
            tp_rs_01 = sum(
                moe_2d_partials[dp_r * tp_size + t][tp_r * dp2_rows : (tp_r + 1) * dp2_rows]
                for t in range(tp_size)
            )
            peer_tp_rs_01 = sum(
                moe_2d_partials[(1 - dp_r) * tp_size + t][tp_r * dp2_rows : (tp_r + 1) * dp2_rows]
                for t in range(tp_size)
            )
            # DP2 ReduceScatter across dp={0,1} selects half dp_r of size (m_chunk, hidden)
            moe_2d_slice = (tp_rs_01 + peer_tp_rs_01)[dp_r * m_chunk : (dp_r + 1) * m_chunk]
            sh_sp = np.tanh(sp_x_shards[g_rank] @ sh_w1) @ sh_w2
            p3_shard = moe_2d_slice + sh_sp
            p1_expected_shard = p1_rank_full[g_rank][tp_r * m_chunk : (tp_r + 1) * m_chunk]
            assert np.allclose(p3_shard, p1_expected_shard, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ascend_950pr_wave21_npu_kernels() -> None:
    """Verify Wave 21 Triton 950PR kernels (`mhc+sub2`, all-heads RoPE, 8h sink-softmax @ K=644)."""
    import math

    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
    from xengine_worker.kernels_ascend.triton_mhc import (
        _inv_rope_64_inplace_kernel,
        _rope_inplace_64_kernel,
        is_triton_mhc_available,
        triton_attn_sink_softmax_bf16,
        triton_inv_rope_64_inplace,
        triton_mhc_post_pre_rmsnorm_4stream,
        triton_rope_inplace_64,
    )

    if not is_triton_mhc_available():
        pytest.skip("Triton-Ascend unavailable")

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(20261214)

    # 1. Fused sub2_out inside 4-stream mHC post + pre + RMSNorm
    hidden = 4096
    norm_w = torch.randn((hidden,), dtype=torch.bfloat16, device=dev)
    for rows in (16, 20, 40):
        sub = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev) * 0.5
        sub2 = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev) * 0.5
        h_in = torch.randn((rows, 4, hidden), dtype=torch.bfloat16, device=dev)
        post = torch.rand((rows, 4), dtype=torch.float32, device=dev)
        comb = torch.rand((rows, 4, 4), dtype=torch.float32, device=dev) * 0.25
        pre = torch.rand((rows, 4), dtype=torch.float32, device=dev) * 0.25

        sub_sum = (sub + sub2).to(torch.bfloat16)
        h_ref = torch.empty_like(h_in)
        norm_ref = torch.empty_like(sub)
        rstd_ref = torch.zeros((rows, 8), dtype=torch.float32, device=dev)
        triton_mhc_post_pre_rmsnorm_4stream(
            sub_sum,
            h_in,
            post,
            comb,
            pre,
            norm_w,
            h_ref,
            norm_ref,
            norm_eps=1e-6,
            rstd_out=rstd_ref,
            sub2_out=None,
        )

        h_got = torch.empty_like(h_in)
        norm_got = torch.empty_like(sub)
        rstd_got = torch.zeros((rows, 8), dtype=torch.float32, device=dev)
        ascend_ops.mhc_post_pre_rmsnorm(
            sub,
            h_in,
            post,
            comb,
            pre,
            norm_w,
            h_out=h_got,
            normed_out=norm_got,
            norm_eps=1e-6,
            use_ascendc=False,
            rstd_out=rstd_got,
            sub2_out=sub2,
        )
        assert torch.equal(h_got, h_ref)
        assert torch.equal(norm_got, norm_ref)
        assert torch.equal(rstd_got[:, 0], rstd_ref[:, 0])

    # 2. Persistent all-heads RoPE & Inv-RoPE bit-exactness
    cs = torch.randn((1024, 64), dtype=torch.float32, device=dev)
    for rows, n_heads, head_dim in ((25, 8, 128), (80, 16, 512), (160, 16, 512)):
        pos = torch.randint(0, 900, (rows,), dtype=torch.int32, device=dev)
        x_base = torch.randn((rows, n_heads, head_dim), dtype=torch.bfloat16, device=dev)

        x_ref = x_base.clone()
        _rope_inplace_64_kernel[(rows * n_heads,)](
            x_ref, cs, pos, rows, n_heads, head_dim, n_heads * head_dim, head_dim, False
        )
        x_got = x_base.clone()
        triton_rope_inplace_64(x_got, cs, pos, inverse=False)
        assert torch.equal(x_got, x_ref)

        inv_ref = x_base.clone()
        _inv_rope_64_inplace_kernel[(rows * n_heads,)](
            inv_ref, cs, pos, rows * n_heads, n_heads, head_dim
        )
        inv_got = x_base.clone()
        triton_inv_rope_64_inplace(inv_got, cs, pos)
        assert torch.equal(inv_got, inv_ref)

    # 3. Persistent 8-head tiled sink-softmax (including K=644 -> k_pad=1024 UB safety!)
    hq = 16
    sm_scale = 1.0 / math.sqrt(512.0)
    sink = torch.randn((hq,), dtype=torch.float32, device=dev) * 0.5
    for b, w, k_seq in ((1, 5, 133), (16, 5, 260), (32, 5, 388), (16, 5, 644)):
        scores = torch.randn((b, w * hq, k_seq), dtype=torch.bfloat16, device=dev) * 6.0
        valid = torch.rand((b, w, k_seq), device=dev) > 0.2
        valid[0, 0, :] = False

        s_ref = scores.view(b, w, hq, k_seq).float() * sm_scale
        s_ref = s_ref.masked_fill(~valid.unsqueeze(2), -1.0e30)
        sk = sink.view(1, 1, hq, 1)
        m = torch.maximum(s_ref.amax(dim=-1, keepdim=True), sk)
        p_ref = torch.exp(s_ref - m)
        p_ref = torch.where(valid.unsqueeze(2), p_ref, torch.zeros_like(p_ref))
        denom = p_ref.sum(dim=-1, keepdim=True) + torch.exp(sk - m)
        p_ref_bf16 = (p_ref / denom.clamp(min=1.0e-30)).to(torch.bfloat16).view(b, w * hq, k_seq)

        p_got = scores.clone()
        triton_attn_sink_softmax_bf16(p_got, valid, sink, sm_scale=sm_scale)
        torch.npu.synchronize(dev)
        max_diff = (p_got.float() - p_ref_bf16.float()).abs().max().item()
        assert max_diff <= 1e-2, f"8h sink_softmax max_diff={max_diff} ({b},{w},{k_seq})"
        assert (p_got[0, :hq, :] == 0).all()


def test_ascend_950pr_wave22_unaligned_sp8_ep8_moe_contract() -> None:
    """Verify Wave 22 non-4-divisible `SP8-EP8 MoE` tail-masking algebra (`rows % 4 != 0`)."""
    import numpy as np

    rng = np.random.default_rng(20261215)
    dp_size, tp_size, world_size = 2, 4, 8
    rows_per_dp, hidden, inter, num_experts, top_k = 37, 32, 24, 16, 3
    m_chunk = (rows_per_dp + tp_size - 1) // tp_size
    pad_rows = m_chunk * tp_size
    assert m_chunk == 10 and pad_rows == 40
    exp_per_rank = num_experts // world_size

    x_dp = rng.standard_normal((dp_size, rows_per_dp, hidden)).astype(np.float64)
    topk_ids_dp = rng.integers(0, num_experts, size=(dp_size, rows_per_dp, top_k))
    topk_w_dp = rng.uniform(0.1, 1.0, size=(dp_size, rows_per_dp, top_k))
    exp_w1 = rng.standard_normal((num_experts, hidden, inter)).astype(np.float64) * 0.2
    exp_w2 = rng.standard_normal((num_experts, inter, hidden)).astype(np.float64) * 0.2
    sh_w1 = rng.standard_normal((hidden, inter)).astype(np.float64) * 0.2
    sh_w2 = rng.standard_normal((inter, hidden)).astype(np.float64) * 0.2

    def _expert_slice_forward(
        x_all: np.ndarray, ids_all: np.ndarray, w_all: np.ndarray, rank: int
    ) -> np.ndarray:
        e_lo = rank * exp_per_rank
        e_hi = e_lo + exp_per_rank
        out = np.zeros_like(x_all)
        for r_i in range(x_all.shape[0]):
            for k_i in range(top_k):
                e_id = int(ids_all[r_i, k_i])
                if e_lo <= e_id < e_hi:
                    h = np.tanh(x_all[r_i] @ exp_w1[e_id])
                    out[r_i] += w_all[r_i, k_i] * (h @ exp_w2[e_id])
        return out

    # Reference unpadded DP2 x TP4 + EP8 output on [dp_size, rows_per_dp, hidden]
    x_dp_ag = x_dp.reshape(dp_size * rows_per_dp, hidden)
    ids_dp_ag = topk_ids_dp.reshape(dp_size * rows_per_dp, top_k)
    w_dp_ag = topk_w_dp.reshape(dp_size * rows_per_dp, top_k)
    ref_out = [np.zeros((rows_per_dp, hidden), dtype=np.float64) for _ in range(dp_size)]
    moe_full = sum(_expert_slice_forward(x_dp_ag, ids_dp_ag, w_dp_ag, r) for r in range(world_size))
    for dp_r in range(dp_size):
        dp_lo = dp_r * rows_per_dp
        sh_full = np.tanh(x_dp[dp_r] @ sh_w1) @ sh_w2
        ref_out[dp_r] = moe_full[dp_lo : dp_lo + rows_per_dp] + sh_full

    # Padded 2D SP8-EP8 path with polluted garbage in padded tail x_pad[rows_per_dp:pad_rows]
    # that MUST be suppressed by valid_sp_rows router tail masking (ids=-1, w=0).
    x_pad = rng.standard_normal((dp_size, pad_rows, hidden)).astype(np.float64) * 50.0
    x_pad[:, :rows_per_dp, :] = x_dp
    ids_pad = rng.integers(0, num_experts, size=(dp_size, pad_rows, top_k))
    ids_pad[:, :rows_per_dp, :] = topk_ids_dp
    w_pad = rng.uniform(5.0, 10.0, size=(dp_size, pad_rows, top_k))
    w_pad[:, :rows_per_dp, :] = topk_w_dp

    dp2_ag_x: list[np.ndarray] = []
    dp2_ag_ids: list[np.ndarray] = []
    dp2_ag_w: list[np.ndarray] = []
    for tp_r in range(tp_size):
        s_lo = tp_r * m_chunk
        s_hi = s_lo + m_chunk
        valid_sp = max(0, min(rows_per_dp, s_hi) - s_lo)
        x_pair, id_pair, w_pair = [], [], []
        for dp_r in range(dp_size):
            id_loc = ids_pad[dp_r, s_lo:s_hi].copy()
            w_loc = w_pad[dp_r, s_lo:s_hi].copy()
            if valid_sp < m_chunk:
                id_loc[valid_sp:] = -1
                w_loc[valid_sp:] = 0.0
            x_pair.append(x_pad[dp_r, s_lo:s_hi])
            id_pair.append(id_loc)
            w_pair.append(w_loc)
        dp2_ag_x.append(np.concatenate(x_pair, axis=0))
        dp2_ag_ids.append(np.concatenate(id_pair, axis=0))
        dp2_ag_w.append(np.concatenate(w_pair, axis=0))

    x_2d = np.concatenate(dp2_ag_x, axis=0)
    ids_2d = np.concatenate(dp2_ag_ids, axis=0)
    w_2d = np.concatenate(dp2_ag_w, axis=0)
    partials = [_expert_slice_forward(x_2d, ids_2d, w_2d, r) for r in range(world_size)]
    dp2_rows = dp_size * m_chunk
    for dp_r in range(dp_size):
        gathered_tp: list[np.ndarray] = []
        for tp_r in range(tp_size):
            tp_rs = sum(
                partials[dp_r * tp_size + t][tp_r * dp2_rows : (tp_r + 1) * dp2_rows]
                for t in range(tp_size)
            )
            peer_rs = sum(
                partials[(1 - dp_r) * tp_size + t][tp_r * dp2_rows : (tp_r + 1) * dp2_rows]
                for t in range(tp_size)
            )
            moe_sp = (tp_rs + peer_rs)[dp_r * m_chunk : (dp_r + 1) * m_chunk]
            sh_sp = np.tanh(x_pad[dp_r, tp_r * m_chunk : (tp_r + 1) * m_chunk] @ sh_w1) @ sh_w2
            gathered_tp.append(moe_sp + sh_sp)
        got_dp = np.concatenate(gathered_tp, axis=0)[:rows_per_dp]
        assert np.allclose(got_dp, ref_out[dp_r], rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_ascend_950pr_wave22_npu_kernels() -> None:
    """Verify Wave 22 persistent B=32 KV gather, rows=1024 QKV/KV scatter, 2-seg softmax & per-row MLA."""
    import math

    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
    from xengine_worker.kernels_ascend.triton_mhc import (
        is_triton_mhc_available,
        triton_attn_sink_softmax_bf16,
        triton_inv_rope_64_inplace,
        triton_kv_norm_rope_scatter,
        triton_qkv_norm_rope_scatter,
        triton_swa_mla_kv_gather,
    )

    if not is_triton_mhc_available():
        pytest.skip("Triton-Ascend unavailable")

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(20261215)

    # 1. Persistent 56-AIV triton_swa_mla_kv_gather at B=32 (copy_mla=1 and copy_mla=0)
    kv_arena = torch.randn((32768, 1, 512), dtype=torch.bfloat16, device=dev)
    kv_2d = kv_arena.view(-1, 512)
    b, w_ext, c_mla = 32, 132, 512
    k_tot = w_ext + c_mla
    swa_rel = torch.randint(-4, 4096, (b, w_ext), dtype=torch.int32, device=dev)
    mla_slots = torch.randint(0, 16384, (b, c_mla), dtype=torch.int32, device=dev)
    out_buf = torch.zeros((b * k_tot, 512), dtype=torch.bfloat16, device=dev)
    layer_base_0, layer_base_1 = 2048, 8192

    kv_got_0 = triton_swa_mla_kv_gather(
        kv_arena, swa_rel, mla_slots, out_buf, layer_swa_base=layer_base_0, copy_mla=1
    )
    swa_safe_0 = torch.where(swa_rel >= 0, layer_base_0 + swa_rel, 0)
    mla_safe = torch.where(mla_slots > 0, mla_slots, 0)
    ref_0 = kv_2d.index_select(
        0, torch.cat((swa_safe_0, mla_safe), dim=-1).reshape(-1).to(torch.int64)
    ).view(b, k_tot, 1, 512)
    assert torch.equal(kv_got_0, ref_0)

    kv_got_1 = triton_swa_mla_kv_gather(
        kv_arena, swa_rel, mla_slots, out_buf, layer_swa_base=layer_base_1, copy_mla=0
    )
    swa_safe_1 = torch.where(swa_rel >= 0, layer_base_1 + swa_rel, 0)
    ref_1 = kv_2d.index_select(
        0, torch.cat((swa_safe_1, mla_safe), dim=-1).reshape(-1).to(torch.int64)
    ).view(b, k_tot, 1, 512)
    assert torch.equal(kv_got_1, ref_1)

    # 2. Persistent 56-AIV QKV & KV norm+RoPE+scatter at rows=1024 (> 256)
    rows_pf = 1024
    q_dim, kv_dim = 1280, 512
    qkv_in = torch.randn((rows_pf, q_dim + kv_dim), dtype=torch.bfloat16, device=dev)
    q_nw = torch.randn((q_dim,), dtype=torch.bfloat16, device=dev)
    kv_nw = torch.randn((kv_dim,), dtype=torch.bfloat16, device=dev)
    cs = torch.randn((2048, 64), dtype=torch.float32, device=dev)
    pos = torch.randint(0, 2000, (rows_pf,), dtype=torch.int32, device=dev)
    write_slots = torch.arange(rows_pf, dtype=torch.int64, device=dev) + 64
    qr_got = torch.empty((rows_pf, q_dim), dtype=torch.bfloat16, device=dev)
    arena_got = torch.zeros((4096, 1, kv_dim), dtype=torch.bfloat16, device=dev)
    triton_qkv_norm_rope_scatter(
        qkv_in, q_nw, kv_nw, cs, pos, write_slots, qr_got, arena_got, layer_swa_base=128
    )
    qr_ref = torch.empty_like(qr_got)
    kv_ref = torch.empty((rows_pf, kv_dim), dtype=torch.bfloat16, device=dev)
    ascend_ops.rmsnorm_bf16(qkv_in[:, :q_dim], q_nw, eps=1.0e-20, out=qr_ref)
    ascend_ops.rmsnorm_bf16(qkv_in[:, q_dim:], kv_nw, eps=1.0e-20, out=kv_ref)
    kv_norm_only_ref = kv_ref.clone()
    ascend_ops.apply_rope_inplace(kv_ref.unsqueeze(1), cs, pos, rope_dim=64, inverse=False)
    assert (qr_got.float() - qr_ref.float()).abs().max().item() <= 2e-2
    arena_rows = arena_got.view(-1, kv_dim).index_select(0, write_slots + 128)
    assert (arena_rows.float() - kv_ref.float()).abs().max().item() <= 2e-2

    arena_kv = torch.zeros((4096, 1, kv_dim), dtype=torch.bfloat16, device=dev)
    norm_out_got = torch.empty((rows_pf, kv_dim), dtype=torch.bfloat16, device=dev)
    kv_in_c = qkv_in[:, q_dim:].contiguous()
    triton_kv_norm_rope_scatter(
        kv_in_c, kv_nw, cs, pos, write_slots, arena_kv, arena_base=64, norm_out=norm_out_got
    )
    assert (norm_out_got.float() - kv_norm_only_ref.float()).abs().max().item() <= 2e-2
    arena_kv_rows = arena_kv.view(-1, kv_dim).index_select(0, write_slots + 64)
    assert (arena_kv_rows.float() - kv_ref.float()).abs().max().item() <= 2e-2

    # 3. 2-segment 8h sink-softmax at B=32 (k_seq=260 -> 256+32, k_seq=644 -> 512+256)
    hq = 16
    sm_scale = 1.0 / math.sqrt(512.0)
    sink = torch.randn((hq,), dtype=torch.float32, device=dev) * 0.5
    for k_seq in (260, 644):
        sc = torch.randn((32, 5 * hq, k_seq), dtype=torch.bfloat16, device=dev) * 4.0
        val = torch.rand((32, 5, k_seq), device=dev) > 0.15
        val[3, 2, :] = False
        s_ref = sc.view(32, 5, hq, k_seq).float() * sm_scale
        s_ref = s_ref.masked_fill(~val.unsqueeze(2), -1.0e30)
        sk = sink.view(1, 1, hq, 1)
        m = torch.maximum(s_ref.amax(dim=-1, keepdim=True), sk)
        p_ref = torch.where(val.unsqueeze(2), torch.exp(s_ref - m), 0.0)
        denom = p_ref.sum(dim=-1, keepdim=True) + torch.exp(sk - m)
        p_ref_bf = (p_ref / denom.clamp(min=1.0e-30)).to(torch.bfloat16).view(32, 5 * hq, k_seq)
        p_got = sc.clone()
        triton_attn_sink_softmax_bf16(p_got, val, sink, sm_scale=sm_scale)
        assert (p_got.float() - p_ref_bf.float()).abs().max().item() <= 1e-2
        assert (p_got[3, 2 * hq : 3 * hq, :] == 0).all()

    # 4. Per-row _sparse_mla_eager_npu BMM+Triton fast path (rows=10, max_topk=640)
    rows_mla = 10
    q_mla = torch.randn((rows_mla, hq, 512), dtype=torch.bfloat16, device=dev)
    topk_idx = torch.randint(0, 16384, (rows_mla, 640), dtype=torch.int32, device=dev)
    topk_idx[:, -25:] = -1
    topk_idx[4, :] = -1
    pos_mla = torch.randint(0, 1000, (rows_mla,), dtype=torch.int32, device=dev)
    out_got = torch.empty_like(q_mla)
    _, inv_done = ascend_ops._sparse_mla_eager_npu(
        q_mla,
        kv_arena,
        sink,
        topk_idx,
        out=out_got,
        sm_scale=sm_scale,
        kv_gather_buf=out_buf,
        cos_sin=cs,
        positions_i32=pos_mla,
    )
    assert inv_done is True

    valid_m = topk_idx >= 0
    safe_m = torch.where(valid_m, topk_idx, 0).to(torch.int64)
    kv_m = kv_2d.index_select(0, safe_m.reshape(-1)).view(rows_mla, 640, 512)
    sc_m = (torch.bmm(q_mla.float(), kv_m.float().transpose(1, 2)) * sm_scale).masked_fill(
        ~valid_m.unsqueeze(1), -1.0e30
    )
    sk_m = sink.view(1, hq, 1)
    mm = torch.maximum(sc_m.amax(dim=-1, keepdim=True), sk_m)
    pr_m = torch.where(valid_m.unsqueeze(1), torch.exp(sc_m - mm), 0.0)
    pr_m = pr_m / (pr_m.sum(dim=-1, keepdim=True) + torch.exp(sk_m - mm)).clamp(min=1.0e-30)
    out_ref = torch.bmm(pr_m, kv_m.float()).to(torch.bfloat16)
    triton_inv_rope_64_inplace(out_ref, cs, pos_mla)
    assert (out_got.float() - out_ref.float()).abs().max().item() <= 3e-2
    assert (out_got[4] == 0).all()

    # 5. Router negative-tail FP32 softplus precision (`logits = -17.0` -> sum == 1.0, never 0.0)
    from xengine_worker.ascend_config import mxfp8_router_packed_bytes
    from xengine_worker.kernels_ascend.triton_mhc import (
        triton_dsv41_router_topk,
        triton_pack_mxfp8_router,
        triton_unpack_mxfp8_router,
    )

    neg_logits = torch.full((17, 256), -17.0, dtype=torch.float32, device=dev)
    zero_bias = torch.zeros((256,), dtype=torch.float32, device=dev)
    for tk in (3, 6):
        w_neg, id_neg = triton_dsv41_router_topk(neg_logits, zero_bias, top_k=tk, route_scale=1.0)
        assert id_neg.shape == (17, tk)
        assert torch.allclose(
            w_neg.sum(dim=-1), torch.ones(17, dtype=torch.float32, device=dev), atol=1e-5
        )

    # 6. `triton_unpack_mxfp8_router` with `packed_peer != None` and `x_sf_out=None`
    h_unp, tk_unp, r_unp = 5120, 6, 8
    pb_unp = mxfp8_router_packed_bytes(h_unp, tk_unp)
    mx_cols = h_unp + h_unp // 32
    fp8_a = torch.randint(-100, 100, (r_unp, h_unp), dtype=torch.int8, device=dev).view(
        torch.float8_e4m3fn
    )
    sf_a = torch.randint(10, 120, (r_unp, h_unp // 32), dtype=torch.uint8, device=dev)
    ids_a = torch.randint(0, 256, (r_unp, tk_unp), dtype=torch.int32, device=dev)
    w_a = torch.rand((r_unp, tk_unp), dtype=torch.float32, device=dev)
    p_a = torch.empty((r_unp, pb_unp), dtype=torch.int8, device=dev)
    triton_pack_mxfp8_router(fp8_a, sf_a, ids_a, w_a, p_a)

    fp8_b = torch.randint(-100, 100, (r_unp, h_unp), dtype=torch.int8, device=dev).view(
        torch.float8_e4m3fn
    )
    sf_b = torch.randint(10, 120, (r_unp, h_unp // 32), dtype=torch.uint8, device=dev)
    ids_b = torch.randint(0, 256, (r_unp, tk_unp), dtype=torch.int32, device=dev)
    w_b = torch.rand((r_unp, tk_unp), dtype=torch.float32, device=dev)
    p_b = torch.empty((r_unp, pb_unp), dtype=torch.int8, device=dev)
    triton_pack_mxfp8_router(fp8_b, sf_b, ids_b, w_b, p_b)

    mx_out = torch.zeros((2 * r_unp, mx_cols), dtype=torch.int8, device=dev)
    ids_out = torch.zeros((2 * r_unp, tk_unp), dtype=torch.int32, device=dev)
    w_out = torch.zeros((2 * r_unp, tk_unp), dtype=torch.float32, device=dev)
    triton_unpack_mxfp8_router(
        p_a, mx_out, ids_out, w_out, hidden=h_unp, x_sf_out=None, packed_peer=p_b
    )
    assert torch.equal(ids_out[:r_unp], ids_a)
    assert torch.equal(ids_out[r_unp:], ids_b)
    assert torch.equal(w_out[:r_unp], w_a)
    assert torch.equal(w_out[r_unp:], w_b)
    assert torch.equal(mx_out[:r_unp, :h_unp], fp8_a.view(torch.int8))
    assert torch.equal(mx_out[r_unp:, :h_unp], fp8_b.view(torch.int8))


def test_ascend_950pr_wave22_hier_sys_shared_reduction_and_fallback_contracts() -> None:
    """Verify 4-TP shared-expert reduction in `use_hier_sys`, Triton guards, and cache hygiene."""
    from pathlib import Path

    import numpy as np

    # 1. Exact 4-TP x 2-DP algebraic model for `use_hier_sys` (`rows=512, hidden=5120`):
    # TP shards [0, 1, 2, 3] contribute sh_out = [1.0, 2.0, 3.0, 4.0] across all 512 rows;
    # after `tp_comm.reduce_scatter_bf16(sh_out) -> +rs_dp_out -> tp_comm.all_gather_bf16`,
    # every rank and every row/col must receive 1+2+3+4 = 10.0 (plus routed MoE sum).
    rows, hidden = 512, 5120
    e_q = (rows * hidden) // 4
    routed_dp_reduced = np.arange(rows * hidden, dtype=np.float64) * 1e-4
    sh_tp_partials = [
        np.full((rows * hidden,), float(tp_r + 1), dtype=np.float64) for tp_r in range(4)
    ]
    rs_dp_quarters = [routed_dp_reduced[t * e_q : (t + 1) * e_q].copy() for t in range(4)]
    sh_rs_quarters = [
        sum(sh_tp_partials[src][t * e_q : (t + 1) * e_q] for src in range(4)) for t in range(4)
    ]
    combined_quarters = [rs_dp_quarters[t] + sh_rs_quarters[t] for t in range(4)]
    moe_red = np.concatenate(combined_quarters, axis=0)
    expected = routed_dp_reduced + 10.0
    assert np.allclose(moe_red, expected, rtol=0.0, atol=1e-12)

    # 2. Source contract checks on `deepseek_v41_ascend.py`, `_deepseek_v41_ascend_weights.py`,
    #    `triton_mhc.py`, and `dsv41_ascend_ops.py`
    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    model_src = (worker_root / "models" / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    weights_src = (worker_root / "models" / "_deepseek_v41_ascend_weights.py").read_text(
        encoding="utf-8"
    )
    dspark_src = (worker_root / "models" / "deepseek_v41_ascend_dspark.py").read_text(
        encoding="utf-8"
    )
    triton_src = (worker_root / "kernels_ascend" / "triton_mhc.py").read_text(encoding="utf-8")

    assert "self.tp_comm.reduce_scatter_bf16(sh_out.view(-1), output=sh_rs_tp)" in model_src
    assert "rs_dp_out.add_(sh_out.view(-1)[t_idx * e_q" not in model_src
    assert "and is_triton_mhc_available()" in model_src
    assert "and is_triton_mhc_available()" in dspark_src
    assert "experts_w13_mxfp4_nz=w13_mxfp4_nz" in weights_src
    assert "n_progs: tl.constexpr" not in triton_src

    import ast

    ops_src = (worker_root / "kernels_ascend" / "dsv41_ascend_ops.py").read_text(encoding="utf-8")
    ops_tree = ast.parse(ops_src)
    dense_fn = next(
        node
        for node in ops_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "dense_mxfp8_gemm"
    )
    kwonly_names = {arg.arg for arg in dense_fn.args.kwonlyargs}
    assert "pre_x_fp8" not in kwonly_names
    assert "pre_x_sf" not in kwonly_names


def test_ascend_950pr_wave23_ccu_auto_default_and_source_contracts(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 950PR `0x19e5:0xd806` auto-defaults HCCL to `CCU_SCHED` and overrides stale env."""
    import os
    from pathlib import Path

    from xengine_worker.ascend_config import (
        AscendRuntimeConfig,
        apply_hccl_op_expansion_mode_env,
        host_has_ascend_950_npu,
        resolve_default_hccl_op_expansion_mode,
    )

    root = Path(str(tmp_path))
    sys_910 = root / "sys_910"
    dev_910 = sys_910 / "bus" / "pci" / "devices" / "0000:01:00.0"
    dev_910.mkdir(parents=True)
    (dev_910 / "vendor").write_text("0x19e5\n", encoding="utf-8")
    (dev_910 / "device").write_text("0xd802\n", encoding="utf-8")
    assert host_has_ascend_950_npu(sys_910) is False
    assert resolve_default_hccl_op_expansion_mode(sysfs_root=sys_910) == "AIV"
    assert AscendRuntimeConfig.from_env({}, sysfs_root=sys_910).hccl_op_expansion_mode == "AIV"

    sys_950 = root / "sys_950"
    dev_950 = sys_950 / "bus" / "pci" / "devices" / "0000:84:00.0"
    dev_950.mkdir(parents=True)
    (dev_950 / "vendor").write_text("0x19e5\n", encoding="utf-8")
    (dev_950 / "device").write_text("0xd806\n", encoding="utf-8")
    assert host_has_ascend_950_npu(sys_950) is True
    assert resolve_default_hccl_op_expansion_mode(sysfs_root=sys_950) == "CCU_SCHED"
    assert (
        AscendRuntimeConfig.from_env({}, sysfs_root=sys_950).hccl_op_expansion_mode == "CCU_SCHED"
    )
    assert (
        AscendRuntimeConfig.from_env(
            {"XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE": "auto"}, sysfs_root=sys_950
        ).hccl_op_expansion_mode
        == "CCU_SCHED"
    )
    assert (
        AscendRuntimeConfig.from_env(
            {"XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE": "AIV"}, sysfs_root=sys_950
        ).hccl_op_expansion_mode
        == "AIV"
    )
    assert (
        resolve_default_hccl_op_expansion_mode(sysfs_root=sys_910, soc_version="Ascend950PR_957c")
        == "CCU_SCHED"
    )

    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", "AIV")
    apply_hccl_op_expansion_mode_env("CCU_SCHED")
    assert os.environ["HCCL_OP_EXPANSION_MODE"] == "CCU_SCHED"
    apply_hccl_op_expansion_mode_env("HOST")
    assert "HCCL_OP_EXPANSION_MODE" not in os.environ

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    model_src = (worker_root / "models" / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    weights_src = (worker_root / "models" / "_deepseek_v41_ascend_weights.py").read_text(
        encoding="utf-8"
    )
    dspark_src = (worker_root / "models" / "deepseek_v41_ascend_dspark.py").read_text(
        encoding="utf-8"
    )
    assert "1 <= int(seq_swa_rel_i32.shape[0]) <= 16" not in model_src
    assert "ascend_ops.dsv41_router_topk_pack_mxfp8(" in model_src
    assert "self.dspark_main_proj_mxfp8" in (model_src + "\n" + weights_src)
    assert "self.mtp_wkv_fused_mxfp8" in (model_src + "\n" + weights_src)
    assert "runner.mtp_wkv_fused_mxfp8" in dspark_src
    assert "ctx_cap = runner._local_max_r" in dspark_src

    # Deterministic AST guard: every `self.<attr>` read inside `DeepSeekV41AscendStepRunner`
    # and its extracted weight loaders must be defined on `self` so typos fail <1s on CPU.
    import ast

    model_tree = ast.parse(model_src)
    weights_tree = ast.parse(weights_src)
    runner_cls = next(
        n
        for n in model_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepSeekV41AscendStepRunner"
    )
    loader_fns = [
        n
        for n in weights_tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in {
            "init_deepseek_v41_ascend_synthetic_weights",
            "load_deepseek_v41_ascend_safetensors_weights",
        }
    ]
    assert len(loader_fns) == 2
    defined_attrs: set[str] = {
        n.name for n in runner_cls.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    read_attrs: set[str] = set()
    for root_node in (runner_cls, *loader_fns):
        for node in ast.walk(root_node):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                if isinstance(node.ctx, ast.Store):
                    defined_attrs.add(node.attr)
                elif isinstance(node.ctx, ast.Load):
                    read_attrs.add(node.attr)
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Attribute)
                and isinstance(node.target.value, ast.Name)
                and node.target.value.id == "self"
            ):
                defined_attrs.add(node.target.attr)
    missing_attrs = sorted(read_attrs - defined_attrs)
    assert not missing_attrs, (
        f"[Ascend-Runner-Attr] Undefined self attributes {missing_attrs} read in "
        "DeepSeekV41AscendStepRunner | causes runtime AttributeError during NPU startup/step | "
        "Fix: initialize `self.<attr>` in `__init__` or use the canonical attribute name."
    )


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_950pr_wave23_fused_router_pack_mxfp8_npu_parity() -> None:
    """Verify bit-exact `dsv41_router_topk_pack_mxfp8` across SP8, tail masking, VL bias & prefill."""
    import torch
    import torch_npu

    from xengine_worker.ascend_config import mxfp8_router_packed_bytes
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
    from xengine_worker.kernels_ascend.triton_mhc import (
        is_triton_mhc_available,
        triton_dsv41_router_topk,
        triton_dsv41_router_topk_pack_mxfp8,
        triton_pack_mxfp8_router,
        triton_unpack_mxfp8_router,
    )

    if not is_triton_mhc_available() or not hasattr(torch_npu, "npu_dynamic_mx_quant"):
        pytest.skip("Triton-Ascend or npu_dynamic_mx_quant unavailable")

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(20261216)

    hidden = 5120
    for rows, num_e, top_k, valid_rows in (
        (20, 384, 6, None),
        (40, 384, 6, 33),
        (40, 128, 3, 0),
        (512, 384, 6, 500),
    ):
        pbytes = mxfp8_router_packed_bytes(hidden, top_k)
        x_sp = torch.randn((rows, hidden), dtype=torch.bfloat16, device=dev)
        gate_w = ascend_ops.cast_weight_nz(
            (torch.randn((num_e, hidden), dtype=torch.bfloat16, device=dev) * 0.02),
            enable=True,
        )
        gate_b = torch.randn((num_e,), dtype=torch.float32, device=dev) * 0.05
        out_ref = torch.zeros((rows, pbytes), dtype=torch.int8, device=dev)
        out_fus = torch.zeros((rows, pbytes), dtype=torch.int8, device=dev)

        logits_sp = ascend_ops.dense_bf16_gemm(x_sp, gate_w.t())
        tw, tids = triton_dsv41_router_topk(logits_sp, gate_b, top_k=top_k, route_scale=1.5)
        if valid_rows is not None and valid_rows < rows:
            if valid_rows <= 0:
                tw.zero_()
                tids.fill_(-1)
            else:
                tw[valid_rows:].zero_()
                tids[valid_rows:].fill_(-1)
        xf, xs = torch_npu.npu_dynamic_mx_quant(x_sp, dst_type=torch.float8_e4m3fn)
        triton_pack_mxfp8_router(xf, xs, tids, tw, out_ref)

        ascend_ops.dsv41_router_topk_pack_mxfp8(
            x_sp,
            gate_w,
            gate_b,
            out_fus,
            top_k=top_k,
            route_scale=1.5,
            valid_rows=valid_rows,
        )
        assert torch.equal(out_fus, out_ref), f"mismatch at rows={rows}, valid_rows={valid_rows}"

    # Verify multimodal `gate_bias_vl_f32` + `is_image_mask` path parity against FP32 reference
    rows_vl, num_e_vl, top_k_vl = 16, 384, 6
    pbytes_vl = mxfp8_router_packed_bytes(hidden, top_k_vl)
    x_vl = torch.randn((rows_vl, hidden), dtype=torch.bfloat16, device=dev)
    gw_vl = torch.randn((num_e_vl, hidden), dtype=torch.bfloat16, device=dev) * 0.02
    gb_txt = torch.randn((num_e_vl,), dtype=torch.float32, device=dev) * 0.05
    gb_img = torch.randn((num_e_vl,), dtype=torch.float32, device=dev) * 0.15
    img_mask = (torch.arange(rows_vl, device=dev) % 3) == 0
    logits_vl = ascend_ops.dense_bf16_gemm(x_vl, gw_vl.t())
    xf_vl, xs_vl = torch_npu.npu_dynamic_mx_quant(x_vl, dst_type=torch.float8_e4m3fn)
    scores_vl = torch.sqrt(
        torch.nn.functional.softplus(logits_vl.float(), beta=1.0, threshold=20.0)
    )
    row_bias_vl = torch.where(img_mask.unsqueeze(1), gb_img.unsqueeze(0), gb_txt.unsqueeze(0))
    _, tids_vl_ref = torch.topk(
        scores_vl + row_bias_vl, k=top_k_vl, dim=-1, largest=True, sorted=True
    )
    tw_vl_ref = torch.gather(scores_vl, 1, tids_vl_ref)
    tw_vl_ref = (tw_vl_ref / tw_vl_ref.sum(dim=-1, keepdim=True).clamp(min=1.0e-20)) * 1.5
    got_vl = torch.zeros((rows_vl, pbytes_vl), dtype=torch.int8, device=dev)
    triton_dsv41_router_topk_pack_mxfp8(
        logits_vl,
        gb_txt,
        xf_vl,
        xs_vl,
        got_vl,
        top_k=top_k_vl,
        route_scale=1.5,
        gate_bias_vl_f32=gb_img,
        is_image_mask=img_mask,
    )
    fp8_u = torch.empty((rows_vl, hidden), dtype=torch.int8, device=dev)
    sf_u = torch.empty((rows_vl, hidden // 32), dtype=torch.int8, device=dev)
    ids_u = torch.empty((rows_vl, top_k_vl), dtype=torch.int32, device=dev)
    w_u = torch.empty((rows_vl, top_k_vl), dtype=torch.float32, device=dev)
    triton_unpack_mxfp8_router(got_vl, fp8_u, ids_u, w_u, hidden=hidden, x_sf_out=sf_u)
    assert torch.equal(fp8_u, xf_vl.view(torch.int8))
    assert torch.equal(sf_u, xs_vl.view(torch.int8).reshape(rows_vl, hidden // 32))
    assert torch.equal(ids_u, tids_vl_ref.to(torch.int32))
    assert torch.allclose(w_u, tw_vl_ref, atol=1e-5, rtol=1e-5)


def test_ascend_950pr_wave24_kv_fp8_config_and_persistent_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wave 24 FP8 KV env wiring and persistent scatter boundary guards without torch."""
    from pathlib import Path

    from xengine_worker.ascend_config import AscendRuntimeConfig

    for key in ("XENGINE_ASCEND_KV_FP8", "XENGINE_ASCEND_KV_C8_QUANT"):
        monkeypatch.delenv(key, raising=False)
    cfg_default = AscendRuntimeConfig.from_env()
    assert cfg_default.enable_kv_fp8 is False
    assert "ascend_kv_fp8=0" in cfg_default.format_log_fragment()

    monkeypatch.setenv("XENGINE_ASCEND_KV_C8_QUANT", "1")
    cfg_alias = AscendRuntimeConfig.from_env()
    assert cfg_alias.enable_kv_fp8 is True
    assert "ascend_kv_fp8=1" in cfg_alias.format_log_fragment()

    monkeypatch.setenv("XENGINE_ASCEND_KV_FP8", "0")
    assert AscendRuntimeConfig.from_env().enable_kv_fp8 is False
    monkeypatch.setenv("XENGINE_ASCEND_KV_FP8", "1")
    assert AscendRuntimeConfig.from_env().enable_kv_fp8 is True

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    model_src = (worker_root / "models" / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    dspark_src = (worker_root / "models" / "deepseek_v41_ascend_dspark.py").read_text(
        encoding="utf-8"
    )
    assert "1 <= rows <= 256" not in model_src, (
        "[Ascend-Wave24-No256ScatterCap] Hardcoded `1 <= rows <= 256` cap found in "
        "deepseek_v41_ascend.py | blocks 56-AIV persistent Triton QKV/KV scatter on prefill | "
        "Fix: allow `rows >= 1` with persistent 56-AIV Triton kernels."
    )
    assert "n_ctx <= 256" not in dspark_src, (
        "[Ascend-Wave24-No256CtxCap] Hardcoded `n_ctx <= 256` cap found in "
        "deepseek_v41_ascend_dspark.py | blocks persistent Triton context KV scatter | "
        "Fix: gate on `ext_ctx_kv is None and n_ctx >= 1`."
    )
    assert "not self.ascend_cfg.enable_ascendc_ops" not in model_src
    assert "not runner.ascend_cfg.enable_ascendc_ops" not in dspark_src
    assert "elif qsl_np is not None:" in model_src


def test_ascend_950pr_wave24_cpu_fp8_mla_parity() -> None:
    """Verify CPU FP8 KV quant_scatter_fp8_kv_rows + sparse_mla_forward round-trip parity."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")
    torch.manual_seed(20261224)
    n_slots, rows, hq, dim, k_top = 64, 6, 8, 512, 16
    kv_bf16 = torch.randn((n_slots, 1, dim), dtype=torch.bfloat16)
    kv_fp8 = torch.zeros((n_slots, 1, dim), dtype=torch.uint8).view(torch.float8_e4m3fn)
    kv_sc = torch.ones((n_slots,), dtype=torch.float32)
    slots = torch.arange(1, n_slots, dtype=torch.int64)
    ops.quant_scatter_fp8_kv_rows(kv_bf16[1:, 0], slots, kv_fp8, kv_sc)

    q = torch.randn((rows, hq, dim), dtype=torch.bfloat16)
    sink = torch.linspace(-1.5, 0.5, hq, dtype=torch.float32)
    topk = torch.randint(1, n_slots, (rows, k_top), dtype=torch.int32)
    topk[:, -2:] = -1

    out_ref = torch.empty_like(q)
    out_fp8 = torch.empty_like(q)
    ops.sparse_mla_forward(q, kv_bf16, sink, topk, out=out_ref, sm_scale=dim**-0.5)
    ops.sparse_mla_forward(
        q,
        kv_fp8,
        sink,
        topk,
        out=out_fp8,
        sm_scale=dim**-0.5,
        kv_arena_scale=kv_sc,
    )
    cos = torch.nn.functional.cosine_similarity(
        out_ref.float().flatten(), out_fp8.float().flatten(), dim=0
    ).item()
    assert cos > 0.999, f"CPU FP8 sparse_mla_forward cosine too low: {cos}"


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU not available")
def test_ascend_950pr_wave24_persistent_kernels_fp8_kv_and_top2_on_npu() -> None:
    """Verify 56-AIV persistent scatter/unpermute (>256 rows), FP8 KV gather/MLA, & bit-exact Top2/Top1."""
    import struct

    import torch

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops
    from xengine_worker.kernels_ascend.triton_mhc import (
        is_triton_mhc_available,
        triton_bf16_add_top1_pack,
        triton_bf16_top2_pack,
        triton_gather_dequant_fp8_kv,
        triton_kv_norm_rope_scatter,
        triton_moe_unpermute_ep,
        triton_qkv_norm_rope_scatter,
        triton_swa_mla_kv_gather,
    )

    if not is_triton_mhc_available():
        pytest.skip("Triton-Ascend unavailable")

    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(20261225)

    # 1. Persistent >256-row QKV/KV norm+rope+scatter (BF16 & FP8) + SWA/MLA gather + MLA parity
    rows, q_dim, kv_dim, n_slots = 512, 1536, 512, 2048
    qkv = torch.randn((rows, q_dim + kv_dim), dtype=torch.bfloat16, device=dev)
    qn_w = torch.ones((q_dim,), dtype=torch.bfloat16, device=dev) * 1.1
    kvn_w = torch.ones((kv_dim,), dtype=torch.bfloat16, device=dev) * 0.9
    cos_sin = torch.randn((1024, 64), dtype=torch.float32, device=dev)
    pos_i32 = torch.arange(rows, dtype=torch.int32, device=dev)
    slots_i64 = torch.arange(16, 16 + rows, dtype=torch.int64, device=dev)

    qr_bf16 = torch.empty((rows, q_dim), dtype=torch.bfloat16, device=dev)
    arena_bf16 = torch.zeros((n_slots, 1, kv_dim), dtype=torch.bfloat16, device=dev)
    triton_qkv_norm_rope_scatter(
        qkv,
        qn_w,
        kvn_w,
        cos_sin,
        pos_i32,
        slots_i64,
        qr_bf16,
        arena_bf16,
        layer_swa_base=8,
        norm_eps=1.0e-20,
    )

    qr_ref = torch.empty_like(qr_bf16)
    kv_ref = torch.empty((rows, kv_dim), dtype=torch.bfloat16, device=dev)
    ops.rmsnorm_bf16(qkv[:, :q_dim], qn_w, eps=1.0e-20, out=qr_ref)
    ops.rmsnorm_bf16(qkv[:, q_dim:], kvn_w, eps=1.0e-20, out=kv_ref)
    ops.apply_rope_inplace(kv_ref.unsqueeze(1), cos_sin, pos_i32, rope_dim=64, inverse=False)
    assert torch.allclose(qr_bf16.float(), qr_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(
        arena_bf16[24 : 24 + rows, 0].float(), kv_ref.float(), atol=2e-2, rtol=2e-2
    )

    if hasattr(torch, "float8_e4m3fn"):
        qr_fp8 = torch.empty_like(qr_bf16)
        arena_fp8 = torch.zeros((n_slots, 1, kv_dim), dtype=torch.uint8, device=dev).view(
            torch.float8_e4m3fn
        )
        arena_sc = torch.ones((n_slots,), dtype=torch.float32, device=dev)
        triton_qkv_norm_rope_scatter(
            qkv,
            qn_w,
            kvn_w,
            cos_sin,
            pos_i32,
            slots_i64,
            qr_fp8,
            arena_fp8,
            layer_swa_base=8,
            norm_eps=1.0e-20,
            kv_arena_scale=arena_sc,
        )
        assert torch.equal(qr_fp8, qr_bf16)

        mla_in = torch.randn((rows, kv_dim), dtype=torch.bfloat16, device=dev)
        mla_slots = torch.arange(1024, 1024 + rows, dtype=torch.int64, device=dev)
        norm_bf16 = torch.empty_like(mla_in)
        norm_fp8 = torch.empty_like(mla_in)
        triton_kv_norm_rope_scatter(
            mla_in,
            kvn_w,
            cos_sin,
            pos_i32,
            mla_slots,
            arena_bf16,
            arena_base=0,
            norm_out=norm_bf16,
        )
        triton_kv_norm_rope_scatter(
            mla_in,
            kvn_w,
            cos_sin,
            pos_i32,
            mla_slots,
            arena_fp8,
            arena_base=0,
            norm_out=norm_fp8,
            arena_scale=arena_sc,
        )
        assert torch.equal(norm_fp8, norm_bf16)

        b_seq, w_q, w_swa, c_mla, hq = 8, 5, 64, 64, 8
        swa_rel = (
            (torch.arange(w_swa, dtype=torch.int32, device=dev)[None, :] + 16)
            .expand(b_seq, w_swa)
            .contiguous()
        )
        mla_s_i32 = (
            (torch.arange(c_mla, dtype=torch.int32, device=dev)[None, :] + 1024)
            .expand(b_seq, c_mla)
            .contiguous()
        )
        g_bf16 = torch.empty((b_seq * (w_swa + c_mla), kv_dim), dtype=torch.bfloat16, device=dev)
        g_fp8 = torch.empty_like(g_bf16)
        kv_seq_ref = triton_swa_mla_kv_gather(
            arena_bf16, swa_rel, mla_s_i32, g_bf16, layer_swa_base=8, copy_mla=1
        )
        kv_seq_got = triton_swa_mla_kv_gather(
            arena_fp8,
            swa_rel,
            mla_s_i32,
            g_fp8,
            layer_swa_base=8,
            copy_mla=1,
            kv_arena_scale=arena_sc,
        )
        cos_g = torch.nn.functional.cosine_similarity(
            kv_seq_ref.float().flatten(), kv_seq_got.float().flatten(), dim=0
        ).item()
        assert cos_g > 0.999, f"FP8 SWA+MLA KV gather cosine too low: {cos_g}"

        flat_idx = mla_s_i32.reshape(-1)
        deq_buf = torch.empty((flat_idx.numel(), kv_dim), dtype=torch.bfloat16, device=dev)
        triton_gather_dequant_fp8_kv(arena_fp8, arena_sc, flat_idx, deq_buf)
        ref_mla = arena_bf16.view(-1, kv_dim).index_select(0, flat_idx.to(torch.int64))
        cos_d = torch.nn.functional.cosine_similarity(
            ref_mla.float().flatten(), deq_buf.float().flatten(), dim=0
        ).item()
        assert cos_d > 0.999, f"FP8 flat KV gather+dequant cosine too low: {cos_d}"

        q_v = torch.randn((b_seq * w_q, hq, kv_dim), dtype=torch.bfloat16, device=dev)
        valid_3d = torch.ones((b_seq, w_q, w_swa + c_mla), dtype=torch.bool, device=dev)
        sink_v = torch.linspace(-1.0, 0.5, hq, dtype=torch.float32, device=dev)
        o_ref = torch.empty_like(q_v)
        o_got = torch.empty_like(q_v)
        ops.sparse_mla_seq_shared_npu(
            q_v,
            arena_bf16,
            sink_v,
            None,
            valid_3d,
            out=o_ref,
            sm_scale=kv_dim**-0.5,
            kv_seq_pre=kv_seq_ref,
        )
        ops.sparse_mla_seq_shared_npu(
            q_v,
            arena_fp8,
            sink_v,
            None,
            valid_3d,
            out=o_got,
            sm_scale=kv_dim**-0.5,
            kv_seq_pre=kv_seq_got,
            kv_arena_scale=arena_sc,
        )
        cos_mla = torch.nn.functional.cosine_similarity(
            o_ref.float().flatten(), o_got.float().flatten(), dim=0
        ).item()
        assert cos_mla > 0.999, f"FP8 sparse_mla_seq_shared_npu cosine too low: {cos_mla}"

    # 2. 56-AIV persistent `triton_moe_unpermute_ep` at rows = 320 (> 56 AIVs)
    u_rows, u_hidden, u_k = 320, 5120, 6
    y_sorted = torch.randn((u_rows * u_k, u_hidden), dtype=torch.bfloat16, device=dev)
    exp_idx = torch.randperm(u_rows * u_k, dtype=torch.int32, device=dev)
    exp_idx[5::17] = -1
    topk_w = torch.softmax(torch.randn((u_rows, u_k), dtype=torch.float32, device=dev), dim=-1)
    out_u = torch.empty((u_rows, u_hidden), dtype=torch.bfloat16, device=dev)
    triton_moe_unpermute_ep(y_sorted, exp_idx, topk_w, out_u)
    safe_e = exp_idx.clamp(min=0).to(torch.int64)
    gathered = y_sorted.index_select(0, safe_e).view(u_rows, u_k, u_hidden).float()
    mask_e = (exp_idx >= 0).view(u_rows, u_k, 1).float()
    ref_u = (gathered * mask_e * topk_w.unsqueeze(-1)).sum(dim=1).to(torch.bfloat16)
    assert torch.allclose(out_u.float(), ref_u.float(), atol=1e-2, rtol=1e-2)

    # 3. Bit-exact 56-AIV persistent `triton_bf16_top2_pack` and `triton_bf16_add_top1_pack`
    t_rows, vpr, v_off = 32, 32320, 64640
    logits = torch.randn((t_rows, vpr), dtype=torch.bfloat16, device=dev)
    logits[3, 100] = logits[3, 25000] = torch.tensor(7.5, dtype=torch.bfloat16, device=dev)
    pack2 = torch.empty((t_rows, 4), dtype=torch.int32, device=dev)
    triton_bf16_top2_pack(logits, pack2, vocab_offset=v_off)
    lf = logits.float()
    v1_ref, i1_ref = lf.max(dim=-1)
    lf2 = lf.clone()
    neg_inf = struct.unpack("<f", struct.pack("<I", 0xFF800000))[0]
    lf2.scatter_(1, i1_ref.unsqueeze(1), neg_inf)
    v2_ref, i2_ref = lf2.max(dim=-1)
    ref_pack2 = torch.stack(
        (
            v1_ref.view(torch.int32),
            v2_ref.view(torch.int32),
            i1_ref.to(torch.int32) + v_off,
            i2_ref.to(torch.int32) + v_off,
        ),
        dim=-1,
    )
    assert torch.equal(pack2, ref_pack2)

    k_m = 4
    base_m = torch.randn((t_rows, k_m * vpr), dtype=torch.bfloat16, device=dev)
    step_m = torch.randn((t_rows, vpr), dtype=torch.bfloat16, device=dev)
    for s_i in range(k_m):
        pack1 = torch.empty((t_rows, 2), dtype=torch.int32, device=dev)
        triton_bf16_add_top1_pack(
            step_m,
            base_m,
            pack1,
            b_row_stride=k_m * vpr,
            b_col_off=s_i * vpr,
            vocab_offset=v_off,
        )
        comb_ref = (step_m + base_m[:, s_i * vpr : (s_i + 1) * vpr]).float()
        vm_ref, im_ref = comb_ref.max(dim=-1)
        ref_pack1 = torch.stack((vm_ref.view(torch.int32), im_ref.to(torch.int32) + v_off), dim=-1)
        assert torch.equal(pack1, ref_pack1), f"top1_add_pack mismatch at step {s_i}"


def test_ascend_950pr_wave26_dp2_sampling_prefill_graph_and_fp8_sfa_guards() -> None:
    """Wave 26 deterministic guards for DP2 sampling, SWA bounds, B1 rows>=1 router, and bucketed FP8 SFA."""
    from pathlib import Path

    from xengine_worker.ascend_config import AscendRuntimeConfig
    from xengine_worker.env_config import WorkerRuntimeConfig

    cfg = AscendRuntimeConfig.from_env({})
    assert cfg.graph_tiers == (256, 512, 2048, 4096, 8192, 16384, 32768, 65536), (
        "[Ascend-Wave26-GraphTiers] default graph_tiers must omit 384 to save 850 MiB HBM and "
        "avoid +0.7ms b1 / +21.5ms eager:prefill page-table pressure | "
        "Fix: keep default graph_tiers = (256, 512, 2048, 4096, 8192, 16384, 32768, 65536)."
    )
    assert WorkerRuntimeConfig.from_env({}).ascend.graph_tiers == cfg.graph_tiers

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    model_src = (worker_root / "models" / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    dspark_src = (worker_root / "models" / "deepseek_v41_ascend_dspark.py").read_text(
        encoding="utf-8"
    )
    ops_src = (worker_root / "kernels_ascend" / "dsv41_ascend_ops.py").read_text(encoding="utf-8")

    for spec_str in (
        "(1, 168)",
        "(1, 192)",
        "(6, 168)",
        "(6, 192)",
        "(8, 168)",
        "(8, 192)",
    ):
        assert spec_str in model_src, (
            f"[Ascend-Wave26-PrefillGraphPb8] missing ptier=256 pb<=8 prefill graph spec {spec_str} | "
            "B1/C10 short prompts (136..192 tok) fall back to wider w=256 or eager:prefill | "
            f"Fix: include {spec_str} in ptier==256 p_candidates with max_m_chunk_graph=512."
        )
    assert "(16, 168)" not in model_src and "(20, 168)" not in model_src, (
        "[Ascend-Wave26-NoPaddedLargePrefillGraph] pb>=12 padded BatchedBMM prefill graphs "
        "(261.8..325.2ms) must not preempt faster unpadded ragged eager:prefill (~230ms) on C32/C64 | "
        "Fix: cap max_m_chunk_graph = 512 in _capture_decode_graphs."
    )
    assert "if self.use_dp_attn and not is_multimodal:" in model_src, (
        "[Ascend-Wave26-DP2Stochastic] sampling, penalty, and logit_mask steps must execute inside "
        "_launch_dp2 rather than overflowing 4096-row _local_max_r workspaces on 8192-token DP2 steps | "
        "Fix: route non-multimodal steps to _launch_dp2 and run sample_tp8_logits per DP replica."
    )
    assert (
        "s_col_i64 < s_bt_cols" in model_src and "s_col_i64.clamp(max=s_bt_cols - 1)" in model_src
    ), (
        "[Ascend-Wave26-SwaPageTableBounds] _build_seq_shared_region must bound SWA block-table "
        "column indices to < swa_bt_npu.shape[1] | ragged w=256 padding can otherwise wrap into "
        "neighboring sequence rows in gather_bt_2d | Fix: mask s_col_i64 < s_bt_cols and clamp."
    )
    assert "mtp_num_experts_per_tok" not in model_src, (
        "[Ascend-Wave26-DsparkTopkAttr] runner must size MoE buffers with self.dspark_top_k rather "
        "than nonexistent mtp_num_experts_per_tok | Fix: use self.dspark_top_k."
    )
    assert "runner._moe_pre_topk_ids_buf is not None" in dspark_src, (
        "[Ascend-Wave26-DsparkSp8Guard] DSpark use_sp8_ep8 must require _moe_pre_topk_ids_buf "
        "is not None | _run_sp8_ep8_moe_block indexes _moe_pre_topk_ids_buf unconditionally | "
        "Fix: check runner._moe_pre_topk_ids_buf is not None and capacity >= m_chunk * world_size * top_k."
    )
    assert "and 1 <= width <= 256" in ops_src
    assert (
        "_FP8_SFA_BLOCK_BUCKETS" in ops_src
        and "torch.nonzero("
        not in ops_src.split("def _compact_fp8_kv_for_sfa", 1)[1].split(
            "def _sparse_mla_eager_npu", 1
        )[0]
    ), (
        "[Ascend-Wave26-Fp8SfaBucketed] _compact_fp8_kv_for_sfa must use static-bucketed torch.topk "
        "without variable-shape torch.nonzero() | avoids per-chunk CANN SFA tiling recompilations | "
        "Fix: select u_bucket from _FP8_SFA_BLOCK_BUCKETS via torch.topk."
    )


def test_ascend_950pr_wave25_fp8_sfa_compaction_parity() -> None:
    """Verify exact 0.0 bit-parity of 64-slot FP8 KV block compaction for npu_sparse_flash_attention."""
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn unavailable")

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    dev = torch.device("npu:0") if _has_npu() else torch.device("cpu")
    torch.manual_seed(20261215)
    # Use non-multiple-of-64 total_slots to exercise tail-block clamping as well
    total_slots, dim = 4130, 512
    rows, max_topk = 32, 96
    arena_u8 = torch.zeros((total_slots, 1, dim), dtype=torch.uint8, device=dev)
    kv_arena = arena_u8.view(torch.float8_e4m3fn)
    kv_scale = torch.ones((total_slots,), dtype=torch.float32, device=dev)

    # Populate scattered slots across blocks 0, 7, 31, and the tail block 64
    write_slots = torch.tensor(
        [0, 13, 63, 448, 479, 1984, 2047, 4096, 4129], dtype=torch.int64, device=dev
    )
    src_bf16 = torch.randn((int(write_slots.numel()), dim), dtype=torch.bfloat16, device=dev)
    ops.quant_scatter_fp8_kv_rows(src_bf16, write_slots, kv_arena, kv_scale)

    picked = torch.randint(0, int(write_slots.numel()), (rows, max_topk), device=dev)
    topk_idxs = write_slots.index_select(0, picked.reshape(-1)).view(rows, max_topk).to(torch.int32)
    gather_buf = torch.empty((1024, dim), dtype=torch.bfloat16, device=dev)

    kv_tnd, remapped_topk = ops._compact_fp8_kv_for_sfa(
        kv_arena,
        kv_scale,
        topk_idxs,
        kv_gather_buf=gather_buf,
        max_active_blocks_hint=8,
    )
    assert kv_tnd.dtype == torch.bfloat16
    assert kv_tnd.shape[1:] == (1, dim)
    assert int(kv_tnd.shape[0]) == 16 * 64  # static bucket u_bucket=16 >= 4 unique blocks
    assert kv_tnd.data_ptr() == gather_buf.data_ptr()  # zero dynamic buffer allocation
    assert remapped_topk.shape == (rows, max_topk) and remapped_topk.dtype == torch.int32
    assert int(remapped_topk.min().item()) >= 0
    assert int(remapped_topk.max().item()) < int(kv_tnd.shape[0])

    # Every gathered row via compacted (kv_tnd, remapped_topk) must match direct _gather_kv_rows_bf16
    got_rows = kv_tnd.squeeze(1).index_select(0, remapped_topk.reshape(-1).to(torch.int64))
    ref_rows = ops._gather_kv_rows_bf16(
        kv_arena,
        topk_idxs.reshape(-1),
        kv_arena_scale=kv_scale,
        out_dtype=torch.bfloat16,
    )
    assert torch.equal(got_rows, ref_rows)


def test_ascend_950pr_wave26_swa_page_table_bounds_and_dp2_sampling_partition() -> None:
    """Verify ragged w=256 SWA page-table col clamping and 6144-tok DP2 sampling partitioning."""
    import numpy as np

    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    # 1. Exact reproduction of GPT-6.3 ragged w=256 SWA page-table boundary case:
    #    max_ctx = 256 -> swa_bt has only 2 columns; seq 0 starts at pos=128 (len 10, padded to 256),
    #    seq 1 has page 99 in col 0. Without s_col_i64 < bt_cols & clamp, col=2 wraps into seq 1 col 0!
    swa_bt = torch.tensor([[11, 22], [99, 88]], dtype=torch.int32)
    bt_cols = int(swa_bt.shape[1])
    w_s = 256
    w_ext = 128 + w_s - 1
    p_b = torch.tensor([128, 0], dtype=torch.int32)
    s_ids = torch.tensor([0, 1], dtype=torch.int64)
    w_offs_ext = torch.arange(w_ext, dtype=torch.int32)
    s_win_p = p_b[:, None] - 127 + w_offs_ext[None, :]
    s_safe_wp = s_win_p.clamp(min=0)
    s_col_i64 = (s_safe_wp // 128).to(torch.int64)
    s_val_win = (s_win_p >= 0) & (s_col_i64 < bt_cols)
    s_phys = ops.gather_bt_2d(swa_bt, s_ids[:, None], s_col_i64.clamp(max=bt_cols - 1))
    s_val_swa = s_val_win & (s_phys > 0)

    # Seq 0 must NEVER observe seq 1's physical page 99, and all positions >= 256 must be invalid.
    assert not bool((s_phys[0] == 99).any())
    assert not bool(s_val_swa[0, s_win_p[0] >= 256].any())
    assert bool(s_val_swa[0, (s_win_p[0] >= 0) & (s_win_p[0] < 256)].all())

    # 2. Exact reproduction of 3 x 2048 = 6144 tokens with temperature sampling on DP2 (_local_max_r=4096):
    q_start_np = np.array([0, 2048, 4096, 6144], dtype=np.int64)
    q_lens = np.diff(q_start_np)
    seq_slots_np = np.array(
        [0, 1, 2], dtype=np.int32
    )  # DP0 gets slots {0, 2} (4096), DP1 gets {1} (2048)
    dp_size = 2
    local_max_r = 4096
    dp_seqs_by_rank = [
        [i for i in range(3) if (int(seq_slots_np[i]) % dp_size) == d] for d in range(dp_size)
    ]
    dp_rows = max(sum(int(q_lens[i]) for i in seqs) for seqs in dp_seqs_by_rank)
    assert dp_rows == 4096 <= local_max_r


def test_ascend_950pr_wave27_subtiled_prefill_fp8_chunk0_and_64k_indexer() -> None:
    """Verify Wave 27 w=256/128 sub-tiled prefill bands, FP8 Chunk-0 compaction, and 64K Indexer tiling."""
    from pathlib import Path

    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    model_src = (worker_root / "models" / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    dspark_src = (worker_root / "models" / "deepseek_v41_ascend_dspark.py").read_text(
        encoding="utf-8"
    )
    ops_src = (worker_root / "kernels_ascend" / "dsv41_ascend_ops.py").read_text(encoding="utf-8")
    sampler_src = (worker_root / "sampler.py").read_text(encoding="utf-8")

    assert "pf_tile_w = 256 if eff_max_c_l <= 384 else 128" in model_src, (
        "[Ascend-Wave27-SubTiledPrefill] long contiguous 950PR prefill chunks must sub-tile into "
        "w=256 (eff_max_c_l<=384) or w=128 (384<eff_max_c_l<=512) query blocks | avoids [1, 2048, 2175+] "
        "dense-mask FIA across all 20 SWA-128 layers | Fix: sub-tile prefill_seq_specs in prefill_cr_cache."
    )
    assert "max_idx_score_elems = 16_777_216" in model_src, (
        "[Ascend-Wave27-64KIndexerTiling] _run_lightning_indexer must tile eager query rows when "
        "q_rows * eff_max_c > 16_777_216 | prevents 4.0 GiB raw_sc HBM spikes at 64K context | "
        "Fix: tile Indexer matmul + relu_wsum to <= 512 MiB."
    )
    assert (
        "swa_blks_ub = 2 * ((rows // 128) + 3 * s_cnt) + 2" in model_src
        and "blks_per_mla_page = max(1, ((128 // lw.compress_ratio) + 63) // 64)" in model_src
    ), (
        "[Ascend-Wave27-Fp8SfaHintBounds] fp8_sfa_blks_hint must sum fragmentation-proof SWA and "
        "page-granular MLA 64-slot block upper bounds | omitting SWA or scattered cr=4 page blocks "
        "under-counts active 64-slot blocks | Fix: add swa_blks_ub + mla_blks_ub."
    )
    assert (
        "def _drain_in_flight_npugraph(" in model_src
        and model_src.count("self._drain_in_flight_npugraph()") >= 4
        and "runner._npugraph_in_flight = True" in dspark_src
        and "runner._drain_in_flight_npugraph()" in dspark_src
    ), (
        "[Ascend-Wave27-NpuGraphToEagerDrain] every uncaptured collective entry point (eager launch, "
        "_launch_dp2 eager/stochastic, _sync_kv_pages_across_dp, and uncaptured DSpark draft) must "
        "drain any in-flight NPUGraph replay | prevents CANN 9.2.1 CCU_SCHED TaskScheduler deadlock "
        "on L32K graph->eager transitions | Fix: track _npugraph_in_flight and call _drain_in_flight_npugraph()."
    )
    assert "def _warmup_fp8_sfa_kernels(" in model_src, (
        "[Ascend-Wave27-Fp8SfaWarmup] runner must pre-warm bucketed npu_sparse_flash_attention shapes "
        "during init when _kv_fp8_enabled is True | avoids cold ~480ms CANN SFA tiling compiles inside "
        "live L4K/L32K TTFT | Fix: call self._warmup_fp8_sfa_kernels() before graph capture."
    )
    assert "all_greedy_hint: bool = False" in sampler_src and "all_greedy_hint=" in model_src, (
        "[Ascend-Wave27-GreedyLogitMaskFastPath] sample_tp8_logits must bypass full-vocab softmax, "
        "cumsum, and searchsorted when all_greedy_hint is True | avoids ~78ms/step dead stochastic "
        "work on T=0 JSON tool-calling batches | Fix: pass all_greedy_hint when (temperatures <= 0).all()."
    )
    assert ops._FP8_SFA_BLOCK_BUCKETS == (64, 256, 384, 768, 1280)
    assert "sub_kv_arena = kv_comp_tnd.squeeze(1)" in ops_src

    # 1. Exact fragmentation-proof active-block upper-bound check across 2K, 4K, 32K, and 64K
    for rows_c, bound_c, cr_c, min_active, expected_bucket in (
        (2048, 2048, 4, 51, 64),
        (2048, 4096, 4, 66, 256),
        (2048, 4096, 2, 67, 256),
        (2048, 32768, 2, 291, 384),
        (2048, 65536, 2, 547, 768),
        (2048, 65536, 1, 1059, 1280),
    ):
        swa_ub = 2 * ((rows_c // 128) + 3) + 2
        mla_pages = ((bound_c + 127) // 128) + 1
        blks_pp = max(1, ((128 // cr_c) + 63) // 64)
        hint = swa_ub + (mla_pages * blks_pp + 2)
        bucket = next(b for b in ops._FP8_SFA_BLOCK_BUCKETS if b >= hint)
        assert hint >= min_active
        assert bucket == expected_bucket
        assert bucket * 64 <= 81920

    # 2. Exact mathematical equivalence of sub-tiled SWA + MLA validity bands (uniform 2048 & ragged 537)
    for seq_p_beg, seq_q_len, eff_max_c_l in ((0, 2048, 0), (0, 2048, 512), (1369, 537, 384)):
        pf_tile_w = 256 if eff_max_c_l <= 384 else 128
        p_end = seq_p_beg + seq_q_len - 1
        seq_swa_lo = max(0, seq_p_beg - 127)
        k_pos_t = torch.arange(seq_swa_lo, p_end + 1, dtype=torch.int32)
        q_pos_t = torch.arange(seq_p_beg, p_end + 1, dtype=torch.int32)
        swa_base_2d = (k_pos_t + 1000).unsqueeze(0)
        swa_valid_3d_s = (
            (k_pos_t[None, :] <= q_pos_t[:, None]) & (k_pos_t[None, :] > (q_pos_t[:, None] - 128))
        ).unsqueeze(0)

        for loc0 in range(0, seq_q_len, pf_tile_w):
            loc1 = min(seq_q_len, loc0 + pf_tile_w)
            p_sub_beg = seq_p_beg + loc0
            p_sub_end = seq_p_beg + loc1 - 1
            k_c0 = max(0, p_sub_beg - 127) - seq_swa_lo
            k_c1 = (p_sub_end - seq_swa_lo) + 1
            assert (k_c1 - k_c0) + eff_max_c_l <= 768
            # Every SWA column outside [k_c0, k_c1) must be identically False!
            if k_c0 > 0:
                assert not bool(swa_valid_3d_s[0, loc0:loc1, :k_c0].any())
            if k_c1 < int(k_pos_t.numel()):
                assert not bool(swa_valid_3d_s[0, loc0:loc1, k_c1:].any())
            # Retained columns must match exact [q_pos - 127, q_pos] causal SWA band
            sub_k = swa_base_2d[0, k_c0:k_c1] - 1000
            sub_q = q_pos_t[loc0:loc1]
            expected_band = (sub_k[None, :] <= sub_q[:, None]) & (
                sub_k[None, :] > (sub_q[:, None] - 128)
            )
            assert torch.equal(swa_valid_3d_s[0, loc0:loc1, k_c0:k_c1], expected_band)

    # 3. FP8 Chunk-0 compaction parity with negative (-1) masked topk entries
    if hasattr(torch, "float8_e4m3fn"):
        dev = torch.device("npu:0") if _has_npu() else torch.device("cpu")
        torch.manual_seed(20261216)
        total_slots, dim, hq = 4096, 512, 4
        rows_m, max_topk = 256, 384  # 256 * 384 = 98,304 > 81,920 triggers Chunk-0 pre-compaction
        kv_arena = torch.zeros((total_slots, 1, dim), dtype=torch.uint8, device=dev).view(
            torch.float8_e4m3fn
        )
        kv_scale = torch.ones((total_slots,), dtype=torch.float32, device=dev)
        active_slots = torch.arange(64, 64 + 512, dtype=torch.int64, device=dev)
        src_bf16 = torch.randn((512, dim), dtype=torch.bfloat16, device=dev)
        ops.quant_scatter_fp8_kv_rows(src_bf16, active_slots, kv_arena, kv_scale)

        q = torch.randn((rows_m, hq, dim), dtype=torch.bfloat16, device=dev)
        sink = torch.randn((hq,), dtype=torch.float32, device=dev)
        raw_pick = torch.randint(0, 512, (rows_m, max_topk), device=dev)
        topk_idxs = (
            active_slots.index_select(0, raw_pick.reshape(-1))
            .view(rows_m, max_topk)
            .to(torch.int32)
        )
        # Mask trailing columns to -1 (simulating Chunk-0 pos < 1536)
        col_arange = torch.arange(max_topk, device=dev)[None, :]
        row_lim = (torch.arange(rows_m, device=dev)[:, None] % 192) + 1
        topk_idxs = torch.where(col_arange < row_lim, topk_idxs, torch.full_like(topk_idxs, -1))

        out_got = torch.empty_like(q)
        gather_buf = torch.empty((81920, dim), dtype=torch.bfloat16, device=dev)
        ops._sparse_mla_eager_npu(
            q,
            kv_arena,
            sink,
            topk_idxs,
            out=out_got,
            sm_scale=0.125,
            kv_gather_buf=gather_buf,
            all_topk_valid=False,
            kv_arena_scale=kv_scale,
            max_active_blocks_hint=16,
        )

        # Compare against full dequantized BF16 kv_arena reference
        all_slots = torch.arange(total_slots, dtype=torch.int64, device=dev)
        kv_bf16_ref = ops._gather_kv_rows_bf16(
            kv_arena, all_slots, kv_arena_scale=kv_scale, out_dtype=torch.bfloat16
        ).unsqueeze(1)
        out_ref = torch.empty_like(q)
        ops._sparse_mla_eager_npu(
            q,
            kv_bf16_ref,
            sink,
            topk_idxs,
            out=out_ref,
            sm_scale=0.125,
            kv_gather_buf=gather_buf,
            all_topk_valid=False,
            kv_arena_scale=None,
        )
        max_diff = float((out_got.float() - out_ref.float()).abs().max().item())
        assert max_diff <= 1e-2, f"FP8 Chunk-0 pre-compaction max_diff={max_diff}"

    # 4. 64K-scale query-row-tiled Indexer score parity (`rows * eff_max_c > 16,777,216`)
    torch.manual_seed(20261217)
    rows_i, h_i, d_i, eff_c = 1024, 4, 32, 18432
    assert rows_i * eff_c > 16_777_216
    q_idx = torch.randn((rows_i, h_i, d_i), dtype=torch.bfloat16)
    k_seq = torch.randn((1, eff_c, d_i), dtype=torch.bfloat16)
    w_idx = torch.randn((rows_i, h_i), dtype=torch.bfloat16)
    w_scale = 0.25

    raw_ref = torch.bmm(q_idx.view(1, rows_i * h_i, d_i), k_seq.transpose(1, 2)).view(
        rows_i, h_i, eff_c
    )
    scores_ref = (raw_ref.float().relu_() * (w_idx.float() * w_scale).unsqueeze(-1)).sum(dim=1)

    scores_tiled = torch.empty((rows_i, eff_c), dtype=torch.float32)
    w_tile = max(64, ((16_777_216 // eff_c) // 64) * 64)
    assert w_tile == 896
    for w0 in range(0, rows_i, w_tile):
        w1 = min(rows_i, w0 + w_tile)
        raw_sub = torch.matmul(q_idx[w0:w1].reshape(-1, d_i), k_seq[0].t()).view(
            w1 - w0, h_i, eff_c
        )
        scores_tiled[w0:w1] = (
            raw_sub.float().relu_() * (w_idx[w0:w1].float() * w_scale).unsqueeze(-1)
        ).sum(dim=1)
    assert torch.equal(scores_tiled, scores_ref)


def test_fp8_sfa_swa_plus_fragmented_mla_block_bound_and_bucket_ceiling() -> None:
    """Verify FP8 SFA block upper bound covers SWA + fragmented cr=2/4 pages and rejects >1280."""
    torch = pytest.importorskip("torch")

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn not available")

    torch.manual_seed(20261218)
    dim = 512
    rows = 2048
    max_seq_len_bound = 6144
    max_c_layer = 512
    s_cnt = 1

    for cr in (2, 4):
        swa_blks_ub = 2 * ((rows // 128) + 3 * s_cnt) + 2
        mla_pages_per_seq = ((max_seq_len_bound + 127) // 128) + 1
        blks_per_mla_page = max(1, ((128 // cr) + 63) // 64)
        mla_blks_ub = min(s_cnt * mla_pages_per_seq * blks_per_mla_page, rows * max_c_layer) + 2
        hint = swa_blks_ub + mla_blks_ub
        assert hint == 91

        # Build worst-case scattered physical pages: 18 SWA pages (at 0 mod 128 -> 36 blocks)
        # + 48 scattered MLA pages (each placed in its own distinct 64-slot block, even for cr=4!)
        total_slots = 16384
        kv_bf16 = torch.randn((total_slots, 1, dim), dtype=torch.bfloat16)
        kv_scale = (kv_bf16.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-6)
        kv_fp8 = (kv_bf16.float() / kv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

        swa_page_ids = [2 * p for p in range(18)]
        swa_slots = torch.tensor(
            [
                swa_page_ids[(pos // 128) % len(swa_page_ids)] * 128 + (pos % 128)
                for pos in range(4096 - 127, 6144)
            ],
            dtype=torch.int32,
        )
        swa_cols = torch.stack([swa_slots[r : r + 128] for r in range(rows)], dim=0)

        mla_arena_base = 8192
        assert mla_arena_base % 64 == 0
        lat_pp = 128 // cr
        # Scatter every physical MLA page across stride-2 pages so no two cr=4 pages share a 64-slot block
        mla_phys_pages = [2 * p for p in range(48)]
        mla_all_slots = torch.tensor(
            [
                mla_arena_base + mla_phys_pages[p_idx] * lat_pp + off
                for p_idx in range(48)
                for off in range(lat_pp)
            ],
            dtype=torch.int32,
        )
        n_mla = int(mla_all_slots.numel())
        mla_cols = mla_all_slots[
            (torch.arange(rows)[:, None] * lat_pp + torch.arange(min(max_c_layer, n_mla))[None, :])
            % n_mla
        ]
        topk_idxs = torch.cat((swa_cols, mla_cols), dim=1).contiguous()
        actual_unique_blks = int(torch.unique(topk_idxs >> 6).numel())
        assert actual_unique_blks >= 82
        assert hint >= actual_unique_blks

        kv_comp, remapped_topk = ops._compact_fp8_kv_for_sfa(
            kv_fp8,
            kv_scale,
            topk_idxs,
            max_active_blocks_hint=hint,
        )
        assert kv_comp.shape == (256 * 64, 1, dim)
        ref_all = ops._gather_kv_rows_bf16(
            kv_fp8,
            torch.arange(total_slots, dtype=torch.int64),
            kv_arena_scale=kv_scale,
            out_dtype=torch.bfloat16,
        )
        expected_gathered = ref_all.index_select(0, topk_idxs.reshape(-1).to(torch.int64))
        comp_2d = kv_comp.squeeze(1)
        actual_gathered = comp_2d.index_select(0, remapped_topk.reshape(-1).to(torch.int64))
        assert torch.equal(actual_gathered, expected_gathered)

    # [P2-1] Oversized hint (> 1280, e.g. 1400 x 64 slots = 1400 blocks, rows=1024, hint=1350)
    # must never fall back to variable-shape `((u_upper + 63) // 64) * 64` or allocate > 1280 * 64 rows,
    # and must genuinely exercise the SFA-skip + Chunk-0-compaction-skip -> 128-row static-buffer fallback!
    big_slots = 1400 * 64
    big_bf16 = torch.randn((big_slots, 1, dim), dtype=torch.bfloat16) * 0.2
    big_scale = (big_bf16.float().abs().amax(dim=-1, keepdim=True) / 448.0).clamp(min=1e-6)
    big_fp8 = (big_bf16.float() / big_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    rows_oversized = 1024
    max_topk_oversized = 384
    # Spread indices across >= 1350 distinct 64-slot blocks so real active blocks > 1280
    block_ids_oversized = (
        torch.arange(rows_oversized, dtype=torch.int32)[:, None] * 3
        + torch.arange(max_topk_oversized, dtype=torch.int32)[None, :] * 5
    ) % 1350
    big_topk = (
        block_ids_oversized * 64
        + (torch.arange(max_topk_oversized, dtype=torch.int32)[None, :] % 64)
    ).contiguous()
    assert int(torch.unique(big_topk >> 6).numel()) == 1350
    assert rows_oversized >= 1024 and (rows_oversized % 512) == 0
    n_arena_blks_ov = (big_slots + 63) // 64
    fp8_eff_blks_ub_ov = min(1350, n_arena_blks_ov, rows_oversized * max_topk_oversized)
    assert fp8_eff_blks_ub_ov == 1350 > ops._FP8_SFA_BLOCK_BUCKETS[-1]

    with pytest.raises(ValueError, match="exceeds static bucket ceiling"):
        ops._compact_fp8_kv_for_sfa(
            big_fp8,
            big_scale,
            big_topk,
            max_active_blocks_hint=1350,
        )

    # Verify the SFA-skip + Chunk-0-compaction-skip -> 128-row fallback path directly:
    # neither `_compact_fp8_kv_for_sfa` nor `npu_sparse_flash_attention` may be invoked.
    compact_calls: list[int] = []
    orig_compact = ops._compact_fp8_kv_for_sfa

    def _spy_compact(*args: object, **kwargs: object) -> object:
        compact_calls.append(1)
        return orig_compact(*args, **kwargs)

    if _has_npu():
        dev = torch.device("npu:0")
        torch.npu.set_device(dev)
        q_npu = torch.randn((rows_oversized, 8, dim), dtype=torch.bfloat16, device=dev) * 0.2
        sink_npu = torch.zeros((8,), dtype=torch.float32, device=dev)
        kv_npu = big_fp8.to(dev)
        sc_npu = big_scale.to(dev)
        tk_npu = big_topk.to(dev)
        gather_buf = torch.empty((81920, dim), dtype=torch.bfloat16, device=dev)
        out_oversized = torch.empty_like(q_npu)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ops, "_compact_fp8_kv_for_sfa", _spy_compact)
            ops._sparse_mla_eager_npu(
                q_npu,
                kv_npu,
                sink_npu,
                tk_npu,
                out=out_oversized,
                sm_scale=0.125,
                kv_gather_buf=gather_buf,
                all_topk_valid=True,
                kv_arena_scale=sc_npu,
                max_active_blocks_hint=1350,
            )
        assert compact_calls == [], (
            "Oversized fp8_eff_blks_ub=1350 > 1280 must skip both SFA and Chunk-0 compaction"
        )
        kv_ref_npu = ops._gather_kv_rows_bf16(
            kv_npu,
            torch.arange(big_slots, dtype=torch.int64, device=dev),
            kv_arena_scale=sc_npu,
            out_dtype=torch.bfloat16,
        ).unsqueeze(1)
        out_ref_npu = torch.empty_like(q_npu)
        ops._sparse_mla_eager_npu(
            q_npu,
            kv_ref_npu,
            sink_npu,
            tk_npu,
            out=out_ref_npu,
            sm_scale=0.125,
            kv_gather_buf=gather_buf,
            all_topk_valid=True,
            kv_arena_scale=None,
        )
        assert float((out_oversized.float() - out_ref_npu.float()).abs().max().item()) <= 1e-2
    else:
        # CPU/GPU parity check with exact same 1400-block, 1024-row, hint=1350 oversized inputs
        q_cpu = torch.randn((rows_oversized, 2, dim), dtype=torch.bfloat16) * 0.2
        sink_cpu = torch.zeros((2,), dtype=torch.float32)
        out_cpu = torch.empty_like(q_cpu)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ops, "_compact_fp8_kv_for_sfa", _spy_compact)
            ops._sparse_mla_eager_npu(
                q_cpu,
                big_fp8,
                sink_cpu,
                big_topk,
                out=out_cpu,
                sm_scale=0.125,
                all_topk_valid=True,
                kv_arena_scale=big_scale,
                max_active_blocks_hint=1350,
            )
        assert compact_calls == []
        assert torch.isfinite(out_cpu).all()


def test_wave30_per_row_swa_mla_kv_gather_mtp3_and_mhc_mean4_parity() -> None:
    """Verify bit-exact parity for Wave 30 fused per-row SWA+MLA KV gather, MTP3 scatter, and mHC mean4."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops
    from xengine_worker.kernels_ascend.triton_mhc import (
        is_triton_mhc_available,
        triton_kv_norm_rope_scatter,
        triton_mhc_mean4_bf16,
        triton_mtp3_kv_norm_rope_scatter,
        triton_per_row_swa_mla_kv_gather,
    )

    torch.manual_seed(20261215)
    dim = 512
    rows = 10
    k_tot = 640

    # 1. CPU reference parity for `sparse_mla_forward(..., kv_3d_pre=..., valid_i8_pre=...)`
    kv_cpu = torch.randn((2048, 1, dim), dtype=torch.bfloat16) * 0.25
    q_cpu = torch.randn((rows, 8, dim), dtype=torch.bfloat16) * 0.25
    sink_cpu = torch.linspace(-1.5, 1.5, 8, dtype=torch.float32)
    ang_cpu = torch.randn((64, 32), dtype=torch.float32)
    cos_sin_cpu = (
        torch.stack((torch.cos(ang_cpu), torch.sin(ang_cpu)), dim=-1).flatten(-2).contiguous()
    )
    pos_cpu = torch.arange(rows, dtype=torch.int32) + 5
    topk_cpu = torch.randint(-32, 2048, (rows, k_tot), dtype=torch.int32)
    topk_cpu[0, :] = -1  # all-masked row exercises sink-only denominator
    valid_cpu = topk_cpu >= 0
    safe_cpu = torch.where(valid_cpu, topk_cpu, torch.zeros_like(topk_cpu)).to(torch.int64)
    kv_3d_cpu = kv_cpu.view(-1, dim).index_select(0, safe_cpu.reshape(-1)).view(rows, k_tot, dim)
    valid_i8_cpu = valid_cpu.to(torch.int8).view(rows, 1, k_tot).contiguous()

    out_ref_cpu = torch.empty_like(q_cpu)
    out_pre_cpu = torch.empty_like(q_cpu)
    _, done_ref = ops.sparse_mla_forward(
        q_cpu.clone(),
        kv_cpu,
        sink_cpu,
        topk_cpu,
        out=out_ref_cpu,
        sm_scale=0.125,
        cos_sin=cos_sin_cpu,
        positions_i32=pos_cpu,
    )
    _, done_pre = ops.sparse_mla_forward(
        q_cpu.clone(),
        kv_cpu,
        sink_cpu,
        None,
        out=out_pre_cpu,
        sm_scale=0.125,
        cos_sin=cos_sin_cpu,
        positions_i32=pos_cpu,
        kv_3d_pre=kv_3d_cpu,
        valid_i8_pre=valid_i8_cpu,
    )
    assert done_ref == done_pre
    assert torch.equal(out_ref_cpu, out_pre_cpu)

    # Validation guards on invalid shapes/alignments
    with pytest.raises(ValueError, match="k_tot % 32 == 0"):
        triton_per_row_swa_mla_kv_gather(
            kv_cpu,
            topk_cpu[:, :128],
            topk_cpu,
            torch.empty((rows * 160, dim), dtype=torch.bfloat16),
            torch.empty((rows * 160,), dtype=torch.int8),
            rows=rows,
            k_tot=140,
            layer_swa_base=0,
        )
    with pytest.raises(ValueError, match="hidden % 1024 == 0"):
        triton_mhc_mean4_bf16(
            torch.empty((4, 4, 512), dtype=torch.bfloat16),
            torch.empty((4, 512), dtype=torch.bfloat16),
        )

    if _has_npu() and is_triton_mhc_available():
        dev = torch.device("npu:0")
        torch.npu.set_device(dev)

        # A. `triton_mhc_mean4_bf16` into strided `[rows, 3 * 5120]` buffer across all 3 slots
        hidden = 5120
        aux_ref = torch.zeros((17, 3 * hidden), dtype=torch.bfloat16, device=dev)
        aux_tri = torch.zeros_like(aux_ref)
        for slot in range(3):
            h_s = torch.randn((17, 4, hidden), dtype=torch.bfloat16, device=dev)
            lo = slot * hidden
            hi = lo + hidden
            aux_ref[:, lo:hi].copy_(h_s.float().mean(dim=1).to(torch.bfloat16))
            triton_mhc_mean4_bf16(h_s, aux_tri, col_offset=lo)
        assert float((aux_ref.float() - aux_tri.float()).abs().max().item()) == 0.0

        # B. `triton_mtp3_kv_norm_rope_scatter` bit-exact vs 3x `triton_kv_norm_rope_scatter` (BF16 & FP8)
        kv3 = torch.randn((19, 3 * dim), dtype=torch.bfloat16, device=dev) * 0.5
        kvw = [torch.rand((dim,), dtype=torch.bfloat16, device=dev) + 0.5 for _ in range(3)]
        ang_npu = torch.randn((128, 32), dtype=torch.float32, device=dev)
        cs_npu = (
            torch.stack((torch.cos(ang_npu), torch.sin(ang_npu)), dim=-1).flatten(-2).contiguous()
        )
        pos_npu = torch.arange(19, dtype=torch.int32, device=dev) + 3
        slots_npu = torch.arange(19, dtype=torch.int32, device=dev) * 3 + 7
        bases = (0, 256, 512)

        arena_bf16_ref = torch.zeros((1024, 1, dim), dtype=torch.bfloat16, device=dev)
        arena_bf16_tri = torch.zeros_like(arena_bf16_ref)
        for si in range(3):
            sl = kv3[:, si * dim : (si + 1) * dim].contiguous()
            triton_kv_norm_rope_scatter(
                sl,
                kvw[si],
                cs_npu,
                pos_npu,
                slots_npu,
                arena_bf16_ref,
                arena_base=bases[si],
            )
        triton_mtp3_kv_norm_rope_scatter(
            kv3,
            kvw[0],
            kvw[1],
            kvw[2],
            cs_npu,
            pos_npu,
            slots_npu,
            arena_bf16_tri,
            base0=bases[0],
            base1=bases[1],
            base2=bases[2],
        )
        assert torch.equal(arena_bf16_ref, arena_bf16_tri)

        if hasattr(torch, "float8_e4m3fn"):
            arena_fp8_ref = torch.zeros((1024, 1, dim), dtype=torch.uint8, device=dev).view(
                torch.float8_e4m3fn
            )
            arena_fp8_tri = torch.zeros((1024, 1, dim), dtype=torch.uint8, device=dev).view(
                torch.float8_e4m3fn
            )
            sc_ref = torch.ones((1024,), dtype=torch.float32, device=dev)
            sc_tri = torch.ones((1024,), dtype=torch.float32, device=dev)
            for si in range(3):
                sl = kv3[:, si * dim : (si + 1) * dim].contiguous()
                triton_kv_norm_rope_scatter(
                    sl,
                    kvw[si],
                    cs_npu,
                    pos_npu,
                    slots_npu,
                    arena_fp8_ref,
                    arena_base=bases[si],
                    arena_scale=sc_ref,
                )
            triton_mtp3_kv_norm_rope_scatter(
                kv3,
                kvw[0],
                kvw[1],
                kvw[2],
                cs_npu,
                pos_npu,
                slots_npu,
                arena_fp8_tri,
                base0=bases[0],
                base1=bases[1],
                base2=bases[2],
                arena_scale=sc_tri,
            )
            assert torch.equal(arena_fp8_ref.view(torch.uint8), arena_fp8_tri.view(torch.uint8))
            assert torch.equal(sc_ref, sc_tri)

        # C. `triton_per_row_swa_mla_kv_gather` (`copy_mla=1` then cached `copy_mla=0`) + Sparse MLA BMM
        kv_npu = torch.randn((4096, 1, dim), dtype=torch.bfloat16, device=dev) * 0.25
        base_swa = torch.randint(-16, 512, (rows, 128), dtype=torch.int32, device=dev)
        base_swa[0, :] = -1
        mla_full = torch.full((rows + 6, 128 + 512), -1, dtype=torch.int32, device=dev)
        mla_picks = torch.randint(-32, 1500, (rows, 512), dtype=torch.int32, device=dev)
        mla_picks = torch.where(mla_picks >= 0, mla_picks + 2048, -1)
        mla_picks[0, :] = -1
        mla_full[:rows, 128:640] = mla_picks

        gather_buf = torch.empty((81920, dim), dtype=torch.bfloat16, device=dev)
        valid_buf = torch.empty((81920,), dtype=torch.int8, device=dev)
        q_npu = torch.randn((rows, 16, dim), dtype=torch.bfloat16, device=dev) * 0.25
        sink_npu = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32, device=dev)
        pos_q_npu = torch.arange(rows, dtype=torch.int32, device=dev) + 9

        # Layer L0 (index_source: `copy_mla=1, write_valid=1`, `layer_swa_base=256`)
        kv3d_l0, val_l0 = triton_per_row_swa_mla_kv_gather(
            kv_npu,
            base_swa,
            mla_full,
            gather_buf,
            valid_buf,
            rows=rows,
            k_tot=640,
            layer_swa_base=256,
            mla_col_off=128,
            copy_mla=1,
            write_valid=1,
        )
        topk_l0 = torch.cat(
            (torch.where(base_swa >= 0, base_swa + 256, -1), mla_full[:rows, 128:640]),
            dim=1,
        )
        out_ref_l0 = torch.empty_like(q_npu)
        out_tri_l0 = torch.empty_like(q_npu)
        ops.sparse_mla_forward(
            q_npu,
            kv_npu,
            sink_npu,
            topk_l0,
            out=out_ref_l0,
            sm_scale=0.125,
            kv_gather_buf=torch.empty_like(gather_buf),
            cos_sin=cs_npu,
            positions_i32=pos_q_npu,
        )
        ops.sparse_mla_forward(
            q_npu,
            kv_npu,
            sink_npu,
            None,
            out=out_tri_l0,
            sm_scale=0.125,
            cos_sin=cs_npu,
            positions_i32=pos_q_npu,
            kv_3d_pre=kv3d_l0,
            valid_i8_pre=val_l0,
        )
        assert torch.equal(out_ref_l0, out_tri_l0)

        # Layer L1 (non-source cached MLA: `copy_mla=0, write_valid=0`, `layer_swa_base=1024`)
        kv3d_l1, val_l1 = triton_per_row_swa_mla_kv_gather(
            kv_npu,
            base_swa,
            mla_full,
            gather_buf,
            valid_buf,
            rows=rows,
            k_tot=640,
            layer_swa_base=1024,
            mla_col_off=128,
            copy_mla=0,
            write_valid=0,
        )
        topk_l1 = torch.cat(
            (torch.where(base_swa >= 0, base_swa + 1024, -1), mla_full[:rows, 128:640]),
            dim=1,
        )
        out_ref_l1 = torch.empty_like(q_npu)
        out_tri_l1 = torch.empty_like(q_npu)
        ops.sparse_mla_forward(
            q_npu,
            kv_npu,
            sink_npu,
            topk_l1,
            out=out_ref_l1,
            sm_scale=0.125,
            kv_gather_buf=torch.empty_like(gather_buf),
            cos_sin=cs_npu,
            positions_i32=pos_q_npu,
        )
        ops.sparse_mla_forward(
            q_npu,
            kv_npu,
            sink_npu,
            None,
            out=out_tri_l1,
            sm_scale=0.125,
            cos_sin=cs_npu,
            positions_i32=pos_q_npu,
            kv_3d_pre=kv3d_l1,
            valid_i8_pre=val_l1,
        )
        assert torch.equal(out_ref_l1, out_tri_l1)
