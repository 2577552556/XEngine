# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU unit tests for the Hygon DCU BW1000 (`gfx936` / DTK / HSW) backend."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from xengine_worker.capabilities import (
    UnsupportedCombinationError,
    lookup_capability,
    run_startup_diagnostics,
)
from xengine_worker.dcu_config import (
    DcuRuntimeConfig,
    host_has_hygon_dcu,
    select_dcu_allreduce_route,
    should_use_dcu_skinny_gemv,
    validate_dcu_allreduce_grid,
)
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.kernels_dcu.hip_runtime import (
    CSRC_DIR,
    HIP_SOURCES,
    compute_dcu_csrc_fingerprint,
)
from xengine_worker.models import resolve_step_runner_spec


def test_dcu_config_defaults_and_validation() -> None:
    cfg = DcuRuntimeConfig.from_env({})
    assert cfg.gfx_arch == "gfx936"
    assert cfg.ar_algo == "hsw_piecewise"
    assert cfg.ar_blocks == 16
    assert cfg.ar_threads == 256
    assert cfg.ar_oneshot_max_bytes == 65536
    assert cfg.ar_twoshot_max_bytes == 8388608
    assert cfg.skinny_gemv_max_m == 8
    assert cfg.fp8_dequant_mode == "lds_lut_dequant"
    assert cfg.enable_hip_graph is True

    with pytest.raises(ValueError, match="XENGINE_DCU_GFX_ARCH"):
        DcuRuntimeConfig.from_env({"XENGINE_DCU_GFX_ARCH": "sm_120"})

    with pytest.raises(ValueError, match="XENGINE_DCU_AR_ALGO"):
        DcuRuntimeConfig.from_env({"XENGINE_DCU_AR_ALGO": "invalid"})

    with pytest.raises(ValueError, match="dcu_ar_blocks"):
        validate_dcu_allreduce_grid(0, 256)

    with pytest.raises(ValueError, match="dcu_ar_threads"):
        validate_dcu_allreduce_grid(16, 192)

    with pytest.raises(ValueError, match="XENGINE_DCU_AR_TWOSHOT_MAX_BYTES"):
        DcuRuntimeConfig.from_env(
            {
                "XENGINE_DCU_AR_ONESHOT_MAX_BYTES": "131072",
                "XENGINE_DCU_AR_TWOSHOT_MAX_BYTES": "65536",
            }
        )


def test_dcu_piecewise_allreduce_and_skinny_gemv_routes() -> None:
    cfg = DcuRuntimeConfig()
    # Silicon-verified 8x BW1000_H crossover: <= 64 KiB 1-shot, <= 8 MiB 2-shot, > 8 MiB RCCL.
    assert select_dcu_allreduce_route(10240, cfg, p2p_available=True) == "hsw_1shot"
    assert select_dcu_allreduce_route(65536, cfg, p2p_available=True) == "hsw_1shot"
    assert select_dcu_allreduce_route(163840, cfg, p2p_available=True) == "hsw_2shot"
    assert select_dcu_allreduce_route(5242880, cfg, p2p_available=True) == "hsw_2shot"
    assert select_dcu_allreduce_route(16777216, cfg, p2p_available=True) == "rccl"
    assert select_dcu_allreduce_route(10240, cfg, p2p_available=False) == "rccl"

    assert should_use_dcu_skinny_gemv(1, 5120, 5120, cfg) is True
    assert should_use_dcu_skinny_gemv(2, 5120, 5120, cfg) is False
    assert should_use_dcu_skinny_gemv(8, 5120, 5120, cfg) is False
    assert should_use_dcu_skinny_gemv(16, 5120, 5120, cfg) is False
    assert should_use_dcu_skinny_gemv(1, 5120, 5121, cfg) is False
    # Regression guard for nebula#129 (Qwen3.5-4B concurrency 5 -> bucket 8):
    # MLP projections must route to hipblasLt for M >= 2; lm_head (K >= 2048) only uses skinny at M <= 4.
    assert should_use_dcu_skinny_gemv(1, 18432, 2560, cfg) is True
    assert should_use_dcu_skinny_gemv(8, 18432, 2560, cfg) is False
    assert should_use_dcu_skinny_gemv(8, 2560, 9216, cfg) is False
    assert should_use_dcu_skinny_gemv(4, 248320, 2560, cfg) is True
    assert should_use_dcu_skinny_gemv(5, 248320, 2560, cfg) is False
    assert should_use_dcu_skinny_gemv(8, 248320, 2560, cfg) is False
    # Small BF16 shapes (< 32 MiB) stay on hipblasLt; tall-skinny lm_head (K < 2048) uses skinny at M <= 2.
    assert should_use_dcu_skinny_gemv(1, 8224, 1024, cfg) is False
    assert should_use_dcu_skinny_gemv(8, 8224, 1024, cfg) is False
    assert should_use_dcu_skinny_gemv(1, 248320, 1024, cfg) is True
    assert should_use_dcu_skinny_gemv(2, 248320, 1024, cfg) is True
    assert should_use_dcu_skinny_gemv(8, 248320, 1024, cfg) is False
    assert should_use_dcu_skinny_gemv(1, 5120, 5120, cfg, is_quantized_weight=True) is True
    assert should_use_dcu_skinny_gemv(8, 5120, 5120, cfg, is_quantized_weight=True) is True
    assert should_use_dcu_skinny_gemv(1, 5120, 5128, cfg, is_quantized_weight=True) is False


def test_host_has_hygon_dcu_sysfs_detection(tmp_path: Path) -> None:
    dev_dir = tmp_path / "bus" / "pci" / "devices" / "0000:05:00.0"
    dev_dir.mkdir(parents=True)
    (dev_dir / "vendor").write_text("0x1d94\n", encoding="utf-8")
    (dev_dir / "device").write_text("0x6320\n", encoding="utf-8")
    assert host_has_hygon_dcu(tmp_path) is True

    (dev_dir / "device").write_text("0x9999\n", encoding="utf-8")
    assert host_has_hygon_dcu(tmp_path) is False


def test_dcu_backend_resolution_and_capability_matrix(tmp_path: Path) -> None:
    for token in ("dcu", "bw1000", "hip"):
        rc = WorkerRuntimeConfig.from_env({"XENGINE_BACKEND": token})
        assert rc.resolve_backend() == "dcu"
        assert rc.is_dcu_backend() is True
        assert rc.is_ascend_backend() is False
        assert rc.is_sail_backend() is False

    rc_auto = WorkerRuntimeConfig.from_env({"XENGINE_BACKEND": "auto"})
    assert rc_auto.resolve_backend(hip_available=True) == "dcu"
    assert resolve_step_runner_spec("qwen3_5", rc_auto, hip_available=True) == (
        "dcu",
        "Qwen35DenseDcuStepRunner",
    )
    assert resolve_step_runner_spec("qwen4_moe", rc_auto, hip_available=True) == (
        "dcu",
        "Qwen4DcuStepRunner",
    )
    with pytest.raises(UnsupportedCombinationError):
        resolve_step_runner_spec("deepseek_v41", rc_auto, hip_available=True)

    cap_q35 = lookup_capability("dcu", "qwen3_5")
    assert cap_q35.runner_class == "Qwen35DenseDcuStepRunner"
    assert cap_q35.supported_precisions == ("bf16",)
    assert cap_q35.supports_apc is False
    assert cap_q35.supports_spec_methods == ("none",)

    cap_q4 = lookup_capability("dcu", "qwen4_moe")
    assert cap_q4.runner_class == "Qwen4DcuStepRunner"
    assert cap_q4.required_page_block_tokens == 16
    assert cap_q4.supported_precisions == ("bf16",)
    assert cap_q4.supports_apc is True
    assert cap_q4.supports_spec_methods == ("none", "mtp")

    model_dir = tmp_path / "qwen4"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    diag = run_startup_diagnostics(
        model_dir=model_dir,
        backend="bw1000",
        world_size=8,
        pp_size=1,
        spec_method="none",
        page_block_tokens=16,
    )
    assert diag.ok, diag.format_report()
    assert diag.backend == "dcu"
    assert diag.runner_class == "Qwen4DcuStepRunner"

    diag_mtp = run_startup_diagnostics(
        model_dir=model_dir,
        backend="bw1000",
        world_size=8,
        pp_size=1,
        spec_method="mtp",
        page_block_tokens=16,
    )
    assert diag_mtp.ok, diag_mtp.format_report()

    diag_dspark = run_startup_diagnostics(
        model_dir=model_dir,
        backend="bw1000",
        world_size=8,
        pp_size=1,
        spec_method="dspark",
        page_block_tokens=16,
    )
    assert not diag_dspark.ok
    assert any("spec_method" in e for e in diag_dspark.errors)


def test_dcu_hip_csrc_exports_and_fingerprint() -> None:
    fp1 = compute_dcu_csrc_fingerprint("gfx936")
    fp2 = compute_dcu_csrc_fingerprint("gfx936")
    fp_other = compute_dcu_csrc_fingerprint("gfx938")
    assert len(fp1) == 12 and fp1 == fp2 and fp1 != fp_other

    combined = "\n".join((CSRC_DIR / name).read_text(encoding="utf-8") for name in HIP_SOURCES)
    expected_symbols = (
        "xengine_dcu_init_fp8_lut",
        "xengine_dcu_skinny_gemv_bf16",
        "xengine_dcu_skinny_gemv_fp8_b128",
        "xengine_dcu_skinny_gemv_mxfp4_b32",
        "xengine_dcu_dequant_fp8_b128_to_bf16",
        "xengine_dcu_rmsnorm_bf16",
        "xengine_dcu_swiglu_bf16",
        "xengine_dcu_rope_neox_bf16",
        "xengine_dcu_hsw_alloc_ipc_arena",
        "xengine_dcu_hsw_open_ipc_handle",
        "xengine_dcu_hsw_close_ipc_handle",
        "xengine_dcu_hsw_free_arena",
        "xengine_dcu_hsw_allreduce_1shot_bf16",
        "xengine_dcu_hsw_allreduce_2shot_bf16",
        "xengine_dcu_hsw_allreduce_rmsnorm_bf16",
        "xengine_dcu_hsw_top2_argmax_merge",
        "xengine_dcu_qwen35_conv1d_decode_bf16",
        "xengine_dcu_qwen35_conv1d_prefill_bf16",
        "xengine_dcu_qwen35_gdn_decode_fused_bf16",
        "xengine_dcu_qwen35_gdn_decode_splitv_bf16",
        "xengine_dcu_qwen35_gdn_prefill_reg_bf16",
        "xengine_dcu_qwen35_gdn_wy_prep_64_bf16",
        "xengine_dcu_qwen35_wy_inv64_and_mask_bf16",
        "xengine_dcu_qwen35_gated_rmsnorm_wy_bf16",
        "xengine_dcu_qwen35_apply_gate_transpose_bf16",
        "xengine_dcu_qwen35_attn_prologue_bf16",
        "xengine_dcu_qwen35_paged_gqa_decode_splitk_bf16",
        "xengine_dcu_qwen35_paged_gqa_gated_bf16",
        "xengine_dcu_top2_argmax_split_bf16",
        "xengine_dcu_top2_argmax_local_stats_bf16",
        "xengine_dcu_top2_argmax_bf16",
        "xengine_dcu_qwen4_widen_streams_4x_bf16",
        "xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16",
        "xengine_dcu_qwen4_hc_down_silu_split_bf16",
        "xengine_dcu_qwen4_hc_up_gate_mean_bf16",
        "xengine_dcu_qwen4_hc_combine_bf16",
        "xengine_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16",
        "xengine_dcu_qwen4_ple_ngram_lookup_decode_bf16",
        "xengine_dcu_qwen4_ple_ngram_lookup_varlen_bf16",
        "xengine_dcu_qwen4_ple_signed_sqrt_gate_bf16",
        "xengine_dcu_qwen4_ple_dilated_conv1d_decode_bf16",
        "xengine_dcu_qwen4_ple_dilated_conv1d_varlen_bf16",
        "xengine_dcu_qwen4_qsa_prologue_bf16",
        "xengine_dcu_qwen4_qsa_idxk_decode_bf16",
        "xengine_dcu_qwen4_qsa_idxk_varlen_bf16",
        "xengine_dcu_qwen4_qsa_decode_sparse_bf16",
        "xengine_dcu_qwen4_router_topk8_shared_act_bf16",
        "xengine_dcu_qwen4_moe_decode_bf16",
        "xengine_dcu_qwen4_moe_tiled_bf16",
        "xengine_dcu_qwen4_moe_decode_w8a16",
        "xengine_dcu_qwen4_moe_tiled_w8a16",
        "xengine_dcu_qwen4_moe_bmm_prep_bf16",
        "xengine_dcu_qwen4_moe_bmm_swiglu_bf16",
        "xengine_dcu_qwen4_moe_bmm_finish_bf16",
        "xengine_dcu_qwen4_moe_grouped_scatter_bf16",
        "xengine_dcu_qwen4_moe_grouped_combine_bf16",
        "xengine_dcu_qwen4_hc_mix_gemv_m1_bf16",
        "dcu_qwen4_moe_fc1_swiglu_mmac_kernel",
        "dcu_qwen4_moe_fc2_mmac_kernel",
        "dcu_qwen4_moe_combine_u4_kernel",
        "xengine_dcu_qwen4_ungrouped_gemma_rmsnorm_8192_bf16",
        "xengine_dcu_qwen4_mtp_fuse_residual_bf16",
        "xengine_dcu_qwen4_copy_slot_idx_k_tail_bf16",
    )
    for sym in expected_symbols:
        assert re.search(rf"\b{re.escape(sym)}\s*\(", combined), f"Missing HIP symbol {sym}"


def test_dcu_hip_no_host_gfx_arch_macro_around_launch() -> None:
    """Ratchet [DG-BW1000-NO-HOST-GFX-MACRO-01]: hipcc host pass lacks __gfx936__."""
    for name in HIP_SOURCES:
        src = (CSRC_DIR / name).read_text(encoding="utf-8")
        # Detect any #if block mentioning __gfx936__ / __gfx928__ that contains a host kernel launch.
        for match in re.finditer(
            r"#\s*(?:if|ifdef)\b[^\n]*__gfx9(?:36|28)__[^\n]*\n(.*?)#\s*endif\b",
            src,
            re.DOTALL,
        ):
            body = match.group(1)
            assert "hipLaunchKernelGGL" not in body, (
                f"[DG-BW1000-NO-HOST-GFX-MACRO-01] {name} gates hipLaunchKernelGGL with "
                "device-only __gfx936__/__gfx928__ macro | why: hipcc omits __gfx*__ in the "
                "host pass, silently compiling out MMAC launches | Fix: gate host launches with "
                "XENGINE_DCU_HAS_MMAC injected by hip_runtime.py."
            )

    hip_rt_src = (CSRC_DIR.parent / "hip_runtime.py").read_text(encoding="utf-8")
    assert "-DXENGINE_DCU_HAS_MMAC=1" in hip_rt_src


def test_dcu_runners_use_distributed_topk_and_gated_apc_guard() -> None:
    """Ensure DCU runners pass tp_group/world_size for Distributed Top-K and gate APC fail-stop."""
    models_dir = CSRC_DIR.parent.parent / "models"
    for filename in ("qwen4_dcu.py", "qwen35_dense_dcu.py"):
        src = (models_dir / filename).read_text(encoding="utf-8")
        assert "stage_and_sample_stochastic_logits(" in src
        assert "tp_grp = self.collectives.tp_group" in src, (
            f"{filename} missing distributed Top-K tp_group forwarding"
        )
        assert "tp_group=tp_grp" in src, f"{filename} not passing tp_group to stochastic sampler"
        assert "num_recurrent_checkpoints" in src, (
            f"{filename} must gate APC SHM slot check on num_recurrent_checkpoints > 0"
        )


def test_dcu_hsw_2shot_uses_per_block_disjoint_slices() -> None:
    """Ratchet [DG-BW1000-HSW-2SHOT-CROSS-BLOCK-RACE-01]: prevent cross-block race after barrier."""
    hsw_src = (CSRC_DIR / "hsw_allreduce_kernels.hip").read_text(encoding="utf-8")
    m = re.search(
        r"hsw_allreduce_2shot_vec8_bf16_kernel\b(.*?)^\}",
        hsw_src,
        re.DOTALL | re.MULTILINE,
    )
    assert m is not None, "Missing hsw_allreduce_2shot_vec8_bf16_kernel"
    body = m.group(1)
    assert "blk_start" in body and "blk_end" in body, (
        "[DG-BW1000-HSW-2SHOT-CROSS-BLOCK-RACE-01] hsw_allreduce_2shot_vec8_bf16_kernel must "
        "partition [0, n_vec8) into per-block disjoint [blk_start, blk_end) slices before "
        "hsw_block_barrier | why: hsw_block_barrier only synchronizes matching blockIdx.x across "
        "ranks, so global rank*chunk indexing reads unwritten slices from peer blocks | Fix: split "
        "by blockIdx.x first, then split blk_len across ranks."
    )
    assert "const int start = rank * chunk;" not in body


def test_dcu_mmac_lds_stride68_alignment_ratchet() -> None:
    """Ratchet: stride-68 BF16 LDS rows (136B) are 8B-aligned, never 16B-aligned on odd rows."""
    q4_src = (CSRC_DIR / "dcu_qwen4_kernels.hip").read_text(encoding="utf-8")
    # Every stride-68 BF16 LDS write must use strictly 8B-aligned uint2 stores (q4_lds_store_u4_as_u2),
    # never 16B-aligned reinterpret_cast<uint4*>(&s_...[...]).
    assert re.search(r"reinterpret_cast<\s*uint4\s*\*>\s*\(\s*&s_", q4_src) is None, (
        "[DCU-LDS-ALIGN-01] Found 16B-aligned uint4* store into stride-68 BF16 LDS | "
        "why: 68 * sizeof(bf16) = 136 bytes (136 % 16 == 8), misaligning every odd row | "
        "Fix: load global memory with uint4 and store into LDS via q4_lds_store_u4_as_u2 (two uint2 stores)."
    )
    assert "q4_lds_store_u4_as_u2(" in q4_src
    # Verify address arithmetic invariant across all stride-68 LDS shapes:
    for rows in (16, 64, 128):
        for r in range(rows):
            for c8 in range(8):
                byte_off0 = (r * 68 + c8 * 8) * 2
                byte_off1 = (r * 68 + c8 * 8 + 4) * 2
                assert byte_off0 % 8 == 0 and byte_off1 % 8 == 0


def test_dcu_hsw_2shot_partition_property() -> None:
    """Property test for HSW 2-shot per-block disjoint slice + intra-block rank owner mapping."""
    test_n_vec8 = (1, 2, 7, 15, 16, 17, 19, 29, 31, 32, 64, 127, 128, 256, 512, 963, 4864, 32768)
    for world_size in (2, 4, 8):
        for n_blks in (1, 3, 7, 16, 32):
            for n_vec8 in test_n_vec8:
                phase1_owner_blk: dict[int, int] = {}
                phase2_owner: dict[int, tuple[int, int]] = {}
                for blk in range(n_blks):
                    blk_start = (n_vec8 * blk) // n_blks
                    blk_end = (n_vec8 * (blk + 1)) // n_blks
                    blk_len = blk_end - blk_start
                    assert 0 <= blk_start <= blk_end <= n_vec8
                    # Phase 1: block owns [blk_start, blk_end)
                    for j in range(blk_len):
                        idx = blk_start + j
                        assert idx not in phase1_owner_blk
                        phase1_owner_blk[idx] = blk
                    if blk_len == 0:
                        continue
                    r_chunk = (blk_len + world_size - 1) // world_size
                    # Phase 2: intra-block ReduceScatter
                    for rank in range(world_size):
                        r_start = blk_start + rank * r_chunk
                        r_end = min(blk_end, r_start + r_chunk)
                        for idx in range(r_start, r_end):
                            assert phase1_owner_blk[idx] == blk
                            assert idx not in phase2_owner
                            phase2_owner[idx] = (blk, rank)
                    # Phase 3: intra-block AllGather reads only from same block's owner rank
                    for j in range(blk_len):
                        idx = blk_start + j
                        owner = j // r_chunk
                        assert 0 <= owner < world_size
                        assert phase2_owner[idx] == (blk, owner)
                assert len(phase1_owner_blk) == n_vec8
                assert len(phase2_owner) == n_vec8


def test_dcu_mtp_drafter_backend_isolation() -> None:
    """Ensure Qwen4DcuMtpDrafter strictly isolates DCU kernels from SM120/Ascend/vLLM."""
    models_dir = CSRC_DIR.parent.parent / "models"
    mtp_src = (models_dir / "qwen4_dcu_mtp.py").read_text(encoding="utf-8")
    for forbidden in ("kernels_sm120", "qwen4_sm120", "kernels_ascend", "torch_npu", "vllm"):
        assert forbidden not in mtp_src, f"qwen4_dcu_mtp.py must not import {forbidden}"
    assert "xengine_dcu_qwen4_ungrouped_gemma_rmsnorm_8192_bf16" in mtp_src
    assert "xengine_dcu_qwen4_mtp_fuse_residual_bf16" in mtp_src
    assert "xengine_dcu_qwen4_copy_slot_idx_k_tail_bf16" in mtp_src
    assert "_clamp_avail_k_to_allocated_pages" in mtp_src
    assert "_acquire_h2d_slot" in mtp_src


def test_dcu_mtp_page_boundary_clamp_and_h2d_ring_logic() -> None:
    """CPU unit test for MTP KV page-boundary clamping (P1-1) & pinned ring wrap-around (P1-2)."""
    import numpy as np

    from xengine_worker.dcu_config import AsyncH2DRingTracker, clamp_mtp_avail_k

    dummy_page = 64
    pt = np.full((4, 64), dummy_page, dtype=np.int32)
    # Slot 0: pages 0..31 allocated (512 tokens, page 32 unallocated = dummy_page)
    pt[0, :32] = np.arange(32, dtype=np.int32)
    # Slot 1: pages 0..32 allocated (528 tokens, covers 511 -> 512..513 lookahead)
    pt[1, :33] = np.arange(33, dtype=np.int32)

    # Position 511 on slot 0 (page 32 = dummy_page): must clamp K=3 -> 1 so pos 512..513 never touch dummy_page
    assert clamp_mtp_avail_k(pt[0], 511, 3, dummy_page=dummy_page, num_kv_pages=dummy_page) == 1
    # Position 510 on slot 0: pos 511 is in page 31 (allocated), pos 512 is page 32 (unallocated) -> clamp to 2
    assert clamp_mtp_avail_k(pt[0], 510, 3, dummy_page=dummy_page, num_kv_pages=dummy_page) == 2
    # Position 509 on slot 0: pos 510 & 511 both in page 31 -> full K=3
    assert clamp_mtp_avail_k(pt[0], 509, 3, dummy_page=dummy_page, num_kv_pages=dummy_page) == 3
    # Position 511 on slot 1 (page 32 allocated!): full K=3 preserved
    assert clamp_mtp_avail_k(pt[1], 511, 3, dummy_page=dummy_page, num_kv_pages=dummy_page) == 3
    # Position 15 on slot 0 (page 1 allocated): full K=3
    assert clamp_mtp_avail_k(pt[0], 15, 3, dummy_page=dummy_page, num_kv_pages=dummy_page) == 3
    # Out-of-table position beyond page table capacity: clamp to 1
    assert clamp_mtp_avail_k(pt[0], 64 * 16 - 1, 3, dummy_page=dummy_page, num_kv_pages=dummy_page) == 1

    # Verify ring-slot acquisition wraps and synchronizes previous event before overwrite
    sync_calls: list[int] = []
    record_calls: list[int] = []

    class _FakeEvent:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def record(self) -> None:
            record_calls.append(self.idx)

        def synchronize(self) -> None:
            sync_calls.append(self.idx)

    ring = AsyncH2DRingTracker([_FakeEvent(i) for i in range(4)])
    acquired: list[int] = []
    for _ in range(7):
        slot = ring.acquire()
        ring.record(slot)
        acquired.append(slot)
    assert acquired == [0, 1, 2, 3, 0, 1, 2]
    assert sync_calls == [0, 1, 2]
    assert record_calls == [0, 1, 2, 3, 0, 1, 2]


def test_dcu_phase4_kernel_invariants() -> None:
    """Lock down Phase-4 BW1000_H kernel invariants and prevent regressions."""
    q4_hip = (CSRC_DIR / "dcu_qwen4_kernels.hip").read_text(encoding="utf-8")
    q35_hip = (CSRC_DIR / "dcu_qwen35_kernels.hip").read_text(encoding="utf-8")
    models_dir = CSRC_DIR.parent.parent / "models"
    q4_py = (models_dir / "qwen4_dcu.py").read_text(encoding="utf-8")
    mtp_py = (models_dir / "qwen4_dcu_mtp.py").read_text(encoding="utf-8")

    # 1. Single-Wave64 zero-barrier router kernel (eliminates 18 __syncthreads() barriers)
    r_start = q4_hip.index("__global__ void dcu_qwen4_router_topk8_shared_act_kernel(")
    r_end = q4_hip.index("__global__ void dcu_qwen4_moe_fc1_swiglu_decode_kernel(", r_start)
    router_body = q4_hip[r_start:r_end]
    assert "__syncthreads()" not in router_body, "Router Top-8 kernel must remain zero-barrier Wave64"
    assert "__shared__" not in router_body, "Router Top-8 kernel must stay purely in VGPRs"

    # 2. MoE 128-bit uint4 8-lane sub-wave FC2 decode + M<=16 dispatch + pipelined MMAC FC1
    assert "dcu_qwen4_moe_fc2_combine_u4_decode_kernel" in q4_hip
    assert "moe_decode_max_rows = 16 if (self.inter_local & 63) == 0 else 4" in q4_py

    # 3. GDN 2x row-pipelined splitv + CU-aware splitv/fused dispatch (fixes M>=8 CU cliff)
    assert "for (int r = 0; r < 8; r += 2)" in q35_hip
    assert "if num_active_rows * self.n_v_local < 80:" in q4_py

    # 4. QSA hardware exp2f, 4-token page-lookup hoisting, exact bisection early-exit, bounded splits
    assert "const float scale_log2e = 0.0625f * 1.4426950408889634f;" in q4_hip
    assert "process_token_with_page" in q4_hip
    assert "if (tot == 512)" in q4_hip
    assert "def _select_qsa_num_splits(" in q4_py
    assert "runner._select_qsa_num_splits(rows)" in mtp_py


def test_dcu_phase5_kernel_invariants() -> None:
    """Lock down Phase-5 BW1000_H kernel invariants and prevent regressions."""
    q4_hip = (CSRC_DIR / "dcu_qwen4_kernels.hip").read_text(encoding="utf-8")
    q35_hip = (CSRC_DIR / "dcu_qwen35_kernels.hip").read_text(encoding="utf-8")
    hsw_hip = (CSRC_DIR / "hsw_allreduce_kernels.hip").read_text(encoding="utf-8")
    hsw_py = (CSRC_DIR.parent / "hsw_collectives.py").read_text(encoding="utf-8")

    # 1. Wave64 warp-shuffle prefix sum in align_tiles (zero serial 256-expert loop)
    a_start = q4_hip.index("__global__ void dcu_qwen4_moe_align_tiles_kernel(")
    a_end = q4_hip.index("__global__ void dcu_qwen4_moe_fc1_swiglu_tiled_kernel(", a_start)
    align_body = q4_hip[a_start:a_end]
    assert "__shfl_up(" in align_body, "align_tiles must use Wave64 warp-shuffle prefix sum"
    assert "for (int e = 0; e < 256; ++e)" not in align_body

    # 2. HBM-channel-swizzled MMAC FC1 (N-block swizzle) & 256-col pipelined MMAC FC2 (H-group swizzle)
    assert "(static_cast<int>(blockIdx.y) + eid) % n_blocks" in q4_hip
    assert "const int h_group = (static_cast<int>(blockIdx.y) + eid * 3) & 7;" in q4_hip
    assert "dim3(static_cast<unsigned int>(max_tiles), 8u)" in q4_hip

    # 3. 2-barrier double-buffered 2-shot HSW AllReduce in disjoint arena region + channels
    assert "hsw_allreduce_2shot_db_vec8_bf16_kernel" in hsw_hip
    assert "xengine_dcu_hsw_allreduce_2shot_db_bf16" in hsw_hip
    assert "kTwoShotDbBaseBf16 = (14u * 1024u * 1024u)" in hsw_hip
    assert "kTwoShotDbBlkBase = 256" in hsw_hip
    assert "xengine_dcu_hsw_allreduce_2shot_db_bf16" in hsw_py
    # Wraparound-safe serial-number barrier check (never raw `< seq`)
    bar_start = hsw_hip.index("hsw_block_barrier_chan(")
    bar_end = hsw_hip.index("hsw_block_barrier(", bar_start)
    bar_body = hsw_hip[bar_start:bar_end]
    assert "hsw_seq_reached(" in bar_body, "HSW barrier must use wraparound-safe hsw_seq_reached"
    assert "< seq)" not in bar_body, "HSW barrier must not use unsigned `< seq` comparison"
    # Verify RFC-1982 modular wraparound arithmetic across UINT32_MAX -> 0
    def _seq_reached(cur: int, seq: int) -> bool:
        diff = (cur - seq) & 0xFFFFFFFF
        signed = diff - 0x100000000 if diff >= 0x80000000 else diff
        return signed >= 0

    assert not _seq_reached(0xFFFFFFFE, 0xFFFFFFFF)
    assert _seq_reached(0xFFFFFFFF, 0xFFFFFFFF)
    assert _seq_reached(0x00000000, 0xFFFFFFFF)  # fast peer already wrapped to 0
    assert not _seq_reached(0xFFFFFFFF, 0x00000000)  # old flag must NOT satisfy wrapped seq=0
    assert _seq_reached(0x00000000, 0x00000000)
    assert _seq_reached(0x00000001, 0x00000000)

    # Verify legacy 2-shot staging NEVER overlaps fixed [14.0 MiB, 15.5 MiB) DB reserved region
    # even when max_staging_bytes is configured above 16 MiB (e.g., 18 MiB or 32 MiB).
    from typing import Any, cast

    from xengine_worker.dcu_config import DcuRuntimeConfig
    from xengine_worker.kernels_dcu.hsw_collectives import (
        _HSW_DB_MIN_ARENA_BYTES,
        _HSW_DB_RESERVED_OFFSET_BYTES,
        HswP2pAllReduce,
    )

    cfg = DcuRuntimeConfig.from_env({"XENGINE_DCU_GFX_ARCH": "gfx936"})
    for arena_mib in (8, 16, 18, 32):
        arena_bytes = arena_mib * 1024 * 1024
        coll = HswP2pAllReduce(
            rank=0, world_size=8, dcu_config=cfg, max_staging_bytes=arena_bytes
        )
        coll._p2p_ready = True
        coll._lib = cast(Any, object())
        max_allowed = (
            min(arena_bytes, _HSW_DB_RESERVED_OFFSET_BYTES) // 2
            if arena_bytes >= _HSW_DB_MIN_ARENA_BYTES
            else arena_bytes // 2
        )
        assert coll.choose_route(max_allowed) == "hsw_2shot"
        assert coll.choose_route(max_allowed + 16) == "rccl"
        if arena_bytes >= _HSW_DB_MIN_ARENA_BYTES:
            assert max_allowed * 2 <= _HSW_DB_RESERVED_OFFSET_BYTES

    # Ensure 2-shot DB also respects per-block blk_start partitioning (zero cross-block race)
    db_start = hsw_hip.index("__global__ void hsw_allreduce_2shot_db_vec8_bf16_kernel(")
    db_end = hsw_hip.index("__global__ void hsw_allreduce_residual_rmsnorm_bf16_kernel(", db_start)
    db_body = hsw_hip[db_start:db_end]
    assert "blk_start" in db_body and "blk_end" in db_body
    assert "hsw_block_barrier_chan(" in db_body

    # 4. High-occupancy 16-block-per-head GDN prefill/verify kernel for num_seqs <= 16
    assert "dcu_qwen35_gdn_prefill_reg_splitv_kernel" in q35_hip
    assert "if (num_seqs <= 16)" in q35_hip
    assert "n_v_heads * 16" in q35_hip


def test_dcu_moe_w8a16_config_and_qwen35_mtp_capability() -> None:
    """Verify XENGINE_DCU_MOE_W8A16 policy knob and Qwen3.5-MoE MTP capability."""
    from xengine_worker.capabilities import CAPABILITY_MATRIX
    from xengine_worker.dcu_config import DcuRuntimeConfig

    default_cfg = DcuRuntimeConfig.from_env({})
    assert default_cfg.moe_w8a16 is False
    w8_cfg = DcuRuntimeConfig.from_env({"XENGINE_DCU_MOE_W8A16": "1"})
    assert w8_cfg.moe_w8a16 is True

    dcu_q35_moe = [
        c for c in CAPABILITY_MATRIX if c.backend == "dcu" and "qwen3_5_moe" in c.model_types
    ]
    assert len(dcu_q35_moe) == 1
    assert "mtp" in dcu_q35_moe[0].supports_spec_methods
    assert "ngram" in dcu_q35_moe[0].supports_spec_methods
    assert dcu_q35_moe[0].supports_apc is True


def test_dcu_nebula131_ratchets_backend_name_chunked_prefill_and_m1_skinny() -> None:
    """Ratchet [DCU-NEBULA-131]: backend_name='dcu', num_sample==0 guard, and M=1 K>=2048 skinny."""
    from xengine_worker.dcu_config import DcuRuntimeConfig, should_use_dcu_skinny_gemv

    # 1. M=1 K>=2048 (including 2560x4096 < 16M) keeps skinny GEMV; M=2..8 uses hipblasLt.
    cfg = DcuRuntimeConfig.from_env({})
    assert should_use_dcu_skinny_gemv(1, 2560, 4096, cfg) is True
    assert should_use_dcu_skinny_gemv(1, 18432, 2560, cfg) is True
    assert should_use_dcu_skinny_gemv(2, 2560, 4096, cfg) is False
    assert should_use_dcu_skinny_gemv(8, 18432, 2560, cfg) is False
    assert should_use_dcu_skinny_gemv(8, 248320, 2560, cfg) is False

    # 2. All DCU StepRunners declare backend_name = "dcu" so runtime_loop never imports evokernels.
    models_dir = CSRC_DIR.parent.parent / "models"
    for filename in ("qwen35_dense_dcu.py", "qwen35_moe_dcu.py", "qwen4_dcu.py"):
        src = (models_dir / filename).read_text(encoding="utf-8")
        assert 'backend_name: str = "dcu"' in src, (
            f"[DCU-BACKEND-NAME-01] {filename} missing backend_name = 'dcu' | "
            "why: runtime_loop imports CUDA-only evokernels when backend_name != 'dcu' | "
            "Fix: declare `backend_name: str = \"dcu\"` on the StepRunner class."
        )

    # 3. Partial chunked prefill steps (num_sample == 0) must not invoke top2_argmax (hipError_t=1).
    for filename in ("qwen35_dense_dcu.py", "qwen35_moe_dcu.py"):
        src = (models_dir / filename).read_text(encoding="utf-8")
        assert "if num_sample <= 0:\n            return None" in src, (
            f"[DCU-CHUNKED-PREFILL-SAMPLE-01] {filename} missing num_sample <= 0 guard in "
            "_sample_rows_into_argmax | why: partial prefill chunks have num_sample=0 and trigger "
            "hipErrorInvalidValue (hipError_t=1) in top2_argmax | Fix: early-return None."
        )


def test_dcu_policy_file_loads_via_env_config(tmp_path) -> None:
    """Setting XENGINE_DCU_POLICY_PATH must load cleanly without TypeError/AttributeError."""
    import json

    from xengine_worker.dcu_config import DcuRuntimeConfig
    from xengine_worker.env_config import WorkerRuntimeConfig

    policy_file = tmp_path / "dcu_policy.json"
    policy_file.write_text(
        json.dumps(
            {
                "schema_version": "xengine.policy.v1",
                "policy_id": "dcu-test-policy",
                "target_backend": "dcu",
                "fingerprint": {
                    "model": "",
                    "precision": "",
                    "device": "",
                    "topology": {},
                    "runtime": {},
                    "source_fingerprint": "",
                },
                "policy": {
                    "ar_blocks": 24,
                    "moe_w8a16": True,
                    "skinny_gemv_max_m": 12,
                },
            }
        ),
        encoding="utf-8",
    )
    env = {
        "XENGINE_BACKEND": "dcu",
        "XENGINE_DCU_POLICY_PATH": str(policy_file),
        "XENGINE_POLICY_STRICT_SOURCE": "0",
    }
    dcu_cfg = DcuRuntimeConfig.from_env(env, strict_source=False)
    assert dcu_cfg.policy_load_result is not None
    assert dcu_cfg.policy_load_result.applied is True
    assert dcu_cfg.ar_blocks == 24
    assert dcu_cfg.moe_w8a16 is True
    assert dcu_cfg.skinny_gemv_max_m == 12

    w_cfg = WorkerRuntimeConfig.from_env(env)
    assert w_cfg.dcu.policy_load_result is not None
    assert w_cfg.dcu.policy_load_result.applied is True
    assert w_cfg.dcu.ar_blocks == 24
    assert w_cfg.dcu.moe_w8a16 is True
    assert w_cfg.dcu_moe_w8a16 is True


def test_query_dcu_pci_bus_id_filters_hygon_accelerators(tmp_path: Path) -> None:
    """`_query_dcu_pci_bus_id` must enumerate only Hygon DCU accelerators (vendor 0x1d94)."""
    from xengine_worker.numa_pin import _query_dcu_pci_bus_id

    pci_root = tmp_path / "devices"
    pci_root.mkdir()

    def _add_dev(bdf: str, vendor: str, dev_class: str) -> None:
        d = pci_root / bdf
        d.mkdir()
        (d / "vendor").write_text(f"{vendor}\n", encoding="utf-8")
        (d / "class").write_text(f"{dev_class}\n", encoding="utf-8")

    # Non-Hygon GPU (NVIDIA) and non-accelerator Hygon bridge must be skipped.
    _add_dev("0000:01:00.0", "0x10de", "0x030200")
    _add_dev("0000:02:00.0", "0x1d94", "0x060400")
    # Valid Hygon DCU accelerator entries (0x03xxxx and 0x12xxxx) in sorted BDF order.
    _add_dev("0000:05:00.0", "0x1d94", "0x120000")
    _add_dev("0000:85:00.0", "0x1d94", "0x038000")

    assert _query_dcu_pci_bus_id(0, pci_root=pci_root) == "0000:05:00.0"
    assert _query_dcu_pci_bus_id(1, pci_root=pci_root) == "0000:85:00.0"
    assert _query_dcu_pci_bus_id(2, pci_root=pci_root) is None
    assert _query_dcu_pci_bus_id(-1, pci_root=pci_root) is None
    assert _query_dcu_pci_bus_id(0, pci_root=tmp_path / "missing") is None
