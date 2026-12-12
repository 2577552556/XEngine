# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Tests for zero-`aclnn` / zero-`torch_npu` / zero-`HCCL` thin AscendCL runtime
and self-contained AOT Ascend C operator stack (`aclrt_runtime.py` + `libxengine_ascend_ops.so`).

CPU-safe unit tests run on every Linux CI machine without Ascend hardware;
hardware tests automatically run on Ascend 910C machines under both baseline
(CANN 9.1.0) and newer (CANN 9.3.x) runtimes.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from xengine_worker.kernels_ascend.aclrt_runtime import (
    AscendCapabilities,
    AscendThinRuntime,
    FileP2pBootstrap,
    align_hbm_bytes,
    bf16_from_f32,
    f32_from_bf16,
    parse_cann_major_version,
    probe_ascend_capabilities,
    resolve_aot_ops_library,
)
from xengine_worker.kernels_ascend.op_dispatch import (
    _op_supports_kwarg,
    probe_ascend_op_dispatch,
)


def test_bf16_numpy_roundtrip_and_rne() -> None:
    vals = np.array([0.0, -0.0, 1.0, -2.5, 3.1415927, 1e-6, -127.0, 65504.0], dtype=np.float32)
    packed = bf16_from_f32(vals)
    assert packed.dtype == np.uint16
    unpacked = f32_from_bf16(packed)
    assert unpacked.dtype == np.float32
    np.testing.assert_allclose(unpacked, vals, rtol=1e-2, atol=1e-6)

    # Tie-to-even check: 1.0 + 0.5 ULP (0x3F808000) rounds down to 1.0 (even LSB 0),
    # while 1.0078125 + 0.5 ULP (0x3F818000) rounds up to 1.015625 (even LSB 0).
    ties = np.array([0x3F808000, 0x3F818000], dtype=np.uint32).view(np.float32)
    tie_bf16 = bf16_from_f32(ties)
    assert int(tie_bf16[0]) == 0x3F80
    assert int(tie_bf16[1]) == 0x3F82


def test_align_hbm_bytes() -> None:
    assert align_hbm_bytes(0) == 512
    assert align_hbm_bytes(1) == 512
    assert align_hbm_bytes(512) == 512
    assert align_hbm_bytes(513) == 1024
    assert align_hbm_bytes(4096) == 4096


def test_file_p2p_bootstrap_concurrent_all_gather(tmp_path: Path) -> None:
    world_size = 4
    results: list[list[dict[str, object]] | None] = [None] * world_size
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        try:
            boot = FileP2pBootstrap(
                tmp_path / "ipc_store",
                rank=rank,
                world_size=world_size,
                namespace="tp4",
                timeout_sec=10.0,
            )
            gathered = boot.all_gather_json("keys", {"rank": rank, "key": f"k{rank}"})
            boot.barrier("ready")
            results[rank] = gathered
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    assert not errors, f"FileP2pBootstrap errors: {errors}"
    expected = [{"rank": r, "key": f"k{r}"} for r in range(world_size)]
    for r in range(world_size):
        assert results[r] == expected


def test_resolve_aot_ops_library_explicit_and_missing(tmp_path: Path) -> None:
    fake_so = tmp_path / "libxengine_ascend_ops_custom.so"
    fake_so.write_bytes(b"\x7fELF")
    assert resolve_aot_ops_library(explicit_path=str(fake_so)) == fake_so

    with pytest.raises(FileNotFoundError):
        resolve_aot_ops_library(explicit_path=str(tmp_path / "does_not_exist.so"))


def test_parse_cann_major_version() -> None:
    assert parse_cann_major_version("9.1.0") == "9"
    assert parse_cann_major_version("9.3.0-beta.1") == "9"
    assert parse_cann_major_version("8.2.RC1") == "8"
    assert parse_cann_major_version("CANN-8.0.0") == "8"
    assert parse_cann_major_version("cann9") == "9"
    assert parse_cann_major_version("10.0.1") == "10"
    assert parse_cann_major_version("") == ""
    assert parse_cann_major_version("unknown") == ""


def test_resolve_aot_ops_library_cann_major_priority(tmp_path: Path) -> None:
    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()

    def _touch(name: str) -> Path:
        p = prebuilt / name
        p.write_bytes(b"\x7fELF")
        return p

    # Empty prebuilt dir resolves to None
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="9.3.0-beta.1",
            prebuilt_dir=prebuilt,
        )
        is None
    )

    generic = _touch("libxengine_ascend_ops.so")
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="9.3.0-beta.1",
            prebuilt_dir=prebuilt,
        )
        == generic
    )

    dav_generic = _touch("libxengine_ascend_ops_dav2201.so")
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="9.3.0-beta.1",
            prebuilt_dir=prebuilt,
        )
        == dav_generic
    )

    soc_generic = _touch("libxengine_ascend_ops_Ascend910_9392.so")
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="9.3.0-beta.1",
            prebuilt_dir=prebuilt,
        )
        == soc_generic
    )

    cann9_generic = _touch("libxengine_ascend_ops_cann9.so")
    cann8_soc = _touch("libxengine_ascend_ops_Ascend910_9392_cann8.so")
    # CANN 9 host must prefer cann9 over unversioned soc and must NEVER pick cann8!
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="9.3.0-beta.1",
            prebuilt_dir=prebuilt,
        )
        == cann9_generic
    )
    # CANN 8 host picks exact soc+cann8 artifact
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="8.2.RC1",
            prebuilt_dir=prebuilt,
        )
        == cann8_soc
    )

    dav_cann9 = _touch("libxengine_ascend_ops_dav2201_cann9.so")
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="9.1.0",
            prebuilt_dir=prebuilt,
        )
        == dav_cann9
    )

    soc_cann9 = _touch("libxengine_ascend_ops_Ascend910_9392_cann9.so")
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="9.1.0",
            prebuilt_dir=prebuilt,
        )
        == soc_cann9
    )
    # CANN 8 host still resolves to cann8 even with soc_cann9 present
    assert (
        resolve_aot_ops_library(
            soc_version="Ascend910_9392",
            cann_version="8.0.0",
            prebuilt_dir=prebuilt,
        )
        == cann8_soc
    )


def _make_fake_aot_ext() -> SimpleNamespace:
    return SimpleNamespace(
        has_rmsnorm_bf16=lambda: True,
        has_swiglu_limited_bf16=lambda: True,
        has_dynamic_quant_i8=lambda: True,
        has_cube_bf16_gemm=lambda: True,
        has_mix_w8a8_gemm=lambda: True,
    )


def test_op_dispatch_table_tiered_cann_profiles_and_schema_probe() -> None:
    aot = _make_fake_aot_ext()

    # Fake PyTorch OpOverloadPacket exposing `.default._schema.arguments` (like real torch_npu C++ ops)
    class _FakeOpPacket:
        def __init__(self, arg_names: tuple[str, ...]) -> None:
            self.default = SimpleNamespace(
                _schema=SimpleNamespace(arguments=[SimpleNamespace(name=n) for n in arg_names])
            )

        def __call__(self, *args: object, **kwargs: object) -> None:
            return None

    qmm_v5 = _FakeOpPacket(("x1", "x2", "scale", "pertoken_scale", "output_dtype"))
    qmm_legacy = _FakeOpPacket(("x1", "x2", "scale", "output_dtype"))
    fia_v2 = _FakeOpPacket(("query", "key", "value", "sparse_mode"))
    fia_legacy = _FakeOpPacket(("query", "key", "value"))

    assert _op_supports_kwarg(qmm_v5, "pertoken_scale") is True
    assert _op_supports_kwarg(qmm_legacy, "pertoken_scale") is False
    assert _op_supports_kwarg(fia_v2, "sparse_mode") is True
    assert _op_supports_kwarg(fia_legacy, "sparse_mode") is False

    # Tier A: CANN 9.3+ full torch_npu + cann_ops_transformer -> zero-regression aclnn dispatch
    full_tn = SimpleNamespace(
        npu_rms_norm=lambda x, w, epsilon=1e-6: (x, None),
        npu_clipped_swiglu=lambda x, dim=-1, alpha=1.0, limit=10.0, bias=0.0, interleaved=False: x,
        npu_dynamic_quant=lambda x: (x, x),
        npu_quant_matmul=qmm_v5,
        npu_rotary_mul=lambda x, c, s, rotary_mode="interleave": x,
        npu_format_cast=lambda w, fmt: w,
        npu_grouped_matmul=lambda *a, **kw: a,
        npu_moe_init_routing_v2=lambda *a, **kw: a,
        npu_grouped_matmul_swiglu_quant=lambda *a, **kw: a,
        npu_fused_infer_attention_score=fia_v2,
        npu_chunk_gated_delta_rule=lambda *a, **kw: a,
    )
    tier_a = probe_ascend_op_dispatch(
        no_aclnn=False, torch_npu_mod=full_tn, aot_ext=aot, has_cann_mega_moe=True
    )
    assert tier_a.rmsnorm == "aclnn"
    assert tier_a.swiglu_limited == "aclnn"
    assert tier_a.dynamic_quant == "aclnn"
    assert tier_a.dense_bf16_gemm == "aclnn"
    assert tier_a.dense_w8a8_gemm == "aclnn"
    assert tier_a.rope_large == "aclnn"
    assert tier_a.nz_format_cast is True
    assert tier_a.mega_moe is True
    assert tier_a.grouped_matmul is True
    assert tier_a.grouped_matmul_swiglu_quant is True
    assert tier_a.fia_attn is True
    assert tier_a.fia_sparse_mode is True
    assert tier_a.chunk_gdn is True
    summary_a = tier_a.format_summary()
    assert "rmsnorm=aclnn" in summary_a and "w8a8_gemm=aclnn" in summary_a

    # Tier B: Older CANN 8.x / 9.1 (zero env config!) -> per-op automatic fallback to AOT Ascend C
    legacy_tn = SimpleNamespace(
        npu_rms_norm=lambda x, w, epsilon=1e-6: (x, None),
        npu_quant_matmul=qmm_legacy,  # missing pertoken_scale!
        npu_rotary_mul=lambda x, c, s: x,  # missing rotary_mode!
        npu_fused_infer_attention_score=fia_legacy,  # missing sparse_mode!
    )
    tier_b = probe_ascend_op_dispatch(
        no_aclnn=False, torch_npu_mod=legacy_tn, aot_ext=aot, has_cann_mega_moe=False
    )
    assert tier_b.rmsnorm == "aclnn"  # still uses fast vendor op where supported
    assert tier_b.swiglu_limited == "ascendc"  # auto fallback (npu_clipped_swiglu missing)
    assert tier_b.dynamic_quant == "ascendc"  # auto fallback (npu_dynamic_quant missing)
    assert tier_b.dense_bf16_gemm == "aclnn"  # torch.mm still works
    assert tier_b.dense_w8a8_gemm == "ascendc"  # auto fallback (pertoken_scale missing)
    assert tier_b.rope_large == "ascendc"  # auto fallback (rotary_mode missing)
    assert tier_b.nz_format_cast is False
    assert tier_b.mega_moe is False
    assert tier_b.grouped_matmul is False
    assert tier_b.fia_attn is True
    assert tier_b.fia_sparse_mode is False
    assert tier_b.chunk_gdn is False

    # Forced XENGINE_ASCEND_NO_ACLNN=1 -> forces self-contained Ascend C across all covered ops
    forced = probe_ascend_op_dispatch(
        no_aclnn=True, torch_npu_mod=full_tn, aot_ext=aot, has_cann_mega_moe=True
    )
    assert forced.no_aclnn_forced is True
    assert forced.rmsnorm == "ascendc"
    assert forced.swiglu_limited == "ascendc"
    assert forced.dynamic_quant == "ascendc"
    assert forced.dense_bf16_gemm == "ascendc"
    assert forced.dense_w8a8_gemm == "ascendc"
    assert forced.rope_large == "ascendc"
    assert forced.nz_format_cast is False
    assert forced.mega_moe is False
    assert forced.grouped_matmul is False
    assert forced.fia_attn is False
    assert forced.fia_sparse_mode is False
    assert forced.chunk_gdn is False

    # Tier C: Zero torch_npu + AOT available -> full standalone Ascend C
    tier_c = probe_ascend_op_dispatch(
        no_aclnn=False, torch_npu_mod=None, aot_ext=aot, has_cann_mega_moe=False
    )
    assert tier_c.has_torch_npu is False
    assert tier_c.rmsnorm == "ascendc"
    assert tier_c.swiglu_limited == "ascendc"
    assert tier_c.dynamic_quant == "ascendc"
    assert tier_c.dense_bf16_gemm == "ascendc"
    assert tier_c.dense_w8a8_gemm == "ascendc"
    assert tier_c.rope_large == "ascendc"


def test_capabilities_format_summary() -> None:
    caps = AscendCapabilities(
        available=True,
        soc_version="Ascend910_9392",
        cann_version="9.1.0",
        device_count=16,
        aic_cores=24,
        aiv_cores=48,
        has_aclgraph=True,
        has_ipc_p2p=True,
        has_device_info=True,
        has_mem_info=True,
        has_torch_npu=False,
        has_cann_mega_moe=False,
        aot_ops_path="/opt/xengine/libxengine_ascend_ops.so",
    )
    summary = caps.format_summary()
    assert "soc=Ascend910_9392" in summary
    assert "cann=9.1.0" in summary
    assert "aic=24 aiv=48" in summary
    assert "torch_npu=0" in summary
    assert "mega_moe=0" in summary


def _get_live_aot_so_or_skip() -> tuple[AscendCapabilities, str]:
    caps = probe_ascend_capabilities()
    if not caps.available or not caps.aot_ops_path:
        pytest.skip("Ascend NPU or prebuilt libxengine_ascend_ops.so not available")
    return caps, caps.aot_ops_path


def _bind_standalone_ops(ops: ctypes.CDLL, aiv_cores: int) -> None:
    ops.xengine_set_max_aiv_cores.argtypes = [ctypes.c_int32]
    ops.xengine_set_max_aiv_cores(aiv_cores)

    ops.xengine_launch_rmsnorm_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    ops.xengine_launch_swiglu_limited_bf16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    ops.xengine_launch_dynamic_quant_i8.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    ops.xengine_launch_cube_bf16_gemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]
    ops.xengine_launch_mix_w8a8_gemm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
    ]


def test_thin_runtime_standalone_ops_and_aclgraph_on_npu() -> None:
    caps, so_path = _get_live_aot_so_or_skip()
    rng = np.random.default_rng(1234)

    with AscendThinRuntime(0, ops_lib_path=so_path) as rt:
        ops = rt.ops_lib
        assert ops is not None
        _bind_standalone_ops(ops, max(caps.aiv_cores, 40))
        stream = rt.default_stream

        # 1. RMSNorm (H <= 4096 and H > 4096)
        for m, h in [(1, 512), (7, 1536), (16, 4096), (5, 5120)]:
            x = f32_from_bf16(bf16_from_f32(rng.standard_normal((m, h)).astype(np.float32)))
            w = f32_from_bf16(bf16_from_f32((1.0 + 0.1 * rng.standard_normal(h)).astype(np.float32)))
            ref = (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * w
            dx = rt.from_numpy(x, dtype_name="bf16")
            dw = rt.from_numpy(w, dtype_name="bf16")
            do = rt.alloc((m, h), "bf16")
            ops.xengine_launch_rmsnorm_bf16(
                dx.data_ptr(), dw.data_ptr(), do.data_ptr(), m, h, 1e-6, stream.ptr
            )
            stream.synchronize()
            got = do.to_numpy(as_float32=True)
            assert float(np.max(np.abs(got - ref))) < 2.5e-2

        # 2. Clamped SwiGLU
        for m, inter, lim in [(1, 512, 10.0), (13, 2048, 10.0), (8, 4096, 0.0)]:
            gu = f32_from_bf16(
                bf16_from_f32((3.0 * rng.standard_normal((m, 2 * inter))).astype(np.float32))
            )
            g, u = gu[:, :inter], gu[:, inter:]
            if lim > 0.0:
                g = np.minimum(g, lim)
                u = np.clip(u, -lim, lim)
            ref = (g / (1.0 + np.exp(-g))) * u
            dg = rt.from_numpy(gu, dtype_name="bf16")
            do = rt.alloc((m, inter), "bf16")
            ops.xengine_launch_swiglu_limited_bf16(
                dg.data_ptr(), do.data_ptr(), m, inter, lim, stream.ptr
            )
            stream.synchronize()
            got = do.to_numpy(as_float32=True)
            rel = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-5))
            assert rel < 1.5e-2

        # 3. Dynamic INT8 Quant
        for m, k in [(1, 512), (7, 1536), (16, 4096), (5, 5120)]:
            x = f32_from_bf16(bf16_from_f32(rng.standard_normal((m, k)).astype(np.float32)))
            dx = rt.from_numpy(x, dtype_name="bf16")
            dq = rt.alloc((m, k), "int8")
            ds = rt.alloc((m,), "fp32")
            ops.xengine_launch_dynamic_quant_i8(
                dx.data_ptr(), dq.data_ptr(), ds.data_ptr(), m, k, stream.ptr
            )
            stream.synchronize()
            deq = dq.to_numpy().astype(np.float32) * ds.to_numpy()[:, None]
            cos = float(np.sum(x * deq) / (np.linalg.norm(x) * np.linalg.norm(deq) + 1e-12))
            assert cos > 0.9995

        # 4. Pure-AIC BF16 GEMM + BMM
        for batch, m, n, k, tb, f32o in [
            (1, 1, 384, 4096, 1, 1),
            (1, 7, 2048, 4096, 0, 0),
            (1, 64, 4096, 1536, 1, 0),
            (1, 130, 300, 512, 0, 0),
            (4, 16, 512, 512, 0, 0),
        ]:
            a = f32_from_bf16(
                bf16_from_f32((0.05 * rng.standard_normal((batch, m, k))).astype(np.float32))
            )
            b_shape = (batch, n, k) if tb else (batch, k, n)
            b = f32_from_bf16(
                bf16_from_f32((0.05 * rng.standard_normal(b_shape)).astype(np.float32))
            )
            ref = np.matmul(a, np.swapaxes(b, -1, -2) if tb else b)
            da = rt.from_numpy(a, dtype_name="bf16")
            db = rt.from_numpy(b, dtype_name="bf16")
            dc = rt.alloc((batch, m, n), "fp32" if f32o else "bf16")
            ops.xengine_launch_cube_bf16_gemm(
                da.data_ptr(), db.data_ptr(), dc.data_ptr(), batch, m, n, k, tb, f32o, stream.ptr
            )
            stream.synchronize()
            got = dc.to_numpy(as_float32=True)
            cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
            assert cos > 0.9999

        # 5. Single-Kernel MIX_AIC_1_2 W8A8 GEMM + Fused Dequant
        ws_i32 = rt.alloc((max(caps.aic_cores, 24) * 2 * 64 * 128,), "int32")
        for m, n, k, tb, wbf in [
            (1, 384, 4096, 1, 1),
            (7, 2048, 4096, 1, 1),
            (64, 4096, 1536, 1, 0),
            (130, 300, 512, 0, 1),
            (16, 4096, 4096, 1, 1),
        ]:
            xi = rng.integers(-60, 61, size=(m, k), dtype=np.int8)
            wi_shape = (n, k) if tb else (k, n)
            wi = rng.integers(-60, 61, size=wi_shape, dtype=np.int8)
            xsc = (0.01 + 0.02 * rng.random(m)).astype(np.float32)
            wsc_raw = (0.01 + 0.02 * rng.random(n)).astype(np.float32)
            wsc = f32_from_bf16(bf16_from_f32(wsc_raw)) if wbf else wsc_raw
            ref = (xi.astype(np.int32) @ (wi.T if tb else wi).astype(np.int32)).astype(
                np.float32
            ) * xsc[:, None] * wsc[None, :]
            dxi = rt.from_numpy(xi, dtype_name="int8")
            dwi = rt.from_numpy(wi, dtype_name="int8")
            dxs = rt.from_numpy(xsc, dtype_name="fp32")
            dws = rt.from_numpy(wsc, dtype_name="bf16" if wbf else "fp32")
            do = rt.alloc((m, n), "bf16")
            ops.xengine_launch_mix_w8a8_gemm(
                dxi.data_ptr(),
                dwi.data_ptr(),
                dxs.data_ptr(),
                dws.data_ptr(),
                ws_i32.data_ptr(),
                do.data_ptr(),
                m,
                n,
                k,
                tb,
                wbf,
                stream.ptr,
            )
            stream.synchronize()
            got = do.to_numpy(as_float32=True)
            cos = float(np.sum(got * ref) / (np.linalg.norm(got) * np.linalg.norm(ref) + 1e-12))
            assert cos > 0.9999

        # 6. Direct ACLGraph (aclmdlRI) capture + bit-exact replay of multi-kernel pipeline
        if rt.has_aclgraph:
            arena = rt.create_arena(32 * 1024 * 1024)
            m, h, inter = 8, 512, 512
            x0 = f32_from_bf16(bf16_from_f32(rng.standard_normal((m, h)).astype(np.float32)))
            w_norm = f32_from_bf16(bf16_from_f32(np.ones(h, dtype=np.float32)))
            w13_i8 = rng.integers(-50, 51, size=(2 * inter, h), dtype=np.int8)
            w13_sc = f32_from_bf16(bf16_from_f32(0.02 * np.ones(2 * inter, dtype=np.float32)))
            w2_i8 = rng.integers(-50, 51, size=(h, inter), dtype=np.int8)
            w2_sc = f32_from_bf16(bf16_from_f32(0.02 * np.ones(h, dtype=np.float32)))

            bx = arena.alloc((m, h), "bf16")
            bwn = arena.alloc((h,), "bf16")
            bn = arena.alloc((m, h), "bf16")
            bq1 = arena.alloc((m, h), "int8")
            bs1 = arena.alloc((m,), "fp32")
            bw13 = arena.alloc((2 * inter, h), "int8")
            bws13 = arena.alloc((2 * inter,), "bf16")
            bgu = arena.alloc((m, 2 * inter), "bf16")
            bact = arena.alloc((m, inter), "bf16")
            bq2 = arena.alloc((m, inter), "int8")
            bs2 = arena.alloc((m,), "fp32")
            bw2 = arena.alloc((h, inter), "int8")
            bws2 = arena.alloc((h,), "bf16")
            by = arena.alloc((m, h), "bf16")

            bx.copy_from_numpy(x0, stream=stream)
            bwn.copy_from_numpy(w_norm, stream=stream)
            bw13.copy_from_numpy(w13_i8, stream=stream)
            bws13.copy_from_numpy(w13_sc, stream=stream)
            bw2.copy_from_numpy(w2_i8, stream=stream)
            bws2.copy_from_numpy(w2_sc, stream=stream)

            def _run_ffn_block() -> None:
                ops.xengine_launch_rmsnorm_bf16(
                    bx.data_ptr(), bwn.data_ptr(), bn.data_ptr(), m, h, 1e-6, stream.ptr
                )
                ops.xengine_launch_dynamic_quant_i8(
                    bn.data_ptr(), bq1.data_ptr(), bs1.data_ptr(), m, h, stream.ptr
                )
                ops.xengine_launch_mix_w8a8_gemm(
                    bq1.data_ptr(),
                    bw13.data_ptr(),
                    bs1.data_ptr(),
                    bws13.data_ptr(),
                    ws_i32.data_ptr(),
                    bgu.data_ptr(),
                    m,
                    2 * inter,
                    h,
                    1,
                    1,
                    stream.ptr,
                )
                ops.xengine_launch_swiglu_limited_bf16(
                    bgu.data_ptr(), bact.data_ptr(), m, inter, 10.0, stream.ptr
                )
                ops.xengine_launch_dynamic_quant_i8(
                    bact.data_ptr(), bq2.data_ptr(), bs2.data_ptr(), m, inter, stream.ptr
                )
                ops.xengine_launch_mix_w8a8_gemm(
                    bq2.data_ptr(),
                    bw2.data_ptr(),
                    bs2.data_ptr(),
                    bws2.data_ptr(),
                    ws_i32.data_ptr(),
                    by.data_ptr(),
                    m,
                    h,
                    inter,
                    1,
                    1,
                    stream.ptr,
                )

            _run_ffn_block()
            stream.synchronize()
            eager_y = by.to_numpy(as_float32=True)
            by.zero_(stream=stream)
            stream.synchronize()

            with rt.capture_graph(stream) as graph:
                _run_ffn_block()
            graph.replay(stream)
            stream.synchronize()
            graph_y = by.to_numpy(as_float32=True)
            np.testing.assert_array_equal(graph_y, eager_y)
            graph.close()
            arena.close()


def test_thin_runtime_coexists_with_torch_npu_in_same_process() -> None:
    """Calling `probe_ascend_capabilities` + `AscendThinRuntime` before `torch_npu` must not break `torch_npu`."""
    if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD", "").strip() == "0":
        pytest.skip("torch_npu autoload explicitly disabled for zero-torch_npu run")
    caps, so_path = _get_live_aot_so_or_skip()
    if not caps.has_torch_npu:
        pytest.skip("torch_npu not installed in this environment")
    with AscendThinRuntime(0, ops_lib_path=so_path) as rt:
        assert rt.device_count() >= 1

    import torch
    import torch_npu

    assert torch_npu is not None
    torch.npu.set_device(0)
    t = torch.ones(16, dtype=torch.bfloat16, device="npu:0")
    assert float(t.sum().item()) == 16.0


def test_live_op_dispatch_probe_and_no_aclnn_toggle_on_npu() -> None:
    """Verify real `torch_npu` C++ schema probing + `set_ascend_no_aclnn_mode` cache refresh."""
    if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD", "").strip() == "0":
        pytest.skip("torch_npu autoload explicitly disabled for zero-torch_npu run")
    caps, _ = _get_live_aot_so_or_skip()
    if not caps.has_torch_npu:
        pytest.skip("torch_npu not installed in this environment")

    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    prev = ops.is_ascend_no_aclnn_mode()
    try:
        ops.set_ascend_no_aclnn_mode(False)
        d0 = ops.get_ascend_op_dispatch(refresh=True)
        assert d0.has_aot_ext is True
        assert d0.has_torch_npu is True
        assert d0.rmsnorm in ("aclnn", "ascendc")
        assert d0.dense_w8a8_gemm in ("aclnn", "ascendc")
        assert d0.dense_bf16_gemm == "aclnn"

        ops.set_ascend_no_aclnn_mode(True)
        d1 = ops.get_ascend_op_dispatch()
        assert d1.no_aclnn_forced is True
        assert d1.rmsnorm == "ascendc"
        assert d1.swiglu_limited == "ascendc"
        assert d1.dynamic_quant == "ascendc"
        assert d1.dense_bf16_gemm == "ascendc"
        assert d1.dense_w8a8_gemm == "ascendc"
        assert d1.rope_large == "ascendc"
        assert d1.nz_format_cast is False
        assert d1.mega_moe is False
    finally:
        ops.set_ascend_no_aclnn_mode(prev)


def test_detect_cann_version_and_aot_resolution_for_x86_ascend950pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CANN version detection and AOT lookup work on x86_64 Ascend950PR hosts."""
    from xengine_worker.kernels_ascend.aclrt_runtime import detect_cann_version

    cann_root = tmp_path / "cann"
    x86_dir = cann_root / "x86_64-linux"
    x86_dir.mkdir(parents=True)
    (x86_dir / "ascend_toolkit_install.info").write_text(
        "package_name=Ascend-cann-toolkit\nversion=9.2.1\narch=x86_64\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ASCEND_HOME_PATH", str(cann_root))
    assert detect_cann_version() == "9.2.1"

    prebuilt = tmp_path / "prebuilt"
    prebuilt.mkdir()
    so_950 = prebuilt / "libxengine_ascend_ops_Ascend950PR_957c_cann9.so"
    so_950.write_bytes(b"elf")
    resolved = resolve_aot_ops_library(
        soc_version="Ascend950PR_957c",
        cann_version="9.2.1",
        prebuilt_dir=prebuilt,
    )
    assert resolved == so_950
