# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU & SM120 GPU tests for xengine's SM120 NVFP4 fused preprocess & MLA rope prefetch."""

from __future__ import annotations

import ast
from pathlib import Path
import tarfile

import pytest

from xengine_worker.env_config import WorkerRuntimeConfig
from evokernels.sm120.mla_prefill_patch import (
    _PATCH_VERSION,
    transform_prefill_mg_source,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
OVERLAY_ARCHIVE = (
    REPO_ROOT / "worker" / "third_party" / "flashinfer_sm120_overlay_d0cbb476.tar.xz"
)


def test_mla_prefill_mg_source_transform_against_bundled_overlay() -> None:
    """Verify the 3-hunk DSV4 `kv_rope` prefetch transform parses cleanly against the real overlay."""
    assert OVERLAY_ARCHIVE.is_file(), f"Missing bundled overlay: {OVERLAY_ARCHIVE}"
    with tarfile.open(OVERLAY_ARCHIVE, mode="r:xz") as tf:
        member = tf.getmember(
            "flashinfer/experimental/b12x/attention/_shared/mla/prefill_mg.py"
        )
        extracted = tf.extractfile(member)
        assert extracted is not None
        raw_src = extracted.read().decode("utf-8")

    patched = transform_prefill_mg_source(raw_src)
    assert patched is not None
    assert _PATCH_VERSION in patched
    assert "kv_rope_regs = prefetch_kv_rope_regs_dsv4(" in patched
    assert "s2_qk_rope_shared_prefetched_mg_dsv4(" in patched
    assert "s2_qk_rope_global_mg_dsv4(" not in patched.split("class UnifiedPrefillMGKernel:", 1)[1]
    # Idempotence & valid Python syntax
    assert transform_prefill_mg_source(patched) == patched
    ast.parse(patched, filename="prefill_mg_patched.py")

    cfg = WorkerRuntimeConfig.from_env({"XENGINE_ENABLE_SM120_MLA_ROPE_PREFETCH": "0"})
    assert cfg.enable_sm120_mla_rope_prefetch is False
    assert cfg.sm120.enable_sm120_mla_rope_prefetch is False


def test_nvfp4_attn_preprocess_cpu_validation() -> None:
    torch = pytest.importorskip("torch")
    from evokernels.sm120.nvfp4_attn_preprocess import validate_nvfp4_qkv_inputs

    q = torch.randn((1, 4, 128, 128), dtype=torch.bfloat16)
    k = torch.randn((1, 2, 128, 128), dtype=torch.bfloat16)
    v = torch.randn_like(k)
    with pytest.raises(ValueError, match="CUDA tensor"):
        validate_nvfp4_qkv_inputs(q, k, v)


@pytest.mark.parametrize("per_block_mean", [True, False])
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16"])
def test_nvfp4_attn_preprocess_sm120_gpu_parity(
    per_block_mean: bool, dtype_name: str
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120 CUDA GPU")

    import torch.nn.functional as F

    from evokernels.sm120.nvfp4_attn_preprocess import (
        legacy_reference_quantize_qkv_sm120,
        quantize_nvfp4_qkv_sm120,
    )

    dtype = getattr(torch, dtype_name)
    torch.manual_seed(20261129)
    q = torch.randn((2, 8, 193, 128), device="cuda", dtype=dtype)
    k = torch.randn((2, 2, 321, 128), device="cuda", dtype=dtype)
    v = torch.randn_like(k)

    fused = quantize_nvfp4_qkv_sm120(q, k, v, per_block_mean=per_block_mean)
    ref = legacy_reference_quantize_qkv_sm120(q, k, v, per_block_mean=per_block_mean)
    torch.cuda.synchronize()

    # k_fp4, v_fp4_t, k_scale, v_scale_t are bit-exact
    torch.testing.assert_close(fused[1], ref[1], rtol=0, atol=0)
    torch.testing.assert_close(fused[2], ref[2], rtol=0, atol=0)
    torch.testing.assert_close(fused[4], ref[4], rtol=0, atol=0)
    torch.testing.assert_close(fused[5], ref[5], rtol=0, atol=0)
    assert (
        F.cosine_similarity(fused[6].reshape(1, -1), ref[6].reshape(1, -1)).item()
        >= 0.99999
    )
    torch.testing.assert_close(fused[6], ref[6], rtol=1e-4, atol=1e-3)
