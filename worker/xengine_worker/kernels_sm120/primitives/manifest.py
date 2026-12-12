# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Pure-data AST manifest of SM120 shared operator primitives (`PrimitiveAlgebraId`).

Parsed statically by Evolith's `verify_xengine_primitive_handshake()` without importing
CUDA/Triton so coordinator preflight checks run in `<5ms` on CPU-only hosts and fail-stop
immediately if any Ring-0 mathematical specification SHA-256 drifts across repositories.
"""

from __future__ import annotations

REGISTERED_PRIMITIVES: dict[str, dict[str, str]] = {
    "gemm.fp8_e4m3_block128.bf16_out": {
        "ring0_math_sha256": "b358c20640048d6f9fc3deac5db68976f2459eb7cb5449adccaa6e66b517183b",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.fp8_block128_gemm:fp8_block128_linear",
    },
    "gemm.grouped_moe_fp8_e4m3_block128.bf16_out": {
        "ring0_math_sha256": "6cc27b4cc4e230adb079a1bb346f7e610eb913a9ff6651e69d08de229e031ba8",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.fp8_block128_gemm:grouped_moe_fp8_block128_gemv",
    },
    "norm.rmsnorm_gemma_unit_offset": {
        "ring0_math_sha256": "1a3be5f7af86149f8136247d767ad56fe2ed54ce62e5ba0615162902c14a97ba",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.rmsnorm:rmsnorm_gemma_unit_offset",
    },
    "norm.rmsnorm_t5_bf16_mul": {
        "ring0_math_sha256": "5b3c85b8e9dc383b12f29acdfc7869cce46a5d9ed5a4f9f3a8595adf494e0d08",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.rmsnorm:rmsnorm_t5_bf16_mul",
    },
    "norm.rmsnorm_mxfp8_group32": {
        "ring0_math_sha256": "deb100ec405c663ab9afca1838b9691de763a2ded735597fa950ab12d0beb934",
        "entrypoint": "xengine_worker.kernels_sm120.norm_quant:rmsnorm_quantize_mxfp8_group32",
    },
    "rope.interleaved_fp32_pairs": {
        "ring0_math_sha256": "b7e815d444cc7446e6d690d39c3be48436f0860edb9afd44367369ea51056b3a",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.rope:apply_interleaved_rope_inplace",
    },
    "rope.neox_half_rotary_fp32": {
        "ring0_math_sha256": "8665bf4ed3823e95af64b142a247238ec2a0292b1080c91c50f32dae8362c7ac",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.rope:apply_neox_rope_inplace",
    },
    "attn.mla_absorbed_latent": {
        "ring0_math_sha256": "0069f05e8dfed267370eab5a52cc1ef860cadc79980173ec6597615b580d47d6",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.mla_absorbed:paged_mla_absorbed_decode",
    },
    "attn.mla_absorbed_gated_sink": {
        "ring0_math_sha256": "41210f40b92bd7a83692691c178762229760916da04ca3253727b11efda67062",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.mla_absorbed:paged_mla_absorbed_decode",
    },
    "hc4.widen_streams_4x": {
        "ring0_math_sha256": "f65ac27d32db6a0b615194d710d18b8607db1ad51e3f919821976f0a79c01fbb",
        "entrypoint": "xengine_worker.kernels_sm120.primitives.stream_widen:widen_streams_4x",
    },
    "hc4.mhc_sinkhorn": {
        "ring0_math_sha256": "35c61dedbda54ed23ec8ea08e92bca99b9ff8f74fe241de7c915b9d656ce5e05",
        "entrypoint": "xengine_worker.kernels_sm120.dsv41_native_ops:mhc_mixes_sinkhorn_sm120",
    },
    "hc4.qwen_lowrank_gated": {
        "ring0_math_sha256": "3d48f3dc43ab12e66382a74919ef17293d40efc464e84b3bea82c9e477357d41",
        "entrypoint": "xengine_worker.kernels_sm120.qwen4_ops:hc_mix_from_normed",
    },
    "hc4.ihc_sigmoid": {
        "ring0_math_sha256": "6d657ed4cc738a67e71b448e9ee5c8a6fd6dd8cf7d709681e24ef8ceda2ef92b",
        "entrypoint": "xengine_worker.kernels_sm120.hy4_ops:hy4_ihc_prologue",
    },
}
