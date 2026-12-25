# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit `(backend, model_type)` capability matrix and startup preflight diagnostics.

Implements Issue #106 P0-A:
- Publish a single code-level source of truth for verified `(model, backend, precision,
  parallelism, feature)` combinations.
- Explicitly reject unverified combinations instead of silently falling back to a wrong
  runner or crashing mid-load.
- Provide structured startup diagnostics (callable at worker boot and standalone via
  `python -m xengine_worker.capabilities --model-dir <path>`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from xengine_worker.env_config import WorkerRuntimeConfig


class UnsupportedCombinationError(RuntimeError):
    """Raised when a requested `(backend, model_type, parallelism, feature)` cell is unverified."""


@dataclass(frozen=True)
class BackendCapability:
    """Explicitly verified capability declaration for one `(backend, runner_class)` pair."""

    backend: str
    model_types: tuple[str, ...]
    runner_class: str
    hardware_target: str
    supported_precisions: tuple[str, ...]
    supported_world_sizes: tuple[int, ...]
    supported_pp_sizes: tuple[int, ...]
    supports_cuda_graph: bool
    supports_apc: bool
    supports_spec_methods: tuple[str, ...]
    supports_response_format: bool
    supports_tool_calling: bool
    requires_vllm: bool
    required_page_block_tokens: int | None = None
    supports_multimodal: tuple[str, ...] = ()
    verified_evidence: str = ""
    notes: str = ""


#: Verified Model x Backend x Precision x Feature support matrix (single source of truth).
CAPABILITY_MATRIX: tuple[BackendCapability, ...] = (
    BackendCapability(
        backend="sm120",
        model_types=("deepseek_v41",),
        runner_class="DeepSeekV41Sm120StepRunner",
        hardware_target="NVIDIA SM120 (RTX 6000D, CC 12.0)",
        supported_precisions=("fp8", "mxfp4", "bf16"),
        supported_world_sizes=(4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "dspark", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=128,
        supports_multimodal=("image",),
        verified_evidence="8x RTX 6000D zero-vLLM native SM120 runner (`flashinfer` MXFP8 + `b12x` MXFP4 + Triton + DSpark K=5)",
        notes="Standalone PyTorch/CUDA/FlashInfer/b12x/Triton SM120 runner with native CUDA-Graphed DSpark MTP+Markov drafting and zero vLLM runtime dependency.",
    ),
    BackendCapability(
        backend="sm120",
        model_types=("qwen3_5_moe_text", "qwen35_moe"),
        runner_class="Qwen35MoeStepRunner",
        hardware_target="NVIDIA SM120 (RTX 6000D, CC 12.0)",
        supported_precisions=("fp8", "bf16"),
        supported_world_sizes=(8,),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        verified_evidence="8x RTX 6000D TP8 (`docs/06`)",
        notes="Standalone PyTorch/CUDA TP=8 runner with zero vLLM runtime dependency.",
    ),
    BackendCapability(
        backend="sm120",
        model_types=("qwen3_5", "qwen3_5_text"),
        runner_class="Qwen35DenseSm120StepRunner",
        hardware_target="NVIDIA SM120 (RTX 5090 / RTX 6000D, CC 12.0)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        supports_multimodal=("image", "video"),
        verified_evidence="1x RTX 5090 TP1 (`MiMo-V2.6-Distill-Qwen-9B` BF16 hybrid GDN + gated GQA + Dense SwiGLU + Vision)",
        notes="Standalone SM120 Triton dense Qwen3.5 hybrid GDN (swish gate) + gated GQA + Dense SwiGLU + Qwen3.5-Vision runner.",
    ),
    BackendCapability(
        backend="sm120",
        model_types=("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"),
        runner_class="Qwen4StepRunner",
        hardware_target="NVIDIA SM120 (RTX 6000D / RTX 5090, CC 12.0)",
        supported_precisions=("bf16", "fp8", "nvfp4", "modelopt"),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        supports_multimodal=("image", "video"),
        verified_evidence="1x/2x/4x/8x SM120 RTX 6000D & RTX 5090 TP1/TP2/TP4/TP8 (`Qwen4-35B-A3B` BF16/FP8 & `Qwen3.8-Flash-Next` NVFP4 + MTP)",
        notes="Standalone PyTorch/CUDA/Triton TP=1/2/4/8 runner (4-stream HC + UVA/HBM PLE + BF16/FP8/NVFP4 MoE + expert host offload + QSA + GDN + MTP + APC).",
    ),
    BackendCapability(
        backend="sm120",
        model_types=("hy_v4_flash", "hy_v4_flash_text", "hy4_flash"),
        runner_class="Hy4FlashStepRunner",
        hardware_target="NVIDIA SM120 (RTX 6000D, CC 12.0)",
        supported_precisions=("fp8", "bf16"),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=False,
        supports_spec_methods=("none", "dfly2", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=128,
        verified_evidence="8x RTX 6000D TP8 (`Hy4-flash-FP8` Dual-Pool MLA + 4-stream iHC + UVA Engram)",
        notes="Standalone PyTorch/Triton TP=1..8 runner (4-stream iHC + Absorbed MLA + Clamped LatentMoE + UVA Engram offload); APC auto-disabled.",
    ),
    BackendCapability(
        backend="sail",
        model_types=("deepseek_v41",),
        runner_class="DeepSeekV41SailStepRunner",
        hardware_target="T-Head PPU-ZW810E (CC 8.0)",
        supported_precisions=("fp8", "bf16"),
        supported_world_sizes=(8,),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "dspark", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        supports_multimodal=("image",),
        verified_evidence="8x PPU-ZW810E TP8 (`docs/14`, `#106` SAIL E2E @ `06ecec0`)",
        notes="Standalone SAIL/Triton runner; optional vLLM import only for custom op registration.",
    ),
    BackendCapability(
        backend="sail",
        model_types=("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"),
        runner_class="Qwen4ExpSailStepRunner",
        hardware_target="T-Head PPU-ZW810E (CC 8.0)",
        supported_precisions=("fp8", "bf16"),
        supported_world_sizes=(2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        supports_multimodal=("image", "video"),
        verified_evidence="8x PPU-ZW810E TP2/TP4/TP8 (`docs/24`, APC + MTP-3 verified)",
        notes="TP=2/4/8 SAIL runner (Qwen3.8-Flash-Next & Qwen4-35B-A3B) with GDN + PLE recurrent checkpoint APC and MTP-3.",
    ),
    BackendCapability(
        backend="sail",
        model_types=("qwen3_5", "qwen3_5_text"),
        runner_class="Qwen35DenseSailStepRunner",
        hardware_target="T-Head PPU-ZW810E (CC 8.0)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        supports_multimodal=("image", "video"),
        verified_evidence="2x PPU-ZW810E TP2 (`StartLux-Decision-v1.1-27B-AutoThink` BF16 text + vision)",
        notes="Standalone SAIL/Triton dense Qwen3.5 hybrid GDN (swish gate) + gated GQA + Dense SwiGLU + Qwen3.5-Vision runner.",
    ),
    BackendCapability(
        backend="ascend",
        model_types=("deepseek_v41",),
        runner_class="DeepSeekV41AscendStepRunner",
        hardware_target="Huawei Ascend 910C (CANN 9.0, 64GB HBM)",
        supported_precisions=("bf16", "fp8", "mxfp4"),
        supported_world_sizes=(1, 2, 4, 8, 16),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "ngram", "dspark"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=128,
        supports_multimodal=("image",),
        verified_evidence="Ascend 910C CANN 9.0 (`torch_npu` + Ascend C + NPUGraph)",
        notes="Standalone torch_npu + Ascend C runner with HCCL AIV collectives and NPUGraph decode.",
    ),
    BackendCapability(
        backend="ascend",
        model_types=("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"),
        runner_class="Qwen4AscendStepRunner",
        hardware_target="Huawei Ascend 910C (CANN 9.3, 64GB HBM)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4, 8, 16),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        supports_multimodal=("image", "video"),
        verified_evidence="Ascend 910C CANN 9.3 (`Qwen4-35B-A3B` BF16 + Ascend C + NPUGraph + MTP-3)",
        notes="Standalone torch_npu + Ascend C runner (4-stream HC + PLE + GDN + QSA + 256/512-expert MoE + MTP + Hybrid APC).",
    ),
    BackendCapability(
        backend="dcu",
        model_types=("qwen3_5", "qwen3_5_text"),
        runner_class="Qwen35DenseDcuStepRunner",
        hardware_target="Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=False,
        supports_spec_methods=("none",),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        verified_evidence="2x BW1000_H DTK 26.04/26.10 (`Qwen3.5-0.8B` BF16 TP1/TP2 Wave64 GDN+GQA+SkinnyGEMV+HSW HIPGraph E2E, 24/24 parity)",
        notes="Standalone DTK/HIP Wave64 dense Qwen3.5 hybrid GDN + gated GQA + Dense SwiGLU runner; APC auto-disabled until GDN recurrent state restore is verified.",
    ),
    BackendCapability(
        backend="dcu",
        model_types=("qwen3_5_moe", "qwen3_5_moe_text", "qwen35_moe"),
        runner_class="Qwen35MoeDcuStepRunner",
        hardware_target="Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "ngram", "mtp"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        verified_evidence="8x/4x BW1000_H DTK 26.04/26.10 (`Qwen3.5-35B-A3B` BF16 Wave64 GDN+GQA+MMAC MoE+HSW HIPGraph)",
        notes="Standalone DTK/HIP Wave64 Qwen3.5 MoE runner (GDN + gated GQA + 256-expert Top-8 MMAC MoE + HSW P2P AllReduce & Top-2 Argmax).",
    ),
    BackendCapability(
        backend="dcu",
        model_types=("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"),
        runner_class="Qwen4DcuStepRunner",
        hardware_target="Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        verified_evidence="8x/4x BW1000_H DTK 26.10 (`Qwen4-35B-A3B` BF16 TP8/TP4 MMAC MoE + parallel QSA + HSW HIPGraph + bit-exact Hybrid APC + HIPGraph MTP-1/2/3)",
        notes="Standalone DTK/HIP Wave64 BF16 runner with piecewise HSW P2P collectives, Hybrid APC recurrent state save/restore (GDN/Conv/PLE/QSA-tail), and HIP-Graphed adaptive MTP-1/2/3.",
    ),
)


def render_support_matrix_markdown() -> str:
    """Render the canonical Markdown support matrix table from `CAPABILITY_MATRIX`."""
    header = (
        "| Backend | Hardware Target | `model_type` (`config.json`) | Runner | Precisions "
        "| World / PP | Page Block | CUDA Graph | APC | Spec Decode | Multimodal | `response_format` "
        "| Tool Calling | Requires `vllm` | Verified Evidence |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    rows = [header, sep]
    for cap in CAPABILITY_MATRIX:
        models = ", ".join(f"`{mt}`" for mt in cap.model_types)
        precs = ", ".join(f"`{p}`" for p in cap.supported_precisions)
        worlds = ",".join(str(w) for w in cap.supported_world_sizes)
        pps = ",".join(str(p) for p in cap.supported_pp_sizes)
        page_blk = (
            f"`{cap.required_page_block_tokens}`"
            if cap.required_page_block_tokens is not None
            else "runner-defined"
        )
        specs = ", ".join(f"`{s}`" for s in cap.supports_spec_methods)
        mm = ", ".join(f"`{m}`" for m in cap.supports_multimodal) if cap.supports_multimodal else "text-only"
        apc = "Yes" if cap.supports_apc else "No (auto-disabled)"
        rf = "Yes" if cap.supports_response_format else "No"
        tc = "Yes" if cap.supports_tool_calling else "No"
        cg = "Yes" if cap.supports_cuda_graph else "No"
        vllm_req = "**Yes**" if cap.requires_vllm else "**No**"
        evidence = cap.verified_evidence or "unverified"
        rows.append(
            f"| `{cap.backend}` | {cap.hardware_target} | {models} | `{cap.runner_class}` "
            f"| {precs} | `{worlds}` / `PP={pps}` | {page_blk} | {cg} | {apc} | {specs} "
            f"| {mm} | {rf} | {tc} | {vllm_req} | {evidence} |"
        )
    return "\n".join(rows)


def supported_model_backends_map() -> dict[tuple[str, str], str]:
    """Build `(backend, model_type) -> runner_class` lookup table from `CAPABILITY_MATRIX`."""
    mapping: dict[tuple[str, str], str] = {}
    for cap in CAPABILITY_MATRIX:
        for mt in cap.model_types:
            mapping[(cap.backend, mt)] = cap.runner_class
    return mapping


def lookup_capability(backend: str, model_type: str) -> BackendCapability:
    """Resolve one verified `BackendCapability` or raise `UnsupportedCombinationError`."""
    for cap in CAPABILITY_MATRIX:
        if cap.backend == backend and model_type in cap.model_types:
            return cap
    supported_for_backend = sorted(
        mt for cap in CAPABILITY_MATRIX if cap.backend == backend for mt in cap.model_types
    )
    all_pairs = sorted(
        f"({cap.backend}, {mt})" for cap in CAPABILITY_MATRIX for mt in cap.model_types
    )
    raise UnsupportedCombinationError(
        f"{backend.upper()} backend does not support model_type={model_type!r} "
        f"(unsupported (backend={backend!r}, model_type={model_type!r}); "
        f"supported on {backend!r}: {supported_for_backend}; "
        f"all verified combinations: {', '.join(all_pairs)})"
    )


def inspect_model_config(model_dir: Path) -> dict[str, Any]:
    """Read key metadata fields from `<model_dir>/config.json` without loading weights."""
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"model config.json not found at {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    text_cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else {}
    model_type = str(raw.get("model_type") or text_cfg.get("model_type") or "").strip()
    quant_cfg = raw.get("quantization_config") or text_cfg.get("quantization_config")
    if isinstance(quant_cfg, dict):
        precision = str(
            quant_cfg.get("quant_method") or quant_cfg.get("format") or "quantized"
        ).lower()
    else:
        precision = str(
            raw.get("torch_dtype")
            or raw.get("dtype")
            or text_cfg.get("torch_dtype")
            or text_cfg.get("dtype")
            or "bf16"
        ).lower()
    if precision in ("bfloat16", "bf16"):
        precision = "bf16"
    elif precision in ("float16", "fp16"):
        precision = "fp16"
    elif "mxfp4" in precision:
        precision = "mxfp4"
    elif "fp8" in precision:
        precision = "fp8"
    return {
        "model_type": model_type,
        "architectures": raw.get("architectures") or [],
        "precision": precision,
        "num_hidden_layers": raw.get("num_hidden_layers") or text_cfg.get("num_hidden_layers"),
        "vocab_size": raw.get("vocab_size") or text_cfg.get("vocab_size"),
        "has_tokenizer_json": (
            (model_dir / "tokenizer.json").is_file()
            or (model_dir / "tokenizer-compat" / "tokenizer.json").is_file()
        ),
    }


@dataclass(frozen=True)
class StartupDiagnostics:
    """Structured preflight report emitted before loading GPU weights."""

    backend: str
    model_type: str
    runner_class: str | None
    precision: str
    world_size: int
    pp_size: int
    tp_size: int
    spec_method: str
    device_capability: tuple[int, int] | None
    num_kv_pages: int | None
    max_pages_per_seq: int | None
    page_block_tokens: int | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ok"] = self.ok
        return payload

    def format_report(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [
            f"[xengine-preflight] status={status} backend={self.backend} "
            f"model_type={self.model_type!r} runner={self.runner_class or 'NONE'} "
            f"precision={self.precision} topology=PP{self.pp_size}xTP{self.tp_size} "
            f"(world_size={self.world_size}) spec={self.spec_method} "
            "vllm=not-required"
        ]
        if self.device_capability is not None:
            lines.append(
                f"[xengine-preflight] device_capability=sm_{self.device_capability[0]}{self.device_capability[1]}"
            )
        if (
            self.num_kv_pages is not None
            and self.max_pages_per_seq is not None
            and self.page_block_tokens is not None
        ):
            max_ctx = self.max_pages_per_seq * self.page_block_tokens
            total_kv_toks = self.num_kv_pages * self.page_block_tokens
            lines.append(
                f"[xengine-preflight] kv_geometry: num_kv_pages={self.num_kv_pages} "
                f"({total_kv_toks} tokens), max_pages_per_seq={self.max_pages_per_seq} "
                f"(max_ctx={max_ctx} tokens, block={self.page_block_tokens})"
            )
        for warn in self.warnings:
            lines.append(f"[xengine-preflight] WARNING: {warn}")
        for err in self.errors:
            lines.append(f"[xengine-preflight] ERROR: {err}")
        return "\n".join(lines)


def run_startup_diagnostics(
    *,
    model_dir: Path | None = None,
    model_type: str | None = None,
    precision: str | None = None,
    backend: str | None = None,
    runtime_config: WorkerRuntimeConfig | None = None,
    world_size: int = 8,
    pp_size: int = 1,
    spec_method: str = "none",
    device_capability: tuple[int, int] | None = None,
    num_kv_pages: int | None = None,
    max_pages_per_seq: int | None = None,
    page_block_tokens: int | None = None,
) -> StartupDiagnostics:
    """Validate `(backend, model_type, precision, topology, spec)` before weight load."""
    errors: list[str] = []
    warnings: list[str] = []

    resolved_model_type = (model_type or "").strip()
    resolved_precision = (precision or "unknown").strip().lower()
    if model_dir is not None:
        try:
            meta = inspect_model_config(model_dir)
            if not resolved_model_type:
                resolved_model_type = meta["model_type"]
            if resolved_precision == "unknown":
                resolved_precision = meta["precision"]
            if not meta["has_tokenizer_json"]:
                warnings.append(
                    f"tokenizer.json not found in {model_dir}; HTTP serving requires tokenizer.json"
                )
        except Exception as exc:
            errors.append(f"failed to inspect model_dir={model_dir}: {exc}")

    if backend is not None and backend != "auto":
        if backend == "npu":
            resolved_backend = "ascend"
        elif backend in ("bw1000", "hip"):
            resolved_backend = "dcu"
        else:
            resolved_backend = backend
    elif runtime_config is not None:
        resolved_backend = runtime_config.resolve_backend(device_capability)
    elif device_capability == (8, 0):
        resolved_backend = "sail"
    else:
        resolved_backend = "sm120"

    runner_class: str | None = None
    cap: BackendCapability | None = None
    if not resolved_model_type:
        errors.append("model_type could not be determined from config.json or arguments")
    else:
        try:
            cap = lookup_capability(resolved_backend, resolved_model_type)
            runner_class = cap.runner_class
        except UnsupportedCombinationError as exc:
            errors.append(str(exc))

    if pp_size <= 0 or world_size <= 0 or world_size % pp_size != 0:
        errors.append(
            f"invalid parallelism topology: world_size={world_size} must be positive and divisible by pp_size={pp_size}"
        )
        tp_size = max(world_size, 1)
    else:
        tp_size = world_size // pp_size

    norm_spec = (spec_method or "none").strip().lower()
    if cap is not None:
        if world_size not in cap.supported_world_sizes:
            errors.append(
                f"world_size={world_size} is not verified for ({cap.backend}, {resolved_model_type}); "
                f"supported world_sizes={cap.supported_world_sizes}"
            )
        if pp_size not in cap.supported_pp_sizes:
            errors.append(
                f"pp_size={pp_size} is not verified for ({cap.backend}, {resolved_model_type}); "
                f"supported pp_sizes={cap.supported_pp_sizes}"
            )
        if norm_spec not in cap.supports_spec_methods:
            errors.append(
                f"spec_method={norm_spec!r} is not supported for ({cap.backend}, {resolved_model_type}); "
                f"supported={cap.supports_spec_methods}"
            )
        if (
            page_block_tokens is not None
            and cap.required_page_block_tokens is not None
            and page_block_tokens != cap.required_page_block_tokens
        ):
            errors.append(
                f"page_block_tokens={page_block_tokens} is not supported for "
                f"({cap.backend}, {resolved_model_type}); "
                f"{cap.runner_class} requires page_block_tokens={cap.required_page_block_tokens}"
            )
        if (
            resolved_precision != "unknown"
            and resolved_precision not in cap.supported_precisions
        ):
            warnings.append(
                f"precision={resolved_precision!r} is outside verified set {cap.supported_precisions} "
                f"for ({cap.backend}, {resolved_model_type})"
            )
        if device_capability is not None:
            if cap.backend == "sm120" and device_capability[0] < 12:
                warnings.append(
                    f"sm120 backend expects CC >= 12.0, detected sm_{device_capability[0]}{device_capability[1]}"
                )
            elif cap.backend == "sail" and device_capability != (8, 0):
                warnings.append(
                    f"sail backend targets PPU-ZW810E (CC 8.0), detected sm_{device_capability[0]}{device_capability[1]}"
                )

    return StartupDiagnostics(
        backend=resolved_backend,
        model_type=resolved_model_type,
        runner_class=runner_class,
        precision=resolved_precision,
        world_size=world_size,
        pp_size=pp_size,
        tp_size=tp_size,
        spec_method=norm_spec,
        device_capability=device_capability,
        num_kv_pages=num_kv_pages,
        max_pages_per_seq=max_pages_per_seq,
        page_block_tokens=page_block_tokens,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run xengine startup preflight diagnostics and print capability checks."
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Path to HF model directory")
    parser.add_argument("--model-type", type=str, default=None, help="Explicit model_type override")
    parser.add_argument(
        "--backend",
        choices=("auto", "sm120", "sail", "ascend", "dcu"),
        default="auto",
        help="Target backend (default: auto)",
    )
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--pp-size", type=int, default=1)
    parser.add_argument("--spec-method", type=str, default="none")
    parser.add_argument("--page-block-tokens", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument(
        "--render-markdown",
        action="store_true",
        help="Print the canonical Markdown support matrix table and exit 0",
    )
    args = parser.parse_args(argv)

    if args.render_markdown:
        print(render_support_matrix_markdown())
        return 0

    diag = run_startup_diagnostics(
        model_dir=args.model_dir,
        model_type=args.model_type,
        backend=args.backend,
        world_size=args.world_size,
        pp_size=args.pp_size,
        spec_method=args.spec_method,
        page_block_tokens=args.page_block_tokens,
    )
    if args.json:
        print(json.dumps(diag.to_dict(), indent=2))
    else:
        print(diag.format_report())
    return 0 if diag.ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
