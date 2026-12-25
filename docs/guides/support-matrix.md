# Support Matrix, Dependency Boundary & Startup Diagnostics

This document defines the verified **Model × Backend × Precision × Parallelism × Feature**
support matrix for `xengine`, its vLLM compatibility boundary, and third-party license
considerations (Issue `#106` P0-A).

The single code-level source of truth lives in
[`worker/xengine_worker/capabilities.py`](../../worker/xengine_worker/capabilities.py). Unverified
combinations are explicitly rejected at startup rather than silently falling back.

---

## 1. Verified Support Matrix

<!-- BEGIN GENERATED SUPPORT MATRIX -->
| Backend | Hardware Target | `model_type` (`config.json`) | Runner | Precisions | World / PP | Page Block | CUDA Graph | APC | Spec Decode | Multimodal | `response_format` | Tool Calling | Requires `vllm` | Verified Evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `sm120` | NVIDIA SM120 (RTX 6000D, CC 12.0) | `deepseek_v41` | `DeepSeekV41Sm120StepRunner` | `fp8`, `mxfp4`, `bf16` | `4,8` / `PP=1` | `128` | Yes | Yes | `none`, `dspark`, `ngram` | `image` | Yes | Yes | **No** | 8x RTX 6000D zero-vLLM native SM120 runner (`flashinfer` MXFP8 + `b12x` MXFP4 + Triton + DSpark K=5) |
| `sm120` | NVIDIA SM120 (RTX 6000D, CC 12.0) | `qwen3_5_moe_text`, `qwen35_moe` | `Qwen35MoeStepRunner` | `fp8`, `bf16` | `8` / `PP=1` | `16` | Yes | Yes | `none`, `mtp`, `ngram` | text-only | Yes | Yes | **No** | 8x RTX 6000D TP8 (`docs/06`) |
| `sm120` | NVIDIA SM120 (RTX 5090 / RTX 6000D, CC 12.0) | `qwen3_5`, `qwen3_5_text` | `Qwen35DenseSm120StepRunner` | `bf16` | `1,2,4` / `PP=1` | `16` | Yes | Yes | `none`, `ngram` | `image`, `video` | Yes | Yes | **No** | 1x RTX 5090 TP1 (`MiMo-V2.6-Distill-Qwen-9B` BF16 hybrid GDN + gated GQA + Dense SwiGLU + Vision) |
| `sm120` | NVIDIA SM120 (RTX 6000D / RTX 5090, CC 12.0) | `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4_exp_text` | `Qwen4StepRunner` | `bf16`, `fp8`, `nvfp4`, `modelopt` | `1,2,4,8` / `PP=1` | `16` | Yes | Yes | `none`, `mtp`, `ngram` | `image`, `video` | Yes | Yes | **No** | 1x/2x/4x/8x SM120 RTX 6000D & RTX 5090 TP1/TP2/TP4/TP8 (`Qwen4-35B-A3B` BF16/FP8 & `Qwen3.8-Flash-Next` NVFP4 + MTP) |
| `sm120` | NVIDIA SM120 (RTX 6000D, CC 12.0) | `hy_v4_flash`, `hy_v4_flash_text`, `hy4_flash` | `Hy4FlashStepRunner` | `fp8`, `bf16` | `1,2,4,8` / `PP=1` | `128` | Yes | No (auto-disabled) | `none`, `dfly2`, `ngram` | text-only | Yes | Yes | **No** | 8x RTX 6000D TP8 (`Hy4-flash-FP8` Dual-Pool MLA + 4-stream iHC + UVA Engram) |
| `sail` | T-Head PPU-ZW810E (CC 8.0) | `deepseek_v41` | `DeepSeekV41SailStepRunner` | `fp8`, `bf16` | `8` / `PP=1` | runner-defined | Yes | Yes | `none`, `dspark`, `ngram` | `image` | Yes | Yes | **No** | 8x PPU-ZW810E TP8 (`docs/14`, `#106` SAIL E2E @ `06ecec0`) |
| `sail` | T-Head PPU-ZW810E (CC 8.0) | `qwen4_exp`, `qwen4_exp_text`, `qwen4_moe`, `qwen4_moe_text` | `Qwen4ExpSailStepRunner` | `fp8`, `bf16` | `2,4,8` / `PP=1` | runner-defined | Yes | Yes | `none`, `mtp` | `image`, `video` | Yes | Yes | **No** | 8x PPU-ZW810E TP2/TP4/TP8 (`docs/24`, APC + MTP-3 verified) |
| `sail` | T-Head PPU-ZW810E (CC 8.0) | `qwen3_5`, `qwen3_5_text` | `Qwen35DenseSailStepRunner` | `bf16` | `1,2,4` / `PP=1` | `16` | Yes | Yes | `none`, `ngram` | `image`, `video` | Yes | Yes | **No** | 2x PPU-ZW810E TP2 (`StartLux-Decision-v1.1-27B-AutoThink` BF16 text + vision) |
| `ascend` | Huawei Ascend 910C (CANN 9.0, 64GB HBM) | `deepseek_v41` | `DeepSeekV41AscendStepRunner` | `bf16`, `fp8`, `mxfp4` | `1,2,4,8,16` / `PP=1` | `128` | Yes | Yes | `none`, `ngram`, `dspark` | `image` | Yes | Yes | **No** | Ascend 910C CANN 9.0 (`torch_npu` + Ascend C + NPUGraph) |
| `ascend` | Huawei Ascend 910C (CANN 9.3, 64GB HBM) | `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4_exp_text` | `Qwen4AscendStepRunner` | `bf16` | `1,2,4,8,16` / `PP=1` | `16` | Yes | Yes | `none`, `mtp`, `ngram` | `image`, `video` | Yes | Yes | **No** | Ascend 910C CANN 9.3 (`Qwen4-35B-A3B` BF16 + Ascend C + NPUGraph + MTP-3) |
| `dcu` | Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM) | `qwen3_5`, `qwen3_5_text` | `Qwen35DenseDcuStepRunner` | `bf16` | `1,2,4,8` / `PP=1` | `16` | Yes | No (auto-disabled) | `none` | text-only | Yes | Yes | **No** | 2x BW1000_H DTK 26.04/26.10 (`Qwen3.5-0.8B` BF16 TP1/TP2 Wave64 GDN+GQA+SkinnyGEMV+HSW HIPGraph E2E, 24/24 parity) |
| `dcu` | Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM) | `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen35_moe` | `Qwen35MoeDcuStepRunner` | `bf16` | `1,2,4,8` / `PP=1` | `16` | Yes | Yes | `none`, `ngram`, `mtp` | text-only | Yes | Yes | **No** | 8x/4x BW1000_H DTK 26.04/26.10 (`Qwen3.5-35B-A3B` BF16 Wave64 GDN+GQA+MMAC MoE+HSW HIPGraph) |
| `dcu` | Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM) | `qwen4_moe`, `qwen4_moe_text`, `qwen4_exp`, `qwen4_exp_text` | `Qwen4DcuStepRunner` | `bf16` | `1,2,4,8` / `PP=1` | `16` | Yes | Yes | `none`, `mtp` | text-only | Yes | Yes | **No** | 8x/4x BW1000_H DTK 26.10 (`Qwen4-35B-A3B` BF16 TP8/TP4 MMAC MoE + parallel QSA + HSW HIPGraph + bit-exact Hybrid APC + HIPGraph MTP-1/2/3) |
<!-- END GENERATED SUPPORT MATRIX -->

> Regenerate this table from the single source of truth via:
> `PYTHONPATH=worker python3 -m xengine_worker.capabilities --render-markdown`

### Explicit Feature & Combination Boundaries
- `response_format` (`json_object` / `json_schema`) cannot be combined with active `tools` (`tool_choice != "none"`); the HTTP server returns `400 invalid_parameter`.
- `response_format` (`json_object` / `json_schema`) disables `STEP_FLAG_DEVICE_TOKENS` overlap and speculative drafting on constrained steps so every sampled token respects the active vocabulary bitmask.
- Any `model_type`, `world_size`, `pp_size`, or `spec_method` outside the table above is rejected before weight loading with `UnsupportedCombinationError`.

---

## 2. Startup Preflight Diagnostics

Every worker launch runs `run_startup_diagnostics(...)` before loading weights and prints a
single structured summary on rank 0 (`[xengine-preflight]`). You can also run it offline before
deployment without a GPU:

```bash
python -m xengine_worker.capabilities \
  --model-dir /path/to/checkpoint \
  --backend sm120 \
  --world-size 8 \
  --pp-size 1 \
  --spec-method dspark
```

Pass `--json` for machine-readable output. The command exits `0` when all checks pass and `1`
when an unsupported combination or missing required runtime dependency is detected.

---

## 3. vLLM Compatibility & Dependency Boundary

- **Zero `vllm` runtime dependency**: Both the Rust control plane (`xe-wire`, `xe-shm`,
  `xe-kv`, `xe-scheduler`, `xe-tokenizer`, `xe-server`) and the entire Python `xengine_worker`
  package (`DeepSeekV41Sm120StepRunner`, `Qwen35MoeStepRunner`, `Qwen4StepRunner`,
  `Hy4FlashStepRunner`, `DeepSeekV41SailStepRunner`, `Qwen4ExpSailStepRunner`,
  `DeepSeekV41AscendStepRunner`, `Qwen4AscendStepRunner`) have **zero** `vllm`
  imports (`requires_vllm=False`).
- **Global zero-`vllm` AST ratchet**: `worker/tests/test_hotpath_ast_guards.py`
  (`test_zero_vllm_imports_across_entire_worker_package`) statically forbids any `vllm`
  import anywhere in `worker/xengine_worker/`.

---

## 4. Third-Party Code & Redistribution License Note

`xengine` itself is licensed under **MIT** (`LICENSE`). Reproducible container images and
offline deployments typically bundle third-party dependencies with their own licenses and
redistribution terms, including:
- **PyTorch / FlashInfer / Triton / HuggingFace `tokenizers`** (`BSD-3-Clause` / `Apache-2.0` / `MIT`)
- **Vendor CUDA / SAIL runtime libraries** (governed by NVIDIA / T-Head EULAs)

Checksum/hash verification ensures reproducibility but **does not replace license review**
before redistributing container images or model overlays outside your organization.
