# 28 — Hygon DCU `BW1000_H` (`gfx936`, DTK 26.10) Silicon Bring-Up & Kernel Optimization Report

This document records the measured silicon characterization, custom HIP C++ kernel optimizations, real end-to-end `Qwen3.5-0.8B` and `Qwen4-35B-A3B` serving benchmarks, and explicit capability boundaries for the isolated `xengine` `dcu` backend (`worker/xengine_worker/kernels_dcu/`, `worker/xengine_worker/dcu_config.py`, `Qwen35DenseDcuStepRunner`, `Qwen4DcuStepRunner`).

---

## 1. Verified Silicon Telemetry (`8 × BW1000_H`, `gfx936`)

Measured directly on an 8-card Hygon DCU `BW1000_H` node (`DTK-26.10-release`, `dcc 26.04.0-0`, `rock-kernel 6.4.x`, dual-socket `AMD EPYC 9K84`, 2 NUMA nodes):

| Property | Measured Value |
|---|---|
| Device / PCIe ID | `BW1000_H` (`C-3000 IC Design Co., Ltd.`, `0x1d94:0x6320`, SSID `0x631a`) |
| Target ISA | `gfx936:sramecc+:xnack-` |
| Compute Units / Wavefront | `80 CUs`, `4 SIMDs/CU`, `Wave64`, `maxThreadsPerMP = 2560` (`40 waves/CU`) |
| On-Chip Memory | `32 KiB L1/CU`, `64 KiB LDS/block`, `8 MiB L2`, `196,608` regs/block |
| HBM Capacity & Bus | `65,520 MiB` (`63.98 GiB`) / card (`512 GiB` total), `4096-bit @ 1800 MHz` |
| Streaming HBM Copy (`512 MiB vec4`) | **`1,106.2 GB/s`** |
| Clocks / Power Cap | `SCLK 1600 MHz`, `MCLK 1800 MHz`, `PwrCap 800 W` |
| Interconnect | 8-card full-mesh `HSW` (`1 hop`, `canAccessPeer = 1` across NUMA0/1, `175.5 GB/s` uni `hipMemcpyPeer`) |
| `hipGraph` Launch Overhead (`100` kernels) | **`1.65 µs/kernel`** vs `2.49 µs/kernel` eager (`1.51×` reduction) |
| Host Managed Memory | `directManagedMemAccessFromHost = 0` |

---

## 2. Measured Compute & Memory Ceilings vs Custom `xengine` Kernels

### 2.1 Dense Matrix Core (`hipblasLt`, `4096 × 4096 × 4096`)

| Dtype | Latency | Throughput | Notes |
|---|---|---|---|
| **BF16** | `0.456 ms` | **`301.59 TFLOPS`** | Primary high-throughput compute dtype on `gfx936` |
| FP16 | `1.218 ms` | `112.83 TFLOPS` | `2.67×` slower than BF16 on default heuristic |
| INT8 | `2.684 ms` | `51.21 TFLOPS` | `5.89×` slower than BF16 |
| **FP8 (`E4M3` / `E4M3_FNUZ`)** | — | **UNSUPPORTED** | `hipblasLtMatmulAlgoGetHeuristic` returns `HIPBLAS_STATUS_NOT_SUPPORTED` |

### 2.2 Decode Skinny GEMV (`N=5120, K=5120`) vs `hipblasLt`

`hipblasLt` hits a flat **`150.30 µs`** floor (`348.8 GB/s` effective weight bandwidth — only 31.5% of HBM bandwidth) across `M = 1..64`. Replacing decode `M <= 8` linear layers with `xengine`'s custom Wave64 `uint4` skinny GEMV + 1 KiB LDS LUT weight dequantization (`kernels_dcu/csrc/dcu_skinny_gemv_kernels.hip`):

| Kernel (`N=5120, K=5120`) | `M=1` | `M=4` | `M=8` | `M=16` | Speedup @ `M=1` vs `hipblasLt` | Parity vs FP64 |
|---|---|---|---|---|---|---|
| `hipblasLt` BF16 baseline | `150.30 µs` (`348.8 GB/s`) | `150.30 µs` | `150.30 µs` | **`150.30 µs`** | `1.00×` | ref |
| `xengine` Wave64 BF16 skinny | **`44.86 µs` (`1,168.6 GB/s`)** | **`70.30 µs`** | **`115.34 µs`** | `228.52 µs` | **`3.35×`** | `max_err = 0.0001` |
| `xengine` FP8-b128 (branchy decode) | `48.91 µs` (`1,072.0 GB/s` eff) | `80.57 µs` | `133.79 µs` | `336.04 µs` | `3.07×` | exact |
| **`xengine` FP8-b128 (1 KiB LDS LUT)** | **`27.04 µs` (`1,939.2 GB/s` eff)** | **`69.72 µs`** | `128.08 µs` | — | **`5.56×`** | exact (`640.0/640.0`) |
| **`xengine` MXFP4-b32 (LDS LUT)** | **`41.95 µs` (`1,249.9 GB/s` eff)** | — | — | — | **`3.58×`** | exact (`640.0/640.0`) |

- **Crossover policy (`dcu_config.py`)**: `skinny_gemv_max_m = 8`. For `M > 8` (prefill / large decode batches), FP8 weights run through `xengine_dcu_dequant_fp8_b128_to_bf16` (`74.17 µs` for `5120×5120`) and dispatch to `hipblasLt` BF16 Matrix Core (`301.6 TFLOPS`).

### 2.3 Synchronized 8-Card `HSW` P2P AllReduce (`H=5120 BF16`) vs `RCCL`

Using `hipExtMallocWithFlags(..., hipDeviceMallocFinegrained)` staging + barrier flags (`kernels_dcu/csrc/hsw_allreduce_kernels.hip`), `hipGraph`-capturable with zero host synchronization:

| Batch (`H=5120 BF16`) | `RCCL` Baseline | `xengine` 1-Shot HSW | `xengine` 2-Shot HSW | Best `xengine` vs `RCCL` | Parity (All 8 Ranks) |
|---|---|---|---|---|---|
| `M=1` (`10 KiB`) | `86.68 µs` | **`22.75 µs`** | `29.49 µs` | **`3.81×`** | exact (`9.000`) |
| `M=4` (`40 KiB`) | `87.03 µs` | **`32.06 µs`** | `34.76 µs` | **`2.71×`** | exact (`9.000`) |
| `M=16` (`160 KiB`) | `69.12 µs` | `43.59 µs` | **`35.30 µs`** | **`1.96×`** | exact (`9.000`) |
| `M=64` (`640 KiB`) | `84.00 µs` | `73.18 µs` | **`46.01 µs`** | **`1.83×`** | exact (`9.000`) |
| `M=256` (`2.5 MiB`) | `144.18 µs` | `240.69 µs` | **`101.58 µs`** | **`1.42×`** | exact (`9.000`) |
| `M=512` (`5.0 MiB`) | `208.05 µs` | `441.30 µs` | **`172.50 µs`** | **`1.21×`** | exact (`9.000`) |

- **Crossover policy (`dcu_config.py`)**:
  - `bytes <= 65,536` (`64 KiB`): `hsw_1shot`
  - `65,536 < bytes <= 8,388,608` (`8 MiB`): `hsw_2shot`
  - `bytes > 8,388,608`: `rccl`
- **Fused `AR + Residual + RMSNorm`**: `42.66 µs` (`M=1`), `43.06 µs` (`M=4`), `46.97 µs` (`M=16`, exact parity `1.0000`). Because 1-block-per-row under-utilizes 80 CUs at `M <= 4`, fusion is gated to `ar_fuse_rmsnorm_min_rows = 8`.

---

## 3. End-to-End `Qwen3.5-0.8B` Serving Optimization on Real `BW1000_H` Silicon

Measured inside the DTK PyTorch/HIP container (`torch 2.10.0+hip6.3`, `vllm 0.21.0` with `vllm_hcu`, `transformers 5.5.0`) on real `BW1000_H` (`gfx936`) hardware using `/models/Qwen3.5-0.8B` (`24` layers = `18` GatedDeltaNet + `6` Gated GQA, `H=1024`, `vocab=248320`, `BF16`, `TRITON_RECOMPILATIONS=0`).

### 3.1 Greedy Exact Parity Verification
- Short prompt (`L=5`, `24` generated tokens) and long prompt (`L=128`, exercising Chunkwise WY GDN + ROCm FlashAttention SDPA + KV-shared Split-K GQA decode): **24/24 bit-exact token match** across HF Transformers 5.5.0, vLLM 0.21.0 (`vllm_hcu`), `xengine` Gen-0 / Gen-1 / Gen-2 (`TP=1`), and `xengine` `TP=2` HSW P2P.

### 3.2 Per-Op GPU Profile Improvements (`M=1, ctx=512`, HIPGraph-replayed)

| Operator (`Qwen3.5-0.8B`) | Gen-0 | Gen-1 / Gen-2 | Speedup | Optimization |
|---|---:|---:|---:|---|
| Paged GQA decode (`ctx=512`, ×6) | `542.6 µs` (`3,255 µs`) | **`26.8 µs` (`161 µs`)** | **`20.2×`** | Wave64 `uint2` zero-barrier Split-K FlashDecoding + 4-Q-head KV sharing |
| `top2_argmax` (`248,320` vocab) | `591.1 µs` | **`16.1 µs`** | **`36.7×`** | Two-stage `uint4` online-LSE parallel reduction (`64` blocks -> 1 Wave64) |
| GDN decode (`16` heads, ×18) | `33.5 µs` (`603 µs`) | **`12.5 µs` (`225 µs`)** | **`2.68×`** | 4-block/head V-split (`64` blocks) + `float2` coalesced state + 1-Wave64 gated RMSNorm |
| RMSNorm (`H=1024`, ×49) | `31.2 µs` (`1,529 µs`) | **`5.6 µs` (`277 µs`)** | **`5.57×`** | 1-Wave64 zero-LDS single-pass register-cached kernel (`H <= 1024`) |
| SwiGLU (`inter=3584`, ×24) | `22.9 µs` (`550 µs`) | **`3.1 µs` (`75 µs`)** | **`7.39×`** | Vectorized `uint4` HIPGraph dispatch |
| Prefill Full Attention (`B=4×512`, ×6) | `24.0 ms` (Gen-1) | **`0.50 ms`** | **`48.0×`** | Native ROCm FlashAttention (`F.scaled_dot_product_attention(..., enable_gqa=True)`) |
| Prefill GDN (`B=1×512`, ×18) | `~240 ms` (Gen-0) / `65.3 ms` (Gen-1) | **`~15 ms`** | **`~16×`** | Chunkwise WY (`C=64`) BF16 Matrix Core + Wave64 LDS lower-triangular inversion |
| `lm_head` (`248320×1024`, `M=1`) | `1,050.4 µs` (`hipblasLt`) | **`405 µs`** | **`2.59×`** | L2-calibrated `dcu_linear_bf16` routing (`skinny` for `>=32 MiB`, zero-copy `torch.mm` for small shapes) |

### 3.3 Single-Card (`TP=1`) E2E Progression vs Official `vLLM 0.21.0` (`vllm_hcu`)

| Tier (`in_len`, `conc`) | `xengine` Gen-0 | `xengine` Gen-1 | **`xengine` Gen-2 (`chunk=8192`)** | Gen-2 vs Gen-0 | `vLLM 0.21.0` (`vllm_hcu`) | Gen-2 vs vLLM |
|---|---:|---:|---:|---:|---:|---:|
| **`in128_c1` Output TPS** | `181.63` | `276.35` | **`280.66 tok/s`** | **`1.55×`** | `200.32 tok/s` | **`1.40×`** |
| `in128_c1` TTFT / Mean TPOT | `76.20 / 4.95 ms` | `22.38 / 3.47 ms` | **`14.95 / 3.47 ms`** | **`5.10×` / `1.43×`** | `— / ~4.99 ms` | **`1.44×` lower TPOT** |
| **`in512_c1` Output TPS** | `96.66` | `238.57` | **`264.76 tok/s`** | **`2.74×`** | `197.00 tok/s` | **`1.34×`** |
| `in512_c1` TTFT / Mean TPOT | `307.27 / 8.01 ms` | `82.95 / 3.57 ms` | **`28.29 / 3.55 ms`** | **`10.86×` / `2.26×`** | `— / ~5.08 ms` | **`1.43×` lower TPOT** |
| **`in512_c8` Output TPS** | `508.85` | `1,445.04` | **`1,658.03 tok/s`** | **`3.26×`** | `1,483.63 tok/s` | **`1.12×`** |
| `in512_c8` Mean TPOT | `11.72 ms` | `4.03 ms` | **`4.04 ms`** | **`2.90×`** | `~5.39 ms` | **`1.33×` lower TPOT** |
| **`in512_c32` Output TPS** | `1,167.61` | `2,776.19` | **`3,805.18 tok/s`** (`6.52 ms` TPOT) | **`3.26×`** | `4,418.41 tok/s` | `86.1%` |
| **`in512_c64` Output TPS** | `651.06` | `3,063.74` | **`4,437.86 tok/s`** | **`6.82×`** | `5,587.35 tok/s` | `79.4%` |

Note: `xengine` initializes in `~8 s` (zero `torch.compile`, `TRITON_RECOMPILATIONS=0`) vs `279.88 s` cold init (`164.80 s` `torch.compile`) for `vLLM 0.21.0`.

### 3.4 Multi-Card `TP=2` E2E: HSW P2P IPC + HIPGraph vs RCCL (`2 × BW1000_H`)

With device-side monotonic barrier counters in fine-grained IPC memory (`xengine_dcu_hsw_alloc_ipc_arena` / `hsw_block_barrier`), all 48 per-step AllReduces capture inside HIPGraph (`24/24` bit-exact greedy parity):

| Tier (`TP=2`, `Qwen3.5-0.8B`) | `TP=2` RCCL (Eager) | **`TP=2` HSW P2P + HIPGraph** | HSW P2P vs RCCL | vs `TP=1` Gen-2 |
|---|---:|---:|---:|---:|
| **`in128_c1` Output TPS / TPOT** | `81.62` / `12.11 ms` | **`296.38 tok/s` / `3.15 ms`** | **`3.63×`** | **`+5.6%`** |
| **`in512_c1` Output TPS / TPOT** | `81.21` / `12.13 ms` | **`283.79 tok/s` / `3.22 ms`** | **`3.49×`** | **`+7.2%`** |
| **`in512_c8` Output TPS / TPOT** | `606.92` / `12.73 ms` | **`1,735.56 tok/s` / `4.02 ms`** | **`2.86×`** | **`+4.7%`** |
| **`in512_c32` Output TPS / TPOT** | `2,153.01` / `13.73 ms` | **`4,525.08 tok/s` / `5.91 ms`** | **`2.10×`** | **`+18.9%`** (exceeds 1-card vLLM) |

---

## 4. Real-Weight `Qwen4-35B-A3B` (`qwen4_moe`) Multi-Card E2E Bring-Up & Optimization (`8 × / 4 × BW1000_H`, `DTK 26.10`)

- **Model**: `Qwen/Qwen4-35B-A3B` BF16 (`105.87 GiB`, 40 layers = 10 × [3 × GDN (`output_gate_type="sigmoid"`) + 1 × QSA (Block-4 compressed-K Top-512)], 4-stream `mHC`, Layer-1 128-shard HBM `PLE`, 256-expert Top-8 MoE + sigmoid shared expert).
- **Runtime**: Official `vllm:0.28.1-ubuntu22.04-dtk2610-py3.12` (`DTK 26.10`, `Python 3.12.12`, `PyTorch 2.11.0+hip7.2.26365`, `RCCL 2.27.7`), running standalone `Qwen4DcuStepRunner` (`TRITON_RECOMPILATIONS=0`, zero vLLM/Triton dependency).

### 4.1 Operator-Level Silicon Wins (`8 × BW1000_H`, `TP=8`)

| Component | Baseline / Gen-0 | Optimized (Gen-1 / Gen-2 Final) | Speedup | Verified Mechanism |
|---|---:|---:|---:|---|
| 8-GPU HSW 1-Shot AllReduce (`80×`, `M=1`) | `6.91 ms` (RCCL) | **`0.781 ms`** (`9.8 µs/AR`) | **`8.85×`** | Capped `eff_blocks = min(blocks, cdiv(n_vec8, threads))`, offset-0 fine-grained IPC + HIPGraph |
| `mHC` mix (`80×`, `M=1`) | `3.683 ms` | **`1.663 ms`** (`diff=0.00000`) | **`2.22×`** | Fused `xengine_dcu_qwen4_hc_mix_gemv_m1_bf16` (zero `up_buf` HBM traffic) |
| `lm_head` (`[31040, 2048]`, `M=64`) | `2,711.4 µs` (`NT`) | **`130.3 µs`** (`NN`) | **`20.8×`** | Pre-transposed contiguous `lm_head_w_t_contig` (`DG-BW1000-LMHEAD-NT-VS-NN-01`), `M=1` uses Wave64 skinny GEMV (`102.4 µs`) |
| MoE Prefill (`M=4096`, real skew `max_cnt=2448`, `40L`) | `562–1,200 ms` (BMM + scalar ovf) | **`96.09 ms`** (`diff=0.00000`) | **`6×–12×`** | GPU counting-sort scatter/gather + native `PyTorch 2.11 / DTK 26.10` `torch._grouped_mm` (zero overflow, zero CPU sync) |
| MoE Decode (`M=64`, real skew, `40L`) | `~40 ms` (`cap=8` ovf) | **`9.68 ms`** (`cap=16`, `0` ovf) | **`~4×`** | 3D strided `torch.bmm` (`cap=12/16/28` for `M=32/64/128`) + 64-block overflow fallback |
| Sparse Top-512 QSA Decode (`seq=2560`, `M=1`, `10L`) | `6.31 ms` (`630.7 µs/L`) | **`1.19 ms`** (`118.6 µs/L`) | **`5.32×`** | 16-split parallel Block-4 scorer + LDS-cached Wave64 ballot Top-512 emitter (`512/512` exact) + zero-spill templated `Q_PER_KV` 32-split GQA |

### 4.2 End-to-End Progression & Multi-Card Ablation (`Qwen4-35B-A3B`, `DTK 26.10`)

| Tier (`in_len`, `conc`) | Gen-0 (`TP=8`, `DTK 26.04`) | Gen-1 (`TP=8`, `DTK 26.10`) | **Gen-2 Final (`TP=8`, HSW+Graph)** | Gen-2 vs Gen-0 | `TP=8` RCCL Eager (Ablation) | Gen-2 vs RCCL | **`TP=4` Gen-2 (HSW+Graph)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`in128_c1` Output TPS** | `124.87` | `137.06` | **`137.11 tok/s`** | **`1.10×`** | `44.22 tok/s` | **`3.10×`** | `124.35 tok/s` |
| `in128_c1` TTFT / TPOT | `82.51 / 7.42 ms` | `57.70 / 6.90 ms` | **`55.28 / 6.92 ms`** | `1.49× / 1.07×` | `65.40 / 22.28 ms` | **`3.22×` TPOT** | `67.23 / 7.58 ms` |
| **`in512_c1` Output TPS** | `101.34` | `126.55` | **`126.75 tok/s`** | **`1.25×`** | `42.54 tok/s` | **`2.98×`** | `114.24 tok/s` |
| `in512_c1` TTFT / TPOT | `248.89 / 7.98 ms` | `116.80 / 7.04 ms` | **`115.75 / 7.04 ms`** | `2.15× / 1.13×` | `119.03 / 22.75 ms` | **`3.23×` TPOT** | `123.12 / 7.85 ms` |
| **`in512_c8` Output TPS** | `305.15` | `532.72` | **`531.43 tok/s`** | **`1.74×`** | `272.87 tok/s` | **`1.95×`** | `442.03 tok/s` |
| `in512_c8` TTFT / TPOT | `1597.7 / 13.84 ms` | `282.0 / 12.91 ms` | **`283.8 / 12.94 ms`** | **`5.63×` TTFT** | `282.3 / 27.33 ms` | **`2.11×` TPOT** | `319.0 / 15.73 ms` |
| **`in512_c32` Output TPS** | `416.23` | `1,077.72` | **`1,089.32 tok/s`** | **`2.62×`** | — | — | `805.60 tok/s` |
| `in512_c32` TTFT / med ITL | `2809.2 / 26.93 ms` | `506.7 / 20.78 ms` | **`506.2 / 20.45 ms`** | **`5.55×` TTFT** | — | — | `574.4 / 29.71 ms` |
| **`in512_c64` Output TPS** | `452.50` | `1,442.70` | **`1,483.64 tok/s`** (`7,418 tot`) | **`3.28×`** | `1,231.20 tok/s` | **`1.21×`** | `1,166.00 tok/s` |
| `in512_c64` TTFT / med ITL | `4433.5 / 41.33 ms` | `812.2 / 26.30 ms` | **`810.7 / 25.00 ms`** | **`5.47×` TTFT** | `854.6 / 31.91 ms` | **`1.28×` ITL** | `925.2 / 34.80 ms` |
| **`in2560_c1` Output TPS** | `29.84` | `60.47` | **`74.27 tok/s`** | **`2.49×`** | `35.58 tok/s` | **`2.09×`** | `63.54 tok/s` |
| `in2560_c1` TTFT / TPOT | `1267.4 / 13.93 ms` | `358.7 / 11.11 ms` | **`352.9 / 8.07 ms`** | **`3.59×` / `1.73×`** | `348.5 / 23.02 ms` | **`2.85×` TPOT** | `410.7 / 9.47 ms` |

- **Greedy Parity**: `TP=8` HSW P2P+HIPGraph vs `TP=4` HSW P2P+HIPGraph matches **24/24 bit-exact** on real prompt `"The capital of France is"` (`Paris.\n...`), and `TP=8` HSW P2P+HIPGraph vs `TP=8` RCCL Eager matches **24/24 bit-exact** on `L=128`.
- **Reverted negative experiments** (empirical discipline): (a) pointer-array `hipblasGemmBatchedEx` (`5,962 µs` at `M=32` = `25×` slower than 3D `torch.bmm`); (b) fusing `shared_down` as 9th expert in `moe_fc2_combine_decode` (`9 KiB` LDS dropped `gfx936` occupancy from `8 -> 6` WG/CU, regressing `in512_c8` by `-3.1%`); (c) 1-block/row fused `HSW AR + hc_combine + GroupedRMSNorm` (`0.64×` slower at `M=1`); (d) 1-block ping-pong 1-shot AR (`0.79×` slower at `M=1`).

---

## 5. Explicit Capability Boundaries & Verified DTK Silicon Traps

1. **No native FP8 `hipblasLt` on `gfx936`**: FP8 and MXFP4 checkpoints always dequantize on-the-fly in registers/LDS (`M <= 8`) or bulk-dequantize to BF16 (`M > 8`).
2. **DTK `torch.bmm(k, k.transpose(1, 2))` self-aliasing corruption (`DG-BW1000-BMM-ALIASED-SELF-TRANSPOSE-01`)**: Verified on `BW1000_H` (`DTK 26.04`, `torch 2.10.0+hip6.3`): passing identical `data_ptr()` operands into `torch.bmm(k, k.transpose(1, 2))` silently produces non-symmetric corrupted output (`max_diff = 193.32` vs FP32), whereas copying into a distinct pre-allocated buffer (`k2.copy_(k); torch.bmm(k, k2.transpose(1, 2))`) restores exact BF16 parity (`max_diff = 0.50`).
3. **DTK `rocBLAS` tall-skinny `NT` vs `NN` regression (`DG-BW1000-LMHEAD-NT-VS-NN-01`)**: Confirmed on both `DTK 26.04` and `DTK 26.10`: `torch.mm(x, lm_head_w.t())` (`[31040, 2048]`) takes `2,660–2,711 µs` at `M=64`, whereas pre-transposed contiguous `NN` takes `130.3–132.6 µs` (`20.8×` faster).
4. **DTK 26.10 / PyTorch 2.11 HIP 7.2 `expandable_segments` & HIPGraph (`DG-BW1000-DTK2610-EXPANDABLE-SEGMENTS-01`)**: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is active on HIP 7.2 and breaks `HIPGraph` capture / `hipIpcGetMemHandle` with `hipErrorOutOfMemory`. `xe-scheduler` now automatically sets `expandable_segments:False` on DCU, and runners warm up on a dedicated `capture_stream` with a shared `graph_pool_handle()`.
5. **DTK 26.10 RCCL 2.27.7 8-GPU `/tmp/topo.xml` bug**: On 8-GPU hosts, RCCL 2.27.7 auto-generates `/tmp/topo.xml` omitting `arch="x86_64"` on `<cpu numaid="...">` and then fails its own parser (`Attribute arch of node cpu not found`). Supply `NCCL_TOPO_FILE` with `arch="x86_64"` attributes on `<cpu>` nodes.
6. **`vllm:0.28.1-ubuntu22.04-dtk2610-py3.12` capability note**: The vendor image ships `vllm_hcu` `Qwen4ExpForConditionalGeneration` (requiring `--hf-overrides` for `qwen4_moe`) and enforces `Model Runner V2` (which requires Triton), but dual `triton-3.6.0+dtk2610` / `triton-3.9.0` dist-info causes `0 active Triton drivers`, preventing out-of-the-box `vLLM 0.28.1` execution on `Qwen4-35B-A3B`. `xengine` has zero Triton/vLLM dependency and executes natively out of the box.
7. **Header invariant (`DTK 26.10`)**: Standalone HIP translation units targeting `hip_bfloat16` must include `<hip/hip_bfloat16.h>` (`<hip/hip_bf16.h>` declares only `__hip_bfloat16`).
8. **Explicit Unverified Feature Boundaries (Fail-Stop)**:
   - **`DeepSeek-V4.1-Flash` on DCU**: Not yet implemented or registered in `CAPABILITY_MATRIX` (`lookup_capability("dcu", "deepseek_v41")` fails fast with `UnsupportedCombinationError`).
   - **Automatic Prefix Caching (APC) & Speculative Decoding (MTP / DSpark)**: Both `Qwen35DenseDcuStepRunner` and `Qwen4DcuStepRunner` declare `supports_apc=False` and `supports_spec_methods=("none",)` and fail-stop at both `xe-server` CLI and worker startup/launch until GDN/Conv/PLE recurrent state restore and speculative draft/verify are implemented and verified.
   - **Device visibility (`HIP_VISIBLE_DEVICES` vs `ROCR_VISIBLE_DEVICES` on `DTK 26.10`)**: Verified on `8 × BW1000_H` (`DTK 26.10`): setting both `HIP_VISIBLE_DEVICES=4,5,6,7` and `ROCR_VISIBLE_DEVICES=4,5,6,7` causes double-filtering (`RuntimeError: No CUDA GPUs are available`), whereas `HIP_VISIBLE_DEVICES=4,5,6,7` (without `ROCR_VISIBLE_DEVICES`) cleanly exposes all 4 physical DCUs.

---

## 6. Phase-2 / Gen-3 Optimization: Native `gfx936` MMAC Ragged MoE, V4 HC Mix, Race-Free HSW 2-Shot, Distributed Top-K, Adaptive QSA & `TP4 × 2` Dual-Instance (`8 × BW1000_H`, `DTK 26.10`)

Building directly on the merged Gen-2 baseline (`97e8a5f`), Phase-2 targeted the top measured bottlenecks on `8 × BW1000_H` running real-weight `Qwen/Qwen4-35B-A3B` BF16 and resolved a pre-existing HSW 2-shot cross-block race caught by multi-request parity verification:

### 6.1 Key Architectural, Kernel & Correctness Wins

1. **Native `gfx936` 128B-Coalesced LDS-Staged MMAC Ragged Active-Expert MoE (`4 < M <= 128`)**:
   - Eliminates the `85.7%–91.7%` fixed-capacity BMM padding waste at `M = 16..128` (256 experts, top-8 routing) with zero empty-expert launches, zero overflow fallback, and 100% HIPGraph compatibility.
   - Uses Hygon `gfx936`'s native `/opt/dtk/include/du_mma.hpp` builtin `__builtin_amdgcn_mmac_f32_16x16x16bf16` (CDNA `__builtin_amdgcn_mfma_*` is unsupported on `gfx936`). Collaborative 128-bit `uint4` global loads are stored via two strictly 8B-aligned `uint2` LDS writes (`q4_lds_store_u4_as_u2`) into `alignas(16)` stride-68 LDS tiles (`136 bytes/row`, `136 % 8 == 0`, eliminating both 16-way LDS bank conflicts and odd-row 16B alignment UB while preserving 128B global coalescing).
   - Host-side kernel launches are gated on `-DXENGINE_DCU_HAS_MMAC=1` injected by `hip_runtime.py` for `gfx936`/`gfx928` (`DG-BW1000-NO-HOST-GFX-MACRO-01` — `hipcc` omits `__gfx936__` in its host pass).
   - **Optimal 3-regime MoE dispatch**: `M <= 4` Wave64 decode (`xengine_dcu_qwen4_moe_decode_bf16`) -> `4 < M <= 128` 128B-coalesced MMAC ragged MoE (`xengine_dcu_qwen4_moe_tiled_bf16`) -> `M > 128` native `torch._grouped_mm`.
2. **V4 `M=1` HC Mix (`xengine_dcu_qwen4_hc_mix_gemv_m1_bf16`)**:
   - Upgraded down-projection to 2-wave/block (`130` blocks > `80` CUs) 2× unrolled `uint4` GEMV and up-projection to 32-lane sub-wave `uint4` (`256` blocks). HIPGraph-replayed latency dropped `20.32 -> 14.35 µs` (`1.42×`, 80 calls `1.63 -> 1.15 ms`, `diff = 0.00000`).
3. **Race-Free Per-Block Disjoint HSW 2-Shot AllReduce (`hsw_allreduce_2shot_vec8_bf16_kernel`, `DG-BW1000-HSW-2SHOT-CROSS-BLOCK-RACE-01`)**:
   - Multi-request E2E parity caught a cross-block data race in the original 2-shot AllReduce: `hsw_block_barrier` synchronizes only matching `blockIdx.x` across peer ranks, so global `rank * chunk` indexing read unsynchronized peer blocks whenever `chunk % (gridDim.x * blockDim.x) != 0` (e.g., `rows = 19`, `chunk = 608`).
   - Fixed by partitioning `[0, n_vec8)` into disjoint contiguous per-block slices `[blk_start, blk_end)` first and splitting `blk_len` across `world_size` ranks inside each block, guaranteeing zero cross-block dependencies while improving contiguous L2/HBM locality.
4. **Distributed Local-Top-K Sampling (`Qwen4DcuStepRunner` & `Qwen35DenseDcuStepRunner`)**:
   - Ported local-Top-K staging into both DCU runners (`world_size` + `tp_group` forwarded to `stage_and_sample_stochastic_logits`), cutting `TP=8` stochastic sampling communication by `~388×` while preserving exact full-vocab fallback for penalty, logit-mask, and unbounded-`top_p` requests.
5. **Long-Context QSA Adaptive Scoring Splits**:
   - Scaled `num_score_splits` in `xengine_dcu_qwen4_qsa_decode_sparse_bf16` from `16/4/1` to `64/32/8/2` for `M <= 2 / <= 8 / <= 32 / > 32`, reducing `in2560_c1` TPOT by `-5.8%` (`8.07 -> 7.60 ms`, apples-to-apples `out=64` Output TPS `+4.0%`, `74.27 -> 77.27 tok/s`) and sustaining `7.92 ms` TPOT at `8K` context.

### 6.2 Phase-2 Operator Microbenchmarks (`8 × BW1000_H`, Real `Qwen4-35B-A3B` Shapes)

| Operator | Gen-2 Baseline | **Gen-3 Optimized** | Speedup | Parity |
|---|---:|---:|---:|---|
| MoE `M=8` (`40L`, real routing) | `4.30 ms` (`107.6 µs/L`) | **`3.11 ms`** (`77.8 µs/L`) | **`1.38×`** | `max_abs <= 0.00195` vs FP32 |
| MoE `M=16` (`40L`, real routing) | `8.01 ms` (`200.2 µs/L`) | **`3.71 ms`** (`92.9 µs/L`) | **`2.16×`** | `max_abs <= 0.00195` vs FP32 |
| MoE `M=24` (`40L`, real routing) | `9.92 ms` (`247.9 µs/L`) | **`3.91 ms`** (`97.6 µs/L`) | **`2.54×`** | `max_abs <= 0.00195` vs FP32 |
| MoE `M=32` (`40L`, real routing) | `10.66 ms` (`266.6 µs/L`) | **`4.43 ms`** (`110.7 µs/L`) | **`2.41×`** | `max_abs <= 0.00195` vs FP32 |
| MoE `M=64` (`40L`, real routing) | `13.12 ms` (`328.0 µs/L`) | **`6.25 ms`** (`156.3 µs/L`) | **`2.10×`** | `max_abs <= 0.00195` vs FP32 |
| MoE `M=128` (`40L`, real routing) | `16.44 ms` (`411.0 µs/L`) | **`8.36 ms`** (`209.0 µs/L`) | **`1.97×`** | `max_abs <= 0.00195` vs FP32 |
| `mHC` Mix `M=1` (`80×`, HIPGraph) | `1.63 ms` (`20.32 µs`) | **`1.15 ms`** (`14.35 µs`) | **`1.42×`** | `diff = 0.00000` |
| Distributed Top-K `TP=8` (`M=64`, `top_k=20`) | `4,099.3 µs` (full gather) | **`1,947.4 µs`** | **`2.10×`** | `exact=True, lp_err=0.000000` |
| Distributed Top-K `TP=8` (`M=128`, `top_k=20`) | `7,624.6 µs` (full gather) | **`1,952.2 µs`** | **`3.91×`** | `exact=True, lp_err=0.000000` |

### 6.3 End-to-End `TP=8` Apples-to-Apples Gen-3 vs Gen-2 (`chunk=16384`, 2-Repeat Mean, Post-HSW-Fix)

| Tier (`in_len`, `conc`, `out_len`) | Gen-2 (`TP=8`) | **Gen-3 (`TP=8`, `chunk=16384`, 2-rep mean)** | Gen-3 vs Gen-2 | Med TTFT / Mean TPOT (or med ITL / P99 ITL) |
|---|---:|---:|---:|---|
| **`in128_c1` (`out=128`)** | `137.11 tok/s` | **`146.86 tok/s`** (`[145.67, 148.05]`) | **`+7.1%` (`1.07×`)** | **`43.11 ms` / `6.51 ms`** (`P99 ITL 7.07 ms`) |
| **`in512_c1` (`out=128`)** | `126.75 tok/s` | **`133.16 tok/s`** (`[133.39, 132.93]`) | **`+5.1%` (`1.05×`)** | `114.46 ms` / **`6.66 ms`** (`P99 ITL 6.90 ms`) |
| **`in512_c8` (`out=128`)** | `531.43 tok/s` | **`584.12 tok/s`** (`[585.80, 582.45]`) | **`+9.9%` (`1.10×`)** | `281.30 ms` / **`11.59 ms`** (`P99 ITL 12.27 ms`) |
| **`in512_c32` (`out=128`)** | `1,089.32 tok/s` | **`1,529.49 tok/s`** (`[1494.57, 1564.40]`) | **`+40.4%` (`1.40×`)** | `814.09 ms` / **`14.73 ms` ITL** (`P99 15.11 ms`) |
| **`in512_c64` (`out=128`)** | `1,483.64 tok/s` | **`2,015.74 tok/s`** (`[2003.37, 2028.11]`, `10,079 tot`) | **`+35.9%` (`1.36×`)** | `813.64 ms` / **`19.28 ms` ITL** (`P99 20.12 ms`) |
| **`in512_c128` (`out=128`)** | — | **`2,541.16 tok/s`** (`[2541.42, 2540.90]`, `12,706 tot`) | — | `1,643.50 ms` / **`24.99 ms` ITL** (`P99 832.95 ms`) |
| **`in512_c256` (`out=128`, 128-slot queue)** | — | `2,539.07 tok/s` (`[2545.79, 2532.35]`, `12,695 tot`) | — | `815.15 ms` / `25.16 ms` ITL (`P99 839.90 ms`) |
| **`in2560_c1` (`out=64`, apples-to-apples)** | `74.27 tok/s` | **`77.27 tok/s`** (`[77.25, 77.29]`) | **`+4.0%` (`-5.8%` TPOT)** | `348.85 ms` / **`7.60 ms`** (vs `8.07 ms`) |
| **`in2560_c1` (`out=128`)** | — | **`97.51 tok/s`** (`[97.50, 97.52]`) | — | `348.80 ms` / **`7.59 ms`** (`P99 ITL 8.38 ms`) |
| **`in8192_c1` (`out=128`, `chunk=4096`)** | — | **`57.73 tok/s`** (`3,753 tot`) | — | `1,211.54 ms` / **`7.92 ms`** (`+0.33 ms` vs `2.5K`) |

### 6.4 Apples-to-Apples `TP4 × 2` Dual-Instance vs Solo `TP=4` Baseline vs Optimal `TP=8` (All `chunk=16384`, 2-Repeat Mean)

Both `TP=4` instances are pinned to their local socket (`HIP_VISIBLE_DEVICES=0,1,2,3` + `numactl --cpunodebind=0 --membind=0` and `HIP_VISIBLE_DEVICES=4,5,6,7` + `numactl --cpunodebind=1 --membind=1`, identical `chunk=16384`, `num_kv_pages=12288`, `in=512, out=128`), and measured against an **independent solo `TP=4` baseline** on `HCU 0–3 / NUMA 0` to directly quantify cross-instance resource contention:

| Total Concurrency (`2 × per-inst`) | Solo `TP=4` Baseline | Dual Inst A / Inst B | **Combined `TP4 × 2` Output TPS** (`Total TPS`) | Solo Retention (`A / B`) | **vs Optimal `TP=8` (`chunk=16384`)** | Dual Med TTFT / Med ITL / P99 ITL |
|---|---:|---:|---:|---:|---:|---|
| **`c=64` (`2 × in512_c32`)** | `1,122.63` | `1,123.33` / `1,122.63` | **`2,245.96 tok/s`** (`11,230 tot`) | **`100.06% / 100.00%`** | **`1.114×`** (vs `2,015.74`) | `953.6 ms` / `21.42 ms` / `22.30 ms` |
| **`c=128` (`2 × in512_c64`)** | `1,411.07` | `1,410.95` / `1,410.26` | **`2,821.21 tok/s`** (`14,106 tot`) | **`99.99% / 99.94%`** | **`1.110×`** (vs `2,541.16`) | **`953.3 ms`** / `31.50 ms` / **`34.47 ms`** |
| **`c=256` (`2 × in512_c128`)** | `1,762.30` | `1,761.69` / `1,762.10` | **`3,523.79 tok/s`** (**`17,619 tot`**) | **`99.97% / 99.99%`** | **`1.388×`** (vs `2,539.07`) | `1,925.6 ms` / `43.77 ms` / `976.67 ms` |

- **Topology, SLO & capacity guidance**:
  - **`c <= 32` or strict tail-latency SLO at `c=64` (`P99 ITL 20.12 ms` vs `22.30 ms`) / `c=256` (`839.90 ms` vs `976.67 ms`)**: prefer `TP=8` (`in128_c1 = 146.86 tok/s / 6.51 ms TPOT`).
  - **High-concurrency throughput (`c = 64..256`) and `c = 128` balanced SLO**: NUMA-pinned `TP4 × 2` (`chunk=16384`) retains `99.94%–100.06%` of independent solo `TP=4` throughput (confirming negligible cross-socket contention), outperforms optimal `TP=8` (`chunk=16384`) by `+11.4%` (`c64`) and `+11.0%` (`c128`, where it also cuts median TTFT `953 ms` vs `1,644 ms` and P99 ITL `34.47 ms` vs `832.95 ms`). At `c=256`, the `+38.8%` deployment throughput gain (`3,523.79` vs `2,539.07 tok/s`) reflects both `TP=4` scaling and active-slot capacity (`2 × 128 = 256` concurrent slots vs single-instance `TP=8`'s `128`-slot queue cap).

### 6.5 Phase-2 Hardware Verification Receipts & Reverted Negative Experiments

- **MMAC Ragged MoE Numerical & Boundary Suite (`30/30 PASS` vs independent PyTorch FP32 reference)**:
  - Both `inter_local = 64` (`TP=8`) and `inter_local = 128` (`TP=4`): all dispatch boundaries `M = 4, 5, 8, 16, 32, 64, 127, 128, 129` passed (`max_abs <= 0.00195`, `rel <= 0.00157`).
  - **Extreme 100% expert skew** (all tokens routed to the exact same Top-8 experts `0..7` at `M = 5, 32, 64, 128`): all passed (`max_abs <= 0.00195`, zero overflow).
  - **HIPGraph capture-bucket padding** (`bucket=64 active=5/17`, `bucket=128 active=33/64` with non-zero padded inputs): active rows matched FP32 (`max_abs <= 0.00195`), inactive rows strictly zeroed (`pad_max = 0.0`).
- **HSW 2-Shot AllReduce 8-GPU Stress Parity (`450/450 PASS`)**: 50 random non-constant iterations × 9 sizes (`M = 17, 19, 29, 32, 64, 128, 256, 512, 963`) vs FP32 RCCL (`max_abs = 0.000000` on `M = 17, 19, 29, 64, 128`; `<= 1 ULP BF16` everywhere).
- **QSA Long-Context Parity (`6/6 PASS`)**: `seq_len = 2048, 2051, 2052, 2560, 8192, 16384` vs independent FP32 reference (`score_diff = 0.000000`, `top512_sum_err = 0.0`, `max_abs <= 0.000030`, `rel <= 0.00174`).
- **8-GPU Distributed Top-K Edge-Case Suite (`6/6 PASS`)**: standard `top_k=20`, 8-rank cross-rank exact ties, all-identical constant vocab logits, presence/frequency penalty fallback, logit-mask fallback, and unbounded `top_p` (`top_k=0`) fallback — all **`exact=True, lp_err=0.000000`**.
- **Real-Weight Multi-Request E2E Greedy Parity & Repeat Determinism (`8 × BW1000_H`, `TP=8`)**:
  - **Back-to-back Repeat Determinism (`576/576 = 100.00%`)**: Running all 8 diverse prompts (`len = 5, 19, 29, 36, 128, 174, 256, 316`, `24` tokens each) across all 3 modes (`single`, `batched (M=8 MMAC)`, `chunked (128)`) twice back-to-back (`Run A` vs `Run B`) produced **100.00% bit-exact identical tokens (`576/576`, `True/True/True` on all 8 prompts)**, confirming zero residual HSW/MMAC/kernel non-determinism.
  - **First-divergence attribution (`single` vs `batched`)**: `p1_len17_math` (`len=19`) matches `24/24` bit-exact across all 3 modes; `p2_len33_code` (`idx=17`, `m=0.000`), `p3_len64_hist` (`idx=7`, `m=0.000`), `p7_len384_long` (`idx=2`, `m=0.000`), `p0_len5_paris` (`idx=5`, `m=0.125`), `p6_len256_mix` (`idx=14`, `m=0.125`), and `p5_len192_sci` (`idx=0`, `m=0.250`) are deterministic low-margin BF16 reduction tie-flips across batch sizes; `p4_len128_sys` (`len=128`, `idx=5`) reflects Chunkwise WY (`use_wy=True` on uniform `len=128` single prefill) vs sequential GDN recurrence (`use_wy=False` on non-uniform batched prefill).
- **Reverted negative experiments** (preserved to prevent re-exploration):
  1. Extending `torch._grouped_mm` down to `M <= 128`: `5×–30×` slower than BMM on `DTK 26.10` (`1,867 µs` vs `328 µs` at `M=64`).
  2. Custom MMAC Split-K16 HC Mix for `M = 2..64`: slower than HIPGraph-replayed `hipblasLt` (`35.7–43.6 µs` vs `23.8–34.4 µs`).
  3. LDS Split-K2 + 4N FC2 MMAC MoE variant: slower than 2-sync separate `s_wg`/`s_wu` + 128B-coalesced `fc1`/`fc2` (`226.6 µs` vs `156.3 µs` at `M=64`).


---

## 7. Phase-3: Complete HIPGraph Operator Timeline, Hybrid APC State Restore, and Adaptive MTP-1/2/3 (`8 × BW1000_H`, `Qwen4-35B-A3B` BF16)

### 7.1 Full 40-Layer Gen-3 HIPGraph Decode Operator Timeline (`TP=8`)

Measured inside captured `HIPGraph` execution on `8 × BW1000_H` (`gfx936`, DTK `26.10`):

| Operator (40 layers, `TP=8`) | `M=1 (ctx=512)` | `M=1 (ctx=2560)` | `M=4 (512)` | `M=8 (512)` | `M=32 (512)` | `M=64 (512)` |
|---|---:|---:|---:|---:|---:|---:|
| **Full Decode HIPGraph** | **`6.512 ms`** | **`7.463 ms`** | **`9.537 ms`** | **`10.808 ms`** | **`12.794 ms`** | **`15.229 ms`** |
| MoE (40×) | `1.658 ms` (`25.5%`) | `1.665 ms` (`22.3%`) | `2.934 ms` (`30.8%`) | `3.193 ms` (`29.5%`) | `3.671 ms` (`28.7%`) | `4.607 ms` (`30.3%`) |
| HC Mix (80×) | `1.203 ms` (`18.5%`) | `1.205 ms` (`16.1%`) | `2.030 ms` (`21.3%`) | `2.158 ms` (`20.0%`) | `2.524 ms` (`19.7%`) | `2.736 ms` (`18.0%`) |
| HSW AllReduce (80×) | `0.790 ms` (`12.1%`) | `0.785 ms` (`10.5%`) | `0.921 ms` (`9.7%`) | `0.997 ms` (`9.2%`) | `1.541 ms` (`12.0%`) | `1.887 ms` (`12.4%`) |
| GDN Conv+SSM (30×) | `0.438 ms` (`6.7%`) | `0.438 ms` (`5.9%`) | `0.443 ms` (`4.6%`) | `1.021 ms` (`9.4%`) | `1.241 ms` (`9.7%`) | `1.503 ms` (`9.9%`) |
| QSA Full (10×) | `0.633 ms` (`9.7%`) | `1.588 ms` (`21.3%`) | `0.663 ms` (`7.0%`) | `0.786 ms` (`7.3%`) | `1.311 ms` (`10.2%`) | `1.400 ms` (`9.2%`) |
| GDN Proj (30×) | `0.317 ms` (`4.9%`) | `0.318 ms` (`4.3%`) | `0.344 ms` (`3.6%`) | `0.340 ms` (`3.1%`) | `0.390 ms` (`3.0%`) | `0.670 ms` (`4.4%`) |
| HC Combine+Norm (80×) | `0.292 ms` (`4.5%`) | `0.293 ms` (`3.9%`) | `0.296 ms` (`3.1%`) | `0.297 ms` (`2.7%`) | `0.338 ms` (`2.6%`) | `0.462 ms` (`3.0%`) |
| LM Head + Argmax (1×) | `0.150 ms` (`2.3%`) | `0.150 ms` (`2.0%`) | `0.207 ms` (`2.2%`) | `0.175 ms` (`1.6%`) | `0.229 ms` (`1.8%`) | `0.238 ms` (`1.6%`) |
| PLE (1×) | `0.067 ms` (`1.0%`) | `0.067 ms` (`0.9%`) | `0.100 ms` (`1.0%`) | `0.149 ms` (`1.4%`) | `0.109 ms` (`0.9%`) | `0.138 ms` (`0.9%`) |
| Inter-kernel / embed delta | `+0.965 ms` | `+0.954 ms` | `+1.599 ms` | `+1.692 ms` | `+1.442 ms` | `+1.588 ms` |

Key architectural takeaway: `M=4` decode costs only `1.46×` of `M=1` (`9.537 ms` vs `6.512 ms`) and `M=32` costs only `1.18×` of `M=8` (`12.794 ms` vs `10.808 ms`), creating strong headroom for **Adaptive MTP-1/2/3** across low-to-moderate batch sizes (`c <= 8`).

### 7.2 Hybrid APC Recurrent State Save & Restore (GDN / Conv / PLE / QSA-tail)

Added inline per-row checkpoint saving (`save_slot_ids`) across all 5 varlen HIP kernels (`conv1d_prefill`, `gdn_prefill_reg`, `ple_ngram_lookup_varlen`, `ple_dilated_conv1d_varlen`, `qsa_idxk_varlen`), chunk-aligned WY checkpoint saving inside `_run_gdn_prefill_wy`, and vectorized GPU restore in `Qwen4DcuStepRunner` (`_restore_recurrent_checkpoints`, including mixed fresh+restored slot zeroing).

Silicon verification on `8 × BW1000_H` (deliberately poisoning destination slots before restore):

| Verification Case | Warm APC vs Chunked Diff (logits & all 5 states) | Chunked vs APC Parity | Cold vs APC Parity | Cold TTFT | Warm APC TTFT | TTFT Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `WY_512 + 37` | `0.0` (`logits/ssm/conv/ple_h/ple_c/idxk`) | `24/24` | — (WY vs Reg tie) | `207.86 ms` | `16.91 ms` | **`12.29×`** |
| `Reg_304 + 37` | `0.0` (`logits/ssm/conv/ple_h/ple_c/idxk`) | `24/24` | `24/24` | `149.20 ms` | `21.00 ms` | **`7.10×`** |
| `SparseQSA_2560 + 64` | `0.0` (`logits/ssm/conv/ple_h/ple_c/idxk`) | `24/24` | `24/24` | `371.52 ms` | `34.69 ms` | **`10.71×`** |

### 7.3 HIP-Graphed Adaptive MTP-1/2/3 (`Qwen4DcuMtpDrafter`)

Implemented strictly isolated `worker/xengine_worker/models/qwen4_dcu_mtp.py` (3 new Wave64 HIP kernels: `xengine_dcu_qwen4_ungrouped_gemma_rmsnorm_8192_bf16`, `xengine_dcu_qwen4_mtp_fuse_residual_bf16`, `xengine_dcu_qwen4_copy_slot_idx_k_tail_bf16`), shared recurrent checkpoint rollback pool (`speculative_scratch_slot`), and HIPGraph capture for both target verification buckets and single/batched MTP draft chains.

1. **Worker MTP-1/2/3 Sweep (`8 × BW1000_H`, `TP=8`, `out=64`)**:
   - **Per-card HBM delta (`max_spec_batch_size=8`)**: `BASE = 16.503 GiB`, `MTP-1 = +0.654 GiB`, `MTP-2 = +0.713 GiB`, **`MTP-3 = +0.775 GiB`** (`1.2%` of `64 GiB` HBM).
   - **`c=1` code (`64/64` parity)**: `125.44 -> 153.09 (MTP-1, 1.22×) -> 186.77 (MTP-2, 1.49×) -> 190.36 tok/s (MTP-3, 1.52×, acc=2.74)`.
   - **`c=1` math (`64/64` parity)**: `122.88 -> 154.41 (MTP-1, 1.26×) -> 188.42 (MTP-2, 1.53×) -> 199.41 tok/s (MTP-3, 1.62×, acc=3.00)`.
   - **`c=4`**: `350.63 -> 583.36 tok/s` (**`1.66×`**, `acc=2.74`).
   - **`c=8`**: `601.14 -> 1,000.16 tok/s` (**`1.66×`**, `acc=2.72`).

2. **End-to-End `xe-server` HTTP/SSE Benchmark (`8 × BW1000_H`, `TP=8`, `chunk=16384`, 2 reps, unique prompts per request)**:

| Tier (`out=128`) | `BASE` Output TPS / TPOT / P99 ITL | `MTP-3 cap=8 + APC` Output TPS / TPOT / P99 ITL | `MTP-3 cap=4` Output TPS / TPOT / P99 ITL | `cap=8` vs `BASE` |
|---|---:|---:|---:|---:|
| `in128_c1` (`avg_in=175`) | `135.07` / `6.57 ms` / `7.08 ms` | **`173.72`** / **`4.85 ms`** / `13.51 ms` | `167.24` / `5.10 ms` / `14.45 ms` | **`+28.6% TPS` / `-26.2% TPOT`** |
| `in512_c1` (`avg_in=548`) | `120.34` / `6.70 ms` / `7.37 ms` | **`143.53`** / **`5.29 ms`** / `15.36 ms` | `142.37` / `5.35 ms` / `14.25 ms` | **`+19.3% TPS` / `-21.0% TPOT`** |
| `in512_c4` | `286.66` / `9.98 ms` / `10.91 ms` | **`332.24`** / **`7.76 ms`** / `28.82 ms` | **`336.47`** / **`7.66 ms`** / `21.71 ms` | **`+15.9% TPS` / `-22.2% TPOT`** |
| `in512_c8` | `490.37` / `11.62 ms` / `12.82 ms` | **`570.30`** / **`8.41 ms`** / `29.95 ms` | `490.11` / `11.62 ms` / `13.74 ms` | **`+16.3% TPS` / `-27.6% TPOT`** |
| `in512_c16` | `847.82` / `12.82 ms` / `14.35 ms` | `842.63` / `12.87 ms` / `15.30 ms` | `844.52` / `12.85 ms` / `16.16 ms` | `-0.6%` (adaptive bypass) |
| `in512_c32` | `1,289.12` / `15.67 ms` / `19.84 ms` | `1,263.66` / `17.57 ms` / `18.81 ms` | `1,311.51` / `15.15 ms` / `19.12 ms` | `-2.0%` (adaptive bypass) |
| `in512_c64` | `1,768.03` / `20.63 ms` / `32.25 ms` | `1,757.05` / `22.11 ms` / `27.98 ms` | `1,771.52` / `19.57 ms` / `282.74 ms` | `-0.6%` (adaptive bypass) |
| `in2560_c1_o64` **HTTP APC** | Cold: `58.76 tok/s`, TTFT `807.52 ms` | Warm APC: **`180.85 tok/s`**, TTFT **`68.34 ms`**, TPOT `4.53 ms` | — | **`11.82× TTFT` / `3.08× TPS`** |

Capabilities updated strictly for **`qwen4_moe` on `dcu`** (`supports_apc=True`, `supports_spec_methods=("none", "mtp")`, `allow_stochastic_verify=False`), while keeping `qwen3_5` on `dcu` fail-stop (`supports_apc=False`, `supports_spec_methods=("none",)`).

---

## 8. Phase-5: HBM-Channel-Swizzled MMAC MoE, 2-Barrier Double-Buffered HSW 2-Shot, and 16-Block GDN Verify (`8 × BW1000_H`, `Qwen4-35B-A3B` BF16)

### 8.1 Kernel-Level Silicon Wins & Preserved Negative Trials (`gfx936`, DTK `26.10`)

1. **HBM-Channel-Swizzled MMAC MoE + Wave64 `align_tiles`** (`dcu_qwen4_kernels.hip`):
   - Replaced thread-0's serial 256-expert prefix-sum loop in `dcu_qwen4_moe_align_tiles_kernel` with a 4-wave Wave64 `__shfl_up` warp-scan (`0.37 -> 0.24 ms`, `1.5×`).
   - Eliminated power-of-2 (`256/512 KiB` and `1 MiB`) HBM channel camping across concurrent CUs by swizzling `n_blk_idx = (blockIdx.y + eid) % n_blocks` in `dcu_qwen4_moe_fc1_swiglu_mmac_kernel` and launching `dim3(max_tiles, 8)` 256-col software-pipelined N-slices with `h_group = (blockIdx.y + eid * 3) & 7` in `dcu_qwen4_moe_fc2_mmac_kernel` while preserving canonical `K=0..K_max` accumulation order (`tile_id`-invariant -> 100% bitwise deterministic across `atomicAdd` tile assignment).
   - **40-layer HIPGraph MoE microbenchmark (`TP8 inter_local=64` / `TP4 inter_local=128`)**:
     - `TP8 M=24`: `6.240 -> 5.283 ms` (`1.18×`); `M=32`: `7.434 -> 6.389 ms` (`1.16×`); `M=64`: `9.817 -> 8.155 ms` (`1.20×`, `fc2_mmac` `3.777 -> 2.306 ms` = `1.64×`).
     - **`TP4 M=24`**: `18.348 -> 10.394 ms` (`1.77×`); **`M=32`**: `22.180 -> 12.209 ms` (`1.82×`, `-9.97 ms`); **`M=64`**: `33.397 -> 15.990 ms` (**`2.09×`**, `-17.41 ms`, `fc2_mmac` `16.561 -> 4.707 ms` = **`3.52×`**).
2. **2-Barrier Double-Buffered HSW 2-Shot AllReduce** (`hsw_allreduce_kernels.hip`, `hsw_collectives.py`):
   - Added `hsw_allreduce_2shot_db_vec8_bf16_kernel` (`64 KiB < bytes <= 384 KiB`, fixed 32-block grid on disjoint arena `[14.0, 15.5) MiB` and barrier channels `256..287`) eliminating the trailing cross-GPU system barrier while preserving per-block `[blk_start, blk_end)` partitioning (`0.0` bit-exact diff across 80 back-to-back unsynchronized async calls).
   - **80× HSW 2-shot HIPGraph (`8 × BW1000_H`)**: `M=32: 1.509 -> 1.311 ms` (`1.15×`), `M=64: 1.873 -> 1.517 ms` (`1.23×`).
   - **Rejected & pruned negative trials**: (a) 1-barrier fused `HSW 1-Shot + 4-branch mHC Combine + GroupedRMSNorm` serialized 4 CUs of parallel branch work onto 1 block/row and regressed `1.24–1.46×` (`M=1: 1.507 vs 1.033 ms`); (b) standalone 1-barrier double-buffered `1-shot` regressed `1.07–1.29×` (`M=1: 0.983 vs 0.762 ms`) due to extra uncached finegrained flag reads and loss of 1-block lockstep. Both were pruned; `<= 64 KiB` stays on legacy 2-barrier `1-shot` + 4-way parallel `hc_combine_and_grouped_rmsnorm`.
3. **High-Occupancy 16-Block-Per-Head GDN Prefill/Verify** (`dcu_qwen35_kernels.hip`):
   - Added `dcu_qwen35_gdn_prefill_reg_splitv_kernel` (`grid = (n_v_heads * 16, num_seqs)` for `num_seqs <= 16`, 2 V-rows/wave, zero spill, bitwise identical recurrence & `save_slot_ids` checkpoints), increasing `B=1` TP8 occupancy from `16` to `64` blocks (`4×` CU utilization).

### 8.2 Full 8-GPU Decode & Real MTP-3 Verify HIPGraph Timings (`TP=8`)

| Captured HIPGraph (`8 × BW1000_H`, `ctx=512`) | Phase-4 `main` | Phase-5 | Delta |
|---|---:|---:|---:|
| `decode_M1` / `M4` / `M8` / `M16` (`is_decode=True`) | `5.981 / 8.129 / 8.923 / 10.468 ms` | **`5.973 / 8.103 / 8.919 / 10.453 ms`** | Zero regression |
| `decode_M32` / `decode_M64` (`is_decode=True`) | `11.695 / 14.070 ms` | **`11.294 / 13.705 ms`** | **`-0.401 / -0.365 ms`** |
| **`verify_B1_M4`** (`is_decode=False`, nosave / save) | `8.821 ms` / — | **`8.324 ms` / `8.413 ms`** | **`-0.497 ms (+6.0%)`** |
| **`verify_B2_M8`** (`is_decode=False`, nosave / save) | `9.650 ms` / — | **`9.159 ms` / `9.254 ms`** | **`-0.491 ms (+5.4%)`** |
| **`verify_B4_M16`** (`is_decode=False`, nosave / save) | `11.138 ms` / — | **`10.712 ms` / `10.820 ms`** | **`-0.426 ms (+4.0%)`** |
| **`verify_B6_M24`** (`is_decode=False`, nosave / save) | `12.085 ms` / — | **`11.364 ms` / `11.447 ms`** | **`-0.721 ms (+6.3%)`** |
| **`verify_B8_M32`** (`is_decode=False`, nosave / save) | `12.174 ms` / — | **`11.647 ms` / `11.706 ms`** | **`-0.527 ms (+4.5%)`** |

### 8.3 Live GPU Regression & End-to-End HTTP 2-Rep Benchmark (`chunk=16384`, `max_seqs=128`)

- **GPU Correctness Regression (`8/8 PASSED` in `245.10s` on `8 × BW1000_H`)**: `worker/tests/phase3/test_dcu_qwen4_phase5_gpu.py` (swizzled MMAC `M=16..128` + `M=129 torch._grouped_mm` + `gdn_prefill_reg_splitv` `num_seqs=1..17` + TP4/TP8 80-step async `2shot_db`) + `test_dcu_qwen4_phase4_gpu.py` (FP32 kernels + TP4/TP8 real-weight determinism) + `test_dcu_qwen4_phase3_gpu.py` (7/7 MTP/APC scenarios).

- **Exact-Token End-to-End HTTP 2-Rep Benchmark (`avg_in` verified strictly `== 128 / 512 / 2560` via tokenizer + live chat-template calibration; `in2560` exercises sparse QSA `seq > 2051`)**:

| Scenario (`avg_in == target`, `o128` except `in2560` `o64`) | `TP8 Base` TPS / TPOT / P99 | `TP8 MTP-3 cap=8+APC` TPS / TPOT / P99 | `TP8 MTP-3 cap=4` TPS / TPOT / P99 | `TP4×2 NUMA-pinned` TPS / TPOT / P99 |
|---|---:|---:|---:|---:|
| `in128_c1` (`avg_in=128`) | `157.74` / `6.04` / `7.25 ms` | **`196.38`** / **`4.64`** / `30.67 ms` | **`234.86`** / **`3.92`** / `40.53 ms` | — |
| `in512_c1` (`avg_in=512`) | `138.44` / `6.14` / `12.18 ms` | **`172.74`** / **`4.73`** / `29.17 ms` | **`183.91`** / **`4.50`** / `18.30 ms` | — |
| `in512_c4` (`avg_in=512`) | `363.64` / `8.50` / `10.27 ms` | **`408.36`** / **`6.91`** / `36.61 ms` | **`428.96`** / **`6.57`** / `32.03 ms` | — |
| `in512_c8` (`avg_in=512`) | `632.82` / `9.46` / `11.90 ms` | **`679.77`** / **`7.88`** / `46.23 ms` | `627.35` / `9.51` / `12.92 ms` | — |
| `in512_c16` (`avg_in=512`) | `962.63` / `12.50` / `15.51 ms` | `979.21` / `11.37` / `14.49 ms` | — | **`1,058.30`** / `11.62` / **`14.01 ms`** |
| `in512_c32` (`avg_in=512`) | `1,532.80` / `14.20` / `20.78 ms` | `1,538.95` / `15.70` / `16.69 ms` | — | **`1,592.38`** / `15.06` / **`18.83 ms`** |
| `in512_c64` (`avg_in=512`) | `2,084.26` / `20.41` / `33.12 ms` | `2,112.48` / `18.14` / `34.03 ms` | `2,106.20` / `19.46` / `31.95 ms` | **`2,522.12`** / `18.59` / **`22.03 ms`** |
| `in512_c128` (`avg_in=512`) | `2,509.29` / `33.49` / `646.26 ms` | — | — | **`3,511.44`** / **`22.84`** / **`38.66 ms`** |
| `in512_c256` (`avg_in=512`) | — | — | — | **`4,255.10`** / **`39.13`** / `560.26 ms` |
| `in2560_c1_o64` (`avg_in=2560`) | **`83.55`** / `6.54` / `7.75 ms` (TTFT `353.75 ms`) | — | — | — |

- **Phase-4-Prompt-Compat Apple-to-Apple Comparison** (identical `3.85 chars/tok` prompt generator as Phase-4, `avg_in=383–395` for `in512` and `1756` for `in2560`): `TP8 MTP-3 cap=8+APC` improved `+4.2%` (`in128_c1`: `208.02 -> 216.77 tok/s`), `+8.6%` (`in512_c1`: `181.22 -> 196.88 tok/s`), and `+9.7%` (`in512_c4`: `389.79 -> 427.71 tok/s`); `TP4×2` improved `+5.8%` at `c64` (`2,389.11 -> 2,526.45 tok/s`, P99 `24.22 -> 20.85 ms`), `+3.3%` at `c128` (`3,480.07 -> 3,594.38 tok/s`), and `+6.1%` at `c256` (`4,168.86 -> 4,424.83 tok/s`, TPOT `44.21 -> 34.20 ms`).

### 8.4 Phase-5.1 Hardening & 5-Round AB/BA Tail-Latency Study (`origin/main` Phase-4 vs Phase-5.1)

- **Long-Run HSW Barrier Wraparound & Arena Partition Hardening**:
  - Replaced unsigned `< seq` barrier polling in `hsw_block_barrier_chan` with RFC-1982 wraparound-safe `hsw_seq_reached(cur, seq)` (`static_cast<int32_t>(cur - seq) >= 0`), eliminating `UINT32_MAX -> 0` rollover hangs/premature passes. Verified on real `TP=4` and `TP=8` silicon (`test_dcu_qwen4_phase5_gpu.py`, `4/4 PASSED` in `87.22s`) by seeding finegrained barrier counters to `0xFFFFFFFA` and crossing `UINT32_MAX -> 0` across interleaved `M=1..512`, `16×` HIPGraph replay, and `80×` unsynchronized async `2shot_db` calls (`0.0` diff vs RCCL).
  - Pinned `HswP2pAllReduce.choose_route` legacy 2-shot ceiling to `min(max_staging_bytes, 14 MiB) // 2` (`<= 7 MiB`) whenever `max_staging_bytes >= 16 MiB`, guaranteeing zero overlap with the fixed `[14.0, 15.5) MiB` double-buffered region even on custom larger arenas (e.g., `18 MiB` / `32 MiB`).
- **5-Round Alternating AB/BA Tail-Latency Study** (`exact_in == min_in == max_in`, `exact_out == 128`, `chunk=16384`, identical seeds per pair):

| Scenario (5-pair AB/BA medians) | Phase-4 TPS | Phase-5.1 TPS | Phase-4 P95 / P99 ITL | Phase-5.1 P95 / P99 ITL | Phase-4 / Phase-5.1 P99.9 ITL |
|---|---:|---:|---:|---:|---:|
| `TP8 BASE in128_c1_o128` | `155.11` | `154.76` | `6.13 / 6.87 ms` | **`6.11 / 6.70 ms`** | `8.09 / 8.33 ms` |
| `TP8 BASE in512_c64_o128` | `2,056.00` | **`2,108.92 (+2.6%)`** | `21.31 / 36.03 ms` | **`21.07 / 31.19 ms (-13.4%)`** | `822.97 / 822.18 ms` |
| `TP8 cap8+APC in512_c8_o128` | `654.96` | **`699.91 (+6.9%)`** | `23.37 / 40.35 ms` | **`20.70 / 33.56 ms (-16.8%)`** | `41.71 / 41.75 ms` |
| `TP8 cap8+APC in512_c64_o128` | `2,059.07` | **`2,099.55 (+2.0%)`** | `19.85 / 25.92 ms` | **`19.55 / 23.52 ms (-9.3%)`** | `834.82 / 835.18 ms` |

- Note on `c=64` tail spikes: Both Phase-4 and Phase-5.1 exhibit `~822–835 ms` `P99.9 / max ITL` at `c=64, in=512` because `64 × 512 = 32,768` burst prefill tokens split into two `16,384`-token prefill chunks (chunk-2 insertion during early decode; Phase-4 itself recorded `P99 = 276.55 ms` on pair 1). Across all 5 controlled AB/BA pairs, Phase-5.1 is strictly equal or lower in both P95 and P99 ITL on all 4 scenarios while delivering `+2.0%..+6.9%` higher median throughput at `c=8..64`.
