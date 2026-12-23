# Qwen3.8-Flash-Next on Huawei Ascend 910C: `xengine` vs `vllm-ascend 0.34.0` (Updated 2026-12-23)

> **2026-12-23 Same-Precision Re-Benchmark (`EeroEternal/XEngine#139`)**:
> The original 2026-12-08 Section 2 table compared `vllm-ascend 0.34.0` running **BF16** weights against `xengine` running **online-quantized `mix_w8a8` / `w8a8_gmm`** MoE weights (both loaded from the same 336 GiB BF16 checkpoint on the 910C node, where no pre-quantized Qwen3.8 W8A8 checkpoint is present). Because BF16 and W8A8 differ in weight footprint, matmul throughput, and numerical path, Section 2 now reports **same-precision BF16 vs BF16** head-to-head results (both **No-MTP** and **MTP-3**) alongside an explicit **same-engine online `mix_w8a8` precision ablation** measured with the hardened streaming client (`scripts/bench_openai_stream.py --require-usage`). For a same-precision **INT8 W8A8 vs INT8 W8A8** comparison on a pre-quantized `Qwen3.8-Flash-Next-w8a8-mtp` checkpoint, see [`910b-qwen38-flash-next.md`](./910b-qwen38-flash-next.md).

## 1. Environment & Methodology

- **Hardware**: `16 × Huawei Ascend 910C` (`Ascend910_9392`, 24 AIC / 48 AIV cores, 64 GiB HBM / `65,536 MiB` per die)
- **Runtime**: CANN `9.3.0-beta.1`, `HCCL_BUFFSIZE=512`, `TASK_QUEUE_ENABLE=1`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`
- **Model & Checkpoint Precision**: `Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration`, 48 layers: 36 GatedDeltaNet + 12 QSA, `H=2560`, `hc_hidden=10240`, `E=512`, `top_k=10`, `I=640`, PLE + MTP-3). **On-node checkpoint is 336 GiB `BF16` (`dtype=bfloat16`)**; no pre-quantized Qwen3.8 W8A8 checkpoint is present on the 910C host.
- **Weight Precision per Engine Configuration (Explicit)**:
  - **`vllm-ascend 0.34.0` (`BF16`)**: `vllm 0.34.0` + `vllm-ascend 0.34.0rc1` (`torch 2.10.0`, `torch-npu 2.10.0.post7`). Runs **100% BF16** weights (`quantization=None`, dense + MoE + MTP in BF16), `LightningIndexerV2`, `GBSA`, and 9-bucket `PIECEWISE ACLGraph` (`[1,2,4,8,16,32,64,128,256]`).
    - *ACLGraph & GBSA caveat*: Default 61-bucket ACLGraph exhausted hardware Notify resources (`EE1023`) on bucket #48, and experimental `gbsa_union` (`blockShapeX=8`) failed on CANN `9.3.0-beta.1` (`EZ1001`); `vllm-ascend` was configured with 9 capture sizes covering all benchmark concurrencies and a read-only `PYTHONPATH` fallback to stock `qsa_gbsa_attention` (`blockShapeX=1`).
    - *W8A8 note*: `vllm-ascend 0.34.0` supports ModelSlim pre-quantized checkpoints (`--quantization ascend`), not online BF16→W8A8 MoE quantization from a BF16 checkpoint.
  - **`xengine` Pure `BF16` (`bf16_gmm`)**: `xengine` `main` (`XENGINE_ASCEND_MOE_BACKEND=grouped_matmul`, `npu_moe_init_routing_v2` + BF16 `npu_grouped_matmul`, `NPUGraph=1`, `fia_dec=1`, AOT Ascend C ops).
    - **No-MTP (`spec=none`)**: **100% BF16** across all 48 backbone layers, all 512 routed MoE experts, shared experts, PLE, and `lm_head` (zero W8A8 weights anywhere).
    - **MTP-3 (`spec=mtp:3`)**: **BF16** across all 48 backbone layers + MTP layer 0 (dense and MoE `bf16_gmm`); note that `Qwen4MtpAscendRunner._init_w8a8_lm_head()` retains an internal online W8A8 projection for the single draft MTP `lm_head` matrix (~80 MiB/die), while target verification `lm_head` and all 49 MoE/attention layers run in BF16.
  - **`xengine` Online `mix_w8a8` (Cross-Precision Ablation)**: Default `xengine` (`XENGINE_ASCEND_MOE_BACKEND=mix_w8a8`). Loads the **same 336 GiB BF16 checkpoint** from disk and **online-quantizes the 512 routed MoE experts to INT8 W8A8** during startup while keeping dense layers, shared experts, and target `lm_head` in BF16.
- **Topologies & Aligned Client Methodology (2026-12-23 Re-Benchmark)**:
  - **8-Die `TP=8 / EP=8`** (dies `0..7`), `--no-enable-prefix-caching`, greedy `temperature=0.0`, `max_tokens=128`, fixed Chinese prompt (`646` prompt tokens in `vllm-ascend`, `616` in `xengine`), `c=1, 8, 32, 64` (1 warmup round + 2 measured rounds per concurrency).
  - **Strict Client Accounting**: All 6 configurations in Section 2 were measured with `scripts/bench_openai_stream.py --require-usage` (`stream_options.include_usage=true`, enforcing `usage.completion_tokens`, non-empty `finish_reason in {"stop","length"}`, `[DONE]`, and zero failed requests across all rounds; every configuration recorded `0` failures, `token_sources=["usage"]`, `avg_out_tokens=128.0`).
  - **Full-node scaling (Sections 3, 5, 6)**: **16-Die `2 × TP=8`** (`xengine` online `mix_w8a8` + MTP-3).

## 2. 8-Die TP=8 Head-to-Head Results (2026-12-23, `--require-usage`)

### 2.1 Same-Precision `BF16` vs `BF16` — No-MTP (100% Pure BF16 on Both Engines)

Matched configuration on both engines: `8-Die TP=8 / EP=8`, `max_model_len=4096`, `max_step_tokens / max_num_batched_tokens=4096`, `max_seqs / max_num_seqs=64`, `--no-enable-prefix-caching`, `spec=none`. Right-hand column holds `xengine` fixed and switches only `bf16_gmm` → online `mix_w8a8` to isolate the quantization contribution.

| Concurrency / Metric | `vllm-ascend 0.34.0` (**Pure BF16**, 9-bucket ACLGraph) | `xengine` `bf16_gmm` (**100% Pure BF16**, NPUGraph) | **Same-Precision BF16 (`xengine` vs `vllm-ascend`)** | `xengine` Online `mix_w8a8` *(Cross-Precision Ablation)* | Online `mix_w8a8` vs `xengine` BF16 *(Quant Delta)* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Weight Precision** | **BF16 (100%)** | **BF16 (100%)** | **Same precision (BF16)** | BF16 dense + **online INT8 MoE** | MoE BF16 → INT8 |
| **Cold Startup** | `224.6 s` | **`64.6 s`** (`58.3 s` internal) | **`3.48×` faster** *(pure engine)* | `23.9 s` (`17.3 s` internal) | **`2.71×` faster** (`-40.7 s`) |
| **HBM Usage / Die (post-bench)** | **`57.8 GiB`** (`90.4%`, `59,215 MiB`) | `61.1 GiB` (`95.4%`, `62,540 MiB`) | **`+3.3 GiB/die`** (`+5.0 pp`) | **`46.5 GiB`** (`72.6%`, `47,565 MiB`) | **`-14.6 GiB/die`** (`-22.9 pp`) |
| **`c=1` Steady (`out_tps` / `per_user`)** | `20.1` / `20.1 tok/s` | **`93.1`** / **`93.1 tok/s`** | **`4.64×`** | `99.3` / `99.3 tok/s` *(4.95× vs vLLM)* | **`+6.6%`** (`1.07×`) |
| **`c=1` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `309ms` / `47.79ms` / `54.9ms` | **`73ms` / `10.25ms` / `10.7ms`** | TTFT **`-76.4%`**, TPOT **`-78.6%`** | `54ms` / `9.72ms` / `10.9ms` | TTFT `-26.0%`, TPOT `-5.2%` |
| **`c=8` Steady (`out_tps` / `per_user`)** | `143.1` / `17.9 tok/s` | **`429.6`** / **`53.7 tok/s`** | **`3.00×`** | `536.4` / `67.0 tok/s` *(3.75× vs vLLM)* | **`+24.9%`** (`1.25×`) |
| **`c=8` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `664ms` / `50.85ms` / `52.2ms` | **`359ms` / `16.06ms` / `31.9ms`** | TTFT **`-45.9%`**, TPOT **`-68.4%`** | `244ms` / `13.15ms` / `25.7ms` | TTFT `-32.0%`, TPOT `-18.1%` |
| **`c=32` Steady (`out_tps` / `per_user`)** | `483.3` / `15.1 tok/s` | **`893.4`** / **`27.9 tok/s`** | **`1.85×`** | `1,158.8` / `36.2 tok/s` *(2.40× vs vLLM)* | **`+29.7%`** (`1.30×`) |
| **`c=32` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `1411ms` / `54.92ms` / `362.9ms` | **`953ms` / `28.66ms` / `301.7ms`** | TTFT **`-32.5%`**, TPOT **`-47.8%`** | `634ms` / `22.81ms` / `200.2ms` | TTFT `-33.5%`, TPOT `-20.4%` |
| **`c=64` Steady (`out_tps` / `per_user`)** | `309.5` / `4.8 tok/s` | **`1,158.9`** / **`18.1 tok/s`** | **`3.74×`** | `1,514.5` / `23.7 tok/s` *(4.89× vs vLLM)* | **`+30.7%`** (`1.31×`) |
| **`c=64` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `2350ms` / `186.60ms` / `376.0ms` | **`1561ms` / `41.81ms` / `312.6ms`** | TTFT **`-33.6%`**, TPOT **`-77.6%`** | `1038ms` / `33.22ms` / `209.7ms` | TTFT `-33.5%`, TPOT `-20.5%` |
| **Total Measured Requests (`ok/fail`)** | `210/0` (`usage`, `128.0` tok) | `210/0` (`usage`, `128.0` tok) | `0` failures | `210/0` (`usage`, `128.0` tok) | `0` failures |

### 2.2 Same-Precision `BF16` vs `BF16` — Strictly Matched `MTP-3` (`max_model_len=2048`, `max_seqs=32`)

Because BF16 weights leave less HBM headroom alongside `xengine`'s `max_seqs × 4` FP32 GDN MTP save slots and pre-captured NPUGraphs, `xengine` `bf16_gmm` + MTP-3 OOMs 64 GiB/die at `max_seqs=64` (by ~17 MiB during prefill graph capture). To keep **all three MTP-3 columns strictly matched on `max_model_len`, `max_step_tokens / max_num_batched_tokens`, and `max_seqs`**, every engine below runs `8-Die TP=8 / EP=8`, `max_model_len=2048`, `max_step_tokens / max_num_batched_tokens=2048`, `max_seqs / max_num_seqs=32`, `--no-enable-prefix-caching`, `MTP-3` (and `kv_pages=2048` on both `xengine` columns):

| Concurrency / Metric | `vllm-ascend 0.34.0` (**BF16** + MTP-3 + ACLGraph) | `xengine` `bf16_gmm` (**BF16 MoE** + MTP-3\*) | **Same-Precision BF16 (`xengine` vs `vllm-ascend`)** | `xengine` Online `mix_w8a8` + MTP-3 *(Strictly Matched Ablation)* | Online `mix_w8a8` vs `xengine` BF16 *(Quant Delta)* |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Weight Precision** | **BF16 (100%)** | **BF16 backbone/MoE** (\*draft `lm_head` W8A8) | **Same backbone & MoE precision (BF16)** | BF16 dense + **online INT8 MoE** | MoE BF16 → INT8 |
| **Cold Startup** | `230.8 s` | **`63.1 s`** (`56.8 s` internal) | **`3.66×` faster** *(pure engine)* | `24.9 s` (`18.0 s` internal) | **`2.53×` faster** (`-38.2 s`) |
| **HBM Usage / Die (post-bench)** | **`57.6 GiB`** (`90.0%`, `58,992 MiB`) | `62.7 GiB` (`97.9%`, `64,163 MiB`) | **`+5.0 GiB/die`** (`+7.9 pp`) | **`48.2 GiB`** (`75.2%`, `49,314 MiB`) | **`-14.5 GiB/die`** (`-22.7 pp`) |
| **`c=1` Steady (`out_tps` / `per_user`)** | `32.9` / `32.9 tok/s` | **`162.8`** / **`162.8 tok/s`** | **`4.95×`** | `214.1` / `214.1 tok/s` *(6.51× vs vLLM)* | **`+31.5%`** (`1.32×`) |
| **`c=1` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `402ms` / `27.50ms` / `107.3ms` | **`76ms` / `5.61ms` / `15.5ms`** | TTFT **`-81.1%`**, TPOT **`-79.6%`** | `57ms` / `4.32ms` / `13.1ms` | TTFT `-25.0%`, TPOT `-23.0%` |
| **`c=8` Steady (`out_tps` / `per_user`)** | `219.4` / `27.4 tok/s` | **`555.7`** / **`69.5 tok/s`** | **`2.53×`** | `726.9` / `90.9 tok/s` *(3.31× vs vLLM)* | **`+30.8%`** (`1.31×`) |
| **`c=8` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `796ms` / `28.97ms` / `326.9ms` | **`362ms` / `11.06ms` / `87.0ms`** | TTFT **`-54.5%`**, TPOT **`-61.8%`** | `253ms` / `8.70ms` / `72.1ms` | TTFT `-30.1%`, TPOT `-21.3%` |
| **`c=32` Steady (`out_tps` / `per_user`)** | `289.5` / `9.0 tok/s` | **`955.5`** / **`29.9 tok/s`** | **`3.30×`** | `1,211.0` / `37.8 tok/s` *(4.18× vs vLLM)* | **`+26.7%`** (`1.27×`) |
| **`c=32` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `1990ms` / `85.01ms` / `332.3ms` | **`1054ms` / `23.76ms` / `219.7ms`** | TTFT **`-47.0%`**, TPOT **`-72.1%`** | `756ms` / `18.78ms` / `159.0ms` | TTFT `-28.3%`, TPOT `-21.0%` |
| **Total Measured Requests (`ok/fail`)** | `82/0` (`usage`, `44.1–45.9` SSE/req) | `82/0` (`usage`, `127.4` SSE/req) | `0` failures | `82/0` (`usage`, `127.3–128.0` SSE/req) | `0` failures |

#### High-Capacity `MTP-3` Capacity Envelope (`max_model_len=16384`, `max_step_tokens=4096`, `max_seqs=128`, Cross-Precision)

At `16k` context and `max_seqs=128` (`c=64` active batching), `xengine` `bf16_gmm` + MTP-3 does not fit in 64 GiB/die, whereas online `mix_w8a8` unlocks `max_seqs=128` + `16k` long-context tiers alongside `vllm-ascend 0.34.0` BF16 + MTP-3. Because weight precision differs here, treat this table strictly as a **cross-precision capacity comparison** (not a single-variable engine or quantization ablation):

| Concurrency / Metric | `vllm-ascend 0.34.0` (**BF16** + MTP-3, `16k / max_seqs=128`) | `xengine` Online **`mix_w8a8`** + MTP-3 (`16k / max_seqs=128`) | Cross-Precision Ratio *(Engine + Online W8A8)* |
| :--- | ---: | ---: | ---: |
| **Cold Startup / Post-Bench HBM** | `267.8 s` / `58.1 GiB` (`90.7%`) | `35.1 s` / `58.8 GiB` (`91.9%`, `8192` pages) | `7.64×` startup *(cross-precision)* |
| **`c=1` / `c=8` / `c=32` / `c=64` Output TPS** | `33.7` / `225.8` / `307.5` / `490.8 tok/s` | `184.4` / `738.6` / `1,313.0` / `1,785.3 tok/s` | `5.47×` / `3.27×` / `4.27×` / `3.64×` *(cross-precision)* |
| **`c=64` Latency (`TTFT` / `TPOT` / `P99 ITL`)** | `2676ms` / `96.89ms` / `447.7ms` | `1148ms` / `24.00ms` / `243.3ms` | `210/0` vs `210/0` (`usage`, `0` failures) |

### 2.3 Precision Asymmetry & Attribution Breakdown (Answering `#139`)

Holding the hardware, checkpoint (336 GiB BF16), `max_model_len`, `max_step_tokens`, `max_seqs`, and `--require-usage` client identical in Sections 2.1 (`4k / max_seqs=64`, No-MTP) and 2.2 (`2k / max_seqs=32`, MTP-3) directly decomposes **pure engine architecture gains** vs **online `mix_w8a8` quantization gains**:

1. **Per-Die HBM Usage**: **Entirely explained by weight precision, not BF16 memory layout.** In pure BF16, `xengine` uses slightly more HBM than `vllm-ascend` (`61.1` vs `57.8 GiB/die` in No-MTP `4k / max_seqs=64`; `62.7` vs `57.6 GiB/die` in MTP-3 `2k / max_seqs=32`), and BF16 + MTP-3 cannot fit `max_seqs=64` within 64 GiB/die. Switching `xengine` to online `mix_w8a8` at identical topology consistently reclaims **`-14.5` to `-14.6 GiB/die`** (`61.1 → 46.5 GiB` No-MTP; `62.7 → 48.2 GiB` MTP-3), which is what unlocks `max_seqs=128` + `16k` MTP-3 headroom.
2. **Cold Startup**: **Both engine architecture and online quantization contribute.** Reading the exact same 336 GiB BF16 safetensors without MoE weight quantization (100% BF16 in No-MTP; BF16 backbone/MoE with a single W8A8 draft `lm_head` in MTP-3), `xengine` BF16 starts **`3.48×` faster** (No-MTP: `64.6 s` vs `224.6 s`) and **`3.66×` faster** (MTP-3 `2k / max_seqs=32`: `63.1 s` vs `230.8 s`) than `vllm-ascend 0.34.0` (parallel Rust/safetensors loading and zero Python/torch-compile overhead). Holding topology fixed, online `mix_w8a8` provides an additional **`2.53×–2.71×`** startup reduction (`64.6 s → 23.9 s` No-MTP; `63.1 s → 24.9 s` MTP-3) because INT8 packed weights reduce NZ format-conversion and HBM allocation pressure.
3. **Decode & Prefill Throughput**: **Engine architecture accounts for the majority of the speedup; online `mix_w8a8` adds `+6.6%` to `+31.5%` under strictly matched configs.**
   - At **identical BF16 precision and matched topology**, `xengine` leads `vllm-ascend 0.34.0` by **`1.85×–4.64×`** without MTP (`c=1/8/32/64`, 100% pure BF16) and **`2.53×–4.95×`** with MTP-3 (`c=1/8/32`, `2k / max_seqs=32`), with `32%–81%` lower TTFT and `48%–80%` lower TPOT.
   - Holding `xengine` and topology strictly fixed, switching from `bf16_gmm` to online `mix_w8a8` adds **`+6.6%`** (`c=1`) to **`+30.7%`** (`c=64`) without MTP (`4k / max_seqs=64`), and **`+26.7%`** (`c=32`) to **`+31.5%`** (`c=1`) with MTP-3 (`2k / max_seqs=32`), due to halved MoE weight bandwidth and higher Ascend INT8 Cube throughput. *(Note: Section 2.1 No-MTP is the strictest 100% pure-BF16 baseline because MTP-3 `bf16_gmm` retains a single online-W8A8 draft `lm_head` matrix.)*
4. **Numerical Path vs Accuracy Parity**: `mix_w8a8` and `BF16` take distinct numerical paths and are not bit-identical. In addition, the two engines tokenize the chat-formatted benchmark prompt slightly differently (`646` prompt tokens in `vllm-ascend` vs `616` in `xengine`), matching the tokenization difference noted in [`910b-qwen38-flash-next.md`](./910b-qwen38-flash-next.md). Note also that with MTP-3 enabled, `vllm-ascend 0.34.0` emits ~2.7–2.9 tokens per SSE event (`avg_sse_events = 44.5–46.6` for `128.0` `usage.completion_tokens`), confirming why `--require-usage` is mandatory for accurate token accounting.
5. **Historical 2026-12-08 Cross-Precision Note**: The initial 2026-12-08 run (pre-`#138`/`#140`, different benchmark client) reported `vllm-ascend 0.34.0` BF16+MTP-3 (`232.0 s` startup, `91%` HBM, `c=1/8/32/64` = `68.8 / 76.1 / 644.7 / 878.3 tok/s`) against `xengine#207` online `mix_w8a8`+MTP-3 (`22.2 s` startup, `81%` HBM, `c=1/8/32/64` = `144.9 / 489.3 / 975.5 / 1160.5 tok/s`). Those cross-precision startup (`10.5×`) and HBM (`-6.5 GiB/die`) comparisons are superseded by the same-precision tables in Sections 2.1–2.2 above.

## 3. 16-Die Full-Node Scaling (`2 × TP=8`, `xengine` Online `mix_w8a8` + MTP-3)

*(Measured with `xengine` default online `mix_w8a8` MoE + MTP-3 from the 336 GiB BF16 checkpoint; single-engine scaling study, not a cross-engine comparison.)*

| Total Concurrency | Aggregate Output (`agg_out_tps`) | Per-User (`tok/s`) | Median TTFT | Mean TPOT | Max P99 ITL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `c=16` (`2 × 8`) | **`1,190.6 tok/s`** | `96.1 tok/s` | `222.9 ms` | `10.41 ms` | `47.2 ms` |
| `c=64` (`2 × 32`) | **`2,608.1 tok/s`** | `52.6 tok/s` | `360.0 ms` | `19.02 ms` | `212.4 ms` |
| `c=128` (`2 × 64`) | **`3,692.4 tok/s`** | `39.5 tok/s` | `494.3 ms` | `25.33 ms` | `255.7 ms` |

## 4. Die-0 Microbenchmark: `mix_w8a8` vs `w8a8_gmm` (`H=2560, I=640, E=512, E_loc=64, K=10`)

*(Both kernels operate on INT8 W8A8 MoE weights on Die 0.)*

| Tokens `T` | `mix_w8a8` (µs) | `w8a8_gmm` (µs) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | `44.0` | `228.4` | **`5.19×`** |
| 4 | `53.0` | `226.8` | **`4.28×`** |
| 8 | `67.5` | `224.3` | **`3.33×`** |
| 16 | `73.1` | `225.5` | **`3.08×`** |
| 32 | `89.1` | `226.0` | **`2.54×`** |
| 64 | `188.6` | `285.1` | **`1.51×`** |
| 128 | `328.2` | `352.8` | **`1.08×`** |
| 256 | `419.8` | `428.7` | **`1.02×`** |
| 512 | `528.5` | `579.7` | **`1.10×`** |
| 1024 | `761.6` | `787.4` | **`1.03×`** |

## 5. High-Concurrency Scaling (`EeroEternal/XEngine#210`, `xengine` Online `mix_w8a8` + MTP-3)

Extended decode NPUGraph buckets (`96, 128, 192, 256`), verify NPUGraph buckets (`96, 128`), compact `save_stride=4` (reclaiming ~7.25 GiB/die HBM), and default `mtp_max_batch_size=128` (all measured with `xengine` online `mix_w8a8` MoE):

| Topology & Concurrency | Aggregate Output (`agg_out_tps`) | Per-User (`tok/s`) | Notes |
| :--- | ---: | ---: | :--- |
| **8-Die TP=8 `c=256`** | **`3,316.8 tok/s`** | `13.0 tok/s` | Full NPUGraph decode (`86%` HBM/die, `mix_w8a8`) |
| **16-Die `2 × TP=8` `c=512`** | **`6,714.7 tok/s`** | `13.1 tok/s` | Linear 2× scaling across 16 dies (`mix_w8a8`) |

## 6. Long-Context, Multi-Turn Agent & `T=4096` Prefill (`#211` + `T=4096` MIX MoE, `xengine` Online `mix_w8a8`)

Added **Hybrid APC** (`--enable-prefix-caching`, `--apc-gdn-node-tokens 256|512|1024`, MTP-3 APC continuity), `c=16` long-context verify/MTP + `c=64` long-context decode NPUGraphs, and **single-launch `T=4096` MIX W8A8 MoE** (`Q4_MIX_MAX_SLOTS=768`, `Q4_MIX_MAX_PER_EXP=1024`, `XSC_CACHE_CAP=4096`, `cos=1.000000`, `max_abs=0.00000` vs `4×1024`):

| Workload | Baseline (`4×1024`, APC OFF) | Optimized (`T=4096` / Hybrid APC) | Improvement |
| :--- | ---: | ---: | :--- |
| **8k Cold Prefill (`c=1`)** | `727.4 ms` (`11,262 pf_tok/s`) | **`644.7 ms`** (**`12,706 pf_tok/s`**) | **`+12.8%` pf_tok/s** |
| **16k Cold Prefill (`c=1`)** | `1,439.6 ms` (`11,381 pf_tok/s`) | **`1,280.3 ms`** (**`12,797 pf_tok/s`**) | **`+12.4%` pf_tok/s** |
| **24k Cold Prefill + Decode (`c=1`)** | `2,145.2 ms` (`191.2 dec_tok/s`) | **`1,962.2 ms`** (**`197.7 dec_tok/s`**) | **`+9.3%` pf**, `198 tok/s` dec |
| **8k Unique-Prefix `c=4`** | `118.9 tok/s` agg, `2,259.8 ms` med TTFT | **`132.9 tok/s`** agg, **`2,048.2 ms`** med TTFT | **`+11.8%` agg**, **`-9.4%` TTFT** |
| **8k 4-Turn Agent — Turn 2..4 Avg TTFT** | `704.3 ms` | **`134.6 ms`** (`node=512`) / **`140.5 ms`** (`node=256`) | **`5.0× – 5.2×` faster** |
| **8k 4-Turn Agent — 4-Turn Total E2E** | `4,686.1 ms` | **`2,821.5 ms`** (`node=256`) | **`-39.8%` E2E** |
| **16k 4-Turn Agent — Turn 2..4 Avg TTFT** | `1,591.8 ms` (Turn 1) | **`181.0 ms`** (`node=256`) | **`8.8×` faster TTFT** |
| **8k Shared-Prefix Concurrent Agents (`c=16`, 8-Die)** | `~11,500 ms` med TTFT | **`576.9 ms`** med TTFT, **`508.1 tok/s`** agg | **`~20×` faster TTFT** |
| **16-Die `c=64` (`2×32`) 8k Shared-Prefix Agents** | Eager (`c=128`: `481.3 tok/s`) | **`1,543.1 tok/s`** agg, **`945.2 ms`** med TTFT, `32.4 tok/s/user` | **`3.2×` vs eager** |
| **16-Die `c=32` (`2×16`) 16k Shared-Prefix Agents** | 512k active ctx | **`1,028.0 tok/s`** agg, **`561.7 ms`** med TTFT, `42.9 tok/s/user` | `3.97s` wall (`16384` KV pages/inst) |
| **16-Die `c=16` (`2×8`) 4-Turn 8k Multi-Turn Agents** | 64 total turns | **`429.3 tok/s`** agg, **`288.0 ms`** med Turn 2..4 TTFT | `7.58s` total wall |

## 7. Key Engineering Wins (`xengine#207`, `#210`, `#211`, `T=4096` MIX MoE)

1. **GDN `conv1d` `CHUNK=256` fix**: Resolved silent truncation of channels `1024..1279` when `conv_dim=1280` (`1280 / 512 = 2`), restoring greedy output-quality parity with `vllm-ascend` BF16 and doubling decode AIV parallelism. *(Note: output-quality parity verifies numerical correctness of the fix, not bit-identity or like-for-like performance comparability between `mix_w8a8` and `BF16`; see Section 2.1–2.3 for same-precision `BF16` vs `BF16` performance comparisons.)*
2. **Single-kernel MIX W8A8 MoE (`T=4096`, `slots=768`, `XSC=4096`)**: Eliminated 4× HBM weight read amplification during 4096-token prefill chunks (MoE `146.2ms -> 108.2ms` per 48L chunk, bit-exact `max_abs=0.00000` vs `4×1024`), lifting 8-Die cold prefill to `12.8k pf_tok/s` while saving `-14.6 GiB/die` HBM vs BF16 MoE (`bf16_gmm`).
3. **Compact `save_stride=4` + High-Concurrency NPUGraphs (`#210`)**: Reclaimed ~7.25 GiB/die HBM and extended NPUGraphs to `c=256` decode / `c=128` verify, reaching `6,714.7 tok/s` on 16-Die (`c=512`).
4. **Hybrid APC + Long-Context Concurrent Agent NPUGraphs (`#211`)**: Enabled full 5-state recurrent prefix caching with MTP-3 continuity and expanded long-context verify/MTP NPUGraphs to `c=16` (`c=64` decode).

## 8. Reproduction Commands (2026-12-23 Same-Precision Run)

### `xengine` Pure BF16 (`XENGINE_ASCEND_MOE_BACKEND=grouped_matmul`)

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_BUFFSIZE=512 TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export XENGINE_ASCEND_MOE_BACKEND=grouped_matmul

# 100% Pure BF16, No-MTP (c=1/8/32/64)
xengine serve --host 127.0.0.1 --port 18920 \
  --model-dir <MODEL_DIR>/Qwen3.8-Flash-Next --served-model-name qwen38 \
  --world-size 8 --max-model-len 4096 --max-step-tokens 4096 \
  --max-seqs 64 --num-kv-pages 4096 --no-enable-prefix-caching \
  --speculative-method none

# BF16 MoE + MTP-3 (c=1/8/32)
xengine serve --host 127.0.0.1 --port 18920 \
  --model-dir <MODEL_DIR>/Qwen3.8-Flash-Next --served-model-name qwen38 \
  --world-size 8 --max-model-len 2048 --max-step-tokens 2048 \
  --max-seqs 32 --num-kv-pages 2048 --no-enable-prefix-caching \
  --speculative-method mtp --num-speculative-tokens 3
```

### `xengine` Online `mix_w8a8` (Precision Ablation)

Same commands with `XENGINE_ASCEND_MOE_BACKEND=mix_w8a8` (No-MTP: `--max-model-len 4096 --max-step-tokens 4096 --max-seqs 64 --num-kv-pages 4096`; strictly matched MTP-3: `--max-model-len 2048 --max-step-tokens 2048 --max-seqs 32 --num-kv-pages 2048`; high-capacity MTP-3: `--max-model-len 16384 --max-step-tokens 4096 --max-seqs 128 --num-kv-pages 8192`).

### `vllm-ascend 0.34.0` Pure BF16

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_BUFFSIZE=512 TASK_QUEUE_ENABLE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
# Plus read-only PYTHONPATH shim falling back from gbsa_union (blockShapeX=8) to stock qsa_gbsa_attention (blockShapeX=1)

# Pure BF16, No-MTP (c=1/8/32/64)
vllm serve <MODEL_DIR>/Qwen3.8-Flash-Next --served-model-name qwen38 \
  --host 127.0.0.1 --port 18930 --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256]}'

# Pure BF16, strictly matched MTP-3 (c=1/8/32):
#   --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 32
#   --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
# Pure BF16, high-capacity MTP-3 (c=1/8/32/64):
#   --max-model-len 16384 --max-num-batched-tokens 4096 --max-num-seqs 128
#   --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

### Benchmark Client (`--require-usage`)

```bash
python3 scripts/bench_openai_stream.py \
  --base-url http://127.0.0.1:<PORT> \
  --model qwen38 \
  --concurrency 1 8 32 64 \
  --max-tokens 128 \
  --rounds 2 \
  --require-usage
```
