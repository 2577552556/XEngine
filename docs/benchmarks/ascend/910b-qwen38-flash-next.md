# Qwen3.8-Flash-Next on Huawei Ascend 910B4：`xengine` 与 `vllm-ascend` 头对头实测报告（2026-12-23）

本报告沿用 `docs/benchmarks/ascend/910c-qwen38-flash-next.md` 的环境描述方式、负载口径与指标定义，在同一台 `8 × Ascend 910B4-1` 机器上、同一 INT8 w8a8 检查点上，给出 `xengine`（含 `#138` 修复后的 `NPUGraph=1` 默认图模式及 `NPUGraph=0` eager 对照）与 `vllm-ascend 0.32.0rc1` 的可复现实测数据。

> **复测说明（2026-12-23 更新）**：
> 1. **#136 NPUGraph 终止步挂死已在 `#138` 修复并合入 `main`**：此前 `v1.7.5-ascend` 只能通过 `XENGINE_ASCEND_ENABLE_NPUGRAPH=0` 规避（见第 4 节排障记录）；合入 `#138` 后，`NPUGraph=1`（`fia_dec=1`）全并发零故障跑通。
> 2. **同提交 `main`（`9239ba1`）MTP-3 与无 MTP 对照复测**：在同机、同权重、同提交 `9239ba1`、同 `--require-usage` 客户端下完成两组全并发 `c=1/8/32/64/128`（各 `466/0` 零故障）：
>    - **无 MTP（`spec=none`）**：`105.7 / 511.6 / 1,113.0 / 1,516.6 / 1,825.3 tok/s`（vs `vllm-ascend` **`2.39×–3.29×`**，冷启动 `99 s`）；
>    - **开启 MTP-3（`spec=mtp`）**：`188.3 / 706.5 / 1,377.8 / 1,615.1 / 1,825.7 tok/s`（vs `vllm-ascend` **`2.39×–5.87×`**，同提交相对无 MTP 增益 **`+78.2% / +38.1% / +23.8% / +6.5% / +0.0%`**，`c=1` TPOT `4.82 ms`，冷启动 `171 s`）。
> 3. **基准客户端口径已校准**：`scripts/bench_openai_stream.py` 已修复 SSE 事件计数、断流漏判、错误事件漏判与多轮失败统计问题，实测均开启 `--require-usage`（强制使用服务端 `usage.completion_tokens`，校验非空 `finish_reason` + `[DONE]`，并汇总全部实测轮次成功/失败数）。

## 1. 环境与测试方法

- **硬件**：`8 × Huawei Ascend 910B4-1`（Atlas A2 代，每 die 20 AI Cube / 40 AI Vector，64 GiB HBM，`npu-smi` 报告 65,536 MiB）
- **系统**：openEuler 22.03 SP4，Linux 5.10，驱动 25.5.0，CANN 9.2.1，SELinux Enforcing，cgroup v1，192 CPU 核
- **模型**：`Qwen3.8-Flash-Next-w8a8-mtp`（挂载为容器内 `/weights`，宿主机路径记作 `<MODEL_DIR>`；`Qwen4ExpForConditionalGeneration`，`model_type=qwen4_exp`，48 层，INT8 权重量化，234 GB，66 分片，含 MTP 权重）
- **引擎 A0（`main` 图模式 + MTP-3，最高性能）**：`xengine` `main`（`9239ba1`，含 `#138` 及 Ascend 910B4 MTP 融合验证优化）；`TP=8 EP=8`，`--max-model-len 4096`，`--num-kv-pages 8192`，`--no-enable-prefix-caching`，`--speculative-method mtp`（`k=3`），`XENGINE_ASCEND_ENABLE_NPUGRAPH=1`（`fia_dec=1`），冷启动 `171 s`
- **引擎 A1（同提交 `main` 图模式，无 MTP 对照）**：同提交 `xengine` `main`（`9239ba1`）；同参数，仅改为 `--speculative-method none`，`XENGINE_ASCEND_ENABLE_NPUGRAPH=1`（`fia_dec=1`），冷启动 `99 s`（与此前 `v1.7.5-ascend + #138` 实测误差在 `±1.5%` 内）
- **引擎 A2（eager 对照）**：同引擎与参数，仅设 `XENGINE_ASCEND_ENABLE_NPUGRAPH=0`
- **引擎 B**：`vllm 0.32.0` + `vllm-ascend 0.32.0rc1`（镜像 `quay.io/ascend/vllm-ascend:v0.32.0rc1`）；`TP=8`，`--max-model-len 4096`，`--gpu-memory-utilization 0.80`，`--max-num-seqs 128`，`--max-num-batched-tokens 4096`，`--no-enable-prefix-caching`
- **共同运行时**：`TASK_QUEUE_ENABLE=1`；vLLM 侧另设 `HCCL_BUFFSIZE=512`、`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`
- **负载与口径**：固定中文提示词（`646` token，xengine 侧分词 `616` token）；并发 `c=1/8/32/64/128`；每档预热 1 轮 + 实测 2 轮取均值；贪心解码（`temperature=0.0`），`max_tokens=128`。全部请求使用 `scripts/bench_openai_stream.py --require-usage`，携带 `"stream_options": {"include_usage": true}`：
  - `Output TPS` = 所有成功请求服务端 `usage.completion_tokens` 之和 / 墙钟时间（本轮实测三组引擎均 100% 命中 `token_sources=["usage"]`、`avg_out_tokens=128.0`）
  - `TTFT` = 请求发出到收到首个带内容/思考分片的耗时（中位数）
  - `TPOT` = `(结束时间 - TTFT) / (completion_tokens - 1)`（均值）
  - `P99 ITL` = 相邻输出分片到达间隔的 99 分位
  - 完整性校验：强制要求收到非空 `finish_reason` 与 `data: [DONE]`，无 SSE error 事件；`ok/fail` 汇总全部 2 轮实测计数（例如 `c=128` 两轮共 `256` 次请求记为 `256/0`）
- **精度口径**：本机两个引擎加载同一份 INT8 w8a8 检查点（vLLM：`quantization=ascend`, `dtype=torch.bfloat16`；xengine：`moe=mix_w8a8`, `dynquant=aclnn`），为同精度头对头对比；而 910C 报告中 `xengine` 为 INT8、`vllm-ascend 0.34.0` 为 BF16。

## 2. 启动时间与显存占用

| 项目 | `xengine`（`9239ba1`, `MTP-3`） | `xengine`（`9239ba1`, 无 MTP） | `xengine`（`NPUGraph=0`, eager） | `vllm-ascend`（`0.32.0rc1`） |
| :--- | ---: | ---: | ---: | ---: |
| 冷启动（容器启动 → 引擎就绪） | `171 s`（含 MTP 图捕获） | **`99 s`**（`v1.7.5 + #138` 为 `98 s`） | `86 s`（引擎内部 `68.5 s`） | `745 s` |
| 每 die HBM 占用 | — | `44,858 MiB` / `65,536`（`68.4%`） | `36,672 MiB` / `65,536`（`56.0%`） | `~54.2 GiB` / `65.5`（`82.7%`） |
| 可用 KV 缓存 | `8192` 页（`131,072` token） | `8192` 页（`131,072` token） | `8192` 页（`131,072` token） | `18.26 GiB` |

`xengine` 开启全桶 `NPUGraph`（`decode_buckets=[1..128]` + `prefill_buckets`）后的冷启动在无 MTP 下仅需 `99 s`（`v1.7.5 + #138` 复测为 `98 s`），比 `vllm-ascend 0.32.0rc1`（`745 s`）快 **`7.5×`**；开启 MTP-3 图捕获后为 `171 s`，仍快 **`4.4×`**，且每 die HBM 占用更低（`68.4%` vs `82.7%`）。

## 3. 前置环境坑点

1. **podman 默认进程数上限（`pids_limit=2048`）**：在 192 核 openEuler 宿主机上，vLLM 8 卡分布式启动会触发线程数超限，且异常常被上层包装成 `RuntimeError: cancelled`。必须显式传递 `--pids-limit=-1`。
2. **SELinux 与网络参数**：宿主机为 SELinux Enforcing 且 CNI 桥接不可用，容器需加 `--network=host --ipc=host --security-opt label=disable`。
3. **宿主机 Python 3.9 兼容性**：`scripts/bench_openai_stream.py` 需兼容 openEuler 22.03 自带 Python 3.9，不能使用 3.10+ 专属的 `isinstance(x, A | B)` 或 `zip(..., strict=...)`。

## 4. `#136` 图模式挂死定位与 `#138` 根因修复

### 4.1 原版 `v1.7.5-ascend` 现象与六组单变量隔离

修复前在 `8 × Ascend 910B4-1`（CANN 9.2.1）开启 `NPUGraph=1` 时，解码本身速度很快（~`9 ms/token`），但在序列推进过程中触发无设备报错的等待型挂死（`xengine_serve engine faulted: rank 0 timed out waiting for phase <step>`，8 卡 `aicore`/`aivec` trap 均为 `0`，偶发 `aivec` 异常）：

| 组别 | 变更（27-token 提示词，`max_tokens=64`，全新容器） | 能力探测字段 | 原版 `v1.7.5` 结果 |
| --- | --- | --- | --- |
| A | 自然 EOS（“1+1 等于几”） | `fia_dec=1 npugraph=1` | 挂死，phase 21 |
| B | `HCCL_BUFFSIZE=512` | `fia_dec=1 npugraph=1` | 挂死，phase 64 |
| C | `XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE=AI_CPU` | `fia_dec=1 npugraph=1` | 挂死，phase 64 |
| D | `XENGINE_ASCEND_ENABLE_NPUGRAPH=0` | `fia_dec=0 npugraph=0` | 成功，64 token |
| E | 全新内核编译缓存目录 | `fia_dec=1 npugraph=1` | 挂死，phase 64 |
| F | `--max-model-len 16384` | `fia_dec=1 npugraph=1` | 挂死，phase 64 |

### 4.2 根因与 `#138` 修复

在深度为 1 的 decode 流水线（`STEP_FLAG_NEXT_PREPUBLISHED`）下，`runtime_loop.py` 按 `launch(N) → launch(N+1) → finish(N) → launch(N+2) → ...` 交错调度。原版 `qwen4_ascend.py` 的 `finish(N)` 在 `step N+1` 仍在 NPU 执行时，无条件清零了 `self._fia_has_prev = False` 与 `self._queue_drained = True`，并复用单个 `_fia_prev_done` 事件：
- `launch(N+2)` 的 `fia_update_stream` 跳过等待 `step N+1`，并发改写活跃 NPUGraph 的 FIA 描述符并提前 `ExternalEvent.record(us)`；一旦该信号落在 `step N+1` 图内 `ev.reset(cs)` 之前，就会被清掉导致 `step N+2` 永久卡死在 `ev.wait(cs)`（且并发写活跃描述符可诱发偶发 `aivec` 异常）；
- `launch(N+2)` 的 `unpack_step_inputs` 绕过 `torch_npu` TaskQueue 直接写入默认 ACL 流，抢跑在 `step N+1` 之前。

PR `#138` 引入 `Qwen4AscendPipelineSyncState` 精确追踪 `in_flight_steps` 并双缓冲两个 FIA 完成事件（仅在 `in_flight_steps == 0` 时重置 `queue_drained` 与 `fia_has_prev`）。合入后在默认 `NPUGraph=1, fia_dec=1` 下全部复现用例与高并发压测 0 挂死、0 报错。

## 5. `vllm-ascend 0.32.0rc1` 稳态吞吐与延迟（`--require-usage` 复测）

`TP=8`，`--max-model-len 4096`，`--gpu-memory-utilization 0.80`，`--max-num-seqs 128`，`--max-num-batched-tokens 4096`，关闭前缀缓存与投机解码。每档预热 1 轮 + 实测 2 轮（合计 `699` 请求，两轮实测 `466/0`，全部 `token_sources=["usage"]`、`avg_out_tokens=128.0`）：

| 并发 | Output TPS | 单用户 TPS | TTFT 中位数 | TPOT 均值 | P99 ITL | 两轮合计 `ok/fail` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `32.1` | `32.1` | `510 ms` | `27.33 ms` | `29.3 ms` | `2/0` |
| `c=8` | `164.1` | `20.5` | `1,833 ms` | `36.27 ms` | `44.6 ms` | `16/0` |
| `c=32` | `461.3` | `14.4` | `2,394 ms` | `50.56 ms` | `617.8 ms` | `64/0` |
| `c=64` | `619.9` | `9.7` | `3,767 ms` | `72.58 ms` | `605.6 ms` | `128/0` |
| `c=128` | `764.9` | `6.0` | `7,384 ms` | `108.25 ms` | `649.9 ms` | `256/0` |

## 6. `xengine` 稳态吞吐与延迟（`--require-usage` 复测）

### 6.0 `xengine`（`main` `9239ba1`，`NPUGraph=1` + `MTP-3`）

同机、同权重、同参数（仅将 `--speculative-method none` 改为 `--speculative-method mtp`，冷启动 `171 s`），每档预热 1 轮 + 实测 2 轮（两轮实测合计 `466/0`，100% `token_sources=["usage"]`、`avg_out_tokens=128.0`）：

| 并发 | Output TPS | 单用户 TPS | TTFT 中位数 | TPOT 均值 | P99 ITL | 两轮合计 `ok/fail` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | **`188.3`** | **`188.3`** | `72 ms` | **`4.82 ms`** | `12.8 ms` | `2/0` |
| `c=8` | **`706.5`** | **`88.3`** | **`262 ms`** | **`8.70 ms`** | **`23.2 ms`** | `16/0` |
| `c=32` | **`1,377.8`** | **`43.1`** | `714 ms` | **`16.26 ms`** | `236.9 ms` | `64/0` |
| `c=64` | **`1,615.1`** | **`25.2`** | `1,309 ms` | **`26.61 ms`** | `278.3 ms` | `128/0` |
| `c=128` | **`1,825.7`** | **`14.3`** | `2,670 ms` | **`44.11 ms`** | `315.2 ms` | `256/0` |

### 6.1 `xengine`（同提交 `main` `9239ba1`，`NPUGraph=1`, `fia_dec=1`, 无 MTP）

与 6.0 使用**同一提交 `9239ba1`**、同机同权重同参数（仅设为 `--speculative-method none`，冷启动 `99 s`），每档预热 1 轮 + 实测 2 轮（两轮实测合计 `466/0`，100% `token_sources=["usage"]`、`avg_out_tokens=128.0`）：

| 并发 | Output TPS | 单用户 TPS | TTFT 中位数 | TPOT 均值 | P99 ITL | 两轮合计 `ok/fail` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | **`105.7`** | **`105.7`** | **`67 ms`** | **`9.01 ms`** | **`9.3 ms`** | `2/0` |
| `c=8` | **`511.6`** | **`63.9`** | **`274 ms`** | **`13.65 ms`** | **`26.4 ms`** | `16/0` |
| `c=32` | **`1,113.0`** | **`34.8`** | **`730 ms`** | **`23.21 ms`** | **`233.4 ms`** | `64/0` |
| `c=64` | **`1,516.6`** | **`23.7`** | **`1,133 ms`** | **`32.04 ms`** | **`241.8 ms`** | `128/0` |
| `c=128` | **`1,825.3`** | **`14.3`** | **`2,397 ms`** | **`49.54 ms`** | **`255.9 ms`** | `256/0` |

### 6.2 `xengine`（`NPUGraph=0`, eager 模式对照）

同一负载与客户端，`XENGINE_ASCEND_ENABLE_NPUGRAPH=0`（两轮实测 `466/0`，`token_sources=["usage"]`、`avg_out_tokens=128.0`）：

| 并发 | Output TPS | 单用户 TPS | TTFT 中位数 | TPOT 均值 | P99 ITL | 两轮合计 `ok/fail` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `29.2` | `29.2` | `58 ms` | `34.06 ms` | `41.6 ms` | `2/0` |
| `c=8` | `194.9` | `24.4` | `256 ms` | `39.58 ms` | `77.5 ms` | `16/0` |
| `c=32` | `531.0` | `16.6` | `800 ms` | `53.91 ms` | `258.8 ms` | `64/0` |
| `c=64` | `852.1` | `13.3` | `1,340 ms` | `62.72 ms` | `271.7 ms` | `128/0` |
| `c=128` | `1,239.1` | `9.7` | `2,772 ms` | `77.61 ms` | `290.6 ms` | `256/0` |

## 7. 两引擎头对头（同机、同模型、同精度、同 `--require-usage` 客户端）

| 并发 | `vllm-ascend 0.32` TPS | `xengine` eager TPS | `xengine` (`9239ba1`, 无 MTP) TPS | **`xengine` (`9239ba1`, `MTP-3`) TPS** | `MTP-3` vs `vllm` | 同提交 `MTP-3` vs 无 MTP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `32.1` | `29.2` | `105.7` (`3.29×`) | **`188.3`** | **`5.87×`** | **`1.78×` (`+78.2%`)** |
| `c=8` | `164.1` | `194.9` | `511.6` (`3.12×`) | **`706.5`** | **`4.31×`** | **`1.38×` (`+38.1%`)** |
| `c=32` | `461.3` | `531.0` | `1,113.0` (`2.41×`) | **`1,377.8`** | **`2.99×`** | **`1.24×` (`+23.8%`)** |
| `c=64` | `619.9` | `852.1` | `1,516.6` (`2.45×`) | **`1,615.1`** | **`2.61×`** | **`1.06×` (`+6.5%`)** |
| `c=128` | `764.9` | `1,239.1` | `1,825.3` (`2.39×`) | **`1,825.7`** | **`2.39×`** | **`1.00×` (`+0.0%`)** |

| 关键延迟指标 | **`xengine` (`9239ba1`, `MTP-3`)** | `xengine` (`9239ba1`, 无 MTP) | `vllm-ascend 0.32` | 对比（`MTP-3` vs `vllm`） |
| :--- | ---: | ---: | ---: | :--- |
| `c=1` TTFT / TPOT / P99 ITL | `72 ms` / **`4.82 ms`** / `12.8 ms` | **`67 ms`** / `9.01 ms` / **`9.3 ms`** | `510 ms` / `27.33 ms` / `29.3 ms` | TTFT 快 **`7.1×`**，TPOT 快 **`5.67×`** |
| `c=8` TTFT / TPOT / P99 ITL | **`262 ms`** / **`8.70 ms`** / **`23.2 ms`** | `274 ms` / `13.65 ms` / `26.4 ms` | `1,833 ms` / `36.27 ms` / `44.6 ms` | TTFT 快 **`7.0×`**，TPOT 快 **`4.17×`** |
| `c=32` TTFT / TPOT / P99 ITL | **`714 ms`** / **`16.26 ms`** / `236.9 ms` | `730 ms` / `23.21 ms` / **`233.4 ms`** | `2,394 ms` / `50.56 ms` / `617.8 ms` | TTFT 快 **`3.4×`**，TPOT 快 **`3.11×`** |
| `c=64` TTFT / TPOT / P99 ITL | `1,309 ms` / **`26.61 ms`** / `278.3 ms` | **`1,133 ms`** / `32.04 ms` / **`241.8 ms`** | `3,767 ms` / `72.58 ms` / `605.6 ms` | TTFT 快 **`2.9×`**，TPOT 快 **`2.73×`** |
| `c=128` TTFT / TPOT / P99 ITL | `2,670 ms` / **`44.11 ms`** / `315.2 ms` | **`2,397 ms`** / `49.54 ms` / **`255.9 ms`** | `7,384 ms` / `108.25 ms` / `649.9 ms` | TTFT 快 **`2.8×`**，TPOT 快 **`2.45×`** |

核心对比结论：
1. **无 MTP 同配置对比**：在同提交 `9239ba1`（`NPUGraph=1`）下，`xengine` 在全部 5 档并发、所有吞吐与延迟指标上全面领先 `vllm-ascend 0.32.0rc1`：Output TPS 领先 **`2.39×–3.29×`**，TTFT 快 **`3.1×–7.6×`**，TPOT 快 **`2.19×–3.03×`**，P99 ITL 低 **`1.7×–3.2×`**。
2. **同提交开启 MTP-3 收益归因**：与 `vllm-ascend 0.32.0rc1` 开 MTP-3 倒退 `55%–68%` 相反，同提交 `9239ba1` 开启 MTP-3 在 `c=1/8/32/64` 分别带来 **`+78.2%` / `+38.1%` / `+23.8%` / `+6.5%`** 的净吞吐增益，对 `vllm-ascend` 领先扩大至 **`2.39×–5.87×`**（单并发 `188.3 tok/s`，TPOT `4.82 ms`），在 `c=128` 高并发下保持吞吐持平（`1,825.7` vs `1,825.3 tok/s`）且 TPOT 从 `49.54 ms` 降至 **`44.11 ms`**（`-11.0%`）。
3. **相比修复前的 eager 规避方案**：`NPUGraph=1` 带来了 **`1.47×–3.62×`** 的全档吞吐提升，叠加 MTP-3 后单并发从 `29.2` 跃升至 **`188.3 tok/s`**（`6.45×`）。

## 8. MTP 投机解码（`vllm-ascend` 历史对照）

模型自带 MTP 权重（`text_config.mtp.num_hidden_layers=1`）。此前在同机以 `--speculative-config '{"method":"mtp","num_speculative_tokens":3}'` 实测（接受率 `59.7%`，平均每次投递接受 `1.79` token，服务端 `/metrics` 前后差分统计）：
- `c=1/8/32/64` 吞吐均较关闭 MTP 下降 `55%–68%`（且 `max_num_scheduled_tokens` 被压至 `2048`），延迟全面恶化。
- 结论：在 910B4 上不建议对 `vllm-ascend 0.32.0rc1` 启用 MTP-3。

## 9. 与 910C 最新 `--require-usage` 报告的跨机参考对照

对照 `docs/benchmarks/ascend/910c-qwen38-flash-next.md`（PR `#144` 使用同一 `scripts/bench_openai_stream.py --require-usage` 复测的 8-Die `xengine` online `mix_w8a8` 数据）：

| 并发 | 910C `mix_w8a8` (无 MTP) | 910B4 `w8a8` (无 MTP) | 无 MTP 差异 | 910C `mix_w8a8` (`MTP-3`) | 910B4 `w8a8` (`MTP-3`) | `MTP-3` 差异 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `99.3` | `105.7` | `+6.4%` | `184.4` | `188.3` | `+2.1%` |
| `c=8` | `536.4` | `511.6` | `-4.6%` | `738.6` | `706.5` | `-4.3%` |
| `c=32` | `1,158.8` | `1,113.0` | `-4.0%` | `1,313.0` | `1,377.8` | `+4.9%` |
| `c=64` | `1,514.5` | `1,516.6` | `+0.1%` | `1,785.3` | `1,615.1` | `-9.5%` |

> **跨机口径说明**：910B4 加载预量化 ModelSlim INT8 `w8a8` 检查点（CANN `9.2.1`，`max_model_len=4096`），而 910C 加载 `336 GiB` BF16 检查点并在启动时在线量化 MoE 为 `mix_w8a8`（CANN `9.3.0-beta.1`，MTP-3 档 `max_model_len=16384`）。两者在量化方式、CANN 版本与上下文配置上存在差异，上表仅作量级参考，不能直接归因于硬件性能差异。

## 10. 复现方式

### `xengine`（`main` 含 `#138`，默认 `NPUGraph=1`）

```bash
podman run -d --name xengine-qwen --network=host --ipc=host --pids-limit=-1 \
  --stop-timeout 30 --ulimit memlock=-1 --security-opt label=disable --no-healthcheck \
  -e PYTHONPATH=/opt/xengine/worker \
  -e XENGINE_PYTHON=/usr/local/python3.12.16/bin/python3 \
  -e XENGINE_WORKER_ROOT=/opt/xengine/worker -e XENGINE_BACKEND=ascend \
  -e WORLD_SIZE=8 -e TASK_QUEUE_ENABLE=1 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v <MODEL_DIR>:/weights:ro \
  --entrypoint /usr/local/bin/xe-server <XENGINE_ASCEND_IMAGE> \
  serve --host 127.0.0.1 --port 8000 --model-dir /weights --served-model-name qwen38 \
    --world-size 8 --max-model-len 4096 --num-kv-pages 8192 \
    --no-enable-prefix-caching --speculative-method none
```

### `vllm-ascend 0.32.0rc1`

```bash
podman run -d --name vllm-qwen --network=host --ipc=host --pids-limit=-1 \
  --ulimit memlock=-1 --security-opt label=disable --no-healthcheck \
  -e TASK_QUEUE_ENABLE=1 -e HCCL_BUFFSIZE=512 \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v <MODEL_DIR>:/weights:ro \
  --entrypoint /bin/bash quay.io/ascend/vllm-ascend:v0.32.0rc1 \
  -lc 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec vllm serve /weights \
    --served-model-name qwen38 --tensor-parallel-size 8 --max-model-len 4096 \
    --gpu-memory-utilization 0.80 --max-num-seqs 128 --max-num-batched-tokens 4096 \
    --no-enable-prefix-caching --trust-remote-code'
```

### 基准客户端（严格 usage 与完整性校验）

```bash
python3 scripts/bench_openai_stream.py \
  --base-url http://127.0.0.1:8000 \
  --model qwen38 \
  --concurrency 1 8 32 64 128 \
  --max-tokens 128 \
  --rounds 2 \
  --require-usage
```

## 11. 结论

1. **`#136` 已由 `#138` 彻底修复**：在 `8 × Ascend 910B4-1`（CANN 9.2.1）上默认开启 `NPUGraph=1`（`fia_dec=1`）已完全稳定，无论无 MTP 还是开启 MTP-3，五档 `699` 次请求均零超时、零报错。
2. **校准 `usage.completion_tokens` 口径后的同精度头对头结论（同提交 `9239ba1`）**：
   - 无 MTP：`xengine`（`NPUGraph=1`）在 `c=1/8/32/64/128` 吞吐领先 `vllm-ascend 0.32.0rc1` **`2.39×–3.29×`**（`105.7–1,825.3 tok/s`），冷启动快 **`7.5×`**（`99 s` vs `745 s`），HBM 占用更低（`68.4%` vs `82.7%`）。
   - 开启 MTP-3：`xengine`（`9239ba1`）在 `c=1/8/32/64/128` 吞吐进一步提升至 **`188.3 / 706.5 / 1,377.8 / 1,615.1 / 1,825.7 tok/s`**，同提交相对无 MTP 净增益 **`+78.2% / +38.1% / +23.8% / +6.5% / +0.0%`**，领先 `vllm-ascend 0.32.0rc1` **`2.39×–5.87×`**（`c=1` TPOT `4.82 ms`），整体处于与 910C（PR `#144` `mix_w8a8`）同一量级。
3. **基准脚本已加固并纳入自动化单测**：`scripts/bench_openai_stream.py` 移除了禁止的 `# noqa: BLE001`，默认开启 `stream_options.include_usage=true` 并支持 `--require-usage`，强制校验 `finish_reason` + `[DONE]` 与服务端错误事件，准确累加全部实测轮次失败数，并通过 `ruff` 与 `worker/tests/test_bench_openai_stream.py` + `worker/tests/test_hotpath_ast_guards.py` 验证。
