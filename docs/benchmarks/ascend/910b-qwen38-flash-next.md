# Qwen3.8-Flash-Next on Huawei Ascend 910B4：`xengine 1.7.7` 与 `vllm-ascend 0.34.0rc1` 头对头实测报告（2026-12-24）

本报告沿用 `docs/benchmarks/ascend/910c-qwen38-flash-next.md` 的环境描述方式、负载口径与指标定义，在同一台 `8 × Ascend 910B4-1` 机器、同一 INT8 w8a8 检查点上，给出 `xengine 1.7.7`（`NPUGraph=1` 默认图模式）与 `vllm-ascend 0.34.0rc1`（vLLM `0.34.0`）的可复现实测数据。

> **本版相对 2026-12-23 版的变化**：
> 1. 被测 `xengine` 版本由 `main 9239ba1`（`v1.7.5` + `#138`）换为正式发布标签 `v1.7.7`（镜像 `xengine/nebula:v1.7.7-ascend910b`），`#138` 已内置，`NPUGraph=1` 稳定。
> 2. 被测 `vllm-ascend` 版本由 `0.32.0rc1` 换为 `0.34.0rc1`；**该镜像的 CANN 同时由 `9.2.1` 升到 `9.3.0`**，因此版本提升不能单独归因于 vLLM。
> 3. 基准客户端换为独立脚本 `bench_v2.py`（`usage.completion_tokens` 计数、`ignore_eos=true`、逐请求校验 `finish_reason` 与 `[DONE]`、保存逐请求 JSONL）。仓库客户端的复测方式见第 12 节。
> 4. 并发档位调整为 `c=1/32/128`；2026-12-23 版的 `c=8/64` 数据保留在 `c=1/32/128` 之外的历史记录中，不与本版主表混算。
> 5. 新增 `vLLM 0.34` 批量参数扫描与尾部延迟分析，并单独给出 MTP 章节。

## 1. 环境与测试方法

- **硬件**：`8 × Huawei Ascend 910B4-1`（Atlas A2 代，每 die 20 AI Cube / 40 AI Vector，64 GiB HBM，`npu-smi` 报告 65,536 MiB）
- **系统**：openEuler 22.03 SP4，Linux 5.10，驱动 25.5.0，`npu-smi 25.5.0`，SELinux Enforcing，cgroup v1，192 CPU 核
- **模型**：`Qwen3.8-Flash-Next-w8a8-mtp`（容器内挂载为 `/weights`，宿主机路径记作 `<MODEL_DIR>`；`Qwen4ExpForConditionalGeneration`，`model_type=qwen4_exp`，48 层（12 层全注意力），hidden `2560`，`num_experts=512`，`num_experts_per_tok=10`，`mtp_num_hidden_layers=1`，INT8 权重量化，234 GB，66 分片）
- **引擎 A（`xengine 1.7.7`，无投机）**：镜像 `crpi-gypmpeezce9cnlw4.cn-hangzhou.personal.cr.aliyuncs.com/xengine/nebula:v1.7.7-ascend910b`（ID `90a54004a139`，标签 `v1.7.7`，提交 `ffa029c`）；`TP=8 EP=8`，`--max-model-len 4096`，`--max-seqs 128`，`--max-step-tokens 4096`，`--max-prefill-chunk 4096`，`--no-enable-prefix-caching`，`--speculative-method none`，`XENGINE_ASCEND_ENABLE_NPUGRAPH=1`（`fia_dec=1`，14 个 decode 桶全部捕获）
- **引擎 A2（`xengine 1.7.7`，MTP）**：同引擎同参数，仅改为 `--speculative-method mtp --num-speculative-tokens 1|3`；KV 固定 `--num-kv-pages 8192`（自动标定会 OOM，见 9.3）
- **引擎 B（`vllm-ascend 0.34.0rc1`）**：镜像 `quay.io/ascend/vllm-ascend:v0.34.0rc1`（ID `e6809470de34`）；`TP=8` + `--enable-expert-parallel`，`--max-model-len 4096`，`--gpu-memory-utilization 0.90`，`--max-num-seqs 128`，`--max-num-batched-tokens 32768`（扫描后选定），`--no-enable-prefix-caching`，默认 `torch.compile` + `npugraph_ex` 图模式（图捕获 `188–189 s`）
- **引擎 B0（`vllm-ascend 0.32.0rc1`，版本对照）**：镜像 `quay.io/ascend/vllm-ascend:v0.32.0rc1`；`TP=8`（部分档位加 `--enable-expert-parallel`），`--gpu-memory-utilization 0.80`，`--max-num-batched-tokens 4096/8192/16384/32768`，`--no-enable-prefix-caching`
- **共同运行时**：`TASK_QUEUE_ENABLE=1`、`HCCL_BUFFSIZE=512`；容器均 `--network=host --ipc=host --security-opt label=disable --no-healthcheck`
- **负载与口径**：固定中文提示词（vLLM 侧 `646` token，xengine 侧分词 `616` token）；并发 `c=1/32/128`；每档预热 1 轮 + 实测 2 轮；贪心解码（`temperature=0.0`），`max_tokens=128`，`ignore_eos=true`，`stream=true`，`stream_options.include_usage=true`：
  - `Output TPS` = 所有成功请求服务端 `usage.completion_tokens` 之和 / 墙钟时间（本版全部运行 `100%` 命中 `usage`，`completion_tokens` 恒为 `128`）
  - `TTFT` = 请求发出到收到首个带内容/思考分片的耗时（中位数）
  - `TPOT` = `(结束时间 - TTFT) / (completion_tokens - 1)`（逐请求后取中位数）
  - `P99 ITL` = 相邻输出分片到达间隔的 `99` 分位
  - 完整性校验：强制要求非空 `finish_reason`、`data: [DONE]`、`completion_tokens == 128`；主对照每轮每个引擎发出 `1 + 32 + 128 = 161` 个请求。两引擎共实测 `161 × 2 × 2 = 644` 次，失败 `0`。另有 `322` 次预热，含预热共 `966` 次
- **为什么按 `usage` 而非 SSE 块计数**：开 MTP 后一个流式块可能携带多个 token，实测 `chunks_per_token` 由 `0.992–1.000` 降至 `0.37–0.57`，按块计数会严重低估吞吐
- **精度口径**：本机两个引擎加载同一份 INT8 w8a8 检查点（vLLM：`quantization=ascend`、`dtype=torch.bfloat16`；xengine：`moe=mix_w8a8`、`dynquant=aclnn`），为同精度头对头对比

### 1.1 配置对齐策略

本报告采用"按引擎最优配置对比"，而非参数字面值对齐。逐项处理如下：

| 参数族 | 处理 | 理由 |
| :--- | :--- | :--- |
| 并行度 | 两侧均 `TP=8` + `EP` | EP 是 MoE 在 vLLM 侧的推荐配置；开启后 vLLM 才达到自身最优 |
| 上下文上限 | 两侧均 `4,096` | 相同 |
| 并发上限 | 两侧均 `128` | 相同 |
| 批量 token 上限 | xengine `4,096`，vLLM `32,768` | 该参数在两侧语义与最优值不同；同值对照见第 5 节，强行取同值会让 vLLM 明显变慢 |
| 显存比例 | xengine 自动标定，vLLM `0.90` | 两侧自动机制不同 |
| 图模式 | 两侧均开启 | 相同 |
| 前缀缓存 | 两侧均关闭 | 相同 |
| 投机解码 | 主表两侧均关闭 | 相同；MTP 单独成章 |

### 1.2 无法对齐的差异

| 项 | 差异 | 影响评估 |
| :--- | :--- | :--- |
| 输入 token 数 | xengine `616`，vLLM `646`，差 `4.9%` | 来源为 xengine 服务端合成 system 帧与 HF 聊天模板前言不同；xengine 无绕过聊天模板的入口。对解码吞吐影响很小，对 TTFT 有约 `5%` 量级影响 |
| **CANN 版本** | vLLM `0.34` 为 `9.3.0`，xengine 为 `9.2.1` | **影响无法分离，是本报告最大的方法学缺口** |
| 批量 token 上限 | `4,096` 对 `32,768` | 已提供同值对照；同值下 vLLM 更慢，说明该参数不可直接等同 |
| KV 容量口径 | xengine `45,056` 页（`720,896` token）对 vLLM 自动分配 | 在 4K 上下文、128 并发下容量均非瓶颈（xengine 用 `8,192` 页与 `45,056` 页差异 `≤1.5%`），影响可忽略 |
| 接口层 | xengine 仅聊天接口，vLLM 为完整 OpenAI 接口 | 对吞吐无直接影响 |

## 2. 启动时间与显存占用

| 项目 | `xengine 1.7.7`（无投机） | `xengine 1.7.7`（MTP-1/3） | `vllm-ascend 0.34.0rc1` | `vllm-ascend 0.32.0rc1`（上版） |
| :--- | ---: | ---: | ---: | ---: |
| 冷启动（容器启动 → 引擎就绪） | `96–100 s`（引擎内部 `96.5–99.2 s`） | `96–100 s` | `390–460 s`（含图捕获 `188–189 s` 与编译缓存） | `745 s` |
| 可用 KV 缓存 | `45,056` 页（`720,896` token，自动标定） | `8,192` 页（`131,072` token，手工固定） | 自动分配（本版未记录页数） | `18.26 GiB` |

`xengine 1.7.7` 的冷启动仍显著快于 vLLM：无投机下比 `0.34` 快约 `4×`，比 `0.32` 快 `7.5×`。`vLLM 0.34` 的启动路径与 `0.32` 不同：它走 `torch.compile` + `npugraph_ex` 编译缓存，首次启动更慢，但稳态推理更快（见第 5 节）。

## 3. 前置环境坑点

1. **podman 默认进程数上限（`pids_limit=2048`）**：在 192 核 openEuler 宿主机上，vLLM 8 卡分布式启动会触发线程数超限，且异常常被上层包装成 `RuntimeError: cancelled`。必须显式传递 `--pids-limit=-1`。
2. **SELinux 与网络参数**：宿主机为 SELinux Enforcing 且 CNI 桥接不可用，容器需加 `--network=host --ipc=host --security-opt label=disable`。
3. **宿主机 Python 3.9 兼容性**：`scripts/bench_openai_stream.py` 需兼容 openEuler 22.03 自带 Python 3.9，不能使用 3.10+ 专属的 `isinstance(x, A | B)` 或 `zip(..., strict=...)`。
4. **xengine 镜像内并存两个 worker 包**：`/opt/xengine/worker` 仍是 `1.7.5` 旧包，`1.7.7` 位于 `/opt/xengine/worker-1.7.7`。若 `PYTHONPATH` / `XENGINE_WORKER_ROOT` 指向旧目录，`#138` 修复会被静默丢弃（旧包中 `pipeline_sync` 出现 0 次，新包 15 次）。启动脚本必须显式指向 `worker-1.7.7`。
5. **8000 端口冲突**：宿主机上残留的 `xengine` 容器会占用 `8000`，导致 vLLM 启动报 `OSError: [Errno 98] Address already in use`。切换引擎前必须确认端口空闲。
6. **`vllm-ascend 0.34.0rc1` 镜像的获取方式**：本机镜像由 `docker` 持有（`m.daocloud.io/quay.io/ascend/vllm-ascend:v0.34.0rc1`，ID `e6809470de34`）。旧版 podman（`3.4.4`）直接按标签拉取多架构清单会报 `can't talk to a V1 container registry`，需改用 `docker` 运行，或按 arm64 摘要拉取后 `save` / `load` 到 podman。

## 4. `#136` 图模式挂死与 `#138` 修复（历史记录）

### 4.1 原版 `v1.7.5-ascend` 现象与六组单变量隔离

修复前在 `8 × Ascend 910B4-1`（CANN 9.2.1）开启 `NPUGraph=1` 时，解码本身速度很快（约 `9 ms/token`），但在序列推进过程中触发无设备报错的等待型挂死（`xengine_serve engine faulted: rank 0 timed out waiting for phase <step>`，8 卡 `aicore`/`aivec` trap 均为 `0`，偶发 `aivec` 异常）：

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

PR `#138` 引入 `Qwen4AscendPipelineSyncState` 精确追踪 `in_flight_steps` 并双缓冲两个 FIA 完成事件（仅在 `in_flight_steps == 0` 时重置 `queue_drained` 与 `fia_has_prev`）。

### 4.3 `1.7.7` 验证

`1.7.7` 已内置 `#138`。本版每轮启动均验证：

- `NPUGraph=1`（`fia_dec=1`）正常启动，就绪耗时 `96.5–99.2 s`；
- `decode_buckets=[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]` 共 `14` 个桶全部捕获，无图捕获失败、无回退 eager；
- `/version` 返回 `engine_version=1.7.7`、`version_status=verified`；
- 本版全部运行零挂死、零超时。

## 5. `vllm-ascend 0.34.0rc1` 稳态吞吐与延迟

### 5.1 批量参数扫描

固定 `TP=8` + `--enable-expert-parallel`、`max_model_len=4096`、`max_num_seqs=128`，关闭前缀缓存与投机解码：

| `--max-num-batched-tokens` / 显存 | `c=1` | `c=32` | `c=128` | P99 ITL `c=32` | P99 ITL `c=128` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `4096` / `0.80` | **`38.92`** | `618.76` | `1,064.75` | `398.9 ms` | `415.1 ms` |
| `8192` / `0.80` | `35.53` | `663.20` | `1,229.80` | `54.4 ms` | `608.2 ms` |
| `16384` / `0.80`（第 1 次） | `36.85` | `672.46` | `1,275.85` | `48.9 ms` | `1,140.9 ms` |
| `16384` / `0.80`（复跑） | `38.89` | **`679.11`** | **`1,278.01`** | `43.6 ms` | `1,137.7 ms` |
| `32768` / `0.90` | `37.51` | `676.92` | `1,271.44` | **`37.7 ms`** | **`77.8 ms`** |

> 此处批量扫描的 P99 ITL 为 `37.7 / 77.8 ms`，第 5 节主对照表为 `37.0 / 77.7 ms`。缺少逐请求记录，暂保留各表原值。第 7 节采用主对照表数据。

结论：

1. 批量 token 上限达到 `8192` 之后吞吐进入平台期，`c=128` 四档差距不超过 `20%`，`c=32` 不超过 `10%`。
2. **`bt=16384` 在 `c=128` 存在可复现的 `1.1 s` 级长尾**：两次测量分别为 `1,140.9 ms` 与 `1,137.7 ms`，几乎相同，不是随机抖动；`bt=32768` 在吞吐相近时把该长尾压到 `77.8 ms`。
3. `bt=4096` 只在 `c=1` 领先，`c=128` 比峰值低 `16.7%`（`1,064.75 / 1,278.01 − 1`），说明它与 xengine 的 `4,096` 批量并不等价：vLLM 在该批量下调度粒度更碎。
4. 因此 vLLM 本版最佳配置取 **`bt=32768` + `--gpu-memory-utilization 0.90`**。

### 5.2 最佳配置稳态数据

`TP=8` + `EP`，`--max-num-batched-tokens 32768`，`--gpu-memory-utilization 0.90`，`c=1/32/128`，每档预热 1 轮 + 实测 2 轮（两轮合计 `322/0`）：

| 并发 | Output TPS | TTFT 中位数 | TTFT P99 | TPOT 中位数 | P99 ITL | 两轮合计 `ok/fail` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | `37.51` | `398.1 ms` | `410.9 ms` | `23.73 ms` | `28.3 ms` | `2/0` |
| `c=32` | `676.92` | `1,874.7 ms` | `1,895.1 ms` | `32.73 ms` | **`37.0 ms`** | `64/0` |
| `c=128` | `1,271.44` | `4,878.2 ms` | `6,016.8 ms` | `62.05 ms` | **`77.7 ms`** | `256/0` |

## 6. `xengine 1.7.7` 稳态吞吐与延迟

### 6.1 无投机（主对照）

`TP=8 EP=8`，`--max-model-len 4096`，`--max-step-tokens 4096`，`--num-kv-pages` 自动标定（`45,056` 页），`NPUGraph=1`，`c=1/32/128`，每档预热 1 轮 + 实测 2 轮（两轮合计 `322/0`）：

| 并发 | Output TPS | TTFT 中位数 | TTFT P99 | TPOT 中位数 | P99 ITL | 两轮合计 `ok/fail` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` | **`103.49`** | **`69.0 ms`** | **`75.0 ms`** | **`9.19 ms`** | **`14.4 ms`** | `2/0` |
| `c=32` | **`1,104.41`** | **`724.4 ms`** | `1,145.5 ms` | **`23.18 ms`** | `233.4 ms` | `64/0` |
| `c=128` | **`1,821.24`** | **`2,366.1 ms`** | `4,553.6 ms` | **`50.11 ms`** | `256.2 ms` | `256/0` |

同日重复测量稳定性：三档相对偏差分别为 `0.95%`、`0.55%`、`0.04%`；与 `2026-12-23` 版 `main 9239ba1` 的 `105.7 / 1,113.0 / 1,825.3` 相比，差异在 `≤2.1%` 内。

### 6.2 MTP 投机解码

固定 `--num-kv-pages 8192`（`131,072` token），其余同 6.1：

| 并发 | 无 MTP | MTP `k=1` | MTP `k=3` | `k=3` 相对无 MTP |
| ---: | ---: | ---: | ---: | ---: |
| `c=1` | `103.49` | `153.06` | **`197.60`** | **`+90.9%`** |
| `c=32` | `1,104.41` | `1,294.43` | **`1,356.37`** | **`+22.8%`** |
| `c=128` | `1,821.24` | **`1,856.24`** | `1,821.05` | `0.0%` |

`k=3` 延迟：`c=1` TTFT `66.8 ms` / TPOT `4.43–4.74 ms` / P99 ITL `12.9 ms`；`c=32` `787.3 ms` / `15.8 ms` / `249.6 ms`；`c=128` `2,652.5 ms` / `45.3 ms` / `317.3 ms`。

服务端 `/metrics` 实测接受率：

| 草稿深度 | 草稿 token | 接受 token | 平均接受长度 | 接受率 |
| ---: | ---: | ---: | ---: | ---: |
| `k=1` | `2,259` | `1,783` | `1.789` | `78.9%` |
| `k=3` | `60,547` | `36,642` | `2.801` | — |

相对无 MTP，`k=3` 在 `c=1/32` 时分别提高吞吐 `90.9% / 22.8%`。在 `c=128` 时，`k=3` 比无 MTP 低约 `0.01%`（表中按一位小数显示为 `0.0%`），比 `k=1` 低约 `1.90%`。仅凭吞吐无法确定差异的原因。

## 7. 两引擎头对头（同机、同模型、同精度、同 usage 口径）

### 7.1 吞吐主表

| 并发 | `xengine 1.7.7`（无 MTP） | `vllm-ascend 0.34`（最佳） | 差值 | `xengine` 倍数 |
| ---: | ---: | ---: | ---: | ---: |
| `c=1` | **`103.49`** | `37.51` | `+65.98` | **`2.76×`** |
| `c=32` | **`1,104.41`** | `676.92` | `+427.49` | **`1.63×`** |
| `c=128` | **`1,821.24`** | `1,271.44` | `+549.80` | **`1.43×`** |

单位 `output token/s`，单机 8 卡聚合。两轮测量的档内极差：`xengine ≤1.0%`；`vLLM` 除 `bt=16384` 的 `c=1`（`36.85` 与 `38.89`，极差 `5.5%`）外，其余档位 `≤1.0%`。

### 7.2 延迟对照

| 场景 | TTFT 中位 | TPOT 中位 | P99 ITL |
| :--- | ---: | ---: | ---: |
| `xengine c=1` | **`69.0 ms`** | **`9.19 ms`** | **`14.4 ms`** |
| `xengine c=32` | **`724.4 ms`** | **`23.18 ms`** | `233.4 ms` |
| `xengine c=128` | **`2,366.1 ms`** | **`50.11 ms`** | `256.2 ms` |
| `vLLM 0.34 c=1` | `398.1 ms` | `23.73 ms` | `28.3 ms` |
| `vLLM 0.34 c=32` | `1,874.7 ms` | `32.73 ms` | **`37.0 ms`** |
| `vLLM 0.34 c=128` | `4,878.2 ms` | `62.05 ms` | **`77.7 ms`** |

三点解读：

1. **`xengine` 的中位延迟全面更好**。`c=128` 下 TTFT 为 vLLM 的 `48%`，TPOT 为 `81%`。
2. **vLLM 的尾部更稳**。`c=32` 的 P99 ITL 为 `37 ms`，xengine 为 `233 ms`，相差 `6.3×`；`c=128` 为 `78 ms` 对 `256 ms`，相差 `3.3×`。xengine 中位数低但存在明显长尾。
3. 差距随并发收窄：`xengine` 从 `c=1` 到 `c=128` 吞吐增长 `17.6×`，vLLM 增长 `33.9×`，vLLM 的批处理放大能力更强，这也是倍数从 `2.76×` 降到 `1.43×` 的直接原因。

## 8. 版本演进：`0.32.0rc1` 与 `0.34.0rc1`

同配置（`TP+EP`，`bt=16384`，显存 `0.80`）：

| 配置 | `c=1` | `c=32` | `c=128` |
| :--- | ---: | ---: | ---: |
| `vLLM 0.32` | `35.69` | `566.36` | `1,073.17` |
| `vLLM 0.34` | `38.89` | `679.11` | `1,278.01` |
| 提升 | `+9.0%` | `+19.9%` | `+19.1%` |

延迟同配置对比：

| 指标 | `0.32` | `0.34` | 变化 |
| :--- | ---: | ---: | :--- |
| TTFT `c=1` | `505.0 ms` | `371.2 ms` | `−26.5%` |
| TTFT `c=128` | `4,860.8 ms` | `3,856.9 ms` | `−20.7%` |
| TPOT `c=1` | `24.30 ms` | `22.40 ms` | `−7.8%` |
| P99 ITL `c=32` | `1,433.1 ms` | `43.6 ms` | `−97%` |

`0.32` 在 `c=32` 出现的 `1.4 s` P99 在 `0.34` 上未复现（降到 `43.6 ms`），该项改善幅度远大于吞吐改善。

与 xengine 的倍数变化：

| 并发 | `0.32` 时期 | `0.34` 时期 | 变化 |
| ---: | ---: | ---: | ---: |
| `c=1` | `2.90×` | `2.76×` | `−0.14` |
| `c=32` | `1.95×` | `1.63×` | `−0.32` |
| `c=128` | `1.70×` | `1.43×` | `−0.27` |

> **归因边界**：`0.34` 镜像同时把 CANN 由 `9.2.1` 升到 `9.3.0`（`torch 2.10.0`、`torch_npu 2.10.0.post7`、`triton_ascend 3.6.0.post2`、`transformers 5.19.0`、`numpy 1.26.4` 未变）。上述 `9%–20%` 的提升是"vLLM + vllm-ascend + CANN"共同贡献，**不能单独归因于 vLLM 版本**。若要分离，需要 `0.34` 配 CANN `9.2.1` 或 `0.32` 配 CANN `9.3.0` 的镜像，两者当前都不存在。

## 9. MTP 投机解码对照

### 9.1 两引擎对照

**`vLLM` 数据来自 `0.32.0rc1`；`0.34` 上的 MTP 本版未测，不得引用为 `0.34` 结论。**

| 配置 | `c=1` | `c=32` | `c=128` | 相对自身基线 |
| :--- | ---: | ---: | ---: | :--- |
| `xengine k=0` | `103.49` | `1,104.41` | `1,821.24` | — |
| `xengine k=1` | `153.06` | `1,294.43` | `1,856.24` | `+47.9% / +17.2% / +1.9%` |
| `xengine k=3` | **`197.60`** | **`1,356.37`** | `1,821.05` | `+90.9% / +22.8% / 0.0%` |
| `vLLM 0.32 k=0` | `35.69` | `566.36` | `1,073.17` | — |
| `vLLM 0.32 k=1` | `29.69` | `462.66` | `961.15` | `−16.8% / −18.3% / −10.4%` |
| `vLLM 0.32 k=3` | `41.37` | `514.92` | `773.14` | `+15.9% / −9.1% / −28.0%` |

### 9.2 接受率对照

| 引擎 | 草稿深度 | 草稿 token | 接受 token | 平均接受长度 |
| :--- | ---: | ---: | ---: | ---: |
| `xengine` | `1` | `2,259` | `1,783` | `1.789` |
| `vLLM 0.32` | `1` | `32,458` | `24,929` | `1.768` |
| `xengine` | `3` | `60,547` | `36,642` | `2.801` |
| `vLLM 0.32` | `3` | `61,464` | `37,327` | `2.820` |

按接受 token 数除以草稿 token 数计算，`k=1` 时两侧接受率分别为 `78.93%` 和 `76.80%`，相差约 `2.12` 个百分点（按未舍入值计算）。`k=3` 时平均接受长度相差约 `0.7%`。这些汇总指标不足以单独判断草稿质量或验证步的执行效率。

### 9.3 开 MTP 后 KV 容量必须重新标定

`xengine` 开 MTP 后若沿用无投机时的自动 KV 标定（`--gpu-memory-utilization` 默认比例）会直接 OOM：

```
torch.OutOfMemoryError: NPU out of memory. Tried to allocate 276.00 MiB
(NPU 7; 60.96 GiB total capacity; 58.73 GiB already allocated;
 58.73 GiB current active; 97.59 MiB free)
```

原因是 MTP 的草稿与验证需要额外工作区，按高显存比例标定后没有余量。本版改为固定 `--num-kv-pages 8192`（`131,072` token）后正常启动。**开 MTP 后容量口径必须重新标定，不能沿用无投机时的配置。**

## 10. 与 910C 报告的跨机参考对照

`2026-12-23` 版曾以 `main 9239ba1` 与 `910C` 的 `mix_w8a8` 在线量化数据做过对照（`c=1/8/32/64`）。本版 `1.7.7` 无投机的 `c=1` 与 `c=32` 为 `103.49` 与 `1,104.41`，对应 `910C` 同档的 `99.3` 与 `1,158.8`，差异为 `+4.2%` 与 `−4.7%`，仍处于同一量级。

> **跨机口径说明**：910B4 加载预量化 ModelSlim INT8 `w8a8` 检查点（CANN `9.2.1`，`max_model_len=4096`），而 910C 加载 `336 GiB` BF16 检查点并在启动时在线量化 MoE 为 `mix_w8a8`（CANN `9.3.0-beta.1`）。两者在量化方式、CANN 版本与上下文配置上存在差异，上表仅作量级参考，不能直接归因于硬件性能差异。

## 11. 限制与未验证项

1. **CANN 版本不一致**：vLLM `0.34` 为 `9.3.0`，xengine 为 `9.2.1`，版本提升无法分离，这是本报告最大的方法学缺口。
2. **`0.34` 的 MTP 未测**：不能沿用 `0.32` 的分档结果。
3. **长上下文未重测**：`8K` / `32K` 仍是 `1.7.5` 时期数据（`32K c=1` 时 xengine 领先 `1.76×`）。
4. **并发档位减少**：本版为 `c=1/32/128`，未覆盖 `c=8/64`；`c=128` 以上未测，两引擎均未见饱和点。
5. **负载为固定长度合成请求**：未覆盖真实输入/输出长度分布与多轮对话。
6. **功耗与温度未采集**：无法评估能效比。
7. **输出质量未评价**：`128` token 全部落在推理段，未验证答案质量与投机解码对质量的影响。
8. **长时稳定性未测**：本版每档仅 2 轮，未做小时级 soak。

## 12. 复现方式

### 12.1 `xengine 1.7.7`（`NPUGraph=1`，无投机）

```bash
podman run -d --name xengine-qwen --network=host --ipc=host --pids-limit=-1 \
  --stop-timeout 30 --ulimit memlock=-1 --security-opt label=disable --no-healthcheck \
  -e PYTHONPATH=/opt/xengine/worker-1.7.7 \
  -e XENGINE_PYTHON=/usr/local/python3.12.16/bin/python3 \
  -e XENGINE_WORKER_ROOT=/opt/xengine/worker-1.7.7 -e XENGINE_BACKEND=ascend \
  -e WORLD_SIZE=8 -e TASK_QUEUE_ENABLE=1 -e HCCL_BUFFSIZE=512 \
  -e XENGINE_ASCEND_ENABLE_NPUGRAPH=1 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v <MODEL_DIR>:/weights:ro \
  --entrypoint /usr/local/bin/xe-server <XENGINE_ASCEND_IMAGE> \
  serve --host 127.0.0.1 --port 8000 --model-dir /weights --served-model-name qwen38 \
    --world-size 8 --max-model-len 4096 --max-seqs 128 \
    --max-step-tokens 4096 --max-prefill-chunk 4096 \
    --no-enable-prefix-caching --speculative-method none
```

开 MTP 时改 `--speculative-method mtp --num-speculative-tokens 3`，并显式加 `--num-kv-pages 8192`（见 9.3）。

### 12.2 `vllm-ascend 0.34.0rc1`

```bash
docker run -d --name vllm-qwen --network=host --ipc=host --pids-limit=-1 \
  --ulimit memlock=-1 --security-opt label=disable --no-healthcheck \
  -e HCCL_BUFFSIZE=512 -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v <MODEL_DIR>:/weights:ro \
  --entrypoint /bin/bash quay.io/ascend/vllm-ascend:v0.34.0rc1 \
  -lc 'source /usr/local/Ascend/ascend-toolkit/set_env.sh; exec vllm serve /weights \
    --served-model-name qwen38 --tensor-parallel-size 8 --max-model-len 4096 \
    --gpu-memory-utilization 0.90 --max-num-seqs 128 --max-num-batched-tokens 32768 \
    --enable-expert-parallel --no-enable-prefix-caching --trust-remote-code'
```

### 12.3 基准客户端

本版数据来自独立客户端 `bench_v2.py`。该脚本和逐请求 JSONL 未随报告提供，无法核对两种客户端的全部细节。下方命令用于复测。请先确认提示词及两侧输入 token 数与第 1 节一致。

`--fixed-output` 发送 `ignore_eos=true`，要求每个请求都有合法的 `finish_reason`、`[DONE]` 和恰好 `128` 个 `usage.completion_tokens`。排除预热后，脚本用总输出 token 数除以实测轮次的墙钟时间之和，并合并逐请求数据计算 TTFT 和 TPOT 中位数。默认模式的 TPOT 列仍为均值。

```bash
python3 scripts/bench_openai_stream.py \
  --base-url http://127.0.0.1:8000 \
  --model qwen38 \
  --concurrency 1 32 128 \
  --max-tokens 128 \
  --rounds 2 \
  --fixed-output
```

## 13. 结论

1. **`#136` 已由 `#138` 彻底修复，`1.7.7` 已内置**：`8 × Ascend 910B4-1` 上默认 `NPUGraph=1`（`fia_dec=1`）稳定运行，`14` 个 decode 桶全部捕获，本版全部运行零挂死、零超时。
2. **同精度、同 usage 口径的头对头结论**：`xengine 1.7.7`（无 MTP）在 `c=1/32/128` 吞吐领先 `vllm-ascend 0.34.0rc1` **`2.76× / 1.63× / 1.43×`**（`103.49 / 1,104.41 / 1,821.24` 对 `37.51 / 676.92 / 1,271.44 tok/s`），冷启动快约 `4×`（`96–100 s` 对 `390–460 s`）。
3. **vLLM `0.32 → 0.34` 有明显进步**：同配置吞吐提升 `9.0%–19.9%`，`c=1` TTFT 降低 `26.5%`，`c=32` 的 `1.4 s` P99 长尾消失。但该提升同时伴随 CANN `9.2.1 → 9.3.0`，不能单独归因于 vLLM。
4. **`0.34` 的最佳配置是 `bt=32768` + 显存 `0.90`**：`bt=16384` 虽在 `c=128` 吞吐略高，但存在可复现的 `1.1 s` 级 P99 长尾，不适合生产。
5. **延迟结论是分化的**：xengine 的 TTFT 与 TPOT 中位数全面更好，但 vLLM 在中高并发的 P99 ITL 明显更优（`c=32` `37 ms` 对 `233 ms`，`c=128` `78 ms` 对 `256 ms`）。若 SLA 关注尾部，vLLM 在高并发下更可预测。
6. **MTP 收益随并发变化**。在本次测试的深度中，`xengine 1.7.7` 在 `c=1/32` 时以 `k=3` 吞吐最高（较基线 `+90.9% / +22.8%`），在 `c=128` 时以 `k=1` 最高（`+1.9%`）。vLLM `0.32` 仅在 `c=1、k=3` 时超过自身基线（`+15.9%`）。vLLM `0.34` 的 MTP 尚未测试。
