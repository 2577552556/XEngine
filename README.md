# XEngine

**Zero-magic, step-explicit LLM inference engine (`1` Pure-Rust Master + Explicit Multi-Backend GPU/NPU Workers over POSIX `/dev/shm` + `eventfd`).**

`XEngine` combines:
1. **Pure Rust Master Control Plane**: single-master orchestration over POSIX shared memory + `eventfd`, RAII slot/KV leases (`XeLedger`), Automatic Prefix Caching (APC, including `Qwen3.5`/`Qwen4` recurrent GatedDeltaNet checkpoints), online Speculative Decoding (`dspark` / `mtp` / `ngram`), piggyback mixed decode + chunked-prefill scheduling, `in_flight_depth=1` decode pipelining, and zero `pyo3`/GIL or device-runtime coupling in the master.
2. **Explicit Multi-Backend Step Data Plane**: flat model runners, refresh-in-place device buffers, full-model graphs (CUDA Graphs / SAIL Graphs / Ascend ACL Graphs), deterministic global Top-2 logit argmax, and runtime zero-recompilation guards across three isolated hardware backends:
   - **NVIDIA Blackwell (`sm_120`: RTX 6000D / RTX 5090)**: `b12x` MXFP8/MXFP4, `sm12x_mega_gate`, `sm120_dsa_indexer`, 1-pass `mHC` with side-stream Sinkhorn overlap, and `shm_v5` / adaptive `shm_v5_pxb` PCIe collectives.
   - **T-Head PPU-ZW810E (`sail`)**: topology-aware pure-ICN `ring4_icn` collectives, Tensor-Core paged indexer, Hybrid-GDN APC, and `DSpark` / `MTP` speculative decoding.
   - **Huawei Ascend 910C (`ascend`)**: thin `aclrt` runtime, AOT Ascend C kernels (`libxengine_ascend_ops`), and HCCS P2P collectives.
3. **Adaptive Topology-Aware Collectives**: `shm_v5` per-rank NUMA-local host-mapped SHM AllReduce / AllGather / Argmax on non-P2P PCIe hosts (`LOC`), automatically upgrading to `shm_v5_pxb` CX8 intra-switch CUDA-IPC D2D + cross-switch Host-SHM collectives (`PXB`) when live PCIe Switch P2P bandwidth is verified at startup (`p2p_probe.py`).

## Quick Start

### 1. Build the Rust Master & Server CLI

```bash
cargo build --release
```

### 2. Prepare the SM120 GPU Worker Environment (`8 × RTX 6000D` / `RTX 5090`)

SM120 models import `evokernels.sm120` from the pinned 0.2.10 wheel. Both
SM120 Dockerfiles install it offline. For a source checkout, run the following
in the worker Python environment before starting the server.

```bash
(cd worker/third_party && sha256sum -c evokernels.sha256 && \
  python3 -m pip install --no-index --no-deps --force-reinstall evokernels-0.2.10-py3-none-any.whl)
```

The checked-in SM120 sources remain available to Evolith and static checks.
They are excluded from the worker distribution. Changes to them require a
matching wheel and checksum. Restart the worker to load a new wheel.

Reference container stack: `vllm/vllm-openai:v0.31.0` (`torch==2.13.0+cu130`, CUDA `13.0`) overlaid with the deterministic SHA256-verified SM120 FlashInfer bundle (`b12x`, `sm12x_mega_gate`, `sm120_dsa_indexer`):

```bash
# Unpack and SHA256-verify worker/third_party/flashinfer_sm120_overlay_d0cbb476.tar.xz
OVERLAY_FLAGS="$(./scripts/prepare_sm120_overlay.sh --print-docker-args)"
```

### 3. Launch Online OpenAI-Compatible Serving (`127.0.0.1:43537` by default)

```bash
# Localhost-only default (--host 127.0.0.1); APC enabled by default
./target/release/xengine serve \
  --model-dir /models/Qwen3.5-35B-A3B \
  --served-model-name qwen3.5-35b-a3b \
  --world-size 8 \
  --num-kv-pages 32768

# LAN / Gateway deployment: explicit bind + Bearer auth + isolated loopback admin port
XENGINE_API_KEY="sk-your-secret-token" ./target/release/xengine serve \
  --host 0.0.0.0 \
  --port 43537 \
  --admin-port 43538 \
  --model-dir /models/DeepSeek-V4.1-Flash \
  --served-model-name deepseek-v4.1-flash \
  --speculative-method dspark \
  --num-speculative-tokens 5
```

### 4. Send a Streaming Chat Completion Request

```bash
curl -N http://127.0.0.1:43537/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-35b-a3b",
    "messages": [{"role": "user", "content": "Explain POSIX shared-memory inference in 3 bullet points."}],
    "max_tokens": 128,
    "stream": true
  }'
```

## Security & Operational Defaults (`xengine serve`)

- **Loopback-by-default bind**: `--host` defaults to `127.0.0.1` (`--port 43537`). Pass `--host 0.0.0.0` explicitly when exposing to a cluster network or gateway.
- **Optional Bearer authentication (`--api-key` / `XENGINE_API_KEY`)**: Constant-time `Authorization: Bearer <TOKEN>` check on `/v1/models`, `/v1/chat/completions`, `/admin/drain`, and `/metrics` (`SecretToken` redacts secrets in `Debug` logs and benchmark provenance). Liveness/readiness probes (`/livez`, `/health`, `/ready`) remain unauthenticated for orchestrators.
- **Ops surface isolation**: Without `--api-key`, mutating `POST /admin/drain` strictly rejects non-loopback peers (`403 Forbidden`), while read-only `GET /metrics` stays scrapeable on the bound listener for Prometheus / Nebula Docker & K8s scrapers (pass `--no-allow-remote-metrics` or `XENGINE_ALLOW_REMOTE_METRICS=0` to restrict unauthenticated `/metrics` to loopback as well). Pass `--admin-port <PORT>` to move `/admin/drain` and `/metrics` onto a dedicated `127.0.0.1:<PORT>` listener and remove them from the public `--host:<port>` router completely (`--api-key` still applies on `--admin-port`).

## Repository Layout

```text
XEngine/
├── crates/
│   ├── xe-wire/                      # #[repr(C)] SHM layout, geometry & result ring
│   ├── xe-shm/                       # RAII shm_open + mmap + eventfd transport
│   ├── xe-kv/                        # BlockPool, PrefixTree, XeLedger & APC
│   ├── xe-tokenizer/                 # HF / DeepSeek-V4.1 / ChatML tokenizer & streaming detokenizer
│   ├── xe-scheduler/                 # WorkerCoordinator, ServingEngine & online ServeLoop
│   └── xe-server/                    # xengine / xe-server CLI: OpenAI HTTP/SSE, auth & benchmarks
├── worker/
│   ├── pyproject.toml                # CPU core + [test] / [gpu] optional dependency groups
│   ├── xengine_worker/
│   │   ├── env_config.py             # Centralized typed XENGINE_* runtime configuration
│   │   ├── p2p_probe.py              # Adaptive PCIe Switch P2P + ACS live bandwidth verifier
│   │   ├── numa_pin.py               # PCIe BDF -> NUMA discovery and CPU pinning
│   │   ├── shm_bridge.py             # Zero-copy mmap + acquire/release atomics
│   │   ├── runtime_loop.py           # Worker loop + zero-recompilation enforcement
│   │   ├── spec_decode.py            # Greedy/varlen verification & N-gram suffix drafter
│   │   ├── models/                   # DeepSeek-V4.1, Qwen3.5/Qwen4-MoE & Hy4 runners
│   │   ├── kernels_sm120/            # NVIDIA SM120: shm_v5/pxb, b12x, 1-pass mHC, GDN/GQA/MoE
│   │   ├── kernels_sail/             # T-Head PPU-ZW810E SAIL: ring4_icn, paged indexer, MoE
│   │   └── kernels_ascend/           # Huawei Ascend 910C: thin aclrt & AOT Ascend C kernels
│   └── tests/                        # CPU parity/AST/env/P2P/spec suites & GPU/NPU harnesses
├── deploy/                           # Dockerfiles (SM120 / SAIL) and Nebula deployment configs
├── scripts/
│   ├── ci_linux.sh                   # Intranet Linux CI runner (Rust + Python CPU/SHM/AST gates)
│   ├── prepare_sm120_overlay.sh      # SHA256-verified SM120 FlashInfer/b12x overlay unpacker
│   └── build_ascend_aot.sh           # Ascend 910C AOT kernel builder (libxengine_ascend_ops.so)
└── docs/
    ├── README.md                     # Documentation hub
    ├── architecture/                 # Overview, SHM protocol, design rationale & invariants
    ├── guides/                       # Support matrix, online serving, operations & licenses
    ├── benchmarks/                   # Master overview, SM120 / SAIL / Ascend reports & raw JSON/SVG
    └── history/                      # Archived Phase 0 / 1 / 3 bring-up plans
```

## Measured Performance Highlights

### NVIDIA SM120 (`8 × RTX 6000D` / `8 × RTX 5090`, `TP=8`)

Full multi-tier tables (`Warm n=3`), hardware topology details (`8 × RTX 5090` 4-NUMA non-P2P and `8 × RTX 6000D` 2-NUMA CX8 non-P2P / `PXB` dual-mode), latency trade-offs (`TTFT` / `TPOT` / `P99 ITL`), and reproduction commands live in **[`docs/benchmarks/overview.md`](docs/benchmarks/overview.md)** and **[`docs/benchmarks/sm120/dsv41-v160-serving.md`](docs/benchmarks/sm120/dsv41-v160-serving.md)**.

| Dimension | Workload & Platform (`TP=8`) | Baseline Reference | `XEngine` Measured Result | Speedup / Delta |
| :--- | :--- | :--- | :--- | :--- |
| **PCIe AllReduce (`H=5120`)** | `8 × RTX 6000D` (`M=1..512`) | `NCCL_LOC`: `48.95 µs` (`M=1`); `shm_v5`: `571.54 µs` (`M=512`) | `shm_v5`: **`12.46–14.48 µs`** (`M=1`); `shm_v5_pxb`: **`323.95 µs`** (`M=512`) | **`3.38×–3.93×`** (`M=1`); CX8 P2P **`1.40×–1.76×`** faster |
| **Uncached Serving (`Qwen3.5`)** | `Qwen3.5-35B-A3B` @ `8 × RTX 5090` / `6000D` | `vLLM 0.33.0`: `192.2–3,259.0 tok/s` | Non-P2P **`261.5–5,115.9 tok/s`**; Adaptive P2P **`5,877.1 tok/s`** (`17,631.4 tok/s` total), `c=1` **`380.0 tok/s`** | **`+11.0%..+80.3%`** vs `vLLM` |
| **Uncached Serving (`DeepSeek-V4.1`)** | `DeepSeek-V4.1-Flash` @ `8 × RTX 6000D` | `vLLM 0.31.0`: `83.6–1,126.3 tok/s` (`ShareGPT`: `92.5–1,016.0 tok/s`) | Offline **`2,437.3 tok/s`**; Online `vllm bench serve` **`ShareGPT` `2,371.6 tok/s`** (`96.9%` Goodput at `c=128`), **`Random` `10,915.0`–`13,849.7` total `tok/s`** | **`2.00×–2.51×`** vs `vLLM` (**`19×–451×`** `c>=64` Goodput) |
| **Automatic Prefix Caching (APC)** | `Qwen3.5` / `DeepSeek-V4.1` @ `8 × RTX 6000D` | Cold TTFT: `599.2 ms` / `1,049.6 ms` | Warm TTFT: **`36.9–44.4 ms`** / **`202.7–204.3 ms`** | **`13.49×–16.22×`** / **`5.14×–5.18×`** |
| **Speculative Decoding** | `dspark K=5` (`DSV4.1`) / `mtp K=3` (`Qwen3.5`) / `ngram` | Non-spec `XEngine`: `118.6` / `314.3 tok/s` | **`168.9–395.1 tok/s`** (`dspark`), **`583.6–762.5 tok/s`** (`mtp`), **`343.8–674.2 tok/s`** (`ngram`) | **`1.42×–3.35×`** / **`1.87×–2.45×`** / **`2.16×–2.92×`** |

### T-Head PPU-ZW810E (`8 × SAIL`, `TP=8`, `v1.6.1`)

Full 27-tier 3-way Output TPS tables, 4-panel SVG chart, Hybrid-GDN APC verification, and verified official engine capability boundaries live in **[`docs/benchmarks/sail/qwen4-mtp-highconc.md`](docs/benchmarks/sail/qwen4-mtp-highconc.md)** and **[`docs/benchmarks/sail/dsv41-evolution.md`](docs/benchmarks/sail/dsv41-evolution.md)**.

| Dimension | Workload (`8 × PPU-ZW810E`, `TP=8`) | Baseline Reference | `XEngine v1.6.1` Measured Result | Speedup / Delta |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B` MTP-3 (27-tier 3-way)** | Cold-salt `c=1..64` & `512..120K` (`ar=64×512`, `0 / 2.17M` APC hits) | PPU `vLLM 0.34.1` & `SGLang v0.5.23*` (`real_c1`: `125.8 / 129.7`; `in512_c32`: `1,705.3 / 1,914.6`; `120K c=1`: `15.4 / 16.4 tok/s`) | **`19/27` wins vs both**: `real_c1` **`236.4 tok/s`** (`3.97 ms` TPOT), `real_c16` **`1,588.7`**, `in512_c32` **`1,948.9`** (`12.23 ms`), `in512_c64` **`2,415.9`**, `120K c=1` **`30.0`** (`28.2K` total `tok/s`), **`100%`** verify/decode graph hit | **`1.16×–2.09×`** (`10/10` `c=1..16`), **`1.14× / 1.02×`** (`in512_c32`), **`1.13×–1.95×`** (`8/8` `8K–120K`) |
| **`Qwen4` Hybrid-GDN APC** | `8K` / `16K` cross-suffix LRU / `16384+1` suffix / `c=16` wave (`255` ckpts) | Cold TTFT: `267.6 ms` (`8K`) / `533.7 ms` (`16K`) / `548.3 ms` (`16K+1`) | Warm TTFT: **`87.0–90.8 ms`** (`8K`), **`92.4 ms`** (`16K`, bit-exact), **`90.9 ms`** (`16K+1`, bit-exact); `c=16` wave **`292.2 tok/s`** (`16/16` exact) | **`2.95×–6.03×`** TTFT speedup (`TRITON_RECOMPILATIONS=0`) |
| **`DeepSeek-V4.1-Flash` (`476 GiB` MXFP4)** | Gen-5 SAIL `ring4_icn` + `DSpark K=5` (`512..32K`, `c=1..64`) | Gen-4 incumbent (`8K–32K`); PPU `vLLM`/`SGLang` fail/block on MXFP4 | Streaming `real_c1..16` **`183.0–599.4 tok/s`** (`5.26–21.83 ms` TPOT), `in512_c64` **`611.6 tok/s`** (std), `4/4` greedy pass | **`1.50×–2.11×`** vs Gen-4 (`3.4×–3.8×` long-ctx TPOT), `0` Xid faults |

### Huawei Ascend 910C (`16-Die Atlas A3`)

Full 16-Die `DeepSeek-V4.1-Flash` Wave-7/8 and `Qwen3.8-Flash-Next` vs `vllm-ascend 0.34.0` benchmarks live in **[`docs/benchmarks/ascend/910c-dsv41-wave7-wave8.md`](docs/benchmarks/ascend/910c-dsv41-wave7-wave8.md)**, **[`docs/benchmarks/ascend/910c-qwen38-flash-next.md`](docs/benchmarks/ascend/910c-qwen38-flash-next.md)**, and **[`docs/benchmarks/summary_20261208/README.md`](docs/benchmarks/summary_20261208/README.md)**.

## Runtime Environment Configuration

All `XENGINE_*` worker runtime environment variables are centrally parsed and range-validated in [`worker/xengine_worker/env_config.py`](worker/xengine_worker/env_config.py) (`WorkerRuntimeConfig.from_env()`), logged once on `rank 0` startup (`xengine_worker_config ...`), and recorded (with secret keys redacted) in `BenchmarkProvenance.env_overrides`. Direct `os.environ` reads of `XENGINE_*` outside `env_config.py` are blocked in CI by [`worker/tests/test_hotpath_ast_guards.py`](worker/tests/test_hotpath_ast_guards.py).

For Qwen4 on SM120, set `XENGINE_QWEN4_STABLE_BFP_ROWS=1` on every rank
to keep each column on the same reducing rank when rows move. The default
is off. This option applies to eligible two-shot PXB AllReduce calls with
hybrid compression, TP8, eight blocks and 2048-column BF16 matrices.
It changes rounding and may change generated tokens. It leaves small
messages and fused operations unchanged. Reproducibility still depends on
the rest of the model and runtime.

## Verification & CI Gates

All CI runs on intranet Linux via [`./scripts/ci_linux.sh`](scripts/ci_linux.sh) (`--quiet` for compact output):
- **Rust**: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace` (**90+ unit & SHM integration tests**, including Bearer auth, loopback/separate-admin-port enforcement, poisoned-mutex recovery, KV prefix caching, and speculative verification).
- **Python (CPU-light, no GPU required)**: `uv pip install -e "./worker[test]"`, `ruff check worker/`, and `pytest` across SHM wire layout parity, PCIe/ACS P2P topology probing, speculative verification, `WorkerRuntimeConfig` validation, and static AST/Ascend C hot-path guards.
- **Hardware Suites**: Run `worker/tests/phase{0,2,3}` and PyTorch-dependent suites (`test_cuda_driver_and_runahead.py`, `test_dram_kv_tier.py`, `test_topk_canon.py`) inside the target GPU/NPU runtime container.

## Evolith promotion

XEngine is the sole source repository for Evolith campaigns. Review the native
`candidate.xengine.patch` and its isolated `evolith/accepted-<id>` branch.
Acceptance does not authorize deployment or publication.

## Documentation

Browse the full documentation hub at **[`docs/README.md`](docs/README.md)**:

* **Architecture**: [Overview](docs/architecture/overview.md) · [SHM Protocol](docs/architecture/shm-protocol.md) · [Design Rationale](docs/architecture/design-rationale.md) · [Invariants & Lessons](docs/architecture/invariants-and-lessons.md)
* **Guides**: [Support Matrix](docs/guides/support-matrix.md) · [Docker Images](deploy/docker/README.md) · [Online Serving & Nebula](docs/guides/online-serving-and-nebula.md) · [Operations & Recovery](docs/guides/operations-and-recovery.md) · [Release & Licenses](docs/guides/release-and-licenses.md)
* **Benchmarks**: [2026-12-08 Cross-HW Summary](docs/benchmarks/summary_20261208/README.md) · [Master Overview](docs/benchmarks/overview.md) · [SM120 `DSV4.1` v1.6.0](docs/benchmarks/sm120/dsv41-v160-serving.md) · [SAIL `Qwen4` MTP-3](docs/benchmarks/sail/qwen4-mtp-highconc.md) · [Ascend 910C `DSV4.1` W7/W8](docs/benchmarks/ascend/910c-dsv41-wave7-wave8.md) · [Ascend 910C `Qwen3.8`](docs/benchmarks/ascend/910c-qwen38-flash-next.md) · [Raw Ledger](docs/benchmarks/README.md)
* **History**: [Phase 0 Plan](docs/history/phase0-sm120-plan.md) · [Phase 1 SHM Engine](docs/history/phase1-shm-engine.md) · [Phase 3 Optimization Plan](docs/history/phase3-dsv41-optimization-plan.md)

### Optional request shape telemetry

Set `XENGINE_TRACE_EVERY=100` on the serving process to sample every hundredth
eligible sequence at retirement. The default is off. Only normal completions
and stops enter the 256-entry in-memory ring. Contention may drop samples.
`GET /admin/workload` uses the operations listener and requires loopback or
the configured bearer token even when remote metrics are public. Disabled
sampling returns 404. Keep operations endpoints private.

`xengine.workload.v1` returns the engine commit, opaque instance identifier,
sampling interval and numeric shapes. Concurrency is active sequences at the
start of a retirement pass. TTFT covers permit to first token. Decode time
covers first to last generated token. Lengths count scheduler tokens, including
any generated stop token. These observations cannot establish kernel timings.

### First-token timing

The online scheduler exposes three cumulative counters in `GET /admin/step-stats`.
`first_token_splits_total` counts requests with a recorded first admission
and a first generated token. `first_schedule_wait_us_total` sums the time
from scheduler permit to the start of the step that first admits the request.
`schedule_to_first_token_us_total` sums the remaining time to the first
generated token. This includes step planning, prefill, batch waits and any
rescheduling. Readmission preserves the initial boundary. Requests cancelled
before the first token do not contribute. HTTP and gateway waits precede
the scheduler permit and are excluded.

Take deltas across an isolated run with idle endpoints at both boundaries.
Counters are read independently. Check coverage before dividing either time
delta by the count delta to obtain a request mean in microseconds.
