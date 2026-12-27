# One-container SM120 inference

The published Linux amd64 image includes XEngine 1.7.8, EvoKernels 0.2.10 and Nebula 3.0.0. Mount the checkpoint directory read-only at `/weights`. Only the authenticated Nebula API listens on a non-loopback interface inside the container. Keep the host port on loopback.

## DeepSeek V4.1 Flash 1214 on eight RTX 5090 GPUs

Set `MODEL_DIR` to the directory containing config.json, tokenizer files and all weight shards. Use a host with NVIDIA Container Toolkit and enough host RAM for model loading and pinned experts. The reference 1214 checkpoint occupies about 475 GiB on disk. Weights are not included.

```sh
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
export NEBULA_TOKEN="$(openssl rand -hex 32)"
docker run -d --name xengine --gpus all --shm-size=32g --ulimit memlock=-1 \
  --stop-timeout 45 -p 127.0.0.1:8081:8081 -e NEBULA_TOKEN \
  -e PROFILE=deepseek-v41-5090 -e MODEL_UID=ds41 \
  --mount "type=bind,source=$MODEL_DIR,target=/weights,readonly" \
  crpi-gypmpeezce9cnlw4.cn-hangzhou.personal.cr.aliyuncs.com/xengine/xengine:v1.7.8-agentic-sm120
```

Check startup with `docker logs -f xengine`. Initial weight loading and JIT compilation can take several minutes. Wait for the container to become healthy before sending requests.

```sh
curl -fsS http://127.0.0.1:8081/v1/chat/completions \
  -H "Authorization: Bearer $NEBULA_TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"ds41","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64}'
```

The original 5090 preset uses node EP, 12 host expert layers, host embeddings, 160 KV pages, 16,384 total tokens, one sequence and 2,048-token prefill chunks. Prefix caching and speculative decoding are disabled in this conservative configuration. See [earlier eight-card measurements](https://github.com/EeroEternal/XEngine/pull/75). The combined image passed the eight-card checks below. A single 5090 cannot hold this checkpoint.

## Optional 128K profile

Set `PROFILE=deepseek-v41-5090-128k` with the image above.
Expose exactly eight GPUs
and leave `MAX_MODEL_LEN` unset or set it to 131072.

This preset enables prefix caching and DSpark K=5, maps 15 expert layers
and embeddings to host memory, and sets the SM120 long graph limit to
131072. The worker default remains 32768. The v1.7.2 image fixes capacity at 1200 pages.
In v1.7.3 the 128K preset retains 96 SWA pages and sizes KV at startup.
Multiply the logged `num_kv_pages` by 128 for the token budget **across all
requests**. Eight slots can share a cached prefix. Independent requests may queue.

For direct DeepSeek SM120 launches, omit `--num-kv-pages` to calibrate after
weight placement and workspace allocation. Each rank deducts existing usage
and a graph/allocator reserve (the larger of 1 GiB and 1/32 of total memory)
from `--gpu-memory-utilization` times total memory. The smallest rank budget
governs all workers, subject to the existing page ceilings. The reserve is
an estimate. An undersized budget fails startup. Explicit KV pages bypass
calibration. With automatic KV, unset `XENGINE_SWA_KV_PAGES` for joint sizing,
set a positive fixed pool size, or set zero for a unified pool. Use matching
server and worker builds (shared memory protocol v8).

With 96 sliding-window attention (SWA) pages, reserving three pages per
active slot leaves 72 pages in the safe prefix LRU. A 48-page pool leaves
only 24. Eight divergent 512-token outputs can touch at least 32 distinct
pages and displace the shared prefix from that smaller LRU. Longer branches
or other traffic can still displace it. Budget host RAM and GPU headroom
for the checkpoint and verify the target workload before deployment.

## Other supported configurations

Omit `PROFILE` for the standard XEngine defaults with prefix caching. `WORLD_SIZE` defaults to the visible GPU count, `MAX_MODEL_LEN` to 32768 and `MODEL_UID` to xengine. Select a checkpoint and memory budget appropriate for the hardware. If either service exits the container stops. The health check requires both a ready engine and a registered model.

## Optional warm-cache profile

For text-only DeepSeek V4.1 Flash 1214 on eight RTX 5090s, change the example to
`-e PROFILE=deepseek-v41-5090-warm`. This enables prefix caching, DSpark K5,
13 host expert layers, staging at 512 rows and up to eight reusable prefill
graphs. The context limit is 65,536 tokens. Eight scheduler slots share 540 KV
pages and cannot all hold full-length contexts simultaneously. The first graph
capture can increase tail latency. Use the original profile to disable these features.

## Earlier 1.7.0 eight-card RTX 5090 validation

The published Linux amd64 image `sha256:5a941a6b436a379b1bd0b9cb77c0b25bac1c8761cdd0bae8a022dfb2c707c053` was verified offline using eight 32 GB RTX 5090 GPUs, a host with 1 TiB RAM and the 1214 checkpoint. The authenticated Nebula gateway passed model registration, unauthorized request rejection, exact key retrieval and a tool continuation after a three-second pause. The 5090 profile disables prefix caching, so continuation checks measure routing and correct output only.

The following single-request samples use random keys, repeated padding, greedy streaming and one sequence after warmup. Output TPS counts completion tokens divided by full request time. TTFT ends at the first visible content. TPOT excludes that first token.

| Input tokens | Output tokens | Output TPS | TTFT ms | TPOT ms |
|---:|---:|---:|---:|---:|
| 44 | 32 | 42.32 | 274 | 15.57 |
| 1,069 | 32 | 35.28 | 379 | 17.02 |
| 12,044 | 28 | 5.94 | 4,253 | 17.06 |
| 16,243 | 24 | 3.95 | 5,676 | 17.33 |

The first 41-token request before warmup took 2,639 ms to first content, with 7.10 Output TPS and 16.02 ms TPOT. These samples do not establish concurrency or 128K support on 5090.

## Build from a source checkout

Build the SM120 runtime first with the 0.35.0 CUDA 13 base, then pass that local
image to the gateway build. Use the same Git revision for both stages. Check out `v1.7.8` first to use the release dependencies.

```sh
REV=$(git rev-parse HEAD)
docker build -f deploy/docker/Dockerfile.sm120 --build-arg XENGINE_GIT_REV="$REV" \
  --build-arg BASE_IMAGE=vllm/vllm-openai:v0.35.0 -t xengine:runtime-"$REV" .
docker build -f deploy/agentic/Dockerfile --build-arg XENGINE_GIT_REV="$REV" \
  --build-arg XENGINE_IMAGE=xengine:runtime-"$REV" -t xengine:agentic-sm120-"$REV" .
```

## Offline DeepSeek regression

Run from a source checkout inside the isolated GPU container, with an idle
local endpoint, the 1214 tokenizer mounted at `/model/tokenizer.json`, and
the served model name `deepseek-v41-flash`. Use a fresh server for each run.
The first run uses DSpark K=5. Restart with speculation disabled for the second.

```sh
python3 scripts/dsv41_regression.py > dspark.jsonl
python3 scripts/dsv41_regression.py --verify dspark.jsonl
# After restarting with --speculative-method none
python3 scripts/dsv41_regression.py --lookup-only > target.jsonl
python3 scripts/dsv41_regression.py --verify target.jsonl --lookup-only --no-dspark
```

The full run records one warmup, 13 cold batches and 10 shared-prefix batches
with 512 output tokens per request. It then retrieves 17 distinct six-digit
values from the middle of a 120K document at submitted concurrency 1, 2, 4, 8
and 2. Verification checks all answers, prompt lengths, speculative counters,
preemptions, observed concurrency and retained cache hits for the 120K
shared-prefix generation batches. Short retrievals can finish between metric
samples. Open-ended output hashes support comparisons but do not measure
answer quality. The verifier expects XEngine metrics. Keep stdout as JSONL
and save failed runs separately.

### Cross-batch repeat check

Use a build from this checkout with `PROFILE=deepseek-v41-5090-repeat`. The
published v1.7.3 launcher predates this profile. The check uses the 1214
checkpoint on eight RTX 5090 GPUs, greedy decoding, DSpark K=5 and automatic
KV sizing. It disables prefix caching, enables ordered MoE accumulation,
and keeps attention and MoE reductions on host shared memory across packed
prefill and decode. This can increase memory use and latency. Existing serving
profiles keep their original settings.

For a direct v1.7.8 engine run, use the same 128K settings with
`--max-step-tokens 2048 --max-prefill-chunk 2048 --no-enable-prefix-caching`
and set these variables before starting the worker.

```sh
export B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1
export XENGINE_SHM_ENABLE_PXB_P2P=0 XENGINE_SHM_ENABLE_PXB_BFP=0
export XENGINE_DSV41_PXB_PREFILL=0
export XENGINE_DSV41_STABLE_PREFILL=1
export XENGINE_SHM_MAX_AR_NUMEL=$((2048 * 5120))
```

Run the following inside the offline container against the idle engine. Set
`--model` to the served ID and `--tokenizer` to the mounted tokenizer file.

```sh
python3 scripts/dsv41_regression.py --repeat --model ds41 --tokenizer /weights/tokenizer.json > repeat.jsonl
python3 scripts/dsv41_regression.py --repeat --verify repeat.jsonl
```

The probe sends one identical approximately 1K prompt at concurrency
1, 1, 2, 4, 8, 8, 4, 2 and 1. Each of the 31 responses must contain 96
completion tokens. Verification checks observed concurrency, zero cache hits,
preemptions and speculative counters. It compares output hashes as multisets
within each concurrency before checking equality with the single-request
response. Use `--no-dspark` during verification for a target-only server.
The hash covers concatenated streamed reasoning and content. A pass only
establishes text equality for this workload and hardware. Token IDs, answer
quality and other prompt lengths require separate checks.

When the server exports DSpark verification counters, each active batch
also records `verify_steps` and `accepted_per_verify`. For a single request,
`wall_ms_per_verify` divides elapsed time from first streamed text through
stream completion by the reported verification count. It includes transport
and any final decode work. Concurrent requests overlap, so their verification
counts cannot be used to estimate latency this way. Compare identical prompts,
output hashes and verification counts before attributing a throughput change
to faster execution.

For an experimental SM120 decode-only limit, add
`XENGINE_DSV41_DECODE_CLUSTERS=64` to the repeat profile and leave
`B12X_DYNAMIC_MAX_ACTIVE_CLUSTERS` unset. Zero disables the override.
Positive limits require `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1` and are
clamped to the warmed resident grid. The worker temporarily changes the
pinned b12x per-device dynamic grid cache during decode, verification and
draft graph capture. It restores the previous value before serving.
Prefill and eager fallbacks use the original grid. This depends on b12x
internals and single-threaded graph capture in a dedicated worker process.
Revalidate the cache behavior after overlay upgrades. Measure the limit
on the target GPUs before use.

The repeat profile also sets `XENGINE_DSV41_STABLE_PREFILL=1`. Set this
explicitly for direct launches with the updated worker. When all compressed
keys fit, short prefills use logical key order and run the node EP routed
experts separately for each packed prompt. This may cost extra launches.
Use the mixed prompt check to catch batch-dependent changes missed by the
identical prompt check.

```sh
python3 scripts/dsv41_regression.py --short --model ds41 --tokenizer /weights/tokenizer.json > short.jsonl
python3 scripts/dsv41_regression.py --short --verify short.jsonl
```

Each of eight Chinese and English prompts runs at concurrency 1, 2, 4 and 8.
The check compares the same prompt across runs, with 192 output tokens.
Mixed batches spanning the full-key cutoff remain outside this coverage.
