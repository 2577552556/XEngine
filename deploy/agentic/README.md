# One-container SM120 inference

The published Linux amd64 image includes XEngine 1.7.2, EvoKernels 0.2.1 and Nebula. Builds from this branch use EvoKernels 0.2.3. Mount the checkpoint directory read-only at `/weights`. Only the authenticated Nebula API listens on a non-loopback interface inside the container. Keep the host port on loopback.

## DeepSeek V4.1 Flash 1214 on eight RTX 5090 GPUs

Set `MODEL_DIR` to the directory containing config.json, tokenizer files and all weight shards. Use a host with NVIDIA Container Toolkit and enough host RAM for model loading and pinned experts. The reference 1214 checkpoint occupies about 475 GiB on disk. Weights are not included.

```sh
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1214
export NEBULA_TOKEN="$(openssl rand -hex 32)"
docker run -d --name xengine --gpus all --shm-size=32g --ulimit memlock=-1 \
  --stop-timeout 45 -p 127.0.0.1:8081:8081 -e NEBULA_TOKEN \
  -e PROFILE=deepseek-v41-5090 -e MODEL_UID=ds41 \
  --mount "type=bind,source=$MODEL_DIR,target=/weights,readonly" \
  crpi-gypmpeezce9cnlw4.cn-hangzhou.personal.cr.aliyuncs.com/xengine/xengine:v1.7.2-agentic-sm120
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
131072. The worker default remains 32768. The 1200 KV pages hold 153600
tokens **across all requests**. Eight slots can share a long cached prefix.
Eight independent 128K prompts exceed this budget.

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
image to the gateway build. Use the same Git revision for both stages. Check out `v1.7.2` first to use the release dependencies.

```sh
REV=$(git rev-parse HEAD)
docker build -f deploy/docker/Dockerfile.sm120 --build-arg XENGINE_GIT_REV="$REV" \
  --build-arg BASE_IMAGE=vllm/vllm-openai:v0.35.0 -t xengine:runtime-"$REV" .
docker build -f deploy/agentic/Dockerfile --build-arg XENGINE_GIT_REV="$REV" \
  --build-arg XENGINE_IMAGE=xengine:runtime-"$REV" -t xengine:agentic-sm120-"$REV" .
```
