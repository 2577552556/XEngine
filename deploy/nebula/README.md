# Exporting xengine Docker Images to Nebula

`xengine` ships self-contained Docker images (`deploy/docker/`) that bundle `xe-server`,
the installed `xengine_worker` package (including SM120/SAIL C++/CUDA sources), and
optional Evolith-approved policy defaults so `nebula-node` does not depend on any
host source working directory (`--xengine-worker-root`).

## 1. Build a Target Image

> For standalone Docker usage, Alibaba Cloud ACR / GHCR publishing, and full build arguments (`CARGO_MIRROR`, Ascend, `publish_release_image.py`), see [`deploy/docker/README.md`](../docker/README.md).

### NVIDIA SM120 (RTX 5090 / RTX 6000D)

```bash
docker build -f deploy/docker/Dockerfile.sm120 -t xengine:sm120 .
```

For **Qwen3.8-Flash-Next NVFP4** on RTX 5090 (requires CUDA 13.0 + native `b12x` from `vllm/vllm-openai:v0.35.0`; `APPLY_SM120_OVERLAY=auto` automatically skips the legacy FlashInfer overlay):

```bash
docker build -f deploy/docker/Dockerfile.sm120 \
  --build-arg BASE_IMAGE=vllm/vllm-openai:v0.35.0 \
  --build-arg XENGINE_GIT_REV=$(git rev-parse HEAD) \
  -t xengine:sm120-qwen38 .
```

For golden releases, pin `BASE_IMAGE` by immutable `@sha256:` digest (or use `python3 scripts/publish_release_image.py --backend sm120 --base-image vllm/vllm-openai@sha256:<digest>`).

### T-Head PPU-ZW810E (SAIL 1.7 / HGGC 12.3)

```bash
docker build -f deploy/docker/Dockerfile.sail \
  --build-arg BASE_IMAGE=<your-sail-1.7-image> \
  --build-arg POLICY_FILE=docs/benchmarks/sail_zw810e_dsv41_approved_policy.json \
  -t xengine:sail-zw810e-gen3 .
```

The SAIL image bakes `POLICY_FILE` into `/etc/xengine/sail_approved_policy.json` and
sets `XENGINE_SAIL_POLICY_PATH`. Any explicit `XENGINE_SAIL_*` environment variables
passed at container runtime by Nebula override the baked defaults.

## 2. Export a Validated Nebula Bundle

```bash
python3 scripts/export_nebula_bundle.py \
  --backend sail \
  --image xengine:sail-zw810e-gen3 \
  --model-uid deepseek-v4.1-flash \
  --model-dir /model/DeepSeek-V4.1-Flash \
  --policy docs/benchmarks/sail_zw810e_dsv41_approved_policy.json \
  --world-size 8 \
  --speculative-method dspark \
  --num-speculative-tokens 5 \
  --output dist/nebula-dsv41-sail
```

This validates the policy JSON against `xengine_worker.env_config.WorkerRuntimeConfig`
and emits:
- `policy.env` — `XENGINE_*` overrides
- `nebula-deployment.json` — ready for `nebula-gateway` (`POST /models/load`)
- `docker-build.sh` — reproducible image build command

## 3. Run Under `nebula-node`

```bash
nebula-node \
  --xengine-docker-image xengine:sail-zw810e-gen3 \
  --xengine-model-dir /data/models
```

`nebula-node` mounts `--xengine-model-dir` to `/model`, configures `--ipc=host`,
persists kernel caches under `/model/.cache/*`, and starts `/usr/local/bin/xe-server serve`.
