# xengine Docker Images (`deploy/docker/`)

For a single container with Nebula and EvoKernels, see the [SM120 quick start](../agentic/README.md).

`xengine` ships self-contained, production-ready Docker images that bundle the compiled `xe-server` binary, the installed `xengine_worker` Python package (including SM120/SAIL/Ascend C++/CUDA/Triton sources), and optional policy defaults—requiring zero host source bind mounts.

## 1. Build Target Images

### NVIDIA SM120 (RTX 5090 / RTX 6000D)

`deploy/docker/Dockerfile.sm120` layers `xe-server` (built in `rust:1.100-bookworm`) and `xengine_worker` onto a `vllm/vllm-openai` base image so runtime CUDA, PyTorch, Triton, FlashInfer, and `b12x` stay ABI-aligned without rebuilding them from scratch.

- **Default SM120 (`vllm/vllm-openai:v0.31.0`)**:
  ```bash
  docker build -f deploy/docker/Dockerfile.sm120 \
    --build-arg XENGINE_GIT_REV=$(git rev-parse HEAD) \
    -t xengine:sm120 .
  ```

- **Qwen3.8-Flash-Next NVFP4 on RTX 5090** (requires Python 3.14 + CUDA 13.0 + native `b12x` from `vllm/vllm-openai:v0.35.0`; `APPLY_SM120_OVERLAY=auto` skips the legacy FlashInfer overlay automatically):
  ```bash
  docker build -f deploy/docker/Dockerfile.sm120 \
    --build-arg BASE_IMAGE=vllm/vllm-openai:v0.35.0 \
    --build-arg XENGINE_GIT_REV=$(git rev-parse HEAD) \
    -t xengine:sm120-qwen38 .
  ```

- **Slim SM120 (`nvidia/cuda:13.0.1-devel-ubuntu24.04`, no `vllm`, ~22.5 GB vs ~36.3 GB)**:
  ```bash
  docker buildx build --builder default --provenance=false --sbom=false --load \
    -f deploy/docker/Dockerfile.sm120-slim \
    --build-arg XENGINE_GIT_REV=$(git rev-parse HEAD) \
    -t xengine:sm120-slim .
  ```
  *(Pass `--build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/` in mainland China to accelerate `nvidia-*` / `flashinfer-python` wheels.)*

- **Optional build mirrors**: Pass `--build-arg CARGO_MIRROR=<crates-mirror-url>` (or `--build-arg RUST_IMAGE=<mirrored-rust-image>`) when building behind a registry/crates mirror.

### T-Head PPU-ZW810E (SAIL 1.7 / HGGC 12.3)

```bash
docker build -f deploy/docker/Dockerfile.sail \
  --build-arg BASE_IMAGE=<your-sail-1.7-image> \
  --build-arg POLICY_FILE=docs/benchmarks/sail_zw810e_dsv41_approved_policy.json \
  -t xengine:sail-zw810e-gen3 .
```

For public/open-source base-independent overlays, see `deploy/docker/Dockerfile.sail-overlay`.

### Huawei Ascend (`linux/arm64`)

```bash
docker buildx build --platform linux/arm64 \
  -f deploy/docker/Dockerfile.ascend \
  --build-arg BASE_IMAGE=<your-cann-base-image> \
  --build-arg XENGINE_GIT_REV=$(git rev-parse HEAD) \
  -t xengine:ascend .
```

---

## 2. Publish to Alibaba Cloud ACR (or Any OCI Registry)

### Option A: Direct `docker build` + `docker push`

1. Log in to Alibaba Cloud Container Registry (ACR):
   ```bash
   docker login --username=<your-aliyun-or-ram-username> registry.<region>.aliyuncs.com
   ```
   *(For ACR Enterprise Edition, use `<instance>-registry.<region>.cr.aliyuncs.com`.)*

2. Tag and push the image:
   ```bash
   docker build -f deploy/docker/Dockerfile.sm120 \
     --build-arg BASE_IMAGE=vllm/vllm-openai:v0.35.0 \
     --build-arg XENGINE_GIT_REV=$(git rev-parse HEAD) \
     -t registry.<region>.aliyuncs.com/<namespace>/xengine:v1.7.1-sm120 .

   docker push registry.<region>.aliyuncs.com/<namespace>/xengine:v1.7.1-sm120
   ```

### Option B: Fail-Closed Release Publisher (`scripts/publish_release_image.py`)

For reproducible release builds (enforces clean git tree, privacy scan, and `@sha256:`-pinned `BASE_IMAGE`):

1. Resolve the immutable digest of the base image:
   ```bash
   docker buildx imagetools inspect vllm/vllm-openai:v0.35.0
   ```

2. Build and push to Alibaba Cloud ACR (or GHCR):
   ```bash
   python3 scripts/publish_release_image.py \
     --backend sm120 \
     --tag v1.7.1 \
     --registry registry.<region>.aliyuncs.com/<namespace> \
     --base-image vllm/vllm-openai@sha256:<digest> \
     --push \
     --confirm-publish
   ```
   *(Omit `--push --confirm-publish` and pass `--allow-mutable-base` for local dry-runs.)*

---

## 3. Run Standalone vs. Nebula

- **Standalone**:
  ```bash
  docker run --gpus all --ipc=host -p 8000:8000 \
    -v /path/to/models:/model \
    registry.<region>.aliyuncs.com/<namespace>/xengine:v1.7.1-sm120 \
    serve --model /model/<model-dir> --tp 8 --host 0.0.0.0 --port 8000
  ```
- **Nebula Cluster Deployment**: See [`deploy/nebula/README.md`](../nebula/README.md) for exporting validated Nebula bundles and `--xengine-docker-image` flags.
