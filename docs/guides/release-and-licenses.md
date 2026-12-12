# 21 — Release Reproducibility, Build Manifests & Third-Party License Audit (`#106` P0-A)

This document defines how `xengine` produces reproducible release manifests and documents the provenance and redistribution license boundaries for all third-party components.

> [!IMPORTANT]
> **Integrity hashes do NOT replace license compliance.**
> SHA256 digests in `xengine.release_manifest.v1` verify build reproducibility and tamper resistance only. Before redistributing container images or bundled binaries outside your organization, review the license obligations in §2 below.

---

## 1. Reproducible Release Manifest (`xengine.release_manifest.v1`)

Generate a deterministic manifest tying together the Rust workspace, `Cargo.lock`, `xengine-worker`, zero-`vLLM` runtime dependency verification, container Dockerfiles, SHM wire layout golden fixture, and `CAPABILITY_MATRIX`:

```bash
python3 scripts/generate_release_manifest.py --out dist/xengine_release_manifest.json
```

Verify a build tree against an archived release manifest:

```bash
python3 scripts/generate_release_manifest.py --check dist/xengine_release_manifest.json
```

### Version Parity Invariant
- `Cargo.toml` (`[workspace.package].version`) and `worker/pyproject.toml` (`[project].version`) MUST stay synchronized on every release tag (`vX.Y.Z`). `generate_release_manifest.py` records `python_worker.version_matches_rust_workspace` explicitly.
- POSIX SHM wire compatibility is locked by `worker/tests/fixtures/shm_layout_golden.json` and enforced by both `cargo test -p xe-wire` and `pytest worker/tests/test_shm_layout_parity.py`.

---

## 2. Third-Party Component Provenance & License Boundaries

| Component | Scope in `xengine` | License | Redistribution & Compliance Notes |
| :--- | :--- | :--- | :--- |
| **`xengine` (Rust crates + `xengine-worker`)** | Control plane (`crates/*`) and worker (`worker/xengine_worker/*`) | **MIT** | Permitted with MIT copyright & permission notice. |
| **Rust transitive crates (`Cargo.lock`)** | `axum`, `tokio`, `tokenizers`, `serde`, `zeromq`, etc. | **MIT / Apache-2.0 / BSD / ISC** | Pinned in `Cargo.lock`. Generate full crate notice bundle via `cargo metadata` when distributing standalone binaries. |
| **`PyTorch` & `NumPy`** | Worker tensor runtime & CPU staging | **BSD-3-Clause** | Retain BSD-3-Clause notices. |
| **`FlashInfer` & `Triton`** | SM120 attention / GEMM / custom kernels | **Apache-2.0 / MIT** | Retain respective open-source license notices. |
| **`b12x` / third-party SM120 overlays** | Optional SM120 DeepSeek-V4.1 MXFP4/MLA acceleration (`XENGINE_ENABLE_B12X`) | **Per upstream overlay license** | Mounted or installed in SM120 runtime image; audit upstream license before external container redistribution. |
| **NVIDIA CUDA Toolkit & NCCL** | Base image (`deploy/docker/Dockerfile.sm120`) | **NVIDIA CUDA EULA / BSD-3-Clause (NCCL)** | Subject to NVIDIA EULA redistribution terms. |
| **T-Head `SAIL SDK` / `HGGC` / `triton-for-sail` / `alixpu`** | Intranet base image (`deploy/docker/Dockerfile.sail`) | **Proprietary / Vendor SDK Agreement** | **Do not redistribute publicly.** Build `Dockerfile.sail` on top of the licensed customer/intranet vendor base image only; for public registries, publish the MIT-only `FROM scratch` overlay via `deploy/docker/Dockerfile.sail-overlay`. |
| **Huawei `CANN` / `torch_npu`** | Ascend base image (`deploy/docker/Dockerfile.ascend`) | **Huawei CANN EULA / BSD-3-Clause (`torch_npu`)** | Subject to vendor terms. Prebuilt pure C-ABI `libxengine_ascend_ops_<soc>.so` (`scripts/build_ascend_aot.sh`) carries zero `libopapi`/`libhccl`/`libtorch_npu`/`liboptiling` linkage and enforces `GLIBC <= 2.34` / `GLIBCXX <= 3.4.29`. |

---

## 3. Container Build Reproducibility & Public Registry Publishing (`scripts/publish_release_image.py`)

Before cutting a release image (`Dockerfile.sm120`, `Dockerfile.ascend`, `Dockerfile.sail-overlay`, or intranet `Dockerfile.sail`):
1. Record the exact base image digest (`image@sha256:...`), not just a mutable tag.
2. Run `./scripts/ci_linux.sh --local` on the tagged commit and verify all Rust, `ruff`, and CPU/SHM/AST tests pass.
3. Run the GPU/NPU/PPU container test subset (`test_sampler.py`, `test_cuda_driver_and_runahead.py`, `test_dram_kv_tier.py`, `test_topk_canon.py`) and `python -m xengine_worker.capabilities --model-dir <checkpoint>` inside the target image.
4. Validate and execute public publishing with `scripts/publish_release_image.py` (runs on a Linux orchestrator / GCP VM, never GitHub Actions; dry-run by default; fail-closed against proprietary `sail` full-image uploads, unpinned base images, dirty trees, and privacy leaks):

```bash
# Dry-run plan + manifest + privacy/license gates (safe default)
python3 scripts/publish_release_image.py \
  --backend sm120 \
  --tag v1.6.2 \
  --registry ghcr.io/<org> \
  --base-image vllm/vllm-openai@sha256:<64-hex>

# MIT-only public SAIL overlay (no vendor SDK bundled)
python3 scripts/publish_release_image.py \
  --backend sail-overlay \
  --tag v1.6.2 \
  --registry ghcr.io/<org> \
  --mirror-registry <optional-public-mirror> \
  --push --confirm-publish --sign --sbom
```

5. Archive `xengine_release_manifest.json` alongside the release tag / Nebula bundle.
