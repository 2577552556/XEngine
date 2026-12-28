# Production Docker image for xengine on T-Head PPU-ZW810E (SAIL 1.7 / HGGC 12.3)
# Compatible with Nebula (`nebula-node --xengine-docker-image <image>`).
#
# Build (prefer @sha256: pinned BASE_IMAGE / RUST_IMAGE for golden releases):
#   docker build -f deploy/docker/Dockerfile.sail \
#     --build-arg BASE_IMAGE=<your-sail-image>@sha256:<digest> \
#     --build-arg POLICY_FILE=docs/benchmarks/sail_zw810e_dsv41_approved_policy.json \
#     --build-arg XENGINE_GIT_REV=$(git rev-parse HEAD) \
#     -t xengine:sail-zw810e .

ARG RUST_IMAGE=rust:1.100-bookworm
ARG BASE_IMAGE=ppu-sail:1.7-py312
ARG POLICY_FILE=docs/benchmarks/sail_zw810e_dsv41_approved_policy.json
ARG XENGINE_GIT_REV=unknown

FROM ${RUST_IMAGE} AS rust-builder
ARG XENGINE_GIT_REV
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN XENGINE_GIT_SHA="$XENGINE_GIT_REV" cargo build --release -p xe-server && \
    strip target/release/xe-server

FROM ${BASE_IMAGE} AS runtime
ARG BASE_IMAGE
ARG POLICY_FILE
ARG XENGINE_GIT_REV

LABEL org.opencontainers.image.source="https://github.com/EeroEternal/XEngine" \
      org.opencontainers.image.revision="${XENGINE_GIT_REV}" \
      xengine.backend="sail" \
      xengine.base_image="${BASE_IMAGE}" \
      xengine.policy_file="${POLICY_FILE}"

COPY --from=rust-builder /src/target/release/xe-server /usr/local/bin/xe-server
COPY worker /opt/xengine/worker
COPY ${POLICY_FILE} /etc/xengine/sail_approved_policy.json

# Install xengine_worker into the container Python environment without replacing
# the vendor SAIL PyTorch / triton-for-sail / HGGC stack from BASE_IMAGE.
RUN pip install --no-cache-dir --no-deps --no-build-isolation /opt/xengine/worker

# Bake Evolith-approved SAIL policy as default; explicit XENGINE_SAIL_* env vars
# passed at runtime by Nebula always take precedence over XENGINE_SAIL_POLICY_PATH.
ENV XENGINE_BACKEND=sail \
    XENGINE_WORKER_ROOT=/opt/xengine/worker \
    XENGINE_SAIL_POLICY_PATH=/etc/xengine/sail_approved_policy.json \
    HF_HOME=/model/.cache/huggingface \
    XDG_CACHE_HOME=/model/.cache \
    TRITON_CACHE_DIR=/model/.cache/triton \
    TORCH_EXTENSIONS_DIR=/model/.cache/torch_extensions

WORKDIR /opt/xengine
ENTRYPOINT ["xe-server"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
