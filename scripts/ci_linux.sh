#!/usr/bin/env bash
set -euo pipefail

# Run full xengine Rust + Python CI gates on Linux ONLY (never on GitHub Actions or macOS).
#
# Execution modes:
#   - Direct on-Linux mode: When invoked directly on a Linux machine with `--local` (or with no
#     remote host configured), runs CI in-place inside the local checkout.
#   - Remote dispatch mode: When `--host` / `XENGINE_CI_HOST` is configured (e.g. from macOS to an
#     intranet Linux machine), syncs via rsync+ssh and runs CI on the target Linux host.
#
# Configuration precedence (highest to lowest):
#   1. CLI flags: --local | --host <user@host> --port <port> --dir <remote_dir> --ssh-opts <opts>
#   2. Environment variables: XENGINE_CI_HOST, XENGINE_CI_PORT, XENGINE_CI_DIR, XENGINE_CI_SSH_OPTS
#   3. Repo-local config: <repo>/.ci_linux.env (gitignored)
#   4. User config: ~/.config/xengine/ci_linux.env

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ENV_HOST="${XENGINE_CI_HOST-}"
ENV_PORT="${XENGINE_CI_PORT-}"
ENV_DIR="${XENGINE_CI_DIR-}"
ENV_SSH_OPTS="${XENGINE_CI_SSH_OPTS-}"

for cfg in "$HOME/.config/xengine/ci_linux.env" "$ROOT_DIR/.ci_linux.env"; do
  if [ -f "$cfg" ]; then
    # shellcheck disable=SC1090
    source "$cfg"
  fi
done

REMOTE_HOST="${ENV_HOST:-${XENGINE_CI_HOST-}}"
REMOTE_PORT="${ENV_PORT:-${XENGINE_CI_PORT:-22}}"
REMOTE_DIR="${ENV_DIR:-${XENGINE_CI_DIR:-xengine-ci}}"
SSH_OPTS="${ENV_SSH_OPTS:-${XENGINE_CI_SSH_OPTS:--o BatchMode=yes}}"
FORCE_LOCAL=0
QUIET_MODE=0
FORCE_SYNC=0
FAIL_ON_GPU_GAP=0
GPU_EVIDENCE_PATH=""
DIFF_BASE=""

usage() {
  cat <<'EOF'
Usage: ./scripts/ci_linux.sh [options]

Options:
  --local                     Run CI directly on the current machine (requires Linux; refused on macOS)
  --host <user@host>          Intranet Linux SSH target (or set XENGINE_CI_HOST)
  --port <port>               SSH port (default: 22, or XENGINE_CI_PORT)
  --dir <remote_dir>          Remote workspace directory (default: xengine-ci, or XENGINE_CI_DIR)
  --ssh-opts <opts>           Extra ssh options (default: "-o BatchMode=yes", or XENGINE_CI_SSH_OPTS)
  --quiet                     Low-token agent mode: hide passing logs, expand full output only on failure
  --force-sync                Force re-running `uv pip install -e ./worker[test]` even if lockfile hash matches
  --diff-base <git-ref>       Git ref to diff against for GPU-coverage gap detection (default: HEAD working tree)
  --fail-on-gpu-gap           Exit non-zero when modified files require GPU suites and no --gpu-evidence is given
  --gpu-evidence <path>       Non-empty GPU container test receipt satisfying --fail-on-gpu-gap
  -h, --help                  Show this help message

Config files (optional, lowest precedence):
  ~/.config/xengine/ci_linux.env
  <repo>/.ci_linux.env
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --local)
      FORCE_LOCAL=1
      shift
      ;;
    --host)
      REMOTE_HOST="${2:?--host requires a value}"
      shift 2
      ;;
    --port)
      REMOTE_PORT="${2:?--port requires a value}"
      shift 2
      ;;
    --dir)
      REMOTE_DIR="${2:?--dir requires a value}"
      shift 2
      ;;
    --ssh-opts)
      SSH_OPTS="${2:?--ssh-opts requires a value}"
      shift 2
      ;;
    --quiet)
      QUIET_MODE=1
      shift
      ;;
    --force-sync)
      FORCE_SYNC=1
      shift
      ;;
    --diff-base)
      DIFF_BASE="${2:?--diff-base requires a value}"
      shift 2
      ;;
    --fail-on-gpu-gap)
      FAIL_ON_GPU_GAP=1
      shift
      ;;
    --gpu-evidence)
      GPU_EVIDENCE_PATH="${2:?--gpu-evidence requires a value}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

check_gpu_coverage_gap() {
  if ! git -C "$ROOT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    return 0
  fi
  local changed_files
  if [ -n "$DIFF_BASE" ]; then
    changed_files="$(git -C "$ROOT_DIR" diff --name-only "$DIFF_BASE" 2>/dev/null || true)"
  else
    changed_files="$(
      {
        git -C "$ROOT_DIR" diff --name-only HEAD 2>/dev/null || true
        git -C "$ROOT_DIR" ls-files --others --exclude-standard 2>/dev/null || true
      } | sort -u
    )"
  fi
  [ -z "$changed_files" ] && return 0

  local required_suites=()
  local need_cuda_driver=0
  local need_dram_kv=0
  local need_topk=0
  local need_sampler=0
  local need_phase_gpu=0

  while IFS= read -r f; do
    [ -z "$f" ] && continue
    case "$f" in
      worker/third_party/evokernels*.whl|worker/third_party/evokernels.sha256)
        need_phase_gpu=1
        need_dram_kv=1
        need_topk=1
        ;;
      worker/xengine_worker/cuda_driver.py|worker/xengine_worker/runahead.py)
        need_cuda_driver=1
        ;;
      worker/xengine_worker/kv_dram_tier.py|worker/xengine_worker/kernels_sm120/sm_h2d.py)
        need_dram_kv=1
        ;;
      worker/xengine_worker/kernels_sm120/topk_canon.py)
        need_topk=1
        ;;
      worker/xengine_worker/sampler.py)
        need_sampler=1
        ;;
      worker/xengine_worker/kernels_*/*|worker/xengine_worker/models/*)
        need_phase_gpu=1
        ;;
    esac
  done <<<"$changed_files"

  [ "$need_cuda_driver" -eq 1 ] && required_suites+=("worker/tests/test_cuda_driver_and_runahead.py")
  [ "$need_dram_kv" -eq 1 ] && required_suites+=("worker/tests/test_dram_kv_tier.py")
  [ "$need_topk" -eq 1 ] && required_suites+=("worker/tests/test_topk_canon.py")
  [ "$need_sampler" -eq 1 ] && required_suites+=("worker/tests/test_sampler.py")
  [ "$need_phase_gpu" -eq 1 ] && required_suites+=("worker/tests/phase0" "worker/tests/phase2" "worker/tests/phase3")

  if [ "${#required_suites[@]}" -eq 0 ]; then
    return 0
  fi

  echo ""
  echo "[GPU-VERIFY-REQUIRED] Modified files touch PyTorch/GPU suites skipped by CPU-only ci_linux.sh:"
  for s in "${required_suites[@]}"; do
    echo "  - $s"
  done
  echo "Run inside the PyTorch/GPU runtime container before promoting/merging:"
  echo "  pytest -q ${required_suites[*]}"

  if [ "$FAIL_ON_GPU_GAP" -eq 1 ]; then
    if [ -n "$GPU_EVIDENCE_PATH" ] && [ -s "$GPU_EVIDENCE_PATH" ]; then
      echo "[GPU-VERIFY-EVIDENCE] Accepted non-empty GPU evidence receipt: $GPU_EVIDENCE_PATH"
    else
      echo "Error: --fail-on-gpu-gap set and no non-empty --gpu-evidence receipt provided." >&2
      return 3
    fi
  fi
}

run_step() {
  local label="$1"
  shift
  local t0 t1 dt
  t0="$(date +%s)"
  if [ "$QUIET_MODE" -eq 1 ]; then
    local log_file
    log_file="$(mktemp)"
    if "$@" >"$log_file" 2>&1; then
      t1="$(date +%s)"
      dt=$((t1 - t0))
      echo "[OK] $label (${dt}s)"
      rm -f "$log_file"
    else
      local rc=$?
      echo "[FAIL] $label (exit $rc)" >&2
      cat "$log_file" >&2
      rm -f "$log_file"
      return "$rc"
    fi
  else
    echo "--- $label"
    "$@"
  fi
}

sync_venv_if_needed() {
  local stamp_file=".venv/.deps_sha256"
  local current_hash
  current_hash="$({ cat worker/pyproject.toml; [ -f worker/uv.lock ] && cat worker/uv.lock || true; } | sha256sum | awk '{print $1}')"
  if [ ! -x .venv/bin/python ]; then
    run_step "uv venv --python 3.12 .venv" uv venv --python 3.12 .venv
  fi
  if [ "$FORCE_SYNC" -eq 1 ] || [ ! -f "$stamp_file" ] || [ "$(cat "$stamp_file" 2>/dev/null || true)" != "$current_hash" ]; then
    run_step "uv pip install -e ./worker[test]" uv pip install -q --python .venv/bin/python -e "./worker[test]"
    printf '%s\n' "$current_hash" >"$stamp_file"
  elif [ "$QUIET_MODE" -eq 1 ]; then
    echo "[SKIP] uv pip install -e ./worker[test] (lockfile hash unchanged)"
  fi
}

run_ci_steps() {
  local work_dir="$1"
  export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
  cd "$work_dir"

  run_step "cargo fmt --all --check" cargo fmt --all --check
  run_step "cargo clippy --workspace --all-targets -- -D warnings" cargo clippy --workspace --all-targets -- -D warnings
  run_step "cargo test --workspace --quiet" cargo test --workspace --quiet

  sync_venv_if_needed
  (cd worker/third_party && sha256sum -c evokernels.sha256)
  run_step "install offline EvoKernels" uv pip install --no-index --no-deps --reinstall --python .venv/bin/python worker/third_party/evokernels-0.2.10-py3-none-any.whl
  run_step "ruff check worker/" .venv/bin/ruff check worker/

  # Note: `worker[test]` on the CPU-only Linux CI host does not install PyTorch or
  # require GPUs. The ignored suites below MUST be run in the PyTorch/GPU container
  # (e.g. SM120 8-GPU / SAIL runtime) whenever touching CUDA driver/runahead,
  # DRAM KV tiering, canonical Top-K (`topk_canon`), or phase0/2/3 kernels.
  run_step "pytest CPU/SHM/AST suites" .venv/bin/pytest -q --tb=short \
    worker/tests \
    --ignore=worker/tests/phase0 \
    --ignore=worker/tests/phase2 \
    --ignore=worker/tests/phase3 \
    --ignore=worker/tests/test_cuda_driver_and_runahead.py \
    --ignore=worker/tests/test_dram_kv_tier.py \
    --ignore=worker/tests/test_topk_canon.py
}

HOST_OS="$(uname -s)"

if [ "$FORCE_LOCAL" -eq 1 ] || [ -z "$REMOTE_HOST" ]; then
  if [ "$HOST_OS" != "Linux" ]; then
    echo "Error: Refusing to run xengine CI locally on $HOST_OS (macOS does not run CI)." >&2
    echo "Run ./scripts/ci_linux.sh directly on your intranet Linux machine, or configure XENGINE_CI_HOST." >&2
    exit 2
  fi
  echo "==> Running xengine CI directly on Linux host ($(hostname))"
  run_ci_steps "$ROOT_DIR"
  check_gpu_coverage_gap
  exit 0
fi

if [ "$QUIET_MODE" -eq 0 ]; then
  echo "==> Syncing $ROOT_DIR -> $REMOTE_HOST:$REMOTE_DIR (port $REMOTE_PORT)"
fi
rsync -az --delete \
  --exclude '/.git/' \
  --exclude '/target/' \
  --exclude '/.venv/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '/docs/assets/' \
  --exclude '/.ci_linux.env' \
  -e "ssh -p $REMOTE_PORT $SSH_OPTS" \
  "$ROOT_DIR/" "$REMOTE_HOST:$REMOTE_DIR/"

if [ "$QUIET_MODE" -eq 0 ]; then
  echo "==> Running Linux Rust + Python CI on $REMOTE_HOST"
fi
# shellcheck disable=SC2086
ssh -p "$REMOTE_PORT" $SSH_OPTS "$REMOTE_HOST" bash -s -- "$REMOTE_DIR" "$QUIET_MODE" "$FORCE_SYNC" <<'EOF'
set -euo pipefail
if [ "$(uname -s)" != "Linux" ]; then
  echo "Error: Target CI host must be Linux, got $(uname -s)" >&2
  exit 2
fi
REMOTE_DIR="${1/#\~/$HOME}"
QUIET_MODE="${2:-0}"
FORCE_SYNC="${3:-0}"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
cd "$REMOTE_DIR"

run_step() {
  local label="$1"
  shift
  local t0 t1 dt
  t0="$(date +%s)"
  if [ "$QUIET_MODE" -eq 1 ]; then
    local log_file
    log_file="$(mktemp)"
    if "$@" >"$log_file" 2>&1; then
      t1="$(date +%s)"
      dt=$((t1 - t0))
      echo "[OK] $label (${dt}s)"
      rm -f "$log_file"
    else
      local rc=$?
      echo "[FAIL] $label (exit $rc)" >&2
      cat "$log_file" >&2
      rm -f "$log_file"
      return "$rc"
    fi
  else
    echo "--- $label"
    "$@"
  fi
}

run_step "cargo fmt --all --check" cargo fmt --all --check
run_step "cargo clippy --workspace --all-targets -- -D warnings" cargo clippy --workspace --all-targets -- -D warnings
run_step "cargo test --workspace --quiet" cargo test --workspace --quiet

STAMP_FILE=".venv/.deps_sha256"
CURRENT_HASH="$({ cat worker/pyproject.toml; [ -f worker/uv.lock ] && cat worker/uv.lock || true; } | sha256sum | awk '{print $1}')"
if [ ! -x .venv/bin/python ]; then
  run_step "uv venv --python 3.12 .venv" uv venv --python 3.12 .venv
fi
if [ "$FORCE_SYNC" -eq 1 ] || [ ! -f "$STAMP_FILE" ] || [ "$(cat "$STAMP_FILE" 2>/dev/null || true)" != "$CURRENT_HASH" ]; then
  run_step "uv pip install -e ./worker[test]" uv pip install -q --python .venv/bin/python -e "./worker[test]"
  printf '%s\n' "$CURRENT_HASH" >"$STAMP_FILE"
elif [ "$QUIET_MODE" -eq 1 ]; then
  echo "[SKIP] uv pip install -e ./worker[test] (lockfile hash unchanged)"
fi

(cd worker/third_party && sha256sum -c evokernels.sha256)
run_step "install offline EvoKernels" uv pip install --no-index --no-deps --reinstall --python .venv/bin/python worker/third_party/evokernels-0.2.10-py3-none-any.whl
run_step "ruff check worker/" .venv/bin/ruff check worker/

run_step "pytest CPU/SHM/AST suites" .venv/bin/pytest -q --tb=short \
  worker/tests \
  --ignore=worker/tests/phase0 \
  --ignore=worker/tests/phase2 \
  --ignore=worker/tests/phase3 \
  --ignore=worker/tests/test_cuda_driver_and_runahead.py \
  --ignore=worker/tests/test_dram_kv_tier.py \
  --ignore=worker/tests/test_topk_canon.py
EOF

check_gpu_coverage_gap
