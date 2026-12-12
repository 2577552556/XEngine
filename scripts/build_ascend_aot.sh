#!/usr/bin/env bash
# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT
#
# Build and ABI-audit the self-contained Ascend C AOT operator + thin aclrt
# runtime library (`libxengine_ascend_ops.so`).
#
# Compiling against the oldest target baseline CANN (e.g., CANN 9.1.0) produces
# a single forward-compatible `.so` that runs on both baseline and newer CANN
# runtimes with zero `aclnn` (`libopapi.so`), zero `HCCL` (`libhccl.so`), and
# zero `torch_npu` / `libtorch` linkage.
#
# Usage:
#   ./scripts/build_ascend_aot.sh [--soc Ascend910_9392] [--cann /usr/local/Ascend/cann]
#                                 [--cann-major 9|8|none] [--build-dir PATH]
#                                 [--install-prebuilt] [--clean]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CSRC_DIR="${REPO_ROOT}/worker/xengine_worker/kernels_ascend/csrc"
PREBUILT_DIR="${REPO_ROOT}/worker/xengine_worker/kernels_ascend/prebuilt"

SOC_VERSION="${SOC_VERSION:-Ascend910_9392}"
CANN_ROOT="${ASCEND_HOME_PATH:-}"
CANN_MAJOR_OVERRIDE="${CANN_MAJOR:-}"
BUILD_DIR=""
INSTALL_PREBUILT=0
CLEAN=0
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 16)}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || echo python3)}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc)
            SOC_VERSION="$2"
            shift 2
            ;;
        --cann)
            CANN_ROOT="$2"
            shift 2
            ;;
        --cann-major)
            CANN_MAJOR_OVERRIDE="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --jobs|-j)
            JOBS="$2"
            shift 2
            ;;
        --install-prebuilt)
            INSTALL_PREBUILT=1
            shift
            ;;
        --clean)
            CLEAN=1
            shift
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${CANN_ROOT}" ]]; then
    for cand in /usr/local/Ascend/cann /usr/local/Ascend/ascend-toolkit/latest; do
        if [[ -d "${cand}" ]]; then
            CANN_ROOT="${cand}"
            break
        fi
    done
fi

if [[ -z "${CANN_ROOT}" || ! -d "${CANN_ROOT}" ]]; then
    echo "ERROR: CANN toolkit root not found (set --cann or ASCEND_HOME_PATH)" >&2
    exit 1
fi

if [[ -z "${BUILD_DIR}" ]]; then
    BUILD_DIR="${CSRC_DIR}/build"
fi

if [[ "${CLEAN}" -eq 1 ]]; then
    rm -rf "${BUILD_DIR}"
fi

mkdir -p "${BUILD_DIR}"

detect_cann_version() {
    local root="$1"
    local resolved
    resolved="$(readlink -f "${root}" 2>/dev/null || echo "${root}")"
    local rel cfg val
    for rel in \
        version.cfg \
        aarch64-linux/ascend_toolkit_install.info \
        aarch64-linux/ascend_cann_install.info \
        x86_64-linux/ascend_toolkit_install.info \
        x86_64-linux/ascend_cann_install.info \
        x86_64-linux/ascend_ops_install.info \
        runtime/version.info; do
        cfg="${resolved}/${rel}"
        if [[ -f "${cfg}" ]]; then
            val="$(grep -iE '^(version|runtime_running_version)=' "${cfg}" 2>/dev/null | head -n 1 | cut -d= -f2- | tr -d '[]\r ' || true)"
            if [[ -n "${val}" ]]; then
                echo "${val}"
                return 0
            fi
        fi
    done
    if [[ "${resolved}" =~ [Cc][Aa][Nn][Nn][-_]?([0-9]+\.[0-9]+([.0-9A-Za-z_-]*)?) ]]; then
        echo "${BASH_REMATCH[1]}"
        return 0
    fi
    return 0
}

CANN_VERSION="$(detect_cann_version "${CANN_ROOT}")"
CANN_MAJOR=""
if [[ "${CANN_MAJOR_OVERRIDE}" == "none" ]]; then
    CANN_MAJOR=""
elif [[ -n "${CANN_MAJOR_OVERRIDE}" ]]; then
    if [[ ! "${CANN_MAJOR_OVERRIDE}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: --cann-major must be a positive integer or 'none' (got '${CANN_MAJOR_OVERRIDE}')" >&2
        exit 2
    fi
    CANN_MAJOR="${CANN_MAJOR_OVERRIDE}"
elif [[ "${CANN_VERSION}" =~ ([0-9]+)\.[0-9]+ ]]; then
    CANN_MAJOR="${BASH_REMATCH[1]}"
fi

echo "[xengine-aot] SOC_VERSION=${SOC_VERSION}"
echo "[xengine-aot] CANN_ROOT=${CANN_ROOT}"
echo "[xengine-aot] CANN_VERSION=${CANN_VERSION:-unknown} CANN_MAJOR=${CANN_MAJOR:-none}"
echo "[xengine-aot] BUILD_DIR=${BUILD_DIR}"

cmake -B "${BUILD_DIR}" -S "${CSRC_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${CANN_ROOT}" \
    -DASCEND_PYTHON_EXECUTABLE="${PYTHON_BIN}"

cmake --build "${BUILD_DIR}" -j "${JOBS}"

SO_PATH="${BUILD_DIR}/libxengine_ascend_ops.so"
if [[ ! -f "${SO_PATH}" ]]; then
    echo "ERROR: expected output missing: ${SO_PATH}" >&2
    exit 1
fi

echo "[xengine-aot] Built $(ls -lh "${SO_PATH}" | awk '{print $5}') -> ${SO_PATH}"

if command -v readelf >/dev/null 2>&1; then
    NEEDED="$(readelf -d "${SO_PATH}" | grep '(NEEDED)' || true)"
    echo "[xengine-aot] ELF DT_NEEDED audit:"
    echo "${NEEDED}"
    FORBIDDEN_RE='libopapi\.so|libnnopbase\.so|libhccl\.so|libtorch|libtorch_npu|libcann_ops|liboptiling\.so'
    if echo "${NEEDED}" | grep -Eq "${FORBIDDEN_RE}"; then
        echo "ERROR: forbidden high-level dependency detected in ${SO_PATH}!" >&2
        exit 1
    fi
    RPATHS="$(readelf -d "${SO_PATH}" | grep -E '\((RPATH|RUNPATH)\)' || true)"
    if echo "${RPATHS}" | grep -Eq '\[/'; then
        echo "ERROR: absolute RPATH/RUNPATH detected in ${SO_PATH}: ${RPATHS}" >&2
        exit 1
    fi
    MAX_GLIBC="${MAX_GLIBC:-2.34}"
    MAX_GLIBCXX="${MAX_GLIBCXX:-3.4.29}"
    if readelf -V "${SO_PATH}" >/dev/null 2>&1; then
        "${PYTHON_BIN}" - "${SO_PATH}" "${MAX_GLIBC}" "${MAX_GLIBCXX}" <<'PYEOF'
import re, subprocess, sys

so_path, max_glibc_s, max_glibcxx_s = sys.argv[1], sys.argv[2], sys.argv[3]
parse_v = lambda s: tuple(int(p) for p in s.split("."))
max_glibc = parse_v(max_glibc_s)
max_glibcxx = parse_v(max_glibcxx_s)
out = subprocess.check_output(["readelf", "-V", so_path], text=True, errors="replace")
errors = []
for v in set(re.findall(r"GLIBC_(\d+\.\d+(?:\.\d+)?)", out)):
    if parse_v(v) > max_glibc:
        errors.append(f"GLIBC_{v} > {max_glibc_s}")
for v in set(re.findall(r"GLIBCXX_(\d+\.\d+(?:\.\d+)?)", out)):
    if parse_v(v) > max_glibcxx:
        errors.append(f"GLIBCXX_{v} > {max_glibcxx_s}")
if errors:
    print(f"ERROR: ELF symbol version gate failed for {so_path}: {', '.join(sorted(errors))}", file=sys.stderr)
    sys.exit(1)
PYEOF
    fi
    echo "[xengine-aot] ELF hygiene PASS (zero aclnn/opapi/hccl/torch_npu/optiling, no absolute RPATH, GLIBC<=${MAX_GLIBC}, GLIBCXX<=${MAX_GLIBCXX})"
fi

if [[ "${INSTALL_PREBUILT}" -eq 1 ]]; then
    mkdir -p "${PREBUILT_DIR}"
    SAFE_SOC="$(printf '%s' "${SOC_VERSION}" | tr -c 'A-Za-z0-9_.-' '_')"
    if [[ -n "${CANN_MAJOR}" ]]; then
        OUT_SO="${PREBUILT_DIR}/libxengine_ascend_ops_${SAFE_SOC}_cann${CANN_MAJOR}.so"
    else
        OUT_SO="${PREBUILT_DIR}/libxengine_ascend_ops_${SAFE_SOC}.so"
    fi
    cp -f "${SO_PATH}" "${OUT_SO}"
    echo "[xengine-aot] Installed prebuilt artifact -> ${OUT_SO}"
fi
