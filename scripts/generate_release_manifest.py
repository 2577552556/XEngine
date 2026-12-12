#!/usr/bin/env python3
# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Generate and verify reproducible release manifests for `xengine` (#106 P0-A).

Emits a deterministic `xengine.release_manifest.v1` JSON document binding:
  - Git provenance (commit SHA, dirty flag)
  - Rust workspace version, member crates, and `Cargo.lock` SHA256 + package count
  - Python `xengine-worker` version and declared dependencies (`worker/pyproject.toml`)
  - Zero-vLLM runtime dependency declaration (`vllm_dependency`)
  - Container build files (`deploy/docker/Dockerfile.sm120`, `Dockerfile.sail`) SHA256
  - Supported capability matrix summary (`CAPABILITY_MATRIX` from `capabilities.py`)
  - Explicit third-party license & redistribution boundary registry

Note: Cryptographic hashes verify artifact integrity and reproducibility, NOT
third-party license compliance. Review `docs/guides/release-and-licenses.md`
before redistributing container images or bundled vendor SDKs.

Usage:
  python3 scripts/generate_release_manifest.py --out /tmp/xengine_release_manifest.json
  python3 scripts/generate_release_manifest.py --check /tmp/xengine_release_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any

RELEASE_MANIFEST_SCHEMA_VERSION = "xengine.release_manifest.v1"

THIRD_PARTY_LICENSE_BOUNDARIES: tuple[dict[str, str], ...] = (
    {
        "component": "xengine (Rust workspace + xengine-worker)",
        "license": "MIT",
        "redistribution": "Permitted with copyright & license notice.",
    },
    {
        "component": "Rust crates (Cargo.lock)",
        "license": "MIT / Apache-2.0 / BSD / ISC (per Cargo.lock)",
        "redistribution": "Audit transitive crate licenses via `cargo metadata` before binary release.",
    },
    {
        "component": "PyTorch / NumPy",
        "license": "BSD-3-Clause",
        "redistribution": "Permitted under BSD-3-Clause; retain notices.",
    },
    {
        "component": "FlashInfer / Triton",
        "license": "Apache-2.0 / MIT",
        "redistribution": "Permitted under respective open-source licenses.",
    },
    {
        "component": "NVIDIA CUDA Toolkit / NCCL (SM120 container base)",
        "license": "NVIDIA CUDA EULA / BSD-3-Clause (NCCL)",
        "redistribution": "Subject to NVIDIA redistribution terms; do not strip EULA notices.",
    },
    {
        "component": "T-Head SAIL SDK / HGGC / triton-for-sail / alixpu",
        "license": "Proprietary / Vendor SDK Agreement",
        "redistribution": "Restricted by vendor agreement; build Dockerfile.sail on customer/intranet base image only. Publish MIT-only artifacts publicly via deploy/docker/Dockerfile.sail-overlay.",
    },
    {
        "component": "Huawei CANN / Ascend runtime (Ascend 910C / 950DT container base)",
        "license": "Huawei Ascend / CANN EULA",
        "redistribution": "Subject to Huawei CANN redistribution terms; keep libxengine_ascend_ops_<soc>.so free of high-level aclnn/opapi/hccl/torch_npu linkage.",
    },
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_provenance(repo_root: Path) -> dict[str, Any]:
    def _run(*args: str) -> str:
        try:
            res = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                check=True,
                capture_output=True,
                text=True,
            )
            return res.stdout.strip()
        except Exception:
            return ""

    sha = _run("rev-parse", "HEAD") or "unknown"
    dirty = bool(_run("status", "--porcelain"))
    return {"git_sha": sha, "git_dirty": dirty}


def _count_cargo_lock_packages(cargo_lock: Path) -> int:
    count = 0
    for line in cargo_lock.read_text(encoding="utf-8").splitlines():
        if line.strip() == "[[package]]":
            count += 1
    return count


def generate_release_manifest(repo_root: Path) -> dict[str, Any]:
    """Build a deterministic `xengine.release_manifest.v1` dictionary for `repo_root`."""
    repo_root = repo_root.resolve()
    cargo_toml_path = repo_root / "Cargo.toml"
    cargo_lock_path = repo_root / "Cargo.lock"
    worker_pyproject_path = repo_root / "worker" / "pyproject.toml"

    cargo_toml = tomllib.loads(cargo_toml_path.read_text(encoding="utf-8"))
    worker_pyproject = tomllib.loads(worker_pyproject_path.read_text(encoding="utf-8"))

    ws = cargo_toml.get("workspace", {})
    ws_pkg = ws.get("package", {})
    ws_version = str(ws_pkg.get("version", "unknown"))
    ws_members = sorted(str(m) for m in ws.get("members", []))

    worker_proj = worker_pyproject.get("project", {})
    worker_version = str(worker_proj.get("version", "unknown"))
    worker_deps = list(worker_proj.get("dependencies", []))

    worker_root = str(repo_root / "worker")
    if worker_root not in sys.path:
        sys.path.insert(0, worker_root)

    from xengine_worker.capabilities import CAPABILITY_MATRIX

    dockerfiles: dict[str, str] = {}
    for rel in (
        "deploy/docker/Dockerfile.sm120",
        "deploy/docker/Dockerfile.ascend",
        "deploy/docker/Dockerfile.sail",
        "deploy/docker/Dockerfile.sail-overlay",
    ):
        p = repo_root / rel
        if p.is_file():
            dockerfiles[rel] = _sha256_file(p)

    key_files: dict[str, str] = {}
    for rel in (
        "Cargo.toml",
        "Cargo.lock",
        "worker/pyproject.toml",
        "worker/tests/fixtures/shm_layout_golden.json",
        "docs/benchmarks/sail_zw810e_dsv41_approved_policy.json",
        "scripts/ci_linux.sh",
    ):
        p = repo_root / rel
        if p.is_file():
            key_files[rel] = _sha256_file(p)

    sail_policy_path = repo_root / "docs" / "benchmarks" / "sail_zw810e_dsv41_approved_policy.json"
    bundled_policies: dict[str, Any] = {}
    if sail_policy_path.is_file():
        raw_pol = json.loads(sail_policy_path.read_text(encoding="utf-8"))
        bundled_policies["docs/benchmarks/sail_zw810e_dsv41_approved_policy.json"] = {
            "sha256": _sha256_file(sail_policy_path),
            "schema_version": str(raw_pol.get("schema_version", "legacy.flat")),
            "policy_id": str(raw_pol.get("policy_id", "")),
            "is_fingerprinted": bool(
                str(raw_pol.get("schema_version", "")).strip() == "xengine.policy.v1"
                and isinstance(raw_pol.get("fingerprint"), dict)
            ),
        }

    return {
        "schema_version": RELEASE_MANIFEST_SCHEMA_VERSION,
        "provenance": _git_provenance(repo_root),
        "rust_workspace": {
            "version": ws_version,
            "edition": str(ws_pkg.get("edition", "")),
            "rust_version": str(ws_pkg.get("rust-version", "")),
            "license": str(ws_pkg.get("license", "")),
            "members": ws_members,
            "cargo_lock_packages": _count_cargo_lock_packages(cargo_lock_path)
            if cargo_lock_path.is_file()
            else 0,
            "cargo_lock_sha256": _sha256_file(cargo_lock_path)
            if cargo_lock_path.is_file()
            else "",
        },
        "python_worker": {
            "name": str(worker_proj.get("name", "xengine-worker")),
            "version": worker_version,
            "requires_python": str(worker_proj.get("requires-python", "")),
            "license": str(worker_proj.get("license", "")),
            "dependencies": worker_deps,
            "version_matches_rust_workspace": worker_version == ws_version,
        },
        "vllm_dependency": {
            "requires_vllm": any(c.requires_vllm for c in CAPABILITY_MATRIX),
            "runners_requiring_vllm": [
                c.runner_class for c in CAPABILITY_MATRIX if c.requires_vllm
            ],
        },
        "capability_matrix": [
            {
                "backend": c.backend,
                "model_types": list(c.model_types),
                "runner_class": c.runner_class,
                "supported_precisions": list(c.supported_precisions),
                "supported_world_sizes": list(c.supported_world_sizes),
                "supported_pp_sizes": list(c.supported_pp_sizes),
                "required_page_block_tokens": c.required_page_block_tokens,
                "supports_apc": c.supports_apc,
                "requires_vllm": c.requires_vllm,
                "supports_response_format": c.supports_response_format,
                "supports_tool_calling": c.supports_tool_calling,
            }
            for c in CAPABILITY_MATRIX
        ],
        "bundled_policies": bundled_policies,
        "dockerfiles_sha256": dockerfiles,
        "key_files_sha256": key_files,
        "third_party_license_boundaries": list(THIRD_PARTY_LICENSE_BOUNDARIES),
    }


def verify_manifest_matches(repo_root: Path, expected_path: Path) -> list[str]:
    """Compare a saved manifest against the current repo state (ignoring git_dirty)."""
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    actual = generate_release_manifest(repo_root)
    diffs: list[str] = []
    if expected.get("schema_version") != RELEASE_MANIFEST_SCHEMA_VERSION:
        diffs.append(f"schema_version mismatch: {expected.get('schema_version')!r}")
    for section in (
        "rust_workspace",
        "python_worker",
        "vllm_dependency",
        "capability_matrix",
        "bundled_policies",
        "dockerfiles_sha256",
        "key_files_sha256",
    ):
        if expected.get(section) != actual.get(section):
            diffs.append(f"section '{section}' differs from current repository state")
    return diffs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify xengine release manifest")
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Path to xengine repository root",
    )
    parser.add_argument("--out", default="", help="Write manifest JSON to this path")
    parser.add_argument("--check", default="", help="Verify an existing manifest JSON matches repo")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root)

    if args.check:
        diffs = verify_manifest_matches(repo_root, Path(args.check))
        if diffs:
            for d in diffs:
                print(f"MANIFEST_MISMATCH: {d}", file=sys.stderr)
            return 1
        print(f"[xengine-manifest] OK matches {args.check}")
        return 0

    manifest = generate_release_manifest(repo_root)
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
        print(f"[xengine-manifest] wrote {out_path}")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
