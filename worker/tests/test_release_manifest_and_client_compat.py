# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Offline unit tests for P0-A release manifest and P0-B client compat suite (#106)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import re
import sys
import threading

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str):
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_generate_and_verify_release_manifest(tmp_path: Path):
    mod = _load_script("generate_release_manifest")
    manifest = mod.generate_release_manifest(_REPO_ROOT)
    assert manifest["schema_version"] == mod.RELEASE_MANIFEST_SCHEMA_VERSION
    assert manifest["python_worker"]["version_matches_rust_workspace"] is True
    assert manifest["rust_workspace"]["cargo_lock_packages"] > 0
    assert manifest["vllm_dependency"] == {
        "requires_vllm": False,
        "runners_requiring_vllm": [],
    }
    assert "deploy/docker/Dockerfile.sm120" in manifest["dockerfiles_sha256"]
    assert "deploy/docker/Dockerfile.ascend" in manifest["dockerfiles_sha256"]
    assert "deploy/docker/Dockerfile.sail" in manifest["dockerfiles_sha256"]
    assert "deploy/docker/Dockerfile.sail-overlay" in manifest["dockerfiles_sha256"]
    assert len(manifest["capability_matrix"]) >= 4
    assert len(manifest["third_party_license_boundaries"]) >= 6

    out = tmp_path / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    assert mod.verify_manifest_matches(_REPO_ROOT, out) == []

    tampered = dict(manifest)
    tampered["vllm_dependency"] = {"requires_vllm": True, "runners_requiring_vllm": ["Fake"]}
    out.write_text(json.dumps(tampered, indent=2, sort_keys=True), encoding="utf-8")
    diffs = mod.verify_manifest_matches(_REPO_ROOT, out)
    assert any("vllm_dependency" in d for d in diffs)


def test_verify_openai_client_compat_against_mock_server():
    mod = _load_script("verify_openai_client_compat")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            is_stream = bool(req.get("stream", False))

            if is_stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                kwargs = req.get("chat_template_kwargs") or {}
                if kwargs.get("enable_thinking"):
                    events = [
                        {"choices": [{"delta": {"reasoning_content": "12+30=42."}}]},
                        {"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]},
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": 5,
                                "total_tokens": 15,
                                "completion_tokens_details": {"reasoning_tokens": 3},
                            },
                        },
                    ]
                else:
                    events = [
                        {"choices": [{"delta": {"content": "你好，"}}]},
                        {"choices": [{"delta": {"content": "我是 xengine。"}, "finish_reason": "stop"}]},
                        {
                            "choices": [],
                            "usage": {"prompt_tokens": 8, "completion_tokens": 6, "total_tokens": 14},
                        },
                    ]
                try:
                    for ev in events:
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            rf = req.get("response_format") or {}
            tools = req.get("tools") or []
            messages = req.get("messages") or []
            last_msg = messages[-1] if messages else {}
            content_text = str(last_msg.get("content", ""))

            if rf.get("type") == "json_object":
                resp = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": '{"city":"Paris","country":"France"}'},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                }
            elif rf.get("type") == "json_schema":
                js = rf.get("json_schema") or {}
                if js.get("name") == "overlap_oneof":
                    err_payload = json.dumps(
                        {"error": {"message": "overlapping oneOf branches rejected"}}
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_payload)))
                    self.end_headers()
                    self.wfile.write(err_payload)
                    return
                if js.get("name") == "disjoint_action_oneof":
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": '{"action":"calc","expression":"6 * 7","result":42}',
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
                    }
                else:
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": '{"expression":"17 * 23","result":391}',
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                    }
            elif tools and req.get("tool_choice") == "required":
                resp = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":"Tokyo"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 10, "total_tokens": 22},
                }
            elif last_msg.get("role") == "tool":
                resp = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Tokyo is sunny and 22C."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
                }
            elif "14 + 29" in content_text:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "43"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }
            elif "9 * 12" in content_text:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "108"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }
            elif "100 - 37" in content_text:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "63"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }
            elif "81 / 9" in content_text:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "9"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
                }
            else:
                resp = {
                    "choices": [{"message": {"role": "assistant", "content": "1, 2, 3"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
                }

            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        report = mod.run_client_compat_suite(
            base_url=f"http://127.0.0.1:{port}",
            model="test-model",
        )
    finally:
        server.shutdown()
        server.server_close()

    assert report["schema_version"] == mod.CLIENT_COMPAT_SCHEMA_VERSION
    assert report["passed"] is True, report["checks"]
    assert len(report["checks"]) == 9
    assert all(c["passed"] for c in report["checks"])

    # Independent validator catches overlapping oneOf counterexample (`1` matches integer & number)
    overlap = {"oneOf": [{"type": "integer"}, {"type": "number"}]}
    assert mod.validate_against_json_schema(overlap, 1)
    assert not mod.validate_against_json_schema(overlap, 1.5)


def test_bundled_sail_policy_is_fingerprinted_and_fails_closed_on_mismatch():
    from xengine_worker.policy_artifact import (
        POLICY_SCHEMA_VERSION,
        RuntimeEnvironmentFingerprint,
        load_policy_file,
    )

    policy_path = _REPO_ROOT / "docs" / "benchmarks" / "sail_zw810e_dsv41_approved_policy.json"
    matching_env = RuntimeEnvironmentFingerprint(
        model="deepseek_v41",
        precision="fp8",
        device="T-Head PPU-ZW810E",
        world_size=8,
        interconnect="icn_p2p",
    )
    res_ok = load_policy_file(policy_path, current_env=matching_env)
    assert res_ok.schema_version == POLICY_SCHEMA_VERSION
    assert res_ok.is_fingerprinted is True
    assert res_ok.applied is True
    assert res_ok.effective_policy["ar_blocks"] == 64

    wrong_dev = RuntimeEnvironmentFingerprint(
        model="deepseek_v41",
        precision="fp8",
        device="NVIDIA RTX 6000D",
        world_size=8,
        interconnect="pcie_p2p",
    )
    res_bad = load_policy_file(policy_path, current_env=wrong_dev)
    assert res_bad.is_fingerprinted is True
    assert res_bad.applied is False
    assert res_bad.effective_policy == {}

    manifest_mod = _load_script("generate_release_manifest")
    manifest = manifest_mod.generate_release_manifest(_REPO_ROOT)
    bp = manifest["bundled_policies"]["docs/benchmarks/sail_zw810e_dsv41_approved_policy.json"]
    assert bp["is_fingerprinted"] is True
    assert bp["schema_version"] == POLICY_SCHEMA_VERSION


def test_bench_competitive_serving_separates_chunks_from_tokens_and_checks_real_tool_calls():
    mod = _load_script("bench_competitive_serving")
    state = {"emit_tool_calls": True, "include_usage": True}

    class _BenchHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages") or []
            tools = req.get("tools") or []
            has_tool_msg = any(m.get("role") == "tool" for m in messages)

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            if tools and not has_tool_msg:
                if state["emit_tool_calls"]:
                    # Two SSE chunks carrying incremental tool call, but 15 real completion tokens.
                    events = [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_metric_1",
                                                "type": "function",
                                                "function": {"name": "query_metric", "arguments": '{"metric":'},
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"arguments": '"p99_itl_ms"}'},
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ]
                        },
                    ]
                else:
                    events = [
                        {"choices": [{"delta": {"content": "I will not call any tool."}, "finish_reason": "stop"}]}
                    ]
            elif has_tool_msg:
                tool_msg = next(m for m in messages if m.get("role") == "tool")
                assert tool_msg.get("tool_call_id") == "call_metric_1"
                tool_data = json.loads(tool_msg["content"])
                reply = f"Incident {tool_data['incident_code']} observed value {tool_data['value_ms']} ms."
                events = [
                    {"choices": [{"delta": {"content": reply[:15]}}]},
                    {"choices": [{"delta": {"content": reply[15:]}, "finish_reason": "stop"}]},
                ]
            else:
                events = [
                    {"choices": [{"delta": {"content": "chunk1 "}}]},
                    {"choices": [{"delta": {"content": "chunk2"}, "finish_reason": "stop"}]},
                ]

            if state["include_usage"]:
                events.append(
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
                    }
                )

            for ev in events:
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _BenchHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"

        # 1. Valid tool calls + usage: 2 sessions x 2 turns = 4 requests, 2 SSE chunks each (8),
        #    15 completion tokens each (60). Tokens != chunks!
        res = mod.run_agent_multiturn(
            base_url=base_url,
            model="test-model",
            sessions=2,
            max_tokens=32,
            slo_ttft_ms=5000.0,
            slo_itl_ms=5000.0,
            num_gpus=8,
        )
        assert res["sse_chunks"] == 8
        assert res["output_tokens"] == 60
        assert res["token_count_source"] == "server_usage"
        assert res["agent_tasks"]["succeeded"] == 2
        assert res["agent_tasks"]["success_rate"] == 1.0
        assert res["agent_tasks"]["slo_passing_tasks"] == 2
        assert res["agent_tasks"]["gpu_seconds_per_successful_task"] is not None

        # 2. Model omits tool_calls -> MUST fail task rather than injecting fake user message.
        state["emit_tool_calls"] = False
        res_no_tc = mod.run_agent_multiturn(
            base_url=base_url,
            model="test-model",
            sessions=2,
            max_tokens=32,
            slo_ttft_ms=5000.0,
            slo_itl_ms=5000.0,
            num_gpus=8,
        )
        assert res_no_tc["agent_tasks"]["succeeded"] == 0
        assert res_no_tc["agent_tasks"]["failure_reasons"] == {"turn1_missing_tool_calls": 2}
        assert res_no_tc["agent_tasks"]["gpu_seconds_per_successful_task"] is None

        # 3. Missing usage -> MUST NOT fabricate output_tokens from SSE chunk count.
        state["emit_tool_calls"] = True
        state["include_usage"] = False
        res_no_usage = mod.run_agent_multiturn(
            base_url=base_url,
            model="test-model",
            sessions=1,
            max_tokens=32,
            slo_ttft_ms=5000.0,
            slo_itl_ms=5000.0,
            num_gpus=8,
        )
        assert res_no_usage["sse_chunks"] == 4
        assert res_no_usage["output_tokens"] is None
        assert res_no_usage["output_tok_per_s"] is None
        assert res_no_usage["token_count_source"] == "missing_usage"
        assert res_no_usage["usage_missing_requests"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_ascend_and_sail_overlay_dockerfiles_and_publish_gates(tmp_path: Path):
    ascend_df = (_REPO_ROOT / "deploy" / "docker" / "Dockerfile.ascend").read_text(encoding="utf-8")
    assert 'ENTRYPOINT ["xe-server"]' in ascend_df
    assert "XENGINE_WORKER_ROOT=/opt/xengine/worker" in ascend_df
    assert "build_ascend_aot.sh" in ascend_df

    overlay_df = (_REPO_ROOT / "deploy" / "docker" / "Dockerfile.sail-overlay").read_text(
        encoding="utf-8"
    )
    assert "FROM scratch" in overlay_df
    assert "x86_64-unknown-linux-musl" in overlay_df
    assert "public-mit-overlay-only" in overlay_df

    aot_script = (_REPO_ROOT / "scripts" / "build_ascend_aot.sh").read_text(encoding="utf-8")
    assert "liboptiling" in aot_script
    assert "MAX_GLIBC" in aot_script
    assert "RPATH|RUNPATH" in aot_script

    pub = _load_script("publish_release_image")
    pinned_digest = "vllm/vllm-openai@sha256:" + ("a" * 64)

    # 1. Proprietary full SAIL vendor image MUST be blocked for public registries.
    with pytest.raises(ValueError, match="Release-License-01"):
        pub.validate_publish_inputs(
            repo_root=_REPO_ROOT,
            engine="xengine",
            backend="sail",
            tag="v1.6.2",
            registry="ghcr.io/example",
            base_image=pinned_digest,
            mirror_registry="",
            soc_version="Ascend910_9392",
            push=False,
            confirm_publish=False,
            allow_dirty=True,
            allow_mutable_base=False,
            sign_image=False,
        )

    # 2. Unpinned base image MUST be rejected unless explicitly allowed for dry-run.
    with pytest.raises(ValueError, match="Release-Pin-02"):
        pub.validate_publish_inputs(
            repo_root=_REPO_ROOT,
            engine="xengine",
            backend="sm120",
            tag="v1.6.2",
            registry="ghcr.io/example",
            base_image="vllm/vllm-openai:v0.31.0",
            mirror_registry="",
            soc_version="",
            push=False,
            confirm_publish=False,
            allow_dirty=True,
            allow_mutable_base=False,
            sign_image=False,
        )

    # 3. --push without --confirm-publish MUST fail closed.
    with pytest.raises(ValueError, match="Release-Auth-01"):
        pub.validate_publish_inputs(
            repo_root=_REPO_ROOT,
            engine="xengine",
            backend="sail-overlay",
            tag="v1.6.2",
            registry="ghcr.io/example",
            base_image="",
            mirror_registry="",
            soc_version="",
            push=True,
            confirm_publish=False,
            allow_dirty=True,
            allow_mutable_base=False,
            sign_image=True,
        )

    # 4. Valid sail-overlay plan with mirror + cosign produces deterministic commands.
    plan = pub.validate_publish_inputs(
        repo_root=_REPO_ROOT,
        engine="xengine",
        backend="sail-overlay",
        tag="v1.6.2",
        registry="ghcr.io/example",
        base_image="",
        mirror_registry="registry.example.cn/public",
        soc_version="",
        push=True,
        confirm_publish=True,
        allow_dirty=True,
        allow_mutable_base=False,
        sign_image=True,
    )
    assert plan.image_ref == "ghcr.io/example/xengine:v1.6.2-sail-overlay"
    assert plan.mirror_cmd[:3] == ["skopeo", "copy", "--all"]
    assert plan.sign_cmd[:2] == ["cosign", "sign"]

    # 5. Privacy scanner catches RFC1918 private IPs and workstation paths.
    leaky = tmp_path / "leaky.txt"
    ip_str = ".".join(["10", "0", "0", "42"])
    leaky.write_text(f"ssh root@{ip_str}\n", encoding="utf-8")
    hits = pub.scan_files_for_privacy_leaks(tmp_path, ["leaky.txt"])
    assert any("private_ipv4" in h for h in hits)


def test_dockerfiles_rust_image_satisfies_workspace_and_lockfile_msrv():
    cargo_toml = (_REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
    msrv_match = re.search(r'^rust-version\s*=\s*"(\d+)\.(\d+)"', cargo_toml, re.MULTILINE)
    assert msrv_match is not None, "Cargo.toml must declare workspace rust-version"
    min_ver = (int(msrv_match.group(1)), int(msrv_match.group(2)))

    # Cargo.lock pins transitive crates (e.g. uuid >= 1.29) whose MSRV is rustc >= 1.89.
    cargo_lock = (_REPO_ROOT / "Cargo.lock").read_text(encoding="utf-8")
    if re.search(r'name = "uuid"\nversion = "1\.(?:2[9-9]|[3-9]\d)\.', cargo_lock):
        min_ver = max(min_ver, (1, 89))

    dockerfiles = sorted((_REPO_ROOT / "deploy" / "docker").glob("Dockerfile.*"))
    assert dockerfiles, "Expected at least one deploy/docker/Dockerfile.*"
    for df in dockerfiles:
        text = df.read_text(encoding="utf-8")
        m = re.search(r"^ARG\s+RUST_IMAGE=rust:(\d+)\.(\d+)", text, re.MULTILINE)
        assert m is not None, (
            f"[Docker-Rust-MSRV-01] {df.name} must pin ARG RUST_IMAGE=rust:<major>.<minor>-... "
            "| Unpinned or missing Rust builder images break reproducible musl/release Docker builds "
            "| Fix: set `ARG RUST_IMAGE=rust:1.100-bookworm` (or newer) in deploy/docker/Dockerfile.*."
        )
        df_ver = (int(m.group(1)), int(m.group(2)))
        assert df_ver >= min_ver, (
            f"[Docker-Rust-MSRV-01] {df.name} uses rust:{df_ver[0]}.{df_ver[1]} < required "
            f"{min_ver[0]}.{min_ver[1]} | Cargo.lock fails to build under older rustc images "
            f"| Fix: bump `ARG RUST_IMAGE` in {df.name} to rust:{min_ver[0]}.{min_ver[1]}+ (e.g. rust:1.100-bookworm)."
        )
