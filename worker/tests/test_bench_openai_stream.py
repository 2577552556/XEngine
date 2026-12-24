# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for scripts/bench_openai_stream.py token counting and failure accounting."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


def _load_bench_module() -> Any:
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "bench_openai_stream.py"
    spec = importlib.util.spec_from_file_location("bench_openai_stream", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_single_sse_event_with_multiple_tokens_uses_usage_completion_tokens() -> None:
    """When one SSE chunk carries 3 tokens, usage.completion_tokens=3 must take precedence."""
    mod = _load_bench_module()
    ticks = iter([1.05, 1.15])
    lines = [
        b'data: {"choices":[{"delta":{"content":"foo bar baz"},"finish_reason":null}]}\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}\n',
        b"data: [DONE]\n",
    ]
    res = mod.parse_sse_stream(lines, start_time=1.0, clock=lambda: next(ticks))
    assert res["ok"] is True
    assert res["tokens"] == 3
    assert res["sse_events"] == 1
    assert res["token_source"] == "usage"
    assert res["finish_reason"] == "length"


def test_truncated_stream_without_done_or_finish_reason_fails() -> None:
    """Mid-stream disconnect must fail instead of reporting ok=True."""
    mod = _load_bench_module()
    ticks = iter([1.05, 1.10])
    truncated_no_done = [
        b'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}\n',
    ]
    res1 = mod.parse_sse_stream(truncated_no_done, start_time=1.0, clock=lambda: next(ticks))
    assert res1["ok"] is False
    assert "incomplete stream" in res1["error"]

    ticks2 = iter([1.05, 1.10])
    done_without_finish = [
        b'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}\n',
        b"data: [DONE]\n",
    ]
    res2 = mod.parse_sse_stream(done_without_finish, start_time=1.0, clock=lambda: next(ticks2))
    assert res2["ok"] is False
    assert "finish_reason" in res2["error"]


def test_server_error_event_in_sse_stream_fails() -> None:
    """Server error payloads inside SSE stream must fail instead of reporting ok=True."""
    mod = _load_bench_module()
    json_err_lines = [
        b'data: {"error":{"code":"engine_faulted","message":"rank 0 timed out"}}\n',
        b"data: [DONE]\n",
    ]
    res1 = mod.parse_sse_stream(json_err_lines, start_time=0.0)
    assert res1["ok"] is False
    assert "server error event" in res1["error"]

    sse_err_event_lines = [
        b"event: error\n",
        b'data: {"message":"upstream reset"}\n',
    ]
    res2 = mod.parse_sse_stream(sse_err_event_lines, start_time=0.0)
    assert res2["ok"] is False
    assert "sse error event" in res2["error"]


def test_aggregate_rounds_counts_failures_from_all_rounds() -> None:
    """When round 1 passes and round 2 fails completely, aggregate must report 1/1 not 1/0."""
    mod = _load_bench_module()
    round1 = {
        "concurrency": 1,
        "ok": 1,
        "failed": 0,
        "out_tps": 100.0,
        "per_user_tps": 100.0,
        "ttft_ms_median": 25.0,
        "tpot_ms_mean": 9.0,
        "p99_itl_ms": 9.2,
        "avg_out_tokens": 128.0,
        "token_sources": ["usage"],
    }
    round2 = {
        "concurrency": 1,
        "ok": 0,
        "failed": 1,
        "error": "incomplete stream: missing [DONE] sentinel",
    }
    agg = mod.aggregate_rounds(1, [round1, round2])
    assert agg["ok"] == 1
    assert agg["failed"] == 1
    assert agg["ok_fail"] == "1/1"
    assert agg["rounds_ok"] == 1
    assert agg["rounds_failed"] == 1
    assert agg["rounds_total"] == 2


def test_failed_and_cancelled_finish_reasons_are_rejected_even_with_usage_and_done() -> None:
    """P1 regression: finish_reason='failed'/'cancelled' with usage + [DONE] must fail."""
    mod = _load_bench_module()
    for bad_reason in ("failed", "cancelled", "content_filter"):
        ticks = iter([1.05, 1.10])
        lines = [
            b'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":null}]}\n',
            f'data: {{"choices":[{{"delta":{{}},"finish_reason":"{bad_reason}"}}]}}\n'.encode(),
            b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}\n',
            b"data: [DONE]\n",
        ]
        res = mod.parse_sse_stream(
            lines, start_time=1.0, clock=ticks.__next__, require_usage=True
        )
        assert res["ok"] is False
        assert bad_reason in res["error"]


def test_zero_output_delta_stream_is_rejected_instead_of_zero_ttft() -> None:
    """P2 regression: usage>0 with zero streamed output deltas must fail, not log 0ms TTFT."""
    mod = _load_bench_module()
    lines = [
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13}}\n',
        b"data: [DONE]\n",
    ]
    res = mod.parse_sse_stream(lines, start_time=1.0, require_usage=True)
    assert res["ok"] is False
    assert "TTFT" in res["error"]


def test_cli_http_end_to_end_finish_reason_failed_cancelled_and_stop() -> None:
    """End-to-end HTTP SSE test matching reviewer repro: failed/cancelled -> 0/2 rc=1, stop -> 2/0 rc=0."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import subprocess
    import sys
    import threading

    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "bench_openai_stream.py"
    state = {"finish_reason": "stop"}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return None

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            fr = state["finish_reason"]
            body = (
                b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
                + f'data: {{"choices":[{{"delta":{{}},"finish_reason":"{fr}"}}]}}\n\n'.encode()
                + b'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}\n\n'
                + b"data: [DONE]\n\n"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for reason, exp_rc, exp_ok_fail in (
            ("failed", 1, "0/2"),
            ("cancelled", 1, "0/2"),
            ("stop", 0, "2/0"),
        ):
            state["finish_reason"] = reason
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script_path),
                    "--base-url",
                    f"http://127.0.0.1:{port}",
                    "--model",
                    "test",
                    "--concurrency",
                    "1",
                    "--rounds",
                    "2",
                    "--require-usage",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == exp_rc, (reason, proc.stdout, proc.stderr)
            json_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON ")]
            assert len(json_lines) == 1
            payload = json.loads(json_lines[0][5:])
            assert payload["rows"][0]["ok_fail"] == exp_ok_fail
            if reason == "stop":
                assert payload["rows"][0]["finish_reasons"] == {"stop": 2}
                assert payload["rows"][0]["avg_sse_events"] == 1.0
    finally:
        server.shutdown()
        server.server_close()


def test_fixed_output_requires_exact_usage_and_sends_ignore_eos(monkeypatch: Any) -> None:
    import io
    import json

    mod = _load_bench_module()
    calls = []

    def respond(req: Any, timeout: int) -> io.BytesIO:
        calls.append(json.loads(req.data))
        usage = b"" if tokens is None else (
            "data: " + json.dumps({"usage": {"completion_tokens": tokens}}) + "\n"
        ).encode()
        return io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"a"},"finish_reason":"stop"}]}\n'
            + usage + b"data: [DONE]\n"
        )

    monkeypatch.setattr(mod.urllib.request, "urlopen", respond)
    for fixed, count, ok in [(False, 1, True), (True, None, False), (True, 1, False),
                              (True, 129, False), (True, 128, True)]:
        tokens = count
        row = mod.run_round("http://localhost", "test", "", 1, 128, "test", fixed_output=fixed)
        assert row["ok"] == int(ok)
        assert calls[-1].get("ignore_eos") is (True if fixed else None)


def test_fixed_output_pools_latency_samples_and_wall_time() -> None:
    mod = _load_bench_module()
    runs = []
    for wall, latencies in [(1.0, [1, 2]), (3.0, [4, 97])]:
        samples = [
            {"ok": True, "tokens": 2, "ttft_ms": ms, "wall": 2 * ms / 1000,
             "itls": [ms], "sse_events": 2}
            for ms in latencies
        ]
        runs.append({"_requests": samples, **mod.summarize_requests(2, samples, wall)})
    result = mod.aggregate_rounds(2, runs)
    assert result["ok_fail"] == "4/0"
    assert result["out_tps"] == 2.0
    assert result["ttft_ms_median"] == result["tpot_ms_median"] == 3.0
    assert result["tpot_ms_mean"] == 26.0
    assert "_requests" not in result


def test_reasoning_only_stream_counts_as_output_with_usage() -> None:
    mod = _load_bench_module()
    ticks = iter([1.125, 1.5])
    lines = [
        'data: {"choices":[{"delta":{"content":null,"reasoning":"thinking"}}]}',
        'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
        'data: {"choices":[],"usage":{"completion_tokens":128}}',
        "data: [DONE]",
    ]
    result = mod.parse_sse_stream(
        lines, start_time=1.0, clock=lambda: next(ticks), require_usage=True
    )
    assert result["ok"]
    assert result["ttft_ms"] == 125.0
    assert result["sse_events"] == 1
    assert result["tokens"] == 128


def test_reasoning_sets_ttft_before_content_and_counts_each_delta_once() -> None:
    mod = _load_bench_module()
    ticks = iter([1.125, 1.25, 1.5, 1.75])
    lines = [
        'data: {"choices":[{"delta":{"role":"assistant","reasoning":""}}]}',
        'data: {"choices":[{"delta":{"reasoning":"first"}}]}',
        'data: {"choices":[{"delta":{"reasoning_content":"second","reasoning":"second"}}]}',
        'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]
    result = mod.parse_sse_stream(lines, start_time=1.0, clock=lambda: next(ticks))
    assert result["ok"]
    assert result["ttft_ms"] == 125.0
    assert result["itls"] == [125.0, 250.0]
    assert result["sse_events"] == result["tokens"] == 3
