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
