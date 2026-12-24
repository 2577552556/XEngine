#!/usr/bin/env python3
"""OpenAI 兼容接口的吞吐/延迟基准：流式 SSE，测 Output TPS、TTFT、TPOT、P99 ITL。

用法：
  python3 scripts/bench_openai_stream.py --base-url http://127.0.0.1:8000 --model qwen38 \
      --concurrency 1 8 32 --max-tokens 128 --rounds 2 [--token XXX]

指标口径：
  Output TPS = 全部成功请求 completion_tokens 之和 / 全部请求的墙钟时间
  TTFT       = 从发出请求到收到第一个输出分片
  TPOT       = (结束时间 - TTFT) / (completion_tokens - 1)
  P99 ITL    = 相邻输出分片到达间隔的 99 分位
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
import json
import statistics
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

PROMPT = (
    "请仔细阅读下面这段关于分布式推理引擎的说明，并在读完后用一句话总结它的核心思想。\n"
    "系统由调度器、键值缓存管理器和多个张量并行工作进程组成。调度器负责把用户请求切分成"
    "若干个批次，键值缓存管理器按页为单位分配显存，工作进程之间通过高速互联交换激活值。"
    "为了降低首字延迟，系统采用分块预填充；为了提高吞吐，系统采用连续批处理并复用前缀缓存。"
) * 6


VALID_FINISH_REASONS: frozenset[str] = frozenset({"stop", "length"})


def _extract_usage_completion_tokens(obj: dict[str, Any]) -> int | None:
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None
    val = usage.get("completion_tokens")
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def parse_sse_stream(
    lines: Iterable[bytes | str],
    *,
    start_time: float,
    clock: Callable[[], float] = time.perf_counter,
    require_usage: bool = False,
) -> dict[str, Any]:
    """Parse an OpenAI-compatible SSE stream with strict completion and usage validation."""
    ttft: float | None = None
    times: list[float] = []
    sse_events = 0
    usage_tokens: int | None = None
    finish_reason: str | None = None
    saw_done = False
    event_type = ""

    for raw in lines:
        line = (
            raw.decode("utf-8", "replace")
            if (isinstance(raw, bytes) or isinstance(raw, bytearray))
            else str(raw)
        ).strip()
        if not line:
            event_type = ""
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_type = line[6:].strip().lower()
            continue
        if not line.startswith("data:"):
            continue

        payload = line[5:].strip()
        if event_type == "error":
            return {"ok": False, "error": f"sse error event: {payload}"}
        if payload == "[DONE]":
            saw_done = True
            break

        try:
            obj = json.loads(payload)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"invalid JSON in SSE payload: {exc}"}

        if not isinstance(obj, dict):
            return {"ok": False, "error": f"unexpected SSE payload type: {type(obj).__name__}"}

        if obj.get("error") is not None or obj.get("object") == "error":
            return {"ok": False, "error": f"server error event: {obj.get('error', obj)}"}

        parsed_usage = _extract_usage_completion_tokens(obj)
        if parsed_usage is not None:
            usage_tokens = parsed_usage

        choices = obj.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                fr = choice.get("finish_reason")
                if fr is not None:
                    finish_reason = str(fr)
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                if not piece:
                    continue
                now = clock()
                if ttft is None:
                    ttft = now - start_time
                times.append(now)
                sse_events += 1

    if not saw_done:
        return {"ok": False, "error": "incomplete stream: missing [DONE] sentinel"}
    if finish_reason is None:
        return {"ok": False, "error": "incomplete stream: missing finish_reason"}
    if finish_reason not in VALID_FINISH_REASONS:
        return {"ok": False, "error": f"unsuccessful finish_reason: {finish_reason!r}"}
    if require_usage and usage_tokens is None:
        return {"ok": False, "error": "missing usage.completion_tokens in stream response"}
    if ttft is None or sse_events == 0:
        return {
            "ok": False,
            "error": "incomplete stream: no output delta events received for TTFT measurement",
        }

    if usage_tokens is not None:
        tokens = usage_tokens
        token_source = "usage"
    else:
        tokens = sse_events
        token_source = "sse_events"

    t1 = clock()
    itls = [(times[i + 1] - times[i]) * 1000.0 for i in range(len(times) - 1)]
    return {
        "ok": True,
        "wall": t1 - start_time,
        "ttft_ms": ttft * 1000.0,
        "tokens": tokens,
        "sse_events": sse_events,
        "token_source": token_source,
        "finish_reason": finish_reason,
        "itls": itls,
    }


def stream_one(
    base_url: str,
    model: str,
    token: str,
    max_tokens: int,
    prompt: str,
    results: list[dict[str, Any] | None],
    idx: int,
    *,
    require_usage: bool = False,
    fixed_output: bool = False,
) -> None:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        **({"ignore_eos": True} if fixed_output else {}),
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token

    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            status = getattr(resp, "status", 200)
            if status is not None and not (200 <= int(status) < 300):
                results[idx] = {"ok": False, "error": f"HTTP {status}"}
                return
            result = parse_sse_stream(
                resp, start_time=t0, require_usage=require_usage or fixed_output
            )
            if fixed_output and result["ok"] and result["tokens"] != max_tokens:
                result = {
                    "ok": False,
                    "error": f"expected {max_tokens} completion tokens, got {result['tokens']}",
                }
            results[idx] = result
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(512).decode("utf-8", "replace").strip()
        except OSError:
            detail = ""
        msg = f"HTTP {exc.code}: {detail}" if detail else f"HTTP {exc.code}: {exc.reason}"
        results[idx] = {"ok": False, "error": msg}
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        results[idx] = {"ok": False, "error": repr(exc)}


def run_round(
    base_url: str,
    model: str,
    token: str,
    concurrency: int,
    max_tokens: int,
    prompt: str,
    *,
    require_usage: bool = False,
    fixed_output: bool = False,
) -> dict[str, Any]:
    results: list[dict[str, Any] | None] = [None] * concurrency
    threads = [
        threading.Thread(
            target=stream_one,
            args=(base_url, model, token, max_tokens, prompt, results, i),
            kwargs={"require_usage": require_usage, "fixed_output": fixed_output},
        )
        for i in range(concurrency)
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    row = summarize_requests(concurrency, results, wall)
    if fixed_output:
        row["_requests"] = results
        row["wall_s"] = wall
    return row


def summarize_requests(
    concurrency: int, results: list[dict[str, Any] | None], wall: float
) -> dict[str, Any]:
    ok = [r for r in results if r and r.get("ok")]
    failed = [r for r in results if not (r and r.get("ok"))]
    if not ok:
        first_err = (
            failed[0].get("error", "unknown error")
            if failed and isinstance(failed[0], dict)
            else "no result"
        )
        return {
            "concurrency": concurrency,
            "ok": 0,
            "failed": len(failed),
            "error": first_err,
        }

    total_tokens = sum(int(r["tokens"]) for r in ok)
    itls = [x for r in ok for x in r["itls"]]
    tpots = []
    for r in ok:
        if int(r["tokens"]) > 1:
            tpots.append((float(r["wall"]) * 1000.0 - float(r["ttft_ms"])) / (int(r["tokens"]) - 1))

    itls_sorted = sorted(itls)
    p99 = itls_sorted[min(len(itls_sorted) - 1, int(len(itls_sorted) * 0.99))] if itls_sorted else 0.0
    token_sources = sorted({str(r.get("token_source", "unknown")) for r in ok})
    finish_reasons: dict[str, int] = {}
    for r in ok:
        fr = str(r.get("finish_reason", "unknown"))
        finish_reasons[fr] = finish_reasons.get(fr, 0) + 1
    total_sse_events = sum(int(r.get("sse_events", 0)) for r in ok)

    return {
        "concurrency": concurrency,
        "ok": len(ok),
        "failed": len(failed),
        "out_tps": total_tokens / wall,
        "per_user_tps": (total_tokens / wall) / concurrency,
        "ttft_ms_median": statistics.median(float(r["ttft_ms"]) for r in ok),
        "tpot_ms_mean": statistics.fmean(tpots) if tpots else 0.0,
        "tpot_ms_median": statistics.median(tpots) if tpots else 0.0,
        "p99_itl_ms": p99,
        "total_tokens": total_tokens,
        "wall_s": wall,
        "avg_out_tokens": total_tokens / len(ok),
        "avg_sse_events": total_sse_events / len(ok),
        "token_sources": token_sources,
        "finish_reasons": finish_reasons,
    }


def aggregate_rounds(concurrency: int, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all measured rounds, preserving every failure across all rounds."""
    total_ok = sum(int(r.get("ok", 0)) for r in runs)
    total_failed = sum(int(r.get("failed", concurrency)) for r in runs)
    good = [r for r in runs if "out_tps" in r and int(r.get("ok", 0)) > 0]
    base: dict[str, Any] = {
        "concurrency": concurrency,
        "ok": total_ok,
        "failed": total_failed,
        "ok_fail": f"{total_ok}/{total_failed}",
        "rounds_total": len(runs),
        "rounds_ok": len(good),
        "rounds_failed": len(runs) - len(good),
    }
    if runs and "_requests" in runs[0]:
        # Pool individual requests across measured waves, excluding warmup.
        requests = [request for run in runs for request in run["_requests"]]
        base.update(summarize_requests(concurrency, requests, sum(r["wall_s"] for r in runs)))
        return base
    if not good:
        errors = [str(r["error"]) for r in runs if r.get("error")]
        base["error"] = errors[0] if errors else "all rounds failed"
        return base

    for key in ("out_tps", "per_user_tps", "ttft_ms_median", "tpot_ms_mean", "p99_itl_ms"):
        base[key] = statistics.fmean(float(r[key]) for r in good)
    base["avg_out_tokens"] = statistics.fmean(float(r.get("avg_out_tokens", 0.0)) for r in good)
    base["avg_sse_events"] = statistics.fmean(float(r.get("avg_sse_events", 0.0)) for r in good)
    sources = sorted({src for r in good for src in r.get("token_sources", [])})
    if sources:
        base["token_sources"] = sources
    merged_reasons: dict[str, int] = {}
    for r in good:
        for fr, cnt in (r.get("finish_reasons") or {}).items():
            merged_reasons[str(fr)] = merged_reasons.get(str(fr), 0) + int(cnt)
    if merged_reasons:
        base["finish_reasons"] = merged_reasons
    return base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--token", default="")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--require-usage",
        action="store_true",
        help="Fail requests that do not return usage.completion_tokens",
    )
    ap.add_argument(
        "--fixed-output",
        action="store_true",
        help="Send ignore_eos, require exact usage counts and pool measured requests for median latency",
    )
    args = ap.parse_args()
    if args.fixed_output and (args.max_tokens < 2 or args.rounds < 1 or min(args.concurrency) < 1):
        ap.error("--fixed-output requires at least two tokens, one round and positive concurrency")
    tpot = "median" if args.fixed_output else "mean"

    print(
        f"# label={args.label} model={args.model} max_tokens={args.max_tokens} rounds={args.rounds}"
    )
    print(f"| conc | out_tps | per_user | ttft_med_ms | tpot_{tpot}_ms | p99_itl_ms | ok/fail |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    all_rows: list[dict[str, Any]] = []
    any_failed = False
    for c in args.concurrency:
        # 丢弃第一轮（预热），汇总后续全部实测轮次
        runs: list[dict[str, Any]] = []
        for i in range(args.rounds + 1):
            row = run_round(
                args.base_url,
                args.model,
                args.token,
                c,
                args.max_tokens,
                PROMPT,
                require_usage=args.require_usage,
                fixed_output=args.fixed_output,
            )
            if i == 0:
                if args.fixed_output and row["failed"]:
                    any_failed = True
                print(
                    f"# warmup c={c}: out_tps={row.get('out_tps', 0):.1f} "
                    f"ttft={row.get('ttft_ms_median', 0):.0f}ms "
                    f"ok/fail={row.get('ok', 0)}/{row.get('failed', c)}",
                    file=sys.stderr,
                )
                continue
            runs.append(row)

        agg = aggregate_rounds(c, runs)
        all_rows.append(agg)
        if agg["failed"] > 0:
            any_failed = True
        if "out_tps" not in agg:
            print(f"| {c} | ERROR | | | | | {agg['ok_fail']} |")
            continue
        print(
            f"| {c} | {agg['out_tps']:.1f} | {agg['per_user_tps']:.1f} | "
            f"{agg['ttft_ms_median']:.0f} | {agg['tpot_ms_' + tpot]:.2f} | "
            f"{agg['p99_itl_ms']:.1f} | {agg['ok_fail']} |"
        )

    if all_rows:
        print("\nJSON " + json.dumps({"label": args.label, "rows": all_rows}, ensure_ascii=False))
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
