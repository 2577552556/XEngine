"""Offline DeepSeek V4.1 Flash serving matrix and exact retrieval regression."""

import argparse
import asyncio
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

COLD = {1: (1, 4, 8), 4: (1, 8), 8: (1, 8), 16: (1, 4), 32: (1, 2), 60: (1,), 120: (1,)}
SHARED = {8: (1,), 16: (8,), 32: (1,), 60: (1, 8), 120: (1, 2, 4, 8, 2)}
NAMES = "Amber Birch Cedar Dune Elm Fern Grove Hazel Iris Jade Kite Lake Moon North Oak Pine Quartz".split()
CODES = "482613 763259 418792 297345 819362 531647 629475 137584 752916 384621 947253 675218 513879 846732 951324 527361 872316".split()
TEXT = (
    "A distributed inference system balances memory bandwidth, compute and communication. "
    "Sparse attention and sliding windows reduce the cost of long context processing. "
    "Mixture of experts routing may concentrate traffic on a few devices. "
    "Prefix caching reuses key and value pages during multi-turn conversations.\n"
)
clock = time.perf_counter


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_lookup(results):
    indices = [r["index"] for r in results]
    if indices != list(range(len(NAMES))):
        raise ValueError("incomplete or reordered lookup responses")
    for row in results:
        if row["answer"] != CODES[row["index"]] or row["usage"]["prompt_tokens"] < 120000:
            raise ValueError(f"incorrect or truncated lookup {row['index']}")


REPEATS = (1, 1, 2, 4, 8, 8, 4, 2, 1)
REPEAT_LENGTH = 96


def check_repeats(batches):
    """Compare streamed text across batch widths, independent of HTTP response order."""
    reference = None
    seen = {}
    for b in batches:
        c = b["c"]
        if len(b["rows"]) != c or b["peak"] != c:
            raise ValueError(f"missing responses or concurrency at c={c}")
        outputs = Counter()
        for row in b["rows"]:
            usage = row["usage"]
            if usage["prompt_tokens_details"]["cached_tokens"] != 0:
                raise ValueError("disable prefix caching for repeat runs")
            if (
                usage["completion_tokens"] != REPEAT_LENGTH
                or abs(usage["prompt_tokens"] - 1024) > 128
            ):
                raise ValueError("unexpected repeat lengths")
            if not row["prompt_sha"] or not row["output_sha"] or row["output_sha"] == digest(""):
                raise ValueError("missing repeat prompt or output")
            key = (row["prompt_sha"], usage["prompt_tokens"])
            if reference is None:
                reference = key
            if key != reference:
                raise ValueError("different repeat prompts")
            outputs[row["output_sha"]] += 1
        if seen.setdefault(c, outputs) != outputs:
            raise ValueError(f"unstable output multiset at c={c}")
    reference_output = next(iter(seen[1]))
    for c, outputs in seen.items():
        if outputs != Counter({reference_output: c}):
            raise ValueError(f"cross-batch divergence at c={c}, distinct={len(outputs)}")
    return dict(matched=sum(REPEATS), output_sha=reference_output)


SHORT_PROMPTS = [
    "请用中文为数据库新手解释事务隔离级别，给出两个并发转账例子和注意事项。",
    "Write a Python implementation of a streaming moving average using a deque, followed by tests and a complexity analysis.",
    "Return a JSON array of 30 inventory records with fields sku, name, quantity, warehouse and reorder_threshold. Give each product a different name.",
    "Translate the following engineering note into Mandarin, then explain the tradeoffs. A bounded queue can protect the database from bursts but increases wait time for clients during recovery.",
    "给出一个三天的成都旅行计划，考虑公共交通、步行时间和下雨的备选方案。",
    "Generate a SQL query to find the three most frequently purchased items per city and month. Explain ties, missing rows, and indexing.",
    "用 Rust 实现按时间戳合并两个有序事件流，包含测试和边界条件。",
    "Draft a design review comparing server sent events and WebSockets for monitoring long running batch jobs.",
]


def short_batches():
    for c in (1, 2, 4, 8):
        for i in range(0, len(SHORT_PROMPTS), c):
            yield SHORT_PROMPTS[i : i + c]


def check_short(batches):
    outputs = {}
    matched = 0
    for b, prompts in zip(batches, short_batches(), strict=True):
        if b["peak"] != len(prompts):
            raise ValueError("short prompt concurrency not observed")
        for r, prompt in zip(b["rows"], prompts, strict=True):
            key = digest(prompt)
            usage = r["usage"]
            if key != r["prompt_sha"] or usage["prompt_tokens_details"]["cached_tokens"] != 0:
                raise ValueError("unexpected short prompt or cache hit")
            if (
                usage["completion_tokens"] != 192
                or not r["output_sha"]
                or r["output_sha"] == digest("")
            ):
                raise ValueError("incomplete short response")
            if outputs.setdefault(key, r["output_sha"]) != r["output_sha"]:
                raise ValueError(f"short prompt divergence at c={b['c']} for {key[:10]}")
            matched += 1
    return dict(matched=matched)


def verify(batches, *, lookup_only, dspark, repeat=False, short=False):
    if short:
        expected = [("warmup", 0, 1)] + [("holdout", 0, len(ps)) for ps in short_batches()]
    elif repeat:
        expected = [("repeat", 1, c) for c in REPEATS]
    else:
        expected = [("warmup", 0, 1)]

    if not (repeat or short or lookup_only):
        for k, cases in COLD.items():
            for c in cases:
                expected.append(("cold", k, c))
                if c == 1:
                    expected.extend(("shared", k, n) for n in SHARED.get(k, ()))
    if not (repeat or short):
        expected.extend(("lookup", 120, n) for n in (1, 2, 4, 8, 2))
    if [(b["kind"], b["k"], b["c"]) for b in batches] != expected:
        raise ValueError("missing or reordered batches")
    summary = check_short(batches[1:]) if short else check_repeats(batches) if repeat else {}
    lookup_rows = []
    drafts = accepted = 0
    for b in batches:
        if len(b["rows"]) != b["c"]:
            raise ValueError("missing responses")
        if b["kind"] == "warmup":
            continue

        def delta(key):
            change = b["after"][key] - b["before"][key]
            if change < 0:
                raise ValueError(f"counter reset: {key}")
            return change

        if delta("num_preemptions_total"):
            raise ValueError("preemption during regression")
        # XEngine publishes both counters only when speculative decoding is enabled.
        keys = ("spec_decode_num_draft_tokens_total", "spec_decode_num_accepted_tokens_total")
        if any((key in b[phase]) != dspark for key in keys for phase in ("before", "after")):
            raise ValueError("unexpected speculative decoding metrics")
        draft, accept = (delta(keys[0]), delta(keys[1])) if dspark else (0, 0)
        if not 0 <= accept <= draft:
            raise ValueError("invalid DSpark counters")
        drafts += draft
        accepted += accept
        if repeat or short:
            if dspark and not draft:
                raise ValueError("missing DSpark activity during repeat")
        elif b["kind"] == "lookup":
            if dspark and not accept:
                raise ValueError("no accepted DSpark tokens during lookup")
            lookup_rows.extend(b["rows"])
        elif any(row["usage"]["completion_tokens"] != 512 for row in b["rows"]):
            raise ValueError("short generation")
        if b["kind"] == "shared" and b["k"] == 120:
            if b["peak"] != b["c"]:
                raise ValueError("shared-prefix concurrency not observed")
            if dspark and not draft:
                raise ValueError("missing DSpark activity on shared prefix")
            for row in b["rows"]:
                usage = row["usage"]
                if usage["prompt_tokens_details"]["cached_tokens"] < 120000:
                    raise ValueError("120K prefix lost")
    if not (repeat or short):
        check_lookup(lookup_rows)
    if dspark and not accepted:
        raise ValueError("unexpected speculative decoding activity")
    return dict(lookups=len(lookup_rows), drafts=drafts, accepted=accepted, **summary)


async def metrics(session):
    async with session.get("/metrics") as response:
        response.raise_for_status()
        counters = {}
        for line in (await response.text()).splitlines():
            if not line.startswith(("xengine:", "vllm:")):
                continue
            key = line.split("{")[0].split()[0].split(":")[1]
            if key in (
                "num_requests_running",
                "num_requests_waiting",
                "num_preemptions_total",
                "spec_decode_num_drafts_total",
                "spec_decode_num_draft_tokens_total",
                "spec_decode_num_accepted_tokens_total",
            ):
                counters[key] = counters.get(key, 0) + float(line.split()[-1])
        return counters


async def request(session, model, text, start, lookup=None, length=512):
    body = dict(
        model=model,
        messages=[dict(role="user", content=text)],
        temperature=0,
        max_tokens=length,
        stream=True,
        stream_options={"include_usage": True},
        ignore_eos=lookup is None,
    )
    pieces, content, usage = [], [], {}
    first = finish = None
    done = False
    async with session.post("/v1/chat/completions", json=body) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:200]}")
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            event = json.loads(payload)
            if event.get("error"):
                raise RuntimeError(str(event["error"])[:200])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                for key in ("reasoning", "reasoning_content", "content"):
                    if delta.get(key):
                        first = first or clock() - start
                        pieces.append(delta[key])
                        if key == "content":
                            content.append(delta[key])
    end = clock() - start
    if not done or not first or not finish or not usage.get("completion_tokens"):
        raise RuntimeError("incomplete stream or missing token accounting")
    if lookup is None and usage["completion_tokens"] != length:
        raise RuntimeError(f"unexpected completion length {usage}")
    result = dict(
        first=first,
        end=end,
        usage=usage,
        finish=finish,
        prompt_sha=digest(text),
        output_sha=digest("".join(pieces)),
    )
    if lookup is not None:
        result.update(index=lookup, answer="".join(content).strip())
    return result


def speculation_stats(before, after, rows):
    """Separate draft acceptance from elapsed time per verification at concurrency one."""
    key = "spec_decode_num_drafts_total"
    if key not in before and key not in after:
        return {}
    steps = after[key] - before[key]
    if steps < 0:
        raise ValueError("verification counter reset")
    if not steps:
        return {}
    accepted = "spec_decode_num_accepted_tokens_total"
    count = after[accepted] - before[accepted]
    if count < 0:
        raise ValueError("acceptance counter reset")
    stats = dict(verify_steps=steps, accepted_per_verify=count / steps)
    if len(rows) == 1:
        row = rows[0]
        stats["wall_ms_per_verify"] = 1000 * (row["end"] - row["first"]) / steps
    return stats


async def batch(session, args, kind, k, prompts, indices=None, length=512):
    before = await metrics(session)
    start = clock()
    jobs = asyncio.gather(
        *(
            request(
                session, args.model, text, start, None if indices is None else indices[i], length
            )
            for i, text in enumerate(prompts)
        )
    )
    peak = 0
    while not jobs.done():
        peak = max(peak, (await metrics(session)).get("num_requests_running", 0))
        await asyncio.wait([jobs], timeout=0.25)
    rows = await jobs
    wall = max(r["end"] for r in rows)
    after = await metrics(session)
    count = sum(r["usage"]["completion_tokens"] for r in rows)
    print(
        json.dumps(
            dict(
                kind=kind,
                k=k,
                c=len(rows),
                wall=wall,
                tps=count / wall,
                ttft_ms=1000 * statistics.mean(r["first"] for r in rows),
                tpot_ms=1000 * statistics.mean((r["end"] - r["first"]) / (length - 1) for r in rows)
                if indices is None
                else None,
                peak=peak,
                **speculation_stats(before, after, rows),
                before=before,
                after=after,
                rows=rows,
            )
        ),
        flush=True,
    )
    return rows


def make_prompt(tokenizer, pool, size, c, i):
    prefix = f"[{size}-{c}-{i}] Explain the core architectural tradeoffs in detail.\n"
    count = size * 1024 - len(tokenizer.encode(prefix, add_special_tokens=False).ids) - 16
    return prefix + tokenizer.decode(pool[:count])


async def matrix(session, args, tokenizer):
    pool = tokenizer.encode(TEXT * 3000, add_special_tokens=False).ids
    for k, concurrencies in COLD.items():
        for c in concurrencies:
            rows = await batch(
                session, args, "cold", k, [make_prompt(tokenizer, pool, k, c, i) for i in range(c)]
            )
            if any(abs(r["usage"]["prompt_tokens"] - k * 1024) > 128 for r in rows):
                raise ValueError("prompt outside length tolerance")
            if c == 1:
                for j, warm in enumerate(SHARED.get(k, ())):
                    prompts = [
                        make_prompt(tokenizer, pool, k, 1, 0)
                        + f"\nQuestion {j}-{i}: Analyze item {i}."
                        for i in range(warm)
                    ]
                    await batch(session, args, "shared", k, prompts)


async def lookup(session, args, tokenizer):
    ids = tokenizer.encode(
        (
            "The archive includes previous minutes, ordinary inventory reports, "
            "and meeting summaries. Each section is independent.\n"
        )
        * 9000,
        add_special_tokens=False,
    ).ids
    registry = "".join(
        f"{name} reference number = {code}\n" for name, code in zip(NAMES, CODES, strict=True)
    )
    base = (
        "Read this archive and answer the final lookup question.\n"
        + tokenizer.decode(ids[:61000])
        + "\nProject registry\n"
        + registry
        + tokenizer.decode(ids[61000:122650])
    )
    results = []
    for c in (1, 2, 4, 8, 2):
        indices = list(range(len(results), len(results) + c))
        prompts = [
            base + f"\nWhat is the reference number for project {NAMES[i]}? "
            "Respond only with the six digits. No explanation."
            for i in indices
        ]
        results.extend(await batch(session, args, "lookup", 120, prompts, indices, 32))
    check_lookup(results)


async def run(args):
    import aiohttp
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    async with aiohttp.ClientSession(
        args.url, timeout=aiohttp.ClientTimeout(total=1200)
    ) as session:
        if args.short:
            await batch(session, args, "warmup", 0, ["Describe a cloud."], length=32)
            for prompts in short_batches():
                await batch(session, args, "holdout", 0, prompts, length=192)
            return
        if args.repeat:
            pool = tokenizer.encode(TEXT * 32, add_special_tokens=False).ids
            prompt = make_prompt(tokenizer, pool, 1, 1, 0)
            for c in REPEATS:
                await batch(session, args, "repeat", 1, [prompt] * c, length=REPEAT_LENGTH)
            return
        await batch(session, args, "warmup", 0, ["Explain the purpose of a KV cache."], length=32)
        if not args.lookup_only:
            await matrix(session, args, tokenizer)
        await lookup(session, args, tokenizer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="deepseek-v41-flash")
    parser.add_argument("--tokenizer", type=Path, default=Path("/model/tokenizer.json"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--short",
        action="store_true",
        help="Compare mixed short prompts across concurrency levels with APC off",
    )
    modes.add_argument("--repeat", action="store_true", help="Check identical prompts with APC off")
    modes.add_argument("--lookup-only", action="store_true")
    parser.add_argument("--verify", type=Path, help="Verify a recorded XEngine JSONL run")
    parser.add_argument(
        "--no-dspark", action="store_true", help="Expect speculative counters to be absent"
    )
    args = parser.parse_args()
    if args.verify:
        batches = [json.loads(line) for line in args.verify.read_text().splitlines()]
        print(
            json.dumps(
                verify(
                    batches,
                    lookup_only=args.lookup_only,
                    dspark=not args.no_dspark,
                    repeat=args.repeat,
                    short=args.short,
                )
            )
        )
    elif args.no_dspark:
        parser.error("--no-dspark verifies a recorded run and requires --verify")
    else:
        asyncio.run(run(args))
