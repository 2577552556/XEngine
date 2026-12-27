# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Probe an isolated Linux xe-server launched with an explicit adaptive MTP policy.

Run inside the test container after /v1/models is ready. Supply the xe-server PID.
The endpoint must be loopback-only and free of concurrent traffic.
"""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def cmdline(pid: int) -> list[str]:
    return Path(f"/proc/{pid}/cmdline").read_bytes().decode().rstrip("\0").split("\0")


def verify_workers(pid: int, world: int, wheel: str, digest: str) -> None:
    children = {
        int(child)
        for task in Path(f"/proc/{pid}/task").iterdir()
        for child in (task / "children").read_text().split()
    }
    ranks = set()
    for child in children:
        args = cmdline(child)
        if "xengine_worker.runtime_loop" not in args:
            continue
        start = args.index("--adaptive-wheel") + 1
        if args[start : start + 2] != [wheel, digest]:
            raise RuntimeError("Worker wheel differs from approved artifact")
        ranks.add(int(args[args.index("--rank") + 1]))
    if ranks != set(range(world)):
        raise RuntimeError(f"Expected {world} verified workers, found ranks {sorted(ranks)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    pid = parser.parse_args().pid
    args = cmdline(pid)

    def option(name: str) -> str:
        return args[args.index(name) + 1]

    if option("--host") != "127.0.0.1" or option("--speculative-method") != "mtp":
        raise RuntimeError("Expected a dedicated loopback MTP server")
    base = f"http://127.0.0.1:{int(option('--port'))}"
    model = option("--served-model-name")
    world = int(option("--world-size"))
    wheel = option("--spec-adaptive-actual-wheel")
    digest = hashlib.sha256(Path(wheel).read_bytes()).hexdigest()
    policy = json.loads(Path(option("--spec-adaptive-policy")).read_text())
    if not policy["enabled"] or policy["advisory_only"] or digest != policy["wheel_sha256"]:
        raise RuntimeError("Expected an active policy bound to the supplied wheel")
    verify_workers(pid, world, wheel, digest)
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def drafts() -> int:
        with http.open(base + "/metrics", timeout=10) as response:
            for line in response.read().decode().splitlines():
                if line.startswith("xengine:spec_decode_num_drafts_total "):
                    return int(line.split()[1])
        raise RuntimeError("Missing speculative verification counter")

    before = drafts()
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Count from 1 to 30, separated by spaces."}],
        "temperature": 0,
        "max_tokens": 32,
        "stream": False,
    }
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with http.open(request, timeout=240) as response:
        result = json.load(response)
    choice = result["choices"][0]
    message = choice["message"]
    tokens = result["usage"]["completion_tokens"]
    if not (message.get("content") or message.get("reasoning_content") or message.get("reasoning")):
        raise RuntimeError("Empty completion")
    if choice["finish_reason"] not in {"stop", "length"} or not 1 < tokens <= 32:
        raise RuntimeError("Aborted or invalid completion")
    steps = drafts() - before
    if steps <= 0:
        raise RuntimeError("No speculative verification step executed")
    verify_workers(pid, world, wheel, digest)
    print(
        json.dumps(
            {
                "workers": world,
                "completion_tokens": tokens,
                "draft_steps": steps,
                "finish_reason": choice["finish_reason"],
                "wheel_sha256": digest,
            }
        )
    )


if __name__ == "__main__":
    main()
