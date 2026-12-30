"""Run the loopback engine and the authenticated Nebula gateway as one container."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener


def settings():
    token = os.environ.get("NEBULA_TOKEN", "")
    if not re.fullmatch(r"[a-fA-F0-9]{32,128}", token):
        raise SystemExit("Set NEBULA_TOKEN to 32-128 hex characters, e.g. openssl rand -hex 32")
    model = os.environ.get("MODEL_UID", "xengine")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", model):
        raise SystemExit("MODEL_UID must be a lowercase model ID (1-63 letters, digits or hyphens)")
    return token, model


def ready(token, model):
    client = build_opener(ProxyHandler({}))
    try:
        with client.open("http://127.0.0.1:8000/ready", timeout=2):
            pass
        request = Request(
            "http://127.0.0.1:8081/v1/models", headers={"Authorization": "Bearer " + token}
        )
        with client.open(request, timeout=2) as response:
            return any(m["id"] == model for m in json.load(response)["data"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def commands(token, model):
    world = os.environ.get("WORLD_SIZE")
    if not world:
        devices = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
        )
        world = str(len(devices.strip().splitlines()))
    if not world.isdecimal() or int(world) < 1:
        raise SystemExit("Expose at least one GPU or set WORLD_SIZE")
    engine_env = {k: v for k, v in os.environ.items() if not k.startswith("NEBULA_")}
    gateway_env = dict(
        engine_env,
        NEBULA_AUTH_TOKENS=token + ":viewer",
        NEBULA_SESSION_ID_HEADERS="x-agent-session-id",
        NEBULA_TOOL_PAUSE_TTL_MS=os.environ.get("NEBULA_TOOL_PAUSE_TTL_MS", "60000"),
        NEBULA_REQUEST_TIMEOUT_SECS=os.environ.get("NEBULA_REQUEST_TIMEOUT_SECS", "600"),
    )
    for _neb_key in (
        "NEBULA_PROXY_FIRST_BYTE_TIMEOUT_MS",
        "NEBULA_PROXY_FIRST_BYTE_TOTAL_BUDGET_MS",
        "NEBULA_PROXY_STREAM_IDLE_TIMEOUT_MS",
        "NEBULA_GATEWAY_MAX_REQUEST_BODY_BYTES",
        "NEBULA_ROUTER_MAX_REQUEST_BODY_BYTES",
    ):
        if _neb_key in os.environ:
            gateway_env[_neb_key] = os.environ[_neb_key]
    engine = [
        "xe-server",
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--model-dir",
        "/weights",
        "--served-model-name",
        model,
        "--world-size",
        world,
        "--python",
        sys.executable,
    ]
    worker_root = os.environ.get("XENGINE_WORKER_ROOT", "").strip()
    if worker_root:
        engine.extend(["--worker-root", worker_root])
    profile = os.environ.get("PROFILE", "default")
    if profile == "deepseek-v41-5090":
        if world != "8" or os.environ.get("MAX_MODEL_LEN", "16384") != "16384":
            raise SystemExit("deepseek-v41-5090 requires 8 GPUs and MAX_MODEL_LEN=16384")
        engine_env["XENGINE_DSV41_HOST_EXPERT_LAYERS"] = "12"
        engine_env["XENGINE_DSV41_HOST_EMBEDDING"] = "1"
        engine.extend(
            [
                "--max-model-len",
                "16384",
                "--ep-placement-scope",
                "node",
                "--max-seqs",
                "1",
                "--num-kv-pages",
                "160",
                "--max-prefill-chunk",
                "2048",
                "--speculative-method",
                "none",
                "--no-enable-prefix-caching",
            ]
        )
    elif profile in ("deepseek-v41-5090-warm", "deepseek-v41-5090-128k", "deepseek-v41-5090-repeat"):
        repeat = profile == "deepseek-v41-5090-repeat"
        long_context = profile != "deepseek-v41-5090-warm"
        limit = "131072" if long_context else "65536"
        if world != "8" or os.environ.get("MAX_MODEL_LEN", limit) != limit:
            raise SystemExit(f"{profile} requires 8 GPUs and MAX_MODEL_LEN={limit}")
        engine_env.update(
            XENGINE_DSV41_HOST_EXPERT_LAYERS="15" if long_context else "13",
            XENGINE_DSV41_HOST_EMBEDDING="1",
            XENGINE_DSV41_SM120_GRAPH_MAX_LEN=limit,
            XENGINE_DSV41_STAGE_MIN_ROWS="512",
            XENGINE_DSV41_TAIL_GRAPHS="8",
            XENGINE_SWA_KV_PAGES="96" if long_context else "48",
            XENGINE_DISABLE_VISION="1",
            PYTORCH_ALLOC_CONF="expandable_segments:True",
            OMP_NUM_THREADS="2",
        )
        step_tokens = 2048
        if repeat:
            # Keep TP reductions on SHM even when several prompts share a prefill step.
            hidden_size = 5120
            engine_env.update(
                B12X_DYNAMIC_DETERMINISTIC_OUTPUT="1",
                XENGINE_DSV41_STABLE_PREFILL="1",
                XENGINE_SHM_ENABLE_PXB_P2P="0",
                XENGINE_SHM_ENABLE_PXB_BFP="0",
                XENGINE_DSV41_PXB_PREFILL="0",
                XENGINE_SHM_MAX_AR_NUMEL=str(step_tokens * hidden_size),
            )
        engine.extend([
            "--max-model-len", limit,
            "--max-seqs", "8",
            "--max-step-tokens", str(step_tokens),
            "--max-prefill-chunk", str(step_tokens),
            "--max-mixed-step-tokens", "0",
            "--ep-placement-scope", "node",
            "--no-enable-prefix-caching" if repeat else "--enable-prefix-caching",
            "--speculative-method", "dspark",
            "--num-speculative-tokens", "5",
            "--max-spec-batch-size", "8",
        ])
        if not long_context:
            engine.extend(["--num-kv-pages", "540"])
    elif profile == "deepseek-v41-5090-500k":
        limit = os.environ.get("MAX_MODEL_LEN", "512000")
        if world != "8" or not limit.isdecimal() or not (131072 <= int(limit) <= 524288):
            raise SystemExit(
                "deepseek-v41-5090-500k requires 8 GPUs and 131072 <= MAX_MODEL_LEN <= 524288"
            )
        host_layers = os.environ.get("XENGINE_DSV41_HOST_EXPERT_LAYERS", "18")
        swa_pages = os.environ.get("XENGINE_SWA_KV_PAGES", "96")
        max_seqs = os.environ.get("MAX_SEQS", "8")
        gpu_util = os.environ.get("GPU_MEMORY_UTILIZATION", "0.95")
        default_graph_limit = "512000" if int(limit) <= 512000 else "524288"
        graph_limit = os.environ.get("XENGINE_DSV41_SM120_GRAPH_MAX_LEN", default_graph_limit)
        step_tokens = 2048
        engine_env.update(
            XENGINE_DSV41_HOST_EXPERT_LAYERS=host_layers,
            XENGINE_DSV41_HOST_EMBEDDING="1",
            XENGINE_DSV41_SM120_GRAPH_MAX_LEN=graph_limit,
            XENGINE_DSV41_STAGE_MIN_ROWS="512",
            XENGINE_DSV41_TAIL_GRAPHS="8",
            XENGINE_SWA_KV_PAGES=swa_pages,
            XENGINE_DISABLE_VISION="1",
            PYTORCH_ALLOC_CONF="expandable_segments:True",
            OMP_NUM_THREADS="2",
        )
        engine.extend([
            "--max-model-len", limit,
            "--max-seqs", max_seqs,
            "--max-step-tokens", str(step_tokens),
            "--max-prefill-chunk", str(step_tokens),
            "--max-mixed-step-tokens", "0",
            "--ep-placement-scope", "node",
            "--gpu-memory-utilization", gpu_util,
            "--enable-prefix-caching",
            "--speculative-method", "dspark",
            "--num-speculative-tokens", "5",
            "--max-spec-batch-size", max_seqs,
            "--ready-timeout-secs", os.environ.get("READY_TIMEOUT_SECS", "2400"),
            "--step-timeout-secs", os.environ.get("STEP_TIMEOUT_SECS", "600"),
        ])
    elif profile == "default":
        engine.extend(
            ["--max-model-len", os.environ.get("MAX_MODEL_LEN", "32768"), "--enable-prefix-caching"]
        )
    else:
        raise SystemExit(
            "PROFILE must be default, deepseek-v41-5090, deepseek-v41-5090-warm, "
            "deepseek-v41-5090-128k, deepseek-v41-5090-500k or deepseek-v41-5090-repeat"
        )
    max_len_arg = (
        int(engine[engine.index("--max-model-len") + 1])
        if "--max-model-len" in engine
        and engine[engine.index("--max-model-len") + 1].isdecimal()
        else 32768
    )
    if max_len_arg > 131072:
        gateway_env["NEBULA_PROXY_FIRST_BYTE_TIMEOUT_MS"] = os.environ.get(
            "NEBULA_PROXY_FIRST_BYTE_TIMEOUT_MS", "1800000"
        )
        gateway_env["NEBULA_PROXY_FIRST_BYTE_TOTAL_BUDGET_MS"] = os.environ.get(
            "NEBULA_PROXY_FIRST_BYTE_TOTAL_BUDGET_MS", "1800000"
        )
        gateway_env["NEBULA_PROXY_STREAM_IDLE_TIMEOUT_MS"] = os.environ.get(
            "NEBULA_PROXY_STREAM_IDLE_TIMEOUT_MS", "600000"
        )
        gateway_env["NEBULA_GATEWAY_MAX_REQUEST_BODY_BYTES"] = os.environ.get(
            "NEBULA_GATEWAY_MAX_REQUEST_BODY_BYTES", "67108864"
        )
        gateway_env["NEBULA_ROUTER_MAX_REQUEST_BODY_BYTES"] = os.environ.get(
            "NEBULA_ROUTER_MAX_REQUEST_BODY_BYTES", "67108864"
        )
        if "NEBULA_REQUEST_TIMEOUT_SECS" not in os.environ:
            gateway_env["NEBULA_REQUEST_TIMEOUT_SECS"] = "1800"
    gateway = [
        "nebula",
        "up",
        "--gateway-port",
        "8081",
        "--xengine-url",
        "http://127.0.0.1:8000",
        "--xengine-model",
        model,
    ]
    return [(engine, engine_env), (gateway, gateway_env)]


def serve(token, model):
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    children = []
    try:
        for command, env in commands(token, model):
            if stopping:
                return 0
            children.append(subprocess.Popen(command, env=env, start_new_session=True))
        while not stopping:
            for child in children:
                if child.poll() is not None:
                    print(f"{child.args[0]} exited with status {child.returncode}", file=sys.stderr)
                    return 1
            time.sleep(0.25)
        return 0
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
        deadline = time.monotonic() + 35
        for child in reversed(children):
            try:
                child.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    if sys.argv[1:] == ["health"]:
        sys.exit(0 if ready(*settings()) else 1)
    if sys.argv[1:] != ["serve"]:
        raise SystemExit("Use serve or health. Configuration uses environment variables.")
    sys.exit(serve(*settings()))
