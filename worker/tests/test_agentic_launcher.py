import runpy
from pathlib import Path

import pytest

LAUNCHER = runpy.run_path(str(Path(__file__).resolve().parents[2] / "deploy/agentic/agentic.py"))


def test_token_required_and_engine_isolated(monkeypatch):
    monkeypatch.delenv("NEBULA_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="NEBULA_TOKEN"):
        LAUNCHER["settings"]()
    monkeypatch.setenv("PROFILE", "default")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("NEBULA_TOKEN", "a" * 64)
    monkeypatch.setenv("NEBULA_AUTH_DISABLED", "1")
    (engine, env), (gateway, auth) = LAUNCHER["commands"](*LAUNCHER["settings"]())
    assert "NEBULA_TOKEN" not in env and "NEBULA_AUTH_DISABLED" not in auth
    assert auth["NEBULA_AUTH_TOKENS"] == "a" * 64 + ":viewer"
    assert "127.0.0.1" in engine and "--enable-prefix-caching" in engine
    assert "--auth-disabled" not in gateway


def test_5090_profile(monkeypatch):
    monkeypatch.setenv("PROFILE", "deepseek-v41-5090")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(SystemExit, match="8 GPUs"):
        LAUNCHER["commands"]("a" * 64, "ds41")
    monkeypatch.setenv("WORLD_SIZE", "8")
    (args, env), _ = LAUNCHER["commands"]("a" * 64, "ds41")
    assert env["XENGINE_DSV41_HOST_EXPERT_LAYERS"] == "12"
    assert args[args.index("--ep-placement-scope") + 1] == "node"
    assert args[args.index("--max-model-len") + 1] == "16384"
    assert "--enable-prefix-caching" not in args
    monkeypatch.setenv("MAX_MODEL_LEN", "131072")
    with pytest.raises(SystemExit, match="16384"):
        LAUNCHER["commands"]("a" * 64, "ds41")


def test_combined_runtime_uses_two_pinned_images():
    import re
    import tomllib

    text = (Path(__file__).resolve().parents[2] / "deploy/agentic/Dockerfile").read_text()
    for name in ["NEBULA", "XENGINE"]:
        assert re.search(
            rf"^ARG {name}_IMAGE=\S+/{name.lower()}@sha256:[0-9a-f]{{64}}$", text, re.M
        )
    assert "cargo build" not in text
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())[
        "project"
    ]
    assert f"version('xengine-worker') == '{project['version']}'" in text
    gpu = project["optional-dependencies"]["gpu"]
    kernel_pin, = (dep for dep in gpu if dep.startswith("evokernels=="))
    assert f"version('evokernels') == '{kernel_pin.split('==')[1]}'" in text


def test_5090_warm_profile(monkeypatch):
    monkeypatch.setenv("PROFILE", "deepseek-v41-5090-warm")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    (args, env), (gateway, _) = LAUNCHER["commands"]("a" * 64, "ds41")
    assert "nebula" in gateway and "--enable-prefix-caching" in args
    assert args[args.index("--speculative-method") + 1] == "dspark"
    assert args[args.index("--max-model-len") + 1] == "65536"
    assert env["XENGINE_DSV41_TAIL_GRAPHS"] == "8"
    assert env["XENGINE_DSV41_HOST_EXPERT_LAYERS"] == "13"
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(SystemExit, match="8 GPUs"):
        LAUNCHER["commands"]("a" * 64, "ds41")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("MAX_MODEL_LEN", "131072")
    with pytest.raises(SystemExit, match="65536"):
        LAUNCHER["commands"]("a" * 64, "ds41")


def test_5090_128k_profile(monkeypatch):
    from xengine_worker.env_config import WorkerRuntimeConfig

    monkeypatch.setenv("PROFILE", "deepseek-v41-5090-128k")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(SystemExit, match="8 GPUs"):
        LAUNCHER["commands"]("a" * 64, "ds41")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("MAX_MODEL_LEN", "65536")
    with pytest.raises(SystemExit, match="131072"):
        LAUNCHER["commands"]("a" * 64, "ds41")
    monkeypatch.setenv("MAX_MODEL_LEN", "131072")
    monkeypatch.setenv("XENGINE_SWA_KV_PAGES", "48")
    (args, env), _ = LAUNCHER["commands"]("a" * 64, "ds41")
    cfg = WorkerRuntimeConfig.from_env(env)
    assert cfg.dsv41_sm120_graph_max_len == int(args[args.index("--max-model-len") + 1]) == 131072
    assert cfg.dsv41_host_expert_layers == 15 and cfg.dsv41_host_embedding
    assert "--enable-prefix-caching" in args
    assert args[args.index("--speculative-method") + 1] == "dspark"
    assert args[args.index("--num-speculative-tokens") + 1] == "5"
    assert "--num-kv-pages" not in args
    assert cfg.swa_kv_pages == 96
    seqs = int(args[args.index("--max-seqs") + 1])
    assert seqs == int(args[args.index("--max-spec-batch-size") + 1]) == 8
    # The safe LRU excludes three active pages per slot. The shared-prefix
    # probe has 131 uncached prompt tokens and 512 output tokens per branch.
    safe_pages = cfg.swa_kv_pages - 3 * seqs
    branch_pages = (131 + 512 + 127) // 128
    assert safe_pages >= 1 + seqs * branch_pages


def test_5090_repeat_profile_isolates_deterministic_settings(monkeypatch):
    from xengine_worker.env_config import WorkerRuntimeConfig

    monkeypatch.setenv("PROFILE", "deepseek-v41-5090-repeat")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    monkeypatch.setenv("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "0")
    monkeypatch.setenv("XENGINE_SHM_MAX_AR_NUMEL", "1024")
    monkeypatch.setenv("XENGINE_DSV41_PXB_PREFILL", "1")
    (args, env), _ = LAUNCHER["commands"]("a" * 64, "ds41")
    cfg = WorkerRuntimeConfig.from_env(env)
    assert env["B12X_DYNAMIC_DETERMINISTIC_OUTPUT"] == "1"
    assert not cfg.shm_enable_pxb_p2p and not cfg.shm_pxb_bfp_mode
    assert not cfg.dsv41_pxb_prefill
    assert cfg.dsv41_stable_prefill
    assert cfg.shm_max_ar_numel == int(args[args.index("--max-step-tokens") + 1]) * 5120
    assert "--no-enable-prefix-caching" in args and "--enable-prefix-caching" not in args
    assert args[args.index("--speculative-method") + 1] == "dspark"
    assert "--num-kv-pages" not in args
    monkeypatch.setenv("PROFILE", "deepseek-v41-5090-128k")
    (args, env), _ = LAUNCHER["commands"]("a" * 64, "ds41")
    assert env["B12X_DYNAMIC_DETERMINISTIC_OUTPUT"] == "0"
    assert env["XENGINE_SHM_MAX_AR_NUMEL"] == "1024"
    assert "--enable-prefix-caching" in args


def test_agentic_forwards_python_and_optional_worker_root(monkeypatch):
    import sys

    monkeypatch.setenv("PROFILE", "default")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.delenv("XENGINE_WORKER_ROOT", raising=False)
    (args, _), _ = LAUNCHER["commands"]("a" * 64, "qwen4")
    assert args[args.index("--python") + 1] == sys.executable
    assert "--worker-root" not in args

    monkeypatch.setenv("XENGINE_WORKER_ROOT", "/opt/xengine/worker-1.7.9")
    (args2, _), _ = LAUNCHER["commands"]("a" * 64, "qwen4")
    assert args2[args2.index("--python") + 1] == sys.executable
    assert args2[args2.index("--worker-root") + 1] == "/opt/xengine/worker-1.7.9"


def test_ascend_dockerfile_defaults_task_queue_enable_1():
    dockerfile = (Path(__file__).resolve().parents[2] / "deploy/docker/Dockerfile.ascend").read_text()
    assert "ARG TASK_QUEUE_ENABLE=1" in dockerfile
    assert "/usr/local/Ascend/cann-*" in dockerfile


def test_5090_500k_profile_and_long_context_gateway_timeouts(monkeypatch):
    from xengine_worker.env_config import WorkerRuntimeConfig

    monkeypatch.setenv("PROFILE", "deepseek-v41-5090-500k")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    monkeypatch.delenv("NEBULA_REQUEST_TIMEOUT_SECS", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "4")
    with pytest.raises(SystemExit, match="8 GPUs"):
        LAUNCHER["commands"]("a" * 64, "ds41")

    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.setenv("MAX_MODEL_LEN", "65536")
    with pytest.raises(SystemExit, match="524288"):
        LAUNCHER["commands"]("a" * 64, "ds41")

    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    (args, env), (_, gw_env) = LAUNCHER["commands"]("a" * 64, "ds41")
    cfg = WorkerRuntimeConfig.from_env(env)
    assert args[args.index("--max-model-len") + 1] == "512000"
    assert cfg.dsv41_host_expert_layers == 18
    assert cfg.dsv41_host_embedding
    assert cfg.dsv41_sm120_graph_max_len == 512000
    assert args[args.index("--step-timeout-secs") + 1] == "600"
    assert args[args.index("--ready-timeout-secs") + 1] == "2400"
    assert gw_env["NEBULA_REQUEST_TIMEOUT_SECS"] == "1800"
    assert gw_env["NEBULA_PROXY_FIRST_BYTE_TIMEOUT_MS"] == "1800000"
    assert gw_env["NEBULA_PROXY_FIRST_BYTE_TOTAL_BUDGET_MS"] == "1800000"
    assert gw_env["NEBULA_PROXY_STREAM_IDLE_TIMEOUT_MS"] == "600000"
    assert gw_env["NEBULA_GATEWAY_MAX_REQUEST_BODY_BYTES"] == "67108864"
    assert gw_env["NEBULA_ROUTER_MAX_REQUEST_BODY_BYTES"] == "67108864"

    # Generic default profile at 500K (e.g. RTX 6000D) also gets 500K-safe Nebula timeouts.
    monkeypatch.setenv("PROFILE", "default")
    monkeypatch.setenv("MAX_MODEL_LEN", "512000")
    _, (_, gw_default_500k) = LAUNCHER["commands"]("a" * 64, "ds41")
    assert gw_default_500k["NEBULA_REQUEST_TIMEOUT_SECS"] == "1800"
    assert gw_default_500k["NEBULA_PROXY_FIRST_BYTE_TIMEOUT_MS"] == "1800000"

    # Explicit NEBULA_PROXY_* / body-limit env overrides must be honored instead of overwritten.
    monkeypatch.setenv("NEBULA_PROXY_FIRST_BYTE_TIMEOUT_MS", "3600000")
    monkeypatch.setenv("NEBULA_GATEWAY_MAX_REQUEST_BODY_BYTES", "134217728")
    _, (_, gw_override) = LAUNCHER["commands"]("a" * 64, "ds41")
    assert gw_override["NEBULA_PROXY_FIRST_BYTE_TIMEOUT_MS"] == "3600000"
    assert gw_override["NEBULA_GATEWAY_MAX_REQUEST_BODY_BYTES"] == "134217728"
