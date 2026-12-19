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

    text = (Path(__file__).resolve().parents[2] / "deploy/agentic/Dockerfile").read_text()
    for name in ["NEBULA", "XENGINE"]:
        assert re.search(
            rf"^ARG {name}_IMAGE=\S+/{name.lower()}@sha256:[0-9a-f]{{64}}$", text, re.M
        )
    assert "cargo build" not in text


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
