from __future__ import annotations

import ast
import re
from pathlib import Path

import evokernels.sm120
from evokernels import env_config

from xengine_worker.sm120_config import Sm120RuntimeConfig

WORKER = Path(__file__).resolve().parents[1] / "xengine_worker"


def test_wheel_matches_reviewed_sources() -> None:
    installed = Path(evokernels.sm120.__file__).resolve().parent
    projection = WORKER / "kernels_sm120"

    def inventory(root: Path) -> set[Path]:
        return {p.relative_to(root) for p in root.rglob("*") if p.suffix in {".py", ".cpp", ".cu"}}

    assert installed != projection
    assert inventory(installed) == inventory(projection)
    for path in sorted(inventory(installed)):
        expected = (
            (projection / path).read_text()
            .replace("xengine_worker.kernels_sm120", "evokernels.sm120")
            .replace("xengine_worker", "evokernels")
            .replace("XENGINE", "EVOKERNELS")
            .replace("xengine", "evokernels")
        )
        actual = (installed / path).read_text()
        actual = re.sub(
            r"^((?:#|//) Copyright [(]c[)] 2026 )\w+ Contributors",
            r"\1evokernels Contributors",
            actual,
        )
        assert actual == expected, (
            f"[EK-01] {path} differs from the installed wheel | runtime would execute unreviewed code "
            "| Fix: rebuild the wheel from the reviewed SM120 projection and update its checksum."
        )


def test_worker_imports_wheel() -> None:
    consumers = set()
    for path in WORKER.rglob("*.py"):
        if "kernels_sm120" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                assert "kernels_sm120" not in name.split("."), (
                    f"[EK-02] local kernel import in {path.name} | bypasses the verified wheel "
                    "| Fix: import evokernels.sm120."
                )
                if name.startswith("evokernels.sm120"):
                    consumers.add(path.name)
    assert {"runtime_loop.py", "deepseek_v41_sm120.py", "qwen4_sm120.py"} <= consumers


def test_worker_policy_reaches_wheel() -> None:
    env = {"XENGINE_SM120_PDL": "1"}
    Sm120RuntimeConfig(
        qwen_enable_fused_gdn=False,
        qwen_gdn_decode_mode="cluster2",
        qwen_gdn_prefill_mode="recurrent",
    ).apply_flashinfer_attention_env(env)
    assert not env_config.parse_qwen_fused_gdn_enabled(env)
    assert env_config.parse_qwen_gdn_decode_mode(env) == "cluster2"
    assert env_config.parse_qwen_gdn_prefill_mode(env) == "recurrent"
    assert env["EVOKERNELS_SM120_PDL"] == "1"


def test_model_wheel_bindings_and_graph_replay() -> None:
    import pytest

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("Requires SM120")
    from evokernels.sm120 import dsv41_native_ops, qwen4_ops
    from xengine_worker.models import deepseek_v41_sm120, qwen4_sm120

    assert deepseek_v41_sm120.rmsnorm_bf16_sm120 is dsv41_native_ops.rmsnorm_bf16_sm120
    assert qwen4_sm120.grouped_zero_centered_rmsnorm is qwen4_ops.grouped_zero_centered_rmsnorm
    x = torch.randn((7, 512), dtype=torch.bfloat16, device="cuda")
    w = torch.ones(512, dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        deepseek_v41_sm120.rmsnorm_bf16_sm120(x, w, eps=1e-6, out=out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            deepseek_v41_sm120.rmsnorm_bf16_sm120(x, w, eps=1e-6, out=out)
        for _ in range(2):
            x.normal_()
            graph.replay()
            ref = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
            torch.testing.assert_close(out, ref.bfloat16(), rtol=0.008, atol=0.001)
    torch.cuda.current_stream().wait_stream(stream)
