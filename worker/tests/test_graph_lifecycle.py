# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU unit tests for `xengine_worker.graph_lifecycle`."""

from __future__ import annotations

import pytest

from xengine_worker.graph_lifecycle import (
    GraphLifecycleRegistry,
    clear_named_graph_dicts,
    select_graph_bucket,
)


def test_select_graph_bucket_matches_scheduler_contract() -> None:
    buckets = (1, 2, 4, 8, 16, 32)
    assert select_graph_bucket(0, buckets) is None
    assert select_graph_bucket(-3, buckets) is None
    assert select_graph_bucket(1, buckets) == 1
    assert select_graph_bucket(3, buckets) == 4
    assert select_graph_bucket(16, buckets) == 16
    assert select_graph_bucket(32, buckets) == 32
    assert select_graph_bucket(33, buckets) is None
    assert select_graph_bucket(1, ()) is None


def test_graph_lifecycle_registry_recapture_order_and_active_stages() -> None:
    events: list[str] = []
    decode_graphs: dict[int, str] = {1: "g1", 2: "g2"}
    verify_graphs: dict[int, str] = {4: "v4"}
    aux_meta: set[int] = {10, 20}
    drafter_flag = {"cleared": 0, "active": True}

    reg = GraphLifecycleRegistry()
    reg.register_auxiliary([aux_meta], on_clear=lambda: events.append("aux_clear"))
    reg.register_stage("decode", [decode_graphs])
    reg.register_stage("verify", [verify_graphs])
    reg.register_stage(
        "drafter",
        on_clear=lambda: (
            drafter_flag.__setitem__("cleared", drafter_flag["cleared"] + 1),
            events.append("drafter_clear"),
        ),
        is_active=lambda: bool(drafter_flag["active"]),
    )

    def _capture() -> None:
        events.append("capture")
        assert decode_graphs == {}
        assert verify_graphs == {}
        assert aux_meta == set()
        decode_graphs[1] = "g1_new"
        # Leave verify_graphs empty to verify active_stages reflects post-capture state.

    stages = reg.recapture(
        sync_fn=lambda: events.append("sync"),
        barrier_fn=lambda: events.append("barrier"),
        empty_cache_fn=lambda: events.append("empty_cache"),
        pre_capture_fn=lambda: events.append("pre_capture"),
        capture_fn=_capture,
        post_barrier_fn=lambda: events.append("post_barrier"),
    )

    assert events == [
        "sync",
        "barrier",
        "aux_clear",
        "drafter_clear",
        "empty_cache",
        "pre_capture",
        "capture",
        "post_barrier",
    ]
    assert drafter_flag["cleared"] == 1
    assert stages == ["decode", "drafter"]

    cleared_count = reg.clear_all()
    assert cleared_count == 3
    assert decode_graphs == {}
    assert drafter_flag["cleared"] == 2


def test_graph_lifecycle_registry_cleans_partial_capture_on_failure() -> None:
    """Mid-capture failure (e.g. OOM after decode graphs were populated) must wipe all
    partially captured graphs, auxiliary state, and flush allocator memory."""
    decode_graphs: dict[int, str] = {1: "stale_decode"}
    verify_graphs: dict[int, str] = {2: "stale_verify"}
    aux_meta: set[int] = {99}
    drafter_clears = 0
    empty_cache_calls = 0

    def _clear_drafter() -> None:
        nonlocal drafter_clears
        drafter_clears += 1

    def _empty_cache() -> None:
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    reg = GraphLifecycleRegistry()
    reg.register_auxiliary([aux_meta])
    reg.register_stage("decode", [decode_graphs])
    reg.register_stage("verify", [verify_graphs])
    reg.register_stage("drafter", on_clear=_clear_drafter, is_active=lambda: False)

    def _partial_oom() -> None:
        decode_graphs[1] = "new_decode_before_oom"
        aux_meta.add(7)
        raise RuntimeError("CUDA out of memory while capturing verify stage")

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        reg.recapture(
            sync_fn=lambda: None,
            empty_cache_fn=_empty_cache,
            capture_fn=_partial_oom,
        )

    assert decode_graphs == {}
    assert verify_graphs == {}
    assert aux_meta == set()
    assert reg.active_stages() == []
    # Pre-capture clear + rollback clear; pre-capture flush + rollback flush.
    assert drafter_clears == 2
    assert empty_cache_calls == 2


def test_graph_lifecycle_registry_preserves_original_error_if_rollback_cleanup_fails() -> None:
    """A secondary error during rollback empty_cache() must not mask the root capture failure."""
    decode_graphs: dict[int, str] = {}
    calls = 0

    def _flaky_empty_cache() -> None:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise RuntimeError("sticky CUDA device error in empty_cache")

    reg = GraphLifecycleRegistry()
    reg.register_stage("decode", [decode_graphs])

    def _partial_fail() -> None:
        decode_graphs[1] = "partial"
        raise ValueError("root capture error")

    with pytest.raises(ValueError, match="root capture error"):
        reg.recapture(
            sync_fn=lambda: None,
            empty_cache_fn=_flaky_empty_cache,
            capture_fn=_partial_fail,
        )

    assert decode_graphs == {}
    assert reg.active_stages() == []
    assert calls == 2


def test_graph_lifecycle_registry_clears_rebound_attributes_on_partial_oom() -> None:
    """Reproduces DeepSeek SM120 rebinding `self.long_decode_graphs` / `self.long_verify_graphs`
    mid-capture before OOM: rollback must resolve live attributes and clear the new dicts."""

    class _MockDeepSeekRunner:
        def __init__(self) -> None:
            self.decode_graphs: dict[int, str] = {}
            self.long_decode_tiers: list[tuple[int, dict[int, str]]] = []
            self.long_decode_graphs: dict[int, str] = {}
            self.verify_graphs: dict[int, str] = {}
            self.long_verify_tiers: list[tuple[int, dict[int, str]]] = []
            self.long_verify_graphs: dict[int, str] = {}

    runner = _MockDeepSeekRunner()
    reg = GraphLifecycleRegistry(owner=runner)
    reg.register_auxiliary(["long_decode_graphs", "long_verify_graphs"])
    reg.register_stage("decode", ["decode_graphs"])
    reg.register_stage("long_decode", ["long_decode_tiers"])
    reg.register_stage("verify", ["verify_graphs"])
    reg.register_stage("long_verify", ["long_verify_tiers"])

    def _capture_with_rebind_then_oom() -> None:
        runner.decode_graphs[1] = "g_dec"
        tier_dec = {1: "g_long_dec"}
        runner.long_decode_tiers.append((65536, tier_dec))
        runner.long_decode_graphs = runner.long_decode_tiers[0][1]
        tier_ver = {1: "g_long_ver"}
        runner.long_verify_tiers.append((65536, tier_ver))
        runner.long_verify_graphs = runner.long_verify_tiers[0][1]
        raise RuntimeError("OOM while capturing dspark drafter")

    with pytest.raises(RuntimeError, match="OOM while capturing dspark drafter"):
        reg.recapture(
            sync_fn=lambda: None,
            empty_cache_fn=lambda: None,
            capture_fn=_capture_with_rebind_then_oom,
        )

    assert runner.decode_graphs == {}
    assert runner.long_decode_tiers == []
    assert runner.long_decode_graphs == {}
    assert runner.verify_graphs == {}
    assert runner.long_verify_tiers == []
    assert runner.long_verify_graphs == {}
    assert reg.active_stages() == []


def test_graph_lifecycle_registry_isolates_clear_hook_errors_across_all_stages() -> None:
    """Reproduces Ascend auxiliary `on_clear` hook throwing (e.g. NPU tensor fill failure):
    subsequent decode/prefill/MTP stages must STILL be cleared in both recapture rollback
    and direct `clear_all()` calls."""
    decode_graphs: dict[int, str] = {1: "old_decode"}
    prefill_graphs: dict[int, str] = {128: "old_prefill"}
    mtp_cleared = 0
    hook_should_fail = False

    def _aux_hook() -> None:
        if hook_should_fail:
            raise RuntimeError("NPU auxiliary reset failed")

    def _mtp_clear() -> None:
        nonlocal mtp_cleared
        mtp_cleared += 1

    reg = GraphLifecycleRegistry()
    reg.register_auxiliary([], on_clear=_aux_hook)
    reg.register_stage("decode", [decode_graphs])
    reg.register_stage("prefill", [prefill_graphs])
    reg.register_stage("mtp", on_clear=_mtp_clear, is_active=lambda: False)

    # 1. During recapture rollback: aux hook fails, yet decode/prefill/mtp are all cleared
    #    and the root capture OOM exception propagates unmasked.
    def _capture_then_oom() -> None:
        nonlocal hook_should_fail
        decode_graphs[1] = "partial_decode"
        prefill_graphs[128] = "partial_prefill"
        hook_should_fail = True
        raise MemoryError("capture OOM")

    with pytest.raises(MemoryError, match="capture OOM"):
        reg.recapture(
            sync_fn=lambda: None,
            empty_cache_fn=lambda: None,
            capture_fn=_capture_then_oom,
        )

    assert decode_graphs == {}
    assert prefill_graphs == {}
    assert reg.active_stages() == []
    assert mtp_cleared == 2

    # 2. During direct `clear_all()`: aux hook fails, yet decode/prefill/mtp are STILL cleared
    #    before the hook error is re-raised.
    decode_graphs[2] = "residual"
    prefill_graphs[256] = "residual_pf"
    with pytest.raises(RuntimeError, match="NPU auxiliary reset failed"):
        reg.clear_all()
    assert decode_graphs == {}
    assert prefill_graphs == {}
    assert reg.active_stages() == []
    assert mtp_cleared == 3


def test_clear_named_graph_dicts_handles_missing_and_non_containers() -> None:
    class _DummyDrafter:
        def __init__(self) -> None:
            self.mtp_full_graphs = {1: "a", 2: "b"}
            self.mtp_tail_graphs = [1, 2]
            self.non_container = 42

    d = _DummyDrafter()
    assert clear_named_graph_dicts(None, ("mtp_full_graphs",)) == 0
    cleared = clear_named_graph_dicts(
        d, ("mtp_full_graphs", "mtp_tail_graphs", "non_container", "absent_attr")
    )
    assert cleared == 2
    assert d.mtp_full_graphs == {}
    assert d.mtp_tail_graphs == []


def test_sm120_private_capture_stream_wait_and_mtp_cleanup_ast_ratchet() -> None:
    """CPU-side AST/source ratchet for:
    - P1-01: every `with torch.cuda.stream(capture_stream):` across all SM120 runners &
      drafters is immediately preceded by `capture_stream.wait_stream(...)`.
    - P1-02: `qwen4_mtp.py` clears `self.mtp_batch_tail_graphs` on teardown.
    - P2-01: all SM120 model runners use `PrivateCudaCaptureStream` (never pooled
      `torch.cuda.Stream(...)` for graph capture and never bare `torch.cuda.graph(g)`
      without an explicit `stream=...`)."""
    import ast
    from pathlib import Path

    models_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    sm120_runners = (
        "qwen4_sm120.py",
        "deepseek_v41_sm120.py",
        "hy4_flash_sm120.py",
        "qwen35_dense_sm120.py",
        "qwen35_moe.py",
    )
    sm120_drafters = (
        "qwen4_mtp.py",
        "deepseek_v41_sm120_dspark.py",
        "hy4_dfly2.py",
        "qwen35_mtp.py",
    )

    def _is_capture_stream_with(node: ast.AST) -> bool:
        if not isinstance(node, ast.With):
            return False
        for item in node.items:
            call = item.context_expr
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "stream"
                and len(call.args) == 1
                and isinstance(call.args[0], ast.Name)
                and call.args[0].id == "capture_stream"
            ):
                return True
        return False

    def _is_wait_stream_stmt(stmt: ast.AST) -> bool:
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            return False
        call = stmt.value
        func = call.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr == "wait_stream"
            and isinstance(func.value, ast.Name)
            and func.value.id == "capture_stream"
        ):
            return False
        if len(call.args) != 1 or call.keywords:
            return False
        arg = call.args[0]
        if not (
            isinstance(arg, ast.Call)
            and isinstance(arg.func, ast.Attribute)
            and arg.func.attr == "current_stream"
            and isinstance(arg.func.value, ast.Attribute)
            and arg.func.value.attr == "cuda"
            and isinstance(arg.func.value.value, ast.Name)
            and arg.func.value.value.id == "torch"
            and len(arg.args) == 1
            and not arg.keywords
        ):
            return False
        dev_arg = arg.args[0]
        return isinstance(dev_arg, ast.Attribute) and dev_arg.attr == "device"

    # Self-check: ensure self-wait or missing device argument cannot slip past the ratchet.
    assert not _is_wait_stream_stmt(ast.parse("capture_stream.wait_stream(capture_stream)").body[0])
    assert not _is_wait_stream_stmt(
        ast.parse("capture_stream.wait_stream(torch.cuda.current_stream())").body[0]
    )
    assert _is_wait_stream_stmt(
        ast.parse("capture_stream.wait_stream(torch.cuda.current_stream(self.device))").body[0]
    )

    def _is_torch_cuda_call(node: ast.AST, attr: str) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == attr
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "cuda"
        )

    for filename in sm120_runners + sm120_drafters:
        src = (models_dir / filename).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=filename)

        checked_wait = 0
        checked_graph = 0
        for node in ast.walk(tree):
            for body_attr in ("body", "orelse"):
                stmts = getattr(node, body_attr, None)
                if not isinstance(stmts, list):
                    continue
                for idx, stmt in enumerate(stmts):
                    if _is_capture_stream_with(stmt):
                        checked_wait += 1
                        assert idx > 0 and _is_wait_stream_stmt(stmts[idx - 1]), (
                            f"[P1-01] {filename}:{stmt.lineno} enters `with torch.cuda.stream(capture_stream):` "
                            "without an immediately preceding `capture_stream.wait_stream(...)` | "
                            "why: input buffer fills on current_stream race with warmup on capture_stream | "
                            "Fix: call `capture_stream.wait_stream(torch.cuda.current_stream(self.device))` first."
                        )
            if isinstance(node, ast.With):
                for item in node.items:
                    if _is_torch_cuda_call(item.context_expr, "graph"):
                        checked_graph += 1
                        kw_names = {kw.arg for kw in item.context_expr.keywords}
                        assert "stream" in kw_names, (
                            f"[P2-01] {filename}:{node.lineno} calls `torch.cuda.graph(...)` without `stream=` | "
                            "why: bare torch.cuda.graph() borrows a pooled PyTorch stream whose reuse frees cuBLAS workspaces | "
                            "Fix: pass a `PrivateCudaCaptureStream.stream(self.device)` handle via `stream=capture_stream`."
                        )
            if isinstance(node, ast.Assign) and _is_torch_cuda_call(node.value, "Stream"):
                for target in node.targets:
                    t_name = (
                        target.id
                        if isinstance(target, ast.Name)
                        else target.attr
                        if isinstance(target, ast.Attribute)
                        else ""
                    )
                    assert t_name not in {"capture_stream", "tail_stream"}, (
                        f"[P2-01] {filename}:{node.lineno} assigns pooled `torch.cuda.Stream(...)` to `{t_name}` | "
                        "why: stream pool wraparound after 32 transient streams invalidates cuBLAS workspaces in live graphs | "
                        "Fix: allocate via `PrivateCudaCaptureStream().stream(self.device)` and release in `close()`."
                    )

        assert checked_wait > 0, f"expected at least one capture_stream block in {filename}"
        assert checked_graph > 0, f"expected at least one torch.cuda.graph() call in {filename}"
        if filename in sm120_runners:
            assert "PrivateCudaCaptureStream" in src, (
                f"[P2-01] {filename} must manage its CUDA graph capture stream with `PrivateCudaCaptureStream`"
            )
            assert "_capture_stream.close()" in src, (
                f"[P2-01] {filename} must call `self._capture_stream.close()` during runner teardown"
            )

    mtp_src = (models_dir / "qwen4_mtp.py").read_text(encoding="utf-8")
    assert "self.mtp_batch_tail_graphs.clear()" in mtp_src, (
        "[P1-02] qwen4_mtp.py must clear `self.mtp_batch_tail_graphs` during teardown | "
        "why: stale batched MTP tail graphs survive clear_all/recapture failure/close | "
        "Fix: clear `self.mtp_batch_tail_graphs` inside `clear_graphs()` and `close()`."
    )
