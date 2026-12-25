# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Static AST guards for SM120 worker hot paths and runtime env configuration.

Enforces the invariants documented in `docs/architecture/invariants-and-lessons.md` and `#31`:
1. Zero `.item()`, `.cpu()`, or `dist.broadcast(...)` in model/speculative runners,
   and `.tolist()` only on explicit CPU staging buffers.
2. Zero `torch.cuda.synchronize()` or `dist.barrier(...)` inside per-step / per-draft
   execution methods (`launch`, `finish`, `execute`, `draft`, `_draft_batch`, etc.).
3. Zero scalar literals passed to `torch.where(..., out=<scalar>)` (CUDAGraph hazard).
4. Zero explicit `int32` casts passed as the `index` argument to `index_select` or
   `index_copy_` (PyTorch requires `int64` index tensors).
5. All `XENGINE_*` `os.environ` lookups in `xengine_worker` live in `env_config.py`.
"""

from __future__ import annotations

import ast
from io import StringIO
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import textwrap
import tokenize

WORKER_PKG = Path(__file__).resolve().parents[1] / "xengine_worker"
CSRC_DIR = WORKER_PKG / "kernels_sm120" / "csrc"

HOTPATH_TOPLEVEL_FILES: tuple[str, ...] = (
    "sampler.py",
    "spec_decode.py",
)

# Default-deny: every `models/**/*.py` and `kernels_*/**/*.py` module is scanned
# automatically unless explicitly listed here with a justification.
HOTPATH_IGNORED_FILES: frozenset[str] = frozenset()

# Scoped, exact-count `.item()` exemptions for audited non-decode / init / reference
# functions inside kernel modules. All other hazards (`.cpu()`, `.tolist()`,
# `dist.broadcast`, and step-method `synchronize`/`barrier`) remain forbidden everywhere,
# and any new `.item()` call in these files or functions fails immediately.
HOTPATH_ITEM_ALLOWED_FUNCTION_COUNTS: dict[tuple[str, str], int] = {
    # One-time startup PXB IPC handle exchange on CPU status/ptr tensors.
    ("kernels_sm120/shm_allreduce.py", "_init_pxb_ipc"): 3,
    # CPU/PyTorch reference fallback for prefill top-k tie canonicalization.
    ("kernels_sm120/topk_canon.py", "canonicalize_prefill_topk_torch"): 3,
    # Non-captured large-prefill (rows >= 512) exact MoE tile-count trim.
    ("kernels_sail/dsv41_sail_ops.py", "dsv41_moe_tp8_forward"): 1,
    # Prefill-only candidate block union compaction count readback.
    ("kernels_sail/dsv41_sail_ops.py", "cand_mask_tile_union_compact"): 1,
}

# Scoped, exact-count full-stream / device `synchronize()` exemptions inside step
# execution methods, keyed by `(rel_path, fn_name, sync_kind)` where `sync_kind` is
# `"current_stream_sync"` vs `"device_sync"`. Replacing an audited `current_stream().synchronize()`
# with a full-device `torch.{cuda,npu}.synchronize()` fails immediately with `[XEngine-AST-05]`.
HOTPATH_STREAM_SYNC_ALLOWED_FUNCTION_COUNTS: dict[tuple[str, str, str], int] = {
    # Hardware invariant (CANN 9.2.1 CCU_SCHED): drain in-flight main/DSpark NPUGraph
    # replays before enqueuing uncaptured HCCL/P2P collectives to prevent TaskScheduler hangs.
    ("models/deepseek_v41_ascend.py", "_drain_in_flight_npugraph", "current_stream_sync"): 1,
    # Rank-0 synchronous MTP draft token D2H completion before reading `draft_out_tokens_cpu`.
    ("models/qwen35_mtp.py", "draft", "current_stream_sync"): 1,
    ("models/qwen4_mtp.py", "draft", "current_stream_sync"): 1,
}


def discover_hotpath_files(
    worker_pkg: Path = WORKER_PKG,
    ignored: frozenset[str] = HOTPATH_IGNORED_FILES,
) -> tuple[str, ...]:
    """Discover all guarded hot-path modules (default-deny for models/ and kernels_*/)."""
    discovered: set[str] = set(HOTPATH_TOPLEVEL_FILES)
    for pattern in ("models/**/*.py", "kernels_*/**/*.py"):
        for path in worker_pkg.glob(pattern):
            rel = path.relative_to(worker_pkg).as_posix()
            if rel not in ignored:
                discovered.add(rel)
    return tuple(sorted(discovered))


STEP_EXECUTION_METHODS: frozenset[str] = frozenset(
    {
        "launch",
        "_launch_dp2",
        "_drain_in_flight_npugraph",
        "_sample_dp2_stochastic_post_logits",
        "finish",
        "execute",
        "draft",
        "_draft_batch",
        "_run_draft_forward_and_markov",
        "_forward_gpu",
        "_run_decode_bucket_forward",
        "_run_verify_bucket_forward",
        "_run_prefill_varlen_forward",
        "_apply_stochastic_sampling",
        "apply_logit_bitmask",
        "sample_tp8_logits",
        "splitmix64_uniform_f32",
        "position_row_keys",
        "keyed_exponential_race_sample",
        "reset_and_apply_penalties",
        "record_sampled",
    }
)

ALLOWED_CPU_STAGING_TOLIST_SUBSTRINGS: tuple[str, ...] = (
    "out_io_cpu",
    "draft_out_tokens_cpu",
)


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _is_explicit_int32_expr(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    if isinstance(node.func, ast.Attribute) and node.func.attr == "int" and not node.args:
        return True
    if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
        for arg in node.args:
            if _attr_chain(arg) in {"torch.int32", "torch.int"}:
                return True
        for kw in node.keywords:
            if kw.arg == "dtype" and _attr_chain(kw.value) in {"torch.int32", "torch.int"}:
                return True
    for kw in node.keywords:
        if kw.arg == "dtype" and _attr_chain(kw.value) in {"torch.int32", "torch.int"}:
            return True
    return False


def scan_hotpath_source(
    source: str,
    rel_path: str,
    allowed_item_counts: dict[tuple[str, str], int] | None = None,
    allowed_stream_sync_counts: dict[tuple[str, str, str], int] | None = None,
) -> list[str]:
    """Scan a model/kernel/speculative runner source string for hot-path sync/copy hazards."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    allowed_map = (
        HOTPATH_ITEM_ALLOWED_FUNCTION_COUNTS if allowed_item_counts is None else allowed_item_counts
    )
    allowed_sync_map = (
        HOTPATH_STREAM_SYNC_ALLOWED_FUNCTION_COUNTS
        if allowed_stream_sync_counts is None
        else allowed_stream_sync_counts
    )
    observed_allowed_items: dict[tuple[str, str], list[int]] = {}
    observed_allowed_stream_syncs: dict[tuple[str, str, str], list[int]] = {}

    class _HotpathVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._fn_stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._fn_stack.append(node.name)
            self.generic_visit(node)
            self._fn_stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._fn_stack.append(node.name)
            self.generic_visit(node)
            self._fn_stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            chain = _attr_chain(node.func)
            enclosing = self._fn_stack[-1] if self._fn_stack else ""
            if isinstance(node.func, ast.Attribute) and node.func.attr == "item":
                key = (rel_path, enclosing)
                if key in allowed_map:
                    observed_allowed_items.setdefault(key, []).append(node.lineno)
                else:
                    violations.append(
                        f"[XEngine-AST-01] {rel_path}:{node.lineno}: forbidden `.item()` in guarded module "
                        "| forces implicit host-device synchronization on the GPU hot path "
                        "| Fix: keep scalars on-device or read from pre-allocated pinned CPU staging buffers "
                        "(`out_io_cpu` / `draft_out_tokens_cpu`)."
                    )
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "cpu":
                violations.append(
                    f"[XEngine-AST-02] {rel_path}:{node.lineno}: forbidden `.cpu()` in guarded module "
                    "| stalls the CUDA/PPU stream and breaks CUDA Graph capture "
                    "| Fix: copy asynchronously into a persistent pinned staging tensor via `.copy_(..., non_blocking=True)`."
                )
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "tolist":
                expr_src = ast.unparse(node.func.value)
                if not any(tok in expr_src for tok in ALLOWED_CPU_STAGING_TOLIST_SUBSTRINGS):
                    violations.append(
                        f"[XEngine-AST-03] {rel_path}:{node.lineno}: `.tolist()` on non-staging expression `{expr_src}` "
                        "| triggers implicit device-to-host sync when called on GPU tensors "
                        "| Fix: only call `.tolist()` on audited CPU staging buffers (`out_io_cpu` / `draft_out_tokens_cpu`)."
                    )
            elif chain in {"dist.broadcast", "torch.distributed.broadcast"}:
                violations.append(
                    f"[XEngine-AST-04] {rel_path}:{node.lineno}: forbidden `{chain}(...)` "
                    "| adds ~50us non-P2P PCIe barrier latency per step "
                    "| Fix: use deterministic all-rank SHM collective argmax/sampling (`shm_allreduce` / `ppu_collectives`)."
                )

            is_current_stream_sync = (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "synchronize"
                and isinstance(node.func.value, ast.Call)
                and _attr_chain(node.func.value.func)
                in {"torch.cuda.current_stream", "torch.npu.current_stream"}
            )
            is_device_or_dist_sync = chain in {
                "torch.cuda.synchronize",
                "torch.npu.synchronize",
                "dist.barrier",
                "torch.distributed.barrier",
            }
            if any(fn in STEP_EXECUTION_METHODS for fn in self._fn_stack) and (
                is_device_or_dist_sync or is_current_stream_sync
            ):
                sync_kind = "current_stream_sync" if is_current_stream_sync else "device_sync"
                sync_key = (rel_path, enclosing, sync_kind)
                if sync_key in allowed_sync_map and chain not in {
                    "dist.barrier",
                    "torch.distributed.barrier",
                }:
                    observed_allowed_stream_syncs.setdefault(sync_key, []).append(node.lineno)
                else:
                    sync_label = (
                        f"{_attr_chain(node.func.value.func)}(...).synchronize"
                        if is_current_stream_sync
                        and isinstance(node.func, ast.Attribute)
                        and isinstance(node.func.value, ast.Call)
                        else chain
                    )
                    violations.append(
                        f"[XEngine-AST-05] {rel_path}:{node.lineno}: forbidden `{sync_label}()` ({sync_kind}) inside `{enclosing}` "
                        "| breaks asynchronous step overlap and CUDAGraph/NPUGraph execution "
                        "| Fix: synchronize via stream-ordered Events or move one-time sync out of per-step methods."
                    )

            self.generic_visit(node)

    _HotpathVisitor().visit(tree)

    for (path_key, fn_name), expected_count in sorted(allowed_map.items()):
        if path_key != rel_path:
            continue
        lines = observed_allowed_items.get((path_key, fn_name), [])
        if len(lines) > expected_count:
            violations.append(
                f"{rel_path}: `{fn_name}` has {len(lines)} `.item()` calls (lines {lines}), "
                f"exceeding audited budget {expected_count}"
            )
        elif len(lines) < expected_count:
            violations.append(
                f"{rel_path}: `{fn_name}` has {len(lines)} `.item()` calls, "
                f"below audited budget {expected_count} — tighten HOTPATH_ITEM_ALLOWED_FUNCTION_COUNTS"
            )

    for (path_key, fn_name, sync_kind), expected_sync_count in sorted(allowed_sync_map.items()):
        if path_key != rel_path:
            continue
        sync_lines = observed_allowed_stream_syncs.get((path_key, fn_name, sync_kind), [])
        if len(sync_lines) > expected_sync_count:
            violations.append(
                f"{rel_path}: `{fn_name}` has {len(sync_lines)} `{sync_kind}` `synchronize()` calls "
                f"(lines {sync_lines}), exceeding audited budget {expected_sync_count}"
            )
        elif len(sync_lines) < expected_sync_count:
            violations.append(
                f"{rel_path}: `{fn_name}` has {len(sync_lines)} `{sync_kind}` `synchronize()` calls, "
                f"below audited budget {expected_sync_count} — tighten HOTPATH_STREAM_SYNC_ALLOWED_FUNCTION_COUNTS"
            )

    return violations


def scan_tensor_api_hazards(source: str, rel_path: str) -> list[str]:
    """Scan any worker Python module for `torch.where(..., out=scalar)` and `int32` indexing."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attr_chain(node.func)
        func_attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""

        if chain == "torch.where" or func_attr == "where":
            for kw in node.keywords:
                if (
                    kw.arg == "out"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, int | float | bool)
                ):
                    violations.append(
                        f"[XEngine-AST-06] {rel_path}:{node.lineno}: scalar literal `out={kw.value.value!r}` in `where(...)` "
                        "| PyTorch CUDA `where(..., out=...)` rejects Python scalars "
                        "| Fix: pass a pre-allocated constant device Tensor instead of a scalar literal."
                    )

        if chain in {"torch.index_select", "torch.index_copy"}:
            idx_arg = node.args[2] if len(node.args) >= 3 else None
            if idx_arg is None:
                for kw in node.keywords:
                    if kw.arg == "index":
                        idx_arg = kw.value
                        break
            if idx_arg is not None and _is_explicit_int32_expr(idx_arg):
                violations.append(
                    f"[XEngine-AST-07] {rel_path}:{node.lineno}: explicit int32 index in `{chain}(...)` "
                    "| raises CUDA RuntimeError expecting int64 index tensor "
                    "| Fix: cast the index tensor via `.to(torch.int64)` or `.long()`."
                )
        elif func_attr in {"index_select", "index_copy_", "index_copy"}:
            idx_arg = node.args[1] if len(node.args) >= 2 else None
            if idx_arg is None:
                for kw in node.keywords:
                    if kw.arg == "index":
                        idx_arg = kw.value
                        break
            if idx_arg is not None and _is_explicit_int32_expr(idx_arg):
                violations.append(
                    f"[XEngine-AST-07] {rel_path}:{node.lineno}: explicit int32 index in `.{func_attr}(...)` "
                    "| raises CUDA RuntimeError expecting int64 index tensor "
                    "| Fix: cast the index tensor via `.to(torch.int64)` or `.long()`."
                )

    return violations


def scan_direct_xengine_environ_reads(source: str, rel_path: str) -> list[str]:
    """Ensure `XENGINE_*` `os.environ` / `os.getenv` reads live only in `env_config.py`."""
    if rel_path == "env_config.py":
        return []
    tree = ast.parse(source, filename=rel_path)

    # Resolve module-level string constants so `KEY = "XENGINE_..."` indirection cannot bypass the guard.
    str_consts: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant) and isinstance(
            stmt.value.value, str
        ):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    str_consts[tgt.id] = stmt.value.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            str_consts[stmt.target.id] = stmt.value.value

    def _resolve_xengine_str(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value if expr.value.startswith("XENGINE_") else None
        if isinstance(expr, ast.Name):
            val = str_consts.get(expr.id)
            if val is not None and val.startswith("XENGINE_"):
                return val
        return None

    violations: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and _attr_chain(node.func) in {"os.environ.get", "os.environ.pop", "os.getenv"}
            and node.args
        ):
            resolved = _resolve_xengine_str(node.args[0])
            if resolved is not None:
                call_name = _attr_chain(node.func)
                violations.append(
                    f"[XEngine-AST-08] {rel_path}:{node.lineno}: direct `{call_name}({resolved!r})` outside `env_config.py` "
                    "| fragments runtime configuration and breaks SystemIdentity determinism "
                    "| Fix: declare the knob in `xengine_worker/env_config.py` and read it through the typed config object."
                )
        elif isinstance(node, ast.Subscript) and _attr_chain(node.value) == "os.environ":
            resolved = _resolve_xengine_str(node.slice)
            if resolved is not None:
                violations.append(
                    f"[XEngine-AST-08] {rel_path}:{node.lineno}: direct `os.environ[{resolved!r}]` outside `env_config.py` "
                    "| fragments runtime configuration and breaks SystemIdentity determinism "
                    "| Fix: declare the knob in `xengine_worker/env_config.py` and read it through the typed config object."
                )
        elif (
            isinstance(node, ast.Compare)
            and any(isinstance(op, ast.In | ast.NotIn) for op in node.ops)
            and any(_attr_chain(comp) == "os.environ" for comp in node.comparators)
        ):
            resolved = _resolve_xengine_str(node.left)
            if resolved is not None:
                violations.append(
                    f"[XEngine-AST-08] {rel_path}:{node.lineno}: direct `{resolved!r} in os.environ` check outside `env_config.py` "
                    "| fragments runtime configuration and breaks SystemIdentity determinism "
                    "| Fix: declare the knob in `xengine_worker/env_config.py` and read it through the typed config object."
                )
    return violations


def scan_multimodal_sync_hazards(source: str, rel_path: str) -> list[str]:
    """Forbid `torch.nonzero(...)` / `.nonzero()` in multimodal prefill vision modules."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attr_chain(node.func)
        func_attr = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        if chain == "torch.nonzero" or func_attr == "nonzero":
            violations.append(
                f"[XEngine-AST-09] {rel_path}:{node.lineno}: forbidden `nonzero()` in multimodal vision path "
                "| forces implicit host-device synchronization during prefill merge "
                "| Fix: precompute sorted CPU token positions (`token_positions_cpu`) and slice via `np.searchsorted`, "
                "or use a sync-free `torch.where` fallback."
            )
    return violations


def test_hotpath_runner_modules_have_zero_sync_or_host_copy_hazards() -> None:
    hotpath_files = discover_hotpath_files()
    assert "models/deepseek_v41_sm120.py" in hotpath_files
    assert "models/deepseek_v41_sail.py" in hotpath_files
    assert "kernels_sail/dsv41_sail_ops.py" in hotpath_files
    assert "kernels_sm120/dsv41_native_ops.py" in hotpath_files

    discovered_set = set(hotpath_files)
    stale_exemptions = [
        key for key in HOTPATH_ITEM_ALLOWED_FUNCTION_COUNTS if key[0] not in discovered_set
    ]
    assert stale_exemptions == [], f"Stale .item() exemptions: {stale_exemptions}"

    violations: list[str] = []
    for rel in hotpath_files:
        path = WORKER_PKG / rel
        assert path.is_file(), f"Missing guarded hot-path module: {path}"
        violations.extend(scan_hotpath_source(path.read_text(encoding="utf-8"), rel))
    assert violations == []


def test_all_worker_modules_pass_tensor_api_and_env_centralization_guards() -> None:
    violations: list[str] = []
    py_files = sorted(WORKER_PKG.rglob("*.py"))
    assert py_files, f"No Python files found under {WORKER_PKG}"
    for path in py_files:
        rel = path.relative_to(WORKER_PKG).as_posix()
        src = path.read_text(encoding="utf-8")
        violations.extend(scan_tensor_api_hazards(src, rel))
        violations.extend(scan_direct_xengine_environ_reads(src, rel))
    assert violations == []


def test_ast_guard_scanners_detect_synthetic_regressions() -> None:
    bad_hotpath = """
def launch(self, plan, header):
    n = plan.tokens_gpu.item()
    arr = plan.tokens_gpu.cpu().tolist()
    dist.broadcast(plan.tokens_gpu, src=0)
    torch.cuda.synchronize()
    return n, arr
"""
    hp_hits = scan_hotpath_source(bad_hotpath, "synthetic_runner.py")
    assert any(".item()" in h for h in hp_hits)
    assert any(".cpu()" in h for h in hp_hits)
    assert any(".tolist()" in h for h in hp_hits)
    assert any("dist.broadcast" in h for h in hp_hits)
    assert any("torch.cuda.synchronize()" in h for h in hp_hits)

    # Scoped `.item()` budget: exact count passes, extra call fails, stale budget fails.
    budgeted_src = """
def init_helper(t):
    return int(t.item())
"""
    assert (
        scan_hotpath_source(
            budgeted_src,
            "kernels_sm120/synthetic.py",
            allowed_item_counts={("kernels_sm120/synthetic.py", "init_helper"): 1},
        )
        == []
    )
    over_budget_src = """
def init_helper(t):
    return int(t.item()) + int(t.item())
"""
    over_hits = scan_hotpath_source(
        over_budget_src,
        "kernels_sm120/synthetic.py",
        allowed_item_counts={("kernels_sm120/synthetic.py", "init_helper"): 1},
    )
    assert any("exceeding audited budget" in h for h in over_hits)
    stale_hits = scan_hotpath_source(
        "def init_helper(t):\n    return 0\n",
        "kernels_sm120/synthetic.py",
        allowed_item_counts={("kernels_sm120/synthetic.py", "init_helper"): 1},
    )
    assert any("below audited budget" in h for h in stale_hits)

    # Default-deny discovery automatically captures new models/ and kernels_*/ files.
    with tempfile.TemporaryDirectory(prefix="xengine_ast_disc_") as tmp:
        root = Path(tmp)
        (root / "models").mkdir()
        (root / "kernels_newarch").mkdir()
        (root / "models" / "brand_new_model.py").write_text("x = 1\n", encoding="utf-8")
        (root / "kernels_newarch" / "ops.py").write_text("x = 1\n", encoding="utf-8")
        discovered = discover_hotpath_files(root, ignored=frozenset())
        assert "models/brand_new_model.py" in discovered
        assert "kernels_newarch/ops.py" in discovered
        ignored_res = discover_hotpath_files(root, ignored=frozenset({"models/brand_new_model.py"}))
        assert "models/brand_new_model.py" not in ignored_res
        assert "kernels_newarch/ops.py" in ignored_res

    bad_tensor = """
y = torch.where(mask, x, 0.0, out=0)
z = weight.index_select(0, idx.int())
buf.index_copy_(0, slots.to(torch.int32), src)
"""
    t_hits = scan_tensor_api_hazards(bad_tensor, "synthetic_ops.py")
    assert len(t_hits) == 3

    bad_env = """
import os
ENV_INDIRECT: str = "XENGINE_INDIRECT_KEY"
x = os.environ.get("XENGINE_FOO", "1")
y = os.environ["XENGINE_BAR"]
z = os.getenv("XENGINE_BAZ")
w = os.environ.pop("XENGINE_QUX", None)
flag = "XENGINE_CORGE" in os.environ
indirect = os.environ.get(ENV_INDIRECT)
"""
    e_hits = scan_direct_xengine_environ_reads(bad_env, "models/synthetic.py")
    assert len(e_hits) == 6
    assert any("XENGINE_INDIRECT_KEY" in h for h in e_hits)
    assert scan_direct_xengine_environ_reads(bad_env, "env_config.py") == []

    bad_mm = """
idx = torch.nonzero(mask, as_tuple=False)
idx2 = mask.nonzero()
"""
    mm_hits = scan_multimodal_sync_hazards(bad_mm, "multimodal/synthetic_vision.py")
    assert len(mm_hits) == 2
    assert all("[XEngine-AST-09]" in h for h in mm_hits)


def test_multimodal_vision_modules_have_zero_nonzero_syncs() -> None:
    vision_files = sorted((WORKER_PKG / "multimodal").glob("*_vision.py"))
    assert vision_files, "expected multimodal *_vision.py modules"
    violations: list[str] = []
    for path in vision_files:
        rel = path.relative_to(WORKER_PKG).as_posix()
        violations.extend(scan_multimodal_sync_hazards(path.read_text(encoding="utf-8"), rel))
    assert not violations, "Multimodal vision sync hazards:\n" + "\n".join(violations)


def _extract_load_inline_functions(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = node.func.id if isinstance(node.func, ast.Name) else ""
        if func_name != "load_inline":
            continue
        for kw in node.keywords:
            if kw.arg == "functions" and isinstance(kw.value, ast.List):
                return [
                    elt.value
                    for elt in kw.value.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
    raise AssertionError(f"No load_inline(functions=[...]) call found in {py_path}")


def _strip_cpp_comments_and_strings(src: str) -> str:
    pattern = re.compile(
        r"//.*?$|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\\n]){1,4}'",
        re.DOTALL | re.MULTILINE,
    )
    return pattern.sub(" ", src)


def _check_balanced_delimiters(src: str, label: str) -> None:
    clean = _strip_cpp_comments_and_strings(src)
    pairs = {"}": "{", ")": "(", "]": "["}
    opens = set(pairs.values())
    stack: list[str] = []
    for ch in clean:
        if ch in opens:
            stack.append(ch)
        elif ch in pairs:
            assert stack and stack[-1] == pairs[ch], f"Unbalanced `{ch}` in {label}"
            stack.pop()
    assert not stack, f"Unclosed delimiters {stack} in {label}"


def test_sm120_csrc_sources_have_balanced_delimiters_and_bound_entrypoints() -> None:
    sail_csrc_dir = WORKER_PKG / "kernels_sail" / "csrc"
    specs = (
        (
            "kernels_sm120/shm_allreduce.py",
            CSRC_DIR / "shm_allreduce.cpp",
            CSRC_DIR / "shm_allreduce_kernels.cu",
        ),
        (
            "kernels_sm120/qwen35_ops.py",
            CSRC_DIR / "qwen35_ops.cpp",
            CSRC_DIR / "qwen35_ops_kernels.cu",
        ),
        (
            "kernels_sm120/kv_rans_codec.py",
            CSRC_DIR / "kv_rans_codec.cpp",
            CSRC_DIR / "kv_rans_codec_kernels.cu",
        ),
        (
            "kernels_sm120/nvfp4_attn_preprocess.py",
            CSRC_DIR / "nvfp4_attn_preprocess.cpp",
            CSRC_DIR / "nvfp4_attn_preprocess_kernels.cu",
        ),
        (
            "kernels_sail/ppu_collectives.py",
            sail_csrc_dir / "sail_ops.cpp",
            sail_csrc_dir / "kernels",
        ),
    )
    decl_re = re.compile(
        r"\b(?:void|int64_t|std::uintptr_t|torch::Tensor)\s+([A-Za-z0-9_]+_cuda)\s*\("
    )
    for py_rel, cpp_path, cu_path in specs:
        py_path = WORKER_PKG / py_rel
        cpp_name = cpp_path.name
        cu_name = cu_path.name
        assert cpp_path.is_file(), f"Missing {cpp_path}"
        cpp_src = cpp_path.read_text(encoding="utf-8")
        _check_balanced_delimiters(cpp_src, cpp_name)
        if cu_path.is_dir():
            cu_files = sorted(
                p for p in cu_path.iterdir() if p.is_file() and p.suffix in {".cu", ".cuh"}
            )
            assert cu_files, f"No CUDA source files in {cu_path}"
            parts: list[str] = []
            for p in cu_files:
                part = p.read_text(encoding="utf-8")
                _check_balanced_delimiters(part, p.name)
                parts.append(part)
            cu_src = "\n".join(parts)
        else:
            assert cu_path.is_file(), f"Missing {cu_path}"
            cu_src = cu_path.read_text(encoding="utf-8")
            _check_balanced_delimiters(cu_src, cu_name)

        exported_fns = _extract_load_inline_functions(py_path)
        assert exported_fns, f"Empty exported function list in {py_rel}"
        for fn_name in exported_fns:
            assert re.search(rf"\b{re.escape(fn_name)}\s*\(", cpp_src), (
                f"Exported function `{fn_name}` from {py_rel} not defined in {cpp_name}"
            )

        forward_cuda_fns = set(decl_re.findall(cpp_src))
        assert forward_cuda_fns, f"No `*_cuda` declarations found in {cpp_name}"
        for cuda_fn in sorted(forward_cuda_fns):
            assert re.search(rf"\b{re.escape(cuda_fn)}\s*\(", cu_src), (
                f"Forward-declared `{cuda_fn}` in {cpp_name} missing from {cu_name}"
            )


def test_sm120_bfp7_csrc_device_functions_compile_and_pass_host_cxx() -> None:
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    assert cxx is not None, "C++ compiler required for csrc BFP7 verification"
    cu_src = (CSRC_DIR / "shm_allreduce_kernels.cu").read_text(encoding="utf-8")
    start = cu_src.index("__device__ __forceinline__ uint4 pack_fp12_bfp7_words(")
    end = cu_src.index("__device__ __forceinline__ void unpack_to_bf16_pair(")
    snippet = cu_src[start:end]

    harness = (
        textwrap.dedent(
            """
            #undef NDEBUG
            #include <algorithm>
            #include <cassert>
            #include <cmath>
            #include <cstdint>
            #include <cstring>
            #include <limits>

            #define __device__
            #define __forceinline__ inline
            struct uint4 { uint32_t x, y, z, w; };
            inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
                return {x, y, z, w};
            }
            inline uint32_t __float_as_uint(float f) {
                uint32_t u;
                std::memcpy(&u, &f, sizeof(u));
                return u;
            }
            inline float __uint_as_float(uint32_t u) {
                float f;
                std::memcpy(&f, &u, sizeof(f));
                return f;
            }
            inline int __float2int_rn(float f) { return static_cast<int>(std::rint(f)); }
            using std::fmaxf;
            using std::max;
            using std::min;
            """
        )
        + snippet
        + textwrap.dedent(
            """
            int main() {
                // 1) Small normal finite sub-block + zero sub-block (no inv_sml overflow)
                {
                    float v[16] = {0.f};
                    v[0] = 1.0e-34f;
                    v[1] = -1.0e-34f;
                    float acc[16] = {0.f};
                    unpack_accum_fp12_bfp7(pack_fp12_bfp7(v), acc);
                    for (int i = 0; i < 16; ++i) assert(!std::isnan(acc[i]));
                    for (int i = 8; i < 16; ++i) assert(acc[i] == 0.0f);
                    assert(std::fabs(acc[0] - 1.0e-34f) < 3.0e-36f);
                }
                // 2) Sub-threshold <= 1e-36 sub-block flushes to 0.0f
                {
                    float v[16] = {0.f};
                    for (int i = 0; i < 8; ++i) v[i] = 1.0e-37f;
                    v[8] = 1.0e-34f;
                    float acc[16] = {0.f};
                    unpack_accum_fp12_bfp7(pack_fp12_bfp7(v), acc);
                    for (int i = 0; i < 8; ++i) assert(acc[i] == 0.0f);
                    assert(std::fabs(acc[8] - 1.0e-34f) < 3.0e-36f);
                }
                // 3) Dual sub-block +-Inf and +Inf + (-Inf) -> NaN
                {
                    float v1[16] = {0.f}, v2[16] = {0.f};
                    v1[0] = std::numeric_limits<float>::infinity();
                    v1[8] = -std::numeric_limits<float>::infinity();
                    v2[0] = -std::numeric_limits<float>::infinity();
                    v2[3] = std::numeric_limits<float>::quiet_NaN();
                    float acc[16] = {0.f};
                    unpack_accum_fp12_bfp7(pack_fp12_bfp7(v1), acc);
                    unpack_accum_fp12_bfp7(pack_fp12_bfp7(v2), acc);
                    assert(std::isnan(acc[0]) && std::isnan(acc[3]));
                    assert(std::isinf(acc[8]) && acc[8] < 0);
                    assert(acc[1] == 0.0f && acc[4] == 0.0f);
                }
                return 0;
            }
            """
        )
    )
    with tempfile.TemporaryDirectory(prefix="xengine_bfp7_cxx_") as tmp:
        cpp_file = Path(tmp) / "test_bfp7.cpp"
        bin_file = Path(tmp) / "test_bfp7"
        cpp_file.write_text(harness, encoding="utf-8")
        subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wno-unknown-pragmas",
                "-Werror",
                str(cpp_file),
                "-o",
                str(bin_file),
            ],
            check=True,
        )
        subprocess.run([str(bin_file)], check=True)


def test_zero_vllm_imports_across_entire_worker_package() -> None:
    """Ratchet: `xengine_worker` must have ZERO `vllm` imports anywhere in the package."""
    violations: list[str] = []
    for path in sorted(WORKER_PKG.rglob("*.py")):
        rel = path.relative_to(WORKER_PKG).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "vllm" or alias.name.startswith("vllm."):
                        violations.append(f"{rel}:L{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "vllm" or mod.startswith("vllm."):
                    violations.append(f"{rel}:L{node.lineno}: from {mod} import ...")

    assert not violations, (
        "[XEngine-NO-VLLM] `xengine_worker` must have zero `vllm` runtime imports "
        "| why: vLLM internal APIs drift across versions and break worker startup/serving "
        f"| Fix: replace every vLLM dependency with native PyTorch/FlashInfer/Triton primitives: {violations}"
    )


def test_sampler_callsite_kwargs_match_definitions() -> None:
    """Statically verify all `sample_tp8_logits` and `stage_and_sample_stochastic_logits`
    call sites only pass keyword arguments declared in the target function signatures."""
    targets = {
        "sample_tp8_logits": WORKER_PKG / "sampler.py",
        "stage_and_sample_stochastic_logits": WORKER_PKG / "models" / "_deepseek_v41_common.py",
        "stage_and_sample_stochastic_verify_logits": WORKER_PKG
        / "models"
        / "_deepseek_v41_common.py",
    }
    valid_kwargs: dict[str, set[str]] = {}
    for fn_name, def_path in targets.items():
        tree = ast.parse(def_path.read_text(encoding="utf-8"), filename=str(def_path))
        fn_def = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == fn_name
        )
        valid_kwargs[fn_name] = {arg.arg for arg in (*fn_def.args.args, *fn_def.args.kwonlyargs)}

    violations: list[str] = []
    for path in sorted(WORKER_PKG.rglob("*.py")):
        rel = path.relative_to(WORKER_PKG).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            callee = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
            )
            if callee not in valid_kwargs:
                continue
            allowed = valid_kwargs[callee]
            for kw in node.keywords:
                if kw.arg is not None and kw.arg not in allowed:
                    violations.append(
                        f"{rel}:{node.lineno}: {callee}() unexpected kwarg {kw.arg!r}"
                    )

    assert not violations, "Invalid sampler callsite kwargs:\n" + "\n".join(violations)


_SAMPLING_TAINT_SEEDS: frozenset[str] = frozenset(
    {
        "STEP_FLAG_SAMPLING",
        "STEP_FLAG_LOGIT_MASK",
        "is_sampling",
        "is_logit_mask",
        "need_stochastic_path",
        "has_sampling",
        "use_sampling",
    }
)
_DECODE_GRAPH_GATE_VARS: frozenset[str] = frozenset(
    {
        "use_decode_graph",
        "use_short_decode_graph",
        "use_long_decode_graph",
        "can_use_decode_graph",
        "decode_graph_ok",
    }
)


def _referenced_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names.add(child.id)
        elif isinstance(child, ast.Attribute):
            names.add(child.attr)
    return names


def _body_contains_decode_graph_replay(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "replay"
            ):
                chain = ast.unparse(node.func.value)
                if "decode" in chain or "active_graphs" in chain:
                    return True
    return False


def scan_decode_graph_sampling_orthogonality(source: str, rel_path: str) -> list[str]:
    """Verify decode CUDA Graph eligibility never depends on sampling/logit-mask flags.

    Prevents silent 5x-9x Eager Python fallbacks when `temperature > 0` or structured
    logit masks are active (cf. Qwen3.8-Flash-Next `qwen4_exp_sail.py` regression).
    """
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []

    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        tainted: set[str] = set(_SAMPLING_TAINT_SEEDS)
        # Fixed-point intra-procedural taint propagation across assignments.
        assign_nodes: list[tuple[str, ast.AST, int]] = []
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assign_nodes.append((tgt.id, node.value, node.lineno))
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.value is not None:
                    assign_nodes.append((node.target.id, node.value, node.lineno))

        changed = True
        while changed:
            changed = False
            for var_name, rhs, _lineno in assign_nodes:
                if var_name in _DECODE_GRAPH_GATE_VARS or var_name in tainted:
                    continue
                if _referenced_names(rhs) & tainted:
                    tainted.add(var_name)
                    changed = True

        for var_name, rhs, lineno in assign_nodes:
            if var_name in _DECODE_GRAPH_GATE_VARS:
                hits = sorted(_referenced_names(rhs) & tainted)
                if hits:
                    violations.append(
                        f"{rel_path}:{lineno}: `{var_name}` depends on sampling/mask flag(s) "
                        f"{hits}; keep decode CUDA Graph active and run stochastic sampling post-replay"
                    )

        for node in ast.walk(fn):
            if isinstance(node, ast.If):
                hits = sorted(_referenced_names(node.test) & tainted)
                if hits and _body_contains_decode_graph_replay(node.body):
                    violations.append(
                        f"{rel_path}:{node.lineno}: decode graph `.replay()` gated by "
                        f"sampling/mask condition {hits}"
                    )
    return violations


def test_all_model_runners_keep_decode_graph_orthogonal_to_sampling() -> None:
    model_files = sorted((WORKER_PKG / "models").rglob("*.py"))
    assert model_files, "expected model runner files under worker/xengine_worker/models/"
    violations: list[str] = []
    for path in model_files:
        rel = path.relative_to(WORKER_PKG).as_posix()
        violations.extend(
            scan_decode_graph_sampling_orthogonality(path.read_text(encoding="utf-8"), rel)
        )
    assert not violations, "Decode-graph sampling-orthogonality violations:\n" + "\n".join(
        violations
    )


def test_decode_graph_sampling_orthogonality_guard_catches_regression_and_allows_post_replay() -> (
    None
):
    bad_qwen_pattern = textwrap.dedent(
        """
        def launch(self, flags, is_decode, bucket, active_graphs):
            is_sampling = bool(flags & STEP_FLAG_SAMPLING)
            is_logit_mask = bool(flags & STEP_FLAG_LOGIT_MASK)
            need_stochastic_path = is_sampling or is_logit_mask
            use_decode_graph = (
                is_decode
                and self.decode_graph_enabled
                and not need_stochastic_path
                and bucket in active_graphs
            )
            if use_decode_graph:
                active_graphs[bucket].replay()
        """
    )
    viols = scan_decode_graph_sampling_orthogonality(bad_qwen_pattern, "models/bad.py")
    assert len(viols) == 1 and "need_stochastic_path" in viols[0]

    bad_direct_replay_guard = textwrap.dedent(
        """
        def launch(self, flags, bucket):
            is_sampling = (flags & STEP_FLAG_SAMPLING) != 0
            if not is_sampling:
                self.decode_graphs[bucket].replay()
        """
    )
    viols2 = scan_decode_graph_sampling_orthogonality(bad_direct_replay_guard, "models/bad2.py")
    assert len(viols2) == 1 and ".replay()" in viols2[0]

    good_post_replay_pattern = textwrap.dedent(
        """
        def launch(self, flags, is_decode, bucket, active_graphs):
            is_sampling = bool(flags & STEP_FLAG_SAMPLING)
            need_stochastic_path = is_sampling
            use_decode_graph = is_decode and self.decode_graph_enabled and bucket in active_graphs
            if use_decode_graph:
                active_graphs[bucket].replay()
                if need_stochastic_path:
                    self._apply_stochastic_sampling()
        """
    )
    assert (
        scan_decode_graph_sampling_orthogonality(good_post_replay_pattern, "models/good.py") == []
    )


_BACKEND_FORBIDDEN_IMPORTS: dict[str, frozenset[str]] = {
    "sail": frozenset(
        {
            "kernels_sm120",
            "kernels_ascend",
            "kernels_dcu",
            "cuda_driver",
            "sm120_config",
            "ascend_config",
            "dcu_config",
        }
    ),
    "ascend": frozenset(
        {
            "kernels_sm120",
            "kernels_sail",
            "kernels_dcu",
            "cuda_driver",
            "sm120_config",
            "sail_config",
            "dcu_config",
        }
    ),
    "dcu": frozenset(
        {
            "kernels_sm120",
            "kernels_sail",
            "kernels_ascend",
            "cuda_driver",
            "sm120_config",
            "sail_config",
            "ascend_config",
        }
    ),
    "sm120": frozenset(
        {
            "kernels_sail",
            "kernels_ascend",
            "kernels_dcu",
            "sail_config",
            "ascend_config",
            "dcu_config",
        }
    ),
}


def _classify_backend_owner(rel_path: str) -> str | None:
    if rel_path.startswith("kernels_sail/") or (
        rel_path.startswith("models/") and "_sail" in Path(rel_path).stem
    ):
        return "sail"
    if rel_path.startswith("kernels_ascend/") or (
        rel_path.startswith("models/") and "_ascend" in Path(rel_path).stem
    ):
        return "ascend"
    if rel_path.startswith("kernels_dcu/") or (
        rel_path.startswith("models/") and "_dcu" in Path(rel_path).stem
    ):
        return "dcu"
    if rel_path.startswith("kernels_sm120/") or (
        rel_path.startswith("models/")
        and (
            "_sm120" in Path(rel_path).stem
            or (
                not Path(rel_path).stem.startswith("_")
                and "_sail" not in Path(rel_path).stem
                and "_ascend" not in Path(rel_path).stem
                and "_dcu" not in Path(rel_path).stem
            )
        )
    ):
        return "sm120"
    return None


def scan_cross_backend_imports(source: str, rel_path: str) -> list[str]:
    """Enforce physical isolation between SM120, SAIL, Ascend, and DCU hardware backends."""
    owner = _classify_backend_owner(rel_path)
    if owner is None:
        return []
    forbidden = _BACKEND_FORBIDDEN_IMPORTS[owner]
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    for node in ast.walk(tree):
        imported_roots: list[str] = []
        imported_model_stems: list[str] = []
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "evokernels":
            imported_roots.append("kernels_sm120")
        if isinstance(node, ast.Import) and any(
            a.name.split(".")[0] == "evokernels" for a in node.names
        ):
            imported_roots.append("kernels_sm120")
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "xengine_worker":
                for alias in node.names:
                    imported_roots.append(alias.name.split(".")[0])
            elif node.module == "xengine_worker.models":
                for alias in node.names:
                    imported_model_stems.append(alias.name.split(".")[0])
            elif node.module.startswith("xengine_worker.models."):
                imported_model_stems.append(
                    node.module.removeprefix("xengine_worker.models.").split(".")[0]
                )
            elif node.module.startswith("xengine_worker."):
                imported_roots.append(node.module.removeprefix("xengine_worker.").split(".")[0])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("xengine_worker.models."):
                    imported_model_stems.append(
                        alias.name.removeprefix("xengine_worker.models.").split(".")[0]
                    )
                elif alias.name.startswith("xengine_worker."):
                    imported_roots.append(alias.name.removeprefix("xengine_worker.").split(".")[0])
        for target_root in imported_roots:
            if target_root in forbidden:
                violations.append(
                    f"[XEngine-Arch-01] {rel_path}:{node.lineno}: `{owner}` backend module imports "
                    f"foreign backend module `xengine_worker.{target_root}` "
                    "| breaks hardware backend isolation and fails on non-matching container stacks "
                    f"| Fix: move shared helpers into `xengine_worker/models/_*_common.py` or a `{owner}`-specific kernel module."
                )
        for model_stem in imported_model_stems:
            target_owner = _classify_backend_owner(f"models/{model_stem}.py")
            if target_owner is not None and target_owner != owner:
                violations.append(
                    f"[XEngine-Arch-01] {rel_path}:{node.lineno}: `{owner}` backend module imports "
                    f"foreign `{target_owner}` model module `xengine_worker.models.{model_stem}` "
                    "| breaks hardware backend isolation and couples backend helpers across stacks "
                    f"| Fix: extract shared helpers into `xengine_worker/models/_*_common.py` instead of importing `{model_stem}`."
                )
    return violations


def test_hardware_backends_do_not_cross_import() -> None:
    violations: list[str] = []
    for pattern in ("models/**/*.py", "kernels_*/**/*.py"):
        for path in sorted(WORKER_PKG.glob(pattern)):
            rel = path.relative_to(WORKER_PKG).as_posix()
            violations.extend(scan_cross_backend_imports(path.read_text(encoding="utf-8"), rel))
    assert not violations, "Cross-backend import boundary violations:\n" + "\n".join(violations)


def test_cross_backend_import_guard_catches_synthetic_leak() -> None:
    bad_sail = "from xengine_worker.kernels_sm120.shm_allreduce import HostMappedShmAllReduce\n"
    hits = scan_cross_backend_imports(bad_sail, "models/deepseek_v41_sail.py")
    assert len(hits) == 1 and "[XEngine-Arch-01]" in hits[0] and "kernels_sm120" in hits[0]

    bad_ascend = "import xengine_worker.cuda_driver\n"
    hits2 = scan_cross_backend_imports(bad_ascend, "kernels_ascend/dsv41_ascend_ops.py")
    assert len(hits2) == 1 and "[XEngine-Arch-01]" in hits2[0] and "cuda_driver" in hits2[0]

    bad_dcu = "from xengine_worker import cuda_driver\n"
    hits3 = scan_cross_backend_imports(bad_dcu, "models/qwen4_dcu.py")
    assert len(hits3) == 1 and "[XEngine-Arch-01]" in hits3[0] and "cuda_driver" in hits3[0]

    bad_cross_model = (
        "from xengine_worker.models._deepseek_v41_sail_helpers import _SwaPagePool\n"
    )
    hits4 = scan_cross_backend_imports(bad_cross_model, "models/deepseek_v41_sm120.py")
    assert len(hits4) == 1 and "[XEngine-Arch-01]" in hits4[0] and "_deepseek_v41_sail_helpers" in hits4[0]

    bad_cross_sm120_helper = (
        "from xengine_worker.models._qwen4_sm120_weights import Qwen4MoeTextConfig\n"
    )
    hits5 = scan_cross_backend_imports(bad_cross_sm120_helper, "models/qwen4_ascend.py")
    assert len(hits5) == 1 and "[XEngine-Arch-01]" in hits5[0] and "_qwen4_sm120_weights" in hits5[0]

    good_common = "from xengine_worker.models._deepseek_v41_common import _SwaPagePool\n"
    assert scan_cross_backend_imports(good_common, "models/deepseek_v41_sm120.py") == []

    good_sail = "from xengine_worker.kernels_sail.ppu_collectives import PpuAllReduce\n"
    assert scan_cross_backend_imports(good_sail, "models/deepseek_v41_sail.py") == []


_APOLOGETIC_COMMENT_RE = re.compile(
    r"\b(?:hack|workaround|kludge|quick\s*fix|temporary\s+fix|band-?aid)\b",
    re.IGNORECASE,
)
_C_STYLE_TOKEN_RE = re.compile(
    r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\\n]){1,4}'|(?P<comment>//[^\n]*|/\*.*?\*/)",
    re.DOTALL,
)
_ESCAPE_HATCH_COMMENT_RE = re.compile(
    r"#\s*(?:noqa\b|type:\s*ignore\b)",
    re.IGNORECASE,
)


def scan_apologetic_comments(source: str, rel_path: str) -> list[str]:
    """Reject apologetic workaround/hack comments that normalize technical debt for agents."""
    violations: list[str] = []
    for tok in tokenize.generate_tokens(StringIO(source).readline):
        if tok.type == tokenize.COMMENT and _APOLOGETIC_COMMENT_RE.search(tok.string):
            violations.append(
                f"[XEngine-Slop-01] {rel_path}:{tok.start[0]}: apologetic workaround comment `{tok.string.strip()}` "
                "| teaches future agents to imitate shortcuts instead of fixing the root cause "
                "| Fix: fix the underlying API/kernel invariant and keep comments strictly for hardware/ABI facts."
            )
    return violations


def scan_c_style_apologetic_comments(source: str, rel_path: str) -> list[str]:
    """Reject apologetic workaround/hack comments in Rust and C++/CUDA sources."""
    violations: list[str] = []
    for match in _C_STYLE_TOKEN_RE.finditer(source):
        comment = match.group("comment")
        if comment is not None and _APOLOGETIC_COMMENT_RE.search(comment):
            lineno = source.count("\n", 0, match.start()) + 1
            preview = comment.strip().splitlines()[0]
            violations.append(
                f"[XEngine-Slop-01] {rel_path}:{lineno}: apologetic workaround comment `{preview}` "
                "| teaches future agents to imitate shortcuts instead of fixing the root cause "
                "| Fix: fix the underlying API/kernel invariant and keep comments strictly for hardware/ABI facts."
            )
    return violations


def scan_python_escape_hatches(source: str, rel_path: str) -> list[str]:
    """Reject `# noqa` and `# type: ignore` escape hatches across Python sources."""
    violations: list[str] = []
    for tok in tokenize.generate_tokens(StringIO(source).readline):
        if tok.type == tokenize.COMMENT and _ESCAPE_HATCH_COMMENT_RE.search(tok.string):
            violations.append(
                f"[XEngine-Slop-02] {rel_path}:{tok.start[0]}: forbidden escape hatch `{tok.string.strip()}` "
                "| silences linter/type checks instead of fixing the underlying import or type invariant "
                "| Fix: use explicit typing (`Protocol`/`Any`/`cast`), `importlib.import_module`, or verify the imported symbol."
            )
    return violations


def test_repo_has_zero_apologetic_workaround_comments() -> None:
    repo_root = WORKER_PKG.parents[1]
    violations: list[str] = []
    for py_dir in (WORKER_PKG, repo_root / "worker" / "tests", repo_root / "scripts"):
        for path in sorted(py_dir.rglob("*.py")):
            rel = path.relative_to(repo_root).as_posix()
            violations.extend(scan_apologetic_comments(path.read_text(encoding="utf-8"), rel))
    for path in sorted((repo_root / "crates").rglob("*.rs")):
        rel = path.relative_to(repo_root).as_posix()
        violations.extend(scan_c_style_apologetic_comments(path.read_text(encoding="utf-8"), rel))
    for path in sorted(WORKER_PKG.glob("kernels_*/csrc/**/*")):
        if path.is_file() and path.suffix in {".cpp", ".cu", ".cuh", ".hip"}:
            rel = path.relative_to(repo_root).as_posix()
            violations.extend(
                scan_c_style_apologetic_comments(path.read_text(encoding="utf-8"), rel)
            )
    assert not violations, "Apologetic workaround comments found:\n" + "\n".join(violations)


def test_python_sources_have_zero_escape_hatches() -> None:
    repo_root = WORKER_PKG.parents[1]
    violations: list[str] = []
    for py_dir in (WORKER_PKG, repo_root / "worker" / "tests", repo_root / "scripts"):
        for path in sorted(py_dir.rglob("*.py")):
            rel = path.relative_to(repo_root).as_posix()
            violations.extend(scan_python_escape_hatches(path.read_text(encoding="utf-8"), rel))
    assert not violations, "Linter/type-checker escape hatches found:\n" + "\n".join(violations)


def test_apologetic_comment_and_escape_hatch_guards_catch_synthetic_slop() -> None:
    bad_py = "buf.zero_()  # WORKAROUND: clear stale state\n"
    hits = scan_apologetic_comments(bad_py, "models/bad.py")
    assert len(hits) == 1 and "[XEngine-Slop-01]" in hits[0]

    bad_rs = "let x = 0; // HACK: skip bounds check\n"
    rs_hits = scan_c_style_apologetic_comments(bad_rs, "crates/bad.rs")
    assert len(rs_hits) == 1 and "[XEngine-Slop-01]" in rs_hits[0]

    good = "# Hardware invariant: 64-byte cacheline aligned ring slot\n"
    assert scan_apologetic_comments(good, "models/good.py") == []
    assert (
        scan_c_style_apologetic_comments("// ABI invariant: 64B aligned\n", "crates/good.rs") == []
    )

    bad_escape = "import foo  # noqa: F401\nx = 1  # type: ignore[assignment]\n"
    esc_hits = scan_python_escape_hatches(bad_escape, "models/bad.py")
    assert len(esc_hits) == 2 and all("[XEngine-Slop-02]" in h for h in esc_hits)
    assert scan_python_escape_hatches(good, "models/good.py") == []


def test_docs_benchmarks_have_single_canonical_directory() -> None:
    """Enforce Issue #60 AN-4a: keep `docs/benchmarks/` as the single canonical benchmark archive."""
    repo_root = WORKER_PKG.parents[1]
    legacy_dir = repo_root / "docs" / "assets" / "benchmarks"
    dupes = sorted(p.name for p in legacy_dir.glob("*.json")) if legacy_dir.is_dir() else []
    assert not dupes, (
        f"[XEngine-Garden-01] Found {len(dupes)} duplicate benchmark JSON(s) under "
        "`docs/assets/benchmarks/` | dual-track benchmark archives cause agents to read/update stale files "
        "| Fix: store benchmark JSON artifacts exclusively under `docs/benchmarks/` and remove `docs/assets/benchmarks/`."
    )


def test_hotpath_ast_guard_catches_npu_stream_and_device_synchronize() -> None:
    bad_npu_stream = textwrap.dedent(
        """
        def _launch_dp2(self):
            torch.npu.current_stream(self.device).synchronize()
        """
    )
    hits = scan_hotpath_source(bad_npu_stream, "models/synthetic_ascend.py")
    assert len(hits) == 1 and "[XEngine-AST-05]" in hits[0]

    bad_npu_dev = textwrap.dedent(
        """
        def _sample_dp2_stochastic_post_logits(self):
            torch.npu.synchronize(self.device)
        """
    )
    hits_dev = scan_hotpath_source(bad_npu_dev, "models/synthetic_ascend.py")
    assert len(hits_dev) == 1 and "[XEngine-AST-05]" in hits_dev[0]

    audited_drain = textwrap.dedent(
        """
        def _drain_in_flight_npugraph(self):
            if self._npugraph_in_flight:
                torch.npu.current_stream(self.device).synchronize()
        """
    )
    allowed_stream_only = {
        ("models/synthetic_ascend.py", "_drain_in_flight_npugraph", "current_stream_sync"): 1
    }
    assert (
        scan_hotpath_source(
            audited_drain,
            "models/synthetic_ascend.py",
            allowed_stream_sync_counts=allowed_stream_only,
        )
        == []
    )

    # [P2-4] Replacing an audited current_stream().synchronize() with full-device synchronize()
    # MUST fail immediately with [XEngine-AST-05]!
    escalated_npu_dev = textwrap.dedent(
        """
        def _drain_in_flight_npugraph(self):
            if self._npugraph_in_flight:
                torch.npu.synchronize(self.device)
        """
    )
    esc_npu_hits = scan_hotpath_source(
        escalated_npu_dev,
        "models/synthetic_ascend.py",
        allowed_stream_sync_counts=allowed_stream_only,
    )
    assert any("[XEngine-AST-05]" in h and "device_sync" in h for h in esc_npu_hits), esc_npu_hits

    escalated_cuda_dev = textwrap.dedent(
        """
        def _drain_in_flight_npugraph(self):
            if self._npugraph_in_flight:
                torch.cuda.synchronize(self.device)
        """
    )
    esc_cuda_hits = scan_hotpath_source(
        escalated_cuda_dev,
        "models/synthetic_ascend.py",
        allowed_stream_sync_counts=allowed_stream_only,
    )
    assert any("[XEngine-AST-05]" in h and "device_sync" in h for h in esc_cuda_hits), esc_cuda_hits


def test_qwen4_grouped_gdn_warms_both_triton_row_specializations() -> None:
    path = WORKER_PKG / "models" / "qwen4_sm120.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    warmup = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_warmup_and_capture_decode_graphs"
    )
    buckets = next(
        ast.literal_eval(node.value.generators[0].iter)
        for node in warmup.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "warm_sizes"
        and isinstance(node.value, ast.ListComp)
    )
    for cap in (128, 129, 256, 2048):
        expected = {rows % 16 == 0 for rows in range(128, cap + 1)}
        actual = {rows % 16 == 0 for rows in buckets if 128 <= rows <= cap}
        assert actual == expected, (
            "[XEngine-GDN-01] Warm all reachable grouped GDN row classes | "
            "Triton specializes active rows on 16-alignment after the 128-row dispatch threshold | "
            "Fix: include the first aligned and unaligned grouped sizes in Qwen4 prefill warmup"
        )


def test_qwen4_sm120_forwards_reserved_slot() -> None:
    """All three state-writing paths must agree with the graph padding slot."""
    source = WORKER_PKG / "models" / "qwen4_sm120.py"
    writers = {
        "qwen4_qsa_prologue_decode",
        "qwen4_qsa_prologue_varlen",
        "linear_attn_spec_verify_grouped",
    }
    seen = set()
    for call in ast.walk(ast.parse(source.read_text())):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            continue
        if call.func.id in writers:
            seen.add(call.func.id)
            assert any(
                kw.arg == "dummy_slot" and ast.unparse(kw.value) == "self.dummy_slot"
                for kw in call.keywords
            ), (
                f"[SM120-SLOT] {call.func.id} must receive the reserved slot | "
                "padded rows can race on shared state | Fix: pass dummy_slot=self.dummy_slot"
            )
    assert seen == writers


def test_qwen4_mtp_wires_certified_argmax_head_for_tp1() -> None:
    """Qwen4 MTP drafting should use CertifiedArgmaxHead + reduce_local_argmax on both sample paths."""
    source = (WORKER_PKG / "models" / "qwen4_mtp.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    methods = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_sample_into_step", "_sample_batch_into_step"}
    }
    assert set(methods) == {"_sample_into_step", "_sample_batch_into_step"}
    for name, fn in methods.items():
        calls = [ast.unparse(c.func) for c in ast.walk(fn) if isinstance(c, ast.Call)]
        assert any(c.endswith("._certified_head.forward_local_argmax") for c in calls), (
            f"[SM120-MTP] {name} must route greedy drafting through CertifiedArgmaxHead"
        )
        assert any(c.endswith(".argmax_channel.reduce_local_argmax") for c in calls), (
            f"[SM120-MTP] {name} must reduce certified local argmax across TP ranks via reduce_local_argmax"
        )


def test_qwen4_sm120_includes_verify_bucket_3_and_shares_certified_head() -> None:
    """Qwen4 SM120 should capture verify bucket 3 and guard stochastic/Top-2 paths on certified head."""
    sm120_src = (WORKER_PKG / "models" / "qwen4_sm120.py").read_text(encoding="utf-8")
    mtp_src = (WORKER_PKG / "models" / "qwen4_mtp.py").read_text(encoding="utf-8")
    assert "3 not in self.verify_buckets" in sm120_src
    assert "use_certified=not is_sampling" in sm120_src
    assert "not is_sampling or self._certified_head is None" in sm120_src
    assert "self.argmax_channel.reduce_local_argmax(" in sm120_src
    assert 'getattr(runner, "_certified_head", None)' in mtp_src


def test_sm120_certified_head_preserves_top2_and_clears_runner_up_slot() -> None:
    """[SM120-TOP2] Top-1 certified argmax must never run on non-speculative Top-2 paths."""
    sm120_tree = ast.parse((WORKER_PKG / "models" / "qwen4_sm120.py").read_text(encoding="utf-8"))
    prefill_fn = next(
        node
        for node in ast.walk(sm120_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_run_prefill_varlen_forward"
    )
    cert_if = next(
        node
        for node in ast.walk(prefill_fn)
        if isinstance(node, ast.If)
        and "_certified_head" in ast.unparse(node.test)
        and "forward_local_argmax" in ast.unparse(node.body)
    )
    cond_src = ast.unparse(cert_if.test)
    assert "is_spec_verify" in cond_src, (
        "[SM120-TOP2] _run_prefill_varlen_forward must gate _certified_head on is_spec_verify | "
        "Non-speculative steps emit SeqResult.runner_up_token for compute_step_logprob() | "
        "Fix: add `and is_spec_verify` to the _certified_head branch condition"
    )

    for rel_path, cls_name in (
        ("models/qwen35_moe.py", "_Tp8ArgmaxShmChannel"),
        ("models/_qwen4_sm120_weights.py", "_SingleGpuArgmaxChannel"),
    ):
        tree = ast.parse((WORKER_PKG / rel_path).read_text(encoding="utf-8"))
        cls = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == cls_name
        )
        fn = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "reduce_local_argmax"
        )
        body_src = ast.unparse(fn)
        assert "out_tokens[:, 1].fill_(-1)" in body_src, (
            f"[SM120-TOP2] {cls_name}.reduce_local_argmax must clear out_tokens[:, 1] to -1 | "
            "Prevents fake cross-rank or stale runner-up tokens | "
            "Fix: add `out_tokens[:, 1].fill_(-1)` after reduction"
        )
        assert "out_logprob_bits[:, 1].zero_()" in body_src, (
            f"[SM120-TOP2] {cls_name}.reduce_local_argmax must zero out_logprob_bits[:, 1] | "
            "Prevents stale runner-up logit bits | "
            "Fix: add `out_logprob_bits[:, 1].zero_()` after reduction"
        )


def test_qwen35_dense_graph_sampling_requires_fresh_logits() -> None:
    src = WORKER_PKG / "models" / "qwen35_dense_sm120.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    launch = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "launch")
    graph = next(
        n for n in ast.walk(launch)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "use_graph"
    )
    calls = [n for n in ast.walk(graph) if isinstance(n, ast.Call)]
    message = (
        "[XEngine-SM120-Logits-01] graph sampling needs current full logits "
        "| Exact12 Top-2 replay can leave the TP logits buffer untouched "
        "| Fix: project normed_buf with return_local_logits=True and skip_argmax=True."
    )
    assert not any(
        isinstance(n, ast.Attribute) and n.attr == "local_logits_buf" for n in ast.walk(graph)
    ), message
    assert any(
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "_sample_rows_into_argmax"
        and ast.unparse(call.args[0]) == "self.normed_buf"
        and {"return_local_logits", "skip_argmax"} <= {
            kw.arg for kw in call.keywords if isinstance(kw.value, ast.Constant) and kw.value.value is True
        }
        for call in calls
    ), message
