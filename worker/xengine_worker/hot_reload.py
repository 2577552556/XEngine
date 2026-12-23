# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Weight-resident in-place Python worker hot-reload (`StepOpcode::ReloadForward`).

Allows an external optimizer (such as Evolith) to evaluate edits to Python
model runners and kernel modules without unloading 70–510 GiB of HBM weights
or paying cold process / NCCL / HCCL startup costs:

- AST incremental compilation executes only definitions that actually changed,
  preventing duplicate top-level registrations or side effects.
- Module functions, class methods, and Triton `JITFunction` objects are rebound
  in place together with all `from xengine_worker... import sym` aliases across
  `sys.modules`.
- Rebound pure-Python callables are optionally wrapped with lightweight call
  counters during correctness screening so zero-call edits (`dead_symbols`) are
  flagged immediately, then unwrapped (`disable_counters`) before benchmarking.
- Every `apply` records exact closure restorers for deterministic `rollback`,
  and multi-rank deployments coordinate via `torch.distributed` consensus so
  a failure on any rank rolls back all ranks atomically.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
import enum
import functools
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

ALLOWED_MODULE_PREFIX = "xengine_worker."
FORBIDDEN_HOT_MODULES: frozenset[str] = frozenset(
    {
        "xengine_worker.hot_reload",
        "xengine_worker.runtime_loop",
        "xengine_worker.shm_bridge",
        "xengine_worker.cli",
    }
)

OUT_OF_GRAPH_MODULE_PREFIXES: tuple[str, ...] = (
    "xengine_worker.multimodal.",
    "xengine_worker.sampler",
    "xengine_worker.exec_audit",
    "xengine_worker.capabilities",
)

INIT_ONLY_METHOD_NAMES: frozenset[str] = frozenset(
    {
        "__init__",
        "__new__",
        "__init_subclass__",
        "__post_init__",
        "load_weights",
        "create_weights",
        "weight_loader",
        "close",
    }
)

FATAL_DEVICE_ERROR_TOKENS: tuple[str, ...] = (
    "device-side assert",
    "illegal memory access",
    "cuda error",
    "acl error",
    "npu error",
    "use_count > 0",
)

TIER_HOT_FAST = "hot_fast"
TIER_HOT_GRAPH = "hot_graph"
TIER_COLD_RESTART = "cold_restart"


class ColdReloadRequiredError(RuntimeError):
    """Raised before mutating worker state when an edit requires cold restart."""


@dataclass(frozen=True)
class SourceDiffClassification:
    tier: str
    recapture_graphs: bool
    changed_symbols: tuple[str, ...]
    cold_reasons: tuple[str, ...]


def _is_benign_header_stmt(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import | ast.ImportFrom | ast.Pass):
        return True
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return True
    if isinstance(node, ast.Try | ast.If):
        sub: list[ast.stmt] = list(node.body) + list(node.orelse)
        if isinstance(node, ast.Try):
            sub.extend(stmt for handler in node.handlers for stmt in handler.body)
            sub.extend(node.finalbody)
        return all(
            isinstance(
                stmt,
                ast.Import | ast.ImportFrom | ast.Assign | ast.AnnAssign | ast.Pass,
            )
            for stmt in sub
        )
    return False


def _stmt_identity(node: ast.stmt) -> tuple[Any, ...]:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return ("definition", node.name)
    if isinstance(node, ast.Assign):
        return ("assignment", tuple(ast.dump(t, include_attributes=False) for t in node.targets))
    if isinstance(node, ast.AnnAssign):
        return ("assignment", (ast.dump(node.target, include_attributes=False),))
    return ("statement", ast.dump(node, include_attributes=False))


def _class_base_signature(cls_node: ast.ClassDef) -> tuple[str, ...]:
    return tuple(ast.dump(base, include_attributes=False) for base in cls_node.bases) + tuple(
        ast.dump(kw, include_attributes=False) for kw in cls_node.keywords
    )


def _changed_class_members(
    old_cls: ast.ClassDef,
    new_cls: ast.ClassDef,
) -> tuple[list[str], list[str]]:
    changed_members: list[str] = []
    cold_reasons: list[str] = []
    if _class_base_signature(old_cls) != _class_base_signature(new_cls):
        cold_reasons.append(f"class `{new_cls.name}` bases/keywords changed")
        return changed_members, cold_reasons

    old_map = {
        _stmt_identity(stmt): (stmt, ast.dump(stmt, include_attributes=False))
        for stmt in old_cls.body
    }
    new_ids = {_stmt_identity(stmt) for stmt in new_cls.body}
    for key, (orig_stmt, _) in old_map.items():
        if key not in new_ids and not _is_benign_header_stmt(orig_stmt):
            cold_reasons.append(
                f"class `{new_cls.name}` deleted member `{key[1]}`"
            )

    for stmt in new_cls.body:
        key = _stmt_identity(stmt)
        prev = old_map.get(key)
        dumped = ast.dump(stmt, include_attributes=False)
        if prev is not None and prev[1] == dumped:
            continue
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            if stmt.name in INIT_ONLY_METHOD_NAMES:
                cold_reasons.append(
                    f"init-only method `{new_cls.name}.{stmt.name}` requires cold restart"
                )
            else:
                changed_members.append(f"{new_cls.name}.{stmt.name}")
        elif isinstance(stmt, ast.Assign | ast.AnnAssign):
            changed_members.append(f"{new_cls.name}.{key[1]}")
        elif not _is_benign_header_stmt(stmt):
            cold_reasons.append(
                f"imperative class body statement changed in `{new_cls.name}`"
            )
    return changed_members, cold_reasons


def validate_module_name(module_name: str) -> str:
    clean = module_name.strip()
    if not clean.startswith(ALLOWED_MODULE_PREFIX):
        raise ColdReloadRequiredError(
            f"hot reload only permits `{ALLOWED_MODULE_PREFIX}*` modules, got `{clean}`"
        )
    if clean.split(".")[:2] == ["xengine_worker", "kernels_sm120"]:
        raise ColdReloadRequiredError(
            f"`{clean}` is a source projection. Rebuild EvoKernels and cold restart "
            "the worker to update evokernels.sm120."
        )
    if clean in FORBIDDEN_HOT_MODULES:
        raise ColdReloadRequiredError(
            f"core control-plane module `{clean}` cannot be hot-reloaded"
        )
    parts = clean.split(".")
    if any(not part or not part.isidentifier() for part in parts):
        raise ColdReloadRequiredError(f"invalid module name `{clean}`")
    return clean


def classify_python_source_diff(
    module_name: str,
    original_source: str,
    new_source: str,
) -> SourceDiffClassification:
    """Classify a single Python module diff into `hot_fast`, `hot_graph`, or `cold_restart`."""
    try:
        clean_mod = validate_module_name(module_name)
    except ColdReloadRequiredError as exc:
        return SourceDiffClassification(
            tier=TIER_COLD_RESTART,
            recapture_graphs=False,
            changed_symbols=(),
            cold_reasons=(str(exc),),
        )

    try:
        before = ast.parse(original_source)
        after = ast.parse(new_source)
    except SyntaxError as exc:
        return SourceDiffClassification(
            tier=TIER_COLD_RESTART,
            recapture_graphs=False,
            changed_symbols=(),
            cold_reasons=(f"{clean_mod}: SyntaxError ({exc.msg} at line {exc.lineno})",),
        )

    old_map = {
        _stmt_identity(stmt): (stmt, ast.dump(stmt, include_attributes=False))
        for stmt in before.body
    }
    new_ids = {_stmt_identity(stmt) for stmt in after.body}

    cold_reasons: list[str] = []
    changed_symbols: list[str] = []
    for key, (orig_stmt, _) in old_map.items():
        if key not in new_ids and not _is_benign_header_stmt(orig_stmt):
            cold_reasons.append(f"{clean_mod}: deleted top-level `{key[1]}`")

    for stmt in after.body:
        key = _stmt_identity(stmt)
        prev = old_map.get(key)
        dumped = ast.dump(stmt, include_attributes=False)
        if prev is not None and prev[1] == dumped:
            continue
        if isinstance(stmt, ast.ClassDef):
            if prev is not None and isinstance(prev[0], ast.ClassDef):
                members, cls_cold = _changed_class_members(prev[0], stmt)
                cold_reasons.extend(f"{clean_mod}: {r}" for r in cls_cold)
                changed_symbols.extend(members)
            else:
                changed_symbols.append(stmt.name)
        elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            if stmt.name in INIT_ONLY_METHOD_NAMES:
                cold_reasons.append(f"{clean_mod}: init-only function `{stmt.name}` changed")
            else:
                changed_symbols.append(stmt.name)
        elif isinstance(stmt, ast.Import | ast.ImportFrom | ast.Assign | ast.AnnAssign):
            if isinstance(stmt, ast.Assign | ast.AnnAssign):
                changed_symbols.append(str(key[1]))
        elif not _is_benign_header_stmt(stmt):
            cold_reasons.append(f"{clean_mod}: top-level executable statement changed")

    if cold_reasons:
        return SourceDiffClassification(
            tier=TIER_COLD_RESTART,
            recapture_graphs=False,
            changed_symbols=tuple(changed_symbols),
            cold_reasons=tuple(cold_reasons),
        )

    is_out_of_graph = any(
        clean_mod == prefix or clean_mod.startswith(prefix)
        for prefix in OUT_OF_GRAPH_MODULE_PREFIXES
    )
    if is_out_of_graph:
        return SourceDiffClassification(
            tier=TIER_HOT_FAST,
            recapture_graphs=False,
            changed_symbols=tuple(changed_symbols),
            cold_reasons=(),
        )
    return SourceDiffClassification(
        tier=TIER_HOT_GRAPH,
        recapture_graphs=True,
        changed_symbols=tuple(changed_symbols),
        cold_reasons=(),
    )


def compile_changed_definitions(
    module_name: str,
    original_source: str,
    new_source: str,
    filename: str,
) -> tuple[Any, list[str]]:
    """Compile only changed top-level AST nodes without replaying module init."""
    cls = classify_python_source_diff(module_name, original_source, new_source)
    if cls.tier == TIER_COLD_RESTART:
        raise ColdReloadRequiredError("; ".join(cls.cold_reasons))

    before = ast.parse(original_source)
    after = ast.parse(new_source)
    old_dumped = {
        _stmt_identity(stmt): ast.dump(stmt, include_attributes=False)
        for stmt in before.body
    }
    changed_nodes: list[ast.stmt] = []
    for stmt in after.body:
        key = _stmt_identity(stmt)
        dumped = ast.dump(stmt, include_attributes=False)
        if old_dumped.get(key) == dumped:
            continue
        changed_nodes.append(stmt)

    mod_ast = ast.Module(body=changed_nodes, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    return compile(mod_ast, filename, "exec"), list(cls.changed_symbols)


def _is_fatal_device_error(exc: BaseException) -> bool:
    low = str(exc).lower()
    return any(tok in low for tok in FATAL_DEVICE_ERROR_TOKENS)


def _is_rebindable_callable(val: Any) -> bool:
    return callable(val) or hasattr(val, "run")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@dataclass
class _ActiveHotPatch:
    restorers: list[Callable[[], None]]
    counted_bindings: list[tuple[Any, str, Any]]
    rebound_symbols: list[str]
    graph_recaptured: bool
    graph_stages: list[str]
    counters_active: bool


class HotReloadManager:
    """In-place worker code hot-reload manager with call-count instrumentation & rollback."""

    def __init__(self) -> None:
        self._active: _ActiveHotPatch | None = None
        self._call_counts: dict[str, int] = {}
        self._dirty: bool = False
        self._apply_generation: int = 0

    def _wrap_with_counter(self, fn: Any, sym_key: str) -> Any:
        if not inspect.isfunction(fn) or getattr(fn, "_xengine_hot_counted", False):
            return fn
        counts = self._call_counts
        counts[sym_key] = 0

        @functools.wraps(fn)
        def _counted(*args: Any, **kwargs: Any) -> Any:
            counts[sym_key] = counts.get(sym_key, 0) + 1
            return fn(*args, **kwargs)

        _counted._xengine_hot_counted = True
        return _counted

    def _run_restorers(self, restorers: list[Callable[[], None]]) -> None:
        for restore in reversed(restorers):
            restore()

    def _disable_active_counters(self) -> int:
        if self._active is None or not self._active.counters_active:
            return 0
        unwrapped = 0
        for container, attr_name, raw_val in self._active.counted_bindings:
            if isinstance(container, dict):
                if container.get(attr_name) is not raw_val:
                    container[attr_name] = raw_val
                    unwrapped += 1
            else:
                if getattr(container, attr_name, None) is not raw_val:
                    setattr(container, attr_name, raw_val)
                    unwrapped += 1
        self._active.counters_active = False
        return unwrapped

    def _gather_call_counts(self, rank: int, world_size: int) -> dict[str, int]:
        local = dict(self._call_counts)
        if world_size <= 1:
            return local
        try:
            import torch.distributed as dist

            if not dist.is_initialized():
                return local
            gathered: list[dict[str, int] | None] = [None] * world_size
            dist.all_gather_object(gathered, local)
            merged: dict[str, int] = {}
            for part in gathered:
                if not isinstance(part, dict):
                    continue
                for key, val in part.items():
                    merged[key] = max(merged.get(key, 0), int(val))
            return merged
        except Exception:
            return local

    def _consensus_ok(self, local_ok: bool, local_err: str, world_size: int) -> tuple[bool, str]:
        if world_size <= 1:
            return local_ok, local_err
        try:
            import torch.distributed as dist

            if not dist.is_initialized():
                return local_ok, local_err
            gathered: list[tuple[bool, str] | None] = [None] * world_size
            dist.all_gather_object(gathered, (local_ok, local_err))
            for item in gathered:
                if item is not None and not item[0]:
                    return False, item[1] or "remote rank hot-reload failure"
            return True, ""
        except Exception as exc:
            return False, f"distributed consensus failed: {exc}"

    def _rebind_module(
        self,
        mod_entry: dict[str, Any],
        *,
        wrap_counters: bool,
        restorers: list[Callable[[], None]],
        counted_bindings: list[tuple[Any, str, Any]],
        rebound_symbols: list[str],
    ) -> None:
        mod_name = validate_module_name(str(mod_entry["module_name"]))
        new_source = str(mod_entry["new_source"])
        mod = sys.modules.get(mod_name)
        if mod is None:
            mod = importlib.import_module(mod_name)
        file_path = getattr(mod, "__file__", None) or mod_name
        original_source = mod_entry.get("original_source")
        if original_source is None and isinstance(file_path, str) and Path(file_path).is_file():
            original_source = Path(file_path).read_text(encoding="utf-8")

        changed_set: set[str] | None = None
        if original_source is not None:
            code_obj, changed_syms = compile_changed_definitions(
                mod_name, str(original_source), new_source, str(file_path)
            )
            changed_set = set(changed_syms)
        else:
            code_obj = compile(new_source, str(file_path), "exec")

        old_mod_dict = dict(mod.__dict__)
        try:
            # Execute in `mod.__dict__` directly so all newly compiled functions, methods,
            # closures, and decorated wrappers (`@torch.inference_mode`, etc.) bind their
            # `__globals__` to the live module dict rather than a stale copy.
            exec(code_obj, mod.__dict__)
        except Exception:
            mod.__dict__.clear()
            mod.__dict__.update(old_mod_dict)
            raise

        new_entries = list(mod.__dict__.items())
        mod_short = mod_name.rsplit(".", 1)[-1]
        for name, new_val in new_entries:
            if name.startswith("__") and name.endswith("__"):
                continue
            old_val = old_mod_dict.get(name, inspect.Parameter.empty)
            if old_val is new_val:
                continue

            if inspect.isclass(old_val) and inspect.isclass(new_val):
                # Keep the existing class object identity so live instances & `isinstance`
                # checks stay valid, while patching updated methods onto `old_val`.
                mod.__dict__[name] = old_val
                if issubclass(old_val, enum.Enum):
                    continue
                for attr_k, attr_v in new_val.__dict__.items():
                    if attr_k in (
                        "__dict__",
                        "__weakref__",
                        "__doc__",
                        "__module__",
                        "__annotations__",
                        "__slots__",
                    ):
                        continue
                    if changed_set is not None and f"{name}.{attr_k}" not in changed_set:
                        continue
                    had_attr = attr_k in old_val.__dict__
                    prev_attr = old_val.__dict__.get(attr_k)
                    if prev_attr is attr_v:
                        continue
                    sym_tag = f"{mod_short}:{name}.{attr_k}"
                    bound_attr = (
                        self._wrap_with_counter(attr_v, sym_tag) if wrap_counters else attr_v
                    )
                    try:
                        setattr(old_val, attr_k, bound_attr)
                    except (AttributeError, TypeError):
                        continue
                    rebound_symbols.append(sym_tag)
                    if bound_attr is not attr_v:
                        counted_bindings.append((old_val, attr_k, attr_v))

                    def _restore_cls(
                        cls_obj: Any = old_val,
                        key: str = attr_k,
                        existed: bool = had_attr,
                        prev: Any = prev_attr,
                    ) -> None:
                        if existed:
                            setattr(cls_obj, key, prev)
                        else:
                            try:
                                delattr(cls_obj, key)
                            except AttributeError:
                                pass

                    restorers.append(_restore_cls)
                continue

            sym_tag = f"{mod_short}:{name}"
            bound_val = self._wrap_with_counter(new_val, sym_tag) if wrap_counters else new_val
            mod.__dict__[name] = bound_val
            rebound_symbols.append(sym_tag)
            if bound_val is not new_val:
                counted_bindings.append((mod.__dict__, name, new_val))

            def _restore_mod(
                target_mod: Any = mod,
                key: str = name,
                prev: Any = old_val,
            ) -> None:
                if prev is inspect.Parameter.empty:
                    target_mod.__dict__.pop(key, None)
                else:
                    target_mod.__dict__[key] = prev

            restorers.append(_restore_mod)

            if old_val is not inspect.Parameter.empty and _is_rebindable_callable(old_val):
                for sm_name, sm_obj in list(sys.modules.items()):
                    if (
                        sm_obj is None
                        or sm_obj is mod
                        or not sm_name.startswith(ALLOWED_MODULE_PREFIX)
                    ):
                        continue
                    sm_dict = getattr(sm_obj, "__dict__", None)
                    if isinstance(sm_dict, dict) and sm_dict.get(name) is old_val:
                        sm_dict[name] = bound_val
                        if bound_val is not new_val:
                            counted_bindings.append((sm_dict, name, new_val))

                        def _restore_alias(
                            target_dict: dict[str, Any] = sm_dict,
                            key: str = name,
                            prev: Any = old_val,
                        ) -> None:
                            target_dict[key] = prev

                        restorers.append(_restore_alias)

    def handle_command(
        self,
        cmd: dict[str, Any],
        *,
        runner: Any,
        rank: int = 0,
        world_size: int = 1,
    ) -> dict[str, Any]:
        action = str(cmd.get("action") or "ping").strip().lower()
        t0 = time.perf_counter()

        if action == "ping":
            counts = self._gather_call_counts(rank, world_size)
            rebound = list(self._active.rebound_symbols) if self._active is not None else []
            return {
                "ok": not self._dirty,
                "action": "ping",
                "dirty": self._dirty,
                "generation": self._apply_generation,
                "runner_class": type(runner).__name__,
                "supports_graph_recapture": callable(getattr(runner, "recapture_graphs", None)),
                "has_active_patch": self._active is not None,
                "rebound_symbols": rebound,
                "call_counts": counts,
                "counters_active": bool(self._active and self._active.counters_active),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if action == "stats":
            counts = self._gather_call_counts(rank, world_size)
            rebound = list(self._active.rebound_symbols) if self._active is not None else []
            dead = [sym for sym in rebound if sym in counts and counts[sym] == 0]
            return {
                "ok": not self._dirty,
                "action": "stats",
                "dirty": self._dirty,
                "generation": self._apply_generation,
                "rebound_symbols": rebound,
                "call_counts": counts,
                "dead_symbols": dead,
                "counters_active": bool(self._active and self._active.counters_active),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if action == "disable_counters":
            unwrapped = self._disable_active_counters()
            counts = self._gather_call_counts(rank, world_size)
            return {
                "ok": not self._dirty,
                "action": "disable_counters",
                "dirty": self._dirty,
                "unwrapped_bindings": unwrapped,
                "call_counts": counts,
                "counters_active": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if action == "rollback":
            if self._active is None:
                return {
                    "ok": not self._dirty,
                    "action": "rollback",
                    "dirty": self._dirty,
                    "cold_reload_required": self._dirty,
                    "rolled_back": False,
                    "graph_stages": [],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            active = self._active
            self._active = None
            self._call_counts.clear()
            self._run_restorers(active.restorers)
            # Never allow explicit `recapture_graphs=False` to skip restoring baseline graphs
            # when the rolled-back patch had captured static graphs.
            need_recapture = bool(cmd.get("recapture_graphs", False)) or active.graph_recaptured
            stages: list[str] = []
            local_ok = True
            local_err = ""
            if need_recapture:
                recap_fn = getattr(runner, "recapture_graphs", None)
                if callable(recap_fn):
                    try:
                        stages = list(recap_fn())
                    except Exception as exc:
                        local_ok = False
                        local_err = f"rollback graph recapture failed: {exc}"
                        if _is_fatal_device_error(exc):
                            self._dirty = True
                elif active.graph_recaptured:
                    local_ok = False
                    local_err = (
                        "rollback requires graph recapture to restore baseline graphs, "
                        "but runner lacks recapture_graphs"
                    )
                    self._dirty = True
            all_ok, err_msg = self._consensus_ok(local_ok, local_err, world_size)
            if not all_ok:
                self._dirty = True
            clean_rollback = all_ok and not self._dirty
            return {
                "ok": clean_rollback,
                "action": "rollback",
                "dirty": self._dirty,
                "cold_reload_required": self._dirty,
                "rolled_back": clean_rollback,
                "graph_stages": stages,
                "error": err_msg or None,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if action != "apply":
            return {
                "ok": False,
                "action": action,
                "dirty": self._dirty,
                "error": (
                    f"unsupported hot-reload action `{action}` "
                    "(expected ping, apply, stats, disable_counters, or rollback)"
                ),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if self._dirty:
            return {
                "ok": False,
                "action": "apply",
                "dirty": True,
                "cold_reload_required": True,
                "error": "worker hot-reload state is dirty; cold restart required",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        modules_payload = list(cmd.get("modules") or [])
        if not modules_payload:
            return {
                "ok": False,
                "action": "apply",
                "dirty": self._dirty,
                "error": "`apply` requires a non-empty `modules` list",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        try:
            for entry in modules_payload:
                if not isinstance(entry, dict) or not isinstance(entry.get("new_source"), str):
                    raise ValueError("each module entry requires a source string")
                validate_module_name(str(entry.get("module_name", "")))
        except (ColdReloadRequiredError, ValueError) as exc:
            return {
                "ok": False,
                "action": "apply",
                "dirty": self._dirty,
                "cold_reload_required": isinstance(exc, ColdReloadRequiredError),
                "rebound_symbols": [],
                "graph_stages": [],
                "error": str(exc),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Roll back any prior un-committed hot patch cleanly before applying a new candidate.
        prior = self._active
        prior_had_graphs = bool(prior and prior.graph_recaptured)
        if prior is not None:
            self._active = None
            self._run_restorers(prior.restorers)

        self._call_counts.clear()
        importlib.invalidate_caches()
        wrap_counters = bool(cmd.get("wrap_counters", True))
        want_recapture = bool(cmd.get("recapture_graphs", True))
        recap_fn = getattr(runner, "recapture_graphs", None)
        restorers: list[Callable[[], None]] = []
        counted_bindings: list[tuple[Any, str, Any]] = []
        rebound_symbols: list[str] = []
        graph_stages: list[str] = []
        cold_required = False
        rebind_ok = True
        rebind_err = ""
        graph_recapture_ms = 0.0

        def _restore_and_recapture_baseline(
            *,
            need_graph_restore: bool,
            base_err: str,
        ) -> dict[str, Any]:
            nonlocal cold_required
            self._run_restorers(restorers)
            self._call_counts.clear()
            err_msg = base_err
            rolled_back = True
            if need_graph_restore:
                can_recover, recover_err = self._consensus_ok(
                    not self._dirty,
                    "fatal device error blocks rollback graph recapture",
                    world_size,
                )
                if not can_recover:
                    self._dirty = True
                    cold_required = True
                    rolled_back = False
                    if recover_err and recover_err not in err_msg:
                        err_msg = f"{err_msg}; {recover_err}" if err_msg else recover_err
                elif not callable(recap_fn):
                    self._dirty = True
                    cold_required = True
                    rolled_back = False
                    rb_note = "runner lacks recapture_graphs to restore baseline graphs"
                    err_msg = f"{err_msg}; {rb_note}" if err_msg else rb_note
                else:
                    rb_ok = True
                    rb_err = ""
                    try:
                        recap_fn()
                    except Exception as rb_exc:
                        rb_ok = False
                        rb_err = f"rollback graph recapture failed: {type(rb_exc).__name__}: {rb_exc}"
                        if _is_fatal_device_error(rb_exc):
                            self._dirty = True
                    all_rb_ok, consensus_rb_err = self._consensus_ok(rb_ok, rb_err, world_size)
                    if not all_rb_ok:
                        self._dirty = True
                        cold_required = True
                        rolled_back = False
                        detail = consensus_rb_err or rb_err
                        if detail:
                            err_msg = f"{err_msg}; {detail}" if err_msg else detail
            elif self._dirty:
                cold_required = True
                rolled_back = False

            return {
                "ok": False,
                "action": "apply",
                "dirty": self._dirty,
                "cold_reload_required": cold_required or self._dirty,
                "rolled_back": rolled_back,
                "rebound_symbols": [],
                "graph_stages": [],
                "error": err_msg,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Phase 1: Rebind Python symbols across all ranks BEFORE touching static graphs so a
        # rebind error on one rank never deadlocks sibling ranks inside collective graph capture.
        try:
            for entry in modules_payload:
                self._rebind_module(
                    entry,
                    wrap_counters=wrap_counters,
                    restorers=restorers,
                    counted_bindings=counted_bindings,
                    rebound_symbols=rebound_symbols,
                )
        except ColdReloadRequiredError as exc:
            cold_required = True
            rebind_ok = False
            rebind_err = str(exc)
        except Exception as exc:
            rebind_ok = False
            rebind_err = f"{type(exc).__name__}: {exc}"
            if _is_fatal_device_error(exc):
                self._dirty = True

        all_rebind_ok, consensus_rebind_err = self._consensus_ok(rebind_ok, rebind_err, world_size)
        if not all_rebind_ok:
            return _restore_and_recapture_baseline(
                need_graph_restore=prior_had_graphs,
                base_err=consensus_rebind_err or rebind_err,
            )

        # Phase 2: All ranks agree on symbol rebinding; recapture static CUDA/NPU graphs in lockstep.
        # Replacing a prior patch that had captured static graphs MUST recapture even if the caller
        # passed `recapture_graphs=False`, otherwise the prior patch's graphs remain active.
        need_recapture = want_recapture or prior_had_graphs
        recap_attempted = need_recapture and callable(recap_fn)
        recap_ok = True
        recap_err = ""
        if recap_attempted:
            try:
                t_recap = time.perf_counter()
                graph_stages = list(recap_fn())
                graph_recapture_ms = round((time.perf_counter() - t_recap) * 1000.0, 2)
            except ColdReloadRequiredError as exc:
                cold_required = True
                recap_ok = False
                recap_err = str(exc)
            except Exception as exc:
                recap_ok = False
                recap_err = f"{type(exc).__name__}: {exc}"
                if _is_fatal_device_error(exc):
                    self._dirty = True
        elif prior_had_graphs:
            recap_ok = False
            recap_err = (
                "replacing a graph-captured patch requires graph recapture, "
                "but runner lacks recapture_graphs"
            )
            self._dirty = True

        all_recap_ok, consensus_recap_err = self._consensus_ok(recap_ok, recap_err, world_size)
        if not all_recap_ok:
            return _restore_and_recapture_baseline(
                need_graph_restore=recap_attempted or prior_had_graphs,
                base_err=consensus_recap_err or recap_err,
            )

        self._apply_generation += 1
        self._active = _ActiveHotPatch(
            restorers=restorers,
            counted_bindings=counted_bindings,
            rebound_symbols=rebound_symbols,
            graph_recaptured=bool(graph_stages),
            graph_stages=graph_stages,
            counters_active=wrap_counters and bool(counted_bindings),
        )
        counts = self._gather_call_counts(rank, world_size)
        return {
            "ok": True,
            "action": "apply",
            "dirty": False,
            "generation": self._apply_generation,
            "rebound_symbols": rebound_symbols,
            "graph_recaptured": bool(graph_stages),
            "graph_stages": graph_stages,
            "graph_recapture_ms": graph_recapture_ms,
            "call_counts": counts,
            "counters_active": self._active.counters_active,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def execute_manifest(
        self,
        manifest_path: str,
        *,
        runner: Any,
        rank: int = 0,
        world_size: int = 1,
    ) -> int:
        """Read a staged JSON manifest, execute it on all ranks, and write rank-0 status."""
        t0 = time.perf_counter()
        raw = Path(manifest_path).read_text(encoding="utf-8")
        cmd = json.loads(raw)
        if not isinstance(cmd, dict):
            result: dict[str, Any] = {
                "ok": False,
                "error": "hot-reload manifest must be a JSON object",
            }
            status_path = ""
        else:
            status_path = str(cmd.get("status_path") or "").strip()
            result = self.handle_command(cmd, runner=runner, rank=rank, world_size=world_size)
        if rank == 0 and status_path:
            _atomic_write_json(Path(status_path), result)
        return max(1, int((time.perf_counter() - t0) * 1_000_000.0))
