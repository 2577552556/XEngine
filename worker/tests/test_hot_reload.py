# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU unit tests for weight-resident worker hot-reload (`hot_reload.py`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import types
import unittest
import unittest.mock

from xengine_worker.hot_reload import (
    TIER_COLD_RESTART,
    TIER_HOT_FAST,
    TIER_HOT_GRAPH,
    HotReloadManager,
    classify_python_source_diff,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"


class _FakeRunner:
    def __init__(self, *, fail_recapture: Exception | None = None) -> None:
        self.recapture_calls = 0
        self.fail_recapture = fail_recapture
        self.on_recapture = None

    def recapture_graphs(self) -> list[str]:
        self.recapture_calls += 1
        if self.fail_recapture is not None:
            raise self.fail_recapture
        if callable(self.on_recapture):
            self.on_recapture()
        return ["decode", "verify"]


class HotReloadClassificationTests(unittest.TestCase):
    def test_classifies_out_of_graph_and_in_graph_edits(self) -> None:
        orig = "def scale(x):\n    return x * 2\n"
        edited = "def scale(x):\n    return x * 3\n"
        fast = classify_python_source_diff("xengine_worker.sampler", orig, edited)
        self.assertEqual(fast.tier, TIER_HOT_FAST)
        self.assertFalse(fast.recapture_graphs)
        self.assertEqual(fast.changed_symbols, ("scale",))

        graph = classify_python_source_diff("xengine_worker.models.qwen4_sm120", orig, edited)
        self.assertEqual(graph.tier, TIER_HOT_GRAPH)
        self.assertTrue(graph.recapture_graphs)
        self.assertEqual(graph.changed_symbols, ("scale",))

    def test_rejects_cold_only_changes(self) -> None:
        orig = "class Foo:\n    def __init__(self):\n        self.x = 1\n    def run(self):\n        return self.x\n"
        init_edit = "class Foo:\n    def __init__(self):\n        self.x = 2\n    def run(self):\n        return self.x\n"
        res = classify_python_source_diff("xengine_worker.models.qwen4_sm120", orig, init_edit)
        self.assertEqual(res.tier, TIER_COLD_RESTART)
        self.assertTrue(any("__init__" in r for r in res.cold_reasons))

        deleted = "class Foo:\n    def __init__(self):\n        self.x = 1\n"
        res_del = classify_python_source_diff("xengine_worker.models.qwen4_sm120", orig, deleted)
        self.assertEqual(res_del.tier, TIER_COLD_RESTART)

        forbidden = classify_python_source_diff("xengine_worker.hot_reload", orig, orig)
        self.assertEqual(forbidden.tier, TIER_COLD_RESTART)

        outside = classify_python_source_diff("os.path", orig, orig)
        self.assertEqual(outside.tier, TIER_COLD_RESTART)

        bad_syntax = classify_python_source_diff("xengine_worker.sampler", orig, "def broken(:\n")
        self.assertEqual(bad_syntax.tier, TIER_COLD_RESTART)


class HotReloadManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._registered: list[str] = []

    def tearDown(self) -> None:
        for name in self._registered:
            sys.modules.pop(name, None)

    def _register_module(self, name: str, source: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__file__ = f"<{name}>"
        exec(compile(source, mod.__file__, "exec"), mod.__dict__)
        sys.modules[name] = mod
        self._registered.append(name)
        return mod

    def test_sm120_projection_requires_cold_restart_even_for_direct_apply(self) -> None:
        original = "def tile(): return 256\n"
        edited = "def tile(): return 257\n"
        for suffix in ("", ".primitives.tile"):
            name = "xengine_worker.kernels_sm120" + suffix
            self.assertEqual(
                classify_python_source_diff(name, original, edited).tier, TIER_COLD_RESTART
            )
            module = self._register_module(name, original)
            runner = _FakeRunner()
            result = HotReloadManager().handle_command(
                {
                    "action": "apply",
                    "modules": [{"module_name": name, "new_source": edited}],
                    "recapture_graphs": True,
                },
                runner=runner,
            )
            self.assertFalse(result["ok"])
            self.assertTrue(result["cold_reload_required"])
            self.assertIn("evokernels.sm120", result["error"])
            self.assertEqual(module.tile(), 256)
            self.assertEqual(runner.recapture_calls, 0)

    def test_rejected_batch_preserves_active_patch_and_graphs(self) -> None:
        name = "xengine_worker._test_active"
        module = self._register_module(name, "def tile(): return 256\n")
        runner = _FakeRunner()
        manager = HotReloadManager()

        def apply(*names: str) -> dict:
            return manager.handle_command(
                {
                    "action": "apply",
                    "modules": [
                        {"module_name": n, "new_source": "def tile(): return 257\n"}
                        for n in names
                    ],
                },
                runner=runner,
            )

        self.assertTrue(apply(name)["ok"])
        active = module.tile
        rejected = apply(name, "xengine_worker.kernels_sm120.primitives.tile")
        self.assertFalse(rejected["ok"])
        self.assertTrue(rejected["cold_reload_required"])
        self.assertIs(module.tile, active)
        self.assertEqual(module.tile(), 257)
        self.assertEqual(runner.recapture_calls, 1)
        self.assertTrue(manager.handle_command({"action": "rollback"}, runner=runner)["ok"])
        self.assertEqual(module.tile(), 256)
        self.assertEqual(runner.recapture_calls, 2)

    def test_apply_counters_alias_rebind_disable_and_rollback(self) -> None:
        mod_a_name = "xengine_worker._test_hr_ops"
        mod_b_name = "xengine_worker._test_hr_caller"
        orig_a = (
            "INIT_COUNTER = 0\n"
            "INIT_COUNTER += 1\n"
            "def live_op(x):\n"
            "    return x + 1\n"
            "def dead_op(x):\n"
            "    return x + 10\n"
            "class RunnerHelper:\n"
            "    def compute(self, x):\n"
            "        return live_op(x)\n"
        )
        mod_a = self._register_module(mod_a_name, orig_a)
        mod_b = self._register_module(
            mod_b_name,
            f"from {mod_a_name} import live_op\n"
            "def call_via_alias(x):\n"
            "    return live_op(x)\n",
        )
        helper = mod_a.RunnerHelper()
        self.assertEqual(mod_a.INIT_COUNTER, 1)
        self.assertEqual(helper.compute(5), 6)
        self.assertEqual(mod_b.call_via_alias(5), 6)

        new_a = (
            "INIT_COUNTER = 0\n"
            "INIT_COUNTER += 1\n"
            "def live_op(x):\n"
            "    return x + 100\n"
            "def dead_op(x):\n"
            "    return x + 200\n"
            "class RunnerHelper:\n"
            "    def compute(self, x):\n"
            "        return live_op(x) * 2\n"
        )

        mgr = HotReloadManager()
        runner = _FakeRunner()
        runner.on_recapture = lambda: helper.compute(1)
        res = mgr.handle_command(
            {
                "action": "apply",
                "modules": [
                    {
                        "module_name": mod_a_name,
                        "original_source": orig_a,
                        "new_source": new_a,
                    }
                ],
                "recapture_graphs": True,
                "wrap_counters": True,
            },
            runner=runner,
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(runner.recapture_calls, 1)
        # Incremental AST compile must NOT replay untouched top-level `INIT_COUNTER += 1`.
        self.assertEqual(mod_a.INIT_COUNTER, 1)
        # Both direct class method and cross-module `from ... import live_op` alias updated.
        self.assertEqual(helper.compute(5), 210)
        self.assertEqual(mod_b.call_via_alias(5), 105)

        stats = mgr.handle_command({"action": "stats"}, runner=runner)
        self.assertTrue(stats["ok"])
        self.assertGreaterEqual(stats["call_counts"]["_test_hr_ops:live_op"], 3)
        self.assertGreaterEqual(stats["call_counts"]["_test_hr_ops:RunnerHelper.compute"], 2)
        self.assertIn("_test_hr_ops:dead_op", stats["dead_symbols"])

        # Unwrap counters before perf benchmarking while keeping collected counts intact.
        dis = mgr.handle_command({"action": "disable_counters"}, runner=runner)
        self.assertTrue(dis["ok"])
        self.assertFalse(dis["counters_active"])
        self.assertGreater(dis["unwrapped_bindings"], 0)
        self.assertFalse(getattr(mod_a.live_op, "_xengine_hot_counted", False))
        self.assertFalse(getattr(mod_b.live_op, "_xengine_hot_counted", False))
        self.assertEqual(helper.compute(5), 210)

        # Rollback restores original implementations and aliases cleanly.
        rb = mgr.handle_command({"action": "rollback"}, runner=runner)
        self.assertTrue(rb["ok"])
        self.assertTrue(rb["rolled_back"])
        self.assertEqual(runner.recapture_calls, 2)
        self.assertEqual(helper.compute(5), 6)
        self.assertEqual(mod_b.call_via_alias(5), 6)

    def test_failed_recapture_rolls_back_and_marks_dirty_on_device_fault(self) -> None:
        mod_name = "xengine_worker._test_hr_fail"
        orig = "def f(x):\n    return x + 1\n"
        edited = "def f(x):\n    return x + 99\n"
        mod = self._register_module(mod_name, orig)
        mgr = HotReloadManager()
        runner = _FakeRunner(fail_recapture=RuntimeError("CUDA error: illegal memory access"))

        res = mgr.handle_command(
            {
                "action": "apply",
                "modules": [
                    {
                        "module_name": mod_name,
                        "original_source": orig,
                        "new_source": edited,
                    }
                ],
                "recapture_graphs": True,
            },
            runner=runner,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res["dirty"])
        # Original function was restored atomically on failure.
        self.assertEqual(mod.f(1), 2)

        # Subsequent apply must be blocked as dirty until cold restart.
        res2 = mgr.handle_command(
            {
                "action": "apply",
                "modules": [
                    {
                        "module_name": mod_name,
                        "original_source": orig,
                        "new_source": edited,
                    }
                ],
            },
            runner=_FakeRunner(),
        )
        self.assertFalse(res2["ok"])
        self.assertTrue(res2["cold_reload_required"])

    def test_failed_nonfatal_recapture_restores_and_recaptures_baseline_graph(self) -> None:
        mod_name = "xengine_worker._test_hr_graph_rb"
        orig = "def compute():\n    return 1\n"
        cand = "def compute():\n    return 99\n"
        mod = self._register_module(mod_name, orig)

        class _StatefulGraphRunner:
            def __init__(self) -> None:
                self.simulated_graph = mod.compute()
                self.recapture_calls = 0

            def recapture_graphs(self) -> list[str]:
                self.recapture_calls += 1
                self.simulated_graph = mod.compute()
                if self.simulated_graph == 99:
                    raise RuntimeError("transient capture mismatch")
                return ["decode"]

        runner = _StatefulGraphRunner()
        mgr = HotReloadManager()
        res = mgr.handle_command(
            {
                "action": "apply",
                "modules": [
                    {
                        "module_name": mod_name,
                        "original_source": orig,
                        "new_source": cand,
                    }
                ],
                "recapture_graphs": True,
            },
            runner=runner,
        )
        self.assertFalse(res["ok"])
        self.assertFalse(res["dirty"])
        self.assertFalse(res["cold_reload_required"])
        self.assertTrue(res["rolled_back"])
        self.assertEqual(mod.compute(), 1)
        self.assertEqual(runner.simulated_graph, 1)
        self.assertEqual(runner.recapture_calls, 2)

    def test_failed_rollback_recapture_marks_dirty_and_requires_cold_reload(self) -> None:
        mod_name = "xengine_worker._test_hr_double_fail"
        orig = "def compute():\n    return 1\n"
        cand = "def compute():\n    return 99\n"
        mod = self._register_module(mod_name, orig)
        runner = _FakeRunner(fail_recapture=RuntimeError("graph pool corrupted"))
        mgr = HotReloadManager()

        res = mgr.handle_command(
            {
                "action": "apply",
                "modules": [
                    {
                        "module_name": mod_name,
                        "original_source": orig,
                        "new_source": cand,
                    }
                ],
                "recapture_graphs": True,
            },
            runner=runner,
        )
        self.assertFalse(res["ok"])
        self.assertTrue(res["dirty"])
        self.assertTrue(res["cold_reload_required"])
        self.assertFalse(res["rolled_back"])
        self.assertEqual(mod.compute(), 1)
        self.assertEqual(runner.recapture_calls, 2)

    def test_rebind_consensus_runs_before_recapture_preventing_multirank_deadlock(self) -> None:
        mod_name = "xengine_worker._test_hr_two_phase"
        orig = "def compute():\n    return 1\n"
        cand = "def compute():\n    return 2\n"
        mod = self._register_module(mod_name, orig)
        runner = _FakeRunner()
        mgr = HotReloadManager()

        # Simulate remote rank failing during Phase-1 rebind while local rank succeeded.
        with unittest.mock.patch.object(
            mgr, "_consensus_ok", return_value=(False, "remote rank rebind failed")
        ):
            res = mgr.handle_command(
                {
                    "action": "apply",
                    "modules": [
                        {
                            "module_name": mod_name,
                            "original_source": orig,
                            "new_source": cand,
                        }
                    ],
                    "recapture_graphs": True,
                },
                runner=runner,
                world_size=8,
            )
        self.assertFalse(res["ok"])
        self.assertFalse(res["dirty"])
        self.assertEqual(runner.recapture_calls, 0)
        self.assertEqual(mod.compute(), 1)

    def test_overwriting_active_patch_restores_baseline_graph_on_rebind_failure(self) -> None:
        mod_name = "xengine_worker._test_hr_overwrite_fail"
        orig = "def compute():\n    return 1\n"
        cand_a = "def compute():\n    return 50\n"
        cand_bad = "def compute(:\n    return 99\n"
        mod = self._register_module(mod_name, orig)

        class _TrackingRunner:
            def __init__(self) -> None:
                self.simulated_graph = mod.compute()
                self.recapture_calls = 0

            def recapture_graphs(self) -> list[str]:
                self.recapture_calls += 1
                self.simulated_graph = mod.compute()
                return ["decode"]

        runner = _TrackingRunner()
        mgr = HotReloadManager()
        res_a = mgr.handle_command(
            {
                "action": "apply",
                "modules": [
                    {
                        "module_name": mod_name,
                        "original_source": orig,
                        "new_source": cand_a,
                    }
                ],
                "recapture_graphs": True,
            },
            runner=runner,
        )
        self.assertTrue(res_a["ok"])
        self.assertEqual(runner.simulated_graph, 50)

        res_bad = mgr.handle_command(
            {
                "action": "apply",
                "modules": [
                    {
                        "module_name": mod_name,
                        "original_source": orig,
                        "new_source": cand_bad,
                    }
                ],
                "recapture_graphs": True,
            },
            runner=runner,
        )
        self.assertFalse(res_bad["ok"])
        self.assertFalse(res_bad["dirty"])
        self.assertTrue(res_bad["rolled_back"])
        self.assertEqual(mod.compute(), 1)
        self.assertEqual(runner.simulated_graph, 1)
        self.assertEqual(runner.recapture_calls, 2)

    def test_graph_captured_patch_forces_recapture_on_rollback_and_replacement_even_when_disabled(
        self,
    ) -> None:
        orig = "def f(x):\n    return x + 1\n"
        patch2 = "def f(x):\n    return x + 2\n"
        patch3 = "def f(x):\n    return x + 3\n"

        def _make_env(suffix: str):
            mod_name = f"xengine_worker._test_hr_force_recap_{suffix}"
            mod = self._register_module(mod_name, orig)

            class _GraphRunner:
                def __init__(self) -> None:
                    self.simulated_graph = mod.f(0)
                    self.recapture_calls = 0
                    self.fail_on_call: int | None = None

                def recapture_graphs(self) -> list[str]:
                    self.recapture_calls += 1
                    if self.fail_on_call is not None and self.recapture_calls >= self.fail_on_call:
                        raise RuntimeError("graph recapture failed")
                    self.simulated_graph = mod.f(0)
                    return ["decode"]

            runner = _GraphRunner()
            mgr = HotReloadManager()
            res = mgr.handle_command(
                {
                    "action": "apply",
                    "modules": [
                        {"module_name": mod_name, "original_source": orig, "new_source": patch2}
                    ],
                    "recapture_graphs": True,
                },
                runner=runner,
            )
            self.assertTrue(res["ok"])
            self.assertEqual(mod.f(0), 2)
            self.assertEqual(runner.simulated_graph, 2)
            return mod_name, mod, runner, mgr

        # 1. Control: default rollback restores both Python function and captured graph.
        _, mod_ctl, runner_ctl, mgr_ctl = _make_env("ctl")
        rb_ctl = mgr_ctl.handle_command({"action": "rollback"}, runner=runner_ctl)
        self.assertTrue(rb_ctl["ok"])
        self.assertTrue(rb_ctl["rolled_back"])
        self.assertFalse(rb_ctl["dirty"])
        self.assertEqual(mod_ctl.f(0), 1)
        self.assertEqual(runner_ctl.simulated_graph, 1)
        self.assertEqual(runner_ctl.recapture_calls, 2)

        # 2. Explicit `recapture_graphs=False` on rollback MUST still recapture baseline graphs.
        _, mod_rb, runner_rb, mgr_rb = _make_env("rb_false")
        rb_false = mgr_rb.handle_command(
            {"action": "rollback", "recapture_graphs": False}, runner=runner_rb
        )
        self.assertTrue(rb_false["ok"])
        self.assertTrue(rb_false["rolled_back"])
        self.assertFalse(rb_false["dirty"])
        self.assertEqual(mod_rb.f(0), 1)
        self.assertEqual(runner_rb.simulated_graph, 1)
        self.assertEqual(runner_rb.recapture_calls, 2)

        # 3. Replacement `apply` with `recapture_graphs=False` MUST still recapture graphs so
        #    patch2's graph never lingers behind patch3's Python bindings.
        name_rep, mod_rep, runner_rep, mgr_rep = _make_env("rep_false")
        rep_res = mgr_rep.handle_command(
            {
                "action": "apply",
                "modules": [
                    {"module_name": name_rep, "original_source": orig, "new_source": patch3}
                ],
                "recapture_graphs": False,
            },
            runner=runner_rep,
        )
        self.assertTrue(rep_res["ok"])
        self.assertFalse(rep_res["dirty"])
        self.assertTrue(rep_res["graph_recaptured"])
        self.assertEqual(mod_rep.f(0), 3)
        self.assertEqual(runner_rep.simulated_graph, 3)
        self.assertEqual(runner_rep.recapture_calls, 2)

        # 4a. Recovery failure on rollback (`recapture_graphs=False` still attempts recapture):
        #     must fail, set dirty=True, cold_reload_required=True, rolled_back=False.
        _, mod_rbfail, runner_rbfail, mgr_rbfail = _make_env("rb_fail")
        runner_rbfail.fail_on_call = 2
        rb_fail = mgr_rbfail.handle_command(
            {"action": "rollback", "recapture_graphs": False}, runner=runner_rbfail
        )
        self.assertFalse(rb_fail["ok"])
        self.assertTrue(rb_fail["dirty"])
        self.assertTrue(rb_fail["cold_reload_required"])
        self.assertFalse(rb_fail["rolled_back"])
        self.assertEqual(mod_rbfail.f(0), 1)

        # 4b. Recovery failure on replacement `apply` with `recapture_graphs=False`:
        #     candidate recapture fails AND baseline recapture fails -> dirty + cold restart.
        name_repfail, mod_repfail, runner_repfail, mgr_repfail = _make_env("rep_fail")
        runner_repfail.fail_on_call = 2
        rep_fail = mgr_repfail.handle_command(
            {
                "action": "apply",
                "modules": [
                    {"module_name": name_repfail, "original_source": orig, "new_source": patch3}
                ],
                "recapture_graphs": False,
            },
            runner=runner_repfail,
        )
        self.assertFalse(rep_fail["ok"])
        self.assertTrue(rep_fail["dirty"])
        self.assertTrue(rep_fail["cold_reload_required"])
        self.assertFalse(rep_fail["rolled_back"])
        self.assertEqual(mod_repfail.f(0), 1)

        # 4c. Runner lacking `recapture_graphs` when rolling back a graph-captured patch
        #     must fail closed and require cold restart.
        _, mod_norecap, _, mgr_norecap = _make_env("no_recap")
        rb_norecap = mgr_norecap.handle_command(
            {"action": "rollback", "recapture_graphs": False}, runner=object()
        )
        self.assertFalse(rb_norecap["ok"])
        self.assertTrue(rb_norecap["dirty"])
        self.assertTrue(rb_norecap["cold_reload_required"])
        self.assertFalse(rb_norecap["rolled_back"])
        self.assertEqual(mod_norecap.f(0), 1)

    def test_execute_manifest_writes_rank0_status(self) -> None:
        import tempfile

        mgr = HotReloadManager()
        runner = _FakeRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = Path(tmpdir) / "manifest.json"
            status = Path(tmpdir) / "status.json"
            manifest.write_text(
                json.dumps({"action": "ping", "status_path": str(status)}),
                encoding="utf-8",
            )
            exec_us = mgr.execute_manifest(str(manifest), runner=runner, rank=0, world_size=1)
            self.assertGreaterEqual(exec_us, 1)
            payload = json.loads(status.read_text(encoding="utf-8"))
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["supports_graph_recapture"])
            self.assertEqual(payload["runner_class"], "_FakeRunner")


class RunnerRecaptureContractTests(unittest.TestCase):
    def test_primary_runners_define_recapture_graphs(self) -> None:
        expected = {
            "qwen4_sm120.py": "Qwen4StepRunner",
            "deepseek_v41_sm120.py": "DeepSeekV41Sm120StepRunner",
            "qwen4_ascend.py": "Qwen4AscendStepRunner",
            "deepseek_v41_ascend.py": "DeepSeekV41AscendStepRunner",
            "qwen4_exp_sail.py": "Qwen4ExpSailStepRunner",
            "deepseek_v41_sail.py": "DeepSeekV41SailStepRunner",
        }
        for filename, cls_name in expected.items():
            src = (MODELS_DIR / filename).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=filename)
            cls_node = next(
                (
                    node
                    for node in tree.body
                    if isinstance(node, ast.ClassDef) and node.name == cls_name
                ),
                None,
            )
            self.assertIsNotNone(cls_node, f"missing class {cls_name} in {filename}")
            assert cls_node is not None
            methods = {
                stmt.name
                for stmt in cls_node.body
                if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef)
            }
            self.assertIn(
                "recapture_graphs",
                methods,
                f"[HotReload-01] {cls_name} in {filename} must define `recapture_graphs()` | "
                "required for weight-resident StepOpcode::ReloadForward | "
                "Fix: implement `recapture_graphs(self) -> list[str]` clearing and re-capturing static graphs.",
            )

    def test_runtime_loop_reload_dispatch_uses_valid_runtime_attrs(self) -> None:
        rl_src = (MODELS_DIR.parent / "runtime_loop.py").read_text(encoding="utf-8")
        self.assertIn("OPCODE_RELOAD_FORWARD = 3", rl_src)
        self.assertNotIn("bridge.superblock.world_size", rl_src)
        self.assertIn("rank=self.args.rank,", rl_src)
        self.assertIn("world_size=self.bridge.superblock.geometry.world_size,", rl_src)


if __name__ == "__main__":
    unittest.main()
