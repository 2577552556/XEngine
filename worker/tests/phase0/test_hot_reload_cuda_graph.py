"""Single-device SM120 regression for the worker's hot-reload transaction."""

import sys
import types
import unittest

import torch

from xengine_worker.hot_reload import HotReloadManager


class HotReloadCudaGraphTest(unittest.TestCase):
    def test_rejected_projection_preserves_captured_patch(self) -> None:
        self.assertEqual(torch.cuda.get_device_capability(), (12, 0))
        name = "xengine_worker._graph_fixture"
        module = types.ModuleType(name)
        original = "def step(x): return x + 1"
        exec(original, module.__dict__)
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name)

        x = torch.arange(256, device="cuda", dtype=torch.int32)
        stream = torch.cuda.Stream()
        captures = []

        class Runner:
            def recapture_graphs(self):
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        module.step(x)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = module.step(x)
                captures.append((graph, output))
                return ["decode"]

        def verify(offset: int) -> None:
            graph, output = captures[-1]
            for _ in range(3):
                x.add_(7)
                graph.replay()
                self.assertTrue(torch.equal(output, x + offset))
                self.assertTrue(torch.equal(module.step(x), output))

        runner = Runner()
        manager = HotReloadManager()
        patch = dict(
            module_name=name, original_source=original, new_source="def step(x): return x + 2"
        )
        applied = manager.handle_command(dict(action="apply", modules=[patch]), runner=runner)
        self.assertTrue(applied["ok"], applied)
        verify(2)
        projection = dict(module_name="xengine_worker.kernels_sm120.primitives.tile", new_source="")
        rejected = manager.handle_command(
            dict(action="apply", modules=[patch, projection]), runner=runner
        )
        self.assertFalse(rejected["ok"])
        self.assertTrue(rejected["cold_reload_required"])
        self.assertEqual(len(captures), 1)
        verify(2)
        rollback = manager.handle_command(dict(action="rollback"), runner=runner)
        self.assertTrue(rollback["ok"], rollback)
        self.assertEqual(len(captures), 2)
        verify(1)


if __name__ == "__main__":
    unittest.main()
