# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Qwen4 graph workspace lifetime across unrelated CUDA captures."""

import pytest


def test_qwen4_capture_survives_stream_pool_reuse():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("requires NVIDIA CUDA")
    from xengine_worker.models.qwen4_sm120 import Qwen4StepRunner

    runner = Qwen4StepRunner.__new__(Qwen4StepRunner)
    runner.device = torch.device("cuda", torch.cuda.current_device())
    runner._capture_stream_owner = None
    stream = runner._graph_capture_stream()
    assert runner._graph_capture_stream().cuda_stream == stream.cuda_stream

    x = torch.ones((2, 2048), device=runner.device, dtype=torch.bfloat16)
    weight = x.new_ones((1288, 2048))
    out = x.new_empty((2, 1288))
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.mm(x, weight.t(), out=out)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        torch.mm(x, weight.t(), out=out)

    seen = set()
    for _ in range(64):
        trial = torch.cuda.Stream(device=runner.device)
        assert trial.cuda_stream != stream.cuda_stream
        transient = torch.cuda.CUDAGraph()
        with torch.cuda.graph(transient, stream=trial):
            out.zero_()
        del transient
        if trial.cuda_stream in seen:
            break
        seen.add(trial.cuda_stream)
    else:
        pytest.fail("CUDA stream pool did not wrap")
    torch.cuda.empty_cache()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(out == 2048)
