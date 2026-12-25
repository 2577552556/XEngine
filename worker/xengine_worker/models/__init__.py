# Copyright (c) 2026 xengine Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Explicit real-weight model runners and orthogonal `(backend, model_type)` dispatch."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from xengine_worker.capabilities import (
    UnsupportedCombinationError,
    lookup_capability,
    supported_model_backends_map,
)

if TYPE_CHECKING:
    from xengine_worker.env_config import WorkerRuntimeConfig

SUPPORTED_MODEL_BACKENDS: dict[tuple[str, str], str] = supported_model_backends_map()

__all__ = [
    "DeepSeekV41AscendStepRunner",
    "DeepSeekV41SailStepRunner",
    "DeepSeekV41Sm120StepRunner",
    "Hy4FlashStepRunner",
    "Qwen35DenseDcuStepRunner",
    "Qwen35DenseSailStepRunner",
    "Qwen35DenseSm120StepRunner",
    "Qwen35MoeDcuStepRunner",
    "Qwen35MoeStepRunner",
    "Qwen4AscendStepRunner",
    "Qwen4DcuStepRunner",
    "Qwen4ExpSailStepRunner",
    "Qwen4StepRunner",
    "SUPPORTED_MODEL_BACKENDS",
    "UnsupportedCombinationError",
    "instantiate_step_runner",
    "resolve_step_runner_spec",
]


def resolve_step_runner_spec(
    model_type: str,
    runtime_config: WorkerRuntimeConfig,
    *,
    device_capability: tuple[int, int] | None = None,
    npu_available: bool | None = None,
    hip_available: bool | None = None,
) -> tuple[str, str]:
    """Resolve `(backend_kind, runner_class_name)` with explicit capability boundaries."""
    backend_kind = runtime_config.resolve_backend(
        device_capability,
        npu_available=npu_available,
        hip_available=hip_available,
    )
    cap = lookup_capability(backend_kind, model_type)
    return (cap.backend, cap.runner_class)


def instantiate_step_runner(
    *,
    model_type: str,
    model_dir: Path,
    rank: int,
    bridge: object,
    dist_init_file: str,
    allreduce_name: str,
    allreduce_blocks: int,
    allreduce_threads: int,
    num_kv_pages: int,
    runtime_config: WorkerRuntimeConfig,
    device_capability: tuple[int, int] | None = None,
    npu_available: bool | None = None,
    hip_available: bool | None = None,
) -> object:
    backend_kind, cls_name = resolve_step_runner_spec(
        model_type,
        runtime_config,
        device_capability=device_capability,
        npu_available=npu_available,
        hip_available=hip_available,
    )
    runner_cls = __getattr__(cls_name)
    common_kwargs = {
        "model_dir": model_dir,
        "rank": rank,
        "bridge": bridge,
        "dist_init_file": dist_init_file,
        "allreduce_name": allreduce_name,
        "allreduce_blocks": allreduce_blocks,
        "allreduce_threads": allreduce_threads,
        "num_kv_pages": num_kv_pages,
    }
    return runner_cls(**common_kwargs, runtime_config=runtime_config)


def __getattr__(name: str):
    if name == "DeepSeekV41AscendStepRunner":
        from xengine_worker.models.deepseek_v41_ascend import DeepSeekV41AscendStepRunner

        return DeepSeekV41AscendStepRunner
    if name == "Qwen4DcuStepRunner":
        from xengine_worker.models.qwen4_dcu import Qwen4DcuStepRunner

        return Qwen4DcuStepRunner
    if name == "Qwen35DenseDcuStepRunner":
        from xengine_worker.models.qwen35_dense_dcu import Qwen35DenseDcuStepRunner

        return Qwen35DenseDcuStepRunner
    if name == "Qwen35MoeDcuStepRunner":
        from xengine_worker.models.qwen35_moe_dcu import Qwen35MoeDcuStepRunner

        return Qwen35MoeDcuStepRunner
    if name == "DeepSeekV41Sm120StepRunner":
        from xengine_worker.models.deepseek_v41_sm120 import DeepSeekV41Sm120StepRunner

        return DeepSeekV41Sm120StepRunner
    if name == "DeepSeekV41SailStepRunner":
        from xengine_worker.models.deepseek_v41_sail import DeepSeekV41SailStepRunner

        return DeepSeekV41SailStepRunner
    if name == "Qwen35DenseSailStepRunner":
        from xengine_worker.models.qwen35_dense_sail import Qwen35DenseSailStepRunner

        return Qwen35DenseSailStepRunner
    if name == "Qwen35DenseSm120StepRunner":
        from xengine_worker.models.qwen35_dense_sm120 import Qwen35DenseSm120StepRunner

        return Qwen35DenseSm120StepRunner
    if name == "Qwen35MoeStepRunner":
        from xengine_worker.models.qwen35_moe import Qwen35MoeStepRunner

        return Qwen35MoeStepRunner
    if name == "Qwen4AscendStepRunner":
        from xengine_worker.models.qwen4_ascend import Qwen4AscendStepRunner

        return Qwen4AscendStepRunner
    if name == "Qwen4ExpSailStepRunner":
        from xengine_worker.models.qwen4_exp_sail import Qwen4ExpSailStepRunner

        return Qwen4ExpSailStepRunner
    if name == "Qwen4StepRunner":
        from xengine_worker.models.qwen4_sm120 import Qwen4StepRunner

        return Qwen4StepRunner
    if name == "Hy4FlashStepRunner":
        from xengine_worker.models.hy4_flash_sm120 import Hy4FlashStepRunner

        return Hy4FlashStepRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
