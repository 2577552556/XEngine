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

"""xengine GPU worker driven only by POSIX SHM and inherited eventfds."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, suppress
import ctypes
from datetime import timedelta
import gc
import importlib
import os
from pathlib import Path
import select
import signal
import struct
import threading
import time
import traceback
from unittest.mock import patch

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.hot_reload import HotReloadManager
from xengine_worker.numa_pin import (
    DeviceNumaTopology,
    pin_process_to_device_numa,
)
from xengine_worker.runahead import PrefillRunAheadGuard
from xengine_worker.shm_bridge import (
    STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_NEXT_PREPUBLISHED,
    SeqResult,
    ShmBridge,
    StepHeader,
    StepPlanView,
)
from xengine_worker.step_trace import StepTracer
from xengine_worker.warmup_regime import (
    KernelSpecializationSpec,
    WarmupCoverageManifest,
    record_step_warmup_observation,
    resolve_warmup_manifest_output_path,
    run_and_export_warmup_manifest,
)

OPCODE_NORMAL_STEP = 1
OPCODE_RELOAD_FORWARD = 3
OPCODE_KV_TRANSFER = 4
OPCODE_ENCODE_MULTIMODAL = 5
OPCODE_UPDATE_EP_REPLICAS = 6
OPCODE_SHUTDOWN = 99
WORKER_STATUS_READY = 1
WORKER_STATUS_RUNNING = 2
WORKER_STATUS_ERROR = 99


class _SignalTermination(BaseException):
    """Raised on SIGTERM / SIGINT so `finally: runtime.close(abort=True)` runs cleanly."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"received signal {signum}")
        self.signum = signum


def _install_signal_handlers() -> None:
    def _handler(signum: int, _frame: object) -> None:
        raise _SignalTermination(signum)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def _set_parent_death_signal() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_pdeathsig = 1
    result = libc.prctl(pr_set_pdeathsig, signal.SIGTERM, 0, 0, 0)
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _pack_mxfp8_weight(weight, mxfp8_linear):
    import torch

    out_features, hidden_size = weight.shape
    grouped = weight.float().view(out_features, hidden_size // 32, 32)
    amax = grouped.abs().amax(dim=-1).clamp(min=1.0e-30)
    exponent = torch.ceil(torch.log2(amax / 448.0)).clamp(-127.0, 127.0)
    scales = (exponent.to(torch.int32) + 127).to(torch.uint8)
    quantized = (
        (grouped / torch.exp2(exponent).unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .reshape(out_features, hidden_size)
    )
    return mxfp8_linear.pack_weight(quantized, scales)


class MicroStep:
    """Fixed-weight sm_120 forward micro-step with explicit runtime dimensions."""

    def __init__(self, args: argparse.Namespace, bridge: ShmBridge) -> None:
        import torch
        import torch.distributed as dist

        from evokernels.sm120.moe_router import dsv41_sqrt_softplus_topk
        from evokernels.sm120.norm_quant import rmsnorm_quantize_mxfp8_group32
        from evokernels.sm120.shm_allreduce import HostMappedShmAllReduce

        self._dsv41_sqrt_softplus_topk = dsv41_sqrt_softplus_topk
        self._rmsnorm_quantize_mxfp8_group32 = rmsnorm_quantize_mxfp8_group32

        from flashinfer.experimental.b12x.gemm import mxfp8_linear

        self.args = args
        self.bridge = bridge
        self.rank = args.rank
        self.world_size = bridge.superblock.geometry.world_size
        if not 0 <= self.rank < self.world_size:
            raise ValueError("rank is outside the SHM world size")
        if torch.cuda.device_count() < self.world_size:
            raise RuntimeError("fewer visible CUDA devices than the SHM world size")
        torch.cuda.set_device(self.rank)
        self.device = torch.device("cuda", self.rank)
        capability = torch.cuda.get_device_capability(self.device)
        if capability != (12, 0):
            raise RuntimeError(f"xengine worker requires sm_120, found {capability}")
        if not mxfp8_linear.is_supported(self.device):
            raise RuntimeError("b12x MXFP8 GEMM does not support this device")

        self.hidden_size = args.hidden_size
        self.output_features = args.output_features
        self.router_experts = args.router_experts
        self.router_top_k = args.router_top_k
        if self.hidden_size <= 0 or self.hidden_size % 32 != 0:
            raise ValueError("hidden_size must be a positive multiple of 32")
        if self.output_features < self.router_experts:
            raise ValueError("output_features must include all router logit columns")
        if not 0 < self.router_top_k <= self.router_experts:
            raise ValueError("router_top_k is invalid")

        generator = torch.Generator(device=self.device)
        generator.manual_seed(2026 + self.rank)
        self.norm_weight = (
            torch.randn(
                self.hidden_size,
                device=self.device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.02
            + 1.0
        )
        weight = (
            torch.randn(
                (self.output_features, self.hidden_size),
                device=self.device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            * 0.02
        )
        self.packed_weight = _pack_mxfp8_weight(weight, mxfp8_linear)
        self.mxfp8_linear = mxfp8_linear
        self.columns = torch.arange(self.hidden_size, device=self.device, dtype=torch.int32)
        self.reduced_workspace = torch.empty(
            (bridge.superblock.geometry.max_step_tokens, self.output_features),
            device=self.device,
            dtype=torch.bfloat16,
        )
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)

        self.exchange_group = None
        self.communicator = None
        if self.world_size == 8:
            dist.init_process_group(
                backend="gloo",
                init_method=f"file://{args.dist_init_file}",
                rank=self.rank,
                world_size=self.world_size,
                timeout=timedelta(seconds=120),
            )
            self.exchange_group = dist.group.WORLD
            self.communicator = HostMappedShmAllReduce(
                name=args.allreduce_name,
                rank=self.rank,
                world_size=self.world_size,
                capacity_elements=(
                    bridge.superblock.geometry.max_step_tokens * self.output_features
                ),
                blocks=args.allreduce_blocks,
                threads=args.allreduce_threads,
                exchange_group=self.exchange_group,
            )

        max_warm = bridge.superblock.geometry.max_step_tokens
        for warm_m in (6, 17, 48, 192):
            if warm_m <= max_warm:
                warmup_tokens = torch.arange(warm_m, device=self.device, dtype=torch.int32) + 1
                warmup_positions = torch.zeros_like(warmup_tokens)
                warmup_req_slots = torch.zeros_like(warmup_tokens)
                self._forward(warmup_tokens, warmup_positions, warmup_req_slots, None)
        torch.cuda.synchronize(self.device)

    def _forward(
        self,
        token_ids,
        positions,
        req_slot_ids,
        sample_row_indices,
    ) -> tuple[list[SeqResult], int]:
        import torch
        import torch.nn.functional as functional

        self.start_event.record()
        rows = token_ids.shape[0]
        column_offsets = self.columns.unsqueeze(0)
        token_offsets = token_ids.to(torch.int32).unsqueeze(1)
        position_offsets = positions.to(torch.int32).unsqueeze(1)
        request_offsets = req_slot_ids.to(torch.int32).unsqueeze(1)
        activations = (
            (column_offsets + token_offsets + position_offsets + request_offsets) % 1024
        ).to(torch.bfloat16) * (1.0 / 1024.0)

        quantized, scales = self._rmsnorm_quantize_mxfp8_group32(
            activations,
            self.norm_weight,
            eps=1.0e-6,
        )
        scale_values = torch.exp2(scales.to(torch.float32) - 127.0)
        dequantized = (
            quantized.to(torch.float32).view(rows, self.hidden_size // 32, 32)
            * scale_values.unsqueeze(-1)
        ).reshape(rows, self.hidden_size).to(torch.bfloat16)
        gemm_output = self.mxfp8_linear.mm(dequantized, self.packed_weight)
        router_weights, _router_ids = self._dsv41_sqrt_softplus_topk(
            gemm_output[:, : self.router_experts].float(),
            top_k=self.router_top_k,
            renormalize=True,
            routed_scaling_factor=1.5,
            correction_bias=None,
        )
        gemm_output = gemm_output + router_weights.sum(dim=1).to(torch.bfloat16).unsqueeze(1)

        if self.communicator is not None:
            reduced = self.reduced_workspace[:rows]
            self.communicator.all_reduce(gemm_output, output=reduced)
        else:
            reduced = gemm_output

        outputs: list[SeqResult] = []
        if self.rank == 0 and sample_row_indices is not None and sample_row_indices.numel() > 0:
            selected = reduced.index_select(0, sample_row_indices)
            token_output = selected.argmax(dim=-1)
            logprob_output = functional.log_softmax(selected.float(), dim=-1).gather(
                1, token_output.unsqueeze(1)
            )
            host_slots = req_slot_ids.index_select(0, sample_row_indices).cpu().tolist()
            host_tokens = token_output.cpu().tolist()
            host_logprobs = logprob_output.cpu().tolist()
            outputs = [
                SeqResult(
                    req_slot=int(req_slot),
                    accepted_token=int(token),
                    accepted_logprob_bits=struct.unpack("<I", struct.pack("<f", logprob[0]))[0],
                    runner_up_token=-1,
                    runner_up_logprob_bits=0,
                )
                for req_slot, token, logprob in zip(
                    host_slots, host_tokens, host_logprobs, strict=True
                )
            ]
        self.end_event.record()
        self.end_event.synchronize()
        gpu_exec_us = max(1, int(self.start_event.elapsed_time(self.end_event) * 1000.0))
        return outputs, gpu_exec_us

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        import torch

        token_count = header.num_encoder_tokens
        if token_count == 0 or token_count != header.num_decoder_rows:
            raise ValueError("micro-step requires equal nonzero encoder and decoder rows")
        token_ids = torch.from_numpy(plan.token_ids(token_count)).to(self.device)
        positions = torch.from_numpy(plan.positions(token_count)).to(self.device)
        req_slot_ids = torch.from_numpy(plan.req_slot_ids(token_count)).to(self.device)
        sample_row_indices = None
        if self.rank == 0:
            sample_row_indices = torch.from_numpy(
                plan.sample_row_indices(header.num_sample_rows)
            ).to(self.device)
        return self._forward(token_ids, positions, req_slot_ids, sample_row_indices)

    def signal_abort(self) -> None:
        if self.communicator is not None:
            self.communicator.signal_abort()

    def close(self, *, abort: bool = False) -> None:
        import torch.distributed as dist

        if abort:
            self.signal_abort()
        if not abort and self.exchange_group is not None:
            dist.barrier(group=self.exchange_group)
        if self.communicator is not None:
            self.communicator.close(abort=abort)
        if self.exchange_group is not None:
            if not abort:
                dist.barrier(group=self.exchange_group)
            dist.destroy_process_group()
            self.exchange_group = None


def _probe_model_type(model_dir: str) -> str:
    if not model_dir:
        return ""
    import json

    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return ""
    return str(json.loads(cfg_path.read_text(encoding="utf-8")).get("model_type", ""))


def _probe_model_precision(model_dir: str) -> str:
    if not model_dir:
        return ""
    import json

    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return ""
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    qcfg = raw.get("quantization_config")
    if isinstance(qcfg, dict) and qcfg.get("quant_method"):
        qmethod = str(qcfg.get("quant_method")).strip().lower()
        dtype = str(raw.get("torch_dtype", "bfloat16")).strip().lower()
        return f"{qmethod}_{dtype}"
    dtype = str(raw.get("torch_dtype", raw.get("dtype", "bfloat16"))).strip().lower()
    return dtype or "bfloat16"


def _probe_runtime_environment(
    *,
    model_type: str,
    model_dir: str,
    rank: int,
    world_size: int,
    is_sail: bool,
):
    import torch

    from xengine_worker.policy_artifact import (
        RuntimeEnvironmentFingerprint,
        compute_worker_source_fingerprint,
    )

    device_name = ""
    with suppress(Exception):
        device_name = str(torch.cuda.get_device_name(rank))
    interconnect = "icn_p2p" if is_sail else "pcie_p2p"
    sdk_ver = str(getattr(torch.version, "cuda", "") or "")
    compiler_ver = ""
    if is_sail:
        with suppress(Exception):
            hggc_ver_file = Path("/usr/local/sail/version.txt")
            if hggc_ver_file.is_file():
                sdk_ver = hggc_ver_file.read_text(encoding="utf-8").strip()
    return RuntimeEnvironmentFingerprint(
        model=model_type,
        precision=_probe_model_precision(model_dir),
        device=device_name,
        world_size=world_size,
        interconnect=interconnect,
        runtime_sdk=sdk_ver,
        compiler_version=compiler_ver,
        source_fingerprint=compute_worker_source_fingerprint(),
    )


def _apply_sail_ar_cli_overrides(
    runtime_config: WorkerRuntimeConfig,
    args: argparse.Namespace,
    *,
    is_sail: bool,
) -> WorkerRuntimeConfig:
    """Fold explicit CLI ``--allreduce-blocks`` / ``--allreduce-threads`` into SAIL config."""
    if not is_sail:
        return runtime_config
    explicit_blocks = bool(getattr(args, "allreduce_blocks_explicit", False))
    explicit_threads = bool(getattr(args, "allreduce_threads_explicit", False))
    if not explicit_blocks and not explicit_threads:
        return runtime_config
    return runtime_config.with_sail_allreduce_override(
        blocks=int(args.allreduce_blocks) if explicit_blocks else None,
        threads=int(args.allreduce_threads) if explicit_threads else None,
    )


def _finalize_runner_warmup_and_audit(
    *,
    runner: object,
    runtime_config: WorkerRuntimeConfig,
    model_type: str,
    backend: str,
    rank: int,
    runtime_env: object | None = None,
) -> WarmupCoverageManifest:
    """Run registered kernel warmups, attach `WarmupCoverageManifest`, export JSON, and enter `serving` stage."""
    auditor = getattr(runner, "exec_auditor", None)
    if auditor is not None and runtime_env is not None:
        auditor.set_environment(runtime_env)
    if auditor is not None and hasattr(auditor, "set_stage"):
        auditor.set_stage("warmup")
    manifest = run_and_export_warmup_manifest(
        runner=runner,
        backend=backend,
        model_family=model_type,
        rank=rank,
        manifest_path=runtime_config.warmup_manifest_path,
        auditor=auditor,
        warmup_once_per_regime=runtime_config.warmup_once_per_regime,
    )
    if auditor is not None and hasattr(auditor, "set_stage"):
        # Runner construction (warmup, graph capture, static route
        # registration) is complete; only records made from here on
        # are attributable to real request steps.
        auditor.set_stage("serving")
    return manifest


class RuntimeLoop:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        base_runtime_config = WorkerRuntimeConfig.from_env()
        self.runtime_config: WorkerRuntimeConfig = _apply_sail_ar_cli_overrides(
            base_runtime_config,
            args,
            is_sail=base_runtime_config.is_sail_backend(),
        )
        logged_config_line = self.runtime_config.format_log_line()
        if args.rank == 0:
            print(logged_config_line, flush=True)
        # Pin host CPU affinity to this rank's PCIe NUMA domain BEFORE touching SHM or CUDA.
        self.numa_topology: DeviceNumaTopology = pin_process_to_device_numa(args.rank)
        self.bridge = ShmBridge(name=args.shm_name, shm_fd=args.shm_fd)
        pp_size = self.runtime_config.pipeline_parallel_size
        ws = self.bridge.superblock.geometry.world_size
        if pp_size not in (1, 2) or (ws % pp_size) != 0:
            raise ValueError(
                f"Invalid XENGINE_PIPELINE_PARALLEL_SIZE={pp_size} for world_size={ws}"
            )
        self._result_rank: int = (pp_size - 1) * (ws // pp_size)
        self._is_result_rank: bool = args.rank == self._result_rank
        tracer = StepTracer(
            self.runtime_config.step_trace_path,
            rank=args.rank,
            enabled_rank=self._is_result_rank,
        )
        self._step_tracer: StepTracer | None = tracer if tracer.enabled else None
        self.runner: object | None = None
        self._kv_report = (0, 0)
        self._watchdog_stop = threading.Event()
        self.bridge.touch_heartbeat(args.rank)
        self._watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            name=f"xengine-watchdog-r{args.rank}",
            daemon=True,
        )
        self._watchdog_thread.start()
        try:
            self.model_type = _probe_model_type(args.model_dir)
            if args.model_dir:
                import torch

                with suppress(ImportError):
                    importlib.import_module("torch_npu")

                from xengine_worker.capabilities import (
                    UnsupportedCombinationError,
                    run_startup_diagnostics,
                )
                from xengine_worker.models import instantiate_step_runner

                npu_available = bool(
                    hasattr(torch, "npu") and torch.npu.is_available()
                )
                hip_available = bool(
                    getattr(getattr(torch, "version", None), "hip", None)
                    and torch.cuda.is_available()
                )
                use_dcu = self.runtime_config.is_dcu_backend(
                    hip_available=hip_available
                )
                use_ascend = (not use_dcu) and self.runtime_config.is_ascend_backend(
                    npu_available=npu_available
                )
                dev_cap = (
                    None
                    if (use_ascend or use_dcu)
                    else torch.cuda.get_device_capability(args.rank)
                )
                geom = self.bridge.superblock.geometry
                diag = run_startup_diagnostics(
                    model_dir=Path(args.model_dir),
                    model_type=self.model_type,
                    backend="dcu" if use_dcu else ("ascend" if use_ascend else None),
                    runtime_config=self.runtime_config,
                    world_size=geom.world_size,
                    pp_size=pp_size,
                    spec_method=self.runtime_config.spec_method,
                    device_capability=dev_cap,
                    num_kv_pages=args.num_kv_pages,
                    max_pages_per_seq=geom.max_pages_per_seq,
                    page_block_tokens=geom.page_block_tokens,
                )
                if args.rank == 0:
                    print(diag.format_report(), flush=True)
                if not diag.ok:
                    raise UnsupportedCombinationError(diag.format_report())
                is_sail = (
                    (not use_ascend)
                    and (not use_dcu)
                    and self.runtime_config.is_sail_backend(dev_cap)
                )
                if not use_ascend and not use_dcu and not is_sail:
                    self.runtime_config.apply_flashinfer_attention_env()
                    with suppress(ImportError):
                        from evokernels.sm120.nvfp4_attn_preprocess import (
                            maybe_install_flashinfer_nvfp4_preprocess_patch,
                        )

                        maybe_install_flashinfer_nvfp4_preprocess_patch(
                            legacy_preprocess=self.runtime_config.sm120_nvfp4_legacy_preprocess
                        )
                self.runtime_env = (
                    None
                    if (use_ascend or use_dcu)
                    else _probe_runtime_environment(
                        model_type=self.model_type,
                        model_dir=args.model_dir,
                        rank=args.rank,
                        world_size=ws,
                        is_sail=is_sail,
                    )
                )
                if (
                    self.runtime_config.sail_policy_path
                    or self.runtime_config.sm120_policy_path
                    or self.runtime_config.dcu_policy_path
                ):
                    self.runtime_config = WorkerRuntimeConfig.from_env(
                        current_env=self.runtime_env
                    )
                    if args.rank == 0:
                        res = (
                            self.runtime_config.dcu_policy_load_result
                            if use_dcu
                            else (
                                self.runtime_config.sail_policy_load_result
                                if is_sail
                                else self.runtime_config.sm120_policy_load_result
                            )
                        )
                        if res is not None:
                            if res.applied:
                                print(
                                    f"[xengine_policy] APPLIED policy_id={res.policy_id or 'legacy'} "
                                    f"schema={res.schema_version} rules={len(res.piecewise_rules)} "
                                    f"path={res.policy_path}",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[xengine_policy] SAFE FALLBACK to defaults: "
                                    f"policy_id={res.policy_id or 'unknown'} "
                                    f"reason={res.fallback_reason}",
                                    flush=True,
                                )
                self.runtime_config = _apply_sail_ar_cli_overrides(
                    self.runtime_config, args, is_sail=is_sail
                )
                effective_config_line = self.runtime_config.format_log_line()
                if args.rank == 0 and effective_config_line != logged_config_line:
                    print(effective_config_line, flush=True)
                self._hot_reload = HotReloadManager()
                self.runner = instantiate_step_runner(
                    model_type=self.model_type,
                    model_dir=Path(args.model_dir),
                    rank=args.rank,
                    bridge=self.bridge,
                    dist_init_file=args.dist_init_file,
                    allreduce_name=args.allreduce_name,
                    allreduce_blocks=args.allreduce_blocks,
                    allreduce_threads=args.allreduce_threads,
                    num_kv_pages=args.num_kv_pages,
                    runtime_config=self.runtime_config,
                    device_capability=dev_cap if self.runtime_config.backend == "auto" else None,
                    npu_available=npu_available,
                    hip_available=hip_available,
                )
                if self.runtime_config.kv_budget_fraction:
                    if is_sail or use_dcu or use_ascend:
                        self._kv_report = (args.num_kv_pages, self.runtime_config.swa_kv_pages)
                    else:
                        self._kv_report = (self.runner.calibrated_kv_pages, self.runner.calibrated_swa_pages)
                warmup_backend = (
                    "dcu"
                    if use_dcu
                    else ("ascend" if use_ascend else ("sail" if is_sail else "sm120"))
                )
                self._warmup_manifest: WarmupCoverageManifest | None = (
                    _finalize_runner_warmup_and_audit(
                        runner=self.runner,
                        runtime_config=self.runtime_config,
                        model_type=self.model_type,
                        backend=warmup_backend,
                        rank=args.rank,
                        runtime_env=self.runtime_env,
                    )
                )
            else:
                self.runner = MicroStep(args, self.bridge)
                self._warmup_manifest = None
            import torch

            if getattr(self.runner.device, "type", None) == "npu":
                free_bytes, total_bytes = torch.npu.mem_get_info(self.runner.device)
            else:
                free_bytes, total_bytes = torch.cuda.mem_get_info(self.runner.device)
            self._free_vram_mb: int = free_bytes // (1024 * 1024)
            self._total_vram_mb: int = total_bytes // (1024 * 1024)
            self._prefill_runahead: PrefillRunAheadGuard = PrefillRunAheadGuard(
                max_depth=self.runtime_config.prefill_runahead_depth,
                device=self.runner.device,
            )
            self.current_step: int = 0
            self.last_step: int = 0
            self._pending_plan_signals: int = 0
        except BaseException:
            self._stop_watchdog()
            self.bridge.close()
            raise

    def _watchdog_loop(self) -> None:
        while not self._watchdog_stop.wait(0.25):
            if self.bridge._closed:
                break
            self.bridge.touch_heartbeat(self.args.rank)
            if self.bridge.is_aborted():
                runner = self.runner
                if runner is not None:
                    abort_fn = getattr(runner, "signal_abort", None)
                    if callable(abort_fn):
                        abort_fn()
                break

    def _stop_watchdog(self) -> None:
        self._watchdog_stop.set()
        if self._watchdog_thread.is_alive():
            self._watchdog_thread.join(timeout=2.0)

    def _write_state(
        self,
        *,
        status: int,
        error_code: int,
        triton_recompilations: int = 0,
        watched_kernels: int = 0,
    ) -> None:
        self.bridge.write_worker_state(
            rank=self.args.rank,
            ready_step_id=self.last_step,
            status_code=status,
            error_code=error_code,
            device_sm_arch=120,
            free_vram_mb=self._free_vram_mb,
            total_vram_mb=self._total_vram_mb,
            numa_node=self.numa_topology.numa_node,
            triton_recompilations=triton_recompilations,
            watched_kernels=watched_kernels,
            kv_pages=self._kv_report[0],
            swa_pages=self._kv_report[1],
        )

    def _wait_for_plan_signal(self, poller: select.poll) -> None:
        # The plan eventfd is not a semaphore: one read drains every publish since the last
        # read, and the master may publish a step ahead of the one this worker is running.
        if self._pending_plan_signals > 0:
            self._pending_plan_signals -= 1
            return
        while True:
            if self.bridge.is_aborted():
                raise RuntimeError("master signaled cluster abort in SHM superblock")
            events = poller.poll(250)
            if events:
                self._pending_plan_signals += os.eventfd_read(self.args.plan_fd) - 1
                return
            self.bridge.touch_heartbeat(self.args.rank)

    def _complete_step(
        self, step_id: int, outputs: list, gpu_exec_us: int, watched_count: int
    ) -> None:
        tracer = getattr(self, "_step_tracer", None)
        if tracer is not None:
            tracer.on_complete(step_id, outputs, gpu_exec_us)
        if self._is_result_rank:
            self.bridge.result(step_id).write(
                step_id=step_id,
                gpu_exec_us=gpu_exec_us,
                status_code=0,
                outputs=outputs,
            )
        self.last_step = step_id
        self._write_state(
            status=WORKER_STATUS_READY,
            error_code=0,
            watched_kernels=watched_count,
        )
        os.eventfd_write(self.args.done_fd, 1)

    def _finish_pending(self, pending: tuple[int, object], watched_count: int) -> None:
        step_id, launched = pending
        outputs, gpu_exec_us = self.runner.finish(launched)
        self._complete_step(step_id, outputs, gpu_exec_us, watched_count)

    @staticmethod
    def _collect_triton_recomp_deltas(
        spies: list[tuple[str, object]],
        cache_baselines: list[tuple[str, object, int]],
        prev_counts: dict[str, int],
    ) -> dict[str, int] | None:
        deltas: dict[str, int] | None = None
        for name, spy in spies:
            cur = int(spy.call_count)
            prev = prev_counts.get(name, 0)
            if cur > prev:
                if deltas is None:
                    deltas = {}
                deltas[name] = cur - prev
                prev_counts[name] = cur
        for name, krn, base_len in cache_baselines:
            cur = max(0, sum(len(dc[0]) for dc in krn.device_caches.values()) - base_len)
            prev = prev_counts.get(name, 0)
            if cur > prev:
                if deltas is None:
                    deltas = {}
                deltas[name] = cur - prev
                prev_counts[name] = cur
        return deltas

    def _observe_step_warmup(
        self,
        header: StepHeader,
        spies: list[tuple[str, object]],
        cache_baselines: list[tuple[str, object, int]],
        step_cache: dict[tuple[object, ...], tuple[str, KernelSpecializationSpec]],
        prev_recomps: dict[str, int],
    ) -> None:
        manifest = getattr(self, "_warmup_manifest", None)
        if manifest is None:
            return
        deltas = self._collect_triton_recomp_deltas(spies, cache_baselines, prev_recomps)
        record_step_warmup_observation(
            manifest,
            header=header,
            triton_recomp_deltas=deltas,
            cache=step_cache,
        )

    def run(self) -> int:
        self._write_state(status=WORKER_STATUS_READY, error_code=0)
        os.eventfd_write(self.args.done_fd, 1)

        watched_kernels: list[tuple[str, object]] = []
        if getattr(self.runner, "backend_name", "") not in ("sail", "ascend", "dcu"):
            from evokernels.sm120 import watched_sm120_triton_kernels

            watched_kernels.extend(
                watched_sm120_triton_kernels(
                    self.model_type if self.args.model_dir else None,
                    require_core=bool(
                        self.args.model_dir or isinstance(self.runner, MicroStep)
                    ),
                )
            )
        if self.args.model_dir and self.model_type == "deepseek_v41":
            extra_watched = getattr(self.runner, "watched_triton_kernels", None)
            if callable(extra_watched):
                watched_kernels.extend(extra_watched())

        poller = select.poll()
        poller.register(self.args.plan_fd, select.POLLIN)

        gc.collect()
        was_gc_enabled = gc.isenabled()
        gc.disable()
        try:
            with ExitStack() as stack:
                spies: list[tuple[str, object]] = []
                cache_baselines: list[tuple[str, object, int]] = []
                for name, kernel in watched_kernels:
                    if hasattr(kernel, "_do_compile"):
                        spies.append(
                            (
                                name,
                                stack.enter_context(
                                    patch.object(
                                        kernel, "_do_compile", wraps=kernel._do_compile
                                    )
                                ),
                            )
                        )
                    elif hasattr(kernel, "device_caches"):
                        init_len = sum(
                            len(dc[0]) for dc in kernel.device_caches.values()
                        )
                        cache_baselines.append((name, kernel, init_len))
                watched_count = len(spies) + len(cache_baselines)
                pipelined = callable(getattr(self.runner, "launch", None)) and callable(
                    getattr(self.runner, "finish", None)
                )
                pp_size = int(getattr(self.runner, "pp_size", 1))
                is_first_pp = bool(getattr(self.runner, "is_first_pp", True))
                step_warmup_cache: dict[
                    tuple[object, ...], tuple[str, KernelSpecializationSpec]
                ] = {}
                prev_triton_recomps: dict[str, int] = {}
                # A step launched under STEP_FLAG_NEXT_PREPUBLISHED and not yet completed.
                pending: tuple[int, object] | None = None
                while True:
                    self._wait_for_plan_signal(poller)
                    plan = self.bridge.plan(self.current_step + 1)
                    header = plan.header()
                    expected_step = self.current_step + 1
                    if header.step_id != expected_step:
                        raise RuntimeError(
                            f"expected step {expected_step}, acquired {header.step_id}"
                        )
                    self.current_step = header.step_id
                    tracer = getattr(self, "_step_tracer", None)
                    if tracer is not None:
                        tracer.on_plan(header)
                    self._write_state(
                        status=WORKER_STATUS_RUNNING,
                        error_code=0,
                        watched_kernels=watched_count,
                    )
                    if header.opcode == OPCODE_SHUTDOWN:
                        if pending is not None:
                            raise RuntimeError(
                                f"shutdown step {header.step_id} published while step "
                                f"{pending[0]} was still pending"
                            )
                        self._prefill_runahead.drain()
                        recompiled_count = sum(spy.call_count for _, spy in spies) + sum(
                            max(
                                0,
                                sum(len(dc[0]) for dc in krn.device_caches.values())
                                - base_len,
                            )
                            for _, krn, base_len in cache_baselines
                        )
                        manifest = getattr(self, "_warmup_manifest", None)
                        if manifest is not None:
                            final_deltas = self._collect_triton_recomp_deltas(
                                spies, cache_baselines, prev_triton_recomps
                            )
                            if final_deltas:
                                record_step_warmup_observation(
                                    manifest,
                                    triton_recomp_deltas=final_deltas,
                                    cache=step_warmup_cache,
                                )
                            out_path = resolve_warmup_manifest_output_path(
                                self.runtime_config.warmup_manifest_path,
                                rank=self.args.rank,
                            )
                            if out_path is not None:
                                manifest.export_json(out_path)
                        if self._is_result_rank:
                            self.bridge.result(header.step_id).write(
                                step_id=header.step_id,
                                gpu_exec_us=0,
                                status_code=0,
                                outputs=[],
                            )
                        self.last_step = header.step_id
                        self._write_state(
                            status=WORKER_STATUS_READY,
                            error_code=0,
                            triton_recompilations=recompiled_count,
                            watched_kernels=watched_count,
                        )
                        os.eventfd_write(self.args.done_fd, 1)
                        break
                    if header.opcode == OPCODE_RELOAD_FORWARD:
                        if pending is not None:
                            self._finish_pending(pending, watched_count)
                            pending = None
                        self._prefill_runahead.drain()
                        manifest_path = plan.mm_manifest_path(int(header.num_encoder_tokens))
                        hot_reload = getattr(self, "_hot_reload", None)
                        if hot_reload is None:
                            hot_reload = HotReloadManager()
                            self._hot_reload = hot_reload
                        gpu_exec_us = int(
                            hot_reload.execute_manifest(
                                manifest_path,
                                runner=self.runner,
                                rank=self.args.rank,
                                world_size=self.bridge.superblock.geometry.world_size,
                            )
                        )
                        self._complete_step(header.step_id, [], gpu_exec_us, watched_count)
                        continue
                    if header.opcode == OPCODE_KV_TRANSFER:
                        if pending is not None:
                            self._finish_pending(pending, watched_count)
                            pending = None
                        self._prefill_runahead.drain()
                        transfer_fn = getattr(self.runner, "execute_kv_transfer", None)
                        if not callable(transfer_fn):
                            raise RuntimeError(
                                f"runner {type(self.runner).__name__} does not support "
                                "StepOpcode::KvTransfer"
                            )
                        raw_transfer_ret = transfer_fn(plan, header)
                        if isinstance(raw_transfer_ret, tuple):
                            gpu_exec_us = int(raw_transfer_ret[0])
                            transfer_outputs = list(raw_transfer_ret[1])
                        else:
                            gpu_exec_us = int(raw_transfer_ret)
                            transfer_outputs = []
                        self._complete_step(header.step_id, transfer_outputs, gpu_exec_us, watched_count)
                        continue
                    if header.opcode == OPCODE_ENCODE_MULTIMODAL:
                        if pending is not None:
                            self._finish_pending(pending, watched_count)
                            pending = None
                        self._prefill_runahead.drain()
                        encode_mm_fn = getattr(self.runner, "encode_multimodal", None)
                        if not callable(encode_mm_fn):
                            raise RuntimeError(
                                f"runner {type(self.runner).__name__} does not support "
                                "StepOpcode::EncodeMultimodal"
                            )
                        gpu_exec_us = int(encode_mm_fn(plan, header))
                        self._complete_step(header.step_id, [], gpu_exec_us, watched_count)
                        continue
                    if header.opcode == OPCODE_UPDATE_EP_REPLICAS:
                        if pending is not None:
                            self._finish_pending(pending, watched_count)
                            pending = None
                        self._prefill_runahead.drain()
                        t_ep0 = time.perf_counter_ns()
                        update_ep_fn = getattr(
                            self.runner, "update_ep_active_extra_replicas", None
                        )
                        if callable(update_ep_fn) and getattr(self.runner, "ep_plan", None) is not None:
                            update_ep_fn(
                                int(header.num_encoder_tokens),
                                participating_nodes=max(1, int(header.encoder_graph_bucket)),
                            )
                        gpu_exec_us = max(1, (time.perf_counter_ns() - t_ep0) // 1000)
                        self._complete_step(header.step_id, [], gpu_exec_us, watched_count)
                        continue
                    if header.opcode != OPCODE_NORMAL_STEP:
                        raise RuntimeError(f"unsupported step opcode {header.opcode}")
                    overlap_flags = header.flags & (
                        STEP_FLAG_DEVICE_TOKENS | STEP_FLAG_NEXT_PREPUBLISHED
                    )
                    is_decode = (header.flags & STEP_FLAG_DECODE_ONLY) != 0
                    if not pipelined:
                        if overlap_flags != 0:
                            raise RuntimeError(
                                f"step {header.step_id} set overlap flags {overlap_flags:#x} "
                                f"on non-pipelined runner {type(self.runner).__name__}"
                            )
                        if not is_decode:
                            self._prefill_runahead.before_launch()
                        outputs, gpu_exec_us = self.runner.execute(plan, header)
                        if not is_decode:
                            self._prefill_runahead.after_launch()
                        self._observe_step_warmup(
                            header,
                            spies,
                            cache_baselines,
                            step_warmup_cache,
                            prev_triton_recomps,
                        )
                        self._complete_step(header.step_id, outputs, gpu_exec_us, watched_count)
                        continue
                    pp_1f1b_step = (
                        pp_size > 1
                        and (header.flags & STEP_FLAG_DEVICE_TOKENS) == 0
                        and (
                            (header.flags & STEP_FLAG_NEXT_PREPUBLISHED) != 0
                            or pending is not None
                        )
                    )
                    if not is_decode and overlap_flags != 0 and not pp_1f1b_step:
                        raise RuntimeError(
                            f"non-decode step {header.step_id} must not set overlap flags "
                            f"{overlap_flags:#x}"
                        )
                    if pending is not None and not is_decode and not pp_1f1b_step:
                        # Only decode (or PP=2 1F1B verify) steps double-buffer host staging.
                        self._finish_pending(pending, watched_count)
                        pending = None
                    will_defer = (header.flags & STEP_FLAG_NEXT_PREPUBLISHED) != 0 and (
                        pp_size == 1 or is_first_pp
                    )
                    # Synchronous non-decode steps (e.g. MTP verify / prefill with pending=None
                    # and NEXT_PREPUBLISHED=0) drain immediately inside `_finish_pending`, so
                    # recording/querying a second runahead device event is pure host/stream waste.
                    need_runahead_guard = (
                        not is_decode
                        and not pp_1f1b_step
                        and (pending is not None or will_defer)
                    )
                    if need_runahead_guard or (
                        not is_decode
                        and not pp_1f1b_step
                        and self._prefill_runahead.in_flight_depth > 0
                    ):
                        self._prefill_runahead.before_launch()
                    launched = self.runner.launch(plan, header)
                    if need_runahead_guard:
                        self._prefill_runahead.after_launch()
                    self._observe_step_warmup(
                        header,
                        spies,
                        cache_baselines,
                        step_warmup_cache,
                        prev_triton_recomps,
                    )
                    if pending is not None:
                        # The GPU already has this step queued behind the pending one.
                        self._finish_pending(pending, watched_count)
                        pending = None
                    if will_defer:
                        pending = (header.step_id, launched)
                        continue
                    self._finish_pending((header.step_id, launched), watched_count)
                recompiled = [
                    f"{name}={spy.call_count}" for name, spy in spies if spy.call_count != 0
                ]
                recompiled_total = sum(spy.call_count for _, spy in spies)
                for name, krn, base_len in cache_baselines:
                    delta = max(
                        0,
                        sum(len(dc[0]) for dc in krn.device_caches.values()) - base_len,
                    )
                    if delta != 0:
                        recompiled.append(f"{name}={delta}")
                        recompiled_total += delta
                if self.args.rank == 0:
                    print(
                        f"TRITON_RECOMPILATIONS={recompiled_total} WATCHED_KERNELS={watched_count}",
                        flush=True,
                    )
                if recompiled:
                    print(
                        f"rank {self.args.rank}: runtime step triggered unexpected Triton JIT "
                        f"recompilation: {', '.join(recompiled)}",
                        flush=True,
                    )
                    return 1
                return 0
        finally:
            if was_gc_enabled:
                gc.enable()

    def report_error(self, error: BaseException) -> None:
        print(f"rank {self.args.rank}: {type(error).__name__}: {error}", flush=True)
        traceback.print_exc()
        if self._is_result_rank and self.current_step > 0 and self.last_step < self.current_step:
            self.bridge.result(self.current_step).write(
                step_id=self.current_step,
                gpu_exec_us=0,
                status_code=1,
                outputs=[],
            )
        self.last_step = self.current_step
        self._write_state(status=WORKER_STATUS_ERROR, error_code=1)
        os.eventfd_write(self.args.done_fd, 1)

    def close(self, *, abort: bool = False) -> None:
        self._stop_watchdog()
        runahead = getattr(self, "_prefill_runahead", None)
        try:
            if abort:
                # Signal/abort the runner first so stuck SHM collectives unblock before
                # tearing down driver event handles without blocking on cuEventSynchronize.
                try:
                    if self.runner is not None:
                        try:
                            self.runner.close(abort=True)
                        except TypeError:
                            self.runner.close()
                finally:
                    if runahead is not None:
                        runahead.close(abort=True)
            else:
                try:
                    if runahead is not None:
                        runahead.close(abort=False)
                finally:
                    if self.runner is not None:
                        try:
                            self.runner.close(abort=False)
                        except TypeError:
                            self.runner.close()
        finally:
            tracer = getattr(self, "_step_tracer", None)
            if tracer is not None:
                tracer.flush()
            self.bridge.close()
            os.close(self.args.plan_fd)
            os.close(self.args.done_fd)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="xengine sm_120 GPU worker")
    parser.add_argument("--shm-name", required=True)
    parser.add_argument("--shm-fd", default=-1, type=int)
    parser.add_argument("--rank", required=True, type=int)
    parser.add_argument("--plan-fd", required=True, type=int)
    parser.add_argument("--done-fd", required=True, type=int)
    parser.add_argument("--allreduce-name", required=True)
    parser.add_argument("--dist-init-file", required=True)
    parser.add_argument("--hidden-size", required=True, type=int)
    parser.add_argument("--output-features", required=True, type=int)
    parser.add_argument("--router-experts", required=True, type=int)
    parser.add_argument("--router-top-k", required=True, type=int)
    parser.add_argument("--allreduce-blocks", required=True, type=int)
    parser.add_argument("--allreduce-threads", required=True, type=int)
    parser.add_argument("--allreduce-blocks-explicit", action="store_true")
    parser.add_argument("--allreduce-threads-explicit", action="store_true")
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--num-kv-pages", default=32768, type=int)
    parser.add_argument("--adaptive-wheel", nargs=2, metavar=("PATH", "SHA256"))
    return parser.parse_args()


def main() -> int:
    _set_parent_death_signal()
    _install_signal_handlers()
    args = _parse_args()
    if args.adaptive_wheel:
        from xengine_worker.wheel_identity import verify_worker_wheel

        verify_worker_wheel(*args.adaptive_wheel)
    base_triton_cache = os.environ.get("TRITON_CACHE_DIR", "").strip()
    if not base_triton_cache:
        base_triton_cache = os.path.join(os.path.expanduser("~"), ".triton", "cache")
    rank_suffix = f"rank_{args.rank}"
    if os.path.basename(base_triton_cache.rstrip("/")) != rank_suffix:
        os.environ["TRITON_CACHE_DIR"] = os.path.join(base_triton_cache, rank_suffix)
    runtime = None
    aborted = False
    try:
        runtime = RuntimeLoop(args)
        return runtime.run()
    except _SignalTermination as sig_exc:
        aborted = True
        print(f"rank {args.rank}: {sig_exc}, tearing down cleanly", flush=True)
        return 1
    except BaseException as error:
        aborted = True
        if runtime is not None:
            runtime.report_error(error)
        else:
            print(
                f"rank {args.rank} worker initialization failed: {type(error).__name__}: {error}",
                flush=True,
            )
            traceback.print_exc()
        return 1
    finally:
        if runtime is not None:
            runtime.close(abort=aborted)


if __name__ == "__main__":
    raise SystemExit(main())
