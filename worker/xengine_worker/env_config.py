# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Centralized, typed parser for `XENGINE_*` worker runtime environment variables.

Every runtime knob read during worker startup, P2P probing, or SM120/SAIL kernel setup
is declared and validated here (and in `sm120_config` / `sail_config`) so effective
values can be logged once at startup and audited without scattered `os.environ` reads.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, replace
import os

from xengine_worker.ascend_config import (
    VALID_ASCEND_HCCL_MODES as VALID_ASCEND_HCCL_MODES,
    VALID_ASCEND_MOE_BACKENDS as VALID_ASCEND_MOE_BACKENDS,
    VALID_ASCEND_SPARSE_ATTN_BACKENDS as VALID_ASCEND_SPARSE_ATTN_BACKENDS,
    AscendRuntimeConfig as AscendRuntimeConfig,
)
from xengine_worker.dcu_config import (
    VALID_DCU_AR_ALGOS as VALID_DCU_AR_ALGOS,
    VALID_DCU_ATTN_BACKENDS as VALID_DCU_ATTN_BACKENDS,
    VALID_DCU_FP8_MODES as VALID_DCU_FP8_MODES,
    VALID_DCU_GEMM_BACKENDS as VALID_DCU_GEMM_BACKENDS,
    VALID_DCU_MOE_BACKENDS as VALID_DCU_MOE_BACKENDS,
    DcuRuntimeConfig as DcuRuntimeConfig,
)
from xengine_worker.policy_artifact import (
    PolicyLoadResult as PolicyLoadResult,
    RuntimeEnvironmentFingerprint as RuntimeEnvironmentFingerprint,
)
from xengine_worker.sail_config import (
    VALID_SAIL_BACKENDS as VALID_SAIL_BACKENDS,
    VALID_SAIL_ENGRAM_INDEXER_BACKENDS as VALID_SAIL_ENGRAM_INDEXER_BACKENDS,
    VALID_SAIL_GDN_STATE_DTYPES as VALID_SAIL_GDN_STATE_DTYPES,
    VALID_SAIL_LM_HEAD_DTYPES as VALID_SAIL_LM_HEAD_DTYPES,
    VALID_SAIL_MHC_BACKENDS as VALID_SAIL_MHC_BACKENDS,
    VALID_SAIL_MOE_PREFILL_BACKENDS as VALID_SAIL_MOE_PREFILL_BACKENDS,
    VALID_SAIL_MOE_ROUTER_MODES as VALID_SAIL_MOE_ROUTER_MODES,
    VALID_SAIL_QKV_FUSION_MODES as VALID_SAIL_QKV_FUSION_MODES,
    VALID_SAIL_SPARSE_ATTN_BACKENDS as VALID_SAIL_SPARSE_ATTN_BACKENDS,
    VALID_WORKER_BACKENDS as VALID_WORKER_BACKENDS,
    SailRuntimeConfig as SailRuntimeConfig,
    resolve_sail_allreduce_grid as resolve_sail_allreduce_grid,
    validate_sail_allreduce_grid as validate_sail_allreduce_grid,
)
from xengine_worker.sm120_config import (
    VALID_NVFP4_ACT_MODES as VALID_NVFP4_ACT_MODES,
    VALID_QWEN_GDN_DECODE_MODES as VALID_QWEN_GDN_DECODE_MODES,
    VALID_QWEN_GDN_PREFILL_MODES as VALID_QWEN_GDN_PREFILL_MODES,
    VALID_QWEN_GDN_STATE_DTYPES as VALID_QWEN_GDN_STATE_DTYPES,
    Sm120RuntimeConfig as Sm120RuntimeConfig,
    parse_qwen_fused_gdn_enabled as parse_qwen_fused_gdn_enabled,
    parse_qwen_gdn_decode_mode as parse_qwen_gdn_decode_mode,
    parse_qwen_gdn_prefill_mode as parse_qwen_gdn_prefill_mode,
    parse_qwen_gdn_state_dtype as parse_qwen_gdn_state_dtype,
)

VALID_SPEC_METHODS: frozenset[str] = frozenset({"none", "ngram", "dspark", "mtp", "dfly2", "dfly"})
VALID_P2P_MODES: frozenset[str] = frozenset(
    {"auto", "0", "off", "false", "disable", "disabled", "force"}
)
VALID_KV_DRAM_CODECS: frozenset[str] = frozenset({"none", "rans_gpu", "lossless", "int8"})
VALID_EP_PLACEMENT_SCOPES: frozenset[str] = frozenset({"group", "node"})
DEFAULT_MIN_PXB_BI_GBPS: float = 25.0


def env_flag(
    name: str,
    *,
    default: bool = True,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Parse a boolean `XENGINE_*` flag (`0`/`false`/`no`/`off` -> `False`)."""
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def env_int(
    name: str,
    default: int,
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Parse an integer `XENGINE_*` variable, falling back to `default` if unset/blank."""
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def env_optional_int(
    name: str,
    *,
    environ: Mapping[str, str] | None = None,
) -> int | None:
    """Parse an optional integer `XENGINE_*` override (`None` if unset/blank)."""
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not raw.strip():
        return None
    return int(raw.strip())


def env_float(
    name: str,
    default: float,
    *,
    environ: Mapping[str, str] | None = None,
) -> float:
    """Parse a float `XENGINE_*` variable, falling back to `default` if unset/blank."""
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _qwen4_stable_bfp_rows(env: Mapping[str, str]) -> bool:
    key = "XENGINE_QWEN4_STABLE_BFP_ROWS"
    value = env.get(key, "").strip().lower()
    if value in ("", "0", "off", "false", "no"):
        return False
    if value in ("1", "on", "true", "yes"):
        return True
    raise ValueError(f"Unsupported {key}={value!r}, expected 0/off or 1/on")


def parse_pxb_bfp_mode(environ: Mapping[str, str] | None = None) -> int:
    """Parse `XENGINE_SHM_ENABLE_PXB_BFP` (`0`/`off`, `1`/`on` hybrid, or `2` Stage-1-only)."""
    env = os.environ if environ is None else environ
    raw = env.get("XENGINE_SHM_ENABLE_PXB_BFP")
    if raw is None or not raw.strip():
        return 1
    token = raw.strip().lower()
    if token in ("0", "false", "no", "off"):
        return 0
    if token in ("1", "true", "yes", "on"):
        return 1
    if token == "2":
        return 2
    raise ValueError(
        f"Unsupported XENGINE_SHM_ENABLE_PXB_BFP={raw!r}; expected 0/false/off, 1/true/on, or 2"
    )


def _parse_qwen4_ple_offload(environ: Mapping[str, str] | None = None) -> str:
    """Parse `XENGINE_QWEN4_PLE_OFFLOAD` (`auto`, `on`, or `off`)."""
    env = os.environ if environ is None else environ
    raw = env.get("XENGINE_QWEN4_PLE_OFFLOAD")
    if raw is None or not raw.strip():
        return "auto"
    token = raw.strip().lower()
    if token == "auto":
        return "auto"
    if token in ("1", "true", "yes", "on"):
        return "on"
    if token in ("0", "false", "no", "off"):
        return "off"
    raise ValueError(
        f"Unsupported XENGINE_QWEN4_PLE_OFFLOAD={raw!r}; expected auto, 0/false/off, or 1/true/on"
    )


def _parse_qwen4_expert_offload_layers(environ: Mapping[str, str] | None = None) -> int:
    """Parse `XENGINE_QWEN4_EXPERT_OFFLOAD_LAYERS` (`auto` -> -1, or non-negative layer count)."""
    env = os.environ if environ is None else environ
    raw = env.get("XENGINE_QWEN4_EXPERT_OFFLOAD_LAYERS")
    if raw is None or not raw.strip():
        return -1
    token = raw.strip().lower()
    if token == "auto":
        return -1
    try:
        val = int(token)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported XENGINE_QWEN4_EXPERT_OFFLOAD_LAYERS={raw!r}; expected auto or integer >= 0"
        ) from exc
    if val < 0:
        raise ValueError(f"XENGINE_QWEN4_EXPERT_OFFLOAD_LAYERS must be >= 0 (got {val})")
    return val


@dataclass(frozen=True)
class WorkerRuntimeConfig:
    """Typed snapshot of effective `XENGINE_*` worker runtime configuration."""

    # Serving / Speculative Decoding / Context / APC
    spec_method: str = "none"
    num_spec_tokens: int = 0
    max_spec_batch_size: int = 0
    spec_high_batch_threshold: int = 0
    spec_high_batch_tokens: int = 0
    max_model_len: int = 32768
    num_recurrent_checkpoints: int = 0
    dram_kv_blocks: int = 0
    dram_skip_swa: bool = True
    kv_dram_codec: str = "none"
    swa_kv_pages: int = 0
    kv_budget_fraction: float = 0.0
    auto_swa_pages: bool = False
    enable_sm_h2d: bool = True
    enable_driver_batch_memcpy: bool = True
    enable_vmm_peer_arena: bool = False
    prefill_runahead_depth: int = 2
    disable_verify_graphs: bool = False
    disable_draft_graphs: bool = False
    enable_fused_spec_graph: bool = True
    dspark_conf_threshold: float = 0.0

    # Collectives & PCIe Topology
    p2p_mode: str = "auto"
    p2p_min_pxb_bi_gbps: float = DEFAULT_MIN_PXB_BI_GBPS
    shm_enable_pxb_p2p: bool = True
    shm_pxb_bfp_mode: int = 1
    qwen4_stable_bfp_rows: bool = False
    shm_max_ar_numel: int | None = None
    shm_max_ag_numel: int | None = None

    # SM120 / `b12x` / DeepSeek-V4.1 / FlashInfer Attention
    sm120_policy_path: str = ""
    enable_b12x: bool = True
    explicit_enable_b12x: bool = False
    require_b12x: bool = False
    require_sm120_exp: bool = False
    enable_sm120_dsa_decode: bool = True
    enable_sm120_candidate_mqa: bool = True
    enable_topk_canon: bool = True
    enable_sm12x_mega_gate: bool = True
    mega_gate_min_tokens: int = 1
    mega_gate_enable_pdl: bool = False
    enable_sm120_mhc_overlap: bool = True
    enable_sm120_fuse_mhc_ar: bool = True
    enable_sm120_mla_rope_prefetch: bool = True
    prefill_tbo_min_tokens: int = 6144
    explicit_prefill_tbo_min_tokens: bool = False
    prefill_tbo_min_ctx: int = 0
    prefill_tbo_ar_blocks: int = 24
    pipeline_parallel_size: int = 1
    pp_prefill_microbatches: int = 4
    pp_engram_gpu_layers: int = 1
    engram_gpu_layers: int = 1
    b12x_compat_dir: str = ""
    b12x_cache_dir: str | None = None
    b12x_autotune: bool = True
    nvfp4_act_mode: str = "a4"
    sm120_fp8_fmha_zero_c_qk: bool = True
    sm120_fp8_fmha_score_recycling: bool = False
    sm120_nvfp4_legacy_preprocess: bool = False

    # Qwen3.5 Gated DeltaNet
    qwen_enable_fused_gdn: bool = True
    qwen_gdn_decode_mode: str = "auto"

    # T-Head PPU-ZW810E / SAIL backend & Evolith-approved policy knobs
    backend: str = "auto"
    sail_policy_path: str = ""
    sail_ar_blocks: int = 8
    sail_ar_threads: int = 256
    sail_ar_oneshot_max_bytes: int = 131072
    sail_ar_pccl_min_bytes: int = 67108864
    sail_moe_gemv_max_rows: int = 16
    sail_moe_gemv_threads: int = 256
    sail_moe_block_m: int = 32
    sail_moe_num_warps: int = 4
    sail_moe_prefill_backend: str = "triton_grouped"
    sail_sparse_attn_backend: str = "auto"
    sail_mhc_split_k: int = 1
    sail_mhc_fused_max_rows: int = 16
    sail_qkv_fusion_mode: str = "separate"
    sail_engram_indexer_backend: str = "eager_py"
    sail_lm_head_dtype: str = "fp32"
    sail_ar_fuse_mhc_post: int = 0
    sail_moe_router_mode: str = "fp32"
    sail_mhc_backend: str = "legacy_2pass"
    sail_longctx_graphs: int = 0
    sail_ar_algo: str = "flat"
    sail_indexer_candidate_sparse: int = 0
    sail_gdn_state_dtype: str = "auto"
    sail_observe_path: str = ""
    qwen4_disable_sparse_indexer: bool = False
    qwen4_mtp_max_batch_size: int = 0
    qwen4_ple_offload: str = "auto"
    qwen4_expert_offload_layers: int = -1
    disable_vision: bool = False
    dsv41_host_expert_layers: int = 0
    dsv41_stage_min_rows: int = 0
    dsv41_pxb_prefill: bool = False
    dsv41_stable_prefill: bool = False
    dsv41_decode_clusters: int = 0
    dsv41_tail_graphs: int = 0
    dsv41_host_embedding: bool = False
    dsv41_sm120_graph_max_len: int = 32768
    explicit_dsv41_sm120_graph_max_len: bool = False
    ep_placement_scope: str = "group"
    ep_active_extra_replicas: int = 0
    shared_l2_backend: str = ""
    shared_l2_master: str = ""
    shared_l2_metadata_server: str = ""
    shared_l2_protocol: str = "rdma"
    shared_l2_rdma_devices: str = ""
    shared_l2_local_hostname: str = ""
    shared_l2_segment_mb: int = 4096
    shared_l2_local_buffer_mb: int = 512
    shared_l2_model_key: str = "default"
    shared_l2_min_pull_tokens: int = 512
    hy4_engram_host_offload: bool = True
    hy4_enable_fused_ihc: bool = True

    # Execution-path audit & fingerprinted policy validation
    exec_audit_path: str = ""
    step_trace_path: str = ""
    policy_strict_source: bool = True
    sail_policy_load_result: PolicyLoadResult | None = None
    sm120_policy_load_result: PolicyLoadResult | None = None

    # Huawei Ascend 910C (CANN / torch_npu)
    ascend_enable_npugraph: bool = True
    ascend_hccl_op_expansion_mode: str = "AIV"
    ascend_sparse_attn_backend: str = "auto"
    ascend_moe_backend: str = "auto"
    ascend_use_nz_weights: bool = True
    ascend_w8a8_attn: bool | None = None
    ascend_enable_ascendc_ops: bool = True
    ascend_enable_mix_mla: bool = True
    ascend_enable_mix_sparse_prefill: bool = True
    ascend_enable_indexer_topk: bool = True
    ascend_enable_dp_attn: bool = True
    ascend_dp_size: int = 0
    ascend_enable_mega_moe: bool = True
    ascend_enable_mega_w4a8: bool = True
    ascend_enable_mega_shared_fusion: bool = True
    ascend_enable_mxfp8_dense: bool = True
    ascend_enable_mxfp4_gmm: bool = True
    ascend_enable_ep8_sp_moe: bool = True
    ascend_ep8_sp_moe_min_rows: int = 32
    ascend_enable_kv_fp8: bool = False
    ascend_enable_engram_cpu_offload: bool = False
    ascend_aux_aiv_cap: int | None = None
    ascend_enable_cube_moe: bool = False
    ascend_enable_cube_w4a8_moe: bool = False
    ascend_ep_size: int = 1
    ascend_flash_offload_hot_pages: int = 0
    ascend_allow_synthetic_weights: bool = False
    ascend_observe_path: str = ""
    ascend_graph_tiers: tuple[int, ...] = (256, 512, 2048, 4096, 8192, 16384, 32768, 65536)
    ascend_no_aclnn: bool = False
    ascend_aot_ops_lib: str = ""
    ascend_p2p_bootstrap_mode: str = "auto"
    ascend_scheduler_attention_dp_width: int = 0

    # Hygon DCU BW1000 (DTK / HIP / gfx936)
    dcu_policy_path: str = ""
    dcu_gfx_arch: str = "gfx936"
    dcu_ar_algo: str = "hsw_piecewise"
    dcu_ar_blocks: int = 16
    dcu_ar_threads: int = 256
    dcu_ar_oneshot_max_bytes: int = 65536
    dcu_ar_twoshot_max_bytes: int = 8388608
    dcu_ar_fuse_rmsnorm_min_rows: int = 8
    dcu_gemm_backend: str = "auto"
    dcu_skinny_gemv_max_m: int = 8
    dcu_fp8_dequant_mode: str = "lds_lut_dequant"
    dcu_moe_backend: str = "auto"
    dcu_attn_backend: str = "auto"
    dcu_enable_hip_graph: bool = True
    dcu_enable_tilelang: bool = False
    dcu_enable_dushmem: bool = False
    dcu_allow_synthetic_weights: bool = False
    dcu_observe_path: str = ""
    dcu_policy_load_result: PolicyLoadResult | None = None

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        current_env: RuntimeEnvironmentFingerprint | None = None,
    ) -> WorkerRuntimeConfig:
        env = os.environ if environ is None else environ

        spec_method = env.get("XENGINE_SPEC_METHOD", "none").strip() or "none"
        if spec_method == "dfly":
            spec_method = "dfly2"
        if spec_method not in VALID_SPEC_METHODS:
            raise ValueError(
                f"Unsupported XENGINE_SPEC_METHOD={spec_method!r}; "
                f"expected one of {sorted(VALID_SPEC_METHODS)}"
            )
        num_spec_tokens = env_int("XENGINE_NUM_SPEC_TOKENS", 0, environ=env)
        if spec_method != "none" and not 1 <= num_spec_tokens <= 7:
            raise ValueError("XENGINE_NUM_SPEC_TOKENS must be in 1..=7")
        if spec_method == "none" and not 0 <= num_spec_tokens <= 7:
            raise ValueError("XENGINE_NUM_SPEC_TOKENS must be in 0..=7")
        max_spec_batch_size = env_int("XENGINE_MAX_SPEC_BATCH_SIZE", 0, environ=env)
        if max_spec_batch_size < 0:
            raise ValueError(
                f"XENGINE_MAX_SPEC_BATCH_SIZE must be >= 0 (got {max_spec_batch_size})"
            )
        spec_high_batch_threshold = env_int("XENGINE_SPEC_HIGH_BATCH_THRESHOLD", 0, environ=env)
        if spec_high_batch_threshold < 0:
            raise ValueError(
                f"XENGINE_SPEC_HIGH_BATCH_THRESHOLD must be >= 0 (got {spec_high_batch_threshold})"
            )
        spec_high_batch_tokens = env_int("XENGINE_SPEC_HIGH_BATCH_TOKENS", 0, environ=env)
        if not 0 <= spec_high_batch_tokens <= 7:
            raise ValueError(
                f"XENGINE_SPEC_HIGH_BATCH_TOKENS must be in 0..=7 (got {spec_high_batch_tokens})"
            )

        max_model_len = env_int("XENGINE_MAX_MODEL_LEN", 32768, environ=env)
        if max_model_len <= 0:
            raise ValueError(f"XENGINE_MAX_MODEL_LEN must be > 0 (got {max_model_len})")

        num_recurrent_checkpoints = env_int("XENGINE_NUM_RECURRENT_CHECKPOINTS", 0, environ=env)
        if not 0 <= num_recurrent_checkpoints <= 255:
            raise ValueError(
                "XENGINE_NUM_RECURRENT_CHECKPOINTS must be in 0..=255 "
                f"(got {num_recurrent_checkpoints})"
            )

        dram_kv_blocks = env_int("XENGINE_DRAM_KV_BLOCKS", 0, environ=env)
        if dram_kv_blocks < 0:
            raise ValueError(f"XENGINE_DRAM_KV_BLOCKS must be >= 0 (got {dram_kv_blocks})")
        dram_skip_swa = env_flag("XENGINE_DRAM_SKIP_SWA", default=True, environ=env)
        kv_dram_codec = env.get("XENGINE_KV_DRAM_CODEC", "none").strip().lower() or "none"
        if kv_dram_codec not in VALID_KV_DRAM_CODECS:
            raise ValueError(
                f"Unsupported XENGINE_KV_DRAM_CODEC={kv_dram_codec!r}; "
                f"expected one of {sorted(VALID_KV_DRAM_CODECS)}"
            )
        swa_kv_pages = env_int("XENGINE_SWA_KV_PAGES", 0, environ=env)
        if swa_kv_pages < 0:
            raise ValueError(f"XENGINE_SWA_KV_PAGES must be >= 0 (got {swa_kv_pages})")
        enable_sm_h2d = env_flag("XENGINE_ENABLE_SM_H2D", default=True, environ=env)
        enable_driver_batch_memcpy = env_flag(
            "XENGINE_ENABLE_DRIVER_BATCH_MEMCPY", default=True, environ=env
        )
        enable_vmm_peer_arena = env_flag("XENGINE_ENABLE_VMM_PEER_ARENA", default=False, environ=env)
        prefill_runahead_depth = env_int("XENGINE_PREFILL_RUNAHEAD_DEPTH", 2, environ=env)
        if prefill_runahead_depth < 0:
            raise ValueError(
                f"XENGINE_PREFILL_RUNAHEAD_DEPTH must be >= 0 (got {prefill_runahead_depth})"
            )

        p2p_mode = env.get("XENGINE_P2P_MODE", "auto").strip().lower() or "auto"
        if p2p_mode not in VALID_P2P_MODES:
            raise ValueError(
                f"Unsupported XENGINE_P2P_MODE={p2p_mode!r}; "
                f"expected one of {sorted(VALID_P2P_MODES)}"
            )
        p2p_min_pxb_bi_gbps = env_float(
            "XENGINE_P2P_MIN_PXB_BI_GBPS", DEFAULT_MIN_PXB_BI_GBPS, environ=env
        )
        if p2p_min_pxb_bi_gbps < 0.0:
            raise ValueError(
                f"XENGINE_P2P_MIN_PXB_BI_GBPS must be >= 0.0 (got {p2p_min_pxb_bi_gbps})"
            )

        shm_max_ar_numel = env_optional_int("XENGINE_SHM_MAX_AR_NUMEL", environ=env)
        if shm_max_ar_numel is not None and shm_max_ar_numel < 0:
            raise ValueError(f"XENGINE_SHM_MAX_AR_NUMEL must be >= 0 (got {shm_max_ar_numel})")
        shm_max_ag_numel = env_optional_int("XENGINE_SHM_MAX_AG_NUMEL", environ=env)
        if shm_max_ag_numel is not None and shm_max_ag_numel < 0:
            raise ValueError(f"XENGINE_SHM_MAX_AG_NUMEL must be >= 0 (got {shm_max_ag_numel})")

        pipeline_parallel_size = env_int("XENGINE_PIPELINE_PARALLEL_SIZE", 1, environ=env)
        if pipeline_parallel_size not in (1, 2):
            raise ValueError(
                f"XENGINE_PIPELINE_PARALLEL_SIZE must be 1 or 2 (got {pipeline_parallel_size})"
            )
        pp_prefill_microbatches = env_int("XENGINE_PP_PREFILL_MICROBATCHES", 4, environ=env)
        if pp_prefill_microbatches < 1:
            raise ValueError(
                f"XENGINE_PP_PREFILL_MICROBATCHES must be >= 1 (got {pp_prefill_microbatches})"
            )
        pp_engram_gpu_layers = env_int("XENGINE_PP_ENGRAM_GPU_LAYERS", 1, environ=env)
        if pp_engram_gpu_layers < 0:
            raise ValueError(
                f"XENGINE_PP_ENGRAM_GPU_LAYERS must be >= 0 (got {pp_engram_gpu_layers})"
            )
        engram_gpu_layers = env_int("XENGINE_ENGRAM_GPU_LAYERS", pp_engram_gpu_layers, environ=env)
        if engram_gpu_layers < 0:
            raise ValueError(f"XENGINE_ENGRAM_GPU_LAYERS must be >= 0 (got {engram_gpu_layers})")
        dspark_conf_threshold = env_float("XENGINE_DSPARK_CONF_THRESHOLD", 0.0, environ=env)
        if not 0.0 <= dspark_conf_threshold < 1.0:
            raise ValueError(
                f"XENGINE_DSPARK_CONF_THRESHOLD must be in [0.0, 1.0) (got {dspark_conf_threshold})"
            )

        backend = env.get("XENGINE_BACKEND", "auto").strip().lower() or "auto"
        if backend not in VALID_WORKER_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_BACKEND={backend!r}; "
                f"expected one of {sorted(VALID_WORKER_BACKENDS)}"
            )
        exec_audit_path = env.get("XENGINE_EXEC_AUDIT_PATH", "").strip()
        step_trace_path = env.get("XENGINE_STEP_TRACE_PATH", "").strip()
        policy_strict_source = env_flag("XENGINE_POLICY_STRICT_SOURCE", default=True, environ=env)
        sm120 = Sm120RuntimeConfig.from_env(
            env,
            current_env=current_env,
            strict_source=policy_strict_source,
        )
        sail = SailRuntimeConfig.from_env(
            env,
            current_env=current_env,
            strict_source=policy_strict_source,
        )
        ascend = AscendRuntimeConfig.from_env(env)
        dcu = DcuRuntimeConfig.from_env(
            env,
            current_env=current_env,
            strict_source=policy_strict_source,
        )

        qwen4_mtp_max_batch_size = env_int("XENGINE_QWEN4_MTP_MAX_BATCH_SIZE", 0, environ=env)
        if qwen4_mtp_max_batch_size < 0:
            raise ValueError(
                f"XENGINE_QWEN4_MTP_MAX_BATCH_SIZE must be >= 0 (got {qwen4_mtp_max_batch_size})"
            )
        explicit_graph_limit = "XENGINE_DSV41_SM120_GRAPH_MAX_LEN" in env
        graph_limit = env.get("XENGINE_DSV41_SM120_GRAPH_MAX_LEN", "32768").strip()
        if graph_limit not in ("32768", "65536", "131072"):
            raise ValueError("XENGINE_DSV41_SM120_GRAPH_MAX_LEN must be 32768, 65536 or 131072")
        host_embedding = env.get("XENGINE_DSV41_HOST_EMBEDDING", "0").strip()
        if host_embedding not in ("0", "1"):
            raise ValueError("XENGINE_DSV41_HOST_EMBEDDING must be 0 or 1")
        pxb_prefill = env_int("XENGINE_DSV41_PXB_PREFILL", 0, environ=env)
        if pxb_prefill not in (0, 1):
            raise ValueError("XENGINE_DSV41_PXB_PREFILL must be 0 or 1")
        decode_clusters = env_int("XENGINE_DSV41_DECODE_CLUSTERS", 0, environ=env)
        if decode_clusters < 0:
            raise ValueError("XENGINE_DSV41_DECODE_CLUSTERS must be nonnegative")
        stable_prefill = env_int("XENGINE_DSV41_STABLE_PREFILL", 0, environ=env)
        if stable_prefill not in (0, 1):
            raise ValueError("XENGINE_DSV41_STABLE_PREFILL must be 0 or 1")
        if stable_prefill and env.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT") != "1":
            raise ValueError("XENGINE_DSV41_STABLE_PREFILL requires B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1")
        if decode_clusters and env.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT") != "1":
            raise ValueError("XENGINE_DSV41_DECODE_CLUSTERS requires B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1")
        tail_graphs = env_int("XENGINE_DSV41_TAIL_GRAPHS", 0, environ=env)
        if not 0 <= tail_graphs <= 8:
            raise ValueError("XENGINE_DSV41_TAIL_GRAPHS must be in 0..=8")
        stage_rows = env_int("XENGINE_DSV41_STAGE_MIN_ROWS", 0, environ=env)
        if stage_rows < 0:
            raise ValueError("XENGINE_DSV41_STAGE_MIN_ROWS must be >= 0")
        host_layers = env_int("XENGINE_DSV41_HOST_EXPERT_LAYERS", 0, environ=env)
        if host_layers < 0:
            raise ValueError("XENGINE_DSV41_HOST_EXPERT_LAYERS must be >= 0")
        ep_placement_scope = env.get("XENGINE_EP_PLACEMENT_SCOPE", "group").strip().lower() or "group"
        if ep_placement_scope not in VALID_EP_PLACEMENT_SCOPES:
            raise ValueError(
                f"Unsupported XENGINE_EP_PLACEMENT_SCOPE={ep_placement_scope!r}; "
                f"expected one of {sorted(VALID_EP_PLACEMENT_SCOPES)}"
            )
        ep_active_extra_replicas = env_int("XENGINE_EP_ACTIVE_EXTRA_REPLICAS", 0, environ=env)
        if ep_active_extra_replicas < 0:
            raise ValueError(
                f"XENGINE_EP_ACTIVE_EXTRA_REPLICAS must be >= 0 (got {ep_active_extra_replicas})"
            )

        return cls(
            spec_method=spec_method,
            num_spec_tokens=num_spec_tokens,
            max_spec_batch_size=max_spec_batch_size,
            spec_high_batch_threshold=spec_high_batch_threshold,
            spec_high_batch_tokens=spec_high_batch_tokens,
            max_model_len=max_model_len,
            num_recurrent_checkpoints=num_recurrent_checkpoints,
            dram_kv_blocks=dram_kv_blocks,
            dram_skip_swa=dram_skip_swa,
            kv_dram_codec=kv_dram_codec,
            swa_kv_pages=swa_kv_pages,
            kv_budget_fraction=env_float("XENGINE_INTERNAL_KV_BUDGET", 0.0, environ=env),
            auto_swa_pages=env_flag("XENGINE_INTERNAL_AUTO_SWA", default=False, environ=env),
            enable_sm_h2d=enable_sm_h2d,
            enable_driver_batch_memcpy=enable_driver_batch_memcpy,
            enable_vmm_peer_arena=enable_vmm_peer_arena,
            prefill_runahead_depth=prefill_runahead_depth,
            disable_verify_graphs=env_flag(
                "XENGINE_DISABLE_VERIFY_GRAPHS", default=False, environ=env
            ),
            disable_draft_graphs=env_flag("XENGINE_DISABLE_DRAFT_GRAPHS", default=False, environ=env),
            enable_fused_spec_graph=env_flag(
                "XENGINE_ENABLE_FUSED_SPEC_GRAPH", default=True, environ=env
            ),
            dspark_conf_threshold=dspark_conf_threshold,
            p2p_mode=p2p_mode,
            p2p_min_pxb_bi_gbps=p2p_min_pxb_bi_gbps,
            shm_enable_pxb_p2p=env_flag("XENGINE_SHM_ENABLE_PXB_P2P", default=True, environ=env),
            shm_pxb_bfp_mode=parse_pxb_bfp_mode(env),
            qwen4_stable_bfp_rows=_qwen4_stable_bfp_rows(env),
            shm_max_ar_numel=shm_max_ar_numel,
            shm_max_ag_numel=shm_max_ag_numel,
            sm120_policy_path=sm120.policy_path,
            enable_b12x=sm120.enable_b12x,
            explicit_enable_b12x=sm120.explicit_enable_b12x,
            require_b12x=sm120.require_b12x,
            require_sm120_exp=sm120.require_sm120_exp,
            enable_sm120_dsa_decode=sm120.enable_sm120_dsa_decode,
            enable_sm120_candidate_mqa=sm120.enable_sm120_candidate_mqa,
            enable_topk_canon=sm120.enable_topk_canon,
            enable_sm12x_mega_gate=sm120.enable_sm12x_mega_gate,
            mega_gate_min_tokens=sm120.mega_gate_min_tokens,
            mega_gate_enable_pdl=sm120.mega_gate_enable_pdl,
            enable_sm120_mhc_overlap=sm120.enable_sm120_mhc_overlap,
            enable_sm120_fuse_mhc_ar=sm120.enable_sm120_fuse_mhc_ar,
            enable_sm120_mla_rope_prefetch=sm120.enable_sm120_mla_rope_prefetch,
            prefill_tbo_min_tokens=sm120.prefill_tbo_min_tokens,
            explicit_prefill_tbo_min_tokens=sm120.explicit_prefill_tbo_min_tokens,
            prefill_tbo_min_ctx=sm120.prefill_tbo_min_ctx,
            prefill_tbo_ar_blocks=sm120.prefill_tbo_ar_blocks,
            pipeline_parallel_size=pipeline_parallel_size,
            pp_prefill_microbatches=pp_prefill_microbatches,
            pp_engram_gpu_layers=pp_engram_gpu_layers,
            engram_gpu_layers=engram_gpu_layers,
            b12x_compat_dir=sm120.b12x_compat_dir,
            b12x_cache_dir=sm120.b12x_cache_dir,
            b12x_autotune=sm120.b12x_autotune,
            nvfp4_act_mode=sm120.nvfp4_act_mode,
            sm120_fp8_fmha_zero_c_qk=sm120.fp8_fmha_zero_c_qk,
            sm120_fp8_fmha_score_recycling=sm120.fp8_fmha_score_recycling,
            sm120_nvfp4_legacy_preprocess=sm120.nvfp4_legacy_preprocess,
            qwen_enable_fused_gdn=sm120.qwen_enable_fused_gdn,
            qwen_gdn_decode_mode=sm120.qwen_gdn_decode_mode,
            backend=backend,
            sail_policy_path=sail.policy_path,
            sail_ar_blocks=sail.ar_blocks,
            sail_ar_threads=sail.ar_threads,
            sail_ar_oneshot_max_bytes=sail.ar_oneshot_max_bytes,
            sail_ar_pccl_min_bytes=sail.ar_pccl_min_bytes,
            sail_moe_gemv_max_rows=sail.moe_gemv_max_rows,
            sail_moe_gemv_threads=sail.moe_gemv_threads,
            sail_moe_block_m=sail.moe_block_m,
            sail_moe_num_warps=sail.moe_num_warps,
            sail_moe_prefill_backend=sail.moe_prefill_backend,
            sail_sparse_attn_backend=sail.sparse_attn_backend,
            sail_mhc_split_k=sail.mhc_split_k,
            sail_mhc_fused_max_rows=sail.mhc_fused_max_rows,
            sail_qkv_fusion_mode=sail.qkv_fusion_mode,
            sail_engram_indexer_backend=sail.engram_indexer_backend,
            sail_lm_head_dtype=sail.lm_head_dtype,
            sail_ar_fuse_mhc_post=sail.ar_fuse_mhc_post,
            sail_moe_router_mode=sail.moe_router_mode,
            sail_mhc_backend=sail.mhc_backend,
            sail_longctx_graphs=sail.longctx_graphs,
            sail_ar_algo=sail.ar_algo,
            sail_indexer_candidate_sparse=sail.indexer_candidate_sparse,
            sail_gdn_state_dtype=sail.gdn_state_dtype,
            sail_observe_path=sail.observe_path,
            qwen4_disable_sparse_indexer=env_flag(
                "XENGINE_QWEN4_DISABLE_SPARSE_INDEXER", default=False, environ=env
            ),
            qwen4_mtp_max_batch_size=qwen4_mtp_max_batch_size,
            qwen4_ple_offload=_parse_qwen4_ple_offload(env),
            qwen4_expert_offload_layers=_parse_qwen4_expert_offload_layers(env),
            disable_vision=env_flag("XENGINE_DISABLE_VISION", default=False, environ=env),
            dsv41_host_expert_layers=host_layers,
            dsv41_stage_min_rows=stage_rows,
            dsv41_pxb_prefill=bool(pxb_prefill),
            dsv41_stable_prefill=bool(stable_prefill),
            dsv41_decode_clusters=decode_clusters,
            dsv41_tail_graphs=tail_graphs,
            dsv41_host_embedding=host_embedding == "1",
            dsv41_sm120_graph_max_len=int(graph_limit),
            explicit_dsv41_sm120_graph_max_len=explicit_graph_limit,
            ep_placement_scope=ep_placement_scope,
            ep_active_extra_replicas=ep_active_extra_replicas,
            hy4_engram_host_offload=env_flag(
                "XENGINE_HY4_ENGRAM_HOST_OFFLOAD", default=True, environ=env
            ),
            hy4_enable_fused_ihc=env_flag("XENGINE_HY4_ENABLE_FUSED_IHC", default=True, environ=env),
            shared_l2_backend=env.get("XENGINE_SHARED_L2_BACKEND", "").strip().lower(),
            shared_l2_master=env.get("XENGINE_SHARED_L2_MASTER", "").strip(),
            shared_l2_metadata_server=env.get("XENGINE_SHARED_L2_METADATA_SERVER", "").strip(),
            shared_l2_protocol=(
                env.get("XENGINE_SHARED_L2_PROTOCOL", "rdma").strip().lower() or "rdma"
            ),
            shared_l2_rdma_devices=env.get("XENGINE_SHARED_L2_RDMA_DEVICES", "").strip(),
            shared_l2_local_hostname=env.get("XENGINE_SHARED_L2_LOCAL_HOSTNAME", "").strip(),
            shared_l2_segment_mb=env_int("XENGINE_SHARED_L2_SEGMENT_MB", 4096, environ=env),
            shared_l2_local_buffer_mb=env_int("XENGINE_SHARED_L2_LOCAL_BUFFER_MB", 512, environ=env),
            shared_l2_model_key=(
                env.get("XENGINE_SHARED_L2_MODEL_KEY", "default").strip() or "default"
            ),
            shared_l2_min_pull_tokens=env_int("XENGINE_SHARED_L2_MIN_PULL_TOKENS", 512, environ=env),
            exec_audit_path=exec_audit_path,
            step_trace_path=step_trace_path,
            policy_strict_source=policy_strict_source,
            sail_policy_load_result=sail.policy_load_result,
            sm120_policy_load_result=sm120.policy_load_result,
            ascend_enable_npugraph=ascend.enable_npugraph,
            ascend_hccl_op_expansion_mode=ascend.hccl_op_expansion_mode,
            ascend_sparse_attn_backend=ascend.sparse_attn_backend,
            ascend_moe_backend=ascend.moe_backend,
            ascend_use_nz_weights=ascend.use_nz_weights,
            ascend_w8a8_attn=ascend.w8a8_attn,
            ascend_enable_ascendc_ops=ascend.enable_ascendc_ops,
            ascend_enable_mix_mla=ascend.enable_mix_mla,
            ascend_enable_mix_sparse_prefill=ascend.enable_mix_sparse_prefill,
            ascend_enable_indexer_topk=ascend.enable_indexer_topk,
            ascend_enable_dp_attn=ascend.enable_dp_attn,
            ascend_dp_size=ascend.dp_size,
            ascend_enable_mega_moe=ascend.enable_mega_moe,
            ascend_enable_mega_w4a8=ascend.enable_mega_w4a8,
            ascend_enable_mega_shared_fusion=ascend.enable_mega_shared_fusion,
            ascend_enable_mxfp8_dense=ascend.enable_mxfp8_dense,
            ascend_enable_mxfp4_gmm=ascend.enable_mxfp4_gmm,
            ascend_enable_ep8_sp_moe=ascend.enable_ep8_sp_moe,
            ascend_ep8_sp_moe_min_rows=ascend.ep8_sp_moe_min_rows,
            ascend_enable_kv_fp8=ascend.enable_kv_fp8,
            ascend_enable_engram_cpu_offload=ascend.enable_engram_cpu_offload,
            ascend_aux_aiv_cap=ascend.aux_aiv_cap,
            ascend_enable_cube_moe=ascend.enable_cube_moe,
            ascend_enable_cube_w4a8_moe=ascend.enable_cube_w4a8_moe,
            ascend_ep_size=ascend.ep_size,
            ascend_flash_offload_hot_pages=ascend.flash_offload_hot_pages,
            ascend_allow_synthetic_weights=ascend.allow_synthetic_weights,
            ascend_observe_path=ascend.observe_path,
            ascend_graph_tiers=ascend.graph_tiers,
            ascend_no_aclnn=ascend.no_aclnn,
            ascend_aot_ops_lib=ascend.aot_ops_lib,
            ascend_p2p_bootstrap_mode=ascend.p2p_bootstrap_mode,
            ascend_scheduler_attention_dp_width=ascend.scheduler_attention_dp_width,
            dcu_policy_path=dcu.policy_path,
            dcu_gfx_arch=dcu.gfx_arch,
            dcu_ar_algo=dcu.ar_algo,
            dcu_ar_blocks=dcu.ar_blocks,
            dcu_ar_threads=dcu.ar_threads,
            dcu_ar_oneshot_max_bytes=dcu.ar_oneshot_max_bytes,
            dcu_ar_twoshot_max_bytes=dcu.ar_twoshot_max_bytes,
            dcu_ar_fuse_rmsnorm_min_rows=dcu.ar_fuse_rmsnorm_min_rows,
            dcu_gemm_backend=dcu.gemm_backend,
            dcu_skinny_gemv_max_m=dcu.skinny_gemv_max_m,
            dcu_fp8_dequant_mode=dcu.fp8_dequant_mode,
            dcu_moe_backend=dcu.moe_backend,
            dcu_attn_backend=dcu.attn_backend,
            dcu_enable_hip_graph=dcu.enable_hip_graph,
            dcu_enable_tilelang=dcu.enable_tilelang,
            dcu_enable_dushmem=dcu.enable_dushmem,
            dcu_allow_synthetic_weights=dcu.allow_synthetic_weights,
            dcu_observe_path=dcu.observe_path,
            dcu_policy_load_result=dcu.policy_load_result,
        )

    @property
    def sm120(self) -> Sm120RuntimeConfig:
        """Structured view of SM120 backend runtime settings."""
        return Sm120RuntimeConfig(
            policy_path=self.sm120_policy_path,
            enable_b12x=self.enable_b12x,
            explicit_enable_b12x=self.explicit_enable_b12x,
            require_b12x=self.require_b12x,
            require_sm120_exp=self.require_sm120_exp,
            enable_sm120_dsa_decode=self.enable_sm120_dsa_decode,
            enable_sm120_candidate_mqa=self.enable_sm120_candidate_mqa,
            enable_topk_canon=self.enable_topk_canon,
            enable_sm12x_mega_gate=self.enable_sm12x_mega_gate,
            mega_gate_min_tokens=self.mega_gate_min_tokens,
            mega_gate_enable_pdl=self.mega_gate_enable_pdl,
            enable_sm120_mhc_overlap=self.enable_sm120_mhc_overlap,
            enable_sm120_fuse_mhc_ar=self.enable_sm120_fuse_mhc_ar,
            enable_sm120_mla_rope_prefetch=self.enable_sm120_mla_rope_prefetch,
            prefill_tbo_min_tokens=self.prefill_tbo_min_tokens,
            explicit_prefill_tbo_min_tokens=self.explicit_prefill_tbo_min_tokens,
            prefill_tbo_min_ctx=self.prefill_tbo_min_ctx,
            prefill_tbo_ar_blocks=self.prefill_tbo_ar_blocks,
            b12x_compat_dir=self.b12x_compat_dir,
            b12x_cache_dir=self.b12x_cache_dir,
            b12x_autotune=self.b12x_autotune,
            nvfp4_act_mode=self.nvfp4_act_mode,
            qwen_enable_fused_gdn=self.qwen_enable_fused_gdn,
            qwen_gdn_decode_mode=self.qwen_gdn_decode_mode,
            fp8_fmha_zero_c_qk=self.sm120_fp8_fmha_zero_c_qk,
            fp8_fmha_score_recycling=self.sm120_fp8_fmha_score_recycling,
            nvfp4_legacy_preprocess=self.sm120_nvfp4_legacy_preprocess,
            policy_load_result=self.sm120_policy_load_result,
        )

    @property
    def sail(self) -> SailRuntimeConfig:
        """Structured view of SAIL backend runtime settings."""
        return SailRuntimeConfig(
            policy_path=self.sail_policy_path,
            ar_blocks=self.sail_ar_blocks,
            ar_threads=self.sail_ar_threads,
            ar_oneshot_max_bytes=self.sail_ar_oneshot_max_bytes,
            ar_pccl_min_bytes=self.sail_ar_pccl_min_bytes,
            moe_gemv_max_rows=self.sail_moe_gemv_max_rows,
            moe_gemv_threads=self.sail_moe_gemv_threads,
            moe_block_m=self.sail_moe_block_m,
            moe_num_warps=self.sail_moe_num_warps,
            moe_prefill_backend=self.sail_moe_prefill_backend,
            sparse_attn_backend=self.sail_sparse_attn_backend,
            mhc_split_k=self.sail_mhc_split_k,
            mhc_fused_max_rows=self.sail_mhc_fused_max_rows,
            qkv_fusion_mode=self.sail_qkv_fusion_mode,
            engram_indexer_backend=self.sail_engram_indexer_backend,
            lm_head_dtype=self.sail_lm_head_dtype,
            ar_fuse_mhc_post=self.sail_ar_fuse_mhc_post,
            moe_router_mode=self.sail_moe_router_mode,
            mhc_backend=self.sail_mhc_backend,
            longctx_graphs=self.sail_longctx_graphs,
            ar_algo=self.sail_ar_algo,
            indexer_candidate_sparse=self.sail_indexer_candidate_sparse,
            gdn_state_dtype=self.sail_gdn_state_dtype,
            observe_path=self.sail_observe_path,
            policy_load_result=self.sail_policy_load_result,
        )

    @property
    def ascend(self) -> AscendRuntimeConfig:
        """Structured view of Ascend 910C backend runtime settings."""
        return AscendRuntimeConfig(
            enable_npugraph=self.ascend_enable_npugraph,
            hccl_op_expansion_mode=self.ascend_hccl_op_expansion_mode,
            sparse_attn_backend=self.ascend_sparse_attn_backend,
            moe_backend=self.ascend_moe_backend,
            use_nz_weights=self.ascend_use_nz_weights,
            w8a8_attn=self.ascend_w8a8_attn,
            enable_ascendc_ops=self.ascend_enable_ascendc_ops,
            enable_mix_mla=self.ascend_enable_mix_mla,
            enable_mix_sparse_prefill=self.ascend_enable_mix_sparse_prefill,
            enable_indexer_topk=self.ascend_enable_indexer_topk,
            enable_dp_attn=self.ascend_enable_dp_attn,
            dp_size=self.ascend_dp_size,
            enable_mega_moe=self.ascend_enable_mega_moe,
            enable_mega_w4a8=self.ascend_enable_mega_w4a8,
            enable_mega_shared_fusion=self.ascend_enable_mega_shared_fusion,
            enable_mxfp8_dense=self.ascend_enable_mxfp8_dense,
            enable_mxfp4_gmm=self.ascend_enable_mxfp4_gmm,
            enable_ep8_sp_moe=self.ascend_enable_ep8_sp_moe,
            ep8_sp_moe_min_rows=self.ascend_ep8_sp_moe_min_rows,
            enable_kv_fp8=self.ascend_enable_kv_fp8,
            enable_engram_cpu_offload=self.ascend_enable_engram_cpu_offload,
            aux_aiv_cap=self.ascend_aux_aiv_cap,
            enable_cube_moe=self.ascend_enable_cube_moe,
            enable_cube_w4a8_moe=self.ascend_enable_cube_w4a8_moe,
            ep_size=self.ascend_ep_size,
            flash_offload_hot_pages=self.ascend_flash_offload_hot_pages,
            allow_synthetic_weights=self.ascend_allow_synthetic_weights,
            observe_path=self.ascend_observe_path,
            graph_tiers=self.ascend_graph_tiers,
            no_aclnn=self.ascend_no_aclnn,
            aot_ops_lib=self.ascend_aot_ops_lib,
            p2p_bootstrap_mode=self.ascend_p2p_bootstrap_mode,
            scheduler_attention_dp_width=self.ascend_scheduler_attention_dp_width,
        )

    @property
    def dcu(self) -> DcuRuntimeConfig:
        """Structured view of Hygon DCU BW1000 backend runtime settings."""
        return DcuRuntimeConfig(
            policy_path=self.dcu_policy_path,
            gfx_arch=self.dcu_gfx_arch,
            ar_algo=self.dcu_ar_algo,
            ar_blocks=self.dcu_ar_blocks,
            ar_threads=self.dcu_ar_threads,
            ar_oneshot_max_bytes=self.dcu_ar_oneshot_max_bytes,
            ar_twoshot_max_bytes=self.dcu_ar_twoshot_max_bytes,
            ar_fuse_rmsnorm_min_rows=self.dcu_ar_fuse_rmsnorm_min_rows,
            gemm_backend=self.dcu_gemm_backend,
            skinny_gemv_max_m=self.dcu_skinny_gemv_max_m,
            fp8_dequant_mode=self.dcu_fp8_dequant_mode,
            moe_backend=self.dcu_moe_backend,
            attn_backend=self.dcu_attn_backend,
            enable_hip_graph=self.dcu_enable_hip_graph,
            enable_tilelang=self.dcu_enable_tilelang,
            enable_dushmem=self.dcu_enable_dushmem,
            allow_synthetic_weights=self.dcu_allow_synthetic_weights,
            observe_path=self.dcu_observe_path,
            policy_load_result=self.dcu_policy_load_result,
        )

    def is_dcu_backend(self, *, hip_available: bool | None = None) -> bool:
        """Resolve whether the worker targets Hygon DCU BW1000 (`True`)."""
        if self.backend in ("dcu", "bw1000", "hip"):
            return True
        if self.backend in ("cuda", "sm120", "sail", "ascend", "npu"):
            return False
        return bool(hip_available)

    def is_ascend_backend(self, *, npu_available: bool | None = None) -> bool:
        """Resolve whether the worker targets Huawei Ascend NPU (`True`)."""
        if self.backend in ("ascend", "npu"):
            return True
        if self.backend in ("cuda", "sm120", "sail", "dcu", "bw1000", "hip"):
            return False
        return bool(npu_available)

    def is_sail_backend(self, device_capability: tuple[int, int] | None = None) -> bool:
        """Resolve whether the worker targets T-Head SAIL (`True`) or CUDA/SM120 (`False`)."""
        if self.backend == "sail":
            return True
        if self.backend in ("cuda", "sm120", "ascend", "npu", "dcu", "bw1000", "hip"):
            return False
        if device_capability is not None:
            return device_capability != (12, 0)
        return False

    def resolve_backend(
        self,
        device_capability: tuple[int, int] | None = None,
        *,
        npu_available: bool | None = None,
        hip_available: bool | None = None,
    ) -> str:
        """Resolve canonical backend name (`'dcu'`, `'ascend'`, `'sail'`, or `'sm120'`)."""
        if self.is_dcu_backend(hip_available=hip_available):
            return "dcu"
        if self.is_ascend_backend(npu_available=npu_available):
            return "ascend"
        return "sail" if self.is_sail_backend(device_capability) else "sm120"

    def apply_flashinfer_attention_env(
        self, environ: MutableMapping[str, str] | None = None
    ) -> None:
        self.sm120.apply_flashinfer_attention_env(environ)

    def effective_shm_max_ar_numel(self, default_numel: int) -> int:
        return default_numel if self.shm_max_ar_numel is None else self.shm_max_ar_numel

    def effective_shm_max_ag_numel(self, default_numel: int) -> int:
        return default_numel if self.shm_max_ag_numel is None else self.shm_max_ag_numel

    def with_sail_allreduce_override(
        self,
        *,
        blocks: int | None = None,
        threads: int | None = None,
    ) -> WorkerRuntimeConfig:
        """Return a copy with explicit CLI SAIL AllReduce grid overrides validated and applied."""
        if blocks is None and threads is None:
            return self
        eff_blocks, eff_threads = validate_sail_allreduce_grid(
            self.sail_ar_blocks if blocks is None else blocks,
            self.sail_ar_threads if threads is None else threads,
        )
        return replace(
            self,
            sail_ar_blocks=eff_blocks,
            sail_ar_threads=eff_threads,
        )

    def format_log_line(self) -> str:
        return (
            f"xengine_worker_config spec={self.spec_method}:{self.num_spec_tokens} "
            f"max_model_len={self.max_model_len} "
            f"recurrent_ckpts={self.num_recurrent_checkpoints} "
            f"p2p_mode={self.p2p_mode} pxb_shm={int(self.shm_enable_pxb_p2p)} "
            f"pxb_bfp={self.shm_pxb_bfp_mode} "
            f"qwen4_stable_bfp_rows={int(self.qwen4_stable_bfp_rows)} "
            f"min_pxb_gbps={self.p2p_min_pxb_bi_gbps:.1f} "
            f"shm_max_ar={self.shm_max_ar_numel if self.shm_max_ar_numel is not None else 'auto'} "
            f"shm_max_ag={self.shm_max_ag_numel if self.shm_max_ag_numel is not None else 'auto'} "
            f"b12x={int(self.enable_b12x)}(req={int(self.require_b12x)},autotune={int(self.b12x_autotune)}) "
            f"sm120_exp_req={int(self.require_sm120_exp)} "
            f"dsa_decode={int(self.enable_sm120_dsa_decode)} "
            f"mega_gate={int(self.enable_sm12x_mega_gate)}(min_m={self.mega_gate_min_tokens},pdl={int(self.mega_gate_enable_pdl)}) "
            f"mhc_overlap={int(self.enable_sm120_mhc_overlap)}(fuse_ar={int(self.enable_sm120_fuse_mhc_ar)}) "
            f"sm120_attn=(zero_c={int(self.sm120_fp8_fmha_zero_c_qk)},recycle={int(self.sm120_fp8_fmha_score_recycling)},mla_pf={int(self.enable_sm120_mla_rope_prefetch)},nvfp4_leg={int(self.sm120_nvfp4_legacy_preprocess)}) "
            f"qwen_gdn={int(self.qwen_enable_fused_gdn)}:{self.qwen_gdn_decode_mode} "
            f"verify_graphs={int(not self.disable_verify_graphs)} "
            f"draft_graphs={int(not self.disable_draft_graphs)} "
            f"prefill_runahead={self.prefill_runahead_depth} "
            f"driver_batch_memcpy={int(self.enable_driver_batch_memcpy)} "
            f"kv_codec={self.kv_dram_codec} "
            f"vmm_arena={int(self.enable_vmm_peer_arena)} "
            f"ep_scope={self.ep_placement_scope}(extra={self.ep_active_extra_replicas}) "
            f"nvfp4_act={self.nvfp4_act_mode} "
            f"{self.sail.format_log_fragment(self.backend)}"
        )
