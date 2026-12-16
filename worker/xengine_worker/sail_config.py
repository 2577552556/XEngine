# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Typed T-Head PPU-ZW810E (SAIL) runtime policy configuration.

Single source of truth for ``XENGINE_SAIL_*`` environment variables and
Evolith-approved SAIL policy JSON keys. Both ``WorkerRuntimeConfig`` and
``scripts/export_nebula_bundle.py`` derive their mappings from this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import os

from xengine_worker.policy_artifact import (
    PolicyLoadResult,
    RuntimeEnvironmentFingerprint,
    load_policy_file,
)

VALID_WORKER_BACKENDS = frozenset(
    {"auto", "cuda", "sail", "sm120", "ascend", "npu", "dcu", "bw1000", "hip"}
)
VALID_SAIL_BACKENDS = VALID_WORKER_BACKENDS
VALID_SAIL_SPARSE_ATTN_BACKENDS = frozenset(
    {"auto", "flash_mla", "triton_tp8", "triton_splitk", "triton_splitk_fast", "hggc_tp8"}
)
VALID_SAIL_MOE_PREFILL_BACKENDS = frozenset(
    {"triton_grouped", "dequant_acblas", "dequant_acblas_exact"}
)
VALID_SAIL_QKV_FUSION_MODES = frozenset(
    {"separate", "fused_qkv_epilogue", "fused_epilogue_exact"}
)
VALID_SAIL_ENGRAM_INDEXER_BACKENDS = frozenset(
    {"eager_py", "fused_hggc", "fused_hggc_ozaki", "fused_hggc_ozaki_tc"}
)
VALID_SAIL_LM_HEAD_DTYPES = frozenset({"fp32", "bf16"})
VALID_SAIL_MOE_ROUTER_MODES = frozenset({"fp32", "ozaki_bf16", "ozaki_fast_fp4"})
VALID_SAIL_MHC_BACKENDS = frozenset({"legacy_2pass", "vec_1pass_ozaki"})
VALID_SAIL_AR_ALGOS = frozenset({"flat", "ring4_icn"})
VALID_SAIL_GDN_STATE_DTYPES = frozenset({"auto", "bf16", "fp32"})

_NON_POLICY_FIELDS = frozenset({"policy_path", "observe_path", "policy_load_result"})
VALID_SAIL_AR_THREADS = (64, 128, 256, 512)


def validate_sail_allreduce_grid(ar_blocks: int, ar_threads: int) -> tuple[int, int]:
    """Validate a SAIL ICN AllReduce ``(blocks, threads)`` launch grid."""
    blocks = int(ar_blocks)
    threads = int(ar_threads)
    if not 1 <= blocks <= 64:
        raise ValueError(f"sail_ar_blocks must be in 1..=64 (got {blocks})")
    if threads not in VALID_SAIL_AR_THREADS:
        raise ValueError(f"sail_ar_threads must be 64, 128, 256, or 512 (got {threads})")
    return blocks, threads


def resolve_sail_allreduce_grid(
    runtime_config: object,
    *,
    allreduce_blocks: int = 0,
    allreduce_threads: int = 0,
) -> tuple[int, int]:
    """Resolve the effective SAIL ``PpuIcnCollectives`` ``(blocks, threads)`` grid.

    Prefer the typed ``runtime_config.sail_ar_blocks`` / ``sail_ar_threads`` values
    (which already incorporate explicit CLI overrides, ``XENGINE_SAIL_AR_*`` env vars,
    and approved SAIL policy JSON), falling back to ``allreduce_blocks`` /
    ``allreduce_threads`` only if the runtime config value is unset (<= 0).
    """
    cfg_blocks = int(getattr(runtime_config, "sail_ar_blocks", 0) or 0)
    cfg_threads = int(getattr(runtime_config, "sail_ar_threads", 0) or 0)
    eff_blocks = cfg_blocks if cfg_blocks > 0 else (int(allreduce_blocks) if allreduce_blocks > 0 else 8)
    eff_threads = cfg_threads if cfg_threads > 0 else (int(allreduce_threads) if allreduce_threads > 0 else 256)
    return validate_sail_allreduce_grid(eff_blocks, eff_threads)


def _parse_int(name: str, default: int, *, environ: Mapping[str, str]) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc


@dataclass(frozen=True)
class SailRuntimeConfig:
    """Validated SAIL backend runtime policy parsed from ``XENGINE_SAIL_*`` / policy JSON."""

    policy_path: str = ""
    ar_blocks: int = 8
    ar_threads: int = 256
    ar_oneshot_max_bytes: int = 131072
    ar_pccl_min_bytes: int = 67108864
    moe_gemv_max_rows: int = 16
    moe_gemv_threads: int = 256
    moe_block_m: int = 32
    moe_num_warps: int = 4
    moe_prefill_backend: str = "triton_grouped"
    sparse_attn_backend: str = "auto"
    mhc_split_k: int = 1
    mhc_fused_max_rows: int = 16
    qkv_fusion_mode: str = "separate"
    engram_indexer_backend: str = "eager_py"
    lm_head_dtype: str = "fp32"
    ar_fuse_mhc_post: int = 0
    moe_router_mode: str = "fp32"
    mhc_backend: str = "legacy_2pass"
    longctx_graphs: int = 0
    ar_algo: str = "flat"
    indexer_candidate_sparse: int = 0
    gdn_state_dtype: str = "auto"
    observe_path: str = ""
    policy_load_result: PolicyLoadResult | None = None

    @classmethod
    def policy_env_map(cls) -> dict[str, str]:
        """Return ``{policy_json_key: XENGINE_SAIL_<KEY>}`` for all Evolith policy knobs."""
        return {
            f.name: f"XENGINE_SAIL_{f.name.upper()}"
            for f in fields(cls)
            if f.name not in _NON_POLICY_FIELDS
        }

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        current_env: RuntimeEnvironmentFingerprint | None = None,
        strict_source: bool = True,
    ) -> SailRuntimeConfig:
        env = os.environ if environ is None else environ

        policy_path = env.get("XENGINE_SAIL_POLICY_PATH", "").strip()
        policy_defaults: dict[str, object] = {}
        policy_load_result: PolicyLoadResult | None = None
        if policy_path:
            policy_load_result = load_policy_file(
                policy_path,
                current_env=current_env,
                strict_source=strict_source,
            )
            if policy_load_result.applied:
                policy_defaults = dict(policy_load_result.effective_policy)

        def _sail_int(env_key: str, policy_key: str, fallback: int) -> int:
            if env.get(env_key, "").strip():
                return _parse_int(env_key, fallback, environ=env)
            if policy_key in policy_defaults:
                val = policy_defaults[policy_key]
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"Policy field {policy_key!r} must be an integer")
                return val
            return fallback

        def _sail_str(env_key: str, policy_key: str, fallback: str) -> str:
            raw_val = env.get(env_key, "").strip()
            if raw_val:
                return raw_val
            if policy_key in policy_defaults:
                val = policy_defaults[policy_key]
                if not isinstance(val, str):
                    raise ValueError(f"Policy field {policy_key!r} must be a string")
                return val.strip() or fallback
            return fallback

        ar_blocks, ar_threads = validate_sail_allreduce_grid(
            _sail_int("XENGINE_SAIL_AR_BLOCKS", "ar_blocks", 8),
            _sail_int("XENGINE_SAIL_AR_THREADS", "ar_threads", 256),
        )
        ar_oneshot_max_bytes = _sail_int(
            "XENGINE_SAIL_AR_ONESHOT_MAX_BYTES", "ar_oneshot_max_bytes", 131072
        )
        if ar_oneshot_max_bytes < 0:
            raise ValueError("sail_ar_oneshot_max_bytes must be >= 0")
        ar_pccl_min_bytes = _sail_int(
            "XENGINE_SAIL_AR_PCCL_MIN_BYTES", "ar_pccl_min_bytes", 67108864
        )
        if ar_pccl_min_bytes < 0:
            raise ValueError("sail_ar_pccl_min_bytes must be >= 0")
        moe_gemv_max_rows = _sail_int("XENGINE_SAIL_MOE_GEMV_MAX_ROWS", "moe_gemv_max_rows", 16)
        if not 0 <= moe_gemv_max_rows <= 256:
            raise ValueError("sail_moe_gemv_max_rows must be in 0..=256")
        moe_gemv_threads = _sail_int("XENGINE_SAIL_MOE_GEMV_THREADS", "moe_gemv_threads", 256)
        if moe_gemv_threads not in (128, 256, 512):
            raise ValueError("sail_moe_gemv_threads must be 128, 256, or 512")
        moe_block_m = _sail_int("XENGINE_SAIL_MOE_BLOCK_M", "moe_block_m", 32)
        if moe_block_m not in (16, 32, 64):
            raise ValueError("sail_moe_block_m must be 16, 32, or 64")
        moe_num_warps = _sail_int("XENGINE_SAIL_MOE_NUM_WARPS", "moe_num_warps", 4)
        if moe_num_warps not in (2, 4, 8):
            raise ValueError("sail_moe_num_warps must be 2, 4, or 8")
        sparse_attn_backend = _sail_str(
            "XENGINE_SAIL_SPARSE_ATTN_BACKEND", "sparse_attn_backend", "auto"
        ).lower()
        if sparse_attn_backend not in VALID_SAIL_SPARSE_ATTN_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_SPARSE_ATTN_BACKEND={sparse_attn_backend!r}; "
                f"expected one of {sorted(VALID_SAIL_SPARSE_ATTN_BACKENDS)}"
            )
        mhc_split_k = _sail_int("XENGINE_SAIL_MHC_SPLIT_K", "mhc_split_k", 1)
        if mhc_split_k not in (1, 2, 4, 8, 16):
            raise ValueError("sail_mhc_split_k must be 1, 2, 4, 8, or 16")
        mhc_fused_max_rows = _sail_int(
            "XENGINE_SAIL_MHC_FUSED_MAX_ROWS", "mhc_fused_max_rows", 16
        )
        if not 0 <= mhc_fused_max_rows <= 4096:
            raise ValueError("sail_mhc_fused_max_rows must be in 0..=4096")
        moe_prefill_backend = _sail_str(
            "XENGINE_SAIL_MOE_PREFILL_BACKEND", "moe_prefill_backend", "triton_grouped"
        ).lower()
        if moe_prefill_backend not in VALID_SAIL_MOE_PREFILL_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_MOE_PREFILL_BACKEND={moe_prefill_backend!r}; "
                f"expected one of {sorted(VALID_SAIL_MOE_PREFILL_BACKENDS)}"
            )
        qkv_fusion_mode = _sail_str(
            "XENGINE_SAIL_QKV_FUSION_MODE", "qkv_fusion_mode", "separate"
        ).lower()
        if qkv_fusion_mode not in VALID_SAIL_QKV_FUSION_MODES:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_QKV_FUSION_MODE={qkv_fusion_mode!r}; "
                f"expected one of {sorted(VALID_SAIL_QKV_FUSION_MODES)}"
            )
        engram_indexer_backend = _sail_str(
            "XENGINE_SAIL_ENGRAM_INDEXER_BACKEND", "engram_indexer_backend", "eager_py"
        ).lower()
        if engram_indexer_backend not in VALID_SAIL_ENGRAM_INDEXER_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_ENGRAM_INDEXER_BACKEND={engram_indexer_backend!r}; "
                f"expected one of {sorted(VALID_SAIL_ENGRAM_INDEXER_BACKENDS)}"
            )
        lm_head_dtype = _sail_str("XENGINE_SAIL_LM_HEAD_DTYPE", "lm_head_dtype", "fp32").lower()
        if lm_head_dtype not in VALID_SAIL_LM_HEAD_DTYPES:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_LM_HEAD_DTYPE={lm_head_dtype!r}; "
                f"expected one of {sorted(VALID_SAIL_LM_HEAD_DTYPES)}"
            )
        ar_fuse_mhc_post = _sail_int("XENGINE_SAIL_AR_FUSE_MHC_POST", "ar_fuse_mhc_post", 0)
        if ar_fuse_mhc_post not in (0, 1):
            raise ValueError("sail_ar_fuse_mhc_post must be 0 or 1")
        moe_router_mode = _sail_str("XENGINE_SAIL_MOE_ROUTER_MODE", "moe_router_mode", "fp32").lower()
        if moe_router_mode not in VALID_SAIL_MOE_ROUTER_MODES:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_MOE_ROUTER_MODE={moe_router_mode!r}; "
                f"expected one of {sorted(VALID_SAIL_MOE_ROUTER_MODES)}"
            )
        mhc_backend = _sail_str("XENGINE_SAIL_MHC_BACKEND", "mhc_backend", "legacy_2pass").lower()
        if mhc_backend not in VALID_SAIL_MHC_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_MHC_BACKEND={mhc_backend!r}; "
                f"expected one of {sorted(VALID_SAIL_MHC_BACKENDS)}"
            )
        longctx_graphs = _sail_int("XENGINE_SAIL_LONGCTX_GRAPHS", "longctx_graphs", 0)
        if longctx_graphs not in (0, 1, 2):
            raise ValueError("sail_longctx_graphs must be 0, 1, or 2")
        ar_algo = _sail_str("XENGINE_SAIL_AR_ALGO", "ar_algo", "flat").lower()
        if ar_algo not in VALID_SAIL_AR_ALGOS:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_AR_ALGO={ar_algo!r}; "
                f"expected one of {sorted(VALID_SAIL_AR_ALGOS)}"
            )
        indexer_candidate_sparse = _sail_int(
            "XENGINE_SAIL_INDEXER_CANDIDATE_SPARSE", "indexer_candidate_sparse", 0
        )
        if indexer_candidate_sparse not in (0, 1):
            raise ValueError("sail_indexer_candidate_sparse must be 0 or 1")
        gdn_state_dtype = _sail_str(
            "XENGINE_SAIL_GDN_STATE_DTYPE", "gdn_state_dtype", "auto"
        ).lower()
        if gdn_state_dtype not in VALID_SAIL_GDN_STATE_DTYPES:
            raise ValueError(
                f"Unsupported XENGINE_SAIL_GDN_STATE_DTYPE={gdn_state_dtype!r}; "
                f"expected one of {sorted(VALID_SAIL_GDN_STATE_DTYPES)}"
            )
        observe_path = env.get("XENGINE_SAIL_OBSERVE_PATH", "").strip()

        return cls(
            policy_path=policy_path,
            ar_blocks=ar_blocks,
            ar_threads=ar_threads,
            ar_oneshot_max_bytes=ar_oneshot_max_bytes,
            ar_pccl_min_bytes=ar_pccl_min_bytes,
            moe_gemv_max_rows=moe_gemv_max_rows,
            moe_gemv_threads=moe_gemv_threads,
            moe_block_m=moe_block_m,
            moe_num_warps=moe_num_warps,
            moe_prefill_backend=moe_prefill_backend,
            sparse_attn_backend=sparse_attn_backend,
            mhc_split_k=mhc_split_k,
            mhc_fused_max_rows=mhc_fused_max_rows,
            qkv_fusion_mode=qkv_fusion_mode,
            engram_indexer_backend=engram_indexer_backend,
            lm_head_dtype=lm_head_dtype,
            ar_fuse_mhc_post=ar_fuse_mhc_post,
            moe_router_mode=moe_router_mode,
            mhc_backend=mhc_backend,
            longctx_graphs=longctx_graphs,
            ar_algo=ar_algo,
            indexer_candidate_sparse=indexer_candidate_sparse,
            gdn_state_dtype=gdn_state_dtype,
            observe_path=observe_path,
            policy_load_result=policy_load_result,
        )

    def format_log_fragment(self, backend: str) -> str:
        return (
            f"sail={backend}(ar={self.ar_blocks}x{self.ar_threads},"
            f"os={self.ar_oneshot_max_bytes},pccl={self.ar_pccl_min_bytes},"
            f"moe_gemv<={self.moe_gemv_max_rows}@{self.moe_gemv_threads},"
            f"bm={self.moe_block_m}w{self.moe_num_warps}:{self.moe_prefill_backend},"
            f"attn={self.sparse_attn_backend},"
            f"mhc={self.mhc_split_k}r{self.mhc_fused_max_rows},"
            f"qkv={self.qkv_fusion_mode},ei={self.engram_indexer_backend},"
            f"head={self.lm_head_dtype}) "
            f"sail_v4=(fmp={self.ar_fuse_mhc_post},"
            f"rtr={self.moe_router_mode},"
            f"mhc_bk={self.mhc_backend}) "
            f"sail_v5=(lcg={self.longctx_graphs},ar_algo={self.ar_algo}) "
            f"sail_v6=(ics={self.indexer_candidate_sparse},gdn_dt={self.gdn_state_dtype})"
        )
