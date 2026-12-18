# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Typed NVIDIA Blackwell RTX (SM120) runtime policy configuration.

Symmetric companion to ``xengine_worker.sail_config.SailRuntimeConfig``: single source
of truth for SM120 ``XENGINE_*`` environment variables and Evolith-approved SM120
policy JSON keys consumed by ``WorkerRuntimeConfig`` and ``scripts/export_nebula_bundle.py``.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
import os

from xengine_worker.policy_artifact import (
    PolicyLoadResult,
    RuntimeEnvironmentFingerprint,
    load_policy_file,
)

VALID_QWEN_GDN_DECODE_MODES: tuple[str, ...] = (
    "auto",
    "cluster2",
    "split_2op",
    "split_3op",
)
VALID_QWEN_GDN_PREFILL_MODES: tuple[str, ...] = (
    "auto",
    "flashinfer",
    "triton_wy",
    "recurrent",
)
VALID_QWEN_GDN_STATE_DTYPES: tuple[str, ...] = (
    "fp32",
    "bf16",
)
VALID_NVFP4_ACT_MODES: frozenset[str] = frozenset({"a4", "a8"})

_SM120_POLICY_ENV_MAP: dict[str, str] = {
    "enable_b12x": "XENGINE_ENABLE_B12X",
    "require_b12x": "XENGINE_REQUIRE_B12X",
    "require_sm120_exp": "XENGINE_REQUIRE_SM120_EXP",
    "b12x_autotune": "XENGINE_B12X_AUTOTUNE",
    "nvfp4_act_mode": "XENGINE_NVFP4_ACT_MODE",
    "enable_sm120_dsa_decode": "XENGINE_ENABLE_SM120_DSA_DECODE",
    "enable_sm120_candidate_mqa": "XENGINE_ENABLE_SM120_CANDIDATE_MQA",
    "enable_topk_canon": "XENGINE_ENABLE_TOPK_CANON",
    "enable_sm12x_mega_gate": "XENGINE_ENABLE_SM12X_MEGA_GATE",
    "mega_gate_min_tokens": "XENGINE_MEGA_GATE_MIN_TOKENS",
    "mega_gate_enable_pdl": "XENGINE_MEGA_GATE_ENABLE_PDL",
    "enable_sm120_mhc_overlap": "XENGINE_ENABLE_SM120_MHC_OVERLAP",
    "enable_sm120_fuse_mhc_ar": "XENGINE_ENABLE_SM120_FUSE_MHC_AR",
    "enable_sm120_mla_rope_prefetch": "XENGINE_ENABLE_SM120_MLA_ROPE_PREFETCH",
    "prefill_tbo_min_tokens": "XENGINE_PREFILL_TBO_MIN_TOKENS",
    "prefill_tbo_min_ctx": "XENGINE_PREFILL_TBO_MIN_CTX",
    "prefill_tbo_ar_blocks": "XENGINE_PREFILL_TBO_AR_BLOCKS",
    "qwen_enable_fused_gdn": "XENGINE_QWEN_ENABLE_FUSED_GDN",
    "qwen_gdn_decode_mode": "XENGINE_QWEN_GDN_DECODE_MODE",
    "qwen_gdn_prefill_mode": "XENGINE_QWEN_GDN_PREFILL_MODE",
    "qwen_gdn_state_dtype": "XENGINE_QWEN_GDN_STATE_DTYPE",
    "sm120_fp8_fmha_zero_c_qk": "XENGINE_SM120_FP8_FMHA_ZERO_C_QK",
    "sm120_fp8_fmha_score_recycling": "XENGINE_SM120_FP8_FMHA_SCORE_RECYCLING",
    "sm120_nvfp4_legacy_preprocess": "XENGINE_SM120_NVFP4_LEGACY_PREPROCESS",
    "enable_certified_lm_head": "XENGINE_SM120_ENABLE_CERTIFIED_LM_HEAD",
    "enable_tree_gdn_wy": "XENGINE_SM120_ENABLE_TREE_GDN_WY",
    "dspark_tree_width": "XENGINE_SM120_DSPARK_TREE_WIDTH",
    "enable_keyed_spec_sampling": "XENGINE_SM120_ENABLE_KEYED_SPEC_SAMPLING",
}


def _flag(name: str, *, default: bool, environ: Mapping[str, str]) -> bool:
    raw = environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _parse_int(name: str, default: int, *, environ: Mapping[str, str]) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


def parse_qwen_fused_gdn_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Return whether ``XENGINE_QWEN_ENABLE_FUSED_GDN`` is enabled (default ``True``)."""
    env = os.environ if environ is None else environ
    return _flag("XENGINE_QWEN_ENABLE_FUSED_GDN", default=True, environ=env)


def parse_qwen_gdn_decode_mode(environ: Mapping[str, str] | None = None) -> str:
    """Parse and validate ``XENGINE_QWEN_GDN_DECODE_MODE``."""
    env = os.environ if environ is None else environ
    mode_cfg = env.get("XENGINE_QWEN_GDN_DECODE_MODE", "auto").strip() or "auto"
    if mode_cfg not in VALID_QWEN_GDN_DECODE_MODES:
        raise ValueError(
            f"Unsupported XENGINE_QWEN_GDN_DECODE_MODE={mode_cfg!r}; "
            f"expected one of {VALID_QWEN_GDN_DECODE_MODES!r}"
        )
    return mode_cfg


def parse_qwen_gdn_prefill_mode(environ: Mapping[str, str] | None = None) -> str:
    """Parse and validate ``XENGINE_QWEN_GDN_PREFILL_MODE``."""
    env = os.environ if environ is None else environ
    mode_cfg = env.get("XENGINE_QWEN_GDN_PREFILL_MODE", "auto").strip() or "auto"
    if mode_cfg not in VALID_QWEN_GDN_PREFILL_MODES:
        raise ValueError(
            f"Unsupported XENGINE_QWEN_GDN_PREFILL_MODE={mode_cfg!r}; "
            f"expected one of {VALID_QWEN_GDN_PREFILL_MODES!r}"
        )
    return mode_cfg


def parse_qwen_gdn_state_dtype(environ: Mapping[str, str] | None = None) -> str:
    """Parse and validate ``XENGINE_QWEN_GDN_STATE_DTYPE``."""
    env = os.environ if environ is None else environ
    dtype_cfg = env.get("XENGINE_QWEN_GDN_STATE_DTYPE", "fp32").strip().lower() or "fp32"
    if dtype_cfg not in VALID_QWEN_GDN_STATE_DTYPES:
        raise ValueError(
            f"Unsupported XENGINE_QWEN_GDN_STATE_DTYPE={dtype_cfg!r}; "
            f"expected one of {VALID_QWEN_GDN_STATE_DTYPES!r}"
        )
    return dtype_cfg


@dataclass(frozen=True)
class Sm120RuntimeConfig:
    """Validated SM120 backend runtime policy parsed from ``XENGINE_*`` / policy JSON."""

    policy_path: str = ""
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
    b12x_compat_dir: str = ""
    b12x_cache_dir: str | None = None
    b12x_autotune: bool = True
    nvfp4_act_mode: str = "a4"
    qwen_enable_fused_gdn: bool = True
    qwen_gdn_decode_mode: str = "auto"
    qwen_gdn_prefill_mode: str = "auto"
    qwen_gdn_state_dtype: str = "fp32"
    fp8_fmha_zero_c_qk: bool = True
    fp8_fmha_score_recycling: bool = False
    nvfp4_legacy_preprocess: bool = False
    enable_certified_lm_head: bool = False
    enable_tree_gdn_wy: bool = False
    dspark_tree_width: int = 0
    enable_keyed_spec_sampling: bool = False
    policy_load_result: PolicyLoadResult | None = None

    @classmethod
    def policy_env_map(cls) -> dict[str, str]:
        """Return ``{policy_json_key: XENGINE_<KEY>}`` for all Evolith SM120 policy knobs."""
        return dict(_SM120_POLICY_ENV_MAP)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        current_env: RuntimeEnvironmentFingerprint | None = None,
        strict_source: bool = True,
    ) -> Sm120RuntimeConfig:
        raw_env = os.environ if environ is None else environ
        policy_path = raw_env.get("XENGINE_SM120_POLICY_PATH", "").strip()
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

        env: Mapping[str, str] = raw_env
        if policy_defaults:
            merged = dict(raw_env)
            for p_key, env_key in _SM120_POLICY_ENV_MAP.items():
                if not merged.get(env_key, "").strip() and p_key in policy_defaults:
                    val = policy_defaults[p_key]
                    if val is not None:
                        merged[env_key] = (
                            str(int(val)) if isinstance(val, bool) else str(val)
                        )
            env = merged

        prefill_tbo_min_tokens = _parse_int("XENGINE_PREFILL_TBO_MIN_TOKENS", 6144, environ=env)
        if prefill_tbo_min_tokens < 0:
            raise ValueError(
                f"XENGINE_PREFILL_TBO_MIN_TOKENS must be >= 0 (got {prefill_tbo_min_tokens})"
            )
        explicit_prefill_tbo_min_tokens = bool(
            raw_env.get("XENGINE_PREFILL_TBO_MIN_TOKENS", "").strip()
            or "prefill_tbo_min_tokens" in policy_defaults
        )
        prefill_tbo_min_ctx = _parse_int("XENGINE_PREFILL_TBO_MIN_CTX", 0, environ=env)
        if prefill_tbo_min_ctx < 0:
            raise ValueError(
                f"XENGINE_PREFILL_TBO_MIN_CTX must be >= 0 (got {prefill_tbo_min_ctx})"
            )
        prefill_tbo_ar_blocks = _parse_int("XENGINE_PREFILL_TBO_AR_BLOCKS", 24, environ=env)
        if not 1 <= prefill_tbo_ar_blocks <= 64:
            raise ValueError(
                f"XENGINE_PREFILL_TBO_AR_BLOCKS must be in 1..=64 (got {prefill_tbo_ar_blocks})"
            )
        mega_gate_min_tokens = _parse_int("XENGINE_MEGA_GATE_MIN_TOKENS", 1, environ=env)
        if mega_gate_min_tokens < 1:
            raise ValueError(
                f"XENGINE_MEGA_GATE_MIN_TOKENS must be >= 1 (got {mega_gate_min_tokens})"
            )
        dspark_tree_width = _parse_int("XENGINE_SM120_DSPARK_TREE_WIDTH", 0, environ=env)
        if not 0 <= dspark_tree_width <= 63:
            raise ValueError(
                f"XENGINE_SM120_DSPARK_TREE_WIDTH must be in 0..=63 (got {dspark_tree_width})"
            )

        raw_cache_dir = env.get("XENGINE_B12X_CACHE_DIR")
        b12x_cache_dir = (
            raw_cache_dir.strip()
            if raw_cache_dir is not None and raw_cache_dir.strip()
            else None
        )
        nvfp4_act_mode = env.get("XENGINE_NVFP4_ACT_MODE", "a4").strip().lower() or "a4"
        if nvfp4_act_mode not in VALID_NVFP4_ACT_MODES:
            raise ValueError(
                f"Unsupported XENGINE_NVFP4_ACT_MODE={nvfp4_act_mode!r}; "
                f"expected one of {sorted(VALID_NVFP4_ACT_MODES)}"
            )

        return cls(
            policy_path=policy_path,
            enable_b12x=_flag("XENGINE_ENABLE_B12X", default=True, environ=env),
            explicit_enable_b12x="XENGINE_ENABLE_B12X" in env,
            require_b12x=_flag("XENGINE_REQUIRE_B12X", default=False, environ=env),
            require_sm120_exp=_flag("XENGINE_REQUIRE_SM120_EXP", default=False, environ=env),
            enable_sm120_dsa_decode=_flag(
                "XENGINE_ENABLE_SM120_DSA_DECODE", default=True, environ=env
            ),
            enable_sm120_candidate_mqa=_flag(
                "XENGINE_ENABLE_SM120_CANDIDATE_MQA", default=True, environ=env
            ),
            enable_topk_canon=_flag("XENGINE_ENABLE_TOPK_CANON", default=True, environ=env),
            enable_sm12x_mega_gate=_flag(
                "XENGINE_ENABLE_SM12X_MEGA_GATE", default=True, environ=env
            ),
            mega_gate_min_tokens=mega_gate_min_tokens,
            mega_gate_enable_pdl=_flag(
                "XENGINE_MEGA_GATE_ENABLE_PDL", default=False, environ=env
            ),
            enable_sm120_mhc_overlap=_flag(
                "XENGINE_ENABLE_SM120_MHC_OVERLAP", default=True, environ=env
            ),
            enable_sm120_fuse_mhc_ar=_flag(
                "XENGINE_ENABLE_SM120_FUSE_MHC_AR", default=True, environ=env
            ),
            enable_sm120_mla_rope_prefetch=_flag(
                "XENGINE_ENABLE_SM120_MLA_ROPE_PREFETCH", default=True, environ=env
            ),
            prefill_tbo_min_tokens=prefill_tbo_min_tokens,
            explicit_prefill_tbo_min_tokens=explicit_prefill_tbo_min_tokens,
            prefill_tbo_min_ctx=prefill_tbo_min_ctx,
            prefill_tbo_ar_blocks=prefill_tbo_ar_blocks,
            b12x_compat_dir=env.get("XENGINE_B12X_COMPAT_DIR", "").strip(),
            b12x_cache_dir=b12x_cache_dir,
            b12x_autotune=_flag("XENGINE_B12X_AUTOTUNE", default=True, environ=env),
            nvfp4_act_mode=nvfp4_act_mode,
            qwen_enable_fused_gdn=parse_qwen_fused_gdn_enabled(env),
            qwen_gdn_decode_mode=parse_qwen_gdn_decode_mode(env),
            qwen_gdn_prefill_mode=parse_qwen_gdn_prefill_mode(env),
            qwen_gdn_state_dtype=parse_qwen_gdn_state_dtype(env),
            fp8_fmha_zero_c_qk=_flag(
                "XENGINE_SM120_FP8_FMHA_ZERO_C_QK", default=True, environ=env
            ),
            fp8_fmha_score_recycling=_flag(
                "XENGINE_SM120_FP8_FMHA_SCORE_RECYCLING", default=False, environ=env
            ),
            nvfp4_legacy_preprocess=_flag(
                "XENGINE_SM120_NVFP4_LEGACY_PREPROCESS", default=False, environ=env
            ),
            enable_certified_lm_head=_flag(
                "XENGINE_SM120_ENABLE_CERTIFIED_LM_HEAD", default=False, environ=env
            ),
            enable_tree_gdn_wy=_flag(
                "XENGINE_SM120_ENABLE_TREE_GDN_WY", default=False, environ=env
            ),
            dspark_tree_width=dspark_tree_width,
            enable_keyed_spec_sampling=_flag(
                "XENGINE_SM120_ENABLE_KEYED_SPEC_SAMPLING", default=False, environ=env
            ),
            policy_load_result=policy_load_result,
        )

    def apply_flashinfer_attention_env(
        self, environ: MutableMapping[str, str] | None = None
    ) -> None:
        """Propagate startup SM120 FlashInfer attention flags when not already overridden."""
        target = os.environ if environ is None else environ
        target["EVOKERNELS_QWEN_ENABLE_FUSED_GDN"] = str(int(self.qwen_enable_fused_gdn))
        target["EVOKERNELS_QWEN_GDN_DECODE_MODE"] = self.qwen_gdn_decode_mode
        target["EVOKERNELS_QWEN_GDN_PREFILL_MODE"] = self.qwen_gdn_prefill_mode
        if "XENGINE_SM120_PDL" in target:
            target["EVOKERNELS_SM120_PDL"] = target["XENGINE_SM120_PDL"]
        target.setdefault(
            "PRIMS_FMHA_ENABLE_CROSS_TILE_SCORE_RECYCLING",
            str(int(self.fp8_fmha_score_recycling)),
        )
        target.setdefault(
            "FLASHINFER_NVFP4_ATTN_LEGACY_PREPROCESS",
            str(int(self.nvfp4_legacy_preprocess)),
        )
