# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Typed Huawei Ascend 910C (CANN / `torch_npu`) runtime policy configuration.

Single source of truth for ``XENGINE_ASCEND_*`` environment variables. Mirrors
``sail_config.py`` so every Ascend 910C runtime knob is centrally parsed,
range-validated, and logged once at startup without scattered ``os.environ`` reads.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np

VALID_ASCEND_SPARSE_ATTN_BACKENDS = frozenset({"auto", "ascendc", "eager_bf16"})
VALID_ASCEND_MOE_BACKENDS = frozenset({"auto", "grouped_matmul", "eager_bf16", "mix_w8a8"})
VALID_ASCEND_HCCL_MODES = frozenset({"AUTO", "AIV", "AI_CPU", "HOST", "CCU_SCHED", "CCU_MS"})
VALID_ASCEND_P2P_BOOTSTRAP_MODES = frozenset({"auto", "file", "hccl"})

ASCEND_950_PCI_VENDOR = "0x19e5"
ASCEND_950_PCI_DEVICE = "0xd806"


def host_has_ascend_950_npu(sysfs_root: Path | None = None) -> bool:
    """Return True when PCI sysfs exposes an Ascend 950 (`0x19e5:0xd806`) NPU."""
    pci_dir = (Path("/sys") if sysfs_root is None else sysfs_root) / "bus" / "pci" / "devices"
    if not pci_dir.is_dir():
        return False
    for dev_dir in pci_dir.iterdir():
        try:
            vendor = (dev_dir / "vendor").read_text(encoding="utf-8").strip().lower()
            if vendor != ASCEND_950_PCI_VENDOR:
                continue
            device = (dev_dir / "device").read_text(encoding="utf-8").strip().lower()
            if device == ASCEND_950_PCI_DEVICE:
                return True
        except OSError:
            continue
    return False


def resolve_default_hccl_op_expansion_mode(
    *,
    sysfs_root: Path | None = None,
    soc_version: str = "",
) -> str:
    """Return default HCCL op-expansion mode (`CCU_SCHED` on Ascend 950, `AIV` otherwise)."""
    if str(soc_version).startswith("Ascend950") or host_has_ascend_950_npu(sysfs_root):
        return "CCU_SCHED"
    return "AIV"


def apply_hccl_op_expansion_mode_env(
    hccl_op_expansion_mode: str,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """Synchronize `HCCL_OP_EXPANSION_MODE` in `environ` (`os.environ` by default) with policy."""
    target = os.environ if environ is None else environ
    mode = str(hccl_op_expansion_mode).strip().upper()
    if mode == "HOST":
        target.pop("HCCL_OP_EXPANSION_MODE", None)
    elif mode:
        target["HCCL_OP_EXPANSION_MODE"] = mode


def _parse_int(name: str, default: int, *, environ: Mapping[str, str]) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc


def _parse_flag(
    name: str,
    default: bool,
    *,
    environ: Mapping[str, str],
    aliases: Sequence[str] = (),
) -> bool:
    for key in (name, *aliases):
        raw = environ.get(key)
        if raw is not None and raw.strip():
            return raw.strip().lower() not in ("0", "false", "no", "off")
    return default


def _parse_optional_int(name: str, *, environ: Mapping[str, str]) -> int | None:
    raw = environ.get(name, "").strip()
    if not raw or raw.lower() == "auto":
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if val <= 0:
        raise ValueError(f"{name} must be > 0 when set (got {val})")
    return val


def _parse_optional_flag(name: str, *, environ: Mapping[str, str]) -> bool | None:
    raw = environ.get(name)
    if raw is None:
        return None
    norm = raw.strip().lower()
    if not norm or norm == "auto":
        return None
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Invalid boolean/auto value for {name}: {raw!r}; expected 0/1/true/false/auto"
    )


def _parse_int_tuple(
    name: str, default: tuple[int, ...], *, environ: Mapping[str, str]
) -> tuple[int, ...]:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        values = tuple(sorted({int(part) for part in raw.split(",") if part.strip()}))
    except ValueError as exc:
        raise ValueError(f"Invalid integer list for {name}: {raw!r}") from exc
    if not values or any(v <= 0 for v in values):
        raise ValueError(
            f"{name} must be a comma-separated list of positive integers (got {raw!r})"
        )
    return values


@dataclass(frozen=True)
class AscendRuntimeConfig:
    """Validated Ascend 910C runtime settings parsed from ``XENGINE_ASCEND_*``."""

    enable_npugraph: bool = True
    hccl_op_expansion_mode: str = "AIV"
    sparse_attn_backend: str = "auto"
    moe_backend: str = "auto"
    use_nz_weights: bool = True
    w8a8_attn: bool | None = None
    enable_ascendc_ops: bool = True
    enable_mix_mla: bool = True
    enable_mix_sparse_prefill: bool = True
    enable_indexer_topk: bool = True
    enable_dp_attn: bool = True
    dp_size: int = 0
    enable_mega_moe: bool = True
    enable_mega_w4a8: bool = True
    enable_mega_shared_fusion: bool = True
    enable_mxfp8_dense: bool = True
    enable_mxfp4_gmm: bool = True
    enable_ep8_sp_moe: bool = True
    ep8_sp_moe_min_rows: int = 32
    enable_kv_fp8: bool = False
    enable_engram_cpu_offload: bool = False
    aux_aiv_cap: int | None = None
    enable_cube_moe: bool = False
    enable_cube_w4a8_moe: bool = False
    ep_size: int = 1
    flash_offload_hot_pages: int = 0
    allow_synthetic_weights: bool = False
    observe_path: str = ""
    graph_tiers: tuple[int, ...] = (256, 512, 2048, 4096, 8192, 16384, 32768, 65536)
    no_aclnn: bool = False
    disable_fia: bool = False
    aot_ops_lib: str = ""
    p2p_bootstrap_mode: str = "auto"
    scheduler_attention_dp_width: int = 0

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        sysfs_root: Path | None = None,
    ) -> AscendRuntimeConfig:
        env = os.environ if environ is None else environ

        enable_npugraph = _parse_flag("XENGINE_ASCEND_ENABLE_NPUGRAPH", True, environ=env)
        hccl_mode = env.get("XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE", "").strip().upper() or "AUTO"
        if hccl_mode not in VALID_ASCEND_HCCL_MODES:
            raise ValueError(
                f"Unsupported XENGINE_ASCEND_HCCL_OP_EXPANSION_MODE={hccl_mode!r}; "
                f"expected one of {sorted(VALID_ASCEND_HCCL_MODES)}"
            )
        if hccl_mode == "AUTO":
            hccl_mode = resolve_default_hccl_op_expansion_mode(sysfs_root=sysfs_root)
        sparse_attn_backend = (
            env.get("XENGINE_ASCEND_SPARSE_ATTN_BACKEND", "auto").strip().lower() or "auto"
        )
        if sparse_attn_backend not in VALID_ASCEND_SPARSE_ATTN_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_ASCEND_SPARSE_ATTN_BACKEND={sparse_attn_backend!r}; "
                f"expected one of {sorted(VALID_ASCEND_SPARSE_ATTN_BACKENDS)}"
            )
        moe_backend = env.get("XENGINE_ASCEND_MOE_BACKEND", "auto").strip().lower() or "auto"
        if moe_backend not in VALID_ASCEND_MOE_BACKENDS:
            raise ValueError(
                f"Unsupported XENGINE_ASCEND_MOE_BACKEND={moe_backend!r}; "
                f"expected one of {sorted(VALID_ASCEND_MOE_BACKENDS)}"
            )
        use_nz_weights = _parse_flag(
            "XENGINE_ASCEND_USE_NZ_WEIGHTS",
            True,
            environ=env,
            aliases=("XENGINE_ASCEND_WEIGHT_NZ",),
        )
        w8a8_attn = _parse_optional_flag("XENGINE_ASCEND_W8A8_ATTN", environ=env)
        enable_ascendc_ops = _parse_flag("XENGINE_ASCEND_ENABLE_ASCENDC_OPS", True, environ=env)
        enable_mix_mla = _parse_flag("XENGINE_ASCEND_MIX_MLA", True, environ=env)
        enable_mix_sparse_prefill = _parse_flag(
            "XENGINE_ASCEND_MIX_SPARSE_PREFILL", True, environ=env
        )
        enable_indexer_topk = _parse_flag("XENGINE_ASCEND_INDEXER_TOPK", True, environ=env)
        enable_dp_attn = _parse_flag("XENGINE_ASCEND_DP_ATTN", True, environ=env)
        dp_size = _parse_int("XENGINE_ASCEND_DP_SIZE", 0, environ=env)
        if dp_size not in (0, 1, 2, 4):
            raise ValueError(f"XENGINE_ASCEND_DP_SIZE must be one of (0, 1, 2, 4) (got {dp_size})")
        scheduler_attention_dp_width = _parse_int(
            "XENGINE_SCHEDULER_ATTENTION_DP_WIDTH", 0, environ=env
        )
        if scheduler_attention_dp_width not in (0, 1, 2, 4):
            raise ValueError(
                "XENGINE_SCHEDULER_ATTENTION_DP_WIDTH must be one of (0, 1, 2, 4) "
                f"(got {scheduler_attention_dp_width})"
            )
        enable_mega_moe = _parse_flag(
            "XENGINE_ASCEND_MEGA_MOE",
            True,
            environ=env,
            aliases=("XENGINE_ASCEND_MEGAMOE",),
        )
        raw_w4a8 = env.get("XENGINE_ASCEND_W4A8_MOE")
        mega_w4a8_default = (
            _parse_flag("XENGINE_ASCEND_W4A8_MOE", True, environ=env)
            if raw_w4a8 is not None and raw_w4a8.strip()
            else True
        )
        enable_mega_w4a8 = _parse_flag(
            "XENGINE_ASCEND_MEGA_W4A8",
            mega_w4a8_default,
            environ=env,
            aliases=("XENGINE_ASCEND_MEGAMOE_W4A8",),
        )
        enable_mega_shared_fusion = _parse_flag(
            "XENGINE_ASCEND_MEGA_SHARED_FUSION",
            True,
            environ=env,
            aliases=("XENGINE_ASCEND_MEGAMOE_SHARED_FUSION",),
        )
        enable_mxfp8_dense = _parse_flag("XENGINE_ASCEND_MXFP8_DENSE", True, environ=env)
        enable_mxfp4_gmm = _parse_flag("XENGINE_ASCEND_MXFP4_GMM", True, environ=env)
        enable_ep8_sp_moe = _parse_flag(
            "XENGINE_ASCEND_EP8_SP_MOE",
            True,
            environ=env,
            aliases=("XENGINE_ASCEND_CCU_EP8_SP_MOE",),
        )
        ep8_sp_moe_min_rows = _parse_int("XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS", 32, environ=env)
        if ep8_sp_moe_min_rows < 16 or ep8_sp_moe_min_rows > 4096:
            raise ValueError(
                "XENGINE_ASCEND_EP8_SP_MOE_MIN_ROWS must be in [16, 4096] "
                f"(got {ep8_sp_moe_min_rows})"
            )
        enable_kv_fp8 = _parse_flag(
            "XENGINE_ASCEND_KV_FP8",
            False,
            environ=env,
            aliases=("XENGINE_ASCEND_KV_C8_QUANT",),
        )
        enable_engram_cpu_offload = _parse_flag(
            "XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD", False, environ=env
        )
        aux_aiv_cap = _parse_optional_int("XENGINE_ASCEND_AUX_AIV_CAP", environ=env)
        enable_cube_moe = _parse_flag("XENGINE_ASCEND_CUBE_MOE", False, environ=env)
        enable_cube_w4a8_moe = _parse_flag("XENGINE_ASCEND_W4A8_MOE", False, environ=env)
        ep_size = _parse_int("XENGINE_ASCEND_EP_SIZE", 1, environ=env)
        if ep_size not in (1, 2, 4, 8, 16):
            raise ValueError(
                f"XENGINE_ASCEND_EP_SIZE must be one of (1, 2, 4, 8, 16) (got {ep_size})"
            )
        flash_offload_hot_pages = _parse_int("XENGINE_ASCEND_FLASH_HOT_PAGES", 0, environ=env)
        if flash_offload_hot_pages < 0:
            raise ValueError(
                f"XENGINE_ASCEND_FLASH_HOT_PAGES must be >= 0 (got {flash_offload_hot_pages})"
            )
        allow_synthetic_weights = _parse_flag(
            "XENGINE_ASCEND_ALLOW_SYNTHETIC_WEIGHTS", False, environ=env
        )
        observe_path = env.get("XENGINE_ASCEND_OBSERVE_PATH", "").strip()
        graph_tiers = _parse_int_tuple(
            "XENGINE_ASCEND_GRAPH_TIERS",
            (256, 512, 2048, 4096, 8192, 16384, 32768, 65536),
            environ=env,
        )
        no_aclnn = _parse_flag("XENGINE_ASCEND_NO_ACLNN", False, environ=env)
        disable_fia = _parse_flag("XENGINE_ASCEND_DISABLE_FIA", False, environ=env)
        aot_ops_lib = env.get("XENGINE_ASCEND_AOT_OPS_LIB", "").strip()
        p2p_bootstrap_mode = env.get("XENGINE_ASCEND_P2P_BOOTSTRAP", "auto").strip().lower() or "auto"
        if p2p_bootstrap_mode not in VALID_ASCEND_P2P_BOOTSTRAP_MODES:
            raise ValueError(
                f"Unsupported XENGINE_ASCEND_P2P_BOOTSTRAP={p2p_bootstrap_mode!r}; "
                f"expected one of {sorted(VALID_ASCEND_P2P_BOOTSTRAP_MODES)}"
            )

        return cls(
            enable_npugraph=enable_npugraph,
            hccl_op_expansion_mode=hccl_mode,
            sparse_attn_backend=sparse_attn_backend,
            moe_backend=moe_backend,
            use_nz_weights=use_nz_weights,
            w8a8_attn=w8a8_attn,
            enable_ascendc_ops=enable_ascendc_ops,
            enable_mix_mla=enable_mix_mla,
            enable_mix_sparse_prefill=enable_mix_sparse_prefill,
            enable_indexer_topk=enable_indexer_topk,
            enable_dp_attn=enable_dp_attn,
            dp_size=dp_size,
            enable_mega_moe=enable_mega_moe,
            enable_mega_w4a8=enable_mega_w4a8,
            enable_mega_shared_fusion=enable_mega_shared_fusion,
            enable_mxfp8_dense=enable_mxfp8_dense,
            enable_mxfp4_gmm=enable_mxfp4_gmm,
            enable_ep8_sp_moe=enable_ep8_sp_moe,
            ep8_sp_moe_min_rows=ep8_sp_moe_min_rows,
            enable_kv_fp8=enable_kv_fp8,
            enable_engram_cpu_offload=enable_engram_cpu_offload,
            aux_aiv_cap=aux_aiv_cap,
            enable_cube_moe=enable_cube_moe,
            enable_cube_w4a8_moe=enable_cube_w4a8_moe,
            ep_size=ep_size,
            flash_offload_hot_pages=flash_offload_hot_pages,
            allow_synthetic_weights=allow_synthetic_weights,
            observe_path=observe_path,
            graph_tiers=graph_tiers,
            no_aclnn=no_aclnn,
            disable_fia=disable_fia,
            aot_ops_lib=aot_ops_lib,
            p2p_bootstrap_mode=p2p_bootstrap_mode,
            scheduler_attention_dp_width=scheduler_attention_dp_width,
        )

    def format_log_fragment(self) -> str:
        return (
            f"ascend_npugraph={int(self.enable_npugraph)} "
            f"ascend_hccl={self.hccl_op_expansion_mode} "
            f"ascend_attn={self.sparse_attn_backend} "
            f"ascend_moe={self.moe_backend} "
            f"ascend_nz={int(self.use_nz_weights)} "
            f"ascend_w8a8_attn={'auto' if self.w8a8_attn is None else int(self.w8a8_attn)} "
            f"ascend_c={int(self.enable_ascendc_ops)} "
            f"ascend_mix_mla={int(self.enable_mix_mla)} "
            f"ascend_mix_sparse={int(self.enable_mix_sparse_prefill)} "
            f"ascend_idx_topk={int(self.enable_indexer_topk)} "
            f"ascend_dp_attn={int(self.enable_dp_attn)} "
            f"ascend_dp={self.dp_size} "
            f"ascend_mega_moe={int(self.enable_mega_moe)} "
            f"ascend_mega_w4a8={int(self.enable_mega_w4a8)} "
            f"ascend_mega_sh={int(self.enable_mega_shared_fusion)} "
            f"ascend_mxfp8_dense={int(self.enable_mxfp8_dense)} "
            f"ascend_mxfp4_gmm={int(self.enable_mxfp4_gmm)} "
            f"ascend_ep8_sp_moe={int(self.enable_ep8_sp_moe)}@{self.ep8_sp_moe_min_rows} "
            f"ascend_kv_fp8={int(self.enable_kv_fp8)} "
            f"ascend_engram_cpu={int(self.enable_engram_cpu_offload)} "
            f"ascend_aux_aiv={'auto' if self.aux_aiv_cap is None else self.aux_aiv_cap} "
            f"ascend_cube_moe={int(self.enable_cube_moe)} "
            f"ascend_w4a8_moe={int(self.enable_cube_w4a8_moe)} "
            f"ascend_ep={self.ep_size} "
            f"ascend_flash_hot={self.flash_offload_hot_pages} "
            f"ascend_tiers={','.join(str(t) for t in self.graph_tiers)} "
            f"ascend_no_aclnn={int(self.no_aclnn)} "
            f"ascend_disable_fia={int(self.disable_fia)} "
            f"ascend_p2p_boot={self.p2p_bootstrap_mode}"
        )


def select_dspark_draft_bucket(num_seqs: int, draft_buckets: Sequence[int]) -> int:
    """Return smallest captured DSpark draft-graph bucket >= `num_seqs`, or `0` for eager fallback."""
    if num_seqs <= 0 or not draft_buckets:
        return 0
    for b in draft_buckets:
        if num_seqs <= int(b):
            return int(b)
    return 0


def w4a8_route_chunk_limit(
    *, world_size: int, local_experts: int, max_e_loc: int, top_k: int, max_slots: int
) -> int:
    # Older kernels split 48 experts into two independent 24-expert passes.
    split = local_experts == 48 and max_e_loc < 48
    experts = 24 if split else local_experts
    # Each expert can waste seven lanes in its final eight-token slot.
    capacity = (8 * min(128, max_slots) - 7 * experts) // (world_size * top_k)
    if capacity < 1:
        raise ValueError("Insufficient W4A8 route slots for one token per rank")
    return min(capacity, 12 if experts == 48 else 16)


def build_mega_moe_active_mask_slice(
    pad_rows: int,
    tp_size: int,
    tp_rank: int,
    *,
    active_rows: int | None = None,
    active_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Build `[m_chunk]` `int8` `x_active_mask` for one TP rank of `aclnnMegaMoe`.

    Marks `1` for real tokens owned by `(dp_rank, tp_rank)` and `0` for idle DP ranks
    (`active_rows == 0`), contiguous bucket padding, unmapped ragged/mixed slots, and
    trailing SP8 padding (`idx >= pad_rows`).
    """
    m_chunk = (pad_rows + tp_size - 1) // tp_size
    if m_chunk <= 0:
        return np.empty(0, dtype=np.int8)
    tok_beg = tp_rank * m_chunk
    tok_end = tok_beg + m_chunk
    if active_indices is not None:
        out = np.zeros(m_chunk, dtype=np.int8)
        if active_indices.size > 0:
            hi = min(tok_end, pad_rows)
            in_slice = active_indices[(active_indices >= tok_beg) & (active_indices < hi)]
            if in_slice.size > 0:
                out[in_slice - tok_beg] = 1
        return out
    limit = pad_rows if active_rows is None else min(max(int(active_rows), 0), pad_rows)
    if tok_beg >= limit:
        return np.zeros(m_chunk, dtype=np.int8)
    if tok_end <= limit:
        return np.ones(m_chunk, dtype=np.int8)
    out = np.zeros(m_chunk, dtype=np.int8)
    out[: limit - tok_beg] = 1
    return out


MEGA_MOE_SHARED_KWARGS: tuple[str, ...] = (
    "shared_l1_weights",
    "shared_l2_weights",
    "shared_l1_weights_sf",
    "shared_l2_weights_sf",
    "shared_l1_bias",
    "shared_l2_bias",
)


def mega_moe_supports_shared_fusion(soc_version: str) -> bool:
    """Return True only on Ascend 950 (`arch35`) where `aclnnMegaMoe` executes shared experts.

    In CANN 9.3.0-beta.1 on Atlas A3 (`arch22`, e.g. `Ascend910_9362`/`Ascend910_9392`),
    `arch22/mega_moe.cpp` accepts `shared_l1_weights`/`shared_l2_weights` without raising an
    error but never forwards them to `op.Init(...)`, silently zeroing shared-expert outputs.
    """
    return str(soc_version).startswith("Ascend950")


def mega_moe_uses_mxfp4(soc_version: str) -> bool:
    """Return True on Ascend 950 (`arch35`) where `aclnnMegaMoe` runs native W4A8-MXFP4.

    On Ascend 950 (`dav_3510`), CANN `MegaMoe` only supports `dispatch_quant_mode=4`
    (MXFP) with FP8 E4M3 activations (`torch.float8_e4m3fn`), packed FP4 E2M1 weights
    (`weight_type=296`, `FRACTAL_NZ`), E8M0 paired scales (`torch.float8_e8m0fnu`), and
    `x_active_mask=None`.
    """
    return str(soc_version).startswith("Ascend950")


def resolve_ascend_dp_size(
    requested_dp: int,
    *,
    world_size: int,
    enable_dp_attn: bool,
    soc_version: str,
) -> int:
    """Resolve effective Attention DP size for Ascend SoCs.

    On 8-NPU Ascend 950 (`arch35`, commonly deployed as two 4-NPU full-mesh UB
    islands connected over `SYS`), defaulting `dp_size=0` (auto) to `DP=2 x TP=4`
    keeps all 40-layer Attention AllReduces inside each 4-NPU UB island (`[0..3]`
    and `[4..7]`), improving Output TPS across all concurrency tiers with
    token-for-token Greedy parity. Explicit `XENGINE_ASCEND_DP_SIZE=1` or
    `XENGINE_ASCEND_DP_ATTN=0` forces `DP=1 x TP=8`.
    """
    if not enable_dp_attn or requested_dp == 1:
        return 1
    if world_size == 16:
        return 4 if requested_dp == 4 else 2
    if world_size == 8:
        if requested_dp == 2:
            return 2
        if requested_dp == 0 and str(soc_version).startswith("Ascend950"):
            return 2
        return 1
    return 1


def resolve_sparse_attn_backend(requested: str, *, soc_version: str) -> str:
    """Resolve effective sparse attention backend for the detected Ascend SoC.

    On Ascend 950 (`arch35`, CANN 9.2.1), `npu_fused_infer_attention_score` returns
    `lse=+inf` on all-masked rows and stalls under serving traffic, so `auto`
    defaults to `eager_bf16` while preserving explicit user overrides.
    """
    if requested == "auto" and str(soc_version).startswith("Ascend950"):
        return "eager_bf16"
    return requested


def fia_supports_block_size(block_size: int, *, soc_version: str) -> bool:
    """Return True if CANN `FusedInferAttentionScore` supports paged `block_size` on `soc_version`.

    On Ascend 950 (`dav_3510`, CANN 9.3.x), `aclnnFusedInferAttentionScoreV5` enforces
    `block_size` to be a multiple of 128 in `[128, 1024]` and fails tiling on `block_size=16`.
    """
    blk = int(block_size)
    if blk <= 0:
        return False
    if str(soc_version).startswith("Ascend950"):
        return 128 <= blk <= 1024 and (blk % 128) == 0
    return True


def chunk_gdn_supported(soc_version: str) -> bool:
    """Return True if CANN `npu_chunk_gated_delta_rule` is safe on `soc_version`.

    On Ascend 950 (`dav_3510`, CANN 9.3.0.P253), `aclnnChunkGatedDeltaRule` segfaults
    inside native `torch_npu._C` on `DT_INT32` `actual_seq_lengths`; fall back to
    the Ascend C AOT GDN prefill recurrence path.
    """
    return not str(soc_version).startswith("Ascend950")


def qwen4_mix_w8a8_supported(soc_version: str) -> bool:
    """Return True if 910C (`dav-2201`) `qwen4_mix_w8a8_moe` Cube fractal layout matches `soc_version`.

    On Ascend 950 (`dav_3510`), the 910C direct-L0A zZ fractal layout diverges numerically
    (`cos ~ 0.005`), whereas non-NZ CANN `w8a8_gmm` achieves `cos > 0.9997` vs BF16.
    """
    return not str(soc_version).startswith("Ascend950")


def qwen4_qsa_splitk_supported(soc_version: str) -> bool:
    """Return True if `qwen4_qsa_paged_gqa_splitk_reduce` is numerically verified on `soc_version`.

    On Ascend 950 (`dav_3510`), stage-2 split-K reduce drops `sp=0` on head 0 (`max_diff ~ 0.34`),
    while single-pass `qsa_paged_gqa_gated` (`num_splits=1`) is bit-exact.
    """
    return not str(soc_version).startswith("Ascend950")


def qwen4_wy_cube_supported(soc_version: str) -> bool:
    """Return True if 910C (`dav-2201`) Cube fractal WY-128 kernels match `soc_version`.

    On Ascend 950 (`dav_3510`), the 910C Cube fractal `qwen4_cube_wy_kernels` diverge
    (`cos ~ 0.58` / `NaN`), whereas Pure-BMM + AIV WY-128 parallel scan achieves
    `y_cos > 0.99998` and `s_cos > 0.99998` vs FP32 recurrence.
    """
    return not str(soc_version).startswith("Ascend950")


def wrap_guarded_mega_moe(raw_fn: Callable[..., Any], *, soc_version: str) -> Callable[..., Any]:
    """Fail-closed guard blocking `MegaMoE` shared-expert fusion on non-`arch35` SoCs."""
    soc = str(soc_version)
    if mega_moe_supports_shared_fusion(soc):
        return raw_fn

    def _guarded_mega_moe(*args: Any, **kwargs: Any) -> Any:
        for key in MEGA_MOE_SHARED_KWARGS:
            if kwargs.get(key) is not None:
                raise RuntimeError(
                    f"[Ascend-MegaMoE-SharedGuard] Passing {key!r} to aclnnMegaMoe is "
                    f"forbidden on {soc!r} (arch22 silently zeroes shared-expert outputs in "
                    "CANN 9.3.0-beta.1). Fix: execute shared_experts explicitly outside "
                    "MegaMoE, or run on Ascend 950 (arch35)."
                )
        return raw_fn(*args, **kwargs)

    return _guarded_mega_moe


def resolve_w8a8_attn_enabled(w8a8_attn: bool | None, *, aiv_cores: int) -> bool:
    """Return True when W8A8 `wq_b`/`wo_a` should be enabled for this Ascend SoC.

    Defaults to enabled on bandwidth-bound 40-AIV chips (`aiv_cores < 48`, e.g.
    `Ascend910_9362`) and disabled on full-clock 48-AIV chips (`Ascend910_9392`,
    192 MB L2) where BF16 NZ beats W8A8 across `rows=5..1024`. An explicit
    `XENGINE_ASCEND_W8A8_ATTN` override (`1`/`0`) takes precedence.
    """
    if w8a8_attn is not None:
        return w8a8_attn
    return aiv_cores < 48


def is_mxfp8_triton_aligned(hidden: int) -> bool:
    """Return True iff `x_fp8` (`hidden` B) and `x_sf` (`hidden // 32` B) row strides are 32B-aligned."""
    h = int(hidden)
    return h > 0 and (h % 1024) == 0


def mxfp8_router_packed_bytes(hidden: int, top_k: int) -> int:
    """Return 32B-aligned packed byte width for `(x_fp8, x_sf, topk_ids, topk_w)`."""
    h = int(hidden)
    sf_aligned = ((h // 32 + 31) // 32) * 32
    k_aligned = ((int(top_k) + 7) // 8) * 8
    raw = h + sf_aligned + 2 * k_aligned * 4
    return ((raw + 31) // 32) * 32
