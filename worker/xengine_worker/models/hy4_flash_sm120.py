# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit TP=8 FP8/BF16 SM120 runner for Tencent-Hunyuan/Hy4-flash (`hy_v4_flash`) in xengine.

Architecture (`HYV4FlashForConditionalGeneration` text backbone, `sm_120`):
- 42 layers (`hidden_size=3072`, `vocab_size=120832`): Layer 0 dense (`13824`) + Layers 1..41
  LatentMoE (`ℓ-MoE`, `512` routed experts in `1536` latent space, `top_k=16`, clamped SwiGLU
  `limit=10.0`, `1` shared expert, `combine_output_norm`).
- 4-stream identity Hyper-Connections (`iHC`, `hc_mult=4`, `hc_magnitude=2.0`, `hc_eps=1e-6`,
  Sinkhorn-free FP32 stream mixing) + final `hc_head` collapse.
- Hybrid Gated MLA + Learnable Attention Sinks: `12` `indexed_attention` (`H=32`, `IndexPool`
  `4:1` FP32 gated-softmax key pooling, `index_topk=2048`, `theta=1e7`) interleaved `2 + 10x(3:1)`
  with `30` `sliding_attention` (`H=64`, `sliding_window=512`, `theta=1e4`), `q_lora_rank=1024`,
  `kv_lora_rank=512`, `qk_nope=192`, `qk_rope=64`, `v_head_dim=256`.
- Dual-Pool KV Cache (Z3-proved `6`-page = `768`-token SWA ring + `128`-token Paged Indexed Pool).
- Head-Parallel (`2` heads/rank on `TP=8`) + Zero-HBM UVA Host-Pinned Offload for `63.5B` Engram
  memory tables (`engram_layer_ids=[2, 12, 22, 32]`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from xengine_worker.exec_audit import ExecutionPathAuditor
from evokernels.sm120.hy4_ops import (
    HY4_MLA_DECODE_SPLITS,
    hy4_apply_interleaved_rope_inplace,
    hy4_clamped_swiglu,
    hy4_compressed_indexer_recall_decode,
    hy4_decode_update_indexer_key_and_group,
    hy4_engram_gather,
    hy4_ep_latent_moe_local_experts,
    hy4_ihc_epilogue_inplace,
    hy4_ihc_prologue,
    hy4_linear_fp8_or_bf16,
    hy4_paged_mla_sink_decode,
    hy4_rmsnorm,
    hy4_write_mla_kv_cache,
    max_hy4_moe_tiles_for_pairs,
)
from evokernels.sm120.primitives.stream_widen import widen_streams_4x
from evokernels.sm120.qwen35_ops import get_qwen35_cuda_ext
from evokernels.sm120.shm_allreduce import HostMappedShmAllReduce
from xengine_worker.models.qwen35_moe import _Tp8ArgmaxShmChannel
from xengine_worker.p2p_probe import P2pTopologyReport, configure_adaptive_p2p_env
from xengine_worker.sampler import SlotPenaltyState, sample_tp8_logits
from xengine_worker.shm_bridge import (
    DECODE_GRAPH_BUCKETS,
    STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_LOGIT_MASK,
    STEP_FLAG_PENALTY,
    STEP_FLAG_SAMPLING,
    SeqResult,
    ShmBridge,
    StepHeader,
    StepPlanView,
    select_decode_bucket,
)
from xengine_worker.spec_decode import VerifiedSequence, seq_results, verify_batch


@dataclass(frozen=True)
class _Hy4LaunchedStep:
    parity: int
    num_sample: int
    sample_rows_np: np.ndarray
    slot_np: np.ndarray
    token_ids_np: np.ndarray
    positions_np: np.ndarray
    query_start_np: np.ndarray
    is_speculative: bool
    engram_deferred: bool


def _normalize_layer_type(raw_kind: str) -> str:
    if raw_kind in ("deepseek_sparse_attention", "indexed_attention"):
        return "indexed_attention"
    return "sliding_attention"


@dataclass(frozen=True)
class Hy4FlashTextConfig:
    """Validated architectural constants for `Tencent-Hunyuan/Hy4-flash` (`hy_v4_flash`)."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_hidden_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    swa_num_attention_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rms_norm_eps: float
    hc_mult: int
    hc_magnitude: float
    hc_eps: float
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    norm_topk_prob: bool
    swiglu_limit: float
    sliding_window: int
    index_kpool: int
    index_topk: int
    index_n_heads: int
    index_head_dim: int
    indexed_rope_theta: float
    sliding_rope_theta: float
    layer_types: tuple[str, ...]
    mlp_layer_types: tuple[str, ...]
    engram_layer_ids: tuple[int, ...]
    engram_max_ngram_size: int
    engram_n_head_per_ngram: int
    engram_n_embed_per_ngram: int
    engram_pad_id: int
    engram_seed: int
    engram_lookup_table_size: int
    engram_fp8_embedding: bool
    engram_layer_head_vocab_sizes: dict[str, tuple[tuple[int, ...], ...]]
    image_token_id: int
    video_token_id: int
    max_position_embeddings: int
    is_fp8_checkpoint: bool
    fp8_block_size: int
    dfly_num_hidden_layers: int = 0
    dfly_target_kv_layers: tuple[int, ...] = ()
    dfly_target_index_layers: tuple[int, ...] = ()
    dfly_target_index_topk: int = 2048
    dfly_mask_token_id: int = 120009
    dfly_enable_hidden_correction: bool = True

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Hy4FlashTextConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)

        def _tc_or_top(key: str, default: Any = None) -> Any:
            val = tc.get(key)
            return raw.get(key, default) if val is None else val
        num_layers = int(tc.get("num_hidden_layers", 42))
        raw_ltypes = tc.get("layer_types")
        if raw_ltypes is None:
            ltypes = tuple(
                "indexed_attention" if (i < 2 or (i - 1) % 4 == 0) else "sliding_attention"
                for i in range(num_layers)
            )
        else:
            ltypes = tuple(_normalize_layer_type(str(x)) for x in raw_ltypes)

        raw_mtypes = tc.get("mlp_layer_types")
        if raw_mtypes is None:
            mtypes = ("dense",) + ("sparse",) * max(0, num_layers - 1)
        else:
            mtypes = tuple(str(x) for x in raw_mtypes)

        rope_params = tc.get("rope_parameters") or {}
        idx_rope = (
            rope_params.get("indexed_attention")
            or rope_params.get("deepseek_sparse_attention")
            or {}
        )
        swa_rope = rope_params.get("sliding_attention") or {}

        raw_engram_vocabs = tc.get("engram_layer_head_vocab_sizes") or {}
        engram_vocabs = {
            str(k): tuple(tuple(int(s) for s in order) for order in orders)
            for k, orders in raw_engram_vocabs.items()
        }
        qcfg = tc.get("quantization_config") or raw.get("quantization_config") or {}
        is_fp8 = str(qcfg.get("quant_method", "")).lower() == "fp8"
        blk = qcfg.get("weight_block_size", [128, 128])
        blk_sz = int(blk[0]) if isinstance(blk, list) and blk else 128

        dfly_num_layers = int(_tc_or_top("dfly_num_hidden_layers", 0) or 0)
        raw_dfly_kv = _tc_or_top("dfly_target_kv_layers", None)
        dfly_kv_layers = tuple(int(x) for x in (raw_dfly_kv or ()))
        raw_dfly_idx = _tc_or_top(
            "dfly_target_index_layer", _tc_or_top("dfly_target_index_layers", None)
        )
        dfly_idx_layers = tuple(int(x) for x in (raw_dfly_idx or dfly_kv_layers))
        dfly_topk = int(_tc_or_top("dfly_target_index_topk", tc.get("index_topk", 2048)))
        dfly_mask_id = int(_tc_or_top("dfly_mask_token_id", 120009))
        dfly_hc = bool(_tc_or_top("dfly_enable_hidden_correction", True))

        return cls(
            vocab_size=int(tc.get("vocab_size", 120832)),
            hidden_size=int(tc.get("hidden_size", 3072)),
            intermediate_size=int(tc.get("intermediate_size", 13824)),
            moe_hidden_size=int(
                tc.get("routed_expert_hidden_size", tc.get("moe_hidden_size", 1536))
            ),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 1536)),
            num_hidden_layers=num_layers,
            num_attention_heads=int(tc.get("num_attention_heads", 32)),
            swa_num_attention_heads=int(tc.get("swa_num_attention_heads", 64)),
            q_lora_rank=int(tc.get("q_lora_rank", 1024)),
            kv_lora_rank=int(tc.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(tc.get("qk_nope_head_dim", 192)),
            qk_rope_head_dim=int(tc.get("qk_rope_head_dim", 64)),
            v_head_dim=int(tc.get("v_head_dim", 256)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-5)),
            hc_mult=int(tc.get("hc_mult", 4)),
            hc_magnitude=float(tc.get("hc_magnitude", 2.0)),
            hc_eps=float(tc.get("hc_eps", 1e-6)),
            n_routed_experts=int(tc.get("n_routed_experts", 512)),
            n_shared_experts=int(tc.get("n_shared_experts", 1)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 16)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 3.998)),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            swiglu_limit=float(tc.get("swiglu_limit", 10.0)),
            sliding_window=int(tc.get("sliding_window", 512)),
            index_kpool=int(
                tc.get("compressed_indexer_compress_ratio", tc.get("index_kpool", 4))
            ),
            index_topk=int(tc.get("index_topk", 2048)),
            index_n_heads=int(tc.get("index_n_heads", 16)),
            index_head_dim=int(tc.get("index_head_dim", 128)),
            indexed_rope_theta=float(idx_rope.get("rope_theta", 10_000_000.0)),
            sliding_rope_theta=float(swa_rope.get("rope_theta", 10_000.0)),
            layer_types=ltypes,
            mlp_layer_types=mtypes,
            engram_layer_ids=tuple(int(x) for x in (tc.get("engram_layer_ids") or ())),
            engram_max_ngram_size=int(tc.get("engram_max_ngram_size", 3)),
            engram_n_head_per_ngram=int(tc.get("engram_n_head_per_ngram", 8)),
            engram_n_embed_per_ngram=int(tc.get("engram_n_embed_per_ngram", 768)),
            engram_pad_id=int(tc.get("engram_pad_id", 120002)),
            engram_seed=int(tc.get("engram_seed", 0)),
            engram_lookup_table_size=int(tc.get("engram_lookup_table_size", 120818)),
            engram_fp8_embedding=bool(tc.get("engram_fp8_embedding", False)),
            engram_layer_head_vocab_sizes=engram_vocabs,
            image_token_id=int(raw.get("image_token_id", 120120)),
            video_token_id=int(raw.get("video_token_id", 120124)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 1_048_576)),
            is_fp8_checkpoint=is_fp8,
            fp8_block_size=blk_sz,
            dfly_num_hidden_layers=dfly_num_layers,
            dfly_target_kv_layers=dfly_kv_layers,
            dfly_target_index_layers=dfly_idx_layers,
            dfly_target_index_topk=dfly_topk,
            dfly_mask_token_id=dfly_mask_id,
            dfly_enable_hidden_correction=dfly_hc,
        )


class _Hy4SafetensorReader:
    """Lazy shard reader resolving both raw ModelScope and converted HF HYV4Flash key names."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            self._weight_map: dict[str, str] = {str(k): str(v) for k, v in wmap.items()}
        else:
            single = model_dir / "model.safetensors"
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self._weight_map = {k: "model.safetensors" for k in f.keys()}
        self._handles: dict[str, Any] = {}

    def resolve_key(self, *candidates: str) -> str:
        prefixes = ("model.", "model.language_model.", "language_model.model.model.", "")
        for cand in candidates:
            if cand in self._weight_map:
                return cand
            stripped = cand
            for lead in ("model.language_model.", "language_model.model.model.", "model."):
                if stripped.startswith(lead):
                    stripped = stripped[len(lead) :]
                    break
            for pfx in prefixes:
                probe = f"{pfx}{stripped}"
                if probe in self._weight_map:
                    return probe
        raise KeyError(f"None of candidate keys {candidates} found in {self.model_dir}")

    def has_key(self, *candidates: str) -> bool:
        try:
            self.resolve_key(*candidates)
            return True
        except KeyError:
            return False

    def get_slice(self, *candidates: str) -> Any:
        key = self.resolve_key(*candidates)
        shard = self._weight_map[key]
        if shard not in self._handles:
            self._handles[shard] = safe_open(
                str(self.model_dir / shard), framework="pt", device="cpu"
            )
        return self._handles[shard].get_slice(key)

    def close(self) -> None:
        self._handles.clear()


@dataclass
class Hy4IhcWeights:
    fn: torch.Tensor
    scale: torch.Tensor
    base: torch.Tensor


@dataclass
class Hy4IndexerWeights:
    query_proj: torch.Tensor
    head_weight_proj: torch.Tensor
    token_key_proj: torch.Tensor
    token_key_norm: torch.Tensor
    key_value_proj: torch.Tensor
    key_gate_proj: torch.Tensor
    key_norm: torch.Tensor
    intra_group_ape: torch.Tensor


@dataclass
class Hy4AttentionWeights:
    is_indexed: bool
    pool_idx: int
    local_heads: int
    q_a_proj: torch.Tensor
    q_a_norm: torch.Tensor
    q_b_proj: torch.Tensor
    q_b_scale: torch.Tensor | None
    kv_a_proj: torch.Tensor
    kv_a_norm: torch.Tensor
    w_uk: torch.Tensor  # [H_local, 192, 512] BF16
    w_uv: torch.Tensor  # [H_local, 256, 512] BF16
    linear_gate: torch.Tensor
    linear_gate_scale: torch.Tensor | None
    o_proj: torch.Tensor
    o_proj_scale: torch.Tensor | None
    sinks: torch.Tensor  # [H_local] FP32
    post_proj_norm: torch.Tensor
    indexer: Hy4IndexerWeights | None
    fused_gate_qa_kva: torch.Tensor | None = None


@dataclass
class Hy4DenseMlpWeights:
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor
    post_fc2_norm: torch.Tensor
    fused_gate_up_proj: torch.Tensor | None = None


@dataclass
class Hy4LatentMoeWeights:
    router_w: torch.Tensor  # [E, H] FP32
    router_bias: torch.Tensor  # [E] FP32
    pre_expert_proj: torch.Tensor  # [1536, 3072] BF16
    post_expert_proj: torch.Tensor  # [3072, 1536] BF16
    experts_gate_up: torch.Tensor  # [E_local, 3072, 1536] FP8 or BF16
    experts_gate_up_scale: torch.Tensor | None
    experts_down: torch.Tensor  # [E_local, 1536, 1536] FP8 or BF16
    experts_down_scale: torch.Tensor | None
    shared_gate_proj: torch.Tensor
    shared_up_proj: torch.Tensor
    shared_down_proj: torch.Tensor
    combine_output_norm: torch.Tensor
    expert_lo: int
    expert_hi: int
    fused_pre_and_shared_gu: torch.Tensor | None = None


@dataclass
class Hy4EngramWeights:
    layer_id_1based: int
    head_lo: int
    head_hi: int
    local_moduli: torch.Tensor  # [local_heads] I64 GPU
    local_orders: tuple[int, ...]
    local_head_offsets: torch.Tensor  # [local_heads] I64 GPU
    lookup_table: torch.Tensor  # [table_size] I32 GPU
    hash_multipliers: torch.Tensor  # [max_ngram_size] I64 GPU
    embedding_table: torch.Tensor  # [sum_local_vocab, head_dim] BF16 (GPU or pinned CPU UVA)
    per_head_norms: tuple[torch.Tensor, ...]
    value_proj_w_local: torch.Tensor  # [H, local_heads * head_dim] BF16
    value_proj_b: torch.Tensor | None  # applied once on rank 0 before AllReduce
    key_projs_w_local: tuple[torch.Tensor, ...]
    key_projs_b: tuple[torch.Tensor | None, ...]
    norm_key_w: tuple[torch.Tensor, ...]
    norm_query_w: tuple[torch.Tensor, ...]
    unified_pre_gamma: torch.Tensor
    unified_per_hc_scales: torch.Tensor  # [4, H] BF16


@dataclass
class Hy4DecoderLayerWeights:
    layer_idx: int
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    attn_hc: Hy4IhcWeights
    ffn_hc: Hy4IhcWeights
    attn: Hy4AttentionWeights
    dense_mlp: Hy4DenseMlpWeights | None
    moe_mlp: Hy4LatentMoeWeights | None
    engram: Hy4EngramWeights | None


def _draw_engram_hash_multipliers(
    *, seed: int, layer_id_1based: int, max_ngram_size: int, compressed_vocab_size: int
) -> list[int]:
    half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
    gen = np.random.default_rng(seed + 10007 * layer_id_1based)
    drawn = gen.integers(0, half_bound, size=max_ngram_size, dtype=np.int64)
    return [int(x) for x in (drawn * 2 + 1)]


class Hy4FlashStepRunner:
    """Explicit SM120 GPU step runner for Tencent-Hunyuan/Hy4-flash (`TP=8`, FP8/BF16)."""

    SWA_RING_PAGES: int = 6  # Z3-proved collision-free (`6 * 128 = 768` tokens >= 511 + 6)

    def __init__(
        self,
        *,
        model_dir: Path,
        rank: int,
        bridge: ShmBridge | None,
        dist_init_file: str,
        allreduce_name: str,
        allreduce_blocks: int,
        allreduce_threads: int,
        num_kv_pages: int,
        runtime_config: Any | None = None,
        standalone_world_size: int | None = None,
        standalone_page_block_tokens: int = 128,
        standalone_max_seqs: int = 32,
        standalone_max_step_tokens: int = 512,
        standalone_max_pages_per_seq: int = 64,
        capture_graphs_on_init: bool = True,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.rank = rank
        self.bridge = bridge
        if bridge is not None:
            geom = bridge.superblock.geometry
            self.world_size = int(geom.world_size)
            self.page_block_tokens = int(geom.page_block_tokens)
            self.max_seqs = int(geom.max_seqs)
            self.max_step_tokens = int(geom.max_step_tokens)
            self.max_pages_per_seq = int(geom.max_pages_per_seq)
        else:
            self.world_size = int(standalone_world_size or 1)
            self.page_block_tokens = int(standalone_page_block_tokens)
            self.max_seqs = int(standalone_max_seqs)
            self.max_step_tokens = int(standalone_max_step_tokens)
            self.max_pages_per_seq = int(standalone_max_pages_per_seq)

        if self.world_size not in (1, 2, 4, 8):
            raise ValueError(f"Hy4FlashStepRunner requires world_size in {{1,2,4,8}}, got {self.world_size}")

        torch.cuda.set_device(rank)
        self.device = torch.device("cuda", rank)
        self.config = Hy4FlashTextConfig.from_model_dir(self.model_dir)
        if self.config.vocab_size % self.world_size != 0:
            raise ValueError(
                f"vocab_size={self.config.vocab_size} not divisible by world_size={self.world_size}"
            )
        self.vocab_per_rank = self.config.vocab_size // self.world_size
        self.dummy_slot = self.max_seqs
        self.num_kv_pages = int(num_kv_pages)
        self.dummy_page = self.num_kv_pages
        self.swa_ring_tokens = self.SWA_RING_PAGES * self.page_block_tokens

        from xengine_worker.env_config import WorkerRuntimeConfig

        self.runtime_config: WorkerRuntimeConfig = (
            runtime_config if runtime_config is not None else WorkerRuntimeConfig.from_env()
        )
        self.engram_host_offload: bool = self.runtime_config.hy4_engram_host_offload
        self.fused_ihc: bool = self.runtime_config.hy4_enable_fused_ihc
        raw_spec = self.runtime_config.spec_method
        self.spec_method: str = "dfly2" if raw_spec in ("dfly2", "dfly") else raw_spec
        if self.spec_method not in ("none", "ngram", "dfly2"):
            raise ValueError(
                f"Hy4FlashStepRunner supports spec_method in {{'none','ngram','dfly2'}}, got {raw_spec!r}"
            )
        self.num_spec_tokens: int = (
            int(self.runtime_config.num_spec_tokens) if self.spec_method != "none" else 0
        )
        self.dfly_max_dense_batch: int = 4
        self.dfly_max_sparse_batch: int = 1
        unique_dfly_idx = list(dict.fromkeys(self.config.dfly_target_index_layers))
        self._dfly_index_layer_to_slot: dict[int, int] = {
            lid: idx_s for idx_s, lid in enumerate(unique_dfly_idx)
        }
        self.max_model_len = min(
            int(self.runtime_config.max_model_len),
            self.config.max_position_embeddings,
            self.max_pages_per_seq * self.page_block_tokens,
        )
        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.sm120_policy_load_result,
        )

        self.exchange_group: Any = None
        self.nccl_group: Any = None
        self.communicator: HostMappedShmAllReduce | None = None
        self.argmax_channel: _Tp8ArgmaxShmChannel | None = None
        self.shm_max_ar_numel: int = max(self.max_step_tokens, 512) * 5 * self.config.hidden_size
        if self.world_size > 1:
            p2p_report: P2pTopologyReport = configure_adaptive_p2p_env(
                rank=rank,
                world_size=self.world_size,
                device_index=rank,
                dist_init_file=dist_init_file,
            )
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="gloo",
                    init_method=f"file://{dist_init_file}",
                    rank=rank,
                    world_size=self.world_size,
                    timeout=timedelta(minutes=30),
                )
            self.exchange_group = dist.group.WORLD
            self.nccl_group = (
                dist.new_group(backend="nccl") if dist.is_nccl_available() else None
            )
            ar_cap_rows = max(self.max_step_tokens, 2048)
            self.communicator = HostMappedShmAllReduce(
                name=allreduce_name,
                rank=rank,
                world_size=self.world_size,
                capacity_elements=ar_cap_rows * 5 * self.config.hidden_size,
                blocks=allreduce_blocks,
                threads=allreduce_threads,
                exchange_group=self.exchange_group,
                enable_pxb_p2p=p2p_report.pxb_shm_enabled,
                enable_pxb_bfp=self.runtime_config.shm_pxb_bfp_mode,
            )
            default_ar_rows = 2048 if self.communicator.pxb_enabled else 384
            self.shm_max_ar_numel = self.runtime_config.effective_shm_max_ar_numel(
                default_ar_rows * 5 * self.config.hidden_size
            )
            if self.world_size == 8:
                self.argmax_channel = _Tp8ArgmaxShmChannel(
                    name=f"{allreduce_name}_argmax",
                    rank=rank,
                    world_size=self.world_size,
                    device=self.device,
                    exchange_group=self.exchange_group,
                    max_rows_per_step=max(512, self.max_step_tokens, self.max_seqs),
                )

        # Build RoPE inverse frequencies (FP32):
        rope_dim = self.config.qk_rope_head_dim
        ar = torch.arange(0, rope_dim, 2, dtype=torch.float32, device=self.device) / float(rope_dim)
        self.indexed_inv_freq = 1.0 / (self.config.indexed_rope_theta**ar)
        self.sliding_inv_freq = 1.0 / (self.config.sliding_rope_theta**ar)

        # Allocate Dual-Pool KV Cache + IndexPool Cache:
        num_idx_layers = sum(1 for t in self.config.layer_types if t == "indexed_attention")
        num_swa_layers = self.config.num_hidden_layers - num_idx_layers
        kv_width = self.config.kv_lora_rank + self.config.qk_rope_head_dim
        self.indexed_kv_cache = torch.zeros(
            (max(1, num_idx_layers), self.num_kv_pages + 1, self.page_block_tokens, kv_width),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.swa_kv_cache = torch.zeros(
            (max(1, num_swa_layers), self.max_seqs + 1, self.swa_ring_tokens, kv_width),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.indexer_key_cache = torch.zeros(
            (max(1, num_idx_layers), self.num_kv_pages + 1, self.page_block_tokens, self.config.index_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        groups_per_page = max(1, self.page_block_tokens // self.config.index_kpool)
        self.indexer_group_key_cache = torch.zeros(
            (max(1, num_idx_layers), self.num_kv_pages + 1, groups_per_page, self.config.index_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.indexer_pos_cache = torch.zeros(
            (self.max_seqs + 1, max(2048, self.max_model_len)),
            dtype=torch.int64,
            device=self.device,
        )
        # Per-slot last-2 token ring (`[tok_{t-1}, tok_{t-2}]`) for incremental Engram 2/3-grams:
        self.slot_prev_tokens = torch.full(
            (self.max_seqs + 1, 2),
            self.config.engram_pad_id,
            dtype=torch.int64,
            device=self.device,
        )

        # Load sharded model weights:
        self.embed_weight: torch.Tensor
        self.final_hc: Hy4IhcWeights
        self.final_norm_w: torch.Tensor
        self.lm_head_weight: torch.Tensor  # [vocab_per_rank, H] BF16
        self.layers: list[Hy4DecoderLayerWeights] = []
        self._load_weights()

        # Preallocate static GPU workspaces & double-buffered SHM step IO:
        self._alloc_workspaces()
        self.dfly_drafter: Any = None
        if self.spec_method == "dfly2":
            from xengine_worker.models.hy4_dfly2 import Hy4DFly2Drafter

            self.dfly_drafter = Hy4DFly2Drafter(self)
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.sparse_decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.sparse_verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        if capture_graphs_on_init and bridge is not None:
            self._warmup_and_capture_decode_graphs()

    def _all_reduce_inplace(self, local_buf: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
        if self.world_size == 1:
            if out.data_ptr() != local_buf.data_ptr():
                out.copy_(local_buf)
            return out
        if (
            self.nccl_group is not None
            and not torch.cuda.is_current_stream_capturing()
            and local_buf.numel() > self.shm_max_ar_numel
        ):
            if out.data_ptr() != local_buf.data_ptr():
                out.copy_(local_buf)
            dist.all_reduce(out, group=self.nccl_group)
            return out
        assert self.communicator is not None
        self.communicator.all_reduce(local_buf, output=out)
        return out

    def _ihc_prologue_dispatch(
        self,
        streams: torch.Tensor,
        fn_w: torch.Tensor,
        scale_w: torch.Tensor,
        base_w: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        pre_buf: torch.Tensor,
        post_buf: torch.Tensor | None,
        out_normed: torch.Tensor,
        num_valid_rows: int,
    ) -> torch.Tensor:
        cfg = self.config
        if self.fused_ihc:
            return hy4_ihc_prologue(
                streams,
                fn_w,
                scale_w,
                base_w,
                norm_w,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=out_normed,
                num_valid_rows=num_valid_rows,
                rms_eps=cfg.rms_norm_eps,
                hc_eps=cfg.hc_eps,
                hc_magnitude=cfg.hc_magnitude,
            )
        # Unfused PyTorch eager baseline for AB/BA kernel optimization benchmarking:
        flat = streams.flatten(1).float()
        inv_rms = torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
        mixes = F.linear(flat, fn_w.float()) * inv_rms
        if post_buf is not None:
            pre_l, post_l = mixes.split(cfg.hc_mult, dim=-1)
            pre_b, post_b = base_w.split(cfg.hc_mult, dim=-1)
            pre_s, post_s = scale_w.unbind(0)
            pre = torch.sigmoid(pre_l * pre_s + pre_b) + cfg.hc_eps
            post = cfg.hc_magnitude * torch.sigmoid(post_l * post_s + post_b) + cfg.hc_eps
            pre_buf.copy_(pre)
            post_buf.copy_(post)
        else:
            pre = torch.sigmoid(mixes * scale_w + base_w) + cfg.hc_eps
            pre_buf.copy_(pre)
        collapsed = (pre.unsqueeze(-1) * streams.float()).sum(dim=1).to(torch.bfloat16)
        cf = collapsed.float()
        normed = norm_w * (cf * torch.rsqrt(cf.square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)).to(torch.bfloat16)
        out_normed.copy_(normed)
        return out_normed

    def _ihc_epilogue_dispatch(
        self,
        streams: torch.Tensor,
        post_buf: torch.Tensor,
        sub_out: torch.Tensor,
        sandwich_norm_w: torch.Tensor | None,
        *,
        num_valid_rows: int,
    ) -> torch.Tensor:
        cfg = self.config
        if self.fused_ihc:
            return hy4_ihc_epilogue_inplace(
                streams,
                post_buf,
                sub_out,
                sandwich_norm_w,
                num_valid_rows=num_valid_rows,
                rms_eps=cfg.rms_norm_eps,
            )
        if sandwich_norm_w is not None:
            sf = sub_out.float()
            sub_n = sandwich_norm_w * (sf * torch.rsqrt(sf.square().mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)).to(torch.bfloat16)
        else:
            sub_n = sub_out
        updated = (post_buf.unsqueeze(-1) * sub_n.float().unsqueeze(1) + streams.float()).to(torch.bfloat16)
        streams.copy_(updated)
        return streams

    def _load_linear_shard(
        self,
        reader: _Hy4SafetensorReader,
        weight_keys: tuple[str, ...],
        *,
        shard_mode: str,  # "rep" | "col" | "row"
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        sl_w = reader.get_slice(*weight_keys)
        full_shape = tuple(int(d) for d in sl_w.get_shape())
        out_f, in_f = full_shape
        scale_keys = tuple(f"{k}_scale_inv" for k in weight_keys)
        has_scale = reader.has_key(*scale_keys)

        if shard_mode == "rep":
            w = sl_w[:].to(device=self.device)
            s = reader.get_slice(*scale_keys)[:].to(device=self.device, dtype=torch.float32) if has_scale else None
        elif shard_mode == "col":
            chunk = out_f // self.world_size
            lo, hi = self.rank * chunk, (self.rank + 1) * chunk
            w = sl_w[lo:hi].to(device=self.device)
            if has_scale:
                bs = self.config.fp8_block_size
                sl_s = reader.get_slice(*scale_keys)
                s = sl_s[lo // bs : hi // bs].to(device=self.device, dtype=torch.float32).contiguous()
            else:
                s = None
        elif shard_mode == "row":
            chunk = in_f // self.world_size
            lo, hi = self.rank * chunk, (self.rank + 1) * chunk
            w = sl_w[:, lo:hi].to(device=self.device).contiguous()
            if has_scale:
                bs = self.config.fp8_block_size
                sl_s = reader.get_slice(*scale_keys)
                s = sl_s[:, lo // bs : hi // bs].to(device=self.device, dtype=torch.float32).contiguous()
            else:
                s = None
        else:
            raise ValueError(f"Unknown shard_mode={shard_mode!r}")

        if s is None:
            w = w.to(dtype=out_dtype).contiguous()
        else:
            w = w.contiguous()
        return w, s

    def _load_weights(self) -> None:
        reader = _Hy4SafetensorReader(self.model_dir)
        try:
            cfg = self.config
            self.embed_weight = (
                reader.get_slice("model.embed_tokens.weight", "model.language_model.embed_tokens.weight")[:]
                .to(device=self.device, dtype=torch.bfloat16)
                .contiguous()
            )
            self.final_norm_w = (
                reader.get_slice("model.norm.weight", "model.language_model.norm.weight")[:]
                .to(device=self.device, dtype=torch.bfloat16)
                .contiguous()
            )
            self.final_hc = Hy4IhcWeights(
                fn=reader.get_slice("model.hc_head.hc_head_fn", "model.language_model.hc_head.hc_fn")[:]
                .to(device=self.device, dtype=torch.float32)
                .contiguous(),
                scale=reader.get_slice("model.hc_head.hc_head_scale", "model.language_model.hc_head.hc_scale")[:]
                .to(device=self.device, dtype=torch.float32)
                .contiguous(),
                base=reader.get_slice("model.hc_head.hc_head_base", "model.language_model.hc_head.hc_base")[:]
                .to(device=self.device, dtype=torch.float32)
                .contiguous(),
            )
            lm_sl = reader.get_slice("lm_head.weight")
            v_lo = self.rank * self.vocab_per_rank
            v_hi = (self.rank + 1) * self.vocab_per_rank
            self.lm_head_weight = (
                lm_sl[v_lo:v_hi].to(device=self.device, dtype=torch.bfloat16).contiguous()
            )

            idx_pool_counter = 0
            swa_pool_counter = 0
            for i in range(cfg.num_hidden_layers):
                lp = f"model.layers.{i}"
                is_idx = cfg.layer_types[i] == "indexed_attention"
                if is_idx:
                    pool_i = idx_pool_counter
                    idx_pool_counter += 1
                    full_heads = cfg.num_attention_heads
                else:
                    pool_i = swa_pool_counter
                    swa_pool_counter += 1
                    full_heads = cfg.swa_num_attention_heads
                local_heads = full_heads // self.world_size

                attn_hc = Hy4IhcWeights(
                    fn=reader.get_slice(f"{lp}.hc_attn_layer.hc_pre.hc_fn", f"{lp}.attn_hc.fn")[:]
                    .to(device=self.device, dtype=torch.float32)
                    .contiguous(),
                    scale=reader.get_slice(f"{lp}.hc_attn_layer.hc_pre.hc_scale", f"{lp}.attn_hc.scale")[:]
                    .to(device=self.device, dtype=torch.float32)
                    .contiguous(),
                    base=reader.get_slice(f"{lp}.hc_attn_layer.hc_pre.hc_base", f"{lp}.attn_hc.base")[:]
                    .to(device=self.device, dtype=torch.float32)
                    .contiguous(),
                )
                ffn_hc = Hy4IhcWeights(
                    fn=reader.get_slice(f"{lp}.hc_mlp_layer.hc_pre.hc_fn", f"{lp}.ffn_hc.fn")[:]
                    .to(device=self.device, dtype=torch.float32)
                    .contiguous(),
                    scale=reader.get_slice(f"{lp}.hc_mlp_layer.hc_pre.hc_scale", f"{lp}.ffn_hc.scale")[:]
                    .to(device=self.device, dtype=torch.float32)
                    .contiguous(),
                    base=reader.get_slice(f"{lp}.hc_mlp_layer.hc_pre.hc_base", f"{lp}.ffn_hc.base")[:]
                    .to(device=self.device, dtype=torch.float32)
                    .contiguous(),
                )
                in_norm = (
                    reader.get_slice(f"{lp}.input_layernorm.weight")[:]
                    .to(device=self.device, dtype=torch.bfloat16)
                    .contiguous()
                )
                post_attn_norm = (
                    reader.get_slice(f"{lp}.post_attention_layernorm.weight")[:]
                    .to(device=self.device, dtype=torch.bfloat16)
                    .contiguous()
                )

                q_a, _ = self._load_linear_shard(reader, (f"{lp}.self_attn.q_a_proj.weight",), shard_mode="rep")
                q_a_norm = (
                    reader.get_slice(f"{lp}.self_attn.q_a_layernorm.weight")[:]
                    .to(device=self.device, dtype=torch.bfloat16)
                    .contiguous()
                )
                q_b, q_b_s = self._load_linear_shard(reader, (f"{lp}.self_attn.q_b_proj.weight",), shard_mode="col")
                kv_a, _ = self._load_linear_shard(
                    reader, (f"{lp}.self_attn.kv_a_proj_with_mqa.weight",), shard_mode="rep"
                )
                kv_a_norm = (
                    reader.get_slice(f"{lp}.self_attn.kv_a_layernorm.weight")[:]
                    .to(device=self.device, dtype=torch.bfloat16)
                    .contiguous()
                )
                kv_b_local, _ = self._load_linear_shard(
                    reader, (f"{lp}.self_attn.kv_b_proj.weight",), shard_mode="col"
                )
                kv_b_heads = kv_b_local.view(
                    local_heads, cfg.qk_nope_head_dim + cfg.v_head_dim, cfg.kv_lora_rank
                )
                w_uk = kv_b_heads[:, : cfg.qk_nope_head_dim, :].contiguous()
                w_uv = kv_b_heads[:, cfg.qk_nope_head_dim :, :].contiguous()

                lg_w, lg_s = self._load_linear_shard(
                    reader,
                    (f"{lp}.self_attn.linear_gate.weight", f"{lp}.self_attn.gate_proj.weight"),
                    shard_mode="col",
                )
                o_w, o_s = self._load_linear_shard(reader, (f"{lp}.self_attn.o_proj.weight",), shard_mode="row")
                sinks_sl = reader.get_slice(
                    f"{lp}.self_attn.learnable_sink_param", f"{lp}.self_attn.sinks"
                )
                h_lo, h_hi = self.rank * local_heads, (self.rank + 1) * local_heads
                sinks = sinks_sl[h_lo:h_hi].to(device=self.device, dtype=torch.float32).contiguous()
                post_proj_norm = (
                    reader.get_slice(
                        f"{lp}.self_attn.post_proj_norm.weight",
                        f"{lp}.post_self_attn_layernorm.weight",
                    )[:]
                    .to(device=self.device, dtype=torch.bfloat16)
                    .contiguous()
                )

                indexer: Hy4IndexerWeights | None = None
                if is_idx:
                    ip = f"{lp}.self_attn.compressed_indexer"
                    indexer = Hy4IndexerWeights(
                        query_proj=reader.get_slice(f"{ip}.query_projection.weight")[:]
                        .to(device=self.device, dtype=torch.bfloat16)
                        .contiguous(),
                        head_weight_proj=reader.get_slice(f"{ip}.head_weight_projection.weight")[:]
                        .to(device=self.device, dtype=torch.bfloat16)
                        .contiguous(),
                        token_key_proj=reader.get_slice(f"{ip}.token_key_projection.weight")[:]
                        .to(device=self.device, dtype=torch.bfloat16)
                        .contiguous(),
                        token_key_norm=reader.get_slice(f"{ip}.token_key_norm.weight")[:]
                        .to(device=self.device, dtype=torch.bfloat16)
                        .contiguous(),
                        key_value_proj=reader.get_slice(f"{ip}.key_value_projection.weight")[:]
                        .to(device=self.device, dtype=torch.float32)
                        .contiguous(),
                        key_gate_proj=reader.get_slice(f"{ip}.key_gate_projection.weight")[:]
                        .to(device=self.device, dtype=torch.float32)
                        .contiguous(),
                        key_norm=reader.get_slice(f"{ip}.key_norm.weight")[:]
                        .to(device=self.device, dtype=torch.float32)
                        .contiguous(),
                        intra_group_ape=reader.get_slice(f"{ip}.intra_group_ape")[:]
                        .to(device=self.device, dtype=torch.float32)
                        .contiguous(),
                    )

                fused_gqkva = (
                    torch.cat((lg_w, q_a, kv_a), dim=0).contiguous() if lg_s is None else None
                )
                attn_w = Hy4AttentionWeights(
                    is_indexed=is_idx,
                    pool_idx=pool_i,
                    local_heads=local_heads,
                    q_a_proj=q_a,
                    q_a_norm=q_a_norm,
                    q_b_proj=q_b,
                    q_b_scale=q_b_s,
                    kv_a_proj=kv_a,
                    kv_a_norm=kv_a_norm,
                    w_uk=w_uk,
                    w_uv=w_uv,
                    linear_gate=lg_w,
                    linear_gate_scale=lg_s,
                    o_proj=o_w,
                    o_proj_scale=o_s,
                    sinks=sinks,
                    post_proj_norm=post_proj_norm,
                    indexer=indexer,
                    fused_gate_qa_kva=fused_gqkva,
                )

                dense_mlp: Hy4DenseMlpWeights | None = None
                moe_mlp: Hy4LatentMoeWeights | None = None
                if cfg.mlp_layer_types[i] == "dense":
                    gp, _ = self._load_linear_shard(reader, (f"{lp}.mlp.gate_proj.weight",), shard_mode="col")
                    up, _ = self._load_linear_shard(reader, (f"{lp}.mlp.up_proj.weight",), shard_mode="col")
                    dp, _ = self._load_linear_shard(reader, (f"{lp}.mlp.down_proj.weight",), shard_mode="row")
                    pfc2 = (
                        reader.get_slice(f"{lp}.mlp.post_fc2_norm.weight", f"{lp}.post_mlp_layernorm.weight")[:]
                        .to(device=self.device, dtype=torch.bfloat16)
                        .contiguous()
                    )
                    dense_mlp = Hy4DenseMlpWeights(
                        gate_proj=gp,
                        up_proj=up,
                        down_proj=dp,
                        post_fc2_norm=pfc2,
                        fused_gate_up_proj=torch.cat((gp, up), dim=0).contiguous(),
                    )
                else:
                    e_per_rank = cfg.n_routed_experts // self.world_size
                    e_lo, e_hi = self.rank * e_per_rank, (self.rank + 1) * e_per_rank
                    gu_sl = reader.get_slice(f"{lp}.mlp.experts.gate_up_proj")
                    dn_sl = reader.get_slice(f"{lp}.mlp.experts.down_proj")
                    gu_w = gu_sl[e_lo:e_hi].to(device=self.device).contiguous()
                    dn_w = dn_sl[e_lo:e_hi].to(device=self.device).contiguous()
                    if reader.has_key(f"{lp}.mlp.experts.gate_up_proj_scale_inv"):
                        gu_s = (
                            reader.get_slice(f"{lp}.mlp.experts.gate_up_proj_scale_inv")[e_lo:e_hi]
                            .to(device=self.device, dtype=torch.float32)
                            .contiguous()
                        )
                        dn_s = (
                            reader.get_slice(f"{lp}.mlp.experts.down_proj_scale_inv")[e_lo:e_hi]
                            .to(device=self.device, dtype=torch.float32)
                            .contiguous()
                        )
                    else:
                        gu_w = gu_w.to(dtype=torch.bfloat16)
                        dn_w = dn_w.to(dtype=torch.bfloat16)
                        gu_s = None
                        dn_s = None

                    sg, _ = self._load_linear_shard(
                        reader, (f"{lp}.mlp.shared_experts.gate_proj.weight",), shard_mode="col"
                    )
                    su, _ = self._load_linear_shard(
                        reader, (f"{lp}.mlp.shared_experts.up_proj.weight",), shard_mode="col"
                    )
                    sd, _ = self._load_linear_shard(
                        reader, (f"{lp}.mlp.shared_experts.down_proj.weight",), shard_mode="row"
                    )
                    pre_exp_w = (
                        reader.get_slice(
                            f"{lp}.mlp.routed_expert_down_proj.weight",
                            f"{lp}.mlp.pre_expert_proj.weight",
                        )[:]
                        .to(device=self.device, dtype=torch.bfloat16)
                        .contiguous()
                    )
                    moe_mlp = Hy4LatentMoeWeights(
                        router_w=reader.get_slice(f"{lp}.mlp.gate.weight")[:]
                        .to(device=self.device, dtype=torch.float32)
                        .contiguous(),
                        router_bias=reader.get_slice(f"{lp}.mlp.gate.e_score_correction_bias")[:]
                        .to(device=self.device, dtype=torch.float32)
                        .contiguous(),
                        pre_expert_proj=pre_exp_w,
                        post_expert_proj=reader.get_slice(
                            f"{lp}.mlp.routed_expert_up_proj.weight",
                            f"{lp}.mlp.post_expert_proj.weight",
                        )[:]
                        .to(device=self.device, dtype=torch.bfloat16)
                        .contiguous(),
                        experts_gate_up=gu_w,
                        experts_gate_up_scale=gu_s,
                        experts_down=dn_w,
                        experts_down_scale=dn_s,
                        shared_gate_proj=sg,
                        shared_up_proj=su,
                        shared_down_proj=sd,
                        combine_output_norm=reader.get_slice(f"{lp}.mlp.combine_output_norm.weight")[:]
                        .to(device=self.device, dtype=torch.bfloat16)
                        .contiguous(),
                        expert_lo=e_lo,
                        expert_hi=e_hi,
                        fused_pre_and_shared_gu=torch.cat((pre_exp_w, sg, su), dim=0).contiguous(),
                    )

                engram_w: Hy4EngramWeights | None = None
                if (i + 1) in cfg.engram_layer_ids:
                    engram_w = self._load_engram_layer(reader, i)

                self.layers.append(
                    Hy4DecoderLayerWeights(
                        layer_idx=i,
                        input_norm=in_norm,
                        post_attn_norm=post_attn_norm,
                        attn_hc=attn_hc,
                        ffn_hc=ffn_hc,
                        attn=attn_w,
                        dense_mlp=dense_mlp,
                        moe_mlp=moe_mlp,
                        engram=engram_w,
                    )
                )
        finally:
            reader.close()

    def _load_engram_layer(self, reader: _Hy4SafetensorReader, layer_idx: int) -> Hy4EngramWeights:
        cfg = self.config
        lid1 = layer_idx + 1
        ep = f"model.layers.{layer_idx}.engram_layer"
        orders = cfg.engram_layer_head_vocab_sizes[str(lid1)]
        flat_vocabs = [sz for order in orders for sz in order]
        flat_orders = [
            2 + order_idx for order_idx, order in enumerate(orders) for _ in order
        ]
        total_heads = len(flat_vocabs)
        heads_per_rank = total_heads // self.world_size
        h_lo = self.rank * heads_per_rank
        h_hi = (self.rank + 1) * heads_per_rank
        head_dim = cfg.engram_n_embed_per_ngram // cfg.engram_n_head_per_ngram

        global_offsets = [0]
        for sz in flat_vocabs[:-1]:
            global_offsets.append(global_offsets[-1] + sz)
        row_lo = global_offsets[h_lo]
        row_hi = global_offsets[h_hi - 1] + flat_vocabs[h_hi - 1]
        local_offsets = [global_offsets[h] - row_lo for h in range(h_lo, h_hi)]

        emb_sl = reader.get_slice(f"{ep}.multi_head_embedding.embedding.weight")
        if self.engram_host_offload:
            emb_table = torch.empty(
                (row_hi - row_lo, head_dim), dtype=torch.bfloat16, pin_memory=True
            )
            emb_table.copy_(emb_sl[row_lo:row_hi])
        else:
            emb_table = emb_sl[row_lo:row_hi].to(device=self.device, dtype=torch.bfloat16).contiguous()

        lt_cpu = reader.get_slice(f"{ep}.lookup_table")[:].to(dtype=torch.int32).contiguous()
        comp_vocab = int(np.max(lt_cpu.numpy())) + 1
        lt = lt_cpu.to(device=self.device)
        mults = _draw_engram_hash_multipliers(
            seed=cfg.engram_seed,
            layer_id_1based=lid1,
            max_ngram_size=cfg.engram_max_ngram_size,
            compressed_vocab_size=comp_vocab,
        )

        col_lo = h_lo * head_dim
        col_hi = h_hi * head_dim
        vp_w = (
            reader.get_slice(f"{ep}.value_proj.weight")[:, col_lo:col_hi]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        vp_b = (
            reader.get_slice(f"{ep}.value_proj.bias")[:].to(device=self.device, dtype=torch.bfloat16).contiguous()
            if self.rank == 0 and reader.has_key(f"{ep}.value_proj.bias")
            else None
        )
        kp_ws = tuple(
            reader.get_slice(f"{ep}.key_projs.{c}.weight")[:, col_lo:col_hi]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
            for c in range(cfg.hc_mult)
        )
        kp_bs = tuple(
            reader.get_slice(f"{ep}.key_projs.{c}.bias")[:].to(device=self.device, dtype=torch.bfloat16).contiguous()
            if self.rank == 0 and reader.has_key(f"{ep}.key_projs.{c}.bias")
            else None
            for c in range(cfg.hc_mult)
        )
        hc_scales = torch.stack(
            [
                reader.get_slice(f"{ep}.unified_per_hc_scales.{c}")[:]
                .to(device=self.device, dtype=torch.bfloat16)
                .contiguous()
                for c in range(cfg.hc_mult)
            ],
            dim=0,
        )
        return Hy4EngramWeights(
            layer_id_1based=lid1,
            head_lo=h_lo,
            head_hi=h_hi,
            local_moduli=torch.tensor(flat_vocabs[h_lo:h_hi], dtype=torch.int64, device=self.device),
            local_orders=tuple(flat_orders[h_lo:h_hi]),
            local_head_offsets=torch.tensor(local_offsets, dtype=torch.int64, device=self.device),
            lookup_table=lt,
            hash_multipliers=torch.tensor(mults, dtype=torch.int64, device=self.device),
            embedding_table=emb_table,
            per_head_norms=tuple(
                reader.get_slice(f"{ep}.lookup_per_head_norms.{h}.weight")[:]
                .to(device=self.device, dtype=torch.bfloat16)
                .contiguous()
                for h in range(h_lo, h_hi)
            ),
            value_proj_w_local=vp_w,
            value_proj_b=vp_b,
            key_projs_w_local=kp_ws,
            key_projs_b=kp_bs,
            norm_key_w=tuple(
                reader.get_slice(f"{ep}.norm_key.{c}.weight")[:]
                .to(device=self.device, dtype=torch.bfloat16)
                .contiguous()
                for c in range(cfg.hc_mult)
            ),
            norm_query_w=tuple(
                reader.get_slice(f"{ep}.norm_query.{c}.weight")[:]
                .to(device=self.device, dtype=torch.bfloat16)
                .contiguous()
                for c in range(cfg.hc_mult)
            ),
            unified_pre_gamma=reader.get_slice(f"{ep}.unified_pre_gamma")[:]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous(),
            unified_per_hc_scales=hc_scales,
        )

    def _alloc_workspaces(self) -> None:
        cfg = self.config
        max_rows = max(self.max_step_tokens, 64)
        self.max_workspace_rows = max_rows
        self.max_graph_bucket = min(max(DECODE_GRAPH_BUCKETS), self.max_seqs, max_rows)
        max_local_heads = max(cfg.num_attention_heads, cfg.swa_num_attention_heads) // self.world_size

        dense_inter_local = max(
            (lw.dense_mlp.gate_proj.shape[0] for lw in self.layers if lw.dense_mlp is not None),
            default=max(1, cfg.intermediate_size // self.world_size),
        )
        shared_inter_local = max(
            (lw.moe_mlp.shared_gate_proj.shape[0] for lw in self.layers if lw.moe_mlp is not None),
            default=max(1, cfg.moe_intermediate_size // self.world_size),
        )
        moe_inter_dim = max(
            (lw.moe_mlp.experts_down.shape[2] for lw in self.layers if lw.moe_mlp is not None),
            default=max(1, cfg.moe_intermediate_size),
        )
        local_experts_max = max(
            (lw.moe_mlp.expert_hi - lw.moe_mlp.expert_lo for lw in self.layers if lw.moe_mlp is not None),
            default=16,
        )

        self.streams_buf = torch.zeros(
            (max_rows, cfg.hc_mult, cfg.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self.ihc_pre_buf = torch.zeros((max_rows, cfg.hc_mult), dtype=torch.float32, device=self.device)
        self.ihc_post_buf = torch.zeros((max_rows, cfg.hc_mult), dtype=torch.float32, device=self.device)
        self.normed_buf = torch.zeros((max_rows, cfg.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.last_final_normed_buf = torch.zeros(
            (max_rows, cfg.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self._last_final_normed_ref: torch.Tensor = self.last_final_normed_buf
        num_snap_layers = len(self._dfly_index_layer_to_slot)
        self.dfly_topk_snapshots: torch.Tensor | None = (
            torch.full(
                (num_snap_layers, max_rows, cfg.index_topk),
                -1,
                dtype=torch.int32,
                device=self.device,
            )
            if self.spec_method == "dfly2" and num_snap_layers > 0
            else None
        )
        self.fused_gate_qa_kva_buf = torch.zeros(
            (
                max_rows,
                max_local_heads * cfg.v_head_dim
                + cfg.q_lora_rank
                + cfg.kv_lora_rank
                + cfg.qk_rope_head_dim,
            ),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.q_a_buf = torch.zeros((max_rows, cfg.q_lora_rank), dtype=torch.bfloat16, device=self.device)
        self.q_b_buf = torch.zeros(
            (max_rows, max_local_heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.kv_a_buf = torch.zeros(
            (max_rows, cfg.kv_lora_rank + cfg.qk_rope_head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.gate_buf = torch.zeros(
            (max_rows, max_local_heads * cfg.v_head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.out_lat_buf = torch.zeros(
            (max_rows, max_local_heads, cfg.kv_lora_rank), dtype=torch.bfloat16, device=self.device
        )
        self.mla_split_ml_buf = torch.zeros(
            (max_rows, max_local_heads, HY4_MLA_DECODE_SPLITS, 2), dtype=torch.float32, device=self.device
        )
        self.mla_split_o_buf = torch.zeros(
            (max_rows, max_local_heads, HY4_MLA_DECODE_SPLITS, cfg.kv_lora_rank),
            dtype=torch.float32,
            device=self.device,
        )
        self.max_indexer_groups = max(
            64, (max(2048, self.max_model_len) + cfg.index_kpool - 1) // cfg.index_kpool
        )
        self.indexer_q_buf = torch.zeros(
            (max_rows, cfg.index_n_heads, cfg.index_head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.indexer_hw_buf = torch.zeros(
            (max_rows, cfg.index_n_heads), dtype=torch.float32, device=self.device
        )
        self.indexer_group_logits_buf = torch.full(
            (max_rows, self.max_indexer_groups), float("-inf"), dtype=torch.float32, device=self.device
        )
        self.sparse_indices_buf = torch.full(
            (max_rows, cfg.index_topk), -1, dtype=torch.int32, device=self.device
        )
        self.attn_local_buf = torch.zeros((max_rows, cfg.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.reduced_buf = torch.zeros((max_rows, cfg.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.dense_gu_buf = torch.zeros(
            (max_rows, 2 * dense_inter_local), dtype=torch.bfloat16, device=self.device
        )
        self.dense_inter_buf = torch.zeros(
            (max_rows, dense_inter_local), dtype=torch.bfloat16, device=self.device
        )
        self.fused_pre_shared_buf = torch.zeros(
            (max_rows, cfg.moe_hidden_size + 2 * shared_inter_local),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.shared_inter_buf = torch.zeros(
            (max_rows, shared_inter_local), dtype=torch.bfloat16, device=self.device
        )
        self.routed_in_buf = torch.zeros((max_rows, cfg.moe_hidden_size), dtype=torch.bfloat16, device=self.device)
        max_pairs = max_rows * cfg.num_experts_per_tok
        max_tiles = max_hy4_moe_tiles_for_pairs(max_pairs, local_experts_max)
        max_fp8_k = max(
            cfg.hidden_size,
            cfg.q_lora_rank,
            cfg.moe_hidden_size,
            max_local_heads * cfg.v_head_dim,
            128,
        )
        self.fp8_act_q_buf = torch.zeros(
            (max_rows, max_fp8_k), dtype=torch.float8_e4m3fn, device=self.device
        )
        self.fp8_act_s_buf = torch.zeros(
            (max_rows, (max_fp8_k + 127) // 128), dtype=torch.float32, device=self.device
        )
        self.moe_inter_buf = torch.zeros(
            (max_pairs, moe_inter_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.moe_local_topk_buf = torch.zeros((max_pairs,), dtype=torch.int32, device=self.device)
        self.moe_sorted_pairs_buf = torch.zeros((max_tiles * 16,), dtype=torch.int32, device=self.device)
        self.moe_tile_experts_buf = torch.zeros((max_tiles,), dtype=torch.int32, device=self.device)
        self.moe_num_tiles_buf = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.moe_pair_inter_q_buf = torch.zeros(
            (max_pairs, moe_inter_dim), dtype=torch.float8_e4m3fn, device=self.device
        )
        self.moe_pair_inter_s_buf = torch.zeros(
            (max_pairs, max(1, (moe_inter_dim + 127) // 128)), dtype=torch.float32, device=self.device
        )
        self.moe_pair_out_buf = torch.zeros(
            (max_pairs, cfg.moe_hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self.moe_latent_out_buf = torch.zeros(
            (max_rows, cfg.moe_hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self.engram_gather_buf = torch.zeros(
            (
                max_rows,
                max(1, (2 * cfg.engram_n_head_per_ngram) // self.world_size),
                cfg.engram_n_embed_per_ngram // cfg.engram_n_head_per_ngram,
            ),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.engram_proj_local = torch.zeros(
            (max_rows, (cfg.hc_mult + 1) * cfg.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self.engram_proj_reduced = torch.zeros_like(self.engram_proj_local)

        self.logits_local_buf = torch.zeros(
            (max_rows, self.vocab_per_rank), dtype=torch.bfloat16, device=self.device
        )
        self.local_max_vals_buf = torch.zeros((max_rows, 2), dtype=torch.float32, device=self.device)
        self.local_max_ids_buf = torch.zeros((max_rows, 2), dtype=torch.int32, device=self.device)
        self.out_io_gpu = torch.zeros((2, max_rows, 2), dtype=torch.int32, device=self.device)
        self.out_tokens_gpu = self.out_io_gpu[0]
        self.out_logprobs_gpu = self.out_io_gpu[1]
        self.out_io_cpu = torch.zeros((2, 2, max_rows, 2), dtype=torch.int32, pin_memory=True)
        self.indexer_meta_cpu = torch.zeros((2, max_rows), dtype=torch.int32, pin_memory=True)
        self.last_token_gpu = torch.zeros((self.max_seqs + 1,), dtype=torch.int32, device=self.device)

        # Decode graph IO buffer (`token_ids`, `positions`, `slot_ids`, `seq_lens`, `mode`, `page_table`):
        db = self.max_graph_bucket
        pt_elems = (self.max_seqs + 1) * self.max_pages_per_seq
        self._dec_mode_offset = 4 * db
        self._dec_pt_offset = 4 * db + 4
        total_dec_i32 = self._dec_pt_offset + pt_elems
        self.dec_io_cpu = torch.zeros((2, total_dec_i32), dtype=torch.int32, pin_memory=True)
        self._dec_io_np = [self.dec_io_cpu[0].numpy(), self.dec_io_cpu[1].numpy()]
        self.dec_io_gpu = torch.zeros((total_dec_i32,), dtype=torch.int32, device=self.device)
        self.dec_token_ids_gpu = self.dec_io_gpu[0:db]
        self.dec_positions_gpu = self.dec_io_gpu[db : 2 * db]
        self.dec_req_slot_ids_gpu = self.dec_io_gpu[2 * db : 3 * db]
        self.dec_seq_lens_gpu = self.dec_io_gpu[3 * db : 4 * db]
        self.dec_mode_gpu = self.dec_io_gpu[self._dec_mode_offset : self._dec_mode_offset + 1]
        self.page_table_gpu = self.dec_io_gpu[self._dec_pt_offset :].view(
            self.max_seqs + 1, self.max_pages_per_seq
        )
        self.page_table_gpu.fill_(self.dummy_page)
        self.page_table_cpu = self.dec_io_cpu[:, self._dec_pt_offset :].view(
            2, self.max_seqs + 1, self.max_pages_per_seq
        )
        self.page_table_cpu.fill_(self.dummy_page)
        self._page_table_np = [self.page_table_cpu[0].numpy(), self.page_table_cpu[1].numpy()]

        # Speculative target verify graph IO buffers (`width = num_spec_tokens + 1`):
        ver_width = self.num_spec_tokens + 1
        self.verify_buckets: list[int] = (
            [
                b
                for b in DECODE_GRAPH_BUCKETS
                if b <= self.max_graph_bucket and b * ver_width <= max_rows
            ]
            if self.num_spec_tokens > 0
            else []
        )
        max_ver_rows = (self.verify_buckets[-1] * ver_width) if self.verify_buckets else ver_width
        self.ver_token_ids_cpu = torch.zeros((2, max_ver_rows), dtype=torch.int32, pin_memory=True)
        self.ver_positions_cpu = torch.zeros((2, max_ver_rows), dtype=torch.int32, pin_memory=True)
        self.ver_req_slot_ids_cpu = torch.full(
            (2, max_ver_rows), self.dummy_slot, dtype=torch.int32, pin_memory=True
        )
        self._ver_token_ids_np = [self.ver_token_ids_cpu[0].numpy(), self.ver_token_ids_cpu[1].numpy()]
        self._ver_positions_np = [self.ver_positions_cpu[0].numpy(), self.ver_positions_cpu[1].numpy()]
        self._ver_req_slot_ids_np = [
            self.ver_req_slot_ids_cpu[0].numpy(),
            self.ver_req_slot_ids_cpu[1].numpy(),
        ]
        self.ver_token_ids_gpu = torch.zeros((max_ver_rows,), dtype=torch.int32, device=self.device)
        self.ver_positions_gpu = torch.zeros((max_ver_rows,), dtype=torch.int32, device=self.device)
        self.ver_req_slot_ids_gpu = torch.full(
            (max_ver_rows,), self.dummy_slot, dtype=torch.int32, device=self.device
        )
        self.engram_commit_cpu = torch.zeros((self.max_seqs + 1, 4), dtype=torch.int64, pin_memory=True)
        self.engram_commit_gpu = torch.zeros((self.max_seqs + 1, 4), dtype=torch.int64, device=self.device)
        self.ver_last_slots_cpu = torch.zeros((self.max_seqs + 1,), dtype=torch.int64, pin_memory=True)
        self.ver_last_slots_gpu = torch.zeros((self.max_seqs + 1,), dtype=torch.int64, device=self.device)
        self.ver_last_toks_cpu = torch.zeros((self.max_seqs + 1,), dtype=torch.int32, pin_memory=True)
        self.ver_last_toks_gpu = torch.zeros((self.max_seqs + 1,), dtype=torch.int32, device=self.device)

        # Sampling host/device staging (kept strictly outside CUDA Graph eligibility!):
        self.sample_temp_cpu = torch.ones((2, max_rows), dtype=torch.float32, pin_memory=True)
        self.sample_top_p_cpu = torch.ones((2, max_rows), dtype=torch.float32, pin_memory=True)
        self.sample_top_k_cpu = torch.zeros((2, max_rows), dtype=torch.int32, pin_memory=True)
        self.sample_seed_cpu = torch.zeros((2, max_rows), dtype=torch.int64, pin_memory=True)
        self._sample_temp_np = [self.sample_temp_cpu[0].numpy(), self.sample_temp_cpu[1].numpy()]
        self._sample_top_p_np = [self.sample_top_p_cpu[0].numpy(), self.sample_top_p_cpu[1].numpy()]
        self._sample_top_k_np = [self.sample_top_k_cpu[0].numpy(), self.sample_top_k_cpu[1].numpy()]
        self._sample_seed_np = [self.sample_seed_cpu[0].numpy(), self.sample_seed_cpu[1].numpy()]
        self.sample_temp_gpu = torch.ones((max_rows,), dtype=torch.float32, device=self.device)
        self.sample_top_p_gpu = torch.ones((max_rows,), dtype=torch.float32, device=self.device)
        self.sample_top_k_gpu = torch.zeros((max_rows,), dtype=torch.int32, device=self.device)
        self.sample_seed_gpu = torch.zeros((max_rows,), dtype=torch.int64, device=self.device)
        self._penalty_state: SlotPenaltyState | None = None

        self.start_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.end_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def _run_engram_layer(
        self,
        ew: Hy4EngramWeights,
        streams: torch.Tensor,
        ngram_tokens: torch.Tensor,
        engram_mask: torch.Tensor,
        *,
        num_valid_rows: int,
    ) -> torch.Tensor:
        cfg = self.config
        rows = streams.shape[0]
        table_sz = ew.lookup_table.shape[0]
        clamped = ngram_tokens.clamp(min=0, max=table_sz - 1)
        comp = ew.lookup_table[clamped]
        pad_comp = ew.lookup_table[cfg.engram_pad_id]
        comp = torch.where(ngram_tokens < table_sz, comp, pad_comp)
        mixed = comp.to(torch.int64) * ew.hash_multipliers[None, :]

        mix2 = torch.bitwise_xor(mixed[:, 0], mixed[:, 1])
        mix3 = torch.bitwise_xor(mix2, mixed[:, 2]) if cfg.engram_max_ngram_size >= 3 else mix2

        head_cols = []
        for idx_h, order in enumerate(ew.local_orders):
            m_src = mix2 if order == 2 else mix3
            head_cols.append(m_src % ew.local_moduli[idx_h])
        local_hash_ids = torch.stack(head_cols, dim=-1)

        gathered = hy4_engram_gather(
            ew.embedding_table,
            local_hash_ids,
            ew.local_head_offsets,
            out=self.engram_gather_buf[:rows],
            num_valid_rows=num_valid_rows,
        )
        if cfg.engram_fp8_embedding:
            info_max = torch.finfo(torch.float8_e4m3fn).max
            sc = gathered.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info_max
            gathered = ((gathered / sc).clamp(-info_max, info_max).to(torch.float8_e4m3fn).to(torch.bfloat16) * sc)

        normed_heads = [
            F.rms_norm(gathered[:, h], (gathered.shape[-1],), ew.per_head_norms[h], eps=None)
            for h in range(gathered.shape[1])
        ]
        emb_local = torch.cat(normed_heads, dim=-1)  # [rows, local_heads * 96]

        # Pack `[value_proj, key_proj_0..3]` into ONE AllReduce:
        proj_local = self.engram_proj_local[:rows]
        H = cfg.hidden_size
        F.linear(emb_local, ew.value_proj_w_local, ew.value_proj_b, out=proj_local[:, :H])
        for c in range(cfg.hc_mult):
            F.linear(
                emb_local,
                ew.key_projs_w_local[c],
                ew.key_projs_b[c],
                out=proj_local[:, (c + 1) * H : (c + 2) * H],
            )
        proj_red = self._all_reduce_inplace(proj_local, out=self.engram_proj_reduced[:rows])

        val_vec = proj_red[:, :H]
        gates = []
        inv_sqrt_h = H**-0.5
        for c in range(cfg.hc_mult):
            k_vec = F.rms_norm(proj_red[:, (c + 1) * H : (c + 2) * H], (H,), ew.norm_key_w[c], eps=None)
            q_vec = F.rms_norm(streams[:, c, :], (H,), ew.norm_query_w[c], eps=None)
            dot = (k_vec * q_vec).sum(dim=-1) * inv_sqrt_h
            g = (dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).sigmoid()
            gates.append(g)
        gates_t = torch.stack(gates, dim=1).unsqueeze(-1).to(torch.bfloat16)

        val_normed = F.rms_norm(val_vec, (H,), None, eps=None)
        main_sig = ew.unified_pre_gamma * val_normed
        branch = ew.unified_per_hc_scales.unsqueeze(0) * main_sig.unsqueeze(1)
        engram_out = gates_t * main_sig.unsqueeze(1) + branch
        engram_out = engram_out.masked_fill(~engram_mask[:, None, None], 0.0)
        return streams + engram_out

    def _run_moe_or_dense_mlp(
        self,
        lw: Hy4DecoderLayerWeights,
        normed_x: torch.Tensor,
        *,
        num_valid_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        rows = normed_x.shape[0]
        use_ws = rows <= self.max_workspace_rows
        local_out = self.attn_local_buf[:rows] if use_ws else torch.empty_like(normed_x)
        reduced = self.reduced_buf[:rows] if use_ws else torch.empty_like(normed_x)
        if lw.dense_mlp is not None:
            dm = lw.dense_mlp
            if dm.fused_gate_up_proj is not None:
                gu_out = (
                    self.dense_gu_buf[:rows]
                    if use_ws
                    else torch.empty((rows, dm.fused_gate_up_proj.shape[0]), dtype=normed_x.dtype, device=self.device)
                )
                inter = (
                    self.dense_inter_buf[:rows]
                    if use_ws
                    else torch.empty((rows, dm.gate_proj.shape[0]), dtype=normed_x.dtype, device=self.device)
                )
                hy4_linear_fp8_or_bf16(normed_x, dm.fused_gate_up_proj, out=gu_out, num_valid_rows=num_valid_rows)
                hy4_clamped_swiglu(gu_out, apply_clamp=False, out=inter, num_valid_rows=num_valid_rows)
            else:
                inter = F.silu(F.linear(normed_x, dm.gate_proj)) * F.linear(normed_x, dm.up_proj)
            hy4_linear_fp8_or_bf16(inter, dm.down_proj, out=local_out, num_valid_rows=num_valid_rows)
            self._all_reduce_inplace(local_out, out=reduced)
            return reduced, dm.post_fc2_norm

        assert lw.moe_mlp is not None
        mm = lw.moe_mlp
        r_logits = F.linear(normed_x.float(), mm.router_w)
        scores = r_logits.sigmoid()
        choice = scores + mm.router_bias
        topk_ids = torch.topk(choice, k=cfg.num_experts_per_tok, dim=-1, sorted=False)[1]
        topk_w = scores.gather(1, topk_ids)
        if cfg.norm_topk_prob:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        topk_w = topk_w * cfg.routed_scaling_factor

        if mm.fused_pre_and_shared_gu is not None:
            fps = (
                self.fused_pre_shared_buf[:rows]
                if use_ws
                else torch.empty(
                    (rows, mm.fused_pre_and_shared_gu.shape[0]), dtype=normed_x.dtype, device=self.device
                )
            )
            hy4_linear_fp8_or_bf16(normed_x, mm.fused_pre_and_shared_gu, out=fps, num_valid_rows=num_valid_rows)
            routed_in = fps[:, : cfg.moe_hidden_size].contiguous()
            sh_gu = fps[:, cfg.moe_hidden_size :]
            sh_inter = (
                self.shared_inter_buf[:rows]
                if use_ws
                else torch.empty((rows, mm.shared_gate_proj.shape[0]), dtype=normed_x.dtype, device=self.device)
            )
            hy4_clamped_swiglu(sh_gu, apply_clamp=False, out=sh_inter, num_valid_rows=num_valid_rows)
        else:
            routed_in = (
                self.routed_in_buf[:rows]
                if use_ws
                else torch.empty((rows, cfg.moe_hidden_size), dtype=normed_x.dtype, device=self.device)
            )
            torch.matmul(normed_x, mm.pre_expert_proj.t(), out=routed_in)
            sh_inter = F.silu(F.linear(normed_x, mm.shared_gate_proj)) * F.linear(normed_x, mm.shared_up_proj)

        pairs = rows * cfg.num_experts_per_tok
        latent_local = hy4_ep_latent_moe_local_experts(
            routed_in,
            topk_ids,
            topk_w,
            mm.experts_gate_up,
            mm.experts_down,
            s_gate_up=mm.experts_gate_up_scale,
            s_down=mm.experts_down_scale,
            inter_buf=(
                self.moe_inter_buf[:pairs]
                if use_ws
                else torch.empty((pairs, mm.experts_down.shape[2]), dtype=normed_x.dtype, device=self.device)
            ),
            latent_out_buf=(
                self.moe_latent_out_buf[:rows]
                if use_ws
                else torch.empty((rows, cfg.moe_hidden_size), dtype=normed_x.dtype, device=self.device)
            ),
            expert_lo=mm.expert_lo,
            expert_hi=mm.expert_hi,
            num_valid_rows=num_valid_rows,
            swiglu_limit=cfg.swiglu_limit,
            act_q_buf=self.fp8_act_q_buf if use_ws else None,
            act_s_buf=self.fp8_act_s_buf if use_ws else None,
            local_topk_buf=self.moe_local_topk_buf if use_ws else None,
            sorted_pairs_buf=self.moe_sorted_pairs_buf if use_ws else None,
            tile_experts_buf=self.moe_tile_experts_buf if use_ws else None,
            num_tiles_buf=self.moe_num_tiles_buf if use_ws else None,
            pair_inter_q_buf=self.moe_pair_inter_q_buf if use_ws else None,
            pair_inter_s_buf=self.moe_pair_inter_s_buf if use_ws else None,
            pair_out_buf=self.moe_pair_out_buf if use_ws else None,
        )
        # Project local EP latent partial + local TP shared-expert partial before ONE AllReduce:
        hy4_linear_fp8_or_bf16(latent_local, mm.post_expert_proj, out=local_out, num_valid_rows=num_valid_rows)
        local_out.add_(F.linear(sh_inter, mm.shared_down_proj))
        self._all_reduce_inplace(local_out, out=reduced)
        return reduced, mm.combine_output_norm

    def _populate_prefill_indexer_groups_and_sparse_mask(
        self,
        iw: Hy4IndexerWeights,
        pool_idx: int,
        req_slot: int,
        start_pos: int,
        total_kv: int,
        normed_s: torch.Tensor,
        q_resid_s: torch.Tensor,
        pos_s: torch.Tensor,
        causal_b: torch.Tensor,
        *,
        snap_out_slice: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Finalize completed 4-token group keys in `indexer_group_key_cache` and compute `> index_topk` sparse mask."""
        cfg = self.config
        ratio = cfg.index_kpool
        g_lo = start_pos // ratio
        g_hi = total_kv // ratio
        nope_d = cfg.index_head_dim - cfg.qk_rope_head_dim

        if g_hi > g_lo:
            n_pages = (g_hi * ratio + self.page_block_tokens - 1) // self.page_block_tokens
            pages = self.page_table_gpu[req_slot, :n_pages].long()
            flat_tk = self.indexer_key_cache[pool_idx, pages].reshape(-1, cfg.index_head_dim)[
                g_lo * ratio : g_hi * ratio
            ]
            num_new_g = g_hi - g_lo
            grouped = flat_tk.view(num_new_g, ratio, cfg.index_head_dim).float()
            vals = F.linear(grouped, iw.key_value_proj)
            gates = F.linear(grouped, iw.key_gate_proj) + iw.intra_group_ape
            pooled = (vals * gates.softmax(dim=1)).sum(dim=1)
            p_var = pooled.square().mean(dim=-1, keepdim=True)
            grp_keys = (pooled * torch.rsqrt(p_var + cfg.rms_norm_eps)) * iw.key_norm

            grp_pos = self.indexer_pos_cache[req_slot, g_lo * ratio : g_hi * ratio : ratio].contiguous()
            k_pass = grp_keys[:, :nope_d].to(torch.bfloat16)
            k_rot = grp_keys[:, nope_d:].to(torch.bfloat16).unsqueeze(1).contiguous()
            hy4_apply_interleaved_rope_inplace(
                k_rot, grp_pos, self.indexed_inv_freq, num_valid_rows=num_new_g
            )
            k_full_bf16 = torch.cat((k_pass, k_rot.squeeze(1)), dim=-1)

            groups_per_page = self.page_block_tokens // ratio
            g_idx = torch.arange(g_lo, g_hi, device=self.device, dtype=torch.int64)
            g_phys = self.page_table_gpu[req_slot, g_idx // groups_per_page].long()
            self.indexer_group_key_cache[pool_idx, g_phys, g_idx % groups_per_page] = k_full_bf16

        if total_kv <= cfg.index_topk:
            return causal_b

        s_len = normed_s.shape[0]
        num_groups = total_kv // ratio
        groups_per_page = self.page_block_tokens // ratio
        n_g_pages = (num_groups + groups_per_page - 1) // groups_per_page
        g_pages = self.page_table_gpu[req_slot, :n_g_pages].long()
        all_grp_keys = self.indexer_group_key_cache[pool_idx, g_pages].reshape(
            -1, cfg.index_head_dim
        )[:num_groups].float()

        q_vec = F.linear(q_resid_s, iw.query_proj).view(s_len, cfg.index_n_heads, cfg.index_head_dim)
        q_pass_v = q_vec[:, :, :nope_d]
        q_rot_v = q_vec[:, :, nope_d:].contiguous()
        hy4_apply_interleaved_rope_inplace(
            q_rot_v, pos_s.contiguous(), self.indexed_inv_freq, num_valid_rows=s_len
        )
        q_full = torch.cat((q_pass_v, q_rot_v), dim=-1).float()  # [s_len, H_idx, 128]

        scale_hw = (cfg.index_n_heads**-0.5) * (cfg.index_head_dim**-0.5)
        hw = F.linear(normed_s, iw.head_weight_proj).float() * scale_hw  # [s_len, H_idx]
        scores = F.relu(torch.einsum("shd,gd->shg", q_full, all_grp_keys))
        logits = torch.einsum("sh,shg->sg", hw, scores)  # [s_len, num_groups]

        q_grps = pos_s // ratio  # [s_len]
        grp_ids = torch.arange(num_groups, device=self.device, dtype=torch.int64)[None, :]
        logits = logits.masked_fill(grp_ids >= q_grps[:, None], float("-inf"))

        allow_mask = torch.ones((s_len, total_kv), dtype=torch.bool, device=self.device)
        comp_k_max = max(1, (cfg.index_topk // ratio) - 1)
        offs_r = torch.arange(ratio, device=self.device, dtype=torch.int64)
        for r in range(s_len):
            p_val = start_pos + r
            if p_val < cfg.index_topk:
                continue
            qg = p_val // ratio
            ck = min(comp_k_max, qg)
            allow_mask[r].zero_()
            if snap_out_slice is not None:
                snap_out_slice[r].fill_(-1)
            if ck > 0:
                top_g = logits[r].topk(ck).indices
                rec = (top_g[:, None] * ratio + offs_r[None, :]).flatten().clamp(max=p_val)
                allow_mask[r, rec] = True
                if snap_out_slice is not None:
                    snap_out_slice[r, : rec.numel()] = rec.to(torch.int32)
            allow_mask[r, qg * ratio : p_val + 1] = True
            if snap_out_slice is not None:
                tail = torch.arange(qg * ratio, p_val + 1, device=self.device, dtype=torch.int32)
                t_off = comp_k_max * ratio
                snap_out_slice[r, t_off : t_off + tail.numel()] = tail
        return causal_b & allow_mask

    def _run_decode_bucket_forward(
        self,
        bucket: int,
        *,
        use_sparse_indexer: bool = False,
    ) -> None:
        cfg = self.config
        eps = cfg.rms_norm_eps
        sm_scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** (-0.5)

        if self.bridge is not None:
            ext = get_qwen35_cuda_ext()
            stream_handle = torch.cuda.current_stream(self.device).cuda_stream
            ext.launch_decode_select_tokens(
                self.dec_token_ids_gpu,
                self.last_token_gpu,
                self.dec_req_slot_ids_gpu,
                self.dec_mode_gpu,
                bucket,
                self.max_seqs,
                stream_handle,
            )

        tok_ids = self.dec_token_ids_gpu[:bucket].long()
        pos_i64 = self.dec_positions_gpu[:bucket].long()
        slots_i32 = self.dec_req_slot_ids_gpu[:bucket]
        slots_i64 = slots_i32.long()
        seq_lens_i32 = self.dec_seq_lens_gpu[:bucket]

        # Build `[tok_t, tok_{t-1}, tok_{t-2}]` for Engram and advance per-slot token history:
        prev2 = self.slot_prev_tokens[slots_i64]  # [bucket, 2]
        t_m1 = torch.where(pos_i64 < 1, cfg.engram_pad_id, prev2[:, 0])
        t_m2 = torch.where(pos_i64 < 2, cfg.engram_pad_id, prev2[:, 1])
        ngram_tokens = torch.stack((tok_ids, t_m1, t_m2), dim=-1)
        engram_mask = (
            (tok_ids != cfg.image_token_id)
            & (tok_ids != cfg.video_token_id)
            & (tok_ids != cfg.engram_pad_id)
            & (slots_i64 < self.dummy_slot)
        )
        new_prev = torch.stack((tok_ids, prev2[:, 0]), dim=-1)
        valid_slot_mask = slots_i64 < self.dummy_slot
        safe_slots = torch.where(valid_slot_mask, slots_i64, self.dummy_slot)
        self.slot_prev_tokens[safe_slots] = torch.where(
            valid_slot_mask.unsqueeze(-1), new_prev, self.slot_prev_tokens[safe_slots]
        )

        embeds = self.embed_weight[tok_ids]
        streams = self.streams_buf[:bucket]
        widen_streams_4x(embeds, out=streams)
        pre_buf = self.ihc_pre_buf[:bucket]
        post_buf = self.ihc_post_buf[:bucket]
        normed = self.normed_buf[:bucket]

        for lw in self.layers:
            if lw.engram is not None:
                streams.copy_(
                    self._run_engram_layer(
                        lw.engram, streams, ngram_tokens, engram_mask, num_valid_rows=bucket
                    )
                )

            # 1. Attention iHC + Input LayerNorm:
            self._ihc_prologue_dispatch(
                streams,
                lw.attn_hc.fn,
                lw.attn_hc.scale,
                lw.attn_hc.base,
                lw.input_norm,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=normed,
                num_valid_rows=bucket,
            )

            aw = lw.attn
            lh = aw.local_heads
            gate_dim = lh * cfg.v_head_dim
            kv_a_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
            if aw.fused_gate_qa_kva is not None:
                gqkva = self.fused_gate_qa_kva_buf[:bucket, : gate_dim + cfg.q_lora_rank + kv_a_dim]
                hy4_linear_fp8_or_bf16(normed, aw.fused_gate_qa_kva, out=gqkva, num_valid_rows=bucket)
                gate_flat = gqkva[:, :gate_dim]
                q_a_raw = gqkva[:, gate_dim : gate_dim + cfg.q_lora_rank].contiguous()
                kv_a = gqkva[:, gate_dim + cfg.q_lora_rank :]
            else:
                gate_flat = hy4_linear_fp8_or_bf16(
                    normed,
                    aw.linear_gate,
                    aw.linear_gate_scale,
                    out=self.gate_buf[:bucket, :gate_dim],
                    num_valid_rows=bucket,
                    act_q_buf=self.fp8_act_q_buf,
                    act_s_buf=self.fp8_act_s_buf,
                )
                q_a_raw = F.linear(normed, aw.q_a_proj, out=self.q_a_buf[:bucket])
                kv_a = F.linear(normed, aw.kv_a_proj, out=self.kv_a_buf[:bucket])

            q_resid = hy4_rmsnorm(q_a_raw, aw.q_a_norm, eps=eps, out=self.q_a_buf[:bucket], num_valid_rows=bucket)
            q_b_flat = hy4_linear_fp8_or_bf16(
                q_resid,
                aw.q_b_proj,
                aw.q_b_scale,
                out=self.q_b_buf[:bucket, : lh * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)],
                num_valid_rows=bucket,
                act_q_buf=self.fp8_act_q_buf,
                act_s_buf=self.fp8_act_s_buf,
            )
            q_heads = q_b_flat.view(bucket, lh, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
            q_nope = q_heads[:, :, : cfg.qk_nope_head_dim]
            q_rot = q_heads[:, :, cfg.qk_nope_head_dim :].contiguous()

            k_pass = hy4_rmsnorm(
                kv_a[:, : cfg.kv_lora_rank].contiguous(), aw.kv_a_norm, eps=eps, num_valid_rows=bucket
            )
            k_rot = kv_a[:, cfg.kv_lora_rank :].reshape(bucket, 1, cfg.qk_rope_head_dim).contiguous()

            inv_f = self.indexed_inv_freq if aw.is_indexed else self.sliding_inv_freq
            hy4_apply_interleaved_rope_inplace(q_rot, pos_i64, inv_f, num_valid_rows=bucket)
            hy4_apply_interleaved_rope_inplace(k_rot, pos_i64, inv_f, num_valid_rows=bucket)

            kv_pool = self.indexed_kv_cache[aw.pool_idx] if aw.is_indexed else self.swa_kv_cache[aw.pool_idx]
            hy4_write_mla_kv_cache(
                k_pass,
                k_rot,
                kv_pool,
                self.page_table_gpu,
                pos_i64,
                slots_i32,
                num_valid_tokens=bucket,
                is_swa_ring=(not aw.is_indexed),
                page_size=self.page_block_tokens,
                swa_ring_tokens=self.swa_ring_tokens,
            )

            sparse_indices: torch.Tensor | None = None
            if aw.is_indexed and aw.indexer is not None:
                iw = aw.indexer
                tk_raw = F.linear(normed, iw.token_key_proj)
                tk_normed = hy4_rmsnorm(tk_raw, iw.token_key_norm, eps=eps, num_valid_rows=bucket)
                hy4_decode_update_indexer_key_and_group(
                    tk_normed,
                    self.indexer_key_cache[aw.pool_idx],
                    self.indexer_group_key_cache[aw.pool_idx],
                    self.indexer_pos_cache,
                    self.page_table_gpu,
                    pos_i64,
                    slots_i32,
                    key_value_proj=iw.key_value_proj,
                    key_gate_proj=iw.key_gate_proj,
                    intra_group_ape=iw.intra_group_ape,
                    key_norm=iw.key_norm,
                    inv_freq=self.indexed_inv_freq,
                    dummy_slot=self.dummy_slot,
                    num_valid_seqs=bucket,
                    rms_eps=eps,
                    page_size=self.page_block_tokens,
                    ratio=cfg.index_kpool,
                )
                if use_sparse_indexer:
                    nope_d = cfg.index_head_dim - cfg.qk_rope_head_dim
                    scale_hw = (cfg.index_n_heads**-0.5) * (cfg.index_head_dim**-0.5)
                    q_idx = F.linear(q_resid, iw.query_proj).view(
                        bucket, cfg.index_n_heads, cfg.index_head_dim
                    )
                    q_idx_pass = q_idx[:, :, :nope_d]
                    q_idx_rot = q_idx[:, :, nope_d:].contiguous()
                    hy4_apply_interleaved_rope_inplace(
                        q_idx_rot, pos_i64, self.indexed_inv_freq, num_valid_rows=bucket
                    )
                    q_idx_full = self.indexer_q_buf[:bucket]
                    q_idx_full[:, :, :nope_d].copy_(q_idx_pass)
                    q_idx_full[:, :, nope_d:].copy_(q_idx_rot)
                    hw_idx = self.indexer_hw_buf[:bucket]
                    hw_idx.copy_(F.linear(normed, iw.head_weight_proj).float() * scale_hw)
                    sparse_indices = hy4_compressed_indexer_recall_decode(
                        q_idx_full,
                        hw_idx,
                        self.indexer_group_key_cache[aw.pool_idx],
                        self.page_table_gpu,
                        seq_lens_i32,
                        slots_i32,
                        group_logits_buf=self.indexer_group_logits_buf[:bucket],
                        sparse_indices_out=self.sparse_indices_buf[:bucket],
                        num_valid_seqs=bucket,
                        max_groups=self.max_indexer_groups,
                        index_topk=cfg.index_topk,
                        ratio=cfg.index_kpool,
                        page_size=self.page_block_tokens,
                    )
                    if (
                        self.dfly_topk_snapshots is not None
                        and lw.layer_idx in self._dfly_index_layer_to_slot
                    ):
                        snap_s = self._dfly_index_layer_to_slot[lw.layer_idx]
                        self.dfly_topk_snapshots[snap_s, :bucket].copy_(sparse_indices)

            # Matrix-Absorbed Query `q_lat = einsum("thd,hdk->thk", q_nope, w_uk)`:
            q_lat = torch.einsum("thd,hdk->thk", q_nope, aw.w_uk)
            out_lat = hy4_paged_mla_sink_decode(
                q_lat,
                q_rot,
                kv_pool,
                self.page_table_gpu,
                aw.sinks,
                seq_lens_i32,
                slots_i32,
                sparse_indices=sparse_indices,
                split_ml_buf=self.mla_split_ml_buf,
                split_o_buf=self.mla_split_o_buf,
                out_lat=self.out_lat_buf[:bucket, :lh],
                num_valid_seqs=bucket,
                sm_scale=sm_scale,
                is_swa_ring=(not aw.is_indexed),
                sliding_window=cfg.sliding_window,
                index_topk=cfg.index_topk,
                page_size=self.page_block_tokens,
                swa_ring_tokens=self.swa_ring_tokens,
            )
            o_v = torch.einsum("thk,hvk->thv", out_lat, aw.w_uv)
            gated_ov = (o_v * torch.sigmoid(gate_flat.view(bucket, lh, cfg.v_head_dim))).reshape(
                bucket, lh * cfg.v_head_dim
            )
            attn_local = hy4_linear_fp8_or_bf16(
                gated_ov,
                aw.o_proj,
                aw.o_proj_scale,
                out=self.attn_local_buf[:bucket],
                num_valid_rows=bucket,
                act_q_buf=self.fp8_act_q_buf,
                act_s_buf=self.fp8_act_s_buf,
            )
            attn_red = self._all_reduce_inplace(attn_local, out=self.reduced_buf[:bucket])
            self._ihc_epilogue_dispatch(
                streams,
                post_buf,
                attn_red,
                aw.post_proj_norm,
                num_valid_rows=bucket,
            )

            # 2. FFN / LatentMoE iHC + Post-Attention LayerNorm:
            self._ihc_prologue_dispatch(
                streams,
                lw.ffn_hc.fn,
                lw.ffn_hc.scale,
                lw.ffn_hc.base,
                lw.post_attn_norm,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=normed,
                num_valid_rows=bucket,
            )
            mlp_red, mlp_sandwich_w = self._run_moe_or_dense_mlp(lw, normed, num_valid_rows=bucket)
            self._ihc_epilogue_dispatch(
                streams,
                post_buf,
                mlp_red,
                mlp_sandwich_w,
                num_valid_rows=bucket,
            )

        # Final `hc_head` + `model.norm` + `lm_head`:
        self._ihc_prologue_dispatch(
            streams,
            self.final_hc.fn,
            self.final_hc.scale,
            self.final_hc.base,
            self.final_norm_w,
            pre_buf=pre_buf,
            post_buf=None,
            out_normed=normed,
            num_valid_rows=bucket,
        )
        self.last_final_normed_buf[:bucket].copy_(normed)
        self._last_final_normed_ref = self.last_final_normed_buf
        logits = self.logits_local_buf[:bucket]
        hy4_linear_fp8_or_bf16(normed, self.lm_head_weight, out=logits, num_valid_rows=bucket)
        if self.argmax_channel is not None and self.bridge is not None:
            ext = get_qwen35_cuda_ext()
            stream_handle = torch.cuda.current_stream(self.device).cuda_stream
            self.argmax_channel.gather_argmax(
                logits,
                local_top2_vals=self.local_max_vals_buf[:bucket],
                local_top2_ids=self.local_max_ids_buf[:bucket],
                out_tokens=self.out_tokens_gpu[:bucket],
                out_logprob_bits=self.out_logprobs_gpu[:bucket],
                vocab_per_rank=self.vocab_per_rank,
            )
            ext.launch_decode_publish_tokens(
                self.last_token_gpu,
                self.dec_req_slot_ids_gpu,
                self.out_tokens_gpu,
                bucket,
                self.max_seqs,
                stream_handle,
            )
        elif self.argmax_channel is None:
            last_lp = F.log_softmax(logits.float(), dim=-1)
            top2_v, top2_i = torch.topk(last_lp, k=2, dim=-1)
            self.out_tokens_gpu[:bucket].copy_(top2_i.to(torch.int32))
            self.out_logprobs_gpu[:bucket].copy_(top2_v.view(torch.int32))

    def _run_verify_bucket_forward(
        self,
        v_bucket: int,
        *,
        use_sparse_indexer: bool = False,
    ) -> None:
        """CUDA-Graph-capturable target speculative verification over `v_bucket * (K + 1)` rows."""
        cfg = self.config
        eps = cfg.rms_norm_eps
        sm_scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** (-0.5)
        width = self.num_spec_tokens + 1
        rows = v_bucket * width

        tok_ids = self.ver_token_ids_gpu[:rows].long()
        pos_i64 = self.ver_positions_gpu[:rows].long()
        slots_i32 = self.ver_req_slot_ids_gpu[:rows]
        slots_i64 = slots_i32.long()
        row_seq_lens_i32 = self.ver_positions_gpu[:rows] + 1

        # Build causal `[tok_{p+w}, tok_{p+w-1}, tok_{p+w-2}]` without mutating `slot_prev_tokens`
        # until accepted draft counts are known in `_commit_verified_engram_history`:
        seq_toks = tok_ids.view(v_bucket, width)
        seq_pos0 = pos_i64.view(v_bucket, width)[:, 0]
        seq_slots = slots_i64.view(v_bucket, width)[:, 0]
        prev2 = self.slot_prev_tokens[seq_slots]
        p_m1 = torch.where(seq_pos0 < 1, cfg.engram_pad_id, prev2[:, 0])
        p_m2 = torch.where(seq_pos0 < 2, cfg.engram_pad_id, prev2[:, 1])
        cat_seq = torch.cat((p_m2[:, None], p_m1[:, None], seq_toks), dim=1)
        ngram_tokens = torch.stack(
            (cat_seq[:, 2 : 2 + width], cat_seq[:, 1 : 1 + width], cat_seq[:, 0:width]),
            dim=-1,
        ).reshape(rows, 3)
        engram_mask = (
            (tok_ids != cfg.image_token_id)
            & (tok_ids != cfg.video_token_id)
            & (tok_ids != cfg.engram_pad_id)
            & (slots_i64 < self.dummy_slot)
        )

        embeds = self.embed_weight[tok_ids]
        streams = self.streams_buf[:rows]
        widen_streams_4x(embeds, out=streams)
        pre_buf = self.ihc_pre_buf[:rows]
        post_buf = self.ihc_post_buf[:rows]
        normed = self.normed_buf[:rows]

        for lw in self.layers:
            if lw.engram is not None:
                streams.copy_(
                    self._run_engram_layer(
                        lw.engram, streams, ngram_tokens, engram_mask, num_valid_rows=rows
                    )
                )
            self._ihc_prologue_dispatch(
                streams,
                lw.attn_hc.fn,
                lw.attn_hc.scale,
                lw.attn_hc.base,
                lw.input_norm,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=normed,
                num_valid_rows=rows,
            )
            aw = lw.attn
            lh = aw.local_heads
            gate_dim = lh * cfg.v_head_dim
            kv_a_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
            if aw.fused_gate_qa_kva is not None:
                gqkva = self.fused_gate_qa_kva_buf[:rows, : gate_dim + cfg.q_lora_rank + kv_a_dim]
                hy4_linear_fp8_or_bf16(normed, aw.fused_gate_qa_kva, out=gqkva, num_valid_rows=rows)
                gate_flat = gqkva[:, :gate_dim]
                q_a_raw = gqkva[:, gate_dim : gate_dim + cfg.q_lora_rank].contiguous()
                kv_a = gqkva[:, gate_dim + cfg.q_lora_rank :]
            else:
                gate_flat = hy4_linear_fp8_or_bf16(
                    normed,
                    aw.linear_gate,
                    aw.linear_gate_scale,
                    out=self.gate_buf[:rows, :gate_dim],
                    num_valid_rows=rows,
                    act_q_buf=self.fp8_act_q_buf,
                    act_s_buf=self.fp8_act_s_buf,
                )
                q_a_raw = F.linear(normed, aw.q_a_proj, out=self.q_a_buf[:rows])
                kv_a = F.linear(normed, aw.kv_a_proj, out=self.kv_a_buf[:rows])

            q_resid = hy4_rmsnorm(q_a_raw, aw.q_a_norm, eps=eps, out=self.q_a_buf[:rows], num_valid_rows=rows)
            q_b_flat = hy4_linear_fp8_or_bf16(
                q_resid,
                aw.q_b_proj,
                aw.q_b_scale,
                out=self.q_b_buf[:rows, : lh * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)],
                num_valid_rows=rows,
                act_q_buf=self.fp8_act_q_buf,
                act_s_buf=self.fp8_act_s_buf,
            )
            q_heads = q_b_flat.view(rows, lh, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
            q_nope = q_heads[:, :, : cfg.qk_nope_head_dim]
            q_rot = q_heads[:, :, cfg.qk_nope_head_dim :].contiguous()

            k_pass = hy4_rmsnorm(
                kv_a[:, : cfg.kv_lora_rank].contiguous(), aw.kv_a_norm, eps=eps, num_valid_rows=rows
            )
            k_rot = kv_a[:, cfg.kv_lora_rank :].reshape(rows, 1, cfg.qk_rope_head_dim).contiguous()

            inv_f = self.indexed_inv_freq if aw.is_indexed else self.sliding_inv_freq
            hy4_apply_interleaved_rope_inplace(q_rot, pos_i64, inv_f, num_valid_rows=rows)
            hy4_apply_interleaved_rope_inplace(k_rot, pos_i64, inv_f, num_valid_rows=rows)

            kv_pool = self.indexed_kv_cache[aw.pool_idx] if aw.is_indexed else self.swa_kv_cache[aw.pool_idx]
            hy4_write_mla_kv_cache(
                k_pass,
                k_rot,
                kv_pool,
                self.page_table_gpu,
                pos_i64,
                slots_i32,
                num_valid_tokens=rows,
                is_swa_ring=(not aw.is_indexed),
                page_size=self.page_block_tokens,
                swa_ring_tokens=self.swa_ring_tokens,
            )

            sparse_indices: torch.Tensor | None = None
            if aw.is_indexed and aw.indexer is not None:
                iw = aw.indexer
                tk_raw = F.linear(normed, iw.token_key_proj)
                tk_normed = hy4_rmsnorm(tk_raw, iw.token_key_norm, eps=eps, num_valid_rows=rows)
                hy4_decode_update_indexer_key_and_group(
                    tk_normed,
                    self.indexer_key_cache[aw.pool_idx],
                    self.indexer_group_key_cache[aw.pool_idx],
                    self.indexer_pos_cache,
                    self.page_table_gpu,
                    pos_i64,
                    slots_i32,
                    key_value_proj=iw.key_value_proj,
                    key_gate_proj=iw.key_gate_proj,
                    intra_group_ape=iw.intra_group_ape,
                    key_norm=iw.key_norm,
                    inv_freq=self.indexed_inv_freq,
                    dummy_slot=self.dummy_slot,
                    num_valid_seqs=rows,
                    rms_eps=eps,
                    page_size=self.page_block_tokens,
                    ratio=cfg.index_kpool,
                )
                if use_sparse_indexer:
                    nope_d = cfg.index_head_dim - cfg.qk_rope_head_dim
                    scale_hw = (cfg.index_n_heads**-0.5) * (cfg.index_head_dim**-0.5)
                    q_idx = F.linear(q_resid, iw.query_proj).view(
                        rows, cfg.index_n_heads, cfg.index_head_dim
                    )
                    q_idx_pass = q_idx[:, :, :nope_d]
                    q_idx_rot = q_idx[:, :, nope_d:].contiguous()
                    hy4_apply_interleaved_rope_inplace(
                        q_idx_rot, pos_i64, self.indexed_inv_freq, num_valid_rows=rows
                    )
                    q_idx_full = self.indexer_q_buf[:rows]
                    q_idx_full[:, :, :nope_d].copy_(q_idx_pass)
                    q_idx_full[:, :, nope_d:].copy_(q_idx_rot)
                    hw_idx = self.indexer_hw_buf[:rows]
                    hw_idx.copy_(F.linear(normed, iw.head_weight_proj).float() * scale_hw)
                    sparse_indices = hy4_compressed_indexer_recall_decode(
                        q_idx_full,
                        hw_idx,
                        self.indexer_group_key_cache[aw.pool_idx],
                        self.page_table_gpu,
                        row_seq_lens_i32,
                        slots_i32,
                        group_logits_buf=self.indexer_group_logits_buf[:rows],
                        sparse_indices_out=self.sparse_indices_buf[:rows],
                        num_valid_seqs=rows,
                        max_groups=self.max_indexer_groups,
                        index_topk=cfg.index_topk,
                        ratio=cfg.index_kpool,
                        page_size=self.page_block_tokens,
                    )
                    if (
                        self.dfly_topk_snapshots is not None
                        and lw.layer_idx in self._dfly_index_layer_to_slot
                    ):
                        snap_s = self._dfly_index_layer_to_slot[lw.layer_idx]
                        self.dfly_topk_snapshots[snap_s, :rows].copy_(sparse_indices)

            q_lat = torch.einsum("thd,hdk->thk", q_nope, aw.w_uk)
            out_lat = hy4_paged_mla_sink_decode(
                q_lat,
                q_rot,
                kv_pool,
                self.page_table_gpu,
                aw.sinks,
                row_seq_lens_i32,
                slots_i32,
                sparse_indices=sparse_indices,
                split_ml_buf=self.mla_split_ml_buf,
                split_o_buf=self.mla_split_o_buf,
                out_lat=self.out_lat_buf[:rows, :lh],
                num_valid_seqs=rows,
                sm_scale=sm_scale,
                is_swa_ring=(not aw.is_indexed),
                sliding_window=cfg.sliding_window,
                index_topk=cfg.index_topk,
                page_size=self.page_block_tokens,
                swa_ring_tokens=self.swa_ring_tokens,
            )
            o_v = torch.einsum("thk,hvk->thv", out_lat, aw.w_uv)
            gated_ov = (o_v * torch.sigmoid(gate_flat.view(rows, lh, cfg.v_head_dim))).reshape(
                rows, lh * cfg.v_head_dim
            )
            attn_local = hy4_linear_fp8_or_bf16(
                gated_ov,
                aw.o_proj,
                aw.o_proj_scale,
                out=self.attn_local_buf[:rows],
                num_valid_rows=rows,
                act_q_buf=self.fp8_act_q_buf,
                act_s_buf=self.fp8_act_s_buf,
            )
            attn_red = self._all_reduce_inplace(attn_local, out=self.reduced_buf[:rows])
            self._ihc_epilogue_dispatch(
                streams, post_buf, attn_red, aw.post_proj_norm, num_valid_rows=rows
            )

            self._ihc_prologue_dispatch(
                streams,
                lw.ffn_hc.fn,
                lw.ffn_hc.scale,
                lw.ffn_hc.base,
                lw.post_attn_norm,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=normed,
                num_valid_rows=rows,
            )
            mlp_red, mlp_sandwich_w = self._run_moe_or_dense_mlp(lw, normed, num_valid_rows=rows)
            self._ihc_epilogue_dispatch(
                streams, post_buf, mlp_red, mlp_sandwich_w, num_valid_rows=rows
            )

        self._ihc_prologue_dispatch(
            streams,
            self.final_hc.fn,
            self.final_hc.scale,
            self.final_hc.base,
            self.final_norm_w,
            pre_buf=pre_buf,
            post_buf=None,
            out_normed=normed,
            num_valid_rows=rows,
        )
        self.last_final_normed_buf[:rows].copy_(normed)
        self._last_final_normed_ref = self.last_final_normed_buf
        logits = self.logits_local_buf[:rows]
        hy4_linear_fp8_or_bf16(normed, self.lm_head_weight, out=logits, num_valid_rows=rows)
        if self.argmax_channel is not None:
            self.argmax_channel.gather_argmax(
                logits,
                local_top2_vals=self.local_max_vals_buf[:rows],
                local_top2_ids=self.local_max_ids_buf[:rows],
                out_tokens=self.out_tokens_gpu[:rows],
                out_logprob_bits=self.out_logprobs_gpu[:rows],
                vocab_per_rank=self.vocab_per_rank,
            )
        else:
            last_lp = F.log_softmax(logits.float(), dim=-1)
            top2_v, top2_i = torch.topk(last_lp, k=2, dim=-1)
            self.out_tokens_gpu[:rows].copy_(top2_i.to(torch.int32))
            self.out_logprobs_gpu[:rows].copy_(top2_v.view(torch.int32))

    def forward_prefill_single_seq_logits(
        self,
        input_ids_1d: torch.Tensor,
        *,
        req_slot: int = 0,
        start_pos: int = 0,
        sample_into_idx: int | None = None,
    ) -> torch.Tensor:
        """Exact varlen/chunked-prefill forward over `input_ids_1d [S]` returning full vocab FP32 logits `[S, V]`."""
        cfg = self.config
        eps = cfg.rms_norm_eps
        sm_scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** (-0.5)
        seq_len = int(input_ids_1d.numel())
        total_kv = start_pos + seq_len
        tok_ids = input_ids_1d.to(device=self.device, dtype=torch.int64)
        pos_i64 = torch.arange(start_pos, total_kv, device=self.device, dtype=torch.int64)
        slots_i32 = torch.full((seq_len,), req_slot, device=self.device, dtype=torch.int32)

        pad_scalar = torch.tensor(cfg.engram_pad_id, device=self.device, dtype=torch.int64)
        prev_tok1 = self.slot_prev_tokens[req_slot, 0] if start_pos >= 1 else pad_scalar
        prev_tok2 = self.slot_prev_tokens[req_slot, 1] if start_pos >= 2 else pad_scalar
        hist = torch.stack((prev_tok2, prev_tok1))
        cat_toks = torch.cat((hist, tok_ids), dim=0)
        t_m1 = cat_toks[1 : 1 + seq_len]
        t_m2 = cat_toks[0:seq_len]
        ngram_tokens = torch.stack((tok_ids, t_m1, t_m2), dim=-1)
        engram_mask = (
            (tok_ids != cfg.image_token_id)
            & (tok_ids != cfg.video_token_id)
            & (tok_ids != cfg.engram_pad_id)
        )
        if seq_len >= 2:
            self.slot_prev_tokens[req_slot, 0] = tok_ids[-1]
            self.slot_prev_tokens[req_slot, 1] = tok_ids[-2]
        elif seq_len == 1:
            self.slot_prev_tokens[req_slot, 1] = self.slot_prev_tokens[req_slot, 0]
            self.slot_prev_tokens[req_slot, 0] = tok_ids[0]

        streams = self.embed_weight[tok_ids].unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
        pre_buf = torch.empty((seq_len, cfg.hc_mult), dtype=torch.float32, device=self.device)
        post_buf = torch.empty((seq_len, cfg.hc_mult), dtype=torch.float32, device=self.device)
        normed = torch.empty((seq_len, cfg.hidden_size), dtype=torch.bfloat16, device=self.device)

        row_idx = pos_i64[:, None]
        idx_col_idx = torch.arange(total_kv, device=self.device, dtype=torch.int64)[None, :]
        causal_bool = idx_col_idx <= row_idx
        swa_start = max(0, start_pos - cfg.sliding_window + 1)
        swa_col_idx = torch.arange(swa_start, total_kv, device=self.device, dtype=torch.int64)[None, :]
        swa_bool = (swa_col_idx <= row_idx) & ((row_idx - swa_col_idx) < cfg.sliding_window)

        for lw in self.layers:
            if lw.engram is not None:
                streams = self._run_engram_layer(
                    lw.engram, streams, ngram_tokens, engram_mask, num_valid_rows=seq_len
                )
            self._ihc_prologue_dispatch(
                streams,
                lw.attn_hc.fn,
                lw.attn_hc.scale,
                lw.attn_hc.base,
                lw.input_norm,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=normed,
                num_valid_rows=seq_len,
            )
            aw = lw.attn
            lh = aw.local_heads
            gate_flat = hy4_linear_fp8_or_bf16(normed, aw.linear_gate, aw.linear_gate_scale)
            q_resid = hy4_rmsnorm(F.linear(normed, aw.q_a_proj), aw.q_a_norm, eps=eps)
            q_b_flat = hy4_linear_fp8_or_bf16(q_resid, aw.q_b_proj, aw.q_b_scale)
            q_heads = q_b_flat.view(seq_len, lh, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
            q_nope = q_heads[:, :, : cfg.qk_nope_head_dim]
            q_rot = q_heads[:, :, cfg.qk_nope_head_dim :].contiguous()

            kv_a = F.linear(normed, aw.kv_a_proj)
            k_pass = hy4_rmsnorm(kv_a[:, : cfg.kv_lora_rank], aw.kv_a_norm, eps=eps)
            k_rot = kv_a[:, cfg.kv_lora_rank :].view(seq_len, 1, cfg.qk_rope_head_dim).contiguous()

            inv_f = self.indexed_inv_freq if aw.is_indexed else self.sliding_inv_freq
            hy4_apply_interleaved_rope_inplace(q_rot, pos_i64, inv_f, num_valid_rows=seq_len)
            hy4_apply_interleaved_rope_inplace(k_rot, pos_i64, inv_f, num_valid_rows=seq_len)

            kv_pool = self.indexed_kv_cache[aw.pool_idx] if aw.is_indexed else self.swa_kv_cache[aw.pool_idx]
            hy4_write_mla_kv_cache(
                k_pass,
                k_rot,
                kv_pool,
                self.page_table_gpu,
                pos_i64,
                slots_i32,
                num_valid_tokens=seq_len,
                is_swa_ring=(not aw.is_indexed),
                page_size=self.page_block_tokens,
                swa_ring_tokens=self.swa_ring_tokens,
            )
            idx_valid_mask = causal_bool
            if aw.is_indexed and aw.indexer is not None:
                tk_normed = hy4_rmsnorm(F.linear(normed, aw.indexer.token_key_proj), aw.indexer.token_key_norm, eps=eps)
                phys_p = self.page_table_gpu[req_slot, pos_i64 // self.page_block_tokens].long()
                self.indexer_key_cache[aw.pool_idx, phys_p, pos_i64 % self.page_block_tokens] = tk_normed
                if total_kv <= self.indexer_pos_cache.shape[1]:
                    self.indexer_pos_cache[req_slot, start_pos:total_kv] = pos_i64
                idx_valid_mask = self._populate_prefill_indexer_groups_and_sparse_mask(
                    aw.indexer,
                    aw.pool_idx,
                    req_slot,
                    start_pos,
                    total_kv,
                    normed,
                    q_resid,
                    pos_i64,
                    causal_bool,
                )

            # Gather full or SWA KV prefix when `start_pos > 0` (chunked prefill):
            if start_pos == 0:
                kv_pass_att = k_pass
                kv_rot_att = k_rot.squeeze(1)
            elif aw.is_indexed:
                n_pages = (total_kv + self.page_block_tokens - 1) // self.page_block_tokens
                pages = self.page_table_gpu[req_slot, :n_pages].long()
                kv_flat = kv_pool[pages].reshape(-1, cfg.kv_lora_rank + cfg.qk_rope_head_dim)[:total_kv]
                kv_pass_att = kv_flat[:, : cfg.kv_lora_rank]
                kv_rot_att = kv_flat[:, cfg.kv_lora_rank :]
            else:
                swa_pos = swa_col_idx.squeeze(0) % self.swa_ring_tokens
                kv_flat = kv_pool[req_slot, swa_pos]
                kv_pass_att = kv_flat[:, : cfg.kv_lora_rank]
                kv_rot_att = kv_flat[:, cfg.kv_lora_rank :]

            # Matrix-absorbed causal / SWA attention with exact learnable sinks:
            q_lat = torch.einsum("thd,hdk->thk", q_nope, aw.w_uk).transpose(0, 1)  # [lh, S, 512]
            qr_t = q_rot.transpose(0, 1)  # [lh, S, 64]
            scores = (
                torch.matmul(q_lat.float(), kv_pass_att.float().t())
                + torch.matmul(qr_t.float(), kv_rot_att.float().t())
            ) * sm_scale  # [lh, S, KV_S]
            valid_mask = idx_valid_mask if aw.is_indexed else swa_bool
            scores = scores.masked_fill(~valid_mask.unsqueeze(0), float("-inf"))
            sinks_col = aw.sinks.view(lh, 1, 1).expand(lh, seq_len, 1)
            scores_with_sink = torch.cat((scores, sinks_col), dim=-1)
            scores_with_sink = scores_with_sink - scores_with_sink.max(dim=-1, keepdim=True).values
            probs = F.softmax(scores_with_sink, dim=-1)[..., :-1].to(torch.bfloat16)  # [lh, S, KV_S]
            out_lat = torch.matmul(probs, kv_pass_att).transpose(0, 1)  # [S, lh, 512]
            o_v = torch.einsum("shk,hvk->shv", out_lat, aw.w_uv)
            gated_ov = (o_v * torch.sigmoid(gate_flat.view(seq_len, lh, cfg.v_head_dim))).reshape(
                seq_len, lh * cfg.v_head_dim
            )
            attn_local = hy4_linear_fp8_or_bf16(gated_ov, aw.o_proj, aw.o_proj_scale)
            attn_red = torch.empty_like(attn_local)
            self._all_reduce_inplace(attn_local, out=attn_red)
            self._ihc_epilogue_dispatch(
                streams, post_buf, attn_red, aw.post_proj_norm, num_valid_rows=seq_len
            )

            self._ihc_prologue_dispatch(
                streams,
                lw.ffn_hc.fn,
                lw.ffn_hc.scale,
                lw.ffn_hc.base,
                lw.post_attn_norm,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=normed,
                num_valid_rows=seq_len,
            )
            mlp_red, mlp_sw = self._run_moe_or_dense_mlp(lw, normed, num_valid_rows=seq_len)
            self._ihc_epilogue_dispatch(
                streams, post_buf, mlp_red, mlp_sw, num_valid_rows=seq_len
            )

        self._ihc_prologue_dispatch(
            streams,
            self.final_hc.fn,
            self.final_hc.scale,
            self.final_hc.base,
            self.final_norm_w,
            pre_buf=pre_buf,
            post_buf=None,
            out_normed=normed,
            num_valid_rows=seq_len,
        )
        if sample_into_idx is not None:
            if sample_into_idx < 0:
                return normed[:0]
            idx = sample_into_idx
            row_logits = self.logits_local_buf[idx : idx + 1]
            torch.matmul(normed[-1:], self.lm_head_weight.t(), out=row_logits)
            if self.argmax_channel is not None:
                self.argmax_channel.gather_argmax(
                    row_logits,
                    local_top2_vals=self.local_max_vals_buf[idx : idx + 1],
                    local_top2_ids=self.local_max_ids_buf[idx : idx + 1],
                    out_tokens=self.out_tokens_gpu[idx : idx + 1],
                    out_logprob_bits=self.out_logprobs_gpu[idx : idx + 1],
                    vocab_per_rank=self.vocab_per_rank,
                )
                self.last_token_gpu[req_slot] = self.out_tokens_gpu[idx, 0]
            else:
                last_lp = F.log_softmax(row_logits[0].float(), dim=-1)
                top2_v, top2_i = torch.topk(last_lp, k=2, dim=-1)
                self.out_tokens_gpu[idx, 0] = top2_i[0].to(torch.int32)
                self.out_tokens_gpu[idx, 1] = top2_i[1].to(torch.int32)
                self.out_logprobs_gpu[idx, 0] = top2_v[0].view(torch.int32)
                self.out_logprobs_gpu[idx, 1] = top2_v[1].view(torch.int32)
                self.last_token_gpu[req_slot] = top2_i[0].to(torch.int32)
            return row_logits

        local_logits = torch.matmul(normed, self.lm_head_weight.t()).float().contiguous()
        if self.world_size == 1 or self.nccl_group is None:
            return local_logits
        gathered = [torch.empty_like(local_logits) for _ in range(self.world_size)]
        dist.all_gather(gathered, local_logits, group=self.nccl_group)
        return torch.cat(gathered, dim=-1)

    def forward_prefill_varlen_batch(
        self,
        *,
        tok_np: np.ndarray,
        pos_np: np.ndarray,
        slot_np: np.ndarray,
        q_start_np: np.ndarray,
        sample_rows_np: np.ndarray,
        num_seqs: int,
        num_sample: int,
        defer_engram_commit: bool = False,
    ) -> list[tuple[int, int]]:
        """True ragged varlen batched prefill across `num_seqs` sequences (`88` AllReduces total)."""
        cfg = self.config
        eps = cfg.rms_norm_eps
        sm_scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** (-0.5)
        total_tokens = int(q_start_np[num_seqs])
        if total_tokens <= 0:
            return []

        tok_ids = torch.from_numpy(tok_np[:total_tokens].copy()).to(device=self.device, dtype=torch.int64)
        pos_i64 = torch.from_numpy(pos_np[:total_tokens].copy()).to(device=self.device, dtype=torch.int64)
        slots_i32 = torch.from_numpy(slot_np[:total_tokens].copy()).to(device=self.device, dtype=torch.int32)
        sample_row_set = {int(r) for r in sample_rows_np[:num_sample]}

        ngram_tokens = torch.full(
            (total_tokens, 3), cfg.engram_pad_id, dtype=torch.int64, device=self.device
        )
        pad_scalar = torch.tensor(cfg.engram_pad_id, device=self.device, dtype=torch.int64)
        seq_spans: list[tuple[int, int, int, int, int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for s in range(num_seqs):
            lo, hi = int(q_start_np[s]), int(q_start_np[s + 1])
            if hi <= lo:
                continue
            s_len = hi - lo
            req_slot = int(slot_np[lo])
            start_pos = int(pos_np[lo])
            total_kv = start_pos + s_len

            t_s = tok_ids[lo:hi]
            p1 = self.slot_prev_tokens[req_slot, 0] if start_pos >= 1 else pad_scalar
            p2 = self.slot_prev_tokens[req_slot, 1] if start_pos >= 2 else pad_scalar
            cat_s = torch.cat((torch.stack((p2, p1)), t_s), dim=0)
            ngram_tokens[lo:hi, 0] = t_s
            ngram_tokens[lo:hi, 1] = cat_s[1 : 1 + s_len]
            ngram_tokens[lo:hi, 2] = cat_s[0:s_len]
            if not (defer_engram_commit and (lo in sample_row_set)):
                if s_len >= 2:
                    self.slot_prev_tokens[req_slot, 0] = t_s[-1]
                    self.slot_prev_tokens[req_slot, 1] = t_s[-2]
                elif s_len == 1:
                    self.slot_prev_tokens[req_slot, 1] = self.slot_prev_tokens[req_slot, 0]
                    self.slot_prev_tokens[req_slot, 0] = t_s[0]

            row_idx = pos_i64[lo:hi, None]
            idx_col = torch.arange(total_kv, device=self.device, dtype=torch.int64)[None, :]
            causal_b = idx_col <= row_idx
            swa_start = max(0, start_pos - cfg.sliding_window + 1)
            swa_col = torch.arange(swa_start, total_kv, device=self.device, dtype=torch.int64)[None, :]
            swa_b = (swa_col <= row_idx) & ((row_idx - swa_col) < cfg.sliding_window)
            seq_spans.append((lo, hi, req_slot, start_pos, total_kv, causal_b, swa_b, swa_col))

        engram_mask = (
            (tok_ids != cfg.image_token_id)
            & (tok_ids != cfg.video_token_id)
            & (tok_ids != cfg.engram_pad_id)
        )

        use_ws = total_tokens <= self.max_workspace_rows
        embeds = self.embed_weight[tok_ids]
        streams = (
            self.streams_buf[:total_tokens]
            if use_ws
            else torch.empty((total_tokens, cfg.hc_mult, cfg.hidden_size), dtype=torch.bfloat16, device=self.device)
        )
        widen_streams_4x(embeds, out=streams)
        pre_buf = (
            self.ihc_pre_buf[:total_tokens]
            if use_ws
            else torch.empty((total_tokens, cfg.hc_mult), dtype=torch.float32, device=self.device)
        )
        post_buf = (
            self.ihc_post_buf[:total_tokens]
            if use_ws
            else torch.empty((total_tokens, cfg.hc_mult), dtype=torch.float32, device=self.device)
        )
        normed = (
            self.normed_buf[:total_tokens]
            if use_ws
            else torch.empty((total_tokens, cfg.hidden_size), dtype=torch.bfloat16, device=self.device)
        )

        for lw in self.layers:
            if lw.engram is not None:
                streams.copy_(
                    self._run_engram_layer(
                        lw.engram, streams, ngram_tokens, engram_mask, num_valid_rows=total_tokens
                    )
                )
            self._ihc_prologue_dispatch(
                streams,
                lw.attn_hc.fn,
                lw.attn_hc.scale,
                lw.attn_hc.base,
                lw.input_norm,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=normed,
                num_valid_rows=total_tokens,
            )
            aw = lw.attn
            lh = aw.local_heads
            gate_dim = lh * cfg.v_head_dim
            kv_a_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
            if aw.fused_gate_qa_kva is not None:
                gqkva = (
                    self.fused_gate_qa_kva_buf[:total_tokens, : gate_dim + cfg.q_lora_rank + kv_a_dim]
                    if use_ws
                    else torch.empty(
                        (total_tokens, gate_dim + cfg.q_lora_rank + kv_a_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                )
                hy4_linear_fp8_or_bf16(normed, aw.fused_gate_qa_kva, out=gqkva, num_valid_rows=total_tokens)
                gate_flat = gqkva[:, :gate_dim]
                q_a_raw = gqkva[:, gate_dim : gate_dim + cfg.q_lora_rank].contiguous()
                kv_a = gqkva[:, gate_dim + cfg.q_lora_rank :]
            else:
                gate_flat = hy4_linear_fp8_or_bf16(normed, aw.linear_gate, aw.linear_gate_scale)
                q_a_raw = F.linear(normed, aw.q_a_proj)
                kv_a = F.linear(normed, aw.kv_a_proj)

            q_resid = hy4_rmsnorm(q_a_raw, aw.q_a_norm, eps=eps)
            q_b_flat = hy4_linear_fp8_or_bf16(
                q_resid,
                aw.q_b_proj,
                aw.q_b_scale,
                out=(
                    self.q_b_buf[:total_tokens, : lh * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)]
                    if use_ws
                    else None
                ),
                num_valid_rows=total_tokens,
                act_q_buf=self.fp8_act_q_buf if use_ws else None,
                act_s_buf=self.fp8_act_s_buf if use_ws else None,
            )
            q_heads = q_b_flat.view(total_tokens, lh, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
            q_nope = q_heads[:, :, : cfg.qk_nope_head_dim]
            q_rot = q_heads[:, :, cfg.qk_nope_head_dim :].contiguous()

            k_pass = hy4_rmsnorm(kv_a[:, : cfg.kv_lora_rank].contiguous(), aw.kv_a_norm, eps=eps)
            k_rot = kv_a[:, cfg.kv_lora_rank :].reshape(total_tokens, 1, cfg.qk_rope_head_dim).contiguous()

            inv_f = self.indexed_inv_freq if aw.is_indexed else self.sliding_inv_freq
            hy4_apply_interleaved_rope_inplace(q_rot, pos_i64, inv_f, num_valid_rows=total_tokens)
            hy4_apply_interleaved_rope_inplace(k_rot, pos_i64, inv_f, num_valid_rows=total_tokens)

            kv_pool = self.indexed_kv_cache[aw.pool_idx] if aw.is_indexed else self.swa_kv_cache[aw.pool_idx]
            hy4_write_mla_kv_cache(
                k_pass,
                k_rot,
                kv_pool,
                self.page_table_gpu,
                pos_i64,
                slots_i32,
                num_valid_tokens=total_tokens,
                is_swa_ring=(not aw.is_indexed),
                page_size=self.page_block_tokens,
                swa_ring_tokens=self.swa_ring_tokens,
            )
            seq_sparse_masks: dict[int, torch.Tensor] = {}
            if aw.is_indexed and aw.indexer is not None:
                tk_normed = hy4_rmsnorm(
                    F.linear(normed, aw.indexer.token_key_proj), aw.indexer.token_key_norm, eps=eps
                )
                slots_i64 = slots_i32.long()
                phys_p = self.page_table_gpu[slots_i64, pos_i64 // self.page_block_tokens].long()
                self.indexer_key_cache[aw.pool_idx, phys_p, pos_i64 % self.page_block_tokens] = tk_normed
                for span_i, (lo, hi, req_slot, start_pos, total_kv, causal_b, _, _) in enumerate(seq_spans):
                    if total_kv <= self.indexer_pos_cache.shape[1]:
                        self.indexer_pos_cache[req_slot, start_pos:total_kv] = pos_i64[lo:hi]
                    snap_slice: torch.Tensor | None = None
                    if (
                        self.dfly_topk_snapshots is not None
                        and lw.layer_idx in self._dfly_index_layer_to_slot
                        and hi <= self.dfly_topk_snapshots.shape[1]
                    ):
                        snap_s = self._dfly_index_layer_to_slot[lw.layer_idx]
                        snap_slice = self.dfly_topk_snapshots[snap_s, lo:hi]
                    seq_sparse_masks[span_i] = self._populate_prefill_indexer_groups_and_sparse_mask(
                        aw.indexer,
                        aw.pool_idx,
                        req_slot,
                        start_pos,
                        total_kv,
                        normed[lo:hi],
                        q_resid[lo:hi],
                        pos_i64[lo:hi],
                        causal_b,
                        snap_out_slice=snap_slice,
                    )

            q_lat_all = torch.einsum("thd,hdk->thk", q_nope, aw.w_uk)
            out_lat_all = (
                self.out_lat_buf[:total_tokens, :lh]
                if use_ws
                else torch.empty((total_tokens, lh, cfg.kv_lora_rank), dtype=torch.bfloat16, device=self.device)
            )
            for span_i, (lo, hi, req_slot, start_pos, total_kv, causal_b, swa_b, swa_col) in enumerate(seq_spans):
                s_len = hi - lo
                if start_pos == 0:
                    kv_pass_att = k_pass[lo:hi]
                    kv_rot_att = k_rot[lo:hi].squeeze(1)
                elif aw.is_indexed:
                    n_pages = (total_kv + self.page_block_tokens - 1) // self.page_block_tokens
                    pages = self.page_table_gpu[req_slot, :n_pages].long()
                    kv_flat = kv_pool[pages].reshape(-1, cfg.kv_lora_rank + cfg.qk_rope_head_dim)[:total_kv]
                    kv_pass_att = kv_flat[:, : cfg.kv_lora_rank]
                    kv_rot_att = kv_flat[:, cfg.kv_lora_rank :]
                else:
                    swa_pos = swa_col.squeeze(0) % self.swa_ring_tokens
                    kv_flat = kv_pool[req_slot, swa_pos]
                    kv_pass_att = kv_flat[:, : cfg.kv_lora_rank]
                    kv_rot_att = kv_flat[:, cfg.kv_lora_rank :]

                ql_s = q_lat_all[lo:hi].transpose(0, 1)  # [lh, s_len, 512]
                qr_s = q_rot[lo:hi].transpose(0, 1)  # [lh, s_len, 64]
                scores = (
                    torch.matmul(ql_s.float(), kv_pass_att.float().t())
                    + torch.matmul(qr_s.float(), kv_rot_att.float().t())
                ) * sm_scale
                valid_mask = seq_sparse_masks.get(span_i, causal_b) if aw.is_indexed else swa_b
                scores = scores.masked_fill(~valid_mask.unsqueeze(0), float("-inf"))
                sinks_col = aw.sinks.view(lh, 1, 1).expand(lh, s_len, 1)
                scores_with_sink = torch.cat((scores, sinks_col), dim=-1)
                scores_with_sink = scores_with_sink - scores_with_sink.max(dim=-1, keepdim=True).values
                probs = F.softmax(scores_with_sink, dim=-1)[..., :-1].to(torch.bfloat16)
                out_lat_all[lo:hi] = torch.matmul(probs, kv_pass_att).transpose(0, 1)

            o_v = torch.einsum("thk,hvk->thv", out_lat_all, aw.w_uv)
            gated_ov = (o_v * torch.sigmoid(gate_flat.view(total_tokens, lh, cfg.v_head_dim))).reshape(
                total_tokens, lh * cfg.v_head_dim
            )
            attn_local = hy4_linear_fp8_or_bf16(
                gated_ov,
                aw.o_proj,
                aw.o_proj_scale,
                out=self.attn_local_buf[:total_tokens] if use_ws else None,
                num_valid_rows=total_tokens,
                act_q_buf=self.fp8_act_q_buf if use_ws else None,
                act_s_buf=self.fp8_act_s_buf if use_ws else None,
            )
            attn_red = (
                self.reduced_buf[:total_tokens] if use_ws else torch.empty_like(attn_local)
            )
            self._all_reduce_inplace(attn_local, out=attn_red)
            self._ihc_epilogue_dispatch(
                streams, post_buf, attn_red, aw.post_proj_norm, num_valid_rows=total_tokens
            )

            self._ihc_prologue_dispatch(
                streams,
                lw.ffn_hc.fn,
                lw.ffn_hc.scale,
                lw.ffn_hc.base,
                lw.post_attn_norm,
                pre_buf=pre_buf,
                post_buf=post_buf,
                out_normed=normed,
                num_valid_rows=total_tokens,
            )
            mlp_red, mlp_sw = self._run_moe_or_dense_mlp(lw, normed, num_valid_rows=total_tokens)
            self._ihc_epilogue_dispatch(
                streams, post_buf, mlp_red, mlp_sw, num_valid_rows=total_tokens
            )

        self._ihc_prologue_dispatch(
            streams,
            self.final_hc.fn,
            self.final_hc.scale,
            self.final_hc.base,
            self.final_norm_w,
            pre_buf=pre_buf,
            post_buf=None,
            out_normed=normed,
            num_valid_rows=total_tokens,
        )
        if total_tokens <= self.last_final_normed_buf.shape[0]:
            self.last_final_normed_buf[:total_tokens].copy_(normed)
            self._last_final_normed_ref = self.last_final_normed_buf
        else:
            self._last_final_normed_ref = normed

        sampled_slots: list[tuple[int, int]] = []
        if num_sample > 0:
            s_rows_i64 = torch.from_numpy(sample_rows_np[:num_sample].copy()).to(
                device=self.device, dtype=torch.int64
            )
            sample_normed = normed[s_rows_i64]
            row_logits = self.logits_local_buf[:num_sample]
            hy4_linear_fp8_or_bf16(sample_normed, self.lm_head_weight, out=row_logits, num_valid_rows=num_sample)
            if self.argmax_channel is not None:
                self.argmax_channel.gather_argmax(
                    row_logits,
                    local_top2_vals=self.local_max_vals_buf[:num_sample],
                    local_top2_ids=self.local_max_ids_buf[:num_sample],
                    out_tokens=self.out_tokens_gpu[:num_sample],
                    out_logprob_bits=self.out_logprobs_gpu[:num_sample],
                    vocab_per_rank=self.vocab_per_rank,
                )
            else:
                last_lp = F.log_softmax(row_logits.float(), dim=-1)
                top2_v, top2_i = torch.topk(last_lp, k=2, dim=-1)
                self.out_tokens_gpu[:num_sample].copy_(top2_i.to(torch.int32))
                self.out_logprobs_gpu[:num_sample].copy_(top2_v.view(torch.int32))
            for i in range(num_sample):
                r_idx = int(sample_rows_np[i])
                req_slot = int(slot_np[r_idx])
                self.last_token_gpu[req_slot] = self.out_tokens_gpu[i, 0]
                sampled_slots.append((i, req_slot))
        return sampled_slots

    def _reset_runtime_states(self) -> None:
        self.slot_prev_tokens.fill_(self.config.engram_pad_id)
        self.last_token_gpu.zero_()

    def _warmup_and_capture_decode_graphs(self) -> None:
        buckets = [b for b in DECODE_GRAPH_BUCKETS if b <= self.max_graph_bucket]
        if not buckets:
            return
        graph_pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(device=self.device)

        self.dec_token_ids_gpu.zero_()
        self.dec_positions_gpu.zero_()
        self.dec_req_slot_ids_gpu.fill_(self.dummy_slot)
        self.dec_seq_lens_gpu.fill_(1)
        self.dec_mode_gpu.zero_()
        self.page_table_gpu.fill_(self.dummy_page)

        for b in buckets:
            for _ in range(2):
                with torch.cuda.stream(capture_stream):
                    self._run_decode_bucket_forward(b, use_sparse_indexer=False)
            capture_stream.synchronize()
            if self.exchange_group is not None:
                dist.barrier(group=self.exchange_group)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_decode_bucket_forward(b, use_sparse_indexer=False)
            capture_stream.synchronize()
            if self.exchange_group is not None:
                dist.barrier(group=self.exchange_group)
            self.decode_graphs[b] = g

            # Capture long-context (`> index_topk`) sparse-indexer decode graph sharing `graph_pool`:
            for _ in range(2):
                with torch.cuda.stream(capture_stream):
                    self._run_decode_bucket_forward(b, use_sparse_indexer=True)
            capture_stream.synchronize()
            if self.exchange_group is not None:
                dist.barrier(group=self.exchange_group)

            g_sparse = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_sparse, pool=graph_pool, stream=capture_stream):
                self._run_decode_bucket_forward(b, use_sparse_indexer=True)
            capture_stream.synchronize()
            if self.exchange_group is not None:
                dist.barrier(group=self.exchange_group)
            self.sparse_decode_graphs[b] = g_sparse

        # Capture CUDA-Graphed target speculative verify buckets (`dense <= index_topk` & `sparse > index_topk`):
        if self.verify_buckets:
            self.ver_token_ids_gpu.zero_()
            self.ver_positions_gpu.zero_()
            self.ver_req_slot_ids_gpu.fill_(self.dummy_slot)
            for vb in self.verify_buckets:
                for _ in range(2):
                    with torch.cuda.stream(capture_stream):
                        self._run_verify_bucket_forward(vb, use_sparse_indexer=False)
                capture_stream.synchronize()
                if self.exchange_group is not None:
                    dist.barrier(group=self.exchange_group)

                gv = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gv, pool=graph_pool, stream=capture_stream):
                    self._run_verify_bucket_forward(vb, use_sparse_indexer=False)
                capture_stream.synchronize()
                if self.exchange_group is not None:
                    dist.barrier(group=self.exchange_group)
                self.verify_graphs[vb] = gv

                for _ in range(2):
                    with torch.cuda.stream(capture_stream):
                        self._run_verify_bucket_forward(vb, use_sparse_indexer=True)
                capture_stream.synchronize()
                if self.exchange_group is not None:
                    dist.barrier(group=self.exchange_group)

                gv_sp = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gv_sp, pool=graph_pool, stream=capture_stream):
                    self._run_verify_bucket_forward(vb, use_sparse_indexer=True)
                capture_stream.synchronize()
                if self.exchange_group is not None:
                    dist.barrier(group=self.exchange_group)
                self.sparse_verify_graphs[vb] = gv_sp

        if self.dfly_drafter is not None:
            self.dfly_drafter.capture_graphs(graph_pool, capture_stream)

        # Warm up ragged varlen prefill Triton buckets (`M <= 32`, `32 < M <= 128`, `M > 128`)
        # and both 16B-aligned & 8B-offset `pos_ptr` specializations of `hy4_rope`
        # so `watched_sm120_triton_kernels` sees zero runtime recompilations:
        w_pos_warm = torch.zeros((4,), dtype=torch.int64, device=self.device)
        rope_head_set = {
            1,
            self.config.num_attention_heads // self.world_size,
            self.config.swa_num_attention_heads // self.world_size,
            self.config.index_n_heads,
        }
        for nh in sorted(rope_head_set):
            w_xr = torch.zeros(
                (2, nh, self.config.qk_rope_head_dim), dtype=torch.bfloat16, device=self.device
            )
            hy4_apply_interleaved_rope_inplace(
                w_xr, w_pos_warm[:2], self.indexed_inv_freq, num_valid_rows=2
            )
            hy4_apply_interleaved_rope_inplace(
                w_xr[:1], w_pos_warm[1:2], self.indexed_inv_freq, num_valid_rows=1
            )
        for warm_m in (16, 64, 160):
            if warm_m > self.max_step_tokens:
                continue
            w_tok = np.zeros((warm_m,), dtype=np.int32)
            w_pos = np.arange(warm_m, dtype=np.int32)
            w_slot = np.full((warm_m,), self.dummy_slot, dtype=np.int32)
            w_qsl = np.array([0, warm_m], dtype=np.int32)
            w_sr = np.array([warm_m - 1], dtype=np.int32)
            self.forward_prefill_varlen_batch(
                tok_np=w_tok,
                pos_np=w_pos,
                slot_np=w_slot,
                q_start_np=w_qsl,
                sample_rows_np=w_sr,
                num_seqs=1,
                num_sample=1,
            )

        self._reset_runtime_states()
        torch.cuda.synchronize(self.device)
        if self.exchange_group is not None:
            dist.barrier(group=self.exchange_group)

    def _copy_out_io_to_host(self, rows: int, parity: int) -> None:
        n = self.out_tokens_gpu.numel() + 2 * rows
        self.out_io_cpu[parity].view(-1)[:n].copy_(
            self.out_io_gpu.view(-1)[:n], non_blocking=True
        )

    def _apply_stochastic_sampling(
        self,
        plan: StepPlanView,
        count: int,
        parity: int,
        *,
        use_penalty: bool = False,
        use_logit_mask: bool = False,
        sample_slots_np: np.ndarray | None = None,
    ) -> None:
        _ = sample_slots_np, use_penalty
        np.copyto(self._sample_temp_np[parity][:count], plan.temperatures(count))
        np.copyto(self._sample_top_p_np[parity][:count], plan.top_p(count))
        np.copyto(self._sample_top_k_np[parity][:count], plan.top_k(count))
        np.copyto(self._sample_seed_np[parity][:count], plan.rng_seeds(count).view(np.int64))
        self.sample_temp_gpu[:count].copy_(self.sample_temp_cpu[parity, :count], non_blocking=True)
        self.sample_top_p_gpu[:count].copy_(self.sample_top_p_cpu[parity, :count], non_blocking=True)
        self.sample_top_k_gpu[:count].copy_(self.sample_top_k_cpu[parity, :count], non_blocking=True)
        self.sample_seed_gpu[:count].copy_(self.sample_seed_cpu[parity, :count], non_blocking=True)
        mask_flags_gpu: torch.Tensor | None = None
        mask_bits_gpu: torch.Tensor | None = None
        if use_logit_mask:
            mask_flags_gpu = torch.from_numpy(plan.logit_mask_row_flags(count).copy()).to(
                self.device, non_blocking=True
            )
            mask_bits_gpu = torch.from_numpy(
                plan.logit_mask_bits(count).view(np.int32).copy()
            ).to(self.device, non_blocking=True)
        sampled, sampled_lps, ru_toks, ru_lps = sample_tp8_logits(
            self.logits_local_buf[:count],
            temperatures=self.sample_temp_gpu[:count],
            top_p=self.sample_top_p_gpu[:count],
            top_k=self.sample_top_k_gpu[:count],
            rng_seeds=self.sample_seed_gpu[:count],
            tp_group=self.nccl_group,
            world_size=self.world_size,
            vocab_size=self.config.vocab_size,
            logit_mask_row_flags=mask_flags_gpu,
            logit_mask_bits=mask_bits_gpu,
            return_top2=True,
        )
        self.out_tokens_gpu[:count, 0].copy_(sampled)
        self.out_tokens_gpu[:count, 1].copy_(ru_toks)
        self.out_logprobs_gpu[:count, 0].copy_(sampled_lps.view(torch.int32))
        self.out_logprobs_gpu[:count, 1].copy_(ru_lps.view(torch.int32))

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    def launch(self, plan: StepPlanView, header: StepHeader) -> _Hy4LaunchedStep | None:
        num_seqs = header.num_seqs
        total_tokens = header.num_encoder_tokens
        num_sample = header.num_sample_rows
        if total_tokens == 0 or num_seqs == 0:
            return None
        parity = header.step_id & 1

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        seq_lens_np = plan.seq_lens(num_seqs)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)
        sample_rows_np = plan.sample_row_indices(num_sample)

        is_decode = (header.flags & STEP_FLAG_DECODE_ONLY) != 0
        is_sampling = (header.flags & STEP_FLAG_SAMPLING) != 0
        is_penalty = (header.flags & STEP_FLAG_PENALTY) != 0
        is_logit_mask = (header.flags & STEP_FLAG_LOGIT_MASK) != 0
        is_spec_step = header.is_dspark_verify != 0
        pt_end = max_slot_end * self.max_pages_per_seq
        np.copyto(self._page_table_np[parity][:max_slot_end], pt_np)

        self.start_events[parity].record()
        max_sl = int(seq_lens_np.max()) if num_seqs > 0 else 0
        engram_deferred = False
        # CUDA Graph eligibility depends ONLY on `is_decode` across ALL context lengths `<= max_model_len`,
        # NEVER on `is_sampling`, `is_logit_mask`, or a `2048` (`index_topk`) cliff!
        active_graphs = (
            self.decode_graphs if max_sl <= self.config.index_topk else self.sparse_decode_graphs
        )
        use_decode_graph = bool(
            is_decode
            and num_seqs <= self.max_graph_bucket
            and active_graphs
        )
        if use_decode_graph:
            bucket = select_decode_bucket(num_seqs, self.max_graph_bucket)
            db = self.max_graph_bucket
            io = self._dec_io_np[parity]
            io[0:num_seqs] = tok_np
            io[db : db + num_seqs] = pos_np
            io[2 * db : 2 * db + num_seqs] = slot_np
            io[3 * db : 3 * db + num_seqs] = seq_lens_np
            if bucket > num_seqs:
                io[num_seqs:bucket] = 0
                io[db + num_seqs : db + bucket] = 0
                io[2 * db + num_seqs : 2 * db + bucket] = self.dummy_slot
                io[3 * db + num_seqs : 3 * db + bucket] = 1
            io[self._dec_mode_offset] = 1 if (header.flags & STEP_FLAG_DEVICE_TOKENS) else 0
            io_end = self._dec_pt_offset + pt_end
            self.dec_io_gpu[:io_end].copy_(self.dec_io_cpu[parity, :io_end], non_blocking=True)
            active_graphs[bucket].replay()
            if is_sampling:
                self._apply_stochastic_sampling(
                    plan,
                    num_seqs,
                    parity,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=slot_np,
                )
                ext = get_qwen35_cuda_ext()
                stream_handle = torch.cuda.current_stream(self.device).cuda_stream
                ext.launch_decode_publish_tokens(
                    self.last_token_gpu,
                    self.dec_req_slot_ids_gpu,
                    self.out_tokens_gpu,
                    num_seqs,
                    self.max_seqs,
                    stream_handle,
                )
            if self.rank == 0 or is_spec_step:
                self._copy_out_io_to_host(num_seqs, parity)
        else:
            self.page_table_gpu[:max_slot_end].copy_(
                self.page_table_cpu[parity][:max_slot_end], non_blocking=True
            )
            if is_decode:
                self.dec_token_ids_gpu[:num_seqs].copy_(torch.from_numpy(tok_np.copy()).to(self.device))
                self.dec_positions_gpu[:num_seqs].copy_(torch.from_numpy(pos_np.copy()).to(self.device))
                self.dec_req_slot_ids_gpu[:num_seqs].copy_(torch.from_numpy(slot_np.copy()).to(self.device))
                self.dec_seq_lens_gpu[:num_seqs].copy_(torch.from_numpy(seq_lens_np.copy()).to(self.device))
                self.dec_mode_gpu[0] = 1 if (header.flags & STEP_FLAG_DEVICE_TOKENS) else 0
                self._run_decode_bucket_forward(
                    num_seqs,
                    use_sparse_indexer=(max_sl > self.config.index_topk),
                )
                if is_sampling:
                    self._apply_stochastic_sampling(
                        plan,
                        num_seqs,
                        parity,
                        use_penalty=is_penalty,
                        use_logit_mask=is_logit_mask,
                        sample_slots_np=slot_np,
                    )
                    ext = get_qwen35_cuda_ext()
                    stream_handle = torch.cuda.current_stream(self.device).cuda_stream
                    ext.launch_decode_publish_tokens(
                        self.last_token_gpu,
                        self.dec_req_slot_ids_gpu,
                        self.out_tokens_gpu,
                        num_seqs,
                        self.max_seqs,
                        stream_handle,
                    )
                if self.rank == 0 or is_spec_step:
                    self._copy_out_io_to_host(num_sample, parity)
            else:
                q_lens = q_start_np[1:] - q_start_np[:-1]
                width = self.num_spec_tokens + 1
                active_ver_graphs = (
                    self.verify_graphs
                    if max_sl <= self.config.index_topk
                    else self.sparse_verify_graphs
                )
                v_bucket = (
                    select_decode_bucket(num_seqs, self.verify_buckets[-1])
                    if (
                        is_spec_step
                        and self.verify_buckets
                        and active_ver_graphs
                        and num_seqs <= self.verify_buckets[-1]
                        and num_sample == total_tokens
                        and total_tokens == num_seqs * width
                        and bool(np.all(q_lens == width))
                    )
                    else 0
                )
                if v_bucket in active_ver_graphs:
                    engram_deferred = True
                    rows = v_bucket * width
                    np.copyto(self._ver_token_ids_np[parity][:total_tokens], tok_np)
                    np.copyto(self._ver_positions_np[parity][:total_tokens], pos_np)
                    np.copyto(self._ver_req_slot_ids_np[parity][:total_tokens], slot_np)
                    if rows > total_tokens:
                        self._ver_token_ids_np[parity][total_tokens:rows] = 0
                        self._ver_positions_np[parity][total_tokens:rows] = (
                            np.arange(rows - total_tokens, dtype=np.int32) % width
                        )
                        self._ver_req_slot_ids_np[parity][total_tokens:rows] = self.dummy_slot
                    self.ver_token_ids_gpu[:rows].copy_(
                        self.ver_token_ids_cpu[parity, :rows], non_blocking=True
                    )
                    self.ver_positions_gpu[:rows].copy_(
                        self.ver_positions_cpu[parity, :rows], non_blocking=True
                    )
                    self.ver_req_slot_ids_gpu[:rows].copy_(
                        self.ver_req_slot_ids_cpu[parity, :rows], non_blocking=True
                    )
                    active_ver_graphs[v_bucket].replay()
                    if is_sampling and num_sample > 0:
                        self._apply_stochastic_sampling(
                            plan,
                            num_sample,
                            parity,
                            use_penalty=is_penalty,
                            use_logit_mask=is_logit_mask,
                            sample_slots_np=slot_np,
                        )
                    self._copy_out_io_to_host(num_sample, parity)
                else:
                    engram_deferred = is_spec_step
                    sampled_slots = self.forward_prefill_varlen_batch(
                        tok_np=tok_np,
                        pos_np=pos_np,
                        slot_np=slot_np,
                        q_start_np=q_start_np,
                        sample_rows_np=sample_rows_np,
                        num_seqs=num_seqs,
                        num_sample=num_sample,
                        defer_engram_commit=is_spec_step,
                    )
                    if is_sampling and num_sample > 0:
                        self._apply_stochastic_sampling(
                            plan,
                            num_sample,
                            parity,
                            use_penalty=is_penalty,
                            use_logit_mask=is_logit_mask,
                        )
                        for sample_idx, req_slot in sampled_slots:
                            self.last_token_gpu[req_slot] = self.out_tokens_gpu[sample_idx, 0]
                    if (self.rank == 0 or is_spec_step) and num_sample > 0:
                        self._copy_out_io_to_host(num_sample, parity)

        self.end_events[parity].record()
        return _Hy4LaunchedStep(
            parity=parity,
            num_sample=num_sample,
            sample_rows_np=sample_rows_np,
            slot_np=slot_np,
            token_ids_np=tok_np,
            positions_np=pos_np,
            query_start_np=q_start_np,
            is_speculative=is_spec_step,
            engram_deferred=engram_deferred,
        )

    def _commit_verified_engram_history(
        self, verified: list[VerifiedSequence], step: _Hy4LaunchedStep
    ) -> None:
        if not verified:
            return
        n_v = len(verified)
        ls_np = self.ver_last_slots_cpu[:n_v].numpy()
        lt_np = self.ver_last_toks_cpu[:n_v].numpy()
        c_np = self.engram_commit_cpu.numpy()
        n_c = 0
        for i, seq in enumerate(verified):
            ls_np[i] = seq.req_slot
            lt_np[i] = int(seq.accepted_tokens[-1])
            if not step.engram_deferred or not seq.rows:
                continue
            lo = int(step.query_start_np[seq.batch_index])
            if int(seq.rows[0]) != lo:
                continue
            m_acc = len(seq.accepted_tokens)
            if m_acc <= 0:
                continue
            c_np[n_c, 0] = seq.req_slot
            c_np[n_c, 1] = 1 if m_acc >= 2 else 0
            c_np[n_c, 2] = int(step.token_ids_np[lo + m_acc - 1])
            c_np[n_c, 3] = int(step.token_ids_np[lo + m_acc - 2]) if m_acc >= 2 else 0
            n_c += 1

        self.ver_last_slots_gpu[:n_v].copy_(self.ver_last_slots_cpu[:n_v], non_blocking=True)
        self.ver_last_toks_gpu[:n_v].copy_(self.ver_last_toks_cpu[:n_v], non_blocking=True)
        self.last_token_gpu[self.ver_last_slots_gpu[:n_v]] = self.ver_last_toks_gpu[:n_v]

        if n_c > 0:
            self.engram_commit_gpu[:n_c].copy_(self.engram_commit_cpu[:n_c], non_blocking=True)
            cg = self.engram_commit_gpu[:n_c]
            slots_t = cg[:, 0]
            ge2_t = cg[:, 1].bool()
            last1_t = cg[:, 2]
            last2_t = torch.where(ge2_t, cg[:, 3], self.slot_prev_tokens[slots_t, 0])
            self.slot_prev_tokens[slots_t] = torch.stack((last1_t, last2_t), dim=-1)

    def _speculative_results(self, step: _Hy4LaunchedStep) -> list[SeqResult]:
        sampled = self.out_io_cpu[step.parity, :, : step.num_sample].numpy()
        verified = verify_batch(
            predictions=sampled[0, :, 0],
            logprob_bits=sampled[1, :, 0],
            token_ids=step.token_ids_np,
            sample_rows=step.sample_rows_np,
            query_start_loc=step.query_start_np,
            req_slot_ids=step.slot_np,
        )
        self._commit_verified_engram_history(verified, step)
        drafts: dict[int, list[int]] = {}
        if self.dfly_drafter is not None and verified:
            max_anchor = max(
                int(step.positions_np[int(step.query_start_np[v.batch_index])])
                + len(v.accepted_tokens)
                for v in verified
            )
            batch_cap = (
                self.dfly_max_sparse_batch
                if max_anchor >= self.config.index_topk
                else self.dfly_max_dense_batch
            )
            if len(verified) <= batch_cap:
                drafts = self.dfly_drafter.draft(
                    verified,
                    positions=step.positions_np,
                    target_hidden=self._last_final_normed_ref,
                )
        return seq_results(verified, drafts) if self.rank == 0 else []

    def finish(self, step: _Hy4LaunchedStep | None) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        parity = step.parity
        num_sample = step.num_sample
        sample_rows_np = step.sample_rows_np
        slot_np = step.slot_np
        self.end_events[parity].synchronize()
        outputs: list[SeqResult] = []
        if step.is_speculative:
            outputs = self._speculative_results(step)
            self.end_events[parity].record()
            self.end_events[parity].synchronize()
        elif self.rank == 0 and num_sample > 0:
            toks_out = self.out_io_cpu[parity, 0, :num_sample].tolist()
            lps_out = self.out_io_cpu[parity, 1, :num_sample].tolist()
            for i in range(num_sample):
                row_idx = int(sample_rows_np[i])
                req_slot = int(slot_np[row_idx])
                outputs.append(
                    SeqResult(
                        req_slot=req_slot,
                        accepted_token=int(toks_out[i][0]),
                        accepted_logprob_bits=int(lps_out[i][0]) & 0xFFFF_FFFF,
                        runner_up_token=int(toks_out[i][1]),
                        runner_up_logprob_bits=int(lps_out[i][1]) & 0xFFFF_FFFF,
                    )
                )
        gpu_exec_us = max(
            1, int(self.start_events[parity].elapsed_time(self.end_events[parity]) * 1000.0)
        )
        return outputs, gpu_exec_us

    def signal_abort(self) -> None:
        if self.argmax_channel is not None:
            self.argmax_channel.signal_abort()
        if self.communicator is not None:
            self.communicator.signal_abort()

    def close(self, *, abort: bool = False) -> None:
        if abort:
            self.signal_abort()
        elif self.exec_auditor.enabled:
            self.exec_auditor.set_captured_buckets(sorted(self.decode_graphs.keys()))
            self.exec_auditor.flush_json()
        if self.dfly_drafter is not None:
            self.dfly_drafter.close()
        self.decode_graphs.clear()
        self.sparse_decode_graphs.clear()
        self.verify_graphs.clear()
        self.sparse_verify_graphs.clear()
        if self.argmax_channel is not None:
            self.argmax_channel.close(abort=abort)
            self.argmax_channel = None
        if self.communicator is not None:
            self.communicator.close(abort=abort)
            self.communicator = None
        self.nccl_group = None
        if not abort and dist.is_initialized():
            dist.destroy_process_group()
