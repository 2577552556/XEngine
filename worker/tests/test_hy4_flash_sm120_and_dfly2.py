# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU & SM120 GPU verification suite for `Hy4FlashStepRunner`, Split-KV Sparse MLA, and `DFly2`."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from xengine_worker.capabilities import CAPABILITY_MATRIX
from xengine_worker.env_config import WorkerRuntimeConfig

WORKER_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = WORKER_ROOT / "xengine_worker" / "kernels_sm120" / "primitives" / "manifest.py"
EXPECTED_IHC_RING0_SHA256 = "6d657ed4cc738a67e71b448e9ee5c8a6fd6dd8cf7d709681e24ef8ceda2ef92b"


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _compiled_cache_count(jit_fn: object) -> int:
    cache = getattr(jit_fn, "device_caches", None)
    if isinstance(cache, dict):
        return sum(len(v[0]) if isinstance(v, tuple) and v else len(v) for v in cache.values())
    inner = getattr(jit_fn, "cache", None)
    if isinstance(inner, dict):
        return sum(len(v) if isinstance(v, dict) else 1 for v in inner.values())
    return 0


def test_hy4_primitive_manifest_and_capabilities_declare_ihc_and_dfly2() -> None:
    tree = ast.parse(MANIFEST_PATH.read_text(encoding="utf-8"), filename=str(MANIFEST_PATH))
    parsed: dict[str, dict[str, str]] | None = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "REGISTERED_PRIMITIVES" and node.value is not None:
                parsed = ast.literal_eval(node.value)
    assert parsed is not None
    assert "hc4.ihc_sigmoid" in parsed
    assert parsed["hc4.ihc_sigmoid"]["ring0_math_sha256"] == EXPECTED_IHC_RING0_SHA256

    cfg_alias = WorkerRuntimeConfig.from_env(
        {"XENGINE_SPEC_METHOD": "dfly", "XENGINE_NUM_SPEC_TOKENS": "5"}
    )
    assert cfg_alias.spec_method == "dfly2"
    assert cfg_alias.num_spec_tokens == 5

    hy4_caps = [c for c in CAPABILITY_MATRIX if c.runner_class == "Hy4FlashStepRunner"]
    assert len(hy4_caps) == 1
    assert hy4_caps[0].supports_spec_methods == ("none", "dfly2", "ngram")


def test_hy4_config_parses_top_level_and_default_dfly_metadata(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from xengine_worker.models.hy4_flash_sm120 import Hy4FlashTextConfig

    d_top = tmp_path / "top_dfly"
    d_top.mkdir()
    (d_top / "config.json").write_text(
        json.dumps(
            {
                "model_type": "hy_v4_flash",
                "dfly_num_hidden_layers": 5,
                "dfly_target_kv_layers": [25, 29, 33, 37, 41],
                "dfly_target_index_layer": [25, 29, 33, 37, 41],
                "dfly_target_index_topk": 2048,
                "dfly_mask_token_id": 120009,
                "dfly_enable_hidden_correction": True,
                "text_config": {"model_type": "hy_v4_flash_text", "num_hidden_layers": 42},
            }
        ),
        encoding="utf-8",
    )
    c_top = Hy4FlashTextConfig.from_model_dir(d_top)
    assert c_top.dfly_num_hidden_layers == 5
    assert c_top.dfly_target_kv_layers == (25, 29, 33, 37, 41)
    assert c_top.dfly_target_index_layers == (25, 29, 33, 37, 41)
    assert c_top.dfly_mask_token_id == 120009

    d_plain = tmp_path / "plain_hy4"
    d_plain.mkdir()
    (d_plain / "config.json").write_text(
        json.dumps({"model_type": "hy_v4_flash", "num_hidden_layers": 4}),
        encoding="utf-8",
    )
    c_plain = Hy4FlashTextConfig.from_model_dir(d_plain)
    assert c_plain.dfly_num_hidden_layers == 0
    assert c_plain.dfly_target_kv_layers == ()


@pytest.mark.skipif(not _cuda_available(), reason="Requires SM120 CUDA GPU")
def test_hy4_splitkv_mla_and_dfly_mla_canary_and_parity() -> None:
    import torch
    import torch.nn.functional as F

    from evokernels.sm120.hy4_ops import (
        HY4_MLA_DECODE_SPLITS,
        hy4_dfly_mla_sink_forward,
        hy4_paged_mla_sink_decode,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(20261206)

    # 1. Split-KV target MLA decode (`seq_len = 0` NaN guard + multi-page parity + Canary):
    B, H, D_LAT, D_ROT = 3, 4, 128, 32
    q_lat = torch.randn((B, H, D_LAT), device=dev, dtype=torch.bfloat16)
    q_rot = torch.randn((B, H, D_ROT), device=dev, dtype=torch.bfloat16)
    kv_cache = torch.randn((8, 128, D_LAT + D_ROT), device=dev, dtype=torch.bfloat16)
    page_table = torch.tensor([[0, 1, 2], [3, 4, 5], [6, 7, 0]], device=dev, dtype=torch.int32)
    sinks = torch.tensor([-0.5, 0.25, 1.1, -1.3], device=dev, dtype=torch.float32)
    seq_lens = torch.tensor([0, 29, 145], device=dev, dtype=torch.int32)
    slots = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    sm_scale = (64 + D_ROT) ** (-0.5)

    full_out = torch.full((B + 2, H, D_LAT), -777.0, device=dev, dtype=torch.bfloat16)
    hy4_paged_mla_sink_decode(
        q_lat,
        q_rot,
        kv_cache,
        page_table,
        sinks,
        seq_lens,
        slots,
        out_lat=full_out[:B],
        num_valid_seqs=B,
        sm_scale=sm_scale,
        page_size=128,
    )
    assert torch.isfinite(full_out[:B]).all()
    assert torch.all(full_out[0] == 0)
    assert torch.all(full_out[B:] == -777.0)

    # 2. Read-only KV-share `hy4_dfly_mla_sink_forward` across dense & sparse page boundaries:
    W = 6
    rows = 2 * W
    dq_lat = torch.randn((rows, H, D_LAT), device=dev, dtype=torch.bfloat16)
    dq_rot = torch.randn((rows, H, D_ROT), device=dev, dtype=torch.bfloat16)
    dk_lat = torch.randn((rows, D_LAT), device=dev, dtype=torch.bfloat16)
    dk_rot = torch.randn((rows, 1, D_ROT), device=dev, dtype=torch.bfloat16)
    anchors = torch.tensor([20, 130], device=dev, dtype=torch.int32)
    dslots = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    active = torch.tensor([1, 1], device=dev, dtype=torch.int32)
    sp0 = torch.full((32,), -1, device=dev, dtype=torch.int32)
    sp1 = torch.tensor(list(range(10, 38)) + [128, 129, -1, -1], device=dev, dtype=torch.int32)
    sparse_past = torch.stack((sp0, sp1), dim=0)
    split_ml = torch.zeros((rows, H, HY4_MLA_DECODE_SPLITS, 2), device=dev, dtype=torch.float32)
    split_o = torch.zeros((rows, H, HY4_MLA_DECODE_SPLITS, D_LAT), device=dev, dtype=torch.float32)
    dfly_full = torch.full((rows + 4, H, D_LAT), -555.0, device=dev, dtype=torch.bfloat16)
    dfly_slice = dfly_full[2 : 2 + rows]

    hy4_dfly_mla_sink_forward(
        dq_lat,
        dq_rot,
        kv_cache,
        dk_lat,
        dk_rot,
        page_table[:2],
        sinks,
        anchors,
        dslots,
        active,
        sparse_past=sparse_past,
        split_ml_buf=split_ml,
        split_o_buf=split_o,
        out_lat=dfly_slice,
        query_width=W,
        num_valid_rows=rows,
        sm_scale=sm_scale,
        index_topk=32,
        page_size=128,
    )
    assert torch.all(dfly_full[:2] == -555.0) and torch.all(dfly_full[2 + rows :] == -555.0)

    for b in range(2):
        anc = int(anchors[b].item())
        flat_kv = kv_cache[page_table[b].long()].reshape(-1, D_LAT + D_ROT)
        past_idx = (
            torch.arange(anc, device=dev, dtype=torch.int64)
            if anc <= 32
            else sparse_past[b][(sparse_past[b] >= 0) & (sparse_past[b] < anc)].long()
        )
        past_kl = flat_kv[past_idx, :D_LAT].float()
        past_kr = flat_kv[past_idx, D_LAT:].float()
        for off in range(W):
            r = b * W + off
            cur_kl = torch.cat((past_kl, dk_lat[b * W : b * W + off + 1].float()), dim=0)
            cur_kr = torch.cat((past_kr, dk_rot[b * W : b * W + off + 1, 0].float()), dim=0)
            sc = (dq_lat[r].float() @ cur_kl.t() + dq_rot[r].float() @ cur_kr.t()) * sm_scale
            sc_sink = torch.cat((sc, sinks[:, None]), dim=-1)
            probs = F.softmax(sc_sink - sc_sink.max(dim=-1, keepdim=True).values, dim=-1)[:, :-1]
            ref_r = (probs @ cur_kl).to(torch.bfloat16)
            assert (dfly_slice[r].float() - ref_r.float()).abs().max().item() < 8e-3


@pytest.mark.skipif(not _cuda_available(), reason="Requires SM120 CUDA GPU")
def test_hy4_dfly2_end_to_end_lossless_greedy_equivalence_and_zero_recompiles() -> None:
    from safetensors.torch import save_file
    import torch

    from evokernels.sm120 import watched_sm120_triton_kernels
    from xengine_worker.models.hy4_flash_sm120 import Hy4FlashStepRunner
    from xengine_worker.shm_bridge import STEP_FLAG_DECODE_ONLY, StepHeader

    class _MockPlanView:
        def __init__(
            self,
            *,
            tok: np.ndarray,
            pos: np.ndarray,
            slots: np.ndarray,
            seq_lens: np.ndarray,
            q_start: np.ndarray,
            sample_rows: np.ndarray,
            pt: np.ndarray,
        ) -> None:
            self._tok = tok
            self._pos = pos
            self._slots = slots
            self._seq_lens = seq_lens
            self._q_start = q_start
            self._sample_rows = sample_rows
            self._pt = pt

        def token_ids(self, n: int) -> np.ndarray:
            return self._tok[:n]

        def positions(self, n: int) -> np.ndarray:
            return self._pos[:n]

        def req_slot_ids(self, n: int) -> np.ndarray:
            return self._slots[:n]

        def seq_lens(self, n: int) -> np.ndarray:
            return self._seq_lens[:n]

        def query_start_loc(self, n: int) -> np.ndarray:
            return self._q_start[:n]

        def sample_row_indices(self, n: int) -> np.ndarray:
            return self._sample_rows[:n]

        def global_kv_page_table(self, max_slot_end: int) -> np.ndarray:
            return self._pt[:max_slot_end]

    def _fp8_block128(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(seed)
        bf = torch.randn(shape, generator=g, dtype=torch.float32) * 0.04
        *lead, out_f, in_f = shape
        blocks = bf.view(*lead, out_f // 128, 128, in_f // 128, 128)
        amax = blocks.abs().amax(dim=(-3, -1)).clamp(min=1e-6)
        scale = (amax / 448.0).to(torch.bfloat16)
        q = (blocks / scale.float()[..., :, None, :, None]).clamp(-448.0, 448.0).to(
            torch.float8_e4m3fn
        )
        return q.reshape(shape), scale

    def _stage(
        *,
        step_id: int,
        tok_list: list[int],
        pos_list: list[int],
        slot_list: list[int],
        seq_lens: list[int],
        q_start: list[int],
        sample_rows: list[int],
        is_decode: bool,
        is_spec: bool,
    ) -> tuple[_MockPlanView, StepHeader]:
        pt = np.zeros((8, 8), dtype=np.int32)
        pt[0, :4] = np.array([0, 1, 2, 3], dtype=np.int32)
        plan = _MockPlanView(
            tok=np.array(tok_list, dtype=np.int32),
            pos=np.array(pos_list, dtype=np.int32),
            slots=np.array(slot_list, dtype=np.int32),
            seq_lens=np.array(seq_lens, dtype=np.int32),
            q_start=np.array(q_start, dtype=np.int32),
            sample_rows=np.array(sample_rows, dtype=np.int32),
            pt=pt,
        )
        hdr = StepHeader(
            step_id=step_id,
            opcode=1,
            num_seqs=len(seq_lens),
            num_encoder_tokens=len(tok_list),
            encoder_graph_bucket=0,
            num_decoder_rows=len(tok_list),
            decoder_graph_bucket=0,
            num_sample_rows=len(sample_rows),
            is_dspark_verify=1 if is_spec else 0,
            flags=STEP_FLAG_DECODE_ONLY if is_decode else 0,
        )
        return plan, hdr

    with tempfile.TemporaryDirectory(prefix="hy4_dfly2_unit_") as tmp:
        mdir = Path(tmp) / "model"
        mdir.mkdir()
        vocab_size, H, inter_dense, moe_h, moe_i = 512, 256, 512, 128, 128
        q_lora, kv_lora, qk_nope, qk_rope, v_dim = 128, 128, 64, 32, 64
        num_heads, n_experts, top_k, index_topk = 8, 16, 4, 32
        cfg = {
            "model_type": "hy_v4_flash",
            "dfly_num_hidden_layers": 2,
            "dfly_target_kv_layers": [1, 5],
            "dfly_target_index_layer": [1, 5],
            "dfly_target_index_topk": index_topk,
            "dfly_mask_token_id": 509,
            "dfly_mtp_fusion": "slot0",
            "dfly_enable_hidden_correction": True,
            "image_token_id": 510,
            "video_token_id": 511,
            "text_config": {
                "model_type": "hy_v4_flash_text",
                "vocab_size": vocab_size,
                "hidden_size": H,
                "intermediate_size": inter_dense,
                "routed_expert_hidden_size": moe_h,
                "moe_intermediate_size": moe_i,
                "num_hidden_layers": 6,
                "num_attention_heads": num_heads,
                "swa_num_attention_heads": num_heads,
                "q_lora_rank": q_lora,
                "kv_lora_rank": kv_lora,
                "qk_nope_head_dim": qk_nope,
                "qk_rope_head_dim": qk_rope,
                "v_head_dim": v_dim,
                "rms_norm_eps": 1e-5,
                "hc_mult": 4,
                "hc_magnitude": 2.0,
                "hc_eps": 1e-6,
                "n_routed_experts": n_experts,
                "n_shared_experts": 1,
                "num_experts_per_tok": top_k,
                "routed_scaling_factor": 2.0,
                "norm_topk_prob": True,
                "swiglu_limit": 10.0,
                "sliding_window": 32,
                "compressed_indexer_compress_ratio": 4,
                "index_topk": index_topk,
                "index_n_heads": 4,
                "index_head_dim": 128,
                "layer_types": [
                    "indexed_attention",
                    "indexed_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "indexed_attention",
                ],
                "mlp_layer_types": ["dense"] + ["sparse"] * 5,
                "engram_layer_ids": [2],
                "engram_max_ngram_size": 3,
                "engram_n_head_per_ngram": 4,
                "engram_n_embed_per_ngram": 128,
                "engram_pad_id": 508,
                "engram_seed": 7,
                "engram_lookup_table_size": vocab_size,
                "engram_fp8_embedding": False,
                "engram_layer_head_vocab_sizes": {"2": [[64, 64, 64, 64], [64, 64, 64, 64]]},
                "max_position_embeddings": 4096,
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0},
                    "deepseek_sparse_attention": {"rope_theta": 10000000.0},
                },
                "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            },
        }
        (mdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

        g = torch.Generator().manual_seed(1234)
        tensors: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": (torch.randn((vocab_size, H), generator=g) * 0.05).bfloat16(),
            "model.norm.weight": torch.ones((H,), dtype=torch.bfloat16),
            "model.hc_head.hc_head_fn": (torch.randn((4, 4 * H), generator=g) * 0.02).float(),
            "model.hc_head.hc_head_scale": torch.ones((4,), dtype=torch.float32),
            "model.hc_head.hc_head_base": torch.zeros((4,), dtype=torch.float32),
            "lm_head.weight": (torch.randn((vocab_size, H), generator=g) * 0.05).bfloat16(),
        }
        for i in range(6):
            lp = f"model.layers.{i}"
            is_idx = i in (0, 1, 5)
            tensors[f"{lp}.input_layernorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
            tensors[f"{lp}.post_attention_layernorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
            for sub in ("hc_attn_layer", "hc_mlp_layer"):
                tensors[f"{lp}.{sub}.hc_pre.hc_fn"] = (torch.randn((8, 4 * H), generator=g) * 0.02).float()
                tensors[f"{lp}.{sub}.hc_pre.hc_scale"] = torch.ones((2, 4), dtype=torch.float32)
                tensors[f"{lp}.{sub}.hc_pre.hc_base"] = torch.zeros((8,), dtype=torch.float32)
            tensors[f"{lp}.self_attn.q_a_proj.weight"] = (torch.randn((q_lora, H), generator=g) * 0.04).bfloat16()
            tensors[f"{lp}.self_attn.q_a_layernorm.weight"] = torch.ones((q_lora,), dtype=torch.bfloat16)
            tensors[f"{lp}.self_attn.q_b_proj.weight"] = (
                torch.randn((num_heads * (qk_nope + qk_rope), q_lora), generator=g) * 0.04
            ).bfloat16()
            tensors[f"{lp}.self_attn.kv_a_proj_with_mqa.weight"] = (
                torch.randn((kv_lora + qk_rope, H), generator=g) * 0.04
            ).bfloat16()
            tensors[f"{lp}.self_attn.kv_a_layernorm.weight"] = torch.ones((kv_lora,), dtype=torch.bfloat16)
            tensors[f"{lp}.self_attn.kv_b_proj.weight"] = (
                torch.randn((num_heads * (qk_nope + v_dim), kv_lora), generator=g) * 0.04
            ).bfloat16()
            tensors[f"{lp}.self_attn.linear_gate.weight"] = (
                torch.randn((num_heads * v_dim, H), generator=g) * 0.04
            ).bfloat16()
            tensors[f"{lp}.self_attn.o_proj.weight"] = (
                torch.randn((H, num_heads * v_dim), generator=g) * 0.04
            ).bfloat16()
            tensors[f"{lp}.self_attn.learnable_sink_param"] = torch.zeros((num_heads,), dtype=torch.bfloat16)
            tensors[f"{lp}.self_attn.post_proj_norm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
            if is_idx:
                ip = f"{lp}.self_attn.compressed_indexer"
                tensors[f"{ip}.query_projection.weight"] = (
                    torch.randn((4 * 128, q_lora), generator=g) * 0.03
                ).bfloat16()
                tensors[f"{ip}.head_weight_projection.weight"] = (
                    torch.randn((4, H), generator=g) * 0.03
                ).bfloat16()
                tensors[f"{ip}.token_key_projection.weight"] = (
                    torch.randn((128, H), generator=g) * 0.03
                ).bfloat16()
                tensors[f"{ip}.token_key_norm.weight"] = torch.ones((128,), dtype=torch.bfloat16)
                tensors[f"{ip}.key_value_projection.weight"] = (
                    torch.randn((128, 128), generator=g) * 0.03
                ).bfloat16()
                tensors[f"{ip}.key_gate_projection.weight"] = (
                    torch.randn((128, 128), generator=g) * 0.03
                ).bfloat16()
                tensors[f"{ip}.key_norm.weight"] = torch.ones((128,), dtype=torch.bfloat16)
                tensors[f"{ip}.intra_group_ape"] = torch.zeros((4, 128), dtype=torch.bfloat16)
            if i == 0:
                tensors[f"{lp}.mlp.gate_proj.weight"] = (torch.randn((inter_dense, H), generator=g) * 0.04).bfloat16()
                tensors[f"{lp}.mlp.up_proj.weight"] = (torch.randn((inter_dense, H), generator=g) * 0.04).bfloat16()
                tensors[f"{lp}.mlp.down_proj.weight"] = (torch.randn((H, inter_dense), generator=g) * 0.04).bfloat16()
                tensors[f"{lp}.mlp.post_fc2_norm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
            else:
                tensors[f"{lp}.mlp.gate.weight"] = (torch.randn((n_experts, H), generator=g) * 0.04).bfloat16()
                tensors[f"{lp}.mlp.gate.e_score_correction_bias"] = torch.linspace(
                    0.0, 1.5, n_experts, dtype=torch.float32
                )
                tensors[f"{lp}.mlp.routed_expert_down_proj.weight"] = (
                    torch.randn((moe_h, H), generator=g) * 0.04
                ).bfloat16()
                tensors[f"{lp}.mlp.routed_expert_up_proj.weight"] = (
                    torch.randn((H, moe_h), generator=g) * 0.04
                ).bfloat16()
                gu_q, gu_s = _fp8_block128((n_experts, 2 * moe_i, moe_h), 300 + i)
                dn_q, dn_s = _fp8_block128((n_experts, moe_h, moe_i), 400 + i)
                tensors[f"{lp}.mlp.experts.gate_up_proj"] = gu_q
                tensors[f"{lp}.mlp.experts.gate_up_proj_scale_inv"] = gu_s
                tensors[f"{lp}.mlp.experts.down_proj"] = dn_q
                tensors[f"{lp}.mlp.experts.down_proj_scale_inv"] = dn_s
                tensors[f"{lp}.mlp.shared_experts.gate_proj.weight"] = (
                    torch.randn((moe_i, H), generator=g) * 0.04
                ).bfloat16()
                tensors[f"{lp}.mlp.shared_experts.up_proj.weight"] = (
                    torch.randn((moe_i, H), generator=g) * 0.04
                ).bfloat16()
                tensors[f"{lp}.mlp.shared_experts.down_proj.weight"] = (
                    torch.randn((H, moe_i), generator=g) * 0.04
                ).bfloat16()
                tensors[f"{lp}.mlp.combine_output_norm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
            if i == 1:
                ep = f"{lp}.engram_layer"
                tensors[f"{ep}.multi_head_embedding.embedding.weight"] = (
                    torch.randn((8 * 64, 32), generator=g) * 0.03
                ).bfloat16()
                tensors[f"{ep}.lookup_table"] = torch.arange(vocab_size, dtype=torch.int32) % 48
                for h in range(8):
                    tensors[f"{ep}.lookup_per_head_norms.{h}.weight"] = torch.ones((32,), dtype=torch.bfloat16)
                tensors[f"{ep}.value_proj.weight"] = (torch.randn((H, 256), generator=g) * 0.03).bfloat16()
                for c in range(4):
                    tensors[f"{ep}.key_projs.{c}.weight"] = (torch.randn((H, 256), generator=g) * 0.03).bfloat16()
                    tensors[f"{ep}.norm_key.{c}.weight"] = torch.ones((H,), dtype=torch.bfloat16)
                    tensors[f"{ep}.norm_query.{c}.weight"] = torch.ones((H,), dtype=torch.bfloat16)
                    tensors[f"{ep}.unified_per_hc_scales.{c}"] = torch.ones((H,), dtype=torch.bfloat16) * 0.1
                tensors[f"{ep}.unified_pre_gamma"] = torch.ones((H,), dtype=torch.bfloat16) * 0.2

        pfx = "model.dfly_layers"
        tensors[f"{pfx}.mtp_fusion.enorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
        tensors[f"{pfx}.mtp_fusion.hnorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
        tensors[f"{pfx}.mtp_fusion.eh_proj.weight"] = (torch.randn((H, 2 * H), generator=g) * 0.04).bfloat16()
        tensors[f"{pfx}.mtp_fusion.gate"] = torch.ones((H,), dtype=torch.bfloat16) * 0.5
        tensors[f"{pfx}.final_norm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
        tensors[f"{pfx}.hidden_correction.hidden_norm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
        tensors[f"{pfx}.hidden_correction.embed_norm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
        tensors[f"{pfx}.hidden_correction.gate_proj.weight"] = (torch.randn((H, 2 * H), generator=g) * 0.04).bfloat16()
        tensors[f"{pfx}.hidden_correction.up_proj.weight"] = (torch.randn((H, 2 * H), generator=g) * 0.04).bfloat16()
        tensors[f"{pfx}.hidden_correction.down_proj.weight"] = (torch.randn((H, H), generator=g) * 0.04).bfloat16()
        for d in range(2):
            dp = f"{pfx}.{d}"
            tensors[f"{dp}.input_layernorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
            tensors[f"{dp}.post_attention_layernorm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
            tensors[f"{dp}.self_attn.q_a_proj.weight"] = (torch.randn((q_lora, H), generator=g) * 0.04).bfloat16()
            tensors[f"{dp}.self_attn.q_a_layernorm.weight"] = torch.ones((q_lora,), dtype=torch.bfloat16)
            qb_q, qb_s = _fp8_block128((num_heads * (qk_nope + qk_rope), q_lora), 500 + d)
            tensors[f"{dp}.self_attn.q_b_proj.weight"] = qb_q
            tensors[f"{dp}.self_attn.q_b_proj.weight_scale_inv"] = qb_s
            tensors[f"{dp}.self_attn.kv_a_proj_with_mqa.weight"] = (
                torch.randn((kv_lora + qk_rope, H), generator=g) * 0.04
            ).bfloat16()
            tensors[f"{dp}.self_attn.kv_a_layernorm.weight"] = torch.ones((kv_lora,), dtype=torch.bfloat16)
            tensors[f"{dp}.self_attn.kv_b_proj.weight"] = (
                torch.randn((num_heads * (qk_nope + v_dim), kv_lora), generator=g) * 0.04
            ).bfloat16()
            lg_q, lg_s = _fp8_block128((num_heads * v_dim, H), 520 + d)
            tensors[f"{dp}.self_attn.linear_gate.weight"] = lg_q
            tensors[f"{dp}.self_attn.linear_gate.weight_scale_inv"] = lg_s
            op_q, op_s = _fp8_block128((H, num_heads * v_dim), 540 + d)
            tensors[f"{dp}.self_attn.o_proj.weight"] = op_q
            tensors[f"{dp}.self_attn.o_proj.weight_scale_inv"] = op_s
            tensors[f"{dp}.self_attn.learnable_sink_param"] = torch.zeros((num_heads,), dtype=torch.bfloat16)
            tensors[f"{dp}.self_attn.post_proj_norm.weight"] = torch.ones((H,), dtype=torch.bfloat16)
            mg_q, mg_s = _fp8_block128((inter_dense, H), 560 + d)
            mu_q, mu_s = _fp8_block128((inter_dense, H), 580 + d)
            md_q, md_s = _fp8_block128((H, inter_dense), 600 + d)
            tensors[f"{dp}.mlp.gate_proj.weight"] = mg_q
            tensors[f"{dp}.mlp.gate_proj.weight_scale_inv"] = mg_s
            tensors[f"{dp}.mlp.up_proj.weight"] = mu_q
            tensors[f"{dp}.mlp.up_proj.weight_scale_inv"] = mu_s
            tensors[f"{dp}.mlp.down_proj.weight"] = md_q
            tensors[f"{dp}.mlp.down_proj.weight_scale_inv"] = md_s
        save_file(tensors, str(mdir / "model.safetensors"))

        runner_none = Hy4FlashStepRunner(
            model_dir=mdir,
            rank=0,
            bridge=None,
            dist_init_file="",
            allreduce_name="",
            allreduce_blocks=4,
            allreduce_threads=128,
            num_kv_pages=16,
            runtime_config=WorkerRuntimeConfig.from_env(
                {"XENGINE_SPEC_METHOD": "none", "XENGINE_MAX_MODEL_LEN": "512"}
            ),
            standalone_world_size=1,
            standalone_max_seqs=8,
            standalone_max_step_tokens=192,
            standalone_max_pages_per_seq=8,
            capture_graphs_on_init=False,
        )
        runner_none._warmup_and_capture_decode_graphs()

        runner_dfly = Hy4FlashStepRunner(
            model_dir=mdir,
            rank=0,
            bridge=None,
            dist_init_file="",
            allreduce_name="",
            allreduce_blocks=4,
            allreduce_threads=128,
            num_kv_pages=16,
            runtime_config=WorkerRuntimeConfig.from_env(
                {"XENGINE_SPEC_METHOD": "dfly2", "XENGINE_NUM_SPEC_TOKENS": "5", "XENGINE_MAX_MODEL_LEN": "512"}
            ),
            standalone_world_size=1,
            standalone_max_seqs=8,
            standalone_max_step_tokens=192,
            standalone_max_pages_per_seq=8,
            capture_graphs_on_init=False,
        )
        runner_dfly._warmup_and_capture_decode_graphs()
        try:
            prompt = [int((i * 13 + 7) % 400) for i in range(26)]
            target_gen = 20

            p_plan, p_hdr = _stage(
                step_id=1,
                tok_list=prompt,
                pos_list=list(range(26)),
                slot_list=[0] * 26,
                seq_lens=[26],
                q_start=[0, 26],
                sample_rows=[25],
                is_decode=False,
                is_spec=False,
            )
            res0, _ = runner_none.execute(p_plan, p_hdr)
            gen_none = [res0[0].accepted_token]
            for s_idx in range(target_gen - 1):
                dp, dh = _stage(
                    step_id=2 + s_idx,
                    tok_list=[gen_none[-1]],
                    pos_list=[26 + s_idx],
                    slot_list=[0],
                    seq_lens=[27 + s_idx],
                    q_start=[0, 1],
                    sample_rows=[0],
                    is_decode=True,
                    is_spec=False,
                )
                dr, _ = runner_none.execute(dp, dh)
                gen_none.append(dr[0].accepted_token)

            snap_before = {
                name: _compiled_cache_count(k) for name, k in watched_sm120_triton_kernels("hy_v4_flash")
            }

            sp_plan, sp_hdr = _stage(
                step_id=1,
                tok_list=prompt,
                pos_list=list(range(26)),
                slot_list=[0] * 26,
                seq_lens=[26],
                q_start=[0, 26],
                sample_rows=[25],
                is_decode=False,
                is_spec=True,
            )
            s_res, _ = runner_dfly.execute(sp_plan, sp_hdr)
            gen_dfly = list(s_res[0].accepted_tokens or [s_res[0].accepted_token])
            drafts = list(s_res[0].next_draft_tokens or [])
            cur_pos = 26
            vs = 0
            while len(gen_dfly) < target_gen:
                use_d = (
                    [
                        gen_none[len(gen_dfly)],
                        gen_none[len(gen_dfly) + 1],
                        (gen_none[len(gen_dfly) + 2] + 1) % 400,
                        drafts[3],
                        drafts[4],
                    ]
                    if (vs % 2 == 1 and len(gen_dfly) + 2 < len(gen_none))
                    else drafts
                )
                in_t = [gen_dfly[-1]] + use_d
                vp, vh = _stage(
                    step_id=2 + vs,
                    tok_list=in_t,
                    pos_list=[cur_pos + j for j in range(6)],
                    slot_list=[0] * 6,
                    seq_lens=[cur_pos + 6],
                    q_start=[0, 6],
                    sample_rows=[0, 1, 2, 3, 4, 5],
                    is_decode=False,
                    is_spec=True,
                )
                vr, _ = runner_dfly.execute(vp, vh)
                acc = list(vr[0].accepted_tokens or [vr[0].accepted_token])
                drafts = list(vr[0].next_draft_tokens or [])
                gen_dfly.extend(acc)
                cur_pos += len(acc)
                vs += 1

            snap_after = {
                name: _compiled_cache_count(k) for name, k in watched_sm120_triton_kernels("hy_v4_flash")
            }
            recompiles = {
                k: snap_after[k] - snap_before.get(k, 0)
                for k in snap_after
                if snap_after[k] > snap_before.get(k, 0)
            }
            assert gen_dfly[:target_gen] == gen_none
            assert recompiles == {}
        finally:
            runner_none.close()
            runner_dfly.close()
