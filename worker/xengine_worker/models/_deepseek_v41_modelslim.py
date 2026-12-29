# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""ModelSlim signed per-channel weights for DeepSeek V4.1 on Ascend."""

from collections.abc import Callable

import numpy as np
import torch


Reader = Callable[..., torch.Tensor]


def read_channel(
    read: Reader, key: str, row_slice: tuple[int, int] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = read(key + ".weight", row_slice=row_slice)
    scale = read(key + ".weight_scale", row_slice=row_slice).flatten()
    offset = read(key + ".weight_offset", row_slice=row_slice)
    if weight.dtype != torch.int8 or offset.count_nonzero() or not (scale > 0).all():
        raise ValueError(f"{key} requires symmetric signed weights and positive scales")
    return weight, scale


def unpack_expert(read: Reader, key: str) -> tuple[torch.Tensor, torch.Tensor]:
    packed, scale = read_channel(read, key)
    if packed.shape[0] * 2 != scale.numel():
        raise ValueError(f"Invalid packed INT4 output dimension for {key}")
    codes = packed.numpy()
    weight = np.empty((scale.numel(), codes.shape[1]), dtype=np.int8)
    weight[::2] = (codes << 4) >> 4
    weight[1::2] = codes >> 4
    # ModelSlim corrects the activation offset in the unsigned low nibble.
    bias = read(key + ".scale_bias").sum(dim=1)
    expected = torch.from_numpy(weight.sum(axis=1, dtype=np.int32)) * scale * 8
    if not torch.allclose(bias, expected, atol=1e-4, rtol=1e-4):
        raise ValueError(f"Unsupported activation compensation for {key}")
    return torch.from_numpy(weight), torch.stack((scale, bias)).float()


def load_experts(
    read: Reader, prefix: str, start: int, count: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def load(names: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        weights, scales = [], []
        for eid in range(start, start + count):
            for name in names:
                w, s = unpack_expert(read, f"{prefix}.ffn.experts.{eid}.{name}")
                # The checkpoint packs adjacent outputs. Cube packs adjacent inputs.
                codes = w.numpy()
                packed = torch.from_numpy((codes[:, ::2] & 15) | (codes[:, 1::2] << 4))
                weights.append(
                    packed.view(w.shape[0] // 256, 16, 16, -1, 4, 32).permute(0, 3, 1, 4, 2, 5)
                )
                scales.append(s)
        q = torch.stack(weights).view(count, -1, *weights[0].shape[1:])
        params = torch.stack(scales).view(count, len(names), 2, -1)
        return q.to(device), params.transpose(1, 2).reshape(count, 2, -1).contiguous().to(device)

    return *load(("w1", "w3")), *load(("w2",))


def draft_vocab(
    read: Reader, stages: int, rank: int, per_rank: int, hidden: int, vocab: int
) -> tuple[torch.Tensor, torch.Tensor]:
    embed = read("mtp.0.embed.weight")
    head = read(f"mtp.{stages - 1}.head.weight", row_slice=(rank * per_rank, (rank + 1) * per_rank))
    if embed.shape != (vocab, hidden) or head.shape != (per_rank, hidden):
        raise ValueError("ModelSlim DSpark vocabulary shape mismatch")
    if embed.dtype != torch.bfloat16 or head.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("ModelSlim DSpark unsupported vocabulary dtype")
    return embed, head.to(torch.bfloat16)
