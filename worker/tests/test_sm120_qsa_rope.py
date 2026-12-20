# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT
"""Check QSA prologue against an exact BF16 reference at several head counts."""

import pytest


@pytest.mark.parametrize("heads", [2, 3])
def test_qsa_rope_no_destination_dependency(heads: int) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    from evokernels.sm120.qwen4_ops import (
        _qwen4_qsa_qkv_and_idxq_prologue_kernel as kernel,
    )

    n = 257
    gen = torch.Generator(device="cuda").manual_seed(36)

    def signs(*shape):
        return (
            torch.randint(0, 2, shape, device="cuda", generator=gen).to(torch.bfloat16)
            * 2
            - 1
        )

    # Unit magnitude inputs keep RMSNorm exactly representable after BF16 rounding.
    x = signs(n, heads * 512 + 512 + 640)
    pos = torch.arange(n, device="cuda", dtype=torch.int32)
    pt = torch.arange(17, device="cuda", dtype=torch.int32).flip(0).view(1, -1)
    slot = torch.zeros_like(pos)
    cos = signs(n, 32) * 0.5
    sin = signs(n, 32) * 0.5
    norm = signs(256) * 0.25

    def ref(a):
        z = a * (1 + norm[: a.shape[-1]])
        lo, hi = z[..., :32], z[..., 32:64]
        c, s = cos[:, None], sin[:, None]
        return torch.cat((lo * c - hi * s, hi * c + lo * s, z[..., 64:]), -1)

    qg, k, v, iq, _ = x.split([heads * 512, 256, 256, 512, 128], 1)
    q, g = qg.view(n, heads, 512).chunk(2, 2)
    pages = pt[0, pos // 16].long()
    expected = (ref(q), g, ref(iq.view(n, 4, 128)), ref(k[:, None]), v[:, None])
    outputs = [
        torch.empty_like(t, memory_format=torch.contiguous_format) for t in expected[:3]
    ]
    caches = [
        torch.empty((17, 16, 1, 256), device="cuda", dtype=x.dtype) for _ in range(2)
    ]
    for sentinel in (-11.0, 13.0, 0.0):
        for t in outputs + caches:
            t.fill_(sentinel)
        kernel[(n,)](
            x,
            pos,
            pos,
            slot,
            pt,
            norm,
            norm,
            norm,
            cos,
            sin,
            *outputs,
            *caches,
            x.stride(0),
            pt.stride(0),
            caches[0].stride(0),
            1e-6,
            DUMMY_SLOT=-1,
            PAGE_SIZE=16,
            N_Q_LOCAL=heads,
            N_KV_LOCAL=1,
            num_warps=4,
        )
        got = outputs + [t[pages, pos % 16] for t in caches]
        for actual, want in zip(got, expected, strict=True):
            torch.testing.assert_close(actual, want, rtol=0, atol=0)
