# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import pytest


def test_sm120_pxb_packet_order_and_inverse():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")

    from xengine_worker import dsv41_pxb as pxb
    from xengine_worker.dsv41_layout import copy_layout

    rng = torch.Generator(device="cuda").manual_seed(15)
    bits = torch.randint(
        -32768, 32768, (pxb.MAX_ROWS, pxb.HIDDEN),
        dtype=torch.int16, device="cuda", generator=rng,
    )
    for rows in range(pxb.MIN_ROWS, pxb.MAX_ROWS + 1):
        src = bits[:rows].view(torch.bfloat16)
        packed = torch.zeros_like(src)
        restored = torch.zeros_like(src)
        forward, _ = pxb.owner_indices(rows)
        expected = bits[:rows].view(-1, pxb.UNIT).index_select(
            0, torch.as_tensor(forward, device="cuda")
        )
        copy_layout(src, packed, pack=True)
        copy_layout(packed, restored, pack=False)
        assert torch.equal(packed.view(torch.int16), expected.view_as(bits[:rows])), rows
        assert torch.equal(restored.view(torch.int16), bits[:rows]), rows
