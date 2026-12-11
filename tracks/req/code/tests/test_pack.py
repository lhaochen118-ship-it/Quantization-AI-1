import numpy as np
import torch

from req import quant as Q
from req.moe import pack_torch


def test_pack_roundtrip_and_bytes():
    rng = np.random.default_rng(0)
    for bits in (2, 3, 4):
        c = rng.integers(0, 2 ** bits, 999).astype(np.uint8)
        buf = Q.pack(c, bits)
        assert (Q.unpack(buf, bits, len(c)) == c).all() and len(buf) == (bits * 999 + 7) // 8
        assert (pack_torch(torch.from_numpy(c), bits).numpy() == buf).all()


def test_dequant_and_gptq():
    W = torch.randn(2, 16, 256)
    codes, s, z, deq = Q.rtn(W, 3, 128)
    assert torch.equal(Q.dequant(codes, s, z, 128, torch.float32), deq)
    assert int(codes.max()) <= 7
    X = torch.randn(2, 800, 256)
    H = X.transpose(1, 2) @ X
    e = lambda Wq: torch.einsum("eoi,eij,eoj->", W - Wq, H, W - Wq).item()
    c2, s2, z2, dq2 = Q.gptq(W, H, 3, 128)
    assert e(dq2) <= e(deq)
    assert torch.equal(Q.dequant(c2, s2, z2, 128, torch.float32), dq2)
