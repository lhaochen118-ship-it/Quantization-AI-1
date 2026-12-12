import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from qv02.lm import rtn, gptq, dequant_groups, pack_bits, unpack_bits, pack_layer, unpack_layer


def naive_rtn(W, bits, group):
    """Independent scalar-loop reference (TC-Z03-03 implementation-path check)."""
    maxq = 2 ** bits - 1
    out, n = W.shape
    Q = torch.zeros(out, n)
    for r in range(out):
        for g in range(n // group):
            w = W[r, g * group:(g + 1) * group].tolist()
            lo, hi = min(min(w), 0.0), max(max(w), 0.0)
            if lo == 0 and hi == 0:
                lo, hi = -1.0, 1.0
            s = float(torch.tensor((hi - lo) / maxq, dtype=torch.float32).half().float())
            z = min(max(round(-lo / s), 0), maxq)
            for j, x in enumerate(w):
                Q[r, g * group + j] = min(max(round(x / s) + z, 0), maxq)
    return Q


def test_rtn_matches_naive():
    torch.manual_seed(0)
    W = torch.randn(8, 64)
    for bits in (3, 4):
        Q, S, Z = rtn(W, bits, 32)
        assert torch.equal(Q, naive_rtn(W, bits, 32))


def test_gptq_identity_hessian_equals_rtn():
    torch.manual_seed(1)
    W = torch.randn(16, 256)
    Qg, Sg, Zg = gptq(W, torch.eye(256), 4, 128)
    Qr, Sr, Zr = rtn(W, 4, 128)
    assert torch.equal(Qg, Qr) and torch.equal(Sg, Sr)


def test_gptq_reduces_proxy_error():
    torch.manual_seed(2)
    X = torch.randn(2048, 256) @ torch.randn(256, 256) * 0.3
    H = 2 * X.t() @ X / X.shape[0]
    W = torch.randn(64, 256)
    def err(Wq):
        D = W - Wq
        return float(torch.sum((D @ H) * D))
    eg = err(dequant_groups(*gptq(W, H, 4, 128), 128))
    er = err(dequant_groups(*rtn(W, 4, 128), 128))
    assert eg < er


def test_pack_roundtrip_exact():
    torch.manual_seed(3)
    for bits in (2, 3, 4, 8):
        q = torch.randint(0, 2 ** bits, (1001,))
        p = pack_bits(q, bits)
        assert p.numel() == (1001 * bits + 7) // 8
        assert torch.equal(unpack_bits(p, bits, 1001), q)
    W = torch.randn(32, 256)
    Q, S, Z = rtn(W, 4, 128)
    d = pack_layer(Q, S, Z, 4)
    assert torch.equal(unpack_layer(d, 4, 128), dequant_groups(Q, S, Z, 128))


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)


def test_actorder_static_matches_layout():
    from qv02.lm import gptq_actorder
    torch.manual_seed(4)
    X = torch.randn(1024, 256) * torch.linspace(0.1, 3, 256)
    H = 2 * X.t() @ X / 1024
    W = torch.randn(32, 256)
    Wq, Q, S, Z = gptq_actorder(W, H, 4, 128, static=True)
    assert torch.equal(Wq, dequant_groups(Q, S, Z, 128))
    Wq2, gidx = gptq_actorder(W, H, 4, 128, static=False)
    assert gidx.min() == 0 and gidx.max() == 1 and int((gidx == 0).sum()) == 128
    def err(Wx):
        D = W - Wx
        return float(torch.sum((D @ H) * D))
    assert err(Wq) < err(dequant_groups(*rtn(W, 4, 128), 128))


if __name__ == "__main__":
    test_actorder_static_matches_layout(); print("ok actorder")
