"""Unit tests for the L03 AKV 2-bit KV codec, causal anchors and solvers (CPU, seconds)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from qv02 import akv
from qv02.lm import pack_bits, unpack_bits


def test_pack2_roundtrip_and_matches_generic_packer():
    torch.manual_seed(0)
    for n in (1, 3, 4, 7, 2048, 4097):
        q = torch.randint(0, 4, (n,), dtype=torch.uint8)
        p = akv.pack2(q)
        assert p.numel() == (2 * n + 7) // 8
        assert torch.equal(akv.unpack2(p, n), q)
        assert torch.equal(p, pack_bits(q, 2))
        assert torch.equal(unpack_bits(p, 2, n).to(torch.uint8), q)


def test_byte_formula_counts_and_qwen_numbers():
    # Qwen2.5-0.5B: L=24, Hkv=2, d=64. P=2048 -> 60 sealed blocks + 128 fp16 residual tokens.
    b = akv.persistent_bytes(2048, 24, 2, 64)
    assert b["n_sealed_blocks"] == 60 and b["residual_tokens"] == 128
    per_block_head = 32 * 64 * 2 // 8 * 2 + 64 * 2 * 2 + 32 * 2 * 2 * 2   # codes K+V, K scale+min, V scale+min
    assert per_block_head == 1536
    assert b["total"] == 24 * 2 * (60 * 1536 + 128 * 64 * 2 * 2)
    b8 = akv.persistent_bytes(8192, 24, 2, 64)
    assert b8["n_sealed_blocks"] == 252 and b8["residual_tokens"] == 128
    # sealing rule: block b sealed iff bB + B + R <= P
    for P in (159, 160, 191, 192, 2048):
        nb = akv.n_sealed(P)
        assert all(akv.seal_time(b) <= P for b in range(nb)) and akv.seal_time(nb) > P


def test_serialize_matches_formula_and_roundtrips_bitwise():
    torch.manual_seed(1)
    S, L, Hkv, Hq, P, d = 1, 2, 2, 4, 160 + 32 * 3 + 7, 64
    K = torch.randn(S, L, Hkv, P, d).half()
    V = torch.randn(S, L, Hkv, P, d).half()
    Q = torch.randn(S, L, Hq, P, d).half()
    for arm in ("C1", "M"):
        Kh, Vh, codes, st = akv.encode(arm, Q, K, V, 17, [(2048, 0)])
        one = {k: v[0] for k, v in codes.items()}
        t = akv.serialize_cache(one, P, d)
        nbytes = sum(x.numel() * x.element_size() for x in t.values())
        assert nbytes == akv.persistent_bytes(P, L, Hkv, d)["total"]
        K2, V2 = akv.deserialize_cache(t, L, Hkv, P, d)
        assert torch.equal(K2, Kh[0].half()) and torch.equal(V2, Vh[0].half())


def test_rtn_grid_properties():
    torch.manual_seed(2)
    x = torch.randn(5, 32, 64).half()
    mn, sc = akv.k_params(x)
    lo, hi, lov, hiv, rh = akv.floor_ceil(x, mn[:, None], sc[:, None])
    assert int(lo.max()) <= 3 and int(hi.max()) <= 3 and bool((hi.int() - lo.int()).le(1).all())
    rt = torch.where(rh, hiv, lov)
    err = (rt - x.float()).abs()
    assert bool((err <= sc.float()[:, None] / 2 + 1e-3).all())
    # V groups of 32 features per token
    vm, vs = akv.v_params(x)
    assert vm.shape == (5, 32, 2)


def test_causal_anchor_selection():
    B, R, m = akv.B_BLOCK, akv.R_RESID, akv.M_ANCHORS
    P = 2048
    audit = akv.CausalAudit()
    for b in range(akv.n_sealed(P)):
        a = akv.sample_anchors(17, (2048, 3), b)
        T = akv.seal_time(b)
        assert len(set(a.tolist())) == m and a.min() >= T - R and a.max() < T <= P and a.min() >= b * B + B
        assert np.array_equal(a, akv.sample_anchors(17, (2048, 3), b))       # deterministic
        assert audit.check("x", "M", b, a, T, P, key_len=T)
    assert audit.violations == 0
    assert not np.array_equal(akv.sample_anchors(17, (2048, 3), 5), akv.sample_anchors(29, (2048, 3), 5))
    # a future (suffix) query is flagged
    assert not audit.check("x", "M", 0, np.array([160, P]), 160, P, key_len=160)
    assert audit.violations == 1


def test_encoder_never_reads_past_seal_time():
    """Changing any query at/after a block's seal time (incl. all suffix-adjacent positions) cannot change that
    block's codes: the encoder of block b only sees Q[:T_b], K/V[:T_b]."""
    torch.manual_seed(3)
    S, L, Hkv, Hq, d = 1, 1, 1, 2, 64
    P = 160 + 32 * 2
    K = torch.randn(S, L, Hkv, P, d).half()
    V = torch.randn(S, L, Hkv, P, d).half()
    Q = torch.randn(S, L, Hq, P, d).half()
    _, _, c1, _ = akv.encode("M", Q, K, V, 17, [(2048, 0)])
    T0 = akv.seal_time(0)
    Q2 = Q.clone()
    Q2[..., T0:, :] = torch.randn_like(Q2[..., T0:, :])
    K2, V2 = K.clone(), V.clone()
    K2[..., T0:, :] += 1
    V2[..., T0:, :] += 1
    _, _, c2, _ = akv.encode("M", Q2, K2, V2, 17, [(2048, 0)])
    assert torch.equal(c1["v_code"][..., 0, :, :], c2["v_code"][..., 0, :, :])


def test_encoder_guard_raises_on_future_query():
    """If the evaluated suffix started before a block's seal time, the guard must refuse to encode."""
    torch.manual_seed(7)
    S, L, Hkv, Hq, d = 1, 1, 1, 2, 64
    P = 160 + 32
    K = torch.randn(S, L, Hkv, P, d).half()
    V = torch.randn(S, L, Hkv, P, d).half()
    Q = torch.randn(S, L, Hq, P, d).half()
    audit = akv.CausalAudit()
    try:
        akv.encode("M", Q, K, V, 17, [(2048, 0)], audit=audit, first_suffix=P - 1)
        raised = False
    except akv.CausalityViolation:
        raised = True
    assert raised and audit.violations == 1
    audit = akv.CausalAudit()
    akv.encode("C3", Q, K, V, 17, [(2048, 0)], audit=audit, first_suffix=P)
    assert audit.violations == 0 and len(audit.records) == akv.n_sealed(P)


def _ref_v_descent(Pb, E, Vlo, Vhi, ch, perm):
    """Scalar sequential reference for one sweep of v_descent (one problem)."""
    E, ch = E.clone().double(), ch.clone()
    R, B = Pb.shape
    d = E.shape[1]
    for k in range(B):
        for c in range(d):
            i = int(perm[c, k])
            cur, alt = (Vhi, Vlo) if ch[i, c] else (Vlo, Vhi)
            t = float(alt[i, c] - cur[i, c])
            p = Pb[:, i].double()
            delta = 2 * t * float(p @ E[:, c]) + t * t * float(p @ p)
            if delta < 0:
                E[:, c] += t * p
                ch[i, c] = ~ch[i, c]
    return ch


def test_v_descent_matches_scalar_reference_and_descends():
    torch.manual_seed(4)
    N, R, B, d = 3, 112, 32, 64
    Pb = torch.rand(N, R, B) / 40
    target = torch.randn(N, R, d)
    Vlo = torch.randn(N, B, d)
    Vhi = Vlo + torch.rand(N, B, d)
    ch = torch.rand(N, B, d) > 0.5
    E = Pb @ torch.where(ch, Vhi, Vlo) - target
    e0 = E.square().sum().item()
    perm = torch.as_tensor(akv.coord_orders(17, 0, "v", B, d, 1)[0])
    refs = [_ref_v_descent(Pb[n], E[n], Vlo[n], Vhi[n], ch[n], perm) for n in range(N)]
    ch2 = ch.clone()
    E2 = E.clone()
    ev, _ = akv.v_descent(Pb, E2, Vlo, Vhi, ch2, [perm])
    assert ev == B * d
    assert all(torch.equal(ch2[n], refs[n]) for n in range(N))
    assert torch.allclose(E2, Pb @ torch.where(ch2, Vhi, Vlo) - target, atol=1e-4)
    assert E2.square().sum().item() <= e0


def test_joint_k_descent_exact_softmax_and_budget():
    torch.manual_seed(5)
    N, R, B, d, T = 2, 16, 32, 64, 200
    Qs = torch.randn(N, R, d) / 8
    Kctx = torch.randn(N, T, d)
    Vctx = torch.randn(N, T, d)
    s = 0
    numG, denG, mx, eB = akv._background(Qs, Kctx, Vctx, None, s, B)
    Y = akv._out(numG, denG, eB, Vctx[:, :B])
    mn, sc = akv.k_params(Kctx[:, :B])
    lo, hi, klo, khi, kch = akv.floor_ceil(Kctx[:, :B], mn[:, None], sc[:, None])
    Vv = Vctx[:, :B].clone()
    ch = kch.clone()
    order = [torch.as_tensor(akv.coord_orders(17, 0, "kjoint", B, d, 1)[0])]
    def obj(c):
        Kv = torch.where(c, khi, klo)
        e = torch.exp(Qs @ Kv.transpose(1, 2) - mx[..., None])
        return (akv._out(numG, denG, e, Vv) - Y).square().sum((1, 2))
    o0 = obj(kch)
    ev, acc = akv.k_joint_descent(Qs, mx, numG, denG, Y, klo, khi, ch, Vv, order, d)
    assert ev == B * d
    assert bool((obj(ch) <= o0 + 1e-6).all())
    # direct full-softmax recompute agrees with the background decomposition
    Kfull = Kctx.clone()
    Kfull[:, :B] = torch.where(ch, khi, klo)
    p = torch.softmax(Qs @ Kfull.transpose(1, 2), -1)
    Kv = torch.where(ch, khi, klo)
    e = torch.exp(Qs @ Kv.transpose(1, 2) - mx[..., None])
    assert torch.allclose(p @ Vctx, akv._out(numG, denG, e, Vv), atol=1e-5)


def test_equal_budget_all_refined_arms():
    torch.manual_seed(6)
    S, L, Hkv, Hq, d = 1, 1, 2, 4, 64
    P = 160 + 32
    K = torch.randn(S, L, Hkv, P, d).half()
    V = torch.randn(S, L, Hkv, P, d).half()
    Q = torch.randn(S, L, Hq, P, d).half()
    Qor = torch.randn(S, L, Hq, 8, d).half()
    for arm in ("C2", "C3", "M", "O"):
        _, _, codes, st = akv.encode(arm, Q, K, V, 17, [(2048, 0)], Qor=Qor if arm == "O" else None)
        assert st["evals_per_block_head"] == [2 * 32 * d] * akv.n_sealed(P)
        assert np.mean(st["anchor_rel_err_final"]) <= np.mean(st["anchor_rel_err_rtn"]) + 1e-6 or arm == "C2"


def test_bootstrap_deterministic():
    a = akv.cluster_bootstrap_ratio([1, 2, 3, 4], [2, 2, 4, 4], n=2000)
    b = akv.cluster_bootstrap_ratio([1, 2, 3, 4], [2, 2, 4, 4], n=2000)
    assert a == b and abs(a["R"] - (1 - 10 / 12)) < 1e-12 and a["ci95"][0] <= a["R"] <= a["ci95"][1]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
