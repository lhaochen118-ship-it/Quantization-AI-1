"""R01: CPU reference checks (synthetic; NOT LLM evidence).
(a) re-derivation of the supplied toy (same RNG stream) with this package's exact solvers, k=2 segment vs general QP;
(b) exact general-k QP vs exhaustive enumeration; (c) degenerate cases; (d) packing roundtrip / byte formula;
(e) native gain representation; (f) k / nesting invariants; (g) GPTQ <= RTN Hessian error sanity."""
import itertools
import math
import time

import numpy as np
import torch

from . import oracle as O
from . import quant as Q

# supplied toy_results.json summary (synthetic CPU only) — reproduction target, not evidence
TOY_REF = {"0": {"reweight_gain": 0.11471556104753786, "exchange_gain": 0.14505834667981804, "student_gain": 0.0},
           "0.5": {"reweight_gain": 0.12303030871134224, "exchange_gain": 0.19217447773774957, "student_gain": 0.0},
           "0.9": {"reweight_gain": 0.12525269794830102, "exchange_gain": 0.3184022468872961,
                   "student_gain": 0.002109841876248042}}


def _softmax(a):
    a = a - a.max(axis=-1, keepdims=True); a = np.exp(a); return a / a.sum(axis=-1, keepdims=True)


def toy_seed(seed, corr, k=2, m=4):
    rng = np.random.default_rng(seed)
    n, e, d, o = 1400, 8, 12, 12
    x = rng.normal(size=(n, d)); common = rng.normal(size=(d, o)); indep = rng.normal(size=(e, d, o))
    w = (np.sqrt(corr) * common + np.sqrt(1 - corr) * indep) / np.sqrt(d); r = rng.normal(size=(d, e)) / np.sqrt(d)
    logits = x @ r
    scale = np.max(np.abs(w), axis=(1, 2), keepdims=True) / 3; levels = np.array([-3, -1, 1, 3])
    q = levels[np.argmin(np.abs(w[..., None] / scale[..., None] - levels), axis=-1)] * scale
    out = np.einsum("nd,edo->neo", x, w); outq = np.einsum("nd,edo->neo", x, q)
    pool = np.argsort(-logits, axis=1)[:, :m]
    a0 = _softmax(np.take_along_axis(logits, pool[:, :k], axis=1))  # toy: normalized top-k (gain 1)
    y = (out[np.arange(n)[:, None], pool[:, :k]] * a0[:, :, None]).sum(1)
    V = torch.from_numpy(outq[np.arange(n)[:, None], pool])
    G, b, c = O.gram_from_outputs(V, torch.from_numpy(y), torch.ones(n))
    cap = O.capacity(G, b, c, torch.from_numpy(a0), k)
    viol = O.check_nesting(cap)
    seg_err, _ = O.segment(torch.from_numpy(y), V[:, 0], V[:, 1])
    seg_diff = float((seg_err - cap["D_weight"]).abs().max() / (1 + cap["D_weight"].abs().max()))
    test = slice(1100, None)
    Dn = cap["D_native"][test].mean().item()
    return dict(seed=seed, corr=corr, reweight_gain=1 - cap["D_weight"][test].mean().item() / Dn,
                exchange_gain=1 - cap["D_swap"][test].mean().item() / Dn,
                exchange_increment=(cap["D_weight"][test].mean().item() - cap["D_swap"][test].mean().item()) / Dn,
                violations=viol, seg_vs_qp=seg_diff, kkt=float(cap["kkt"].max()))


def run_r01(out, log=print, smoke=False):
    t0 = time.time()
    checks = {}
    rows = []
    seeds = range(3) if smoke else range(20)
    for corr in (0.0, 0.5, 0.9):
        for s in seeds:
            rows.append(toy_seed(s, corr))
        log(f"QTRI_PROGRESS r01_toy {corr} {time.time() - t0:.0f}")
    summ = {}
    for corr in ("0", "0.5", "0.9"):
        rr = [r for r in rows if str(r["corr"]).rstrip("0").rstrip(".") == corr or (corr == "0" and r["corr"] == 0.0)]
        summ[corr] = {k: float(np.mean([r[k] for r in rr])) for k in ("reweight_gain", "exchange_gain", "exchange_increment")}
    checks["toy_nesting_violations"] = int(sum(r["violations"] for r in rows))
    checks["toy_segment_vs_qp_max_rel"] = max(r["seg_vs_qp"] for r in rows)
    checks["toy_monotone_in_corr"] = bool(summ["0"]["exchange_increment"] < summ["0.5"]["exchange_increment"] < summ["0.9"]["exchange_increment"])
    if not smoke:
        checks["toy_reproduction_max_abs_diff"] = max(abs(summ[c][k] - TOY_REF[c][k]) for c in TOY_REF
                                                      for k in ("reweight_gain", "exchange_gain"))
    # (b) general k vs exhaustive
    g = torch.Generator().manual_seed(1)
    worst = 0.0; worst_kkt = 0.0
    for n in (2, 3, 4, 5):
        V = torch.randn(400, n, 16, generator=g, dtype=O.DT); y = torch.randn(400, 16, generator=g, dtype=O.DT) * 0.3 + V.mean(1)
        G, b, c = O.gram_from_outputs(V, y, torch.rand(400, generator=g, dtype=O.DT) + 0.2)
        a, o, r = O.solve_simplex_qp(G, b, c); _, o2 = O.solve_exhaustive(G, b, c)
        worst = max(worst, float(((o - o2).abs() / (1 + o2.abs())).max())); worst_kkt = max(worst_kkt, float(r.max()))
    V = torch.randn(300, 8, 32, generator=g, dtype=O.DT); y = torch.randn(300, 32, generator=g, dtype=O.DT)
    G, b, c = O.gram_from_outputs(V, y, torch.ones(300))
    _, _, r8 = O.solve_simplex_qp(G, b, c)
    checks["generalk_vs_exhaustive_max_rel"] = worst
    checks["generalk_kkt_max"] = max(worst_kkt, float(r8.max()))
    # (c) degenerate cases
    deg = {}
    v = torch.randn(1, 1, 8, dtype=O.DT)
    V = v.repeat(1, 3, 1); y = torch.randn(1, 8, dtype=O.DT)
    G, b, c = O.gram_from_outputs(V, y, torch.ones(1)); _, o, _ = O.solve_simplex_qp(G, b, c)
    deg["identical_experts"] = bool(abs(o.item() - ((v[0, 0] - y[0]) ** 2).sum().item()) < 1e-9 * (1 + c.item()))
    V = torch.randn(1, 4, 8, dtype=O.DT); a = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=O.DT); y = (a.unsqueeze(-1) * V).sum(1)
    G, b, c = O.gram_from_outputs(V, y, torch.ones(1)); _, o, _ = O.solve_simplex_qp(G, b, c)
    deg["inside_hull_zero"] = bool(o.item() < 1e-10 * (1 + c.item()))
    y = V[:, 2].clone(); G, b, c = O.gram_from_outputs(V, y, torch.ones(1)); aa, o, _ = O.solve_simplex_qp(G, b, c)
    deg["vertex_target"] = bool(o.item() < 1e-10 * (1 + c.item()))
    V = torch.randn(1, 1, 8, dtype=O.DT) * torch.tensor([1.0, 2.0, 3.0], dtype=O.DT).view(1, 3, 1)
    y = torch.randn(1, 8, dtype=O.DT); G, b, c = O.gram_from_outputs(V, y, torch.ones(1))
    _, o, _ = O.solve_simplex_qp(G, b, c); _, o2 = O.solve_exhaustive(G, b, c)
    deg["collinear"] = bool(abs(o.item() - o2.item()) < 1e-9 * (1 + c.item()))
    V = torch.randn(50, 5, 8, dtype=O.DT); y = torch.randn(50, 8, dtype=O.DT)
    G, b, c = O.gram_from_outputs(V, y, torch.ones(50))
    cap1 = O.capacity(G, b, c, torch.ones(50, 1, dtype=O.DT), 1)
    best_single = ((V - y.unsqueeze(1)) ** 2).sum(-1).min(-1).values
    deg["k1_best_single"] = bool(((cap1["D_swap"] - best_single).abs() < 1e-9 * (1 + c)).all())
    capm = O.capacity(G[:, :3, :3], b[:, :3], c, torch.full((50, 3), 1 / 3, dtype=O.DT), 3)
    deg["m_eq_k_no_swap"] = bool(torch.equal(capm["D_swap"], capm["D_weight"]))
    G0, b0, c0 = O.gram_from_outputs(V, y, torch.zeros(50))
    _, o, _ = O.solve_simplex_qp(G0, b0, c0)
    deg["zero_gain"] = bool(((o - c0).abs() < 1e-12 * (1 + c0)).all())
    checks["degenerate"] = deg
    # (d) packing
    pk = {}
    rng = np.random.default_rng(0)
    for bits in (2, 3, 4):
        cc = rng.integers(0, 2 ** bits, 12345).astype(np.uint8)
        buf = Q.pack(cc, bits)
        pk[f"w{bits}_roundtrip"] = bool((Q.unpack(buf, bits, len(cc)) == cc).all() and len(buf) == math.ceil(bits * len(cc) / 8))
    W = torch.randn(3, 16, 256)
    codes, sc, zr, deq = Q.rtn(W, 3, 128)
    buf = Q.pack(codes.numpy(), 3)
    c2 = torch.from_numpy(Q.unpack(buf, 3, codes.numel()).reshape(codes.shape))
    pk["dequant_from_packed_exact"] = bool(torch.equal(Q.dequant(c2, sc, zr, 128, torch.float32), deq.float()))
    pk["byte_formula"] = Q.packed_bytes(codes.numel(), sc.numel(), 3) == len(buf) + 2 * sc.numel() + math.ceil(3 * sc.numel() / 8)
    from .moe import pack_torch
    pk["torch_pack_equals_numpy"] = bool((pack_torch(codes, 3).numpy() == buf).all())
    checks["packing"] = pk
    # (e) native gain: non-normalized top-k softmax weights = g * simplex
    lg = torch.randn(1000, 64, dtype=O.DT)
    p = torch.softmax(lg, -1); tv, ti = torch.topk(p, 8, -1); gsum = tv.sum(-1)
    a0 = tv / gsum.unsqueeze(-1)
    Vv = torch.randn(1000, 8, 6, dtype=O.DT)
    y_native = (tv.unsqueeze(-1) * Vv).sum(1); y_rep = gsum.unsqueeze(-1) * (a0.unsqueeze(-1) * Vv).sum(1)
    checks["native_gain"] = {"gain_lt1": bool((gsum < 1).all()), "repr_exact": float((y_native - y_rep).abs().max()),
                             "gain_mean": float(gsum.mean())}
    # (f) invariants: pool permutation of non-members does not change D_swap; nested on random LLM-like dims
    V = torch.randn(200, 12, 24, dtype=O.DT); y = torch.randn(200, 24, dtype=O.DT)
    G, b, c = O.gram_from_outputs(V, y, torch.rand(200, dtype=O.DT) * 0.5 + 0.3)
    a0 = torch.softmax(torch.randn(200, 8, dtype=O.DT), -1)
    cap = O.capacity(G, b, c, a0, 8, n_small=10)
    perm = torch.cat([torch.arange(8), 8 + torch.randperm(4)])
    capp = O.capacity(G[:, perm][:, :, perm], b[:, perm], c, a0, 8)
    checks["invariants"] = {"nesting_violations": O.check_nesting(cap),
                            "perm_invariance_max": float((cap["D_swap"] - capp["D_swap"]).abs().max()),
                            "set_size_k": bool((cap["swap_set"].shape[1] == 8)),
                            "n1_size": int(O.one_swap_sets(8, 12).shape[0]) == 1 + 8 * 4}
    # (g) GPTQ sanity
    W = torch.randn(2, 32, 256); X = torch.randn(2, 1000, 256) @ torch.randn(256, 256) * 0.2
    H = X.transpose(1, 2) @ X
    e = lambda Wq: torch.einsum("eoi,eij,eoj->", W - Wq, H, W - Wq).item()
    checks["gptq_le_rtn"] = bool(e(Q.gptq(W, H, 3, 128)[3]) <= e(Q.rtn(W, 3, 128)[3]))
    ok = (checks["toy_nesting_violations"] == 0 and checks["toy_segment_vs_qp_max_rel"] < 1e-8
          and checks["generalk_vs_exhaustive_max_rel"] < 1e-8 and checks["generalk_kkt_max"] < 1e-8
          and all(deg.values()) and all(pk.values()) and checks["native_gain"]["repr_exact"] < 1e-12
          and checks["invariants"]["nesting_violations"] == 0 and checks["invariants"]["perm_invariance_max"] < 1e-9
          and checks["invariants"]["set_size_k"] and checks["invariants"]["n1_size"] and checks["gptq_le_rtn"]
          and checks["toy_monotone_in_corr"])
    if "toy_reproduction_max_abs_diff" in checks:
        ok = ok and checks["toy_reproduction_max_abs_diff"] < 1e-6
    res = {"pass": bool(ok), "checks": checks, "toy_summary": summ,
           "note": "synthetic CPU only; toy student negative transfer (0/0/0.21%) preserved as reference, not re-tuned",
           "runtime_s": round(time.time() - t0, 1)}
    return res, rows
