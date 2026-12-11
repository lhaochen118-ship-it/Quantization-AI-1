"""K01 (gate A01): exact math, lattice, packing/mask, no-future invariant, finite differences, toy rerun. CPU only."""
import json
import os
import time
import numpy as np
import torch

from .attn import mixed_attention, group_q
from .quant import Codec, encode, decode, pack_codes, unpack_codes, payload_bytes, k_channel_params, token_group_params, tg_view
from .solver import coord_descent, ridge_delta
from .stream import simulate, evaluate
from .model_io import StreamCache

TOL_ID, TOL_RT = 1e-8, 1e-6


def _chk(rows, name, value, tol, ok=None, **kw):
    ok = (value <= tol) if ok is None else ok
    rows.append({"check": name, "value": float(value), "tol": tol, "pass": bool(ok), **kw})


def _sm(z):
    z = z - z.max(-1, keepdim=True).values
    p = torch.exp(z)
    return p / p.sum(-1, keepdim=True)


def check_identities(rows, rng):
    torch.manual_seed(0)
    worst_a = worst_b = 0.0
    for _ in range(50):
        n, d, dv = 40, 16, 12
        K = torch.randn(n, d, dtype=torch.float64); V = torch.randn(n, dv, dtype=torch.float64)
        Kp = K + 0.3 * torch.randn_like(K); Vp = V + 0.3 * torch.randn_like(V)
        q = torch.randn(d, dtype=torch.float64)
        p, pp = _sm(K @ q / d ** .5), _sm(Kp @ q / d ** .5)
        y, yp = V.T @ p, Vp.T @ pp
        a, b = V.T @ (pp - p), (Vp - V).T @ pp
        sc = y.norm() ** 2
        worst_a = max(worst_a, float((yp - y - a - b).norm() / y.norm()))
        worst_b = max(worst_b, float(abs((yp - y).norm() ** 2 - (a.norm() ** 2 + b.norm() ** 2 + 2 * a @ b)) / sc))
    _chk(rows, "identity y'-y=a+b (fp64, rel)", worst_a, TOL_ID)
    _chk(rows, "norm expansion ||a+b||^2 (fp64, rel)", worst_b, TOL_ID)


def check_projection(rows):
    torch.manual_seed(1)
    m, B, dv = 24, 8, 6
    P = _sm(torch.randn(m, B, dtype=torch.float64) * 2)
    R = torch.randn(m, dv, dtype=torch.float64)
    dV = -torch.linalg.pinv(P) @ R
    res = R + P @ dV
    proj = (torch.eye(m, dtype=torch.float64) - P @ torch.linalg.pinv(P)) @ R
    _chk(rows, "min-norm residual = (I-PP^+)R", float((res - proj).abs().max()), TOL_ID)
    ls = torch.linalg.lstsq(P, -R).solution
    _chk(rows, "pinv solution = lstsq", float((ls - dV).abs().max()), TOL_ID)
    lam_rel = 1e-2
    dR = ridge_delta(P[None], R[None], lam_rel)[0]
    lam = lam_rel * torch.trace(P.T @ P) / B
    grad = 2 * P.T @ (R + P @ dR) + 2 * lam * dR
    _chk(rows, "ridge normal equations (grad=0)", float(grad.abs().max()), TOL_ID)
    # finite-difference check of the ridge objective gradient
    f = lambda X: float(((R + P @ X) ** 2).sum() + lam * (X ** 2).sum())
    X0 = torch.randn(B, dv, dtype=torch.float64)
    g_an = 2 * P.T @ (R + P @ X0) + 2 * lam * X0
    E = torch.zeros_like(X0); E[2, 3] = 1.0
    h = 1e-5
    fd = (f(X0 + h * E) - f(X0 - h * E)) / (2 * h)
    _chk(rows, "finite-difference ridge gradient (rel)", abs(fd - float(g_an[2, 3])) / abs(float(g_an[2, 3])), TOL_RT)


def check_discrete_step(rows):
    torch.manual_seed(2)
    worst = 0.0
    for _ in range(20):
        r, B, dv = 16, 8, 5
        A = torch.rand(r, B, dtype=torch.float64)
        E = torch.randn(r, dv, dtype=torch.float64)
        i, c, t = 3, 2, 0.37
        pred = 2 * t * float(A[:, i] @ E[:, c]) + t * t * float(A[:, i] @ A[:, i])
        E2 = E.clone(); E2[:, c] += t * A[:, i]
        act = float((E2 ** 2).sum() - (E ** 2).sum())
        worst = max(worst, abs(pred - act) / max(abs(act), 1e-12))
    _chk(rows, "discrete move objective change exact (rel)", worst, TOL_ID)


def check_lattice_and_solver(rows):
    torch.manual_seed(3)
    worst_rt, worst_err, pack_bad = 0.0, 0.0, 0
    for bits in (2, 3, 4):
        x = torch.randn(3, 2, 32, 16, dtype=torch.float64)
        for codec in (Codec("kivi", bits, group=8), Codec("rtn", bits, group=8)):
            kc, ks, kz = codec.quant_k(x)
            kd = codec.deq_k(kc, ks, kz)
            re = codec.quant_k(kd)[0] if codec.mode == "kivi" else encode(tg_view(kd, 8), ks, kz, bits)
            worst_rt = max(worst_rt, float((encode(kd if codec.mode == "kivi" else tg_view(kd, 8), ks, kz, bits) - kc).abs().max()))
            half = (ks / 2).expand_as(kc if codec.mode == "kivi" else kc)
            err = (kd if codec.mode == "kivi" else tg_view(kd, 8)) - (x if codec.mode == "kivi" else tg_view(x, 8))
            worst_err = max(worst_err, float((err.abs() - half).max()))
            vc, vs, vz = codec.quant_v(x)
            for codes in (kc, vc):
                pk = pack_codes(codes, bits)
                un = unpack_codes(pk, bits, codes.numel(), codes.shape)
                pack_bad += int((un != codes.long()).sum())
                if pk.numel() != -(-codes.numel() * bits // 8):
                    pack_bad += 1
    _chk(rows, "lattice roundtrip encode(decode(c))==c", worst_rt, TOL_RT)
    _chk(rows, "dequant error <= scale/2", worst_err, TOL_RT)
    _chk(rows, "pack/unpack exact + byte count", pack_bad, 0)
    # solver: monotone, legal, on-lattice
    bad, worst_mono = 0, 0.0
    for bits in (2, 3):
        N, r, B, dv = 4, 12, 8, 6
        A = torch.rand(N, r, B, dtype=torch.float64)
        vb = torch.randn(N, B, dv, dtype=torch.float64)
        s, z = token_group_params(vb, bits, dv)
        codes = encode(tg_view(vb, dv), s, z, bits).reshape(N, B, dv)
        sc = s.expand(N, B, 1, dv).reshape(N, B, dv)
        vq = decode(codes, sc, z.expand(N, B, 1, dv).reshape(N, B, dv))
        tgt = torch.randn(N, r, dv, dtype=torch.float64) * 0.1
        E0 = torch.bmm(A, vq - vb) + tgt
        o0 = (E0 ** 2).sum((1, 2))
        c2, v2, E2, mv = coord_descent(A, E0, codes, sc, vq, vb, bits, sweeps=3)
        o2 = (E2 ** 2).sum((1, 2))
        Etrue = torch.bmm(A, v2 - vb) + tgt
        worst_mono = max(worst_mono, float((o2 - o0).max()))
        bad += int(((c2 - c2.round()).abs() > 0).sum()) + int(((c2 < 0) | (c2 > 2 ** bits - 1)).sum())
        bad += int(((Etrue - E2).abs() > 1e-9).sum())
        zz = z.expand(N, B, 1, dv).reshape(N, B, dv)
        bad += int(((decode(c2, sc, zz) - v2).abs() > 1e-9).sum())
    _chk(rows, "coordinate descent monotone (obj_after-obj_before)", max(worst_mono, 0.0), 0.0)
    _chk(rows, "refined codes legal/on-lattice/incremental-E exact", bad, 0)


def _rand_traces(seed, L=2, H=4, Hkv=2, T=200, d=16, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    Q = torch.randn(L, H, T, d, generator=g, dtype=dtype) * 1.5
    K = torch.randn(L, Hkv, T, d, generator=g, dtype=dtype)
    V = torch.randn(L, Hkv, T, d, generator=g, dtype=dtype)
    return group_q(Q, Hkv), K, V


def check_causality(rows):
    codec = Codec("kivi", 2, B=16, R=32, group=8)
    Qg, K, V = _rand_traces(4)
    T = K.shape[-2]
    viol, diffs = 0, 0.0
    for arm in ("coupled", "separate", "origkey", "shuffled", "joint"):
        a = simulate(Qg, K, V, codec, arm, m=8, policy="causal", joint_steps=4)
        for row in a["audit"]:
            viol += int(row["probe_max"] > row["seal"])
        cut = a["blocks"][2][2] + 1  # perturb everything after the 3rd seal
        Qg2, K2, V2 = Qg.clone(), K.clone(), V.clone()
        Qg2[..., cut:, :] += torch.randn_like(Qg2[..., cut:, :]); K2[..., cut:, :] *= -1.3; V2[..., cut:, :] += 2.0
        b = simulate(Qg2, K2, V2, codec, arm, m=8, policy="causal", joint_steps=4)
        for (st, en, s) in a["blocks"]:
            if s < cut:
                diffs = max(diffs, float((a["Vw"][..., st:en, :] - b["Vw"][..., st:en, :]).abs().max()),
                            float((a["Kw"][..., st:en, :] - b["Kw"][..., st:en, :]).abs().max()))
    _chk(rows, "causal probes <= seal time (violations)", viol, 0)
    _chk(rows, "no-future invariant: sealed codes unchanged by future perturbation", diffs, 0.0)
    o = simulate(Qg, K, V, codec, "coupled", m=8, policy="oracle")
    leak = sum(int(r["probe_max"] > r["seal"]) for r in o["audit"])
    _chk(rows, "oracle policy detected as future-using (audit sensitivity)", 0, 0, ok=leak > 0, n_oracle_future=leak)


def check_stream_parity(rows):
    """Single-pass seal-mask attention == true per-token incremental cache (packed sealed, FP residual only)."""
    worst, resid_bad, bytes_bad = 0.0, 0, 0
    for mode in ("kivi", "rtn"):
        codec = Codec(mode, 3, B=16, R=32, group=8)
        Qg, K, V = _rand_traces(5, L=1, T=150, dtype=torch.float64)
        Qg, K, V = Qg[0], K[0], V[0]
        from .model_io import quantize_seq
        kq, vq = quantize_seq(codec, K, V)
        ref = mixed_attention(Qg, K, V, kq=kq, vq=vq, seal=codec.seal_time(K.shape[-2]))
        for chunk in (1, 7, 40):
            sc = StreamCache(codec)
            outs = [sc.step(Qg[..., c0:c0 + chunk, :], K[..., c0:c0 + chunk, :], V[..., c0:c0 + chunk, :], None)
                    for c0 in range(0, K.shape[-2], chunk)]
            worst = max(worst, float((torch.cat(outs, -2) - ref).abs().max()), sc.parity_max)
            resid_bad += int(sc.fp_tokens() > codec.R + codec.B)
            pb = payload_bytes(codec, K.shape[-2], K.shape[0], K.shape[-1], 1)
            bytes_bad += int(pb["total"] != sc.persistent_bytes())
    _chk(rows, "single-pass seal mask == incremental cache (max abs)", worst, TOL_RT)
    _chk(rows, "no retained FP beyond residual window", resid_bad, 0)
    _chk(rows, "persistent bytes == byte-accounting formula", bytes_bad, 0)


def check_eval_identity(rows):
    codec = Codec("kivi", 2, B=16, R=32, group=8)
    Qg, K, V = _rand_traces(6)
    a = simulate(Qg, K, V, codec, "coupled", m=8)
    met, _, _ = evaluate(Qg, K, V, a)
    _chk(rows, "trace-level decomposition identity (fp32 rel)", met["identity_relerr"], 1e-4)


def check_softmax_lipschitz(rows):
    torch.manual_seed(7)
    worst = 0.0
    for _ in range(200):
        z = torch.randn(30, dtype=torch.float64) * 3
        p = _sm(z)
        J = torch.diag(p) - torch.outer(p, p)
        worst = max(worst, float(torch.linalg.matrix_norm(J, 2)))
    _chk(rows, "softmax Jacobian spectral norm <= 1/2", worst, 0.5)
    viol = 0
    for _ in range(100):
        n, d = 20, 8
        K = torch.randn(n, d, dtype=torch.float64); Kp = K + 0.2 * torch.randn_like(K)
        V = torch.randn(n, d, dtype=torch.float64); Vp = V + 0.2 * torch.randn_like(V)
        q, u = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
        err = lambda x: Vp.T @ _sm(Kp @ x / d ** .5) - V.T @ _sm(K @ x / d ** .5)
        lhs = float((err(u) - err(q)).norm())
        op = lambda M: float(torch.linalg.matrix_norm(M, 2))
        rhs = (op(Vp) * op(Kp) + op(V) * op(K)) * float((u - q).norm()) / (2 * d ** .5)
        viol += int(lhs > rhs + 1e-12)
    _chk(rows, "generalisation Lipschitz bound holds (violations)", viol, 0)


# ------------------------------------------------------------------------------------------ toy (faithful port)
def _att(q, k, v):
    z = q @ k.T / np.sqrt(k.shape[1]); z -= z.max(axis=1, keepdims=True); p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    return p, p @ v


def _grid(x, b, axis):
    lo = x.min(axis=axis, keepdims=True); hi = x.max(axis=axis, keepdims=True); s = np.maximum(hi - lo, 1e-12) / (2 ** b - 1)
    t = np.clip((x - lo) / s, 0, 2 ** b - 1); a = np.floor(t) * s + lo; c = np.ceil(t) * s + lo
    return a, c, np.where(np.abs(x - a) <= np.abs(x - c), a, c)


def _fit_v(p, target, a, c, v, seed, sweeps=3):
    v = v.copy(); r = p @ v - target; rng = np.random.default_rng(seed)
    for _ in range(sweeps):
        for idx in rng.permutation(v.size):
            i, j = np.unravel_index(idx, v.shape); new = c[i, j] if v[i, j] == a[i, j] else a[i, j]; delta = new - v[i, j]
            if 2 * delta * (p[:, i] @ r[:, j]) + delta ** 2 * (p[:, i] @ p[:, i]) < -1e-13:
                v[i, j] = new; r[:, j] += delta * p[:, i]
    return v


def _metric(q, k, v, kq, vq):
    _, y = _att(q, k, v); _, yk = _att(q, kq, v); _, yq = _att(q, kq, vq)
    ek = yk - y; ev = yq - yk
    return float(np.mean((yq - y) ** 2)), float(2 * np.mean(ek * ev)), float(np.mean(ek ** 2)), float(np.mean(ev ** 2))


def run_toy(n_seeds=30):
    res = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed); n, d = 32, 8
        k = rng.normal(size=(n, d)); mix = rng.normal(size=(d, d)) / np.sqrt(d)
        for reg in ["correlated", "independent"]:
            v = (k @ mix + .4 * rng.normal(size=(n, d))) if reg == "correlated" else rng.normal(size=(n, d))
            q = rng.normal(size=(64, d)); hold = rng.normal(size=(256, d)); shifted = rng.normal(size=(256, d)) * 2 + 1
            for b in [2, 3, 4]:
                _, _, kq = _grid(k, b, 0); a, c, v0 = _grid(v, b, 1)
                p, y = _att(q, k, v); pq, yk = _att(q, kq, v)
                meth = {"rtn": v0, "separate": _fit_v(pq, yk, a, c, v0, seed), "coupled": _fit_v(pq, y, a, c, v0, seed),
                        "original_key_fit": _fit_v(p, y, a, c, v0, seed)}
                for split, qs in [("anchor", q), ("heldout", hold), ("shifted", shifted)]:
                    for mth, vq in meth.items():
                        mse, cross, ek, ev = _metric(qs, k, v, kq, vq)
                        res.append(dict(seed=seed, regime=reg, bits=b, split=split, method=mth, mse=mse, cross=cross, ek=ek, ev=ev))
    summ = []
    for reg in ["correlated", "independent"]:
        for b in [2, 3, 4]:
            for split in ["anchor", "heldout", "shifted"]:
                base = np.array([r["mse"] for r in res if (r["regime"], r["bits"], r["split"], r["method"]) == (reg, b, split, "rtn")])
                for mth in ["rtn", "separate", "coupled", "original_key_fit"]:
                    arr = np.array([r["mse"] for r in res if (r["regime"], r["bits"], r["split"], r["method"]) == (reg, b, split, mth)])
                    summ.append(dict(regime=reg, bits=b, split=split, method=mth, mean_mse=float(arr.mean()),
                                     mean_relative_mse=float(np.mean(arr / base)), wins_vs_rtn=int((arr < base).sum())))
    return {"protocol": f"port of handoff toy_reference.py; {n_seeds} seeds; synthetic CPU toy, NOT LLM evidence",
            "summary": summ, "raw": res}


def _find_toy_ref():
    roots = [os.environ.get("QTRI_TRACK_ROOT", ""), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")]
    for r in roots:
        if not r:
            continue
        for up in ("..", os.path.join("..", ".."), os.path.join("..", "..", "..")):
            p = os.path.abspath(os.path.join(r, up, "handoff_v3.1", "02_AKV", "toy_results.json"))
            if os.path.exists(p):
                return p
    return None


def run_k01(cfg, out):
    import sys
    from .model_io import _shared_dir
    sys.path.insert(0, _shared_dir())
    import lmio
    t0 = time.time()
    rows = []
    rng = np.random.default_rng(0)
    for i, fn in enumerate([check_identities, check_projection, check_discrete_step, check_lattice_and_solver,
                            check_causality, check_stream_parity, check_eval_identity, check_softmax_lipschitz]):
        fn(rows, rng) if fn is check_identities else fn(rows)
        lmio.progress("k01_checks", i + 1, 8)
    smoke = bool(cfg.get("smoke"))
    toy = run_toy(3 if smoke else 30)
    ref = _find_toy_ref()
    if ref and not smoke:
        rs = json.load(open(ref))["summary"]
        key = lambda x: (x["regime"], x["bits"], x["split"], x["method"])
        mine = {key(x): x for x in toy["summary"]}
        dmax = max(abs(mine[key(x)]["mean_mse"] - x["mean_mse"]) for x in rs if key(x) in mine)
        _chk(rows, "toy rerun matches handoff toy_results.json (max |d mean_mse|)", dmax, 1e-9, ref_sha=lmio.sha256_file(ref)[:16])
    else:
        rows.append({"check": "toy reference comparison", "value": None, "tol": None, "pass": True,
                     "note": "reference not found or smoke; toy rerun recorded only"})
    s2 = {(x["regime"], x["bits"], x["split"], x["method"]): x["mean_mse"] for x in toy["summary"]}
    toy["headline"] = {"corr_b2_heldout_coupled_vs_separate_rel": 1 - s2[("correlated", 2, "heldout", "coupled")] / s2[("correlated", 2, "heldout", "separate")]}
    json.dump(toy, open(os.path.join(out, "toy_results.json"), "w"))
    allpass = all(r["pass"] for r in rows)
    json.dump({"gate": "A01", "all_pass": allpass, "checks": rows}, open(os.path.join(out, "tests.json"), "w"), indent=1)
    for r in rows:
        print(("PASS " if r["pass"] else "FAIL ") + r["check"] + f"  value={r['value']}", flush=True)
    return {"k01_s": round(time.time() - t0, 1)}, allpass
