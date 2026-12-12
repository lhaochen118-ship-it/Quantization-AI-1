"""C00 TC-C00-01..05: toy soundness & vacuity tests for the CQS certificate (float64, CPU).

For every component and for the composed 2-block model:
  * random in-domain cases: exact error vs certificate bound, ratio = bound / error;
  * adversarial counterexample search: projected gradient ascent on error/bound over the input perturbation
    (inside the declared ball) and, separately, over the quantized weights themselves (bound recomputed
    differentiably, since the certificate must hold for ANY W~);
  * out-of-domain probes that must be rejected (NOT_CERTIFIED).
A violation is err > bound*(1+REL_TOL) + ABS_TOL on an in-domain (certified) case.
"""
import csv, json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cqs_cert as cc
from cqs_cert import DT

REL_TOL, ABS_TOL = 1e-9, 1e-12
HEADS = [(2, 2, 32), (2, 1, 32), (4, 2, 16)]          # (H, Hkv, dh): MHA, MQA, GQA


def viol(err, bound):
    return err > bound * (1 + REL_TOL) + ABS_TOL


def base_cfg(gen, L=2):
    H, Hkv, dh = HEADS[int(torch.randint(len(HEADS), (1,), generator=gen))]
    eps = [1e-6, 1e-5][int(torch.randint(2, (1,), generator=gen))]
    return dict(d=64, T=16, F=128, L=L, H=H, Hkv=Hkv, dh=dh, eps=eps, rope_base=10000.0)


def pick(gen, seq):
    return seq[int(torch.randint(len(seq), (1,), generator=gen))]


def case_spec(gen):
    return dict(dist=pick(gen, ["gauss", "student"]), qk_temp=pick(gen, [1.0, 2.5]), bias=pick(gen, [False, True]),
                bits=pick(gen, [3, 4, 8]), group=pick(gen, [32, 64]), outlier=pick(gen, [False, True]),
                gamma_bits=pick(gen, [None] * 9 + [8]), bias_noise=pick(gen, [0.0, 0.0, 0.01]))


def stats(r):
    r = np.asarray([x for x in r if np.isfinite(x)], dtype=float)
    if r.size == 0:
        return dict(n=0)
    return dict(n=int(r.size), median=float(np.median(r)), p10=float(np.percentile(r, 10)),
                p90=float(np.percentile(r, 90)), max=float(r.max()), min=float(r.min()))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# =============================================================================== TC-C00-01 linear
def linear_case(gen):
    m, n = pick(gen, [(64, 64), (128, 64), (64, 128), (256, 64)])
    W = cc.rand_weight(m, n, gen, pick(gen, ["gauss", "student"]))
    b = 0.1 * torch.randn(m, dtype=DT, generator=gen)
    bits, group = pick(gen, [3, 4, 8]), pick(gen, [32, 64])
    Wq = cc.rtn_groupwise(W, bits, group)
    bq = b + pick(gen, [0.0, 0.01]) * torch.randn(m, dtype=DT, generator=gen)
    x = cc.make_input(1, n, gen, pick(gen, [False, True]))[0]
    e = torch.tensor(pick(gen, [0.0, 1e-3, 1e-2, 1e-1]) * float(x.norm()), dtype=DT)
    return dict(W=W, b=b, Wq=Wq, bq=bq, x=x, e=e, bits=bits, group=group, m=m, n=n)


def linear_eval(c, d, Wq=None):
    Wq = c["Wq"] if Wq is None else Wq
    err = (Wq @ (c["x"] + d) + c["bq"] - (c["W"] @ c["x"] + c["b"])).norm()
    B = cc.linear_bound(Wq, Wq - c["W"], c["bq"] - c["b"], c["x"], c["e"])           # L1
    return err, B


def test_linear(N, gen):
    rows = []
    for i in range(N):
        c = linear_case(gen)
        d = cc.rand_sphere((c["n"],), c["e"], gen) if c["e"] > 0 else torch.zeros(c["n"], dtype=DT)
        err, B = linear_eval(c, d)
        naive = cc.opnorm(c["Wq"]) * c["e"] + cc.opnorm(c["Wq"] - c["W"]) * c["x"].norm() + (c["bq"] - c["b"]).norm()
        rows.append(dict(case=i, m=c["m"], n=c["n"], bits=c["bits"], group=c["group"], e=float(c["e"]), err=float(err),
                         bound=float(B), ratio=float(B / err), ratio_naive_opnorm_dW=float(naive / err),
                         violation=bool(viol(err, B))))
    return rows


# =============================================================================== TC-C00-03 RMSNorm
def rms_case(gen, in_domain=True):
    d = 64
    x = cc.make_input(1, d, gen, pick(gen, [False, True]))[0] * pick(gen, [1e-2, 1.0, 30.0])
    g = torch.exp(0.3 * torch.randn(d, dtype=DT, generator=gen)) * pick(gen, [1.0, 1.0, -1.0])
    gq = cc.rtn_groupwise(g[None], 8, d)[0] if pick(gen, [False, True]) else g.clone()
    eps = pick(gen, [1e-6, 1e-5, 0.0])
    frac = pick(gen, [0.0, 1e-3, 1e-2, 1e-1, 0.3, 0.5]) if in_domain else pick(gen, [0.51, 0.8, 1.0, 1.5, 3.0])
    e = torch.tensor(frac * float(x.norm()), dtype=DT)
    return dict(x=x, g=g, gq=gq, eps=eps, e=e, frac=frac, d=d)


def rms_eval(c, d):
    err = (cc.rmsnorm(c["x"] + d, c["gq"], c["eps"]) - cc.rmsnorm(c["x"], c["g"], c["eps"])).norm()
    B, ok = cc.norm_bound(c["x"], c["e"], c["g"], c["gq"], c["eps"])                  # L3
    return err, B, bool(ok)


def test_rmsnorm(N, gen):
    rows = []
    while len(rows) < N:
        c = rms_case(gen, True)
        if float(c["e"]) == 0 and torch.equal(c["g"], c["gq"]):
            continue  # zero error, ratio undefined
        d = cc.rand_sphere((c["d"],), c["e"], gen) if c["e"] > 0 else torch.zeros(c["d"], dtype=DT)
        err, B, ok = rms_eval(c, d)
        smin = math.sqrt(max(float(c["x"].norm() - c["e"]), 0) ** 2 / c["d"] + c["eps"])
        cand = 2 * float(c["gq"].abs().max()) * float(c["e"]) / smin + float(((c["gq"] - c["g"]) * c["x"]).norm()) / math.sqrt(float(c["x"].norm()) ** 2 / c["d"] + c["eps"])
        rows.append(dict(case=len(rows), frac=c["frac"], eps=c["eps"], xnorm=float(c["x"].norm()), e=float(c["e"]),
                         gamma_quant=not torch.equal(c["g"], c["gq"]), certified=ok, err=float(err), bound=float(B),
                         ratio=float(B / err), ratio_candidate_2x=float(cand / float(err)), violation=bool(ok and viol(err, B))))
    return rows


def rms_out_of_domain(N, gen):
    """Every probe here is outside the declared domain and MUST return NOT_CERTIFIED."""
    rows = []
    for i in range(N):
        kind = pick(gen, ["ball_reaches_origin", "tiny_norm_token", "nonfinite"])
        c = rms_case(gen, in_domain=False)
        if kind == "tiny_norm_token":
            c["x"] = c["x"] / c["x"].norm() * 1e-9
            c["e"] = torch.tensor(1e-6, dtype=DT)
        if kind == "nonfinite":
            c["x"] = c["x"].clone(); c["x"][0] = float("nan")
        _, ok = cc.norm_bound(c["x"], c["e"], c["g"], c["gq"], c["eps"])
        rows.append(dict(probe=i, component="rmsnorm", kind=kind, frac=c["frac"], certified=bool(ok), correctly_rejected=not bool(ok)))
    return rows


# =============================================================================== softmax lemma (L6)
def softmax_case(gen):
    S = pick(gen, [2, 3, 8, 16, 64])
    z = torch.randn(S, dtype=DT, generator=gen) * pick(gen, [0.5, 2.0, 8.0])
    dz = torch.randn(S, dtype=DT, generator=gen) * pick(gen, [1e-3, 1e-2, 1e-1, 1.0, 5.0])
    return z, dz


def softmax_eval(z, dz):
    """Box form used by the certificate: only |dz_s| <= beta_s := |dz_s| is assumed (L6, L6b)."""
    P = torch.softmax(z, -1)
    err = (torch.softmax(z + dz, -1) - P).abs().sum()
    osc = dz.max() - dz.min()
    B = 2.0 * cc.softmax_box(P, dz.abs())["tv"]
    return err, B, osc


def test_softmax(N, gen):
    rows = []
    for i in range(N):
        z, dz = softmax_case(gen)
        err, B, osc = softmax_eval(z, dz)
        cand = min(2.0, math.expm1(2 * float(dz.abs().max())))          # brief's e^R - 1 with R = 2 max|dz|
        exact_osc = float(cc.softmax_l1_bound(osc))                      # L6 with the exact oscillation
        rows.append(dict(case=i, S=z.numel(), osc=float(osc), pmax=float(torch.softmax(z, -1).max()), err=float(err),
                         bound=float(B), ratio=float(B / err), ratio_candidate_expm1=float(cand / float(err)),
                         ratio_tanh_exact_osc=exact_osc / float(err),
                         violation=bool(viol(err, B) or viol(err, torch.tensor(exact_osc, dtype=DT)))))
    return rows


# =============================================================================== attention / MLP isolated
def layer_case(gen):
    cfg = base_cfg(gen, L=1)
    sp = case_spec(gen)
    params = cc.make_model(cfg, gen, sp["dist"], sp["qk_temp"], sp["bias"])
    qp = cc.quantize_params(params, sp["bits"], sp["group"], sp["bias_noise"], None, gen)
    X = cc.make_input(cfg["T"], cfg["d"], gen, sp["outlier"])
    n = cc.rmsnorm(X, params["blocks"][0]["g1"], cfg["eps"])
    frac = pick(gen, [0.0, 1e-3, 1e-2, 1e-1])
    en = frac * n.norm(dim=-1)
    return cfg, sp, params, qp, n, en, frac


def attn_eval(cfg, pc, pq, n, dn, en, variant="full"):
    out, aa = cc.attention(pc, n, cfg)
    outq, _ = cc.attention(pq, n + dn, cfg)
    err = (outq - out).norm(dim=-1)
    B = cc.attention_sublayer_bound(pc, pq, n, en, aa, cfg, variant)                 # L2b + L4-L8
    return err, B


def mlp_eval(pc, pq, n, dn, en, variant="full"):
    out, ma = cc.mlp(pc, n)
    outq, _ = cc.mlp(pq, n + dn)
    err = (outq - out).norm(dim=-1)
    B = cc.mlp_sublayer_bound(pc, pq, n, en, ma, variant)                            # L2b + L9-L10
    return err, B


def test_layer(N, gen, which):
    rows = []
    for i in range(N):
        cfg, sp, params, qp, n, en, frac = layer_case(gen)
        pc, pq = params["blocks"][0], qp["blocks"][0]
        dn = cc.rand_sphere(n.shape, en, gen)
        if which == "attention":
            err, B = attn_eval(cfg, pc, pq, n, dn, en)
            _, Bn = attn_eval(cfg, pc, pq, n, dn, en, "naive")
        else:
            err, B = mlp_eval(pc, pq, n, dn, en)
            _, Bn = mlp_eval(pc, pq, n, dn, en, "naive")
        for t in range(cfg["T"]):
            rows.append(dict(case=i, token=t, H=cfg["H"], Hkv=cfg["Hkv"], bits=sp["bits"], group=sp["group"],
                             dist=sp["dist"], qk_temp=sp["qk_temp"], bias=sp["bias"], frac=frac, err=float(err[t]),
                             bound=float(B[t]), ratio=float(B[t] / err[t]), ratio_naive=float(Bn[t] / err[t]),
                             violation=bool(viol(err[t], B[t]))))
    return rows


# =============================================================================== block / composed
def model_case(gen, L, stratum="prereg"):
    """stratum 'prereg': the pre-registered toy distribution (gating).  'llm_like' (diagnostic only, added after dev
    runs, never gating): clean residual input scaled x4 so block outputs are ~1/4 of the residual stream norm."""
    cfg = base_cfg(gen, L)
    sp = case_spec(gen)
    params = cc.make_model(cfg, gen, sp["dist"], sp["qk_temp"], sp["bias"])
    qp = cc.quantize_params(params, sp["bits"], sp["group"], sp["bias_noise"], sp["gamma_bits"], gen)
    X = cc.make_input(cfg["T"], cfg["d"], gen, sp["outlier"]) * (4.0 if stratum == "llm_like" else 1.0)
    frac = pick(gen, [0.0, 1e-3, 1e-2])
    rho = frac * X.norm(dim=-1)
    return cfg, sp, params, qp, X, rho, frac


def model_eval(cfg, params, qp, X, delta, rho, variant="full"):
    cert = cc.certify(params, qp, X, rho, cfg, variant)                              # Theorem T1
    yq, aq, xLq = cc.forward(qp, X + delta, cfg, keep=True)
    y, ac, xL = cc.forward(params, X, cfg, keep=True)
    # oracle domain ceiling: realised errors at every RMSNorm site vs the declared domain e <= (1-kappa)||x||.
    # Any sound certificate bound is >= the realised error, so if this fails no sound certificate can certify.
    worst = 0.0
    for a, b in zip(ac, aq):
        for key in ("x", "xm"):
            worst = max(worst, float(((b[key] - a[key]).norm(dim=-1) / a[key].norm(dim=-1)).max()))
    worst = max(worst, float(((xLq - xL).norm(dim=-1) / xL.norm(dim=-1)).max()))
    cert["oracle_domain_ok"] = worst <= 1 - cc.KAPPA
    cert["max_site_rel_err"] = worst
    return cert, (yq - y).norm(dim=-1), (xLq - xL).norm(dim=-1), y


def test_model(N, gen, L, tag, stratum="prereg"):
    """N attempted cases, all inside the stated input domain (any X, any W~, ||delta_t|| <= rho_t).
    NOT_CERTIFIED cases are kept as rows with bound = ratio = +inf (intent-to-treat, see PREREGISTRATION addendum)."""
    rows, cases = [], []
    pool = []
    for i in range(N):
        cfg, sp, params, qp, X, rho, frac = model_case(gen, L, stratum)
        delta = cc.rand_sphere(X.shape, rho, gen)
        with torch.no_grad():
            cert, err, err_res, y = model_eval(cfg, params, qp, X, delta, rho)
            certn = cc.certify(params, qp, X, rho, cfg, "naive")
        meta = dict(case=i, bits=sp["bits"], rho_frac=frac, dist=sp["dist"], qk_temp=sp["qk_temp"], group=sp["group"],
                    max_rel_err_out=float((err / y.norm(dim=-1)).max()),
                    max_rel_err_resid=float((err_res / X.norm(dim=-1)).max()), naive_certified=certn["certified"],
                    oracle_domain_ok=cert["oracle_domain_ok"], max_site_rel_err=cert["max_site_rel_err"])
        cases.append(dict(certified=cert["certified"], **meta))
        if cert["certified"] and len(pool) < 400:
            pool.append((cfg, sp, params, qp, X, rho, frac, stratum))
        for t in range(cfg["T"]):
            target_err = err[t] if tag == "composed" else err_res[t]
            if cert["certified"]:
                target_B = cert["B"][t] if tag == "composed" else cert["e_resid"][t]
                Bn = (certn["B"][t] if tag == "composed" else certn["e_resid"][t]) if certn["certified"] else float("inf")
                rows.append(dict(case=i, token=t, certified=True, H=cfg["H"], Hkv=cfg["Hkv"], eps=cfg["eps"],
                                 **{k: str(v) for k, v in sp.items()}, rho_frac=frac, err=float(target_err),
                                 bound=float(target_B), ratio=float(target_B / target_err), ratio_naive=float(Bn / target_err),
                                 err_resid=float(err_res[t]), bound_resid=float(cert["e_resid"][t]),
                                 rel_bound=float(cert["B"][t] / y[t].norm()), rel_err=float(err[t] / y[t].norm()),
                                 violation=bool(viol(target_err, target_B) or viol(err_res[t], cert["e_resid"][t]))))
            else:
                rows.append(dict(case=i, token=t, certified=False, H=cfg["H"], Hkv=cfg["Hkv"], eps=cfg["eps"],
                                 **{k: str(v) for k, v in sp.items()}, rho_frac=frac, err=float(target_err),
                                 bound=float("inf"), ratio=float("inf"), ratio_naive=float("inf"),
                                 err_resid=float(err_res[t]), bound_resid=float("inf"),
                                 rel_bound=float("inf"), rel_err=float(err[t] / y[t].norm()), violation=False))
    return rows, cases, pool


def stats_itt(r):
    """Quantiles that keep +inf (NOT_CERTIFIED) entries; no interpolation across inf."""
    r = np.asarray(r, dtype=float)
    if r.size == 0:
        return dict(n=0)
    q = lambda p: float(np.quantile(r, p, method="higher"))
    return dict(n=int(r.size), n_inf=int(np.isinf(r).sum()), median=q(0.5), p10=q(0.1), p90=q(0.9), max=float(r.max()),
                min=float(r.min()))


def model_out_of_domain(N, gen):
    rows = []
    for i in range(N):
        cfg, sp, params, qp, X, rho, frac = model_case(gen, 2)
        kind = pick(gen, ["tiny_norm_token", "huge_input_ball", "nonfinite_input"])
        if kind == "tiny_norm_token":
            t = int(torch.randint(cfg["T"], (1,), generator=gen))
            X[t] = X[t] / X[t].norm() * 1e-8
            rho = rho.clone(); rho[t] = 1e-6
        elif kind == "huge_input_ball":
            rho = 0.75 * X.norm(dim=-1)
        else:
            X = X.clone(); X[0, 0] = float("inf")
        with torch.no_grad():
            cert = cc.certify(params, qp, X, rho, cfg)
        rows.append(dict(probe=i, component="composed", kind=kind, certified=cert["certified"],
                         correctly_rejected=not cert["certified"]))
    return rows


# =============================================================================== adversarial search
def project_ball(d, r):
    nrm = d.norm(dim=-1, keepdim=True)
    return d * torch.clamp(r[..., None] / torch.clamp(nrm, min=1e-300), max=1.0)


def adv_search(kind, gen, steps=80, pool=()):
    """Returns a log row: max err/bound found (must be <= 1 within tolerance)."""
    best, n_eval, mode = 0.0, 0, None
    if kind == "linear":
        c = linear_case(gen)
        while float(c["e"]) == 0:
            c = linear_case(gen)
        mode = pick(gen, ["input", "input+weights"])
        d = cc.rand_sphere((c["n"],), c["e"], gen).requires_grad_(True)
        Wq = c["Wq"].clone().requires_grad_(mode == "input+weights")
        opt = torch.optim.Adam([d] + ([Wq] if mode == "input+weights" else []), lr=0.05 * float(c["e"]))
        for _ in range(steps):
            err, B = linear_eval(c, d, Wq)
            r = err / B
            best = max(best, float(r.detach())); n_eval += 1
            opt.zero_grad(); (-r).backward(); opt.step()
            with torch.no_grad():
                d.copy_(project_ball(d, c["e"]))
        err, B = linear_eval(c, d.detach(), Wq.detach()); best = max(best, float(err / B))
        return dict(component="linear", mode=mode, max_err_over_bound=best, evals=n_eval + 1, in_domain=True)
    if kind == "rmsnorm":
        c = rms_case(gen, True)
        while float(c["e"]) == 0:
            c = rms_case(gen, True)
        d = cc.rand_sphere((c["d"],), c["e"], gen).requires_grad_(True)
        opt = torch.optim.Adam([d], lr=0.05 * float(c["e"]))
        for _ in range(steps):
            err, B, ok = rms_eval(c, d)
            best = max(best, float(err / B)); n_eval += 1
            opt.zero_grad(); (-(err / B)).backward(); opt.step()
            with torch.no_grad():
                d.copy_(project_ball(d, c["e"]))
        return dict(component="rmsnorm", mode="input", max_err_over_bound=best, evals=n_eval, in_domain=ok)
    if kind == "softmax":
        z, dz = softmax_case(gen)
        dz = dz.clone().requires_grad_(True)
        opt = torch.optim.Adam([dz], lr=0.05 * float(dz.abs().max()) + 1e-3)
        for _ in range(steps):
            err, B, _ = softmax_eval(z, dz)
            best = max(best, float(err / B)); n_eval += 1
            opt.zero_grad(); (-(err / B)).backward(); opt.step()
        # analytic extremal construction (two-level shift) - the bound must be attained, not exceeded
        return dict(component="softmax_lemma", mode="logit_shift", max_err_over_bound=best, evals=n_eval, in_domain=True)
    if kind in ("attention", "swiglu"):
        cfg, sp, params, qp, n, en, frac = layer_case(gen)
        while frac == 0:
            cfg, sp, params, qp, n, en, frac = layer_case(gen)
        pc, pq = params["blocks"][0], qp["blocks"][0]
        mode = pick(gen, ["input", "input+weights"])
        dn = cc.rand_sphere(n.shape, en, gen).requires_grad_(True)
        keys = ("Wq", "Wk", "Wv", "Wo") if kind == "attention" else ("Wg", "Wu", "Wd")
        pq = {k: (v.clone().requires_grad_(mode == "input+weights") if k in keys else v) for k, v in pq.items()}
        wl = [pq[k] for k in keys] if mode == "input+weights" else []
        opt = torch.optim.Adam([{"params": [dn], "lr": 0.05 * float(en.mean())}] + ([{"params": wl, "lr": 2e-3}] if wl else []))
        f = (lambda: attn_eval(cfg, pc, pq, n, dn, en)) if kind == "attention" else (lambda: mlp_eval(pc, pq, n, dn, en))
        for _ in range(steps):
            err, B = f()
            r = err / B
            best = max(best, float(r.max())); n_eval += 1
            opt.zero_grad(); (-(r.max() + r.mean())).backward(); opt.step()
            with torch.no_grad():
                dn.copy_(project_ball(dn, en))
        return dict(component=kind, mode=mode, max_err_over_bound=best, evals=n_eval, in_domain=True)
    if kind in ("composed", "composed_weights"):
        mode = "input" if kind == "composed" else "input+weights"
        # base case: a CERTIFIED case drawn from the random-test pools (prereg first, llm_like if needed)
        cands = [c for c in pool if (mode == "input+weights" or c[6] > 0)]
        pre = [c for c in cands if c[7] == "prereg"]
        src_ = pre if (pre and (mode == "input+weights" or len(pre) >= 5)) else cands
        cfg, sp, params, qp, X, rho, frac, stratum = src_[int(torch.randint(len(src_), (1,), generator=gen))]
        qp = {"blocks": [dict(b) for b in qp["blocks"]], "gf": qp["gf"]}
        tries = 1
        delta = cc.rand_sphere(X.shape, rho, gen).requires_grad_(frac > 0)
        if mode == "input+weights":
            for b in qp["blocks"]:
                for k in cc.QUANT_KEYS:
                    b[k] = b[k].clone().requires_grad_(True)
            wl = [b[k] for b in qp["blocks"] for k in cc.QUANT_KEYS]
        else:
            wl = []
        groups = ([{"params": [delta], "lr": 0.05 * float(rho.mean())}] if frac > 0 else []) + ([{"params": wl, "lr": 2e-3}] if wl else [])
        opt = torch.optim.Adam(groups)
        y = cc.forward(params, X, cfg)
        if mode == "input":
            with torch.no_grad():
                cert = cc.certify(params, qp, X, rho, cfg)
            Bfix = cert["B"]
        left_domain = False
        for _ in range(steps):
            if mode == "input":
                B = Bfix
            else:
                cert = cc.certify(params, qp, X, rho, cfg)
                if not cert["certified"]:
                    left_domain = True
                    break
                B = cert["B"]
            err = (cc.forward(qp, X + delta, cfg) - y).norm(dim=-1)
            r = err / B
            best = max(best, float(r.max())); n_eval += 1
            opt.zero_grad(); (-(r.max() + r.mean())).backward()
            for g_ in opt.param_groups:
                for p_ in g_["params"]:
                    if p_.grad is not None:
                        p_.grad.nan_to_num_(0.0, 0.0, 0.0)
            opt.step()
            if frac > 0:
                with torch.no_grad():
                    delta.copy_(project_ball(delta, rho))
        return dict(component="composed", mode=mode, max_err_over_bound=best, evals=n_eval, in_domain=n_eval > 0,
                    left_domain_during_search=left_domain,
                    bits=sp["bits"], rho_frac=frac, stratum=stratum)
    raise ValueError(kind)


def softmax_extremal_check(gen, N=200):
    """L6 tightness: two-level shift with optimal mass attains 2 tanh(R/4) (up to the mass discretisation)."""
    worst = 0.0
    for _ in range(N):
        R = float(torch.rand(1, generator=gen)) * 6 + 1e-3
        S = 4000
        m = 1.0 / (1.0 + math.exp(R / 2))  # mass that is shifted up by R (from p_A e^R... see proof)
        k = max(1, int(round(m * S)))
        z = torch.zeros(S, dtype=DT)
        dz = torch.zeros(S, dtype=DT); dz[:k] = R
        err, B, _ = softmax_eval(z, dz)
        worst = max(worst, float(err / B))
    return worst


# =============================================================================== driver
def run_all(out_dir, seed, n_random=2000, n_adv_comp=60, n_adv_composed=120, n_ood=300, steps=80, n_llm=500,
            steps_composed=40, log=print):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    res, raw = {}, {}
    pool = []
    t0 = time.time()
    for name, fn in [("linear", lambda: test_linear(n_random, gen)), ("rmsnorm", lambda: test_rmsnorm(n_random, gen)),
                     ("softmax_lemma", lambda: test_softmax(n_random, gen))]:
        rows = fn(); raw[name] = rows
        res[name] = dict(ratio=stats([r["ratio"] for r in rows]), n_cases=len(rows),
                         violations=int(sum(r["violation"] for r in rows)))
        if name == "linear":
            res[name]["ratio_e_gt0"] = stats([r["ratio"] for r in rows if r["e"] > 0])
        if name == "rmsnorm":
            res[name]["ratio_gamma_unquantized"] = stats([r["ratio"] for r in rows if not r["gamma_quant"]])
        alt = [k for k in rows[0] if k.startswith("ratio_") ]
        for k in alt:
            res[name][k] = stats([r[k] for r in rows])
        log(f"{name}: {res[name]['ratio']} viol={res[name]['violations']} t={time.time()-t0:.0f}s")
    for name in ("attention", "swiglu"):
        rows = test_layer(n_random, gen, name); raw[name] = rows
        res[name] = dict(ratio=stats([r["ratio"] for r in rows]), ratio_naive=stats([r["ratio_naive"] for r in rows]),
                         n_cases=n_random, n_pairs=len(rows), violations=int(sum(r["violation"] for r in rows)))
        for f in (0.0, 1e-3, 1e-2, 1e-1):   # input-error stratum (frac = 0: local split makes the bound exact)
            res[name][f"ratio_frac{f}"] = stats([r["ratio"] for r in rows if r["frac"] == f])
        res[name]["ratio_frac_gt0"] = stats([r["ratio"] for r in rows if r["frac"] > 0])
        for qt in (1.0, 2.5):
            res[name][f"ratio_qk{qt}"] = stats([r["ratio"] for r in rows if r["qk_temp"] == qt])
        log(f"{name}: {res[name]['ratio']} viol={res[name]['violations']} t={time.time()-t0:.0f}s")
    for name, L, strat, N in (("block", 1, "prereg", n_random), ("composed", 2, "prereg", n_random),
                              ("composed_llm_like", 2, "llm_like", n_llm)):
        rows, cases, pool_ = test_model(N, gen, L, "block" if name == "block" else "composed", strat)
        if name != "block":
            pool += pool_
        raw[name] = rows; raw[name + "_cases"] = cases
        cert_rows = [r for r in rows if r["certified"]]
        ncert = sum(c["certified"] for c in cases)
        res[name] = dict(stratum=strat, n_cases_attempted=len(cases), n_cases_certified=ncert, coverage=ncert / len(cases),
                         naive_coverage=sum(c["naive_certified"] for c in cases) / len(cases),
                         oracle_coverage_ceiling=sum(c["oracle_domain_ok"] for c in cases) / len(cases),
                         ratio_itt=stats_itt([r["ratio"] for r in rows]),
                         ratio_certified_only=stats([r["ratio"] for r in cert_rows]),
                         ratio_naive_itt=stats_itt([r["ratio_naive"] for r in rows]),
                         n_pairs=len(rows), violations=int(sum(r["violation"] for r in rows)))
        res[name]["rel_bound_over_output_norm_certified"] = stats([r["rel_bound"] for r in cert_rows])
        res[name]["rel_err_over_output_norm"] = stats([r["rel_err"] for r in rows])
        res[name]["true_max_rel_resid_err_by_bits"] = {b: stats([c["max_rel_err_resid"] for c in cases if c["bits"] == b]) for b in (3, 4, 8)}
        for b in (3, 4, 8):
            sub = [c for c in cases if c["bits"] == b]
            res[name][f"coverage_bits{b}"] = sum(c["certified"] for c in sub) / max(1, len(sub))
            res[name][f"oracle_ceiling_bits{b}"] = sum(c["oracle_domain_ok"] for c in sub) / max(1, len(sub))
            res[name][f"ratio_itt_bits{b}"] = stats_itt([r["ratio"] for r in rows if r["bits"] == str(b)])
            res[name][f"ratio_certified_bits{b}"] = stats([r["ratio"] for r in cert_rows if r["bits"] == str(b)])
        for f in (0.0, 0.001, 0.01):
            sub = [c for c in cases if c["rho_frac"] == f]
            res[name][f"coverage_rho{f}"] = sum(c["certified"] for c in sub) / max(1, len(sub))
            res[name][f"ratio_certified_rho{f}"] = stats([r["ratio"] for r in cert_rows if r["rho_frac"] == f])
        for qt in (1.0, 2.5):
            sub = [c for c in cases if c["qk_temp"] == qt]
            res[name][f"coverage_qk{qt}"] = sum(c["certified"] for c in sub) / max(1, len(sub))
        if cert_rows:
            res[name]["residual_stream_ratio_certified"] = stats([r["bound_resid"] / r["err_resid"] for r in cert_rows])
        log(f"{name}: cov={ncert}/{len(cases)} itt={res[name]['ratio_itt']} cert-only={res[name]['ratio_certified_only']} "
            f"viol={res[name]['violations']} t={time.time()-t0:.0f}s")
    # out-of-domain
    ood = rms_out_of_domain(n_ood, gen) + model_out_of_domain(n_ood, gen)
    raw["out_of_domain"] = ood
    res["out_of_domain"] = dict(n=len(ood), correctly_rejected=int(sum(r["correctly_rejected"] for r in ood)))
    log(f"ood: {res['out_of_domain']} t={time.time()-t0:.0f}s")
    # adversarial
    adv = []
    for kind, n in [("linear", n_adv_comp), ("rmsnorm", n_adv_comp), ("softmax", n_adv_comp), ("attention", n_adv_comp),
                    ("swiglu", n_adv_comp), ("composed", n_adv_composed // 2), ("composed_weights", n_adv_composed - n_adv_composed // 2)]:
        for j in range(n):
            r = adv_search(kind, gen, steps_composed if kind.startswith("composed") else steps, pool)
            r["search_id"] = len(adv)
            r["violation"] = bool(r["in_domain"] and r["max_err_over_bound"] > 1 + REL_TOL + 1e-9)
            adv.append(r)
        log(f"adv {kind}: n={n} max err/bound={max(a['max_err_over_bound'] for a in adv if a['component']==(kind if kind!='softmax' else 'softmax_lemma') or (kind.startswith('composed') and a['component']=='composed')):.4f} t={time.time()-t0:.0f}s")
    raw["adversarial"] = adv
    res["adversarial"] = {}
    for comp in ("linear", "rmsnorm", "softmax_lemma", "attention", "swiglu", "composed"):
        sub = [a for a in adv if a["component"] == comp]
        res["adversarial"][comp] = dict(n_searches=len(sub), n_in_domain=sum(a["in_domain"] for a in sub),
                                        max_err_over_bound=max(a["max_err_over_bound"] for a in sub if a["in_domain"]),
                                        violations=int(sum(a["violation"] for a in sub)))
    res["softmax_extremal_attainment"] = softmax_extremal_check(gen)
    res["runtime_s"] = time.time() - t0
    # dump
    for k, rows in raw.items():
        write_csv(os.path.join(out_dir, f"raw_{k}.csv"), rows)
    json.dump(res, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    run_all(out, 0, n_random=n, n_adv_comp=5, n_adv_composed=6, n_ood=20, steps=20, n_llm=n, steps_composed=10)
