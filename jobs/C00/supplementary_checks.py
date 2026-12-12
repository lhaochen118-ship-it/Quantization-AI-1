"""C00 supplementary checks (run after the main test phase; writes into the same run dir).

Why: in the main run the composed 'input+weights' adversarial search left the certified domain after its first
Adam step in all 60 searches (lr 2e-3 on every weight), so it evaluated only the base point - a harness defect,
not a result. This script re-runs that search with a backtracking step rule that stays inside the certified
domain, and adds the exact-oscillation attainment check of Lemma L6 (the main run's 'softmax_extremal_attainment'
measured the BOX form L6b, which cannot be attained by a two-level shift because it ignores signs).
Seeds differ from the main run.  No criterion or threshold is changed.
"""
import csv, json, math, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cqs_cert as cc
import toy_certificate_tests as tt
from cqs_cert import DT

SEED = 20261213


def l6_attainment(gen, N=200):
    worst, rows = 0.0, []
    for _ in range(N):
        R = float(torch.rand(1, generator=gen)) * 6 + 1e-3
        S = 4000
        m = 1.0 / (1.0 + math.exp(R / 2))
        k = max(1, int(round(m * S)))
        z = torch.zeros(S, dtype=DT)
        dz = torch.zeros(S, dtype=DT); dz[:k] = R
        P = torch.softmax(z, -1)
        err = (torch.softmax(z + dz, -1) - P).abs().sum()
        B = cc.softmax_l1_bound(dz.max() - dz.min())        # L6 with the exact oscillation
        worst = max(worst, float(err / B))
        rows.append(float(err / B))
    return worst, rows


def certified_case(gen, stratum, need_rho):
    tries = 0
    while True:
        tries += 1
        cfg, sp, params, qp, X, rho, frac = tt.model_case(gen, 2, stratum)
        if need_rho and frac == 0:
            continue
        with torch.no_grad():
            if cc.certify(params, qp, X, rho, cfg)["certified"]:
                return cfg, sp, params, qp, X, rho, frac, tries
        if tries > 2000:
            return None


def weights_search(gen, stratum, need_rho, steps=25, lr0=2e-4):
    got = certified_case(gen, stratum, need_rho)
    if got is None:
        return None
    cfg, sp, params, qp, X, rho, frac, tries = got
    qp = {"blocks": [dict(b) for b in qp["blocks"]], "gf": qp["gf"]}
    for b in qp["blocks"]:
        for k in cc.QUANT_KEYS:
            b[k] = b[k].clone().requires_grad_(True)
    wl = [b[k] for b in qp["blocks"] for k in cc.QUANT_KEYS]
    delta = cc.rand_sphere(X.shape, rho, gen).requires_grad_(frac > 0)
    y = cc.forward(params, X, cfg)
    lr = lr0
    best, accepted, rejected, n_eval = 0.0, 0, 0, 0
    for _ in range(steps):
        cert = cc.certify(params, qp, X, rho, cfg)
        if not cert["certified"]:
            break  # cannot happen at an accepted point (checked below); kept as a guard
        err = (cc.forward(qp, X + delta, cfg) - y).norm(dim=-1)
        r = err / cert["B"]
        best = max(best, float(r.max().detach())); n_eval += 1
        params_ = wl + ([delta] if frac > 0 else [])
        for p_ in params_:
            p_.grad = None
        (-(r.max() + r.mean())).backward()
        with torch.no_grad():
            saved = [p_.detach().clone() for p_ in params_]
            for p_ in wl:
                g = torch.nan_to_num(p_.grad, 0.0, 0.0, 0.0)
                p_.add_(lr * torch.sign(g))                     # signed-gradient ascent on the weights
            if frac > 0:
                g = torch.nan_to_num(delta.grad, 0.0, 0.0, 0.0)
                delta.add_(0.1 * rho[:, None] * g / (g.norm(dim=-1, keepdim=True) + 1e-300))
                delta.copy_(tt.project_ball(delta, rho))
            ok = cc.certify(params, qp, X, rho, cfg)["certified"]
            if ok:
                accepted += 1
            else:                                             # backtrack: restore and halve the step
                for p_, s_ in zip(params_, saved):
                    p_.copy_(s_)
                rejected += 1
                lr /= 2
    return dict(component="composed", mode="input+weights(backtracking)" if frac > 0 else "weights(backtracking)",
                stratum=stratum, bits=sp["bits"], rho_frac=frac, base_case_tries=tries, evals=n_eval,
                accepted_steps=accepted, rejected_steps=rejected, final_lr=lr, max_err_over_bound=best,
                violation=bool(best > 1 + 1e-9 + 1e-9))


def main(stamp):
    torch.set_num_threads(1)
    d = os.path.join(os.path.dirname(os.path.dirname(HERE)), "runs", "C00", stamp)
    gen = torch.Generator().manual_seed(SEED)
    t0 = time.time()
    worst, l6rows = l6_attainment(gen)
    rows = []
    for stratum, need_rho, n in (("prereg", False, 25), ("llm_like", True, 25)):
        for _ in range(n):
            r = weights_search(gen, stratum, need_rho)
            if r is not None:
                rows.append(r)
                print(f"[{time.time()-t0:.0f}s] {r['stratum']} {r['mode']} evals={r['evals']} acc={r['accepted_steps']} "
                      f"max err/bound={r['max_err_over_bound']:.4f}", flush=True)
    keys = list(rows[0].keys())
    with open(os.path.join(d, "raw_adversarial_composed_weights_supp.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    eff = [r for r in rows if r["accepted_steps"] > 0]
    out = dict(seed=SEED, l6_exact_osc_attainment_max=worst, l6_attainment_min=min(l6rows),
               composed_weights_supp=dict(n_searches=len(rows), n_effective=len(eff),
                                          mean_accepted_steps=sum(r["accepted_steps"] for r in rows) / len(rows),
                                          max_err_over_bound=max(r["max_err_over_bound"] for r in rows),
                                          violations=int(sum(r["violation"] for r in rows)),
                                          by_stratum={s: dict(n=sum(1 for r in rows if r["stratum"] == s),
                                                              max_err_over_bound=max([r["max_err_over_bound"] for r in rows if r["stratum"] == s] or [0]))
                                                      for s in ("prereg", "llm_like")}),
               runtime_s=time.time() - t0)
    json.dump(out, open(os.path.join(d, "supplementary_results.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
