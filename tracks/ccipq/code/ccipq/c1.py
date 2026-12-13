"""Synthetic estimator experiments: C0-02 dev validation (worlds 1000-1011) and C1-01 held-out falsification
(worlds 9000-9035). One call = one world; rows are appended to jsonl files in `out` (crash-safe)."""
import os
import time

import numpy as np

from . import synth
from . import estimator as E
from .common import append_jsonl, spearman

DEV_SEEDS = list(range(1000, 1012))
HELDOUT_SEEDS = list(range(9000, 9036))
LAM_GRID = (1e-4, 1e-3, 1e-2)
SHIFT_PI = (0.05, 0.15, 0.30, 0.50)
B = 1000
TEMPLATE_LEVELS = 8
UNSEEN_TEMPLATES = (6, 7)


def regime_for(seed):
    if seed in HELDOUT_SEEDS:
        return synth.REGIMES[(seed - HELDOUT_SEEDS[0]) % 3]
    if seed in DEV_SEEDS:
        return synth.REGIMES[(seed - DEV_SEEDS[0]) % 3]
    return None


def world_for(seed):
    return synth.make_world(seed, regime=regime_for(seed))


def deq_obs(q, alloc):
    """Map quantized bin indices back to representative native levels (fixed-readout features)."""
    if alloc is None:
        return q.copy()
    out = np.empty_like(q)
    for g in range(q.shape[1]):
        out[:, g] = synth.dequant_level(alloc[g])[q[:, g]]
    return out


# --------------------------------------------------------------------------------------------- core estimation
class SourceData:
    def __init__(self, world, s, n, tag):
        self.z, self.y = synth.sample(world, s, n, tag)
        self.n = n
        self.folds = E.fold_ids(n, f"{world.seed}:{s}:{tag}")


def estimate_source(world, sd, s, configs, probe, lam, tag, with_fixed=True, boot=True):
    """For source s: cross-fitted per-example NLL for FP and each config. Returns dict with arrays."""
    C = synth.C
    Xfp = E.features(sd.z, None, probe)
    fp_models = E.fit_folds(Xfp, sd.y, C, lam, sd.folds)
    LPfp = E.apply_folds(fp_models, Xfp, sd.folds, C)
    nll_fp = E.nll_from_lp(LPfp, sd.y)
    marg = E.crossfit_marginal(sd.y, C, sd.folds)
    res = {"nll_fp": nll_fp, "marg": marg, "acc_fp": (LPfp.argmax(1) == sd.y).astype(float), "cfg": {}}
    Pfp = np.exp(LPfp)
    for a in configs:
        q = synth.quantize_obs(world, sd.z, a, f"{tag}:{s}")
        Xq = E.features(q, a, probe)
        LPq, _ = E.crossfit(Xq, sd.y, C, lam, sd.folds)
        r = {"nll": E.nll_from_lp(LPq, sd.y), "acc": (LPq.argmax(1) == sd.y).astype(float)}
        if with_fixed:
            LPfix = E.apply_folds(fp_models, E.features(deq_obs(q, a), None, probe), sd.folds, C)
            r["kl_fixed"] = (Pfp * (LPfp - LPfix)).sum(1)
            r["nll_fixed"] = E.nll_from_lp(LPfix, sd.y)
        res["cfg"][a] = r
    return res


def summarize_cell(est, a, idx):
    nll_fp, marg = est["nll_fp"], est["marg"]
    r = est["cfg"][a]
    dvec = r["nll"] - nll_fp
    ifp = marg - nll_fp
    D = float(dvec.mean())
    Ifp = float(ifp.mean())
    out = {"D_hat": D, "I_fp_hat": Ifp, "l_hat": D / max(Ifp, 1e-6),
           "acc_drop": float(est["acc_fp"].mean() - r["acc"].mean())}
    if idx is not None:
        lo, hi, _ = E.boot_mean_ci(dvec, idx)
        llo, lhi, _ = E.boot_ratio(dvec, ifp, idx)
        out.update(D_lo=lo, D_hi=hi, l_lo=llo, l_hi=lhi)
    if "kl_fixed" in r:
        out["kl_fixed"] = float(r["kl_fixed"].mean())
        out["ce_fixed_rise"] = float((r["nll_fixed"] - nll_fp).mean())
    return out


def pooled_estimates(world, sds, configs, probe, lam, tag, pi):
    """S-blind pooled probe on all sources (weights pi_s / n_s): normalised pooled info drop and pooled fixed-readout
    KL / CE rise per config (InfoQ-style and FidelityQ-style pooled proxies)."""
    C = synth.C
    z = np.concatenate([sd.z for sd in sds])
    y = np.concatenate([sd.y for sd in sds])
    sw = np.concatenate([np.full(sd.n, pi[s] / sd.n) for s, sd in enumerate(sds)])
    sw = sw / sw.mean()
    folds = E.fold_ids(len(y), f"{world.seed}:pooled:{tag}")
    Xfp = E.features(z, None, probe)
    fpm = E.fit_folds(Xfp, y, C, lam, folds, sw=sw)
    LPfp = E.apply_folds(fpm, Xfp, folds, C)
    nll_fp = E.nll_from_lp(LPfp, y)
    marg = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        cnt = np.bincount(y[tr], weights=sw[tr], minlength=C) + 0.5
        marg[te] = -np.log((cnt / cnt.sum())[y[te]])
    Ifp = float(np.average(marg - nll_fp, weights=sw))
    Pfp = np.exp(LPfp)
    out = {}
    for a in configs:
        q = np.concatenate([synth.quantize_obs(world, sd.z, a, f"{tag}:{s}") for s, sd in enumerate(sds)])
        Xq = E.features(q, a, probe)
        qm = E.fit_folds(Xq, y, C, lam, folds, sw=sw)
        LPq = E.apply_folds(qm, Xq, folds, C)
        nll_q = E.nll_from_lp(LPq, y)
        LPfix = E.apply_folds(fpm, E.features(deq_obs(q, a), None, probe), folds, C)
        kl = (Pfp * (LPfp - LPfix)).sum(1)
        D = float(np.average(nll_q - nll_fp, weights=sw))
        out[a] = {"pooled_l": D / max(Ifp, 1e-6), "pooled_D": D,
                  "pooled_kl": float(np.average(kl, weights=sw)),
                  "pooled_ce_fixed": float(np.average(E.nll_from_lp(LPfix, y) - nll_fp, weights=sw))}
    return out


def exact_table(world, configs):
    tab = {}
    for s in range(len(synth.SOURCES)):
        Ifp = synth.exact_info(world, s, None)
        for a in configs:
            Iq = synth.exact_info(world, s, a)
            tab[(a, s)] = {"I_fp": Ifp, "I_q": Iq, "D": Ifp - Iq, "l": (Ifp - Iq) / max(Ifp, 1e-9)}
    return tab


def additive_choice(world, base_tab, single_tab, score="minimax", pooled=None):
    """Exhaustive argmin over feasible allocations of an additive estimate built from single-group swaps.
    base_tab[s] = l_hat(base, s); single_tab[(g, b, s)] = l_hat(base with g->b, s) - l_hat(base, s).
    score: minimax (max_s), average (sum_s pi_s), pooled (uses pooled dict {('base',) : v, (g,b): delta})."""
    best, bestkey = None, None
    S = len(synth.SOURCES)
    for a in synth.feasible_allocs():
        if score == "pooled":
            v = pooled["base"] + sum(pooled[(g, a[g])] for g in range(synth.G) if a[g] != 3)
            key = (v, 0.0, a)
        else:
            ls = [base_tab[s] + sum(single_tab[(g, a[g], s)] for g in range(synth.G) if a[g] != 3) for s in range(S)]
            if score == "minimax":
                key = (max(ls), sum(ls), a)
            else:
                key = (float(np.dot(world.pi, ls)), max(ls), a)
        if bestkey is None or key < bestkey:
            best, bestkey = a, key
    return best


def worst_exact(world, a, cache):
    if a not in cache:
        cache[a] = max(((synth.exact_info(world, s, None) - synth.exact_info(world, s, a)) /
                        max(synth.exact_info(world, s, None), 1e-9)) for s in range(len(synth.SOURCES)))
    return cache[a]


# --------------------------------------------------------------------------------------------- jobs
def run_world(seed, out, mode, lam_sel=None, ns=(128, 512, 2048), log=print):
    """mode='dev' (C0-02) or 'heldout' (C1-01)."""
    t0 = time.time()
    world = world_for(seed)
    S = len(synth.SOURCES)
    rank = synth.rank_allocs(seed, 16)
    singles = synth.single_perturbations()
    allcfg = list(dict.fromkeys(rank + singles))
    ex = exact_table(world, allcfg)
    append_jsonl(os.path.join(out, "worlds.jsonl"), {"world": seed, "mode": mode, **world.meta,
                 "I_fp_exact": [ex[(rank[0], s)]["I_fp"] for s in range(S)],
                 "H_y_exact": [synth.exact_hy(world, s) for s in range(S)]})
    lam = dict(lam_sel or {"ord": 1e-3, "onehot": 1e-3, "pair": 1e-3})

    def cells(n, probe, variant, configs, tag, pi=None, boot=True, with_pooled=False, sizes=None):
        sds = [SourceData(world, s, (sizes[s] if sizes else n), f"{tag}") for s in range(S)]
        rows = []
        ests = {}
        for s in range(S):
            est = estimate_source(world, sds[s], s, configs, probe, lam[probe], tag)
            ests[s] = est
            idx = E.boot_idx(sds[s].n, B, f"{seed}:{s}:{tag}") if boot else None
            for a in configs:
                r = summarize_cell(est, a, idx)
                e = ex[(a, s)] if (a, s) in ex else None
                rows.append({"world": seed, "mode": mode, "regime": world.regime, "gamma": world.gamma,
                             "class_bias": world.class_bias, "n": sds[s].n, "probe": probe, "variant": variant,
                             "alloc": list(a), "source": s, "in_rank": a in rank,
                             "exact_D": e["D"], "exact_l": e["l"], "exact_I_fp": e["I_fp"], **r})
        if with_pooled:
            pl = pooled_estimates(world, sds, configs, probe, lam[probe], tag, pi or world.pi)
            for r in rows:
                r.update(pl[tuple(r["alloc"])])
        for r in rows:
            append_jsonl(os.path.join(out, "cells.jsonl"), r)
        return rows

    if mode == "devlam":
        # C0-02 lambda selection at n=512 (all probes; FP + 16 rank allocations x 4 sources)
        for probe in E.PROBES:
            sds = [SourceData(world, s, 512, "lamsel") for s in range(S)]
            for lm in LAM_GRID:
                ces = []
                for s in range(S):
                    for a in [None] + rank:
                        q = synth.quantize_obs(world, sds[s].z, a, f"lamsel:{s}")
                        LP, _ = E.crossfit(E.features(q, a, probe), sds[s].y, synth.C, lm, sds[s].folds)
                        ces.append(float(E.nll_from_lp(LP, sds[s].y).mean()))
                append_jsonl(os.path.join(out, "lamsel.jsonl"), {"world": seed, "probe": probe, "lam": lm,
                                                                 "mean_ce": float(np.mean(ces)), "n_cells": len(ces)})
        log(f"[c1] devlam world {seed} done {time.time() - t0:.0f}s")
        return
    if mode == "dev":
        cells(2048, "onehot", "main", rank, "dev-main")
        log(f"[c1] dev world {seed} done {time.time() - t0:.0f}s")
        return

    # ---------------- held-out (C1-01)
    dec_cache = {}
    for n in ns:
        rows = cells(n, "onehot", "main", allcfg, f"main-{n}", with_pooled=(n == 2048))
        if n == 2048:
            decisions(world, seed, rows, out, "main", dec_cache, mode)
        log(f"[c1] world {seed} n={n} {time.time() - t0:.0f}s")
    for probe in ("ord", "pair"):  # T10 capacity at n=512
        cells(512, probe, "capacity", rank, f"cap-{probe}", boot=False)
    # T12 source-proportion shift (minority 5 %) with pooled proxies
    sizes = [max(16, int(round(p * 2048))) for p in SHIFT_PI]
    rows = cells(None, "onehot", "shift_pi", allcfg, "shift", pi=SHIFT_PI, with_pooled=True, sizes=sizes)
    decisions(world, seed, rows, out, "shift_pi", dec_cache, mode, pi=SHIFT_PI)
    # T12 unseen-template shift
    unseen_template(world, seed, rank, ex, lam["onehot"], out, mode)
    # zero-leakage permutation null + in-sample canary
    perm_null(world, seed, lam["onehot"], out, mode)
    # sampling variance replicates
    if seed < HELDOUT_SEEDS[0] + 6:
        for rep in (1, 2, 3):
            cells(512, "onehot", f"rep{rep}", rank, f"rep{rep}-512", boot=False)
    log(f"[c1] world {seed} done {time.time() - t0:.0f}s")


def decisions(world, seed, rows, out, variant, cache, mode, pi=None):
    S = len(synth.SOURCES)
    base = (3,) * synth.G
    lh = {(tuple(r["alloc"]), r["source"]): r["l_hat"] for r in rows}
    base_tab = {s: lh[(base, s)] for s in range(S)}
    single = {}
    pooled = {"base": rows[[i for i, r in enumerate(rows) if tuple(r["alloc"]) == base][0]]["pooled_l"]}
    pl = {tuple(r["alloc"]): r["pooled_l"] for r in rows}
    for g in range(synth.G):
        for b in synth.BITS:
            a = list(base)
            a[g] = b
            a = tuple(a)
            for s in range(S):
                single[(g, b, s)] = 0.0 if b == 3 else lh[(a, s)] - base_tab[s]
            pooled[(g, b)] = 0.0 if b == 3 else pl[a] - pooled["base"]
    w = world if pi is None else _with_pi(world, pi)
    a_c = additive_choice(w, base_tab, single, "minimax")
    a_avg = additive_choice(w, base_tab, single, "average")
    a_p = additive_choice(w, base_tab, single, "pooled", pooled)
    fe = synth.feasible_allocs()
    Ws = {a: worst_exact(world, a, cache) for a in fe}
    a_star = min(fe, key=lambda a: (Ws[a], a))
    rec = {"world": seed, "mode": mode, "variant": variant, "regime": world.regime, "gamma": world.gamma,
           "a_c": list(a_c), "a_p": list(a_p), "a_avg": list(a_avg), "a_star": list(a_star),
           "W_c": Ws[a_c], "W_p": Ws[a_p], "W_avg": Ws[a_avg], "W_star": Ws[a_star], "W_u3": Ws[base]}
    # per-source exact losses of the chosen allocations (hidden-sacrifice check)
    for k, a in (("c", a_c), ("p", a_p), ("avg", a_avg), ("u3", base)):
        rec[f"l_{k}"] = [(synth.exact_info(world, s, None) - synth.exact_info(world, s, a)) /
                         max(synth.exact_info(world, s, None), 1e-9) for s in range(S)]
    append_jsonl(os.path.join(out, "decisions.jsonl"), rec)


def _with_pi(world, pi):
    import copy
    w = copy.copy(world)
    w.pi = tuple(pi)
    return w


def unseen_template(world, seed, rank, ex, lam, out, mode):
    """Probes trained on template levels 0-5 only, scored on unseen levels 6-7 (template = nuisance channel)."""
    S = len(synth.SOURCES)
    rows = []
    for s in range(S):
        z, y = synth.sample(world, s, 2048, "tmpl")
        t = np.random.default_rng(seed * 10 + s).integers(0, TEMPLATE_LEVELS, size=len(y))
        tr, te = t < UNSEEN_TEMPLATES[0], t >= UNSEEN_TEMPLATES[0]
        assert not (set(t[tr]) & set(t[te]))

        def fitscore(q, a):
            X = E.features(q, a, "onehot", extra=[(t, TEMPLATE_LEVELS)])
            W, b = E._fit(X[tr], y[tr], synth.C, lam)
            return E.nll_from_lp(E._predict_logp(X[te], W, b), y[te])
        nfp = fitscore(z, None)
        cnt = np.bincount(y[tr], minlength=synth.C) + 0.5
        ifp = float((-np.log((cnt / cnt.sum())[y[te]]) - nfp).mean())
        for a in rank:
            q = synth.quantize_obs(world, z, a, f"tmpl:{s}")
            D = float((fitscore(q, a) - nfp).mean())
            rows.append({"world": seed, "source": s, "alloc": list(a), "l_hat": D / max(ifp, 1e-6),
                         "exact_l": ex[(a, s)]["l"]})
    rho = spearman([r["l_hat"] for r in rows], [r["exact_l"] for r in rows])
    append_jsonl(os.path.join(out, "template_shift.jsonl"), {"world": seed, "mode": mode, "rho": rho,
                                                              "n_cells": len(rows)})


def perm_null(world, seed, lam, out, mode):
    S = len(synth.SOURCES)
    for s in range(S):
        z, y = synth.sample(world, s, 2048, "null")
        y = np.random.default_rng(seed * 100 + s).permutation(y)
        folds = E.fold_ids(len(y), f"{seed}:{s}:null")
        X = E.features(z, None, "onehot")
        LP, _ = E.crossfit(X, y, synth.C, lam, folds)
        marg = E.crossfit_marginal(y, synth.C, folds)
        iv = marg - E.nll_from_lp(LP, y)
        lo, hi, _ = E.boot_mean_ci(iv, E.boot_idx(len(y), B, f"{seed}:{s}:null"))
        # in-sample canary (NOT cross-fitted): fit and score on the same rows
        W, b = E._fit(X, y, synth.C, lam)
        cnt = np.bincount(y, minlength=synth.C) / len(y)
        ins = float((-np.log(cnt[y]) - E.nll_from_lp(E._predict_logp(X, W, b), y)).mean())
        append_jsonl(os.path.join(out, "null.jsonl"), {"world": seed, "mode": mode, "source": s,
                                                        "I_hat": float(iv.mean()), "lo": lo, "hi": hi,
                                                        "insample_I_hat": ins})
