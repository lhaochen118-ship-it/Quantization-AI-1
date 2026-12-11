"""Primary measures (plan §08) and paired cluster bootstrap by world_id.
Edge table columns: edge_id, world_id, family, edit_type, split, template_id, label_minus, label_plus,
  mt_minus, mt_plus (teacher margins), mq_minus, mq_plus (student margins).
Margins are m = z_A - z_B; a label 'A' is predicted iff m > 0 (ties count as failure)."""
import numpy as np
import pandas as pd

ELIG_MARGIN = 0.5


def sgn_lab(label):
    return np.where(np.asarray(label) == "A", 1.0, -1.0)


def add_derived(df, elig_margin=ELIG_MARGIN):
    df = df.copy()
    ym, yp = sgn_lab(df.label_minus), sgn_lab(df.label_plus)
    df["Dt"] = df.mt_plus - df.mt_minus
    df["e_minus"] = df.mq_minus - df.mt_minus
    df["e_plus"] = df.mq_plus - df.mt_plus
    df["delta"] = df.e_plus - df.e_minus
    df["Dq"] = df.mq_plus - df.mq_minus
    df["t_correct"] = (np.sign(df.mt_minus) == ym) & (np.sign(df.mt_plus) == yp)
    df["eligible"] = df.t_correct & (df.mt_minus.abs() >= elig_margin) & (df.mt_plus.abs() >= elig_margin)
    df["sign_kept"] = (np.sign(df.mq_minus) == np.sign(df.mt_minus)) & (np.sign(df.mq_plus) == np.sign(df.mt_plus)) \
        & (df.mq_minus != 0) & (df.mq_plus != 0)
    df["dir_kept"] = (np.sign(df.Dq) == np.sign(df.Dt)) & (df.Dq != 0)
    df["q_correct_pair"] = (np.sign(df.mq_minus) == ym) & (np.sign(df.mq_plus) == yp)
    df["q_pred_change"] = np.sign(df.mq_minus) != np.sign(df.mq_plus)
    return df


def summarize(df):
    """Metric dict for one edge table (already add_derived). Primary subset = eligible relevant edges."""
    out = {}
    rel = df[df.edit_type == "relevant"]
    prim = rel[rel.eligible]
    nui = df[df.edit_type.isin(["nuisance", "paraphrase"])]

    def dnr(x):
        if len(x) == 0:
            return float("nan")
        return float(np.sqrt((x.delta ** 2).mean()) / max(np.sqrt((x.Dt ** 2).mean()), 1e-8))
    out["n_edges"] = int(len(df))
    out["n_relevant"] = int(len(rel))
    out["n_primary"] = int(len(prim))
    out["eligibility_rel"] = float(rel.eligible.mean()) if len(rel) else float("nan")
    out["DNR_primary"] = dnr(prim)
    out["DNR_relevant_all"] = dnr(rel)
    out["diff_rmse_primary"] = float(np.sqrt((prim.delta ** 2).mean())) if len(prim) else float("nan")
    fams = sorted(df.family.unique())
    out["DNR_family_macro"] = float(np.nanmean([dnr(prim[prim.family == f]) for f in fams])) if len(prim) else float("nan")
    out["pair_sign_retention"] = float(prim.sign_kept.mean()) if len(prim) else float("nan")
    out["contrast_dir_retention"] = float(prim.dir_kept.mean()) if len(prim) else float("nan")
    out["correct_pair_rate_all"] = float(df.q_correct_pair.mean())
    out["correct_pair_rate_relevant"] = float(rel.q_correct_pair.mean()) if len(rel) else float("nan")
    out["teacher_correct_pair_rate_relevant"] = float(rel.t_correct.mean()) if len(rel) else float("nan")
    nelig = nui[nui.t_correct]
    out["nuisance_violation"] = float(nelig.q_pred_change.mean()) if len(nelig) else float("nan")
    out["nuisance_abs_drift"] = float(nui.Dq.abs().mean()) if len(nui) else float("nan")
    e = np.concatenate([df.e_minus.values, df.e_plus.values])
    out["margin_rmse"] = float(np.sqrt(np.mean(e ** 2)))
    ep2, em2 = (prim.e_plus ** 2).mean(), (prim.e_minus ** 2).mean()
    out["R_cov_primary"] = float((prim.delta ** 2).mean() / max(ep2 + em2, 1e-12)) if len(prim) else float("nan")
    out["anchor_rmse_primary"] = float(np.sqrt((((prim.e_plus + prim.e_minus) / 2) ** 2).mean())) if len(prim) else float("nan")
    out["per_family"] = {f: {"DNR": dnr(prim[prim.family == f]),
                             "retention": float(prim[prim.family == f].sign_kept.mean()) if (prim.family == f).any() else float("nan"),
                             "eligibility": float(rel[rel.family == f].eligible.mean()) if (rel.family == f).any() else float("nan"),
                             "n_primary": int((prim.family == f).sum())} for f in fams}
    return out


# ---------------------------------------------------------------------------------- paired cluster bootstrap
STATS = {
    # name -> (subset, list of per-edge columns to sum, ratio function on summed columns)
    "DNR": ("primary", ["delta2", "Dt2"], lambda s: np.sqrt(s[..., 0]) / np.maximum(np.sqrt(s[..., 1]), 1e-8)),
    "retention": ("primary", ["sign_kept", "one"], lambda s: s[..., 0] / np.maximum(s[..., 1], 1)),
    "dir_retention": ("primary", ["dir_kept", "one"], lambda s: s[..., 0] / np.maximum(s[..., 1], 1)),
    "R_cov": ("primary", ["delta2", "epm2"], lambda s: s[..., 0] / np.maximum(s[..., 1], 1e-12)),
    "correct_pair_rel": ("relevant", ["q_correct_pair", "one"], lambda s: s[..., 0] / np.maximum(s[..., 1], 1)),
    "nuisance_violation": ("nuisance_tc", ["q_pred_change", "one"], lambda s: s[..., 0] / np.maximum(s[..., 1], 1)),
}


def _subset(df, which):
    if which == "primary":
        return df[(df.edit_type == "relevant") & df.eligible]
    if which == "relevant":
        return df[df.edit_type == "relevant"]
    if which == "nuisance_tc":
        return df[df.edit_type.isin(["nuisance", "paraphrase"]) & df.t_correct]
    return df


def _cols(d):
    d = d.assign(delta2=d.delta ** 2, Dt2=d.Dt ** 2, epm2=d.e_plus ** 2 + d.e_minus ** 2, one=1.0)
    return d


def paired_bootstrap(dfa, dfb, stat, n_boot=10000, seed=0, family=None):
    """Difference stat(A) - stat(B) on the SAME edges (inner join on edge_id), resampling world_id clusters.
    Subset membership (teacher eligibility) is identical across arms since it depends on teacher only."""
    sub, cols, fn = STATS[stat]
    a = _cols(_subset(dfa, sub))
    b = _cols(_subset(dfb, sub))
    if family:
        a, b = a[a.family == family], b[b.family == family]
    j = a[["edge_id", "world_id"] + cols].merge(b[["edge_id"] + cols], on="edge_id", suffixes=("_a", "_b"))
    if len(j) == 0:
        return {"n": 0, "est": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_two": float("nan")}
    w = j.groupby("world_id")[[c + "_a" for c in cols] + [c + "_b" for c in cols]].sum()
    A = w[[c + "_a" for c in cols]].values
    B = w[[c + "_b" for c in cols]].values
    W = len(w)
    rng = np.random.default_rng(seed)
    est = float(fn(A.sum(0)) - fn(B.sum(0)))
    diffs = np.empty(n_boot)
    step = max(1, int(2e7 // max(W, 1)))
    for s in range(0, n_boot, step):
        e = min(n_boot, s + step)
        cnt = rng.multinomial(W, np.full(W, 1.0 / W), size=e - s).astype(np.float64)
        diffs[s:e] = fn(cnt @ A) - fn(cnt @ B)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    p_two = float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())))
    return {"n_edges": int(len(j)), "n_worlds": int(W), "est": est, "lo": float(lo), "hi": float(hi), "p_two": p_two}


def cluster_ci(df, stat, n_boot=10000, seed=0):
    sub, cols, fn = STATS[stat]
    a = _cols(_subset(df, sub))
    if len(a) == 0:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan")}
    w = a.groupby("world_id")[cols].sum().values
    W = len(w)
    rng = np.random.default_rng(seed)
    cnt = rng.multinomial(W, np.full(W, 1.0 / W), size=n_boot).astype(np.float64)
    v = fn(cnt @ w)
    lo, hi = np.quantile(v, [0.025, 0.975])
    return {"est": float(fn(w.sum(0))), "lo": float(lo), "hi": float(hi)}


def holm(pvals):
    """Holm-adjusted p-values (dict name->p)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        adj[k] = run
    return adj


def edges_frame(edges, node_index, mt, mq):
    """edges: list of dicts with src/dst node ids; node_index: node_id -> row; mt/mq: arrays of margins."""
    si = np.array([node_index[e["src"]] for e in edges])
    di = np.array([node_index[e["dst"]] for e in edges])
    df = pd.DataFrame({k: [e[k] for e in edges] for k in ("edge_id", "world_id", "family", "edit_type", "split",
                                                          "template_id", "label_minus", "label_plus")})
    df["mt_minus"], df["mt_plus"] = np.asarray(mt)[si], np.asarray(mt)[di]
    df["mq_minus"], df["mq_plus"] = np.asarray(mq)[si], np.asarray(mq)[di]
    return add_derived(df)


def flip_predictor(df):
    """Margin-only flip predictor (CN control): P(endpoint sign kept) = 1 - Phi(-|m_t|/sigma), sigma = endpoint margin
    RMSE of the cell, endpoints independent. Compares predicted vs actual pair sign retention on the primary subset."""
    from scipy.stats import norm
    prim = df[(df.edit_type == "relevant") & df.eligible]
    if len(prim) == 0:
        return {"n": 0}
    e = np.concatenate([df.e_minus.values, df.e_plus.values])
    sig = max(float(np.sqrt(np.mean(e ** 2))), 1e-8)
    p = np.asarray((1 - norm.cdf(-prim.mt_minus.abs().values / sig)) * (1 - norm.cdf(-prim.mt_plus.abs().values / sig)))
    y = prim.sign_kept.astype(float).values
    return {"n": int(len(prim)), "sigma": sig, "pred_retention": float(np.mean(p)), "actual_retention": float(y.mean()),
            "brier": float(np.mean((p - y) ** 2)), "brier_const": float(np.mean((y.mean() - y) ** 2))}
