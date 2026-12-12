"""Paired document-level bootstrap (10k resamples, stratified)."""
import numpy as np


def rel_gain(base, cand, n_boot=10000, seed=17, strata=None):
    """Relative reduction 1 - mean(cand)/mean(base) over documents, paired bootstrap CI (95%)."""
    b, c = np.asarray(base, float), np.asarray(cand, float)
    n = len(b)
    if n == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    if strata is None:
        idx = rng.integers(0, n, size=(n_boot, n))
    else:
        s = np.asarray(strata)
        parts = []
        for u in np.unique(s):
            w = np.where(s == u)[0]
            parts.append(w[rng.integers(0, len(w), size=(n_boot, len(w)))])
        idx = np.concatenate(parts, 1)
    g = 1 - c[idx].mean(1) / b[idx].mean(1)
    point = 1 - c.mean() / b.mean()
    return {"n": int(n), "gain": float(point), "lo": float(np.quantile(g, 0.025)), "hi": float(np.quantile(g, 0.975)),
            "p_le0": float((g <= 0).mean()), "base_mean": float(b.mean()), "cand_mean": float(c.mean())}


def mean_ci(x, n_boot=10000, seed=17):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return {"n": int(len(x)), "mean": float(x.mean()), "lo": float(np.quantile(m, 0.025)), "hi": float(np.quantile(m, 0.975))}


def diff_ci(a, b, n_boot=10000, seed=17):
    """Paired mean of (a - b) with CI."""
    return mean_ci(np.asarray(a, float) - np.asarray(b, float), n_boot, seed)
