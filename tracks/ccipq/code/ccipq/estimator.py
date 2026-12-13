"""Cross-fitted variational information proxy (C0-02 C-T06).

  I_hat_s = H_hat(Y | S=s) - CE_probe(Y | Z, S=s)

Both terms are cross-fitted: the marginal (add-1/2 smoothed class frequencies) and the probe are fit on K-1 folds and
scored on the held-out fold, so every example's loss comes from a model that never saw it. CE_probe of any probe is an
upper bound on H(Y|Z,S=s) in expectation over a fresh sample (cross-entropy >= conditional entropy), hence I_hat_s is a
variational LOWER-BOUND proxy of I(Y; Z | S=s) (up to finite-sample noise). On LLM data it is only a proxy.

Information drop of a quantized representation Zq relative to FP Z, on the SAME (paired) examples:
  D_hat_s = CE_probe(Y | Zq, S=s) - CE_probe(Y | Z, S=s)        (H cancels)
  l_hat_s = D_hat_s / I_hat_s(FP)                                 (normalized drop)
Uncertainty: paired percentile bootstrap over examples (probe fits held fixed)."""
import numpy as np
from scipy.optimize import minimize

from . import synth

PROBES = ("ord", "onehot", "pair")
FOLDS = 5


# --------------------------------------------------------------------------------------------- features
def _onehot(v, n):
    out = np.zeros((len(v), n))
    out[np.arange(len(v)), v] = 1.0
    return out


def features(obs, alloc, kind, extra=None):
    """obs: [n, G] bin indices under `alloc` (None = FP native levels). extra: optional list of (values, n_levels)
    nuisance channels appended as one-hot (e.g. the T12 'template' channel)."""
    nbs = [synth.n_bins(None if alloc is None else alloc[g]) for g in range(obs.shape[1])]
    if kind == "ord":
        X = np.stack([(obs[:, g] + 0.5) / nbs[g] for g in range(obs.shape[1])], axis=1)
    else:
        oh = [_onehot(obs[:, g], nbs[g]) for g in range(obs.shape[1])]
        X = np.concatenate(oh, axis=1)
        if kind == "pair":
            prs = []
            for i in range(len(oh)):
                for j in range(i + 1, len(oh)):
                    prs.append((oh[i][:, :, None] * oh[j][:, None, :]).reshape(len(obs), -1))
            X = np.concatenate([X] + prs, axis=1)
    if extra:
        X = np.concatenate([X] + [_onehot(v, n) for v, n in extra], axis=1)
    return X


# --------------------------------------------------------------------------------------------- softmax probe
def _fit(X, y, C, lam, sw=None):
    """Ridge softmax regression (L-BFGS). sw: optional per-example weights (renormalised to mean 1)."""
    n, d = X.shape
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    if sw is not None:
        Y = Y * (np.asarray(sw, float) / np.mean(sw))[:, None]

    def f(w):
        W = w[: d * C].reshape(d, C)
        b = w[d * C:]
        Z = X @ W + b
        Z = Z - Z.max(1, keepdims=True)
        lse = np.log(np.exp(Z).sum(1, keepdims=True))
        logp = Z - lse
        loss = -(Y * logp).sum() / n + 0.5 * lam * (W * W).sum()
        P = np.exp(logp) * Y.sum(1, keepdims=True)
        G_ = (P - Y) / n
        gW = X.T @ G_ + lam * W
        gb = G_.sum(0)
        return loss, np.concatenate([gW.ravel(), gb])

    w0 = np.zeros(d * C + C)
    res = minimize(f, w0, jac=True, method="L-BFGS-B", options={"maxiter": 500, "gtol": 1e-7})
    return res.x[: d * C].reshape(d, C), res.x[d * C:]


def _predict_logp(X, W, b):
    Z = X @ W + b
    Z = Z - Z.max(1, keepdims=True)
    return Z - np.log(np.exp(Z).sum(1, keepdims=True))


def fold_ids(n, tag, k=FOLDS):
    from .common import rng
    r = rng("ccipq-folds", tag, n)
    f = np.arange(n) % k
    r.shuffle(f)
    return f


def fit_folds(X, y, C, lam, folds, sw=None):
    """Fold models [(k, W, b)] each trained on all folds except k."""
    out = []
    for k in np.unique(folds):
        tr = folds != k
        W, b = _fit(X[tr], y[tr], C, lam, None if sw is None else sw[tr])
        out.append((k, W, b))
    return out


def apply_folds(models, X, folds, C):
    """Held-out log-probs: example i scored only by the fold model that excluded fold(i) (leak-free by construction)."""
    LP = np.full((len(X), C), np.nan)
    for k, W, b in models:
        te = folds == k
        LP[te] = _predict_logp(X[te], W, b)
    assert not np.isnan(LP).any(), "every example must be scored by exactly one held-out fold model"
    return LP


def crossfit(X, y, C, lam, folds, X_eval=None):
    """Per-example held-out log-probs [n, C] (cross-fitted). If X_eval is given (same rows, other feature space, e.g.
    the fixed-readout dequantized features), also return held-out log-probs of the SAME fold models on X_eval."""
    n = len(y)
    LP = np.zeros((n, C))
    LPe = np.zeros((n, C)) if X_eval is not None else None
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        W, b = _fit(X[tr], y[tr], C, lam)
        LP[te] = _predict_logp(X[te], W, b)
        if X_eval is not None:
            LPe[te] = _predict_logp(X_eval[te], W, b)
    return LP, LPe


def crossfit_marginal(y, C, folds):
    n = len(y)
    nll = np.zeros(n)
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        cnt = np.bincount(y[tr], minlength=C) + 0.5
        p = cnt / cnt.sum()
        nll[te] = -np.log(p[y[te]])
    return nll


def nll_from_lp(LP, y):
    return -LP[np.arange(len(y)), y]


# --------------------------------------------------------------------------------------------- bootstrap
def boot_idx(n, B, tag):
    from .common import rng
    return rng("ccipq-boot", tag, n, B).integers(0, n, size=(B, n))


def boot_mean_ci(x, idx, alpha=0.10):
    m = x[idx].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2)), m


def boot_ratio(num, den, idx, alpha=0.10):
    """Percentile CI of mean(num)/mean(den) with paired resampling."""
    r = num[idx].mean(1) / np.maximum(den[idx].mean(1), 1e-6)
    return float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2)), r
