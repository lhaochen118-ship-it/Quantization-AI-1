"""Document-level paired bootstrap and stratified token sampling (no token-level independence assumption)."""
import numpy as np

N_BOOT = 2000


def boot_weights(n_docs, reps=N_BOOT, seed=0):
    """[reps, n_docs] multinomial resampling counts of documents."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(reps, n_docs))
    W = np.zeros((reps, n_docs), np.float64)
    np.add.at(W, (np.repeat(np.arange(reps), n_docs), idx.reshape(-1)), 1.0)
    return W


def boot_stat(X, fn, reps=N_BOOT, seed=0, alpha=0.05, draws=False):
    """X [n_docs, K] per-document sums; fn(S [R,K]) -> stat [R]. Returns point, lo, hi (percentile CI)."""
    X = np.asarray(X, np.float64)
    point = float(fn(X.sum(0, keepdims=True))[0])
    W = boot_weights(X.shape[0], reps, seed)
    s = fn(W @ X)
    lo, hi = np.nanquantile(s, [alpha / 2, 1 - alpha / 2])
    out = {"point": point, "lo": float(lo), "hi": float(hi), "reps": reps, "n_docs": int(X.shape[0])}
    if draws:
        out["draws"] = s
    return out


def per_doc_sums(doc_ids, cols, weights=None):
    """Aggregate token-level columns (list of arrays) into per-document sums. Returns (docs, X [n_docs, K])."""
    doc_ids = np.asarray(doc_ids)
    docs, inv = np.unique(doc_ids, return_inverse=True)
    w = np.ones(len(doc_ids)) if weights is None else np.asarray(weights, np.float64)
    X = np.zeros((len(docs), len(cols)))
    for j, c in enumerate(cols):
        np.add.at(X[:, j], inv, w * np.asarray(c, np.float64))
    return docs, X


def stratified_sample(margin, top1, n, seed, n_margin_bins=4, usage_bins=3):
    """Equal-allocation stratified sample over (native-margin quartile x top-1 expert usage tercile).
    Returns (indices, inclusion_prob, stratum). Deterministic in seed."""
    margin = np.asarray(margin, np.float64); top1 = np.asarray(top1)
    N = len(margin)
    if n >= N:
        return np.arange(N), np.ones(N), np.zeros(N, np.int64)
    qs = np.quantile(margin, np.linspace(0, 1, n_margin_bins + 1)[1:-1])
    mb = np.searchsorted(qs, margin, side="right")
    freq = np.bincount(top1, minlength=int(top1.max()) + 1)[top1]
    uq = np.quantile(freq, np.linspace(0, 1, usage_bins + 1)[1:-1])
    ub = np.searchsorted(uq, freq, side="right")
    stratum = mb * usage_bins + ub
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N)
    S = n_margin_bins * usage_bins
    sizes = np.bincount(stratum, minlength=S)
    alloc = np.zeros(S, np.int64)
    remaining = n
    active = sizes > 0
    while remaining > 0 and active.any():
        share = max(1, remaining // int(active.sum()))
        for s in np.where(active)[0]:
            take = min(share, sizes[s] - alloc[s], remaining)
            alloc[s] += take; remaining -= take
            if alloc[s] >= sizes[s]:
                active[s] = False
            if remaining == 0:
                break
    sel = []
    st_perm = stratum[perm]
    for s in range(S):
        if alloc[s]:
            sel.append(perm[st_perm == s][: alloc[s]])
    idx = np.sort(np.concatenate(sel))
    pi = (alloc / np.maximum(sizes, 1))[stratum[idx]]
    return idx, pi, stratum[idx]
