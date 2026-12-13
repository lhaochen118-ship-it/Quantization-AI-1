"""LLM-side scoring contract (PREREG §3) and the cross-fitted candidate probe used for I_hat on LLM data.

Scoring: for each item, the 4 candidates are scored as continuation log-prob sum(log p(cand tokens | prompt)) under a
plain-text prompt (no chat template). Model decision = argmax; model NLL = -log softmax over the 4 sums.
Probe (I_hat on LLMs, a variational lower-bound PROXY, not exact MI): conditional logit with weights shared across
candidates on model-derived features [sum log-prob, mean log-prob]; ridge 1e-2; per source; never sees context
membership or any feature computable without the model (that would leak Y)."""
import numpy as np
from scipy.optimize import minimize

PROBE_LAM = 1e-2
N_CAND = 4


def encode(tok, items):
    """Token id lists: for every item and candidate -> (prompt_ids, cand_ids)."""
    out = []
    for it in items:
        p = tok(it["prompt"], add_special_tokens=False)["input_ids"]
        cs = [tok(" " + c, add_special_tokens=False)["input_ids"] for c in it["cands"]]
        out.append((p, cs))
    return out


def score_batch(model, seqs, device):
    """seqs: list of (ids, n_cand_tokens). Returns (sum_logp, n_tokens) arrays. Right padding; each sequence's
    reduction is independent of batch composition (batch-size invariant up to kernel numerics)."""
    import torch
    L = max(len(s) for s, _ in seqs)
    pad = 0
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (s, _) in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    ids, att = ids.to(device), att.to(device)
    with torch.no_grad():
        logits = model(input_ids=ids, attention_mask=att).logits
    sums, ns = [], []
    for i, (s, nc) in enumerate(seqs):
        T = len(s)
        lg = logits[i, T - nc - 1:T - 1].float()
        tgt = ids[i, T - nc:T]
        lp = torch.log_softmax(lg, -1).gather(1, tgt[:, None]).squeeze(1)
        sums.append(float(lp.sum()))
        ns.append(nc)
    return sums, ns


def score_items(model, tok, items, device="cpu", batch=16, runner=None):
    """Returns S [n_items, 4] candidate sum log-probs and N [n_items, 4] token counts. `runner(seqs)` may wrap
    score_batch with the batch-size fallback (GPU)."""
    enc = encode(tok, items)
    seqs = [(p + c, len(c)) for p, cs in enc for c in cs]
    sums, ns = [], []
    if runner is not None:
        sums, ns = runner(seqs)
    else:
        for i in range(0, len(seqs), batch):
            a, b = score_batch(model, seqs[i:i + batch], device)
            sums += a
            ns += b
    S = np.array(sums).reshape(len(items), N_CAND)
    N = np.array(ns).reshape(len(items), N_CAND)
    return S, N


def features(S, N):
    return np.stack([S, S / np.maximum(N, 1)], axis=-1)   # [n, 4, 2]


def model_nll(S, y):
    lp = S - np.logaddexp.reduce(S, axis=1, keepdims=True)
    return -lp[np.arange(len(y)), y]


def _fit_clogit(F, y, lam=PROBE_LAM):
    n, k, d = F.shape

    def f(w):
        z = F @ w
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        loss = (lse - z[np.arange(n), y]).mean() + 0.5 * lam * w @ w
        P = np.exp(z - lse[:, None])
        g = (np.einsum("nk,nkd->d", P, F) - F[np.arange(n), y].sum(0)) / n + lam * w
        return loss, g
    w0 = np.zeros(d)
    w0[0] = 1.0
    return minimize(f, w0, jac=True, method="L-BFGS-B").x


def _nll_clogit(F, y, w):
    z = F @ w
    lse = np.logaddexp.reduce(z, axis=1)
    return lse - z[np.arange(len(y)), y]


def crossfit_probe_nll(F, y, folds):
    out = np.zeros(len(y))
    for k in np.unique(folds):
        tr, te = folds != k, folds == k
        out[te] = _nll_clogit(F[te], y[te], _fit_clogit(F[tr], y[tr]))
    return out


def heldout_probe_nll(F_tr, y_tr, F_te, y_te):
    return _nll_clogit(F_te, y_te, _fit_clogit(F_tr, y_tr))


def marginal_nll(y_tr, y_te, k=N_CAND):
    cnt = np.bincount(y_tr, minlength=k) + 0.5
    return -np.log((cnt / cnt.sum())[y_te])


def wilson_lb(k, n, z=1.6449):
    if n == 0:
        return 0.0
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - r) / den)
