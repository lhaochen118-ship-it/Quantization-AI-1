"""Oracle-to-router exchange distillation and matched router controls (plan section 3, steps 3-4).
Every trained arm has the same trainable parameters (Delta W [E,H], zero init, foldable into the affine router),
the same optimiser (AdamW), batch (256 tokens), max updates (1500/layer), the same early-stopping rule (exact block
output MSE on a calibration-internal validation slice, patience 3 checks) and the same staged config budget."""
import math

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-3
LABEL_ARMS = ("imitation", "imitation_opera", "reweight", "swap", "placebo", "shuffled")
TRAINED_ARMS = LABEL_ARMS + ("direct",)


def soft_target(probs0, sel, sel_w, g0, eps=EPS):
    """Target over all experts: selected experts get g0*sel_w; remaining 1-g0 mass proportional to native probs."""
    z = probs0.clone()
    z.scatter_(1, sel, 0.0)
    z = z / z.sum(-1, keepdim=True).clamp(min=1e-12) * (1 - g0).clamp(min=0).unsqueeze(-1)
    z.scatter_(1, sel, (g0.unsqueeze(-1) * sel_w).to(z.dtype))
    z = z + eps
    return z / z.sum(-1, keepdim=True)


def make_targets(arm, tr, cap, seed=0):
    """tr: dict with probs0 [N,E] (native router at h_q), tprobs [N,E] (teacher router at clean h), pool [N,m],
    g0 [N], margin [N], tsel [N,k] teacher top-k ids, k. cap: oracle dict (positions into pool).
    Returns (Z [N,E], w [N])."""
    N, E = tr["probs0"].shape
    k = tr["k"]
    pool = tr["pool"]
    g0 = tr["g0"]
    ar = torch.arange(N)
    s0 = pool[:, :k]
    rel_gain = ((cap["D_weight"] - cap["D_swap"]) / cap["D_native"].clamp(min=1e-30)).float()
    gain_tok = rel_gain > 1e-3
    q90 = torch.quantile(rel_gain[gain_tok], 0.9).item() if gain_tok.any() else 1.0
    w_gain = 0.5 + 0.5 * (rel_gain / max(q90, 1e-12)).clamp(0, 1)
    teach = tr["tprobs"] * (1 - EPS * E) + EPS
    teach = teach / teach.sum(-1, keepdim=True)
    ones = torch.ones(N)
    if arm == "imitation":
        return teach, ones
    if arm == "imitation_opera":  # OPERA-style: align only tokens whose quantized-route membership changed
        changed = (torch.sort(tr["tsel"], -1).values != torch.sort(s0, -1).values).any(-1)
        return teach, changed.float()
    if arm == "reweight":
        return soft_target(tr["probs0"], s0, cap["reweight_w"].float(), g0), ones
    swap_sel = pool.gather(1, cap["swap_set"])
    Zs = soft_target(tr["probs0"], swap_sel, cap["swap_w"].float(), g0)
    if arm == "swap":
        Z = torch.where(gain_tok.unsqueeze(-1), Zs, teach)
        return Z, torch.where(gain_tok, w_gain, ones)
    g = torch.Generator().manual_seed(seed + 99)
    if arm == "placebo":  # random equal-rate swaps, native weights, same token-weight distribution
        rate = cap["swapped"].float().mean().item()
        pick = torch.rand(N, generator=g) < rate
        i = torch.randint(0, k, (N,), generator=g); j = torch.randint(k, pool.shape[1], (N,), generator=g) if pool.shape[1] > k else torch.zeros(N, dtype=torch.long)
        sel = s0.clone()
        if pool.shape[1] > k:
            sel[ar, i] = pool[ar, j]
        a0 = tr["a0"].float()
        Zp = soft_target(tr["probs0"], sel, a0, g0)
        Z = torch.where(pick.unsqueeze(-1), Zp, teach)
        perm = torch.randperm(N, generator=g)
        return Z, torch.where(gain_tok, w_gain, ones)[perm]
    if arm == "shuffled":  # oracle (positions, weights) shuffled among tokens within native-margin quartiles
        m = tr["margin"].numpy()
        bins = np.searchsorted(np.quantile(m, [0.25, 0.5, 0.75]), m, side="right")
        perm = torch.arange(N)
        rng = np.random.default_rng(seed + 7)
        for b in range(4):
            ix = np.where(bins == b)[0]
            perm[ix] = torch.from_numpy(rng.permutation(ix))
        sel = pool.gather(1, cap["swap_set"][perm])
        Zsh = soft_target(tr["probs0"], sel, cap["swap_w"][perm].float(), g0)
        gt = gain_tok[perm]
        Z = torch.where(gt.unsqueeze(-1), Zsh, teach)
        return Z, torch.where(gt, w_gain[perm], ones)
    raise ValueError(arm)


def fold(Wr, dW):
    """Exported router weight: bf16 (native dtype) fold of the affine correction."""
    return (Wr.float() + dW.to(Wr.device)).to(Wr.dtype)


@torch.no_grad()
def block_mse(L, h, y, W=None, quant=True, bs=8192):
    """Exact deployed block error per token: route with (possibly corrected) router, quantized experts, native k."""
    out = []
    for s in range(0, h.shape[0], bs):
        x = h[s:s + bs]
        _, w, topi, _ = L.route(x, W)
        r = L.expert_fwd(x, topi, w, quant=quant)
        out.append(((r.float() - y[s:s + bs].float()) ** 2).sum(-1).cpu())
    return torch.cat(out).double()


def train_arm(L, arm, data, cfg, log=None):
    """data: htr [N,H] (device), Z [N,E] / wt [N] (label arms) or V [N,m,H], pool [N,m] (direct), ytr [N,H];
    hval/yval for early stopping. cfg: T, lam, mu, lr, steps, batch, check_every, patience, seed.
    Returns (dW fp32 [E,H] on device, info)."""
    dev = data["htr"].device
    torch.manual_seed(cfg.get("seed", 0))
    dW = torch.zeros(L.E, L.H, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.AdamW([dW], lr=cfg["lr"], weight_decay=0.0)
    N = data["htr"].shape[0]
    Wr = L.Wr.detach().float()
    T = cfg["T"]; lam = cfg["lam"]; mu = cfg["mu"]
    best = (float("inf"), torch.zeros_like(dW), 0)
    bad = 0
    g = torch.Generator(device="cpu").manual_seed(cfg.get("seed", 0))
    yscale = (data["ytr"].float() ** 2).sum(-1).mean().clamp(min=1e-12)
    base_val = block_mse(L, data["hval"], data["yval"]).mean().item()
    best = (base_val, torch.zeros_like(dW), 0)
    step = 0
    for step in range(1, cfg["steps"] + 1):
        ix = torch.randint(0, N, (cfg["batch"],), generator=g).to(dev)
        h = data["htr"][ix].float()
        lg0 = h @ Wr.t()
        if L.br is not None:
            lg0 = lg0 + L.br.float()
        lg = lg0 + h @ dW.t()
        if arm == "direct":
            pool = data["pool"][ix]
            p = torch.softmax(lg, -1)
            pp = p.gather(1, pool)
            lp = lg.gather(1, pool)
            srt = torch.sort(lp, -1, descending=True).values
            thr = ((srt[:, L.k - 1] + srt[:, L.k]) / 2).detach() if pool.shape[1] > L.k else srt[:, -1].detach() - 1
            soft = torch.sigmoid((lp - thr.unsqueeze(-1)) / T)
            hard = (lp >= srt[:, L.k - 1:L.k]).float()
            w = pp * hard + (pp * soft - (pp * soft).detach())
            if L.norm:
                w = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
            out = (w.unsqueeze(-1) * data["V"][ix].float()).sum(1)
            loss = ((out - data["ytr"][ix].float()) ** 2).sum(-1).mean() / yscale
        else:
            Z = data["Z"][ix]; wt = data["wt"][ix]
            tlog = torch.log(Z) / T
            tz = torch.softmax(tlog, -1)
            ls = torch.log_softmax(lg / T, -1)
            kl = (tz * (torch.log(tz.clamp(min=1e-12)) - ls)).sum(-1)
            loss = (T * T) * (wt * kl).sum() / wt.sum().clamp(min=1e-9)
        loss = loss + lam * (dW ** 2).sum()
        if mu > 0:
            l0 = torch.softmax(lg0, -1).mean(0); l1 = torch.softmax(lg, -1).mean(0)
            loss = loss + mu * (l0 * (torch.log(l0 + 1e-12) - torch.log(l1 + 1e-12))).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % cfg["check_every"] == 0:
            v = block_mse(L, data["hval"], data["yval"], W=fold(L.Wr, dW.detach())).mean().item()
            if v < best[0] - 1e-12 * abs(best[0]):
                best = (v, dW.detach().clone(), step); bad = 0
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    return best[1], {"best_step": best[2], "steps_run": step, "val_mse": best[0], "val_mse_native": base_val,
                     "dW_fro": float(best[1].norm())}


def auc(score, label):
    """Mann-Whitney AUC; nan if a class is empty."""
    score = np.asarray(score, np.float64); label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
