"""CDQ objective (plan §03) and solvers (plan §04).
L = lamK*KL + lamA*anchor + lamD*diff + lamM*margin + lamR*reg   (each term normalized by its own count).
Solver A ("code"): discrete +-1 code moves on one transformer block at a time, scored by g*d + 0.5*h*d^2 with
  h = sum over microbatches of squared microbatch gradients (EMPIRICAL squared-gradient proxy, not exact GN),
  top-K legal moves, accepted only if the actual loss on an independent fit accept-microbatch does not increase,
  K halved on rejection. Scales/zeros frozen.
Solver B-limited ("scale"): fixed codes; scales s = softplus(alpha) (rounded to the fp16 storage format) optimized
  with AdamW (lr 1e-3, wd 0, grad-clip 1) on the same objective + lamR*mean(((s-s0)/s0)^2).
"both": half the gradient-evaluation budget for code moves (1 sweep), half for scale steps.
Budget unit = microbatch gradient evaluations (fwd+bwd) and accept forwards; identical across arms of a cell."""
import time
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .scoring import pad_batch, answer_logits, kl_topk
from .quant import LINEARS, dequant, get_mod


def huber(x, h=1.0):
    ax = x.abs()
    return torch.where(ax <= h, 0.5 * x * x, h * (ax - 0.5 * h))


class Lam:
    def __init__(self, K=1.0, A=0.25, D=0.0, M=0.0, R=0.01):
        self.K, self.A, self.D, self.M, self.R = K, A, D, M, R

    def d(self):
        return dict(K=self.K, A=self.A, D=self.D, M=self.M, R=self.R)


class MB:
    """One microbatch: node rows (indices into a PairSet), edges (local src/dst indices), text rows."""

    def __init__(self, nodes, src, dst, Dt, sig, w, text, anchor_mask=None, off=None):
        self.nodes, self.src, self.dst, self.Dt, self.sig, self.w, self.text = nodes, src, dst, Dt, sig, w, text
        self.anchor_mask = anchor_mask
        self.off = off  # per-edge target offset: delta' = (e+ - e-) + off ; off = Dt  <=> target 0 (nuisance-zero arm)


class Objective:
    def __init__(self, model, pairs, text_ids, text_cache, lab, pad_id, device, lam, chunk=128, diff_kind="delta"):
        self.diff_kind = diff_kind  # 'delta' (v1.2) | 'sq'/'sqdiag' (v1.3) | 'diag' (drops only the -2 e+ e- cross term; CN control)
        self.model, self.P, self.text_ids, self.tc = model, pairs, text_ids, text_cache
        self.lab, self.pad, self.dev, self.lam, self.chunk = lab, pad_id, device, lam, chunk

    def _text_kl_sum(self, rows):
        if rows is None or len(rows) == 0:
            return torch.zeros((), device=self.dev), 0
        x = self.text_ids[rows].to(self.dev)
        h = self.model.model(input_ids=x, use_cache=False).last_hidden_state
        T = x.shape[1]
        tot = torch.zeros((), device=self.dev)
        ti, tv, tr = self.tc["ti"][rows], self.tc["tv"][rows], self.tc["tr"][rows]
        head = self.model.lm_head

        def fn(hc, a, b, c):
            return kl_topk(head(hc).float(), a, b, c).sum()
        for s in range(0, T, self.chunk):
            e = min(T, s + self.chunk)
            args = (h[:, s:e], ti[:, s:e].to(self.dev), tv[:, s:e].to(self.dev), tr[:, s:e].to(self.dev))
            tot = tot + (checkpoint(fn, *args, use_reentrant=False) if torch.is_grad_enabled() else fn(*args))
        return tot, x.shape[0] * T

    def __call__(self, mb, extra_reg=None):
        P, lam = self.P, self.lam
        ids, att, last = pad_batch([P.enc[i] for i in mb.nodes], self.pad, self.dev)
        lg = answer_logits(self.model, ids, att, last)
        mq = lg[:, self.lab[0]] - lg[:, self.lab[1]]
        mt = P.mt[mb.nodes].to(self.dev, torch.float32)
        e = mq - mt
        klp = kl_topk(lg, P.ti[mb.nodes].to(self.dev), P.tv[mb.nodes].to(self.dev), P.tr[mb.nodes].to(self.dev))
        klt_sum, n_t = self._text_kl_sum(mb.text)
        L_kl = (klp.sum() + klt_sum) / (len(mb.nodes) + n_t)
        am = mb.anchor_mask if mb.anchor_mask is not None else slice(None)
        L_anchor = huber(e[am]).mean()
        comp = {"kl": L_kl, "anchor": L_anchor}
        total = lam.K * L_kl + lam.A * L_anchor
        if len(mb.src):
            src, dst = torch.as_tensor(mb.src, device=self.dev), torch.as_tensor(mb.dst, device=self.dev)
            sig = torch.as_tensor(mb.sig, device=self.dev, dtype=torch.float32)
            w = torch.as_tensor(mb.w, device=self.dev, dtype=torch.float32)
            if self.diff_kind == "sq":  # PREREG v1.3 (E05-v2): unscaled mean delta^2, aligned with DNR (RMS of delta)
                delta = e[dst] - e[src]
                L_diff = (delta * delta).mean()
            elif self.diff_kind == "sqdiag":  # v1.3 diag-matched control: cross term removed, unscaled
                L_diff = (e[dst] * e[dst] + e[src] * e[src]).mean()
            elif self.diff_kind == "diag":
                L_diff = (w * (huber(e[dst] / sig) + huber(e[src] / sig))).mean()
            else:
                delta = e[dst] - e[src]
                if mb.off is not None:
                    delta = delta + torch.as_tensor(mb.off, device=self.dev, dtype=torch.float32)
                L_diff = (w * huber(delta / sig)).mean()
        else:
            L_diff = torch.zeros((), device=self.dev)
        comp["diff"] = L_diff
        if lam.D:
            total = total + lam.D * L_diff
        if lam.M:
            mtc = mt
            ok = P.tcorrect[mb.nodes].to(self.dev) & (mtc.abs() >= 0.5)
            kap = torch.clamp(mtc.abs(), max=0.5)
            L_m = (F.relu(kap - torch.sign(mtc) * mq) ** 2)[ok].mean() if ok.any() else torch.zeros((), device=self.dev)
            comp["margin"] = L_m
            total = total + lam.M * L_m
        if extra_reg is not None:
            comp["reg"] = extra_reg
            total = total + lam.R * extra_reg
        comp["total"] = total
        return total, comp


# ------------------------------------------------------------------------------------------------- solver A
class CodeSolver:
    def __init__(self, qm, obj, grad_mbs, acc_mbs, mon_mbs, cfg, log):
        self.qm, self.obj, self.gm, self.am, self.mon, self.cfg, self.log = qm, obj, grad_mbs, acc_mbs, mon_mbs, cfg, log
        self.gi, self.ai = 0, 0
        self.n_grad_evals, self.n_fwd = 0, 0
        self.maxq = (1 << qm.bits) - 1

    def _next(self, pool, attr, k):
        out = []
        for _ in range(k):
            i = getattr(self, attr)
            out.append(pool[i % len(pool)])
            setattr(self, attr, i + 1)
        return out

    @torch.no_grad()
    def loss(self, mbs):
        self.n_fwd += len(mbs)
        return float(sum(self.obj(mb)[0].item() for mb in mbs) / len(mbs))

    def grads(self, names, mbs):
        mods = [get_mod(self.qm.model, n) for n in names]
        for m in mods:
            m.weight.requires_grad_(True)
        g = [torch.zeros(m.weight.shape, device=m.weight.device, dtype=torch.float32) for m in mods]
        h = [torch.zeros_like(x) for x in g]
        try:
            for mb in mbs:
                with torch.enable_grad():
                    L, _ = self.obj(mb)
                    gs = torch.autograd.grad(L, [m.weight for m in mods])
                for a, b, x in zip(g, h, gs):
                    xf = x.float()
                    a.add_(xf)
                    b.add_(xf * xf)
                self.n_grad_evals += 1
        finally:
            for m in mods:
                m.weight.requires_grad_(False)
        for a in g:
            a.div_(len(mbs))
        return g, h

    def propose(self, names, g, h, K):
        """Best legal +-1 move per weight; global top-K most negative predicted dL across the block."""
        cand_s, cand_d, offs = [], [], [0]
        for n, gg, hh in zip(names, g, h):
            qt = self.qm.t[n]
            se = qt.s.repeat_interleave(qt.gs, 1)
            up = gg * se + 0.5 * hh * se * se
            dn = -gg * se + 0.5 * hh * se * se
            up = torch.where(qt.q < self.maxq, up, torch.full_like(up, float("inf")))
            dn = torch.where(qt.q > 0, dn, torch.full_like(dn, float("inf")))
            best = torch.minimum(up, dn)
            cand_s.append(best.view(-1))
            cand_d.append(torch.where(up <= dn, 1, -1).to(torch.int8).view(-1))
            offs.append(offs[-1] + best.numel())
        S = torch.cat(cand_s)
        D = torch.cat(cand_d)
        k = min(K, S.numel())
        val, idx = torch.topk(S, k, largest=False)
        keep = val < 0
        return idx[keep], D[idx[keep]], val[keep], offs

    def apply(self, names, offs, idx, dirs, sign=1):
        for j, n in enumerate(names):
            sel = (idx >= offs[j]) & (idx < offs[j + 1])
            if not sel.any():
                continue
            li = idx[sel] - offs[j]
            qt = self.qm.t[n]
            qf = qt.q.view(-1)
            qf[li] = (qf[li].to(torch.int16) + sign * dirs[sel].to(torch.int16)).to(torch.uint8)
            in_f = qt.q.shape[1]
            row, col = li // in_f, li % in_f
            gidx = col // qt.gs
            val = qt.s[row, gidx] * (qf[li].float() - qt.z[row, gidx].float())
            get_mod(self.qm.model, n).weight.data.view(-1)[li] = val.to(self.qm.dtype)

    def run_block(self, li, P, K0, sweep, t_end):
        names = [f"model.layers.{li}.{n}" for n in LINEARS]
        nweights = sum(self.qm.t[n].q.numel() for n in names)
        K = K0 if K0 else min(4096, max(1, int(0.001 * nweights)))
        acc_tot = 0
        for p in range(P):
            if time.time() > t_end:
                self.log({"event": "time_cap", "layer": li, "sweep": sweep})
                return acc_tot, True
            g, h = self.grads(names, self._next(self.gm, "gi", self.cfg["G"]))
            idx, dirs, sc, offs = self.propose(names, g, h, K)
            del g, h
            amb = self._next(self.am, "ai", self.cfg.get("A", 1))  # independent fit accept microbatches
            L0 = self.loss(amb)
            k, accepted, tries = len(idx), False, 0
            while k >= 1 and tries < self.cfg.get("max_halvings", 6) + 1:
                tries += 1
                self.apply(names, offs, idx[:k], dirs[:k], +1)
                L1 = self.loss(amb)
                pred = float(sc[:k].sum())
                ok = L1 <= L0 + 1e-6 * abs(L0) + 1e-9
                self.log({"event": "proposal", "sweep": sweep, "layer": li, "prop": p, "k": int(k), "pred_dL": pred,
                          "actual_dL": L1 - L0, "taylor_err": (L1 - L0) - pred, "accepted": bool(ok)})
                if ok:
                    accepted = True
                    acc_tot += int(k)
                    break
                self.apply(names, offs, idx[:k], dirs[:k], -1)
                k //= 2
            if not accepted:
                break
        return acc_tot, False

    def run(self, passes, t_cap_s):
        t_end = time.time() + t_cap_s
        nl = len(self.qm.model.model.layers)
        total_acc, capped = 0, False
        for sw in range(passes):
            for li in range(nl):
                a, capped = self.run_block(li, self.cfg["P"], self.cfg.get("K"), sw, t_end)
                total_acc += a
                if self.mon:
                    self.log({"event": "monitor", "sweep": sw, "layer": li, "accepted_moves": a, "monitor_loss": self.loss(self.mon)})
                if capped:
                    return {"accepted_moves": total_acc, "time_capped": True}
        return {"accepted_moves": total_acc, "time_capped": capped}


# ------------------------------------------------------------------------------------------------- solver B-limited
class ScaleSolver(CodeSolver):
    def run_scales(self, steps, t_cap_s, lr=1e-3):
        names = list(self.qm.t)
        mods = [get_mod(self.qm.model, n) for n in names]
        s0 = [self.qm.t[n].s.clone() for n in names]
        alphas = [torch.log(torch.expm1(s.clamp(min=1e-6).double())).float().requires_grad_(True) for s in s0]
        opt = torch.optim.AdamW(alphas, lr=lr, weight_decay=0.0)
        nsc = sum(s.numel() for s in s0)
        t_end = time.time() + t_cap_s
        for st in range(steps):
            if time.time() > t_end:
                self.log({"event": "time_cap", "step": st})
                return {"scale_steps": st, "time_capped": True}
            for m in mods:
                m.weight.requires_grad_(True)
            gsum = [torch.zeros_like(a) for a in alphas]
            tot = 0.0
            try:
                for mb in self._next(self.gm, "gi", self.cfg["G"]):
                    with torch.enable_grad():
                        L, comp = self.obj(mb)
                        gw = torch.autograd.grad(L, [m.weight for m in mods])
                    tot += float(L.detach())
                    for j, (n, x) in enumerate(zip(names, gw)):
                        qt = self.qm.t[n]
                        o, i_ = qt.q.shape
                        qz = qt.q.float().view(o, i_ // qt.gs, qt.gs) - qt.z.float()[:, :, None]
                        gsum[j] += (x.float().view(o, i_ // qt.gs, qt.gs) * qz).sum(-1)
                    self.n_grad_evals += 1
            finally:
                for m in mods:
                    m.weight.requires_grad_(False)
            reg = 0.0
            for j, a in enumerate(alphas):
                s = F.softplus(a.detach())
                g_s = gsum[j] / self.cfg["G"] + self.obj.lam.R * 2 * (s - s0[j]) / (s0[j] ** 2) / nsc
                reg += float((((s - s0[j]) / s0[j]) ** 2).sum()) / nsc
                a.grad = g_s * torch.sigmoid(a.detach())
            torch.nn.utils.clip_grad_norm_(alphas, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for n, a in zip(names, alphas):
                    self.qm.t[n].s = F.softplus(a).clamp(min=6.2e-5).half().float()
                    self.qm.refresh(n)
            if st % max(1, steps // 20) == 0 or st == steps - 1:
                self.log({"event": "scale_step", "step": st, "train_loss": tot / self.cfg["G"], "reg": reg,
                          "monitor_loss": self.loss(self.mon) if self.mon else None})
        return {"scale_steps": steps, "time_capped": False}


def run_solver(kind, qm, obj, grad_mbs, acc_mbs, mon_mbs, cfg, log):
    """kind in {code, scale, both}. Equal gradient-evaluation budget: n_layers * passes * P proposals x G mbs."""
    s = ScaleSolver(qm, obj, grad_mbs, acc_mbs, mon_mbs, cfg, log)
    nl = len(qm.model.model.layers)
    passes, P = cfg["passes"], cfg["P"]
    cap = cfg.get("time_cap_h", 3.0) * 3600
    t0 = time.time()
    if kind == "code":
        info = s.run(passes, cap)
    elif kind == "scale":
        info = s.run_scales(nl * passes * P, cap, lr=cfg.get("lr", 1e-3))
    elif kind == "both":
        info = s.run(max(1, passes // 2), cap / 2)
        info.update(s.run_scales(nl * max(1, passes - passes // 2) * P, cap / 2, lr=cfg.get("lr", 1e-3)))
    else:
        raise ValueError(kind)
    info.update(grad_evals=s.n_grad_evals, fwd_evals=s.n_fwd, solver_s=round(time.time() - t0, 1),
                legal=qm.legal(), codes_sha=qm.codes_sha())
    return info
