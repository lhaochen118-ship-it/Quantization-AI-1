"""SOQ: exact-permutation search for groupwise quantization (A02). See jobs/A02/PREREG_A02.md.

All errors are computed in ORIGINAL coordinates: a permutation P of a linear's input axis changes only which
columns share a quantization group; the quantized weight is mapped back (un-permuted) so that
J = tr(D H D^T), D = W - unperm(Q(W[:, P])), with H the (unpermuted) input second-moment matrix.
"""
import math, time
import torch
from . import lm


# ---------------------------------------------------------------- Hessians from the FP model
@torch.no_grad()
def collect_hessians(model, seqs, device=lm.DEVICE):
    """Returns per-layer dict {attn_in, o_in, mlp_in, down_in}: E[x x^T] (fp32, CPU) of each linear group's input."""
    keys = {"self_attn.q_proj": "attn_in", "self_attn.o_proj": "o_in", "mlp.gate_proj": "mlp_in", "mlp.down_proj": "down_in"}
    acc, hooks = {}, []
    for li, layer in enumerate(model.model.layers):
        for path, k in keys.items():
            lin = lm._get(layer, path)
            acc[(li, k)] = [torch.zeros(lin.in_features, lin.in_features, device=device, dtype=torch.float64), 0]

            def mk(key):
                def h(m, inp, out):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                    acc[key][0] += x.t() @ x
                    acc[key][1] += x.shape[0]
                return h
            hooks.append(lin.register_forward_hook(mk((li, k))))
    for s in seqs:
        model(s.unsqueeze(0).to(device))
    for h in hooks:
        h.remove()
    out = {}
    for (li, k), (H, n) in acc.items():
        out.setdefault(li, {})[k] = (H / n).float().cpu()
    return out


def consumers(model, Hs):
    """List of (name, W, H_key, axis_kind) for every quantized linear. axis_kind: 'res' | 'ffn' | 'o'."""
    out = []
    for li, layer in enumerate(model.model.layers):
        for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            out.append((f"{li}.{p}", lm._get(layer, p).weight.data, (li, "attn_in"), "res"))
        out.append((f"{li}.self_attn.o_proj", layer.self_attn.o_proj.weight.data, (li, "o_in"), "o"))
        for p in ("mlp.gate_proj", "mlp.up_proj"):
            out.append((f"{li}.{p}", lm._get(layer, p).weight.data, (li, "mlp_in"), "res"))
        out.append((f"{li}.mlp.down_proj", layer.mlp.down_proj.weight.data, (li, "down_in"), "ffn"))
    return out


# ---------------------------------------------------------------- quantize under a permutation, back to original coords
def quant_perm(W, H, P, method, bits=4, group=128):
    W = W.float()
    Wp = W[:, P] if P is not None else W
    if method == "rtn":
        Wq = lm.dequant_groups(*lm.rtn(Wp, bits, group), group)
    elif method == "gptq":
        Hp = H[P][:, P] if P is not None else H
        Wq = lm.dequant_groups(*lm.gptq(Wp, Hp, bits, group), group)
    elif method == "ao":
        Hp = H[P][:, P] if P is not None else H
        Wq = lm.gptq_actorder(Wp, Hp, bits, group, static=True)[0]
    elif method == "aog":
        Hp = H[P][:, P] if P is not None else H
        Wq = lm.gptq_actorder(Wp, Hp, bits, group, static=False)[0]
    else:
        raise ValueError(method)
    if P is not None:
        Wq = Wq[:, torch.argsort(P)]
    return Wq


def rel_err(W, Wq, H):
    D = W.float() - Wq
    return float(torch.sum((D @ H) * D) / torch.sum((W.float() @ H) * W.float()))


# ---------------------------------------------------------------- incremental group-error state
class GroupState:
    """Tracks J = Σ_c w_c tr(D_c H_c D_c^T) for consumers sharing one permutation P of their input axis.
    Supports exact incremental evaluation of proposals that re-partition a subset of groups."""

    def __init__(self, Ws, Hs, P, bits=4, group=128, device=lm.DEVICE):
        self.bits, self.g, self.dev = bits, group, device
        self.W = [w.float().to(device) for w in Ws]
        self.H = [h.float().to(device) for h in Hs]
        self.norm = [float(torch.sum((w @ h) * w)) for w, h in zip(self.W, self.H)]
        self.P = P.clone().to(device)
        self.n = self.W[0].shape[1]
        self.ng = self.n // group
        self.D, self.M = [], []
        for w, h in zip(self.W, self.H):
            D = w - quant_perm(w, h, self.P, "rtn", bits, group)
            self.D.append(D)
            self.M.append(D @ h)
        self.J = self.total()

    def total(self):
        return sum(float(torch.sum(D * M)) / nz for D, M, nz in zip(self.D, self.M, self.norm))

    def group_cols(self, gi, P=None):
        P = self.P if P is None else P
        return P[gi * self.g:(gi + 1) * self.g]

    def group_contrib(self):
        """Per-group share of J (diagonal-block approximation used only to pick proposals)."""
        c = torch.zeros(self.ng, device=self.dev)
        for D, M, nz in zip(self.D, self.M, self.norm):
            per_col = torch.sum(D * M, 0) / nz
            c += per_col[self.P].view(self.ng, self.g).sum(1)
        return c

    def delta(self, Pnew, groups):
        """Exact ΔJ if the columns of `groups` are re-partitioned as in Pnew (other groups unchanged)."""
        cols = torch.cat([self.group_cols(gi, Pnew) for gi in groups])
        tot, Es = 0.0, []
        for w, h, D, M, nz in zip(self.W, self.H, self.D, self.M, self.norm):
            Wq_new = torch.empty(w.shape[0], len(cols), device=self.dev)
            for k, gi in enumerate(groups):
                cg = self.group_cols(gi, Pnew)
                Wq_new[:, k * self.g:(k + 1) * self.g] = lm.dequant_groups(*lm.rtn(w[:, cg], self.bits, self.g), self.g)
            E = (w[:, cols] - Wq_new) - D[:, cols]
            d = 2 * torch.sum(E * M[:, cols]) + torch.sum(E * (E @ h[cols][:, cols]))
            tot += float(d) / nz
            Es.append(E)
        return tot, cols, Es

    def accept(self, Pnew, cols, Es, d):
        for k, (h, E) in enumerate(zip(self.H, Es)):
            self.D[k][:, cols] += E
            self.M[k] += E @ h[cols, :]
        self.P = Pnew
        self.J += d


def structured_search(state, K, gen):
    """SOQ proposals: group a ~ contribution, b uniform != a; swap a's max-absmax channel with the channel of b whose
    abs-max is closest to a's median abs-max. Accept iff exact ΔJ < 0."""
    colmax = torch.stack([w.abs().max(0).values / math.sqrt(nz) for w, nz in zip(state.W, state.norm)]).sum(0)
    acc = 0
    for _ in range(K):
        c = state.group_contrib().clamp(min=0) + 1e-12
        a = int(torch.multinomial((c / c.sum()).cpu(), 1, generator=gen))
        b = int(torch.randint(state.ng - 1, (1,), generator=gen))
        b = b + (b >= a)
        ca, cb = state.group_cols(a), state.group_cols(b)
        ia = int(torch.argmax(colmax[ca]))  # channel index within group a
        med = colmax[ca].median()
        ib = int(torch.argmin((colmax[cb] - med).abs()))
        Pn = state.P.clone()
        pa, pb = a * state.g + ia, b * state.g + ib
        Pn[pa], Pn[pb] = state.P[pb], state.P[pa]
        d, cols, Es = state.delta(Pn, [a, b])
        if d < 0:
            state.accept(Pn, cols, Es, d)
            acc += 1
    return acc


def reshuffle_search(state, K, gen, frac=0.10):
    """InvarExplore-style: random reshuffle of `frac` of channels; accept iff exact ΔJ < 0."""
    acc = 0
    m = max(2, int(frac * state.n))
    for _ in range(K):
        pos = torch.randperm(state.n, generator=gen)[:m].to(state.dev)
        Pn = state.P.clone()
        Pn[pos] = state.P[pos[torch.randperm(m, generator=gen).to(state.dev)]]
        groups = sorted(set((pos // state.g).tolist()))
        d, cols, Es = state.delta(Pn, groups)
        if d < 0:
            state.accept(Pn, cols, Es, d)
            acc += 1
    return acc
