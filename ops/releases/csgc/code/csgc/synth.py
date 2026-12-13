"""Synthetic streaming attention traces for the CPU falsification (A1-01). No language model.

A synthetic 'model' (fixed by model_seed) has L layers x H kv-heads x g query heads (GQA) and a W_O per layer.
Documents (doc_seed) draw tokens from it. Structure, chosen a priori (PREREG_CSGC_V1 §A1):
  keys    k_t = mu + U_k z_t + 0.3 n_t, mu with 4 outlier channels (|6|), sink token 0 with a large key; RoPE on q,k
  queries q_t = beta * (U_k[:, :r] diag(sv) c_t + rec * (k_{t-delta} - mu) + 0.6 sink + qmu * mu) (+ shift option)
          sv_i = cond^(-(i-1)/(r-1)): effective rank r, condition number cond (near-null directions for large cond)
  values  v_t = U_v w_t + 0.3 n_t, 3% value-outlier tokens scaled x4
Cross-term regime knob (planted; realised sign is verified and also stratified post hoc):
  'pos'  : 5% co-outlier tokens carry a key outlier along direction e AND a x4 value; queries attend along e.
           Clipping lowers their logits (dp<0) while shrinking their values -> positive K/V cross term.
  'neg'  : key-outlier tokens attended along e keep normal values; the x4 value outliers sit on the token right
           after each key outlier (co-attended through recency), which gains the mass lost -> negative cross term.
  'zero' : key outliers not query-aligned; value outliers random -> near-zero cross term."""
import math
import torch

DEFAULT = {"L": 4, "H": 2, "g": 4, "d": 64, "T": 512, "r": 8, "cond": 10.0, "beta": 1.5, "rec": 0.8,
           "regime": "zero", "shift": 0.0, "qmu": 0.3, "rope": True}


def rope(x, base=10000.0):
    """Rotary position embedding on the last dim (half-split convention, as in Qwen2/Llama)."""
    T, d = x.shape[-2], x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, dtype=x.dtype) / d)
    ang = torch.arange(T, dtype=x.dtype)[:, None] * inv[None, :]
    c, s = torch.cos(ang), torch.sin(ang)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


def _orth(gen, d, r, dtype):
    q, _ = torch.linalg.qr(torch.randn(d, max(r, 1), generator=gen, dtype=dtype))
    return q[:, :r]


def make_model(model_seed, p, dtype=torch.float64):
    gen = torch.Generator().manual_seed(int(model_seed))
    L, H, g, d = p["L"], p["H"], p["g"], p["d"]
    M = []
    for _ in range(L * H):
        mu = 0.5 * torch.randn(d, generator=gen, dtype=dtype)
        oc = torch.randperm(d, generator=gen)[:4]
        mu[oc] = 6.0 * torch.sign(torch.randn(4, generator=gen, dtype=dtype))
        Uk = _orth(gen, d, 16, dtype)
        Uv = _orth(gen, d, 16, dtype)
        e = _orth(gen, d, 1, dtype)[:, 0]
        sink = _orth(gen, d, 1, dtype)[:, 0]
        Ush = _orth(gen, d, 16, dtype)  # shifted query subspace (distribution-shift stress)
        M.append({"mu": mu, "Uk": Uk, "Uv": Uv, "e": e, "sink": sink, "Ush": Ush})
    Wo = [torch.randn(H * g * d, H * g * d, generator=gen, dtype=dtype) / math.sqrt(H * g * d) for _ in range(L)]
    return {"heads": M, "Wo": Wo, "p": dict(p), "seed": int(model_seed)}


def make_doc(model, doc_seed, dtype=torch.float64):
    """Returns Qg [L,H,g,T,d], K, V [L,H,T,d] (float64) and doc meta."""
    p = model["p"]
    gen = torch.Generator().manual_seed(int(doc_seed) * 7919 + model["seed"])
    L, H, g, d, T = p["L"], p["H"], p["g"], p["d"], p["T"]
    r = max(1, int(p["r"]))
    sv = torch.tensor([p["cond"] ** (-(i / max(r - 1, 1))) for i in range(r)], dtype=dtype)
    Q = torch.zeros(L * H, g, T, d, dtype=dtype)
    K = torch.zeros(L * H, T, d, dtype=dtype)
    V = torch.zeros(L * H, T, d, dtype=dtype)
    reg = p["regime"]
    for i, h in enumerate(model["heads"]):
        z = torch.randn(T, 16, generator=gen, dtype=dtype)
        k = h["mu"] + z @ h["Uk"].T + 0.3 * torch.randn(T, d, generator=gen, dtype=dtype)
        k[0] = h["mu"] + 8.0 * h["sink"]
        w = torch.randn(T, 16, generator=gen, dtype=dtype)
        v = w @ h["Uv"].T + 0.3 * torch.randn(T, d, generator=gen, dtype=dtype)
        vout = torch.rand(T, generator=gen) < 0.03
        v[vout] *= 4.0
        kout = (torch.rand(T, generator=gen) < 0.05)
        kout[0] = False
        k[kout] += 6.0 * h["e"]
        if reg == "pos":
            v[kout] *= 4.0
        elif reg == "neg":
            nxt = torch.roll(kout, 1)
            nxt[0] = False
            v[nxt & ~kout] *= 4.0
        K[i], V[i] = k, v
        for j in range(g):
            c = torch.randn(T, r, generator=gen, dtype=dtype) * sv
            if r <= 16:
                base = c @ (h["Uk"][:, :r]).T * 1.5
            else:  # r > 16: extend the key latent basis by its deterministic orthogonal complement (no extra RNG)
                Pc = torch.eye(d, dtype=dtype) - h["Uk"] @ h["Uk"].T
                Uc = torch.linalg.svd(Pc)[0][:, : r - 16]
                base = (c[:, :16] @ h["Uk"].T + c[:, 16:] @ Uc.T) * 1.5
            delta = torch.randint(1, 24, (T,), generator=gen)
            src = (torch.arange(T) - delta).clamp_min(0)
            q = base + p["rec"] * (k[src] - h["mu"]) + 0.6 * h["sink"] + p["qmu"] * h["mu"]
            if reg in ("pos", "neg"):
                q = q + 0.35 * h["e"]
            if p.get("shift", 0.0) > 0:  # distribution shift: alternate 128-token segments use another subspace, so
                seg = (torch.arange(T) // 128) % 2 == 1  # a block's probe window and its future often differ
                c2 = torch.randn(T, 16, generator=gen, dtype=dtype)
                q[seg] = (1 - p["shift"]) * q[seg] + p["shift"] * (c2[seg] @ h["Ush"].T) * 1.5
            Q[i, j] = p["beta"] * (rope(q) if p.get("rope") else q)
        if p.get("rope"):
            K[i] = rope(K[i])
    sh = lambda x: x.reshape(L, H, *x.shape[1:])
    return sh(Q), sh(K), sh(V)
