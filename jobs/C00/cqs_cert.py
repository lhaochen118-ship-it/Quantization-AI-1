"""C00 CQS - input-local compositional output-error certificate for a quantized pre-norm transformer.

Everything is float64 torch so that (a) the exact reference error is computed to ~1e-15 relative
precision and (b) the certificate is differentiable (used by the adversarial counterexample search).

Lemma IDs (L1..L12) refer to proof_notes.md.  Each bound is the min of several valid bounds; the min of
valid upper bounds is a valid upper bound (proof_notes.md, Remark R0).

Model (Llama/Qwen style, one sequence, causal):
    x_{l+1/2} = x_l + Attn_l(N1_l(x_l));  x_{l+1} = x_{l+1/2} + MLP_l(N2_l(x_{l+1/2}));  y = Nf(x_L)
    N(x) = g * x / sqrt(mean(x^2) + eps)    (RMSNorm)
    Attn: q,k,v = W n + b (per head), RoPE on q,k, causal softmax(q.k/sqrt(dh)), GQA, o_proj
    MLP:  W_d (silu(W_g n + b_g) * (W_u n + b_u)) + b_d
"""
import math
import torch

DT = torch.float64
# L9: sup_x |silu'(x)| = silu'(x*) = 1.0998393201..., x* = 2.39935732 solves x*tanh(x/2) = 2.  Rounded UP.
C_SILU = 1.09984
KAPPA = 0.5  # L3 domain: e <= (1 - KAPPA) * ||x_clean|| at every RMSNorm site


# ----------------------------------------------------------------------------- model
def silu(x):
    return x * torch.sigmoid(x)


def rope_tables(T, dh, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, dtype=DT) / dh))
    ang = torch.arange(T, dtype=DT)[:, None] * inv[None, :]
    cos = torch.cat([ang.cos(), ang.cos()], -1)
    sin = torch.cat([ang.sin(), ang.sin()], -1)
    return cos, sin  # (T, dh)


def rope(x, cos, sin, inverse=False):
    """Rotate-half RoPE: R_t acts on pairs (i, i+dh/2) as a planar rotation by t*theta_i (orthogonal, L4)."""
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], -1)
    return x * cos - rot * sin if inverse else x * cos + rot * sin


def rmsnorm(x, g, eps):
    return g * x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps)


def attention(p, n, cfg):
    T = n.shape[0]
    H, Hkv, dh = cfg["H"], cfg["Hkv"], cfg["dh"]
    cos, sin = rope_tables(T, dh, cfg.get("rope_base", 10000.0))
    qp = (n @ p["Wq"].T + p["bq"]).view(T, H, dh).transpose(0, 1)
    kp = (n @ p["Wk"].T + p["bk"]).view(T, Hkv, dh).transpose(0, 1)
    v = (n @ p["Wv"].T + p["bv"]).view(T, Hkv, dh).transpose(0, 1)
    q, k = rope(qp, cos, sin), rope(kp, cos, sin)
    rep = H // Hkv
    kk, vv = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
    z = q @ kk.transpose(-1, -2) / math.sqrt(dh)
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    z = z.masked_fill(~mask, float("-inf"))
    P = torch.softmax(z, -1)
    o = P @ vv
    ocat = o.transpose(0, 1).reshape(T, H * dh)
    out = ocat @ p["Wo"].T + p["bo"]
    return out, dict(q=q, k=k, v=v, P=P, o=o, ocat=ocat, cos=cos, sin=sin)


def mlp(p, n):
    a = n @ p["Wg"].T + p["bg"]
    b = n @ p["Wu"].T + p["bu"]
    h = silu(a) * b
    return h @ p["Wd"].T + p["bd"], dict(a=a, b=b, h=h)


def forward(params, X, cfg, keep=False):
    acts = []
    x = X
    for p in params["blocks"]:
        n1 = rmsnorm(x, p["g1"], cfg["eps"])
        ao, aa = attention(p, n1, cfg)
        xm = x + ao
        n2 = rmsnorm(xm, p["g2"], cfg["eps"])
        mo, ma = mlp(p, n2)
        if keep:
            acts.append(dict(x=x, n1=n1, attn=aa, ao=ao, xm=xm, n2=n2, mlp=ma, mo=mo))
        x = xm + mo
    y = rmsnorm(x, params["gf"], cfg["eps"])
    return (y, acts, x) if keep else y


# ----------------------------------------------------------------------------- bounds
def opnorm(M):
    """Spectral norm (largest singular value), batched over leading dims. Exact SVD in float64."""
    return torch.linalg.matrix_norm(M, ord=2)


def linear_bound(Wq_, dW, db, x, e):
    """L1: ||W~(x+d) + b~ - (Wx + b)|| <= ||W~||_2 e + ||dW x + db||   (x: (...,n), e: (...))."""
    return opnorm(Wq_) * e + (x @ dW.T + db).norm(dim=-1)


def norm_bound(x, e, g, gq, eps, kappa=KAPPA):
    """L3: RMSNorm local bound.  Returns (bound, certified_mask).
    ||g~*u(x~) - g*u(x)|| <= ||g~||_inf * e / s_min + ||(g~-g)*u(x)||,  s_min = sqrt(max(||x||-e,0)^2/d + eps).
    Domain: e <= (1-kappa)||x|| and s_min > 0 and everything finite."""
    d = x.shape[-1]
    r = x.norm(dim=-1)
    smin = torch.sqrt(torch.clamp(r - e, min=0.0) ** 2 / d + eps)
    u = x / torch.sqrt(r * r / d + eps)[..., None]
    B = gq.abs().max() * e / smin + ((gq - g) * u).norm(dim=-1)
    ok = (e <= (1.0 - kappa) * r) & (smin > 0) & torch.isfinite(B) & torch.isfinite(r) & torch.isfinite(e)
    return B, ok


def softmax_l1_bound(osc):
    """L6: ||softmax(z+delta) - softmax(z)||_1 <= 2 tanh(osc(delta)/4) (tight)."""
    return 2.0 * torch.tanh(osc / 4.0)


def attention_bound(pc, pq, n, en, aa, cfg, variant="full"):
    """L4-L8.  n: clean normalized input (T,d); en: (T,) bounds on ||n~_t - n_t||; aa: clean attention acts.
    Returns per-token bound (T,) on ||Attn~(n~) - Attn(n)|| and a dict of intermediate terms.
    variant 'naive' uses the candidate constants of the job brief (e^R - 1, CS logits, center c=0 radius)."""
    T, d = n.shape
    H, Hkv, dh = cfg["H"], cfg["Hkv"], cfg["dh"]
    rep = H // Hkv
    gidx = torch.arange(H) // rep
    cos, sin = aa["cos"], aa["sin"]
    sq = math.sqrt(dh)
    # --- L1 per head for q,k,v (pre-RoPE); RoPE preserves norms (L4)
    Wq_h = pq["Wq"].view(H, dh, d); Wk_h = pq["Wk"].view(Hkv, dh, d); Wv_h = pq["Wv"].view(Hkv, dh, d)
    dWq, dWk, dWv = pq["Wq"] - pc["Wq"], pq["Wk"] - pc["Wk"], pq["Wv"] - pc["Wv"]
    qq = (n @ dWq.T + (pq["bq"] - pc["bq"])).view(T, H, dh).transpose(0, 1)      # H,T,dh  exact quant term
    qk = (n @ dWk.T + (pq["bk"] - pc["bk"])).view(T, Hkv, dh).transpose(0, 1)
    qv = (n @ dWv.T + (pq["bv"] - pc["bv"])).view(T, Hkv, dh).transpose(0, 1)
    opq, opk, opv = opnorm(Wq_h), opnorm(Wk_h), opnorm(Wv_h)
    eq = opq[:, None] * en[None, :] + qq.norm(dim=-1)        # H,T   bound on ||dq_t|| (L1+L4)
    ek = opk[:, None] * en[None, :] + qk.norm(dim=-1)        # Hkv,T
    ev = opv[:, None] * en[None, :] + qv.norm(dim=-1)
    q, k, v = aa["q"], aa["k"], aa["v"]                      # clean, post-RoPE
    kH, ekH = k[gidx], ek[gidx]
    qn, kn = q.norm(dim=-1), kH.norm(dim=-1)
    # --- L5 logit perturbation bounds  |dz_ts| <= beta_ts
    beta_cs = ((qn + eq)[:, :, None] * ekH[:, None, :] + eq[:, :, None] * kn[:, None, :]) / sq   # L5(a)
    if variant == "naive":
        beta = beta_cs
    else:
        # L5(b) structured: q.dk = (W~k^T R_s^T q_t).dn_s + q_t.(R_s qk_s); dq.k = (W~q^T R_t^T k_s).dn_t + (R_t qq_t).k_s
        qk_rot = rope(qk, cos, sin)[gidx]                    # H,S,dh  (R_s qk_s)
        qq_rot = rope(qq, cos, sin)                          # H,T,dh  (R_t qq_t)
        A1 = (q @ qk_rot.transpose(-1, -2)).abs()            # H,T,S
        B1 = (qq_rot @ kH.transpose(-1, -2)).abs()
        # R_s^T q_t for all (t,s): inverse rotation at position s applied to q_t
        q_inv = rope(q[:, :, None, :].expand(H, T, T, dh), cos[None, None], sin[None, None], inverse=True)  # H,T,S,dh
        k_inv = rope(kH[:, None, :, :].expand(H, T, T, dh), cos[None, :, None, :], sin[None, :, None, :], inverse=True)  # R_t^T k_s
        A2 = torch.einsum("htsi,hid->htsd", q_inv, Wk_h[gidx]).norm(dim=-1) * en[None, None, :]
        B2 = torch.einsum("htsi,hid->htsd", k_inv, Wq_h).norm(dim=-1) * en[None, :, None]
        C2 = eq[:, :, None] * ekH[:, None, :]
        beta = torch.minimum(beta_cs, (A1 + A2 + B1 + B2 + C2) / sq)
    mask = torch.ones(T, T, dtype=torch.bool).tril()
    bm = beta.masked_fill(~mask, float("-inf"))
    # osc(dz over s<=t) <= sum of two largest beta (L6 corollary); single key -> osc = 0
    if T >= 2:
        top2 = torch.topk(bm, 2, dim=-1).values
        top2 = torch.where(torch.isfinite(top2), top2, torch.zeros_like(top2))
        R = top2.sum(-1)
        R = torch.cat([torch.zeros_like(R[:, :1]), R[:, 1:]], 1)
    else:
        R = torch.zeros(H, T, dtype=DT)
    if variant == "naive":
        l1 = torch.minimum(torch.expm1(2 * bm.max(-1).values.clamp(min=0)), torch.full_like(R, 2.0))  # e^{2 beta_max}-1, cap 2
        tvdiam_coef = l1  # times max ||v_s - 0||
        vrad = torch.cummax(v.norm(dim=-1), dim=1).values[gidx]
        evmax = torch.cummax(ev, dim=1).values[gidx]
        do = evmax + tvdiam_coef * vrad
    else:
        tv = torch.tanh(R / 4.0)                             # L6: TV = ||p~-p||_1 / 2 <= tanh(R/4)
        Dv = torch.cdist(v, v)                               # Hkv,S,S  (L7 diameter)
        Dv = Dv.masked_fill(~mask[None], 0.0)
        diam = torch.cummax(Dv.max(-1).values, dim=1).values[gidx]   # max_{s,s'<=t}
        evmax = torch.cummax(ev, dim=1).values[gidx]
        var1 = evmax + tv * diam                             # L7(a)
        P = aa["P"]
        var2 = (P @ qv[gidx]).norm(dim=-1) + opv[gidx][:, None] * (P @ en) + tv * (diam + 2 * evmax)   # L7(b)
        do = torch.minimum(var1, var2)                       # H,T
    # --- L8 concat + o_proj
    Eo = torch.sqrt((do * do).sum(0))
    Wo_t = pq["Wo"]
    opo = opnorm(Wo_t)
    opo_h = opnorm(Wo_t.view(Wo_t.shape[0], H, dh).transpose(0, 1))
    qo = (aa["ocat"] @ (pq["Wo"] - pc["Wo"]).T + (pq["bo"] - pc["bo"])).norm(dim=-1)
    if variant == "naive":
        Bo = opo * Eo + qo
    else:
        Bo = torch.minimum(opo * Eo, (opo_h[:, None] * do).sum(0)) + qo
    return Bo, dict(eq=eq, ek=ek, ev=ev, beta=beta, R=R, do=do)


def mlp_bound(pc, pq, n, en, ma, variant="full"):
    """L1, L9, L10.  Per-token bound on ||MLP~(n~) - MLP(n)||."""
    c = C_SILU
    a, b, h = ma["a"], ma["b"], ma["h"]
    dWg, dWu, dWd = pq["Wg"] - pc["Wg"], pq["Wu"] - pc["Wu"], pq["Wd"] - pc["Wd"]
    qg = n @ dWg.T + (pq["bg"] - pc["bg"])
    qu = n @ dWu.T + (pq["bu"] - pc["bu"])
    Wg, Wu, Wd = pq["Wg"], pq["Wu"], pq["Wd"]
    opg, opu, opd = opnorm(Wg), opnorm(Wu), opnorm(Wd)
    alpha = opg * en + qg.norm(dim=-1)     # ||da|| (L1)
    beta = opu * en + qu.norm(dim=-1)      # ||db|| (L1)
    sa = silu(a)
    binf = b.abs().max(-1).values
    Q = (h @ dWd.T + (pq["bd"] - pc["bd"])).norm(dim=-1)
    # L10(A)
    S = torch.minimum(sa.abs() + c * alpha[:, None], a.abs() + alpha[:, None]).max(-1).values
    dhA = S * beta + c * binf * alpha
    if variant == "naive":
        return opd * dhA + Q, dict(alpha=alpha, beta=beta)
    # L10(B)
    dhB = sa.abs().max(-1).values * beta + c * (binf + beta) * alpha
    # L10(C) data-dependent
    DsaWu = sa[:, :, None] * Wu[None]                      # T,F,d = diag(silu(a_t)) W~u
    DbWg = b[:, :, None] * Wg[None]
    nDsaWu, nDbWg = opnorm(DsaWu), opnorm(DbWg)
    T1 = nDsaWu * en + (sa * qu).norm(dim=-1)
    T2 = c * (nDbWg * en + (b * qg).norm(dim=-1))
    T3 = c * alpha * beta
    dhC = T1 + T2 + T3
    dh = torch.minimum(torch.minimum(dhA, dhB), dhC)
    boundAB = opd * dh + Q
    # L10(D): push W~d inside (path norms)
    P1 = opnorm(Wd[None] @ DsaWu) * en + ((sa * qu) @ Wd.T).norm(dim=-1)
    P2 = torch.minimum(opd * T2, c * opnorm(Wd[None] * b[:, None, :]) * alpha)
    P3 = opd * T3
    boundD = P1 + P2 + P3 + Q
    return torch.minimum(boundAB, boundD), dict(alpha=alpha, beta=beta)


def certify(params, qparams, X, rho, cfg, variant="full", kappa=KAPPA):
    """Theorem T1 (L11): input-local certificate.
    X: clean input (T,d); rho: (T,) bound on ||X~_t - X_t||; params: clean weights; qparams: quantized weights.
    Returns dict(certified: bool, B: (T,) bound on ||F~(X~)_t - F(X)_t|| (inf where not certified), sites...)."""
    y, acts, xL = forward(params, X, cfg, keep=True)
    e = rho.clone()
    ok = torch.isfinite(X).all() & torch.isfinite(rho).all()
    sites = []
    for a, pc, pq in zip(acts, params["blocks"], qparams["blocks"]):
        en1, ok1 = norm_bound(a["x"], e, pc["g1"], pq["g1"], cfg["eps"], kappa)        # L3
        ea, _ = attention_bound(pc, pq, a["n1"], en1, a["attn"], cfg, variant)          # L4-L8
        em_in = e + ea                                                                  # L2
        en2, ok2 = norm_bound(a["xm"], em_in, pc["g2"], pq["g2"], cfg["eps"], kappa)    # L3
        em, _ = mlp_bound(pc, pq, a["n2"], en2, a["mlp"], variant)                      # L10
        e_out = em_in + em                                                              # L2
        ok = ok & ok1.all() & ok2.all()
        sites.append(dict(e_in=e, en1=en1, attn=ea, e_mid=em_in, en2=en2, mlp=em, e_out=e_out))
        e = e_out
    ef, okf = norm_bound(xL, e, params["gf"], qparams["gf"], cfg["eps"], kappa)          # L3
    ok = ok & okf.all() & torch.isfinite(ef).all()
    B = ef if bool(ok) else torch.full_like(ef, float("inf"))
    return dict(certified=bool(ok), B=B, B_raw=ef, sites=sites, y=y, e_resid=e)


# ----------------------------------------------------------------------------- quantization / toy model
def rtn_groupwise(W, bits, group):
    """Asymmetric min-max round-to-nearest, groups of `group` along the input dim."""
    m, n = W.shape
    Wg = W.reshape(m, n // group, group)
    lo, hi = Wg.min(-1, keepdim=True).values, Wg.max(-1, keepdim=True).values
    qmax = 2 ** bits - 1
    scale = torch.clamp((hi - lo) / qmax, min=1e-12)
    zq = torch.round(-lo / scale)
    Q = torch.clamp(torch.round(Wg / scale) + zq, 0, qmax)
    return ((Q - zq) * scale).reshape(m, n)


QUANT_KEYS = ("Wq", "Wk", "Wv", "Wo", "Wg", "Wu", "Wd")


def quantize_params(params, bits, group, bias_noise=0.0, gamma_bits=None, gen=None):
    qp = {"blocks": [], "gf": params["gf"].clone()}
    for p in params["blocks"]:
        q = {k: v.clone() for k, v in p.items()}
        for k in QUANT_KEYS:
            q[k] = rtn_groupwise(p[k], bits, group)
        if bias_noise > 0:
            for k in ("bq", "bk", "bv", "bo", "bg", "bu", "bd"):
                if p[k].abs().sum() > 0:
                    q[k] = p[k] + bias_noise * p[k].abs().mean() * torch.randn(p[k].shape, dtype=DT, generator=gen)
        if gamma_bits:
            for k in ("g1", "g2"):
                q[k] = rtn_groupwise(p[k][None, :], gamma_bits, p[k].numel())[0]
        qp["blocks"].append(q)
    if gamma_bits:
        qp["gf"] = rtn_groupwise(params["gf"][None, :], gamma_bits, params["gf"].numel())[0]
    return qp


def rand_weight(m, n, gen, dist="gauss", scale=1.0):
    if dist == "gauss":
        W = torch.randn(m, n, dtype=DT, generator=gen)
    elif dist == "student":  # heavy-tailed (t, 3 dof) like real LLM weights
        z = torch.randn(m, n, dtype=DT, generator=gen)
        chi = (torch.randn(m, n, 3, dtype=DT, generator=gen) ** 2).sum(-1)
        W = z / torch.sqrt(chi / 3) / math.sqrt(3.0)
    else:
        raise ValueError(dist)
    return scale * W / math.sqrt(n)


def make_model(cfg, gen, dist="gauss", qk_temp=1.0, bias=False, gamma_spread=0.2):
    d, H, Hkv, dh, F = cfg["d"], cfg["H"], cfg["Hkv"], cfg["dh"], cfg["F"]
    z = lambda m: torch.zeros(m, dtype=DT)
    rb = lambda m: 0.1 * torch.randn(m, dtype=DT, generator=gen) if bias else z(m)
    gam = lambda: torch.exp(gamma_spread * torch.randn(d, dtype=DT, generator=gen))
    blocks = []
    for _ in range(cfg["L"]):
        blocks.append(dict(
            g1=gam(), g2=gam(),
            Wq=rand_weight(H * dh, d, gen, dist, qk_temp), bq=rb(H * dh),
            Wk=rand_weight(Hkv * dh, d, gen, dist, qk_temp), bk=rb(Hkv * dh),
            Wv=rand_weight(Hkv * dh, d, gen, dist), bv=rb(Hkv * dh),
            Wo=rand_weight(d, H * dh, gen, dist, 0.7), bo=z(d),
            Wg=rand_weight(F, d, gen, dist), bg=z(F), Wu=rand_weight(F, d, gen, dist), bu=z(F),
            Wd=rand_weight(d, F, gen, dist, 0.7), bd=z(d)))
    return {"blocks": blocks, "gf": gam()}


def make_input(T, d, gen, outlier=False):
    X = torch.randn(T, d, dtype=DT, generator=gen)
    if outlier:  # LLM-like massive activations on a few channels / the first token
        ch = torch.randperm(d, generator=gen)[:2]
        X[:, ch] *= 8.0
        X[0] *= 4.0
    return X


def rand_sphere(shape, radius, gen):
    """Random directions with per-row norm == radius (radius broadcast over last dim)."""
    D = torch.randn(*shape, dtype=DT, generator=gen)
    return D / D.norm(dim=-1, keepdim=True) * radius[..., None]
