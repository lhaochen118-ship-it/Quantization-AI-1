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


def unorm_bound(x, e, eps, kappa=KAPPA):
    """L3 (core): u(x) = x / s(x), s(x) = sqrt(||x||^2/d + eps).  For ||x~ - x|| <= e:
    ||u(x~) - u(x)|| <= e / s_min,  s_min = sqrt(max(||x|| - e, 0)^2/d + eps).
    Domain (declared): e <= (1-kappa)||x||, s_min > 0, all finite.  Returns (bound, ok, u(x))."""
    d = x.shape[-1]
    r = x.norm(dim=-1)
    smin = torch.sqrt(torch.clamp(r - e, min=0.0) ** 2 / d + eps)
    u = x / torch.sqrt(r * r / d + eps)[..., None]
    B = e / smin
    ok = (e <= (1.0 - kappa) * r) & (smin > 0) & torch.isfinite(B) & torch.isfinite(r) & torch.isfinite(e)
    return B, ok, u


def norm_bound(x, e, g, gq, eps, kappa=KAPPA, factor=1.0):
    """L3: RMSNorm with gain.  ||g~*u(x~) - g*u(x)|| <= ||g~||_inf * e / s_min + ||(g~-g)*u(x)||.
    factor=2 reproduces the job brief's candidate constant (ablation only)."""
    Bu, ok, u = unorm_bound(x, e, eps, kappa)
    return factor * gq.abs().max() * Bu + ((gq - g) * u).norm(dim=-1), ok


def fold_gamma(p, g, keys):
    """L3c: W (g * u) = (W diag(g)) u  -- exact identity used to move the RMSNorm gain into the next linear."""
    q = dict(p)
    for k in keys:
        q[k] = p[k] * g[None, :]
    return q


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
    beta = beta.masked_fill(~mask, 0.0)
    P = aa["P"]
    vH, evH = v[gidx], ev[gidx]                                # H,S,dh ; H,S
    if variant == "naive":
        bmax = beta.max(-1).values
        l1 = torch.minimum(torch.expm1(2 * bmax), torch.full_like(bmax, 2.0))   # e^{R}-1, R = 2 beta_max, cap 2
        l1[:, 0] = 0.0
        vrad = torch.cummax(vH.norm(dim=-1), dim=1).values    # max_{s<=t} ||v_s - 0||
        evmax = torch.cummax(evH, dim=1).values
        do = evmax + l1 * vrad
        R = 2 * bmax
    else:
        sb = softmax_box(P, beta, mask)                        # L6, L6b
        R, tv, pr, ub = sb["R"], sb["tv"], sb["pr"], sb["u"]
        Dv = torch.cdist(vH, vH)                               # H,S,S
        diam = torch.cummax(Dv.masked_fill(~mask[None], 0.0).max(-1).values, dim=1).values   # max_{s,s'<=t}
        evmax = torch.cummax(evH, dim=1).values
        prD = pr @ Dv                                          # [h,t,j] = sum_s pr_s ||v_s - v_j||
        o = aa["o"]                                            # clean head outputs H,T,dh
        dist_o = (vH[:, None, :, :] - o[:, :, None, :]).norm(dim=-1)   # ||v_s - o_t||
        S1 = pr.sum(-1)
        # L7: o~-o = sum p~ dv + sum w v  (a)   = sum p dv + sum w v~  (b),  w = p~ - p, sum w = 0
        W1 = torch.minimum(evmax, (P * ub * evH[:, None, :]).sum(-1))
        W2 = torch.minimum(torch.minimum(tv * diam, prD.min(-1).values), (pr * dist_o).sum(-1))
        W3 = torch.minimum((P * evH[:, None, :]).sum(-1),
                           (P @ qv[gidx]).norm(dim=-1) + opv[gidx][:, None] * (P @ en))
        pre = (pr * evH[:, None, :]).sum(-1, keepdim=True)
        W4c = prD + pre - pr * evH[:, None, :] + evH[:, None, :] * (S1[..., None] - pr)
        W4 = torch.minimum(tv * (diam + 2 * evmax), W4c.min(-1).values)
        do = torch.minimum(W1 + W2, W3 + W4)                   # H,T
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


def softmax_box(P, beta, mask=None):
    """L6/L6b. P: clean softmax rows (...,S) (exact zeros where masked); beta: |dz_s| <= beta_s (0 where masked).
    Returns R (osc bound), tv (bound on ||p~-p||_1/2), pr_s = p_s*rho_s (|p~_s-p_s| <= pr_s), u_s (p~_s <= p_s u_s)."""
    S = P.shape[-1]
    valid = (P > 0) if mask is None else mask.expand_as(P)
    bm = beta.masked_fill(~valid, float("-inf"))
    if S >= 2:
        top2 = torch.topk(bm, 2, dim=-1).values
        R = torch.where(torch.isfinite(top2), top2, torch.zeros_like(top2)).sum(-1)   # sum of 2 largest (L6 cor.)
        R = torch.where(valid.sum(-1) >= 2, R, torch.zeros_like(R))
    else:
        R = torch.zeros(P.shape[:-1], dtype=DT)
    lam_p = torch.log((P * torch.exp(beta)).sum(-1, keepdim=True))       # LSE upper   (L6b)
    lam_m = -torch.log((P * torch.exp(-beta)).sum(-1, keepdim=True))     # -LSE lower
    rho = torch.maximum(torch.expm1(beta + lam_m), -torch.expm1(-beta - lam_p))
    pr = P * rho
    u = torch.exp(beta + lam_m)
    S1 = pr.sum(-1)
    tv = torch.minimum(torch.minimum(torch.tanh(R / 4.0), S1 - pr.max(-1).values), torch.ones_like(R))
    return dict(R=R, tv=tv, pr=pr, u=u)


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
    Returns dict(certified, B: (T,) bound on ||F~(X~)_t - F(X)_t|| (inf where not certified), sites, ...).
    variant 'full': gamma folded into the next linear (L3c) + refined attention/MLP bounds.
    variant 'naive': job-brief candidate constants (2/s_min, CS logits, e^R-1, centre 0, no folding) - ablation."""
    T = X.shape[0]
    bad = dict(certified=False, B=torch.full((T,), float("inf"), dtype=DT), B_raw=None, sites=[], e_resid=None)
    if not (bool(torch.isfinite(X).all()) and bool(torch.isfinite(rho).all())):
        return bad
    y, acts, xL = forward(params, X, cfg, keep=True)
    if not bool(torch.isfinite(y).all()):
        return bad
    e = rho.clone()
    ok = True
    sites = []
    for a, pc, pq in zip(acts, params["blocks"], qparams["blocks"]):
        if variant == "full":
            eu1, ok1, u1 = unorm_bound(a["x"], e, cfg["eps"], kappa)                    # L3
            ea, _ = attention_bound(fold_gamma(pc, pc["g1"], ("Wq", "Wk", "Wv")),     # L3c + L4-L8
                                    fold_gamma(pq, pq["g1"], ("Wq", "Wk", "Wv")), u1, eu1, a["attn"], cfg, variant)
        else:
            eu1, ok1 = norm_bound(a["x"], e, pc["g1"], pq["g1"], cfg["eps"], kappa, factor=2.0)
            ea, _ = attention_bound(pc, pq, a["n1"], eu1, a["attn"], cfg, variant)
        em_in = e + ea                                                                  # L2
        if variant == "full":
            eu2, ok2, u2 = unorm_bound(a["xm"], em_in, cfg["eps"], kappa)               # L3
            em, _ = mlp_bound(fold_gamma(pc, pc["g2"], ("Wg", "Wu")), fold_gamma(pq, pq["g2"], ("Wg", "Wu")),
                              u2, eu2, a["mlp"], variant)                               # L3c + L9-L10
        else:
            eu2, ok2 = norm_bound(a["xm"], em_in, pc["g2"], pq["g2"], cfg["eps"], kappa, factor=2.0)
            em, _ = mlp_bound(pc, pq, a["n2"], eu2, a["mlp"], variant)
        e_out = em_in + em                                                              # L2
        ok = ok and bool(ok1.all()) and bool(ok2.all())
        sites.append(dict(e_in=e, eu1=eu1, attn=ea, e_mid=em_in, eu2=eu2, mlp=em, e_out=e_out))
        e = e_out
        if not ok:
            break
    if not ok:
        bad.update(sites=sites)
        return bad
    ef, okf = norm_bound(xL, e, params["gf"], qparams["gf"], cfg["eps"], kappa,
                         factor=1.0 if variant == "full" else 2.0)                       # L3
    ok = bool(okf.all()) and bool(torch.isfinite(ef).all())
    B = ef if ok else torch.full_like(ef, float("inf"))
    return dict(certified=ok, B=B, B_raw=ef, sites=sites, y=y, e_resid=e)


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
