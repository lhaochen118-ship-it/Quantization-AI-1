"""Causal streaming codec simulation on captured traces (plan §03), batched over (layer, kv-head).

Semantics (unit-tested): block b = tokens [bB, bB+B), e_b = bB+B-1. After query e_b+R has been processed the block
is sealed: K encoded on the RTN per-channel grid, V codes optionally refined, original block discarded. Queries
t > s_b = e_b+R see the block quantized; queries <= s_b saw it at full precision. Causal probes for block b are
queries at positions in (e_b, s_b] (already observed at seal). Teacher at seal = attention over the CURRENT hybrid
cache (earlier sealed blocks as encoded by this arm, residual FP) with the original block (plan §02 hybrid teacher).
Codes of block b depend only on Q/K/V at positions <= s_b (no-future invariant, checked by perturbation tests).

Arms: rtn | separate (target P'V_B, ignores key error) | origkey (original-key attention P, target Y) |
coupled (AKV: target Y given quantized keys) | shuffled (placebo: key-error compensation signal permuted across
probe rows) | joint (direct joint K/V output fit with straight-through rounding, same grids) | ridge (continuous
capacity bound, NOT a codec). Probe policies: causal | oracle (future queries, diagnostic only) | random
(Gaussian, moment-matched to causal probes) | historical (queries before the block, RoPE-misaligned control)."""
import time
import torch
from .attn import mixed_attention
from .quant import Codec, encode, decode, k_channel_params, token_group_params, tg_view
from .solver import coord_descent, ridge_delta, spectrum, ste_round

ARMS = ("rtn", "separate", "origkey", "coupled", "shuffled", "joint", "ridge", "ridgepolish", "ridge_rtn")
DISCRETE = ("separate", "origkey", "coupled", "shuffled", "ridgepolish")  # share the candidate's lambda


def blocks_for(T, B, R):
    out = []
    for b in range(T // B):
        st, en = b * B, b * B + B
        s = en - 1 + R
        if s <= T - 2:  # at least one future query exists
            out.append((st, en, s))
    return out


def seal_vector(T, blocks, device):
    sv = torch.full((T,), T + 10 ** 9, device=device, dtype=torch.long)
    for st, en, s in blocks:
        sv[st:en] = s
    return sv


def stride_of(B, R, m):
    return max(1, R // m)


def probe_positions(policy, st, en, s, T, m, device):
    """'stride' (incremental codec, K07+): positions e_b + k*(R//m), k=1..m (all <= seal). With R//m dividing B
    every pending block shares the same probe lattice, so the probe state is ~m queries, not the whole window."""
    if policy == "stride":
        st_ = stride_of(en - st, s - (en - 1), m)
        p = (en - 1) + st_ * torch.arange(1, m + 1, device=device)
        return p[p <= s]
    if policy in ("causal", "random"):
        lo, hi = en, s
    elif policy == "oracle":
        lo, hi = s + 1, T - 1
    elif policy == "historical":
        if st == 0:
            lo, hi = en, s  # no history: fall back to causal window (recorded in audit)
        else:
            lo, hi = 0, st - 1
    else:
        raise ValueError(policy)
    n = hi - lo + 1
    if n <= m:
        return torch.arange(lo, hi + 1, device=device)
    return torch.unique(torch.linspace(lo, hi, m, device=device).round().long())


def _clip(s, z, a, qmax):
    """Shrink an affine grid's range around its centre by factor a (static calibration control)."""
    hi = z + s * qmax
    c, half = (z + hi) / 2, (hi - z) / 2 * a
    return (2 * half / qmax).clamp_min(1e-8), c - half


def seal_block(Qp, ppos, Kc, Vc, st, en, codec, arm, bi=0, lam=0.0, sweeps=3, ridge_lam=1e-2, joint_steps=32,
               joint_lr=0.05, want_spectrum=False, perm_seed=1234, clip=None, isolated=False):
    """Encode one sealed block. Qp [L,Hkv,g,m,d] probes at positions ppos; Kc/Vc [L,Hkv,S,d] = hybrid context with
    the ORIGINAL block at [st,en) (earlier blocks as already encoded, later tokens FP). Shared by the trace
    simulation and the true incremental cache (identical arithmetic)."""
    L, Hkv, g, mm, d = Qp.shape
    dv = Vc.shape[-1]
    dev = Qp.device
    scale = d ** -0.5
    B, bits = en - st, codec.bits
    S = Kc.shape[-2]
    N = L * Hkv
    moves_tot = 0
    kb, vb = Kc[..., st:en, :].clone(), Vc[..., st:en, :].clone()
    ks, kz = k_channel_params(kb, bits)
    vs, vz = token_group_params(vb, bits, codec.group)
    if clip is not None:  # static per-(layer, kv-head) range factors, same grid family and bytes
        ks, kz = _clip(ks, kz, clip[0][:, :, None, None], 2 ** bits - 1)
        vs, vz = _clip(vs, vz, clip[1][:, :, None, None, None], 2 ** bits - 1)
    kcode = encode(kb, ks, kz, bits)
    kqb = decode(kcode, ks, kz)
    vcode = encode(tg_view(vb, codec.group), vs, vz, bits)
    vq0 = decode(vcode, vs, vz).reshape(vb.shape)
    ar = torch.arange(S, device=dev)[None, :]
    vis = ar <= ppos[:, None]
    if isolated:  # isolated-block control: standalone block softmax (no background)
        vis = vis & (ar >= st) & (ar < en)
    sf = torch.matmul(Qp, Kc.unsqueeze(2).transpose(-1, -2)) * scale  # [L,Hkv,g,m,S]
    sf = sf.masked_fill(~vis, float("-inf"))
    sq = sf.clone()
    sq[..., st:en] = (torch.matmul(Qp, kqb.unsqueeze(2).transpose(-1, -2)) * scale).masked_fill(~vis[:, st:en], float("-inf"))
    P, Pq = torch.softmax(sf, -1), torch.softmax(sq, -1)
    Vc4 = Vc.unsqueeze(2)
    Y = torch.matmul(P, Vc4)  # hybrid teacher (original block)
    Yq = torch.matmul(Pq, Vc4)  # quantized keys, original values
    PB, PqB = P[..., st:en], Pq[..., st:en]
    r = g * mm
    flat = lambda x: x.reshape(N, r, x.shape[-1])
    A = flat(PqB)
    a_key = flat(Yq - Y)  # key-induced error a on probes
    ynorm = flat(Y).pow(2).sum((1, 2))
    vbN, vq0N = vb.reshape(N, B, dv), vq0.reshape(N, B, dv)
    scl = vs.expand(*vs.shape[:-1], tg_view(vb, codec.group).shape[-1]).reshape(N, B, dv)
    codesN = vcode.reshape(N, B, dv)
    zz = vz.expand(*vz.shape[:-1], tg_view(vb, codec.group).shape[-1]).reshape(N, B, dv)
    kq_final = kqb
    obj = lambda E: (E.pow(2).sum((1, 2)) / ynorm.clamp_min(1e-30))
    E_c0 = torch.bmm(A, vq0N - vbN) + a_key  # coupled residual at RTN codes
    o_rtn = obj(E_c0)
    if arm == "rtn":
        vnew = vq0N
    elif arm in ("separate", "origkey", "coupled", "shuffled"):
        if arm == "separate":
            Am, E0 = A, torch.bmm(A, vq0N - vbN)
        elif arm == "origkey":
            Am = flat(PB)
            E0 = torch.bmm(Am, vq0N - vbN)
        elif arm == "coupled":
            Am, E0 = A, E_c0
        else:
            pg = torch.Generator(device="cpu").manual_seed(perm_seed + bi)
            perm = torch.randperm(r, generator=pg).to(dev)
            Am, E0 = A, torch.bmm(A, vq0N - vbN) + a_key[:, perm]
        cN, _, _, mv = coord_descent(Am, E0, codesN, scl, vq0N, vbN, bits, sweeps=sweeps, lam=lam, ynorm=ynorm)
        vnew = cN * scl + zz  # exact lattice values (== decode of the stored codes)
        moves_tot += int(mv.sum().item())
    elif arm == "ridgepolish":
        dV = ridge_delta(A, a_key, ridge_lam)
        c0 = torch.clamp(torch.round((vbN + dV - zz) / scl), 0, 2 ** bits - 1)
        v0 = c0 * scl + zz
        cN, _, _, mv = coord_descent(A, torch.bmm(A, v0 - vbN) + a_key, c0, scl, v0, vbN, bits, sweeps=sweeps,
                                     lam=lam, ynorm=ynorm)
        vnew = cN * scl + zz
        moves_tot += int(mv.sum().item())
    elif arm == "ridge_rtn":  # continuous correction centred on the RTN grid point (compensation-only bound)
        vnew = vq0N + ridge_delta(A, E_c0, ridge_lam)
    elif arm == "ridge":
        dV = ridge_delta(A, torch.bmm(A, vbN - vbN) + a_key, ridge_lam)  # residual at original V is a_key
        vnew = vbN + dV
    elif arm == "joint":
        kq_final, vnew = _joint_ste(Qp, ppos, Kc, Vc, st, en, kb, vb, ks, kz, vs, vz, Y, codec, scale,
                                    joint_steps, joint_lr, vq0N, o_rtn, ynorm, A, a_key, N)
    else:
        raise ValueError(arm)
    # anchor (probe) objective under the arm's final codes (coupled objective, true quantized keys)
    if arm == "joint":
        sq2 = sf.clone()
        sq2[..., st:en] = (torch.matmul(Qp, kq_final.unsqueeze(2).transpose(-1, -2)) * scale).masked_fill(~vis[:, st:en], float("-inf"))
        Pq2 = torch.softmax(sq2, -1)
        Vtmp = Vc.clone()
        Vtmp[..., st:en, :] = vnew.reshape(vb.shape)
        o_fin = obj(flat(torch.matmul(Pq2, Vtmp.unsqueeze(2)) - Y))
    else:
        o_fin = obj(torch.bmm(A, vnew - vbN) + a_key)
    spec = None
    if want_spectrum:
        er, cond = spectrum(A)
        spec = {"erank_mean": float(er.mean()), "cond_median": float(cond.median()), "cond_max": float(cond.max())}
    return {"kq": kq_final, "v": vnew.reshape(vb.shape), "o_rtn": float(o_rtn.mean()), "o_fin": float(o_fin.mean()),
            "moves": moves_tot, "spec": spec}


def simulate(Qg, K, V, codec, arm, m=16, policy="causal", lam=0.0, sweeps=3, seed=0, ridge_lam=1e-2,
             joint_steps=32, joint_lr=0.05, want_spectrum=False, perm_seed=1234, clip=None, isolated=False):
    """Qg [L,Hkv,g,T,d], K/V [L,Hkv,T,d] (fp32, same device). Returns dict with Kw/Vw (hybrid dequantized cache as
    seen by future queries), seal vector, audit rows, per-block anchor objectives, timings, moves."""
    t0 = time.time()
    L, Hkv, g, T, d = Qg.shape
    dv = V.shape[-1]
    dev = Qg.device
    scale = d ** -0.5
    B, R, bits = codec.B, codec.R, codec.bits
    blocks = blocks_for(T, B, R)
    Kw, Vw = K.clone(), V.clone()
    N = L * Hkv
    gen = torch.Generator(device="cpu").manual_seed(seed)
    audit, anchor, moves_tot, spec = [], [], 0, []
    for bi, (st, en, s) in enumerate(blocks):
        pos = probe_positions(policy, st, en, s, T, m, dev)
        mm = pos.numel()
        if policy == "historical" and st > 0:
            Qp = Qg[..., pos, :]
            ppos = torch.full_like(pos, s)  # re-used at seal position (RoPE-misaligned by construction)
        elif policy == "random":
            Qc = Qg[..., pos, :]
            mu, sd = Qc.mean(-2, keepdim=True), Qc.std(-2, keepdim=True).nan_to_num(0.0)
            z = torch.randn(Qc.shape, generator=gen).to(dev)
            Qp, ppos = mu + sd * z, torch.full_like(pos, s)
        else:
            Qp, ppos = Qg[..., pos, :], pos
        S = int(ppos.max().item()) + 1
        audit.append({"block": bi, "start": st, "end": en, "seal": s, "probe_max": int(pos.max().item()),
                      "probe_min": int(pos.min().item()), "ctx": S, "policy": policy, "m": mm})
        res = seal_block(Qp, ppos, Kw[..., :S, :], Vw[..., :S, :], st, en, codec, arm, bi=bi, lam=lam, sweeps=sweeps,
                         ridge_lam=ridge_lam, joint_steps=joint_steps, joint_lr=joint_lr, want_spectrum=want_spectrum,
                         perm_seed=perm_seed, clip=clip, isolated=isolated)
        moves_tot += res["moves"]
        anchor.append({"block": bi, "obj_rtn": res["o_rtn"], "obj_final": res["o_fin"]})
        if res["spec"]:
            spec.append(dict(res["spec"], block=bi))
        kq_final, vnew = res["kq"], res["v"]
        Kw[..., st:en, :] = kq_final
        Vw[..., st:en, :] = vnew
    return {"Kw": Kw, "Vw": Vw, "seal": seal_vector(T, blocks, dev), "blocks": blocks, "audit": audit,
            "anchor": anchor, "spectrum": spec, "moves": moves_tot, "encode_s": time.time() - t0}


def _joint_ste(Qp, ppos, Kc, Vc, st, en, kb, vb, ks, kz, vs, vz, Y, codec, scale, steps, lr, vq0N, o_rtn, ynorm,
               A0, a_key0, N):
    """Direct joint K/V output fit on the SAME grids (scales/zeros of the original block): Adam on continuous code
    coordinates with straight-through rounding. Keeps the best probe-objective codes; falls back to RTN."""
    bits, qmax = codec.bits, 2 ** codec.bits - 1
    S = Kc.shape[-2]
    dev = Qp.device
    vis = torch.arange(S, device=dev)[None, :] <= ppos[:, None]
    vg = tg_view(vb, codec.group)
    uk = ((kb - kz) / ks).clamp(0, qmax).detach().requires_grad_(True)
    uv = ((vg - vz) / vs).clamp(0, qmax).detach().requires_grad_(True)
    opt = torch.optim.Adam([uk, uv], lr=lr)
    Kpre, Kpost = Kc[..., :st, :], Kc[..., en:, :]
    Vpre, Vpost = Vc[..., :st, :], Vc[..., en:, :]
    best = o_rtn.clone()
    bestk = decode(encode(kb, ks, kz, bits), ks, kz).clone()
    bestv = vq0N.clone()
    shape_r = (N, -1)
    for _ in range(steps):
        kq = ste_round(uk.clamp(0, qmax)) * ks + kz
        vq = (ste_round(uv.clamp(0, qmax)) * vs + vz).reshape(vb.shape)
        Kx = torch.cat([Kpre, kq, Kpost], -2)
        Vx = torch.cat([Vpre, vq, Vpost], -2)
        sc = (torch.matmul(Qp, Kx.unsqueeze(2).transpose(-1, -2)) * scale).masked_fill(~vis, float("-inf"))
        out = torch.matmul(torch.softmax(sc, -1), Vx.unsqueeze(2))
        per = (out - Y).pow(2).reshape(shape_r).sum(-1) / ynorm.clamp_min(1e-30)
        with torch.no_grad():
            imp = per < best
            if imp.any():
                best = torch.where(imp, per, best)
                bk = kq.detach().reshape(N, *kq.shape[-2:])
                bv = vq.detach().reshape(N, *vq.shape[-2:])
                bestk = torch.where(imp[:, None, None], bk, bestk.reshape(N, *kq.shape[-2:])).reshape(kq.shape)
                bestv = torch.where(imp[:, None, None], bv, bestv)
        opt.zero_grad()
        per.sum().backward()
        opt.step()
    return bestk.reshape(kb.shape).detach(), bestv.detach()


def evaluate(Qg, K, V, sim, y_ref=None, yk_cache=None, t_eval0=None, chunk=256):
    """Held-out future-query metrics. Every query t > first seal is evaluated against the full-precision teacher.
    Per-layer normalisation (sum over heads & eval queries of ||dy||^2 / ||y||^2), then mean over layers.
    Also exact decomposition y'-y = a + b with a = key-only error, b = value error given quantized keys."""
    T = Qg.shape[-2]
    seal = sim["seal"]
    if not sim["blocks"]:
        return None
    t0 = sim["blocks"][0][2] + 1 if t_eval0 is None else t_eval0
    q = Qg[..., t0:, :]
    qpos = torch.arange(t0, T, device=Qg.device)
    y = y_ref if y_ref is not None else mixed_attention(q, K, V, q_pos=qpos, chunk=chunk)
    yk = yk_cache if yk_cache is not None else mixed_attention(q, K, V, kq=sim["Kw"], q_pos=qpos, seal=seal, chunk=chunk)
    yq = mixed_attention(q, K, V, kq=sim["Kw"], vq=sim["Vw"], q_pos=qpos, seal=seal, chunk=chunk)
    return metrics_from(y, yk, yq), y, yk


def metrics_from(y, yk, yq):
    """y,yk,yq [L,Hkv,g,Tq,dv] -> dict of per-document scalars + per-layer lists."""
    a, b, e = yk - y, yq - yk, yq - y
    L = y.shape[0]
    red = lambda x: x.reshape(L, -1, x.shape[-2], x.shape[-1])  # [L, H, Tq, dv]
    y_, a_, b_, e_ = red(y), red(a), red(b), red(e)
    sig = y_.pow(2).sum((1, 2, 3))
    errL = e_.pow(2).sum((1, 2, 3)) / sig
    ekL = a_.pow(2).sum((1, 2, 3)) / sig
    evL = b_.pow(2).sum((1, 2, 3)) / sig
    crL = 2 * (a_ * b_).sum((1, 2, 3)) / sig
    per_q = (e_.pow(2).sum((1, 3)) / y_.pow(2).sum((1, 3)).clamp_min(1e-30)).mean(0)  # [Tq] mean over layers
    lh = {"err": e.pow(2).sum((2, 3, 4)), "sig": y.pow(2).sum((2, 3, 4))}  # [L, Hkv] raw sums (calibration)
    ident = float(((ekL + evL + crL) - errL).abs().max() / errL.abs().max().clamp_min(1e-30))
    return {"nmse": float(errL.mean()), "nmse_layers": [float(x) for x in errL], "ek": float(ekL.mean()),
            "ev_given_k": float(evL.mean()), "cross": float(crL.mean()), "p95": float(torch.quantile(per_q, 0.95)),
            "p50": float(torch.quantile(per_q, 0.5)), "n_eval_q": int(per_q.numel()), "identity_relerr": ident, "_lh": lh}
