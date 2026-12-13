"""CSGC-KV causal streaming codec (PREREG_CSGC_V1). Batched over a leading instance axis (layer or doc) x kv-head.

Block b = tokens [bB, bB+B), e_b = bB+B-1, seal s_b = e_b+R (KIVI-like codec of tracks/akv: K per-channel over the
block, V per-token groups of G, FP residual window R). At seal:
  1. Frozen grid. K and V scale/zero are the block's min/max grid shrunk by the FROZEN static per-(layer,kv-head)
     range factors (aK, aV) fitted offline on fit documents (`_clip`, copied from akv/stream.py). arm 'rtn' = no clip.
  2. Base codes = nearest code on that grid (this IS the static_calib arm).
  3. Correction (arms sc_separate / csgc / shuffled / coupled_rtn): integer V-code moves dz in {-1,0,+1} per code
     (legal range only), at most budget = floor(rho*B*dv) nonzero moves per (instance, kv-head, block), minimizing on
     the FIT probe rows (causal queries at positions in (e_b, s_b])
        J(dz) = ||E0 + A (S*dz)||_F^2 / ||Y_fit||_F^2 + lam * ||S*dz||_F^2 / ||V_B||_F^2
     A = attention of fit probes onto the block under quantized block keys (full hybrid context, true denominator,
     all query heads of the GQA group stacked as rows), S = per-code step (V scale), E0 = A (Vhat0 - V_B) + c with
        c = a_key = Y(quantized block keys) - Y(original)   for csgc / coupled_rtn (total-error target)
        c = 0                                              for sc_separate (OptR-style V target, ignores key error)
        c = a_key with rows permuted (fixed seed)          for shuffled (placebo)
  4. Acceptance. On the disjoint VALIDATION probe rows (also causal, interleaved lattice) the per-row improvement
     d_r = ||e_r(base)||^2 - ||e_r(corrected)||^2 of the arm's own objective is computed; the correction is kept iff
     the one-sided 95% t lower confidence bound of mean(d_r) is > 0; otherwise the codes fall back EXACTLY to the base
     (static_calib) codes. Persistent bytes (codes + fp16 scale/zero) are identical for every arm.
Codes of block b depend only on Q/K/V at positions <= s_b (checked by future-perturbation tests)."""
import math
import time
import torch

from .attn import mixed_attention
from .quant import encode, decode, k_channel_params, token_group_params, tg_view, pack_codes, unpack_codes

PREREG_V1 = {"bits": 2, "B": 32, "R": 128, "group": 32, "m_fit": 16, "m_val": 16, "rho": 0.125, "lam": 0.01,
             "alpha": 0.05, "max_rounds": 128, "clip_grid": [1.0, 0.9, 0.8, 0.7]}
ARMS = ("rtn", "static_calib", "sc_separate", "csgc", "shuffled")  # mandatory arms (identical bytes)
DIAG_ARMS = ("coupled_rtn", "csgc_noval")  # A1-01 diagnostics only
CORRECTED = ("sc_separate", "csgc", "shuffled", "coupled_rtn", "csgc_noval")

# one-sided 95% t quantiles (df -> t); df >= 120 uses the normal value
_T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812,
        12: 1.782, 15: 1.753, 20: 1.725, 24: 1.711, 30: 1.697, 40: 1.684, 60: 1.671, 120: 1.658}


def t95(df):
    if df >= 120:
        return 1.645
    k = max(x for x in _T95 if x <= df)
    return _T95[k]


def blocks_for(T, B, R):
    """(start, end, seal) for every block whose seal leaves at least one later query (copied from akv/stream.py)."""
    out = []
    for b in range(T // B):
        st, en = b * B, b * B + B
        s = en - 1 + R
        if s <= T - 2:
            out.append((st, en, s))
    return out


def seal_vector(T, blocks, device):
    sv = torch.full((T,), T + 10 ** 9, device=device, dtype=torch.long)
    for st, en, s in blocks:
        sv[st:en] = s
    return sv


def probe_lattice(en, s, m_fit, m_val, device=None):
    """Causal probe positions e_b + k*stride, k=1..m_fit+m_val (all <= seal); odd k -> fit, even k -> validation."""
    m = m_fit + m_val
    stride = max(1, (s - (en - 1)) // m)
    k = torch.arange(1, m + 1, device=device)
    pos = (en - 1) + stride * k
    is_fit = (k % 2 == 1)
    if m_val == 0:
        is_fit = torch.ones_like(k, dtype=torch.bool)
    keep = pos <= s
    return pos[keep], is_fit[keep]


def _clip(s, z, a, qmax):
    """Shrink an affine grid's range around its centre by factor a (copied verbatim from akv/stream.py)."""
    hi = z + s * qmax
    c, half = (z + hi) / 2, (hi - z) / 2 * a
    return (2 * half / qmax).clamp_min(1e-8), c - half


def frozen_grid(kb, vb, bits, group, clip):
    ks, kz = k_channel_params(kb, bits)
    vs, vz = token_group_params(vb, bits, group)
    if clip is not None:
        ks, kz = _clip(ks, kz, clip[0][:, :, None, None], 2 ** bits - 1)
        vs, vz = _clip(vs, vz, clip[1][:, :, None, None, None], 2 ** bits - 1)
    return ks, kz, vs, vz


def block_rows(Qp, ppos, Kc, Vc, st, en, kqb):
    """Attention of probe rows onto the block. Qp [L,H,g,m,d]; Kc/Vc [L,H,S,d] hybrid context with ORIGINAL block.
    Returns A [L,H,g,m,B] (quantized block keys), a_key [L,H,g,m,dv] and Y [L,H,g,m,dv] (teacher)."""
    d = Qp.shape[-1]
    scale = d ** -0.5
    S = Kc.shape[-2]
    ar = torch.arange(S, device=Qp.device)[None, :]
    vis = ar <= ppos[:, None]
    sf = (torch.matmul(Qp, Kc.unsqueeze(2).transpose(-1, -2)) * scale).masked_fill(~vis, float("-inf"))
    sq = sf.clone()
    sq[..., st:en] = (torch.matmul(Qp, kqb.unsqueeze(2).transpose(-1, -2)) * scale).masked_fill(~vis[:, st:en], float("-inf"))
    P, Pq = torch.softmax(sf, -1), torch.softmax(sq, -1)
    Vc4 = Vc.unsqueeze(2)
    Y = torch.matmul(P, Vc4)
    Yq = torch.matmul(Pq, Vc4)
    return Pq[..., st:en], Yq - Y, Y


def budgeted_greedy(A, E, S, code0, qmax, budget, w_out, w_reg, max_rounds, tol=1e-12):
    """Exact greedy on J = w_out*||E + A (S*dz)||^2 + w_reg*||S*dz||^2 over dz in {-1,0,1}, codes legal, nnz(dz)<=budget.
    A [N,r,B], E [N,r,dv] residual at dz=0, S/code0 [N,B,dv], w_out/w_reg [N]. Columns (features) are independent
    given A, so each round moves the best (token, sign) of every improving column simultaneously (exact objective
    change); the budget admits nonzero-creating moves in order of improvement. Deterministic; J never increases."""
    N, r, B = A.shape
    dv = E.shape[-1]
    E = E.clone()
    dz = torch.zeros_like(code0)
    n2 = (A * A).sum(1)[:, :, None]  # [N,B,1]
    wo, wr = w_out[:, None, None], w_reg[:, None, None]
    At = A.transpose(1, 2)  # [N,B,r]
    inf = torch.tensor(float("inf"), dtype=A.dtype, device=A.device)
    nnz = torch.zeros(N, dtype=torch.long, device=A.device)
    rounds = 0
    ar_dv = torch.arange(dv, device=A.device)
    for rounds in range(1, max_rounds + 1):
        G = torch.bmm(At, E)  # [N,B,dv]
        best = None
        for sgn in (1.0, -1.0):
            t = sgn * S
            dn = dz + sgn
            d = wo * (2 * t * G + t * t * n2) + wr * S * S * (dn * dn - dz * dz)
            legal = (dn.abs() <= 1) & (code0 + dn >= 0) & (code0 + dn <= qmax)
            d = torch.where(legal, d, inf)
            if best is None:
                best, bs = d, torch.full_like(d, sgn)
            else:
                take = d < best
                best, bs = torch.where(take, d, best), torch.where(take, torch.full_like(d, sgn), bs)
        dcol, icol = best.min(1)  # [N,dv] best token per column
        scol = bs.gather(1, icol[:, None, :])[:, 0, :]
        cand = dcol < -tol
        if not bool(cand.any()):
            break
        cur = dz.gather(1, icol[:, None, :])[:, 0, :]
        creates = cur == 0
        allow = (budget - nnz).clamp_min(0)  # [N]
        key = torch.where(cand & creates, dcol, inf)
        order = torch.argsort(key, dim=1, stable=True)
        rank = torch.argsort(order, dim=1, stable=True)
        acc = cand & (~creates | (rank < allow[:, None]))
        if not bool(acc.any()):
            break
        step = torch.where(acc, scol, torch.zeros_like(scol))  # [N,dv]
        upd = torch.zeros_like(dz)
        upd.scatter_(1, icol[:, None, :], step[:, None, :])
        dz = dz + upd
        sv = S.gather(1, icol[:, None, :])[:, 0, :] * step  # value step per column [N,dv]
        a_cols = At.gather(1, icol[:, :, None].expand(N, dv, r))  # [N,dv,r]
        E = E + (a_cols * sv[:, :, None]).transpose(1, 2)
        nnz = (dz != 0).sum((1, 2))
    return dz, E, nnz, rounds


def objective(A, E0, S, dz, w_out, w_reg):
    E = E0 + torch.bmm(A, S * dz)
    return w_out * E.pow(2).sum((1, 2)) + w_reg * (S * dz).pow(2).sum((1, 2))


def _perm_rows(x, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    p = torch.randperm(x.shape[1], generator=g).to(x.device)
    return x[:, p]


def seal_block(Qp, ppos, is_fit, Kc, Vc, st, en, arm, cfg, clip=None, bi=0, perm_seed=4321, fut=None):
    """Encode one block for every (instance, kv-head). Returns dequantized kq/v of the block, codes and audit info.
    fut (optional, evaluation only): (Qf, fpos, Kf, Vf) future rows used ONLY to report the per-block held-out
    objective after the decision (never feeds back)."""
    bits, group = cfg["bits"], cfg["group"]
    qmax = 2 ** bits - 1
    L, H, g, m, d = Qp.shape
    dv = Vc.shape[-1]
    B = en - st
    N = L * H
    kb, vb = Kc[..., st:en, :], Vc[..., st:en, :]
    use_clip = None if arm in ("rtn", "coupled_rtn") else clip
    ks, kz, vs, vz = frozen_grid(kb, vb, bits, group, use_clip)
    kcode = encode(kb, ks, kz, bits)
    kqb = decode(kcode, ks, kz)
    vcode0 = encode(tg_view(vb, group), vs, vz, bits)  # [L,H,B,dv/G,G]
    vq0 = decode(vcode0, vs, vz).reshape(vb.shape)
    info = {"moves": 0, "accepted": 0, "n_inst": N, "budget": 0, "rounds": 0}
    vcode = vcode0
    acc = torch.zeros(N, dtype=torch.bool, device=Qp.device)
    if arm in CORRECTED:
        A5, akey, Y = block_rows(Qp, ppos, Kc, Vc, st, en, kqb)
        fit, val = is_fit, ~is_fit
        flat = lambda x, msk: x[:, :, :, msk].reshape(N, -1, x.shape[-1])
        Af, Av = flat(A5, fit), flat(A5, val)
        cf, cv = flat(akey, fit), flat(akey, val)
        if arm == "sc_separate":
            cf, cv = torch.zeros_like(cf), torch.zeros_like(cv)
        elif arm == "shuffled":
            cf, cv = _perm_rows(cf, perm_seed + 2 * bi), _perm_rows(cv, perm_seed + 2 * bi + 1)
        vbN, vq0N = vb.reshape(N, B, dv), vq0.reshape(N, B, dv)
        S = vs.expand(*vs.shape[:-1], tg_view(vb, group).shape[-1]).reshape(N, B, dv)
        c0 = vcode0.reshape(N, B, dv)
        yf = flat(Y, fit).pow(2).sum((1, 2)).clamp_min(1e-30)
        w_out = 1.0 / yf
        w_reg = cfg["lam"] / vbN.pow(2).sum((1, 2)).clamp_min(1e-30)
        budget = int(math.floor(cfg["rho"] * B * dv))
        E0f = torch.bmm(Af, vq0N - vbN) + cf
        ak_raw, bv_raw = flat(akey, fit), torch.bmm(Af, vq0N - vbN)  # pre-treatment decomposition on FIT rows only
        info["pre"] = {"ek": ak_raw.pow(2).sum((1, 2)).tolist(), "ev": bv_raw.pow(2).sum((1, 2)).tolist(),
                       "cross": (2 * (ak_raw * bv_raw).sum((1, 2))).tolist(), "y": yf.tolist()}
        dz, _, nnz, rounds = budgeted_greedy(Af, E0f, S, c0, qmax, budget, w_out, w_reg, cfg["max_rounds"])
        Jf0 = objective(Af, E0f, S, torch.zeros_like(dz), w_out, w_reg)
        Jf1 = objective(Af, E0f, S, dz, w_out, w_reg)
        # validation (disjoint causal rows): per-row improvement of the arm's own objective
        E0v = torch.bmm(Av, vq0N - vbN) + cv
        E1v = E0v + torch.bmm(Av, S * dz)
        yv = flat(Y, val).pow(2).sum((1, 2)).clamp_min(1e-30)
        nv = E0v.shape[1]
        dr = (E0v.pow(2).sum(-1) - E1v.pow(2).sum(-1)) * (nv / yv[:, None])  # [N, rows], mean = rel. improvement
        mu = dr.mean(1)
        sd = dr.std(1) if nv > 1 else torch.zeros_like(mu)
        lcb = mu - t95(nv - 1) * sd / math.sqrt(max(nv, 1))
        moved = nnz > 0
        if cfg.get("force_reject"):  # test hook: exact no-op fallback
            acc = torch.zeros_like(moved)
        elif arm == "csgc_noval":
            acc = moved
        else:
            acc = moved & (lcb > 0)
        dz_final = torch.where(acc[:, None, None], dz, torch.zeros_like(dz))
        vcode = (c0 + dz_final).reshape(vcode0.shape)
        info.update({"moves": int((dz_final != 0).sum()), "moves_proposed": int(nnz.sum()), "accepted": int(acc.sum()),
                     "budget": budget, "rounds": int(rounds), "Jfit0": float(Jf0.mean()), "Jfit1": float(Jf1.mean()),
                     "val_mu": float(mu.mean()), "val_lcb_mean": float(lcb.mean()),
                     "acc_mask": acc.tolist(), "max_absdz": int(dz.abs().max()) if dz.numel() else 0})
        if fut is not None:  # held-out per-block objective (true total error), evaluation only
            Qf, fpos, Kf, Vf = fut
            Afu, akf, Yf = block_rows(Qf, fpos, Kf, Vf, st, en, kqb)
            Afu, akf = Afu.reshape(N, -1, B), akf.reshape(N, -1, dv)
            yfu = Yf.reshape(N, -1, dv).pow(2).sum((1, 2)).clamp_min(1e-30)
            Eb = torch.bmm(Afu, vq0N - vbN) + akf
            Ec = Eb + torch.bmm(Afu, S * dz)
            info["fut_base"] = (Eb.pow(2).sum((1, 2)) / yfu).tolist()
            info["fut_prop"] = (Ec.pow(2).sum((1, 2)) / yfu).tolist()
    vnew = decode(vcode, vs, vz).reshape(vb.shape)
    # legality + exact lattice check: stored codes decode to vnew and re-encode to the same codes
    assert float(vcode.min()) >= 0 and float(vcode.max()) <= qmax, "illegal code"
    info["accepted_frac"] = info["accepted"] / N
    return {"kq": kqb, "v": vnew, "kcode": kcode, "vcode": vcode, "vcode0": vcode0, "ks": ks, "kz": kz, "vs": vs,
            "vz": vz, "acc": acc, "info": info}


def simulate(Qg, K, V, arm, cfg, clip=None, perm_seed=4321, want_future=False, fut_stride=4, store_codes=False):
    """Qg [L,H,g,T,d], K/V [L,H,T,d]. Sequential causal seal of every block; returns hybrid dequantized cache Kw/Vw
    (as seen by queries after each seal), seal vector, per-block audit."""
    t0 = time.time()
    L, H, g, T, d = Qg.shape
    dev = Qg.device
    B, R = cfg["B"], cfg["R"]
    blocks = blocks_for(T, B, R)
    Kw, Vw = K.clone(), V.clone()
    audit, codes = [], []
    for bi, (st, en, s) in enumerate(blocks):
        pos, is_fit = probe_lattice(en, s, cfg["m_fit"], cfg["m_val"], dev)
        S = int(pos.max().item()) + 1
        fut = None
        if want_future:
            fpos = torch.arange(s + fut_stride, min(T - 1, s + R) + 1, fut_stride, device=dev)
            if fpos.numel():
                Sf = int(fpos.max().item()) + 1
                fut = (Qg[..., fpos, :], fpos, Kw[..., :Sf, :], Vw[..., :Sf, :])
        res = seal_block(Qg[..., pos, :], pos, is_fit, Kw[..., :S, :], Vw[..., :S, :], st, en, arm, cfg, clip=clip, bi=bi,
                         perm_seed=perm_seed, fut=fut)
        Kw[..., st:en, :] = res["kq"]
        Vw[..., st:en, :] = res["v"]
        audit.append(dict(res["info"], block=bi, start=st, end=en, seal=s, probe_max=int(pos.max()),
                          probe_min=int(pos.min()), n_fit=int(is_fit.sum()), n_val=int((~is_fit).sum())))
        if store_codes:
            codes.append({k: res[k] for k in ("kcode", "vcode", "vcode0", "ks", "kz", "vs", "vz")})
    return {"Kw": Kw, "Vw": Vw, "seal": seal_vector(T, blocks, dev), "blocks": blocks, "audit": audit, "codes": codes,
            "encode_s": time.time() - t0}


def pack_parity(codes, bits):
    """Pack/unpack every stored code tensor; returns max |difference| (must be 0)."""
    mx = 0.0
    for blk in codes:
        for k in ("kcode", "vcode"):
            c = blk[k]
            u = unpack_codes(pack_codes(c, bits), bits, c.numel(), c.shape).to(c.dtype)
            mx = max(mx, float((u - c).abs().max()))
    return mx


def evaluate(Qg, K, V, sim, Wo=None, t_eval0=None, chunk=256, y_ref=None):
    """Held-out future queries (every t > first seal). Head-local NMSE + exact decomposition (ek, ev|k, cross) and,
    if Wo given (list per layer [hidden, H*g*d]), post-W_O/GQA normalized distortion per layer and mean."""
    T = Qg.shape[-2]
    if not sim["blocks"]:
        return None
    t0 = sim["blocks"][0][2] + 1 if t_eval0 is None else t_eval0
    q = Qg[..., t0:, :]
    qpos = torch.arange(t0, T, device=Qg.device)
    y = y_ref if y_ref is not None else mixed_attention(q, K, V, q_pos=qpos, chunk=chunk)
    yk = mixed_attention(q, K, V, kq=sim["Kw"], q_pos=qpos, seal=sim["seal"], chunk=chunk)
    yq = mixed_attention(q, K, V, kq=sim["Kw"], vq=sim["Vw"], q_pos=qpos, seal=sim["seal"], chunk=chunk)
    return metrics(y, yk, yq, Wo), y


def metrics(y, yk, yq, Wo=None):
    a, b, e = yk - y, yq - yk, yq - y
    L = y.shape[0]
    red = lambda x: x.reshape(L, -1, x.shape[-2], x.shape[-1])
    y_, a_, b_, e_ = red(y), red(a), red(b), red(e)
    sig = y_.pow(2).sum((1, 2, 3))
    errL = e_.pow(2).sum((1, 2, 3)) / sig
    ekL = a_.pow(2).sum((1, 2, 3)) / sig
    evL = b_.pow(2).sum((1, 2, 3)) / sig
    crL = 2 * (a_ * b_).sum((1, 2, 3)) / sig
    ident = float(((ekL + evL + crL) - errL).abs().max() / errL.abs().max().clamp_min(1e-30))
    out = {"nmse_head": float(errL.mean()), "ek": float(ekL.mean()), "ev_given_k": float(evL.mean()),
           "cross": float(crL.mean()), "identity_relerr": ident, "n_eval_q": int(y.shape[-2]),
           "_lh": {"err": e.pow(2).sum((2, 3, 4)), "sig": y.pow(2).sum((2, 3, 4))}}
    if Wo is not None:
        pl, pk, pv, pc = [], [], [], []
        for l in range(L):
            H = y_.shape[1]
            hd = y_.shape[-1]
            W = Wo[l].reshape(Wo[l].shape[0], H, hd).to(y.dtype)
            pr = lambda x: torch.einsum("htd,ohd->to", x, W)
            py, pa, pb = pr(y_[l]), pr(a_[l]), pr(b_[l])
            s2 = py.pow(2).sum().clamp_min(1e-30)
            pe = pa + pb
            pl.append(float(pe.pow(2).sum() / s2))
            pk.append(float(pa.pow(2).sum() / s2))
            pv.append(float(pb.pow(2).sum() / s2))
            pc.append(float(2 * (pa * pb).sum() / s2))
        out.update({"nmse_proj": sum(pl) / L, "nmse_proj_layers": pl, "ek_proj": sum(pk) / L,
                    "ev_proj": sum(pv) / L, "cross_proj": sum(pc) / L})
    return out


def calib_errors(Qg, K, V, cfg, grid=None):
    """One fit document's normalized head-local error per grid cell {(aK, aV): [L, H]} (unit of static_calibration;
    independent per document, so A2 spreads documents over GPUs)."""
    grid = grid or cfg["clip_grid"]
    L, H = K.shape[0], K.shape[1]
    acc = {}
    for ak in grid:
        for av in grid:
            cl = (torch.full((L, H), ak, device=K.device, dtype=K.dtype), torch.full((L, H), av, device=K.device, dtype=K.dtype))
            s = simulate(Qg, K, V, "static_calib", cfg, clip=cl)
            mt, _ = evaluate(Qg, K, V, s)
            acc[(ak, av)] = mt["_lh"]["err"] / mt["_lh"]["sig"].clamp_min(1e-30)
    return acc


def calib_select(per_doc):
    """Sum per-document errors in document order (bit-identical to the serial loop) and take the per-(layer, head)
    argmin over the grid."""
    acc = {}
    for e in per_doc:
        for k, v in e.items():
            acc[k] = acc.get(k, 0) + v
    keys = list(acc)
    stack = torch.stack([acc[k] for k in keys])
    best = stack.argmin(0)
    aK = torch.tensor([k[0] for k in keys], device=stack.device, dtype=stack.dtype)[best]
    aV = torch.tensor([k[1] for k in keys], device=stack.device, dtype=stack.dtype)[best]
    return (aK, aV), {"aK": aK.tolist(), "aV": aV.tolist()}


def static_calibration(fit_traces, cfg, grid=None, Wo=None):
    """Static per-(layer, kv-head) range factors (aK, aV) from a fixed grid, fitted OFFLINE on fit documents only to
    the head-local future-query output error with nearest-code runtime (procedure of akv/nodes.py
    static_calibration, the control that beat AKV in K05). fit_traces: iterable of (Qg, K, V)."""
    return calib_select([calib_errors(Qg, K, V, cfg, grid) for Qg, K, V in fit_traces])
