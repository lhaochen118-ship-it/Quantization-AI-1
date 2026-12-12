"""L03 (W2-05) AKV causal K/V interaction test: library code.

Spec: runs/L01/20261212T142331Z/legacy_reproduction_specs.md, section "### L03" (L01-SPEC-1.0, gate L-AKV-1).

Contents
- 2-bit KIVI-like codec with one layout for every arm: K per-channel asymmetric over sealed blocks of B=32 tokens
  (post-RoPE keys), V per-token asymmetric in groups of G=32 features, scale and min ("zero") stored in fp16,
  residual window R=128 kept in fp16. Arms only choose code indices on the fixed RTN grid (floor/ceil of the
  continuous coordinate), so the persistent bytes are identical by construction and checked against a dump.
- Causal anchor selection + CausalAudit (code-level guard: anchors are gathered from a query tensor truncated at the
  seal time, and every block is audited max(anchor) < seal <= first suffix position).
- Coordinate-descent solvers for the arms C2 (separate), C3 (direct joint output, exact softmax recompute),
  M (coupled causal AKV) and O (oracle diagnostic), each with exactly 2*B*d_v coordinate evaluations per block per KV head.
- Model plumbing (transformers SDPA wrapper capturing post-RoPE q/k/v), metrics, analytic FLOPs, bootstrap.
"""
import math

import numpy as np
import torch

BITS = 2
MAXQ = 2 ** BITS - 1
B_BLOCK, R_RESID, G_V, M_ANCHORS = 32, 128, 32, 16
ARMS = ("C1", "C2", "C3", "M", "O")
CAUSAL_ARMS = ("C2", "C3", "M")
CONTROLS = ("C1", "C2", "C3")


# ============================================================================ codec
def n_sealed(P, B=B_BLOCK, R=R_RESID):
    """Number of prefix blocks sealed before the first suffix position P.
    Block b (tokens [bB, bB+B)) is sealed once R newer tokens exist, i.e. at seal time T_b = bB + B + R <= P."""
    return max(0, (P - R) // B)


def seal_time(b, B=B_BLOCK, R=R_RESID):
    return b * B + B + R


def _deq16(code, mn16, sc16):
    """Dequantised value as stored/consumed by the cache: fp16(mn + code*scale) (fp32 arithmetic)."""
    return (mn16.float() + code.float() * sc16.float()).half()


def _params(x, dim):
    """Asymmetric min/max params reduced over `dim`, both rounded to fp16 (stored precision)."""
    xf = x.float()
    mn = xf.amin(dim=dim)
    mx = xf.amax(dim=dim)
    mn16 = mn.half()
    sc16 = ((mx - mn16.float()) / MAXQ).half()
    return mn16, sc16


def k_params(Kb):
    """Kb [..., B, d] -> per-channel (over the B tokens of the sealed block) mn16, sc16 [..., d]."""
    return _params(Kb, -2)


def v_params(Vb, G=G_V):
    """Vb [..., B, d] -> per-token groups of G features: mn16, sc16 [..., B, d//G]."""
    sh = Vb.shape
    return _params(Vb.reshape(*sh[:-1], sh[-1] // G, G), -1)


def expand_v(p, G=G_V):
    return p.repeat_interleave(G, dim=-1)


def floor_ceil(x, mn16, sc16):
    """Fixed-grid candidates for every coordinate. Returns lo/hi codes (uint8), lo/hi dequantised values (fp32 copies
    of fp16 values) and the RTN choice (True = hi; nearest in value space, ties -> lo)."""
    xf = x.float()
    sc = sc16.float()
    safe = torch.where(sc > 0, sc, torch.ones_like(sc))
    t = torch.where(sc > 0, (xf - mn16.float()) / safe, torch.zeros_like(xf))
    t = t.clamp(0, MAXQ)
    lo = torch.floor(t).clamp(0, MAXQ)
    hi = torch.ceil(t).clamp(0, MAXQ)
    lov = _deq16(lo, mn16, sc16).float()
    hiv = _deq16(hi, mn16, sc16).float()
    rtn_hi = (xf - hiv).abs() < (xf - lov).abs()
    return lo.to(torch.uint8), hi.to(torch.uint8), lov, hiv, rtn_hi


def pack2(codes):
    """Little-endian 2-bit packing, 4 codes per byte (identical bit layout to qv02.lm.pack_bits(q, 2))."""
    q = codes.to(torch.uint8).flatten()
    pad = (-q.numel()) % 4
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    q = q.view(-1, 4)
    return (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).contiguous()


def unpack2(p, n):
    p = p.to(torch.uint8)
    q = torch.stack([p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], 1).flatten()
    return q[:n]


def persistent_bytes(P, L, Hkv, d, B=B_BLOCK, R=R_RESID, G=G_V, bits=BITS):
    """Exact persistent bytes of the compressed prefix cache at the first suffix position (formula; arm independent).
    Layout (per layer, both KV heads in one tensor): K codes, K scale, K min, V codes, V scale, V min, residual K, residual V."""
    nb = n_sealed(P, B, R)
    res_tok = P - nb * B
    per_layer = {
        "k_codes": (Hkv * nb * B * d * bits + 7) // 8,
        "k_scale": Hkv * nb * d * 2, "k_min": Hkv * nb * d * 2,
        "v_codes": (Hkv * nb * B * d * bits + 7) // 8,
        "v_scale": Hkv * nb * B * (d // G) * 2, "v_min": Hkv * nb * B * (d // G) * 2,
        "res_k": Hkv * res_tok * d * 2, "res_v": Hkv * res_tok * d * 2,
    }
    out = {k: v * L for k, v in per_layer.items()}
    out["total"] = sum(out.values())
    out["fp16_uncompressed"] = L * Hkv * P * d * 2 * 2
    out["n_sealed_blocks"] = nb
    out["residual_tokens"] = res_tok
    out["bits_per_element_effective"] = 8 * out["total"] / (2 * L * Hkv * P * d)
    return out


def serialize_cache(codes, P, d, B=B_BLOCK, R=R_RESID):
    """codes: dict from encode() for ONE sequence (tensors [L,Hkv,...]). Returns {name: tensor} in the formula layout."""
    L, Hkv = codes["k_code"].shape[:2]
    nb = n_sealed(P, B, R)
    t = {}
    for li in range(L):
        t[f"{li}.k_codes"] = pack2(codes["k_code"][li]).cpu()
        t[f"{li}.k_scale"] = codes["k_sc"][li].half().contiguous().cpu()
        t[f"{li}.k_min"] = codes["k_mn"][li].half().contiguous().cpu()
        t[f"{li}.v_codes"] = pack2(codes["v_code"][li]).cpu()
        t[f"{li}.v_scale"] = codes["v_sc"][li].half().contiguous().cpu()
        t[f"{li}.v_min"] = codes["v_mn"][li].half().contiguous().cpu()
        t[f"{li}.res_k"] = codes["res_k"][li].half().contiguous().cpu()
        t[f"{li}.res_v"] = codes["res_v"][li].half().contiguous().cpu()
    return t


def deserialize_cache(t, L, Hkv, P, d, B=B_BLOCK, R=R_RESID, G=G_V):
    """Inverse of serialize_cache -> dequantised fp16 K, V [L, Hkv, P, d]."""
    nb = n_sealed(P, B, R)
    Ks, Vs = [], []
    for li in range(L):
        kc = unpack2(t[f"{li}.k_codes"], Hkv * nb * B * d).view(Hkv, nb, B, d)
        vc = unpack2(t[f"{li}.v_codes"], Hkv * nb * B * d).view(Hkv, nb, B, d)
        kmn, ksc = t[f"{li}.k_min"].view(Hkv, nb, 1, d), t[f"{li}.k_scale"].view(Hkv, nb, 1, d)
        vmn = expand_v(t[f"{li}.v_min"].view(Hkv, nb, B, d // G), G)
        vsc = expand_v(t[f"{li}.v_scale"].view(Hkv, nb, B, d // G), G)
        K = torch.cat([_deq16(kc, kmn, ksc).reshape(Hkv, nb * B, d), t[f"{li}.res_k"].half()], 1)
        V = torch.cat([_deq16(vc, vmn, vsc).reshape(Hkv, nb * B, d), t[f"{li}.res_v"].half()], 1)
        Ks.append(K)
        Vs.append(V)
    return torch.stack(Ks), torch.stack(Vs)


# ============================================================================ causality
def sample_anchors(seed, cluster_key, b, B=B_BLOCK, R=R_RESID, m=M_ANCHORS):
    """m query positions sampled (without replacement, seeded) from the residual window that exists at seal time of
    block b: [T_b - R, T_b). cluster_key is an int tuple identifying the sequence."""
    T = seal_time(b, B, R)
    rng = np.random.default_rng([int(seed), *[int(x) for x in cluster_key], int(b), 1])
    return np.sort(rng.choice(np.arange(T - R, T), size=m, replace=False))


def coord_orders(seed, b, kind, B=B_BLOCK, d=64, sweeps=1):
    """Seeded coordinate orders (shared by every sequence/layer/head for block index b).
    kind 'v': per sweep a [d, B] array: token order of each feature column (columns are independent problems).
    kind 'klogit': per sweep a [B, d] array: channel order of each token (tokens are independent problems).
    kind 'kjoint': per sweep a flat permutation of the B*d (token, channel) coordinates."""
    code = {"v": 2, "klogit": 3, "kjoint": 4}[kind]
    out = []
    for s in range(sweeps):
        rng = np.random.default_rng([int(seed), int(b), code, s, 7])
        if kind == "v":
            out.append(np.stack([rng.permutation(B) for _ in range(d)]))
        elif kind == "klogit":
            out.append(np.stack([rng.permutation(d) for _ in range(B)]))
        else:
            out.append(rng.permutation(B * d))
    return out


class CausalityViolation(AssertionError):
    pass


class CausalAudit:
    """Per-block audit: max(anchor position) < seal time <= first suffix position, anchors inside the residual
    window that exists at seal time, and keys used only from positions < seal time."""

    def __init__(self):
        self.records, self.violations = [], 0

    def check(self, cluster, arm, b, anchors, T, first_suffix, key_len, q_avail=None, B=B_BLOCK, R=R_RESID):
        """key_len / q_avail: lengths of the key and query tensors actually handed to the encoder for this block."""
        a = np.asarray(anchors)
        s = b * B
        q_avail = T if q_avail is None else q_avail
        ok = bool(a.max() < T <= first_suffix and a.min() >= T - R and a.min() >= s + B and key_len <= T
                  and q_avail <= T and a.max() < q_avail and T == s + B + R)
        self.records.append({"cluster": cluster, "arm": arm, "block": int(b), "block_start": int(s), "seal_time": int(T),
                             "first_suffix_pos": int(first_suffix), "anchor_min": int(a.min()), "anchor_max": int(a.max()),
                             "n_anchors": int(a.size), "key_len_used": int(key_len), "query_len_available": int(q_avail), "ok": ok})
        if not ok:
            self.violations += 1
        return ok


# ============================================================================ solvers (all fp32, batched over N problems)
def v_descent(Pb, E, Vlo, Vhi, ch, perms):
    """Coordinate descent on V codes with fixed attention rows.
    Pb [N,R,B] block attention weights, E [N,R,d] current output error (y' - target), Vlo/Vhi [N,B,d], ch bool [N,B,d]
    (True = hi). perms: list of LongTensor [d,B]. Columns are independent, so step k moves token perm[c,k] in every
    column c simultaneously (exactly a sequential coordinate descent). Returns evals, accepted."""
    N, R, B = Pb.shape
    d = E.shape[-1]
    h = (Pb * Pb).sum(1)
    ar = torch.arange(d, device=E.device)
    dV = Vhi - Vlo
    evals = 0
    acc_n = torch.zeros((), dtype=torch.long, device=E.device)
    for perm in perms:
        for k in range(B):
            tok = perm[:, k]
            p = Pb[:, :, tok]
            g = (p * E).sum(1)
            c = ch[:, tok, ar]
            dv = dV[:, tok, ar]
            t = torch.where(c, -dv, dv)
            delta = 2 * t * g + t * t * h[:, tok]
            acc = delta < 0
            t = t * acc
            E += p * t[:, None, :]
            ch[:, tok, ar] = c ^ acc
            evals += d
            acc_n += acc.sum()
    return evals, acc_n


def k_logit_descent(Qs, El, Klo, Khi, ch, perms):
    """C2 key refinement for anchor logit error. Qs [N,R,d] (= q*scale), El [N,R,B] logit error Qs @ (K'-K)^T,
    Klo/Khi [N,B,d], ch [N,B,d]. Tokens are independent: step k moves channel perm[i,k] of every token i."""
    N, R, d = Qs.shape
    B = El.shape[-1]
    hq = (Qs * Qs).sum(1)
    arB = torch.arange(B, device=Qs.device)
    dK = Khi - Klo
    evals = 0
    acc_n = torch.zeros((), dtype=torch.long, device=Qs.device)
    for perm in perms:
        for k in range(d):
            chn = perm[:, k]
            q = Qs[:, :, chn]
            c = ch[:, arB, chn]
            dk = dK[:, arB, chn]
            t = torch.where(c, -dk, dk)
            g = (q * El).sum(1)
            delta = 2 * t * g + t * t * hq[:, chn]
            acc = delta < 0
            t = t * acc
            El += q * t[:, None, :]
            ch[:, arB, chn] = c ^ acc
            evals += B
            acc_n += acc.sum()
    return evals, acc_n


def k_joint_descent(Qs, mx, numG, denG, Y, Klo, Khi, ch, Vcur, orders, d):
    """C3 key moves minimising anchor OUTPUT error against Y with exact softmax recompute (denominator included).
    Sequential over coordinates (they interact through the softmax), batched over N independent problems."""
    Kv = torch.where(ch, Khi, Klo)
    eB = torch.exp(Qs @ Kv.transpose(1, 2) - mx[..., None])
    Nn = numG + eB @ Vcur
    D = denG + eB.sum(-1)
    err = (Nn / D[..., None] - Y).square().sum((1, 2))
    dK = Khi - Klo
    evals = 0
    acc_n = torch.zeros((), dtype=torch.long, device=Qs.device)
    for order in orders:
        for idx in order.tolist():
            i, c = divmod(int(idx), d)
            cc = ch[:, i, c]
            dk = dK[:, i, c]
            t = torch.where(cc, -dk, dk)
            f = torch.exp(Qs[:, :, c] * t[:, None])
            eo = eB[:, :, i]
            de = eo * (f - 1)
            Nn2 = torch.addcmul(Nn, de[:, :, None], Vcur[:, i, None, :])
            D2 = D + de
            err2 = (Nn2 / D2[..., None] - Y).square().sum((1, 2))
            acc = err2 < err
            eB[:, :, i] = torch.where(acc[:, None], eo * f, eo)
            Nn = torch.where(acc[:, None, None], Nn2, Nn)
            D = torch.where(acc[:, None], D2, D)
            err = torch.where(acc, err2, err)
            ch[:, i, c] = cc ^ acc
            evals += 1
            acc_n += acc.sum()
    return evals, acc_n


# ============================================================================ encoder
def _background(Qs, Kctx, Vctx, pos, s, B, max_elems=1 << 26):
    """Anchor attention over the current hybrid cache [0, T). Qs [N,R,d] fp32 (already scaled), Kctx/Vctx [N,T,d],
    pos [N,R] anchor positions (causal mask j <= pos) or None (all visible). Returns background numerator/denominator
    (block columns removed), row max and block exp-weights with the fp16 block."""
    N, R, d = Qs.shape
    T = Kctx.shape[1]
    step = max(1, max_elems // max(1, R * T))
    numG = torch.empty(N, R, d, device=Qs.device)
    denG = torch.empty(N, R, device=Qs.device)
    mx = torch.empty(N, R, device=Qs.device)
    eB = torch.empty(N, R, B, device=Qs.device)
    ar = torch.arange(T, device=Qs.device)
    for a in range(0, N, step):
        z = Qs[a:a + step] @ Kctx[a:a + step].float().transpose(1, 2)
        if pos is not None:
            z.masked_fill_(ar[None, None, :] > pos[a:a + step, :, None], float("-inf"))
        m_ = z.amax(-1)
        z.sub_(m_[..., None]).exp_()
        eB[a:a + step] = z[..., s:s + B]
        z[..., s:s + B] = 0
        denG[a:a + step] = z.sum(-1)
        numG[a:a + step] = z @ Vctx[a:a + step].float()
        mx[a:a + step] = m_
        del z
    return numG, denG, mx, eB


def _out(numG, denG, eB, Vv):
    return (numG + eB @ Vv) / (denG + eB.sum(-1))[..., None]


def encode(arm, Qp, Kp, Vp, seed, cluster_keys, audit=None, Qor=None, first_suffix=None,
           B=B_BLOCK, R=R_RESID, G=G_V, m=M_ANCHORS, max_elems=1 << 26, log=None):
    """Encode the sealed prefix blocks of S sequences with one arm, streaming in block order.

    Qp [S,L,Hq,P,d] post-RoPE prefix queries; Kp/Vp [S,L,Hkv,P,d] fp16 prefix cache (from fp16 prefill).
    Qor [S,L,Hq,Ns,d]: suffix queries, ONLY for the non-causal oracle arm O.
    Returns hybrid K,V (cache dtype, [S,L,Hkv,P,d]), codes dict (per sequence slices taken by caller) and stats."""
    assert arm in ARMS
    S, L, Hkv, P, d = Kp.shape
    Hq = Qp.shape[2]
    g = Hq // Hkv
    first_suffix = P if first_suffix is None else first_suffix
    nb = n_sealed(P, B, R)
    dev = Kp.device
    scale = d ** -0.5
    N = S * L * Hkv
    budget = 2 * B * d
    Kb = Kp[..., :nb * B, :].reshape(S, L, Hkv, nb, B, d)
    Vb = Vp[..., :nb * B, :].reshape(S, L, Hkv, nb, B, d)
    kmn, ksc = k_params(Kb)                         # [S,L,Hkv,nb,d]
    vmn, vsc = v_params(Vb, G)                      # [S,L,Hkv,nb,B,d/G]
    Klo_c, Khi_c, Klo, Khi, Kch = floor_ceil(Kb, kmn[..., None, :], ksc[..., None, :])
    Vlo_c, Vhi_c, Vlo, Vhi, Vch = floor_ceil(Vb, expand_v(vmn, G), expand_v(vsc, G))
    stats = {"arm": arm, "n_sealed": nb, "evals_per_block_head": [], "accepted_moves": 0,
             "anchor_rel_err_rtn": [], "anchor_rel_err_final": [], "budget_per_block_head": budget if arm != "C1" else 0}
    Khyb, Vhyb = Kp.clone(), Vp.clone()
    if arm != "C1" and nb > 0:
        Kch = Kch.clone()
        Vch = Vch.clone()
        flat = lambda x: x.reshape(N, *x.shape[3:])  # noqa: E731
        Qv = Qp.view(S, L, Hkv, g, P, d)
        for b in range(nb):
            s, T = b * B, seal_time(b, B, R)
            if arm == "O":
                Ns = Qor.shape[3]
                Qa = Qor.reshape(S, L, Hkv, g * Ns, d)
                pos = None
                if audit is not None:
                    for si in range(S):
                        audit.records.append({"cluster": cluster_keys[si], "arm": "O", "block": b, "seal_time": T,
                                              "first_suffix_pos": int(first_suffix), "non_causal_by_design": True})
            else:
                A = np.stack([sample_anchors(seed, cluster_keys[si], b, B, R, m) for si in range(S)])  # [S,m]
                Qavail = Qv[..., :T, :]            # structural guard: positions >= seal time are not addressable
                key_len = Khyb[..., :T, :].shape[-2]
                for si in range(S):                # causality guard (raises; a violation BLOCKS the job)
                    ok = (audit or CausalAudit()).check(cluster_keys[si], arm, b, A[si], T, first_suffix, key_len=key_len,
                                                        q_avail=Qavail.shape[-2], B=B, R=R)
                    if not ok:
                        raise CausalityViolation(f"{cluster_keys[si]} {arm} block {b}: anchors {A[si].tolist()} seal {T} "
                                                 f"first suffix {first_suffix}")
                At = torch.as_tensor(A, device=dev)
                idx = At.view(S, 1, 1, 1, m, 1).expand(S, L, Hkv, g, m, d)
                Qa = torch.gather(Qavail, 4, idx).reshape(S, L, Hkv, g * m, d)
                pos = At.view(S, 1, 1, 1, m).expand(S, L, Hkv, g, m).reshape(N, g * m)
            Qs = flat(Qa).float() * scale
            numG, denG, mx, eB_fp = _background(Qs, flat(Khyb[..., :T, :]), flat(Vhyb[..., :T, :]), pos, s, B, max_elems)
            VB = flat(Vp[..., s:s + B, :]).float()
            KB = flat(Kp[..., s:s + B, :]).float()
            Y = _out(numG, denG, eB_fp, VB)                       # target: hybrid cache with this block in fp16
            klo, khi = flat(Klo[..., b, :, :]), flat(Khi[..., b, :, :])
            vlo, vhi = flat(Vlo[..., b, :, :]), flat(Vhi[..., b, :, :])
            kch, vch = flat(Kch[..., b, :, :]).clone(), flat(Vch[..., b, :, :]).clone()
            Kv0 = torch.where(kch, khi, klo)
            Vv0 = torch.where(vch, vhi, vlo)
            eB0 = torch.exp(Qs @ Kv0.transpose(1, 2) - mx[..., None])
            ynorm = Y.square().sum((1, 2)).clamp_min(1e-30)
            e_rtn = (_out(numG, denG, eB0, Vv0) - Y).square().sum((1, 2)) / ynorm
            ev = 0
            if arm == "C2":
                El = Qs @ (Kv0 - KB).transpose(1, 2)
                o = [torch.as_tensor(x, device=dev) for x in coord_orders(seed, b, "klogit", B, d, 1)]
                e1, a1 = k_logit_descent(Qs, El, klo, khi, kch, o)
                Kv = torch.where(kch, khi, klo)
                eB = torch.exp(Qs @ Kv.transpose(1, 2) - mx[..., None])
                Pb = eB / (denG + eB.sum(-1))[..., None]
                E = Pb @ (Vv0 - VB)                               # error vs P'V target (key error ignored)
                o = [torch.as_tensor(x, device=dev) for x in coord_orders(seed, b, "v", B, d, 1)]
                e2, a2 = v_descent(Pb, E, vlo, vhi, vch, o)
                ev, acc = e1 + e2, a1 + a2
            elif arm == "C3":
                o = [torch.as_tensor(x) for x in coord_orders(seed, b, "kjoint", B, d, 1)]
                e1, a1 = k_joint_descent(Qs, mx, numG, denG, Y, klo, khi, kch, Vv0, o, d)
                Kv = torch.where(kch, khi, klo)
                eB = torch.exp(Qs @ Kv.transpose(1, 2) - mx[..., None])
                Pb = eB / (denG + eB.sum(-1))[..., None]
                E = _out(numG, denG, eB, Vv0) - Y
                o = [torch.as_tensor(x, device=dev) for x in coord_orders(seed, b, "v", B, d, 1)]
                e2, a2 = v_descent(Pb, E, vlo, vhi, vch, o)
                ev, acc = e1 + e2, a1 + a2
            else:  # M and O: K = RTN fixed; V refined to the full-precision-block target Y (cross term exploited)
                Pb = eB0 / (denG + eB0.sum(-1))[..., None]
                E = _out(numG, denG, eB0, Vv0) - Y
                o = [torch.as_tensor(x, device=dev) for x in coord_orders(seed, b, "v", B, d, 2)]
                ev, acc = v_descent(Pb, E, vlo, vhi, vch, o)
            Kv = torch.where(kch, khi, klo)
            Vv = torch.where(vch, vhi, vlo)
            eBf = torch.exp(Qs @ Kv.transpose(1, 2) - mx[..., None])
            e_fin = (_out(numG, denG, eBf, Vv) - Y).square().sum((1, 2)) / ynorm
            Kch[..., b, :, :] = kch.view(S, L, Hkv, B, d)
            Vch[..., b, :, :] = vch.view(S, L, Hkv, B, d)
            Khyb[..., s:s + B, :] = Kv.view(S, L, Hkv, B, d).to(Khyb.dtype)
            Vhyb[..., s:s + B, :] = Vv.view(S, L, Hkv, B, d).to(Vhyb.dtype)
            stats["evals_per_block_head"].append(int(ev))
            stats["accepted_moves"] += int(acc)
            stats["anchor_rel_err_rtn"].append(e_rtn.view(S, L * Hkv).mean(1).tolist())
            stats["anchor_rel_err_final"].append(e_fin.view(S, L * Hkv).mean(1).tolist())
            if log and (b % 32 == 0 or b == nb - 1):
                log(f"  {arm} block {b + 1}/{nb}")
    if nb > 0:
        Kfin = torch.where(Kch, Khi, Klo)
        Vfin = torch.where(Vch, Vhi, Vlo)
        Khyb[..., :nb * B, :] = Kfin.reshape(S, L, Hkv, nb * B, d).to(Khyb.dtype)
        Vhyb[..., :nb * B, :] = Vfin.reshape(S, L, Hkv, nb * B, d).to(Vhyb.dtype)
    codes = {"k_code": torch.where(Kch, Khi_c, Klo_c), "k_mn": kmn, "k_sc": ksc,
             "v_code": torch.where(Vch, Vhi_c, Vlo_c), "v_mn": vmn, "v_sc": vsc,
             "res_k": Kp[..., nb * B:, :], "res_v": Vp[..., nb * B:, :]}
    return Khyb, Vhyb, codes, stats


# ============================================================================ model plumbing
class _Cap:
    active = False
    upcast_attn = False
    q, k, v = {}, {}, {}


CAP = _Cap()


def install_attention_wrapper():
    """Wrap transformers' SDPA attention: capture post-RoPE q/k/v per layer (when CAP.active) and optionally run the
    attention in fp32 (P-fp16 policy). The kernel/semantics are otherwise exactly transformers' sdpa path."""
    from transformers.modeling_utils import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward as orig

    def fn(module, query, key, value, attention_mask, *a, **kw):
        if CAP.active:
            li = module.layer_idx
            CAP.q[li], CAP.k[li], CAP.v[li] = query.detach(), key.detach(), value.detach()
        if CAP.upcast_attn and query.dtype != torch.float32:
            am = attention_mask.float() if (attention_mask is not None and attention_mask.is_floating_point()) else attention_mask
            o, w = orig(module, query.float(), key.float(), value.float(), am, *a, **kw)
            return o.to(query.dtype), w
        return orig(module, query, key, value, attention_mask, *a, **kw)

    AttentionInterface.register("sdpa", fn)


def set_rmsnorm_fp32(model):
    """P-fp16 policy for RMSNorm: compute the whole norm incl. weight multiply in fp32, cast output to model dtype."""
    for mod in model.modules():
        if type(mod).__name__.endswith("RMSNorm"):
            def fwd(x, _m=mod):
                xf = x.float()
                xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + _m.variance_epsilon)
                return (_m.weight.float() * xf).to(x.dtype)
            mod.forward = fwd


def load_model_sdpa(path, dtype, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    install_attention_wrapper()
    tok = AutoTokenizer.from_pretrained(path)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa")
    model.to(device).eval()
    return model, tok


def _cache_kw(model):
    """transformers 5.x names the cache argument `cache`; 4.x uses `past_key_values`."""
    import inspect
    return "cache" if "cache" in inspect.signature(model.model.forward).parameters else "past_key_values"


def _out_cache(out):
    for k in ("cache", "past_key_values"):
        try:
            c = getattr(out, k)
        except AttributeError:
            c = None
        if c is not None:
            return c
    return None


def cache_layer_kv(cache, li):
    if hasattr(cache, "layers"):
        return cache.layers[li].keys, cache.layers[li].values
    return cache.key_cache[li], cache.value_cache[li]


def make_cache(model, K, V):
    """K/V [L,Hkv,P,d] -> fresh DynamicCache (tensors cloned: the caller's copy is never mutated)."""
    from transformers import DynamicCache
    c = DynamicCache()
    for li in range(K.shape[0]):
        c.update(K[li][None].clone(), V[li][None].clone(), li)
    return c


class LayerOutHook:
    def __init__(self, model):
        self.out, self.h = {}, []
        for i, layer in enumerate(model.model.layers):
            self.h.append(layer.register_forward_hook(self._mk(i)))

    def _mk(self, i):
        def f(mod, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            self.out[i] = o.detach()[0]
        return f

    def remove(self):
        for h in self.h:
            h.remove()


@torch.no_grad()
def forward_full(model, ids):
    """The model's own single forward of the whole sequence (no cache). Returns final hidden [n, D]."""
    return model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]


@torch.no_grad()
def prefill_capture(model, ids):
    """fp16 prefill of the prefix with capture. Returns Q [L,Hq,P,d], K, V [L,Hkv,P,d], model cache (for P1b)."""
    CAP.q, CAP.k, CAP.v = {}, {}, {}
    CAP.active = True
    try:
        out = model.model(input_ids=ids[None], use_cache=True)
    finally:
        CAP.active = False
    mcache = _out_cache(out)
    L = model.config.num_hidden_layers
    Q = torch.stack([CAP.q[i][0] for i in range(L)])
    K = torch.stack([CAP.k[i][0] for i in range(L)])
    V = torch.stack([CAP.v[i][0] for i in range(L)])
    CAP.q, CAP.k, CAP.v = {}, {}, {}
    return Q, K, V, mcache


@torch.no_grad()
def run_suffix(model, K, V, sfx, capture=False, layer_out=False, cache=None):
    """Teacher-forced suffix attending to the given prefix cache (K/V [L,Hkv,P,d]); suffix K/V stay fp16.
    Returns dict(hidden [Ns,D], optionally q/k/v suffix parts [L,H,Ns,d], layer outputs [L,Ns,D])."""
    P = K.shape[2]
    cache = make_cache(model, K, V) if cache is None else cache
    pos = torch.arange(P, P + sfx.numel(), device=sfx.device)[None]
    hook = LayerOutHook(model) if layer_out else None
    CAP.q, CAP.k, CAP.v = {}, {}, {}
    CAP.active = capture
    try:
        h = model.model(input_ids=sfx[None], use_cache=True, position_ids=pos, **{_cache_kw(model): cache}).last_hidden_state[0]
    finally:
        CAP.active = False
        if hook:
            hook.remove()
    r = {"hidden": h}
    L = model.config.num_hidden_layers
    if capture:
        r["q"] = torch.stack([CAP.q[i][0] for i in range(L)])
        r["k"] = torch.stack([CAP.k[i][0, :, P:] for i in range(L)])
        r["v"] = torch.stack([CAP.v[i][0, :, P:] for i in range(L)])
    if layer_out:
        r["layer_out"] = torch.stack([hook.out[i] for i in range(L)])
    CAP.q, CAP.k, CAP.v = {}, {}, {}
    return r


def logits32(W32, h):
    """fp32 logits from fp16 final hidden states (spec: logits and losses computed in fp32)."""
    return h.float() @ W32.t()


@torch.no_grad()
def check_finite(model, seqs):
    """P-fp16: run full forwards and report the first module (execution order) with a non-finite output."""
    bad = []
    hooks = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls.endswith(("RMSNorm", "Attention", "MLP", "DecoderLayer")) or name.endswith("embed_tokens"):
            def f(m, i, o, _n=name, _c=cls):
                o = o[0] if isinstance(o, (tuple, list)) else o
                if torch.is_tensor(o) and o.is_floating_point() and not torch.isfinite(o).all():
                    bad.append((_n, _c))
            hooks.append(mod.register_forward_hook(f))
    n_bad_seq = 0
    first = None
    try:
        for x in seqs:
            bad.clear()
            h = forward_full(model, x)
            if bad or not torch.isfinite(h).all():
                n_bad_seq += 1
                first = first or (bad[0] if bad else ("final", "hidden"))
    finally:
        for hk in hooks:
            hk.remove()
    return {"n_sequences": len(seqs), "n_nonfinite_sequences": n_bad_seq, "first_nonfinite_module": first}


# ============================================================================ metrics
def kl_pos(logits_ref, logits):
    """Per-position KL(ref || cmp) in nats; logits fp32 [Ns, V]."""
    lr = torch.log_softmax(logits_ref.float(), -1)
    lc = torch.log_softmax(logits.float(), -1)
    kl = (lr.exp() * (lr - lc)).sum(-1)
    return kl


def nll_next(logits, sfx):
    lc = torch.log_softmax(logits[:-1].float(), -1)
    return -lc.gather(1, sfx[1:, None])[:, 0]


@torch.no_grad()
def attn_outputs(Qs, Kpre, Vpre, Ks, Vs):
    """Head-local attention outputs of suffix queries (teacher-forced fp16 queries) over prefix cache + fp16 suffix
    K/V, fp32. Qs [L,Hq,Ns,d], Kpre/Vpre [L,Hkv,P,d], Ks/Vs [L,Hkv,Ns,d] -> [L,Hq,Ns,d]."""
    L, Hq, Ns, d = Qs.shape
    Hkv, P = Kpre.shape[1], Kpre.shape[2]
    g = Hq // Hkv
    out = []
    ar = torch.arange(P + Ns, device=Qs.device)
    mask = ar[None, :] > (P + torch.arange(Ns, device=Qs.device))[:, None]
    for li in range(L):
        k = torch.cat([Kpre[li], Ks[li]], 1).float().repeat_interleave(g, 0)
        v = torch.cat([Vpre[li], Vs[li]], 1).float().repeat_interleave(g, 0)
        z = (Qs[li].float() @ k.transpose(1, 2)) * d ** -0.5
        z.masked_fill_(mask[None], float("-inf"))
        out.append(torch.softmax(z, -1) @ v)
    return torch.stack(out)


def rel_mse_per_layer(x, ref):
    dims = tuple(range(1, x.dim()))
    return ((x.float() - ref.float()).square().sum(dims) / ref.float().square().sum(dims).clamp_min(1e-30)).tolist()


# ============================================================================ analytic FLOPs (criterion 5)
def analytic_flops_per_token(cfg, P, arm="M", B=B_BLOCK, R=R_RESID, m=M_ANCHORS):
    """Analytic encoder FLOPs per prefix token for one arm vs model prefill FLOPs per token, both for a prefix of
    length P. Encoder: per sealed block, layer and query head, each anchor at (expected) position a attends to a+1
    keys: QK (2d) + exp/max/mask/sum (3) + PV (2d) per key; plus block re-weighting, target and solver evaluations.
    Prefill: 2 x (q,k,v,o,gate,up,down weights) per layer + causal attention 4*Hq*d*(t+1) averaged over t<P;
    embedding lookup and lm_head excluded (conservative: smaller denominator)."""
    L, D, Hq, Hkv = cfg.num_hidden_layers, cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", None) or D // Hq
    F = cfg.intermediate_size
    g = Hq // Hkv
    lin = D * Hq * d + 2 * D * Hkv * d + Hq * d * D + 3 * D * F
    prefill = L * (2 * lin + 4 * Hq * d * (P + 1) / 2)   # per token (attention averaged over positions)
    nb = n_sealed(P, B, R)
    enc = 0.0
    rows = g * m
    for b in range(nb):
        T = seal_time(b, B, R)
        ctx = T - (R - 1) / 2.0                       # E[a+1] for a uniform in [T-R, T)
        per_head = Hq * m * ((4 * d + 3) * ctx)       # background + block attention for all anchors
        per_kv = rows * B * d * 2 * 3 + rows * d * 4  # block logits (RTN K), target Y, final output
        if arm in ("M", "O"):
            solver = 2 * B * d * (rows * 6 + 6)
        elif arm == "C2":
            solver = B * d * (rows * 6 + 6) * 2 + rows * B * d * 2
        elif arm == "C3":
            solver = B * d * (rows * (5 * d + 8) + 10) + B * d * (rows * 6 + 6)
        else:
            solver = 0
        rtn = 2 * B * d * 12
        enc += L * (per_head + Hkv * (per_kv + solver + rtn))
    if arm == "C1":
        enc = L * Hkv * nb * 2 * B * d * 12
    return {"encoder_flops_per_token": enc / P, "prefill_flops_per_token": prefill,
            "ratio": (enc / P) / prefill, "P": P, "n_sealed": nb}


# ============================================================================ statistics
def cluster_bootstrap_ratio(num, den, n=10000, seed=12345):
    """R = 1 - mean(num)/mean(den) over clusters; paired cluster bootstrap percentile 95% CI."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    k = len(num)
    point = 1 - num.mean() / den.mean()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n, k))
    bs = 1 - num[idx].mean(1) / den[idx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"R": float(point), "ci95": [float(lo), float(hi)], "n_clusters": int(k), "n_resamples": n, "seed": seed}
