"""Exact route-exchange oracle geometry (plan section 2).

All solvers are batched torch on CPU float64 (QR-G01). Objective for a support S with fixed native gain g:
    f(a) = || g V_S a - y ||^2 = a^T G a - 2 b^T a + c,  a in simplex,
with G = g^2 V_S V_S^T, b = g V_S y, c = ||y||^2 (Gram computed once per token, restricted per support).
"""
import itertools
import math
import torch

DT = torch.float64


def proj_simplex(v):
    """Euclidean projection of rows of v [..., n] onto the probability simplex."""
    n = v.shape[-1]
    u, _ = torch.sort(v, dim=-1, descending=True)
    css = u.cumsum(-1) - 1.0
    ind = torch.arange(1, n + 1, dtype=v.dtype, device=v.device)
    cond = (u - css / ind) > 0
    rho = cond.to(v.dtype).cumsum(-1).argmax(-1, keepdim=True)  # last True index
    theta = css.gather(-1, rho) / (rho + 1).to(v.dtype)
    return torch.clamp(v - theta, min=0.0)


def qp_obj(G, b, c, a):
    return (a.unsqueeze(-2) @ G @ a.unsqueeze(-1)).squeeze(-1).squeeze(-1) - 2 * (b * a).sum(-1) + c


def kkt_residual(G, b, a, tol=1e-12):
    """Scaled KKT residual of simplex QP: grad equal on support, >= on inactive."""
    grad = 2 * ((G @ a.unsqueeze(-1)).squeeze(-1) - b)
    act = a > tol
    nact = act.sum(-1).clamp(min=1)
    nu = (grad * act).sum(-1) / nact
    r_act = ((grad - nu.unsqueeze(-1)).abs() * act).amax(-1)
    r_in = (torch.clamp(nu.unsqueeze(-1) - grad, min=0) * (~act)).amax(-1)
    scale = 1.0 + G.diagonal(dim1=-2, dim2=-1).abs().amax(-1) + b.abs().amax(-1)
    return torch.maximum(r_act, r_in) / scale


def _eq_solve(G, b, mask):
    """Minimise on simplex face given by boolean mask (equality constrained). Returns a, ok(solution finite)."""
    n = G.shape[-1]
    B = G.shape[0]
    m = mask.to(G.dtype)
    K = torch.zeros(B, n + 1, n + 1, dtype=G.dtype)
    K[:, :n, :n] = 2 * G * m.unsqueeze(-1) * m.unsqueeze(-2)
    eye = torch.eye(n, dtype=G.dtype).expand(B, n, n)
    K[:, :n, :n] += eye * (1 - m).unsqueeze(-1)
    K[:, :n, n] = m
    K[:, n, :n] = m
    rhs = torch.zeros(B, n + 1, dtype=G.dtype)
    rhs[:, :n] = 2 * b * m
    rhs[:, n] = 1.0
    # tiny ridge for rank-deficient faces (duplicate experts); solution still checked by KKT
    K[:, :n, :n] += 1e-13 * (1 + G.diagonal(dim1=-2, dim2=-1).abs().amax(-1)).view(B, 1, 1) * eye * m.unsqueeze(-1)
    try:
        sol = torch.linalg.solve(K, rhs)
    except RuntimeError:
        sol = torch.linalg.lstsq(K, rhs.unsqueeze(-1)).solution.squeeze(-1)
    a = sol[:, :n] * m
    ok = torch.isfinite(a).all(-1)
    return torch.nan_to_num(a), ok


def solve_simplex_qp(G, b, c, iters=400, refine_rounds=None):
    """Batched exact-ish simplex QP: FISTA warm start + vectorised active-set refinement.
    G [B,n,n], b [B,n], c [B]. Returns (a [B,n], obj [B], kkt [B])."""
    G = G.to(DT); b = b.to(DT); c = c.to(DT)
    B, n = b.shape
    if n == 1:
        a = torch.ones(B, 1, dtype=DT)
        return a, qp_obj(G, b, c, a), torch.zeros(B, dtype=DT)
    L = 2 * torch.linalg.eigvalsh(G).amax(-1).clamp(min=1e-30)
    step = (1.0 / L).view(B, 1)
    a = torch.full((B, n), 1.0 / n, dtype=DT)
    z = a.clone(); t = 1.0
    for _ in range(iters):
        grad = 2 * ((G @ z.unsqueeze(-1)).squeeze(-1) - b)
        a_new = proj_simplex(z - step * grad)
        t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
        z = a_new + ((t - 1) / t_new) * (a_new - a)
        a, t = a_new, t_new
    best = a.clone(); best_obj = qp_obj(G, b, c, best)
    mask = a > 1e-9
    mask[mask.sum(-1) == 0, 0] = True
    for _ in range(refine_rounds or 2 * n + 2):
        cand, ok = _eq_solve(G, b, mask)
        neg = (cand < -1e-14) & mask
        has_neg = neg.any(-1)
        # drop most negative coordinate
        if has_neg.any():
            worst = torch.where(neg, cand, torch.zeros_like(cand)).argmin(-1)
            drop = torch.zeros_like(mask)
            drop[torch.arange(B), worst] = True
            mask = torch.where(has_neg.unsqueeze(-1) & (mask.sum(-1, keepdim=True) > 1), mask & ~drop, mask)
        feas = ok & ~has_neg
        cand_c = torch.clamp(cand, min=0)
        cand_c = cand_c / cand_c.sum(-1, keepdim=True).clamp(min=1e-300)
        cobj = qp_obj(G, b, c, cand_c)
        better = feas & (cobj <= best_obj + 1e-15 * (1 + c.abs()))
        best = torch.where(better.unsqueeze(-1), cand_c, best)
        best_obj = torch.where(better, cobj, best_obj)
        # add most violating inactive coordinate
        grad = 2 * ((G @ cand_c.unsqueeze(-1)).squeeze(-1) - b)
        nu = (grad * mask).sum(-1) / mask.sum(-1).clamp(min=1)
        viol = torch.where(~mask, nu.unsqueeze(-1) - grad, torch.full_like(grad, -1.0))
        vmax, vi = viol.max(-1)
        add = feas & (vmax > 1e-12 * (1 + G.diagonal(dim1=-2, dim2=-1).abs().amax(-1)))
        if not add.any() and not has_neg.any():
            break
        addm = torch.zeros_like(mask)
        addm[torch.arange(B), vi] = True
        mask = torch.where(add.unsqueeze(-1), mask | addm, mask)
    return best, best_obj, kkt_residual(G, b, best)


def solve_exhaustive(G, b, c):
    """Exact reference by enumerating all faces (n <= 6). Returns (a, obj)."""
    G = G.to(DT); b = b.to(DT); c = c.to(DT)
    B, n = b.shape
    best = torch.zeros(B, n, dtype=DT); best_obj = torch.full((B,), float("inf"), dtype=DT)
    for r in range(1, n + 1):
        for S in itertools.combinations(range(n), r):
            mask = torch.zeros(B, n, dtype=torch.bool); mask[:, list(S)] = True
            a, ok = _eq_solve(G, b, mask)
            feas = ok & (a >= -1e-12).all(-1)
            a = torch.clamp(a, min=0); a = a / a.sum(-1, keepdim=True).clamp(min=1e-300)
            o = qp_obj(G, b, c, a)
            better = feas & (o < best_obj)
            best = torch.where(better.unsqueeze(-1), a, best); best_obj = torch.where(better, o, best_obj)
    return best, best_obj


def segment(y, va, vb):
    """Closed-form k=2: min_t ||y - vb - t (va - vb)||^2, t in [0,1]. Returns (err, t)."""
    d = va - vb
    dd = (d * d).sum(-1)
    t = torch.where(dd > 0, ((y - vb) * d).sum(-1) / dd.clamp(min=1e-300), torch.zeros_like(dd)).clamp(0, 1)
    r = y - vb - t.unsqueeze(-1) * d
    return (r * r).sum(-1), t


def one_swap_sets(k, m):
    """Index sets (into a pool sorted by native logit, native S0 = first k) for N_1: [1 + k(m-k), k]."""
    base = list(range(k))
    sets = [base]
    for i in range(k):
        for j in range(k, m):
            s = base.copy(); s[i] = j; sets.append(sorted(s))
    return torch.tensor(sets, dtype=torch.long)


def all_subsets(k, m):
    return torch.tensor(list(itertools.combinations(range(m), k)), dtype=torch.long)


def _restrict(Gp, bp, sets):
    """Gp [T,m,m], bp [T,m], sets [S,k] -> G [T,S,k,k], b [T,S,k]."""
    T = Gp.shape[0]
    S, k = sets.shape
    bi = bp[:, sets]  # [T,S,k]
    Gi = Gp[:, sets.unsqueeze(-1), sets.unsqueeze(-2)]  # [T,S,k,k]
    return Gi, bi


def best_over_sets(Gp, bp, c, sets, chunk=200_000, iters=400):
    """Solve the simplex QP for every token x set; return per-token min objective, argmin set, weights, max KKT."""
    T = Gp.shape[0]
    S, k = sets.shape
    Gi, bi = _restrict(Gp, bp, sets)
    Gf = Gi.reshape(T * S, k, k); bf = bi.reshape(T * S, k); cf = c.repeat_interleave(S)
    objs = torch.empty(T * S, dtype=DT); A = torch.empty(T * S, k, dtype=DT); kk = torch.empty(T * S, dtype=DT)
    for s in range(0, T * S, chunk):
        e = min(T * S, s + chunk)
        a, o, r = solve_simplex_qp(Gf[s:e], bf[s:e], cf[s:e], iters=iters)
        objs[s:e] = o; A[s:e] = a; kk[s:e] = r
    objs = objs.view(T, S); A = A.view(T, S, k); kk = kk.view(T, S)
    best, arg = objs.min(-1)
    return best, arg, A[torch.arange(T), arg], kk.amax(-1), objs


def capacity(Gp, bp, c, a0, k, n_small=None, gen=None, iters=400):
    """Route-exchange capacity on a pool sorted by native logit (native S0 = pool positions 0..k-1).
    Gp/bp already include the fixed native gain (g^2 V V^T, g V y). a0 [T,k] = native weights / g (in simplex).
    Returns dict of per-token tensors (float64)."""
    Gp = Gp.to(DT); bp = bp.to(DT); c = c.to(DT); a0 = a0.to(DT)
    T, m, _ = Gp.shape
    G0 = Gp[:, :k, :k]; b0 = bp[:, :k]
    D_native = qp_obj(G0, b0, c, a0)
    a_w, D_weight, kkt_w = solve_simplex_qp(G0, b0, c, iters=iters)
    sets = one_swap_sets(k, m)
    D_swap, arg, a_s, kkt_s, _ = best_over_sets(Gp, bp, c, sets, iters=iters)
    # set 0 of N_1 is S0 itself: enforce exact nesting against the separately solved reweight QP
    D_swap = torch.minimum(D_swap, D_weight)
    out = dict(D_native=D_native, D_weight=D_weight, D_swap=D_swap, swap_set=sets[arg], swap_w=a_s, reweight_w=a_w,
               kkt=torch.maximum(kkt_w, kkt_s), swapped=(arg != 0) & (D_swap < D_weight - 1e-12 * (1 + c)))
    if n_small is not None and n_small > k and m >= n_small:
        D_pool, _, _, _, _ = best_over_sets(Gp, bp, c, all_subsets(k, n_small), iters=iters)
        out["D_pool"] = torch.minimum(D_pool, D_swap if n_small >= m else D_pool)
    if m > k:
        g = gen or torch.Generator().manual_seed(0)
        i = torch.randint(0, k, (T,), generator=g); j = torch.randint(k, m, (T,), generator=g)
        rs = torch.arange(k).repeat(T, 1); rs[torch.arange(T), i] = j
        Gr = Gp[torch.arange(T)[:, None, None], rs.unsqueeze(-1), rs.unsqueeze(-2)]
        br = bp.gather(1, rs)
        _, D_rand, _ = solve_simplex_qp(Gr, br, c, iters=iters)
        out["D_rand"] = D_rand
        # random swap at native weights (no re-optimisation) — matched placebo
        out["D_rand_native_w"] = qp_obj(Gr, br, c, a0)
    return out


def check_nesting(cap, rtol=1e-9):
    """Return count of violations of D_swap <= D_weight <= D_native (relative tolerance)."""
    s = 1e-12 + cap["D_native"].abs()
    v1 = (cap["D_weight"] > cap["D_native"] + rtol * s).sum().item()
    v2 = (cap["D_swap"] > cap["D_weight"] + rtol * s).sum().item()
    v3 = 0
    if "D_pool" in cap:
        v3 = (cap["D_pool"] > cap["D_weight"] + rtol * s).sum().item()
    return int(v1 + v2 + v3)


def gram_from_outputs(V, y, g):
    """V [T,m,H] pool outputs, y [T,H] target, g [T] native gain -> (G, b, c) float64 (computed in fp64)."""
    V = V.to(DT); y = y.to(DT); g = g.to(DT)
    G = (V @ V.transpose(1, 2)) * (g * g).view(-1, 1, 1)
    b = (V @ y.unsqueeze(-1)).squeeze(-1) * g.view(-1, 1)
    c = (y * y).sum(-1)
    return G, b, c
