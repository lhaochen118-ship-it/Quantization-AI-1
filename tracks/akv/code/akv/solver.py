"""Same-grid value-code refinement solvers (vectorized over (layer, kv-head) and feature columns).

Objective for one sealed block (rows = probe queries x query heads of the kv group):
    L(V') = ||E||_F^2 / ||Y||_F^2 + lam * ||V'-V||_F^2 / ||V||_F^2,   E = A V'_B + c - target.
A legal move changes one code by +-1 (stays in [0, 2^b-1]); for move t (value units) at token i, column c:
    dL = (2 t <A_:i, E_:c> + t^2 ||A_:i||^2)/||Y||^2 + lam (2 t (V'_ic - V_ic) + t^2)/||V||^2   (exact).
Columns are independent given A, so all columns move in parallel; tokens are visited sequentially (exact
incremental E update => strict descent => terminates at a coordinate-wise local optimum)."""
import torch


def coord_descent(A, E, codes, scale, vcur, vorig, bits, sweeps=3, lam=0.0, ynorm=None, tol=1e-12):
    """A [N, r, B]; E [N, r, dv] (residual at current codes); codes/scale/vcur/vorig [N, B, dv] (scale expanded per
    element). Returns codes, vcur, E, moves[N]. All tensors float32 (or float64 in tests)."""
    qmax = 2 ** bits - 1
    codes, vcur, E = codes.clone(), vcur.clone(), E.clone()
    n2 = (A * A).sum(1)  # [N, B]
    if ynorm is None:
        ynorm = torch.ones(A.shape[0], dtype=A.dtype, device=A.device)
    w_out = (1.0 / ynorm.clamp_min(1e-30))[:, None]
    w_reg = (lam / (vorig * vorig).sum((1, 2)).clamp_min(1e-30))[:, None] if lam else None
    moves = torch.zeros(A.shape[0], device=A.device, dtype=torch.long)
    inf = torch.tensor(float("inf"), dtype=A.dtype, device=A.device)
    B = A.shape[2]
    for _ in range(sweeps):
        for i in range(B):
            a = A[:, :, i]
            g = torch.einsum("nr,nrc->nc", a, E)
            t = scale[:, i]
            ni = n2[:, i:i + 1]
            best, sgn = None, None
            for s in (1.0, -1.0):
                ts = s * t
                d = w_out * (2 * ts * g + ts * ts * ni)
                if w_reg is not None:
                    d = d + w_reg * (2 * ts * (vcur[:, i] - vorig[:, i]) + ts * ts)
                c2 = codes[:, i] + s
                d = torch.where((c2 >= 0) & (c2 <= qmax), d, inf)
                if best is None:
                    best, sgn = d, torch.full_like(d, s)
                else:
                    take = d < best
                    best = torch.where(take, d, best)
                    sgn = torch.where(take, torch.full_like(d, s), sgn)
            acc = best < -tol
            step_c = torch.where(acc, sgn, torch.zeros_like(sgn))
            codes[:, i] += step_c
            step = step_c * t
            vcur[:, i] += step
            E += a[:, :, None] * step[:, None, :]
            moves += acc.sum(-1)
    return codes, vcur, E, moves


def ridge_delta(A, R, lam_rel):
    """Continuous capacity bound: min_dV ||R + A dV||^2 + lam ||dV||^2 with lam = lam_rel*tr(A^T A)/B.
    Solved on CPU in float64 (QR-G01: small batched solves never on GPU). A [N,r,B], R [N,r,dv] -> dV [N,B,dv]."""
    dev, dt = A.device, A.dtype
    A64, R64 = A.detach().double().cpu(), R.detach().double().cpu()
    G = A64.transpose(1, 2) @ A64
    B = G.shape[-1]
    lam = lam_rel * torch.diagonal(G, dim1=1, dim2=2).sum(-1) / B
    G = G + (lam.clamp_min(1e-30))[:, None, None] * torch.eye(B, dtype=G.dtype)
    dV = torch.linalg.solve(G, -(A64.transpose(1, 2) @ R64))
    return dV.to(device=dev, dtype=dt)


def spectrum(A):
    """Singular values of A [N,r,B] (CPU fp64): effective rank exp(H(s^2/sum s^2)), condition number s_max/s_min."""
    s = torch.linalg.svdvals(A.detach().double().cpu())
    p = (s * s) / (s * s).sum(-1, keepdim=True).clamp_min(1e-300)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-300))).sum(-1))
    cond = s[:, 0] / s[:, -1].clamp_min(1e-300)
    return erank, cond


def ste_round(u):
    return u + (torch.round(u) - u).detach()
