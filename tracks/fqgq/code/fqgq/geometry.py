"""Functional geometry estimators (SPEC fqgq-spec-v1 §1–§4): Phi = R z with R frozen at W0, matrix-free G products,
randomized Nyström sketch, Hutchinson trace, curvature constant L-hat, nearest-Kronecker control metric.
Generic over a callable `phi(W) -> 1-D tensor` (synthetic toy here; the LLM wrapper in llm.py supplies its own)."""
import math

import numpy as np
import torch
from torch.func import jvp, vjp, grad


def fisher_sqrt_apply(p, v):
    """R v with R = diag(sqrt p)(I - 1 p^T)  (rows = positions, last dim = classes). R^T R = diag(p) - p p^T."""
    return p.sqrt() * (v - (p * v).sum(-1, keepdim=True))


def fisher_sqrt_matrix(p):
    k = p.shape[-1]
    return torch.diag(p.sqrt()) @ (torch.eye(k, dtype=p.dtype) - torch.ones(k, 1, dtype=p.dtype) @ p[None, :])


# ------------------------------------------------------------------------------------------- products with J, G
def jvp_phi(phi, W, V):
    """J v for one tangent V (same shape as W)."""
    return jvp(phi, (W,), (V,))[1]


def g_matvec(phi, W, V):
    """G v = J^T (J v)."""
    jv = jvp_phi(phi, W, V)
    _, pull = vjp(phi, W)
    return pull(jv)[0]


def exact_jacobian(phi, W):
    return torch.func.jacfwd(phi)(W).reshape(-1, W.numel())


def second_dir(phi, W, U):
    """D^2 Phi(W)[U, U] via JVP-of-JVP."""
    f = lambda Wx: jvp(phi, (Wx,), (U,))[1]  # noqa: E731
    return jvp(f, (W,), (U,))[1]


# ------------------------------------------------------------------------------------------- sketch
def nystrom(phi, W, r, gen, oversample=8, power=1):
    """Randomized Nyström sketch of G (rank r) with one power iteration. Returns U_hat (d, r) with G_r = U U^T,
    plus number of G-products used."""
    d = W.numel()
    ell = r + oversample
    Om = torch.randn(d, ell, generator=gen, dtype=W.dtype)
    n_prod = 0

    def G(M):
        nonlocal n_prod
        cols = [g_matvec(phi, W, M[:, i].reshape(W.shape)).reshape(-1) for i in range(M.shape[1])]
        n_prod += M.shape[1]
        return torch.stack(cols, 1)

    for _ in range(power):
        Om, _ = torch.linalg.qr(G(Om))
    Y = G(Om)
    nu = 2.2e-16 * math.sqrt(d) * torch.linalg.norm(Y)
    Yn = Y + nu * Om
    B = Om.T @ Yn
    B = 0.5 * (B + B.T)
    try:
        C = torch.linalg.cholesky(B)
    except RuntimeError:
        ev, evec = torch.linalg.eigh(B)
        B = evec @ torch.diag(ev.clamp_min(ev.max() * 1e-12)) @ evec.T
        C = torch.linalg.cholesky(B)
    Z = torch.linalg.solve_triangular(C, Yn.T, upper=False).T  # Yn C^{-T}
    Uz, S, _ = torch.linalg.svd(Z, full_matrices=False)
    lam = (S ** 2 - nu).clamp_min(0.0)
    Uh = Uz[:, :r] * lam[:r].sqrt()[None, :]
    return Uh, n_prod


def hutchinson_trace(phi, W, n_probe, gen):
    tot = 0.0
    for _ in range(n_probe):
        v = (torch.randint(0, 2, W.shape, generator=gen, dtype=torch.int64) * 2 - 1).to(W.dtype)
        tot += float((jvp_phi(phi, W, v) ** 2).sum())
    return tot / n_probe


# ------------------------------------------------------------------------------------------- curvature
def estimate_L(phi, W, rho, starts, gen, n_points=8, n_iter=15, safety=1.5):
    """L-hat = safety * max ||D^2 Phi(W_p)[u,u]|| over base points W_p in the trust ball and unit u found by the
    higher-order power step u <- normalise(grad_u ||D^2 Phi[u,u]||^2). `starts`: list of direction tensors (shape W).
    Returns (L_hat, raw_max, n_second_order_evals)."""
    pts = [W]
    for _ in range(n_points - 1):
        dirn = torch.randn(W.shape, generator=gen, dtype=W.dtype)
        dirn = dirn / dirn.norm()
        t = float(torch.rand((), generator=gen, dtype=W.dtype))
        pts.append(W + rho * t * dirn)
    best, n_eval = 0.0, 0
    for Wp in pts:
        obj = lambda U: (second_dir(phi, Wp, U) ** 2).sum()  # noqa: E731
        gfun = grad(obj)
        for s in starts:
            u = s / s.norm()
            for _ in range(n_iter):
                val = float(obj(u).sqrt())
                n_eval += 1
                best = max(best, val)
                g = gfun(u)
                gn = g.norm()
                if not torch.isfinite(gn) or gn == 0:
                    break
                u = g / gn
            best = max(best, float(obj(u).sqrt()))
            n_eval += 1
    return safety * best, best, n_eval


# ------------------------------------------------------------------------------------------- Kronecker control
def nearest_kronecker(G, m, n):
    """Van Loan–Pitsianis nearest Kronecker product A⊗B (A: m×m, B: n×n) to G (row-major vec of m×n), PSD-projected.
    This is the best Kronecker approximation (strictly stronger than YAQA's sketches)."""
    G = np.asarray(G)
    R = G.reshape(m, n, m, n).transpose(0, 2, 1, 3).reshape(m * m, n * n)
    u, s, vt = np.linalg.svd(R, full_matrices=False)
    A = (u[:, 0] * math.sqrt(s[0])).reshape(m, m)
    B = (vt[0] * math.sqrt(s[0])).reshape(n, n)
    if np.trace(A) < 0:
        A, B = -A, -B

    def psd(M):
        M = 0.5 * (M + M.T)
        ev, V = np.linalg.eigh(M)
        return (V * np.clip(ev, 0, None)) @ V.T

    return psd(A), psd(B)


def cosine(G1, G2):
    return float((G1 * G2).sum() / (np.linalg.norm(G1) * np.linalg.norm(G2) + 1e-300))
