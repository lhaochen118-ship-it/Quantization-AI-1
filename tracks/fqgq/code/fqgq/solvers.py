"""Column-parallel greedy coordinate descent over integer codes on a fixed grid (SPEC §4).
Objective: Q(δ) (metric quadratic) or, with curvature control, B(δ) = sqrt(Q) + (L/2)||δ||² s.t. ||δ|| ≤ ρ.
δ = deq(codes) − W. The same algorithm (vectorised over rows) is used by every CD arm, so arms differ only by metric."""
import math

import numpy as np


class LowRankLocal:
    """Q(δ) = ||Uᵀ vec δ||² + β Σ_i δ_iᵀ H δ_i   (vec row-major, U: (m*n, r) or None)."""

    def __init__(self, U, beta, H, m, n):
        self.U = None if U is None or U.shape[1] == 0 else np.asarray(U, dtype=np.float64)
        self.beta, self.H, self.m, self.n = float(beta), np.asarray(H, dtype=np.float64), m, n

    def init(self, D):
        self.s = self.U.T @ D.reshape(-1) if self.U is not None else None
        self.Hd = D @ self.H
        return self.value(D)

    def value(self, D):
        q = self.beta * float((D * (D @ self.H)).sum())
        if self.U is not None:
            q += float(np.sum((self.U.T @ D.reshape(-1)) ** 2))
        return q

    def single(self, j, dl):
        Hjj = self.H[j, j]
        dq = self.beta * (2 * dl * self.Hd[:, j] + dl ** 2 * Hjj)
        if self.U is not None:
            Uj = self.U[j::self.n]  # rows i*n+j, i=0..m-1  -> (m, r)
            dq = dq + 2 * dl * (Uj @ self.s) + dl ** 2 * np.sum(Uj ** 2, 1)
        return dq

    def joint(self, j, S, dl):
        dq = self.beta * float(np.sum(2 * dl * self.Hd[S, j] + dl ** 2 * self.H[j, j]))
        if self.U is not None:
            ds = self.U[j::self.n][S].T @ dl
            dq += float(2 * self.s @ ds + ds @ ds)
        return dq

    def apply(self, j, S, dl):
        if self.U is not None:
            self.s = self.s + self.U[j::self.n][S].T @ dl
        self.Hd[S, :] += dl[:, None] * self.H[j, :][None, :]


class Kron:
    """Q(δ) = tr(A δ B δᵀ) = vec(δ)ᵀ (A⊗B) vec(δ)."""

    def __init__(self, A, B, m, n):
        self.A, self.B, self.m, self.n = np.asarray(A), np.asarray(B), m, n

    def init(self, D):
        self.P = self.A @ D @ self.B
        return self.value(D)

    def value(self, D):
        return float((D * (self.A @ D @ self.B)).sum())

    def single(self, j, dl):
        return 2 * dl * self.P[:, j] + dl ** 2 * np.diag(self.A) * self.B[j, j]

    def joint(self, j, S, dl):
        return float(2 * dl @ self.P[S, j] + self.B[j, j] * dl @ self.A[np.ix_(S, S)] @ dl)

    def apply(self, j, S, dl):
        self.P += np.outer(self.A[:, S] @ dl, self.B[j, :])


def _obj(q, n2, L, curv):
    return math.sqrt(max(q, 0.0)) + 0.5 * L * n2 if curv else q


def cd_solve(W, grid, codes0, metric, L=0.0, rho=None, curv=False, passes=4, max_halvings=6):
    """Greedy column-parallel CD. Returns (codes, info)."""
    W = np.asarray(W, dtype=np.float64)
    codes = np.array(codes0, dtype=np.float64, copy=True)
    D = grid.deq(codes) - W
    q = metric.init(D)
    n2 = float((D ** 2).sum())
    rho2 = np.inf if rho is None else rho ** 2
    cur = _obj(q, n2, L, curv)
    m, n = W.shape
    moves = evals = 0
    for _ in range(passes):
        moved = 0
        for j in range(n):
            s = grid.scale[:, j]
            best_gain = np.zeros(m)
            best_dl = np.zeros(m)
            for sign in (1.0, -1.0):
                ok = (codes[:, j] + sign >= 0) & (codes[:, j] + sign <= grid.maxq)
                dl = sign * s
                dq = metric.single(j, dl)
                dn2 = 2 * dl * D[:, j] + dl ** 2
                evals += m
                if curv:
                    new = np.sqrt(np.maximum(q + dq, 0.0)) + 0.5 * L * (n2 + dn2)
                else:
                    new = q + dq
                gain = np.where(ok & (n2 + dn2 <= rho2), cur - new, -np.inf)
                upd = gain > best_gain
                best_gain = np.where(upd, gain, best_gain)
                best_dl = np.where(upd, dl, best_dl)
            cand = np.where(best_gain > 1e-14 * max(abs(cur), 1e-300))[0]
            if cand.size == 0:
                continue
            order = cand[np.argsort(-best_gain[cand])]
            S = order
            for _h in range(max_halvings + 1):
                dl = best_dl[S]
                dq = metric.joint(j, S, dl)
                dn2 = float(np.sum(2 * dl * D[S, j] + dl ** 2))
                new = _obj(q + dq, n2 + dn2, L, curv)
                evals += 1
                if new < cur and n2 + dn2 <= rho2:
                    break
                if S.size == 1:
                    break
                S = S[: max(1, S.size // 2)]
            dl = best_dl[S]
            dq = metric.joint(j, S, dl)
            dn2 = float(np.sum(2 * dl * D[S, j] + dl ** 2))
            new = _obj(q + dq, n2 + dn2, L, curv)
            if not (new < cur and n2 + dn2 <= rho2):
                continue
            metric.apply(j, S, dl)
            codes[S, j] += np.sign(dl)
            D[S, j] += dl
            q += dq
            n2 += dn2
            cur = new
            moved += S.size
        moves += moved
        if moved == 0:
            break
    # exact recompute guards incremental drift
    q_exact = metric.value(D)
    return codes, {"moves": moves, "evals": evals, "obj": _obj(q_exact, float((D ** 2).sum()), L, curv),
                   "q": q_exact, "drift": abs(q_exact - q) / max(abs(q_exact), 1e-300)}
