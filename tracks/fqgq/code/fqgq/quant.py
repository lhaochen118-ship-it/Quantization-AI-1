"""Scalar asymmetric uniform grid, RTN / stochastic rounding, GPTQ (reimplementation) and Babai nearest plane.

All arms share one grid (scale, zero per row or per group) computed from the ORIGINAL weights, so physical bytes are
identical and only integer codes differ (SPEC §4). numpy float64 (CPU, synthetic) — the torch GPU path is in llm.py.
GPTQ here is a REIMPLEMENTATION (label it so); validated against Babai (tests) and, before Wave 2, against the
official IST-DASLab gptq.py fasterquant (tests/test_gptq_official.py)."""
import numpy as np


class Grid:
    """Per-row (group=None) or per-group asymmetric min-max grid. q = scale * (code - zero)."""

    def __init__(self, W, bits, group=None):
        W = np.asarray(W, dtype=np.float64)
        self.bits, self.shape = bits, W.shape
        m, n = W.shape
        g = n if group is None else group
        assert n % g == 0
        self.group = g
        self.maxq = 2 ** bits - 1
        Wg = W.reshape(m, n // g, g)
        lo = Wg.min(-1)
        hi = Wg.max(-1)
        scale = (hi - lo) / self.maxq
        scale = np.where(scale <= 0, 1e-8, scale)
        # fp16 storage of scale / zero (bytes are what they are); zero kept as fp16 real offset
        self.scale_g = scale.astype(np.float16).astype(np.float64)
        self.zero_g = (-lo / self.scale_g).astype(np.float16).astype(np.float64)
        self.scale = np.repeat(self.scale_g, g, axis=1)  # (m, n)
        self.zero = np.repeat(self.zero_g, g, axis=1)

    def n_groups(self):
        return self.scale_g.size

    def bits_total(self):
        m, n = self.shape
        return self.bits * m * n + 32 * self.n_groups()  # codes + fp16 scale + fp16 zero per group

    def deq(self, codes):
        return self.scale * (codes - self.zero)

    def deq_col(self, c, j):
        return self.scale[:, j] * (c - self.zero[:, j])

    def round_col(self, x, j, clip=True):
        c = np.round(x / self.scale[:, j] + self.zero[:, j])
        return np.clip(c, 0, self.maxq) if clip else c

    def rtn(self, W):
        c = np.round(W / self.scale + self.zero)
        return np.clip(c, 0, self.maxq)

    def stochastic(self, W, rng):
        t = W / self.scale + self.zero
        f = np.floor(t)
        c = f + (rng.random(t.shape) < (t - f))
        return np.clip(c, 0, self.maxq)


def damp_h(H, damp=0.01):
    H = np.array(H, dtype=np.float64, copy=True)
    H[np.diag_indices_from(H)] += damp * np.mean(np.diag(H))
    return H


def gptq(W, H, grid, perm=None, clip=True):
    """GPTQ (OPTQ) on all rows jointly with shared input Hessian H (already damped). Column order `perm`
    (default natural). Returns integer codes (m, n). Reimplementation of Frantar et al. 2023 Alg. 1 without lazy
    batching (mathematically identical)."""
    W = np.array(W, dtype=np.float64, copy=True)
    m, n = W.shape
    p = np.arange(n) if perm is None else np.asarray(perm)
    Wp = W[:, p]
    Hp = H[np.ix_(p, p)]
    Hinv = np.linalg.inv(Hp)
    U = np.linalg.cholesky(Hinv).T  # upper: Hinv = U^T U
    codes = np.zeros((m, n))
    for jj in range(n):
        j = p[jj]
        c = grid.round_col(Wp[:, jj], j, clip=clip)
        q = grid.deq_col(c, j)
        codes[:, j] = c
        err = (Wp[:, jj] - q) / U[jj, jj]
        Wp[:, jj + 1:] -= np.outer(err, U[jj, jj + 1:])
    return codes


def babai(W, H, grid):
    """Babai nearest-plane on the lattice {scale*(c-zero)} with Gram H, for each row: minimise (w-q)^T H (w-q).
    Basis R upper-triangular with R^T R = H; coordinates resolved from the last to the first (no clipping)."""
    W = np.asarray(W, dtype=np.float64)
    m, n = W.shape
    R = np.linalg.cholesky(H).T  # H = R^T R, R upper
    codes = np.zeros((m, n))
    for i in range(m):
        s, z, w = grid.scale[i], grid.zero[i], W[i]
        # minimise ||R (w - s*(c - z))||^2 ; let y = R w, columns b_j = s_j R[:, j]
        y = R @ w
        c = np.zeros(n)
        resid = y + R @ (s * z)  # target in lattice coords: R s (c) ~ y + R s z
        for j in range(n - 1, -1, -1):
            # component along row j of upper triangular system
            val = (resid[j] - sum(R[j, k] * s[k] * c[k] for k in range(j + 1, n))) / (R[j, j] * s[j])
            c[j] = np.round(val)
        codes[i] = c
    return codes


def legal(codes, grid):
    return bool(np.all(codes >= 0) and np.all(codes <= grid.maxq) and np.all(codes == np.round(codes)))
