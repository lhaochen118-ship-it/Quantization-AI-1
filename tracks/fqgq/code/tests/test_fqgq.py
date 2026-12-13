"""CPU unit tests (validity gate for B-G1/B-G2). No network, tiny sizes, < 1 min."""
import hashlib
import math
import os

import numpy as np
import torch

from fqgq import geometry as geo
from fqgq.quant import Grid, gptq, babai, damp_h, legal
from fqgq.solvers import LowRankLocal, Kron, cd_solve
from fqgq import synth

torch.set_default_dtype(torch.float64)
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_fisher_sqrt_identity():
    p = torch.softmax(torch.randn(7), 0)
    R = geo.fisher_sqrt_matrix(p)
    F = torch.diag(p) - torch.outer(p, p)
    assert torch.allclose(R.T @ R, F, atol=1e-14)
    v = torch.randn(3, 7)
    P = p.expand(3, 7)
    assert torch.allclose(geo.fisher_sqrt_apply(P, v), v @ R.T, atol=1e-14)


def test_gptq_equals_babai_reverse_order():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((4, 6))
    X = rng.standard_normal((6, 40))
    H = damp_h(X @ X.T / 40)
    g = Grid(W, 8)  # many levels, no clipping in practice
    c_b = babai(W, H, g)
    c_g = gptq(W, H, g, perm=np.arange(6)[::-1], clip=False)
    assert np.array_equal(c_b, c_g)


def test_gptq_beats_rtn_on_its_objective():
    rng = np.random.default_rng(1)
    W = rng.standard_normal((8, 16))
    X = rng.standard_normal((16, 64)) * np.linspace(0.2, 2, 16)[:, None]
    H = damp_h(X @ X.T / 64)
    g = Grid(W, 3)
    obj = lambda c: float(((g.deq(c) - W) @ H * (g.deq(c) - W)).sum())  # noqa: E731
    assert obj(gptq(W, H, g)) < obj(g.rtn(W))


def _toy(nl, kap, reg="both", seed=0):
    P = synth.make_problem(nl, kap, reg, seed)
    phi, _ = synth.make_phi(P, P["Xc"])
    return P, phi, torch.as_tensor(P["W0"])


def test_bound_linear_exact_and_quadratic_valid():
    P, phi, W = _toy("lin", 0.0)
    J = geo.exact_jacobian(phi, W)
    D = torch.randn(W.shape) * 0.1
    lhs = (phi(W + D) - phi(W)).norm()
    assert torch.allclose(lhs, (J @ D.reshape(-1)).norm(), rtol=1e-10)
    assert float(geo.second_dir(phi, W, D).norm()) < 1e-12
    P, phi, W = _toy("quad", 1.0)
    J = geo.exact_jacobian(phi, W)
    gen = torch.Generator().manual_seed(0)
    rho = 1.0
    L, raw, _ = geo.estimate_L(phi, W, rho, [torch.randn(W.shape, generator=gen)], gen, n_points=3, n_iter=10)
    for _ in range(20):
        D = torch.randn(W.shape, generator=gen)
        D = D / D.norm() * rho * float(torch.rand((), generator=gen))
        lhs = float((phi(W + D) - phi(W)).norm())
        assert lhs <= float((J @ D.reshape(-1)).norm()) + 0.5 * L * float(D.norm()) ** 2 + 1e-12
        # the Taylor remainder is exactly 1/2 D2[D,D] for a quadratic map
        rem = phi(W + D) - phi(W) - J @ D.reshape(-1)
        assert torch.allclose(rem, 0.5 * geo.second_dir(phi, W, D), atol=1e-10)


def test_nystrom_exact_for_low_rank():
    P, phi, W = _toy("lin", 0.0, "out")  # rank(G) = 32
    J = geo.exact_jacobian(phi, W).numpy()
    G = J.T @ J
    Uh, _ = geo.nystrom(phi, W, 32, torch.Generator().manual_seed(0))
    assert np.linalg.norm(G - Uh.numpy() @ Uh.numpy().T) / np.linalg.norm(G) < 1e-8


def test_g_matvec_matches_exact():
    P, phi, W = _toy("tanh", 1.0)
    J = geo.exact_jacobian(phi, W)
    V = torch.randn(W.shape)
    assert torch.allclose(geo.g_matvec(phi, W, V).reshape(-1), J.T @ (J @ V.reshape(-1)), atol=1e-12)


def test_cd_monotone_legal_and_exact_bookkeeping():
    rng = np.random.default_rng(3)
    m, n = 8, 16
    W = rng.standard_normal((m, n)) / 4
    X = rng.standard_normal((n, 32))
    H = damp_h(X @ X.T / 32)
    U = rng.standard_normal((m * n, 5))
    g = Grid(W, 3)
    c0 = gptq(W, H, g)
    met = LowRankLocal(U, 0.3, H, m, n)
    D0 = g.deq(c0) - W
    q0 = met.value(D0)
    c, info = cd_solve(W, g, c0, met, L=2.0, rho=2.0, curv=True)
    assert legal(c, g)
    assert info["drift"] < 1e-9
    assert info["obj"] <= math.sqrt(q0) + 1.0 * float((D0 ** 2).sum()) + 1e-12
    A = rng.standard_normal((m, m)); A = A @ A.T
    B = rng.standard_normal((n, n)); B = B @ B.T
    c2, info2 = cd_solve(W, g, c0, Kron(A, B, m, n))
    assert info2["drift"] < 1e-9 and legal(c2, g)


def test_bytes_identical_across_arms():
    s, _ = synth.run_instance("lin", 0.0, "out", 0, with_w2=False)
    bits = {v["bits_total"] for k, v in s["arms"].items() if k.startswith("w3:")}
    assert bits == {3 * 128 + 8 * 32}
    assert all(v["legal"] for v in s["arms"].values())


def test_nearest_kronecker_exact_on_kron():
    rng = np.random.default_rng(4)
    A = rng.standard_normal((3, 3)); A = A @ A.T
    B = rng.standard_normal((4, 4)); B = B @ B.T
    A2, B2 = geo.nearest_kronecker(np.kron(A, B), 3, 4)
    assert np.allclose(np.kron(A2, B2), np.kron(A, B), atol=1e-9)


def test_bs_fallback_byte_identical():
    here = hashlib.sha256(open(os.path.join(CODE, "fqgq", "bs_fallback.py"), "rb").read()).hexdigest()
    assert here == "24a3b69dbc230d2a15534e1ab61c2899144f539eee8ba81864e33583ff3ea71f"
