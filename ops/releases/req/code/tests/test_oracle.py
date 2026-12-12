import torch

from req import oracle as O


def test_simplex_projection():
    v = torch.randn(200, 7, dtype=O.DT) * 3
    p = O.proj_simplex(v)
    assert torch.allclose(p.sum(-1), torch.ones(200, dtype=O.DT)) and (p >= 0).all()
    # optimality: projection of a simplex point is itself
    q = torch.softmax(torch.randn(50, 7, dtype=O.DT), -1)
    assert torch.allclose(O.proj_simplex(q), q)


def test_qp_matches_exhaustive_and_kkt():
    g = torch.Generator().manual_seed(0)
    for n in (2, 3, 4, 5):
        V = torch.randn(300, n, 9, generator=g, dtype=O.DT); y = torch.randn(300, 9, generator=g, dtype=O.DT)
        G, b, c = O.gram_from_outputs(V, y, torch.rand(300, generator=g, dtype=O.DT) + 0.1)
        a, o, r = O.solve_simplex_qp(G, b, c)
        _, o2 = O.solve_exhaustive(G, b, c)
        assert ((o - o2).abs() <= 1e-9 * (1 + o2.abs())).all()
        assert r.max() < 1e-8 and torch.allclose(a.sum(-1), torch.ones(300, dtype=O.DT)) and (a >= 0).all()


def test_segment_equals_qp_k2():
    V = torch.randn(500, 2, 6, dtype=O.DT); y = torch.randn(500, 6, dtype=O.DT)
    err, _ = O.segment(y, V[:, 0], V[:, 1])
    G, b, c = O.gram_from_outputs(V, y, torch.ones(500))
    _, o, _ = O.solve_simplex_qp(G, b, c)
    assert torch.allclose(err, o, rtol=1e-9, atol=1e-10)


def test_capacity_nesting_and_sets():
    V = torch.randn(256, 6, 16, dtype=O.DT); y = torch.randn(256, 16, dtype=O.DT)
    G, b, c = O.gram_from_outputs(V, y, torch.rand(256, dtype=O.DT) * 0.6 + 0.2)
    a0 = torch.softmax(torch.randn(256, 2, dtype=O.DT), -1)
    cap = O.capacity(G, b, c, a0, 2, n_small=4)
    assert O.check_nesting(cap) == 0
    assert O.one_swap_sets(2, 6).shape == (1 + 2 * 4, 2)
    assert (cap["D_rand"] >= cap["D_swap"] - 1e-9).all()  # random swap never beats the swap oracle
