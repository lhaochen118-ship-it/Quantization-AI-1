"""Unit tests for qv02/req.py (L04): simplex QP vs exhaustive, swap legality, doc-level split disjointness."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from qv02 import req


def _problems(B, k, H, seed, g=None):
    torch.manual_seed(seed)
    base = torch.randn(B, 1, H, dtype=torch.float64)
    V = 0.8 * base + 0.3 * torch.randn(B, k, H, dtype=torch.float64)
    a = torch.softmax(2 * torch.randn(B, k, dtype=torch.float64), -1)
    y = (a[:, :, None] * (V + 0.2 * torch.randn(B, k, H, dtype=torch.float64))).sum(1)
    yy = (y * y).sum(-1)
    gg = torch.ones(B, dtype=torch.float64) if g is None else g
    G = V @ V.transpose(1, 2) * (gg * gg / yy)[:, None, None]
    c = (V @ y[:, :, None]).squeeze(-1) * (gg / yy)[:, None]
    return G, c, V, y, gg


def test_qp_kkt_and_exhaustive():
    for k, seed in ((2, 0), (4, 1), (8, 2)):
        G, c, *_ = _problems(300, k, 64, seed)
        b, o, r, _ = req.qp_simplex(G, c)
        assert float(r.max()) <= 1e-6, r.max()
        assert torch.allclose(b.sum(-1), torch.ones(300, dtype=b.dtype)) and bool((b >= 0).all())
        be, oe = req.exhaustive_simplex(G, c)
        assert float((o - oe).abs().max()) <= 1e-9, (o - oe).abs().max()
        # KKT residual of the exhaustive optimum is also ~0 (independent check of the residual definition)
        assert float(req.kkt_residual(G, c, be).max()) <= 1e-8


def test_qp_scaled_gain_and_degenerate():
    g = torch.rand(100, dtype=torch.float64) * 0.6 + 0.3
    G, c, V, y, gg = _problems(100, 8, 32, 3, g)
    b, o, r, _ = req.qp_simplex(G, c)
    # objective equals the direct normalised error with weights a = g*b (simplex scaled by g)
    yh = ((gg[:, None] * b)[:, :, None] * V).sum(1)
    direct = ((yh - y) ** 2).sum(-1) / (y * y).sum(-1)
    assert torch.allclose(o + 1, direct, atol=1e-10)
    # exact duplicate expert outputs (singular Gram) still solved to KKT tolerance
    V2 = torch.randn(20, 1, 16, dtype=torch.float64).repeat(1, 4, 1)
    V2[:, 3] += torch.randn(20, 16, dtype=torch.float64)
    y2 = torch.randn(20, 16, dtype=torch.float64)
    G2, c2 = V2 @ V2.transpose(1, 2), (V2 @ y2[:, :, None]).squeeze(-1)
    b2, o2, r2, _ = req.qp_simplex(G2, c2)
    _, oe2 = req.exhaustive_simplex(G2, c2)
    assert float(r2.max()) <= 1e-6 and float((o2 - oe2).max()) <= 1e-8


def test_proj_simplex():
    v = torch.randn(500, 7, dtype=torch.float64) * 3
    p = req.proj_simplex(v)
    assert torch.allclose(p.sum(-1), torch.ones(500, dtype=p.dtype)) and bool((p >= 0).all())
    # projection is idempotent and optimal against random feasible points
    assert torch.allclose(req.proj_simplex(p), p, atol=1e-12)
    q = torch.softmax(torch.randn(500, 7, dtype=torch.float64), -1)
    assert bool((((v - p) ** 2).sum(-1) <= ((v - q) ** 2).sum(-1) + 1e-12).all())


def test_swap_supports_legal():
    for k, m in ((8, 12), (2, 6)):
        sup = req.swap_supports(k, m)
        assert sup.shape == (1 + k * (m - k), k)
        assert sup[0].tolist() == list(range(k))
        seen = set()
        for s in sup[1:].tolist():
            assert len(set(s)) == k  # exactly k distinct experts
            out = set(range(k)) - set(s)
            inn = set(s) - set(range(k))
            assert len(out) == 1 and len(inn) == 1 and min(inn) >= k and max(inn) < m
            seen.add(tuple(sorted(s)))
        assert len(seen) == k * (m - k)  # all one-swap supports, no duplicates


def test_pool_and_random_swap_legal():
    torch.manual_seed(0)
    E, k, m = 64, 8, 12
    logits = torch.randn(2000, E)
    for norm in (False, True):
        nidx, nw, g, p = req.route_native(logits, k, norm)
        pool = req.pool_ranks(p, nidx, m)
        assert torch.equal(pool[:, :k], nidx)
        assert bool((torch.sort(pool, 1).values[:, 1:] != torch.sort(pool, 1).values[:, :-1]).all())
        ref = torch.topk(p, m, -1).indices
        assert torch.equal(torch.sort(pool, 1).values, torch.sort(ref, 1).values)
        gen = torch.Generator().manual_seed(17)
        idx, w, sel = req.random_swap_route(logits, k, m, norm, 500, gen)
        sw = req.swapped(idx, nidx)
        assert int(sw.sum()) == 500 and set(sel.tolist()) == set(torch.nonzero(sw).squeeze(1).tolist())
        for t in sel.tolist():
            diff_in = set(idx[t].tolist()) - set(nidx[t].tolist())
            assert len(diff_in) == 1 and diff_in <= set(pool[t, k:].tolist())  # swap-in from pool ranks k..m-1
        assert torch.allclose(w.sum(-1), g if not norm else torch.ones_like(g), atol=1e-5)  # gain held fixed
        # corrected router keeps exactly k distinct experts and the native gain
        ci, cw = req.corrected_route(logits, torch.randn(2000, E), k, norm)
        assert ci.shape[1] == k and torch.allclose(cw.sum(-1), g if not norm else torch.ones_like(g), atol=1e-5)
        ni, nw2 = req.corrected_route(logits, None, k, norm)
        assert torch.equal(ni, nidx) and torch.equal(nw2, nw)


def test_quad_err_matches_direct():
    torch.manual_seed(1)
    n, E, H, k = 50, 10, 16, 3
    V = torch.randn(n, E, H, dtype=torch.float64)
    y = torch.randn(n, H, dtype=torch.float64)
    G, cv, yy = V @ V.transpose(1, 2), (V @ y[:, :, None]).squeeze(-1), (y * y).sum(-1)
    idx = torch.stack([torch.randperm(E)[:k] for _ in range(n)])
    w = torch.rand(n, k)
    direct = ((V[torch.arange(n)[:, None], idx] * w.double()[:, :, None]).sum(1) - y).pow(2).sum(-1)
    assert torch.allclose(req.quad_err(G, cv, yy, idx, w), direct, atol=1e-9)


def test_pool_oracle_finds_planted_swap():
    """Target = g*(0.6 v_rank0 + 0.4 v_rank(k+1)): the oracle must pick the one-swap support containing pool rank k+1
    with ~zero error, while reweight-only (native support) cannot; nested D_oracle <= D_weight holds."""
    torch.manual_seed(5)
    N, k, m, H = 64, 8, 12, 48
    V = torch.randn(N, m, H, dtype=torch.float64)
    g = torch.rand(N, dtype=torch.float64) * 0.5 + 0.3
    y = g[:, None] * (0.6 * V[:, 0] + 0.4 * V[:, k + 1])
    G12, c12, yy = V @ V.transpose(1, 2), (V @ y[:, :, None]).squeeze(-1), (y * y).sum(-1)
    sup = req.swap_supports(k, m)
    cfg = req.config(smoke=True)
    _, _, b, phi, res, _ = req.pool_oracle(G12, c12, yy, g.float(), sup, cfg)
    best = torch.argmin(phi, 1)
    assert float(res.max()) <= 1e-6
    assert bool((phi[torch.arange(N), best] < 1e-6).all()) and bool((phi[:, 0] > 1e-3).all())
    for t in range(N):
        s = sup[best[t]].tolist()
        assert (k + 1) in s and 0 in s
        bb = b[t, best[t]]
        assert abs(float(bb[s.index(0)]) - 0.6) < 1e-4 and abs(float(bb[s.index(k + 1)]) - 0.4) < 1e-4
    assert bool((phi.min(1).values <= phi[:, 0] + 1e-12).all())


def _mock_corpus():
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(50)]
    mk = lambda n: " ".join(rng.choice(words, n))  # noqa: E731
    train = [(i, mk(int(rng.integers(5, 40)))) for i in range(200)]
    train.insert(30, (999, train[10][1]))  # exact duplicate text -> must not land in two splits
    val = [(i, mk(int(rng.integers(5, 40)))) for i in range(80)]
    val.insert(3, (998, train[12][1]))  # cross-file duplicate of a train doc
    rows = []
    for a in range(12):
        rows.append(f" = Article {a} = \n")
        rows += [mk(15) + "\n" for _ in range(3)]
    return train, val, rows


def test_split_disjointness():
    cfg = req.config(smoke=True)
    cfg.update(seqlen=10, n_train=20, n_val=8, n_test=10, n_shift=6, pos_min=2, tokens_per_doc=4)
    tok_fn = lambda t: [int(w[1:]) if w[1:].isdigit() else 1000 + len(w) for w in t.split()]  # noqa: E731
    train, val, rows = _mock_corpus()
    sp, info = req.build_splits(tok_fn, cfg, iter(train), iter(val), rows)
    assert info["wiki_article_mode"] == "headings"
    assert [len(sp[s]) for s in ("train", "val", "test", "shift")] == [20, 8, 10, 6]
    assert all(len(d["ids"]) == 10 for s in sp for d in sp[s])
    dj = req.check_disjoint(sp)
    assert dj["all"], dj
    ids = {s: {d["src_index"] for d in sp[s]} for s in ("train", "val")}
    assert not (ids["train"] & ids["val"])
    assert 998 not in {d["src_index"] for d in sp["test"]}  # cross-file duplicate removed
    # shift windows never cross an article boundary; cluster = article
    assert all(d["cluster"] == f"article{d['src_index']}" for d in sp["shift"])
    # positions: seed-17 sampling, >= pos_min, unique, deterministic
    p1 = req.sample_positions("train", 3, cfg)
    assert (p1 >= 2).all() and len(set(p1.tolist())) == 4 and np.array_equal(p1, req.sample_positions("train", 3, cfg))
    # a manufactured leak is detected
    bad = dict(sp)
    bad["val"] = sp["val"][:-1] + [sp["train"][0]]
    assert not req.check_disjoint(bad)["all"]


def test_bootstrap_ratio():
    cfg = req.config(smoke=True)
    num = np.array([1.0, 2.0, 3.0, 4.0])
    den = np.array([2.0, 2.0, 2.0, 2.0])
    est, ci = req.boot_ratio(num, den, cfg)
    assert abs(est - 10 / 8) < 1e-12 and ci[0] <= est <= ci[1]
    m, ci = req.boot_mean(np.zeros(10), cfg)
    assert m == 0 and ci == [0.0, 0.0]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
