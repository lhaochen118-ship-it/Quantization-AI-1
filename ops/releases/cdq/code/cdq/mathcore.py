"""E01: exact CPU checks of the CDQ mathematics (float64) + exhaustive toy lattice. Synthetic; NOT LLM evidence."""
import itertools
import numpy as np
import torch

from . import pack

ATOL = 1e-8
# Reference values printed in plan.md appendix (toy_reference.py, seed 17 / seeds 0..19) for reproduction.
REF = {"common_mode": {"point_mse": 0.655288, "diff_mse": 0.0, "pair_sign_retention": 0.6139, "contrast_direction_retention": 1.0},
       "opposite_mode": {"point_mse": 0.655288, "diff_mse": 2.621153, "pair_sign_retention": 0.8029, "contrast_direction_retention": 0.8029},
       "lattice_mean": {"point_baseline": 0.319261, "point_cdq": 0.318045, "diff_baseline": 0.141501, "diff_cdq": 0.136503,
                        "different_codes": 0.05}}


def check(name, err, tol=ATOL):
    return {"check": name, "max_err": float(err), "tol": tol, "pass": bool(err <= tol)}


def identities(n=10000, seed=17):
    rng = np.random.default_rng(seed)
    ep, em = rng.normal(0.3, 0.8, n), 0.6 * rng.normal(0.3, 0.8, n) + rng.normal(0, .5, n)
    d, a = ep - em, (ep + em) / 2
    res = []
    res.append(check("prop1_cov_decomposition E[d^2]=E[e+^2]+E[e-^2]-2E[e+e-]",
                     abs(np.mean(d ** 2) - (np.mean(ep ** 2) + np.mean(em ** 2) - 2 * np.mean(ep * em)))))
    var_id = np.var(d) - (np.var(ep) + np.var(em) - 2 * np.mean((ep - ep.mean()) * (em - em.mean())))
    res.append(check("prop1_var_decomposition", abs(var_id)))
    res.append(check("prop2_anchor_contrast (e+^2+e-^2)/2=a^2+d^2/4", np.max(np.abs((ep ** 2 + em ** 2) / 2 - (a ** 2 + d ** 2 / 4)))))
    res.append(check("prop2_max_identity max|e|=|a|+|d|/2", np.max(np.abs(np.maximum(abs(ep), abs(em)) - (abs(a) + abs(d) / 2)))))
    # sufficient sign condition: |a|+|d|/2 < min|m| => both endpoint signs kept
    mt_m, mt_p = -rng.uniform(.1, 2, n), rng.uniform(.1, 2, n)
    cond = abs(a) + abs(d) / 2 < np.minimum(abs(mt_m), abs(mt_p))
    kept = (np.sign(mt_m + em) == np.sign(mt_m)) & (np.sign(mt_p + ep) == np.sign(mt_p))
    res.append(check("prop2_sufficient_sign_condition (violations)", float(np.sum(cond & ~kept)), 0))
    # prop 3: P(S) <= P(|Dt|<=tau) + E[d^2]/tau^2 (empirical distribution => must hold exactly)
    Dt = mt_p - mt_m + rng.normal(0, 1.0, n) * (rng.random(n) < .2)
    Dq = Dt + d
    S = ~((np.sign(Dq) == np.sign(Dt)) & (Dq != 0))
    worst = -np.inf
    for tau in (0.1, 0.5, 1.0, 2.0):
        bound = min(1.0, np.mean(abs(Dt) <= tau) + np.mean(d ** 2) / tau ** 2)
        worst = max(worst, np.mean(S) - bound)
    res.append(check("prop3_margin_bound (P(S)-bound, must be <=0)", max(worst, 0.0)))
    return res


def incidence(n_nodes, edges, w=None):
    B = np.zeros((len(edges), n_nodes))
    for k, (i, j) in enumerate(edges):
        B[k, i], B[k, j] = -1, 1
    lam = np.ones(len(edges)) if w is None else np.asarray(w, float)
    return B, lam


def graph_checks(seed=17):
    rng = np.random.default_rng(seed)
    res = []
    n = 12
    edges = [(i, i + 1) for i in range(5)] + [(6 + i, 7 + i) for i in range(5)] + [(0, 3), (7, 10)]  # 2 components
    B, lam = incidence(n, edges, rng.uniform(.2, 2, len(edges)))
    L = B.T @ np.diag(lam) @ B
    e = rng.normal(size=n)
    res.append(check("graph_quadratic ||Lam^1/2 B e||^2 = e^T L e", abs(np.sum(lam * (B @ e) ** 2) - e @ L @ e)))
    ev, V = np.linalg.eigh(L)
    res.append(check("graph_PSD min eigenvalue >= -1e-10", max(0.0, -ev.min()), 1e-10))
    res.append(check("graph_nullspace dim == #components (2)", abs(int(np.sum(ev < 1e-10)) - 2), 0))
    comp = [list(range(6)), list(range(6, 12))]
    for c in comp:
        one = np.zeros(n)
        one[c] = 1
        res.append(check(f"graph_component_constant_in_nullspace {c[0]}", np.max(np.abs(L @ one))))
    # componentwise lambda_2 bound: ||e_c - mean||^2 <= e_c^T L_c e_c / lambda2(L_c)
    worst = 0.0
    for c in comp:
        Lc = L[np.ix_(c, c)]
        l2 = np.sort(np.linalg.eigvalsh(Lc))[1]
        for _ in range(200):
            ec = rng.normal(size=len(c))
            worst = max(worst, np.sum((ec - ec.mean()) ** 2) - ec @ Lc @ ec / l2)
    res.append(check("graph_lambda2_bound (violation)", max(worst, 0.0), 1e-9))
    Hm = 0.1 * np.eye(n) + L
    res.append(check("anchor_H=gamma*I+L positive definite (min eig > 0)", 0.0 if np.linalg.eigvalsh(Hm).min() > 0 else 1.0, 0))
    # differential curvature J^T L J = (BJ)^T Lam (BJ)
    J = rng.normal(size=(n, 7))
    res.append(check("diff_curvature J^T L J = (BJ)^T Lam (BJ)", np.max(np.abs(J.T @ L @ J - (B @ J).T @ np.diag(lam) @ (B @ J)))))
    return res


def huber(x, h=1.0):
    ax = torch.abs(x)
    return torch.where(ax <= h, 0.5 * x * x, h * (ax - 0.5 * h))


def toy_objective(Wq, X, Wt, edges, lamD=0.3, idA=0, idB=1):
    """Linear 'LM': logits = X @ Wq^T. Margins m = z_A - z_B. KL + anchor + lamD * diff (float64)."""
    zq, zt = X @ Wq.T, X @ Wt.T
    pt = torch.softmax(zt, -1)
    kl = (pt * (torch.log_softmax(zt, -1) - torch.log_softmax(zq, -1))).sum(-1).mean()
    mq, mt = zq[:, idA] - zq[:, idB], zt[:, idA] - zt[:, idB]
    e = mq - mt
    anchor = huber(e).mean()
    i, j = edges[:, 0], edges[:, 1]
    Dt = mt[j] - mt[i]
    sig = torch.clamp(Dt.abs(), min=1.0)
    diff = huber((e[j] - e[i]) / sig).mean()
    return kl + 0.25 * anchor + lamD * diff


def gradient_checks(seed=17):
    g = torch.Generator().manual_seed(seed)
    res = []
    X = torch.randn(10, 6, generator=g, dtype=torch.float64)
    Wt = torch.randn(5, 6, generator=g, dtype=torch.float64)
    Wq = (Wt + 0.2 * torch.randn(5, 6, generator=g, dtype=torch.float64)).requires_grad_(True)
    edges = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [0, 9]])
    L = toy_objective(Wq, X, Wt, edges)
    (gA,) = torch.autograd.grad(L, Wq)
    num = torch.zeros_like(Wq)
    h = 1e-6
    with torch.no_grad():
        for idx in itertools.product(range(5), range(6)):
            Wp, Wm = Wq.detach().clone(), Wq.detach().clone()
            Wp[idx] += h
            Wm[idx] -= h
            num[idx] = (toy_objective(Wp, X, Wt, edges) - toy_objective(Wm, X, Wt, edges)) / (2 * h)
    res.append(check("finite_difference_gradient objective (rel err)", float((gA - num).abs().max() / gA.abs().max()), 1e-6))
    # score gradient: d m / d z = e_A - e_B ; d log p(A)-log p(B) / dz identical (softmax normalizer cancels)
    z = torch.randn(7, generator=g, dtype=torch.float64, requires_grad=True)
    lp = torch.log_softmax(z, -1)
    (gm,) = torch.autograd.grad(lp[0] - lp[1], z)
    target = torch.zeros(7, dtype=torch.float64)
    target[0], target[1] = 1, -1
    res.append(check("score_gradient d(logpA-logpB)/dz = e_A - e_B", float((gm - target).abs().max())))
    # logit offset invariance
    zz = torch.randn(4, 9, generator=g, dtype=torch.float64)
    c = torch.randn(4, 1, generator=g, dtype=torch.float64) * 100
    m1 = torch.log_softmax(zz, -1)[:, 0] - torch.log_softmax(zz, -1)[:, 1]
    m2 = torch.log_softmax(zz + c, -1)[:, 0] - torch.log_softmax(zz + c, -1)[:, 1]
    res.append(check("logit_offset_invariance of margin", float((m1 - m2).abs().max()), 1e-10))
    res.append(check("margin = z_A - z_B for single-token labels", float((m1 - (zz[:, 0] - zz[:, 1])).abs().max())))
    return res


def pack_checks(seed=17):
    rng = np.random.default_rng(seed)
    res = []
    for b in (2, 3, 4, 8):
        q = rng.integers(0, 1 << b, size=(48, 96))
        buf = pack.pack_codes(q, b)
        q2 = pack.unpack_codes(buf, b, q.size).reshape(q.shape)
        res.append(check(f"pack_roundtrip_{b}bit", float(np.abs(q2.astype(int) - q).max()), 0))
        res.append(check(f"pack_bytes_{b}bit exact", abs(len(buf) - (q.size * b + 7) // 8), 0))
        s = rng.uniform(1e-3, 1e-1, size=(48, 96 // 32)).astype(np.float16)
        z = rng.integers(0, 1 << b, size=s.shape)
        d = pack.pack_tensor(q, s, z, b)
        q3, s3, z3 = pack.unpack_tensor(d)
        ok = np.array_equal(q3, q) and np.array_equal(s3, s) and np.array_equal(z3, z)
        res.append(check(f"pack_tensor_roundtrip_{b}bit", 0.0 if ok else 1.0, 0))
        res.append(check(f"tensor_bytes_formula_{b}bit", abs(pack.serialized_nbytes(d) - pack.tensor_payload_bytes(48, 96, b, 32)), 0))
        try:
            pack.pack_codes(np.array([1 << b]), b)
            illegal = 1.0
        except ValueError:
            illegal = 0.0
        res.append(check(f"code_legality_rejects_out_of_range_{b}bit", illegal, 0))
    res.append(check("bits_per_weight b3 gs128 (3 + 19/128)", abs(pack.theoretical_bits_per_weight(3, 128) - (3 + 19 / 128))))
    # quantizer legality on random weights via the production quantizer
    from .quant import rtn_tensor, dequant
    W = torch.randn(32, 128, dtype=torch.float32)
    for b in (2, 3, 4):
        qt = rtn_tensor(W, b, 32)
        legal = int(qt.q.max()) <= (1 << b) - 1 and int(qt.z.max()) <= (1 << b) - 1
        res.append(check(f"rtn_codes_legal_{b}bit", 0.0 if legal else 1.0, 0))
        Wd = dequant(qt.q, qt.s, qt.z, 32, torch.float32)
        se = qt.s.repeat_interleave(32, 1)
        excess = (((Wd - W).abs() - se / 2) / se).max().item()  # fp16 scale rounding allows <1% of a step
        res.append(check(f"rtn_error_within_half_step_{b}bit (excess/step)", max(excess, 0.0), 1e-2))
    return res


def toy_reference():
    """Exact re-run of the handoff toy_reference.py (seed 17; seeds 0..19) for reproduction."""
    rng = np.random.default_rng(17)
    n = 10000
    m = rng.uniform(.1, 1.5, n)
    e = rng.normal(0, .8, n)
    results = {}
    for name, em, ep in [("common_mode", e, e), ("opposite_mode", -e, e)]:
        delta = ep - em
        both = (-m + em < 0) & (m + ep > 0)
        direction = (2 * m + delta > 0)
        results[name] = {"point_mse": float(np.mean((em ** 2 + ep ** 2) / 2)), "diff_mse": float(np.mean(delta ** 2)),
                         "pair_sign_retention": float(both.mean()), "contrast_direction_retention": float(direction.mean())}
    Q = np.array(list(itertools.product([-.75, -.25, .25, .75], repeat=5)))
    rows = []
    for seed in range(20):
        r = np.random.default_rng(seed)
        w = r.uniform(-.75, .75, 5)

        def data(nn):
            base = r.normal(size=(nn, 5)) * np.array([2, 2, 2, .25, .25])
            edit = r.normal(size=(nn, 5)) * np.array([.1, .1, .1, 1, 1])
            return base - edit, base + edit
        x0, x1 = data(256)
        t0, t1 = data(1024)

        def mets(x0, x1):
            e0, e1 = x0 @ (Q - w).T, x1 @ (Q - w).T
            return np.mean((e0 ** 2 + e1 ** 2) / 2, axis=0), np.mean((e1 - e0) ** 2, axis=0)
        p, d = mets(x0, x1)
        pt, dt = mets(t0, t1)
        i, j = np.argmin(p), np.argmin(p + .5 * d)
        rows.append({"seed": seed, "point_baseline": float(pt[i]), "point_cdq": float(pt[j]), "diff_baseline": float(dt[i]),
                     "diff_cdq": float(dt[j]), "different_codes": bool(i != j)})
    results["lattice"] = {"seeds": 20, "candidate_codes": len(Q),
                          "mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"}, "per_seed": rows}
    return results


def toy_lattice_bits(bits_list=(2, 3, 4), dim=4, seeds=range(10), lamD=0.5):
    """Exhaustive lattice per bit-width: pointwise vs edge objective vs shuffled-edge control (fit/test independent).
    Synthetic only. Reports held-out pointwise and differential MSE for each selection rule."""
    out = {}
    for b in bits_list:
        levels = (np.arange(1 << b) - ((1 << b) - 1) / 2) / ((1 << b) - 1) * 1.5
        Q = np.array(list(itertools.product(levels, repeat=dim)))
        rows = []
        for seed in seeds:
            r = np.random.default_rng(1000 * b + seed)
            w = r.uniform(-.75, .75, dim)
            scale_b = np.array([2.0] * (dim - 2) + [.25] * 2)
            scale_e = np.array([.1] * (dim - 2) + [1.0] * 2)

            def data(nn):
                base = r.normal(size=(nn, dim)) * scale_b
                edit = r.normal(size=(nn, dim)) * scale_e
                return base - edit, base + edit
            x0, x1 = data(256)
            t0, t1 = data(1024)
            perm = r.permutation(len(x1))

            def mets(a0, a1):
                e0, e1 = a0 @ (Q - w).T, a1 @ (Q - w).T
                return np.mean((e0 ** 2 + e1 ** 2) / 2, axis=0), np.mean((e1 - e0) ** 2, axis=0)
            p, d = mets(x0, x1)
            _, dsh = mets(x0, x1[perm])
            pt, dt = mets(t0, t1)
            ip, ic, ish = np.argmin(p), np.argmin(p + lamD * d), np.argmin(p + lamD * dsh)
            rows.append({"seed": int(seed), "point": [float(pt[ip]), float(pt[ic]), float(pt[ish])],
                         "diff": [float(dt[ip]), float(dt[ic]), float(dt[ish])], "changed": bool(ip != ic)})
        mean = lambda k, i: float(np.mean([r[k][i] for r in rows]))
        out[f"W{b}"] = {"n_codes": int(len(Q)), "arms": ["pointwise", "edge", "shuffled_edge"],
                        "test_point_mse": [mean("point", i) for i in range(3)], "test_diff_mse": [mean("diff", i) for i in range(3)],
                        "frac_seeds_changed": float(np.mean([r["changed"] for r in rows])), "per_seed": rows}
    return out


def run_all():
    checks = identities() + graph_checks() + gradient_checks() + pack_checks()
    toy = toy_reference()
    repro = []
    for k in ("common_mode", "opposite_mode"):
        for m, v in REF[k].items():
            repro.append(check(f"toy_repro_{k}_{m}", abs(toy[k][m] - v), 5e-6))
    for m, v in REF["lattice_mean"].items():
        repro.append(check(f"toy_repro_lattice_{m}", abs(toy["lattice"]["mean"][m] - v), 5e-6))
    lat = toy_lattice_bits()
    return {"checks": checks + repro, "toy_results": toy, "toy_lattice_bits": lat,
            "all_pass": all(c["pass"] for c in checks + repro), "n_checks": len(checks + repro),
            "note": "Synthetic CPU arithmetic; not LLM evidence."}
