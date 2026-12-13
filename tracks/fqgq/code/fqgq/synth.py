"""B1-01 CPU synthetic geometry falsification (PREREG fqgq-prereg-v1, B-T09..B-T12). float64, CPU only."""
import hashlib
import json
import math
import os
import time

import numpy as np
import torch

from . import geometry as geo
from .quant import Grid, gptq, damp_h, legal
from .solvers import LowRankLocal, Kron, cd_solve

M, N_IN, K = 8, 16, 8
N_CAL = N_HO = 32
REGIMES = {"none": (16, 8), "in": (4, 8), "out": (16, 2), "both": (8, 4)}
NONLIN = [("lin", 0.0)] + [(f, k) for f in ("quad", "tanh", "softmax") for k in (0.3, 1.0, 3.0)]
SEEDS = list(range(20))
WIN_NL = [("lin", 0.0), ("quad", 0.3), ("quad", 1.0), ("tanh", 0.3), ("tanh", 1.0), ("softmax", 0.3), ("softmax", 1.0)]
WIN_REG = ["out", "both"]
RANKS = (8, 16, 32)
RHO_MULT = 2.5
L_SAFETY = 1.5
CAND = "fqgq_r32"
CONTROLS = ["rtn", "gptq", "gptq_cd", "kron_cd", "diag_g"]


def cell_id(nl, kap, reg):
    return f"{nl}-k{kap:g}-{reg}"


def seed_int(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def sigma(nl, kap):
    if nl == "lin":
        return lambda h: h
    if nl == "quad":
        return lambda h: h + 0.5 * kap * h * h
    if nl == "tanh":
        return lambda h: torch.tanh(kap * h) / kap
    if nl == "softmax":
        return lambda h: (h.shape[0] / kap) * torch.softmax(kap * h, dim=0)
    raise ValueError(nl)


def make_problem(nl, kap, reg, seed, m=M, n=N_IN, k=K, n_cal=N_CAL, n_ho=N_HO, r_override=None):
    r_x, r_c = r_override or REGIMES[reg]
    rng = np.random.default_rng(seed_int("fqgq-b1", nl, kap, reg, seed, m, n, k))
    Ux = np.linalg.qr(rng.standard_normal((n, r_x)))[0]
    sv = np.arange(1, r_x + 1) ** -0.5

    def draw(N):
        X = Ux @ (sv[:, None] * rng.standard_normal((r_x, N)))
        return X

    Xc, Xh = draw(n_cal), draw(n_ho)
    sc = math.sqrt(n / np.mean(np.sum(Xc ** 2, 0)))
    Xc, Xh = Xc * sc, Xh * sc
    A = rng.standard_normal((k, r_c))
    B = rng.standard_normal((m, r_c))
    C = A @ B.T
    C = 2.0 * C / math.sqrt((C ** 2).sum() / k)
    W0 = rng.standard_normal((m, n)) / math.sqrt(n)
    return dict(W0=W0, Xc=Xc, Xh=Xh, C=C, rng=rng, sig=sigma(nl, kap))


def make_phi(P, X):
    """Phi(W) = N^{-1/2} vec_x R_x z(x;W), R_x frozen at W0."""
    Xt = torch.as_tensor(X)
    Ct = torch.as_tensor(P["C"])
    sig = P["sig"]
    Nn = X.shape[1]

    def z(W):
        return (Ct @ sig(W @ Xt)).T  # (N, k)

    W0 = torch.as_tensor(P["W0"])
    with torch.no_grad():
        p = torch.softmax(z(W0), -1)

    def phi(W):
        return (geo.fisher_sqrt_apply(p, z(W)) / math.sqrt(Nn)).reshape(-1)

    return phi, z


def _dist(phi, W0t, D):
    """||Phi(W0+D) - Phi(W0)|| for a batch of perturbations D (B, m, n)."""
    base = phi(W0t)
    out = torch.func.vmap(phi)(W0t[None] + D) - base[None]
    return out.norm(dim=1)


def run_instance(nl, kap, reg, seed, with_arms=True, with_w2=True):
    t0 = time.time()
    torch.set_num_threads(1)
    P = make_problem(nl, kap, reg, seed)
    m, n = P["W0"].shape
    d = m * n
    rng = P["rng"]
    gen = torch.Generator().manual_seed(seed_int("fqgq-b1-torch", nl, kap, reg, seed))
    W0 = P["W0"]
    W0t = torch.as_tensor(W0)
    phi_c, _ = make_phi(P, P["Xc"])
    phi_h, _ = make_phi(P, P["Xh"])
    Jc = geo.exact_jacobian(phi_c, W0t).numpy()
    Gc = Jc.T @ Jc
    ev, V = np.linalg.eigh(Gc)
    Hl = damp_h(P["Xc"] @ P["Xc"].T / P["Xc"].shape[1])
    g3, g2 = Grid(W0, 3), Grid(W0, 2)
    c_rtn3, c_rtn2 = g3.rtn(W0), g2.rtn(W0)
    d_rtn3 = g3.deq(c_rtn3) - W0
    d_rtn2 = g2.deq(c_rtn2) - W0
    rho = RHO_MULT * float(np.linalg.norm(d_rtn3))
    c_gptq3 = gptq(W0, Hl, g3)
    c_gptq2 = gptq(W0, Hl, g2)

    # ---- sketches (matrix-free, JVP/VJP)
    sk = {}
    n_prod = 0
    for r in RANKS:
        Uh, npd = geo.nystrom(phi_c, W0t, r, gen)
        sk[r] = Uh.numpy()
        n_prod += npd
    trG = geo.hutchinson_trace(phi_c, W0t, 16, gen)
    tH = float(np.trace(Hl)) * m

    # ---- curvature constant
    starts = [torch.as_tensor(d_rtn3), torch.as_tensor(d_rtn2)] + [torch.randn(m, n, generator=gen, dtype=torch.float64)
                                                                    for _ in range(4)]
    if nl == "lin":
        L_hat, L_raw, n_L = 0.0, 0.0, 0
        # still measure numerically to confirm D2 == 0
        L_chk = float(geo.second_dir(phi_c, W0t, starts[0]).norm())
    else:
        L_hat, L_raw, n_L = geo.estimate_L(phi_c, W0t, rho, starts, gen, n_points=8, n_iter=15, safety=L_SAFETY)
        L_chk = None

    # ---- perturbation population
    pert, kinds = [], []

    def add(D, kind):
        pert.append(np.asarray(D, dtype=np.float64))
        kinds.append(kind)

    add(d_rtn3, "rtn3")
    add(d_rtn2, "rtn2")
    for _ in range(8):
        add(g3.deq(g3.stochastic(W0, rng)) - W0, "sr3")
    for _ in range(8):
        add(g2.deq(g2.stochastic(W0, rng)) - W0, "sr2")
    add(g3.deq(c_gptq3) - W0, "gptq3")
    add(g2.deq(c_gptq2) - W0, "gptq2")
    for _ in range(8):
        c = c_rtn3.copy()
        mask = rng.random(c.shape) < 0.10
        step = np.where(rng.random(c.shape) < 0.5, 1.0, -1.0)
        step = np.where((c + step < 0) | (c + step > g3.maxq), -step, step)
        c = c + mask * step
        add(g3.deq(c) - W0, "flip3")
    top = V[:, ::-1][:, :8]
    bot = V[:, : d // 2]
    nr = float(np.linalg.norm(d_rtn3))
    for s in (0.5, 1.0, 2.0, 4.0):
        for t in range(9):
            th = t * math.pi / 16
            uS = top @ rng.standard_normal(8)
            uS /= np.linalg.norm(uS)
            uN = bot @ rng.standard_normal(bot.shape[1])
            uN /= np.linalg.norm(uN)
            u = math.cos(th) * uS + math.sin(th) * uN
            u /= np.linalg.norm(u)
            add((nr * s * u).reshape(m, n), f"align_s{s:g}_t{t}")
    Dt = torch.as_tensor(np.stack(pert))
    act_h = _dist(phi_h, W0t, Dt).numpy() ** 2
    act_c_norm = _dist(phi_c, W0t, Dt).numpy()
    flat = Dt.reshape(len(pert), -1).numpy()
    Jd_c = np.linalg.norm(flat @ Jc.T, axis=1)
    A_k, B_k = geo.nearest_kronecker(Gc, m, n)
    rows = []
    for i, (D, kind) in enumerate(zip(pert, kinds)):
        v = D.reshape(-1)
        nd = float(np.linalg.norm(v))
        rec = {"i": i, "kind": kind, "norm": nd, "in_tr": bool(nd <= rho * (1 + 1e-12)),
               "actual_ho": float(act_h[i]), "actual_cal_norm": float(act_c_norm[i]), "Jd_cal": float(Jd_c[i]),
               "bound": float(Jd_c[i] + 0.5 * L_hat * nd ** 2),
               "pred_exact": float(v @ Gc @ v), "pred_kron": float((D * (A_k @ D @ B_k)).sum()),
               "pred_diag": float(np.sum(np.diag(Gc) * v ** 2)), "pred_eucl": nd ** 2,
               "pred_gptq": float((D * (D @ Hl)).sum())}
        for r in RANKS:
            rec[f"pred_r{r}"] = float(np.sum((sk[r].T @ v) ** 2))
        rec["covered"] = bool(rec["actual_cal_norm"] <= rec["bound"] * (1 + 1e-9) + 1e-15)
        rows.append(rec)
    in_jd = [r["Jd_cal"] for r in rows if r["in_tr"]]
    kappa = 0.5 * L_hat * rho ** 2 / max(float(np.median(in_jd)), 1e-300)

    summ = {"cell": cell_id(nl, kap, reg), "nl": nl, "kappa": kap, "regime": reg, "seed": seed, "rho": rho,
            "L_hat": L_hat, "L_raw": L_raw, "n_L_evals": n_L, "lin_D2_check": L_chk, "kappa_cell_seed": kappa,
            "trG_hutch": trG, "trG_exact": float(np.trace(Gc)), "rank_G_1e-6": int(np.sum(ev > 1e-6 * ev.max())),
            "kron_cos": geo.cosine(Gc, np.kron(A_k, B_k)), "n_G_products": n_prod,
            "sketch_rel_err": {r: float(np.linalg.norm(Gc - sk[r] @ sk[r].T) / np.linalg.norm(Gc)) for r in RANKS}}

    arms = {}
    if with_arms:
        for bits, g, c_g in ((3, g3, c_gptq3),) + (((2, g2, c_gptq2),) if with_w2 else ()):
            res = {}
            res["rtn"] = (g.rtn(W0), {})
            res["diag_g"] = (g.rtn(W0), {"note": "separable diag metric on fixed grid == RTN"})
            res["gptq"] = (c_g, {})
            res["gptq_cd"] = cd_solve(W0, g, c_g, LowRankLocal(None, 1.0, Hl, m, n))
            res["kron_cd"] = cd_solve(W0, g, c_g, Kron(A_k, B_k, m, n))
            for r in RANKS:
                beta = max(0.0, trG - float(np.sum(sk[r] ** 2))) / tH
                res[f"fqgq_r{r}"] = cd_solve(W0, g, c_g, LowRankLocal(sk[r], beta, Hl, m, n), L=L_hat, rho=rho, curv=True)
            beta32 = max(0.0, trG - float(np.sum(sk[32] ** 2))) / tH
            res["fqgq_r32_nocurv"] = cd_solve(W0, g, c_g, LowRankLocal(sk[32], beta32, Hl, m, n))
            Uex = V * np.sqrt(np.clip(ev, 0, None))[None, :]
            res["fqgq_exactG"] = cd_solve(W0, g, c_g, LowRankLocal(Uex, 0.0, Hl, m, n), L=L_hat, rho=rho, curv=True)
            Ds = np.stack([g.deq(res[a][0]) - W0 for a in res])
            Dt2 = torch.as_tensor(Ds)
            ah = _dist(phi_h, W0t, Dt2).numpy() ** 2
            ac = _dist(phi_c, W0t, Dt2).numpy() ** 2
            for (a, (codes, info)), x_h, x_c, D in zip(res.items(), ah, ac, Ds):
                arms[f"w{bits}:{a}"] = {"D_ho": float(x_h), "D_cal": float(x_c), "norm": float(np.linalg.norm(D)),
                                        "legal": legal(codes, g), "bits_total": g.bits_total(),
                                        "moves": info.get("moves"), "evals": info.get("evals"),
                                        "drift": info.get("drift")}
    summ["arms"] = arms
    summ["wall_s"] = round(time.time() - t0, 3)
    return summ, rows


# ------------------------------------------------------------------------------------------- B-T11
def invariance_instance(nl, kap, reg, seed, conds=(10.0, 1e3, 1e5)):
    torch.set_num_threads(1)
    P = make_problem(nl, kap, reg, seed)
    W0 = P["W0"]
    m, n = W0.shape
    rng = np.random.default_rng(seed_int("fqgq-b1-inv", nl, kap, reg, seed))
    phi, _ = make_phi(P, P["Xc"])
    G = geo.exact_jacobian(phi, torch.as_tensor(W0)).numpy()
    G = G.T @ G
    Ds = [rng.standard_normal((m, n)) * 0.05 for _ in range(64)]
    base = np.array([D.reshape(-1) @ G @ D.reshape(-1) for D in Ds])
    out = []
    g3 = Grid(W0, 3)
    for cnd in conds:
        Q1 = np.linalg.qr(rng.standard_normal((n, n)))[0]
        Q2 = np.linalg.qr(rng.standard_normal((n, n)))[0]
        A = Q1 @ np.diag(np.logspace(0, math.log10(cnd), n)) @ Q2
        Ainv = np.linalg.inv(A)
        P2 = dict(P)
        P2["Xc"] = A @ P["Xc"]
        P2["W0"] = W0 @ Ainv
        phi2, _ = make_phi(P2, P2["Xc"])
        J2 = geo.exact_jacobian(phi2, torch.as_tensor(P2["W0"])).numpy()
        G2 = J2.T @ J2
        tr = np.array([(D @ Ainv).reshape(-1) @ G2 @ (D @ Ainv).reshape(-1) for D in Ds])
        rel = float(np.max(np.abs(tr - base) / np.maximum(np.abs(base), 1e-300)))
        from scipy.stats import kendalltau
        tau = float(kendalltau(base, tr).statistic)
        g3b = Grid(P2["W0"], 3)
        dec = float(np.mean(g3b.rtn(P2["W0"]) != g3.rtn(W0)))
        out.append({"cell": cell_id(nl, kap, reg), "seed": seed, "transform": "input", "cond": cnd,
                    "max_rel_resid": rel, "kendall_tau": tau, "rtn_code_diff_frac": dec})
    if nl == "lin":  # hidden-basis change W' = B W, C' = C B^{-1}
        Bm = np.linalg.qr(rng.standard_normal((m, m)))[0] @ np.diag(np.logspace(0, 2, m))
        P3 = dict(P)
        P3["W0"] = Bm @ W0
        P3["C"] = P["C"] @ np.linalg.inv(Bm)
        phi3, _ = make_phi(P3, P3["Xc"])
        J3 = geo.exact_jacobian(phi3, torch.as_tensor(P3["W0"])).numpy()
        G3 = J3.T @ J3
        tr = np.array([(Bm @ D).reshape(-1) @ G3 @ (Bm @ D).reshape(-1) for D in Ds])
        rel = float(np.max(np.abs(tr - base) / np.maximum(np.abs(base), 1e-300)))
        from scipy.stats import kendalltau
        out.append({"cell": cell_id(nl, kap, reg), "seed": seed, "transform": "hidden", "cond": 100.0,
                    "max_rel_resid": rel, "kendall_tau": float(kendalltau(base, tr).statistic)})
    return out


# ------------------------------------------------------------------------------------------- B-T12 exhaustive
def oracle_instance(nl, kap, reg, seed):
    torch.set_num_threads(1)
    m, n, k = 2, 4, 4
    r_over = {"none": (4, 2), "out": (4, 1)}[reg]
    P = make_problem(nl, kap, reg, seed, m=m, n=n, k=k, n_cal=16, n_ho=16, r_override=r_over)
    W0 = P["W0"]
    W0t = torch.as_tensor(W0)
    gen = torch.Generator().manual_seed(seed_int("fqgq-b1-orc", nl, kap, reg, seed))
    phi_c, _ = make_phi(P, P["Xc"])
    phi_h, _ = make_phi(P, P["Xh"])
    Jc = geo.exact_jacobian(phi_c, W0t).numpy()
    Gc = Jc.T @ Jc
    ev, V = np.linalg.eigh(Gc)
    Hl = damp_h(P["Xc"] @ P["Xc"].T / P["Xc"].shape[1])
    g = Grid(W0, 2)
    d = m * n
    levels = g.maxq + 1
    grid_codes = np.stack(np.meshgrid(*[np.arange(levels)] * d, indexing="ij"), -1).reshape(-1, m, n).astype(float)
    Dall = torch.as_tensor(g.scale[None] * (grid_codes - g.zero[None]) - W0[None])
    dc = np.concatenate([_dist(phi_c, W0t, Dall[i:i + 8192]).numpy() ** 2 for i in range(0, len(Dall), 8192)])
    best = int(np.argmin(dc))
    r = d  # tiny block: sketch rank = d (declared in report; PREREG r=32 > d)
    Uh, _ = geo.nystrom(phi_c, W0t, min(r, d), gen, oversample=0)
    trG = geo.hutchinson_trace(phi_c, W0t, 16, gen)
    beta = max(0.0, trG - float(np.sum(Uh.numpy() ** 2))) / (float(np.trace(Hl)) * m)
    rho = RHO_MULT * float(np.linalg.norm(Grid(W0, 3).deq(Grid(W0, 3).rtn(W0)) - W0))
    d_rtn = g.deq(g.rtn(W0)) - W0
    starts = [torch.as_tensor(d_rtn)] + [torch.randn(m, n, generator=gen, dtype=torch.float64) for _ in range(5)]
    L_hat = 0.0 if nl == "lin" else geo.estimate_L(phi_c, W0t, rho, starts, gen, 8, 15, L_SAFETY)[0]
    A_k, B_k = geo.nearest_kronecker(Gc, m, n)
    c_g = gptq(W0, Hl, g)
    res = {"rtn": g.rtn(W0), "gptq": c_g,
           "gptq_cd": cd_solve(W0, g, c_g, LowRankLocal(None, 1.0, Hl, m, n))[0],
           "kron_cd": cd_solve(W0, g, c_g, Kron(A_k, B_k, m, n))[0],
           "fqgq": cd_solve(W0, g, c_g, LowRankLocal(Uh.numpy(), beta, Hl, m, n), L=L_hat, rho=rho, curv=True)[0],
           "fqgq_nocurv": cd_solve(W0, g, c_g, LowRankLocal(Uh.numpy(), beta, Hl, m, n))[0],
           "oracle": grid_codes[best]}
    out = {"cell": f"tiny-{cell_id(nl, kap, reg)}", "seed": seed, "oracle_D_cal": float(dc[best]), "n_codes": len(dc)}
    for a, c in res.items():
        D = torch.as_tensor((g.deq(c) - W0)[None])
        out[a] = {"D_cal": float(_dist(phi_c, W0t, D)[0] ** 2), "D_ho": float(_dist(phi_h, W0t, D)[0] ** 2)}
        out[a]["gap"] = out[a]["D_cal"] / max(float(dc[best]), 1e-300) - 1.0
    return out


# ------------------------------------------------------------------------------------------- driver
def _task(args):
    kind = args[0]
    if kind == "main":
        return kind, run_instance(*args[1:])
    if kind == "inv":
        return kind, invariance_instance(*args[1:])
    return kind, oracle_instance(*args[1:])


def run_b1(out, smoke=False, workers=4, log=print):
    os.makedirs(out, exist_ok=True)
    seeds = SEEDS[:2] if smoke else SEEDS
    cells = [(nl, k, r) for (nl, k) in NONLIN for r in REGIMES]
    if smoke:
        cells = [("lin", 0.0, "out"), ("tanh", 1.0, "both")]
    tasks = [("main", nl, k, r, s) for (nl, k, r) in cells for s in seeds]
    inv_cells = [("lin", 0.0, "none"), ("lin", 0.0, "out"), ("tanh", 1.0, "none"), ("softmax", 1.0, "both")]
    tasks += [("inv", nl, k, r, s) for (nl, k, r) in (inv_cells[:1] if smoke else inv_cells) for s in seeds[:5]]
    orc = [("lin", 0.0, "none"), ("lin", 0.0, "out"), ("tanh", 1.0, "none"), ("tanh", 1.0, "out")]
    tasks += [("orc", nl, k, r, s) for (nl, k, r) in (orc[:1] if smoke else orc) for s in seeds]
    f_inst = open(os.path.join(out, "instances.jsonl"), "w")
    f_pert = open(os.path.join(out, "perturbations.jsonl"), "w")
    f_inv = open(os.path.join(out, "invariance.jsonl"), "w")
    f_orc = open(os.path.join(out, "oracle.jsonl"), "w")
    t0 = time.time()
    done = 0
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("fork").Pool(workers)
        it = pool.imap_unordered(_task, tasks, chunksize=1)
    else:
        pool = None
        it = map(_task, tasks)
    for kind, res in it:
        if kind == "main":
            summ, rows = res
            f_inst.write(json.dumps(summ) + "\n")
            f_inst.flush()
            for r in rows:
                f_pert.write(json.dumps(dict(r, cell=summ["cell"], seed=summ["seed"])) + "\n")
            f_pert.flush()
        elif kind == "inv":
            for r in res:
                f_inv.write(json.dumps(r) + "\n")
            f_inv.flush()
        else:
            f_orc.write(json.dumps(res) + "\n")
            f_orc.flush()
        done += 1
        if done % 20 == 0 or done == len(tasks):
            log(f"QTRI_PROGRESS b1 {done}/{len(tasks)} {time.time() - t0:.0f}")
    if pool:
        pool.close()
        pool.join()
    for f in (f_inst, f_pert, f_inv, f_orc):
        f.close()
    return {"n_tasks": len(tasks), "wall_s": round(time.time() - t0, 1), "workers": workers}
