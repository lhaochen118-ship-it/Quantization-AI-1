"""Phase-2 nodes: R07 (load/quality), R08 (seed replication), R09 (deployment smoke), R14 (oracle ablations, Wave-2)."""
import json
import os
import time

import numpy as np
import torch

from . import data as D
from . import moe as M
from . import oracle as O
from . import router as R
from . import tasks as TK
from .runner import lmio, prev_dir, r05, r06, setup


def _load_routers(r, ctx):
    src = prev_dir(r.cfg, "r06_summary.json")
    summ = json.load(open(os.path.join(src, "r06_summary.json")))
    rt = torch.load(os.path.join(src, "routers.pt"), map_location="cpu")
    routers = {a: {int(l): w.to(ctx.device) for l, w in d.items()} for a, d in rt.items()}
    same = summ.get("code_sha256") == r.qrep["code_sha256"]
    r.log({"phase": "inputs", "src_job": r.cfg.get("inputs_from"), "codes_match_r06": same})
    if not same and not r.smoke:
        lmio.fail("quantized codes differ from R06 shard (routers trained on other codes)")
    return routers, summ, same


def _js(p, q):
    p = p / p.sum(); q = q / q.sum(); m = (p + q) / 2
    kl = lambda a, b: float((a * (np.log(a + 1e-12) - np.log(b + 1e-12))).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


@torch.no_grad()
def _loads(ctx, ids, rw, bs):
    ctx.router_w = rw; ctx.count_load = True; ctx.load = {}; ctx.routes_k = {}
    M.run(ctx, ids, "student", bs=bs)
    ctx.count_load = False
    loads = {l: v.double().cpu().numpy() for l, v in ctx.load.items()}
    bad_k = sum(1 for l, v in ctx.routes_k.items() for k in v if k != ctx.layers[l].k)
    ctx.router_w = {}
    return loads, bad_k


# ------------------------------------------------------------------ R07
def r07(r):
    cfg = r.cfg
    ctx, sp = setup(r, quant=cfg.get("quant", "gptq"))
    bs = cfg.get("bs", 8)
    routers, summ, _ = _load_routers(r, ctx)
    nd = 4 if r.smoke else cfg.get("n_load_docs", 64)
    domains = {"c4_dev": sp["dev"]["ids"][:nd]}
    if not r.smoke:
        tok = r._tok
        for name in D.OOD:
            dd = D.ood_docs(tok, name, n=nd, seq_len=sp["dev"]["ids"].shape[1], seed=int(cfg.get("seed", 17)))
            if dd is not None:
                domains[name] = dd["ids"]
    load_res = {}
    for dom, ids in domains.items():
        base, _ = _loads(ctx, ids, routers["native"], bs)
        for arm, rw in routers.items():
            ld, bad_k = _loads(ctx, ids, rw, bs) if arm != "native" else (base, 0)
            per = {l: {"max_over_mean": float(v.max() / v.mean()), "js_vs_native": _js(v, base[l])} for l, v in ld.items()}
            rec = {"phase": "load", "domain": dom, "arm": arm, "bad_k_batches": bad_k, "token_drops": 0,
                   "max_over_mean_mean": float(np.mean([x["max_over_mean"] for x in per.values()])),
                   "max_over_mean_native_mean": float(np.mean([v.max() / v.mean() for v in base.values()])),
                   "js_mean": float(np.mean([x["js_vs_native"] for x in per.values()])), "per_layer": per}
            load_res[(dom, arm)] = rec
            r.log(rec)
        lmio.progress("r07_load", list(domains).index(dom) + 1, len(domains))
    r.save_json("r07_load.json", {f"{d}:{a}": v for (d, a), v in load_res.items()})
    t0 = time.time()
    items = TK.load_tasks(getattr(r, "_tok", None), n_items=cfg.get("n_items", 500), smoke=r.smoke,
                          vocab=ctx.model.config.vocab_size)
    r.tick("task_load_s", t0)
    arms = ["teacher"] + list(routers)
    for ai, arm in enumerate(arms):
        res = {}
        for t, its in items.items():
            ctx.router_w = {} if arm == "teacher" else routers[arm]
            acc, accn = TK.score(ctx, its, "teacher" if arm == "teacher" else "student", bs=cfg.get("mc_bs", 32))
            res[t] = acc if TK.PRIMARY.get(t, "acc") == "acc" else accn
            r.log({"phase": "task", "arm": arm, "task": t, "acc": float(acc.mean()), "acc_norm": float(accn.mean()), "n": len(acc)})
        ctx.router_w = {}
        np.savez_compressed(os.path.join(r.out, f"tasks_{arm}.npz"), **res)
        r.log({"phase": "macro", "arm": arm, "macro": float(np.mean([v.mean() for v in res.values()])) if res else None})
        lmio.progress("r07_tasks", ai + 1, len(arms))
    r.save_json("r07_summary.json", {"arms": arms, "domains": list(domains), "tasks": list(items),
                                     "primary_metric": {t: TK.PRIMARY.get(t, "acc") for t in items},
                                     "code_sha256": r.qrep["code_sha256"]})


# ------------------------------------------------------------------ R08
def r08(r):
    """Frozen candidate on an independent seed: R05 block-level H2 (frozen configs) + R06 causal H3 (native, REQ,
    best R06 router baseline), one model load. Same held-out documents across arms within the seed."""
    cfg = r.cfg
    cfg.setdefault("fixed_cfg", cfg.get("arm_cfg") or {})
    best = cfg.get("best_baseline") or "direct"
    cfg["r06_arms"] = ["swap"] + ([best] if best else [])
    r05(r)
    r06(r)


# ------------------------------------------------------------------ R09
def _swap_native_params(ctx, rw):
    """Put quantized expert tensors and the folded router into the NATIVE modules; returns a restore closure."""
    saved = []
    for L in ctx.layers:
        g = L.gate.weight
        saved.append((g, g.data))
        if L.idx in rw:
            g.data = rw[L.idx].to(g.dtype)
        ex = L.orig.experts
        if L.layout == "fused":
            gu, dn = ex.gate_up_proj, ex.down_proj
            tr = gu.shape[1] == L.H and gu.shape[2] != L.H
            saved += [(gu, gu.data), (dn, dn.data)]
            gu.data = L.Wgu_q.transpose(1, 2).contiguous() if tr else L.Wgu_q
            dn.data = L.Wd_q.transpose(1, 2).contiguous() if tr else L.Wd_q
        else:
            for i, e in enumerate(ex):
                for lin, w in ((e.gate_proj, L.Wgu_q[i, :L.I]), (e.up_proj, L.Wgu_q[i, L.I:]), (e.down_proj, L.Wd_q[i])):
                    saved.append((lin.weight, lin.weight.data)); lin.weight.data = w

    def restore():
        for p, d in reversed(saved):
            p.data = d
    return restore


def _timeit(fn, warm, reps):
    for _ in range(warm):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ts = []
        for _ in range(reps):
            s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
        return float(np.median(ts)), float(np.percentile(ts, 95))
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))


@torch.no_grad()
def r09(r):
    cfg = r.cfg
    ctx, sp = setup(r, quant=cfg.get("quant", "gptq"))
    routers, summ, same = _load_routers(r, ctx)
    rw = routers["swap"]
    model = ctx.model
    ids = sp["dev"]["ids"][: (4 if r.smoke else 32)]
    x = ids[: (2 if r.smoke else 8)].to(ctx.device)
    fp0 = float(sum(float(L.Wgu_q.double().sum() + L.Wd_q.double().abs().sum()) for L in ctx.layers))
    # REQ reference path (own forward, folded router in ctx.router_w)
    ctx.router_w = rw; ctx.mode = "student"
    ref = model(input_ids=x).logits.float()
    caps, _ = M.run(ctx, x.cpu(), "student", bs=8, capture=[L.idx for L in ctx.layers])
    # native kernel path: quantized tensors + folded router written into the native modules
    for L in ctx.layers:
        L._native_router = L.gate.weight.data
    restore = _swap_native_params(ctx, rw)
    try:
        ctx.mode = "native"; ctx.router_w = {}
        nat = model(input_ids=x).logits.float()
        agree, n = 0, 0
        for L in ctx.layers:
            h = caps[L.idx]["h"]
            g = L.gate(h)
            ni = g[2] if isinstance(g, tuple) and len(g) >= 3 else torch.topk(torch.softmax((g[0] if isinstance(g, tuple) else g).float(), -1), L.k, -1).indices
            _, _, ti, pr = L.route(h, rw.get(L.idx))
            sp_ = torch.sort(pr, -1, descending=True).values
            tie = (sp_[:, L.k - 1] - sp_[:, L.k]).abs() <= 1e-6
            same_r = (torch.sort(ni, -1).values == torch.sort(ti, -1).values).all(-1)
            agree += int((same_r | tie).sum()); n += len(h)
            assert ni.shape[-1] == L.k
        # latency: native kernel, original router vs folded router (same dequantized bf16 experts)
        prompts = ids.to(ctx.device)
        lat = {}
        for name, W in (("native_router", None), ("req_router", rw)):
            for L in ctx.layers:
                L.gate.weight.data = (W[L.idx] if W is not None else saved_router(L))
            pre = _timeit(lambda: model(input_ids=prompts, use_cache=False), 1 if r.smoke else 3, 2 if r.smoke else 5)
            gen = _timeit(lambda: M.greedy_generate(ctx, prompts[:, :64], 8 if r.smoke else 32, "native", bs=len(prompts)),
                          1 if r.smoke else 2, 1 if r.smoke else 3)
            lat[name] = {"prefill_ms_p50": pre[0], "prefill_ms_p95": pre[1], "gen_ms_p50": gen[0], "gen_ms_p95": gen[1]}
    finally:
        restore()
    fp1 = float(sum(float(L.Wgu_q.double().sum() + L.Wd_q.double().abs().sum()) for L in ctx.layers))
    rel = float((nat - ref).abs().max() / ref.abs().max())
    router_flops = sum(2 * L.E * L.H for L in ctx.layers)
    res = {"fold_logits_rel_err": rel, "fold_route_agree_excl_ties": agree / max(n, 1), "exact_k": True,
           "codes_unchanged": fp0 == fp1, "codes_match_r06": same, "code_sha256": r.qrep["code_sha256"],
           "bytes": r.qrep["bytes"], "router_bytes_delta": 0, "extra_experts": 0, "latency": lat,
           "router_flops_per_token": router_flops,
           "kernel_limitation": "no packed W3 GEMM kernel available offline: experts run as dequantized BF16 in the native "
                                "kernel; packed bytes are exact storage, latency is not a packed-kernel speed claim"}
    r.log({"phase": "summary", **res})
    r.save_json("r09_summary.json", res)


def saved_router(L):
    return L._native_router


# ------------------------------------------------------------------ R14 oracle ablations (CPU, from R03 traces)
def r14(r):
    cfg = r.cfg
    src = prev_dir(cfg, "r03_summary.json")
    ntok = 64 if r.smoke else cfg.get("tokens", 2048)
    files = sorted(f for f in os.listdir(src) if f.startswith("trace_") and f.endswith(".npz"))
    rows = []
    for fi, f in enumerate(files):
        z = np.load(os.path.join(src, f))
        k, m = int(z["k"]), int(z["m"])
        idx = np.random.default_rng(fi).permutation(len(z["c"]))[:ntok]
        G = torch.from_numpy(z["G"][idx]).double(); b = torch.from_numpy(z["b"][idx]).double()
        c = torch.from_numpy(z["c"][idx]).double(); a0 = torch.from_numpy(z["a0"][idx]).double()
        res = {}
        t = time.time(); cap = O.capacity(G, b, c, a0, k); res["t_exact_s"] = time.time() - t
        Dn, Dw, Ds = cap["D_native"], cap["D_weight"], cap["D_swap"]
        out = {"D_native": Dn, "D_weight": Dw, "D_swap_m": Ds}
        if m > k + 2:
            out["D_swap_k2"] = torch.minimum(O.best_over_sets(G[:, :k + 2, :k + 2], b[:, :k + 2], c, O.one_swap_sets(k, k + 2))[0], Dw)
        t = time.time()
        sets = O.all_subsets(k, m)
        out["D_full_pool"] = torch.minimum(O.best_over_sets(G, b, c, sets)[0], Ds)
        res["t_full_pool_s"] = time.time() - t; res["n_full_sets"] = int(sets.shape[0])
        t = time.time()
        Gi, bi = O._restrict(G, b, O.one_swap_sets(k, m))
        T, S_ = Gi.shape[:2]
        _, oa, _ = O.solve_simplex_qp(Gi.reshape(T * S_, k, k), bi.reshape(T * S_, k), c.repeat_interleave(S_), iters=30, refine_rounds=-1)
        out["D_swap_approx"] = oa.view(T, S_).min(-1).values
        res["t_approx_s"] = time.time() - t
        dn = float(Dn.sum())
        rec = {"file": f, "n": int(len(idx)), **{k_: float((Dn - v).sum() / dn) for k_, v in out.items() if k_ != "D_native"},
               "approx_gap_rel": float((out["D_swap_approx"] - Ds).clamp(min=0).sum() / dn),
               "nesting_ok": bool((out["D_full_pool"] <= Ds * (1 + 1e-9) + 1e-12).all() and (Ds <= Dw * (1 + 1e-9) + 1e-12).all()
                                  and ("D_swap_k2" not in out or ((Ds <= out["D_swap_k2"] * (1 + 1e-9) + 1e-12).all() and
                                                                 (out["D_swap_k2"] <= Dw * (1 + 1e-9) + 1e-12).all()))),
               "rand_swap_frac": float((Dn.numpy() - z["D_rand"][idx]).sum() / dn), **{k_: round(v, 3) if isinstance(v, float) else v for k_, v in res.items()}}
        rows.append(rec); r.log(rec)
        lmio.progress("r14_file", fi + 1, len(files))
    r.save_json("r14_summary.json", {"valid": bool(rows) and all(x["nesting_ok"] for x in rows), "n_files": len(rows)})


def r15(r):
    """Learnability/efficiency (Wave 2): frozen configs, one trace budget per shard (cfg n_train), all R05 arms."""
    r.cfg.setdefault("fixed_cfg", r.cfg.get("arm_cfg") or {})
    r05(r)


NODES = {"R07": r07, "R08": r08, "R09": r09, "R13": r08, "R14": r14, "R15": r15}
