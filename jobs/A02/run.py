"""W2-01 A02 — SOQ bounded symmetry-orbit search (gate A2). Frozen design: jobs/A02/PREREG_A02.md (A02-PREREG-1.0)."""
import csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import torch
from qv02 import lm, soq
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file

SMOKE = os.environ.get("QV02_SMOKE") == "1"   # CPU code-path test only; never evidence
MODEL = "Qwen__Qwen2.5-0.5B"
BITS, GROUP = 4, (32 if SMOKE else 128)
SEEDS = [0] if SMOKE else [0, 1, 2]
NCAL, NVAL, SEQ = (4, 2, 256) if SMOKE else (128, 32, 2048)
K_FFN, K_RES, R_RAND = (4, 8, 2) if SMOKE else (256, 2048, 8)
PREREG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PREREG_A02.md")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def arms_for_seed(model, Hc, s):
    L = len(model.model.layers)
    d, h = model.config.hidden_size, model.config.intermediate_size
    gen = torch.Generator().manual_seed(1000 + s)
    ident_res, ident_ffn = torch.arange(d), [torch.arange(h) for _ in range(L)]
    arms, cost = {"A0": (ident_res, ident_ffn)}, {"A0": 0.0}
    for r in range(R_RAND):
        arms[f"A1r{r}"] = (torch.randperm(d, generator=gen), [torch.randperm(h, generator=gen) for _ in range(L)])
    # A2 second-moment sort
    dres = sum(torch.diag(Hc[li]["attn_in"]) + torch.diag(Hc[li]["mlp_in"]) for li in range(L))
    a2_res = torch.argsort(dres, descending=True)
    a2_ffn = [torch.argsort(torch.diag(Hc[li]["down_in"]), descending=True) for li in range(L)]
    arms["A2"], cost["A2"] = (a2_res, a2_ffn), 0.0
    # A3 InvarExplore-style (ffn only, from identity)
    t0, acc3 = time.time(), 0
    a3_ffn = []
    for li in range(L):
        st = soq.GroupState([model.model.layers[li].mlp.down_proj.weight.data], [Hc[li]["down_in"]], torch.arange(h), BITS, GROUP)
        acc3 += soq.reshuffle_search(st, K_FFN, gen)
        a3_ffn.append(st.P.cpu())
        del st
    arms["A3"], cost["A3"] = (ident_res, a3_ffn), time.time() - t0
    # A4 SOQ: residual (all q,k,v,gate,up consumers) then per-layer ffn, both from A2
    t0 = time.time()
    Ws, Hs_ = [], []
    for li, layer in enumerate(model.model.layers):
        for p in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            Ws.append(lm._get(layer, p).weight.data); Hs_.append(Hc[li]["attn_in"])
        for p in ("mlp.gate_proj", "mlp.up_proj"):
            Ws.append(lm._get(layer, p).weight.data); Hs_.append(Hc[li]["mlp_in"])
    st = soq.GroupState(Ws, Hs_, a2_res, BITS, GROUP)
    J0 = st.J
    acc_res = soq.structured_search(st, K_RES, gen)
    a4_res, Jres = st.P.cpu(), (J0, st.J)
    del st
    t_res = time.time() - t0
    a4_ffn, acc_ffn = [], 0
    for li in range(L):
        st = soq.GroupState([model.model.layers[li].mlp.down_proj.weight.data], [Hc[li]["down_in"]], a2_ffn[li], BITS, GROUP)
        acc_ffn += soq.structured_search(st, K_FFN, gen)
        a4_ffn.append(st.P.cpu())
        del st
    arms["A4"], cost["A4"] = (a4_res, a4_ffn), time.time() - t0
    arms["A4f"], cost["A4f"] = (ident_res, a4_ffn), time.time() - t0 - t_res
    info = {"accepted": {"A3": acc3, "A4_res": acc_res, "A4_ffn": acc_ffn}, "A4_res_J_before_after": Jres, "search_seconds": cost}
    return arms, info


def evaluate(model, arms, Hc, Hv, which):
    """Per-linear held-out relative error for each (arm, quantizer)."""
    cons = soq.consumers(model, Hc)
    res, keepW = {}, {}
    for arm, (pres, pffn) in arms.items():
        for q in which(arm):
            errs = []
            for name, W, (li, hk), kind in cons:
                P = pres if kind == "res" else (pffn[li] if kind == "ffn" else None)
                W = W.float()
                Hcal = Hc[li][hk].to(W.device)
                Pd = P.to(W.device) if P is not None else None
                Wq = soq.quant_perm(W, Hcal, Pd, q, BITS, GROUP)
                errs.append(soq.rel_err(W, Wq, Hv[li][hk].to(W.device)))
                if (arm, q) in KEEP:
                    keepW.setdefault((arm, q), {})[name] = Wq.cpu()
            res[(arm, q)] = errs
    return res, keepW


KEEP = {("A0", "gptq"), ("A2", "gptq"), ("A4", "gptq")}


def boot_delta(e_arm, e_ctl, B=10000, seed=0):
    """e_*: list over seeds of per-linear error arrays. Δ = 1 - Σ arm / Σ ctl; bootstrap linears within each seed."""
    rng = np.random.default_rng(seed)
    pt = 1 - sum(a.sum() for a in e_arm) / sum(c.sum() for c in e_ctl)
    bs = np.empty(B)
    for b in range(B):
        na = nc = 0.0
        for a, c in zip(e_arm, e_ctl):
            idx = rng.integers(0, len(a), len(a))
            na += a[idx].sum(); nc += c[idx].sum()
        bs[b] = 1 - na / nc
    per_seed = [float(1 - a.sum() / c.sum()) for a, c in zip(e_arm, e_ctl)]
    return {"delta": float(pt), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "per_seed": per_seed}


def main():
    d = run_dir("A02_SMOKE" if SMOKE else "A02")
    cfg = {"prereg": "A02-PREREG-1.0", "prereg_sha256": sha256_file(PREREG), "model": MODEL, "bits": BITS, "group": GROUP,
           "seeds": SEEDS, "ncal": NCAL, "nval": NVAL, "seqlen": SEQ, "K_ffn": K_FFN, "K_res": K_RES, "R_rand": R_RAND}
    path = lm.find_dir(MODEL)
    write_manifest(d, "A02", ["A01", "Z03", "Z04"], cfg, {"model_path": path})
    lm.set_deterministic(0)
    model, tok = lm.load_model(path)
    val, _ = lm.c4_val_tokens(tok, nwin=NVAL, seqlen=SEQ)
    val = val.view(NVAL, SEQ)
    t0 = time.time()
    Hv = lm_h = soq.collect_hessians(model, val)
    log("val hessians", round(time.time() - t0))
    rows, allres, infos, keep0 = [], {}, {}, None
    for s in SEEDS:
        calib, _ = lm.c4_calibration(tok, n=NCAL, seqlen=SEQ, seed=s)
        Hc = soq.collect_hessians(model, calib)
        arms, info = arms_for_seed(model, Hc, s)
        infos[s] = info
        log("seed", s, "search", json.dumps(info["search_seconds"]))

        def which(arm):
            q = ["rtn", "gptq"]
            if arm in ("A0", "A4", "A2"):
                q.append("ao")
            if arm == "A0":
                q.append("aog")
            return q
        res, keepW = evaluate(model, arms, Hc, Hv, which)
        if s == SEEDS[0]:
            keep0 = keepW
            # bytes check + group-axis ablation (TC-A02-03/05) on seed 0
            bytes_ok, ablation = True, {}
            for li in (0, len(model.model.layers) - 1):
                layer = model.model.layers[li]
                for nm, kind in (("self_attn.q_proj", "res"), ("mlp.down_proj", "ffn")):
                    W = lm._get(layer, nm).weight.data.float()
                    sizes = set()
                    for arm, (pres, pffn) in arms.items():
                        P = pres if kind == "res" else pffn[li]
                        p = lm.pack_layer(*lm.rtn(W[:, P.to(W.device)], BITS, GROUP), BITS)
                        sizes.add(sum(v.numel() * v.element_size() for v in p.values()))
                    bytes_ok &= len(sizes) == 1
                Wg = layer.mlp.gate_proj.weight.data.float()
                Pf = arms["A4"][1][li].to(Wg.device)
                e0 = float(((Wg - lm.dequant_groups(*lm.rtn(Wg, BITS, GROUP), GROUP)) ** 2).sum())
                e1 = float(((Wg[Pf] - lm.dequant_groups(*lm.rtn(Wg[Pf], BITS, GROUP), GROUP)) ** 2).sum())
                ablation[li] = abs(e1 - e0) / e0
        for (arm, q), errs in res.items():
            allres.setdefault((arm, q), []).append(np.array(errs))
            rows.append({"seed": s, "arm": arm, "quantizer": q, "S_heldout": float(np.sum(errs)),
                         "search_seconds": info["search_seconds"].get(arm.split("r")[0] if arm.startswith("A1") else arm, 0.0)})
        log("seed", s, {f"{a}/{q}": round(float(np.sum(e)), 5) for (a, q), e in res.items() if not a.startswith("A1")})
        del Hc
    with open(os.path.join(d, "per_seed_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    np.savez_compressed(os.path.join(d, "per_linear_heldout_errors.npz"),
                        **{f"{a}__{q}__s{i}": e for (a, q), es in allres.items() for i, e in enumerate(es)})
    # best-of-R random control per seed and quantizer (chosen on held-out: conservative)
    def best_random(q):
        out = []
        for i in range(len(SEEDS)):
            cand = [allres[(f"A1r{r}", q)][i] for r in range(R_RAND)]
            out.append(min(cand, key=lambda e: e.sum()))
        return out
    cmp = {}
    for q in ("rtn", "gptq"):
        for ctl in ("A0", "A1best", "A2", "A3"):
            ectl = best_random(q) if ctl == "A1best" else allres[(ctl, q)]
            cmp[f"A4_vs_{ctl}_{q}"] = boot_delta(allres[("A4", q)], ectl)
        cmp[f"A4f_vs_A3_{q}"] = boot_delta(allres[("A4f", q)], allres[("A3", q)])
        cmp[f"A2_vs_A0_{q}"] = boot_delta(allres[("A2", q)], allres[("A0", q)])
    cmp["A4ao_vs_A0ao"] = boot_delta(allres[("A4", "ao")], allres[("A0", "ao")])
    cmp["A0aog_vs_A0ao_descriptive"] = boot_delta(allres[("A0", "aog")], allres[("A0", "ao")])
    log(json.dumps({k: (round(v["delta"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in cmp.items()}))
    # descriptive perplexity (seed 0, non-sequential GPTQ weights)
    ppl = {}
    if not SMOKE:
        wt, _ = lm.wikitext_tokens(tok)
        ppl["fp32"] = lm.perplexity(model, wt)
        orig = {n: p.data.clone() for n, p in model.named_parameters()}
        for (arm, q), Ws in keep0.items():
            for name, Wq in Ws.items():
                li, rest = name.split(".", 1)
                lm._get(model.model.layers[int(li)], rest).weight.data = Wq.to(lm.DEVICE)
            ppl[f"{arm}_{q}"] = lm.perplexity(model, wt)
            for n, p in model.named_parameters():
                p.data = orig[n].clone()
        log("ppl", ppl)

    def ok(k):
        v = cmp[k]
        return v["delta"] > 0 and v["ci95"][0] > 0 and all(x > 0 for x in v["per_seed"])
    max_search = max(i["search_seconds"]["A4"] for i in infos.values())
    crit = [
        {"id": "PR-1/TC-A02-01..04", "desc": "Under RTN and GPTQ: A4 beats A0, best-of-8 random, A2 (second-moment sort) and A3 (InvarExplore-style), Δ>0, CI low>0, every seed Δ>0",
         "passed": all(ok(f"A4_vs_{c}_{q}") for q in ("rtn", "gptq") for c in ("A0", "A1best", "A2", "A3"))},
        {"id": "PR-2", "desc": "On top of GPTQ act-order (static groups): A4 beats A0, Δ>0, CI low>0 (kill criterion c)", "passed": ok("A4ao_vs_A0ao")},
        {"id": "PR-3", "desc": "Bytes identical across arms (packed size check, first/last layer, q_proj & down_proj)", "passed": bool(bytes_ok)},
        {"id": "PR-4", "desc": "Bounded search: A4 wall time <= 900 s per seed", "passed": max_search <= 900},
        {"id": "PR-5/TC-A02-05", "desc": "Group-axis ablation: A4's Π_ffn on gate rows (unaffected axis) changes RTN error < 1e-6 rel",
         "passed": all(v < 1e-6 for v in ablation.values())},
    ]
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    meas = {"comparisons": cmp, "search": {str(k): v for k, v in infos.items()}, "group_axis_ablation": ablation,
            "ppl_descriptive_seed0": ppl, "S_means": {f"{a}/{q}": float(np.mean([e.sum() for e in es])) for (a, q), es in allres.items()}}
    json.dump(meas, open(os.path.join(d, "orbit_search_manifest.json"), "w"), indent=1, default=str)
    write_gate(d, "A02", "A2 — orbit mechanism", status, crit, meas,
               "Preregistered A02-PREREG-1.0. Held-out metric = sum over 168 linears of relative output error on C4-val "
               "activations of the FP model. Kill criterion (d) (on top of QuaRot/SpinQuant) not tested here (declared gap).",
               ["per_seed_metrics.csv", "orbit_search_manifest.json", "per_linear_heldout_errors.npz"])
    with open(os.path.join(d, "A02_GATE.md"), "w") as f:
        f.write(f"# A02 gate A2 — {status}{' (SMOKE — NOT EVIDENCE)' if SMOKE else ''}\n\n")
        for c in crit:
            f.write(f"- {c['id']}: {'PASS' if c['passed'] else 'FAIL'} — {c['desc']}\n")
        f.write("\n| comparison | Δ | 95% CI | per seed |\n|---|---|---|---|\n")
        for k, v in cmp.items():
            f.write(f"| {k} | {v['delta']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {', '.join(f'{x:+.4f}' for x in v['per_seed'])} |\n")
        f.write(f"\nDescriptive ppl (seed 0): {json.dumps(ppl)}\n\nSearch: {json.dumps({str(k): v for k, v in infos.items()}, default=str)}\n")
    log("GATE", status)


if __name__ == "__main__":
    main()
