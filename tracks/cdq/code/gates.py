"""CDQ gate evaluation (tracks/CONTRACT.md §4/§8):  python gates.py <NODE> <results_root>
Reads results_root/<job_id>/out/* for every shard of NODE, compares with state/PREREG.md (JSON block, never loosened),
writes state/evidence/<NODE>.json (+ state/selections.json when a selection is locked), prints ONE final JSON line.
Track root = $QTRI_TRACK_ROOT or dirname(dirname(abspath(__file__)))."""
import os
import re
import sys
import json
import glob
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TRACK_ROOT = os.environ.get("QTRI_TRACK_ROOT") or os.path.dirname(HERE)
STATE = os.path.join(TRACK_ROOT, "state")
GATE_NODES = {"CN", "CG_Q", "CG_L", "CG_ALL"}
PREREQ = {"CG_Q": ["CN", "E03_Q", "E06", "E07", "E08_Q", "E09_Q"], "CG_L": ["CN", "E03_L", "E06", "E07", "E08_L", "E09_L"],
          "CG_ALL": ["CG_Q", "CG_L"]}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def load_prereg():
    p = os.path.join(STATE, "PREREG.md")
    txt = open(p).read()
    m = re.search(r"```json\s*(\{.*?\})\s*```", txt, re.S)
    th = json.loads(m.group(1))
    return th, sha(p)


def jl(p):
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def shard_outputs(node, root, sel):
    import jobs as J
    outs, missing, refs, hashes = {}, [], [], {}
    for j in J.jobs(sel):
        if j["node"] != node:
            continue
        d = os.path.join(root, j["id"], "out")
        mp = os.path.join(d, "meta.json")
        if not os.path.exists(mp):
            missing.append(j["id"])
            continue
        meta = json.load(open(mp))
        if meta.get("status") != "DONE":
            missing.append(j["id"])
            continue
        outs[j["id"]] = d
        refs.append(mp)
        hashes[j["id"] + "/meta.json"] = sha(mp)
    return outs, missing, refs, hashes


def evidence(node, status, th_ver, hashes, refs, summary, cis, reason, extra=None):
    ev = {"track": "CDQ", "job_id": node, "candidate_version": "cdq-wave1-v1.3", "status": status,
          "threshold_version": th_ver, "input_hashes": hashes, "run_manifest_refs": refs, "metric_summary": summary,
          "confidence_intervals": cis, "decision_reason": reason, "reviewer": "gates.py (automated)",
          "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "code_commit": os.environ.get("QTRI_CODE_SHA", "")}
    if extra:
        ev.update(extra)
    return ev


# ------------------------------------------------------------------------------------------------ node evaluators
def g_e01(outs, th):
    d = list(outs.values())[0]
    r = json.load(open(os.path.join(d, "e01_checks.json")))
    bad = [c for c in r["checks"] if not c["pass"]]
    ok = r["all_pass"] and not bad
    return ("PASS" if ok else "FAIL"), {"n_checks": r["n_checks"], "failed": bad}, {}, \
        "all exact identities / pack / toy checks pass" if ok else f"{len(bad)} checks failed"


def g_e02(outs, th):
    t = th["E02"]
    d = list(outs.values())[0]
    s = json.load(open(os.path.join(d, "smoke.json")))
    c = s["checks"]
    crit = {"label_valid_frac": c["label_valid_frac"] >= t["min_label_valid_frac"],
            "teacher_rescore": c["teacher_rescore_max_abs_diff"] <= t["max_teacher_rescore_diff"],
            "dequant": c["dequant_logit_max_abs_diff"] <= t["max_dequant_margin_diff"],
            "roundtrip": bool(c["codes_roundtrip"]), "unique_ids": bool(c["unique_split_ids"]), "finite": bool(c["finite_losses"])}
    if "screen_gate_model" in t:  # v1.2: fit/dev teacher eligibility of the primary screen model (never mech/test)
        scr = s.get("teacher_screen", {}).get(t["screen_gate_model"])
        if not scr or "fit" not in scr:
            crit["teacher_screen_present"] = False
        else:
            crit["teacher_screen_fit_dev"] = all(v >= th["common"]["min_family_eligibility"]
                                                 for sp in ("fit", "dev") for v in scr[sp]["per_family"].values())
    ok = all(crit.values())
    summ = {"checks": c, "criteria": crit, "teacher_dev": {k: s["teacher_summary_dev"].get(k) for k in
                                                         ("eligibility_rel", "teacher_correct_pair_rate_relevant", "per_family")},
            "edge_sign_agreement_relevant": s.get("edge_sign_agreement_relevant"),
            "solver_smoke": s["cells"].get("gptq", {}).get("solver_smoke"), "teacher_screen": s.get("teacher_screen")}
    return ("PASS" if ok else "FAIL"), summ, {}, "all smoke criteria met" if ok else f"failed: {[k for k, v in crit.items() if not v]}"


def _load_edges(outs, split, cells=None):
    import pandas as pd
    dfs = {}
    for d in outs.values():
        for p in glob.glob(os.path.join(d, f"edges_*_{split}.parquet")):
            tag = os.path.basename(p)[len("edges_"):-len(f"_{split}.parquet")]
            if cells is None or tag in cells:
                dfs[tag] = pd.read_parquet(p)
    return dfs


def g_e03(outs, th, node):
    from cdq import metrics as M
    t, nb = th[node], th["common"]["n_boot"]
    teach = json.load(open(os.path.join(list(outs.values())[0], "teacher.json")))
    elig_bad = {s: {f: v["eligibility"] for f, v in teach[s]["per_family"].items() if not v["eligibility"] >= th["common"]["min_family_eligibility"]}
                for s in teach}
    mech = _load_edges(outs, t["primary_split"])
    dev = _load_edges(outs, t["replication_split"])
    cells = sorted(k for k in mech if not k.endswith("_null"))
    summ = {"teacher": teach, "cells": {}}
    for k in sorted(mech):
        s = M.summarize(mech[k])
        summ["cells"][k] = {x: s[x] for x in ("DNR_primary", "R_cov_primary", "pair_sign_retention", "margin_rmse",
                                              "contrast_dir_retention", "n_primary")}
        summ["cells"][k]["flip_predictor"] = M.flip_predictor(mech[k])
    n_prim = int(min((summ["cells"][k]["n_primary"] for k in cells), default=0))
    cis, hits = {}, []
    bits = sorted({k.split("_w")[-1] for k in cells})
    for b in bits:
        cb = [k for k in cells if k.endswith(f"_w{b}")]
        for i in range(len(cb)):
            for j in range(i + 1, len(cb)):
                a, c = cb[i], cb[j]
                r = M.paired_bootstrap(mech[a], mech[c], t["stat"], nb)
                rd = M.paired_bootstrap(dev[a], dev[c], t["stat"], 200) if a in dev and c in dev else {"est": float("nan")}
                key = f"{a}-vs-{c}"
                cis[key] = {"mech": r, "dev_est": rd["est"]}
                if (r["lo"] > 0 or r["hi"] < 0) and abs(r["est"]) >= t["min_abs_delta_R"] and (rd["est"] * r["est"] > 0):
                    hits.append(key)
        for k in cb:  # quantizer vs its matched-RMS random null (descriptive)
            if f"{k}_null" in mech:
                cis[f"{k}-vs-null"] = {"mech": M.paired_bootstrap(mech[k], mech[f"{k}_null"], t["stat"], nb)}
    summ["qualifying_pairs"] = hits
    if any(elig_bad.values()):
        return "FAIL", summ, cis, f"teacher eligibility < {th['common']['min_family_eligibility']} in {elig_bad}: revise generator on fit/dev, re-register"
    if n_prim < t["min_primary_edges"]:
        return "FAIL", summ, cis, f"too few primary mech edges ({n_prim})"
    if hits:
        return "PASS", summ, cis, f"conditional contrast spread beyond matched endpoint error: {hits}"
    return "FAIL", summ, cis, "no same-bit quantizer pair with |dR_cov|>=thr and CI excluding 0 replicated on dev (phenomenon absent -> stop CDQ per plan)"


def _arms(outs):
    recs = {}
    for d in outs.values():
        for r in jl(os.path.join(d, "arms.jsonl")):
            recs[r["arm"]] = dict(r, _dir=d)
    return recs


def g_e05(outs, th):
    from cdq import metrics as M
    t, nb = th["E05"], th["common"]["n_boot"]
    arms = _arms(outs)
    dev = _load_edges(outs, t["split"])
    if "pointwise" not in arms or "pointwise" not in dev:
        return "BLOCKED", {"arms": list(arms)}, {}, "pointwise arm missing", None
    pw = arms["pointwise"]
    summ, cis, viable = {}, {}, []
    for name, r in arms.items():
        summ[name] = {"lamD": r["spec"]["lamD"], "DNR": r["dev"]["DNR_primary"], "retention": r["dev"]["pair_sign_retention"],
                      "kl_text": r["text_dev"]["kl"], "ppl": r["text_dev"]["ppl"], "accepted": r["info"].get("accepted_moves"),
                      "grad_evals": r["info"].get("grad_evals"), "init_sha": r["info"].get("init_codes_sha")}
        if name == "pointwise" or r["spec"]["lamD"] <= 0:
            continue
        ci = M.paired_bootstrap(dev[name], dev["pointwise"], "DNR", nb)
        cr = M.paired_bootstrap(dev[name], dev["pointwise"], "retention", nb)
        cis[name] = {"dDNR": ci, "dRetention": cr}
        ok = ci["hi"] < t["dnr_ci_hi_lt"] and cr["est"] * 100 >= -t["max_retention_drop_pp"] and \
            r["text_dev"]["kl"] <= t["max_kl_ratio"] * pw["text_dev"]["kl"]
        summ[name]["viable"] = ok
        if ok:
            viable.append((cr["est"], -r["spec"]["lamD"], name))
    inits = {v["init_sha"] for v in summ.values()}
    summ["_same_init_codes"] = len(inits) == 1
    if not viable:
        return "FAIL", summ, cis, "no viable same-budget differential objective on dev", None
    best = max(viable)
    near = [v for v in viable if (best[0] - v[0]) * 100 <= t["tie_retention_pp"]]
    choice = max(near, key=lambda v: v[1])  # smallest lamD among ties
    lam = arms[choice[2]]["spec"]["lamD"]
    return "PASS", summ, cis, f"selected lambda_D={lam} ({choice[2]}) by dev retention gain among viable", {"E05.lambda_D": lam, "E05.objective": "v13"}


def g_e06(outs, th):
    from cdq import metrics as M
    t, nb = th["E06"], th["common"]["n_boot"]
    arms = _arms(outs)
    mech = _load_edges(outs, t["split"])
    need = ["true"] + t["gate_controls"]
    if any(a not in mech for a in need):
        return "BLOCKED", {"have": sorted(mech)}, {}, f"missing arms {[a for a in need if a not in mech]}", None
    cis, pv = {}, {}
    for a in sorted(mech):
        if a == "true":
            continue
        d = M.paired_bootstrap(mech["true"], mech[a], "DNR", nb)
        r = M.paired_bootstrap(mech["true"], mech[a], "retention", nb)
        cis[a] = {"dDNR_true_minus_ctrl": d, "dRetention": r}
        if a in t["gate_controls"]:
            pv[a] = d["p_two"]
    adj = M.holm(pv)
    crit = {a: bool(cis[a]["dDNR_true_minus_ctrl"]["est"] < 0 and adj[a] < t["holm_alpha"] and
                    cis[a]["dRetention"]["est"] * 100 >= -t["max_retention_drop_pp"]) for a in t["gate_controls"]}
    summ = {"holm_p": adj, "criteria": crit, "arms": {k: {"DNR": v["mech"]["DNR_primary"] if v.get("mech") else None,
                                                          "retention": v["mech"]["pair_sign_retention"] if v.get("mech") else None,
                                                          "init_sha": v["info"].get("init_codes_sha")} for k, v in arms.items()}}
    ok = all(crit.values())
    return ("PASS" if ok else "FAIL"), summ, cis, \
        "true pairs beat all gate placebos on mech DNR (Holm)" if ok else f"placebo not beaten: {[a for a, v in crit.items() if not v]}", None


def g_e07(outs, th):
    t = th["E07"]
    arms = _arms(outs)
    summ = {k: {"dev_objective": v.get("dev_objective"), "legal": v["info"].get("legal"), "roundtrip": v["info"].get("pack_roundtrip_ok"),
                "DNR_dev": (v.get("dev") or {}).get("DNR_primary"), "solver_s": v["info"].get("solver_s"),
                "grad_evals": v["info"].get("grad_evals")} for k, v in arms.items()}
    legal = all(s["legal"] and s["roundtrip"] for s in summ.values())
    inits = [v["dev_objective"] for k, v in summ.items() if k.startswith("gptq_init")]
    if not inits:
        return "BLOCKED", summ, {}, "GPTQ init reference missing", None
    ref = min(inits)
    cand = [(summ[f"{k}_ldsel"]["dev_objective"], k) for k in ("code", "scale", "both") if f"{k}_ldsel" in summ]
    viable = [(o, k) for o, k in cand if o is not None and o < ref]
    if not legal:
        return "FAIL", summ, {}, "illegal codes or pack roundtrip failure", None
    if not viable:
        return "FAIL", summ, {}, "no solver improves the dev objective over GPTQ init", None
    best = min(viable)
    pick = "code" if any(k == "code" and o <= best[0] * (1 + t["prefer_code_within_rel"]) for o, k in viable) else best[1]
    return "PASS", summ, {}, f"solver={pick} (dev objective {dict((k, o) for o, k in viable)} vs init {ref})", {"E07.solver": pick}


# ------------------------------------------------------------------------------------------------ Phase 2 evaluators
def _done(d):
    mp = os.path.join(d, "meta.json")
    return os.path.exists(mp) and json.load(open(mp)).get("status") == "DONE"


def _pe(d, arm, split):
    import pandas as pd
    p = os.path.join(d, f"edges_{arm}_{split}.parquet")
    return pd.read_parquet(p) if os.path.exists(p) else None


def g_e04(outs, th, node):
    import pandas as pd
    t = th[node]
    d = list(outs.values())[0]
    bp = pd.read_csv(os.path.join(d, "block_probe.csv"))
    summ = json.load(open(os.path.join(d, "e04_summary.json")))
    nul = bp[bp.kind == "matched_rms_code_null"]
    mech = bp[bp.split == "mech"]
    lo, hi = t["null_rms_ratio_range"]
    crit = {"legal": bool(summ["legal"]),
            "null_rms_matched": bool(len(nul) and nul.rms_ratio_median.between(lo, hi).all()),
            "restored_blocks": int((mech.kind == "block_restoration").sum()) >= t["min_restored_blocks"],
            "pair_shuffled_null": bool((mech.kind == "pair_shuffled_null").any()),
            "n_primary": int(mech[mech.kind == "reference"].n_primary.min()) >= t["min_primary_edges"],
            "finite": bool(np.isfinite(mech[["DNR", "R_cov", "retention", "margin_rmse"]].values.astype(float)).all())}
    from cdq import metrics as M
    ref = [k for k in mech.intervention if k.startswith("gptq_w") and "pairshuf" not in k][0]
    dref = _pe(d, ref, "mech")
    cis = {}
    for k in mech.intervention.unique():
        if k == ref or "pairshuf" in k:
            continue
        dk = _pe(d, k, "mech")
        if dk is not None:
            cis[f"{k}-minus-{ref}"] = {"dDNR": M.paired_bootstrap(dk, dref, "DNR", th["common"]["n_boot"]),
                                       "dR_cov": M.paired_bootstrap(dk, dref, "R_cov", th["common"]["n_boot"])}
    ok = all(crit.values())
    return ("PASS" if ok else "FAIL"), {"criteria": crit, "probe": bp.to_dict("records")}, cis, \
        "intervention protocol valid (diagnostic; direction may be negative)" if ok else f"invalid: {[k for k, v in crit.items() if not v]}"


def collect_e08(fam, root, sel, split):
    """seed -> (pointwise_df, cdq_df). Qwen seed 17 + code solver: reuse E05 (same solver, budget, init, data)."""
    import jobs as J
    pairs, src = {}, {}
    for j in J.jobs(sel):
        if j["node"] != f"E08_{fam}":
            continue
        d = os.path.join(root, j["id"], "out")
        sd = j["cfg"]["seed"]
        if _done(d):
            a, b = _pe(d, f"pointwise_s{sd}", split), _pe(d, f"cdq_s{sd}", split)
            if a is not None and b is not None:
                pairs[sd], src[sd] = (a, b), j["id"]
    if fam == "Q" and 17 not in pairs and sel.get("E07.solver") == "code" and sel.get("E05.lambda_D") is not None:
        lam = sel["E05.lambda_D"]
        cand = [(k, a) for k, a in J.E05_ARMS.items() if a["lamD"] == lam]
        dp, dc = os.path.join(root, "cdq-e05v2-pw", "out"), os.path.join(root, f"cdq-e05v2-{cand[0][0]}", "out") if cand else ""
        if cand and _done(dp) and _done(dc):
            a, b = _pe(dp, "pointwise", split), _pe(dc, cand[0][1]["name"], split)
            if a is not None and b is not None:
                pairs[17], src[17] = (a, b), f"reuse:cdq-e05v2-pw+cdq-e05v2-{cand[0][0]}"
    return pairs, src


def _pool(pairs):
    import pandas as pd
    A = pd.concat([a.assign(world_id=f"s{sd}|" + a.world_id) for sd, (a, b) in pairs.items()])
    B = pd.concat([b.assign(world_id=f"s{sd}|" + b.world_id) for sd, (a, b) in pairs.items()])
    return A, B


def g_e08(node, root, th, sel):
    from cdq import metrics as M
    fam = node[-1]
    t, nb = th[node], th["common"]["n_boot"]
    pairs, src = collect_e08(fam, root, sel, t["split"])
    missing = [sd for sd in t["seeds"] if sd not in pairs]
    if missing:
        return "BLOCKED", {"sources": src}, {}, f"missing seeds {missing}"
    per, dirs = {}, []
    for sd, (pw, cq) in sorted(pairs.items()):
        a, b = M.summarize(pw), M.summarize(cq)
        per[sd] = {"DNR_pw": a["DNR_primary"], "DNR_cdq": b["DNR_primary"], "ret_pw": a["pair_sign_retention"],
                   "ret_cdq": b["pair_sign_retention"], "n_primary": a["n_primary"]}
        dirs.append(b["DNR_primary"] < a["DNR_primary"] and b["pair_sign_retention"] >= a["pair_sign_retention"])
    A, B = _pool(pairs)
    sa, sb = M.summarize(A), M.summarize(B)
    cis = {"pooled_dDNR": M.paired_bootstrap(B, A, "DNR", nb), "pooled_dRetention": M.paired_bootstrap(B, A, "retention", nb),
           "pooled_dCorrectPair": M.paired_bootstrap(B, A, "correct_pair_rel", nb)}
    targets = {"rel_dnr_reduction": 1 - sb["DNR_primary"] / max(sa["DNR_primary"], 1e-12),
               "retention_gain_pp": 100 * cis["pooled_dRetention"]["est"], "retention_ci_lo_pp": 100 * cis["pooled_dRetention"]["lo"]}
    cg = th["CG"]
    targets["targets_met"] = bool(targets["rel_dnr_reduction"] >= cg["min_rel_dnr_reduction"] and
                                  targets["retention_gain_pp"] >= cg["min_retention_gain_pp"] and targets["retention_ci_lo_pp"] > 0)
    summ = {"per_seed": per, "sources": src, "pooled": {"pw": {k: sa[k] for k in ("DNR_primary", "pair_sign_retention", "per_family")},
                                                        "cdq": {k: sb[k] for k in ("DNR_primary", "pair_sign_retention", "per_family")}},
            "targets": targets}
    ok = all(dirs) and cis["pooled_dDNR"]["hi"] < t["pooled_dnr_ci_hi_lt"]
    return ("PASS" if ok else "FAIL"), summ, cis, \
        f"all seeds favorable={all(dirs)}; pooled dDNR CI={cis['pooled_dDNR']['lo']:.4g}..{cis['pooled_dDNR']['hi']:.4g}"


def _item_ci(da, db, n_boot=2000, seed=0):
    """Paired bootstrap over items, per task resampled independently; returns macro diff (a-b) CI in pp."""
    rng = np.random.default_rng(seed)
    j = da.merge(db, on=["task", "item"], suffixes=("_a", "_b"))
    tasks = sorted(j.task.unique())
    diffs = np.zeros(n_boot)
    est = 0.0
    for tk in tasks:
        d = (j[j.task == tk].correct_a - j[j.task == tk].correct_b).values.astype(float)
        est += d.mean() / len(tasks)
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        diffs += d[idx].mean(1) / len(tasks)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"est_pp": 100 * est, "lo_pp": 100 * lo, "hi_pp": 100 * hi}


def g_e09(outs, th, node):
    import pandas as pd
    t = th[node]
    arms = _arms(outs)
    need = ["finalist"] + t["baselines"]
    if any(a not in arms or "external" not in arms[a] for a in need):
        return "BLOCKED", {"have": list(arms)}, {}, "missing E09 arms"
    f = arms["finalist"]
    summ, cis, crit = {"arms": {k: {"external": v["external"], "bytes": v["info"]["bytes"]} for k, v in arms.items()}}, {}, {}
    tasks = [k for k in f["external"] if k not in ("wikitext_val", "macro")]
    for b in t["baselines"]:
        bb = arms[b]
        ppl_rel = f["external"]["wikitext_val"]["ppl"] / bb["external"]["wikitext_val"]["ppl"] - 1
        macro_drop = 100 * (bb["external"]["macro"] - f["external"]["macro"])
        worst = max(100 * (bb["external"][k] - f["external"][k]) for k in tasks)
        same_bytes = f["info"]["bytes"]["quant_payload_bytes"] == bb["info"]["bytes"]["quant_payload_bytes"] and \
            f["info"]["pack_roundtrip_ok"] and bb["info"]["pack_roundtrip_ok"]
        crit[b] = {"ppl_rel": ppl_rel, "macro_drop_pp": macro_drop, "worst_task_drop_pp": worst, "same_bytes": same_bytes,
                   "ok": bool(ppl_rel <= t["max_ppl_rel_degradation"] and macro_drop <= t["max_macro_drop_pp"] and
                              worst <= t["max_worst_task_drop_pp"] and same_bytes)}
        pa, pb = os.path.join(f["_dir"], "tasks_finalist.parquet"), os.path.join(bb["_dir"], f"tasks_{b}.parquet")
        if os.path.exists(pa) and os.path.exists(pb):
            cis[f"macro_finalist_minus_{b}"] = _item_ci(pd.read_parquet(pa), pd.read_parquet(pb))
    summ["criteria"] = crit
    ok = all(v["ok"] for v in crit.values())
    return ("PASS" if ok else "FAIL"), summ, cis, "generic dev non-inferiority met vs all baselines" if ok else \
        f"non-inferiority failed vs {[b for b, v in crit.items() if not v['ok']]}"


def _pair_dev(outs, tag_pairs, nb, split="dev"):
    from cdq import metrics as M
    out = {}
    for name, (a, b) in tag_pairs.items():
        da = db = None
        for d in outs.values():
            da = _pe(d, a, split) if da is None else da
            db = _pe(d, b, split) if db is None else db
        if da is None or db is None:
            out[name] = None
            continue
        out[name] = {"dDNR": M.paired_bootstrap(da, db, "DNR", nb), "dRetention": M.paired_bootstrap(da, db, "retention", nb)}
    return out


def g_wave2(node, outs, th):
    base = node.split("_")[0]
    t, nb = th[base], th["common"]["n_boot"]
    arms = _arms(outs)
    valid = all(v["info"].get("legal") and v["info"].get("pack_roundtrip_ok") for v in arms.values())
    if base == "E12":
        cis = _pair_dev(outs, {f"w{b}": (f"cdq_w{b}", f"pointwise_w{b}") for b in t["bits"]}, nb, t["split"])
        rel = [k for k, v in cis.items() if v and v["dDNR"]["hi"] < t["release_dnr_ci_hi_lt"]
               and v["dRetention"]["est"] * 100 >= -t["max_retention_drop_pp"]]
        ok = valid and all(cis.values())
        return ("PASS" if ok else "FAIL"), {"release_settings": rel}, cis, f"valid pilot; released settings {rel}", \
            ({f"{node}.release_bits": [int(r[1:]) for r in rel]} if ok else None)
    if base == "E14":
        have = set(arms)
        miss = [a for a in t["required_arms"] if a not in have]
        cis = _pair_dev(outs, {a: (a, "combined") for a in t["required_arms"] if a != "combined"}, nb, t["split"])
        ok = valid and not miss
        return ("PASS" if ok else "FAIL"), {"missing": miss}, cis, "factorial valid (diagnostic)" if ok else f"missing {miss}", None
    if base == "E15":
        cis = _pair_dev(outs, {f"n{n}": (f"cdq_n{n}", f"pointwise_n{n}") for n in t["sizes"]}, nb, t["split"])
        ok = valid and all(cis.values())
        return ("PASS" if ok else "FAIL"), {}, cis, "calibration-size curve valid" if ok else "missing sizes", None
    return "BLOCKED", {}, {}, f"no evaluator for {node}", None


def g_gate(node, th, root=None, sel=None):
    ev = {}
    for p in PREREQ.get(node, []):
        f = os.path.join(STATE, "evidence", f"{p}.json")
        ev[p] = json.load(open(f)).get("status") if os.path.exists(f) else "MISSING"
    extra = {}
    if node in ("CG_Q", "CG_L"):
        fam = node[-1]
        e8 = os.path.join(STATE, "evidence", f"E08_{fam}.json")
        e9 = os.path.join(STATE, "evidence", f"E09_{fam}.json")
        tg = json.load(open(e8))["metric_summary"].get("targets", {}) if os.path.exists(e8) else {}
        c9 = json.load(open(e9))["metric_summary"].get("criteria", {}) if os.path.exists(e9) else {}
        extra = {"E08_targets": tg, "E09_criteria": c9,
                 "proposed": "PASS" if (all(v == "PASS" for v in ev.values()) and tg.get("targets_met")) else
                 ("BLOCKED" if any(v in ("MISSING", "BLOCKED") for v in ev.values()) else "FAIL")}
    if node == "CG_ALL" and root:
        from cdq import metrics as M
        import pandas as pd
        pq, _ = collect_e08("Q", root, sel or {}, "mech")
        pl, _ = collect_e08("L", root, sel or {}, "mech")
        if pq and pl:
            AQ, BQ = _pool(pq)
            AL, BL = _pool(pl)
            A, B = pd.concat([AQ, AL]), pd.concat([BQ, BL])
            t = th["CG_ALL"]
            d = M.paired_bootstrap(B, A, "DNR", th["common"]["n_boot"])
            r = M.paired_bootstrap(B, A, "retention", th["common"]["n_boot"])
            pooled_ok = d["hi"] < t["pooled_dnr_ci_hi_lt"] and r["lo"] > t["pooled_retention_ci_lo_gt"]
            extra = {"pooled_dDNR": d, "pooled_dRetention": r, "pooled_ok": bool(pooled_ok),
                     "proposed": "PASS" if pooled_ok and all(v == "PASS" for v in ev.values()) else "FAIL"}
        else:
            extra = {"proposed": "BLOCKED", "reason": "E08 outputs missing for a family"}
    if node == "CN":
        f = os.path.join(STATE, "novelty", "CN_AUDIT.md")
        extra = {"audit_file": f if os.path.exists(f) else None, "audit_sha": sha(f) if os.path.exists(f) else None}
    return ev, extra


def main(argv):
    node, root = argv[1], argv[2] if len(argv) > 2 else os.path.join(TRACK_ROOT, "results")
    th, prereg_sha = load_prereg()
    ver = th["threshold_version"]
    sel_path = os.path.join(STATE, "selections.json")
    sel = json.load(open(sel_path)) if os.path.exists(sel_path) else {}
    os.makedirs(os.path.join(STATE, "evidence"), exist_ok=True)
    new_sel = None
    if node in GATE_NODES:
        ev_status, extra = g_gate(node, th, root, sel)
        status = "NEEDS_REVIEW"
        auto = extra.get("proposed") or ("BLOCKED" if any(v in ("MISSING", "FAIL", "BLOCKED") for v in ev_status.values()) else "PASS")
        record = evidence(node, auto,
                          ver, {"PREREG.md": prereg_sha}, [], {"prerequisite_status": ev_status, **extra}, {},
                          "gate node: orchestrator review required; status field = automated prerequisite roll-up",
                          {"review_required": True})
    else:
        outs, missing, refs, hashes = shard_outputs(node, root, sel)
        hashes["PREREG.md"] = prereg_sha
        if missing or (not outs and node not in ("E08_Q",)):
            status, summ, cis, reason = "BLOCKED", {"missing_shards": missing}, {}, f"missing/undone shards: {missing}"
        else:
            try:
                if node == "E01":
                    status, summ, cis, reason = g_e01(outs, th)
                elif node == "E02":
                    status, summ, cis, reason = g_e02(outs, th)
                elif node in ("E03_Q", "E03_L"):
                    status, summ, cis, reason = g_e03(outs, th, node)
                elif node == "E05":
                    status, summ, cis, reason, new_sel = g_e05(outs, th)
                elif node == "E06":
                    status, summ, cis, reason, new_sel = g_e06(outs, th)
                elif node == "E07":
                    status, summ, cis, reason, new_sel = g_e07(outs, th)
                elif node in ("E04_Q", "E04_L"):
                    status, summ, cis, reason = g_e04(outs, th, node)
                elif node in ("E08_Q", "E08_L"):
                    status, summ, cis, reason = g_e08(node, root, th, sel)
                elif node in ("E09_Q", "E09_L"):
                    status, summ, cis, reason = g_e09(outs, th, node)
                elif node.split("_")[0] in ("E12", "E14", "E15"):
                    status, summ, cis, reason, new_sel = g_wave2(node, outs, th)
                else:
                    status, summ, cis, reason = "BLOCKED", {}, {}, f"no gate evaluator for {node}"
            except Exception as e:  # noqa: BLE001  evaluator crash = infrastructure, not science
                import traceback
                traceback.print_exc()
                status, summ, cis, reason = "BLOCKED", {}, {}, f"gate evaluator error: {e!r}"[:400]
        record = evidence(node, status, ver, hashes, refs, summ, cis, reason)
    if new_sel and status == "PASS":
        sel.update(new_sel)
        tmp = sel_path + ".tmp"
        json.dump(sel, open(tmp, "w"), indent=1)
        os.replace(tmp, sel_path)
    p = os.path.join(STATE, "evidence", f"{node}.json")
    json.dump(record, open(p + ".tmp", "w"), indent=1, default=str)
    os.replace(p + ".tmp", p)
    print(json.dumps({"node": node, "status": status, "evidence": record, "selections": new_sel or {}}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
