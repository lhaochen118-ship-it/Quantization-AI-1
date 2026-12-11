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
    ev = {"track": "CDQ", "job_id": node, "candidate_version": "cdq-wave1-v1", "status": status,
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
    ok = all(crit.values())
    summ = {"checks": c, "criteria": crit, "teacher_dev": {k: s["teacher_summary_dev"].get(k) for k in
                                                         ("eligibility_rel", "teacher_correct_pair_rate_relevant", "per_family")},
            "edge_sign_agreement_relevant": s.get("edge_sign_agreement_relevant"),
            "solver_smoke": s["cells"].get("gptq", {}).get("solver_smoke")}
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
    return "PASS", summ, cis, f"selected lambda_D={lam} ({choice[2]}) by dev retention gain among viable", {"E05.lambda_D": lam}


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


def g_gate(node, th):
    ev = {}
    for p in PREREQ.get(node, []):
        f = os.path.join(STATE, "evidence", f"{p}.json")
        ev[p] = json.load(open(f)).get("status") if os.path.exists(f) else "MISSING"
    extra = {}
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
        ev_status, extra = g_gate(node, th)
        status = "NEEDS_REVIEW"
        record = evidence(node, "BLOCKED" if any(v in ("MISSING", "FAIL", "BLOCKED") for v in ev_status.values()) else "PASS",
                          ver, {"PREREG.md": prereg_sha}, [], {"prerequisite_status": ev_status, **extra}, {},
                          "gate node: orchestrator review required; status field = automated prerequisite roll-up",
                          {"review_required": True})
    else:
        outs, missing, refs, hashes = shard_outputs(node, root, sel)
        hashes["PREREG.md"] = prereg_sha
        if missing or not outs:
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
                else:
                    status, summ, cis, reason = "BLOCKED", {}, {}, f"no gate evaluator for {node} yet (Phase 2)"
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
