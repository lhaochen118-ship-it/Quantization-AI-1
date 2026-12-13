"""FQGQ gates: python gates.py <NODE> <results_root>  -> last stdout line = JSON {node,status,evidence,selections}.
Thresholds are exactly those of state/PREREG.md (threshold_version fqgq-prereg-v1); never loosened here.
Also writes state/evidence/<NODE>.json and <results_root>/<job_id>/out/gate_evidence.json."""
import glob
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

THRESHOLD_VERSION = "fqgq-prereg-v1"
TH = {
    "B-G2": {"spearman_min": 0.80, "kappa_local_max": 0.5, "local_frac_min": 0.5, "coverage_min": 0.95,
             "win_lcb_frac_min": 0.80, "win_mean_gain_min": 0.05, "boot_n": 10000, "boot_seed": 12345,
             "inv_resid_max": 1e-8, "inv_cond_max": 1e3},
    "B-G3": {"gain_min": 0.05, "blocks_min": 3, "ppl_ratio_max": 1.01, "time_ratio_max": 1.5},
}
GATE_OF = {"B0-01": "B-G0", "B0-02": "B-G1", "B1-01": "B-G2", "B2-01": "B-G3"}


def track_root():
    return os.environ.get("QTRI_TRACK_ROOT") or os.path.dirname(HERE)


def shards(node, root):
    out = []
    for m in sorted(glob.glob(os.path.join(root, "*", "out", "meta.json"))):
        try:
            meta = json.load(open(m))
        except (OSError, ValueError):
            continue
        if meta.get("node") == node and meta.get("status") == "DONE":
            out.append((os.path.dirname(m), meta))
    return out


def jl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def boot_lcb(x, n, seed, alpha=0.05):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = x[idx].mean(1)
    return float(np.quantile(means, alpha))


# --------------------------------------------------------------------------------------------- B0-01 / B0-02
def g_b0_01(dirs):
    v = json.load(open(os.path.join(dirs[0], "verdict.json")))
    ok = v["verdict"] in ("GO", "NARROWED-GO")
    return ("PASS" if ok else "FAIL"), {"verdict": v["verdict"], "audit_sha256": v["audit_sha256"],
                                        "coordinator_review_requested": True,
                                        "rationale": "Generic pieces (pull-back/KL-Hessian metric = YAQA/OAC/GuidedQuant, "
                                                     "Fisher-low-direction steering = RSAVQ, input-nullspace = Q2N, "
                                                     "lattice/Babai, Hadamard, Fisher allocation) excluded; remaining gap "
                                                     "= finite-radius curvature control inside integer code selection + "
                                                     "value beyond a Kronecker (YAQA-style) metric."}


def g_b0_02(dirs):
    s = json.load(open(os.path.join(dirs[0], "spec_check.json")))
    spec = open(os.path.join(dirs[0], "SPEC.md")).read()
    req = ["R_xᵀ R_x = F_x", "A1", "A2", "T_ρ", "(L/2)||δ||²", "Nyström", "Hutchinson", "not** basis-invariant",
           "global or worst-case guarantee", "Complexity"]  # v1 checker; v0 looked for literal "no global" (string bug, see evidence/B0-02_checker_bug_v0.json)
    missing = [r for r in req if r.lower() not in spec.lower()]
    ok = s["pytest_rc"] == 0 and not missing
    return ("PASS" if ok else "FAIL"), {"pytest_rc": s["pytest_rc"], "spec_sha256": s["spec_sha256"],
                                        "missing_spec_items": missing,
                                        "rationale": "Executable spec + unit-tested identities (R^T R = F, GPTQ=Babai "
                                                     "reverse order, Taylor bound on linear/quadratic maps, Nyström "
                                                     "exactness, G-matvec, CD bookkeeping); local bound only."}


# --------------------------------------------------------------------------------------------- B1-01
def g_b1_01(dirs):
    from scipy.stats import spearmanr
    th = TH["B-G2"]
    d = dirs[0]
    inst = jl(os.path.join(d, "instances.jsonl"))
    pert = jl(os.path.join(d, "perturbations.jsonl"))
    inv = jl(os.path.join(d, "invariance.jsonl"))
    orc = jl(os.path.join(d, "oracle.jsonl"))
    cells = sorted({x["cell"] for x in inst})
    meta_cell = {x["cell"]: (x["nl"], x["kappa"], x["regime"]) for x in inst}
    by = {}
    for r in pert:
        by.setdefault((r["cell"], r["seed"]), []).append(r)
    preds = ["pred_r32", "pred_r16", "pred_r8", "pred_exact", "pred_kron", "pred_diag", "pred_eucl", "pred_gptq"]
    cell_rows = {}
    for c in cells:
        seeds = sorted({x["seed"] for x in inst if x["cell"] == c})
        sp = {p: [] for p in preds}
        sp_q = {p: [] for p in preds}  # equal-norm subset: quantizer residuals only (diagnostic)
        cov_in, cov_out, kap = [], [], []
        for s in seeds:
            rs = by[(c, s)]
            inn = [r for r in rs if r["in_tr"]]
            act = [r["actual_ho"] for r in inn]
            for p in preds:
                sp[p].append(float(spearmanr([r[p] for r in inn], act).statistic))
                q = [r for r in inn if r["kind"] in ("rtn3", "sr3", "gptq3", "flip3")]
                sp_q[p].append(float(spearmanr([r[p] for r in q], [r["actual_ho"] for r in q]).statistic))
            cov_in += [r["covered"] for r in inn]
            cov_out += [r["covered"] for r in rs if not r["in_tr"]]
        kap = [x["kappa_cell_seed"] for x in inst if x["cell"] == c]
        nl, k, reg = meta_cell[c]
        cell_rows[c] = {"nl": nl, "kappa": k, "regime": reg, "n_seeds": len(seeds),
                        "spearman": {p: float(np.nanmean(v)) for p, v in sp.items()},
                        "spearman_quant_subset": {p: float(np.nanmean(v)) for p, v in sp_q.items()},
                        "coverage_in_tr": float(np.mean(cov_in)), "n_in_tr": len(cov_in),
                        "coverage_out_tr": float(np.mean(cov_out)) if cov_out else None,
                        "kappa_cell": float(np.median(kap)),
                        "L_hat_median": float(np.median([x["L_hat"] for x in inst if x["cell"] == c])),
                        "sketch_rel_err_r32": float(np.median([x["sketch_rel_err"]["32"] for x in inst if x["cell"] == c])),
                        "kron_cos_median": float(np.median([x["kron_cos"] for x in inst if x["cell"] == c]))}
    # G2a
    local = [c for c in cells if cell_rows[c]["kappa_cell"] <= th["kappa_local_max"]]
    nonlin = [c for c in cells if cell_rows[c]["nl"] != "lin"]
    local_nonlin = [c for c in local if c in nonlin]
    frac_local = len(local_nonlin) / max(len(nonlin), 1)
    fail_sp = [c for c in local if not cell_rows[c]["spearman"]["pred_r32"] >= th["spearman_min"]]
    g2a = (frac_local >= th["local_frac_min"]) and not fail_sp
    # G2b
    fail_cov = [c for c in cells if not cell_rows[c]["coverage_in_tr"] >= th["coverage_min"]]
    g2b = not fail_cov
    # G2c
    win_cells = [c for c in cells if cell_rows[c]["regime"] in ("out", "both") and
                 ((cell_rows[c]["nl"], cell_rows[c]["kappa"]) in
                  [("lin", 0.0), ("quad", 0.3), ("quad", 1.0), ("tanh", 0.3), ("tanh", 1.0), ("softmax", 0.3), ("softmax", 1.0)])]
    controls = ["rtn", "gptq", "gptq_cd", "kron_cd", "diag_g"]
    win = {}
    for c in win_cells:
        ii = sorted([x for x in inst if x["cell"] == c], key=lambda x: x["seed"])
        means = {a: float(np.mean([x["arms"][f"w3:{a}"]["D_ho"] for x in ii])) for a in controls}
        strongest = min(means, key=means.get)
        base = np.array([x["arms"][f"w3:{strongest}"]["D_ho"] for x in ii])
        cand = np.array([x["arms"]["w3:fqgq_r32"]["D_ho"] for x in ii])
        rel = 1.0 - cand / base
        gain = 1.0 - cand.mean() / base.mean()
        win[c] = {"strongest_control": strongest, "control_means": means, "cand_mean": float(cand.mean()),
                  "rel_gain_of_means": float(gain), "mean_paired_rel_gain": float(rel.mean()),
                  "lcb95_paired_rel_gain": boot_lcb(rel, th["boot_n"], th["boot_seed"]),
                  "ablations_mean": {a: float(np.mean([x["arms"][f"w3:{a}"]["D_ho"] for x in ii]))
                                     for a in ("fqgq_r8", "fqgq_r16", "fqgq_r32_nocurv", "fqgq_exactG")}}
    pos_all = all(w["mean_paired_rel_gain"] > 0 for w in win.values())
    lcb_frac = float(np.mean([w["lcb95_paired_rel_gain"] > 0 for w in win.values()])) if win else 0.0
    mean_gain = float(np.mean([w["mean_paired_rel_gain"] for w in win.values()])) if win else float("nan")
    g2c = bool(win) and pos_all and lcb_frac >= th["win_lcb_frac_min"] and mean_gain >= th["win_mean_gain_min"]
    # all-cell discrete table (diagnostic), W3 and W2
    disc = {}
    for c in cells:
        ii = [x for x in inst if x["cell"] == c]
        for b in (3, 2):
            keys = [k for k in ii[0]["arms"] if k.startswith(f"w{b}:")]
            disc.setdefault(c, {})[f"w{b}"] = {k.split(":")[1]: float(np.mean([x["arms"][k]["D_ho"] for x in ii])) for k in keys}
    # validity
    bits = {v["bits_total"] for x in inst for k, v in x["arms"].items() if k.startswith("w3:")}
    legal_all = all(v["legal"] for x in inst for v in x["arms"].values())
    inv_ok_rows = [r for r in inv if r["cond"] <= th["inv_cond_max"]]
    inv_resid = max(r["max_rel_resid"] for r in inv_ok_rows) if inv_ok_rows else float("nan")
    inv_tau = min(r["kendall_tau"] for r in inv_ok_rows) if inv_ok_rows else float("nan")
    inv_valid = inv_resid <= th["inv_resid_max"] and inv_tau >= 1.0 - 1e-12
    valid = len(bits) == 1 and legal_all and inv_valid
    # oracle (diagnostic)
    orc_tab = {}
    for c in sorted({o["cell"] for o in orc}):
        oo = [o for o in orc if o["cell"] == c]
        arms = [a for a in oo[0] if isinstance(oo[0][a], dict)]
        orc_tab[c] = {a: {"median_gap": float(np.median([o[a]["gap"] for o in oo])),
                          "frac_optimal": float(np.mean([o[a]["gap"] <= 1e-12 for o in oo])),
                          "mean_D_ho": float(np.mean([o[a]["D_ho"] for o in oo]))} for a in arms}
    inv_tab = {}
    for r in inv:
        key = f'{r["cell"]}|{r["transform"]}|cond{r["cond"]:g}'
        e = inv_tab.setdefault(key, {"max_rel_resid": 0.0, "min_tau": 1.0, "rtn_code_diff_frac": []})
        e["max_rel_resid"] = max(e["max_rel_resid"], r["max_rel_resid"])
        e["min_tau"] = min(e["min_tau"], r["kendall_tau"])
        if "rtn_code_diff_frac" in r:
            e["rtn_code_diff_frac"].append(r["rtn_code_diff_frac"])
    for e in inv_tab.values():
        e["rtn_code_diff_frac"] = float(np.mean(e["rtn_code_diff_frac"])) if e["rtn_code_diff_frac"] else None
    if not valid:
        status = "INVALID"
    else:
        status = "PASS" if (g2a and g2b and g2c) else "FAIL"
    ev = {"G2a_prediction": {"pass": g2a, "n_cells": len(cells), "certificate_local_cells": local,
                             "nonlinear_local_frac": frac_local, "failing_local_cells": fail_sp,
                             "threshold": th["spearman_min"], "local_frac_min": th["local_frac_min"],
                             "spearman_r32_min_over_local": (min(cell_rows[c]["spearman"]["pred_r32"] for c in local)
                                                             if local else None),
                             "spearman_r32_all_cells_min": min(cell_rows[c]["spearman"]["pred_r32"] for c in cells)},
          "G2b_coverage": {"pass": g2b, "failing_cells": fail_cov,
                           "min_coverage": min(cell_rows[c]["coverage_in_tr"] for c in cells),
                           "threshold": th["coverage_min"]},
          "G2c_discrete": {"pass": g2c, "win_cells": win, "all_positive": pos_all, "lcb_pos_frac": lcb_frac,
                           "mean_gain": mean_gain, "thresholds": {"lcb_frac": th["win_lcb_frac_min"],
                                                                  "mean_gain": th["win_mean_gain_min"]}},
          "validity": {"valid": valid, "bits_total_set": sorted(bits), "all_codes_legal": legal_all,
                       "inv_max_rel_resid_cond_le_1e3": inv_resid, "inv_min_kendall_tau": inv_tau},
          "cells": cell_rows, "discrete_all_cells": disc, "oracle_B-T12": orc_tab, "invariance_B-T11": inv_tab}
    return status, ev


# --------------------------------------------------------------------------------------------- B2-01
def g_b2_01(dirs):
    th = TH["B-G3"]
    rows = []
    for d in dirs:
        p = os.path.join(d, "blocks.jsonl")
        if os.path.exists(p):
            rows += jl(p)
    if len(rows) < 4:
        return "BLOCKED", {"reason": f"only {len(rows)} block results"}
    per = {}
    nwin = 0
    ratios = []
    ppl_ok = True
    for r in rows:
        arms = r["arms"]
        ctrl = {a: arms[a]["kl_ho"] for a in ("rtn", "gptq", "awq", "gptq_cd", "kron_cd") if a in arms}
        s = min(ctrl, key=ctrl.get)
        c = arms["fqgq_r32_c16"]
        gain = 1 - c["kl_ho"] / ctrl[s]
        nwin += gain >= th["gain_min"]
        pr = c["ppl"] / arms[s]["ppl"]
        ppl_ok &= pr <= th["ppl_ratio_max"]
        ratios.append(r["time_ratio"])
        per[r["block"]] = {"strongest": s, "gain": gain, "ppl_ratio": pr, "time_ratio": r["time_ratio"]}
    tr = float(np.median(ratios))
    ok = nwin >= th["blocks_min"] and ppl_ok and tr <= th["time_ratio_max"]
    return ("PASS" if ok else "FAIL"), {"blocks": per, "n_blocks_gain": int(nwin), "ppl_ok": bool(ppl_ok),
                                        "median_time_ratio": tr}


GATES = {"B0-01": g_b0_01, "B0-02": g_b0_02, "B1-01": g_b1_01, "B2-01": g_b2_01}


def main(node, root):
    sh = shards(node, root)
    if node not in GATES:
        res = {"node": node, "status": "BLOCKED", "evidence": {"reason": "unknown node"}}
    elif not sh:
        res = {"node": node, "status": "BLOCKED", "evidence": {"reason": "no DONE shard"}}
    else:
        dirs = [d for d, _ in sh]
        status, ev = GATES[node]([d for d in dirs])
        res = {"node": node, "gate": GATE_OF[node], "status": status, "threshold_version": THRESHOLD_VERSION,
               "evidence": ev, "job_ids": [m.get("job_id") for _, m in sh],
               "artifacts_sha256": {m.get("job_id"): m.get("artifacts") for _, m in sh},
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        sel = {}
        if node == "B1-01" and status == "PASS":
            sel["B-G2.pass"] = True
        res["selections"] = sel
        for d in dirs:
            json.dump(res, open(os.path.join(d, "gate_evidence.json"), "w"), indent=1, default=str)
    st = os.path.join(track_root(), "state")
    os.makedirs(os.path.join(st, "evidence"), exist_ok=True)
    json.dump(res, open(os.path.join(st, "evidence", f"{node}.json"), "w"), indent=1, default=str)
    if res.get("selections"):
        sp = os.path.join(st, "selections.json")
        cur = json.load(open(sp)) if os.path.exists(sp) else {}
        cur.update(res["selections"])
        json.dump(cur, open(sp, "w"), indent=1)
    short = {k: v for k, v in res.items() if k != "evidence"}
    short["evidence_file"] = f"state/evidence/{node}.json"
    print(json.dumps(short, default=str))
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
