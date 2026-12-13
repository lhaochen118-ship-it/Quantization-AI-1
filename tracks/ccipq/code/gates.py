"""CCIPQ gates: python gates.py <NODE> <results_root> -> last stdout line = JSON {node,status,evidence,selections}.
Thresholds are the preregistered ones in state/PREREG.md (threshold_version below); never loosened here.
Writes state/evidence/<NODE>.json and merges selections into state/selections.json."""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

THRESHOLD_VERSION = "ccipq-prereg-v1"
CANDIDATE = "ccipq-v1"
TH = {
    "C-G1": {"lb_slack": 0.02, "lb_frac": 0.90, "dev_rho": 0.80, "wilson_chance": 0.25, "calib_pairs": 1024,
             "eval_pairs": 32},
    "C-G2": {"rho": 0.80, "coverage_min": 0.80, "false_safe_max": 0.05, "loss_material": 0.10, "loss_safe": 0.05,
             "null_frac_max": 0.10, "null_mean_max": 0.005, "template_rho": 0.80, "distinct_margin": 0.10},
    "C-G3": {"worst_gain": 0.05, "ppl_rel": 0.01, "stratum_pp": 1.5, "valid_ppl_rel": 0.05},
}
GATE_OF = {"C0-01": "C-G0", "C0-02": "C-G1", "C1-01": "C-G2", "C2-01": "C-G3"}


def track_root():
    return os.environ.get("QTRI_TRACK_ROOT") or os.path.dirname(HERE)


def shards(node, root):
    out = []
    for m in sorted(glob.glob(os.path.join(root, "*", "out", "meta.json")) + glob.glob(os.path.join(root, "*", "meta.json"))):
        try:
            meta = json.load(open(m))
        except (OSError, ValueError):
            continue
        if meta.get("node") == node and meta.get("status") == "DONE":
            out.append((os.path.dirname(m), meta))
    return out


def rows(dirs, name):
    r = []
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            with open(p) as f:
                r += [json.loads(x) for x in f if x.strip()]
    return r


def jload(dirs, name):
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return json.load(open(p))
    return None


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)


def per_world_rho(rs, key="l_hat", target="exact_l"):
    w = {}
    for r in rs:
        w.setdefault(r["world"], []).append(r)
    return {k: spearman([x[key] for x in v], [x[target] for x in v]) for k, v in sorted(w.items())}


def boot_median_ci(vals, B=2000, seed=0):
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) == 0:
        return [float("nan")] * 2
    r = np.random.default_rng(seed)
    m = np.median(v[r.integers(0, len(v), size=(B, len(v)))], axis=1)
    return [float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))]


def prereg_hash():
    p = os.path.join(track_root(), "state", "PREREG.md")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    f = os.path.join(track_root(), "state", "evidence", "PREREG.sha256")
    frozen = open(f).read().split()[0] if os.path.exists(f) else None
    return h, frozen


# ------------------------------------------------------------------------------------------------- gates
def g_c0_01(dirs):
    a = jload(dirs, "c0_01_audit.json")
    if a is None:
        return "BLOCKED", {"reason": "no audit record"}, {}, "missing c0_01_audit.json"
    verdict = a["verdict"]
    proposed = "PASS" if verdict in ("GO", "NARROWED") else "FAIL"
    ev = {"verdict": verdict, "proposed_status": proposed, "claim_boundary": a["claim_boundary"],
          "high_risk": a["high_risk"], "n_prior_art": len(a["prior_art"]), "unavailable": a["unavailable"]}
    return "NEEDS_REVIEW", ev, {}, f"novelty verdict {verdict}; proposed {proposed}; reviewer must confirm"


def g_c0_02(dirs):
    th = TH["C-G1"]
    aud = jload(dirs, "bench_audit.json") or {}
    meas = jload(dirs, "measurability.json") or {"status": "BLOCKED"}
    lam = jload(dirs, "lam_selection.json")
    cells = [r for r in rows(dirs, "cells.jsonl") if r["mode"] == "dev" and r["probe"] == "onehot" and r["n"] == 2048]
    checks, ev = {}, {}
    checks["bench_built"] = aud.get("status") == "OK"
    checks["leak_free"] = checks["bench_built"] and aud.get("total_overlap") == 0 and \
        aud.get("calib_name_in_heldout_prompt") == 0
    ev["bench"] = {k: aud.get(k) for k in ("status", "total_overlap", "calib_name_in_heldout_prompt", "counts",
                                          "split_hash", "cf_sha256")}
    # estimator validation
    lb = {}
    for r in cells:
        lb[(r["world"], r["source"])] = (r["I_fp_hat"], r["exact_I_fp"])
    lb_ok = [v[0] <= v[1] + th["lb_slack"] for v in lb.values()]
    rho = per_world_rho([r for r in cells if r["in_rank"]])
    ev["estimator_dev"] = {"n_worlds": len(rho), "lb_frac": float(np.mean(lb_ok)) if lb_ok else None,
                           "per_world_rho": rho, "median_rho": float(np.nanmedian(list(rho.values()))) if rho else None,
                           "lam": lam}
    checks["lower_bound"] = bool(lb_ok) and float(np.mean(lb_ok)) >= th["lb_frac"]
    checks["dev_rank"] = bool(rho) and float(np.nanmedian(list(rho.values()))) >= th["dev_rho"]
    ev["measurability"] = meas
    if meas.get("status") == "OK":
        checks["measurable"] = bool(meas.get("all_measurable"))
    h, frozen = prereg_hash()
    checks["prereg_frozen"] = h is not None and h == frozen
    ev["checks"] = checks
    sel = {"C0-02.lam": lam["lam"]} if lam else {}
    if meas.get("status") != "OK" and all(checks.values()):
        return "BLOCKED", ev, sel, "all computable checks pass; LLM measurability BLOCKED (model unavailable)"
    status = "PASS" if all(checks.values()) and "measurable" in checks else "FAIL"
    return status, ev, sel, "; ".join(f"{k}={v}" for k, v in checks.items())


def g_c1_01(dirs):
    th = TH["C-G2"]
    import importlib
    c1 = importlib.import_module("ccipq.c1")
    cells = rows(dirs, "cells.jsonl")
    main = [r for r in cells if r["variant"] == "main" and r["probe"] == "onehot" and r["in_rank"]]
    ev, checks = {}, {}
    rho_n = {}
    for n in (128, 512, 2048):
        rw = per_world_rho([r for r in main if r["n"] == n])
        rho_n[n] = rw
        ev[f"rank_n{n}"] = {"median": float(np.nanmedian(list(rw.values()))) if rw else None,
                            "ci90_median": boot_median_ci(list(rw.values())), "n_worlds": len(rw),
                            "min": float(np.nanmin(list(rw.values()))) if rw else None,
                            "by_regime": {g: float(np.nanmedian([rw[r["world"]] for r in main if r["n"] == n and
                                                                 r["regime"] == g and r["source"] == 0 and
                                                                 r["alloc"] == [3] * 6]))
                                          for g in ("disjoint", "shared", "mixed")}}
        rwD = per_world_rho([r for r in main if r["n"] == n], "D_hat", "exact_D")
        ev[f"rank_rawD_n{n}"] = float(np.nanmedian(list(rwD.values()))) if rwD else None
    checks["rank_n2048"] = ev["rank_n2048"]["median"] is not None and ev["rank_n2048"]["median"] >= th["rho"]
    # calibration
    m2 = [r for r in main if r["n"] == 2048]
    cov = [r["D_lo"] <= r["exact_D"] <= r["D_hi"] for r in m2 if r["gamma"] == 0]
    ev["coverage_gamma0_n2048"] = float(np.mean(cov)) if cov else None
    ev["coverage_all_n2048"] = float(np.mean([r["D_lo"] <= r["exact_D"] <= r["D_hi"] for r in m2])) if m2 else None
    ev["coverage_gamma0_n512"] = float(np.mean([r["D_lo"] <= r["exact_D"] <= r["D_hi"] for r in main
                                                if r["n"] == 512 and r["gamma"] == 0])) if main else None
    checks["coverage"] = bool(cov) and float(np.mean(cov)) >= th["coverage_min"]

    def false_safe(rs):
        mat = [r for r in rs if r["exact_l"] >= th["loss_material"]]
        fs = [r["l_hi"] < th["loss_safe"] for r in mat]
        return (float(np.mean(fs)) if fs else 0.0), len(mat)
    shift = [r for r in cells if r["variant"] == "shift_pi" and r["in_rank"]]
    fs_main, nm = false_safe(m2)
    fs_shift, ns_ = false_safe(shift)
    ev["false_safe"] = {"n2048": fs_main, "n_material": nm, "shift_pi": fs_shift, "n_material_shift": ns_,
                        "n512": false_safe([r for r in main if r["n"] == 512])[0],
                        "n128": false_safe([r for r in main if r["n"] == 128])[0]}
    checks["false_safe"] = fs_main <= th["false_safe_max"] and fs_shift <= th["false_safe_max"]
    # bias / variance (reported)
    # reported only; l_hat is a ratio that explodes when I_fp_hat ~ 0 (n=128), so bias is reported on D and as a median
    ev["bias"] = {n: {"mean_D_hat_minus_D": float(np.mean([r["D_hat"] - r["exact_D"] for r in main if r["n"] == n])),
                      "frac_D_hat_below_D": float(np.mean([r["D_hat"] < r["exact_D"] for r in main if r["n"] == n])),
                      "median_l_hat_minus_l": float(np.median([r["l_hat"] - r["exact_l"] for r in main
                                                               if r["n"] == n])),
                      "mean_I_fp_hat_minus_I_fp": float(np.mean([r["I_fp_hat"] - r["exact_I_fp"] for r in main
                                                                 if r["n"] == n])),
                      "frac_I_fp_hat_le0": float(np.mean([r["I_fp_hat"] <= 0 for r in main if r["n"] == n]))}
                  for n in (128, 512, 2048)}
    ev["ci_halfwidth_D_median_n2048"] = float(np.median([(r["D_hi"] - r["D_lo"]) / 2 for r in m2])) if m2 else None
    reps = [r for r in cells if r["variant"].startswith("rep")]
    if reps:
        g = {}
        for r in reps:
            g.setdefault((r["world"], r["source"], tuple(r["alloc"])), []).append(r["D_hat"])
        ev["replicate_sd_D_hat_n512"] = float(np.median([np.std(v, ddof=1) for v in g.values() if len(v) > 1]))
    # leakage
    worlds = {r["world"] for r in cells}
    checks["seed_sets_disjoint"] = not (set(c1.DEV_SEEDS) & set(c1.HELDOUT_SEEDS)) and worlds <= set(c1.HELDOUT_SEEDS)
    nul = rows(dirs, "null.jsonl")
    nf = float(np.mean([r["lo"] > 0 for r in nul])) if nul else None
    nmean = float(np.mean([r["I_hat"] for r in nul])) if nul else None
    ev["null"] = {"n_cells": len(nul), "frac_lo_gt0": nf, "mean_I_hat": nmean,
                  "insample_canary_mean": float(np.mean([r["insample_I_hat"] for r in nul])) if nul else None}
    checks["perm_null"] = nul != [] and nf <= th["null_frac_max"] and nmean <= th["null_mean_max"]
    ts = rows(dirs, "template_shift.jsonl")
    tm = float(np.nanmedian([r["rho"] for r in ts])) if ts else None
    ev["template_shift_median_rho"] = tm
    checks["unseen_template"] = tm is not None and tm >= th["template_rho"]
    rs_shift = per_world_rho(shift)
    ev["shift_pi_median_rho"] = float(np.nanmedian(list(rs_shift.values()))) if rs_shift else None
    # distinguishability + T11 proxies
    prox = {}
    for key in ("pooled_l", "pooled_kl", "pooled_ce_fixed", "acc_drop", "kl_fixed", "ce_fixed_rise"):
        rw = per_world_rho(m2, key, "exact_l")
        prox[key] = float(np.nanmedian(list(rw.values()))) if rw else None
    ev["T11_proxy_median_rho"] = dict(prox, candidate=ev["rank_n2048"]["median"])
    cand = rho_n[2048]
    d_info = [cand[w] - v for w, v in per_world_rho(m2, "pooled_l", "exact_l").items() if w in cand]
    d_kl = [cand[w] - v for w, v in per_world_rho(m2, "pooled_kl", "exact_l").items() if w in cand]
    ev["distinct"] = {"median_minus_pooled_info": float(np.nanmedian(d_info)) if d_info else None,
                      "median_minus_pooled_kl": float(np.nanmedian(d_kl)) if d_kl else None}
    checks["distinguishable"] = bool(d_info) and float(np.nanmedian(d_info)) >= th["distinct_margin"] and \
        float(np.nanmedian(d_kl)) >= th["distinct_margin"]
    # decision falsification
    dec = [r for r in rows(dirs, "decisions.jsonl") if r["variant"] == "main"]
    dis = [r for r in dec if r["regime"] == "disjoint"]
    dpc = [r["W_p"] - r["W_c"] for r in dis]
    du3 = [r["W_c"] - r["W_u3"] for r in dec]
    ev["decision"] = {"n_disjoint": len(dis), "median_Wp_minus_Wc_disjoint": float(np.median(dpc)) if dpc else None,
                      "frac_c_le_p_disjoint": float(np.mean([x >= 0 for x in dpc])) if dpc else None,
                      "median_Wc_minus_Wu3": float(np.median(du3)) if du3 else None,
                      "median_regret_c": float(np.median([r["W_c"] - r["W_star"] for r in dec])) if dec else None,
                      "median_regret_p": float(np.median([r["W_p"] - r["W_star"] for r in dec])) if dec else None,
                      "median_regret_avg": float(np.median([r["W_avg"] - r["W_star"] for r in dec])) if dec else None,
                      "by_regime_median_Wp_minus_Wc": {g: float(np.median([r["W_p"] - r["W_c"] for r in dec
                                                                           if r["regime"] == g]))
                                                       for g in ("disjoint", "shared", "mixed")} if dec else None}
    shd = [r for r in rows(dirs, "decisions.jsonl") if r["variant"] == "shift_pi"]
    ev["decision_shift_pi"] = {"median_Wp_minus_Wc": float(np.median([r["W_p"] - r["W_c"] for r in shd])) if shd else
                               None, "median_Wavg_minus_Wc": float(np.median([r["W_avg"] - r["W_c"] for r in shd]))
                               if shd else None}
    checks["decision_vs_pooled"] = bool(dpc) and float(np.median(dpc)) >= 0
    checks["decision_vs_uniform"] = bool(du3) and float(np.median(du3)) <= 0
    # capacity (reported)
    cap = [r for r in cells if r["variant"] == "capacity"]
    ev["capacity_n512_median_rho"] = {p: float(np.nanmedian(list(per_world_rho([r for r in cap if r["probe"] == p])
                                                                 .values()))) for p in ("ord", "pair")
                                      if any(r["probe"] == p for r in cap)}
    h, frozen = prereg_hash()
    checks["prereg_frozen"] = h is not None and h == frozen
    ev["checks"] = checks
    status = "PASS" if all(checks.values()) else "FAIL"
    sel = {}
    if status == "PASS":
        sel["C1-01.n_cal"] = 512 if (ev["rank_n512"]["median"] or 0) >= th["rho"] else 2048
    return status, ev, sel, "; ".join(f"{k}={v}" for k, v in checks.items())


def g_c2_01(dirs):
    th = TH["C-G3"]
    arms = {r["arm"]: r for r in rows(dirs, "arms.jsonl")}
    al = jload(dirs, "allocations.json") or {}
    ev, checks = {"arms": {k: {x: v.get(x) for x in ("worst_l", "worst_src", "ppl_wt2", "acc", "bytes")}
                           for k, v in arms.items()}}, {}
    need = ["gptq_w3", "awq_w3", "infoq_style", "fidelityq_style", "prism_style", "ccipq", "gptq_w4_sym", "awq_w4",
            "official_gptq_int4", "official_awq_int4"]
    if any(a not in arms for a in need):
        return "BLOCKED", ev, {}, f"missing arms {[a for a in need if a not in arms]}"
    vg = abs(arms["gptq_w4_sym"]["ppl_wt2"] / arms["official_gptq_int4"]["ppl_wt2"] - 1)
    va = abs(arms["awq_w4"]["ppl_wt2"] / arms["official_awq_int4"]["ppl_wt2"] - 1)
    ev["validation"] = {"gptq_rel": vg, "awq_rel": va}
    budget = al.get("budget")
    bytes_ok = all(arms[a]["bytes"] is not None and arms[a]["bytes"] <= budget for a in need[:6])
    if vg > th["valid_ppl_rel"] or va > th["valid_ppl_rel"] or not bytes_ok:
        return "INVALID", ev, {}, f"validation/bytes failed: gptq {vg:.3f} awq {va:.3f} bytes_ok {bytes_ok}"
    base = min(["gptq_w3", "awq_w3", "infoq_style", "fidelityq_style", "prism_style"], key=lambda a: arms[a]["worst_l"])
    b, c = arms[base], arms["ccipq"]
    gain = (b["worst_l"] - c["worst_l"]) / max(b["worst_l"], 1e-9)
    ev.update(strongest_baseline=base, worst_gain=gain, ppl_ratio=c["ppl_wt2"] / b["ppl_wt2"],
              acc_delta_pp={s: 100 * (c["acc"][s] - b["acc"][s]) for s in c["acc"]})
    checks["worst_gain"] = gain >= th["worst_gain"]
    checks["ppl"] = c["ppl_wt2"] <= (1 + th["ppl_rel"]) * b["ppl_wt2"]
    checks["no_stratum_loss"] = all(v >= -th["stratum_pp"] for v in ev["acc_delta_pp"].values())
    checks["bytes"] = c["bytes"] <= budget
    ev["checks"] = checks
    return ("PASS" if all(checks.values()) else "FAIL"), ev, {}, "; ".join(f"{k}={v}" for k, v in checks.items())


FN = {"C0-01": g_c0_01, "C0-02": g_c0_02, "C1-01": g_c1_01, "C2-01": g_c2_01}


def main(node, root):
    sh = shards(node, root)
    dirs = [d for d, _ in sh]
    if not dirs:
        status, ev, sel, reason = "BLOCKED", {}, {}, "no DONE shard"
    else:
        status, ev, sel, reason = FN[node](dirs)
    rec = {"track": "CCIPQ", "node": node, "gate": GATE_OF.get(node), "job_id": [m.get("job_id") for _, m in sh],
           "candidate_version": CANDIDATE, "status": status, "threshold_version": THRESHOLD_VERSION,
           "thresholds": TH.get(GATE_OF.get(node), {}),
           "input_hashes": {m.get("job_id"): {k: v for k, v in (m.get("artifacts") or {}).items()} for _, m in sh},
           "run_manifest_refs": [os.path.join(d, "meta.json") for d in dirs], "metric_summary": ev,
           "decision_reason": reason, "reviewer": "ccipq-branch-agent (automated gate; coordinator review pending)",
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    sd = os.path.join(track_root(), "state", "evidence")
    os.makedirs(sd, exist_ok=True)
    with open(os.path.join(sd, f"{node}.json"), "w") as f:
        json.dump(rec, f, indent=1, default=str)
    if sel:
        sp = os.path.join(track_root(), "state", "selections.json")
        cur = json.load(open(sp)) if os.path.exists(sp) else {}
        cur.update(sel)
        json.dump(cur, open(sp, "w"), indent=1)
    print(json.dumps({"node": node, "status": status, "evidence": {"reason": reason, "gate": GATE_OF.get(node)},
                      "selections": sel}, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
