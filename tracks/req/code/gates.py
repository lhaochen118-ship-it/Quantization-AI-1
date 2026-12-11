"""python gates.py <NODE> <results_root>  -> last stdout line is the gate JSON (CONTRACT section 4).
Thresholds are read from the json block in state/PREREG.md (threshold_version); never loosened here."""
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from req import stats as S  # noqa: E402

TRACK = os.environ.get("QTRI_TRACK_ROOT") or os.path.dirname(HERE)
EVID_STATUS = ("PASS", "FAIL", "BLOCKED", "NOT_APPLICABLE", "STALE")


def prereg():
    for root in (TRACK, os.path.dirname(HERE)):
        p = os.path.join(root, "state", "PREREG.md")
        if os.path.exists(p):
            m = re.search(r"```json\n(.*?)\n```", open(p).read(), re.S)
            if m:
                return json.loads(m.group(1)), p
    return None, None


def shards(root, node):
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
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def load_sel():
    p = os.path.join(TRACK, "state", "selections.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def evidence_of(node):
    p = os.path.join(TRACK, "state", "evidence", f"{node}.json")
    return json.load(open(p)) if os.path.exists(p) else None


# ------------------------------------------------------------------ node evaluators -> (status, metrics, cis, reason, sel)
def g_r01(sh, P):
    d, _ = sh[0]
    s = json.load(open(os.path.join(d, "r01_summary.json")))
    return ("PASS" if s["pass"] else "FAIL"), {"checks": s["checks"], "toy_summary": s["toy_summary"]}, {}, \
        "all CPU reference checks pass" if s["pass"] else "a CPU reference check failed", {}


def g_r02(sh, P, fam):
    d, _ = sh[0]
    s = json.load(open(os.path.join(d, "r02_summary.json")))
    t = P["R02"]
    q = s["quant"][s["primary_quant"]]
    checks = {"hook_parity": s["hook_parity_max_rel"] <= t["hook_parity_max_rel"],
              "req_block_parity": s["block_rel_err_max"] <= t["req_block_rel_err_max"],
              "routes_same_except_ties": s["route_agree_excl_ties"] >= t["route_agree_min"],
              "finite": bool(s["all_finite"]), "code_deterministic": bool(q["deterministic"]),
              "no_teacher_dependency": bool(s.get("student_without_fp_weights_ok")),
              "byte_accounting": q["bytes"]["total_quant_bytes"] < q["bytes"]["total_native_bytes"],
              "valid_splits": os.path.exists(os.path.join(d, "splits.json"))}
    ok = all(checks.values())
    metrics = {k: s[k] for k in ("hook_parity_max_rel", "block_rel_err_max", "route_agree_excl_ties", "fp_nll",
                                 "logits_rel_err_req_vs_native", "oracle_s_per_1k_tokens", "peak_vram_gb")}
    metrics.update(checks=checks, quant={k: {kk: v[kk] for kk in ("dev_nll", "code_sha256", "deterministic", "bytes")}
                                        for k, v in s["quant"].items()}, primary_quant=s["primary_quant"])
    reason = "all smoke checks pass" if ok else "failed: " + ",".join(k for k, v in checks.items() if not v)
    return ("PASS" if ok else "FAIL"), metrics, {}, reason, ({f"R02_{fam}.quant": s["primary_quant"]} if ok else {})


def _layer_ratio_fn(n_layers, num_cols, den_cols):
    """stat = mean over layers of (sum num)/(sum den) given column index lists per layer."""
    def fn(Ssum):
        vals = [(Ssum[:, a] - Ssum[:, b]) / np.maximum(Ssum[:, c], 1e-300) for a, b, c in num_cols]
        return np.mean(vals, axis=0)
    return fn


def g_r03(sh, P, fam):
    t = P["H1"]
    seed_stats, layer_lo = [], {}
    viol = 0; kkt = 0.0
    per_layer_seed = {}
    for d, meta in sh:
        files = sorted(glob.glob(os.path.join(d, f"trace_L*_{t['setting']}.npz")))
        cols, triples = [], []
        doc_ref = None
        for i, f in enumerate(files):
            z = np.load(f)
            w = 1.0 / z["pi"]
            docs, X = S.per_doc_sums(z["doc"], [z["D_native"], z["D_weight"], z["D_swap"]], w)
            cols.append((docs, X))
            viol += int((z["D_weight"] > z["D_native"] * (1 + 1e-9) + 1e-12).sum() + (z["D_swap"] > z["D_weight"] * (1 + 1e-9) + 1e-12).sum())
            kkt = max(kkt, float(z["kkt"].max()))
            l = int(re.search(r"trace_L(\d+)_", f).group(1))
            st = S.boot_stat(X, lambda Ss: (Ss[:, 1] - Ss[:, 2]) / np.maximum(Ss[:, 0], 1e-300), seed=l)
            per_layer_seed.setdefault(l, []).append(st)
        alld = np.unique(np.concatenate([c[0] for c in cols]))
        Xall = np.zeros((len(alld), 3 * len(cols)))
        for i, (docs, X) in enumerate(cols):
            Xall[np.searchsorted(alld, docs), 3 * i:3 * i + 3] = X
        trip = [(3 * i + 1, 3 * i + 2, 3 * i) for i in range(len(cols))]
        seed_stats.append(S.boot_stat(Xall, _layer_ratio_fn(len(cols), trip, None), seed=meta["cfg"].get("seed", 0), draws=True))
    pooled = float(np.mean([s["point"] for s in seed_stats]))
    # pooled CI: seeds are independent -> average independent per-seed document-bootstrap draws
    dr = np.mean([s.pop("draws") for s in seed_stats], axis=0)
    pooled_lo, pooled_hi = (float(v) for v in np.nanquantile(dr, [0.025, 0.975]))
    layers_pos = sum(1 for l, v in per_layer_seed.items() if np.mean([x["lo"] for x in v]) > 0)
    checks = {"n_seeds": len(sh) >= t["n_seeds"], "aggregate_ge_thr": pooled >= t["min_exchange_frac"],
              "ci_lo_pos": pooled_lo > 0, "all_seeds_pos": all(s["point"] > 0 for s in seed_stats),
              "layers_pos": layers_pos >= t["min_layers_ci_pos"], "no_solver_violations": viol == 0,
              "kkt_ok": kkt <= t["kkt_max"]}
    ok = all(checks.values())
    metrics = {"exchange_frac_pooled": pooled, "per_seed": seed_stats, "layers_ci_pos": layers_pos,
               "per_layer": {l: v for l, v in per_layer_seed.items()}, "violations": viol, "kkt_max": kkt, "checks": checks,
               "setting": t["setting"]}
    reason = "H1 met" if ok else "H1 not met: " + ",".join(k for k, v in checks.items() if not v)
    if not checks["n_seeds"]:
        return "BLOCKED", metrics, {}, f"only {len(sh)} of {t['n_seeds']} seed shards", {}
    return ("PASS" if ok else "FAIL"), metrics, {"exchange_frac_pooled": [pooled_lo, pooled_hi]}, reason, {}


def g_r04(sh, P, fam):
    vals = [json.load(open(os.path.join(d, "r04_summary.json"))) for d, _ in sh]
    ok = len(sh) >= P["H1"]["n_seeds"] and all(v["valid"] and v["n_files"] > 0 for v in vals)
    rows = [jl(os.path.join(d, "results.jsonl")) for d, _ in sh]
    sp = {}
    for rr in rows:
        for x in rr:
            for k, v in x["spearman_rel_exchange"].items():
                sp.setdefault(k, []).append(v)
    metrics = {"valid": ok, "spearman_mean": {k: float(np.nanmean(v)) for k, v in sp.items()}, "n_shards": len(sh)}
    if len(sh) < P["H1"]["n_seeds"]:
        return "BLOCKED", metrics, {}, "missing seed shards", {}
    return ("PASS" if ok else "FAIL"), metrics, {}, "diagnostic measurements valid (PASS != hypothesis confirmed)" if ok else "invalid measurement", {}


def _mech_matrix(d, cols):
    files = sorted(glob.glob(os.path.join(d, "mech_L*.npz")))
    per = []
    for f in files:
        z = np.load(f)
        per.append(S.per_doc_sums(z["doc"], [z[c] for c in cols], 1.0 / z["pi"]))
    alld = np.unique(np.concatenate([p[0] for p in per]))
    X = np.zeros((len(alld), len(cols) * len(per)))
    for i, (docs, Xi) in enumerate(per):
        X[np.searchsorted(alld, docs), len(cols) * i:len(cols) * (i + 1)] = Xi
    return X, len(per)


def g_r05(sh, P, fam):
    t = P["H2"]
    d, _ = sh[0]
    summ = json.load(open(os.path.join(d, "r05_summary.json")))
    base = t["baselines"]
    cols = ["D_native", "D_weight", "D_swap", "swap", "reweight"] + [b for b in base if b != "reweight"]
    X, nl = _mech_matrix(d, cols)
    C = len(cols); ix = {c: j for j, c in enumerate(cols)}

    def norm_sum(Ss, c):
        return sum(Ss[:, C * l + ix[c]] / np.maximum(Ss[:, C * l + ix["D_native"]], 1e-300) for l in range(nl))

    def rec(Ss):
        num = norm_sum(Ss, "reweight") - norm_sum(Ss, "swap")
        den = norm_sum(Ss, "D_weight") - norm_sum(Ss, "D_swap")
        return num / np.where(np.abs(den) > 1e-300, den, np.nan)
    tot = X.sum(0, keepdims=True)
    best = min(base, key=lambda b: float(norm_sum(tot, b)[0]))
    r_ci = S.boot_stat(X, rec, seed=5)
    g_ci = S.boot_stat(X, lambda Ss: 1 - norm_sum(Ss, "swap") / np.maximum(norm_sum(Ss, best), 1e-300), seed=6)
    cap_ci = S.boot_stat(X, lambda Ss: (norm_sum(Ss, "D_weight") - norm_sum(Ss, "D_swap")) / nl, seed=7)
    checks = {"capacity_pos": cap_ci["lo"] > 0, "recovery_ge_thr": r_ci["point"] >= t["min_recovery"], "recovery_ci_pos": r_ci["lo"] > 0,
              "gain_ge_thr": g_ci["point"] >= t["min_mse_gain_vs_best"], "gain_ci_pos": g_ci["lo"] > 0}
    ok = all(checks.values())
    metrics = {"recovery": r_ci["point"], "mse_gain_vs_best": g_ci["point"], "best_baseline": best,
               "exchange_capacity_norm": cap_ci["point"], "checks": checks, "selected": summ["selected"],
               "arm_norm_mse": {c: float(norm_sum(tot, c)[0] / nl) for c in cols}}
    cis = {"recovery": [r_ci["lo"], r_ci["hi"]], "mse_gain_vs_best": [g_ci["lo"], g_ci["hi"]],
           "exchange_capacity_norm": [cap_ci["lo"], cap_ci["hi"]]}
    reason = "H2 met" if ok else "H2 not met: " + ",".join(k for k, v in checks.items() if not v)
    sel = {f"R05_{fam}.arm_cfg": summ["selected_cfg"]}
    if not ok:
        metrics["R18_trigger"] = bool(checks["capacity_pos"])
    return ("PASS" if ok else "FAIL"), metrics, cis, reason, sel


def g_r06(sh, P, fam):
    t = P["H3"]
    d, _ = sh[0]
    summ = json.load(open(os.path.join(d, "r06_summary.json")))

    def doc_mat(prefix, arms, key):
        Xs = []
        for a in arms:
            z = np.load(os.path.join(d, f"{prefix}_{a}.npz"))
            Xs.append(z[key].sum(-1)); n = z[key].shape[-1]
        return np.stack(Xs, 1), n
    arms = summ["arms"]
    nllX, n = doc_mat("eval_dev", arms, "nll")
    accX, _ = doc_mat("eval_dev", arms, "acc")
    klX, ng = doc_mat("freerun", arms, "kl")
    a_nat, a_req = arms.index("native"), arms.index("swap")
    dn = S.boot_stat(nllX, lambda Ss: (Ss[:, a_nat] - Ss[:, a_req]) / (nllX.shape[0] * n), seed=11)
    dk = S.boot_stat(klX, lambda Ss: (Ss[:, a_nat] - Ss[:, a_req]) / (klX.shape[0] * ng), seed=12)
    acc_drop = float((accX[:, a_nat].sum() - accX[:, a_req].sum()) / (accX.shape[0] * n))
    others = [a for a in arms if a not in ("native", "swap")]
    best = min(others, key=lambda a: nllX[:, arms.index(a)].sum()) if others else None
    vs_best = S.boot_stat(nllX, lambda Ss: (Ss[:, arms.index(best)] - Ss[:, a_req]) / (nllX.shape[0] * n), seed=13) if best else None
    exact_k = all(v["exact_k"] for v in summ["eval"].values())
    checks = {"nll_improve_ci_pos": dn["lo"] > 0, "freerun_kl_improve_ci_pos": dk["lo"] > 0,
              "acc_drop_le": acc_drop <= t["max_acc_drop"], "exact_k": exact_k, "codes_unchanged": bool(summ["codes_unchanged"])}
    ok = all(checks.values())
    metrics = {"dnll_native_minus_req": dn["point"], "dsuffixkl_native_minus_req": dk["point"], "acc_drop": acc_drop,
               "best_router_ft_baseline": best, "dnll_best_baseline_minus_req": vs_best["point"] if vs_best else None,
               "checks": checks, "eval": summ["eval"]}
    cis = {"dnll_native_minus_req": [dn["lo"], dn["hi"]], "dsuffixkl_native_minus_req": [dk["lo"], dk["hi"]]}
    if vs_best:
        cis["dnll_best_baseline_minus_req"] = [vs_best["lo"], vs_best["hi"]]
    return ("PASS" if ok else "FAIL"), metrics, cis, ("H3 met" if ok else "H3 not met: " + ",".join(k for k, v in checks.items() if not v)), {}


def g_review(node, P):
    fam = node.split("_")[1] if "_" in node else None
    if node == "R03N":
        p = os.path.join(TRACK, "state", "novelty", "R03N_AUDIT.md")
        return "NEEDS_REVIEW", {"audit_file": os.path.exists(p), "audit_head": open(p).read()[:1500] if os.path.exists(p) else None}, {}, \
            "novelty audit requires reviewer decision", {}
    if node.startswith("RG_"):
        parts = ["R03", "R05", "R06", "R07", "R08", "R09"]
        ev = {f"{x}_{fam}": (evidence_of(f"{x}_{fam}") or {}).get("status") for x in parts}
        ev["R03N"] = (evidence_of("R03N") or {}).get("status")
        return "NEEDS_REVIEW", {"component_status": ev}, {}, "local family gate: reviewer must check H1-H5 evidence", {}
    if node.startswith("R18_"):
        e = evidence_of(f"R05_{fam}")
        if not e or e.get("status") not in ("PASS", "FAIL"):
            return "BLOCKED", {}, {}, "R05 not terminal; no trigger evaluation possible", {}
        trig = e.get("status") == "FAIL" and e.get("metric_summary", {}).get("R18_trigger")
        return "NEEDS_REVIEW", {"trigger_verified": bool(trig), "proposed": "OPEN" if trig else "NOT_APPLICABLE"}, {}, \
            "R18 trigger present (capacity yes, student no)" if trig else "R05 passed or capacity absent: propose NOT_APPLICABLE", {}
    if node.startswith("R19_"):
        e = evidence_of(f"R07_{fam}")
        if not e:
            return "BLOCKED", {}, {}, "R07 not terminal", {}
        return "NEEDS_REVIEW", {"r07_status": e.get("status")}, {}, "reviewer must verify load-failure-with-transfer trigger", {}
    return None


def main(node, root):
    P, ppath = prereg()
    st, metrics, cis, reason, sel = "BLOCKED", {}, {}, "", {}
    sh = shards(root, node)
    try:
        if P is None:
            reason = "missing PREREG thresholds"
        else:
            rv = g_review(node, P)
            if rv is not None:
                st, metrics, cis, reason, sel = rv
            elif not sh:
                reason = f"no DONE shards for {node} under {root}"
            else:
                base, fam = (node.split("_") + [None])[:2]
                fn = {"R01": lambda: g_r01(sh, P), "R02": lambda: g_r02(sh, P, fam), "R03": lambda: g_r03(sh, P, fam),
                      "R04": lambda: g_r04(sh, P, fam), "R05": lambda: g_r05(sh, P, fam), "R06": lambda: g_r06(sh, P, fam)}.get(base)
                if fn is None:
                    reason = f"no gate evaluator for {node} in this release"
                else:
                    st, metrics, cis, reason, sel = fn()
    except Exception as e:  # noqa: BLE001
        st, reason = "BLOCKED", f"gate error {type(e).__name__}: {e}"[:400]
    import hashlib
    inputs = {}
    for d, meta in sh:
        mp = os.path.join(d, "meta.json")
        inputs[os.path.basename(os.path.dirname(d))] = hashlib.sha256(open(mp, "rb").read()).hexdigest()
    ev = {"track": "REQ", "job_id": node, "candidate_version": (P or {}).get("candidate_version", "unknown"),
          "status": st if st in EVID_STATUS else "BLOCKED", "gate_status": st,
          "threshold_version": (P or {}).get("threshold_version", "missing"), "input_hashes": inputs,
          "run_manifest_refs": [os.path.relpath(d, root) for d, _ in sh], "metric_summary": metrics,
          "confidence_intervals": cis, "decision_reason": reason, "reviewer": "gates.py (automatic; NEEDS_REVIEW -> orchestrator)",
          "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "code_commit": os.environ.get("QTRI_CODE_SHA", "uncommitted")}
    os.makedirs(os.path.join(TRACK, "state", "evidence"), exist_ok=True)
    json.dump(ev, open(os.path.join(TRACK, "state", "evidence", f"{node}.json"), "w"), indent=1, default=float)
    if sel:
        cur = load_sel(); cur.update(sel)
        json.dump(cur, open(os.path.join(TRACK, "state", "selections.json"), "w"), indent=1, default=float)
    print(json.dumps({"node": node, "status": st, "evidence": ev, "selections": sel}, default=float))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
