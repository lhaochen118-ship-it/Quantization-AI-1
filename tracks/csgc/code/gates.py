"""CSGC gates: python gates.py <NODE> <results_root> -> last stdout line = JSON {node,status,evidence,selections}.
Thresholds are those of state/PREREG.md (threshold_version csgc-prereg-v1); never loosened here."""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

THRESHOLD_VERSION = "csgc-prereg-v1"
TH = {
    "A-G2": {"identity_relerr": 1e-9, "oracle_captured": 0.70, "pooled_gain": 0.05, "lcb_level": 0.05,
             "strata_rho": 0.05, "strata_min_n": 20, "strata_min_pass": 2, "harmful_acc_max": 0.25,
             "stability_min_gain": -0.01, "max_rounds": 128,
             "controls": ["rtn", "static_calib", "sc_separate", "shuffled"]},
    "A-G3": {"gain": 0.05, "docs_positive_frac": 0.75, "nll_rel_max": 0.01, "bs_code_mismatch": 1e-4,
             "bs_nll_rel": 1e-4, "controls": ["rtn", "static_calib", "sc_separate", "shuffled"]},
}
NODE_TH = {"A1_01": "A-G2", "A2_01": "A-G3"}
CAND = "csgc-v1"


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


def jl(dirs, pattern):
    r = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, pattern))):
            with open(p) as f:
                r += [json.loads(x) for x in f if x.strip()]
    for x in r:  # A1 synthetic doc ids repeat across regimes/cells (same model/doc seeds): make them unique
        tag = x.get("knob") or x.get("cell")
        if tag and not str(x["doc"]).startswith(tag + ":"):
            x["doc"] = f"{tag}:{x['doc']}"
    return r


def boot_gain(base, cand, n_boot=10000, seed=17, clusters=None):
    """Paired relative gain 1 - sum(cand)/sum(base) (= ratio of means); bootstrap over clusters (default: items).
    Returns point, one-sided 95% LCB (5% quantile), two-sided 95% CI, p_le0."""
    b, c = np.asarray(base, float), np.asarray(cand, float)
    if len(b) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    if clusters is None:
        idx = rng.integers(0, len(b), size=(n_boot, len(b)))
        bs, cs = b[idx].sum(1), c[idx].sum(1)
    else:
        cl = np.asarray(clusters)
        u = np.unique(cl)
        B_ = np.array([b[cl == x].sum() for x in u])
        C_ = np.array([c[cl == x].sum() for x in u])
        idx = rng.integers(0, len(u), size=(n_boot, len(u)))
        bs, cs = B_[idx].sum(1), C_[idx].sum(1)
    g = 1 - cs / bs
    return {"n": int(len(b)), "gain": float(1 - c.sum() / b.sum()), "lcb95_1s": float(np.quantile(g, 0.05)),
            "lo": float(np.quantile(g, 0.025)), "hi": float(np.quantile(g, 0.975)), "p_le0": float((g <= 0).mean()),
            "base_mean": float(b.mean()), "cand_mean": float(c.mean())}


def by_arm(rows, arm, key="nmse_proj"):
    return {r["doc"]: r[key] for r in rows if r["arm"] == arm}


def contrast(rows, ctrl, cand="csgc", key="nmse_proj"):
    b, c = by_arm(rows, ctrl, key), by_arm(rows, cand, key)
    docs = sorted(set(b) & set(c))
    return boot_gain([b[d] for d in docs], [c[d] for d in docs])


def strongest(rows, arms, key="nmse_proj"):
    means = {}
    for a in arms:
        v = list(by_arm(rows, a, key).values())
        if v:
            means[a] = float(np.mean(v))
    return min(means, key=means.get), means


def holm(ps, alpha=0.05):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    rej = [False] * len(ps)
    k = len(ps)
    for j, i in enumerate(order):
        if ps[i] < alpha / (k - j):
            rej[i] = True
        else:
            break
    return rej


def strata(rows, th):
    """A-G2(b): instance-level (doc, layer, kv-head) head-local NMSE by pre-treatment fit-row cross ratio."""
    cs = [r for r in rows if r["arm"] == "csgc"]
    other = {(r["doc"], r["arm"]): r for r in rows if r["arm"] in ("static_calib", "sc_separate")}
    inst = {"neg": [], "zero": [], "pos": []}
    for r in cs:
        H = len(r["lh_err"][0])
        pre = r["pre"]
        for n in range(len(pre["ek"])):
            l, h = divmod(n, H)
            den = pre["ek"][n] + pre["ev"][n]
            rho = pre["cross"][n] / den if den > 0 else 0.0
            s = "neg" if rho < -th["strata_rho"] else ("pos" if rho > th["strata_rho"] else "zero")
            v = lambda rr: rr["lh_err"][l][h] / max(rr["lh_sig"][l][h], 1e-30)
            inst[s].append({"doc": r["doc"], "rho": rho, "csgc": v(r), "static_calib": v(other[(r["doc"], "static_calib")]),
                            "sc_separate": v(other[(r["doc"], "sc_separate")])})
    out, ps, keys = {}, [], []
    for s, xs in inst.items():
        o = {"n": len(xs)}
        if len(xs) >= th["strata_min_n"]:
            m = {a: float(np.mean([x[a] for x in xs])) for a in ("static_calib", "sc_separate")}
            ctrl = min(m, key=m.get)
            o.update(control=ctrl, control_means=m, **boot_gain([x[ctrl] for x in xs], [x["csgc"] for x in xs],
                                                                clusters=[x["doc"] for x in xs]))
            ps.append(o["p_le0"])
            keys.append(s)
        out[s] = o
    rej = holm(ps)
    for s, r_ in zip(keys, rej):
        out[s]["holm_reject"] = bool(r_)
    ok = len(keys) >= th["strata_min_pass"] and sum(rej) >= th["strata_min_pass"]
    return ok, out


def harmful(rows, arm="csgc"):
    acc = sum(r.get("acc_with_future", 0) for r in rows if r["arm"] == arm)
    h = sum(r.get("harmful_acc", 0) for r in rows if r["arm"] == arm)
    prop = sum(r.get("proposals", 0) for r in rows if r["arm"] == arm)
    hany = sum(r.get("harmful_if_always", 0) for r in rows if r["arm"] == arm)
    return {"accepted": acc, "harmful_accepted": h, "harmful_acc_frac": h / acc if acc else 0.0,
            "proposals": prop, "harmful_if_always_frac": hany / prop if prop else None,
            "accept_rate": acc / prop if prop else None}


def g_a1(dirs):
    th = TH["A-G2"]
    t09 = jl(dirs, "a1_t09_*.jsonl")
    t10 = jl(dirs, "a1_t10*.jsonl")
    sh = jl(dirs, "a1_t12_shift.jsonl")
    orc = jl(dirs, "a1_t11_oracle.jsonl")
    inv = json.load(open(glob.glob(os.path.join(dirs[0], "a1_t12_invariants.json"))[0]))
    allrows = t09 + t10 + sh
    ms, ci = {}, {}
    # G2.1 correctness
    caps = [r["captured"] for r in orc if r["captured"] is not None]
    g21 = {"identity_relerr_max": max([inv["identity_relerr_max"]] + [r["identity_relerr"] for r in allrows]),
           "legal_all": all(r["legal"] for r in orc) and all(r["max_absdz"] <= 1 for r in allrows),
           "deterministic": inv["determinism_maxdiff"] == 0.0 and all(r["deterministic"] for r in orc),
           "monotone": all(r["monotone"] for r in orc) and all(r.get("jfit_ratio", 0) <= 1 + 1e-12 for r in allrows),
           "fallback_exact": inv["fallback_maxdiff"] == 0.0 and inv["rejected_code_mismatch"] == 0,
           "future_invariance": inv["future_maxdiff"] == 0.0 and inv["future_acc_mismatch"] == 0,
           "probe_violations": inv["probe_violations"] + sum(r["probe_violations"] for r in allrows),
           "pack_parity_max": inv["pack_parity_max"], "payload_identical": inv["payload_identical"]}
    ok21 = (g21["identity_relerr_max"] <= th["identity_relerr"] and g21["legal_all"] and g21["deterministic"]
            and g21["monotone"] and g21["fallback_exact"] and g21["future_invariance"] and g21["probe_violations"] == 0
            and g21["pack_parity_max"] == 0.0 and g21["payload_identical"])
    ms["G2.1_correctness"] = dict(g21, pass_=ok21)
    # G2.2 oracle
    g22 = {"n_eval": len(caps), "mean_captured": float(np.mean(caps)), "min_captured": float(np.min(caps)),
           "exact_opt_frac": float(np.mean([c > 1 - 1e-9 for c in caps]))}
    ok22 = g22["mean_captured"] >= th["oracle_captured"] and all(r["legal"] for r in orc)
    ms["G2.2_oracle"] = dict(g22, pass_=ok22)
    # G2.3 feasible region
    ctrl, means = strongest(t09, th["controls"])
    pooled = contrast(t09, ctrl)
    ok23a = pooled["gain"] >= th["pooled_gain"] and pooled["lcb95_1s"] > 0
    ok23b, st = strata(t09, th)
    ms["G2.3_feasible"] = {"strongest_control": ctrl, "arm_means_nmse_proj": {a: float(np.mean(list(by_arm(t09, a).values())))
                                                                          for a in sorted({r["arm"] for r in t09})},
                           "pooled": pooled, "pass_a": ok23a, "strata": st, "pass_b": ok23b}
    per_knob = {}
    for k in ("pos", "zero", "neg"):
        rk = [r for r in t09 if r["knob"] == k]
        c_k, m_k = strongest(rk, th["controls"])
        per_knob[k] = {"control": c_k, "vs_control": contrast(rk, c_k), "vs_static_calib": contrast(rk, "static_calib"),
                       "csgc_accept_rate": harmful(rk)["accept_rate"],
                       "cross_static_calib": float(np.mean([r["cross"] for r in rk if r["arm"] == "static_calib"])),
                       "cross_csgc": float(np.mean([r["cross"] for r in rk if r["arm"] == "csgc"]))}
    ci["per_knob"] = per_knob
    ci["diagnostics"] = {"coupled_rtn_vs_rtn": contrast(t09, "rtn", "coupled_rtn"),
                         "coupled_rtn_vs_static_calib": contrast(t09, "static_calib", "coupled_rtn"),
                         "csgc_vs_csgc_noval": contrast(t09, "csgc_noval", "csgc"),
                         "csgc_vs_sc_separate": contrast(t09, "sc_separate"), "csgc_vs_shuffled": contrast(t09, "shuffled"),
                         "csgc_vs_static_calib": contrast(t09, "static_calib"),
                         "sc_separate_vs_static_calib": contrast(t09, "static_calib", "sc_separate"),
                         "accept_rates": {a: harmful(t09, a)["accept_rate"] for a in ("sc_separate", "csgc", "shuffled", "coupled_rtn")}}
    # G2.4 false acceptance
    h09, hsh = harmful(t09), harmful(sh)
    ok24 = h09["harmful_acc_frac"] <= th["harmful_acc_max"] and hsh["harmful_acc_frac"] <= th["harmful_acc_max"]
    ms["G2.4_false_accept"] = {"t09": h09, "shift": hsh, "shuffled_t09": harmful(t09, "shuffled"),
                               "noval_t09": harmful(t09, "csgc_noval"), "pass_": ok24}
    # G2.5 stability
    cells = {}
    for c in sorted({r["cell"] for r in t10}):
        rc = [r for r in t10 if r["cell"] == c]
        cells[c] = {"vs_static_calib": contrast(rc, "static_calib"), "vs_sc_separate": contrast(rc, "sc_separate"),
                    "noval_vs_static_calib": contrast(rc, "static_calib", "csgc_noval"), "accept": harmful(rc)}
    cells["shift"] = {"vs_static_calib": contrast(sh, "static_calib"), "vs_sc_separate": contrast(sh, "sc_separate"),
                      "noval_vs_static_calib": contrast(sh, "static_calib", "csgc_noval"), "accept": hsh}
    worst = min(v["vs_static_calib"]["gain"] for v in cells.values())
    ok25 = worst >= th["stability_min_gain"] and all(r["max_absdz"] <= 1 for r in allrows) and \
        all(r["rounds_max"] <= th["max_rounds"] for r in allrows)
    ms["G2.5_stability"] = {"worst_cell_gain_vs_static_calib": worst, "pass_": ok25}
    ci["t10_cells"] = cells
    ms["encode_s_mean"] = {a: float(np.mean([r["encode_s"] for r in t09 if r["arm"] == a])) for a in sorted({r["arm"] for r in t09})}
    ok = ok21 and ok22 and ok23a and ok23b and ok24 and ok25
    why = (f"G2.1 {ok21} G2.2 {ok22} (captured {g22['mean_captured']:.3f}) G2.3a {ok23a} (pooled gain {pooled['gain']:+.4f} "
           f"LCB {pooled['lcb95_1s']:+.4f} vs {ctrl}) G2.3b {ok23b} G2.4 {ok24} (harmful {h09['harmful_acc_frac']:.3f}/"
           f"{hsh['harmful_acc_frac']:.3f}) G2.5 {ok25} (worst {worst:+.4f})")
    return ("PASS" if ok else "FAIL"), ms, ci, why, {}


def g_a2(dirs):
    th = TH["A-G3"]
    rows = jl(dirs, "a2_traces.jsonl")
    ho = [r for r in rows if r["split"] == "heldout"]
    ctrl, means = strongest(ho, th["controls"])
    prim = contrast(ho, ctrl)
    b, c = by_arm(ho, ctrl), by_arm(ho, "csgc")
    pos = [1 - c[d] / b[d] > 0 for d in sorted(set(b) & set(c))]
    nll = jl(dirs, "a2_nll.jsonl")
    nl = {}
    for src in ("c4val0-heldout", "wikitext2-val"):
        m = {a: float(np.mean([r["nll"] for r in nll if r["arm"] == a and r["src"] == src])) for a in ("static_calib", "csgc")}
        nl[src] = {"means": m, "rel": m["csgc"] / m["static_calib"] - 1}
    inv = json.load(open(glob.glob(os.path.join(dirs[0], "a2_invariants.json"))[0]))
    ok_nll = all(v["rel"] <= th["nll_rel_max"] for v in nl.values())
    ok_inv = (inv["payload_identical"] and inv["pack_parity_max"] == 0.0 and inv["probe_violations"] == 0
              and inv["future_maxdiff"] == 0.0 and inv["old_overlap"] == 0 and inv["frozen_ids_match"])
    bs = inv["bs_parity"]
    valid = bs["code_mismatch_frac"] <= th["bs_code_mismatch"] and bs["nll_rel_maxdiff"] <= th["bs_nll_rel"]
    ok = prim["gain"] >= th["gain"] and np.mean(pos) >= th["docs_positive_frac"] and ok_nll and ok_inv
    ms = {"strongest_control": ctrl, "means": means, "primary": prim, "docs_positive": int(sum(pos)), "n_docs": len(pos),
          "nll": nl, "invariants": inv,
          "val_docs_vs_static_calib": contrast([r for r in rows if r["split"] == "val"], "static_calib")}
    ci = {a: contrast(ho, a) for a in th["controls"]}
    status = "PASS" if ok else "FAIL"
    if not valid:
        status = "BLOCKED"
    why = (f"heldout gain {prim['gain']:+.4f} vs {ctrl}; docs positive {sum(pos)}/{len(pos)}; nll rel "
           f"{ {k: round(v['rel'], 5) for k, v in nl.items()} }; invariants {ok_inv}; bs-parity valid {valid}")
    return status, ms, ci, why, {}


GATES = {"A1_01": g_a1, "A2_01": g_a2}


def main(node, root):
    sh = shards(node, root)
    refs = [os.path.join(d, "meta.json") for d, _ in sh]
    hashes = {}
    for d, meta in sh:
        for f, h in meta.get("artifacts", {}).items():
            hashes[f"{meta.get('job_id')}/{f}"] = h
    if node not in GATES:
        status, ms, ci, why, sel = "BLOCKED", {}, {}, f"no automated gate for {node} (review node)", {}
    elif not sh:
        status, ms, ci, why, sel = "BLOCKED", {}, {}, f"no DONE shard output for {node} under {root}", {}
    else:
        try:
            status, ms, ci, why, sel = GATES[node]([d for d, _ in sh])
        except (KeyError, ValueError, ZeroDivisionError, OSError, IndexError, StopIteration) as e:
            status, ms, ci, why, sel = "BLOCKED", {}, {}, f"evidence incomplete/unreadable: {type(e).__name__}: {e}", {}
    prereg = os.path.join(track_root(), "state", "PREREG.md")
    ev = {"track": "CSGC", "job_id": ",".join(sorted(m.get("job_id") or "" for _, m in sh)) or node, "node": node,
          "candidate_version": CAND, "status": status, "threshold_version": THRESHOLD_VERSION,
          "prereg_found": os.path.exists(prereg) and THRESHOLD_VERSION in open(prereg).read(),
          "thresholds": TH.get(NODE_TH.get(node, ""), {}), "input_hashes": hashes, "run_manifest_refs": refs,
          "metric_summary": ms, "confidence_intervals": ci, "decision_reason": why,
          "reviewer": "gates.py (automated) — agent review required for NEEDS_REVIEW/BLOCKED",
          "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ev_dir = os.path.join(track_root(), "state", "evidence")
    os.makedirs(ev_dir, exist_ok=True)
    with open(os.path.join(ev_dir, f"{node}.json"), "w") as f:
        json.dump(ev, f, indent=1, default=float)
    print(json.dumps({"node": node, "status": status, "evidence": ev, "selections": sel}, default=float))
    return status


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(json.dumps({"node": None, "status": "BLOCKED", "evidence": {"decision_reason": "usage: gates.py NODE ROOT"}}))
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])
