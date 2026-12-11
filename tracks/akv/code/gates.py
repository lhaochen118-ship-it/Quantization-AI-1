"""AKV gates: python gates.py <NODE> <results_root>  -> last stdout line = JSON {node,status,evidence,selections}.
Thresholds are the preregistered ones in state/PREREG.md (threshold_version below); never loosened here."""
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from akv.stats import rel_gain, mean_ci  # noqa: E402

THRESHOLD_VERSION = "akv-prereg-v1"
TH = {
    "A01": {"all_checks": True},
    "A02": {"ref_top1": 0.99, "ref_rel_ppl": 0.005, "inc_top1": 0.99, "inc_rel_ppl": 0.005, "gen_sim_consistency": 0.95,
            "kivi4_ppl_rise": 0.05, "parity_max": 0.0, "nofuture_max_diff": 0.0},
    "A03": {"bits_required": [2, 3, 4], "identity_relerr": 1e-3, "materiality": 0.02, "primary_bits": 2},
    "A04": {"bits": 2, "ridge_gain": 0.10, "ridge_lam": 1e-2, "discrete_gain": 0.05},
    "A05": {"bits": 2, "gain": 0.10, "controls": ["separate", "origkey", "static_calib"]},
    "A06": {"bits": 2, "gain": 0.05, "p95_rise": 0.10, "controls": ["separate", "origkey"]},
}
REVIEW_NODES = {"K08", "KG_Q", "KG_L", "KG_ALL"}
FAMILY_GATES = {"KG_Q": ["K05_Q", "K06_Q", "K07_Q", "K09R_Q", "K08"], "KG_L": ["K05_L", "K06_L", "K07_L", "K09R_L", "K08"],
                "KG_ALL": ["KG_Q", "KG_L"]}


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


def rows(dirs, pattern):
    r = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, pattern))):
            with open(p) as f:
                r += [json.loads(x) for x in f if x.strip()]
    return r


def by_arm(rs, arm, key="nmse"):
    d = {x["doc"]: x[key] for x in rs if x["arm"] == arm}
    return d


def paired(rs, base, cand, key="nmse"):
    b, c = by_arm(rs, base, key), by_arm(rs, cand, key)
    docs = sorted(set(b) & set(c))
    strata = [next(x["src"] for x in rs if x["doc"] == dd) for dd in docs]
    return rel_gain([b[x] for x in docs], [c[x] for x in docs], strata=strata)


def strongest(rs, arms):
    means = {}
    for a in arms:
        v = list(by_arm(rs, a).values())
        if v:
            means[a] = sum(v) / len(v)
    return (min(means, key=means.get), means) if means else (None, means)


# ------------------------------------------------------------------------------------------------- node gates
def g_k01(dirs):
    t = json.load(open(os.path.join(dirs[0], "tests.json")))
    bad = [c["check"] for c in t["checks"] if not c["pass"]]
    return ("PASS" if t["all_pass"] else "FAIL"), {"n_checks": len(t["checks"]), "failed": bad}, {}, \
        "all A01 checks pass" if t["all_pass"] else f"failed checks: {bad}", {}


def g_k02(dirs):
    th = TH["A02"]
    tf = rows(dirs, "k02_tf.jsonl")
    gen = rows(dirs, "k02_gen.jsonl")
    nf = json.load(open(os.path.join(dirs[0], "k02_nofuture.json")))
    import math
    ref = [x for x in tf if x["codec"] == "sdpa_native"]
    ref_top1 = sum(x["top1_agree_ref"] for x in ref) / len(ref)
    ref_ppl = max(abs(math.exp(x["nll_ref_akv"] - x["nll"]) - 1) for x in ref)
    inc = [x for x in tf if "inc_nll" in x]
    inc_top1 = min(x["inc_top1_agree_sim"] for x in inc)
    inc_ppl = max(abs(math.exp(x["inc_nll"] - x["nll"]) - 1) for x in inc)
    inc_par = max(x["inc_parity_max"] for x in inc)
    inc_res = all(x["inc_resid_max"] <= x["resid_limit"] for x in inc)
    inc_bytes = all(x["inc_bytes"] == x["formula_bytes"] for x in inc)
    gen_cons = sum(x["sim_consistency"] for x in gen) / len(gen)
    gen_ok = all(x["parity_max"] <= th["parity_max"] and x["resid_max"] <= x["resid_limit"] for x in gen if x["codec"] != "fp")
    fp = {(x["doc"], x["T"]): x["nll"] for x in tf if x["codec"] == "fp"}
    summ = {}
    for cname in sorted({x["codec"] for x in tf} - {"sdpa_native"}):
        for T in sorted({x["T"] for x in tf}):
            v = [math.exp(x["nll"] - fp[(x["doc"], T)]) - 1 for x in tf if x["codec"] == cname and x["T"] == T]
            summ[f"{cname}@{T}_ppl_rise"] = sum(v) / len(v)
    k4 = max(v for k, v in summ.items() if k.startswith("kivi4@"))
    checks = {"ref_top1": ref_top1 >= th["ref_top1"], "ref_rel_ppl": ref_ppl <= th["ref_rel_ppl"],
              "inc_top1": inc_top1 >= th["inc_top1"], "inc_rel_ppl": inc_ppl <= th["inc_rel_ppl"],
              "packed_parity": inc_par <= th["parity_max"], "no_retained_fp": inc_res and gen_ok, "bytes_match": inc_bytes,
              "gen_consistency": gen_cons >= th["gen_sim_consistency"], "kivi4_sanity": k4 <= th["kivi4_ppl_rise"],
              "no_future": nf["violations"] == 0 and nf["max_diff"] <= th["nofuture_max_diff"]}
    ok = all(checks.values())
    ms = dict(summ, ref_top1=ref_top1, ref_rel_ppl_max=ref_ppl, inc_top1_min=inc_top1, inc_rel_ppl_max=inc_ppl,
              gen_sim_consistency=gen_cons, nofuture=nf, checks=checks)
    return ("PASS" if ok else "FAIL"), ms, {}, "A02 " + ("all checks pass" if ok else f"failed: {[k for k, v in checks.items() if not v]}"), {}


def _k03_doc(x):
    s = lambda k: sum(sum(r) for r in x[k])
    return {"abs_cross_ratio": s("abs_cross") / max(s("ek") + s("ev_given_k"), 1e-30),
            "cross_ratio": s("cross") / max(s("ek") + s("ev_given_k"), 1e-30),
            "joint_vs_matched": s("joint") / max(s("ek") + s("ev_only"), 1e-30) - 1,
            "cond_vs_uncond_v": s("ev_given_k") / max(s("ev_only"), 1e-30) - 1}


def g_k03(dirs):
    th = TH["A03"]
    rs = rows(dirs, "k03_b*.jsonl")
    bits = sorted({x["bits"] for x in rs})
    ms, ci = {"bits_present": bits}, {}
    ident = max(x["identity_relerr"] for x in rs)
    ms["identity_relerr_max"] = ident
    dirs_sign = {}
    for b in bits:
        for st in ("dev", "mech"):
            dd = [_k03_doc(x) for x in rs if x["bits"] == b and x["set"] == st]
            for k in ("abs_cross_ratio", "cross_ratio", "joint_vs_matched", "cond_vs_uncond_v"):
                ci[f"b{b}_{st}_{k}"] = mean_ci([d[k] for d in dd])
            # per-head atlas summary: fraction of (layer, head) with negative pooled cross
            neg = tot = 0
            for x in (x for x in rs if x["bits"] == b and x["set"] == st):
                for row in x["cross"]:
                    neg += sum(1 for v in row if v < 0)
                    tot += len(row)
            ms[f"b{b}_{st}_frac_headdoc_neg_cross"] = neg / max(tot, 1)
    pb = th["primary_bits"]
    ok_bits = all(b in bits for b in th["bits_required"])
    d, m = ci.get(f"b{pb}_dev_joint_vs_matched", {}), ci.get(f"b{pb}_mech_joint_vs_matched", {})
    excl = lambda c: c.get("n", 0) > 0 and (c["lo"] > 0 or c["hi"] < 0)
    same_sign = excl(d) and excl(m) and (d["mean"] > 0) == (m["mean"] > 0)
    material = same_sign and min(abs(d["mean"]), abs(m["mean"])) >= th["materiality"]
    ok = ok_bits and ident <= th["identity_relerr"] and same_sign and material
    why = (f"identity {ident:.2e}; 2-bit joint/matched-1 dev {d.get('mean', float('nan')):+.4f} [{d.get('lo', 0):+.4f},{d.get('hi', 0):+.4f}],"
           f" mech {m.get('mean', float('nan')):+.4f} [{m.get('lo', 0):+.4f},{m.get('hi', 0):+.4f}]; bits {bits}")
    return ("PASS" if ok else "FAIL"), ms, ci, why, {}


def g_k04(dirs):
    th = TH["A04"]
    rs = [x for x in rows(dirs, "k04_b*.jsonl") if x["bits"] == th["bits"]]
    ms, ci, best = {}, {}, None
    for m in sorted({x["m"] for x in rs if x["m"]}):
        sub = [x for x in rs if x["m"] in (0, m)]
        tag = lambda x: x["arm"] if x["arm"] != "ridge" else f"ridge{x.get('ridge_lam')}"
        sub = [dict(x, arm=tag(x)) for x in sub]
        for arm in sorted({x["arm"] for x in sub} - {"rtn"}):
            ci[f"m{m}_{arm}_vs_rtn"] = paired(sub, "rtn", arm)
        ci[f"m{m}_coupled_vs_separate"] = paired(sub, "separate", "coupled")
        cp = [x for x in sub if x["arm"] == "coupled" and "erank_mean" in x]
        if cp:
            ms[f"m{m}_erank_mean"] = sum(x["erank_mean"] for x in cp) / len(cp)
            ms[f"m{m}_cond_median"] = sorted(x["cond_median"] for x in cp)[len(cp) // 2]
        an = [x for x in sub if x["arm"] == "coupled"]
        ms[f"m{m}_anchor_vs_heldout_coupled"] = {"anchor_obj_final": sum(x["anchor_obj_final"] for x in an) / len(an),
                                                 "anchor_obj_rtn": sum(x["anchor_obj_rtn"] for x in an) / len(an)}
        r, dsc = ci.get(f"m{m}_ridge{th['ridge_lam']}_vs_rtn", {}), ci[f"m{m}_coupled_vs_rtn"]
        rr, dd = r.get("gain", -1), dsc.get("gain", -1)
        ms[f"m{m}_oracle_gap"] = rr - dd
        passes = r and rr >= th["ridge_gain"] and r["lo"] > 0 and dd >= th["discrete_gain"] and dsc["lo"] > 0
        ms[f"m{m}_pass"] = bool(passes)
        if passes and (best is None or dd > best[1]):
            best = (m, dd)
    ok = best is not None
    sel = {}
    if ok:
        sel["K04_" + ("Q" if "_Q" in NODE else "L") + ".m"] = best[0]
    why = f"best m={best[0]} discrete held-out gain {best[1]:.3f}" if ok else "no m meets ridge>=10% & discrete>=5% with CI>0"
    return ("PASS" if ok else "FAIL"), ms, ci, why, sel


def g_k05(dirs):
    th = TH["A05"]
    rs = [x for x in rows(dirs, "k05_b*.jsonl") if x["bits"] == th["bits"]]
    ctrl, means = strongest(rs, th["controls"])
    ci = {f"coupled_vs_{a}": paired(rs, a, "coupled") for a in ("rtn", "separate", "origkey", "static_calib", "joint",
                                                                 "ridgepolish", "shuffled")}
    for a in ("coupled_l0.01", "coupled_l0.1", "ridgepolish", "joint", "shuffled", "separate", "static_calib"):
        ci[f"{a}_vs_rtn"] = paired(rs, "rtn", a)
    prim = ci[f"coupled_vs_{ctrl}"]
    viol = sum(x.get("probe_violations", 0) for x in rs)
    bytes_ok = all(os.path.exists(os.path.join(d, "bytes.json")) for d in dirs)
    ok = prim.get("gain", -1) >= th["gain"] and prim.get("lo", -1) > 0 and viol == 0 and bytes_ok
    ms = {"strongest_control": ctrl, "control_means": means, "primary": prim, "probe_violations": viol,
          "joint_beats_coupled": ci["coupled_vs_joint"].get("gain", 0) < 0,
          "encode_s_mean": {a: sum(x["encode_s"] for x in rs if x["arm"] == a) / max(1, sum(1 for x in rs if x["arm"] == a))
                            for a in sorted({x["arm"] for x in rs})}}
    why = f"coupled vs strongest same-grid control ({ctrl}): gain {prim.get('gain', float('nan')):.4f} CI [{prim.get('lo', 0):.4f},{prim.get('hi', 0):.4f}]"
    return ("PASS" if ok else "FAIL"), ms, ci, why, {}


def g_k06(dirs):
    th = TH["A06"]
    rs = [x for x in rows(dirs, "k06_mech_b*.jsonl") if x["bits"] == th["bits"]]
    sh = [x for x in rows(dirs, "k06_shift_b*.jsonl") if x["bits"] == th["bits"]]
    if not rs:
        return "BLOCKED", {}, {}, "no mech-holdout shard output", {}
    ctrl, means = strongest(rs, th["controls"])
    prim = paired(rs, ctrl, "coupled")
    plc = paired(rs, "shuffled", "coupled")
    p95c = sum(by_arm(rs, "coupled", "p95").values()) / len(by_arm(rs, "coupled", "p95"))
    p95s = sum(by_arm(rs, ctrl, "p95").values()) / len(by_arm(rs, ctrl, "p95"))
    rise = p95c / p95s - 1
    leak = sum(x["future_probe_blocks"] for x in rs if x["policy"] != "oracle")
    ci = {"coupled_vs_" + ctrl: prim, "coupled_vs_shuffled": plc,
          "coupled_vs_rtn": paired(rs, "rtn", "coupled"), "oracle_vs_coupled": paired(rs, "coupled", "coupled_oracle"),
          "random_vs_coupled": paired(rs, "coupled", "coupled_random"),
          "historical_vs_coupled": paired(rs, "coupled", "coupled_historical"),
          "separate_oracle_vs_separate": paired(rs, "separate", "separate_oracle")}
    if sh:
        sc, _ = strongest(sh, th["controls"])
        ci["shift_coupled_vs_" + sc] = paired(sh, sc, "coupled")
        ci["shift_coupled_vs_rtn"] = paired(sh, "rtn", "coupled")
    ok = prim.get("gain", -1) >= th["gain"] and prim.get("lo", -1) > 0 and rise <= th["p95_rise"] and plc.get("lo", -1) > 0 and leak == 0
    ms = {"strongest_control": ctrl, "control_means": means, "p95_rise_vs_control": rise, "causal_future_leaks": leak,
          "n_shift_docs": len({x["doc"] for x in sh})}
    why = (f"causal coupled vs {ctrl}: gain {prim.get('gain', float('nan')):.4f} CI [{prim.get('lo', 0):.4f},{prim.get('hi', 0):.4f}];"
           f" p95 rise {rise:+.3f}; placebo gap CI lo {plc.get('lo', float('nan')):.4f}")
    return ("PASS" if ok else "FAIL"), ms, ci, why, {}


def g_review(node, root):
    ev_dir = os.path.join(track_root(), "state", "evidence")
    summ = {}
    for dep in FAMILY_GATES.get(node, []):
        p = os.path.join(ev_dir, f"{dep}.json")
        if os.path.exists(p):
            e = json.load(open(p))
            summ[dep] = {"status": e.get("status"), "reason": e.get("decision_reason", "")[:400]}
        else:
            summ[dep] = {"status": "MISSING"}
    if node == "K08":
        p = os.path.join(ev_dir, "K08.json")
        if os.path.exists(p):
            e = json.load(open(p))
            summ["K08"] = {"status": e.get("status"), "reason": e.get("decision_reason", "")[:600]}
    return "NEEDS_REVIEW", summ, {}, "gate node: orchestrating agent must review evidence summary", {}


GATES = {"K01": g_k01, "K02": g_k02, "K03_Q": g_k03, "K03_L": g_k03, "K04_Q": g_k04, "K04_L": g_k04,
         "K05_Q": g_k05, "K05_L": g_k05, "K06_Q": g_k06, "K06_L": g_k06}
NODE = ""


def main(node, root):
    global NODE
    NODE = node
    sh = shards(node, root)
    refs = [os.path.join(d, "meta.json") for d, _ in sh]
    hashes = {}
    for d, meta in sh:
        for f, h in meta.get("artifacts", {}).items():
            hashes[f"{meta.get('job_id') or os.path.basename(os.path.dirname(d))}/{f}"] = h
    if node in REVIEW_NODES:
        status, ms, ci, why, sel = g_review(node, root)
    elif node not in GATES:
        status, ms, ci, why, sel = "BLOCKED", {}, {}, f"no gate implemented for {node} in this release", {}
    elif not sh:
        status, ms, ci, why, sel = "BLOCKED", {}, {}, f"no DONE shard output for {node} under {root}", {}
    else:
        try:
            status, ms, ci, why, sel = GATES[node]([d for d, _ in sh])
        except (KeyError, ValueError, ZeroDivisionError, OSError, StopIteration) as e:
            status, ms, ci, why, sel = "BLOCKED", {}, {}, f"evidence incomplete/unreadable: {type(e).__name__}: {e}", {}
    prereg = os.path.join(track_root(), "state", "PREREG.md")
    prereg_ok = os.path.exists(prereg) and THRESHOLD_VERSION in open(prereg).read()
    ev = {"track": "AKV", "job_id": ",".join(sorted(m.get("job_id") or "" for _, m in sh)) or node, "node": node,
          "candidate_version": "akv-v1-causal-conditional-vcode", "status": status, "threshold_version": THRESHOLD_VERSION,
          "prereg_found": prereg_ok, "thresholds": TH.get({"K01": "A01", "K02": "A02", "K03": "A03", "K04": "A04", "K05": "A05", "K06": "A06"}.get(node[:3], ""), {}),
          "input_hashes": hashes, "run_manifest_refs": refs, "metric_summary": ms, "confidence_intervals": ci,
          "decision_reason": why, "reviewer": "gates.py (automated; NEEDS_REVIEW nodes require agent review)",
          "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ev_dir = os.path.join(track_root(), "state", "evidence")
    os.makedirs(ev_dir, exist_ok=True)
    if node != "K08":  # K08 evidence is owned by the novelty audit; never overwritten here
        with open(os.path.join(ev_dir, f"{node}.json"), "w") as f:
            json.dump(ev, f, indent=1, default=float)
    if sel and status == "PASS":
        sp = os.path.join(track_root(), "state", "selections.json")
        cur = json.load(open(sp)) if os.path.exists(sp) else {}
        cur.update(sel)
        json.dump(cur, open(sp, "w"), indent=1)
    print(json.dumps({"node": node, "status": status, "evidence": ev, "selections": sel}, default=float))
    return status


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(json.dumps({"node": None, "status": "BLOCKED", "evidence": {"decision_reason": "usage: gates.py NODE ROOT"}}))
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])
