"""L01 TC-L01-01..03: map every number quoted in the V3.1 plans to the raw toy_results.json records,
and add seed-level paired bootstrap CIs (seeds are the only independent units in these toys).
TOY CPU ONLY - nothing here is LLM evidence. Usage:
  python -I verify_toy_claims.py <V3.1 dir> <rerun dir> <out_json>
"""
import json, sys
from pathlib import Path
import numpy as np

V31, RERUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cdq = json.loads((V31 / "01_CDQ/toy_results.json").read_text())
akv = json.loads((V31 / "02_AKV/toy_results.json").read_text())
req = json.loads((V31 / "03_REQ/toy_results.json").read_text())
rows = []


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float); r = np.random.default_rng(seed)
    m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def claim(track, cid, quoted, raw, decimals, source, label, note=""):
    ok = round(float(raw), decimals) == round(float(quoted), decimals) if quoted is not None else None
    rows.append(dict(track=track, claim_id=cid, quoted=quoted, raw_value=raw, rounding_decimals=decimals,
                     matches_raw=ok, source=source, evidence_label=label, note=note))


P = "01_CDQ/plan.md Appendix + V3 PDF p.~30"
for mode, vals in [("common_mode", (0.655288, 0.0, 0.6139, 1.0)), ("opposite_mode", (0.655288, 2.621153, 0.8029, 0.8029))]:
    for k, q, dec in zip(["point_mse", "diff_mse", "pair_sign_retention", "contrast_direction_retention"], vals, (6, 6, 4, 4)):
        claim("CDQ", f"{mode}.{k}", q, cdq[mode][k], dec, P, "toy_cpu: synthetic scalar errors, n=10000, seed 17")
L = cdq["lattice"]["per_seed"]
for k, q in [("point_baseline", .319261), ("point_cdq", .318045), ("diff_baseline", .141501), ("diff_cdq", .136503)]:
    claim("CDQ", f"lattice.mean.{k}", q, float(np.mean([r[k] for r in L])), 6, P, "toy_cpu: 5-dim linear teacher, exhaustive 2-bit lattice, 20 seeds")
claim("CDQ", "lattice.different_codes_fraction", 0.05, float(np.mean([r["different_codes"] for r in L])), 2, P, "toy_cpu",
      "only seed 11 selects a different code; all other 19 seeds identical by construction")
dd = [r["diff_cdq"] - r["diff_baseline"] for r in L]; dp = [r["point_cdq"] - r["point_baseline"] for r in L]
cdq_stats = {"paired_diff_mse_delta_mean": float(np.mean(dd)), "paired_diff_mse_delta_CI95_seed_bootstrap": boot(dd),
             "paired_point_mse_delta_mean": float(np.mean(dp)), "paired_point_mse_delta_CI95_seed_bootstrap": boot(dp),
             "seeds_with_any_change": int(sum(r["different_codes"] for r in L)),
             "interpretation": "Effect is driven by 1/20 seeds; seed-bootstrap CI touches 0 -> inconclusive toy evidence of optimizer leverage."}

S = akv["summary"]; R = akv["raw"]
def sm(reg, b, split, m): return next(x for x in S if (x["regime"], x["bits"], x["split"], x["method"]) == (reg, b, split, m))
P = "02_AKV/plan.md §04 + V3 PDF"
lab = "toy_cpu NON-CAUSAL synthetic diagnostic (iid random queries, no sequence/time; anchor split is in-sample fit)"
for reg, b, split, m, q in [("correlated", 2, "heldout", "rtn", .018215), ("correlated", 2, "heldout", "separate", .014422),
                            ("correlated", 2, "heldout", "coupled", .011500), ("independent", 2, "heldout", "separate", .011277),
                            ("independent", 2, "heldout", "coupled", .008686), ("correlated", 2, "shifted", "rtn", .097204),
                            ("correlated", 2, "shifted", "separate", .098580), ("correlated", 2, "shifted", "coupled", .089575)]:
    claim("AKV", f"{reg}.{b}bit.{split}.{m}.mean_mse", q, sm(reg, b, split, m)["mean_mse"], 6, P, lab)
for reg, q in [("correlated", 20.3), ("independent", 23.0)]:
    v = 100 * (1 - sm(reg, 2, "heldout", "coupled")["mean_mse"] / sm(reg, 2, "heldout", "separate")["mean_mse"])
    claim("AKV", f"{reg}.2bit.heldout.coupled_vs_separate_pct_lower", q, v, 1, P, lab, "ratio of seed-means, not mean of per-seed ratios")
claim("AKV", "correlated.2bit.heldout.coupled.wins_vs_rtn", 30, sm("correlated", 2, "heldout", "coupled")["wins_vs_rtn"], 0, P, lab,
      "claim text 'All 30 correlated heldout seeds beat RTN' verified for 2-bit coupled; see akv_wins table for 3/4-bit")
claim("AKV", "coupled.heldout.mean_cross_negative(all regimes/bits)", None,
      json.dumps({f"{reg}-{b}": sm(reg, b, "heldout", "coupled")["mean_cross"] for reg in ("correlated", "independent") for b in (2, 3, 4)}),
      0, P, lab, "qualitative claim 'cross term negative in aggregate'")
akv_tab = []
for reg in ("correlated", "independent"):
    for b in (2, 3, 4):
        for split in ("anchor", "heldout", "shifted"):
            def per(m): return {r["seed"]: r["mse"] for r in R if (r["regime"], r["bits"], r["split"], r["method"]) == (reg, b, split, m)}
            c, s, o, t = per("coupled"), per("separate"), per("original_key_fit"), per("rtn")
            rel = [1 - c[k] / s[k] for k in sorted(c)]
            akv_tab.append(dict(regime=reg, bits=b, split=split, coupled_vs_separate_rel_gain_mean=float(np.mean(rel)),
                                CI95_seed_bootstrap=boot(rel), coupled_wins_vs_separate=int(sum(c[k] < s[k] for k in c)),
                                coupled_wins_vs_rtn=int(sum(c[k] < t[k] for k in c)), separate_wins_vs_rtn=int(sum(s[k] < t[k] for k in c)),
                                original_key_fit_wins_vs_rtn=int(sum(o[k] < t[k] for k in c)), n_seeds=len(c),
                                label="in-sample anchor fit (oracle-like, non-deployable)" if split == "anchor" else "out-of-sample synthetic, still non-causal"))

P = "03_REQ/plan.md §5 + V3 PDF cover"
for key, qs in [("reweight_gain", (11.47, 12.30, 12.53)), ("exchange_gain", (14.51, 19.22, 31.84)),
                ("exchange_increment", (3.03, 6.91, 19.31)), ("student_gain", (0.0, 0.0, 0.21))]:
    for c, q in zip(("0", "0.5", "0.9"), qs):
        lab = ("toy_cpu ORACLE upper bound (uses each test token's own teacher target; non-deployable)" if key != "student_gain"
               else "toy_cpu LEARNED ridge router (deployable-form surrogate, test split never used for fitting)")
        claim("REQ", f"corr{c}.{key}_pct", q, 100 * req["summary"][c][key], 2, P, lab)
req_stats = {}
for c in (0, .5, .9):
    rr = [r for r in req["rows"] if r["corr"] == c]
    sg = [r["student_gain"] for r in rr]; eg = [r["exchange_gain"] for r in rr]
    req_stats[str(c)] = {"student_gain_mean": float(np.mean(sg)), "student_gain_CI95_seed_bootstrap": boot(sg),
                         "seeds_with_nonzero_blend": int(sum(r["blend"] != 0 for r in rr)),
                         "oracle_exchange_gain_CI95_seed_bootstrap": boot(eg),
                         "fraction_of_oracle_exchange_gain_captured_by_student": float(np.mean(sg) / np.mean(eg))}

# rerun identity (bitwise) check
rerun = {t: (RERUN / p).read_bytes() == (V31 / t / "toy_results.json").read_bytes()
         for t, p in [("01_CDQ", "01_CDQ/toy_results.rerun.json"), ("02_AKV", "02_AKV/toy_results.json"), ("03_REQ", "03_REQ/toy_results.json")]}
out = dict(note="TOY CPU ONLY. Not LLM evidence. Oracle rows are non-deployable upper bounds. AKV toy is non-causal.",
           rerun_bitwise_identical=rerun, claims=rows, n_claims=len(rows),
           n_claims_matching=sum(r["matches_raw"] is True for r in rows), cdq_lattice_stats=cdq_stats,
           akv_seed_table=akv_tab, req_seed_stats=req_stats)
OUT.write_text(json.dumps(out, indent=1))
for r in rows:
    print(r["track"], r["claim_id"], r["quoted"], r["raw_value"] if isinstance(r["raw_value"], str) else round(r["raw_value"], 6), r["matches_raw"])
print(json.dumps({k: out[k] for k in ("rerun_bitwise_identical", "n_claims", "n_claims_matching", "cdq_lattice_stats", "req_seed_stats")}, indent=1))
