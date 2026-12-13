"""Render report.md for a gated FQGQ job from its gate_evidence.json (python -m fqgq.report <out_dir>)."""
import json
import os
import sys


def f(x, p=3):
    return "—" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))


def b1(ev, meta):
    e = ev["evidence"]
    L = [f"# B1-01 — CPU synthetic geometry falsification (gate B-G2): **{ev['status']}**", "",
         f"threshold_version {ev['threshold_version']} · job {ev['job_ids']} · wall {meta.get('timings', {}).get('total_s')} s · "
         f"env {meta.get('env')}", ""]
    a, b, c, v = e["G2a_prediction"], e["G2b_coverage"], e["G2c_discrete"], e["validity"]
    L += ["## Criteria",
          f"- G2a prediction (Spearman r32 ≥ 0.80 in every certificate-local cell; ≥50% nonlinear cells local): "
          f"**{'PASS' if a['pass'] else 'FAIL'}** — local nonlinear fraction {f(a['nonlinear_local_frac'])}, "
          f"local cells {a['certificate_local_cells']}, failing local cells {a['failing_local_cells']}, "
          f"min Spearman over local {f(a['spearman_r32_min_over_local'])}, min over all cells {f(a['spearman_r32_all_cells_min'])}",
          f"- G2b coverage (≥ 0.95 every cell): **{'PASS' if b['pass'] else 'FAIL'}** — min {f(b['min_coverage'], 4)}, "
          f"failing {b['failing_cells']}",
          f"- G2c discrete wins (14 win cells; all point gains > 0, LCB>0 in ≥ 80%, mean ≥ 5%): "
          f"**{'PASS' if c['pass'] else 'FAIL'}** — all positive {c['all_positive']}, LCB>0 fraction {f(c['lcb_pos_frac'])}, "
          f"mean paired gain {f(c['mean_gain'])}",
          f"- validity: {v}", "",
          "## G2c win cells (W3, held-out actual distortion; gain = 1 − cand/strongest control, paired over 20 seeds)",
          "| cell | strongest control | control mean | FQGQ-r32 mean | mean paired gain | LCB95 | noCurv | exactG | r16 | r8 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, w in c["win_cells"].items():
        ab = w["ablations_mean"]
        L.append(f"| {k} | {w['strongest_control']} | {f(w['control_means'][w['strongest_control']], 5)} | "
                 f"{f(w['cand_mean'], 5)} | {f(w['mean_paired_rel_gain'])} | {f(w['lcb95_paired_rel_gain'])} | "
                 f"{f(ab['fqgq_r32_nocurv'], 5)} | {f(ab['fqgq_exactG'], 5)} | {f(ab['fqgq_r16'], 5)} | {f(ab['fqgq_r8'], 5)} |")
    L += ["", "## Per-cell prediction / certificate table",
          "| cell | κ_cell | L̂ med | Spearman r32 | r16 | r8 | exact G | Kron | diag | GPTQ proxy | Eucl | Spearman r32 (quant-only) | exact (quant-only) | cov in-TR | cov out-TR | sketch err r32 | Kron cos |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in e["cells"].items():
        s, q = r["spearman"], r["spearman_quant_subset"]
        L.append(f"| {k} | {f(r['kappa_cell'], 2)} | {f(r['L_hat_median'], 2)} | {f(s['pred_r32'])} | {f(s['pred_r16'])} | "
                 f"{f(s['pred_r8'])} | {f(s['pred_exact'])} | {f(s['pred_kron'])} | {f(s['pred_diag'])} | {f(s['pred_gptq'])} | "
                 f"{f(s['pred_eucl'])} | {f(q['pred_r32'])} | {f(q['pred_exact'])} | {f(r['coverage_in_tr'], 4)} | "
                 f"{f(r['coverage_out_tr'], 4)} | {f(r['sketch_rel_err_r32'], 4)} | {f(r['kron_cos_median'])} |")
    L += ["", "## All-cell discrete means (held-out D, W3)", "| cell | " + " | ".join(
        next(iter(e["discrete_all_cells"].values()))["w3"].keys()) + " |",
          "|---" * (1 + len(next(iter(e["discrete_all_cells"].values()))["w3"])) + "|"]
    for k, r in e["discrete_all_cells"].items():
        L.append(f"| {k} | " + " | ".join(f(x, 5) for x in r["w3"].values()) + " |")
    L += ["", "## B-T12 exhaustive oracle (tiny 2×4 block, W2; gap = D_cal/D_oracle − 1)",
          "| cell | arm | median gap | frac optimal | mean held-out D |", "|---|---|---|---|---|"]
    for k, r in e["oracle_B-T12"].items():
        for a, x in r.items():
            L.append(f"| {k} | {a} | {f(x['median_gap'])} | {f(x['frac_optimal'], 2)} | {f(x['mean_D_ho'], 5)} |")
    L += ["", "## B-T11 basis invariance", "| case | max rel residual | min Kendall τ | RTN code diff frac |", "|---|---|---|---|"]
    for k, r in e["invariance_B-T11"].items():
        L.append(f"| {k} | {r['max_rel_resid']:.2e} | {f(r['min_tau'], 4)} | {f(r['rtn_code_diff_frac'])} |")
    return "\n".join(L) + "\n"


def main(out):
    ev = json.load(open(os.path.join(out, "gate_evidence.json")))
    meta = json.load(open(os.path.join(out, "meta.json")))
    txt = b1(ev, meta) if ev["node"] == "B1-01" else json.dumps(ev, indent=1, default=str)
    open(os.path.join(out, "report.md"), "w").write(txt)
    return txt


if __name__ == "__main__":
    main(sys.argv[1])
