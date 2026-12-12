"""W0-05 C00 - CQS formal bound derivation: toy soundness & vacuity run + gate C-G0.

Usage:
  python3 jobs/C00/run.py tests  [stamp]   # long phase: runs toy_certificate_tests.run_all into runs/C00/<stamp>/
  python3 jobs/C00/run.py finalize <stamp> # copies theory/proof docs + code, traceability check, gate, manifest
"""
import json, os, re, shutil, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file

JOB = "C00"
SEED = 20261212
CONFIG = dict(seed=SEED, n_random=2000, n_adv_comp=60, n_adv_composed=120, n_ood=300, steps=80, steps_composed=40,
              n_llm=500, rel_tol=1e-9, abs_tol=1e-12, kappa=0.5, dtype="float64", device="cpu",
              toy=dict(d=64, T=16, F=128, L=2, heads=[[2, 2, 32], [2, 1, 32], [4, 2, 16]], eps=[1e-6, 1e-5],
                       bits=[3, 4, 8], group=[32, 64], qk_temp=[1.0, 2.5], rho_frac=[0.0, 1e-3, 1e-2]))
CODE = ["cqs_cert.py", "toy_certificate_tests.py", "run.py", "PREREGISTRATION.json", "supplementary_checks.py"]
DOCS = ["CQS_THEORY.md", "proof_notes.md"]


def phase_tests(stamp):
    import toy_certificate_tests as tt
    d = run_dir(JOB, stamp)
    for f in CODE:
        shutil.copy2(os.path.join(HERE, f), os.path.join(d, f))
    write_manifest(d, JOB, [], CONFIG, extra=dict(phase="tests_started",
                   prereg_sha256=sha256_file(os.path.join(HERE, "PREREGISTRATION.json"))))
    logf = open(os.path.join(d, "stdout.log"), "a")
    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()
    t0 = time.time()
    try:
        res = tt.run_all(d, SEED, n_random=CONFIG["n_random"], n_adv_comp=CONFIG["n_adv_comp"],
                         n_adv_composed=CONFIG["n_adv_composed"], n_ood=CONFIG["n_ood"], steps=CONFIG["steps"],
                         n_llm=CONFIG["n_llm"], steps_composed=CONFIG["steps_composed"], log=log)
    except Exception:
        log(traceback.format_exc()); raise
    json.dump(dict(wall_s=time.time() - t0, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
              open(os.path.join(d, "timing.json"), "w"))
    log(f"done in {time.time()-t0:.0f}s -> {d}")
    return d


def traceability():
    """C-G0-6: every lemma ID referenced in the code exists as a heading/label in proof_notes.md."""
    code = "".join(open(os.path.join(HERE, f)).read() for f in ("cqs_cert.py", "toy_certificate_tests.py"))
    ids = sorted(set(re.findall(r"\b(L\d+[a-z]?|R0|T1)\b", code)))
    notes = open(os.path.join(HERE, "proof_notes.md")).read()
    defined = set()
    for line in notes.splitlines():
        if line.startswith("#"):
            defined |= set(re.findall(r"\[(L\d+[a-z]?|R0|T1)\]", line))
    missing = [i for i in ids if i not in defined]
    return ids, sorted(defined), missing


def fmt(s):
    if not s or s.get("n", 0) == 0:
        return "n/a"
    f = lambda v: "inf" if v == float("inf") else f"{v:.3g}"
    return f"median {f(s['median'])}, p90 {f(s['p90'])}, max {f(s['max'])} (n={s['n']}" + (f", inf={s['n_inf']})" if "n_inf" in s else ")")


def phase_finalize(stamp):
    d = run_dir(JOB, stamp)
    res = json.load(open(os.path.join(d, "results.json")))
    for f in DOCS + CODE:
        shutil.copy2(os.path.join(HERE, f), os.path.join(d, f))
    prereg = json.load(open(os.path.join(HERE, "PREREGISTRATION.json")))
    comps = ["linear", "rmsnorm", "softmax_lemma", "attention", "swiglu"]
    adv = res["adversarial"]
    supp = json.load(open(os.path.join(d, "supplementary_results.json")))
    sw = supp["composed_weights_supp"]
    rand_viol = sum(res[c]["violations"] for c in comps + ["block", "composed", "composed_llm_like"])
    adv_viol = sum(v["violations"] for v in adv.values()) + sw["violations"]
    import csv as _csv
    adv_rows = list(_csv.DictReader(open(os.path.join(d, "raw_adversarial.csv"))))
    eff_main = sum(1 for r in adv_rows if r["component"] == "composed" and int(r["evals"]) >= 2)
    composed_eff = eff_main + sw["n_effective"]
    ood = res["out_of_domain"]
    ids, defined, missing = traceability()
    n_ok = all(res[c].get("n_cases", res[c].get("n_cases_attempted", 0)) >= 2000 for c in comps) and \
        res["block"]["n_cases_attempted"] >= 2000 and res["composed"]["n_cases_attempted"] >= 2000 and \
        composed_eff >= 100 and all(adv[c]["n_searches"] >= 50 for c in comps)
    comp_med = {c: res[c]["ratio"]["median"] for c in comps}
    comp_itt = res["composed"]["ratio_itt"]["median"]
    comp_cert = res["composed"]["ratio_certified_only"].get("median", float("inf"))
    crit = [
        dict(id="C-G0-1", desc="0 violations in-domain (random + adversarial incl. supplementary), tol rel 1e-9 abs 1e-12",
             passed=(rand_viol == 0 and adv_viol == 0 and supp["l6_exact_osc_attainment_max"] <= 1 + 1e-9)),
        dict(id="C-G0-2", desc="100% of out-of-domain probes NOT_CERTIFIED", passed=ood["correctly_rejected"] == ood["n"]),
        dict(id="C-G0-3", desc=">=2000 random cases per component/block/composed (ITT), >=100 effective (>=2 evaluations) composed and >=50 per-component adversarial searches",
             passed=bool(n_ok)),
        dict(id="C-G0-4", desc="median ratio < 1e2 for each single component", passed=all(v < 1e2 for v in comp_med.values())),
        dict(id="C-G0-5", desc="median composed ratio < 1e3 (ITT: NOT_CERTIFIED = +inf; addendum_1)", passed=comp_itt < 1e3),
        dict(id="C-G0-6", desc="all lemma IDs referenced by code are defined in proof_notes.md", passed=len(missing) == 0),
    ]
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    measured = dict(component_median_ratio=comp_med,
                    component_ratio=dict((c, res[c]["ratio"]) for c in comps),
                    composed_ratio_itt=res["composed"]["ratio_itt"], composed_ratio_certified_only=res["composed"]["ratio_certified_only"],
                    composed_coverage=res["composed"]["coverage"], composed_oracle_coverage_ceiling=res["composed"]["oracle_coverage_ceiling"],
                    composed_naive_coverage=res["composed"]["naive_coverage"],
                    block_coverage=res["block"]["coverage"], block_ratio_itt=res["block"]["ratio_itt"],
                    block_ratio_certified_only=res["block"]["ratio_certified_only"],
                    llm_like_coverage=res["composed_llm_like"]["coverage"], llm_like_ratio_itt=res["composed_llm_like"]["ratio_itt"],
                    llm_like_ratio_certified_only=res["composed_llm_like"]["ratio_certified_only"],
                    random_violations=rand_viol, adversarial_violations=adv_viol,
                    adversarial_max_err_over_bound={k: v["max_err_over_bound"] for k, v in adv.items()},
                    out_of_domain=ood, lemma_ids_in_code=ids, lemma_ids_missing=missing,
                    softmax_box_form_extremal_ratio=res["softmax_extremal_attainment"],
                    softmax_L6_exact_osc_attainment=supp["l6_exact_osc_attainment_max"],
                    composed_adversarial_effective_searches=dict(main_input_mode=eff_main, supplementary_weights=sw["n_effective"],
                                                                 total=composed_eff,
                                                                 main_weights_mode_degenerate=sum(1 for r in adv_rows if r["component"] == "composed" and int(r["evals"]) < 2)),
                    composed_weights_supplementary=sw)
    if status == "PASS":
        rationale = "All pre-registered criteria met."
    else:
        failed = [c["id"] for c in crit if not c["passed"]]
        rationale = (f"FAIL on {failed}. Soundness: {rand_viol} random and {adv_viol} adversarial violations. "
                     f"Single components are non-vacuous (medians {', '.join(f'{k} {v:.3g}' for k, v in comp_med.items())}), "
                     f"but the composed 2-block certificate certifies only {100*res['composed']['coverage']:.1f}% of the "
                     f"pre-registered toy cases (oracle ceiling {100*res['composed']['oracle_coverage_ceiling']:.1f}%); "
                     f"ITT median ratio = {comp_itt}; certified-only median = {comp_cert:.3g}. "
                     "Norm-interface composition through attention/SwiGLU is sound but vacuous on the toy distribution.")
    arts = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f != "gate_evidence.json")
    # gate markdown + report are written first so they are hashed in gate_evidence
    write_gate_md(d, status, crit, res, measured, prereg)
    write_report(d, status, crit, res)
    arts = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f != "gate_evidence.json")
    write_manifest(d, JOB, [], CONFIG, extra=dict(phase="finalized", artifacts=arts,
                   prereg_sha256=sha256_file(os.path.join(d, "PREREGISTRATION.json"))))
    arts = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)) and f != "gate_evidence.json")
    g = write_gate(d, JOB, "C-G0 — sound derivation", status, crit, measured, rationale, arts)
    print(json.dumps(dict(status=status, criteria=crit), indent=1))
    return g


def write_gate_md(d, status, crit, res, measured, prereg):
    comps = ["linear", "rmsnorm", "softmax_lemma", "attention", "swiglu"]
    L = [f"# C00 GATE — C-G0 (sound derivation): **{status}**", "",
         f"Run: `runs/C00/{os.path.basename(d)}` · seed {SEED} · float64 CPU · thresholds pre-registered in "
         "`PREREGISTRATION.json` (written before any run; addendum_1 written before this final run, stricter ITT reading).", "",
         "## Criteria", "", "| id | criterion | result |", "|---|---|---|"]
    for c in crit:
        L.append(f"| {c['id']} | {c['desc']} | {'PASS' if c['passed'] else 'FAIL'} |")
    L += ["", "## Measured bound/error ratios (random cases)", "", "| component | ratio (bound / exact error) | notes |", "|---|---|---|"]
    notes = dict(linear="L1; e=0 cases are exact by construction",
                 rmsnorm="L3 with gain; ratio_gamma_unquantized: " + fmt(res["rmsnorm"].get("ratio_gamma_unquantized")),
                 softmax_lemma="L6/L6b box form; exact-osc tanh: " + fmt(res["softmax_lemma"].get("ratio_tanh_exact_osc")),
                 attention="L2b+L4-L8b; input-error>0 only: " + fmt(res["attention"].get("ratio_frac_gt0")),
                 swiglu="L2b+L9-L10; input-error>0 only: " + fmt(res["swiglu"].get("ratio_frac_gt0")))
    for c in comps:
        L.append(f"| {c} | {fmt(res[c]['ratio'])} | {notes[c]} |")
    for k in ("block", "composed", "composed_llm_like"):
        r = res[k]
        L.append(f"| {k} (ITT) | {fmt(r['ratio_itt'])} | coverage {100*r['coverage']:.1f}% (oracle ceiling {100*r['oracle_coverage_ceiling']:.1f}%, naive {100*r['naive_coverage']:.1f}%) |")
        L.append(f"| {k} (certified only) | {fmt(r['ratio_certified_only'])} | {'diagnostic stratum, never gating' if k.endswith('llm_like') else 'secondary'} |")
    L += ["", "## Adversarial counterexample search (max exact error / bound found; must be <= 1)", "",
          "| component | searches | max err/bound | violations |", "|---|---|---|---|"]
    for k, v in res["adversarial"].items():
        L.append(f"| {k} | {v['n_searches']} | {v['max_err_over_bound']:.4f} | {v['violations']} |")
    supp = json.load(open(os.path.join(d, "supplementary_results.json")))
    sw = supp["composed_weights_supp"]
    L.append(f"| composed, weights(+input) with backtracking (supplementary, seed {supp['seed']}) | {sw['n_searches']} "
             f"({sw['n_effective']} with >=1 accepted step) | {sw['max_err_over_bound']:.4f} | {sw['violations']} |")
    L += ["", "Notes on the adversarial log: the main-run composed 'input+weights' searches (60) left the certified domain "
          "after their first step (lr 2e-3) and so evaluated only their certified base point; they are kept in "
          "`raw_adversarial.csv` but not counted as effective. `supplementary_checks.py` re-ran the search with a "
          "backtracking signed-gradient rule that stays in the certified domain. The main-run composed input-only "
          "searches had to use `llm_like` base cases because no pre-registered case with rho > 0 was certified.",
          "", f"Softmax lemma L6 (exact oscillation) extremal construction attains err/bound = "
          f"{supp['l6_exact_osc_attainment_max']:.6f} (tight). The box form L6b used inside the certificate reaches "
          f"{res['softmax_extremal_attainment']:.4f} on the same construction (it ignores signs) and 1.0000 under gradient search.",
          f"Out-of-domain probes rejected: {res['out_of_domain']['correctly_rejected']}/{res['out_of_domain']['n']}.", "",
          "## Coverage by stratum (composed, pre-registered distribution)", ""]
    r = res["composed"]
    for b in (3, 4, 8):
        L.append(f"- int{b}: coverage {100*r[f'coverage_bits{b}']:.1f}% (oracle ceiling {100*r[f'oracle_ceiling_bits{b}']:.1f}%); certified-only ratio {fmt(r[f'ratio_certified_bits{b}'])}")
    for f in (0.0, 0.001, 0.01):
        L.append(f"- rho/||x|| = {f}: coverage {100*r[f'coverage_rho{f}']:.1f}%")
    for q in (1.0, 2.5):
        L.append(f"- qk temperature {q}: coverage {100*r[f'coverage_qk{q}']:.1f}%")
    L += ["", "## Decision", "", measured_text(status, res, crit), "",
          "Consequence (execution policy): C00 FAIL prunes C02/C03 as applicable; per the instructions a C-track failure "
          "does not affect A/B/legacy tracks." if status == "FAIL" else "C01 may be released."]
    open(os.path.join(d, "C00_GATE.md"), "w").write("\n".join(L) + "\n")


def measured_text(status, res, crit=None):
    r = res["composed"]
    failed = [c["id"] for c in (crit or []) if not c["passed"]]
    comps = ["linear", "rmsnorm", "softmax_lemma", "attention", "swiglu"]
    viol = sum(res[c]["violations"] for c in comps + ["block", "composed", "composed_llm_like"]) + \
        sum(v["violations"] for v in res["adversarial"].values())
    parts = []
    if viol == 0:
        parts.append("Soundness: zero violations on every random and adversarial probe; the adversarial search attains "
                     "err/bound close to 1 for the single-step lemmas (" + ", ".join(
                         f"{k} {v['max_err_over_bound']:.3f}" for k, v in res["adversarial"].items()) + ").")
    else:
        parts.append(f"SOUNDNESS FAILURE: {viol} violations - investigate before any use.")
    parts.append("Single components: medians " + ", ".join(f"{c} {res[c]['ratio']['median']:.3g}" for c in comps) + ".")
    parts.append(f"Composed 2-block certificate on the pre-registered distribution: coverage {100*r['coverage']:.1f}% "
                 f"(oracle ceiling {100*r['oracle_coverage_ceiling']:.1f}%, naive-constant certificate "
                 f"{100*r['naive_coverage']:.1f}%), ITT median ratio {r['ratio_itt']['median']:.3g}, certified-only median "
                 f"{r['ratio_certified_only'].get('median', float('nan')):.3g} (p90 {r['ratio_certified_only'].get('p90', float('nan')):.3g}).")
    if status == "PASS":
        parts.append("All pre-registered criteria met.")
    else:
        parts.append(f"Failed criteria: {failed}.")
        if "C-G0-5" in failed and viol == 0:
            parts.append("Vacuity comes from the per-token NORM interface between sub-layers/blocks: worst-case "
                         "directions through attention logits/softmax and the SwiGLU second-order term inflate the propagated "
                         "radius until the RMSNorm denominator domain is left. This is a non-vacuity FAIL, not a soundness failure.")
    return " ".join(parts)


def write_report(d, status, crit, res):
    r = res["composed"]
    L = ["# C00 report — CQS formal bound derivation", "",
         "**Question.** Can a compositional, input-local output-error certificate for a quantized pre-norm transformer "
         "(RMSNorm, RoPE causal GQA attention, SwiGLU, residuals) be derived with explicit domains, proven, and shown "
         "sound and non-vacuous on toy cases?", "",
         "**Method.** Theory in `CQS_THEORY.md`, proofs in `proof_notes.md`, implementation `cqs_cert.py` (float64 torch), "
         "tests `toy_certificate_tests.py`. Random cases (>=2000 per component), adversarial projected-gradient searches "
         "over the input ball and over the quantized weights, out-of-domain probes, intent-to-treat accounting of "
         "NOT_CERTIFIED outcomes.", "",
         f"**Result.** Gate C-G0 = **{status}**. " + measured_text(status, res, crit), "",
         "**Criteria.**"] + [f"- {c['id']}: {'PASS' if c['passed'] else 'FAIL'} — {c['desc']}" for c in crit] + [
         "", "**Artifacts.** results.json, raw_*.csv (per-case/per-token rows), raw_adversarial.csv (search log), "
         "raw_out_of_domain.csv, stdout.log, timing.json, C00_GATE.md, gate_evidence.json, job_manifest.json.", "",
         f"**Runtime.** {res['runtime_s']:.0f} s CPU wall."]
    open(os.path.join(d, "report.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "tests":
        phase_tests(sys.argv[2] if len(sys.argv) > 2 else None)
    elif sys.argv[1] == "finalize":
        phase_finalize(sys.argv[2])
