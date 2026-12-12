"""Z02 builder: read_manifest.csv, historical_evidence_ledger.csv, reconciled_dag.json (adds state conflicts,
unresolved edges and cross-plan mapping to dag_audit output). Read-only on snapshot. Usage:
  python -I build_z02.py <repo_root> <z02_run_dir> <l01_run_dir>
"""
import csv, hashlib, json, sys
from pathlib import Path

ROOT, D, L01 = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
Z00 = ROOT / "runs/Z00/20261212T142037Z"; SNAP = Z00 / "extracted_snapshot"
V31 = "Quantization_Triple_Research_Handoff_V3.1_CriticalFirst"; V02 = "Quantization_AI_Agent_Execution_Plan_V0.2_Package"


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p): return str(Path(p).relative_to(ROOT))


# ------------------------------------------------------------------ TC-Z02-01 read manifest
M = {  # path-in-snapshot -> (category, method, notes)
    f"{V31}/README.md": ("README", "full text", "V3.1 root README; claims 148 nodes / 764-1716 GPU-h (plan estimate), 'No new GPU evidence'"),
    f"{V31}/ORCHESTRATION.md": ("orchestration", "full text", "V3 event-driven contract; Wave1->Wave2 maps cross-checked against job graphs"),
    f"{V31}/PRIORITY_POLICY.md": ("orchestration", "full text", "V3.1 critical-first dispatch addendum; Type1=21 verified"),
    f"{V31}/PROMPT_KHOI_TAO_BA_AGENT.md": ("prompt", "full text", "launch prompt; references archive name ...Handoff_V3.zip (naming drift, SC-05)"),
    f"{V31}/MANIFEST_SHA256.txt": ("manifest", "full text", "37 hashes; Z00 verified 0 mismatches"),
    f"{V31}/Quantization_Triple_Independent_Research_Master_Plan_V3.pdf": ("report/plan", "pdftotext -layout (41 pp)", "1182/1310 substantive lines 6-gram-covered by plan.md/ORCHESTRATION (repro/V3_pdf_coverage.txt); remaining 128 lines (cover, headers, REQ DAG table, V2 dual-contract text) read individually"),
    f"{V31}/state_template.json": ("research_state", "parsed fully", "all 148 nodes PENDING, evidence_ref null; explicitly 'not results'"),
    f"{V31}/gate_evidence_schema.json": ("evidence schema", "full text", "minimum gate record fields"),
    f"{V31}/job_graph_all.csv": ("graph", "parsed (scripts/dag_audit.py)", "148 nodes, 348 edges, acyclic"),
    f"{V31}/PRIORITY_ALL.csv": ("graph", "parsed (scripts/dag_audit.py)", "base columns == job_graph_all; merged dispatch graph acyclic (382 edges)"),
    f"{V31}/scheduler_reference.py": ("code", "full text + executed via unit tests (scratch copy)", "readiness checker only; no submission"),
    f"{V31}/priority_scheduler.py": ("code", "full text + executed via unit tests (scratch copy)", "dispatch overlay only"),
    f"{V31}/test_scheduler.py": ("code/test", "full text + rerun", "13 tests rerun OK (repro/scheduler_unit_tests_rerun.log)"),
    f"{V31}/test_priority_scheduler.py": ("code/test", "full text + rerun", "5 tests rerun OK"),
    f"{V31}/scheduler_test_log.txt": ("log", "full text", "13 tests OK; matches rerun"),
    f"{V31}/priority_scheduler_test_log.txt": ("log", "full text", "18 tests OK (13+5); matches rerun"),
}
for t in ("01_CDQ", "02_AKV", "03_REQ"):
    M[f"{V31}/{t}/plan.md"] = ("report/plan + hypotheses + decisions", "full text", "track master plan incl. hypotheses, gates, toy-result appendix (claims verified in L01)")
    M[f"{V31}/{t}/PROMPT_TIEP_TUC.md"] = ("prompt", "full text", "continuation prompt (Vietnamese); no results claimed")
    M[f"{V31}/{t}/job_graph.csv"] = ("graph", "parsed (scripts/dag_audit.py)", "identical to job_graph_all.csv track subset")
    M[f"{V31}/{t}/PRIORITY_WAVE1.csv"] = ("graph", "parsed (scripts/dag_audit.py)", "identical to PRIORITY_ALL wave-1 subset")
    M[f"{V31}/{t}/toy_reference.py"] = ("code", "full text + re-executed (python -I, scratch copy)", "CPU numpy toy; rerun output bitwise identical (L01 repro/)")
    M[f"{V31}/{t}/toy_results.json"] = ("raw_outputs/metrics", "parsed fully; every leaf compared to rerun", "toy CPU only; reproduced bitwise")
M[f"{V31}/03_REQ/KE_HOACH_HAI_DOT.md"] = ("next-actions/plan", "full text", "REQ two-wave view (Vietnamese)")
for f in ("DOT_1_JOBS.csv", "DOT_2_JOBS.csv", "GATE_DOT_1_TO_DOT_2.csv"):
    M[f"{V31}/03_REQ/{f}"] = ("graph (view)", "parsed (scripts/dag_audit.py)", "view consistent with REQ job_graph.csv")
M[f"{V02}/README_V0.2.md"] = ("README", "full text", "24 jobs / 109 test cases")
M[f"{V02}/AGENT_EXECUTION_INSTRUCTIONS_V0.2.md"] = ("orchestration/prompt", "full text", "70% rule, pruning, evidence contract")
M[f"{V02}/RESEARCH_JOB_MATRIX_V0.2.csv"] = ("graph", "parsed (scripts/dag_audit.py)", "24 jobs, 45 edges, acyclic, 0 same-wave edges")
M[f"{V02}/RESEARCH_TEST_CASES_V0.2.csv"] = ("test cases", "parsed fully", "109 test cases; per-job counts match matrix")
M[f"{V02}/Quantization_AI_Agent_Execution_Plan_V0.2.pdf"] = ("plan", "pdftotext -layout (18 pp), read in full", "dependency table == job matrix CSV (check V02-PDF-CSV)")
inv = {r["path"]: r for r in csv.DictReader(open(Z00 / "source_inventory.csv"))}
rows = []
for p in sorted(inv):
    f = SNAP / p
    cat, meth, note = M.get(p, (None, None, None))
    if cat is None:
        raise SystemExit("unclassified snapshot file " + p)
    h = sha(f); assert h == inv[p]["sha256"], p
    rows.append(dict(path=rel(f), scope="extracted_snapshot", category=cat, bytes=f.stat().st_size, sha256=h,
                     status="read", method=meth, reason_or_notes=note))
assert len(rows) == 43 and set(M) == set(inv), (len(rows), set(M) ^ set(inv))
extra = [
    (ROOT / "README.md", "repo_root", "README", "read", "full text", "1-line repo title; no claims"),
    (ROOT / "KE_HOACH_TRIEN_KHAI_V0.2.md", "repo_root", "next-actions/plan", "read", "full text", "V0.2 deployment plan (Vietnamese): 'chưa có job nào được chạy'; Kaggle GPU-h estimates (plan_estimate)"),
    (ROOT / "Quantization_Triple_Research_Handoff_V3.1_CriticalFirst.zip", "repo_root", "archive", "skipped", "-", "binary archive; integrity verified by Z00 (G0 PASS); content audited via extracted_snapshot"),
    (ROOT / "Quantization_AI_Agent_Execution_Plan_V0.2_Package.zip", "repo_root", "archive", "skipped", "-", "binary archive; integrity verified by Z00; content audited via extracted_snapshot"),
    (Z00 / "archive_manifest.json", "Z00 input", "manifest", "read", "parsed", "repo identity + entries"),
    (Z00 / "source_inventory.csv", "Z00 input", "manifest", "read", "parsed", "43 files; all hashes re-verified here"),
    (Z00 / "missing_artifacts.md", "Z00 input", "findings", "read", "full text", "7 missing handoff classes"),
    (Z00 / "Z00_GATE.md", "Z00 input", "gate", "read", "full text", "G0 PASS"),
    (Z00 / "gate_evidence.json", "Z00 input", "gate", "read", "parsed", "G0 PASS"),
    (Z00 / "job_manifest.json", "Z00 input", "manifest", "read", "parsed", "env pins"),
]
for f, scope, cat, st, meth, note in extra:
    rows.append(dict(path=rel(f), scope=scope, category=cat, bytes=f.stat().st_size, sha256=sha(f), status=st, method=meth, reason_or_notes=note))
with open(D / "read_manifest.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ TC-Z02-02/04 ledger
led = []
def L(source, item, claim, et, path, status, notes):
    led.append(dict(source=source, item_id=item, claim=claim, evidence_type=et,
                    evidence_path=rel(path) if path else "", sha256=sha(path) if path else "", status_label=status, notes=notes))

ver = json.loads((L01 / "repro/toy_claim_verification.json").read_text())
tp = {"CDQ": SNAP / V31 / "01_CDQ/toy_results.json", "AKV": SNAP / V31 / "02_AKV/toy_results.json", "REQ": SNAP / V31 / "03_REQ/toy_results.json"}
for c in ver["claims"]:
    oracle = "ORACLE" in c["evidence_label"]
    L(f"V3.1 {c['track']} plan.md / V3 PDF", f"{c['track']}-TOY-{c['claim_id']}",
      f"{c['claim_id']} = {c['quoted'] if c['quoted'] is not None else 'qualitative: negative in aggregate'}", "toy_cpu", tp[c["track"]],
      "REPRODUCED_TOY_CPU" if c["matches_raw"] in (True, None) else "MISMATCH",
      f"raw={c['raw_value'] if isinstance(c['raw_value'], str) else round(c['raw_value'], 6)}; {c['evidence_label']}"
      + ("; ORACLE UPPER BOUND, NOT DEPLOYABLE" if oracle else "") + "; NOT LLM EVIDENCE")
cs = ver["cdq_lattice_stats"]; rs = ver["req_seed_stats"]
L("V3.1 01_CDQ/plan.md Appendix", "CDQ-TOY-NEG-01", "opposite-mode noise has HIGHER pair sign retention (0.8029) than common-mode (0.6139) despite worse differential MSE",
  "toy_cpu", tp["CDQ"], "MIXED_TOY", "plan itself flags as counterintuitive: covariance not a universal predictor of correctness")
L("V3.1 01_CDQ/plan.md Appendix", "CDQ-TOY-NEG-02", "lattice CDQ objective improves pointwise and differential MSE",
  "toy_cpu", tp["CDQ"], "INCONCLUSIVE_TOY", f"only 1/20 seeds change code (seed 11); seed-bootstrap 95% CI of diff-MSE delta {[round(x,4) for x in cs['paired_diff_mse_delta_CI95_seed_bootstrap']]} touches 0")
L("V3.1 01_CDQ/plan.md Appendix", "CDQ-E01-EXTRA", "E01 tests: graph PSD/nullspace, logit offset invariance, finite-difference gradient, packing/code legality, 2-4 bit lattice",
  "none", None, "NOT_RUN", "plan: 'specified but not yet executed'; toy only checks covariance/midpoint identities + 2-bit lattice")
akv = {(r["regime"], r["bits"], r["split"]): r for r in ver["akv_seed_table"]}
a = akv[("correlated", 2, "shifted")]
L("V3.1 02_AKV/plan.md §04", "AKV-TOY-NEG-01", "separate conditional fitting under shifted queries",
  "toy_cpu", tp["AKV"], "NEGATIVE_TOY", f"separate beats RTN in only {a['separate_wins_vs_rtn']}/30 seeds (mean MSE 0.098580 > RTN 0.097204); coupled gain over separate shrinks from ~19.9% (heldout) to {round(100*a['coupled_vs_separate_rel_gain_mean'],1)}% (shifted)")
L("V3.1 02_AKV/plan.md §04", "AKV-TOY-NOCAUSAL", "AKV toy evidence is causal / deployable", "toy_cpu", tp["AKV"], "NON_CAUSAL_DIAGNOSTIC_ONLY",
  "iid synthetic queries, no sequence/seal/residual window; 'anchor' split is in-sample fit (oracle-like); no direct joint-output control; no byte/encode-cost accounting")
L("V3.1 03_REQ/plan.md §5", "REQ-TOY-NEG-01", "learned ridge router transfers oracle exchange gain", "toy_cpu", tp["REQ"], "NEGATIVE_TOY",
  f"student captures {round(100*rs['0.9']['fraction_of_oracle_exchange_gain_captured_by_student'],2)}% of oracle gain at corr 0.9 (CI of student gain {[round(100*x,2) for x in rs['0.9']['student_gain_CI95_seed_bootstrap']]}%), exactly 0 at corr 0/0.5 (blend=0 chosen on dev in all seeds)")
L("V3.1 03_REQ/plan.md §5", "REQ-TOY-ORACLE", "one-swap oracle capacity 14.5-31.8% MSE gain", "toy_cpu", tp["REQ"], "ORACLE_UPPER_BOUND_TOY",
  "oracle selects support using each test token's own teacher output; never deployable; kept separate from learned-router result")
for lg in ("scheduler_test_log.txt", "priority_scheduler_test_log.txt"):
    L("V3.1 root", f"UNIT-{lg}", "scheduler readiness logic unit tests pass", "unit_test", SNAP / V31 / lg, "REPRODUCED_UNIT_TEST",
      "rerun 18/18 OK (repro/scheduler_unit_tests_rerun.log); validates DAG readiness logic only, no scientific claim")
for src, item, claim in [
    ("V3.1 README / V3 PDF cover", "PLAN-V31-TOTAL", "764-1716 GPU-hours total, 148 nodes"),
    ("V3.1 01_CDQ/plan.md §11", "PLAN-CDQ", "244-554 GPU-h (305-693 with 25% contingency)"),
    ("V3.1 02_AKV/plan.md §08", "PLAN-AKV", "228-522 GPU-h"),
    ("V3.1 03_REQ/plan.md §7", "PLAN-REQ", "292-640 GPU-h"),
    ("KE_HOACH_TRIEN_KHAI_V0.2.md §2", "PLAN-V02-KAGGLE", "V0.2 total 41-112 GPU-h (A100-like); Kaggle W1+2 ~30-100 h, W3 ~90-240 h")]:
    L(src, item, claim, "plan_estimate", None, "PLAN_ESTIMATE_NOT_EVIDENCE", "planning estimate; no measured runtime exists")
for t, n in (("CDQ", "CN"), ("AKV", "K08"), ("REQ", "R03N")):
    L(f"V3.1 {t} plan.md prior-art section", f"{t}-NOVELTY", "candidate novelty vs closest prior art", "none", None, "NOT_RUN",
      f"plans state literature check was landing-page/abstract level only; full audit node {n} never executed")
for item, claim, note in [
    ("MISSING-V3-RECORD", "V3 historical run records referenced by V0.2 Z02 purpose", "not in repo commit 6811a82 tree (4 files) nor either archive; only V3 *plan* PDF exists"),
    ("MISSING-V9-RECORD", "V9 historical records referenced by V0.2 Z02 purpose", "absent everywhere searched; no claim can be attributed"),
    ("MISSING-V17-RECORD", "V17 historical records referenced by V0.2 Z02 purpose", "absent everywhere searched; no claim can be attributed"),
    ("MISSING-V2-PACKAGE", "V2 dual-plan package whose CDQ/AKV toy results V3 'preserved, not rerun'", "only embedded in V3 PDF Part II; original run env/logs absent; reproduced now bitwise"),
    ("MISSING-V3-ZIP", "Quantization_Triple_Independent_Research_Handoff_V3.zip named in PROMPT_KHOI_TAO_BA_AGENT.md", "not present; V3.1_CriticalFirst.zip present and manifest-verified"),
    ("MISSING-SESSION-OUTPUTS", "RESEARCH_STATE.md, NEXT_ACTIONS.md, FINDINGS.md, DECISIONS.md, gate ledger, run manifests required by ORCHESTRATION §7", "none exist: consistent with zero executed nodes"),
    ("MISSING-TOY-PROVENANCE", "toy runs' stdout, environment, commit, timestamps", "toy_results.json has no run manifest; numpy version of original run unknown"),
    ("UNAUDITED-BRANCH", "origin branch claude/hopeful-knuth-68qyvp @ b3ec3add", "listed by Z00 ls-remote; objects not in local store; outside snapshot; unaudited")]:
    L("Z02 search", item, claim, "none", None, "MISSING", note)
for c in json.loads((Z00 / "gate_evidence.json").read_text())["measured"]["missing_classes"]:
    L("Z00 missing_artifacts.md", f"MISSING-CLASS-{c}", f"handoff artifact class '{c}'", "none", Z00 / "missing_artifacts.md", "MISSING", "listed by Z00 TC-Z00-04")
dag = json.loads((D / "reconciled_dag.json").read_text())
partial = {"E01": "CDQ", "K01": "AKV", "R01": "REQ"}
for t, g in dag["v3_1"]["graphs"].items():
    for n in g["nodes"]:
        if n["id"] in partial:
            L(f"V3.1 {t} job_graph.csv", f"V31-{n['id']}", n["release_criteria"], "toy_cpu", tp[t], "PARTIAL_NOT_PASS",
              "toy_reference.py output exists and reproduces, but full node criteria not executed; state_template PENDING")
        else:
            L(f"V3.1 {t} job_graph.csv", f"V31-{n['id']}", f"{n['job']}: {n['release_criteria']}", "none", None, "NOT_RUN",
              f"wave {n['wave']}, kind {n['kind']}, state_template {n['state_template_status']}; no artifact; V3.1 DAG superseded for execution by V0.2")
for n in dag["v0_2"]["nodes"]:
    st = n["observed_status"]
    L("V0.2 RESEARCH_JOB_MATRIX", f"V02-{n['job_id']}-{n['code']}", f"{n['code']} estimated GPU-h {n['estimated_gpu_hours_plan_estimate']}", "plan_estimate", None,
      "PLAN_ESTIMATE_NOT_EVIDENCE", f"current status: {st}")
with open(D / "historical_evidence_ledger.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(led[0])); w.writeheader(); w.writerows(led)

# ------------------------------------------------------------------ reconciled_dag additions
dag["state_conflicts"] = json.loads((D / "scripts/state_conflicts.json").read_text())
dag["unresolved_edges"] = [
    {"edge": "V0.2 W1-01 Z02 purpose -> V3/V9/V17 historical records", "status": "UNRESOLVED_MISSING_TARGET"},
    {"edge": "V0.2 W2-04/05/06 (L02/L03/L04) -> W1-02 Z03 (G2 baseline parity)", "status": "PENDING_PARENT_NOT_RUN"},
    {"edge": "V0.2 W2-04/05/06 (L02/L03/L04) -> W1-03 Z04 (G3 novelty), which needs W0-02 Z01", "status": "PENDING_PARENT_NOT_RUN"},
    {"edge": "PROMPT_KHOI_TAO_BA_AGENT.md -> Quantization_Triple_Independent_Research_Handoff_V3.zip", "status": "UNRESOLVED_RENAMED (V3.1 zip present)"},
    {"edge": "V3 PDF 'Existing CDQ/AKV results preserved' -> V2 run provenance", "status": "UNRESOLVED_PROVENANCE (outputs reproduce bitwise; original env/log absent)"},
    {"edge": "V3.1 graph internal edges (348 + 34 dispatch-only)", "status": "ALL_RESOLVED (0 missing parents, 0 cycles)"}]
dag["stale_nodes"] = {"V3.1": [], "V0.2": [], "note": "No node has produced an output, so nothing can be STALE. V3.1 nodes are NOT_RUN and SUPERSEDED for execution by V0.2."}
dag["cross_plan_mapping_interpretation"] = {
    "note": "Z02 interpretation, not stated verbatim in either plan; used only to map legacy evidence.",
    "L01": ["E01", "K01", "R01 (toy evidence)", "CN/K08/R03N (not run)"],
    "L02": ["E05 (pointwise vs CDQ)", "E06 (true vs shuffled edges)"], "L03": ["K05 (same-grid solver)", "K06 (causal vs oracle)"],
    "L04": ["R03 (oracle capacity)", "R05 (oracle-to-router)"], "L05": ["E08", "E09", "E10/E11"], "L06": ["K07", "K09T", "K20"], "L07": ["R06", "R07", "R10/R11"]}
dag["status_legend"] = {"NOT_RUN": "no artifact exists", "PARTIAL_NOT_PASS": "some toy evidence, node criteria unmet",
                        "SUPERSEDED": "V3.1 plan nodes; V0.2 governs execution (KE_HOACH_TRIEN_KHAI_V0.2.md; V0.2 PDF §1)"}
(D / "reconciled_dag.json").write_text(json.dumps(dag, indent=1, ensure_ascii=False))
print("read_manifest rows", len(rows), "ledger rows", len(led))
from collections import Counter
print(Counter(r["status_label"] for r in led)); print(Counter(r["evidence_type"] for r in led))
