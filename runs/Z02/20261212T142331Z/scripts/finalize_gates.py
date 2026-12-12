"""Write job_manifest.json + gate_evidence.json for Z02 and L01 (V0.2 evidence contract).
Usage: python -I finalize_gates.py <repo_root> <z02_dir> <l01_dir>"""
import csv, hashlib, json, platform, subprocess, sys, time
from pathlib import Path

ROOT, Z, L = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
Z00 = ROOT / "runs/Z00/20261212T142037Z"; SNAP = Z00 / "extracted_snapshot"
V31 = SNAP / "Quantization_Triple_Research_Handoff_V3.1_CriticalFirst"; V02 = SNAP / "Quantization_AI_Agent_Execution_Plan_V0.2_Package"
NOW = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p): return str(Path(p).relative_to(ROOT))
def shaj(o): return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()
commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
import numpy
env = {"python": sys.version, "platform": platform.platform(), "numpy": numpy.__version__,
       "pdftotext": "24.02.0 (poppler)", "interpreter_flags": "-I (isolated); scripts run from scratch cwd",
       "gpu": "none (CPU-only job)", "torch": "not used"}


def manifest(d, job, deps, inputs, config, extra=None):
    m = {"job_id": job, "dependencies": deps, "source_commit": commit, "config": config, "config_hash": shaj(config),
         "inputs": [{"path": rel(p), "sha256": sha(p), "bytes": Path(p).stat().st_size} for p in inputs],
         "environment": env, "created_utc": NOW}
    if extra:
        m.update(extra)
    (d / "job_manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))


def gate(d, job, gname, status, criteria, measured, rationale, extra=None):
    assert status in ("PASS", "FAIL", "BLOCKED")
    if status == "PASS":
        assert all(c["passed"] for c in criteria)
    arts = {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob("*")) if p.is_file() and p.name != "gate_evidence.json"}
    g = {"job_id": job, "gate": gname, "status": status, "criteria": criteria, "measured": measured, "rationale": rationale,
         "artifact_sha256": arts, "source_commit": commit, "threshold_version": "V0.2", "decided_utc": NOW}
    if extra:
        g.update(extra)
    (d / "gate_evidence.json").write_text(json.dumps(g, indent=1, ensure_ascii=False))
    return g


# ------------------------------------------------------------------ Z02
inv = [SNAP / r["path"] for r in csv.DictReader(open(Z00 / "source_inventory.csv"))]
z_inputs = inv + [ROOT / "README.md", ROOT / "KE_HOACH_TRIEN_KHAI_V0.2.md"] + [Z00 / f for f in
           ("archive_manifest.json", "source_inventory.csv", "missing_artifacts.md", "Z00_GATE.md", "gate_evidence.json", "job_manifest.json")] \
          + [L / "repro/toy_claim_verification.json"]
manifest(Z, "Z02", ["W0-01 Z00 (G0 PASS, runs/Z00/20261212T142037Z)"], z_inputs,
         {"job": "W1-01 Z02", "gate": "G0R", "test_cases": ["TC-Z02-01", "TC-Z02-02", "TC-Z02-03", "TC-Z02-04"],
          "scripts": ["scripts/dag_audit.py", "scripts/build_z02.py", "scripts/finalize_gates.py", "scripts/pdf_coverage_check.py"],
          "toy_rerun": "python -I toy_reference.py in scratch copy (outputs stored in runs/L01/20261212T142331Z/repro)",
          "unit_test_rerun": "python -I, sys.path=scratch copy; test_scheduler + test_priority_scheduler"},
         {"note": "input runs/L01/.../repro/toy_claim_verification.json is a sibling artifact of the parallel L01 run (same stamp), used for ledger claim values"})
rm = list(csv.DictReader(open(Z / "read_manifest.csv")))
led = list(csv.DictReader(open(Z / "historical_evidence_ledger.csv")))
dag = json.loads((Z / "reconciled_dag.json").read_text())
chk = dag["consistency_checks"]
snap_rows = [r for r in rm if r["scope"] == "extracted_snapshot"]
from collections import Counter
ut = (Z / "repro/scheduler_unit_tests_rerun.log").read_text()
toy_same = all(sha(V31 / t / "toy_results.json") == sha(p) for t, p in [
    ("01_CDQ", L / "repro/01_CDQ/toy_results.rerun.json"), ("02_AKV", L / "repro/02_AKV/toy_results.json"), ("03_REQ", L / "repro/03_REQ/toy_results.json")])
graphs = dag["v3_1"]["graphs"]
acyc = all(g["acyclic"] and not g["missing_parents"] and not g["duplicate_ids"] for g in graphs.values()) and \
       dag["v3_1"]["merged_scientific_plus_dispatch_graph"]["acyclic"] and dag["v0_2"]["analysis"]["acyclic"] and not dag["v0_2"]["analysis"]["missing_parents"]
crit = [
    {"id": "TC-Z02-01", "desc": "read manifest lists every snapshot file as read/skipped/unreadable", "passed": len(snap_rows) == len(inv) == 43 and all(r["status"] in ("read", "skipped", "unreadable") for r in rm)},
    {"id": "TC-Z02-02", "desc": "each claimed run matched to config/commit/logs/metrics/raw outputs/checkpoints; no exit code treated as PASS", "passed": toy_same and "Ran 18 tests" in ut and ut.rstrip().endswith("OK")},
    {"id": "TC-Z02-03", "desc": "all job graphs parsed; acyclic; missing parents/unresolved edges marked; view consistency", "passed": acyc and all(c["passed"] for c in chk) and len(dag["unresolved_edges"]) > 0},
    {"id": "TC-Z02-04", "desc": "ledger of failed/mixed/blocked/inconclusive/not-run experiments preserved", "passed": all(r["evidence_type"] in ("toy_cpu", "unit_test", "plan_estimate", "none") and r["status_label"] for r in led)
     and any(r["status_label"] == "NEGATIVE_TOY" for r in led) and any(r["status_label"] == "NOT_RUN" for r in led) and any(r["status_label"] == "MISSING" for r in led)},
    {"id": "G0R-LABELS", "desc": "all historical claims have evidence labels and provenance", "passed": all(r["evidence_type"] and r["status_label"] and (r["evidence_path"] == "" or len(r["sha256"]) == 64) for r in led)},
    {"id": "G0R-CONFLICTS", "desc": "state conflicts documented", "passed": len(dag["state_conflicts"]) >= 1}]
meas = {"snapshot_files": len(inv), "read_manifest_rows": len(rm), "read_status_counts": dict(Counter(r["status"] for r in rm)),
        "ledger_rows": len(led), "ledger_status_counts": dict(Counter(r["status_label"] for r in led)),
        "ledger_evidence_type_counts": dict(Counter(r["evidence_type"] for r in led)),
        "toy_results_bitwise_reproduced": toy_same, "unit_tests_rerun": "18/18 OK",
        "graphs": {t: {k: g[k] for k in ("node_count", "edge_count", "acyclic", "same_wave_edges")} for t, g in graphs.items()},
        "v31_all_nodes": 148, "v31_merged_dispatch_edges": dag["v3_1"]["merged_scientific_plus_dispatch_graph"]["edge_count"],
        "v02": {k: dag["v0_2"]["analysis"][k] for k in ("node_count", "edge_count", "acyclic", "same_wave_edges")},
        "consistency_checks_passed": f"{sum(c['passed'] for c in chk)}/{len(chk)}", "state_conflicts": len(dag["state_conflicts"]),
        "unresolved_edges": len(dag["unresolved_edges"]), "gpu_or_llm_runs_found": 0,
        "missing_historical_records": ["V3", "V9", "V17"]}
gate(Z, "Z02", "G0R — state reconciled", "PASS" if all(c["passed"] for c in crit) else "FAIL", crit, meas,
     "Only CPU toy runs (3) and scheduler unit tests (18) exist; both reproduce exactly. No GPU/LLM run exists or is claimed. "
     "All graphs acyclic with zero missing parents; 18/18 consistency checks pass. Every claim labelled toy_cpu/unit_test/plan_estimate/none with provenance; "
     "12 state conflicts documented. V3/V9/V17 historical records referenced by V0.2 are absent and recorded MISSING (no claim attributable). "
     "PASS concerns state reconciliation only, not any method.")

# ------------------------------------------------------------------ L01
l_inputs = [V31 / f"{t}/{f}" for t in ("01_CDQ", "02_AKV", "03_REQ") for f in ("plan.md", "toy_reference.py", "toy_results.json", "PROMPT_TIEP_TUC.md", "job_graph.csv")] + \
           [V31 / "README.md", V31 / "ORCHESTRATION.md", V31 / "Quantization_Triple_Independent_Research_Master_Plan_V3.pdf",
            V02 / "RESEARCH_JOB_MATRIX_V0.2.csv", V02 / "RESEARCH_TEST_CASES_V0.2.csv", V02 / "Quantization_AI_Agent_Execution_Plan_V0.2.pdf",
            Z00 / "gate_evidence.json", Z00 / "source_inventory.csv"]
spec_sha = sha(L / "legacy_reproduction_specs.md")
manifest(L, "L01", ["W0-01 Z00 (G0 PASS, runs/Z00/20261212T142037Z)"], l_inputs,
         {"job": "W1-07 L01", "gate": "L0", "test_cases": ["TC-L01-01", "TC-L01-02", "TC-L01-03", "TC-L01-04"],
          "toy_rerun": "cp toy_reference.py -> scratch; python -I toy_reference.py; compare sha256 to archived toy_results.json",
          "scripts": ["scripts/verify_toy_claims.py", "scripts/build_l01_ledger.py", "(Z02) scripts/finalize_gates.py"],
          "bootstrap": {"resamples": 10000, "seed": 0, "unit": "toy seed"},
          "spec_version": "L01-SPEC-1.0", "target_compute_for_specs": "Kaggle T4x2, fp16, ~12h sessions"},
         {"model_data_hashes": "none used (CPU toy only)", "preregistration_spec_sha256": spec_sha})
ver = json.loads((L / "repro/toy_claim_verification.json").read_text())
lg = list(csv.DictReader(open(L / "LEGACY_EVIDENCE_LEDGER.csv")))
spec = (L / "legacy_reproduction_specs.md").read_text()
def has(track): return [r for r in lg if r["track"] == track]
cl = ver["claims"]
def track_ok(t): return all(c["matches_raw"] in (True, None) for c in cl if c["track"] == t) and ver["rerun_bitwise_identical"][{"CDQ": "01_CDQ", "AKV": "02_AKV", "REQ": "03_REQ"}[t]]
spec_fields = ["Model", "Data", "Arms", "Primary metric", "PASS", "Seeds", "Stopping rule", "Runtime", "ESTIMATE", "bootstrap"]
specs_ok = all(s in spec for s in ("### L02", "### L03", "### L04")) and all(f in spec for f in spec_fields) and spec.count("**Runtime.** ESTIMATE") == 3
crit = [
    {"id": "TC-L01-01", "desc": "CDQ: pair-gen, loss, calibration split, seeds, toy results, claimed metrics located; each number maps to raw evidence or is downgraded",
     "passed": track_ok("CDQ") and {"pair_generation", "loss", "calibration_split", "seeds", "toy_results"} <= {r["component"] for r in has("CDQ")} and any(r["status"].startswith("DOWNGRADED") for r in has("CDQ"))},
    {"id": "TC-L01-02", "desc": "AKV: cache simulation, anchors, K/V solver, query splits, memory accounting located; oracle/future-query results labelled non-causal",
     "passed": track_ok("AKV") and {"cache_simulation", "anchor_construction", "kv_solver", "query_splits", "memory_accounting"} <= {r["component"] for r in has("AKV")}
     and all("non_causal" in r["evidence_label"] or r["component"] in ("kv_solver", "memory_accounting", "llm_metrics") for r in has("AKV"))},
    {"id": "TC-L01-03", "desc": "REQ: oracle exchange, candidate pool, router features, split, ridge results located; oracle upper bound kept separate from learned router",
     "passed": track_ok("REQ") and {"oracle_exchange", "candidate_pool", "router_features", "train_test_split", "oracle_upper_bound", "learned_router_result"} <= {r["component"] for r in has("REQ")}
     and all(r["evidence_label"] == "oracle_upper_bound" for r in has("REQ") if r["component"] == "oracle_upper_bound")
     and all(r["evidence_label"] == "learned_router" for r in has("REQ") if r["component"] == "learned_router_result")},
    {"id": "TC-L01-04", "desc": "exactly one bounded, preregistered falsification experiment per legacy track (model, split, arms, metric, threshold, bootstrap CI, seeds, stopping rule, runtime estimate); no grids",
     "passed": specs_ok},
    {"id": "L0-REPRO", "desc": "historical evidence reproducible or clearly downgraded", "passed": all(ver["rerun_bitwise_identical"].values()) and ver["n_claims_matching"] == 36}]
meas = {"toy_rerun_bitwise_identical": ver["rerun_bitwise_identical"], "quoted_numeric_claims": 36, "claims_matching_raw": ver["n_claims_matching"],
        "ledger_rows": len(lg), "ledger_status_counts": dict(Counter(r["status"] for r in lg)),
        "cdq_lattice_diff_delta_CI95": ver["cdq_lattice_stats"]["paired_diff_mse_delta_CI95_seed_bootstrap"], "cdq_seeds_with_code_change": 1,
        "akv_2bit_corr_heldout_coupled_vs_separate_pct": 19.9, "akv_2bit_corr_shifted_coupled_vs_separate_pct": 8.8,
        "req_learned_fraction_of_oracle_gain": {c: ver["req_seed_stats"][c]["fraction_of_oracle_exchange_gain_captured_by_student"] for c in ver["req_seed_stats"]},
        "llm_level_evidence_any_track": False,
        "falsification_specs": {"L02": "Qwen2.5-0.5B-Instruct W3g128 GPTQ-init; A2 true-pair vs A1 pointwise vs A3 shuffled; R>=10% both, CI>0; NLL non-inferior ln(1.02)",
                                "L03": "Qwen2.5-0.5B 2-bit KV (K per-channel, V per-token, B=32, R=128); causal coupled vs strongest of RTN/separate/direct-joint; suffix KL reduction >=5%, CI>0, 2k&8k",
                                "L04": "OLMoE-1B-7B-0924 experts W3g128 RTN; 3 bounded estimators, val-selected; F>=0.25 of oracle gain, CI excl 0, suffix NLL non-inferior +0.002"},
        "preregistration_spec_sha256": spec_sha, "runtime_estimates_T4": {"L02": "4-8 h (ESTIMATE)", "L03": "3-6 h (ESTIMATE)", "L04": "4-8 h on T4x2 (ESTIMATE)"},
        "release_blockers_for_L02_L04": ["Z03 G2 not run", "Z04 G3 not run (needs Z01)"]}
gate(L, "L01", "L0 — legacy evidence integrity", "PASS" if all(c["passed"] for c in crit) else "FAIL", crit, meas,
     "All three V3.1 toy artifacts reproduce bitwise and all 36 quoted numbers match raw records; CDQ lattice benefit downgraded to inconclusive (1/20 seeds), "
     "AKV toy labelled non-causal synthetic diagnostic (anchor split in-sample), REQ oracle kept separate from learned router (learned <=0.66% of oracle gain: negative). "
     "No LLM-level evidence exists for any legacy track. One preregistered decisive falsification spec per track (L02/L03/L04), no grids; "
     "they remain unreleasable until Z03 G2 and Z04 G3 pass.", {"preregistration_spec_sha256": spec_sha})
print(json.dumps({"Z02": [c["passed"] for c in json.loads((Z / "gate_evidence.json").read_text())["criteria"]],
                  "L01": [c["passed"] for c in json.loads((L / "gate_evidence.json").read_text())["criteria"]]}))
