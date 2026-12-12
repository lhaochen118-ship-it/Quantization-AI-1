"""L01: build LEGACY_EVIDENCE_LEDGER.csv (TC-L01-01..03). Usage: python -I build_l01_ledger.py <repo_root> <l01_dir>"""
import csv, hashlib, json, sys
from pathlib import Path

ROOT, D = Path(sys.argv[1]), Path(sys.argv[2])
V31 = ROOT / "runs/Z00/20261212T142037Z/extracted_snapshot/Quantization_Triple_Research_Handoff_V3.1_CriticalFirst"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p): return str(Path(p).relative_to(ROOT))
ver = json.loads((D / "repro/toy_claim_verification.json").read_text())
rows = []
def R(track, item, component, description, location, evidence_type, path, label, status, notes):
    rows.append(dict(track=track, item_id=item, component=component, description=description, location=location,
                     evidence_type=evidence_type, evidence_path=rel(path) if path else "", sha256=sha(path) if path else "",
                     evidence_label=label, status=status, notes=notes))

T = {t: V31 / f"{f}/toy_reference.py" for t, f in (("CDQ", "01_CDQ"), ("AKV", "02_AKV"), ("REQ", "03_REQ"))}
J = {t: V31 / f"{f}/toy_results.json" for t, f in (("CDQ", "01_CDQ"), ("AKV", "02_AKV"), ("REQ", "03_REQ"))}
P = {t: V31 / f"{f}/plan.md" for t, f in (("CDQ", "01_CDQ"), ("AKV", "02_AKV"), ("REQ", "03_REQ"))}
TOY, NA = "toy_cpu", "none"

# ---------------- CDQ (TC-L01-01)
R("CDQ", "CDQ-PROV-01", "pair_generation", "toy: x0=base-edit, x1=base+edit; base~N(0,diag[2,2,2,.25,.25]^2), edit~N(0,diag[.1,.1,.1,1,1]^2); mode study uses synthetic scalar errors e~N(0,0.8)",
  "01_CDQ/toy_reference.py L5-7, L25-27", TOY, T["CDQ"], "toy_cpu", "LOCATED_TOY", "synthetic Gaussian pairs on a 5-dim linear teacher; no semantic edits")
R("CDQ", "CDQ-PROV-02", "pair_generation", "LLM programmatic intervention-graph generator (F1-F4 families, relevant/nuisance edits, checker_hash)",
  "01_CDQ/plan.md §05", NA, None, "plan_only", "NOT_IMPLEMENTED", "no generator code, no graph.jsonl, no manifest exists")
R("CDQ", "CDQ-PROV-03", "loss", "toy: pointwise objective p=mean((e0^2+e1^2)/2) vs CDQ p+0.5*d with d=mean((e1-e0)^2); fixed lambda_D=0.5",
  "01_CDQ/toy_reference.py L28-32", TOY, T["CDQ"], "toy_cpu", "LOCATED_TOY", "lambda_D fixed (no tuning); exhaustive argmin over 1024 codes")
R("CDQ", "CDQ-PROV-04", "loss", "LLM objective L=KL+anchor+diff(Huber,normalized)+margin+reg; Solver A discrete coordinate refinement",
  "01_CDQ/plan.md §03-04", NA, None, "plan_only", "NOT_IMPLEMENTED", "no solver code exists")
R("CDQ", "CDQ-PROV-05", "calibration_split", "toy: fit 256 pairs (x0,x1), test 1024 pairs (t0,t1), independent draws from same per-seed RNG",
  "01_CDQ/toy_reference.py L27", TOY, T["CDQ"], "toy_cpu", "LOCATED_TOY", "no dev split; selection is argmin on fit, evaluated once on test")
R("CDQ", "CDQ-PROV-06", "calibration_split", "LLM splits fit 2048 / dev 512 / held-out 2000 / OOD 2000 pairs; C4/WikiText ordinary text",
  "01_CDQ/plan.md §05", NA, None, "plan_only", "NOT_IMPLEMENTED", "")
R("CDQ", "CDQ-PROV-07", "seeds", "toy: mode study default_rng(17); lattice seeds 0..19; plan LLM seeds 17/29/43 (never used)",
  "01_CDQ/toy_reference.py L4, L23", TOY, T["CDQ"], "toy_cpu", "LOCATED_TOY", "")
R("CDQ", "CDQ-PROV-08", "toy_results", "toy_results.json re-executed (python -I, numpy 2.5.3): bitwise identical sha256",
  "repro/01_CDQ/toy_results.rerun.json", TOY, D / "repro/01_CDQ/toy_results.rerun.json", "toy_cpu", "REPRODUCED_BITWISE", "135/135 leaves identical")
R("CDQ", "CDQ-PROV-09", "identity_checks", "covariance identity, midpoint/anchor identity, sufficient sign-retention condition asserted on 10000 pairs",
  "01_CDQ/toy_reference.py L12-17", TOY, T["CDQ"], "toy_cpu (verified math identity)", "REPRODUCED_BITWISE", "asserts pass on rerun; elementary identities, not a finding")
cs = ver["cdq_lattice_stats"]
R("CDQ", "CDQ-PROV-10", "claimed_metric_downgrade", "plan: 'small exact-lattice benefit' (diff MSE 0.141501->0.136503)",
  "01_CDQ/plan.md Appendix", TOY, D / "repro/toy_claim_verification.json", "toy_cpu", "DOWNGRADED_INCONCLUSIVE",
  f"number reproduces but driven by 1/20 seeds; seed-bootstrap 95% CI of delta {[round(x,4) for x in cs['paired_diff_mse_delta_CI95_seed_bootstrap']]} includes 0")
R("CDQ", "CDQ-PROV-11", "claimed_metric_downgrade", "mode study: opposite-mode sign retention 0.8029 > common-mode 0.6139",
  "01_CDQ/plan.md Appendix", TOY, J["CDQ"], "toy_cpu", "RETAINED_MIXED", "counterintuitive: differential MSE does not predict correctness; retained as negative/mixed")
R("CDQ", "CDQ-PROV-12", "llm_metrics", "DNR, pair sign retention, contrast direction retention, PPL on any LLM", "01_CDQ/plan.md §08-12", NA, None,
  "none", "NO_EVIDENCE", "no LLM CDQ number exists anywhere; any such claim must be treated as unsupported")

# ---------------- AKV (TC-L01-02)
R("AKV", "AKV-PROV-01", "cache_simulation", "toy: single head, n=32 cached tokens, d=8; K~N(0,I); V correlated (K@mix+0.4 noise) or independent",
  "02_AKV/toy_reference.py L32-36", TOY, T["AKV"], "non_causal_diagnostic", "LOCATED_TOY", "no sequence order, no RoPE, no GQA, no LLM cache")
R("AKV", "AKV-PROV-02", "anchor_construction", "toy: 64 anchor queries ~N(0,I) drawn independently of the cache; fit and 'anchor' evaluation on the same queries",
  "02_AKV/toy_reference.py L37, L40-42", TOY, T["AKV"], "non_causal_diagnostic (anchor split = in-sample oracle-like fit)", "DOWNGRADED_NON_CAUSAL",
  "anchors are not past queries: no seal/residual-window causality; anchor-split numbers (29.7-41.2% gains) are in-sample and never deployable evidence")
R("AKV", "AKV-PROV-03", "kv_solver", "toy: K RTN per-channel (fixed); V per-token floor/ceil coordinate descent, 3 sweeps, exact residual update; separate target=P'V, coupled target=PV (FP output), original_key_fit uses FP attention P",
  "02_AKV/toy_reference.py L8-21, L39-41", TOY, T["AKV"], "toy_cpu", "LOCATED_TOY", "no direct joint K/V output-optimisation control (strongest control in V0.2 TC-L03-01) exists in toy")
R("AKV", "AKV-PROV-04", "query_splits", "toy: anchor (64, in-sample), heldout (256 iid N(0,I)), shifted (256 N(1,4))",
  "02_AKV/toy_reference.py L37, L42", TOY, T["AKV"], "non_causal_diagnostic", "LOCATED_TOY", "heldout/shifted are out-of-sample but synthetic iid; no future-vs-past distinction")
R("AKV", "AKV-PROV-05", "memory_accounting", "physical bytes, scales/zeros, residual window, probe state, encode cost",
  "02_AKV/plan.md §03 (spec only)", NA, None, "none", "MISSING", "toy keeps identical grids across methods (so equal code bytes by construction) but performs no byte or latency accounting")
R("AKV", "AKV-PROV-06", "toy_results", "toy_results.json re-executed: bitwise identical", "repro/02_AKV/toy_results.json", TOY,
  D / "repro/02_AKV/toy_results.json", "non_causal_diagnostic", "REPRODUCED_BITWISE", "22177/22177 leaves identical; decomposition assert passes on all 2160 records")
for r in ver["akv_seed_table"]:
    if r["split"] == "anchor":
        continue
    R("AKV", f"AKV-SEED-{r['regime'][:4]}-{r['bits']}b-{r['split']}", "claimed_metric_seedlevel",
      f"coupled vs separate relative MSE gain {round(100*r['coupled_vs_separate_rel_gain_mean'],1)}% (seed-bootstrap CI {[round(100*x,1) for x in r['CI95_seed_bootstrap']]}%); coupled<separate in {r['coupled_wins_vs_separate']}/30 seeds; separate<RTN in {r['separate_wins_vs_rtn']}/30",
      "repro/toy_claim_verification.json akv_seed_table", TOY, D / "repro/toy_claim_verification.json", "non_causal_diagnostic", "VERIFIED_TOY_NON_CAUSAL",
      "toy seeds are the only independent units; not a model-level significance claim")
R("AKV", "AKV-PROV-07", "claimed_metric_downgrade", "plan headline 'coupled 20.3% / 23.0% lower than separate (2-bit heldout)'", "02_AKV/plan.md §04", TOY,
  J["AKV"], "non_causal_diagnostic", "DOWNGRADED_NON_CAUSAL", "numbers reproduce exactly; label downgraded to non-causal synthetic diagnostic; shifted-query gain only 8.8% and separate loses to RTN (13/30)")
R("AKV", "AKV-PROV-08", "llm_metrics", "any real-trace attention-output error, KL/NLL, retrieval, bytes, latency", "02_AKV/plan.md §06-08", NA, None,
  "none", "NO_EVIDENCE", "no AKV LLM number exists")

# ---------------- REQ (TC-L01-03)
R("REQ", "REQ-PROV-01", "oracle_exchange", "toy: k=2 native top-2 softmax routing; oracle = best of native pair + 4 one-swap pairs in top-4 pool, exact segment projection to the token's teacher output",
  "03_REQ/toy_reference.py L7-20, L28", TOY, T["REQ"], "oracle_upper_bound", "LOCATED_TOY", "oracle uses each evaluated token's own teacher target -> upper bound, never deployable")
R("REQ", "REQ-PROV-02", "candidate_pool", "toy: top m=4 router logits of 8 synthetic linear experts (d=12), symmetric 4-level per-expert grid",
  "03_REQ/toy_reference.py L15, L23-26", TOY, T["REQ"], "toy_cpu", "LOCATED_TOY", "candidate recall vs unrestricted pool never measured")
R("REQ", "REQ-PROV-03", "router_features", "toy: learned router features = raw input x (12 dims) + bias; ridge (lambda=10) on centred log oracle soft labels (smoothing 0.001)",
  "03_REQ/toy_reference.py L29-31", TOY, T["REQ"], "learned_router", "LOCATED_TOY", "affine in x; synthetic router logits are x@r, so correction is foldable")
R("REQ", "REQ-PROV-04", "train_test_split", "toy: per seed 1400 iid rows; train 0-899, dev 900-1099 (blend a in {0,.1,.25,.5,1} chosen on dev), test 1100-1399",
  "03_REQ/toy_reference.py L31-36", TOY, T["REQ"], "toy_cpu", "LOCATED_TOY", "rows are iid tokens, so no document/domain split is possible in toy (V0.2 TC-L04-05 requires one)")
R("REQ", "REQ-PROV-05", "toy_results", "toy_results.json re-executed: bitwise identical", "repro/03_REQ/toy_results.json", TOY,
  D / "repro/03_REQ/toy_results.json", "toy_cpu", "REPRODUCED_BITWISE", "560/560 leaves identical; nested oracle inequalities asserted per token")
rs = ver["req_seed_stats"]
for c in ("0", "0.5", "0.9"):
    R("REQ", f"REQ-ORACLE-corr{c}", "oracle_upper_bound", f"one-swap oracle exchange gain {round(100*json.loads((J['REQ']).read_text())['summary'][c]['exchange_gain'],2)}% of native MSE (seed CI {[round(100*x,1) for x in rs[c]['oracle_exchange_gain_CI95_seed_bootstrap']]}%)",
      "03_REQ/toy_results.json summary", TOY, J["REQ"], "oracle_upper_bound", "ORACLE_ONLY_NOT_DEPLOYABLE", "kept separate from learned-router row")
    R("REQ", f"REQ-LEARNED-corr{c}", "learned_router_result", f"ridge router test gain {round(100*rs[c]['student_gain_mean'],3)}% (seed CI {[round(100*x,2) for x in rs[c]['student_gain_CI95_seed_bootstrap']]}%); captures {round(100*rs[c]['fraction_of_oracle_exchange_gain_captured_by_student'],2)}% of oracle gain; nonzero blend in {rs[c]['seeds_with_nonzero_blend']}/20 seeds",
      "03_REQ/toy_results.json rows", TOY, J["REQ"], "learned_router", "NEGATIVE_TOY", "near-zero transfer: the decisive open question for L04")
R("REQ", "REQ-PROV-06", "llm_metrics", "any OLMoE/Qwen-MoE capacity, router transfer, suffix NLL, load", "03_REQ/plan.md §7-9", NA, None,
  "none", "NO_EVIDENCE", "no REQ LLM number exists")
with open(D / "LEGACY_EVIDENCE_LEDGER.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "rows")
