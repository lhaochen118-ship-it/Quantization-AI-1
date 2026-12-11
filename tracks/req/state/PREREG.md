# REQ preregistration — threshold_version REQ-PREREG-v1 (written 2026-12-11, before any GPU/LLM run)

Candidate: REQ-v1.0 = per-token one-swap exchange-oracle targets (pool = top m=min(E,k+4) native logits, simplex weights
at fixed native gain g, frozen quantized expert codes, teacher block output from the aligned clean prefix) distilled
into a foldable affine router correction Delta W (zero init, no bias added), fixed k, no extra expert evaluation.
These thresholds are copied from plan.md section 4/8 and are never loosened. Any change => new threshold_version and
re-evaluation of every affected node; earlier evidence stays on file.

Primary quantization grid: W3A16, group 128 along the input dim, asymmetric min-max, fp16 scale + 3-bit zero, routed
experts only (attention, router, shared expert, embeddings, norms stay BF16; all bytes counted). Primary quantizer
(RTN vs GPTQ-style reimplementation) is chosen on R02 dev NLL only and then frozen (`R02_<F>.quant`).
W3-headroom risk (registered per R03N): at W3 the reweight/exchange headroom may be small or the quantization error
may be dominated by non-routing effects; a null H1/H2 at W3 is reported as such. We do NOT switch bit-width after
seeing W3 results; W2/W4 are only R13 (after R05+R06+R03N), with their own preregistration.

```json
{
 "threshold_version": "REQ-PREREG-v1",
 "candidate_version": "REQ-v1.0",
 "R02": {"hook_parity_max_rel": 1e-3, "req_block_rel_err_max": 1e-2, "route_agree_min": 0.999,
         "tie_definition": "|p_k - p_{k+1}| <= 1e-6 on fp32 router probabilities"},
 "H1": {"setting": "qprefix", "min_exchange_frac": 0.05, "n_seeds": 3, "min_layers_ci_pos": 4, "kkt_max": 1e-6},
 "H2": {"min_recovery": 0.20, "min_mse_gain_vs_best": 0.03,
        "baselines": ["native", "imitation", "imitation_opera", "reweight", "direct", "placebo", "shuffled", "noise"]},
 "H3": {"max_acc_drop": 0.01},
 "H4": {"min_excess_nll_reduction": 0.05, "aspirational": 0.10, "min_excess_denominator": 0.005, "abs_fallback": 0.002,
        "max_dev_acc_drop_pp": 1.0},
 "H5": {"max_load_increase_rel": 0.10, "new_drops": 0},
 "bootstrap": {"unit": "document", "reps": 2000, "ci": "95% percentile", "multiplicity": "Holm across primary family tests"}
}
```

## Definitions (fixed before runs)
- Data: C4 en train shards 0/1, dedup by text sha256; bucket sha256 mod 4: {0,1} calibration, 2 dev, 3 mechanism
  holdout; per seed s in {17,29,43}: 256/128/128 documents x 512 tokens ordered by sha256("s:hash"). Final test sets
  (WikiText-2 test, C4 validation, task test splits) are never opened before RFREEZE.
- Token traces: 8,192 tokens/layer on the mechanism holdout, equal-allocation stratified by native margin quartile x
  top-1 expert usage tercile; inclusion probabilities recorded; primary metrics are Horvitz-Thompson (natural)
  ratio estimates; unweighted (stratified) values reported too. 6 layers = linspace(0, n_moe-1, 6).
- D_native/D_weight/D_swap as plan section 2, metric M=I, fixed native gain g = sum of native top-k probabilities
  (OLMoE and Qwen1.5-MoE use norm_topk_prob=false; normalisation is never forced). Shared expert (Qwen) is subtracted
  consistently: routed target = teacher block output(h) - shared(h_student).
- H1 (R03): mean over the 6 layers of HT exchange increment (D_weight - D_swap)/D_native on quantized-prefix h
  (clean-h reported, not gating) >= 5%, pooled over 3 seeds (independent per-seed document bootstrap draws averaged),
  95% CI lower bound > 0, every seed point > 0, >= 4/6 layers with seed-averaged CI lower bound > 0, zero nesting
  violations, KKT residual <= 1e-6.
- H2 (R05, held-out mechanism docs, seed 17): recovery = sum_l (M_reweight - M_REQ)_l/Dn_l / sum_l (D_weight -
  D_swap)_l/Dn_l >= 0.20 with CI lower > 0; and 1 - M_REQ/M_best >= 3% with CI lower > 0, where best = lowest of the
  deployable baselines listed above (chosen on held-out point estimate, conservative for REQ). The exchange capacity
  CI must exclude 0 (else FAIL without R18 trigger). Oracles (fp route replay, binary replay, D_weight, D_swap) are
  reported, never used as baselines to beat.
- Matched budget (R05/R06 per-layer arms): Delta W [E,H] only; AdamW lr 5e-4; batch 256 tokens; <= 1500 updates per
  layer; early stop on exact block output MSE of a calibration-internal 1,024-token slice, check every 100, patience
  3; staged dev selection of exactly 5 configs per arm: T in {1, 0.7, 2} (lambda 1e-5, mu 0) -> lambda 1e-3 -> mu 0.1;
  KD target smoothing eps = 1e-3; gain-token weights 0.5 + 0.5 clip(rel_gain/q90, 0, 1); no-gain tokens keep
  teacher route targets. End-to-end controls (GEMQ-style LM-loss router FT, Router-KD on teacher next-token
  distribution) train the same Delta W of all routers jointly, lr 5e-4, 750 updates x 2 docs, same calibration docs.
- H3 (R06): progressive calibration over all MoE layers on actual student-prefix states; dev teacher-forced NLL
  improvement (native-quant minus REQ) CI lower > 0; free-run (256-token prefix, 64 greedy tokens) suffix
  KL(teacher||student) improvement CI lower > 0; dev top-1 next-token accuracy drop <= 1 pp; exact k on every token;
  expert codes unchanged. Comparison vs best router-FT baseline is reported (H4 precursor), not gating at R06.
- R18 trigger: R05 FAIL with exchange-capacity CI lower > 0. R19 trigger: R07 FAIL on load with R06 PASS.

## Addendum A (2026-12-11, before any R07/R08/R09/R14 run; adds definitions, changes no v1 threshold)
- R07 (H5 + dev quality): routers from the R06 shard (same codes required: code sha256 must equal R06's).
  Load = expert assignment counts of the deployed same-k router on 64 C4 dev docs (primary) and OOD dev slices
  (codeparrot, wikipedia vi/de, when present; reported, not gating). H5: mean-over-MoE-layers max/mean load of REQ
  vs native-quant router, relative increase <= 10%; token drops: none possible without a capacity factor (OLMoE /
  Qwen1.5-MoE), any route with != k experts counts as a drop. Utilisation JS divergence vs native reported.
  Dev quality: zero-shot validation splits, first 500 items by sha256 of item text: ARC-E, ARC-C, HellaSwag, PIQA
  (acc_norm = log-likelihood / continuation characters) and WinoGrande (acc, partial scoring); macro = equal-task
  mean; REQ macro drop vs native-quant <= 1 pp (point), paired item bootstrap CI reported. Validation splits only.
- R08: seeds 17, 29, 43; frozen R05-selected configs (no re-selection), R06 arms = native, REQ, and the best R06
  router baseline (lowest dev NLL in R06, locked as R06_<F>.best_baseline). PASS = every seed positive direction on
  recovery, MSE gain vs best block baseline, dev dNLL and free-run dKL; and pooled (documents of the 3 seeds stacked,
  document bootstrap) H2 and H3 criteria met with the v1 thresholds.
- R09: folded BF16 router + dequantized expert tensors written into the native modules; PASS = route agreement
  excl. ties >= 0.999 and logits rel err <= 1e-2 vs the REQ path, exact k, codes unchanged and equal to R06's, no
  extra experts, router bytes unchanged. Latency (32 prompts x 512 prefill, 32-token greedy decode) is recorded with
  the kernel limitation (no packed W3 kernel offline); no speed claim.
- R14 (Wave 2 diagnostic, CPU from R03 traces, 2,048 tokens/file): one-swap at m=k+2 vs m=k+4, full pool (all
  k-subsets of the m pool), approximate solver (30 FISTA iters, no active-set refinement) vs exact; PASS = valid
  nesting D_full <= D_swap(m) <= D_swap(k+2) <= D_weight on every token.
- R13 (Wave 2, after R05+R06+R03N): W2 and W4 pilots, seed 17, same group 128 grid, frozen R05 configs and R06 best
  baseline; H2/H3 statistics computed per bit with v1 thresholds and stored per variant (never pooled across bits,
  no switch of the primary W3 claim). Node PASS = valid completed pilots.
- R15 (Wave 2, after R05+R06): calibration trace budgets 2,048 and 32,768 tokens/layer (8,192 = R05), frozen
  configs, all R05 arms; node PASS = valid learning-curve points; realised fraction of oracle gain reported.
