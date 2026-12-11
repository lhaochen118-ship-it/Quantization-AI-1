# NOVELTY matrix (T1.3) — status 2026-11-27. ✓ verified source seen this session · ○ classic, not re-verified · ⚠ unverified

| Module / claim | Closest prior art | What is the same | What would be new here | Verdict |
|---|---|---|---|---|
| HMM over map nodes with velocity constraints | Hansen & Browning, IROS 2014 (HMM sequence matching; velocity constraints fixed, Viterbi) ✓ [CMU RI page]; Doan et al. ICCV'19 / HM⁴ ✓; MPF Hausler et al. RA-L'19 (HMM over recent images) ✓ | HMM state = place, banded transitions | nothing by itself — **baseline**, not a contribution | prior art |
| M1 calibrated LLR emission with exact null (l(∅)=0), HT-weighted logistic fit | Molloy et al. training-free likelihood for VPR + Bayesian fusion ✓ (search result, details to read); SUE (Zaffar CVPR'24) ✓; FAB-MAP null/new place ○ | likelihood-style emission, off-map handling | exact LLR null within a mass-conserving HMM + case-control-correct calibration — **incremental** | weak novelty; value = correctness |
| M2 information-aware β_t from AR(1) emission, ρ_t label-free from descriptor change | generalised Bayes / coarsening (Bissiri'16, Miller & Dunson'19) ○; keyframing ○; Hussaini et al. receptiveness prediction (2503.06840) ✓; Malone dynamic sequence length ✓(v2.0) | tempering / deciding how much sequence evidence to trust | per-frame, label-free weight derived from an AR(1) conditional-emission Fisher-information argument | **possible novelty — but naive IA hurt under time-warp (E08); only claimable jointly with ME (below) if it wins** |
| ME: appearance-change emission for the latent velocity state | RatSLAM scanline-intensity visual odometry (speed from image-difference magnitude, Milford & Wyeth T-RO'08) ○; DPVO/ORB-SLAM mono VO ○ | image change as a speed cue | calibrated probabilistic *emission* of global-descriptor change observed by the HMM velocity state, coupled with evidence redundancy (same signal used for M2 and M3) | **candidate main contribution — requires E18 evidence** |
| Fixed-lag smoothing for VPR | standard HMM inference ○; SeqSLAM is non-causal in its original form ○ | — | none (reported as a capability/latency trade-off) | prior art |

Search queries run (WebSearch, 27/11/2026): "sequence-based visual place recognition HMM latent velocity image difference speed
estimate stop frames"; "visual place recognition temporal filtering correlated observations overconfidence tempering likelihood sequence".
No direct match for M2/ME was found in these two searches — this is **absence of evidence**, not proof of novelty.
Next: targeted search on RatSLAM VO details, "speed-adaptive SeqSLAM", "HMM place recognition odometry-free stop detection".

## Update 30/11/2026 (after F31–F33 and the re-checked literature in LITERATURE.md)
| Claim candidate | Closest prior art (verified) | Verdict |
|---|---|---|
| "Geometry/6DoF guided by a sequence filter" (M5) | Stenborg et al. 3DV 2020 (Bayesian filter of retrieval hypotheses + trajectory, then fine localisation) | **prior art** — our M5 results are a replication-style evidence, not a contribution |
| Geometric LLR as an HMM emission, propagated to frames without geometry, under a FAIR equal-budget protocol (F33) | MPF (fusion of several cues in an HMM), Badino 2011 (Bayes filter of features) | partial novelty: the *quantified* propagation (curve vs distance, thinning) and the fair-arm evidence on 5 datasets |
| Value-of-information geometric verification inside the HMM (same accuracy with 1/3 of the matcher calls, F33) | none found in two searches | **candidate contribution** (needs a targeted search before any claim) |
| THEORY T1: asymptotic AR(1) weight (1−ρ̂)/(1+ρ̂) predicts the dev-optimal tempering on regular-speed data (F31) | tempering/coarsening (Bissiri 2016, Miller & Dunson 2019) — general, not this estimator | candidate (analysis contribution); the finite-memory VIF version failed (H6b) |
| Emission-structure diagnosis (oracle 2×2, F32) | oracle-swap diagnostics are a standard design | analysis result, not a method novelty |
