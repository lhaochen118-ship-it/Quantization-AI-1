# HYPOTHESES — pre-registered (thresholds locked before the corresponding test run)

Status: [H] untested · [S+] supported on dev/limited · [S−] refuted on dev/limited · [V+]/[V−] verified · [~] inconclusive
H1–H19 are inherited verbatim from Master Plan v2.0 §5.3. H20+ are new in Master Plan v3 (HMM-centred method).
Evidence for each status change must cite run IDs from `registry/runs.jsonl`.

| ID | Statement (short) | Support criterion | Refute criterion | Status | Evidence |
|---|---|---|---|---|---|
| H1 | Non-oracle HMM ΔR@1>0 vs single image (paired block CI95 excl. 0) | ≥3/4 datasets with single R@1 in 0.3–0.95 | CI∋0 or negative on ≥2 datasets | [S+] | E01/E18: Nordland (incl. time-warp), CMU, RobotCar all CIs >0 for NetVLAD/CosPlace; F01, F08 |
| H2 | Inverted-U gain vs single-image accuracy | ≥30 cells, quadratic coef<0, peak 0.3–0.8 | monotone/flat | [S−] refuted 30/11 | F30: 126 cells / 21 datasets, quadratic c = +0.19 [−0.64, +0.73]; gain monotone (ceiling); normalised gain flat in x, set by regime (H28) |
| H3 | Time-warp removes ≥50% of the v=1 legacy gain | — | <20% | [S+] | fixed-kernel gain SALAD 0.175→0.061 (−65%); F04 |
| H5 | ρ̂ increases as stride decreases; NLL/CW grow with frame rate for naive HMM | ρ̂≥0.3 at stride 1 on ≥3 datasets | ρ̂<0.1 or no dose-response | [S+] | F31 / run 20261130-515: ρ̂ nordseg 0.80/0.71/0.55 (stride 1/2/5), CMU 0.69 → 0.41 (every 3rd), ≥ 0.3 at native rate on 5/5 |
| H6b | β=1/VIF(ρ̂) close to dev-optimal β* | |β−β*|≤0.1 in ≥80% cells | >0.2 in >50% cells | [S−] 30/11 | F31: 1/VIF within 0.1 of β* on 4/8; asymptotic (1−ρ)/(1+ρ) within 0.06 on 7/9 (all but 4Seasons) — H6a near-miss (78 %) |
| H7 | Calibrated LLR + null reduces NLL ≥10% vs softmax-τ | ≥2 datasets | <3% on ≥2 datasets | [S−] | E01 v2: LLR NLL ≥ τ on CMU/Nordland; off-map AUROC 0.979 vs 0.988 (F12) |
| H9 | Distinctiveness (hubness) correction reduces lock-in ≥30% | | <10% | [S−] via H37 | tested as H37 in E52 (emission-level hubness, not lock-in): no pooled gain (F42) |
| H10 | Oracle-emission swap reduces error more than oracle-transition swap | ≥3/4 datasets | reverse | [S+] 30/11 | F32 / runs 20261130-512/513/514/516: error removed by oracle emission vs oracle transition 95/22, 99/83, 83/−3, 92/28 % |
| H13 | Held-out dataset keeps ≥50% in-domain gain | | | [S+] (2 datasets) | E21 cross-dataset transfer cmu↔rc: 61–100 % of the in-domain gain kept in 4/4 cells (runs 20261127-060…066) |
| H14 | Filter update ≤10 ms/frame at M≈30k | | >50 ms | [S+] K=1 (0.8 ms), [~] K=6 (22.5 ms) | E23 runtime |
| H11 | HMM-guided geometry +≥5 pt at tight thresholds (night) or same accuracy with ≤50% matching | | <2 pt | partial | F19: NetVLAD all +2.1 (0.5 m) / +4.0 (5 m) CI>0; night +3.3/+6.1 n.s.; SALAD 0 |
| H17 | (p,v) / latent-velocity recovers ≥70% of oracle gain under time-warp | | <40% | [S+]/partial | full IA-HMM: NetVLAD 84% (s1), CosPlace 81%, SALAD 61%, MegaLoc 70% (F04, F08); real 4Seasons: beats fair fixed kernel in 6/7 cells, CI excl. 0 in 2 (F15) |
| H19 | Recovery + multi-mode reduces false-lock duration | | | [H] | |
| **H20** (status [S−] standalone, [S+] jointly with LV+ME under variable speed — F04, F11) | **Information-aware HMM (IA-HMM):** per-frame evidence weight β_t = β₀·(1−ρ_t)/(1+ρ_t), with ρ_t predicted *label-free* from consecutive query-descriptor similarity, beats the best *fixed* β (selected on dev) in test NLL by ≥5% and is not worse in R@1 (−0.5 pt) on ≥2 datasets with video-rate queries | ≥2 datasets | NLL gain <2% or R@1 drop >1 pt | [H] | |
| **H21** (status partial — F10) | **Fixed-lag HMM smoothing** (lag ℓ frames) improves R@1 over causal filtering by ≥2 pt at ℓ≤10 frames on ≥2 datasets | | <0.5 pt | [H] | |
| **H22** (status [S+] 27 W / 5 T / 1 L over 33 cells — F15) | **Calibrated-LLR HMM beats tuned SeqSLAM** (same descriptor, same causal window budget, both tuned on dev) in R@1 on ≥3 datasets | | worse on ≥2 | [H] | |
| **H23** (status [S+] — F01, F09) | **Weak-descriptor amplification:** HMM gain over single-image is ≥10 pt for NetVLAD/CosPlace on Nordland and RobotCar-night while ≤3 pt for MegaLoc/SALAD on easy conditions (consistent with H2) | | | [H] | |

*30/11: H24–H34 (selector v2, BMA trong HMM, stacking, bộ dự báo chế độ, gain chuẩn hoá, lan truyền hình học, VoI, hình học bền, node con, bất biến mật độ map, tập xác nhận chưa nhìn) được **đề xuất** trong `research/reports/KE_HOACH_THUC_THI_v1.1_BO_SUNG.md` §3, §6 — chưa khoá; sẽ chép vào bảng này với ngưỡng cố định khi khoá PROTOCOL v2 (Phase B).*

| ID | Statement (short) | Support criterion | Refute criterion | Status | Evidence |
|---|---|---|---|---|---|
| H24 | Selector v2 S3 (cross-fit + one-SE + R@1 guard) improves on v1 (primary contrast F4: dataset-level ΔR@1 / ΔNLL S3 − S1; B6 criteria 1–5) | F4 significant and B6 1–5 met | F4 n.s. or B6 failed | [S−] 30/11 | ΔR@1 +0.0008 [−0.0013, +0.0030], ΔNLL −0.0004 [−0.0040, +0.0032]; B6 1–5 all failed (94.5 % NI, 6 vs 5 SeqSLAM losses, NLL 15/21, H27, stability 66.7 %); E38 runs 20261130-537…767; `PHASE_A_STATISTICAL_AUDIT.md` |
| H24a/b | IMM gain decomposition (instantaneous observation vs persistence; lag after stops) | — | — | [H] not measured (test results stored per family refit only) | — |
| H25 | IMMB (IMM + broad fixed mode) ≥ max(fixed, LV+ME) − 0.005 on ≥ 90 % of cells | ≥ 90 % | < 90 % | [S−] 30/11 | 56/126 = 44 %; IMMB − IMM −0.004 [−0.007, −0.002] (`FAMILY_CONTRASTS.md`) |
| H26 | Stacking S4: test NLL ≤ that of the S3 family on ≥ 2/3 datasets, R@1 non-inferior (accept if ≥ 2/3 regime groups) | as stated | — | [S+] 30/11 | NLL(S4) ≤ NLL(S3) on 16/21 datasets, 5/6 regime groups (fails G0); S4 − S1 ΔR@1 +0.0041 [+0.0016, +0.0066], ΔNLL −0.038; confirmation 0.911 / NLL 0.366 vs S1 0.899 / 0.456 |
| H27 | Calibration-only descriptors D1–D8 predict the selected family (LODO ≥ 0.70 and > majority) and the sign of the HMM gain | as stated | — | [S−] 30/11 | 121 dev cells (SeqVLAD filled, W3): family 0.37 vs majority 0.50; gain > 0.005: 0.82 vs majority 0.87 (`H27_REGIME_PREDICTION.md`) |
| H34 | Main conclusions replicate on the never-seen confirmation set (E49) | — | — | [V+] for "HMM ≥ single" and "S4 ≥ S1"; v1 fails on Oxford:alt strong descriptors | 14 cells: S3 NI 13/14, mean +0.153 over single; S4 0.911 vs S1 0.899; v1 SALAD 0.961 / MegaLoc 0.936 vs single 0.980 / 0.981 |
| H35 | S4v3 stacking (9 families) + S3v3's M0 guard is non-inferior to the single image on every confirmation-v2 cell and improves NLL over v1 on dev | PROTOCOL v3 (locked 30/11 13:18, 1c85ce2) | E52 / W3 | [V+] 30/11 | conf v2: NI 6/6 (≥ 10 seq), point ≥ −0.005 13/13; dev ΔNLL vs S1 −0.075 [−0.096, −0.054], ΔR@1 +0.007 [+0.004, +0.010] (F40) |
| H36 | AR(1)-conditional emission improves NLL over the fixed kernel without R@1 loss | PROTOCOL v3 | E52 | [S+] 30/11 | ΔNLL −0.042 [−0.057, −0.028], ΔR@1 +0.001 [−0.001, +0.003]; harmful on G4 revisit (F41) |
| H37 (= H9) | Map-hubness correction improves the emission | PROTOCOL v3 | E52 | [S−] 30/11 | ΔNLL −0.005 [−0.021, +0.011], ΔR@1 +0.001 [−0.002, +0.004]; useful only inside the stack (F42) |
| H38 | Adding AR + HUB to stacking improves NLL | PROTOCOL v3 | E52 | [S+] 30/11 | ΔNLL(S4v3 − S4_e38) −0.018 [−0.023, −0.012] (F43) |
