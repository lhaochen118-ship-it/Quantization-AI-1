# Manifest của snapshot bàn giao

*Sinh bởi `handoff/Process/build_manifest.py`. HEAD lúc sinh: `2ec839d` trên nhánh `hmm-core-localization`. SHA-256 (16 ký tự đầu) để kiểm tra không ai sửa nguồn chuẩn sau bàn giao. Không chứa bản sao nguồn chuẩn.*

Registry: 2253 run (2235 ok); run cuối `20261204-2253_E53_nordseg1_svpr1_s0`; 2253 thư mục run.

## Ghi chép nghiên cứu (nguồn chuẩn)

| File | SHA-256 (16) | Byte |
|---|---|---|
| `research/STATE.md` | `e8d58b7022918227` | 2479 |
| `research/MASTER_PLAN.md` | `47c89d3b726dd1e2` | 18559 |
| `research/FINDINGS.md` | `9be030406c33a29a` | 62619 |
| `research/ISSUES.md` | `2bf58fe15c9c409b` | 38481 |
| `research/DECISIONS.md` | `ba4108bfcb57298a` | 17524 |
| `research/HYPOTHESES.md` | `fd8923d8bf5b588b` | 7600 |
| `research/PROTOCOL.md` | `80c0d6bb8eddf3bf` | 47316 |
| `research/THEORY.md` | `758ff9a0f2ed046e` | 3243 |
| `research/NOVELTY.md` | `cc166c59f1285c4c` | 4118 |
| `research/LITERATURE.md` | `819b47daea5252ed` | 5387 |
| `research/DATASETS.md` | `3b0adacf2db0d530` | 6401 |
| `AGENTS.md` | `d0e3ebe34625b12a` | 3926 |

## Registry

| File | SHA-256 (16) | Byte |
|---|---|---|
| `research/registry/runs.jsonl` | `a47d5d1c6b043899` | 5022641 |

## Code lõi và test

| File | SHA-256 (16) | Byte |
|---|---|---|
| `hmmloc/__init__.py` | `c4af3adc4c0922c7` | 662 |
| `hmmloc/_cfast.py` | `56f4100ea1e92fac` | 18776 |
| `hmmloc/baselines.py` | `6c607ad3f0c894af` | 3745 |
| `hmmloc/conformal.py` | `14628469a2d023ae` | 4454 |
| `hmmloc/data.py` | `4f5ef2cb6b6e680a` | 35376 |
| `hmmloc/edge.py` | `ac98953c4be62816` | 6714 |
| `hmmloc/emission.py` | `806e2ad1e2f3ab41` | 12350 |
| `hmmloc/filt_learn.py` | `97bd992144b43b8f` | 16498 |
| `hmmloc/fuse.py` | `480a9fc295ae2fd4` | 6283 |
| `hmmloc/hmm.py` | `8cf6b56331958fea` | 31757 |
| `hmmloc/infoaware.py` | `5189dd669d306ab3` | 1963 |
| `hmmloc/metrics.py` | `fbecc53ab246bf1a` | 3506 |
| `hmmloc/motion.py` | `8665274e85d14c7c` | 2191 |
| `hmmloc/select.py` | `c5058e99dc1ab4d5` | 7577 |
| `hmmloc/smooth.py` | `94515f71e9bf3ebc` | 16827 |
| `hmmloc/exp/__init__.py` | `e3b0c44298fc1c14` | 0 |
| `hmmloc/exp/b12_seqnet.py` | `9a5b29a83bf6692b` | 30714 |
| `hmmloc/exp/b13_mpf.py` | `c340115cb1976a62` | 22451 |
| `hmmloc/exp/b14_doan.py` | `d0eb27134d8c0623` | 17874 |
| `hmmloc/exp/b15_casevpr.py` | `61bb99ef047f482e` | 33809 |
| `hmmloc/exp/bench.py` | `4cb25fd44303822a` | 16766 |
| `hmmloc/exp/common.py` | `b94caea90caf29a0` | 4229 |
| `hmmloc/exp/e01_ladder.py` | `f9abb85be80d615f` | 7855 |
| `hmmloc/exp/e02_infoaware.py` | `63253c6f9e859194` | 3888 |
| `hmmloc/exp/e03_timewarp.py` | `231becac98b307aa` | 4797 |
| `hmmloc/exp/e04_offmap.py` | `56385b5d2d9ebae0` | 4481 |
| `hmmloc/exp/e05_failures.py` | `fccffa14ac5eb302` | 3052 |
| `hmmloc/exp/e06_lag.py` | `ec2feaf36d2eeb3f` | 1831 |
| `hmmloc/exp/e07_motionev.py` | `c6cef66508c15720` | 8421 |
| `hmmloc/exp/e09_percond.py` | `6c9b2a80b62e3c1e` | 2641 |
| `hmmloc/exp/e10_transfer.py` | `fba32f6db95ede33` | 2439 |
| `hmmloc/exp/e11_runtime.py` | `2bcf31918beca3eb` | 1889 |
| `hmmloc/exp/e12_pose.py` | `3d830530619343ed` | 2480 |
| `hmmloc/exp/e13_vprior.py` | `9883d78eb181cb3b` | 3200 |
| `hmmloc/exp/e14_jist.py` | `f85c54676dcce735` | 4977 |
| `hmmloc/exp/e15_vmodels.py` | `ed39e618c2e9e35b` | 3923 |
| `hmmloc/exp/e16_pose6dof.py` | `807caa40fa202d01` | 3055 |
| `hmmloc/exp/e17_seqvlad.py` | `5bb441690a3be496` | 5884 |
| `hmmloc/exp/e18_geofusion.py` | `348c0dbfc8b0c558` | 8015 |
| `hmmloc/exp/e19_sanity.py` | `c94e04bdfadf8c08` | 3817 |
| `hmmloc/exp/e20_null.py` | `c27f4797ff110fa8` | 3824 |
| `hmmloc/exp/e21_offline.py` | `3ba2b545c4378fd0` | 4094 |
| `hmmloc/exp/e38_selector.py` | `3232be5a0e141afc` | 18823 |
| `hmmloc/exp/e41_regime.py` | `ee56d3f0b4b89608` | 3908 |
| `hmmloc/exp/e42_rho.py` | `409374ba84959100` | 5533 |
| `hmmloc/exp/e43_oracle.py` | `0c8b9ebd0f92f584` | 6731 |
| `hmmloc/exp/e44_geoprop.py` | `c3f4cba580e360df` | 16842 |
| `hmmloc/exp/e48_density.py` | `562bb4d1bd67aaf1` | 3076 |
| `hmmloc/exp/e52_v3.py` | `8f54b0cbe4aab827` | 20919 |
| `hmmloc/exp/e53_v4.py` | `fb686da2486d8df9` | 46401 |
| `hmmloc/exp/e54_t3.py` | `8d5ef03d5deccc13` | 7979 |
| `hmmloc/exp/e55_runtime.py` | `e68e22ad9b0c93e3` | 4096 |
| `hmmloc/exp/fallback_nll.py` | `474ecc1cbaaae9d9` | 4191 |
| `hmmloc/exp/par.py` | `81b2e63fb7006f82` | 1500 |
| `hmmloc/exp/w7_pilots.py` | `f028c08b87994322` | 31411 |
| `hmmloc/exp/w7_x2.py` | `2b757e4a36f43903` | 54692 |
| `tests/test_hmm_core.py` | `303b0405e258a903` | 4629 |
| `tests/test_forward_bitwise.py` | `92504c387d2e2541` | 4279 |
| `tests/_forward_ref.py` | `9aa7ac50f194cbee` | 3345 |
| `tests/test_e52.py` | `fa9f9261c02b8b42` | 4566 |

## Kaggle runner và lập lịch

| File | SHA-256 (16) | Byte |
|---|---|---|
| `kaggle/cpu/build_cpu.py` | `f8ba6b168d2ccad9` | 11514 |
| `kaggle/l4x4/build.py` | `d1a440b53d02d691` | 5372 |
| `kaggle/l4x4/build_extract.py` | `3d4fd8aef253382e` | 4432 |
| `kaggle/l4x4/common.py` | `abc8f932b083eb4a` | 3587 |
| `kaggle/l4x4/launcher.py` | `a6cc652fdd396803` | 12575 |
| `kaggle/l4x4/monitor.py` | `63e4c195054f4bbd` | 3362 |
| `kaggle/l4x4/task_extract.py` | `1084626986c41ba9` | 22764 |
| `kaggle/l4x4/task_k09.py` | `085c183b752db1d3` | 3823 |
| `kaggle/l4x4/task_k11.py` | `37fe6d16bf80733f` | 8617 |
| `kaggle/l4x4/test_extract_local.py` | `382dbb3f137ffc69` | 10911 |
| `kaggle/l4x4/test_runner_local.py` | `d2f6c5b865af2af2` | 3024 |
| `kaggle/l4x4/worker.py` | `de6030a7aa5eddb7` | 3618 |
| `research/sched/__init__.py` | `e3b0c44298fc1c14` | 0 |
| `research/sched/accounts.py` | `25bfb9fa76480ff2` | 1903 |
| `research/sched/costs.py` | `fdc4c27ec764d16f` | 9786 |
| `research/sched/gpu_dispatch.py` | `43ffc916bc929335` | 47835 |
| `research/sched/orchestrate.py` | `b76cd51f6f774396` | 15337 |
| `research/sched/plan.py` | `da0abbe4dd835172` | 18237 |
| `research/sched/sources.py` | `7e57585867c58b0c` | 9885 |
| `research/sched/test_gpu_dispatch.py` | `3b839508a31fd9ea` | 26276 |
| `research/sched/test_sched.py` | `b8ac54abf170c943` | 8771 |
| `research/merge_remote_runs.py` | `231372ff7c5cd9f4` | 3373 |

## Script sinh bảng

| File | SHA-256 (16) | Byte |
|---|---|---|
| `research/make_e38_table.py` | `e74d41d212d7973a` | 6154 |
| `research/make_figure.py` | `8294886b9aa6f0e7` | 2912 |
| `research/make_figure2.py` | `0cd4ee6764c35e9e` | 2643 |
| `research/make_native_table.py` | `266cb851c06cfc42` | 3598 |
| `research/make_newds_table.py` | `6315927300a509d2` | 3012 |
| `research/make_offline_table.py` | `565e73e759fcd09d` | 3335 |
| `research/make_report_table.py` | `e97ca84505850561` | 2590 |
| `research/make_run_report.py` | `cb1bc76f3d07b973` | 7772 |
| `research/make_tables.py` | `786743f3445920fb` | 2180 |
| `research/stats_holm.py` | `a1e19e3adbc11ab6` | 2434 |
| `research/handoff_v4/make_all_results.py` | `3011a1b16830cb1a` | 5157 |

## Chiến lược và báo cáo

| File | SHA-256 (16) | Byte |
|---|---|---|
| `research/reports/CHIEN_LUOC_CHIA_VIEC.md` | `e10139e3fa1c5995` | 48104 |
| `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md` | `0bc459470f5490e6` | 44513 |
| `research/reports/ENGINEERING_LESSONS.md` | `826eea2423c3038a` | 7461 |
| `research/reports/HUONG_DAN_L4x4.md` | `719fbd10f3464f48` | 62315 |
| `research/reports/NEW_DATASETS_TABLE.md` | `67972018f7351bfd` | 5568 |
| `research/reports/OFFLINE_TABLE.md` | `2fe04382f7ff6d5c` | 13876 |
| `research/reports/NATIVE_RES_TABLE.md` | `b317c87c98c92cb8` | 4860 |
| `research/reports/RESULTS_TABLES.md` | `7712247dc27f9fb2` | 10482 |
| `research/reports/HOLM.md` | `967b0113bc02511b` | 5334 |
| `research/reports/RUN_REPORT.md` | `25ac18d5160abec6` | 7583 |

## Bộ bàn giao v8 (04/12, một file)

| File | SHA-256 (16) | Byte |
|---|---|---|
| `READ_ME_FIRST.md` | `b882785ba4628bbb` | 2119 |
| `handoff/HANDOFF_V8.md` | `41b5bb87b6ebd9d6` | 40703 |
| `handoff/HANDOFF_V8.pdf` | `9c164d814fa05a2b` | 463929 |
| `ke_hoach/BAO_CAO_V9.md` | `31037bff83ee96fd` | 11773 |
| `handoff/Process/OPERATING_GUIDE.md` | `be8529c6f214a50c` | 6720 |
| `handoff/Process/RESOURCE_LEDGER.md` | `27be8ba9d3cc5480` | 21420 |

## Báo cáo cuối và báo cáo đợt 30/11

| File | SHA-256 (16) | Byte |
|---|---|---|
| `research/final/00_EXECUTIVE_SUMMARY.md` | `64a8561389a04116` | 5220 |
| `research/final/01_RESEARCH_AUDIT.md` | `c7afb33c247e387a` | 4017 |
| `research/final/02_METHOD_SELECTOR_V2.md` | `9c6ac9411620350d` | 8091 |
| `research/final/03_FULL_BENCHMARK.md` | `ff6db5665d803339` | 4950 |
| `research/final/04_GEOMETRIC_PROPAGATION.md` | `ee7ba5e784fb5564` | 8505 |
| `research/final/05_STATISTICAL_ANALYSIS.md` | `b942cbee93c6387e` | 6476 |
| `research/final/06_RELATED_WORK_AND_NOVELTY.md` | `03b2e8922e10287e` | 4477 |
| `research/final/07_FAILURE_ANALYSIS.md` | `8e664245a6ead590` | 6397 |
| `research/final/08_PAPER_OUTLINE.md` | `d13ae6090319303d` | 7134 |
| `research/final/09_CLAIM_EVIDENCE_MATRIX.md` | `0091ad929e9541b8` | 6194 |
| `research/final/10_NEXT_RESEARCH_ROADMAP.md` | `88da4f9b272711fe` | 3774 |
| `research/final/11_NOVELTY_V1_T2.md` | `82a650c6b29999b9` | 22864 |
| `research/reports/W3_STATS_E52.md` | `e41053af1697437f` | 6984 |
| `research/reports/W3_STATS_E52.json` | `c542eb569b0fee0d` | 220 |
| `research/reports/E44_V2_GEOMETRY.md` | `551e395c24b4c60b` | 2600 |
| `research/reports/FAMILY_CONTRASTS.md` | `d96d40c4ace959be` | 5970 |
| `research/reports/FAMILY_CONTRASTS_E52.md` | `0c83fdea9e1d1768` | 7608 |
| `research/reports/E38_SELECTOR_TABLE.md` | `30b1d9c057831ace` | 32500 |
| `research/reports/PHASE_A_STATISTICAL_AUDIT.md` | `d9b2fd70e80d7e6a` | 26044 |
| `research/reports/H27_REGIME_PREDICTION.md` | `a5f2d1d292586ee0` | 1296 |
| `research/reports/E37_OFFLINE_RECOUNT.md` | `12ccf2b38abc5b5e` | 10642 |
| `research/reports/B1_PRECHECK_COMPLEMENTARITY.md` | `b0ca129ba7e22ef9` | 3516 |
| `research/reports/E38_RESELECT.json` | `1d96e3be78dfa79e` | 176155 |
| `research/reports/e41_regime_descriptors.json` | `414dcab4273a00af` | 43037 |

## Phân tích và gộp đợt

| File | SHA-256 (16) | Byte |
|---|---|---|
| `research/audit/complementarity.py` | `fc3e3ae7ae4e2b23` | 1695 |
| `research/audit/current_view.py` | `4fa90526d91ab5bf` | 4245 |
| `research/audit/e44_summary.py` | `e53535c63bc30a45` | 3306 |
| `research/audit/e53_tables.py` | `f545a11a322e110f` | 15118 |
| `research/audit/family_contrasts.py` | `617f4205da794cad` | 5543 |
| `research/audit/g2_casenet_check.py` | `10469af074cec4f9` | 3099 |
| `research/audit/g2_casevpr_compare.py` | `23ae706bd14b9ed3` | 15298 |
| `research/audit/h27_regime.py` | `e7adb03e93437682` | 3442 |
| `research/audit/h2_gain_curve.py` | `3569a4fabd2a798a` | 5318 |
| `research/audit/paper_figures.py` | `10e24459ef15f28c` | 7149 |
| `research/audit/reselect_e38.py` | `c737617adcf7c70d` | 6381 |
| `research/audit/stats_e52.py` | `0e24f859827861d6` | 10654 |
| `research/audit/stats_e53.py` | `3069730afe557014` | 16804 |
| `research/audit/stats_e54.py` | `a2c4e942808e2ffd` | 6917 |
| `research/audit/stats_e56.py` | `bf085c60be147b72` | 4711 |
| `research/audit/stats_e57.py` | `41e014476bd9c23a` | 4571 |
| `research/audit/stats_v6.py` | `e3d9f9db88c75fa0` | 3473 |
| `research/audit/stats_v6_h49.py` | `d83c8aec709df8ac` | 11179 |
| `research/audit/stats_v7.py` | `dbac794e7711611b` | 3698 |
| `research/audit/stats_v7_h50.py` | `2e61ce635c6bfe91` | 9492 |
| `research/audit/stats_v8.py` | `6355aae7c45b5339` | 8326 |
| `research/audit/stats_v8_h53.py` | `e18c510da7acaa13` | 11550 |
| `research/audit/stats_w1.py` | `3c5399397022eaaa` | 14149 |
| `research/audit/v8_d4_law.py` | `ecbe7687ab664c12` | 5231 |
| `research/audit/v9_caseseq.py` | `5e25c8b50b870773` | 22598 |
| `research/audit/v9_hgate.py` | `ae2aa8f0bfe6d70c` | 15118 |
| `research/audit/v9_pareto.py` | `d8d14cbbb7578aff` | 4691 |
| `research/audit/v9_sota_compare.py` | `b661342dc219b04a` | 18433 |
| `research/audit/w7_summary.py` | `26cccded6eb49b4d` | 23795 |
| `research/audit/w7b_summary.py` | `340ab95f61533c2f` | 6060 |
| `research/audit/w8_compare.py` | `0573941a4b2c2d9b` | 10295 |
| `research/audit/w9_ablation.py` | `39b0bcffa6084f70` | 11780 |
| `research/sched/waves/consolidate.sh` | `faaff6c1495ce93e` | 1464 |
| `research/sched/waves/import_local.py` | `a79217bf20d623a6` | 1930 |
| `research/sched/waves/import_worktree.py` | `c51c276c5bfc8529` | 2488 |
| `research/sched/waves/jobs_w1.txt` | `22d44b2b943b892d` | 9305 |
| `research/sched/waves/jobs_w10.txt` | `d3d9d7b8f29301f6` | 1365 |
| `research/sched/waves/jobs_w11.txt` | `ab222309d0e2656d` | 743 |
| `research/sched/waves/jobs_w12.txt` | `b175acf63c353acb` | 818 |
| `research/sched/waves/jobs_w13.txt` | `70f6bec3589bfaf7` | 446 |
| `research/sched/waves/jobs_w14.txt` | `c7364029d8ee2ca9` | 2489 |
| `research/sched/waves/jobs_w15a.txt` | `dafed313de9cf675` | 1352 |
| `research/sched/waves/jobs_w15b.txt` | `412214454e06e02d` | 873 |
| `research/sched/waves/jobs_w15c.txt` | `53d7a32744b5305d` | 1023 |
| `research/sched/waves/jobs_w16.txt` | `bcc358a7a9d37215` | 1319 |
| `research/sched/waves/jobs_w17.txt` | `30522454a1f2842d` | 889 |
| `research/sched/waves/jobs_w18.txt` | `61b1af7dfa6b3fec` | 1033 |
| `research/sched/waves/jobs_w19.txt` | `ee50c6bf72f0687e` | 461 |
| `research/sched/waves/jobs_w20.txt` | `e94966a81d9302d3` | 334 |
| `research/sched/waves/jobs_w20b.txt` | `c88ac29c06d2012b` | 93 |
| `research/sched/waves/jobs_w21.txt` | `fbc3b34daa15bca6` | 1145 |
| `research/sched/waves/jobs_w22.txt` | `f7789b9abe1e7364` | 249 |
| `research/sched/waves/jobs_w3.txt` | `ecf7c71fedab52e1` | 6057 |
| `research/sched/waves/jobs_w6a.txt` | `350272275c8705b4` | 6025 |
| `research/sched/waves/jobs_w6a2.txt` | `0f6e494aff331e22` | 36 |
| `research/sched/waves/jobs_w6b.txt` | `b290b28678f6fa4d` | 1127 |
| `research/sched/waves/jobs_w7a.txt` | `d0fdd3f05f97d6cc` | 1290 |
| `research/sched/waves/jobs_w7b.txt` | `6c9b2e6e44d6efbc` | 1249 |
| `research/sched/waves/jobs_w7w.txt` | `b0b0ffa567cc37cc` | 1099 |
| `research/sched/waves/jobs_w7x.txt` | `a5879bfd44f76bfc` | 1046 |
| `research/sched/waves/jobs_w7y.txt` | `17039f2b0bc56f71` | 962 |
| `research/sched/waves/jobs_w7z.txt` | `e83873e2d3ba06c7` | 966 |
| `research/sched/waves/jobs_w8b.txt` | `4a337fc8064cfb9b` | 6049 |
| `research/sched/waves/jobs_w8b2.txt` | `c9242c3dab02af89` | 201 |
| `research/sched/waves/jobs_w8c.txt` | `b27a1b90ceb2d260` | 1433 |
| `research/sched/waves/jobs_w8d.txt` | `a2a5f3cde4297bf9` | 5743 |
| `research/sched/waves/jobs_w8e.txt` | `9a70b88d695b17f9` | 6202 |
| `research/sched/waves/jobs_w8f.txt` | `6fc9f36cd24dfb8e` | 1527 |
| `research/sched/waves/jobs_w8g.txt` | `34a37a63036e7c4c` | 793 |
| `research/sched/waves/jobs_w9a1.txt` | `05daef8785417bfb` | 3094 |
| `research/sched/waves/jobs_w9a2.txt` | `2baac1536f8250dd` | 3143 |
| `research/sched/waves/jobs_w9a3.txt` | `8135b2b18b2272c9` | 791 |
| `research/sched/waves/jobs_w9a4.txt` | `24effd67b023de79` | 791 |
| `research/sched/waves/jobs_w9b2.txt` | `94cb9d56fe5dc143` | 4996 |
| `research/sched/waves/jobs_w9c0.txt` | `e888bb5855fca8f3` | 252 |
| `research/sched/waves/jobs_w9c1.txt` | `89b15dc2a8cc3b20` | 1708 |
| `research/sched/waves/jobs_w9c2.txt` | `d264883d43eb39fb` | 3655 |
| `research/sched/waves/jobs_w9d1.txt` | `222d0f7a7e24a3ec` | 1294 |
| `research/sched/waves/jobs_w9d2.txt` | `2a45419eaf6f2af8` | 691 |
| `research/sched/waves/jobs_w9d3.txt` | `8e36071d5ba4b32f` | 204 |
| `research/sched/waves/jobs_w9d4.txt` | `71cb665843ccbe33` | 6198 |
| `research/sched/waves/jobs_w9d5.txt` | `e5ad45a8eda9e552` | 615 |
| `research/sched/waves/jobs_w9e1.txt` | `052c1a6d63e51491` | 6458 |
| `research/sched/waves/jobs_w9e2.txt` | `c937796413d802ff` | 815 |
| `research/sched/waves/jobs_w9f1.txt` | `fa4cd611a06b12f4` | 869 |
| `research/sched/waves/plan_w1.json` | `c86f91b0007d462f` | 52029 |
| `research/sched/waves/plan_w22.json` | `f61fd41860925e89` | 5109 |
| `research/sched/waves/w1_jobs.py` | `585dca1adcd6a49f` | 2126 |
| `research/sched/waves/w3_jobs.py` | `67f1e760c1522bb8` | 1558 |
| `research/sched/waves/w6_jobs.py` | `351ef9da2adfe892` | 1845 |
| `research/sched/waves/w8_jobs.py` | `1b3dac66d5198ca6` | 3085 |
| `research/sched/waves/w9c_gpu.py` | `e15ae59702c961f9` | 2763 |
| `research/sched/gpu_ledger.jsonl` | `5c9b5c2e4dd3df3a` | 32865 |
| `research/sched/observed.jsonl` | `93683a5afeb0caf0` | 304438 |
| `research/registry/overlay.jsonl` | `a1416b57f1313e2d` | 2222 |

## Tài liệu gốc của người dùng

| File | SHA-256 (16) | Byte |
|---|---|---|
| `research/tai_lieu_goc/HMM_Master_Research_Plan_v2.0_Integrated.pdf` | `add31494b160e538` | 276930 |
| `research/tai_lieu_goc/HMM_Operations_Plan_v1.3_Idea_Bank.pdf` | `5a49758a7189c2b7` | 324011 |
| `research/tai_lieu_goc/HMM_Core_Localization_Master_Execution_Plan_v1.0.pdf` | `36648345a14a377c` | 123407 |
| `Research Workflow (1).pdf` | `c223c47b040aa4d0` | 178197 |
| `hmm_datasets_environment_summary(1).pdf` | `21db3f62f9888b0a` | 85951 |

## Dữ liệu ngoài repo (Kaggle, owner acc21)

| Dataset | Vai trò | Ghi chú |
|---|---|---|
| `hmm-featbank-v4` (public, v2, 341 file, 29/11) | native NetVLAD/CosPlace, QUT/Brisbane (k13), KITTI (k14), SALAD, JIST | kiểm số file 341/341 |
| `vpr-descriptor-dumps` (public) | 6 descriptor × Nordland/RobotCar/CMU/MSLS (322 px) | |
| `hmm-featbank-extra` (public) | k01 nordseg, k02–k04 4Seasons | |
| `hmm-seqvlad-frames` (public) | SeqVLAD per-frame | `seqvlad_raw` chỉ ở output kernel k12 |
| `{boreas,nclt,stlucia,oxford-robotcar}-vpr-dump` (public) | dataset held-out | |
| `vpr-descriptor-weights`, `bundle` | trọng số model (GPU) | |
| ảnh gốc: `nordland-full-47-6gb`, `robotcar-seasons-v2`, `extended-cmu-seasons(-2)`, `4seasons`, `vpr-qut-gardenspoint-southbank`, `vpr-brisbane-6times-frames` | chỉ cần cho GPU | |

