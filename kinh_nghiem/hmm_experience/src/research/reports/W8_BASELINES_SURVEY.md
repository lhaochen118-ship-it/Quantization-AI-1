# W8 — sequential VPR baselines: code / licence / feasibility survey (01/12/2026)

Survey by a research sub-agent (web search + shallow clones; nothing run). Verdicts: A = runs on our descriptor dumps with little
work; B = needs images + released weights (GPU extraction); C = needs re-training; D = no usable code. "Unverified" items are
marked. Recommended order for W8 (plan V3 §6): (1) SeqNet + Delta + SeqMatch/HVPR on our dumps (A/C-light, causal variant added);
(2) CaseVPR (B; BSD-2, weights need a manual SharePoint download; port its AdaptSeq-V2 backend on our dumps first, A);
(3) MPF re-implementation in Python (A; official code is GPL MATLAB/Caffe); (4) HM⁴ / Doan ICCV'19 HMM re-implementation (A;
no official HM⁴ code found) as the prior-art HMM row.

| Method | Citation | Code / licence | Inputs / training | Causal | Verdict |
|---|---|---|---|---|---|
| HM⁴ | Doan et al., RA-L 6(1) 2021 (arXiv 2011.00450) | none found; predecessor dzungdoan6/SPR (MATLAB, no licence) | descriptors, training-free, CPU | yes | D official / A re-implementation |
| MPF | Hausler, Jacobson, Milford, RA-L 4(2) 2019 | StephenHausler/Multi-Process-Fusion, GPL-3, MATLAB + Caffe | images in the official code; our descriptors as "processes" in a re-implementation | yes (windowed Viterbi) | A re-implementation |
| SeqNet (+ Delta, SeqMatch, HVPR) | Garg & Milford, RA-L 6(3) 2021 | oravus/seqNet, no licence file, PyTorch | per-frame descriptors; re-train per descriptor (cheap) | centred by default, causal = trailing window | A / C-light |
| CaseVPR | Li et al., RA-L 10(4) 2025 | phatli/CaseVPR, BSD-2 | images (DINOv2 patch tokens); weights on SharePoint (download unverified) | yes | B (backend alone A) |
| Delta Descriptors | Garg et al., RA-L 5(4) 2020 | oravus/DeltaDescriptors, MIT | descriptors, training-free | centred; causal trivial | A |
| SeqMatchNet | Garg et al., CoRL 2021 | oravus/SeqMatchNet, MIT | descriptors, cheap re-training | centred | A / C-light |
| sVPR / STformer | Zhao et al., RA-L 2024 (arXiv 2305.11467) | tiev-tongji/Spatio-Temporal-SeqVPR, no licence; weights in repo | images (CCT384) | centred | B (check Nordland split leakage) |
| UniPR-3D | Deng et al., arXiv 2512.21078 | dtc111111/UniPR-3D; VGGT base non-commercial | images, VGGT-1B, heavy GPU | unverified | B (heavy) |
| ICM graph optimisation | Schubert et al., RSS 2021 | TU Chemnitz zip, GPL-3, MATLAB | similarity matrices | offline | A (offline table only) |
| Xu et al. probabilistic filters | RA-L 2021 | mingu6/ProbFiltersVPR (no licence) | descriptors + odometry | yes | A where odometry exists |

Not verified: anonymous download of the CaseVPR / SeqNet weights; CloudStor retirement; UniPR-3D on T4; README-only venues.
Sources: the repositories above and arXiv 2011.00450, 2305.11467, 2510.04282, 2507.14477, 2401.08263, 2307.01464.
