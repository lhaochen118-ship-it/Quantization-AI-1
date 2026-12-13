"""C0-01 information-preservation prior-art / novelty audit (C-T01..C-T04), recorded as data so the job is reproducible.
Sources were read on 2026-12-13 via web search / arXiv abstract pages; items marked 'abstract/snippet only' were not
read in full. No official code repository was found for InfoQ, FidelityQ, PRISM or FAMPWQ (code audit impossible)."""
import json
import os

AUDIT_DATE = "2026-12-13"
VERDICT = "NARROWED"   # GO / NARROWED / NO-GO

PRIOR_ART = [
    {"key": "InfoQ", "cite": "Akbulut, Shalby, Pittorino, Roveri. InfoQ: Mixed-Precision Quantization via Global "
     "Information Flow. AAAI 2026, 40(24):19598-19606; arXiv:2508.04753",
     "url": "https://ojs.aaai.org/index.php/AAAI/article/view/39039", "read": "arXiv HTML method section",
     "objective": "ILP: min sum_l S_w(l,b) (+alpha S_a) s.t. size/BitOps <= C; S = sum over observer layers of "
     "|dSMI(X,L)|,|dSMI(L,Y)| (sliced MI, KSG on 1-D projections, DINOv2 input embedding) / 8-bit baseline, x 1/b",
     "selection": "one forward pass per (layer,bit); observers chosen by |rho|>0.7 with accuracy drop",
     "granularity": "layer (weights, activations)", "optimisation": "ILP (PuLP), sum objective",
     "conditioning": "none (labels enter only via dSMI(L,Y)); CNNs on ImageNet only", "code": "not found",
     "overlap": "information-change scoring + budgeted allocation (generic; excluded from claims)",
     "risk": "medium"},
    {"key": "FidelityQ", "cite": "Chen, Zheng, Yao, Hu, Wang, Guo, Li, Guo, Magno, Qin. FidelityQ: Preserving "
     "Predictive Fidelity in Ultra-Low-Bit Language Model Quantization. arXiv:2610.14934 (2026)",
     "url": "https://arxiv.org/abs/2610.14934", "read": "abstract + appendix snippets",
     "objective": "IAC: randomized-Hadamard row mixing + mirrored 4-level min-distortion quantizer; KIC: rank "
     "calibration sequences by tail of token-wise teacher-student divergence, train only levels/scales under teacher "
     "supervision", "selection": "divergence-tail sequence selection", "granularity": "per weight row",
     "optimisation": "gradient training of reconstruction magnitudes", "conditioning": "none; no bit allocation",
     "code": "not found", "overlap": "teacher-student predictive fidelity, tail-focused calibration selection",
     "risk": "medium-low"},
    {"key": "PRISM", "cite": "Vaish, Gautam, Tiwari (+Yadav). PRISM: a diagnostic framework for parametric recall "
     "degradation in quantized large language models. Discover Computing 29:700 (2026), doi:10.1007/s10791-026-10580-5",
     "url": "https://link.springer.com/article/10.1007/s10791-026-10580-5",
     "read": "search snippets only (Springer page behind JS challenge; full text unavailable to this agent)",
     "objective": "diagnostic: counterfactual knowledge-conflict probes, component-wise (MLP vs attention) mixed "
     "precision, leak-free comprehension probes; Qwen2.5-3B/7B; recall most fragile, copy robust, multi-hop "
     "intermediate; MLP quantization drives recall loss; hand-built attention-high 'mixed-3.6' GPTQ matched uniform-4 "
     "functionality with higher context following (authors: largely 'garbage recovery', bought by destroying "
     "parametric memory)", "selection": "probe sets", "granularity": "component type",
     "optimisation": "none (hand-designed configurations)", "conditioning": "knowledge source (diagnosis only)",
     "code": "not found", "overlap": "HIGH: source strata (parametric / in-context / conflict / multi-hop), "
     "counterfactual conflict probes, source-motivated component allocation", "risk": "high"},
    {"key": "FAMPWQ", "cite": "Lee, Liu, Jia, Wu. FAMPWQ: Fisher Information-based Adaptive Mixed Precision Weight "
     "Quantization for Effective LLM Inference. arXiv:2608.24945 ('to appear in EMNLP 2026')",
     "url": "https://arxiv.org/abs/2608.24945", "read": "abstract",
     "objective": "perturbation-based Fisher layer sensitivity + RL bit-width allocator", "granularity": "layer",
     "optimisation": "RL (PPO per conclusion snippet)", "conditioning": "none", "code": "not found",
     "overlap": "sensitivity-driven allocation (generic)", "risk": "low"},
    {"key": "AccuracyNotEnough", "cite": "Qamar et al. Accuracy is Not Enough: A Divergence-Based Approach to Evaluate "
     "Fidelity Loss in Quantized LLMs. arXiv:2609.07664", "url": "https://arxiv.org/abs/2609.07664", "read": "abstract",
     "objective": "evaluation only (JSD/TVD at the decision boundary vs BF16)", "conditioning": "none",
     "overlap": "distributional-fidelity metrics (must be reported, not claimed)", "risk": "none for method"},
    {"key": "Colla-Q", "cite": "Shin, Ryu. Colla-Q: Toward Collaborative Experts in MoE Quantization via Minimax "
     "Precision Balancing. arXiv:2609.18131 (EMNLP 2026)", "url": "https://arxiv.org/abs/2609.18131",
     "read": "abstract", "objective": "minimax/balanced precision across MoE experts via activation entropy",
     "overlap": "minimax bit allocation in LLM quantization (over experts, not data sources)", "risk": "medium"},
    {"key": "DRQ", "cite": "When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM "
     "Quantization. arXiv:2610.11226", "url": "https://arxiv.org/abs/2610.11226", "read": "abstract",
     "objective": "worst-case reconstruction over an uncertainty set of activation distributions; code refinement on "
     "a fixed grid; no allocation", "overlap": "worst-case / DRO objective in LLM PTQ", "risk": "medium"},
    {"key": "MABA/MODE/Mix-QVLA", "cite": "Zhang et al. Modality-Aware Bit Allocation for Mixed-Precision Quantization "
     "of VLMs (CVPR 2026 Findings); MODE arXiv:2606.17118; Mix-QVLA arXiv:2606.19565",
     "url": "https://openaccess.thecvf.com/content/CVPR2026F/html/Zhang_Modality-Aware_Bit_Allocation_for_Mixed-"
     "Precision_Quantization_of_Vision-Language_Models_CVPRF_2026_paper.html", "read": "abstracts",
     "objective": "condition(modality / task-evidence)-aware sensitivity -> budgeted bit allocation",
     "overlap": "input-condition-aware allocation (text knowledge-source conditioning is an analogue)", "risk": "high"},
    {"key": "TAQ", "cite": "You Had One Job: Per-Task Quantization Using LLMs' Hidden Representations. arXiv:2511.06516",
     "url": "https://arxiv.org/abs/2511.06516", "read": "abstract",
     "objective": "per-task layer precision from hidden-representation information/stability or KL sensitivity",
     "overlap": "task-conditioned allocation (single task, not minimax)", "risk": "medium"},
    {"key": "FairQuant/CFQ", "cite": "FairQuant arXiv:2602.23192 (worst-group-aware MPQ, medical imaging); "
     "When Bits Break Recourse: Counterfactual-Faithful Quantization arXiv:2605.17160 (tabular QAT, learned bits)",
     "url": "https://arxiv.org/abs/2605.17160", "read": "abstracts",
     "objective": "group-fairness / counterfactual-recourse aware bit allocation outside LLMs",
     "overlap": "worst-group-aware allocation and 'counterfactual' quantization naming", "risk": "medium"},
    {"key": "CompressedLens", "cite": "Through a Compressed Lens: Investigating the Impact of Quantization on Factual "
     "Knowledge Recall. arXiv:2505.13963", "url": "https://arxiv.org/abs/2505.13963", "read": "abstract",
     "overlap": "quantization vs factual recall diagnostics", "risk": "low"},
]

EXCLUSIONS = [
    "generic MI / information-flow based mixed-precision allocation (InfoQ, IB-quantization theory)",
    "teacher-student KL / divergence-tail calibration selection and predictive-fidelity calibration (FidelityQ)",
    "distributional-fidelity evaluation metrics (Accuracy is Not Enough)",
    "source-specific recall/context diagnostics, counterfactual conflict probes, MLP-vs-attention fragility (PRISM)",
    "Fisher / Hessian sensitivity allocation (FAMPWQ)",
    "minimax / balanced allocation per se (Colla-Q), worst-case PTQ objectives per se (DRQ), group DRO per se",
    "condition/modality/task-aware sensitivity allocation per se (MABA, MODE, Mix-QVLA, TAQ)",
]

CLAIM_BOUNDARY = (
    "Only the specific combination may be claimed, and only if C1-C4 gates pass: a fixed-byte-budget MINIMAX "
    "allocation over KNOWLEDGE-SOURCE strata defined by PAIRED COUNTERFACTUAL source interventions (closed-book / "
    "context-only / conflict / multi-hop), scored by a cross-fitted, leakage-audited conditional predictive-information "
    "proxy with calibrated uncertainty, shown to improve the WORST source over InfoQ-style pooled, FidelityQ-style and "
    "PRISM-style allocations at identical bytes without sacrificing another source. On LLMs the proxy with a "
    "candidate-logit probe is close to per-source recalibrated NLL, so CCIPQ is close to group-DRO over sources applied "
    "to bit allocation: obviousness risk is HIGH and the contribution is primarily empirical.")

HIGH_RISK = [
    "PRISM already defines the strata, conflict probes and an attention-high component allocation; if prism_style "
    "matches ccipq at equal bytes (C2-01/C3-01), the branch must stop.",
    "Group DRO + mixed precision is a natural combination; no paper found doing it over knowledge sources, but "
    "reviewers may deem it obvious.",
    "Information (refit probe) is invariant to recoverable distortions the deployed model does not undo; the gate "
    "must therefore also use the model's own accuracy/NLL (PREREG C-G3).",
]

UNAVAILABLE = [
    "PRISM full text (Springer JS client challenge; only search snippets)",
    "FAMPWQ, FidelityQ, MABA, MODE, Mix-QVLA, TAQ, DRQ, Colla-Q full texts (abstracts / snippets only)",
    "official code for InfoQ, FidelityQ, PRISM, FAMPWQ (no repository link found)",
    "OpenReview not queried directly (general web search over arXiv / ACL / CVF / AAAI / Springer only)",
]


def record():
    return {"date": AUDIT_DATE, "verdict": VERDICT, "prior_art": PRIOR_ART, "exclusions": EXCLUSIONS,
            "claim_boundary": CLAIM_BOUNDARY, "high_risk": HIGH_RISK, "unavailable": UNAVAILABLE,
            "candidate_distinction_C-T03": "No searched source combines (source-conditioned predictive sufficiency) x "
            "(paired counterfactual source interventions) x (minimax group-bit allocation under a fixed budget) for "
            "LLM weight PTQ. Each ingredient exists separately (see prior_art)."}


def write_audit(out):
    rec = record()
    with open(os.path.join(out, "c0_01_audit.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return VERDICT
