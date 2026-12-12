# ALL_TC03_DPQ

**Track:** ALL (TC-Z01-03 exclusion boundary)

**Citation:** Z. Yang, S. Hou, K. Zheng, Y. Liu et al. Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models (DPQ). arXiv:2608.21019 (Aug 2026); EMNLP Findings 2026 per V3.1 plan.

**URL / id:** https://arxiv.org/abs/2608.21019 ; code https://github.com/xi-xiaoran/DPQ

**What was actually read:** Abstract and introduction (PDF). Official repo README.md read via raw.githubusercontent.com. Code files and supplementary NOT inspected (GitHub API access not enabled for this session).

## Mechanism (equation level)
Pre-quantization calibration-set construction: score candidate texts with the FP model (confidence, margin, entropy = 'doubt'), mix high-doubt examples with generic anchors at ratio r (DPQ-r50/r75; single-signal variants); quantizer (GPTQ/AWQ), bit width and inference path unchanged; formalises distributional and boundary preservation risks and a mixture-mismatch argument that no single calibration recipe fits all targets.

## Overlap with our track
NONE with SOQ/KCQ/CQS mechanisms. Exclusion boundary: no track may claim gains from target-aware calibration-data selection; calibration data must be held fixed across arms (DPQ shows the choice changes uncertainty metrics materially). Closest uncertainty/task-aware calibration papers seen only as search snippets (FAQ arXiv:2601.11200, SARQC arXiv:2605.05693) were NOT read.

## Required comparison / consequence
Fix and hash the calibration set for every SOQ/KCQ/CQS comparison; no DPQ comparison needed.
