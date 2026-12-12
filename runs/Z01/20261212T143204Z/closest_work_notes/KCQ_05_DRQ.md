# KCQ_05_DRQ

**Track:** KCQ

**Citation:** Y. Zhao et al. When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization (DRQ). arXiv:2610.11226, Oct 2026.

**URL / id:** https://arxiv.org/abs/2610.11226

**What was actually read:** Full text PDF: s1-s2 (motivation experiments, method overview). Theorem 3.1 statement not verified. Code not inspected.

## Mechanism (equation level)
Post-hoc refinement that changes only integer codes within the existing grid (bit width, grouping, scales, zero points, operators unchanged) to minimise worst-case layer reconstruction loss over a constrained set of input-activation distributions; motivation: 413/560 single-layer code edits that lower calibration reconstruction loss increase PPL.

## Overlap with our track
PARTIAL: same deployment-neutral 'codes only' refinement mechanism as KCQ's code-refinement stage; objective evaluated in fake-quant (dequantized float), not through a native emulator. Its finding that small reconstruction gains do not transfer warns that KCQ's sub-ulp native differences may be noise-level.

## Required comparison / consequence
Mandatory control: DRQ (or plain fake-quant code refinement) with identical search budget, evaluated through the native kernel.
