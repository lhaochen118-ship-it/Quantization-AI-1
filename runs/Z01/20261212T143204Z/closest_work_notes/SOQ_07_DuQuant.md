# SOQ_07_DuQuant

**Track:** SOQ

**Citation:** H. Lin et al. DuQuant: Distributing Outliers via Dual Transformation. arXiv:2406.01721; NeurIPS 2024.

**URL / id:** https://arxiv.org/abs/2406.01721

**What was actually read:** Full text PDF: targeted reading of s3.2 (zigzag permutation) and Theorem 2; rest skimmed.

## Mechanism (equation level)
Block-diagonal greedy rotations; zigzag permutation deals ranked outlier channels across K blocks to balance block means (Theorem 2 bound); second rotation; permutation/rotations applied online to activations (and inverse merged to weights).

## Overlap with our track
PARTIAL: permutation chosen to balance quantization blocks is established. Differs: online, activation-side, heuristic.

## Required comparison / consequence
Optional baseline (W4A4 regime); cite as prior use of permutation to balance blocks.
