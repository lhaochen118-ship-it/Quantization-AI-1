# CQS_03_RuntimeCertifiedAttention

**Track:** CQS

**Citation:** D. Calver. Runtime-Certified Bounded-Error Quantized Attention. arXiv:2605.20868, May 2026.

**URL / id:** https://arxiv.org/abs/2605.20868

**What was actually read:** Abstract only.

## Mechanism (equation level)
Two-term error decomposition per head and step: (i) attention-distribution distortion from INT8 keys, (ii) value reconstruction error from INT4 values; bounds computed online drive adaptive precision and an FP16 fallback ladder; certification explicitly local (not end-to-end).

## Overlap with our track
PARTIAL: a sound-ish local softmax-attention perturbation certificate used operationally exists (KV-cache, runtime). CQS differs in composing block-level certificates across layers for weight-quantization candidates offline.

## Required comparison / consequence
CQS attention term must be compared to this decomposition on the same KV/weight perturbation.
