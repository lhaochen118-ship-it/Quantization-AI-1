# KCQ_03_A2Q_AXE

**Track:** KCQ

**Citation:** I. Colbert et al. A2Q: Accumulator-Aware Quantization with Guaranteed Overflow Avoidance (ICCV 2023, arXiv:2308.13504); I. Colbert et al. AXE: Accumulator-Aware Post-Training Quantization for LLMs (arXiv:2409.17092).

**URL / id:** https://arxiv.org/abs/2308.13504 ; https://arxiv.org/abs/2409.17092

**What was actually read:** Abstracts only. Full text NOT read.

## Mechanism (equation level)
A2Q: weight-normalisation parameterisation with L1-norm constraint derived from accumulator bit width P so that worst-case dot products cannot overflow. AXE: brings the constraint into PTQ (GPFQ, OPTQ) with overflow-avoidance guarantees, supports multi-stage accumulation, evaluated on LLMs (Llama3 8B, 16-bit multi-stage accumulation).

## Overlap with our track
PARTIAL / EQUIVALENT for the accumulator-width + saturation fields of KCQ's contract: optimising quantized weights so the native accumulator semantics hold is established for LLM PTQ.

## Required comparison / consequence
If the target backend has a binding accumulator constraint, AXE is a mandatory comparison; otherwise KCQ must state that the accumulator field is non-binding (e.g. fp32/INT32 accumulators).
