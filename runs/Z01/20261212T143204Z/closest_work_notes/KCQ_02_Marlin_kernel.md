# KCQ_02_Marlin_kernel

**Track:** KCQ

**Citation:** E. Frantar, R. Castro, J. Chen, T. Hoefler, D. Alistarh. MARLIN. arXiv:2408.11743 (PPoPP 2025); code IST-DASLab/marlin marlin_cuda_kernel.cu (fetched 2026-12-12).

**URL / id:** https://github.com/IST-DASLab/marlin

**What was actually read:** Paper: abstract only. Code: dequant(), scale(), mma(), epilogue write lambda read.

## Mechanism (equation level)
INT4 nibble -> FP16 via LOP3 with exponent 0x6400; symmetric zero point -8 fused into __hsub2/__hfma2 constants; grouped quantization: w_fp16 = fp16(fp16(q-8) * s_fp16) per element (__hmul2) BEFORE the tensor-core mma.m16n8k16 f16 x f16 -> f32 accumulation; per-column (no groups): fp32 accumulator converted to fp16 then multiplied by scale in fp16 in the epilogue. Only symmetric 4-bit with fp16 scales supported in this original kernel.

## Overlap with our track
NONE as a method (kernel). It is a concrete example of a contract that differs from typical fake-quant (fp32 q*s): one fp16 rounding per dequantized weight (grouped) vs epilogue scaling (per-channel).

## Required comparison / consequence
Use as one target contract for B00/B01; measure the fake-vs-native discrepancy size before any optimisation claim.
