"""Weight-only quantizers for C2-01 (reimplementations, labelled as such): RTN, GPTQ (Frantar et al. 2023, blocked
lazy-batch updates, damp 1 %, no act-order, true-sequential within a decoder layer), AWQ-style scale + clip search
(Lin et al. 2024; fold-free fake-quant formulation, o_proj not scaled under GQA as in AutoAWQ). Plus dequantizers for
the OFFICIAL AutoGPTQ / AutoAWQ checkpoints used to validate our baselines against standard libraries (CDQ §8.3 lesson:
an unvalidated GPTQ reimplementation produced PPL 376 on Llama-3.2-3B W3).
All quantized weights are fake-quant (dequantized) tensors; physical bytes are computed exactly by `linear_bytes`."""
import math

import torch

GS = 128


def linear_bytes(out_f, in_f, bits, gs=GS):
    """codes (bits/weight) + per group fp16 scale + bits-wide zero point, packed; padding to whole bytes."""
    ng = math.ceil(in_f / gs)
    return math.ceil((out_f * in_f * bits + out_f * ng * (16 + bits)) / 8)


def _qparams(w, bits, sym):
    """w: [rows, g] -> scale, zero per row (asymmetric min-max uint, or symmetric)."""
    maxq = 2 ** bits - 1
    if sym:
        amax = w.abs().amax(1).clamp(min=1e-8)
        scale = 2 * amax / maxq
        zero = torch.full_like(scale, (maxq + 1) / 2)
    else:
        lo = w.amin(1).clamp(max=0)
        hi = w.amax(1).clamp(min=0)
        scale = ((hi - lo) / maxq).clamp(min=1e-8)
        zero = torch.round(-lo / scale)
    return scale, zero


def _fq(w, scale, zero, bits):
    maxq = 2 ** bits - 1
    q = torch.clamp(torch.round(w / scale[:, None]) + zero[:, None], 0, maxq)
    return (q - zero[:, None]) * scale[:, None]


def rtn(W, bits, gs=GS, sym=False, clip=None):
    """Group-wise RTN fake quant. clip: optional [rows, n_groups] shrink ratios on the group range."""
    W = W.float()
    out = torch.empty_like(W)
    for gi, j in enumerate(range(0, W.shape[1], gs)):
        w = W[:, j:j + gs]
        if clip is not None:
            c = clip[:, gi:gi + 1]
            if sym:
                amax = (w.abs().amax(1, keepdim=True) * c).clamp(min=1e-8)
                wc = torch.maximum(torch.minimum(w, amax), -amax)
            else:
                lo, hi = w.amin(1, keepdim=True).clamp(max=0) * c, w.amax(1, keepdim=True).clamp(min=0) * c
                wc = torch.maximum(torch.minimum(w, hi), lo)
            s, z = _qparams(wc, bits, sym)
        else:
            s, z = _qparams(w, bits, sym)
        out[:, j:j + gs] = _fq(w, s, z, bits)
    return out


def gptq(W, H, bits, gs=GS, sym=False, damp=0.01, blocksize=128):
    """GPTQ on one weight matrix W [out, in] with Hessian H = X^T X / n [in, in]. Group params are computed from the
    (error-updated) weights at the start of each group, as in the reference implementation (static_groups=False)."""
    W = W.clone().float()
    H = H.clone().double()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    d = damp * torch.mean(torch.diag(H))
    H += torch.eye(H.shape[0], device=H.device, dtype=H.dtype) * d
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()
    Q = torch.zeros_like(W)
    ncol = W.shape[1]
    scale = zero = None
    for i1 in range(0, ncol, blocksize):
        i2 = min(i1 + blocksize, ncol)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % gs == 0:
                scale, zero = _qparams(torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :gs], bits, sym)
            w = W1[:, i]
            dd = Hinv1[i, i]
            q = _fq(w[:, None], scale, zero, bits)[:, 0]
            Q1[:, i] = q
            err = (w - q) / dd
            W1[:, i:] -= err[:, None] @ Hinv1[i, i:][None, :]
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q


# ------------------------------------------------------------------------------------------- official checkpoints
def _unpack_rows(x, bits=4):
    """int32 [r, c] packing 32/bits values along dim 0 (AutoGPTQ qweight) -> [r*32/bits, c]."""
    per = 32 // bits
    sh = torch.arange(0, 32, bits, device=x.device, dtype=torch.int32)
    v = (x.unsqueeze(1) >> sh[None, :, None]) & (2 ** bits - 1)
    return v.reshape(x.shape[0] * per, x.shape[1])


def _unpack_cols(x, bits=4, order=None):
    per = 32 // bits
    sh = torch.arange(0, 32, bits, device=x.device, dtype=torch.int32)
    v = (x.unsqueeze(2) >> sh[None, None, :]) & (2 ** bits - 1)  # [r, c, per]
    if order is not None:   # AWQ packs logical column order[j] into nibble j
        inv = torch.empty(per, dtype=torch.long)
        inv[torch.tensor(order)] = torch.arange(per)
        v = v[:, :, inv]
    return v.reshape(x.shape[0], x.shape[1] * per)


AWQ_ORDER = [0, 2, 4, 6, 1, 3, 5, 7]


def dequant_autogptq(qweight, qzeros, scales, g_idx, bits=4, zero_offset=1):
    """AutoGPTQ (checkpoint_format gptq, v1) -> W [out, in]. v1 stores zero-1, hence zero_offset=1."""
    q = _unpack_rows(qweight.int(), bits).float()            # [in, out]
    z = _unpack_cols(qzeros.int(), bits).float() + zero_offset   # [groups, out]
    s = scales.float()
    g = g_idx.long()
    W = (q - z[g]) * s[g]
    return W.t().contiguous()


def dequant_autoawq(qweight, qzeros, scales, gs=GS, bits=4):
    """AutoAWQ GEMM -> W [out, in]."""
    q = _unpack_cols(qweight.int(), bits, AWQ_ORDER).float()    # [in, out]
    z = _unpack_cols(qzeros.int(), bits, AWQ_ORDER).float()     # [groups, out]
    s = scales.float()
    g = torch.arange(q.shape[0]) // gs
    W = (q - z[g]) * s[g]
    return W.t().contiguous()
