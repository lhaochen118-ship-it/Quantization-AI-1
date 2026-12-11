"""Weight-only expert quantization (reimplementation of RTN and GPTQ-style calibration; not the reference packages).
Asymmetric min-max integer grid, group size along the input dimension, per (row, group) fp16 scale + integer zero.
Weights are [E, out, in] batched over experts so one call quantizes a whole MoE layer (no per-expert Python loop
for RTN; GPTQ loops over input columns, vectorised over experts and rows)."""
import hashlib
import math
import numpy as np
import torch


def _grid(w, bits):
    """w [..., g] -> scale [..., 1], zero [..., 1] (float), qmax."""
    qmax = 2 ** bits - 1
    wmin = w.amin(-1, keepdim=True)
    wmax = w.amax(-1, keepdim=True)
    scale = ((wmax - wmin) / qmax).clamp(min=1e-8)
    scale = scale.to(torch.float16).to(torch.float32)  # stored precision
    zero = torch.round(-wmin / scale).clamp(0, qmax)
    return scale, zero, qmax


def rtn(W, bits=3, group=128):
    """W [E, out, in] -> (codes uint8 [E,out,in], scale fp16 [E,out,ng], zero uint8 [E,out,ng], Wq dequant in W.dtype)."""
    E, O, I = W.shape
    ng = math.ceil(I / group)
    pad = ng * group - I
    Wf = W.float()
    if pad:
        Wf = torch.cat([Wf, Wf[..., -1:].expand(E, O, pad)], -1)
    Wg = Wf.view(E, O, ng, group)
    scale, zero, qmax = _grid(Wg, bits)
    q = torch.clamp(torch.round(Wg / scale) + zero, 0, qmax)
    deq = ((q - zero) * scale).view(E, O, ng * group)[..., :I]
    return (q.view(E, O, ng * group)[..., :I].to(torch.uint8), scale.squeeze(-1).to(torch.float16),
            zero.squeeze(-1).to(torch.uint8), deq.to(W.dtype))


def gptq(W, H, bits=3, group=128, damp=0.01):
    """GPTQ-style column-sequential quantization with error feedback, batched over experts.
    W [E,out,in] (any float dtype), H [E,in,in] float32 Hessian (sum x x^T). Groups along `in` use statistics of the
    error-updated weights at group start (standard GPTQ with groups, no act-order). Returns same tuple as rtn."""
    E, O, I = W.shape
    dev = W.device
    Wf = W.float().clone()
    H = H.float().clone()
    diag = H.diagonal(dim1=-2, dim2=-1)
    dead = diag <= 0
    # dead input columns: no signal -> fix weight to zero contribution as in reference GPTQ
    idx = torch.arange(I, device=dev)
    H[:, idx, idx] = torch.where(dead, torch.ones_like(diag), diag)
    mean_diag = H.diagonal(dim1=-2, dim2=-1).mean(-1)
    H[:, idx, idx] += (damp * mean_diag).unsqueeze(-1)
    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        U = torch.linalg.cholesky(Hinv, upper=True)
    except RuntimeError:
        H[:, idx, idx] += (0.1 * mean_diag).unsqueeze(-1)
        L = torch.linalg.cholesky(H)
        U = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    ng = math.ceil(I / group)
    codes = torch.zeros(E, O, I, dtype=torch.uint8, device=dev)
    scales = torch.zeros(E, O, ng, dtype=torch.float16, device=dev)
    zeros = torch.zeros(E, O, ng, dtype=torch.uint8, device=dev)
    Q = torch.zeros_like(Wf)
    qmax = 2 ** bits - 1
    block = group
    for b0 in range(0, I, block):
        b1 = min(I, b0 + block)
        W1 = Wf[:, :, b0:b1].clone()
        Err = torch.zeros_like(W1)
        U1 = U[:, b0:b1, b0:b1]
        for j in range(b1 - b0):
            col = b0 + j
            if col % group == 0:
                gi = col // group
                ge = min(I, col + group)
                wg = W1[:, :, j:j + min(group, b1 - col)]  # block == group: stats of error-updated weights
                sc, zr, _ = _grid(wg, bits)
                scales[:, :, gi] = sc.squeeze(-1).half(); zeros[:, :, gi] = zr.squeeze(-1).to(torch.uint8)
                cur_s, cur_z = sc.squeeze(-1), zr.squeeze(-1)
            w = W1[:, :, j]
            q = torch.clamp(torch.round(w / cur_s) + cur_z, 0, qmax)
            dq = (q - cur_z) * cur_s
            codes[:, :, col] = q.to(torch.uint8)
            Q[:, :, col] = dq
            d = U1[:, j, j].unsqueeze(-1)
            e = (w - dq) / d
            W1[:, :, j:] -= e.unsqueeze(-1) * U1[:, j, j:].unsqueeze(1)
            Err[:, :, j] = e
        Wf[:, :, b1:] -= Err @ U[:, b0:b1, b1:]
    return codes, scales, zeros, Q.to(W.dtype)


def dequant(codes, scales, zeros, group=128, dtype=torch.bfloat16):
    E, O, I = codes.shape
    ng = scales.shape[-1]
    s = scales.float().repeat_interleave(group, -1)[..., :I]
    z = zeros.float().repeat_interleave(group, -1)[..., :I]
    return ((codes.float() - z) * s).to(dtype)


def pack(codes, bits):
    """Pack uint8 codes (< 2**bits) into a little-endian bitstream (numpy uint8). Exact, any bits in 1..8."""
    c = np.ascontiguousarray(codes.reshape(-1).astype(np.uint8))
    bitsarr = np.unpackbits(c[:, None], axis=1, bitorder="little")[:, :bits]
    return np.packbits(bitsarr.reshape(-1), bitorder="little")


def unpack(buf, bits, n):
    b = np.unpackbits(buf, bitorder="little")[: n * bits].reshape(n, bits)
    return np.packbits(np.concatenate([b, np.zeros((n, 8 - bits), np.uint8)], 1), axis=1, bitorder="little").reshape(-1)


def packed_bytes(n_weights, n_groups, bits):
    """Exact storage: ceil(bits*n/8) code bytes + per-group fp16 scale (2B) + packed zero (bits)."""
    return math.ceil(bits * n_weights / 8) + 2 * n_groups + math.ceil(bits * n_groups / 8)


def code_digest(codes, scales, zeros, bits, h=None):
    """sha256 over packed codes + scales + zeros (streams one tensor at a time)."""
    h = h or hashlib.sha256()
    h.update(pack(codes.detach().cpu().numpy(), bits).tobytes())
    h.update(scales.detach().cpu().numpy().tobytes())
    h.update(zeros.detach().cpu().numpy().tobytes())
    return h
