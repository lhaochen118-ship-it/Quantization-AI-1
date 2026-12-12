"""B01 executable reference of the bitsandbytes 0.51.0 NF4 (blocksize 64) CUDA contract.

Pure torch (CPU or CUDA; no bitsandbytes import). Every function emulates one *native CUDA* code path of the
pinned release (commit PINNED_COMMIT) operation by operation, including the flush-to-zero (FTZ) semantics
that `--use_fast_math` imposes on fp32 instructions (FMNMX.FTZ / FMUL.FTZ / FADD.FTZ / FFMA.FTZ in the
shipped SASS). Source links for every step are in native_kernel_contract.json / source_links.md.

What is exact and what is a model (labelled, never silent):
  * reciprocal 1/absmax: the kernel uses MUFU.RCP (rcp.approx.ftz.f32, <= 1 ulp, not correctly rounded).
    `rcp="RN"` models it with the correctly rounded reciprocal (MODEL); `rcp=<callable>` lets a GPU test
    inject the hardware result (EXACT); `nf4_rcp_ambiguity` lists elements whose code could change if the
    hardware reciprocal is 1 ulp away from RN.
  * fp16/bf16 products/casts: RN, emulated exactly (exact fp32 product of two 16-bit values, then one RN).
  * fp32 accumulation order of the SIMT GEMM (M <= 3 path): emulated exactly (per-lane order + shfl_down tree).
  * tensor-core (mma.sync) and cuBLAS accumulation order: NOT emulated (hardware/library defined);
    `gemm_dequant_fp64` gives a tolerance reference only.
"""
import math
from fractions import Fraction as Fr

import torch

PINNED_COMMIT = "29e6264c971d7da0f1737466eab600a4d7e8ce49"
PINNED_TAG = "0.51.0"
BLOCKSIZE = 64
FLT_MAX = 3.4028234663852886e38
FP32_MIN_NORMAL = 2.0 ** -126

# Decimal literals exactly as written in csrc/kernels.cu (nf4_dequantization_lut, dQuantizeNF4) and
# csrc/gemm_4bit_common.cuh (NF4_LUT_F32). nvcc rounds a decimal float literal with suffix f directly to
# fp32; Python's float() would round to fp64 first (double rounding) -- which gives a DIFFERENT fp32 for 4 of
# the 15 thresholds. We therefore round the exact decimal (Fraction) to fp32 ourselves.
NF4_LUT_LITERALS = ["-1.0", "-0.6961928009986877", "-0.5250730514526367", "-0.39491748809814453",
                    "-0.28444138169288635", "-0.18477343022823334", "-0.09105003625154495", "0.0",
                    "0.07958029955625534", "0.16093020141124725", "0.24611230194568634", "0.33791524171829224",
                    "0.44070982933044434", "0.5626170039176941", "0.7229568362236023", "1.0"]
# threshold T[i] separates code i (x <= T[i]) from code i+1 (x > T[i]); sorted ascending.
NF4_THRESHOLD_LITERALS = ["-0.8480964004993439", "-0.6106329262256622", "-0.4599952697753906",
                          "-0.33967943489551544", "-0.23460740596055984", "-0.13791173323988914",
                          "-0.045525018125772476", "0.03979014977812767", "0.1202552504837513",
                          "0.2035212516784668", "0.2920137718319893", "0.3893125355243683",
                          "0.5016634166240692", "0.6427869200706482", "0.8614784181118011"]
# the literal decision tree of dQuantizeNF4 (node threshold index, left=x<=T, right=x>T); leaves are codes
NF4_TREE = (7, (3, (1, (0, 0, 1), (2, 2, 3)), (5, (4, 4, 5), (6, 6, 7))),
            (11, (9, (8, 8, 9), (10, 10, 11)), (13, (12, 12, 13), (14, 14, 15))))


def fp32_from_decimal(s):
    """Correctly rounded decimal -> fp32 (RN-even), as nvcc does for a float literal."""
    q = Fr(s)
    if q == 0:
        return -0.0 if s.strip().startswith("-") else 0.0
    sign = -1 if q < 0 else 1
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fr(2) ** e > a:
        e -= 1
    e = max(e, -126)
    ulp = Fr(2) ** (e - 23)
    n = a / ulp
    fl = n.numerator // n.denominator
    rem = n - fl
    if rem > Fr(1, 2) or (rem == Fr(1, 2) and fl % 2 == 1):
        fl += 1
    return sign * float(fl * ulp)


NF4_LUT = torch.tensor([fp32_from_decimal(s) for s in NF4_LUT_LITERALS], dtype=torch.float32)
NF4_THRESHOLDS = torch.tensor([fp32_from_decimal(s) for s in NF4_THRESHOLD_LITERALS], dtype=torch.float32)


def bits32(t):
    return t.to(torch.float32).contiguous().view(torch.int32)


# ------------------------------------------------------------------ fp32 instruction models (FTZ)
def ftz(t):
    """--use_fast_math => -ftz=true: subnormal fp32 inputs/results of FMUL/FADD/FFMA/FMNMX/MUFU become +-0."""
    t = t.to(torch.float32)
    return torch.where(t.abs() < FP32_MIN_NORMAL, torch.copysign(torch.zeros_like(t), t), t)


def fmul(a, b):
    return ftz(ftz(a) * ftz(b))


def fadd(a, b):
    return ftz(ftz(a) + ftz(b))


def rcp_rn(t):
    """MODEL of MUFU.RCP: correctly rounded fp32 reciprocal with FTZ on input and output."""
    return ftz(1.0 / ftz(t))


def fp32_fma_exact(a, b, c):
    """FFMA.FTZ: single rounding of a*b+c to fp32 (exact via Fractions; for small tensors)."""
    a, b, c = (ftz(x).flatten().tolist() for x in (a, b, c))
    out = []
    for x, y, z in zip(a, b, c):
        if not all(math.isfinite(v) for v in (x, y, z)):
            out.append(x * y + z)
            continue
        v = Fr(x) * Fr(y) + Fr(z)
        prod_neg = (math.copysign(1.0, x) * math.copysign(1.0, y)) < 0
        neg_zero = v == 0 and x * y == 0 and z == 0 and prod_neg and math.copysign(1.0, z) < 0
        out.append(_round_fr_fp32(v, neg_zero=neg_zero))
    return ftz(torch.tensor(out, dtype=torch.float32))


def _round_fr_fp32(q, neg_zero=False):
    if q == 0:
        return -0.0 if neg_zero else 0.0
    sign = -1 if q < 0 else 1
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fr(2) ** e > a:
        e -= 1
    e = max(e, -126)
    ulp = Fr(2) ** (e - 23)
    n = a / ulp
    fl = n.numerator // n.denominator
    rem = n - fl
    if rem > Fr(1, 2) or (rem == Fr(1, 2) and fl % 2 == 1):
        fl += 1
    v = fl * ulp
    if v > Fr(FLT_MAX):
        return sign * math.inf
    return sign * float(v)


# ------------------------------------------------------------------ blockwise absmax (kQuantizeBlockwise[Small])
def block_absmax(x32, blocksize):
    """Per-block absmax exactly as the kernels compute it.

    per thread: fmaxf(-FLT_MAX, |v|) over its items (FMNMX.FTZ: NaN ignored, subnormal -> 0); then a cub
    max-reduction over threads. Padding items of a partial last block are loaded as 0 and take part.
    A block whose items are all NaN (and no padding) yields -FLT_MAX.
    Returns (absmax[blocks] fp32, xpad[blocks, blocksize] fp32, valid mask)."""
    n = x32.numel()
    nb = -(-n // blocksize)
    xp = torch.zeros(nb * blocksize, dtype=torch.float32, device=x32.device)
    xp[:n] = x32.flatten()
    xp = xp.view(nb, blocksize)
    a = ftz(xp).abs()
    a = torch.where(torch.isnan(a), torch.full_like(a, -FLT_MAX), a)
    am = a.max(dim=1).values
    am = torch.maximum(am, torch.full_like(am, -FLT_MAX))
    valid = torch.arange(nb * blocksize, device=x32.device).view(nb, blocksize) < n
    return am, xp, valid


# ------------------------------------------------------------------ NF4 encode / pack
def nf4_encode(v):
    """dQuantizeNF4: strict '>' against fp32 thresholds; == the literal BST; NaN -> 0b0000."""
    t = NF4_THRESHOLDS.to(v.device)
    return (v.unsqueeze(-1) > t).sum(-1).to(torch.uint8)


def nf4_encode_tree_scalar(x):
    """Literal transcription of the decision tree (independent check of nf4_encode)."""
    thr = NF4_THRESHOLDS.tolist()
    node = NF4_TREE
    while isinstance(node, tuple):
        i, left, right = node
        node = right if x > thr[i] else left
    return node


def pack_nibbles(codes):
    """byte j = code[2j] << 4 | code[2j+1]; an odd tail gets the code of the padded element in its low nibble."""
    c = codes.flatten().to(torch.uint8)
    assert c.numel() % 2 == 0
    return (c[0::2] << 4) | c[1::2]


def unpack_nibbles(packed, n):
    p = packed.flatten().to(torch.uint8)
    out = torch.empty(p.numel() * 2, dtype=torch.uint8, device=p.device)
    out[0::2] = p >> 4
    out[1::2] = p & 0x0F
    return out[:n]


def quantize_nf4(A, blocksize=BLOCKSIZE, rcp="RN"):
    """bitsandbytes.functional.quantize_4bit(A, blocksize, quant_type='nf4') on CUDA.

    Returns packed uint8 [(n+1)//2, 1], absmax fp32 [ceil(n/blocksize)], scaled fp32 values, codes.
    A: fp16/bf16/fp32 tensor (any shape, flattened row-major). Input -> fp32 conversion is exact.
    rcp: "RN" (model) or a callable mapping an fp32 tensor to the hardware reciprocal."""
    assert A.dtype in (torch.float16, torch.bfloat16, torch.float32)
    n = A.numel()
    x32 = A.contiguous().flatten().to(torch.float32)
    am, xp, valid = block_absmax(x32, blocksize)
    r = rcp_rn(am) if rcp == "RN" else ftz(rcp(am))
    scaled = fmul(xp, r.unsqueeze(1))
    codes = nf4_encode(scaled).flatten()
    m = -(-n // 2) * 2
    packed = pack_nibbles(codes[:m])
    return packed.view(-1, 1), am, scaled.flatten()[:n], codes[:n]


def nf4_rcp_ambiguity(A, blocksize=BLOCKSIZE):
    """Element indices whose NF4 code differs when the reciprocal is RN, RN-1ulp or RN+1ulp."""
    x32 = A.contiguous().flatten().to(torch.float32)
    n = x32.numel()
    am, xp, _ = block_absmax(x32, blocksize)
    r = rcp_rn(am)
    lo = torch.nextafter(r, torch.full_like(r, -math.inf))
    hi = torch.nextafter(r, torch.full_like(r, math.inf))
    cs = [nf4_encode(fmul(xp, rr.unsqueeze(1))).flatten()[:n] for rr in (r, lo, hi)]
    amb = (cs[0] != cs[1]) | (cs[0] != cs[2])
    return torch.nonzero(amb).flatten()


# ------------------------------------------------------------------ dequantize (kDequantizeBlockwise NF4)
def dequantize_nf4(packed, absmax, shape, dtype, blocksize=BLOCKSIZE):
    """bitsandbytes.functional.dequantize_4bit on CUDA: v = FMUL.FTZ(lut_f32[c], absmax_f32) -> RN to dtype."""
    n = math.prod(shape)
    codes = unpack_nibbles(packed, n).long()
    lut = NF4_LUT.to(packed.device)
    am = absmax.to(torch.float32)[torch.arange(n, device=packed.device) // blocksize]
    v = fmul(lut[codes], am)
    return v.to(dtype).view(*shape)


# ------------------------------------------------------------------ nested (double) quantization of absmax
def create_dynamic_map(signed=True, max_exponent_bits=7, total_bits=8):
    """Transcription of bitsandbytes.functional.create_dynamic_map (the 8-bit code for nested absmax)."""
    data = []
    non_sign_bits = total_bits - 1
    additional_items = 2 ** (non_sign_bits - max_exponent_bits) - 1
    for i in range(max_exponent_bits):
        fraction_items = int(2 ** (i + non_sign_bits - max_exponent_bits) + 1 if signed
                             else 2 ** (i + non_sign_bits - max_exponent_bits + 1) + 1)
        boundaries = torch.linspace(0.1, 1, fraction_items, dtype=torch.float32)
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        data += ((10 ** (-(max_exponent_bits - 1) + i)) * means).tolist()
        if signed:
            data += (-(10 ** (-(max_exponent_bits - 1) + i)) * means).tolist()
    if additional_items > 0:
        boundaries = torch.linspace(0.1, 1, additional_items + 1, dtype=torch.float32)
        means = (boundaries[:-1] + boundaries[1:]) / 2.0
        data += ((10 ** (-(max_exponent_bits - 1) + i)) * means).tolist()
        if signed:
            data += (-(10 ** (-(max_exponent_bits - 1) + i)) * means).tolist()
    data.append(0)
    data.append(1.0)
    assert len(data) == 2 ** total_bits
    data += [0] * (256 - len(data))
    data.sort()
    return torch.tensor(data, dtype=torch.float32)


def dquantize8(code, x):
    """dQuantize<STOCHASTIC=0>: binary search over the 256-entry code with midpoint tie rules (fp32, FTZ)."""
    code = code.to(x.device)
    pivot = torch.full(x.shape, 127, dtype=torch.long, device=x.device)
    upper_p = torch.full_like(pivot, 255)
    lower_p = torch.zeros_like(pivot)
    lower = torch.full(x.shape, -1.0, dtype=torch.float32, device=x.device)
    upper = torch.full(x.shape, 1.0, dtype=torch.float32, device=x.device)
    val = code[pivot]
    i = 64
    while i > 0:
        gt = x > val
        lower_p = torch.where(gt, pivot, lower_p)
        lower = torch.where(gt, val, lower)
        upper_p = torch.where(gt, upper_p, pivot)
        upper = torch.where(gt, upper, val)
        pivot = torch.where(gt, pivot + i, pivot - i)
        val = code[pivot]
        i >>= 1
    upper = torch.where(upper_p == 255, code[upper_p], upper)
    lower = torch.where(lower_p == 0, code[lower_p], lower)
    gt = x > val
    mid_up = fmul(fadd(upper, val), torch.tensor(0.5))
    mid_lo = fmul(fadd(lower, val), torch.tensor(0.5))
    res = torch.where(gt, torch.where(x > mid_up, upper_p, pivot), torch.where(x < mid_lo, lower_p, pivot))
    return res.to(torch.uint8)


def quantize_blockwise8(A32, code, blocksize=256, rcp="RN"):
    """quantize_blockwise (General8bit, kQuantizeBlockwise<float,256,...>) on CUDA."""
    n = A32.numel()
    am, xp, _ = block_absmax(A32.flatten().to(torch.float32), blocksize)
    r = rcp_rn(am) if rcp == "RN" else ftz(rcp(am))
    q = dquantize8(code, fmul(xp, r.unsqueeze(1))).flatten()[:n]
    return q, am


def dequantize_blockwise8(q, absmax2, code, blocksize=256):
    """kDequantizeBlockwise<float, General8bit>: FMUL.FTZ(code[q], absmax2[i // blocksize]) -> fp32."""
    n = q.numel()
    return fmul(code.to(q.device)[q.long().flatten()], absmax2[torch.arange(n, device=q.device) // blocksize])


def quantize_nf4_nested(A, offset=None, blocksize=BLOCKSIZE, rcp="RN"):
    """quantize_4bit(..., compress_statistics=True): absmax -> (absmax - offset) -> 8-bit blockwise, bs 256.

    offset = absmax.mean() is computed by torch (on GPU: a CUDA reduction whose bits are not specified here);
    pass the stored quant_state.offset to reproduce a GPU result, else the CPU torch mean is used (MODEL)."""
    packed, am, scaled, codes = quantize_nf4(A, blocksize, rcp)
    if offset is None:
        offset = am.mean()
    offset = torch.as_tensor(offset, dtype=torch.float32)
    code8 = create_dynamic_map()
    q8, am2 = quantize_blockwise8(am - offset, code8, 256, rcp)
    return packed, q8, am2, offset, code8, am


def nested_absmax_fused(q8, am2, offset, code8):
    """Fused gemm_4bit kernels: scale = FFMA.FTZ(code8[q8], absmax2[blk >> 8], offset) (one rounding)."""
    idx = torch.arange(q8.numel())
    return fp32_fma_exact(code8[q8.long()], am2[idx >> 8], offset.expand(q8.numel()))


def nested_absmax_unfused(q8, am2, offset, code8):
    """dequantize_4bit / dequant+F.linear fallback: fp32(dequantize_blockwise8(...)) + offset (two roundings,
    the add is a torch fp32 op: no FTZ)."""
    return dequantize_blockwise8(q8, am2, code8, 256) + offset.to(torch.float32)


# ------------------------------------------------------------------ fused SIMT GEMM (gemm_4bit_simt, M <= 3)
def _rn16(x32, dtype):
    return x32.to(dtype)


def gemm_simt(A, packed, scale_f32, N, K, bias=None, blocksize=BLOCKSIZE, sm75_bf16_ftz=False):
    """Bit-exact emulation of gemm_4bit_simt<T> (CUDA, non-HIP) for T in {half, bfloat16}.

    A: [M, K] (T). packed: [(N*K)//2] uint8 (row-major [N, K]). scale_f32: per-block fp32 scale already
    reconstructed (non-nested absmax, or nested_absmax_fused(...)).
    Order: lut_T = RN_T(lut_f32); scale_T = RN_T(scale); w_T = RN_T(lut_T * scale_T); p = RN_T(a_T * w_T);
    per lane l, outer step g, pairs i: acc = acc + (p[2i] + p[2i+1]) (fp32, FTZ); lane l owns
    K-range [g*1024 + 32 l, +32); then shfl_down tree (16,8,4,2,1); out = RN_T(acc + float(bias))."""
    T = A.dtype
    assert T in (torch.float16, torch.bfloat16) and K % 32 == 0 and K % blocksize == 0
    M = A.shape[0]
    dev = A.device
    codes = unpack_nibbles(packed, N * K).long().view(N, K)
    lut_T = NF4_LUT.to(dev).to(T)
    sc_T = scale_f32.to(torch.float32).view(N, K // blocksize).to(T)
    sc_e = sc_T.repeat_interleave(blocksize, dim=1)                        # [N, K]
    if T == torch.bfloat16 and sm75_bf16_ftz:
        w = fmul(lut_T[codes].float(), sc_e.float()).to(T)
    else:
        w = (lut_T[codes].float() * sc_e.float()).to(T)                     # exact product, one RN
    a = A.view(M, 1, K).float()
    if T == torch.bfloat16 and sm75_bf16_ftz:
        p = fmul(a, w.float().unsqueeze(0)).to(T).float()
    else:
        p = (a * w.float().unsqueeze(0)).to(T).float()                      # [M, N, K]
    G = -(-K // 1024)
    Kp = G * 1024
    pp = torch.zeros(M, N, Kp, dtype=torch.float32, device=dev)
    pp[:, :, :K] = p
    pp = pp.view(M, N, G, 32, 16, 2)                                      # g, lane, pair, (even, odd)
    pair = fadd(pp[..., 0], pp[..., 1])                                    # [M,N,G,32,16]
    active = (torch.arange(G, device=dev).view(G, 1) * 1024 + torch.arange(32, device=dev).view(1, 32) * 32) < K
    acc = torch.zeros(M, N, 32, dtype=torch.float32, device=dev)
    for g in range(G):
        for i in range(16):
            acc = torch.where(active[g].view(1, 1, 32), fadd(acc, pair[:, :, g, :, i]), acc)
    for off in (16, 8, 4, 2, 1):
        src = torch.clamp(torch.arange(32, device=dev) + off, max=31)
        shifted = torch.where((torch.arange(32, device=dev) + off < 32).view(1, 1, 32), acc[:, :, src], acc)
        acc = fadd(acc, shifted)
    lane0 = acc[:, :, 0]
    bf = bias.to(T).float().view(1, N) if bias is not None else torch.zeros(1, N, device=dev)
    return fadd(lane0, bf).to(T)


def gemm_simt_scalar(A, packed, scale_f32, N, K, bias=None, blocksize=BLOCKSIZE):
    """Slow scalar transcription of the same kernel (independent check of gemm_simt for tiny shapes)."""
    T = A.dtype
    M = A.shape[0]
    codes = unpack_nibbles(packed, N * K).tolist()
    lut_T = NF4_LUT.to(T).float().tolist()
    sc = scale_f32.to(torch.float32).to(T).float().tolist()
    a_rows = A.float().tolist()
    f32 = lambda v: ftz(torch.tensor([v], dtype=torch.float32))[0].item()  # noqa: E731
    rT = lambda v: torch.tensor([v], dtype=torch.float32).to(T).float()[0].item()  # noqa: E731
    out = torch.empty(M, N, dtype=T)
    for m in range(M):
        for n in range(N):
            lanes = [0.0] * 32
            for g in range(-(-K // 1024)):
                for lane in range(32):
                    k0 = g * 1024 + lane * 32
                    if k0 >= K:
                        continue
                    blk = (n * K + k0) // blocksize
                    for j in range(0, 32, 2):
                        w0 = rT(lut_T[codes[n * K + k0 + j]] * sc[blk])
                        w1 = rT(lut_T[codes[n * K + k0 + j + 1]] * sc[blk])
                        p0 = rT(a_rows[m][k0 + j] * w0)
                        p1 = rT(a_rows[m][k0 + j + 1] * w1)
                        lanes[lane] = f32(lanes[lane] + f32(p0 + p1))
            for off in (16, 8, 4, 2, 1):
                lanes = [f32(lanes[i] + (lanes[i + off] if i + off < 32 else lanes[i])) for i in range(32)]
            b = float(torch.tensor([bias[n].item()], dtype=torch.float32).to(T).float()[0]) if bias is not None else 0.0
            out[m, n] = torch.tensor([f32(lanes[0] + b)], dtype=torch.float32).to(T)[0]
    return out


# ------------------------------------------------------------------ MMA / cuBLAS paths: weights exact, matmul tolerance only
def mma_weights(packed, scale_f32, N, K, dtype, blocksize=BLOCKSIZE):
    """sm75/sm80 MMA kernels and the dequant fallback: w_T = RN_T(FMUL(lut_f32, scale_f32)) (one rounding)."""
    return dequantize_nf4(packed, scale_f32, (N, K), dtype, blocksize)


def gemm_dequant_fp64(A, W_T, bias=None):
    """Tolerance reference for the MMA / dequant+F.linear paths (accumulation order not specified)."""
    out = A.double() @ W_T.double().t()
    if bias is not None:
        out = out + bias.double()
    return out


# ------------------------------------------------------------------ B01 NF4 boundary vectors
def nf4_boundary_vectors(dtype=torch.float32, absmaxes=(1.0, 0.5, 3.0, 0.0137, 1.0 / 3.0, 65504.0, 2.0 ** -10)):
    """Blocks of 64 whose first element sets absmax = a and whose remaining elements sit exactly on, and 1 ulp
    around, each NF4 decision threshold *after* normalisation x * rcp_RN(a) (fp32). For dtype != fp32 the
    values are rounded to the dtype (so they straddle instead of hitting). Returns (tensor [B*64], labels)."""
    rows, labels = [], []
    thr = NF4_THRESHOLDS
    for a in absmaxes:
        a32 = torch.tensor(a, dtype=torch.float32).to(dtype).to(torch.float32)
        if not torch.isfinite(a32) or a32 == 0:
            continue
        r = rcp_rn(a32)
        cands = []
        for i, t in enumerate(thr.tolist()):
            # find x with fl32(x * r) == t, else the closest pair; then +-1 ulp
            x0 = torch.tensor(t, dtype=torch.float32) / r
            for d in (-2, -1, 0, 1, 2):
                x = x0
                for _ in range(abs(d)):
                    x = torch.nextafter(x, torch.tensor(math.inf if d > 0 else -math.inf))
                cands.append((x.item(), f"a={a:g},T{i},d{d:+d}"))
        vals = [c[0] for c in cands]
        labs = [c[1] for c in cands]
        for s in range(0, len(vals), 63):
            chunk = vals[s:s + 63]
            lab = labs[s:s + 63]
            row = [a32.item()] + chunk + [0.0] * (63 - len(chunk))
            rows.append(row)
            labels.append([f"a={a:g},ABSMAX"] + lab + ["pad0"] * (63 - len(chunk)))
    X = torch.tensor(rows, dtype=torch.float32).to(dtype).flatten()
    return X, [x for r in labels for x in r]


def special_value_blocks(dtype=torch.float32):
    """Zero block, -0 block, NaN, +-Inf, subnormal-only, mixed; one 64-block per case + odd-length tail case."""
    nan, inf = float("nan"), float("inf")
    sub = 1e-40 if dtype in (torch.float32, torch.bfloat16) else 1e-7
    cases = {
        "all_zero": [0.0] * 64,
        "all_negzero": [-0.0] * 64,
        "one_nan": [nan] + [0.5] * 31 + [-0.25] * 32,
        "all_nan": [nan] * 64,
        "pos_inf": [inf] + [0.5] * 63,
        "neg_inf": [-inf] + [1.0] * 63,
        "subnormal_only": [sub] * 32 + [-sub] * 32,
        "subnormal_plus_one": [1.0] + [sub] * 63,
        "neg_absmax": [-2.0] + [1.0] * 63,
        "equal_pm": [1.5, -1.5] * 32,
    }
    names = list(cases)
    X = torch.tensor([v for k in names for v in cases[k]], dtype=torch.float32).to(dtype)
    return X, names
