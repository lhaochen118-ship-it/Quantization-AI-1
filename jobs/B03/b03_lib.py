"""B03 harness logic: dequant tables (native / fake-quant), bounded coordinate-descent code refinement, packing into
bitsandbytes Linear4bit, native-vs-emulator checks, window metrics, paired bootstrap, latency.

Pure torch + the B01 emulator (jobs/B01/bnb_nf4_reference.py). bitsandbytes is only touched through the
functions that receive the imported module (`bnb`) explicitly.
"""
import copy, hashlib, math, os, sys, time

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "jobs", "B01"))
import bnb_nf4_reference as R  # noqa: E402

BS = R.BLOCKSIZE
LUT = R.NF4_LUT  # fp32 [16]

# input groups: linears that share one input (and therefore one H) are refined together (rows are independent)
GROUPS = [("qkv", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
          ("o", ["self_attn.o_proj"]),
          ("gu", ["mlp.gate_proj", "mlp.up_proj"]),
          ("down", ["mlp.down_proj"])]
LINEARS = [n for _, ns in GROUPS for n in ns]


def getmod(mod, path):
    for p in path.split("."):
        mod = getattr(mod, p)
    return mod


def setmod(mod, path, new):
    parts = path.split(".")
    for p in parts[:-1]:
        mod = getattr(mod, p)
    setattr(mod, parts[-1], new)


def sha256_tensor(t):
    t = t.detach().contiguous().cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"").hexdigest()


def sha256_tensors(ts):
    h = hashlib.sha256()
    for t in ts:
        t = t.detach().contiguous().cpu()
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def bits_equal(a, b):
    """Bitwise equality of two tensors (same dtype/shape); NaNs with identical bits compare equal."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    a, b = a.detach().contiguous().cpu(), b.detach().contiguous().cpu()
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def n_bit_mismatch(a, b):
    a, b = a.detach().contiguous().cpu(), b.detach().contiguous().cpu()
    iv = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[a.element_size()]
    return int((a.view(iv) != b.view(iv)).sum())


# ================================================================ scales and dequant tables
def unfused_scale(q8, am2, offset, code8):
    """Nested absmax as bnb's dequantize_4bit / dequant+F.linear fallback reconstructs it (B01 contract)."""
    return R.nested_absmax_unfused(q8, am2.float(), offset.float(), code8.float())


def fma_f32(a, b, c):
    """Exact FFMA.FTZ (single rounding of a*b+c to fp32, FTZ on inputs/output) for finite inputs, vectorized:
    a*b is exact in fp64 (24+24 bits); the sum is rounded to odd in fp64 (TwoSum error term) and then once to fp32,
    which is a correct single rounding because 53 >= 24 + 2."""
    a, b, c = R.ftz(a), R.ftz(b), R.ftz(c)
    p = a.double() * b.double()
    cd = c.double()
    s = p + cd
    bp = s - p
    e = (p - (s - bp)) + (cd - bp)
    even = (s.view(torch.int64) & 1) == 0
    adj = (e != 0) & even & torch.isfinite(s)
    toward = torch.where(e > 0, torch.full_like(s, math.inf), torch.full_like(s, -math.inf))
    s = torch.where(adj, torch.nextafter(s, toward), s)
    return R.ftz(s.float())


def fused_scale(q8, am2, offset, code8):
    """Nested absmax as the fused gemm_4bit kernels reconstruct it: FFMA.FTZ(code8[q8], absmax2[blk >> 8], offset)."""
    idx = torch.arange(q8.numel(), device=q8.device)
    return fma_f32(code8.float()[q8.long()], am2.float()[idx >> 8], offset.float().expand(q8.numel()))


def native_table(scale, dtype=torch.bfloat16):
    """[nblocks, 16] fp64: exact native dequantized weight RN_dtype(FMUL.FTZ(lut_f32[c], scale[b]))."""
    lut = LUT.to(scale.device)
    return R.fmul(lut.view(1, 16), scale.float().view(-1, 1)).to(dtype).double()


def fq_table(scale):
    """[nblocks, 16] fp64: fake-quant weight fp32(lut_f32[c] * scale[b]) (torch fp32 multiply, no FTZ/no cast)."""
    lut = LUT.to(scale.device)
    return (lut.view(1, 16) * scale.float().view(-1, 1)).double()


def true_absmax(W):
    """fp32 absmax per 64-block of W (row-major), exactly as quantize_4bit computes it (pre-double-quantization)."""
    am, _, _ = R.block_absmax(W.contiguous().flatten().float(), BS)
    return am


def gather_w(table, codes):
    """table [N*K/64, 16] (block id = n*K/64 + k//64), codes [N, K] -> weights [N, K] (table dtype)."""
    N, K = codes.shape
    t = table.view(N, K // BS, 16)
    return torch.gather(t, 2, codes.long().view(N, K // BS, BS)).view(N, K)


def row_objective(Wq, W, H):
    D = Wq.double() - W.double()
    return ((D @ H) * D).sum(1)


# ================================================================ bounded coordinate-descent refinement
@torch.no_grad()
def refine_cd(W, H, table, codes0, sweeps, blk=128):
    """Cyclic coordinate descent over all 16 codes per element, objective (T[C]-W) H (T[C]-W)^T per row.

    W [N, K] (reference weights), H [K, K] fp64, table [N*K/64, 16] fp64, codes0 [N, K] (uint8/long).
    Accept the best code at an element iff its fp64 incremental delta < 0; after every sweep the objective is
    recomputed exactly and rows that got worse are reverted. Returns (codes uint8, stats)."""
    dev = H.device
    N, K = codes0.shape
    assert K % BS == 0
    W64 = W.double().to(dev)
    tab = table.to(dev).view(N, K // BS, 16)
    codes = codes0.long().to(dev).clone()
    hdiag = torch.diagonal(H)
    f_hist = []
    f = row_objective(gather_w(tab.view(-1, 16), codes), W64, H)
    f_hist.append(float(f.sum()))
    accepted, reverted_rows, proposals = [], [], 0
    rows = torch.arange(N, device=dev)
    for _ in range(sweeps):
        start_codes, f_start = codes.clone(), f
        D = gather_w(tab.view(-1, 16), codes) - W64
        G = D @ H
        for b0 in range(0, K, blk):
            b1 = min(K, b0 + blk)
            Gb = G[:, b0:b1].clone()
            dD = torch.zeros(N, b1 - b0, dtype=torch.float64, device=dev)
            Hb = H[b0:b1, b0:b1]
            for k in range(b0, b1):
                j = k - b0
                cand = tab[:, k // BS, :]                                    # [N, 16]
                cur = cand.gather(1, codes[:, k:k + 1])                       # [N, 1]
                delta = cand - cur
                dl = 2.0 * delta * Gb[:, j:j + 1] + delta * delta * hdiag[k]
                m, a = dl.min(1)                                             # first minimum -> lowest code
                acc = m < 0
                d = torch.where(acc, delta[rows, a], torch.zeros_like(m))
                codes[:, k] = torch.where(acc, a, codes[:, k])
                Gb += d.view(N, 1) * Hb[j].view(1, -1)
                dD[:, j] = d
            if b1 < K:
                G[:, b1:] += dD @ H[b0:b1, b1:]
            proposals += N * (b1 - b0) * 16
        f_new = row_objective(gather_w(tab.view(-1, 16), codes), W64, H)
        worse = f_new > f_start
        if bool(worse.any()):
            codes[worse] = start_codes[worse]
            f_new = torch.where(worse, f_start, f_new)
        n_changed = int((codes != start_codes).sum())
        accepted.append(n_changed)
        reverted_rows.append(int(worse.sum()))
        f = f_new
        f_hist.append(float(f.sum()))
    stats = {"objective_by_sweep": f_hist, "changed_elements_by_sweep": accepted,
             "reverted_rows_by_sweep": reverted_rows, "proposals": proposals, "rows": N, "cols": K}
    return codes.to(torch.uint8), stats, f


# ================================================================ calibration second moments
@torch.no_grad()
def capture_hessians(model, calib, layers, device, keep_rows=3, log=print):
    """H_g = (1/T) sum_t x_t x_t^T (fp64) of the inputs of each input group's first linear, for decoder layers in
    `layers`, from the (unquantized) model. Also keeps the first `keep_rows` input rows of sequence 0 per group."""
    Hs, cnt, rows, hooks = {}, {}, {}, []
    for li in layers:
        layer = model.model.layers[li]
        for g, names in GROUPS:
            lin = getmod(layer, names[0])
            key = (li, g)
            Hs[key] = torch.zeros(lin.in_features, lin.in_features, dtype=torch.float64, device=device)
            cnt[key] = 0

            def mk(k):
                def h(m, inp, out):
                    x = inp[0].reshape(-1, inp[0].shape[-1])
                    if k not in rows:
                        rows[k] = x[:keep_rows].detach().clone()
                    xf = x.float()
                    Hs[k] += (xf.t() @ xf).double()
                    cnt[k] += x.shape[0]
                return h
            hooks.append(lin.register_forward_hook(mk(key)))
    try:
        for i, x in enumerate(calib):
            model(x.unsqueeze(0).to(device))
    finally:
        for h in hooks:
            h.remove()
    for k in Hs:
        Hs[k] /= max(1, cnt[k])
    return Hs, rows, cnt


# ================================================================ bitsandbytes modules
def quantize_k0(bnb, W, device):
    """Native bnb NF4 quantization (blocksize 64, nested absmax, uint8 storage) of a bf16 weight [N, K]."""
    F = bnb.functional
    q, qs = F.quantize_4bit(W.contiguous().to(device), blocksize=BS, quant_type="nf4", compress_statistics=True,
                            quant_storage=torch.uint8)
    return q, qs


def qs_tensors(qs):
    return {"absmax_q8": qs.absmax, "state2_absmax": qs.state2.absmax, "state2_code": qs.state2.code,
            "offset": qs.offset.reshape(1), "code": qs.code}


def qs_bytes(qs):
    return sum(t.numel() * t.element_size() for t in qs_tensors(qs).values())


def qs_identical(qa, qb):
    ta, tb = qs_tensors(qa), qs_tensors(qb)
    same = {k: bits_equal(ta[k], tb[k]) for k in ta}
    same["shape"] = list(qa.shape) == list(qb.shape)
    same["blocksize"] = qa.blocksize == qb.blocksize and qa.state2.blocksize == qb.state2.blocksize
    same["dtype"] = qa.dtype == qb.dtype
    same["quant_type"] = qa.quant_type == qb.quant_type
    return same


def make_linear4bit(bnb, packed, qs, bias, compute_dtype=torch.bfloat16):
    N, K = qs.shape
    lin = bnb.nn.Linear4bit(K, N, bias=bias is not None, compute_dtype=compute_dtype, compress_statistics=True,
                            quant_type="nf4", quant_storage=torch.uint8, device="meta")
    lin.weight = bnb.nn.Params4bit(packed.view(-1, 1), requires_grad=False, quant_state=qs, blocksize=BS,
                                   compress_statistics=True, quant_type="nf4", quant_storage=torch.uint8,
                                   module=lin, bnb_quantized=True)
    lin.quant_state = qs
    if bias is not None:
        lin.bias = nn.Parameter(bias.detach().clone().to(compute_dtype), requires_grad=False)
    lin.support_avx512bf16_for_cpu = False   # CPU smoke: keep the standard (non-repacked) layout
    return lin


class EmuLinear4bit(nn.Module):
    """Smoke-only stand-in when bitsandbytes is unavailable: emulator dequant (unfused nested scale) + F.linear."""

    def __init__(self, packed, scale_unfused, shape, bias, dtype=torch.bfloat16):
        super().__init__()
        self.register_buffer("w", R.dequantize_nf4(packed.flatten(), scale_unfused, tuple(shape), dtype))
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone().to(dtype), requires_grad=False)
        self.packed_nbytes = packed.numel()

    def forward(self, x):
        return nn.functional.linear(x.to(self.w.dtype), self.w, self.bias)


def native_dequant(bnb, packed, qs):
    return bnb.functional.dequantize_4bit(packed.view(-1, 1), quant_state=qs)


def native_gemm(packed, qs, A, bias):
    """torch.ops.bitsandbytes.gemm_4bit exactly as matmul_4bit calls it for a nested quant_state."""
    return torch.ops.bitsandbytes.gemm_4bit.default(A, packed.view(-1, 1), list(qs.shape), qs.state2.absmax, qs.blocksize,
                                                    qs.quant_type, bias=bias, absmax_8bit=qs.absmax,
                                                    absmax_code=qs.state2.code, absmax_offset=qs.offset)


def table_check_codes(N, K, device):
    """Codes [N, K] in which every 64-block holds each of the 16 codes 4 times (code = position % 16)."""
    return (torch.arange(K, device=device) % 16).to(torch.uint8).view(1, K).expand(N, K).contiguous()


# ================================================================ evaluation
@torch.no_grad()
def window_metrics(model, ids, seqlen, nwin, device):
    """Per window: mean token NLL, sum NLL, top-1 next-token accuracy (all fp64 on CPU)."""
    out = []
    for i in range(nwin):
        x = ids[i * seqlen:(i + 1) * seqlen].unsqueeze(0).to(device)
        logits = model(x).logits[0, :-1].float()
        tgt = x[0, 1:]
        nll = nn.functional.cross_entropy(logits, tgt, reduction="none").double()
        acc = (logits.argmax(-1) == tgt).double()
        out.append((float(nll.mean()), float(nll.sum()), float(acc.mean()), int(tgt.numel())))
    return out


@torch.no_grad()
def window_logits(model, ids, seqlen, device, i=0):
    x = ids[i * seqlen:(i + 1) * seqlen].unsqueeze(0).to(device)
    return model(x).logits[0].float().cpu()


def paired_bootstrap(diff, B, seed):
    """Percentile 95% CI of the mean of paired differences (resampling units = windows / repetitions)."""
    d = torch.as_tensor(diff, dtype=torch.float64)
    n = d.numel()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (B, n), generator=g)
    means = d[idx].mean(1)
    lo, hi = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return {"mean": float(d.mean()), "ci95": [lo, hi], "n": n, "B": B, "seed": seed}


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


@torch.no_grad()
def time_prefill(model, x, device):
    sync(device)
    t0 = time.perf_counter()
    model(x)
    sync(device)
    return time.perf_counter() - t0


@torch.no_grad()
def time_decode(model, prompt, steps, device):
    """Greedy decode with KV cache; returns mean seconds per decode step (prompt prefill excluded)."""
    out = model(prompt, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1:].argmax(-1)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        out = model(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)
    sync(device)
    return (time.perf_counter() - t0) / steps


def module_physical_bytes(model, bnb=None):
    """Exact tensor bytes: quantized linears (packed + quant_state) and everything else (bf16 parameters/buffers)."""
    q_packed = q_state = other = 0
    seen = set()
    for name, m in model.named_modules():
        if bnb is not None and isinstance(m, bnb.nn.Linear4bit):
            q_packed += m.weight.data.numel() * m.weight.data.element_size()
            q_state += qs_bytes(m.weight.quant_state)
            if m.bias is not None:
                other += m.bias.numel() * m.bias.element_size()
            seen.add(id(m.weight))
            if m.bias is not None:
                seen.add(id(m.bias))
        elif isinstance(m, EmuLinear4bit):
            q_packed += m.packed_nbytes
            seen.add(id(m.w))
            if m.bias is not None:
                other += m.bias.numel() * m.bias.element_size()
                seen.add(id(m.bias))
    for p in list(model.parameters()) + list(model.buffers()):
        if id(p) in seen:
            continue
        seen.add(id(p))
        other += p.numel() * p.element_size()
    return {"packed_code_bytes": q_packed, "quant_state_bytes": q_state, "other_bf16_bytes": other,
            "total_bytes": q_packed + q_state + other}


def serialized_bytes(model):
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def clone_model(model):
    return copy.deepcopy(model)
