"""Fixed-grid asymmetric integer quantizers, bit packing and byte accounting (AKV reimplementation).

Conventions (KIVI-like reimplementation, NOT the official KIVI code):
  * K: per-channel affine grid over a sealed block of B tokens  -> scale/zero shape [..., 1, d]
  * V: per-token affine grid, grouped along features (group G)  -> scale/zero shape [..., B, d/G, 1]
  * RTN (per-token) baseline: both K and V per-token grouped, quantized on append (B=1, R=0).
Codes are integers in [0, 2^bits-1]; value = code*scale + zero. Every AKV arm keeps the RTN scale/zero of the
ORIGINAL block, so the physical payload (codes + metadata) is byte-identical across arms."""
import math
import torch

EPS = 1e-8


def _qp(lo, hi, bits):
    scale = torch.clamp(hi - lo, min=EPS) / (2 ** bits - 1)
    return scale, lo


def encode(x, scale, zero, bits):
    return torch.clamp(torch.round((x - zero) / scale), 0, 2 ** bits - 1)


def decode(codes, scale, zero):
    return codes * scale + zero


def k_channel_params(kb, bits):
    """kb [..., B, d] -> scale, zero [..., 1, d] (min/max over the token axis of the sealed block)."""
    return _qp(kb.amin(-2, keepdim=True), kb.amax(-2, keepdim=True), bits)


def token_group_params(xb, bits, group):
    """xb [..., B, d] -> scale, zero [..., B, d/G, 1]."""
    d = xb.shape[-1]
    g = group if d % group == 0 else d
    xg = xb.reshape(*xb.shape[:-1], d // g, g)
    return _qp(xg.amin(-1, keepdim=True), xg.amax(-1, keepdim=True), bits)


def tg_view(xb, group):
    d = xb.shape[-1]
    g = group if d % group == 0 else d
    return xb.reshape(*xb.shape[:-1], d // g, g)


class Codec:
    """Codec spec: mode 'kivi' (K per-channel blocks of B, V per-token groups, FP residual R) or 'rtn' (per-token
    K and V, quantize on append) or 'fp' (no quantization)."""

    def __init__(self, mode="kivi", bits=2, B=32, R=128, group=32, arm="rtn", m=16, sweeps=3, lam=0.0, isolated=False,
                 probe_policy="stride"):
        """arm != 'rtn' (kivi mode only): V codes of each sealed block are refined at seal time from m causal probes
        (AKV 'coupled', OptR-style 'separate', ...); grids, code count and metadata are unchanged."""
        self.mode, self.bits, self.group = mode, bits, group
        self.arm, self.m, self.sweeps, self.lam, self.isolated = arm, m, sweeps, lam, isolated
        self.probe_policy = probe_policy
        assert arm == "rtn" or mode == "kivi"
        if mode == "rtn":
            self.B, self.R = 1, 0
        else:
            self.B, self.R = B, R

    def __repr__(self):
        return f"Codec({self.mode},b{self.bits},B{self.B},R{self.R},G{self.group},{self.arm},m{self.m})"

    def quant_k(self, kb):
        """kb [..., B, d] -> (codes, scale, zero) in float tensors (codes integral)."""
        if self.mode == "rtn":
            s, z = token_group_params(kb, self.bits, self.group)
            return encode(tg_view(kb, self.group), s, z, self.bits), s, z
        s, z = k_channel_params(kb, self.bits)
        return encode(kb, s, z, self.bits), s, z

    def deq_k(self, codes, s, z):
        x = decode(codes, s, z)
        return x.reshape(*x.shape[:-2], -1) if self.mode == "rtn" else x

    def quant_v(self, vb):
        s, z = token_group_params(vb, self.bits, self.group)
        return encode(tg_view(vb, self.group), s, z, self.bits), s, z

    def deq_v(self, codes, s, z):
        x = decode(codes, s, z)
        return x.reshape(*x.shape[:-2], -1)

    def seal_time(self, T, device=None):
        """seal_time[j]: queries at positions t > seal_time[j] see key j quantized. Block b=[bB,(b+1)B) is sealed
        right after query e_b+R is processed (e_b = last token of block). Never-sealed tokens get +inf (=T+big)."""
        j = torch.arange(T, device=device)
        if self.mode == "fp":
            return torch.full((T,), T + 10 ** 9, device=device)
        e = (j // self.B) * self.B + self.B - 1
        return e + self.R


# ---------------------------------------------------------------- packing (vectorized, exact)
def pack_codes(codes, bits):
    """codes: integer tensor (any shape) in [0,2^bits) -> uint8 bitstream (LSB-first per code)."""
    c = codes.reshape(-1).to(torch.int64)
    sh = torch.arange(bits, device=c.device)
    b = ((c[:, None] >> sh) & 1).reshape(-1).to(torch.uint8)
    pad = (-b.numel()) % 8
    if pad:
        b = torch.cat([b, torch.zeros(pad, dtype=torch.uint8, device=c.device)])
    w = (2 ** torch.arange(8, device=c.device)).to(torch.uint8)
    return (b.reshape(-1, 8) * w).sum(-1).to(torch.uint8)


def unpack_codes(packed, bits, n, shape=None):
    sh = torch.arange(8, device=packed.device)
    b = ((packed.to(torch.int64)[:, None] >> sh) & 1).reshape(-1)[: n * bits].reshape(n, bits)
    c = (b * (2 ** torch.arange(bits, device=packed.device))).sum(-1)
    return c.reshape(shape) if shape is not None else c


def payload_bytes(codec, T, n_kv, d, layers, probe_queries=0, n_q=0, meta_bytes=2):
    """Physical persistent bytes for one sequence of T tokens. meta (scale, zero) stored fp16; FP residual bf16;
    probe state (AKV causal anchors) stored bf16 query vectors. Returns dict incl. effective bits/element."""
    if codec.mode == "fp":
        tot = 2 * layers * n_kv * T * d * 2
        return {"codes": 0, "meta": 0, "residual": tot, "probe": 0, "total": tot, "eff_bits": 16.0}
    n_q_tok = max(0, (T - codec.R) // codec.B) * codec.B  # tokens in sealed blocks after query T-1
    n_res = T - n_q_tok
    codes = 2 * layers * n_kv * math.ceil(n_q_tok * d * codec.bits / 8)
    g = codec.group if d % codec.group == 0 else d
    v_meta = layers * n_kv * n_q_tok * (d // g) * 2 * meta_bytes
    if codec.mode == "rtn":
        k_meta = v_meta
    else:
        k_meta = layers * n_kv * (n_q_tok // codec.B) * d * 2 * meta_bytes
    resid = 2 * layers * n_kv * n_res * d * 2
    probe = layers * n_q * probe_queries * d * 2
    tot = codes + k_meta + v_meta + resid + probe
    return {"codes": codes, "meta": k_meta + v_meta, "residual": resid, "probe": probe, "total": tot,
            "eff_bits": 8.0 * tot / (2 * layers * n_kv * d * T)}
