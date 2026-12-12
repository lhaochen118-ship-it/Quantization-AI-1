"""Model plumbing: a registered HF attention function 'akv' whose behaviour is set by a global controller:
  mode 'ref'   : plain causal attention (fp32 softmax), used for FP reference and parity with sdpa
  mode 'trace' : as 'ref' but stores post-RoPE Q/K/V per layer (captured ONCE per doc, reused by every arm)
  mode 'sim'   : one-pass exact simulation of a streaming quantized cache (seal-mask attention)
  mode 'inc'   : true incremental cache: per layer packed sealed blocks + FP residual only (no original sealed K/V)
Batch size 1, no padding; the HF attention_mask is ignored (causality is enforced here)."""
import os
import sys
import time
import torch

from .attn import mixed_attention, group_q
from .quant import Codec, pack_codes, unpack_codes, encode, decode, tg_view
from .stream import simulate, seal_block, probe_positions

_HERE = os.path.dirname(os.path.abspath(__file__))


def _f(x):
    return x if x.dtype == torch.float64 else x.float()


class _Ctl:
    def __init__(self):
        self.last_encode_s = 0.0
        self.reset("ref")

    def reset(self, mode, codec=None):
        self.mode, self.codec = mode, codec
        self.traces, self.caches = {}, {}
        self.calls = 0
        self.encode_s = 0.0


CTL = _Ctl()


def _akv_attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kw):
    assert query.shape[0] == 1, "akv attention: batch 1 only"
    li = module.layer_idx
    q, k, v = query[0], key[0], value[0]  # [H,T,d], [Hkv,T,d]
    n_kv = k.shape[0]
    qg = group_q(q, n_kv)
    CTL.calls += 1
    if CTL.mode in ("ref", "trace"):
        if CTL.mode == "trace":
            CTL.traces[li] = (q.detach(), k.detach(), v.detach())
        out = mixed_attention(qg, k, v, scale=scaling)
    elif CTL.mode == "sim" and getattr(CTL.codec, "arm", "rtn") != "rtn":
        c = CTL.codec
        t0 = time.time()
        sim = simulate(_f(qg)[None], _f(k)[None], _f(v)[None], c, c.arm, m=c.m, lam=c.lam, sweeps=c.sweeps,
                       isolated=c.isolated, policy=c.probe_policy)
        CTL.encode_s += time.time() - t0
        out = mixed_attention(qg, k, v, kq=sim["Kw"][0], vq=sim["Vw"][0], seal=sim["seal"], scale=scaling)
    elif CTL.mode == "sim":
        kq, vq = quantize_seq(CTL.codec, k.float(), v.float())
        out = mixed_attention(qg, k, v, kq=kq, vq=vq, seal=CTL.codec.seal_time(k.shape[-2], k.device), scale=scaling)
    elif CTL.mode == "simc":
        # REFERENCE semantics with the SAME chunk schedule as 'inc' (so q/k/v inputs are bit-identical): keeps the
        # full original history (not a deployable cache) and applies the one-pass seal-mask formula to the chunk.
        hq, hk, hv = CTL.caches.get(li, (None, None, None))
        hq = qg if hq is None else torch.cat([hq, qg], -2)
        hk = k if hk is None else torch.cat([hk, k], -2)
        hv = v if hv is None else torch.cat([hv, v], -2)
        CTL.caches[li] = (hq, hk, hv)
        c, S, n = CTL.codec, hk.shape[-2], k.shape[-2]
        qpos = torch.arange(S - n, S, device=k.device)
        if c.mode == "fp":
            out = mixed_attention(qg, hk, hv, q_pos=qpos, scale=scaling)
        elif getattr(c, "arm", "rtn") != "rtn":
            sim = simulate(_f(hq)[None], _f(hk)[None], _f(hv)[None], c, c.arm, m=c.m, lam=c.lam, sweeps=c.sweeps,
                           isolated=c.isolated, policy=c.probe_policy)
            out = mixed_attention(qg, hk, hv, kq=sim["Kw"][0], vq=sim["Vw"][0], q_pos=qpos, seal=sim["seal"], scale=scaling)
        else:
            kq, vq = quantize_seq(c, _f(hk), _f(hv))
            out = mixed_attention(qg, hk, hv, kq=kq, vq=vq, q_pos=qpos, seal=c.seal_time(S, k.device), scale=scaling)
    elif CTL.mode == "inc":
        if li not in CTL.caches:
            CTL.caches[li] = StreamCache(CTL.codec)
        out = CTL.caches[li].step(qg, k, v, scaling)
    else:
        raise ValueError(CTL.mode)
    H, T = q.shape[0], q.shape[1]
    out = out.reshape(H, T, -1).transpose(0, 1).unsqueeze(0).to(query.dtype)
    return out, None


def _no_mask(*a, **k):
    return None


def register():
    from transformers import AttentionInterface
    AttentionInterface.register("akv", _akv_attention)
    try:
        from transformers.masking_utils import AttentionMaskInterface
        AttentionMaskInterface.register("akv", _no_mask)
    except Exception:  # older transformers: mask built by model; ignored by our function
        pass


def use_akv(model):
    register()
    try:
        model.set_attn_implementation("akv")
    except Exception:
        model.config._attn_implementation = "akv"
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            try:
                mod.config._attn_implementation = "akv"
            except Exception:
                pass
    return model


def quantize_seq(codec, k, v):
    """Dequantized K/V for every complete B-block of a sequence (tail stays FP; never sealed within the doc)."""
    if codec is None or codec.mode == "fp":
        return None, None
    T, d = k.shape[-2], k.shape[-1]
    B = codec.B
    nf = (T // B) * B
    lead = k.shape[:-2]
    if nf == 0:
        return k.clone(), v.clone()
    kb = k[..., :nf, :].reshape(*lead, nf // B, B, d)
    vb = v[..., :nf, :].reshape(*lead, nf // B, B, v.shape[-1])
    kc, ks, kz = codec.quant_k(kb)
    vc, vs, vz = codec.quant_v(vb)
    kd = codec.deq_k(kc, ks, kz).reshape(*lead, nf, d)
    vd = codec.deq_v(vc, vs, vz).reshape(*lead, nf, v.shape[-1])
    return torch.cat([kd, k[..., nf:, :]], -2), torch.cat([vd, v[..., nf:, :]], -2)


class StreamCache:
    """Incremental per-layer cache. Persistent state: packed codes + fp16 scale/zero per sealed block, bf16 FP
    residual. A dequantized mirror of sealed blocks (derived from the packed codes and checked bit-exact against
    an unpack/decode at seal) is kept as decode workspace, emulating a fused dequant kernel; it is not counted as
    persistent bytes and contains no original values. Original K/V of a sealed block are dropped at seal."""

    def __init__(self, codec):
        self.c = codec
        self.n_tok = 0  # tokens seen
        self.n_sealed = 0  # tokens in sealed blocks (prefix)
        self.fp_k = self.fp_v = self.fp_q = self.q_pos = None
        self.seal_s = 0.0
        self.mir_k = self.mir_v = None
        self.packed = []  # per block dict of tensors (persistent payload)
        self.parity_max = 0.0

    def persistent_bytes(self):
        nb = 0
        for blk in self.packed:
            nb += sum(t.numel() * t.element_size() for t in blk.values())
        if self.fp_k is not None:
            nb += self.fp_k.numel() * 2 + self.fp_v.numel() * 2  # stored bf16
        if self.fp_q is not None:
            nb += self.fp_q.numel() * 2  # AKV probe state: retained probe queries only (bf16), charged
        return nb

    def fp_tokens(self):
        return 0 if self.fp_k is None else self.fp_k.shape[-2]

    def step(self, qg, k, v, scale):
        """Process n new tokens. AKV arms: split the chunk at seal events so every block is encoded right after query
        e_b+R (probes = already-observed queries only) and before any later query reads it (exact causal order)."""
        c = self.c
        if getattr(c, "arm", "rtn") != "rtn":
            outs, i, n = [], 0, k.shape[-2]
            while i < n:
                nxt = self.n_sealed + c.B - 1 + c.R  # next seal time
                j = min(n, i + max(1, nxt - self.n_tok + 1))  # stop right after query nxt
                outs.append(self._step(qg[..., i:j, :], k[..., i:j, :], v[..., i:j, :], scale))
                i = j
            return torch.cat(outs, -2)
        return self._step(qg, k, v, scale)

    def _step(self, qg, k, v, scale):
        c = self.c
        n = k.shape[-2]
        dev = k.device
        p0 = self.n_tok
        fk = k if self.fp_k is None else torch.cat([self.fp_k, k], -2)
        fv = v if self.fp_v is None else torch.cat([self.fp_v, v], -2)
        q_pos = torch.arange(p0, p0 + n, device=dev)
        S = p0 + n
        if c.mode == "fp":
            kf, vf = fk, fv
            out = mixed_attention(qg, kf, vf, q_pos=q_pos, scale=scale)
        else:
            # temp quantized view of unsealed region (blocks that may seal inside this chunk); exact per-token semantics
            kq_u, vq_u = quantize_seq(c, _f(fk), _f(fv))
            Hkv, d, dv = k.shape[0], k.shape[-1], v.shape[-1]
            if self.n_sealed:
                kf = torch.cat([torch.zeros(Hkv, self.n_sealed, d, device=dev, dtype=kq_u.dtype), _f(fk)], -2)
                vf = torch.cat([torch.zeros(Hkv, self.n_sealed, dv, device=dev, dtype=vq_u.dtype), _f(fv)], -2)
                kq = torch.cat([self.mir_k, kq_u], -2)
                vq = torch.cat([self.mir_v, vq_u], -2)
            else:
                kf, vf, kq, vq = _f(fk), _f(fv), kq_u, vq_u
            seal = c.seal_time(S, dev)
            assert bool((seal[: self.n_sealed] < p0).all()), "sealed token visible at FP"
            out = mixed_attention(qg, kf, vf, kq=kq, vq=vq, q_pos=q_pos, seal=seal, scale=scale)
        self.n_tok = S
        self.fp_k, self.fp_v = fk, fv
        if getattr(c, "arm", "rtn") != "rtn":
            pos = torch.arange(p0, S, device=dev)
            keep = self._keep(pos)
            qn, pn = qg[..., keep, :], pos[keep]
            self.fp_q = qn if self.fp_q is None else torch.cat([self.fp_q, qn], -2)
            self.q_pos = pn if self.q_pos is None else torch.cat([self.q_pos, pn])
        if c.mode != "fp":
            self._seal(S - 1)
        return out

    def _keep(self, pos):
        """Which new query positions can ever be a probe (stride lattice when R//m divides B; else keep all)."""
        c = self.c
        if c.probe_policy == "stride":
            sd = max(1, c.R // c.m)
            if c.B % sd == 0:
                return ((pos - (c.B - 1)) % sd == 0) & (pos >= c.B)
        return torch.ones_like(pos, dtype=torch.bool)

    def _seal(self, t_last):
        c = self.c
        while True:
            st = self.n_sealed
            e = st + c.B - 1
            if e + c.R > t_last or self.fp_tokens() < c.B:
                break
            ts = time.time()
            kb = _f(self.fp_k[..., : c.B, :])
            vb = _f(self.fp_v[..., : c.B, :])
            kc, ks, kz = c.quant_k(kb)
            vc, vs, vz = c.quant_v(vb)
            if getattr(c, "arm", "rtn") != "rtn":
                s_b = e + c.R
                pos = probe_positions(c.probe_policy, st, st + c.B, s_b, s_b + 2, c.m, kb.device)
                n_ctx = s_b + 1 - st
                Kc = torch.cat([self.mir_k, _f(self.fp_k[..., :n_ctx, :])], -2) if self.n_sealed else _f(self.fp_k[..., :n_ctx, :])
                Vc = torch.cat([self.mir_v, _f(self.fp_v[..., :n_ctx, :])], -2) if self.n_sealed else _f(self.fp_v[..., :n_ctx, :])
                idx = torch.searchsorted(self.q_pos, pos)
                assert bool((self.q_pos[idx] == pos).all()), "probe query not retained"
                Qp = _f(self.fp_q[..., idx, :])
                assert int(pos.max()) <= s_b <= t_last, "probe after seal"
                res = seal_block(Qp[None], pos, Kc[None], Vc[None], st, st + c.B, c, c.arm, lam=c.lam, sweeps=c.sweeps,
                                 isolated=c.isolated)
                vc = torch.clamp(torch.round((tg_view(res["v"][0], c.group) - vz) / vs), 0, 2 ** c.bits - 1)
            blk = {"k": pack_codes(kc, c.bits), "ks": ks.half(), "kz": kz.half(),
                   "v": pack_codes(vc, c.bits), "vs": vs.half(), "vz": vz.half()}
            mk = c.deq_k(kc, ks, kz)
            mv = c.deq_v(vc, vs, vz)
            # parity: unpack(pack(codes)) decodes to the mirror exactly (codes are the payload)
            uk = unpack_codes(blk["k"], c.bits, kc.numel(), kc.shape).to(kc.dtype)
            uv = unpack_codes(blk["v"], c.bits, vc.numel(), vc.shape).to(vc.dtype)
            self.parity_max = max(self.parity_max, float((c.deq_k(uk, ks, kz) - mk).abs().max()),
                                  float((c.deq_v(uv, vs, vz) - mv).abs().max()))
            self.packed.append(blk)
            self.mir_k = mk if self.mir_k is None else torch.cat([self.mir_k, mk], -2)
            self.mir_v = mv if self.mir_v is None else torch.cat([self.mir_v, mv], -2)
            self.fp_k, self.fp_v = self.fp_k[..., c.B:, :], self.fp_v[..., c.B:, :]  # drop original sealed block
            if self.fp_q is not None:  # queries at positions <= e_b are never probes again
                kp = self.q_pos > e
                self.fp_q, self.q_pos = self.fp_q[..., kp, :], self.q_pos[kp]
            if torch.cuda.is_available() and kb.is_cuda:
                torch.cuda.synchronize()
            self.seal_s += time.time() - ts
            self.n_sealed += c.B


# ---------------------------------------------------------------------------------------------------- model load
def tiny_model(family="qwen2", seed=0, n_layers=2, hidden=64, heads=4, kv_heads=2, vocab=512):
    """Tiny random Qwen2/Llama for CPU tests (no download)."""
    torch.manual_seed(seed)
    if family == "llama":
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n_layers,
                          num_attention_heads=heads, num_key_value_heads=kv_heads, max_position_embeddings=8192)
        m = LlamaForCausalLM(cfg)
    else:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n_layers,
                          num_attention_heads=heads, num_key_value_heads=kv_heads, max_position_embeddings=8192)
        m = Qwen2ForCausalLM(cfg)
    return m.float().eval()


class ByteTok:
    """Fallback tokenizer for smoke runs (bytes modulo vocab)."""

    def __init__(self, vocab=512):
        self.vocab = vocab

    def encode(self, text, add_special_tokens=False):
        return [b % self.vocab for b in text.encode("utf-8", "ignore")]


def load(cfg, repo):
    """(model, tok, prov, device). smoke -> tiny random model on CPU fp32; else lmio.load_model bf16 on cuda."""
    if cfg.get("smoke"):
        fam = "llama" if "llama" in repo.lower() else "qwen2"
        t0 = time.time()
        m = tiny_model(fam)
        prov = {"repo": f"tiny-random-{fam}", "src": "smoke", "load_s": round(time.time() - t0, 2), "dtype": "float32"}
        print(f"QTRI_LOAD tiny-{fam} {prov['load_s']}s", flush=True)
        return use_akv(m), ByteTok(m.config.vocab_size), prov, "cpu"
    sys.path.insert(0, _shared_dir())
    import lmio
    if not torch.cuda.is_available():
        lmio.fail("no CUDA device for non-smoke run")
    if lmio.find_model(repo) is None:
        lmio.fail(f"missing asset {repo}")
    model, tok, prov = lmio.load_model(repo, dtype="bfloat16", device="cuda")
    return use_akv(model), tok, prov, "cuda"


def _shared_dir():
    for p in (os.environ.get("QTRI_SHARED", ""), os.path.join(_HERE, "..", "..", "..", "shared"),
              os.path.join(_HERE, "..", "shared"), os.path.join(_HERE, "..")):
        if p and os.path.exists(os.path.join(p, "lmio.py")):
            return os.path.abspath(p)
    return os.path.join(_HERE, "..", "..", "..", "shared")


@torch.no_grad()
def forward_hidden(model, ids, pos0=0):
    dev = next(model.parameters()).device
    x = torch.as_tensor(ids, device=dev).view(1, -1)
    pos = torch.arange(pos0, pos0 + x.shape[1], device=dev).view(1, -1)
    return model.model(input_ids=x, position_ids=pos, use_cache=False).last_hidden_state[0]


@torch.no_grad()
def logits_stats(model, h, targets=None, chunk=512):
    """Chunked vocab projection (QR-G02): returns per-position NLL of targets (if given) and argmax ids."""
    nll, am = [], []
    for c0 in range(0, h.shape[0], chunk):
        lg = model.lm_head(h[c0:c0 + chunk]).float()
        am.append(lg.argmax(-1))
        if targets is not None:
            t = targets[c0:c0 + chunk]
            lp = torch.log_softmax(lg[: t.numel()], -1)
            nll.append(-lp.gather(-1, t.view(-1, 1)).squeeze(-1))
        del lg
    return (torch.cat(nll) if nll else None), torch.cat(am)


@torch.no_grad()
def chunk_schedule(n, chunk, prefix=None):
    """Chunk sizes covering n tokens: fixed `chunk`, or (prefix tokens in `chunk` pieces, then 1-token steps)."""
    if prefix is None:
        return [min(chunk, n - c0) for c0 in range(0, n, chunk)]
    return [min(chunk, prefix - c0) for c0 in range(0, prefix, chunk)] + [1] * (n - prefix)


def run_tf(model, ids, mode, codec=None, chunk=None, schedule=None):
    """Teacher-forced pass under a cache mode. 'sim'/'ref' = one pass; 'inc' (true cache) and 'simc' (reference
    semantics, same chunking) = chunked by `schedule` (default fixed `chunk`)."""
    dev = next(model.parameters()).device
    ids_t = torch.as_tensor(ids, device=dev)
    CTL.reset(mode, codec)
    if mode in ("inc", "simc"):
        hs, c0 = [], 0
        for n in (schedule or chunk_schedule(len(ids), chunk)):
            hs.append(forward_hidden(model, ids[c0:c0 + n], pos0=c0))
            c0 += n
        h = torch.cat(hs, 0)
    else:
        h = forward_hidden(model, ids)
    nll, am = logits_stats(model, h, ids_t[1:])
    caches = CTL.caches
    enc = CTL.encode_s
    CTL.reset("ref")
    CTL.last_encode_s = enc
    return nll, am, caches


@torch.no_grad()
def generate(model, ids, n_new, codec, prefill_chunk=256):
    """Greedy generation through the true incremental cache (per-token decode)."""
    dev = next(model.parameters()).device
    CTL.reset("inc", codec)
    h = None
    for c0 in range(0, len(ids), prefill_chunk):
        h = forward_hidden(model, ids[c0:c0 + prefill_chunk], pos0=c0)
    out = []
    pos = len(ids)
    nxt = int(model.lm_head(h[-1:]).float().argmax(-1))
    for _ in range(n_new):
        out.append(nxt)
        h = forward_hidden(model, [nxt], pos0=pos)
        pos += 1
        nxt = int(model.lm_head(h[-1:]).float().argmax(-1))
    caches = CTL.caches
    CTL.reset("ref")
    return out, caches


@torch.no_grad()
def capture(model, ids):
    """One forward pass storing post-RoPE Q/K/V for all layers -> (Q [L,H,T,d], K [L,Hkv,T,d], V) fp32."""
    CTL.reset("trace")
    forward_hidden(model, ids)
    tr = CTL.traces
    L = len(tr)
    Q = torch.stack([tr[i][0] for i in range(L)]).float()
    K = torch.stack([tr[i][1] for i in range(L)]).float()
    V = torch.stack([tr[i][2] for i in range(L)]).float()
    CTL.reset("ref")
    return Q, K, V
