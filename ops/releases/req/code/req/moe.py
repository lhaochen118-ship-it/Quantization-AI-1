"""Runtime-inspected MoE adapter: one REQ forward used by every arm (teacher, quantized student, corrected router).

Module/class names are NOT assumed: decoder layers are found as the longest nn.ModuleList whose items own a child
with both `gate` and `experts` attributes. Expert weights are read either from fused 3-D parameters
(gate_up_proj [E,2I,H] or transposed) or from a ModuleList of MLPs (gate_proj/up_proj/down_proj), and are exposed as
out-by-in views Wgu [E,2I,H], Wd [E,H,I]. The REQ block mimics the native op order (softmax fp32 -> top-k ->
optional renorm -> per-expert index_add, + gated shared expert) so native parity is checkable (R02)."""
import math
import time
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import quant as Q


class StopForward(Exception):
    pass


def tiny_model(family, seed=0, dtype=torch.float32):
    """Random tiny OLMoE / Qwen2-MoE model for tests and smoke runs (no download)."""
    from transformers import AutoModelForCausalLM
    torch.manual_seed(seed)
    if family == "O":
        from transformers import OlmoeConfig
        cfg = OlmoeConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=4, num_experts=8, num_experts_per_tok=2, vocab_size=512,
                          max_position_embeddings=512, eos_token_id=2, pad_token_id=1, bos_token_id=0)
    else:
        from transformers import Qwen2MoeConfig
        cfg = Qwen2MoeConfig(hidden_size=64, intermediate_size=128, moe_intermediate_size=128,
                             shared_expert_intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=4, num_experts=8, num_experts_per_tok=2, vocab_size=512,
                             max_position_embeddings=512, eos_token_id=2, pad_token_id=1, bos_token_id=0)
    m = AutoModelForCausalLM.from_config(cfg).to(dtype).eval()
    with torch.no_grad():  # random init leaves some params at zero (router) -> give routing structure
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.08)
    return m


def _decoder_layers(model):
    best = None
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            if any(_find_moe(l) is not None for l in mod):
                if best is None or len(mod) > len(best):
                    best = mod
    if best is None:
        raise RuntimeError("no MoE decoder layers found")
    return best


def _find_moe(layer):
    for cname, c in layer.named_children():
        if hasattr(c, "gate") and hasattr(c, "experts"):
            return cname, c
    return None


class MoELayer:
    def __init__(self, idx, layer, cname, block, cfg):
        self.idx, self.layer, self.cname, self.orig = idx, layer, cname, block
        self.gate = block.gate
        self.Wr = self.gate.weight  # [E,H]
        self.br = getattr(self.gate, "bias", None)
        self.E = int(self.Wr.shape[0]); self.H = int(self.Wr.shape[1])
        self.k = int(getattr(self.gate, "top_k", None) or cfg.num_experts_per_tok)
        self.norm = bool(getattr(self.gate, "norm_topk_prob", getattr(cfg, "norm_topk_prob", False)))
        ex = block.experts
        if hasattr(ex, "gate_up_proj"):
            gu, dn = ex.gate_up_proj, ex.down_proj
            if gu.shape[1] == self.H and gu.shape[2] != self.H:  # [E,H,2I] stored in-by-out
                gu = gu.transpose(1, 2); dn = dn.transpose(1, 2)
            self.layout = "fused"
            self.Wgu, self.Wd = gu, dn
            self.act = ex.act_fn
        else:  # ModuleList of MLPs: stack once and re-point module weights at the stacked views (no duplicate)
            self.layout = "list"
            with torch.no_grad():
                gu = torch.stack([torch.cat([e.gate_proj.weight, e.up_proj.weight], 0) for e in ex])
                dn = torch.stack([e.down_proj.weight for e in ex])
                I = gu.shape[1] // 2
                for i, e in enumerate(ex):
                    e.gate_proj.weight.data = gu[i, :I]; e.up_proj.weight.data = gu[i, I:]
                    e.down_proj.weight.data = dn[i]
            self.Wgu, self.Wd = gu, dn
            self.act = ex[0].act_fn
        self.I = int(self.Wgu.shape[1] // 2)
        assert self.Wgu.shape == (self.E, 2 * self.I, self.H), self.Wgu.shape
        assert self.Wd.shape == (self.E, self.H, self.I), self.Wd.shape
        self.shared = getattr(block, "shared_expert", None)
        self.shared_gate = getattr(block, "shared_expert_gate", None)
        self.Wgu_q = self.Wd_q = None
        self.returns_tuple = False

    def weights(self, quant):
        if quant:
            if self.Wgu_q is None:
                raise RuntimeError("student requested before quantization")
            return self.Wgu_q, self.Wd_q
        return self.Wgu, self.Wd

    def route(self, x, W=None):
        logits = F.linear(x, self.Wr if W is None else W, self.br)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        topv, topi = torch.topk(probs, self.k, dim=-1)
        if self.norm:
            topv = topv / topv.sum(-1, keepdim=True)
        return logits, topv.to(logits.dtype), topi, probs

    def shared_out(self, x):
        if self.shared is None:
            return None
        s = self.shared(x)
        if self.shared_gate is not None:
            s = torch.sigmoid(self.shared_gate(x)) * s
        return s

    def expert_fwd(self, x, topi, w, quant, hess=None):
        Wgu, Wd = self.weights(quant)
        out = torch.zeros_like(x)
        mask = F.one_hot(topi, num_classes=self.E).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit[:, 0].tolist():
            pos, tok = torch.where(mask[e])
            cur = x[tok]
            g, u = F.linear(cur, Wgu[e]).chunk(2, dim=-1)
            h = self.act(g) * u
            o = F.linear(h, Wd[e]) * w[tok, pos, None]
            out.index_add_(0, tok, o.to(out.dtype))
            if hess is not None:
                cf = cur.float(); hf = h.float()
                hess[0][e].addmm_(cf.t(), cf); hess[1][e].addmm_(hf.t(), hf); hess[2][e] += len(tok)
        return out

    def expert_outputs(self, x, idx, quant, chunk=4096):
        """Unweighted outputs of experts idx [T,m] at x [T,H] -> [T,m,H] (no per-token loop)."""
        Wgu, Wd = self.weights(quant)
        T, m = idx.shape
        V = torch.zeros(T, m, self.H, dtype=x.dtype, device=x.device)
        for e in torch.unique(idx).tolist():
            tok, slot = torch.where(idx == e)
            for s in range(0, len(tok), chunk * 4):
                t, sl = tok[s:s + chunk * 4], slot[s:s + chunk * 4]
                g, u = F.linear(x[t], Wgu[e]).chunk(2, dim=-1)
                V[t, sl] = F.linear(self.act(g) * u, Wd[e]).to(V.dtype)
        return V


class REQBlock(nn.Module):
    def __init__(self, L, ctx):
        super().__init__()
        self.L = L
        self.ctx = ctx
        self.orig = L.orig

    def forward(self, hidden_states, *args, **kwargs):
        ctx, L = self.ctx, self.L
        if ctx.mode == "native":
            return self.orig(hidden_states, *args, **kwargs)
        shp = hidden_states.shape
        x = hidden_states.reshape(-1, shp[-1])
        student = ctx.mode == "student"
        W = ctx.router_w.get(L.idx) if student else None
        if callable(W):
            W = W()
        logits, w, topi, _ = L.route(x, W)
        hess = ctx.hess.get(L.idx) if ctx.hess is not None else None
        routed = L.expert_fwd(x, topi, w, quant=student, hess=hess)
        sh = L.shared_out(x)
        out = routed + sh if sh is not None else routed
        if L.idx in ctx.capture:
            c = ctx.capture[L.idx]
            c.setdefault("h", []).append(x.detach())
            c.setdefault("y", []).append(routed.detach())
            c.setdefault("sh", []).append(sh.detach() if sh is not None else None)
            c.setdefault("logits", []).append(logits.detach().float())
            c.setdefault("topi", []).append(topi.detach())
        if ctx.count_load:
            ctx.load.setdefault(L.idx, torch.zeros(L.E, dtype=torch.long, device=x.device))
            ctx.load[L.idx] += torch.bincount(topi.reshape(-1), minlength=L.E)
            ctx.routes_k.setdefault(L.idx, []).append(int((topi.shape[-1])))
        if ctx.stop_after is not None and L.idx >= ctx.stop_after:
            raise StopForward()
        out = out.reshape(shp)
        if L.returns_tuple:
            return out, logits
        return out


class Ctx:
    def __init__(self, model, layers):
        self.model = model
        self.layers = layers
        self.mode = "teacher"
        self.router_w = {}
        self.capture = {}
        self.hess = None
        self.stop_after = None
        self.count_load = False
        self.load = {}
        self.routes_k = {}

    @property
    def device(self):
        return self.layers[0].Wr.device

    def clear(self):
        self.capture = {}; self.stop_after = None; self.load = {}; self.routes_k = {}


def expected_moe_count(cfg):
    n = cfg.num_hidden_layers
    step = getattr(cfg, "decoder_sparse_step", 1) or 1
    only = set(getattr(cfg, "mlp_only_layers", []) or [])
    return sum(1 for i in range(n) if i not in only and (i + 1) % step == 0)


def install(model):
    cfg = model.config
    dl = _decoder_layers(model)
    layers = []
    for i, layer in enumerate(dl):
        f = _find_moe(layer)
        if f is None:
            continue
        cname, block = f
        layers.append(MoELayer(len(layers), layer, cname, block, cfg))
    exp = expected_moe_count(cfg)
    assert len(layers) == exp, f"found {len(layers)} MoE blocks, expected {exp}"
    ctx = Ctx(model, layers)
    for L in layers:
        with torch.no_grad():
            dummy = torch.zeros(1, 2, L.H, dtype=L.Wr.dtype, device=L.Wr.device)
            r = L.orig(dummy)
        L.returns_tuple = isinstance(r, tuple)
        setattr(L.layer, L.cname, REQBlock(L, ctx))
    ctx.info = {"n_moe": len(layers), "E": layers[0].E, "k": layers[0].k, "norm_topk_prob": layers[0].norm,
                "layout": layers[0].layout, "H": layers[0].H, "I": layers[0].I,
                "shared_expert": layers[0].shared is not None, "block_class": type(layers[0].orig).__name__,
                "router_class": type(layers[0].gate).__name__, "experts_class": type(layers[0].orig.experts).__name__,
                "returns_tuple": layers[0].returns_tuple}
    return ctx


# ---------------------------------------------------------------- forward helpers
def _base(model):
    return model.get_decoder() if hasattr(model, "get_decoder") else model.model


@torch.no_grad()
def run(ctx, ids, mode, bs=8, stop_after=None, capture=(), return_hidden=False):
    """Forward docs ids [N,S] in batches; returns (captures dict layer->key->Tensor, final hidden [N,S,H] or None)."""
    model = ctx.model
    ctx.mode = mode
    ctx.capture = {l: {} for l in capture}
    ctx.stop_after = stop_after
    hs = []
    dev = ctx.device
    for s in range(0, ids.shape[0], bs):
        x = ids[s:s + bs].to(dev)
        try:
            o = _base(model)(input_ids=x, use_cache=False)
            if return_hidden:
                hs.append(o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0])
        except StopForward:
            pass
    ctx.stop_after = None
    caps = {}
    for l, c in ctx.capture.items():
        caps[l] = {k: (torch.cat(v, 0) if v and v[0] is not None else None) for k, v in c.items()}
    ctx.capture = {}
    return caps, (torch.cat(hs, 0) if return_hidden else None)


@torch.no_grad()
def token_logprobs(model, hidden, ids, chunk=2048, teacher_hidden=None):
    """Per-token NLL of next token, top-1 correctness, and KL(teacher||student) if teacher_hidden given.
    Vocab logits are computed in token chunks (QR-G02). Returns tensors [N, S-1] (float32, CPU)."""
    head = model.get_output_embeddings()
    N, S, H = hidden.shape
    h = hidden[:, :-1].reshape(-1, H)
    th = teacher_hidden[:, :-1].reshape(-1, H) if teacher_hidden is not None else None
    tgt = ids[:, 1:].reshape(-1).to(hidden.device)
    nll = torch.empty(h.shape[0]); acc = torch.empty(h.shape[0]); kl = torch.empty(h.shape[0])
    for s in range(0, h.shape[0], chunk):
        e = min(h.shape[0], s + chunk)
        lp = torch.log_softmax(head(h[s:e]).float(), -1)
        nll[s:e] = -lp.gather(1, tgt[s:e, None]).squeeze(1).cpu()
        acc[s:e] = (lp.argmax(-1) == tgt[s:e]).float().cpu()
        if th is not None:
            tlp = torch.log_softmax(head(th[s:e]).float(), -1)
            kl[s:e] = (tlp.exp() * (tlp - lp)).sum(-1).cpu()
        else:
            kl[s:e] = 0
    return nll.view(N, S - 1), acc.view(N, S - 1), kl.view(N, S - 1)


@torch.no_grad()
def greedy_generate(ctx, prefix, n_new, mode, bs=16):
    """Own greedy loop with KV cache (no HF generate dependency)."""
    model = ctx.model
    ctx.mode = mode
    outs = []
    for s in range(0, prefix.shape[0], bs):
        x = prefix[s:s + bs].to(ctx.device)
        o = model(input_ids=x, use_cache=True)
        past = o.past_key_values
        nxt = o.logits[:, -1].argmax(-1, keepdim=True)
        seq = [x, nxt]
        for _ in range(n_new - 1):
            o = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1].argmax(-1, keepdim=True)
            seq.append(nxt)
        outs.append(torch.cat(seq, 1).cpu())
    return torch.cat(outs, 0)


# ---------------------------------------------------------------- quantization of all routed experts
def pack_torch(codes, bits):
    """Fast exact little-endian bitstream packing on device (equals quant.pack). Returns uint8 tensor."""
    c = codes.reshape(-1).to(torch.int64)
    pad = (-c.numel()) % 8
    if pad:
        c = torch.cat([c, torch.zeros(pad, dtype=torch.int64, device=c.device)])
    c = c.view(-1, 8)
    sh = torch.arange(8, device=c.device, dtype=torch.int64) * bits
    v = (c << sh).sum(-1)
    by = torch.stack([(v >> (8 * i)) & 255 for i in range(bits)], -1).to(torch.uint8).reshape(-1)
    nbytes = math.ceil(codes.numel() * bits / 8)
    return by[:nbytes]


def quantize_experts(ctx, *a, **kw):
    """Deterministic kernels only while building codes (checksum reproducibility); default kernels elsewhere."""
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        return _quantize_experts(ctx, *a, **kw)
    finally:
        torch.use_deterministic_algorithms(prev)


@torch.no_grad()
def _quantize_experts(ctx, cal_ids, method="gptq", bits=3, group=128, bs=8, hess_budget_gb=20.0, log=print):
    """Quantize every routed expert (RTN or GPTQ with FP-input Hessians from calibration docs only).
    Shared experts / attention / router / embeddings stay native precision. Returns report dict."""
    import hashlib
    t0 = time.time()
    Ls = ctx.layers
    per_layer = Ls[0].E * (Ls[0].H ** 2 + Ls[0].I ** 2) * 4 / 2 ** 30
    grp = max(1, int(hess_budget_gb // max(per_layer, 1e-9))) if method == "gptq" else len(Ls)
    digest = hashlib.sha256()
    layer_digest = {}
    n_w = n_g = 0
    tok_counts = {}
    for g0 in range(0, len(Ls), grp):
        chunk = Ls[g0:g0 + grp]
        if method == "gptq":
            dev = ctx.device
            ctx.hess = {L.idx: (torch.zeros(L.E, L.H, L.H, device=dev), torch.zeros(L.E, L.I, L.I, device=dev),
                                torch.zeros(L.E, device=dev)) for L in chunk}
            run(ctx, cal_ids, "teacher", bs=bs, stop_after=chunk[-1].idx)
            hs = ctx.hess
            ctx.hess = None
        for L in chunk:
            outs = []
            for which, W in (("gu", L.Wgu), ("d", L.Wd)):
                if method == "gptq":
                    H = hs[L.idx][0] if which == "gu" else hs[L.idx][1]
                    res = Q.gptq(W, H, bits, group)
                else:
                    res = Q.rtn(W, bits, group)
                codes, sc, zr, deq = res
                h = hashlib.sha256()
                h.update(pack_torch(codes, bits).cpu().numpy().tobytes())
                h.update(sc.cpu().numpy().tobytes()); h.update(zr.cpu().numpy().tobytes())
                layer_digest[f"{L.idx}.{which}"] = h.hexdigest()[:16]
                digest.update(h.digest())
                n_w += codes.numel(); n_g += sc.numel()
                outs.append(deq.to(W.dtype).contiguous())
                del codes, sc, zr, res
            L.Wgu_q, L.Wd_q = outs
            if method == "gptq":
                tok_counts[L.idx] = hs[L.idx][2].tolist()
        if method == "gptq":
            del hs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        log(f"QTRI_PROGRESS quantize {min(len(Ls), g0 + grp)}/{len(Ls)} {time.time() - t0:.0f}")
    return {"method": method, "bits": bits, "group": group, "code_sha256": digest.hexdigest(), "layer_sha": layer_digest,
            "n_expert_weights": n_w, "n_groups": n_g, "expert_packed_bytes": Q.packed_bytes(n_w, n_g, bits),
            "quant_s": round(time.time() - t0, 1), "hessian": "fp-input (teacher prefix), calibration split only",
            "min_tokens_per_expert": (min(min(v) for v in tok_counts.values()) if tok_counts else None)}


def byte_accounting(ctx, qrep):
    """Total-model bytes: quantized routed experts packed + everything else at native dtype."""
    model = ctx.model
    expert_ids = set()
    for L in ctx.layers:
        expert_ids.add(id(L.Wgu)); expert_ids.add(id(L.Wd))
        if L.layout == "fused":
            expert_ids.add(id(L.orig.experts.gate_up_proj)); expert_ids.add(id(L.orig.experts.down_proj))
    other = 0; n_exp_native = 0
    seen = set()
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if ".experts." in n or id(p) in expert_ids:
            n_exp_native += p.numel() * p.element_size()
            continue
        other += p.numel() * p.element_size()
    total_q = other + qrep["expert_packed_bytes"]
    return {"non_expert_bytes": other, "expert_native_bytes": n_exp_native, "expert_packed_bytes": qrep["expert_packed_bytes"],
            "total_quant_bytes": total_q, "total_native_bytes": other + n_exp_native,
            "compression": round((other + n_exp_native) / total_q, 4)}
