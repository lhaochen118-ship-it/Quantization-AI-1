"""Groupwise affine integer weight quantization: RTN, GPTQ (reimplementation), AWQ (reimplementation).
All three produce the SAME format (pack.py): q in [0,2^b), fp16 scale and integer zero per (row, group of gs inputs).
Labels: "GPTQ-reimpl" (Frantar et al. 2023, non-true-sequential, no act-order, damp 1%), "AWQ-reimpl" (Lin et al. 2024,
scale search on per-linear-group outputs + clip search; scales folded into preceding RMSNorm / up_proj so the
deployed format is unchanged; o_proj scaling skipped when GQA shapes mismatch)."""
import time
import numpy as np
import torch

from . import pack

LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def layers_of(model):
    return model.model.layers


def get_mod(root, dotted):
    m = root
    for p in dotted.split("."):
        m = getattr(m, p)
    return m


def quant_names(model):
    return [f"model.layers.{i}.{n}" for i in range(len(layers_of(model))) for n in LINEARS]


# --------------------------------------------------------------------------------------------- quantizer primitives
def find_params(w, bits, clip_ratio=None):
    """w [rows, gs] (fp32). Asymmetric min/max incl. 0 (GPTQ convention). Returns s (fp16-representable fp32), z (float int)."""
    maxq = (1 << bits) - 1
    xmin = torch.clamp(w.min(1).values, max=0)
    xmax = torch.clamp(w.max(1).values, min=0)
    if clip_ratio is not None:
        xmin, xmax = xmin * clip_ratio, xmax * clip_ratio
    same = (xmax - xmin) <= 1e-12
    xmin = torch.where(same, xmin - 1, xmin)
    xmax = torch.where(same, xmax + 1, xmax)
    s = ((xmax - xmin) / maxq).half().float()
    s = torch.clamp(s, min=6.2e-5)  # keep fp16-normal
    z = torch.clamp(torch.round(-xmin / s), 0, maxq)
    return s, z


def quantize_cols(w, s, z, bits):
    maxq = (1 << bits) - 1
    return torch.clamp(torch.round(w / s[:, None]) + z[:, None], 0, maxq)


def dequant(q, s, z, gs, dtype):
    """q [out,in] uint8, s [out,G] fp32, z [out,G] -> W [out,in] in dtype (computed in fp32 then cast)."""
    out_f, in_f = q.shape
    qf = q.float().view(out_f, in_f // gs, gs)
    w = (qf - z.float()[:, :, None]) * s.float()[:, :, None]
    return w.view(out_f, in_f).to(dtype)


class QTensor:
    __slots__ = ("q", "s", "z", "bits", "gs")

    def __init__(self, q, s, z, bits, gs):
        self.q, self.s, self.z, self.bits, self.gs = q, s, z, bits, gs

    def clone(self):
        return QTensor(self.q.clone(), self.s.clone(), self.z.clone(), self.bits, self.gs)


def rtn_tensor(W, bits, gs, clip_ratio=None):
    out_f, in_f = W.shape
    Wg = W.float().reshape(out_f * (in_f // gs), gs)
    s, z = find_params(Wg, bits, clip_ratio)
    q = quantize_cols(Wg, s, z, bits)
    G = in_f // gs
    return QTensor(q.reshape(out_f, in_f).to(torch.uint8), s.reshape(out_f, G), z.reshape(out_f, G), bits, gs)


def gptq_tensor(W, H, bits, gs, percdamp=0.01, blocksize=None):
    """GPTQ reimplementation (Frantar et al.). W [out,in] fp32, H [in,in] fp32 (sum X^T X). Groups computed on the
    fly from the error-updated weights at each group start (static group order, no act-order)."""
    W = W.float().clone()
    out_f, in_f = W.shape
    blocksize = blocksize or gs
    assert blocksize % gs == 0 or gs % blocksize == 0
    H = H.double().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    damp = percdamp * torch.mean(torch.diag(H))
    H += damp * torch.eye(in_f, device=H.device, dtype=H.dtype)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True).float()
    maxq = (1 << bits) - 1
    G = in_f // gs
    Q = torch.zeros_like(W)
    S = torch.zeros(out_f, G, device=W.device)
    Z = torch.zeros(out_f, G, device=W.device)
    for i1 in range(0, in_f, blocksize):
        i2 = min(i1 + blocksize, in_f)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % gs == 0:
                g = col // gs
                blk = torch.cat([W1[:, i:], W[:, i2:]], 1)[:, :gs]
                s, z = find_params(blk, bits)
                S[:, g], Z[:, g] = s, z
            g = col // gs
            w = W1[:, i]
            d = Hinv1[i, i]
            q = torch.clamp(torch.round(w / S[:, g]) + Z[:, g], 0, maxq)
            Q1[:, i] = q
            wq = S[:, g] * (q - Z[:, g])
            err = (w - wq) / d
            W1[:, i:] -= err[:, None] * Hinv1[i, i:][None, :]
            Err1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return QTensor(Q.to(torch.uint8), S, Z, bits, gs)


# --------------------------------------------------------------------------------------------- model-level drivers
class QModel:
    """Holds the integer state of every quantized linear and keeps module weights = dequant(state)."""

    def __init__(self, model, bits, gs, method):
        self.model, self.bits, self.gs, self.method = model, bits, gs, method
        self.t = {}  # name -> QTensor
        self.dtype = next(model.parameters()).dtype

    def set(self, name, qt):
        self.t[name] = qt
        self.refresh(name)

    def refresh(self, name):
        qt = self.t[name]
        mod = get_mod(self.model, name)
        mod.weight.data.copy_(dequant(qt.q, qt.s, qt.z, qt.gs, self.dtype))

    def refresh_all(self):
        for n in self.t:
            self.refresh(n)

    def snapshot(self):
        return {n: qt.clone() for n, qt in self.t.items()}

    def restore(self, snap):
        self.t = {n: qt.clone() for n, qt in snap.items()}
        self.refresh_all()

    def codes_sha(self):
        import hashlib
        h = hashlib.sha256()
        for n in sorted(self.t):
            qt = self.t[n]
            h.update(n.encode())
            h.update(qt.q.cpu().numpy().tobytes())
            h.update(qt.s.half().cpu().numpy().tobytes())
            h.update(qt.z.to(torch.uint8).cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    def legal(self):
        maxq = (1 << self.bits) - 1
        for qt in self.t.values():
            if int(qt.q.max()) > maxq or int(qt.z.max()) > maxq or int(qt.z.min()) < 0:
                return False
            if not torch.isfinite(qt.s).all() or (qt.s <= 0).any():
                return False
        return True

    def byte_report(self):
        """Exact bytes: actual packed serialization of every quantized tensor + stored size of all other tensors."""
        qbytes, nq = 0, 0
        for n, qt in self.t.items():
            o, i = qt.q.shape
            qbytes += pack.tensor_payload_bytes(o, i, qt.bits, qt.gs)
            nq += o * i
        qnames = set(f"{n}.weight" for n in self.t)
        other, seen = 0, set()
        for n, p in self.model.named_parameters():
            if n in qnames or p.data_ptr() in seen:
                continue
            seen.add(p.data_ptr())
            other += p.numel() * 2  # stored bf16
        return {"quant_payload_bytes": qbytes, "n_quant_weights": nq, "eff_bits_per_qweight": 8 * qbytes / max(nq, 1),
                "nonquant_bytes_bf16": other, "checkpoint_bytes": qbytes + other}

    def pack_roundtrip(self, names=None):
        """Serialize -> deserialize -> compare codes/scales/zeros exactly and byte count to the formula."""
        ok, nbytes = True, 0
        for n in (names or list(self.t)):
            qt = self.t[n]
            d = pack.pack_tensor(qt.q.cpu().numpy(), qt.s.cpu().numpy(), qt.z.cpu().numpy().astype(np.uint8), qt.bits)
            q2, s2, z2 = pack.unpack_tensor(d)
            ok &= bool(np.array_equal(q2, qt.q.cpu().numpy()))
            ok &= bool(np.array_equal(s2, qt.s.half().cpu().numpy()))
            ok &= bool(np.array_equal(z2, qt.z.cpu().numpy().astype(np.uint8)))
            o, i = qt.q.shape
            ok &= pack.serialized_nbytes(d) == pack.tensor_payload_bytes(o, i, qt.bits, qt.gs)
            nbytes += pack.serialized_nbytes(d)
        return ok, nbytes


def quantize_rtn(model, bits, gs):
    qm = QModel(model, bits, gs, "RTN")
    for n in quant_names(model):
        qm.set(n, rtn_tensor(get_mod(model, n).weight.data, bits, gs))
    return qm


def _layer_call(layer, x, kw):
    out = layer(x, **kw)
    return out[0] if isinstance(out, (tuple, list)) else out


def as_batches(calib_ids, bs):
    """Fixed-length text tensor [n,T] -> list of batch dicts (no padding)."""
    return [{"ids": calib_ids[i:i + bs], "att": None, "kind": "text"} for i in range(0, calib_ids.shape[0], bs)]


@torch.no_grad()
def capture_layer0_inputs(model, batches, bs=None):
    """Run embeddings only; capture hidden_states + kwargs entering layer 0 for every calibration batch.
    `batches`: tensor [n,T] (text) or list of dicts {ids, att (or None), kind, last (optional)}."""
    if torch.is_tensor(batches):
        batches = as_batches(batches, bs or 8)
    layer0 = layers_of(model)[0]
    store = {"x": [], "kw": []}
    dev = next(model.parameters()).device

    class _Stop(Exception):
        pass

    def pre(mod, args, kwargs):
        kwargs = dict(kwargs)
        x = args[0] if args else kwargs.pop("hidden_states")
        if args[1:]:
            raise RuntimeError("unexpected positional args to decoder layer")
        store["x"].append(x.detach())
        store["kw"].append({k: v for k, v in kwargs.items() if k not in ("cache", "past_key_value", "past_key_values")}
                           | {"use_cache": False})
        raise _Stop

    h = layer0.register_forward_pre_hook(pre, with_kwargs=True)
    try:
        for b in batches:
            try:
                att = b["att"].to(dev) if b.get("att") is not None else None
                model(input_ids=b["ids"].to(dev), attention_mask=att, use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    return store["x"], store["kw"], batches


@torch.no_grad()
def quantize_gptq(model, calib, bits, gs, bs=8, percdamp=0.01, progress=None, pair_alpha=0.0):
    """Sequential layer-by-layer GPTQ: layer l Hessians use inputs produced by already-quantized layers < l.
    calib: text tensor [n,T] or list of batch dicts. Batches of kind 'text'/'calib' add X^T X over real (unpadded)
    tokens. Batches of kind 'pairdiff' (rows ordered minus,plus,minus,plus..., field 'last') add nothing to H but
    accumulate D = sum dX^T dX of answer-position input differences; final H' = H + a*D with
    a = pair_alpha * tr(H)/tr(D) (Fair-GPTQ-style preservation control; pair_alpha=0 -> plain GPTQ)."""
    qm = QModel(model, bits, gs, "GPTQ-reimpl" if not pair_alpha else f"GPTQ+pairdiff(a={pair_alpha})")
    xs, kws, batches = capture_layer0_inputs(model, calib, bs)
    L = layers_of(model)
    groups = {"qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "o": ["self_attn.o_proj"],
              "gu": ["mlp.gate_proj", "mlp.up_proj"], "down": ["mlp.down_proj"]}
    for li, layer in enumerate(L):
        mods = {n: get_mod(layer, n) for n in LINEARS}
        Hs = {g: None for g in groups}
        Ds = {g: None for g in groups}
        cur = {"b": None}

        def mk(g):
            def hook(mod, inp, out):
                b = cur["b"]
                x = inp[0]
                if b["kind"] == "pairdiff":
                    xl = x[torch.arange(x.shape[0], device=x.device), b["last"].to(x.device)].float()
                    d = xl[1::2] - xl[0::2]
                    D = d.t() @ d
                    Ds[g] = D if Ds[g] is None else Ds[g] + D
                    return
                if b.get("att") is not None:
                    x = x[b["att"].to(x.device).bool()]
                x = x.reshape(-1, x.shape[-1]).float()
                H = x.t() @ x
                Hs[g] = H if Hs[g] is None else Hs[g] + H
            return hook
        hooks = [mods[ns[0]].register_forward_hook(mk(g)) for g, ns in groups.items()]
        for x, kw, b in zip(xs, kws, batches):
            cur["b"] = b
            _layer_call(layer, x, kw)
        for h in hooks:
            h.remove()
        for g, ns in groups.items():
            H = Hs[g]
            if pair_alpha and Ds[g] is not None:
                H = H + pair_alpha * torch.trace(H) / torch.trace(Ds[g]).clamp(min=1e-12) * Ds[g]
            Ws = [mods[n].weight.data.float() for n in ns]
            qt = gptq_tensor(torch.cat(Ws, 0), H, bits, gs, percdamp)
            r = 0
            for n, W in zip(ns, Ws):
                o = W.shape[0]
                qm.set(f"model.layers.{li}.{n}", QTensor(qt.q[r:r + o].contiguous(), qt.s[r:r + o].contiguous(),
                                                         qt.z[r:r + o].contiguous(), bits, gs))
                r += o
        del Hs, Ds
        xs = [_layer_call(layer, x, kw) for x, kw in zip(xs, kws)]
        if progress:
            progress(li + 1, len(L))
    return qm


@torch.no_grad()
def quantize_awq(model, calib_ids, bits, gs, bs=8, n_grid=20, max_shrink=0.5, n_tok_search=4096, n_tok_clip=512,
                 progress=None, seed=0):
    """AWQ reimplementation. Mutates RMSNorm / up_proj weights (scale folding) -> caller must restore originals."""
    qm = QModel(model, bits, gs, "AWQ-reimpl")
    xs, kws, _ = capture_layer0_inputs(model, calib_ids, bs)
    L = layers_of(model)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for li, layer in enumerate(L):
        feats = {}

        def mk(name):
            def hook(mod, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1])
                feats.setdefault(name, []).append(x)
            return hook
        taps = {"qkv": "self_attn.q_proj", "o": "self_attn.o_proj", "gu": "mlp.gate_proj", "down": "mlp.down_proj"}
        hooks = [get_mod(layer, n).register_forward_hook(mk(k)) for k, n in taps.items()]
        outs = [_layer_call(layer, x, kw) for x, kw in zip(xs, kws)]  # FP outputs (scaling below is function-preserving)
        for h in hooks:
            h.remove()
        X = {k: torch.cat(v, 0) for k, v in feats.items()}
        del feats

        def sub(x, n):
            if x.shape[0] <= n:
                return x.float()
            idx = torch.randperm(x.shape[0], generator=gen)[:n].to(x.device)
            return x[idx].float()

        def search_scale(names, x):
            Ws = [get_mod(layer, n).weight.data.float() for n in names]
            W = torch.cat(Ws, 0)
            xs_ = sub(x, n_tok_search)
            ref = xs_ @ W.t()
            xmean = x.float().abs().mean(0)
            best, best_s = None, torch.ones_like(xmean)
            for k in range(n_grid):
                a = k / n_grid
                s = xmean.pow(a).clamp(min=1e-4)
                s = s / (s.max() * s.min()).sqrt()
                qt = rtn_tensor(W * s[None, :], bits, gs)
                Wq = dequant(qt.q, qt.s, qt.z, gs, torch.float32) / s[None, :]
                err = ((xs_ @ Wq.t()) - ref).pow(2).mean().item()
                if best is None or err < best:
                    best, best_s = err, s
            return best_s

        dt = layer.input_layernorm.weight.dtype
        # qkv <- input_layernorm
        s = search_scale(["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], X["qkv"])
        for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            m = get_mod(layer, n)
            m.weight.data = (m.weight.data.float() * s[None, :]).to(dt)
        layer.input_layernorm.weight.data = (layer.input_layernorm.weight.data.float() / s).to(dt)
        X["qkv"] = X["qkv"] / s.to(X["qkv"].dtype)
        # o_proj <- v_proj only if shapes match (no GQA)
        v, o = layer.self_attn.v_proj, layer.self_attn.o_proj
        if v.weight.shape[0] == o.weight.shape[1]:
            s = search_scale(["self_attn.o_proj"], X["o"])
            o.weight.data = (o.weight.data.float() * s[None, :]).to(dt)
            v.weight.data = (v.weight.data.float() / s[:, None]).to(dt)
            if v.bias is not None:
                v.bias.data = (v.bias.data.float() / s).to(dt)
            X["o"] = X["o"] / s.to(X["o"].dtype)
        # gate/up <- post_attention_layernorm
        s = search_scale(["mlp.gate_proj", "mlp.up_proj"], X["gu"])
        for n in ("mlp.gate_proj", "mlp.up_proj"):
            m = get_mod(layer, n)
            m.weight.data = (m.weight.data.float() * s[None, :]).to(dt)
        layer.post_attention_layernorm.weight.data = (layer.post_attention_layernorm.weight.data.float() / s).to(dt)
        X["gu"] = X["gu"] / s.to(X["gu"].dtype)
        # down <- up_proj rows
        s = search_scale(["mlp.down_proj"], X["down"])
        d, u = layer.mlp.down_proj, layer.mlp.up_proj
        d.weight.data = (d.weight.data.float() * s[None, :]).to(dt)
        u.weight.data = (u.weight.data.float() / s[:, None]).to(dt)
        X["down"] = X["down"] / s.to(X["down"].dtype)
        # clip search (skip q/k as in AWQ) + final RTN quantization
        inp_of = {"self_attn.q_proj": "qkv", "self_attn.k_proj": "qkv", "self_attn.v_proj": "qkv", "self_attn.o_proj": "o",
                  "mlp.gate_proj": "gu", "mlp.up_proj": "gu", "mlp.down_proj": "down"}
        for n in LINEARS:
            W = get_mod(layer, n).weight.data.float()
            if n in ("self_attn.q_proj", "self_attn.k_proj"):
                qm.set(f"model.layers.{li}.{n}", rtn_tensor(W, bits, gs))
                continue
            x = sub(X[inp_of[n]], n_tok_clip)
            out_f, in_f = W.shape
            G = in_f // gs
            xg = x.view(-1, G, gs)
            Wg = W.view(out_f, G, gs)
            best_err = torch.full((out_f, G), float("inf"), device=W.device)
            best_r = torch.ones(out_f, G, device=W.device)
            for k in range(int(max_shrink * n_grid)):
                r = 1 - k / n_grid
                qt = rtn_tensor(W, bits, gs, clip_ratio=r)
                Wq = dequant(qt.q, qt.s, qt.z, gs, torch.float32).view(out_f, G, gs)
                err = torch.einsum("ogk,ngk->ogn", Wg - Wq, xg).pow(2).mean(-1)
                upd = err < best_err
                best_err = torch.where(upd, err, best_err)
                best_r = torch.where(upd, torch.full_like(best_r, r), best_r)
            mx = Wg.amax(-1, keepdim=True).clamp(min=0) * best_r[..., None]
            mn = Wg.amin(-1, keepdim=True).clamp(max=0) * best_r[..., None]
            Wc = torch.maximum(torch.minimum(Wg, mx), mn).view(out_f, in_f)
            qm.set(f"model.layers.{li}.{n}", rtn_tensor(Wc, bits, gs))
        del X
        xs = outs
        if progress:
            progress(li + 1, len(L))
    return qm


def save_fp_state(model):
    """Clone every tensor a quantizer may change (linear weights, norms, biases) for exact restoration."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if "layers." in n}


def restore_fp_state(model, st):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in st.items():
            params[n].data.copy_(v)


def quantize(method, model, calib_ids, bits, gs, bs=8, progress=None, **kw):
    t0 = time.time()
    if method == "rtn":
        qm = quantize_rtn(model, bits, gs)
    elif method == "gptq":
        qm = quantize_gptq(model, calib_ids, bits, gs, bs=bs, progress=progress, **kw)
    elif method == "awq":
        qm = quantize_awq(model, calib_ids, bits, gs, bs=bs, progress=progress)
    else:
        raise ValueError(method)
    qm.quant_s = round(time.time() - t0, 2)
    return qm
