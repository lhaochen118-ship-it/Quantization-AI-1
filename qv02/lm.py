"""Shared LM harness: asset discovery, data, perplexity, RTN/GPTQ quantizers, physical packing.

All quantizers store scales as fp16 and quantize *with the fp16-rounded scale*, so the dequantized
weight is bit-identical before and after serialization (TC-Z03-04 parity).
"""
import glob, json, os, random, time

import torch
import torch.nn as nn

HF_CACHE_ROOT = os.environ.get("QV02_HF_ROOT", "/tmp/qv02_assets")
ASSET_ROOTS = ["/kaggle/input", os.environ.get("QV02_ASSETS", "/nonexistent"), HF_CACHE_ROOT]
DATA_REPOS = {"wikitext-2-raw-v1/": "Salesforce/wikitext", "en/c4-": "allenai/c4"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OFFLINE = os.environ.get("QV02_OFFLINE") == "1"   # RTX competition-grant kernels have no internet


# ---------------------------------------------------------------- assets
def _record(repo, rev, kind, files):
    os.makedirs(HF_CACHE_ROOT, exist_ok=True)
    mp = os.path.join(HF_CACHE_ROOT, "qtri_assets_manifest.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {}
    ent = man.setdefault(repo, {"kind": kind, "revision": rev, "files": {}, "source": "huggingface (downloaded in-kernel)"})
    ent["files"].update(files)
    json.dump(man, open(mp, "w"), indent=1)


def hf_model(name):
    """Download a public model (e.g. 'Qwen__Qwen2.5-0.5B' -> Qwen/Qwen2.5-0.5B) at its current main revision."""
    from huggingface_hub import snapshot_download, HfApi
    repo = name.replace("__", "/", 1)
    rev = HfApi().model_info(repo).sha
    d = os.path.join(HF_CACHE_ROOT, "m", name)
    snapshot_download(repo, revision=rev, local_dir=d, max_workers=8,
                      allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py", "*.safetensors"])
    open(os.path.join(d, "REVISION"), "w").write(rev)
    _record(repo, rev, "model", {})
    return d


def hf_data(rel):
    import gzip, shutil
    from huggingface_hub import hf_hub_download, HfApi
    repo = next(r for k, r in DATA_REPOS.items() if rel.startswith(k))
    rev = HfApi().dataset_info(repo).sha
    d = os.path.join(HF_CACHE_ROOT, "d", repo.replace("/", "__"))
    if repo == "allenai/c4":
        p = hf_hub_download(repo, rel + ".gz", repo_type="dataset", revision=rev, local_dir=d)
        q = p[:-3]
        with gzip.open(p, "rb") as fi, open(q, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 24)
        os.remove(p)
        p = q
    else:
        p = hf_hub_download(repo, rel, repo_type="dataset", revision=rev, local_dir=d)
    _record(repo, rev, "data", {rel: None})
    return p


def find_dir(name, must_contain="config.json", download=True):
    """Find a staged asset dir like 'Qwen__Qwen2.5-0.5B' under kernel-source mounts; else download from HF."""
    try:
        return _find_dir(name, must_contain)
    except FileNotFoundError:
        if not download or OFFLINE:
            raise
        return hf_model(name)


def _find_dir(name, must_contain="config.json"):
    for root in ASSET_ROOTS:
        for depth in range(1, 6):
            for p in glob.glob(os.path.join(root, *(["*"] * depth))):
                if os.path.basename(p) == name and os.path.isdir(p) and (
                        must_contain is None or os.path.exists(os.path.join(p, must_contain))):
                    return p
    raise FileNotFoundError(name)


def find_file(rel, download=True):
    for root in ASSET_ROOTS:
        for depth in range(1, 6):
            for p in glob.glob(os.path.join(root, *(["*"] * depth), rel)):
                return p
    if download and not OFFLINE:
        return hf_data(rel)
    raise FileNotFoundError(rel)


def asset_manifests():
    out = {}
    for root in ASSET_ROOTS:
        for p in glob.glob(os.path.join(root, "**", "qtri_assets_manifest.json"), recursive=True):
            try:
                out[p] = json.load(open(p))
            except Exception as e:  # noqa: BLE001
                out[p] = {"err": repr(e)}
    return out


# ---------------------------------------------------------------- determinism
def set_deterministic(seed=0):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_model(path, dtype=torch.float32, device=DEVICE):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype, attn_implementation="eager")
    model.to(device).eval()
    model.config.use_cache = False
    return model, tok


# ---------------------------------------------------------------- data
def wikitext_tokens(tok, split="test"):
    import pandas as pd
    p = find_file(f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
    text = "\n\n".join(pd.read_parquet(p)["text"].tolist())
    return tok(text, return_tensors="pt").input_ids[0], p


def _c4_docs(fname):
    p = find_file(f"en/{fname}")
    with open(p) as f:
        return [json.loads(l)["text"] for l in f], p


def c4_calibration(tok, n=128, seqlen=2048, seed=0):
    docs, p = _c4_docs("c4-train.00000-of-01024.json")
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        d = docs[rng.randrange(len(docs))]
        ids = tok(d, return_tensors="pt").input_ids[0]
        if ids.numel() <= seqlen:
            continue
        s = rng.randrange(ids.numel() - seqlen)
        out.append(ids[s:s + seqlen])
    return torch.stack(out), p


def c4_val_docs():
    try:
        return _c4_docs("c4-validation.00000-of-00008.json")
    except FileNotFoundError:   # offline asset kernels stage shard 00001 (qtri-asset-data); the path is recorded
        return _c4_docs("c4-validation.00001-of-00008.json")


def c4_val_tokens(tok, nwin=128, seqlen=2048):
    docs, p = c4_val_docs()
    ids, need = [], nwin * seqlen
    for d in docs:
        ids.extend(tok(d).input_ids)
        if len(ids) >= need:
            break
    return torch.tensor(ids[:need]), p


@torch.no_grad()
def perplexity(model, ids, seqlen=2048, device=DEVICE, max_windows=None, return_nll=False):
    n = ids.numel() // seqlen
    if max_windows:
        n = min(n, max_windows)
    nlls = []
    for i in range(n):
        x = ids[i * seqlen:(i + 1) * seqlen].unsqueeze(0).to(device)
        logits = model(x).logits.float()
        loss = nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="none")
        nlls.append(loss.double().cpu())
    allnll = torch.cat(nlls)
    ppl = float(torch.exp(allnll.mean()))
    return (ppl, allnll) if return_nll else ppl


# ---------------------------------------------------------------- quantization primitives
def group_params(w, bits):
    """Asymmetric min-max per row over a group. w: [out, g]. Returns fp16-rounded scale (as fp32) and int zero."""
    maxq = 2 ** bits - 1
    wmin = torch.clamp(w.min(dim=1).values, max=0)
    wmax = torch.clamp(w.max(dim=1).values, min=0)
    both0 = (wmin == 0) & (wmax == 0)
    wmin[both0], wmax[both0] = -1, 1
    scale = ((wmax - wmin) / maxq).half().float()
    scale[scale == 0] = 2 ** -14
    zero = torch.clamp(torch.round(-wmin / scale), 0, maxq)
    return scale, zero


def quant_codes(w, scale, zero, bits):
    return torch.clamp(torch.round(w / scale.unsqueeze(1)) + zero.unsqueeze(1), 0, 2 ** bits - 1)


def dequant(q, scale, zero):
    return scale.unsqueeze(1) * (q - zero.unsqueeze(1))


def rtn(W, bits, group):
    W = W.float()
    out, n = W.shape
    Q = torch.empty_like(W)
    S = torch.empty(out, n // group, device=W.device)
    Z = torch.empty_like(S)
    for g in range(n // group):
        w = W[:, g * group:(g + 1) * group]
        s, z = group_params(w, bits)
        Q[:, g * group:(g + 1) * group] = quant_codes(w, s, z, bits)
        S[:, g], Z[:, g] = s, z
    return Q, S, Z


def gptq(W, H, bits, group, damp=0.01, blocksize=128):
    """GPTQ (Frantar et al. 2022), no act-order, groups computed on the error-updated weights."""
    W = W.clone().float()
    H = H.clone().float()
    out, n = W.shape
    assert n % group == 0 and blocksize % group == 0
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    S = torch.empty(out, n // group, device=W.device)
    Z = torch.empty_like(S)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                s, z = group_params(W1[:, i:i + group], bits)
                S[:, col // group], Z[:, col // group] = s, z
            w = W1[:, i]
            q = quant_codes(w.unsqueeze(1), s, z, bits).squeeze(1)
            Q[:, col] = q
            wq = s * (q - z)
            err = (w - wq) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, S, Z


def dequant_groups(Q, S, Z, group):
    Se = S.repeat_interleave(group, dim=1)
    Ze = Z.repeat_interleave(group, dim=1)
    return Se * (Q - Ze)


# ---------------------------------------------------------------- packing (physical bytes)
def pack_nibbles(q):
    q = q.to(torch.uint8).flatten()
    if q.numel() % 2:
        q = torch.cat([q, q.new_zeros(1)])
    return (q[0::2] | (q[1::2] << 4)).contiguous()


def unpack_nibbles(p, numel):
    lo, hi = p & 0xF, p >> 4
    return torch.stack([lo, hi], 1).flatten()[:numel]


def pack_bits(q, bits):
    """Generic little-endian bit packing of integer codes (bits<=8) into uint8."""
    q = q.to(torch.int64).flatten().cpu()
    n = q.numel()
    nbytes = (n * bits + 7) // 8
    bitpos = torch.arange(n) * bits
    out = torch.zeros(nbytes + 2, dtype=torch.int64)
    for b in range(bits):
        bit = (q >> b) & 1
        pos = bitpos + b
        out.index_add_(0, pos // 8, bit << (pos % 8))
    return out[:nbytes].to(torch.uint8)


def unpack_bits(p, bits, n):
    p = p.to(torch.int64).cpu()
    bitpos = torch.arange(n) * bits
    q = torch.zeros(n, dtype=torch.int64)
    for b in range(bits):
        pos = bitpos + b
        q |= ((p[pos // 8] >> (pos % 8)) & 1) << b
    return q


def pack_layer(Q, S, Z, bits):
    return {"codes": pack_bits(Q, bits), "scales": S.half().cpu().contiguous(),
            "zeros": pack_bits(Z, bits), "shape": torch.tensor(list(Q.shape), dtype=torch.int32)}


def unpack_layer(d, bits, group):
    out, n = d["shape"].tolist()
    Q = unpack_bits(d["codes"], bits, out * n).view(out, n).float()
    S = d["scales"].float()
    Z = unpack_bits(d["zeros"], bits, S.numel()).view_as(S).float()
    return dequant_groups(Q, S, Z, group)


# ---------------------------------------------------------------- sequential layer-wise quantization
LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def _get(mod, path):
    for p in path.split("."):
        mod = getattr(mod, p)
    return mod


class _Stop(Exception):
    pass


@torch.no_grad()
def capture_layer0_inputs(model, calib, device=DEVICE):
    layers = model.model.layers
    store = {"inps": [], "kw": None}
    orig = layers[0]

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            if hasattr(m, "attention_type"):
                self.attention_type = m.attention_type

        def forward(self, *args, **kw):
            hs = args[0] if args else kw.pop("hidden_states")
            store["inps"].append(hs.detach())
            store["kw"] = kw
            raise _Stop

    layers[0] = Catcher(orig)
    for x in calib:
        try:
            model(x.unsqueeze(0).to(device))
        except _Stop:
            pass
    layers[0] = orig
    kw = {k: v for k, v in store["kw"].items() if k not in ("past_key_value", "past_key_values")}
    kw["use_cache"] = False
    return store["inps"], kw


def _layer_out(layer, x, kw):
    o = layer(x, **kw)
    return o[0] if isinstance(o, (tuple, list)) else o


@torch.no_grad()
def quantize_model(model, calib, method, bits, group, device=DEVICE, log=print, linears=LINEARS, weight_hook=None):
    """Sequential (GPTQ-style) quantization. method in {'rtn','gptq'}.
    Returns {layer_name: (Q,S,Z)} and per-linear calibration-output errors (rel. Frobenius) for RTN vs chosen.
    Model weights are replaced in place by dequantized weights. weight_hook(name, W, H) may transform W first."""
    inps, kw = capture_layer0_inputs(model, calib, device)
    packed, errs = {}, {}
    for li, layer in enumerate(model.model.layers):
        Hs, hooks = {}, []
        for name in linears:
            lin = _get(layer, name)
            Hs[name] = [torch.zeros(lin.in_features, lin.in_features, device=device), 0]

            def mk(nm):
                def h(m, inp, out):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                    acc = Hs[nm]
                    t = x.shape[0]
                    acc[0] *= acc[1] / (acc[1] + t)
                    acc[1] += t
                    x = x * (2 / acc[1]) ** 0.5
                    acc[0] += x.t() @ x
                return h
            hooks.append(lin.register_forward_hook(mk(name)))
        for x in inps:
            _layer_out(layer, x, kw)
        for h in hooks:
            h.remove()
        for name in linears:
            lin = _get(layer, name)
            W = lin.weight.data.float()
            H = Hs[name][0]
            if weight_hook is not None:
                W = weight_hook(f"{li}.{name}", W, H)
            if method == "gptq":
                Q, S, Z = gptq(W, H, bits, group)
            else:
                Q, S, Z = rtn(W, bits, group)
            Wq = dequant_groups(Q, S, Z, group)
            Qr, Sr, Zr = rtn(W, bits, group)
            Wr = dequant_groups(Qr, Sr, Zr, group)
            # proxy error tr((W-Wq) H (W-Wq)^T) relative to tr(W H W^T)
            def perr(Wx):
                D = W - Wx
                return float(torch.sum((D @ H) * D) / torch.sum((W @ H) * W))
            errs[f"{li}.{name}"] = {"rtn": perr(Wr), method: perr(Wq)}
            lin.weight.data = Wq.to(lin.weight.dtype)
            packed[f"{li}.{name}"] = (Q.to(torch.uint8).cpu(), S.cpu(), Z.to(torch.uint8).cpu())
        inps = [_layer_out(layer, x, kw) for x in inps]
        log(f"layer {li} done")
    return packed, errs


def gptq_actorder(W, H, bits, group, static=True, damp=0.01, blocksize=128):
    """GPTQ with act-order (columns processed by descending diag(H)).
    static=True : groups are the stored-order groups, params fixed from the original W (same bytes as plain GPTQ).
                  Returns dequantized W (original column order), Q, S, Z in original layout.
    static=False: groups follow the act order (needs an int32 g_idx per column = extra metadata bytes).
                  Returns dequantized W and g_idx."""
    W = W.clone().float()
    H = H.clone().float()
    out, n = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    if static:
        S0 = torch.empty(out, n // group, device=W.device)
        Z0 = torch.empty_like(S0)
        for g in range(n // group):
            S0[:, g], Z0[:, g] = group_params(W[:, g * group:(g + 1) * group], bits)
    perm = torch.argsort(torch.diag(H), descending=True)
    invp = torch.argsort(perm)
    W = W[:, perm]
    H = H[perm][:, perm]
    H += damp * torch.mean(torch.diag(H)) * torch.eye(n, device=W.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    Wq = torch.zeros_like(W)
    gidx = torch.empty(n, dtype=torch.int32, device=W.device)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if static:
                g = int(perm[col]) // group
                s, z = S0[:, g], Z0[:, g]
            elif col % group == 0:
                s, z = group_params(W1[:, i:i + group], bits)
            if not static:
                gidx[perm[col]] = col // group
            w = W1[:, i]
            q = quant_codes(w.unsqueeze(1), s, z, bits).squeeze(1)
            Q[:, col] = q
            wq = s * (q - z)
            Wq[:, col] = wq
            err = (w - wq) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    Wq = Wq[:, invp]
    if static:
        return Wq, Q[:, invp], S0, Z0
    return Wq, gidx
