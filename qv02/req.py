"""L04 / REQ oracle-to-learned-router gap test (gate L-REQ-1) — library code.

Spec: runs/L01/20261212T142331Z/legacy_reproduction_specs.md, section "### L04" (L01-SPEC-1.0).
Everything here is method-agnostic plumbing; the frozen numbers live in `config()`.

Conventions
-----------
* Canonical expert layout (both transformers 4.x ModuleList and 5.x fused 3-D params):
  Wgu [E, 2I, H] = cat(gate_proj, up_proj) rows, Wd [E, H, I].  RTN groups run along the input dim, so
  quantising the fused [2I, H] rows equals quantising gate_proj and up_proj separately.
* Every block-level error is computed from per-token Gram statistics in float64:
  for a routed weight vector w over the 64 experts (k non-zeros), ||sum_i w_i v_i - y||^2 = w'Gw - 2c'w + yy,
  G = V'V, c = V'y, V = quantised expert outputs at h_q, y = fp16-expert teacher mixture at h_q with the
  teacher's own (= native, router is unquantised) routing. D = that / E_layer||y||^2 (E over the train split).
  The same deterministic routine (`layer_stats`, fixed chunking) is used by the labelling and the evaluation
  stages, so identical routes give bit-identical D.
* Gain: if config.norm_topk_prob is False, the native gain g = sum(top-k softmax probs) is held fixed in every
  arm (oracle simplex scaled by g; random swap and deployed corrected routers renormalised to g).
"""
import hashlib, json, math, os, re, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from qv02 import lm

MODEL = "allenai__OLMoE-1B-7B-0924"
SPLITS = ("train", "val", "test", "shift")
SPLIT_CODE = {"train": 1, "val": 2, "test": 3, "shift": 4}
ESTIMATORS = ("E1", "E2", "E3")


# ====================================================================== frozen configuration
def config(smoke=False):
    c = {
        "spec": "L01-SPEC-1.0 section L04", "gate": "L-REQ-1", "model": MODEL,
        "quant": {"what": "routed expert gate/up/down only", "bits": 3, "group": 128, "scheme": "asymmetric RTN",
                  "scale_dtype": "fp16", "zero": "integer code (3-bit)"},
        "dtype": "float16", "layer_gpu_split": "layers 0-7 -> cuda:0, 8-15 -> cuda:1",
        "seqlen": 512, "pos_min": 64, "tokens_per_doc": 32, "trace_seed": 17,
        "n_train": 384, "n_val": 64, "n_test": 128, "n_shift": 64,
        "pool_extra": 4, "smoothing": 1e-3,
        "qp": {"kkt_tol": 1e-6, "max_iter": 6000, "check_every": 50, "exhaustive_tokens_total": 256},
        "recall_tokens_per_layer": 1024,
        "ridge_lambda_coef": 0.01,
        "e3": {"hidden": 256, "lr": 1e-3, "wd": 1e-4, "batch": 512, "steps": 2000},
        "gr_control": {"what": "SECONDARY (Z04): router (affine dW,db) retrained on direct teacher-output loss",
                       "lr": 1e-3, "wd": 1e-4, "batch": 512, "steps": 2000},
        "seeds": [17, 29, 43], "suffix": [256, 511],
        "boot": {"B": 10000, "seed": 12345, "ci": 0.95},
        "thresholds": {"F_min": 0.25, "nll_noninf_nats": 0.002, "capacity_min": 0.02, "p1_rel": 1e-3,
                       "p3_peak_gb": 14.0},
        "pfp16_n_seq": 32, "p2_n_docs": 16, "p1_n_docs": 2,
        "chunk": 256, "smoke": bool(smoke),
        "resolutions": [
            "Docs: eligible (>=512 tokens, text-dedup) docs taken in file order; train = first 384, val = next 64 of C4 "
            "train shard 0; test = first 128 of C4 validation shard 0; truncation to the first 512 tokens; no BOS added.",
            "Shift: wikitext-2 validation has ~60 articles, so 64 windows = non-overlapping 512-token windows that never "
            "cross an article boundary (window 0 of every article first, then window 1, ...); bootstrap cluster = article.",
            "Trace positions: per doc rng = default_rng([17, split_code, doc]); 32 positions from 64..511 w/o replacement.",
            "E_layer||y||^2 = mean over the train-split tokens of that layer (fixed normaliser, not resampled).",
            "Gain: norm_topk_prob=False -> g held fixed in every arm, incl. the deployed corrected router (weights = "
            "corrected softmax on the corrected top-k renormalised to native g; costs one top-k over native probs, no extra "
            "expert evaluation).",
            "E1/E2 ridge target = centred log soft-label minus centred native logits (the delta-logit residual); intercept "
            "unpenalised; X centred; lambda = 0.01*tr(Xc'Xc)/p. E2 gaps = 11 consecutive gaps of the sorted top-12 logits.",
            "E3: inputs standardised with train mean/std; output layer zero-initialised (starts at native routing); "
            "CE(z, softmax(r + delta)); minibatches = successive random permutations; per-layer seed = seed*1000+layer*10+3.",
            "QP: FISTA projected gradient + exact face polish; KKT residual = ||b - P_simplex(b - grad)||_inf on the "
            "objective normalised by ||y||^2; exhaustive cross-check on 16 val tokens/layer x 16 layers = 256 tokens.",
            "Recall: 1024 test tokens/layer = first 8 sampled positions of each of 128 test docs; best swap-in expert = "
            "swap-in of the best unrestricted one-swap support (k*(E-k) supports).",
            "F, random-swap and NLL contrasts use seed-pooled per-document means (E1/E2 deterministic -> identical per seed); "
            "selection uses seed-pooled validation F, ties -> E1<E2<E3.",
            "Suffix NLL = tokens 256..511 predicted from their prefixes; the native-quantised NLL used in C3 is re-measured "
            "in the deploy stage (same session as the learned arm).",
            "Validity failures (Z03 not PASS, P1/P2/P3/P-fp16, split leak, QP KKT/exhaustive, route recompute) -> BLOCKED.",
            "SECONDARY (Z04): gate-retraining control = affine dW,db (E1 parameterisation) trained on the direct block "
            "output loss to the teacher (pool-restricted during training, same AdamW budget as E3, seeds 17/29/43), deployed "
            "like the estimators; reported with its own CIs and the Z04 retire condition; never enters gate L-REQ-1.",
        ],
    }
    if smoke:  # code-path test only; never evidence
        c.update(n_train=16, n_val=4, n_test=8, n_shift=4, recall_tokens_per_layer=32, pfp16_n_seq=4, p2_n_docs=4)
        c["qp"] = dict(c["qp"], exhaustive_tokens_total=8)
        c["e3"] = dict(c["e3"], batch=64, steps=40)
        c["gr_control"] = dict(c["gr_control"], batch=64, steps=40)
        c["thresholds"] = dict(c["thresholds"])
    return c


def model_dims(mcfg):
    return {"L": mcfg.num_hidden_layers, "E": mcfg.num_experts, "k": mcfg.num_experts_per_tok,
            "H": mcfg.hidden_size, "I": mcfg.intermediate_size, "norm": bool(mcfg.norm_topk_prob),
            "act": mcfg.hidden_act}


# ====================================================================== small IO helpers
def save_atomic(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    if path.endswith(".json"):
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=1, default=str)
    else:
        torch.save(obj, tmp)
    os.replace(tmp, path)


def load_any(path):
    if path.endswith(".json"):
        return json.load(open(path))
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:  # noqa: BLE001  (non-zip legacy files cannot be mmapped)
        return torch.load(path, map_location="cpu", weights_only=False)


def peak_mem():
    out = {}
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            out[f"cuda:{i}"] = {"reserved_gb": torch.cuda.max_memory_reserved(i) / 2**30,
                                "allocated_gb": torch.cuda.max_memory_allocated(i) / 2**30}
    return out


def reset_peak():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


# ====================================================================== data / splits
def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def take_docs(it, n, L, tok_fn, seen):
    """First n eligible docs (>= L tokens, text not seen before) from iterator of (src_index, text)."""
    out = []
    for i, text in it:
        h = sha1(text)
        if h in seen:
            continue
        ids = tok_fn(text)
        if len(ids) < L:
            continue
        seen.add(h)
        out.append({"src_index": int(i), "text_sha1": h, "ids": list(ids[:L]), "cluster": f"doc{i}"})
        if len(out) == n:
            break
    return out


def wiki_articles(rows):
    """Split wikitext rows into articles at top-level ' = Title = ' headings. Fallback (no headings, e.g. a
    synthetic mock): every non-empty row is an article."""
    head = re.compile(r"^ = [^=].* = \n?$")
    arts, cur, n_head = [], None, 0
    for r in rows:
        if head.match(r):
            n_head += 1
            if cur is not None:
                arts.append(cur)
            cur = [r]
        elif cur is not None:
            cur.append(r)
    if cur is not None:
        arts.append(cur)
    if n_head == 0:
        return ["".join(r) for r in rows if r.strip()], "fallback_rows_as_articles"
    return ["".join(a) for a in arts], "headings"


def shift_windows(articles, n, L, tok_fn):
    """Article-aligned non-overlapping L-token windows: window 0 of every article (in order) first, then window 1,
    ... until n windows. Cluster = article (windows of one article are not independent)."""
    toks = [tok_fn(a) for a in articles]
    out, w = [], 0
    while len(out) < n:
        added = False
        for ai, t in enumerate(toks):
            if len(t) >= (w + 1) * L:
                ids = t[w * L:(w + 1) * L]
                out.append({"src_index": ai, "window": w, "text_sha1": sha1(articles[ai]), "ids": list(ids),
                            "cluster": f"article{ai}"})
                added = True
                if len(out) == n:
                    break
        if not added:
            break
        w += 1
    return out


def build_splits(tok_fn, cfg, c4_train_iter, c4_val_iter, wiki_rows):
    L, seen = cfg["seqlen"], set()
    trv = take_docs(c4_train_iter, cfg["n_train"] + cfg["n_val"], L, tok_fn, seen)
    test = take_docs(c4_val_iter, cfg["n_test"], L, tok_fn, seen)
    arts, mode = wiki_articles(wiki_rows)
    shift = shift_windows(arts, cfg["n_shift"], L, tok_fn)
    sp = {"train": trv[:cfg["n_train"]], "val": trv[cfg["n_train"]:], "test": test, "shift": shift}
    for k, want in (("train", "n_train"), ("val", "n_val"), ("test", "n_test"), ("shift", "n_shift")):
        if len(sp[k]) != cfg[want]:
            raise RuntimeError(f"split {k}: only {len(sp[k])} eligible docs (need {cfg[want]})")
    return sp, {"wiki_article_mode": mode, "n_wiki_articles": len(arts)}


def check_disjoint(sp):
    """Document-level disjointness: no text hash shared between train/val/test; no identical token window
    anywhere. Returns dict of booleans."""
    th = {k: {d["text_sha1"] for d in sp[k]} for k in ("train", "val", "test")}
    wh = {k: [hashlib.sha1(np.asarray(d["ids"], dtype=np.int64).tobytes()).hexdigest() for d in sp[k]] for k in sp}
    allw = sum(wh.values(), [])
    out = {"train_val": not (th["train"] & th["val"]), "train_test": not (th["train"] & th["test"]),
           "val_test": not (th["val"] & th["test"]), "windows_unique": len(allw) == len(set(allw)),
           "within_split_unique_docs": all(len(th[k]) == len(sp[k]) for k in th)}
    out["all"] = all(out.values())
    return out


def sample_positions(split, doc, cfg):
    rng = np.random.default_rng([cfg["trace_seed"], SPLIT_CODE[split], doc])
    return rng.choice(np.arange(cfg["pos_min"], cfg["seqlen"]), size=cfg["tokens_per_doc"], replace=False)


def recall_token_mask(n_docs, cfg):
    """Spec: 1,024 test tokens per layer. Take the first r=ceil(1024/n_docs) sampled positions of each test doc
    (positions are in seed-17 random order), truncated to 1024 in doc order."""
    T, want = cfg["tokens_per_doc"], cfg["recall_tokens_per_layer"]
    r = min(T, math.ceil(want / n_docs))
    m = np.zeros(n_docs * T, bool)
    for d in range(n_docs):
        m[d * T:d * T + r] = True
    idx = np.flatnonzero(m)[:want]
    out = np.zeros_like(m)
    out[idx] = True
    return out


def exhaustive_token_idx(n_tokens, layer, n_layers, cfg):
    per = max(1, cfg["qp"]["exhaustive_tokens_total"] // n_layers)
    rng = np.random.default_rng([cfg["trace_seed"], 98, layer])
    return np.sort(rng.choice(n_tokens, size=min(per, n_tokens), replace=False))


# ====================================================================== quantisation (frozen codes)
def _rtn_rows(W, bits, group, hashers, rows_per_chunk=8192):
    """RTN over rows of W [R, C] (float16/32, any device). Returns fp16 dequantised tensor on W.device.
    hashers: dict q/s/z of hashlib objects, updated in row order (chunk-size independent)."""
    out = torch.empty(W.shape, dtype=torch.float16, device=W.device)
    for r0 in range(0, W.shape[0], rows_per_chunk):
        w = W[r0:r0 + rows_per_chunk].float()
        Q, S, Z = lm.rtn(w, bits, group)
        out[r0:r0 + rows_per_chunk] = lm.dequant_groups(Q, S, Z, group).half()
        if hashers is not None:
            hashers["q"].update(Q.to(torch.uint8).cpu().numpy().tobytes())
            hashers["s"].update(S.half().cpu().numpy().tobytes())
            hashers["z"].update(Z.to(torch.uint8).cpu().numpy().tobytes())
        del Q, S, Z, w
    return out


def quantize_experts(Wgu, Wd, bits=3, group=128):
    """Canonical per-layer quantisation. Returns (Wgu_q fp16, Wd_q fp16, digest str)."""
    hs = {n: {"q": hashlib.sha256(), "s": hashlib.sha256(), "z": hashlib.sha256()} for n in ("gu", "d")}
    E = Wgu.shape[0]
    gu = _rtn_rows(Wgu.reshape(-1, Wgu.shape[-1]), bits, group, hs["gu"]).view_as(Wgu)
    d = _rtn_rows(Wd.reshape(-1, Wd.shape[-1]), bits, group, hs["d"]).view_as(Wd)
    dig = hashlib.sha256("|".join(f"{n}:{p}:{hs[n][p].hexdigest()}" for n in ("gu", "d") for p in "qsz").encode())
    return gu, d, f"E{E}:" + dig.hexdigest()


def byte_audit_layer(E, H, I, bits=3, group=128):
    """Formula bytes per layer, counted per original checkpoint matrix (gate, up: [I,H]; down: [H,I])."""
    rows = []
    for name, (o, n) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
        ng = o * (n // group)
        rows.append({"matrix": name, "out": o, "in": n, "experts": E,
                     "codes_bytes": E * ((o * n * bits + 7) // 8), "scales_bytes": E * ng * 2,
                     "zeros_bytes": E * ((ng * bits + 7) // 8), "fp16_bytes": E * o * n * 2})
    return rows


def physical_pack_check(W, bits=3, group=128):
    """Physically pack one matrix with lm.pack_bits and confirm size formula + exact roundtrip."""
    Q, S, Z = lm.rtn(W.float().cpu(), bits, group)
    p = lm.pack_layer(Q, S, Z, bits)
    o, n = W.shape
    ok_size = p["codes"].numel() == (o * n * bits + 7) // 8 and p["zeros"].numel() == (S.numel() * bits + 7) // 8
    ok_rt = torch.equal(lm.unpack_layer(p, bits, group), lm.dequant_groups(Q, S, Z, group))
    return {"shape": [o, n], "codes_bytes": int(p["codes"].numel()), "zeros_bytes": int(p["zeros"].numel()),
            "scales_bytes": int(p["scales"].numel() * 2), "size_formula_ok": bool(ok_size), "roundtrip_exact": bool(ok_rt)}


# ====================================================================== checkpoint (labelling path)
class Ckpt:
    """Direct safetensors access to one layer's router + experts (no full-model load)."""

    def __init__(self, path):
        from safetensors import safe_open  # noqa: F401
        self.path = path
        idx = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(idx):
            self.wmap = {k: os.path.join(path, v) for k, v in json.load(open(idx))["weight_map"].items()}
        else:
            from safetensors import safe_open
            f0 = os.path.join(path, "model.safetensors")
            with safe_open(f0, "pt") as f:
                self.wmap = {k: f0 for k in f.keys()}

    def get(self, key):
        from safetensors import safe_open
        with safe_open(self.wmap[key], "pt") as f:
            return f.get_tensor(key)

    def has(self, key):
        return key in self.wmap

    def layer(self, l, E):
        """-> router [E,H] fp16, Wgu [E,2I,H] fp16, Wd [E,H,I] fp16 (bf16 checkpoint cast like from_pretrained)."""
        p = f"model.layers.{l}.mlp."
        Wr = self.get(p + "gate.weight").to(torch.float16)
        if self.has(p + "experts.0.gate_proj.weight"):
            gu = torch.stack([torch.cat([self.get(p + f"experts.{e}.gate_proj.weight"),
                                         self.get(p + f"experts.{e}.up_proj.weight")], 0) for e in range(E)])
            d = torch.stack([self.get(p + f"experts.{e}.down_proj.weight") for e in range(E)])
        else:
            gu, d = self.get(p + "experts.gate_up_proj"), self.get(p + "experts.down_proj")
        return Wr, gu.to(torch.float16), d.to(torch.float16)


class LayerBank:
    """One layer's fp16 teacher experts + frozen W3 RTN student experts on one device."""

    def __init__(self, ck, l, dims, cfg, device, teacher=True):
        from transformers.activations import ACT2FN
        Wr, gu, d = ck.layer(l, dims["E"])
        self.l, self.E, self.dims, self.dev = l, dims["E"], dims, device
        self.act = ACT2FN[dims["act"]]
        self.Wr = Wr.to(device)
        gu, d = gu.to(device), d.to(device)
        q = cfg["quant"]
        self.gu_q, self.d_q, self.digest = quantize_experts(gu, d, q["bits"], q["group"])
        self.gu_t, self.d_t = (gu, d) if teacher else (None, None)

    def expert(self, e, x, quant):
        gu, d = (self.gu_q, self.d_q) if quant else (self.gu_t, self.d_t)
        g, u = F.linear(x, gu[e]).chunk(2, dim=-1)
        return F.linear(self.act(g) * u, d[e])

    def mixture(self, x, idx, w, quant, fp16_replica=False):
        """fp32 mixture sum_j w[:,j] * expert(idx[:,j]) (per-expert gather like the HF module).
        fp16_replica=True reproduces the module's numerics (fp16 weights/product/accumulator) for preflight P1."""
        dt = torch.float16 if fp16_replica else torch.float32
        out = torch.zeros(x.shape[0], x.shape[1], dtype=dt, device=x.device)
        for e in torch.unique(idx).tolist():
            tok, pos = torch.where(idx == e)
            if fp16_replica:
                out.index_add_(0, tok, (self.expert(e, x[tok], quant) * w[tok, pos, None].to(torch.float16)).to(dt))
            else:
                out.index_add_(0, tok, self.expert(e, x[tok], quant).float() * w[tok, pos, None].float())
        return out


# ====================================================================== routing
def route_native(logits, k, norm):
    """Exactly the module's routing: softmax fp32 over all experts, top-k, optional renorm.
    Returns idx [n,k], w [n,k] fp32 (the mixture weights), gain g [n] (1 if norm), probs [n,E]."""
    p = torch.softmax(logits.float(), dim=-1)
    v, i = torch.topk(p, k, dim=-1)
    g = v.sum(-1)
    if norm:
        return i, v / g[:, None], torch.ones_like(g), p
    return i, v, g, p


def pool_ranks(p, nidx, m):
    """Pool = native top-k (ranks 0..k-1, module order) + next m-k experts by prob (ranks k..m-1)."""
    q = p.clone()
    q.scatter_(1, nidx, float("-inf"))
    extra = torch.topk(q, m - nidx.shape[1], dim=-1).indices
    return torch.cat([nidx, extra], 1)


def swap_supports(k, m):
    """Support list over pool ranks: [native] + all k*(m-k) one-swap supports. Returns LongTensor [1+k(m-k), k]."""
    sup = [list(range(k))]
    for out_pos in range(k):
        for in_rank in range(k, m):
            s = list(range(k))
            s[out_pos] = in_rank
            sup.append(s)
    return torch.tensor(sup, dtype=torch.long)


def corrected_route(logits, delta, k, norm):
    """Deployed corrected router: top-k of softmax(r + delta); weights = corrected probs on the corrected support,
    renormalised to the native gain g (g = 1 if norm_topk_prob). delta=None -> native route."""
    r = logits.float()
    p = torch.softmax(r, -1)
    g = torch.ones(r.shape[0], device=r.device) if norm else torch.topk(p, k, -1).values.sum(-1)
    if delta is None:
        i, w, _, _ = route_native(logits, k, norm)
        return i, w
    p2 = torch.softmax(r + delta, -1)
    v, i = torch.topk(p2, k, -1)
    return i, v / v.sum(-1, keepdim=True) * g[:, None]


def random_swap_route(logits, k, m, norm, n_swap, gen):
    """Random legal swap control: n_swap tokens (uniform w/o replacement) get one native expert replaced by a random
    pool rank k..m-1 candidate; all tokens' weights = native probs of the (new) support renormalised to g."""
    nidx, nw, g, p = route_native(logits, k, norm)
    n = nidx.shape[0]
    pool = pool_ranks(p, nidx, m)
    idx = nidx.clone()
    sel = torch.randperm(n, generator=gen)[:n_swap]
    outp = torch.randint(0, k, (len(sel),), generator=gen)
    inr = torch.randint(k, m, (len(sel),), generator=gen)
    idx[sel.to(idx.device), outp.to(idx.device)] = pool[sel.to(idx.device), inr.to(idx.device)]
    w = nw.clone()
    if len(sel):
        s = sel.to(idx.device)
        v = p[s].gather(1, idx[s])
        w[s] = v / v.sum(-1, keepdim=True) * g[s, None]
    return idx, w, sel


def swapped(idx, nidx):
    a, _ = torch.sort(idx, 1)
    b, _ = torch.sort(nidx, 1)
    return (a != b).any(1)


# ====================================================================== simplex QP (projected gradient)
def proj_simplex(v):
    """Euclidean projection of each row of v onto the probability simplex (Duchi et al. 2008)."""
    k = v.shape[-1]
    u, _ = torch.sort(v, dim=-1, descending=True)
    css = u.cumsum(-1) - 1
    ind = torch.arange(1, k + 1, device=v.device, dtype=v.dtype)
    rho = ((u - css / ind) > 0).sum(-1, keepdim=True) - 1
    theta = css.gather(-1, rho) / (rho + 1).to(v.dtype)
    return torch.clamp(v - theta, min=0)


def qp_obj(G, c, b):
    return (b * (G @ b[..., None]).squeeze(-1)).sum(-1) - 2 * (c * b).sum(-1)


def kkt_residual(G, c, b):
    """Natural residual ||b - P_simplex(b - grad)||_inf; zero iff b satisfies the KKT conditions."""
    grad = 2 * ((G @ b[..., None]).squeeze(-1) - c)
    return (b - proj_simplex(b - grad)).abs().amax(-1)


def _kkt_solve(G, c, A):
    """Equality-constrained minimiser on face A (bool [B,k]): returns b (zeros off A), ok flag."""
    B, k = c.shape
    M = torch.zeros(B, k + 1, k + 1, dtype=G.dtype, device=G.device)
    Af = A.to(G.dtype)
    M[:, :k, :k] = 2 * G * Af[:, :, None] * Af[:, None, :]
    M[:, :k, :k] += torch.diag_embed(1 - Af)
    M[:, :k, k] = -Af
    M[:, k, :k] = Af
    rhs = torch.cat([2 * c * Af, torch.ones(B, 1, dtype=G.dtype, device=G.device)], 1)
    sol, info = torch.linalg.solve_ex(M, rhs)
    b = sol[:, :k] * Af
    ok = (info == 0) & torch.isfinite(b).all(-1)
    return torch.where(ok[:, None], b, torch.zeros_like(b)), ok


def _polish(G, c, x, r):
    """Exact equality-constrained solve on faces identified by PG (several support thresholds); keep the feasible
    candidate with the smallest KKT residual (never worse than the PG iterate)."""
    best, rbest = x, r
    for thr in (1e-12, 1e-9, 1e-6):
        bp, ok = _kkt_solve(G, c, x > thr)
        ok = ok & (bp >= -1e-14).all(-1)
        bp = torch.clamp(bp, min=0)
        bp = bp / bp.sum(-1, keepdim=True).clamp_min(1e-300)
        rp = kkt_residual(G, c, bp)
        use = ok & (rp < rbest)
        best = torch.where(use[:, None], bp, best)
        rbest = torch.where(use, rp, rbest)
    return best, rbest


def qp_simplex(G, c, max_iter=6000, tol=1e-6, check_every=50):
    """min_b b'Gb - 2c'b  s.t. b in simplex.  G [B,k,k] (PSD, float64), c [B,k].
    Accelerated projected gradient (FISTA, step 1/L, gradient-based adaptive restart). Every `check_every`
    iterations the KKT residual is evaluated after an exact polish on the face identified by PG (accepted only if
    feasible and lower-residual); problems with residual <= tol/100 are finalised and removed from the batch.
    Returns b [B,k], objective [B], kkt residual [B], iterations used."""
    B, k = c.shape
    L = 2 * torch.linalg.eigvalsh(G)[..., -1].clamp_min(1e-300)
    out = torch.full((B, k), 1.0 / k, dtype=G.dtype, device=G.device)
    act = torch.arange(B, device=G.device)
    Ga, ca, La = G, c, L
    x = out.clone()
    y, t = x.clone(), torch.ones(B, dtype=G.dtype, device=G.device)
    it = 0
    for it in range(1, max_iter + 1):
        grad = 2 * ((Ga @ y[..., None]).squeeze(-1) - ca)
        xn = proj_simplex(y - grad / La[:, None])
        tn = (1 + torch.sqrt(1 + 4 * t * t)) / 2
        restart = ((y - xn) * (xn - x)).sum(-1) > 0
        y = xn + ((t - 1) / tn)[:, None] * (xn - x)
        y = torch.where(restart[:, None], xn, y)
        t = torch.where(restart, torch.ones_like(tn), tn)
        x = xn
        if it % check_every == 0 or it == max_iter:
            xb, rb = _polish(Ga, ca, x, kkt_residual(Ga, ca, x))
            fin = (rb <= tol * 0.01) | (it == max_iter)
            out[act[fin]] = xb[fin]
            keep = ~fin
            act, Ga, ca, La, x, y, t = act[keep], Ga[keep], ca[keep], La[keep], x[keep], y[keep], t[keep]
            if act.numel() == 0:
                break
    r = kkt_residual(G, c, out)
    return out, qp_obj(G, c, out), r, it


def qp_batched(G, c, cfg, batch=131072):
    bs, objs, res, its = [], [], [], []
    for s in range(0, G.shape[0], batch):
        b, o, r, it = qp_simplex(G[s:s + batch], c[s:s + batch], cfg["qp"]["max_iter"], cfg["qp"]["kkt_tol"],
                                 cfg["qp"]["check_every"])
        bs.append(b), objs.append(o), res.append(r), its.append(it)
    return torch.cat(bs), torch.cat(objs), torch.cat(res), max(its) if its else 0


def pool_oracle(G12, c12, yy, g, sup, cfg, dev="cpu"):
    """Pool oracle on every support in `sup` (pool-rank lists; row 0 = native support -> reweight-only).
    G12/c12/yy: raw Gram stats over the pool (rank order). Simplex scaled by gain g. Returns the normalised
    Gram (Gn, cn), per-support simplex weights b [N,S,k], normalised errors phi [N,S] (= ||g V b - y||^2/||y||^2),
    KKT residuals [N,S], iterations."""
    N, k = G12.shape[0], sup.shape[1]
    gd = g.double()
    Gn = G12 * (gd * gd / yy.clamp_min(1e-300))[:, None, None]
    cn = c12 * (gd / yy.clamp_min(1e-300))[:, None]
    Gs = Gn[:, sup[:, :, None], sup[:, None, :]].reshape(-1, k, k).to(dev)
    cs = cn[:, sup].reshape(-1, k).to(dev)
    b, phi, res, iters = qp_batched(Gs, cs, cfg)
    S = sup.shape[0]
    return Gn, cn, b.view(N, S, k).cpu(), (phi + 1).view(N, S).cpu(), res.view(N, S).cpu(), iters


def exhaustive_simplex(G, c):
    """Global minimum over the simplex by enumerating every face (2^k - 1 subsets); exact for k <= ~10."""
    B, k = c.shape
    best = torch.full((B,), float("inf"), dtype=G.dtype, device=G.device)
    bestb = torch.zeros(B, k, dtype=G.dtype, device=G.device)
    for mask in range(1, 2 ** k):
        A = torch.tensor([(mask >> j) & 1 for j in range(k)], dtype=torch.bool, device=G.device).expand(B, k)
        b, ok = _kkt_solve(G, c, A)
        ok = ok & (b >= -1e-12).all(-1)
        b = torch.clamp(b, min=0)
        o = qp_obj(G, c, b)
        better = ok & (o < best)
        best = torch.where(better, o, best)
        bestb = torch.where(better[:, None], b, bestb)
    return bestb, best


# ====================================================================== per-token Gram statistics
@torch.no_grad()
def layer_stats(bank, h, nidx, nw, chunk, want_full=True):
    """Generator over fixed chunks of the token list (deterministic order/chunking).
    h fp16 [N,H] (cpu), nidx [N,k] long, nw [N,k] fp32 native mixture weights.
    Yields (slice, yy [c] f64, cvec [c,E] f64, G [c,E,E] f64) on bank.dev."""
    N = h.shape[0]
    for s in range(0, N, chunk):
        sl = slice(s, min(N, s + chunk))
        x = h[sl].to(bank.dev)
        V = torch.stack([bank.expert(e, x, True).float() for e in range(bank.E)], 1)  # [c,E,H]
        y = bank.mixture(x, nidx[sl].to(bank.dev), nw[sl].to(bank.dev), quant=False)
        Vd, yd = V.double(), y.double()
        G = torch.bmm(Vd, Vd.transpose(1, 2))
        cv = torch.bmm(Vd, yd[:, :, None]).squeeze(-1)
        yy = (yd * yd).sum(-1)
        yield sl, yy, cv, G


def quad_err(G, cv, yy, idx, w):
    """||sum_j w_j v_idx_j - y||^2 from Gram stats; idx/w [n,k]; G full [n,E,E] or pool-restricted with idx into it."""
    Gs = G.gather(1, idx[:, :, None].expand(-1, -1, G.shape[2])).gather(2, idx[:, None, :].expand(-1, idx.shape[1], -1))
    cs = cv.gather(1, idx)
    wd = w.double()
    return (wd * (Gs @ wd[..., None]).squeeze(-1)).sum(-1) - 2 * (cs * wd).sum(-1) + yy


# ====================================================================== estimator features / models
def feats(kind, h, logits, m):
    h = h.float()
    r = logits.float()
    if kind == "E1":
        return h
    if kind == "E2":
        s = torch.topk(r, m, -1).values
        return torch.cat([h, s, s[:, :-1] - s[:, 1:], h.norm(dim=-1, keepdim=True)], 1)
    if kind == "E3":
        return torch.cat([h, r], 1)
    raise ValueError(kind)


def soft_label(best_e, best_b, E, eps):
    z = torch.full((best_e.shape[0], E), eps, dtype=torch.float64)
    z.scatter_add_(1, best_e.long(), best_b.double())
    return z / z.sum(1, keepdim=True)


def ridge_fit(X, Y, coef):
    """Closed-form ridge with unpenalised intercept: centre X and Y; lambda = coef * tr(Xc'Xc)/p."""
    X, Y = X.double(), Y.double()
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    XtX = Xc.T @ Xc
    lam = coef * torch.trace(XtX) / X.shape[1]
    W = torch.linalg.solve(XtX + lam * torch.eye(X.shape[1], dtype=X.dtype, device=X.device), Xc.T @ Yc)
    return W.float(), (my - mx @ W).float(), float(lam)


class MLP(nn.Module):
    def __init__(self, p, hid, E):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(p, hid), nn.Linear(hid, E)
        nn.init.zeros_(self.fc2.weight)  # start at delta = 0 (native routing)
        nn.init.zeros_(self.fc2.bias)
        self.register_buffer("mu", torch.zeros(p))
        self.register_buffer("sd", torch.ones(p))

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1((x - self.mu) / self.sd)))


def layer_seed(seed, l, salt):
    return int(seed) * 1000 + int(l) * 10 + int(salt)


def _batches(n, bs, steps, gen):
    perm, ptr = torch.randperm(n, generator=gen), 0
    for _ in range(steps):
        if ptr + bs > n:
            perm, ptr = torch.randperm(n, generator=gen), 0
        b = perm[ptr:ptr + min(bs, n)]
        ptr += min(bs, n)
        yield b


def train_e3(X, R, Z, seed, l, cfg, dev):
    c = cfg["e3"]
    gen = torch.Generator().manual_seed(layer_seed(seed, l, 3))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(layer_seed(seed, l, 3))
        net = MLP(X.shape[1], c["hidden"], R.shape[1])
    net.mu.copy_(X.mean(0))
    net.sd.copy_(X.std(0).clamp_min(1e-6))
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
    X, R, Z = X.to(dev), R.to(dev), Z.float().to(dev)
    losses = []
    for step, b in enumerate(_batches(X.shape[0], c["batch"], c["steps"], gen)):
        b = b.to(dev)
        logp = torch.log_softmax(R[b] + net(X[b]), -1)
        loss = -(Z[b] * logp).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == c["steps"] - 1:
            losses.append((step, float(loss)))
    net = net.cpu().eval()
    return {"kind": "mlp", "feat": "E3", "state": {k: v.clone() for k, v in net.state_dict().items()},
            "p": X.shape[1], "hid": c["hidden"], "loss_trace": losses}


def train_gr(Hh, R, G12, c12, yy, pool, g, Enorm, k, seed, l, cfg, dev):
    """SECONDARY Z04 control: affine router correction (same parameterisation as E1) trained on the direct
    teacher-output block loss, routing restricted to the candidate pool during training (gradient through the
    corrected softmax weights of the selected experts; gain renormalised to g)."""
    c = cfg["gr_control"]
    gen = torch.Generator().manual_seed(layer_seed(seed, l, 7))
    Hd, E = Hh.shape[1], R.shape[1]
    W = torch.zeros(Hd, E, device=dev, requires_grad=True)
    b0 = torch.zeros(E, device=dev, requires_grad=True)
    opt = torch.optim.AdamW([W, b0], lr=c["lr"], weight_decay=c["wd"])
    Hh, R, pool, g = Hh.to(dev), R.to(dev), pool.to(dev), g.to(dev)
    Gn, cn, yn = (G12 / Enorm).float().to(dev), (c12 / Enorm).float().to(dev), (yy / Enorm).float().to(dev)
    losses = []
    for step, b in enumerate(_batches(Hh.shape[0], c["batch"], c["steps"], gen)):
        b = b.to(dev)
        p = torch.softmax(R[b] + Hh[b] @ W + b0, -1).gather(1, pool[b])
        v, i = torch.topk(p, k, -1)
        w = v / v.sum(-1, keepdim=True) * g[b, None]
        wm = torch.zeros_like(p).scatter(1, i, w)
        Gb = Gn[b]
        D = (wm * (Gb @ wm[..., None]).squeeze(-1)).sum(-1) - 2 * (cn[b] * wm).sum(-1) + yn[b]
        loss = D.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == c["steps"] - 1:
            losses.append((step, float(loss)))
    return {"kind": "affine", "feat": "E1", "W": W.detach().cpu(), "b": b0.detach().cpu(), "loss_trace": losses}


def est_delta(est, h, logits, m, _cache={}):
    """Delta-logits [n,E] fp32 for estimator dict est (on the device of h)."""
    X = feats(est["feat"], h, logits, m)
    if est["kind"] in ("ridge", "affine"):
        W = est["W"].to(X.device)
        return X @ W + est["b"].to(X.device)
    key = id(est)
    net = _cache.get(key)
    if net is None or next(net.parameters()).device != X.device:
        net = MLP(est["p"], est["hid"], logits.shape[1])
        net.load_state_dict(est["state"])
        net = net.to(X.device).eval()
        _cache[key] = net
    return net(X)


def est_cost(est, H, E, m):
    """Extra parameters and per-token-layer FLOPs (multiply-add = 2 FLOPs) beyond the native router (2*H*E)."""
    if est["kind"] in ("ridge", "affine"):
        p = est["W"].shape[0]
        nonfold = p - H  # features beyond h cannot be folded into the router matrix
        return {"params": int(p * E + E), "flops_total_correction": int(2 * p * E + E),
                "flops_after_fold": int(2 * nonfold * E + E + (2 * H + 4 * m if nonfold else 0)),
                "foldable_into_router": nonfold == 0, "note": "bias add of E logits (router has no bias)"}
    p, hid = est["p"], est["hid"]
    return {"params": int(p * hid + hid + hid * E + E), "flops": int(2 * (p * hid + hid * E) + 8 * hid + 2 * p),
            "foldable_into_router": False}


# ====================================================================== live model (trace / deploy / preflight)
def is_fused(block):
    return not isinstance(block.experts, nn.ModuleList)


def get_live_experts(block):
    if is_fused(block):
        return block.experts.gate_up_proj.data, block.experts.down_proj.data
    ex = block.experts
    gu = torch.stack([torch.cat([e.gate_proj.weight.data, e.up_proj.weight.data], 0) for e in ex])
    return gu, torch.stack([e.down_proj.weight.data for e in ex])


def set_live_experts(block, gu, d):
    if is_fused(block):
        block.experts.gate_up_proj.data.copy_(gu)
        block.experts.down_proj.data.copy_(d)
        return
    I = gu.shape[1] // 2
    for e, ex in enumerate(block.experts):
        ex.gate_proj.weight.data.copy_(gu[e, :I])
        ex.up_proj.weight.data.copy_(gu[e, I:])
        ex.down_proj.weight.data.copy_(d[e])


@torch.no_grad()
def quantize_live(model, cfg):
    """Replace routed expert weights by the frozen W3 RTN dequantised fp16 weights. Returns per-layer digests."""
    digests = []
    q = cfg["quant"]
    for layer in model.model.layers:
        blk = layer.mlp
        gu, d = get_live_experts(blk)
        guq, dq, dig = quantize_experts(gu, d, q["bits"], q["group"])
        set_live_experts(blk, guq, dq)
        del guq, dq
        digests.append(dig)
    return digests


def gate_logits(out):
    return out[0] if isinstance(out, (tuple, list)) else out


def load_model_split(path, dims_hint=None):
    from transformers import AutoConfig, AutoTokenizer, OlmoeForCausalLM
    mcfg = AutoConfig.from_pretrained(path)
    n = mcfg.num_hidden_layers
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        half = (n + 1) // 2
        dm = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": 1, "lm_head": 1}
        dm.update({f"model.layers.{i}": (0 if i < half else 1) for i in range(n)})
    elif torch.cuda.is_available():
        dm = {"": 0}
    else:
        dm = None
    kw = {"attn_implementation": "eager"}
    if dm is not None:
        kw["device_map"] = dm
    try:
        model = OlmoeForCausalLM.from_pretrained(path, dtype=torch.float16, **kw)
    except TypeError:
        model = OlmoeForCausalLM.from_pretrained(path, torch_dtype=torch.float16, **kw)
    model.eval()
    model.config.use_cache = False
    tok = AutoTokenizer.from_pretrained(path)
    return model, tok, dm


def input_device(model):
    return model.model.embed_tokens.weight.device


def block_device(block):
    return block.gate.weight.device


@torch.no_grad()
def doc_nll(model, ids):
    """Per-position NLL (fp32) for predicting ids[1:]; nll[j] is the loss of token j+1."""
    x = torch.as_tensor(ids, dtype=torch.long).view(1, -1).to(input_device(model))
    out = model(x)
    lg = out.logits[0, :-1].float()
    return F.cross_entropy(lg, x[0, 1:].to(lg.device), reduction="none").cpu()


def suffix_mean(nll, cfg):
    a, b = cfg["suffix"]
    return nll[a - 1:b].double().mean().item()  # tokens a..b inclusive


def make_patched_forward(block, k, norm, m, est, counter):
    """Patched MoE forward: native router logits (module gate) + est delta -> corrected top-k with gain held fixed;
    exactly k experts evaluated per token (counted in `counter`)."""
    fused = is_fused(block)

    def fwd(hidden_states):
        B, T, Hd = hidden_states.shape
        x = hidden_states.view(-1, Hd)
        logits = gate_logits(block.gate(x))
        delta = None if est is None else est_delta(est, x, logits, m)
        idx, w = corrected_route(logits, delta, k, norm)
        assert idx.shape[1] == k and bool((torch.sort(idx, 1).values[:, 1:] != torch.sort(idx, 1).values[:, :-1]).all())
        counter["tokens"] += x.shape[0]
        counter["expert_evals"] += int(idx.numel())
        if est is not None:
            nidx = route_native(logits, k, norm)[0]
            counter["swapped"] += int(swapped(idx, nidx).sum())
        w = w.to(x.dtype)
        if fused:
            out = block.experts(x, idx, w)
        else:
            out = torch.zeros_like(x)
            for e in torch.unique(idx).tolist():
                tok, pos = torch.where(idx == e)
                out.index_add_(0, tok, (block.experts[e](x[tok]) * w[tok, pos, None]).to(out.dtype))
        out = out.reshape(B, T, Hd)
        return out if fused else (out, logits)
    return fwd


class Patch:
    """Context manager: patch every MoE block with a (possibly None) per-layer estimator."""

    def __init__(self, model, dims, ests, m):
        self.model, self.dims, self.ests, self.m = model, dims, ests, m
        self.counter = {"tokens": 0, "expert_evals": 0, "swapped": 0}

    def __enter__(self):
        self.saved = []
        for l, layer in enumerate(self.model.model.layers):
            blk = layer.mlp
            self.saved.append(blk.__dict__.get("forward"))
            est = None if self.ests is None else self.ests[l]
            blk.forward = make_patched_forward(blk, self.dims["k"], self.dims["norm"], self.m, est, self.counter)
        return self

    def __exit__(self, *a):
        for layer, old in zip(self.model.model.layers, self.saved):
            if old is None:
                del layer.mlp.forward
            else:
                layer.mlp.forward = old


# ====================================================================== P-fp16 policy
def upcast_module(mod):
    mod.float()
    orig = mod.forward

    def cast(o, dt):
        if torch.is_tensor(o) and o.is_floating_point():
            return o.to(dt)
        if isinstance(o, tuple):
            return tuple(cast(t, dt) for t in o)
        return o

    def fwd(*a, **kw):
        out = orig(*cast(a, torch.float32), **{k: cast(v, torch.float32) for k, v in kw.items()})
        return cast(out, torch.float16)
    mod.forward = fwd


def module_kind(mod):
    n = type(mod).__name__.lower()
    if "rmsnorm" in n:
        return "rmsnorm"
    if "attention" in n:
        return "attention"
    return None


def apply_fp16_policy(model, policy):
    kinds = set(policy.get("upcast", []))
    if not kinds:
        return 0
    n = 0
    for mod in model.modules():
        if module_kind(mod) in kinds:
            upcast_module(mod)
            n += 1
    return n


@torch.no_grad()
def finite_scan(model, seqs):
    """Run seqs; report whether every decoder-layer output (hidden state) is finite and which module kinds
    (rmsnorm / attention / other) first produced non-finite outputs."""
    bad, hs = {}, []

    def hk(name, kind):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(o) and not torch.isfinite(o).all():
                bad.setdefault(kind, []).append(name)
        return h
    for name, mod in model.named_modules():
        kind = module_kind(mod)
        if kind is not None or type(mod).__name__.endswith("DecoderLayer"):
            hs.append(mod.register_forward_hook(hk(name, kind or "decoder_layer")))
    n_nonfinite = 0
    try:
        for ids in seqs:
            x = torch.as_tensor(ids, dtype=torch.long).view(1, -1).to(input_device(model))
            out = model(x, output_hidden_states=True)
            n_nonfinite += sum(int(not torch.isfinite(h).all()) for h in out.hidden_states)
            n_nonfinite += int(not torch.isfinite(out.logits).all())
    finally:
        for h in hs:
            h.remove()
    return {"all_finite": n_nonfinite == 0, "n_nonfinite_states": n_nonfinite,
            "nonfinite_kinds": sorted(bad), "examples": {k: v[:3] for k, v in bad.items()}}


# ====================================================================== bootstrap
def boot_idx(n, cfg):
    rng = np.random.default_rng(cfg["boot"]["seed"])
    return rng.integers(0, n, size=(cfg["boot"]["B"], n))


def ci_from(samples, cfg):
    a = (1 - cfg["boot"]["ci"]) / 2
    return [float(np.quantile(samples, a)), float(np.quantile(samples, 1 - a))]


def boot_ratio(num, den, cfg, clusters=None):
    """Ratio sum(num)/sum(den) with cluster bootstrap (per-cluster sums resampled, ratio recomputed)."""
    num, den = _cluster(np.asarray(num, float), clusters), _cluster(np.asarray(den, float), clusters)
    I = boot_idx(len(num), cfg)
    est = float(num.sum() / den.sum())
    s = num[I].sum(1) / den[I].sum(1)
    return est, ci_from(s, cfg)


def boot_mean(x, cfg, clusters=None, weights=None):
    """Mean over clusters of per-cluster values (paired differences already formed)."""
    x = np.asarray(x, float)
    if clusters is not None:
        w = np.ones_like(x) if weights is None else np.asarray(weights, float)
        xs, ws = _cluster(x * w, clusters), _cluster(w, clusters)
        I = boot_idx(len(xs), cfg)
        return float(xs.sum() / ws.sum()), ci_from(xs[I].sum(1) / ws[I].sum(1), cfg)
    I = boot_idx(len(x), cfg)
    return float(x.mean()), ci_from(x[I].mean(1), cfg)


def _cluster(v, clusters):
    if clusters is None:
        return v
    keys = sorted(set(clusters))
    pos = {k: i for i, k in enumerate(keys)}
    out = np.zeros(len(keys))
    for val, cl in zip(v, clusters):
        out[pos[cl]] += val
    return out
