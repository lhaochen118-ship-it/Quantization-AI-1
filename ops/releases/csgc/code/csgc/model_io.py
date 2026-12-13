"""Model plumbing for CSGC GPU jobs, adapted from tracks/akv/code/akv/model_io.py (read-only reuse) with batch>1.
A registered HF attention function 'csgc' whose behaviour is set by a global controller:
  'ref'   plain causal attention (fp32 softmax)
  'trace' as 'ref' + stores post-RoPE Q/K/V per layer (captured once per doc, reused by every arm)
  'sim'   one-pass exact simulation of the streaming quantized cache for one arm (codec.simulate per layer)
All documents in a batch have identical length (no padding); causality is enforced here, the HF mask is ignored.
Every batched forward goes through bs_fallback.run_with_fallback (512, 500, 450, ... on OOM); outputs are
re-assembled per document in order, so results do not depend on the batch size except for floating-point GEMM
shape effects, which a2.py measures (bs=1 vs used bs parity) and the gate checks."""
import os
import sys
import time
import torch

from .attn import mixed_attention, group_q
from . import codec as C
from .bs_fallback import run_with_fallback

_HERE = os.path.dirname(os.path.abspath(__file__))


class _Ctl:
    def __init__(self):
        self.reset("ref")

    def reset(self, mode, arm=None, cfg=None, clip=None):
        self.mode, self.arm, self.cfg, self.clip = mode, arm, cfg, clip
        self.traces = {}
        self.encode_s = 0.0
        self.audit = []


CTL = _Ctl()


def _csgc_attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kw):
    li = module.layer_idx
    n_kv = key.shape[1]
    qg = group_q(query, n_kv)  # [b,Hkv,g,T,d]
    if CTL.mode in ("ref", "trace"):
        if CTL.mode == "trace":
            CTL.traces[li] = (qg.detach().float(), key.detach().float(), value.detach().float())
        out = mixed_attention(qg, key, value, scale=scaling)
    elif CTL.mode == "sim":
        b = query.shape[0]
        clip = None
        if CTL.clip is not None:
            clip = (CTL.clip[0][li][None].expand(b, -1).to(key.device, torch.float32),
                    CTL.clip[1][li][None].expand(b, -1).to(key.device, torch.float32))
        t0 = time.time()
        sim = C.simulate(qg.float(), key.float(), value.float(), CTL.arm, CTL.cfg, clip=clip)
        CTL.encode_s += time.time() - t0
        CTL.audit.append({"layer": li, "probe_violations": sum(int(a["probe_max"] > a["seal"]) for a in sim["audit"]),
                          "accepted": sum(a["accepted"] for a in sim["audit"]),
                          "inst_blocks": sum(a["n_inst"] for a in sim["audit"])})
        out = mixed_attention(qg, key, value, kq=sim["Kw"], vq=sim["Vw"], seal=sim["seal"], scale=scaling)
    else:
        raise ValueError(CTL.mode)
    bsz, H, T = query.shape[0], query.shape[1], query.shape[2]
    out = out.reshape(bsz, H, T, -1).transpose(1, 2).to(query.dtype)
    return out, None


def _no_mask(*a, **k):
    return None


def use_csgc(model):
    from transformers import AttentionInterface
    AttentionInterface.register("csgc", _csgc_attention)
    try:
        from transformers.masking_utils import AttentionMaskInterface
        AttentionMaskInterface.register("csgc", _no_mask)
    except Exception:  # noqa: BLE001
        pass
    try:
        model.set_attn_implementation("csgc")
    except Exception:  # noqa: BLE001
        model.config._attn_implementation = "csgc"
    for mod in model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            try:
                mod.config._attn_implementation = "csgc"
            except Exception:  # noqa: BLE001
                pass
    return model


def tiny_model(family="qwen2", seed=0, n_layers=2, hidden=64, heads=4, kv_heads=2, vocab=512):
    torch.manual_seed(seed)
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n_layers,
                      num_attention_heads=heads, num_key_value_heads=kv_heads, max_position_embeddings=8192)
    return Qwen2ForCausalLM(cfg).float().eval()


class ByteTok:
    def __init__(self, vocab=512):
        self.vocab = vocab

    def encode(self, text, add_special_tokens=False):
        return [b % self.vocab for b in text.encode("utf-8", "ignore")]

    def decode(self, ids):
        return "".join(chr(32 + (i % 90)) for i in ids)


def shared_dir():
    for p in (os.environ.get("QTRI_SHARED", ""), os.path.join(_HERE, "..", "..", "..", "shared"),
              os.path.join(_HERE, "..", "shared"), os.path.join(_HERE, "..")):
        if p and os.path.exists(os.path.join(p, "lmio.py")):
            return os.path.abspath(p)
    return os.path.join(_HERE, "..", "..", "..", "shared")


def load(cfg, repo):
    """(model, tok, prov, device). smoke -> tiny random Qwen2 on CPU fp32; else asset bf16 -> fp32 on cuda, TF32 off."""
    if cfg.get("smoke"):
        t0 = time.time()
        m = tiny_model()
        return use_csgc(m), ByteTok(m.config.vocab_size), {"repo": "tiny-random-qwen2", "load_s": round(time.time() - t0, 2),
                                                           "dtype": "float32"}, "cpu"
    sys.path.insert(0, shared_dir())
    import lmio
    if not torch.cuda.is_available():
        lmio.fail("no CUDA device for non-smoke run")
    if lmio.find_model(repo) is None:
        lmio.fail(f"missing asset {repo}")
    model, tok, prov = lmio.load_model(repo, dtype="bfloat16", device="cuda")
    model.float()  # fp32 compute: limits batch-shape numerics (checked by bs parity)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    prov["compute_dtype"] = "float32"
    return use_csgc(model), tok, prov, "cuda"


@torch.no_grad()
def _hidden(model, ids_batch):
    dev = next(model.parameters()).device
    x = torch.as_tensor(ids_batch, device=dev)
    pos = torch.arange(x.shape[1], device=dev)[None].expand(x.shape[0], -1)
    return model.model(input_ids=x, position_ids=pos, use_cache=False).last_hidden_state


@torch.no_grad()
def nll_rows(model, h, targets, chunk=512):
    """h [T,hidden], targets [T] -> per-position NLL and argmax (chunked vocab projection)."""
    nll, am = [], []
    for c0 in range(0, h.shape[0], chunk):
        lg = model.lm_head(h[c0:c0 + chunk]).float()
        am.append(lg.argmax(-1))
        lp = torch.log_softmax(lg, -1)
        nll.append(-lp.gather(-1, targets[c0:c0 + chunk].view(-1, 1)).squeeze(-1))
    return torch.cat(nll), torch.cat(am)


def batched(items, fn, key, max_bs=None):
    """Apply fn(list_of_items) -> list of per-item results with the largest feasible batch (bs_fallback)."""
    res, i, cap, used = [], 0, max_bs, []
    while i < len(items):
        def step(bs):
            return fn(items[i:i + bs])
        out, bs = run_with_fallback(step, key, max_bs=cap)
        res += out
        used.append(bs)
        i += bs
        cap = bs
    return res, used


@torch.no_grad()
def capture(model, docs, T, key="csgc-capture", max_bs=None):
    """Post-RoPE traces per doc: list of (Qg [L,Hkv,g,T,d], K [L,Hkv,T,d], V) fp32 (device of the model)."""
    def fn(batch):
        CTL.reset("trace")
        _hidden(model, [d["ids"][:T] for d in batch])
        tr = CTL.traces
        L = len(tr)
        out = []
        for j in range(len(batch)):
            out.append((torch.stack([tr[l][0][j] for l in range(L)]), torch.stack([tr[l][1][j] for l in range(L)]),
                        torch.stack([tr[l][2][j] for l in range(L)])))
        CTL.reset("ref")
        return out
    return batched(docs, fn, key, max_bs)


@torch.no_grad()
def nll_docs(model, docs, T, mode="ref", arm=None, cfg=None, clip=None, key="csgc-nll", max_bs=None):
    """Teacher-forced NLL of tokens 1..T given 0..T-1 under the FP cache ('ref') or one arm's simulated cache."""
    stats = {"encode_s": 0.0, "probe_violations": 0, "accepted": 0, "inst_blocks": 0}

    def fn(batch):
        CTL.reset(mode, arm, cfg, clip)
        h = _hidden(model, [d["ids"][:T] for d in batch])
        stats["encode_s"] += CTL.encode_s
        for a in CTL.audit:
            for k in ("probe_violations", "accepted", "inst_blocks"):
                stats[k] += a[k]
        out = []
        for j, d in enumerate(batch):
            tg = torch.as_tensor(d["ids"][1:T + 1], device=h.device)
            nl, am = nll_rows(model, h[j], tg)
            out.append({"nll": nl.cpu(), "argmax": am.cpu()})
        CTL.reset("ref")
        return out
    res, used = batched(docs, fn, key, max_bs)
    return res, used, stats
