# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh 17, đường dẫn experiments/qlab/qlab.py (blob 5970bb0), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
# qlab.py — Quantization lab for Step 5 pilots (V10).
# Single-file library: inlined into every Kaggle job by build_jobs.py.
# Everything here is deterministic given seeds; every result row carries provenance.
import os, sys, json, time, math, gzip, random, hashlib, platform, subprocess, gc
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # V14: less fragmentation (70B dry run)
T0 = time.time()
OUT = os.environ.get("QLAB_OUT", "/kaggle/working")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)


def log(*a):
    msg = f"[{time.time() - T0:8.1f}s] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(os.path.join(OUT, "run.log"), "a") as fh:
        fh.write(msg + "\n")


def dump_json(name, obj):
    with open(os.path.join(OUT, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=str)


def append_jsonl(name, obj):
    with open(os.path.join(OUT, name), "a") as fh:
        fh.write(json.dumps(obj, default=str) + "\n")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def sha256_tensor(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def device_info():
    info = {"python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
            "cpu_count": os.cpu_count()}
    try:
        import transformers; info["transformers"] = transformers.__version__
    except Exception as e:
        info["transformers"] = repr(e)
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["gpu_mem_gb"] = [round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1)
                              for i in range(torch.cuda.device_count())]
    try:
        info["nvidia_smi"] = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        info["nvidia_smi"] = ""
    return info


# ----------------------------------------------------------------------------------------------
# Data (raw files pinned by HF repo revision recorded in provenance)
# ----------------------------------------------------------------------------------------------
# Offline kernels (RTX/L4 competition-grant tiers forbid internet, A20): the asset kernel stages real files (no HF cache
# symlinks) under QLAB_LOCAL_ROOT/<owner>__<name>/<file>, plus qlab_assets_manifest.json with revision + sha256.
def _asset_roots():
    r = os.environ.get("QLAB_LOCAL_ROOT")
    return [x for x in r.split(os.pathsep) if x] if r else []


def local_asset(repo, filename=""):
    """Offline mode (QLAB_LOCAL_ROOT = one or more asset roots joined by os.pathsep, e.g. the shared public dataset
    plus per-account model kernels): path of <root>/<owner>__<name>/<filename> in the first root that has it."""
    roots = _asset_roots()
    if not roots:
        return None
    for root in roots:
        p = os.path.join(root, repo.replace("/", "__"), filename)
        if os.path.exists(p):
            return p
        if p.endswith(".gz") and os.path.exists(p[:-3]):
            return p[:-3]              # Kaggle datasets auto-decompress *.gz on ingest (A24)
    raise FileNotFoundError(f"offline mode: asset {repo}/{filename} missing under {roots}")


# sha256 of the DECOMPRESSED content of staged .gz assets (Kaggle stores them decompressed)
GZ_CONTENT_SHA256 = {
    "en/c4-train.00000-of-01024.json.gz": "de0723fdb55d5b9a5e4e3f1cd7683bac68f8f235314ae423adb1f87ab5926d16",
    "en/c4-validation.00000-of-00008.json.gz": "7838bd5f9bdaf2ae9bb06307242fadd66679b995cd4320deb344e3a4a4871f9a",
}


def open_text(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p, "rt")


def asset_manifest():
    """Union of the manifests of all asset roots (first root wins on a repo present twice)."""
    m = {}
    for root in reversed(_asset_roots()):
        f = os.path.join(root, "qlab_assets_manifest.json")
        if os.path.exists(f):
            m.update(json.load(open(f)))
    return m


def hf_file(repo, filename, repo_type="dataset"):
    lp = local_asset(repo, filename)
    if lp is not None:
        m = asset_manifest().get(repo, {})
        sha = hashlib.sha256(open(lp, "rb").read()).hexdigest()
        rec = {"repo": repo, "file": filename, "revision": m.get("revision"), "sha256": sha,
               "staged_sha256": m.get("files", {}).get(filename), "offline": True}
        if not lp.endswith(filename):
            # decompressed by Kaggle: the staged sha is of the .gz -> check the content hash instead
            exp = GZ_CONTENT_SHA256.get(filename)
            rec.update(decompressed=True, content_sha256_expected=exp)
            if exp is not None and exp != sha:
                raise RuntimeError(f"offline asset {repo}/{filename}: content sha256 {sha} != expected {exp}")
        PROV.setdefault("data_files", []).append(rec)
        return lp
    from huggingface_hub import hf_hub_download, HfApi
    p = hf_hub_download(repo, filename, repo_type=repo_type)
    try:
        sha = (HfApi().dataset_info(repo) if repo_type == "dataset" else HfApi().model_info(repo)).sha
    except Exception as e:
        sha = f"unknown:{e!r}"
    PROV.setdefault("data_files", []).append({"repo": repo, "file": filename, "revision": sha,
                                             "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()})
    return p


PROV = {}


def load_wikitext2_test_text():
    import pandas as pd
    p = hf_file("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
    return "\n\n".join(pd.read_parquet(p)["text"].tolist())


def load_c4_json(split):
    fn = "en/c4-train.00000-of-01024.json.gz" if split == "train" else "en/c4-validation.00000-of-00008.json.gz"
    p = hf_file("allenai/c4", fn)
    docs = []
    with open_text(p) as fh:
        for line in fh:
            docs.append(json.loads(line)["text"])
    return docs


def load_gsm8k(split):
    import pandas as pd
    p = hf_file("openai/gsm8k", f"main/{split}-00000-of-00001.parquet")
    return pd.read_parquet(p).to_dict("records")


def eval_windows_wikitext(tok, seqlen):
    ids = tok(load_wikitext2_test_text(), return_tensors="pt").input_ids[0]
    n = ids.numel() // seqlen
    return [ids[i * seqlen:(i + 1) * seqlen] for i in range(n)]


def eval_windows_c4(tok, seqlen, nsamples=256):
    # GPTQ-repo convention: first 1100 validation docs joined by " ", first nsamples*seqlen tokens.
    docs = load_c4_json("validation")
    ids = tok(" ".join(docs[:1100]), return_tensors="pt").input_ids[0][: nsamples * seqlen]
    n = ids.numel() // seqlen
    return [ids[i * seqlen:(i + 1) * seqlen] for i in range(n)]


def calib_c4(tok, nsamples, seqlen, seed=0):
    # GPTQ-repo convention: random train docs longer than seqlen, random window.
    docs = load_c4_json("train")
    rng = random.Random(seed)
    out = []
    while len(out) < nsamples:
        d = docs[rng.randint(0, len(docs) - 1)]
        ids = tok(d, return_tensors="pt").input_ids[0]
        if ids.numel() <= seqlen:
            continue
        s = rng.randint(0, ids.numel() - seqlen - 1)
        out.append(ids[s:s + seqlen])
    return out


# ----------------------------------------------------------------------------------------------
# Model loading
# ----------------------------------------------------------------------------------------------
def load_model(name, dtype=None, device=None, attn="sdpa"):
    device = device or DEV
    if dtype is None:
        dtype = torch.bfloat16 if (device == "cpu" or torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import HfApi
    src = local_asset(name) or name
    parts = [os.path.join(r, name.replace("/", "__")) for r in _asset_roots()
             if os.path.isdir(os.path.join(r, name.replace("/", "__")))]
    if len(parts) > 1:                 # V13: shards split over several kernels (Kaggle output limit) -> merged dir
        src = os.path.join("/tmp", "qlab_merged_" + name.replace("/", "__"))
        os.makedirs(src, exist_ok=True)
        for d in parts:
            for f in os.listdir(d):
                if os.path.isfile(os.path.join(d, f)) and not os.path.exists(os.path.join(src, f)):
                    os.symlink(os.path.join(d, f), os.path.join(src, f))
        PROV["model_parts"] = parts
    if src != name:
        PROV["model_source"] = {"repo": name, "offline_dir": src, "revision": asset_manifest().get(name, {}).get("revision")}
    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype, attn_implementation=attn)
    model.to(device).eval()
    model.config.use_cache = False
    configure_arch(model)
    if dtype == torch.float16:
        # fp16 overflow guard (pre-Ampere GPUs, e.g. T4, have no fast bf16): probe a long forward; if any activation
        # is non-finite, reload in fp32 when it fits, else stop loudly rather than report garbage numbers.
        txt = ("The quick brown fox jumps over the lazy dog. In 1905 Einstein published four papers that changed "
               "physics; the results were later confirmed by many independent experiments. ") * 40
        ids = tok(txt, return_tensors="pt").input_ids[:, :1024].to(device)
        with torch.no_grad():
            out = model(ids, output_hidden_states=True)
        bad = [i for i, h in enumerate(out.hidden_states) if not torch.isfinite(h).all()]
        if bad or not torch.isfinite(out.logits).all():
            nbytes = sum(p.numel() for p in model.parameters()) * 4
            free = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 1 << 40
            log(f"fp16 overflow at hidden states {bad[:5]} -> {'fp32' if nbytes < 0.6 * free else 'ABORT'}")
            if nbytes >= 0.6 * free:
                raise RuntimeError("fp16 overflow and fp32 does not fit on this GPU")
            del model, out; torch.cuda.empty_cache()
            model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation=attn)
            model.to(device).eval(); model.config.use_cache = False
            dtype = torch.float32
        else:
            del out
    try:
        rev = HfApi().model_info(name).sha
    except Exception as e:
        rev = f"unknown:{e!r}"
    PROV["model"] = {"name": name, "revision": rev, "dtype": str(dtype)}
    return model, tok


def decoder_layers(model):
    return model.model.layers


LINEAR_GROUPS = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                 ["self_attn.o_proj"],
                 ["mlp.gate_proj", "mlp.up_proj"],
                 ["mlp.down_proj"]]
LINEAR_NAMES = [n for g in LINEAR_GROUPS for n in g]
_ARCH_GROUPS = {
    # Llama / Qwen2 / Qwen3 / Mistral / SmolLM2 (llama): separate projections
    "default": [list(g) for g in LINEAR_GROUPS],
    # Phi-3 / Phi-3.5: fused qkv and gate_up projections (rows = concatenated outputs; same input per module)
    "phi3": [["self_attn.qkv_proj"], ["self_attn.o_proj"], ["mlp.gate_up_proj"], ["mlp.down_proj"]],
}


def configure_arch(model):
    """Point LINEAR_GROUPS / LINEAR_NAMES at this model's linear layers (mutated IN PLACE: every user reads them at
    call time). Verifies every listed module exists in every decoder layer and that no Linear is left out."""
    mt = getattr(model.config, "model_type", "default")
    groups = _ARCH_GROUPS.get(mt, _ARCH_GROUPS["default"])
    LINEAR_GROUPS[:] = [list(g) for g in groups]
    LINEAR_NAMES[:] = [n for g in groups for n in g]
    for li, layer in enumerate(decoder_layers(model)):
        lin = {n for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)}
        if lin != set(LINEAR_NAMES):
            raise RuntimeError(f"arch {mt}: layer {li} linears {sorted(lin)} != configured {LINEAR_NAMES}")
    PROV["arch"] = {"model_type": mt, "linear_groups": LINEAR_GROUPS}
    return mt


def get_sub(mod, name):
    for p in name.split("."):
        mod = getattr(mod, p)
    return mod


# ----------------------------------------------------------------------------------------------
# Quantizer primitives (asymmetric uniform, per-row bits, fp16 scales, integer zero points)
# ----------------------------------------------------------------------------------------------
def qparams(x, maxq):
    """x: [rows, n] fp32; maxq: [rows,1] fp32 (2^b-1). Returns scale,zero [rows,1] (scale rounded to fp16)."""
    xmin = torch.minimum(x.min(dim=1, keepdim=True)[0], torch.zeros_like(x[:, :1]))
    xmax = torch.maximum(x.max(dim=1, keepdim=True)[0], torch.zeros_like(x[:, :1]))
    tie = (xmax == xmin)
    xmin = torch.where(tie, xmin - 1, xmin)
    xmax = torch.where(tie, xmax + 1, xmax)
    scale = ((xmax - xmin) / maxq).half().float()          # stored as fp16
    scale = torch.where(scale == 0, torch.full_like(scale, 2.0 ** -24), scale)
    zero = torch.clamp(torch.round(-xmin / scale), torch.zeros_like(maxq), maxq)
    return scale, zero


def qdq(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, torch.zeros_like(maxq), maxq)
    return scale * (q - zero)


def bits_to_maxq(bits_rows, device):
    b = torch.as_tensor(bits_rows, device=device, dtype=torch.float32).view(-1, 1)
    return (2.0 ** b) - 1.0


def rtn_quantize_weight(W, bits_rows, group):
    """RTN with per-row bit widths. bits 0 => zero row; bits>=16 => keep."""
    W = W.float()
    rows, cols = W.shape
    bits_rows = torch.as_tensor(bits_rows, device=W.device).view(-1)
    Q = W.clone()
    qmask = (bits_rows > 0) & (bits_rows < 16)
    Q[bits_rows == 0] = 0
    if qmask.any():
        Wq = W[qmask]
        maxq = bits_to_maxq(bits_rows[qmask], W.device)
        out = torch.empty_like(Wq)
        for c in range(0, cols, group):
            blk = Wq[:, c:c + group]
            s, z = qparams(blk, maxq)
            out[:, c:c + group] = qdq(blk, s, z, maxq)
        Q[qmask] = out
    return Q


# ----------------------------------------------------------------------------------------------
# GPTQ (Frantar et al. 2023) — faithful port of the reference algorithm, with per-row bit widths.
# act_order=True uses dynamic groups in permuted order (desc_act / g_idx format, Marlin/ExLlama-legal).
# Rows are independent given H, so per-row bits give exactly the same row as a uniform run at that bit.
# ----------------------------------------------------------------------------------------------
# ---- V13: QuIP-style incoherence processing on the INPUT side (exact reparametrization y = (xU)(WU)^T; needs an
# online Kronecker rotation of x at inference). U = A (x) B, A/B random orthogonal (seeded), |A| ~ sqrt(n).
ROT = {"on": False, "seed": 0, "cache": {}}


def _rand_orth(n, gen):
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


def rot_matrix(n, dev):
    key = (n, str(dev), ROT["seed"])
    if key not in ROT["cache"]:
        d = min((d for d in range(1, n + 1) if n % d == 0), key=lambda d: abs(d - math.sqrt(n)))
        gen = torch.Generator().manual_seed(1000003 * ROT["seed"] + n)
        ROT["cache"][key] = torch.kron(_rand_orth(d, gen), _rand_orth(n // d, gen)).float().to(dev)
    return ROT["cache"][key]


@torch.no_grad()
def gptq_quantize(W, H, bits_rows, group=128, blocksize=128, percdamp=0.01, act_order=True):
    if not ROT["on"]:
        return _gptq_core(W, H, bits_rows, group, blocksize, percdamp, act_order)
    U = rot_matrix(W.shape[1], W.device)
    Q = _gptq_core(W.float() @ U, U.t() @ H.float() @ U, bits_rows, group, blocksize, percdamp, act_order)
    return Q @ U.t()


@torch.no_grad()
def _gptq_core(W, H, bits_rows, group=128, blocksize=128, percdamp=0.01, act_order=True):
    W = W.clone().float()
    rows, cols = W.shape
    dev = W.device
    bits_rows = torch.as_tensor(bits_rows, device=dev).view(-1)
    H = H.clone().float()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W = W[:, perm]
        H = H[perm][:, perm]
    if not bool(torch.isfinite(H).all()):
        # never "repair" silently: a non-finite H means the calibration activations overflowed (fp16)
        raise FloatingPointError(f"gptq: non-finite Hessian ({int((~torch.isfinite(H)).sum())} entries); "
                                 f"calibration activations overflowed -> run this model in bf16/fp32")
    idx = torch.arange(cols, device=dev)
    mdiag = torch.mean(torch.diag(H))
    L = None
    for k in range(4):                  # AutoGPTQ-style: escalate damping only if H is numerically indefinite
        Hd = H.clone()
        Hd[idx, idx] += percdamp * (10 ** k) * mdiag
        L, info = torch.linalg.cholesky_ex(Hd)
        if int(info) == 0:
            if k:
                PROV.setdefault("gptq_damp_escalations", []).append(percdamp * 10 ** k)
            break
    else:
        raise torch.linalg.LinAlgError(f"gptq: Hessian not PD even at damp={percdamp * 1000}")
    H = Hd
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)

    keep = bits_rows >= 16
    zero_rows = bits_rows == 0
    qrows = ~(keep | zero_rows)
    maxq = bits_to_maxq(torch.where(qrows, bits_rows, torch.full_like(bits_rows, 8)), dev)  # dummy 8 for non-q rows
    Q = torch.zeros_like(W)
    scale = zero = None
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if (i1 + i) % group == 0:
                scale, zero = qparams(W[:, i1 + i:i1 + i + group], maxq)
            q = qdq(w.unsqueeze(1), scale, zero, maxq).flatten()
            q = torch.where(keep, w, q)
            q = torch.where(zero_rows, torch.zeros_like(w), q)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
        # NOTE: group params computed lazily on the *updated* W — identical to reference gptq.py
    if act_order:
        invperm = torch.argsort(perm)
        Q = Q[:, invperm]
    return Q


def row_output_error(W, Q, H):
    """Exact per-row output error  (w-q) H (w-q)^T  (H is the *undamped* Gram matrix / ntokens)."""
    D = (W.float() - Q.float())
    return ((D @ H) * D).sum(dim=1)


# ----------------------------------------------------------------------------------------------
# Byte ledger (bits per weight over all decoder-block linear weights; embeddings/lm_head kept 16-bit
# for every method and reported separately).
#   quantized row (b in 2..8), group g: b*cols + ngroups*(16 fp16 scale + b zero)
#   act_order g_idx: 32 bits per input column (shared by all rows of the matrix)
#   zero row: 0 ; fp16 row: 16*cols ; mixed-row matrix: +16 bits/row permutation + 4 bits/row tier id
# ----------------------------------------------------------------------------------------------
def row_bits_cost(b, cols, group):
    if b == 0:
        return 0.0
    if b >= 16:
        return 16.0 * cols
    ng = math.ceil(cols / group)
    return b * cols + ng * (16 + b)


def matrix_bits(bits_rows, cols, group, act_order=True):
    br = [int(x) for x in bits_rows]
    tot = sum(row_bits_cost(b, cols, group) for b in br)
    if act_order and any(2 <= b <= 8 for b in br):
        tot += 32 * cols
    if len(set(br)) > 1:
        tot += 20 * len(br)
    return tot


# ----------------------------------------------------------------------------------------------
# Hessian collection
# ----------------------------------------------------------------------------------------------
class HessAcc:
    def __init__(self, cols, dev):
        self.H = torch.zeros(cols, cols, device=dev, dtype=torch.float32)
        self.n = 0.0

    def add(self, x, w=None):
        x = x.reshape(-1, x.shape[-1]).float()
        if w is not None:
            x = x * w.reshape(-1, 1).float().sqrt()
            self.n += float(w.sum())
        else:
            self.n += x.shape[0]
        self.H.addmm_(x.t(), x)

    def get(self):
        return self.H / max(self.n, 1.0)


FORCE_CACHE_CPU = False   # tests only


def cache_device(model, samples, dev):
    """Where the per-sample layer-input cache lives. On small GPUs (T4 16 GB) a 4B model (8 GB fp16) + two
    copies of a 128x2048 activation cache + GPTQ work buffers do not fit; the cache then lives in host RAM and is
    streamed layer by layer (cost ~0.1-0.3 s per pass over the cache, negligible vs GPTQ)."""
    if FORCE_CACHE_CPU:
        return "cpu"
    if not (torch.cuda.is_available() and str(dev).startswith("cuda")):
        return dev
    p = next(model.parameters())
    model_b = sum(q.numel() for q in model.parameters()) * p.element_size()
    ntok = sum(s.numel() for s in samples)
    cache_b = ntok * model.config.hidden_size * p.element_size()
    total = torch.cuda.get_device_properties(0).total_memory
    return dev if model_b + 3 * cache_b < 0.6 * total else "cpu"


def capture_layer0_inputs(model, samples, dev):
    """Run embeddings for each sample; return list of (hidden, kwargs) at the input of layer 0.
    hidden is stored on cache_device() (GPU, or host RAM on small GPUs); kwargs stay on dev."""
    layers = decoder_layers(model)
    store = []
    cdev = cache_device(model, samples, dev)
    PROV["layer_cache_device"] = str(cdev)

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, hs, *args, **kwargs):
            kw = {k: v for k, v in kwargs.items() if k in ("attention_mask", "position_ids", "position_embeddings")}
            store.append((hs.detach().to(cdev), kw))
            raise ValueError("caught")

    layers[0] = Catcher(layers[0])
    for s in samples:
        try:
            model((s.view(1, -1) if s.dim() == 1 else s).to(dev))
        except ValueError as e:
            if str(e) != "caught":
                raise
    layers[0] = layers[0].m
    return store


def run_layer(layer, hs, kw):
    """Run one decoder layer; the input may live in host RAM (see cache_device), the output goes back there."""
    cdev = hs.device
    lo = getattr(layer, "_qlab_off", None)            # V14 offloaded layer: compute device, not the host copy
    dev = lo.dev if lo is not None else next(layer.parameters()).device
    out = layer(hs.to(dev, non_blocking=True), **kw)
    out = out[0] if isinstance(out, (tuple, list)) else out
    return out.to(cdev) if cdev != dev else out


# ----------------------------------------------------------------------------------------------
# Sequential (true-sequential) layer-wise quantization driver.
#   quantize_fn(layer_idx, name, module, H) -> new weight (fp32) ; called group by group
#   token_weights: optional list (per sample) of [seq] tensors (FORQ-style weighting of H)
# ----------------------------------------------------------------------------------------------
def _hook_groups(layer, groups, accs, cur):
    """One shared Hessian per group (all modules of a group read the same input)."""
    handles = []
    for gi, group in enumerate(groups):
        m = get_sub(layer, group[0])
        def hook(mod, inp, out, gi=gi):
            accs[gi].add(inp[0], cur["w"])
        handles.append(m.register_forward_hook(hook))
    return handles


@torch.no_grad()
def sequential_quantize(model, samples, quantize_group_fn, dev, token_weights=None, log_every=7):
    """True-sequential layer-wise PTQ. quantize_group_fn(li, names, mods, H) -> list of new fp32 weights.
    Inputs of every group come from the already-quantized prefix of the network (GPTQ reference protocol)."""
    layers = decoder_layers(model)
    cache = capture_layer0_inputs(model, samples, dev)
    cur = {"w": None}
    for li, layer in enumerate(layers):
        with resident(layer):      # V14: no-op unless the model is offloaded
            for group in LINEAR_GROUPS:
                mods = [get_sub(layer, n) for n in group]
                accs = [HessAcc(mods[0].in_features, dev)]
                handles = _hook_groups(layer, [group], accs, cur)
                for si, (hs, kw) in enumerate(cache):
                    cur["w"] = None if token_weights is None else token_weights[si].to(dev)
                    run_layer(layer, hs, kw)
                for h in handles:
                    h.remove()
                new_ws = quantize_group_fn(li, group, mods, accs[0].get())
                for m, Wn in zip(mods, new_ws):
                    m.weight.data.copy_(Wn.to(m.weight.dtype))
                del accs
            for si in range(len(cache)):      # in place: never two full caches alive at once
                hs, kw = cache[si]
                cache[si] = (run_layer(layer, hs, kw), kw)
                del hs
            if li % log_every == 0 or li == len(layers) - 1:
                log(f"  seq-quant layer {li} done")
    del cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def collect_fp_layer_stats(model, samples, dev, per_group_fn, token_weights=None):
    """Non-modifying pass over the FP model: per_group_fn(li, names, mods, H) with FP-input Hessians."""
    layers = decoder_layers(model)
    cache = capture_layer0_inputs(model, samples, dev)
    cur = {"w": None}
    for li, layer in enumerate(layers):
        with resident(layer):      # V14: no-op unless the model is offloaded
            accs = [HessAcc(get_sub(layer, g[0]).in_features, dev) for g in LINEAR_GROUPS]
            handles = _hook_groups(layer, LINEAR_GROUPS, accs, cur)
            for si in range(len(cache)):      # in place: the previous layer's activations are freed as we go
                cur["w"] = None if token_weights is None else token_weights[si].to(dev)
                hs, kw = cache[si]
                cache[si] = (run_layer(layer, hs, kw), kw)
                del hs
            for h in handles:
                h.remove()
            for gi, group in enumerate(LINEAR_GROUPS):
                per_group_fn(li, group, [get_sub(layer, n) for n in group], accs[gi].get())
            del accs
    del cache


def gptq_group(mods, H, bits_per_module, group=128, act_order=True, percdamp=0.01):
    """GPTQ on a group of modules sharing H: rows of all modules are concatenated (rows independent).
    bits_per_module: list of per-row bit tensors (one per module)."""
    W = torch.cat([m.weight.data.float() for m in mods], 0)
    b = torch.cat([torch.as_tensor(x, device=W.device).view(-1) for x in bits_per_module])
    Q = gptq_quantize(W, H, b, group=group, act_order=act_order, percdamp=percdamp)
    out, o = [], 0
    for m in mods:
        out.append(Q[o:o + m.out_features]); o += m.out_features
    return out


FISHER_DET = {"on": False}
# V16: estimator options (defaults = the V10-V15 empirical Fisher). skip_first: positions < k of every forward piece
# contribute no gradient energy (attention-sink test); true: targets sampled from the model (true Fisher), seeded.
FISHER_OPTS = {"skip_first": 0, "true": False, "seed": 0, "agg": "mean"}
# V17 (E02/E03, plan "Beyond Robust Fisher"): agg="multi" = ONE backward pass that returns every sequence-weighted
# estimator f_beta = sum_s z_s / T_s^beta (beta in FISHER_MULTI["betas"]; beta 0 = pooled, 1 = seqnorm), the
# median-of-means and per-sequence telemetry (T_s, T by module type, energy by position). FISHER_MULTI["dump"]: path of a
# torch file with u_s = z_s / T_s (bf16, [S, rows]) + T_s (fp64) for the CPU analyses (Prop. 1-3, CIR, DARQ).
# The default agg="mean" path is untouched (bit-exact with V16).
FISHER_MULTI = {"betas": (0.0, 0.25, 0.5, 0.75, 1.0), "mom": 8, "dump": None, "out": None, "extra": False}


def fisher_extra_estimators(Z, T, seed=17):
    """V17 W2 (E04 interventions, I07 energy clipping, I08/E10 robust directions; DARQ candidate pool).
    Z [S, N] float32 = per-sequence row Fisher z_s (unnormalized), T [S] = sum of z_s. Scale is irrelevant to the
    allocator, so every estimator is returned on its natural scale. Deterministic given (Z, T, seed)."""
    Z = Z.double(); T = torch.as_tensor(T, dtype=torch.float64)
    S = Z.shape[0]
    U = Z / T.clamp_min(1e-300)[:, None]                       # u_s: energy-free direction (sums to 1)
    order = torch.argsort(T, descending=True)
    q90, med = float(torch.quantile(T, 0.9)), float(T.median())
    out = {"trimT90": (U * T.clamp(max=q90)[:, None]).sum(0),           # raw energy clipping at the 90th percentile
           "clipT4med": (U * T.clamp(max=4.0 * med)[:, None]).sum(0),   # clipping at 4x the median energy
           "coordmed": U.median(0).values}                              # coordinate-wise median of directions
    k = max(int(round(0.1 * S)), 1) if S >= 10 else 0
    Us = torch.sort(U, 0).values
    out["trimmean10"] = Us[k:S - k].mean(0)                             # per-coordinate 10% trimmed mean
    del Us
    g = U.mean(0)                                                       # Weiszfeld geometric median of u_s
    for _ in range(50):
        d = (U - g).norm(dim=1).clamp_min(1e-12)
        g_new = (U / d[:, None]).sum(0) / (1.0 / d).sum()
        if float((g_new - g).norm()) <= 1e-9 * float(g.norm()):
            g = g_new; break
        g = g_new
    out["dirmed"] = g
    tot = Z.sum(0)
    for j in (1, 4):                                                    # E04: remove the j highest-energy sequences
        if S > j:
            out[f"drop{j}"] = tot - Z[order[:j]].sum(0)
    out["dup1"] = tot + Z[order[0]]                                     # E04: duplicate the highest-energy sequence
    if S > 4:                                                           # matched control: remove 4 random sequences
        r = torch.randperm(S, generator=torch.Generator().manual_seed(seed))[:4]
        out["droprand4"] = tot - Z[r].sum(0)
    return {k_: v.float() for k_, v in out.items()}
FISHER_TEL = {"on": False, "pos": None}
# agg (V16 wave 3): mean = pooled sum over tokens; seqnorm = every calibration sequence normalised to unit total
# energy before averaging (no sequence dominates); mom = element-wise median of 8 group means (median-of-means).


# ----------------------------------------------------------------------------------------------
# Output-channel Fisher (diag of E[(dL/dy)^2]) for every decoder linear, via backward hooks.
# ----------------------------------------------------------------------------------------------
def output_fisher(model, samples, dev):
    FISHER_TEL["on"] = False                   # V17: telemetry only inside an agg="multi" pass
    layers = decoder_layers(model)
    fis = {}
    handles = []
    ntok = [0]
    for li, layer in enumerate(layers):
        for n in LINEAR_NAMES:
            m = get_sub(layer, n)
            fis[(li, n)] = torch.zeros(m.out_features, device=dev, dtype=torch.float64)

            def bh(mod, gin, gout, key=(li, n)):
                g0_ = gout[0]
                if FISHER_TEL["on"]:                       # V17 telemetry: energy by position of this piece
                    e = g0_.detach().double().pow(2).sum(-1).reshape(-1)
                    p = FISHER_TEL["pos"]
                    p[: e.numel()] += e
                k0 = int(FISHER_OPTS["skip_first"])
                if k0 > 0 and g0_.dim() == 3:
                    g0_ = g0_[:, k0:]
                g = g0_.reshape(-1, g0_.shape[-1]).double()
                fis[key] += (g * g).sum(0)
            handles.append(m.register_full_backward_hook(bh))
    for p in model.parameters():
        p.requires_grad_(False)
    emb = model.get_input_embeddings()
    eh = emb.register_forward_hook(lambda mod, i, o: o.requires_grad_(True))
    # Loss = summed next-token CE, computed from the final hidden states in 1024-position chunks, each chunk
    # checkpointed: the [T, 150k] fp32 logits/softmax are never all alive (they OOM a 16 GB T4 at T=2048).
    # Context: 2048 (the calibration length) by default; >3B models on small GPUs use 512. If a context still
    # does not fit, restart the whole estimate at ctx/4 (never mix contexts). The used ctx is in PROV.
    # V13: deterministic Fisher (A35): deterministic kernels + math SDPA backward, so allocations are bit-reproducible
    import contextlib
    _det = contextlib.ExitStack()
    if FISHER_DET["on"]:
        torch.use_deterministic_algorithms(True, warn_only=True)
        from torch.nn.attention import sdpa_kernel, SDPBackend
        _det.enter_context(sdpa_kernel(SDPBackend.MATH))
        _det.callback(torch.use_deterministic_algorithms, False)
    if offload_engine(model) is not None:          # V14: activations + GPU weight copies of 80 layers do not fit
        offload_engine(model).sync()
        _det.enter_context(layer_checkpointing(model))
    with _det:
        return _output_fisher_body(model, samples, dev, fis, handles, ntok, eh)


def _output_fisher_body(model, samples, dev, fis, handles, ntok, eh):
    nparam = sum(p.numel() for p in model.parameters())
    gmem = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 1e9
    ctx = 2048 if gmem > 40 or nparam < 2.5e9 else 512
    lscale = lscale0 = 256.0 if next(model.parameters()).dtype == torch.float16 else 1.0
    lm = model.lm_head
    retries = []                       # (ctx, lscale, reason) of every abandoned attempt -> PROV

    class _NonFinite(Exception):
        pass

    def finite_now():
        return bool(torch.isfinite(torch.stack([v.sum() for v in fis.values()])).all())

    def chunk_ce(h, t):
        return F.cross_entropy(lm(h).float(), t, reduction="sum")

    while True:
        oom = nonfin = False
        _tf_gen = torch.Generator(device=dev).manual_seed(int(FISHER_OPTS["seed"]))
        try:
            for v in fis.values():
                v.zero_()
            ntok[0] = 0
            AGG = FISHER_OPTS.get("agg", "mean")
            acc = {k: torch.zeros_like(v) for k, v in fis.items()} if AGG == "seqnorm" else None
            ngrp = min(8 if AGG != "multi" else int(FISHER_MULTI["mom"]), len(samples))
            grp = [{k: torch.zeros_like(v) for k, v in fis.items()} for _ in range(ngrp)] if AGG in ("mom", "multi") else None
            if AGG == "multi":
                mkeys = sorted(fis.keys())
                betas = [float(b) for b in FISHER_MULTI["betas"]]
                macc = {b: {k: torch.zeros_like(fis[k]) for k in mkeys} for b in betas}
                tel, Ts = [], []
                U = (torch.empty(len(samples), sum(fis[k].numel() for k in mkeys), dtype=torch.bfloat16)
                     if FISHER_MULTI.get("dump") else None)
                ZX = (torch.empty(len(samples), sum(fis[k].numel() for k in mkeys), dtype=torch.float32)
                      if FISHER_MULTI.get("extra") and len(samples) <= 512 else None)
                FISHER_TEL["on"] = True
                FISHER_TEL["pos"] = torch.zeros(max(int(s_.numel()) for s_ in samples), device=dev, dtype=torch.float64)
            for si, s in enumerate(samples):
                if AGG == "multi":
                    FISHER_TEL["pos"].zero_()
                for piece in s.view(-1).split(ctx):
                    if piece.numel() < 2:
                        continue
                    ids = piece.view(1, -1).to(dev)
                    hs = model.model(ids).last_hidden_state[0, :-1]
                    tgt = ids[0, 1:]
                    if FISHER_OPTS["true"]:    # V16: true Fisher -- targets ~ p_model (sampled once, outside checkpoint)
                        with torch.no_grad():
                            tgt = torch.cat([torch.multinomial(torch.softmax(lm(hs[a:a + 1024]).float(), -1), 1,
                                                               generator=_tf_gen).view(-1)
                                             for a in range(0, hs.shape[0], 1024)])
                    loss = sum(torch.utils.checkpoint.checkpoint(chunk_ce, hs[a:a + 1024], tgt[a:a + 1024],
                                                                 use_reentrant=False)
                               for a in range(0, hs.shape[0], 1024))
                    # fp16 models: static loss scale S (as in AMP) so small dL/dy do not flush to zero; Fisher /= S^2.
                    (loss * lscale).backward()
                    ntok[0] += max(tgt.numel() - int(FISHER_OPTS["skip_first"]), 1)
                    del hs, loss
                # fp16 overflow (inf/nan grads) is detected per sample (fail fast) -> restart, never mix attempts
                if not finite_now():
                    raise _NonFinite()
                if AGG == "seqnorm":
                    tot = sum(float(v.sum()) for v in fis.values())
                    for k, v in fis.items():
                        acc[k] += v / max(tot, 1e-300)
                        v.zero_()
                elif AGG == "mom":
                    for k, v in fis.items():
                        grp[si % ngrp][k] += v
                        v.zero_()
                elif AGG == "multi":
                    tot_t = torch.stack([fis[k].sum() for k in mkeys]).sum()
                    tot = float(tot_t)
                    bym = {}
                    for k in mkeys:
                        bym[k[1]] = bym.get(k[1], 0.0) + float(fis[k].sum())
                    pos = FISHER_TEL["pos"].cpu().numpy()
                    tel.append({"i": si, "sha": sha256_tensor(s.view(-1))[:16], "tokens": int(s.numel()),
                                "T": tot, "T_by_module": bym, "nonfinite": not math.isfinite(tot),
                                "pos_energy": {"p0": float(pos[0]), "p1_3": float(pos[1:4].sum()),
                                               "p4_63": float(pos[4:64].sum()), "p64_511": float(pos[64:512].sum()),
                                               "p512_": float(pos[512:].sum())}})
                    Ts.append(tot)
                    for b in betas:
                        w = 1.0 / max(tot, 1e-300) ** b
                        for k in mkeys:
                            macc[b][k].add_(fis[k], alpha=w)
                    for k in mkeys:
                        grp[si % ngrp][k] += fis[k]
                    if ZX is not None:
                        ZX[si] = torch.cat([fis[k] for k in mkeys]).float().cpu()
                    if U is not None:
                        U[si] = (torch.cat([fis[k] for k in mkeys]) / max(tot, 1e-300)).to(torch.bfloat16).cpu()
                    for k in mkeys:
                        fis[k].zero_()
            if AGG == "multi":
                FISHER_TEL["on"] = False
                for k in mkeys:                            # main return value = pooled (beta 0) estimator
                    fis[k].copy_(macc[0.0][k] if 0.0 in macc else sum(g[k] for g in grp))
                T = np.array(Ts, dtype=np.float64)
                out = {f"b{int(round(b * 100))}": {k: macc[b][k] for k in mkeys} for b in betas}
                out[f"mom{ngrp}"] = {k: torch.stack([g[k] for g in grp]).median(0).values for k in mkeys}
                if ZX is not None:                         # V17 W2: robust / intervention estimators
                    offs = np.cumsum([0] + [fis[k].numel() for k in mkeys])
                    for nm, vec in fisher_extra_estimators(ZX, np.array(Ts, dtype=np.float64)).items():
                        out[nm] = {k: vec[offs[i]:offs[i + 1]].view_as(fis[k]).to(fis[k].device, fis[k].dtype)
                                   for i, k in enumerate(mkeys)}
                    del ZX
                srt = np.sort(T)[::-1]
                summ = {"S": int(len(T)), "ESS": float(T.sum() ** 2 / max((T ** 2).sum(), 1e-300)),
                        "top1_mass": float(srt[:1].sum() / T.sum()), "top4_mass": float(srt[:4].sum() / T.sum()),
                        "top8_mass": float(srt[:8].sum() / T.sum()),
                        "T_max_over_median": float(srt[0] / max(np.median(T), 1e-300))}
                FISHER_MULTI["out"] = {"est": out, "tel": tel, "summary": summ}
                if U is not None:
                    torch.save({"keys": [f"{k[0]}|{k[1]}" for k in mkeys], "rows": [int(fis[k].numel()) for k in mkeys],
                                "T": torch.from_numpy(T), "U": U, "tel": tel, "summary": summ},
                               FISHER_MULTI["dump"])
                    del U
            elif AGG == "seqnorm":           # rescale to the pooled magnitude scale is irrelevant for the allocator
                for k in fis:
                    fis[k].copy_(acc[k])
            elif AGG == "mom":
                for k in fis:
                    fis[k].copy_(torch.stack([g[k] for g in grp]).median(0).values)
            elif AGG not in ("mean", "multi"):
                raise ValueError(f"unknown fisher agg {AGG}")
        except torch.OutOfMemoryError:
            if ctx <= 128:
                raise
            oom = True                 # handled after the except block, when the traceback (and its tensors) is gone
        except _NonFinite:
            nonfin = True
        if not (oom or nonfin):
            break
        hs = loss = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if oom:
            retries.append((ctx, lscale, "oom"))
            log(f"output_fisher: OOM at ctx={ctx} -> restarting at ctx={ctx // 4}")
            ctx //= 4
        elif lscale > 1.0:             # AMP-style backoff of the static loss scale
            retries.append((ctx, lscale, "nonfinite"))
            log(f"output_fisher: non-finite grads at ctx={ctx}, scale={lscale} -> restarting at scale={lscale / 16}")
            lscale = max(lscale / 16, 1.0)
        elif ctx > 128:                # overflow without scaling: activations too large over a long context
            retries.append((ctx, lscale, "nonfinite"))
            log(f"output_fisher: non-finite grads at ctx={ctx}, scale=1 -> restarting at ctx={ctx // 4}, "
                f"scale={lscale0}")
            ctx //= 4
            lscale = lscale0           # shorter context: the original scale again (fp16 underflow protection)
        else:
            raise RuntimeError("output_fisher: non-finite gradients even at ctx=128, loss scale 1")
    PROV.setdefault("fisher_opts_log", []).append(dict(FISHER_OPTS))
    PROV["fisher_ctx"] = ctx
    PROV["fisher_loss_scale"] = lscale
    PROV["fisher_retries"] = retries
    eh.remove()
    for h in handles:
        h.remove()
    bad = [k for k, v in fis.items() if not torch.isfinite(v).all()]
    if bad:
        raise RuntimeError(f"non-finite Fisher in {len(bad)} matrices (e.g. {bad[:3]})")
    return {k: (v / (ntok[0] * lscale * lscale)).float() for k, v in fis.items()}


# ----------------------------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------------------------
@torch.no_grad()
def eval_ppl(model, windows, dev, bs=1, return_per_window=True):
    nlls = []
    for i in range(0, len(windows), bs):
        x = torch.stack(windows[i:i + bs]).to(dev)
        hs = model.model(x).last_hidden_state
        for r in range(x.shape[0]):
            nll = []
            for a in range(0, x.shape[1] - 1, 1024):   # chunked fp32 log-softmax (vocab 150k) to bound memory
                lp = F.log_softmax(model.lm_head(hs[r, a:min(a + 1024, x.shape[1] - 1)]).float(), -1)
                nll.append(-lp.gather(-1, x[r, a + 1:a + 1 + lp.shape[0]].unsqueeze(-1)).squeeze(-1))
                del lp
            nlls.append(float(torch.cat(nll).double().mean()))
        del hs
    ppl = math.exp(sum(nlls) / len(nlls))
    return (ppl, nlls) if return_per_window else ppl


def paired_bootstrap(a, b, B=10000, seed=0):
    """Mean difference (b - a) of per-window NLL with 95% CI; windows are the resampling unit."""
    a = np.asarray(a); b = np.asarray(b); d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    bs = d[idx].mean(axis=1)
    return {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "p_le0": float((bs <= 0).mean())}


# ==============================================================================================
# V13 baselines ported from the reference code (read-only clones, commits in PROVENANCE):
#   AWQ      mit-han-lab/llm-awq @ d6e797a (auto_scale.py, auto_clip.py, quantizer.py)
#   SliM-LLM Aaronhuang-778/SliM-LLM @ cfdf5ff (slim_gptq.py, utils/bitsearch.py, utils/mixed_quantizer.py)
# Differences from the references are listed in experiments/PROTOCOL_V13.md (numerics in fp32 instead of fp16,
# our calibration set / true-sequential driver, Hessians normalised per token).
# ==============================================================================================
def calib_wikitext2(tok, nsamples, seqlen, seed=0):
    # GPTQ-repo convention: train split joined by "\n\n", random windows
    import pandas as pd
    p = hf_file("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet")
    ids = tok("\n\n".join(pd.read_parquet(p)["text"].tolist()), return_tensors="pt").input_ids[0]
    rng = random.Random(seed)
    out = []
    for _ in range(nsamples):
        i = rng.randint(0, ids.numel() - seqlen - 1)
        out.append(ids[i:i + seqlen])
    return out


@torch.no_grad()
def awq_pseudo_quantize(w, n_bit, group):
    """llm-awq pseudo_quantize_tensor(zero_point=True) (fp32 arithmetic)."""
    shp, dt = w.shape, w.dtype
    w = w.float().reshape(-1, group)
    mx = w.amax(dim=1, keepdim=True); mn = w.amin(dim=1, keepdim=True)
    maxint = 2 ** n_bit - 1
    s = (mx - mn).clamp(min=1e-5) / maxint
    z = (-torch.round(mn / s)).clamp_(0, maxint)
    return ((torch.clamp(torch.round(w / s) + z, 0, maxint) - z) * s).reshape(shp).to(dt)


def awq_rtn_rows(W, bits_rows, group):
    """Per-row-bit version of awq_pseudo_quantize (rows with the same bit width share one call)."""
    W = W.float(); Q = W.clone()
    br = torch.as_tensor(bits_rows, device=W.device).view(-1)
    for b in br.unique().tolist():
        m = br == b
        if b == 0: Q[m] = 0
        elif b < 16: Q[m] = awq_pseudo_quantize(W[m], int(b), group)
    return Q


def _run_block(block, x, kw, is_attn):
    out = block(hidden_states=x, position_embeddings=kw.get("position_embeddings"),
                attention_mask=kw.get("attention_mask")) if is_attn else block(x)
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def awq_transform(model, samples, n_bit, group, dev, chunk=8):
    """AWQ scale search + clipping (llm-awq run_awq, llama/qwen2 path), applied IN PLACE as an exact
    reparametrisation (scales folded into the preceding RMSNorm / up_proj / v_proj, clipping into the weights).
    Layer inputs are the FP outputs of the previous (unquantised) layers, as in the reference."""
    mt = getattr(model.config, "model_type", "")
    if mt not in ("llama", "qwen2", "qwen3", "mistral"):
        raise NotImplementedError(f"AWQ port covers llama/qwen2-style blocks, not {mt}")
    layers = decoder_layers(model)
    offloaded = offload_engine(model) is not None
    cache = capture_layer0_inputs(model, samples, dev)
    T = cache[0][0].shape[-2]; N = len(cache)
    log_hist = []
    for li, layer in enumerate(layers):
        with resident(layer):      # V14: no-op unless the model is offloaded
            at, mlp = layer.self_attn, layer.mlp
            lin = {"q": at.q_proj, "k": at.k_proj, "v": at.v_proj, "o": at.o_proj,
                   "gate": mlp.gate_proj, "up": mlp.up_proj, "down": mlp.down_proj}
            # V14 (A43): offloaded (70B) models keep the captured features in pinned host RAM (28 GB/layer at 70B);
            # every consumer moves chunks to `dev`, so the values are unchanged.
            fdev = "cpu" if offloaded else cache[0][0].device
            feat = {k: torch.empty(N * T, lin[k].in_features, dtype=next(layer.parameters()).dtype, device=fdev,
                                   pin_memory=False) for k in ("q", "o", "gate", "down")}
            # V14 (A48): not pinned -- freed pinned blocks stay in the CUDA host cache (shmem) and the 70B AWQ job
            # was OOM-killed at 180 GB host; plain pages go back to the OS when freed.
            cur = {"i": 0}
            hs_ = [lin[k].register_forward_hook(lambda m, i, o, k=k: (feat[k][cur["i"] * T:(cur["i"] + 1) * T].copy_(i[0].reshape(T, -1)), None)[1])
                   for k in ("q", "o", "gate", "down")]
            for si in range(N):                         # FP layer outputs = next layer inputs (computed before scaling)
                cur["i"] = si
                hs, kw = cache[si]
                cache[si] = (run_layer(layer, hs, kw), kw)
            for h in hs_:
                h.remove()
            kw0 = cache[0][1]

            def search(block, linears, x, is_attn):
                if offloaded:      # chunked fp32 column mean on the GPU (no full-size abs/float copies)
                    acc = torch.zeros(x.shape[1], dtype=torch.float32, device=dev)
                    for a in range(0, x.shape[0], 16384):
                        acc += x[a:a + 16384].to(dev).abs().float().sum(0)
                    x_max = acc / x.shape[0]
                else:
                    x_max = x.abs().float().mean(0)                                   # get_act_scale
                X = x.view(N, T, -1)
                org = [_run_block(block, X[a:a + chunk].to(dev), kw0, is_attn).float() for a in range(0, N, chunk)]
                orig_w = [l_.weight.data.clone() for l_ in linears]
                best, best_r, best_s, hist = float("inf"), -1, None, []
                for r in range(20):
                    ratio = r / 20
                    sc = x_max.pow(ratio).clamp(min=1e-4).view(-1)
                    sc = sc / (sc.max() * sc.min()).sqrt()
                    for l_, w0 in zip(linears, orig_w):
                        w = w0.float() * sc.view(1, -1)
                        l_.weight.data.copy_((awq_pseudo_quantize(w, n_bit, group).float() / sc.view(1, -1)).to(w0.dtype))
                    se, cnt = 0.0, 0
                    for j, a in enumerate(range(0, N, chunk)):
                        o = _run_block(block, X[a:a + chunk].to(dev), kw0, is_attn).float()
                        se += float((org[j] - o).pow(2).sum()); cnt += o.numel()
                    loss = se / cnt
                    hist.append(loss)
                    if loss < best:
                        best, best_r, best_s = loss, ratio, sc.clone()
                    for l_, w0 in zip(linears, orig_w):
                        l_.weight.data.copy_(w0)
                if best_r == -1:
                    raise RuntimeError(f"AWQ scale search failed: {hist}")
                return best_s, best_r

            plan = [("ln_in", [lin["q"], lin["k"], lin["v"]], "q", at, True)]
            if lin["v"].weight.shape == lin["o"].weight.shape:
                plan.append(("v", [lin["o"]], "o", lin["o"], False))
            plan += [("ln_post", [lin["gate"], lin["up"]], "gate", mlp, False), ("up", [lin["down"]], "down", lin["down"], False)]
            found = [(prev, ls, fk, *search(blk, ls, feat[fk], att)) for prev, ls, fk, blk, att in plan]   # all searched unscaled
            ratios, ops = [], []
            names = {id(m): k for k, m in lin.items()}
            for prev, ls, fk, sc, ratio in found:                                    # apply_scale
                ratios.append(ratio)
                scd = sc.to(ls[0].weight.device)
                op = ("s", prev, [names[id(l_)] for l_ in ls], scd)
                _awq_apply(layer, lin, op)
                ops.append(("s", op[1], op[2], scd.detach().cpu()))
                feat[fk].div_(scd.view(1, -1).to(device=feat[fk].device, dtype=feat[fk].dtype))
            for k, fk in (("v", "q"), ("o", "o"), ("gate", "gate"), ("up", "gate"), ("down", "down")):   # auto_clip (skip q, k)
                mv = _awq_clip_layer(lin[k].weight.data, feat[fk], n_bit, group)
                _awq_apply(layer, lin, ("c", k, mv, group))
                ops.append(("c", k, mv.detach().cpu(), group))
            if offloaded:          # V14 (A46): replayable record -> restore = source files + replay, no 141 GB copy
                model._qlab_awq_ops = getattr(model, "_qlab_awq_ops", {})
                model._qlab_awq_ops[li] = ops
            log_hist.append(ratios)
            del feat
            if li % 7 == 0 or li == len(layers) - 1:
                log(f"  awq layer {li} ratios {ratios}")
    del cache
    gc.collect()
    if torch.cuda.is_available() and hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()
    PROV["awq_ratios"] = log_hist
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def _awq_apply(layer, lin, op):
    """One AWQ weight edit: ("s", prev, linear names, scales) = apply_scale; ("c", name, max_val, group) = clip.
    Used by awq_transform and by the replay in restore_weights, so both produce identical bits."""
    if op[0] == "s":
        _, prev, ls, sc = op
        ls = [lin[n] for n in ls]
        scd = sc.to(ls[0].weight.device)
        if prev == "ln_in" or prev == "ln_post":
            ln = layer.input_layernorm if prev == "ln_in" else layer.post_attention_layernorm
            ln.weight.data.copy_((ln.weight.data.float() / scd.to(ln.weight.device)).to(ln.weight.dtype))
        else:
            fc1 = lin[prev]
            fc1.weight.data[-scd.numel():].copy_((fc1.weight.data[-scd.numel():].float() / scd.view(-1, 1)).to(fc1.weight.dtype))
        for l_ in ls:
            l_.weight.data.copy_((l_.weight.data.float() * scd.view(1, -1)).to(l_.weight.dtype))
    else:
        _, k, mv, group = op
        w = lin[k].weight.data
        mv = mv.to(w.device)
        co = w.shape[0]
        wr = w.float().reshape(co, -1, group)
        wr = torch.clamp(wr, -mv.view(co, -1, 1), mv.view(co, -1, 1))
        lin[k].weight.data.copy_(wr.reshape(w.shape).to(w.dtype))


def _awq_lin(layer):
    at, mlp = layer.self_attn, layer.mlp
    return {"q": at.q_proj, "k": at.k_proj, "v": at.v_proj, "o": at.o_proj,
            "gate": mlp.gate_proj, "up": mlp.up_proj, "down": mlp.down_proj}


@torch.no_grad()
def _awq_clip_layer(w, input_feat, n_bit, group, n_grid=20, max_shrink=0.5, n_sample_token=512):
    """llm-awq auto_clip_layer -> best max |w| per (row, group), shape [rows, ngroups]."""
    co = w.shape[0]
    x = input_feat.reshape(1, input_feat.shape[0], -1, group)
    x = x[:, 0::max(1, x.shape[1] // n_sample_token)].float().to(w.device)   # max(1,.) only matters for <512 tokens
    w4 = w.float().reshape(co, 1, -1, group)
    # reference: 256 or 64 rows per batch (memory only, results identical); smaller here for long rows in fp32
    ob = next(o for o in (256, 128, 64, 32, 16, 8, 4, 2, 1) if co % o == 0 and o * x.shape[1] * w.shape[1] * 4 <= 2 ** 31)
    out = []
    for i in range(co // ob):
        wb = w4[i * ob:(i + 1) * ob]
        org_max = wb.abs().amax(dim=-1, keepdim=True)
        best_max = org_max.clone(); min_err = torch.ones_like(org_max) * 1e9
        org_out = (x * wb).sum(dim=-1)
        for s in range(int(max_shrink * n_grid)):
            mx = org_max * (1 - s / n_grid)
            cw = torch.clamp(wb, -mx, mx)
            q = awq_pseudo_quantize(cw, n_bit, group)
            err = ((x * q).sum(dim=-1) - org_out).pow(2).mean(dim=1).view(min_err.shape)
            better = err < min_err
            min_err[better] = err[better]; best_max[better] = mx[better]
        out.append(best_max)
    return torch.cat(out, 0).squeeze(1).squeeze(-1)


# ---- SliM-LLM (GPTQ-based variant): salience-determined bit allocation (SBA) over column groups + salience-weighted
# quantizer calibration (SQC), bits in {b-1, b, b+1} with equally many lower/higher groups.
@torch.no_grad()
def _slim_chol_inv_upper(H):
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)


def _slim_salience(W, Hinv, g):
    d = torch.diag(Hinv).reshape(1, -1)
    v = W ** 2 / d ** 2
    return np.array([float(v[:, a:a + g].sum()) for a in range(0, W.shape[1], g)])


def _slim_block_rtn(w, b):
    """bitsearch.block_quantize: per-row asymmetric min/max (incl. 0) RTN over the block; b == 1 -> binary."""
    if b == 1:
        z = w.mean(1, keepdim=True); s = w.abs().mean(1, keepdim=True)
        return torch.sign(w - z) * s + z
    maxq = 2 ** b - 1
    xmin = torch.minimum(w.min(1)[0], torch.zeros(1, device=w.device))
    xmax = torch.maximum(w.max(1)[0], torch.zeros(1, device=w.device))
    t = (xmin == 0) & (xmax == 0); xmin[t] = -1; xmax[t] = 1
    s = ((xmax - xmin) / maxq).unsqueeze(1); z = torch.round(-xmin / s.squeeze(1)).unsqueeze(1)
    return s * (torch.clamp(torch.round(w / s) + z, 0, maxq) - z)


def _slim_labels(sal, k):
    lab = [1] * len(sal)
    o = sal.argsort()
    for i in o[:k]:
        lab[i] = 0
    for i in o[-k:]:
        lab[i] = 2
    return lab


def _slim_sqc_fit(w, b, norm=2.4):
    """mixed_quantizer.Quantizer.fit with lambda_salience = 1 (salient + non-salient errors summed = total error)."""
    if b == 1:
        return w.abs().mean(1), w.mean(1)
    maxq = 2 ** b - 1
    xmin = torch.minimum(w.min(1)[0], torch.zeros(1, device=w.device))
    xmax = torch.maximum(w.max(1)[0], torch.zeros(1, device=w.device))
    t = (xmin == 0) & (xmax == 0); xmin[t] = -1; xmax[t] = 1
    scale = (xmax - xmin) / maxq; zero = torch.round(-xmin / scale)
    best = torch.full([w.shape[0]], float("inf"), device=w.device)
    for p in torch.cat([torch.ones(1), torch.linspace(1.0, 1.1, 51)[1:], torch.linspace(1.0, 0.9, 51)[1:]]).tolist():
        s1 = (p * xmax - p * xmin) / maxq; z1 = torch.round(-(p * xmin) / s1)
        q = s1.unsqueeze(1) * (torch.clamp(torch.round(w / s1.unsqueeze(1)) + z1.unsqueeze(1), 0, maxq) - z1.unsqueeze(1))
        err = (q - w).abs().pow(norm).sum(1)
        better = err < best
        best[better] = err[better]; scale[better] = s1[better]; zero[better] = z1[better]
    return scale, zero


def _slim_q(w, b, scale, zero):
    if b == 1:
        return torch.sign(w - zero) * scale + zero
    maxq = 2 ** b - 1
    return scale * (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero)


@torch.no_grad()
def slim_quantize(W, H_tok, X, b, g, T, percdamp=0.01):
    """W [rows, cols]; H_tok = (1/ntok) sum x x^T (ours); X = list of per-sample inputs [T, cols]; returns (Q, block_bits).
    Reference scaling of H: 2/nsamples * sum x x^T = 2*T*H_tok (sequences of length T)."""
    W = W.clone().float(); cols = W.shape[1]; dev = W.device
    H = H_tok.clone().float() * (2.0 * T)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    H[range(cols), range(cols)] += 0.01                     # get_salience mutates self.H in place (kept, as in the reference)
    nb = math.ceil(cols / g)
    # ---- SBA: activation-aware search of the number of lower/higher groups (KL of the layer output, summed tokens)
    sal = _slim_salience(W, _slim_chol_inv_upper(H.clone()), g)
    cands = list(range(1, nb // 2))
    if cands:
        err = np.zeros(len(cands))
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True
        per = max(1, int(4e9 // (W.numel() * 4)))           # candidate matrices held at once (<= ~4 GB, A39)
        try:
            for c0 in range(0, len(cands), per):
                Wt = []
                for k in cands[c0:c0 + per]:
                    lab = _slim_labels(sal, k); tmp = torch.zeros_like(W)
                    for bi, a in enumerate(range(0, cols, g)):
                        tmp[:, a:a + g] = _slim_block_rtn(W[:, a:a + g], b - 1 if lab[bi] == 0 else (b + 1 if lab[bi] == 2 else b))
                    Wt.append(tmp)
                for x in X:
                    x = x.to(dev).float()
                    lt2 = torch.log(F.softmax(x @ W.t(), dim=-1).clamp(min=1e-6))
                    for j, wt in enumerate(Wt):
                        t1 = F.softmax(x @ wt.t(), dim=-1).clamp(min=1e-6)
                        err[c0 + j] += float((t1 * (torch.log(t1) - lt2)).sum())
                    del lt2
                del Wt
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        k_best = cands[int(np.argmin(err / len(X)))]
    else:
        k_best = 0
    # ---- fasterquant: GPTQ over column groups (static, no act-order) with SQC per group. The reference recomputes
    # `dead` on the already-mutated H (none left), so dead columns are NOT zeroed there either.
    H[range(cols), range(cols)] += percdamp * torch.mean(torch.diag(H))
    Hinv = _slim_chol_inv_upper(H)
    lab = _slim_labels(_slim_salience(W, Hinv, g), k_best) if k_best else [1] * nb
    bits = [b - 1 if l == 0 else (b + 1 if l == 2 else b) for l in lab]
    Q = torch.zeros_like(W)
    for bi, a in enumerate(range(0, cols, g)):
        e = min(a + g, cols)
        W1 = W[:, a:e].clone(); Q1 = torch.zeros_like(W1); Err1 = torch.zeros_like(W1); Hinv1 = Hinv[a:e, a:e]
        scale, zero = _slim_sqc_fit(W1, bits[bi])
        for i in range(e - a):
            w = W1[:, i]; d = Hinv1[i, i]
            q = _slim_q(w, bits[bi], scale, zero)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        Q[:, a:e] = Q1
        W[:, e:] -= Err1.matmul(Hinv[a:e, e:])
    return Q, bits


def slim_matrix_bits(bits, rows, cols, g):
    """storage: per (row, group) b*g codes + fp16 scale + b-bit zero (1-bit groups: fp16 scale + fp16 mean);
    + 2 bits per group for the group bit id (shared by all rows)."""
    tot = 0.0
    for bi, a in enumerate(range(0, cols, g)):
        n = min(g, cols - a); b = bits[bi]
        tot += rows * (b * n + (32 if b == 1 else 16 + b))
    return tot + 2 * len(bits)


@torch.no_grad()
def slim_sequential(model, samples, b, g, dev):
    """Driver as in the SliM-LLM reference (run.py quant_sequential): all sublayer statistics (H, per-sample inputs)
    come from ONE pass through the not-yet-quantised layer, then every linear is quantised; the next layer's inputs are
    the quantised layer's outputs. (Not true-sequential inside a layer, unlike our GPTQ driver.)"""
    layers = decoder_layers(model)
    cache = capture_layer0_inputs(model, samples, dev)
    T = cache[0][0].shape[-2]
    alloc, tot_bits, tot_w = {}, 0.0, 0
    for li, layer in enumerate(layers):
        with resident(layer):      # V14: no-op unless the model is offloaded
            heads = [get_sub(layer, grp[0]) for grp in LINEAR_GROUPS]
            accs = [HessAcc(m.in_features, dev) for m in heads]; Xs = [[] for _ in heads]

            def mk(a, xl):
                def hk(m, i, o):
                    a.add(i[0]); xl.append(i[0].reshape(-1, i[0].shape[-1]).detach())
                return hk                                                # returns None: output untouched
            hs_ = [m.register_forward_hook(mk(a, xl)) for m, a, xl in zip(heads, accs, Xs)]
            for hs, kw in cache:
                run_layer(layer, hs, kw)
            for h in hs_:
                h.remove()
            for grp, a, X in zip(LINEAR_GROUPS, accs, Xs):
                H = a.get()
                for n in grp:
                    m = get_sub(layer, n)
                    Q, bits = slim_quantize(m.weight.data, H, X, b, g, T)
                    m.weight.data.copy_(Q.to(m.weight.dtype))
                    alloc[(li, n)] = bits
                    tot_bits += slim_matrix_bits(bits, *m.weight.shape, g); tot_w += m.weight.numel()
                X.clear(); del H
            del accs, Xs
            for si in range(len(cache)):
                hs, kw = cache[si]
                cache[si] = (run_layer(layer, hs, kw), kw)
            if li % 7 == 0 or li == len(layers) - 1:
                log(f"  slim layer {li} done")
    del cache
    return alloc, tot_bits / tot_w


# ----------------------------------------------------------------------------------------------
# V14 offload engine: models larger than the GPU (Llama-3-70B on a 96 GB RTX PRO 6000).
# Decoder layers >= n_resident keep their parameters in (pinned) host RAM. A forward pre-hook installs GPU copies
# (new Parameter objects, so autograd keeps them alive until that layer's backward), the post-hook puts the host
# Parameters back. The next layer in the current direction is prefetched on a side stream. Placement never changes an
# operation, so results are bit-identical to the resident model (gate in PLAN_V14 WP2). Per-layer drivers wrap each
# layer in resident(layer): its weights stay on the GPU for the whole step and edits are written back to the host.
# ----------------------------------------------------------------------------------------------
class OffloadEngine:
    def __init__(self, dev):
        self.dev = torch.device(dev)
        self.layers = {}                  # idx -> _LayerOffload
        self.pref = None                  # (idx, epoch, gpu tensors, event)
        self.last = None
        self.epoch = 0                    # bumped on every host write: a prefetch from an older epoch is dropped
        self.cuda = self.dev.type == "cuda"
        self.stream = torch.cuda.Stream(self.dev) if self.cuda else None
        self.stats = {"fetch": 0, "prefetch_hit": 0, "bytes": 0}

    def invalidate(self):
        self.epoch += 1
        self.pref = None
        self.last = None

    def sync(self):
        """Put every layer back on the host (after an exception inside a forward) and drop any prefetch."""
        for lo in self.layers.values():
            if lo.on_dev and not lo.pinned_resident:
                lo.uninstall()
        self.invalidate()

    def take(self, idx):
        p, self.pref = self.pref, None
        if p is None or p[0] != idx or p[1] != self.epoch:
            return None
        if self.cuda:
            cs = torch.cuda.current_stream(self.dev)
            cs.wait_event(p[3])
            for g in p[2]:
                g.record_stream(cs)
        self.stats["prefetch_hit"] += 1
        return p[2]

    def after(self, idx):
        nxt = idx + 1 if (self.last is None or idx >= self.last) else idx - 1
        self.last = idx
        lo = self.layers.get(nxt)
        if lo is None or lo.pinned_resident:
            return
        if self.cuda:
            with torch.cuda.stream(self.stream):
                g = lo.fetch()
                ev = torch.cuda.Event()
                ev.record(self.stream)
        else:
            g, ev = lo.fetch(), None
        self.pref = (nxt, self.epoch, g, ev)


class _LayerOffload:
    def __init__(self, layer, idx, eng, pin=True):
        self.layer, self.idx, self.eng, self.dev = layer, idx, eng, eng.dev
        self.slots = [(m, n) for m in layer.modules() for n, p in m._parameters.items() if p is not None]
        self.host = []
        for m, n in self.slots:
            t = m._parameters[n].data
            t = t if t.device.type == "cpu" else t.to("cpu")
            if pin and eng.cuda and not t.is_pinned():
                t = t.pin_memory()
            hp = nn.Parameter(t, requires_grad=False)
            m._parameters[n] = hp
            self.host.append(hp)
        self.nbytes = sum(hp.numel() * hp.element_size() for hp in self.host)
        self.on_dev = False
        self.pinned_resident = False      # inside resident(layer)
        layer._qlab_off = self
        self.handles = [layer.register_forward_pre_hook(self.pre), layer.register_forward_hook(self.post)]

    def fetch(self):
        self.eng.stats["fetch"] += 1; self.eng.stats["bytes"] += self.nbytes
        if not self.eng.cuda:                 # CPU (tests): a real copy, so write-back paths are exercised
            return [hp.data.clone() for hp in self.host]
        return [hp.data.to(self.dev, non_blocking=True) for hp in self.host]

    def install(self, gts):
        for (m, n), g in zip(self.slots, gts):
            m._parameters[n] = nn.Parameter(g, requires_grad=False)
        self.on_dev = True

    def uninstall(self):
        for (m, n), hp in zip(self.slots, self.host):
            m._parameters[n] = hp
        self.on_dev = False

    def pre(self, mod, args):
        if self.pinned_resident:
            return
        if self.on_dev:                   # left installed by an exception: start clean
            self.uninstall()
        g = self.eng.take(self.idx)
        self.install(g if g is not None else self.fetch())
        self.eng.after(self.idx)

    def post(self, mod, args, out):
        if not self.pinned_resident:
            self.uninstall()


@contextmanager
def resident(layer):
    """Keep an offloaded layer's weights on the GPU for a whole per-layer step; write edits back to the host.
    No-op for a layer that is not offloaded (every model that fits), so those paths stay bit-identical."""
    lo = getattr(layer, "_qlab_off", None)
    if lo is None:
        yield
        return
    eng = lo.eng
    eng.invalidate()
    if lo.on_dev:
        lo.uninstall()
    lo.install(lo.fetch())
    lo.pinned_resident = True
    try:
        yield
    finally:
        lo.pinned_resident = False
        for (m, n), hp in zip(lo.slots, lo.host):
            cur = m._parameters[n]
            if cur is not hp:
                hp.data.copy_(cur.data)
        if eng.cuda:
            torch.cuda.current_stream(eng.dev).synchronize()
        lo.uninstall()
        eng.invalidate()


def offload_engine(model):
    return getattr(model, "_qlab_eng", None)


def offload_model(model, dev, n_resident, pin=True):
    """Move decoder layers >= n_resident to host RAM behind the hooks (models already loaded, e.g. the Qwen gate)."""
    eng = OffloadEngine(dev)
    for i, layer in enumerate(decoder_layers(model)):
        if i >= n_resident:
            eng.layers[i] = _LayerOffload(layer, i, eng, pin=pin)
    model._qlab_eng = eng
    if eng.cuda:
        torch.cuda.empty_cache()
    PROV["offload"] = {"n_layers": len(decoder_layers(model)), "n_resident": n_resident,
                       "host_gb": round(sum(lo.nbytes for lo in eng.layers.values()) / 1e9, 2)}
    return eng


class _CkptLayer(nn.Module):
    """Layer-level activation checkpointing (non-reentrant) for the Fisher backward of an offloaded model: the
    recompute calls the layer again, so its offload hooks run again. Recomputation is deterministic."""
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, *a, **kw):
        # early stop off: the recompute must run the whole layer, so its post-hook frees the GPU copy
        with torch.utils.checkpoint.set_checkpoint_early_stop(False):
            return torch.utils.checkpoint.checkpoint(self.m, *a, use_reentrant=False, **kw)


@contextmanager
def layer_checkpointing(model):
    layers = decoder_layers(model)
    orig = list(layers)
    for i, l in enumerate(orig):
        layers[i] = _CkptLayer(l)
    try:
        yield
    finally:
        for i, l in enumerate(orig):
            layers[i] = l


# ---------------- V14 per-layer checkpoint format (reshard_kernel.py) ----------------
def layered_parts(name):
    """[(model_dir, manifest_entry)] of every qlab-per-layer-v14 part of `name` under the asset roots."""
    out = []
    for root in _asset_roots():
        d = os.path.join(root, name.replace("/", "__"))
        f = os.path.join(root, "qlab_assets_manifest.json")
        if os.path.isdir(d) and os.path.exists(f):
            e = json.load(open(f)).get(name)
            if e and e.get("format") == "qlab-per-layer-v14":
                out.append((d, e))
    return sorted(out, key=lambda x: x[1]["part"])


def _read_verified(path, sha, block=1 << 26):
    """Sequential large-block read of one file into memory (lesson A40) + sha256 check."""
    h = hashlib.sha256()
    buf = bytearray(os.path.getsize(path))
    mv = memoryview(buf)
    with open(path, "rb", buffering=0) as fh:
        o = 0
        while o < len(buf):
            n = fh.readinto(mv[o:o + block])
            if not n:
                raise IOError(f"short read {path} at {o}")
            h.update(mv[o:o + n]); o += n
        try:       # V14 (A46): page cache of the 141 GB input is charged to the container's memory
            os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except (OSError, AttributeError):
            pass
    if sha is not None and h.hexdigest() != sha:
        raise IOError(f"sha256 mismatch {path}")
    return bytes(buf)


def load_model_layered(name, dev=None, n_resident=None, reserve_gb=24.0, threads=8, attn="sdpa", pin=True,
                       max_layers=None):
    """Load a qlab-per-layer-v14 model: parallel sequential reads (sha-verified), layers < n_resident on the GPU,
    the rest in pinned host RAM behind the offload hooks. n_resident=None: as many as fit after reserve_gb.
    max_layers: truncate to the first k layers (dry runs only)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from safetensors.torch import load as st_load
    from concurrent.futures import ThreadPoolExecutor
    dev = torch.device(dev or DEV)
    parts = layered_parts(name)
    if not parts:
        raise FileNotFoundError(f"no qlab-per-layer-v14 parts of {name} under {_asset_roots()}")
    top = [d for d, e in parts if e.get("has_top")]
    assert len(top) == 1, f"need exactly one part with top.safetensors, got {len(top)}"
    cfg = AutoConfig.from_pretrained(top[0])
    nl = cfg.num_hidden_layers
    files = {}                                    # key -> (path, sha); key = layer idx or "top"
    for d, e in parts:
        for rel, sha in e["files"].items():
            if rel.startswith("layers/L"):
                files[int(rel[8:11])] = (os.path.join(d, rel), sha)
            elif rel == "top.safetensors":
                files["top"] = (os.path.join(d, rel), sha)
    missing = [i for i in range(nl) if i not in files]
    if missing or "top" not in files:
        raise FileNotFoundError(f"{name}: missing layers {missing[:10]} top={'top' in files}")
    if max_layers is not None:
        cfg.num_hidden_layers = nl = max_layers
    tok = AutoTokenizer.from_pretrained(top[0])
    dtype = torch.bfloat16 if (dev.type == "cpu" or torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float16
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation=attn)
    layer_b = os.path.getsize(files[0][0])
    if n_resident is None:
        if dev.type == "cuda":
            free = torch.cuda.mem_get_info(dev)[0]
            n_resident = int(max(0, free - os.path.getsize(files["top"][0]) - reserve_gb * 2**30) // layer_b)
        else:
            n_resident = nl
    n_resident = min(n_resident, nl)
    order = ["top"] + list(range(nl))
    t0 = time.time(); nbytes = [0]

    def place(key, sd):
        on_dev = key == "top" or key < n_resident
        for k, t in sd.items():
            if t.dtype != dtype and t.is_floating_point():
                raise TypeError(f"{k}: {t.dtype} != {dtype}")
            mod_name, leaf = k.rsplit(".", 1)
            m = model.get_submodule(mod_name)
            if leaf not in m._parameters:
                raise KeyError(f"unexpected tensor {k}")
            t = t.to(dev) if on_dev else (t.pin_memory() if (pin and dev.type == "cuda") else t)
            m._parameters[leaf] = nn.Parameter(t, requires_grad=False)

    def job(key):
        path, sha = files[key]
        raw = _read_verified(path, sha)
        nbytes[0] += len(raw)
        sd = st_load(raw)
        del raw
        return key, sd

    from collections import deque
    with ThreadPoolExecutor(threads) as ex:       # at most `threads` files in flight (bounded host memory)
        q, it = deque(), iter(order)
        for key in it:
            q.append(ex.submit(job, key))
            if len(q) >= threads:
                break
        while q:
            key, sd = q.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                q.append(ex.submit(job, nxt))
            place(key, sd)
            del sd
    read_s = time.time() - t0
    # buffers created on meta (rotary inv_freq): rebuild on CPU exactly as from_pretrained does, then move
    rot = model.model.rotary_emb
    model.model.rotary_emb = type(rot)(config=model.config).to(dev)
    bad = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if bad:
        raise RuntimeError(f"unmaterialised tensors: {bad[:5]}")
    model.eval()
    model.config.use_cache = False
    configure_arch(model)
    eng = OffloadEngine(dev)
    for i, layer in enumerate(decoder_layers(model)):
        if i >= n_resident:
            eng.layers[i] = _LayerOffload(layer, i, eng, pin=pin)
    model._qlab_eng = eng
    model._qlab_src = {"files": {k: v for k, v in files.items() if k != "top" and k < nl}, "threads": threads}
    PROV["model"] = {"name": name, "revision": parts[0][1].get("revision"), "dtype": str(dtype),
                     "format": "qlab-per-layer-v14", "parts": [d for d, _ in parts]}
    PROV["offload"] = {"n_layers": nl, "n_resident": n_resident, "read_gb": round(nbytes[0] / 1e9, 2),
                       "read_s": round(read_s, 1), "read_gbps": round(nbytes[0] / 1e9 / max(read_s, 1e-9), 3),
                       "host_gb": round(sum(lo.nbytes for lo in eng.layers.values()) / 1e9, 2),
                       "threads": threads, "truncated": max_layers}
    drop_host_caches()
    log(f"layered load {name}: {nbytes[0] / 1e9:.1f} GB in {read_s:.0f}s ({PROV['offload']['read_gbps']} GB/s), "
        f"{n_resident}/{nl} layers on {dev} {host_mem_str()}")
    return model, tok


SNAP_ROOT = os.environ.get("QLAB_SNAP_ROOT", "/tmp/qlab_snap")


def snapshot_weights(model, from_source=False):
    """from_source=True: the caller asserts the weights are still exactly those loaded by load_model_layered;
    the snapshot is then a reference to the (sha-verified) input files and nothing is written (V14, A46)."""
    eng = offload_engine(model)
    if from_source and eng is not None and getattr(model, "_qlab_src", None) is not None:
        ops = getattr(model, "_qlab_awq_ops", None)
        if from_source == "awq":
            assert ops is not None and len(ops) == len(decoder_layers(model)), "no complete AWQ record to replay"
        else:
            assert not ops, "weights were AWQ-transformed: use from_source='awq'"
        log(f"snapshot: source files{' + AWQ replay' if ops else ''} (no disk copy)")
        return {"__src__": model._qlab_src, "awq_ops": ops if from_source == "awq" else None}
    if eng is None:
        return {(li, n): get_sub(l, n).weight.data.detach().clone().cpu()
                for li, l in enumerate(decoder_layers(model)) for n in LINEAR_NAMES}
    # offloaded model: the snapshot does not fit in RAM -> one file per layer on local disk
    eng.sync()
    import tempfile
    root = _snap_root(sum(p.numel() * p.element_size() for p in decoder_layers(model).parameters()) / 1e9)
    d = tempfile.mkdtemp(dir=root)
    t0 = time.time()
    for li, l in enumerate(decoder_layers(model)):
        f = os.path.join(d, f"L{li:03d}.pt")
        torch.save({n: get_sub(l, n).weight.data.detach().cpu() for n in LINEAR_NAMES}, f)
        _drop_page_cache(f, sync=True)     # V14 (A44): 141 GB of dirty page cache counts against the cgroup limit
        if li % 20 == 0:
            log(f"  snapshot layer {li} {host_mem_str()}")
    drop_host_caches()
    log(f"snapshot to disk: {len(decoder_layers(model))} layers in {time.time() - t0:.0f}s {host_mem_str()}")
    return {"__disk__": d, "n": len(decoder_layers(model))}


def _fs_of(path):
    best = ("", "?")
    for ln in open("/proc/mounts"):
        _, mnt, fs = ln.split()[:3]
        if path.startswith(mnt) and len(mnt) >= len(best[0]):
            best = (mnt, fs)
    return best[1]


def _snap_root(need_gb):
    """First candidate on a real disk (not RAM-backed) with room for the snapshot (V14, A44)."""
    import shutil
    for c in (SNAP_ROOT, "/var/tmp/qlab_snap", "/root/qlab_snap"):
        try:
            os.makedirs(c, exist_ok=True)
            fs, free = _fs_of(os.path.realpath(c)), shutil.disk_usage(c).free / 1e9
        except OSError:
            continue
        log(f"snapshot root candidate {c}: fs={fs} free={free:.0f} GB need={need_gb:.0f} GB")
        if fs not in ("tmpfs", "ramfs") and free > need_gb * 1.1:
            return c
    raise RuntimeError("no disk location for the weight snapshot")


def drop_host_caches():
    """Best effort: write back and drop clean page cache (needs root; ignored otherwise). V14 (A46)."""
    try:
        os.sync()
        with open("/proc/sys/vm/drop_caches", "w") as fh:
            fh.write("1\n")
        return True
    except OSError:
        return False


def _drop_page_cache(path, sync=False):
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            if sync:
                os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (OSError, AttributeError):
        pass


def host_mem_str():
    """RSS of this process and the container cgroup's charged memory (page cache included), in GB."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        cur = None
        for f in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
            if os.path.exists(f):
                cur = int(open(f).read()) / 1e9
                break
        st = {}
        if os.path.exists("/sys/fs/cgroup/memory.stat"):
            for ln in open("/sys/fs/cgroup/memory.stat"):
                k, v = ln.split()
                if k in ("anon", "file", "file_dirty", "file_writeback", "shmem", "unevictable"):
                    st[k] = round(int(v) / 1e9, 1)
        return f"[maxrss {rss:.1f} GB, cgroup {cur if cur is None else round(cur, 1)} GB {st}]"
    except Exception as e:
        return f"[mem n/a {e}]"


def restore_weights(model, snap):
    if "__src__" in snap:
        from safetensors.torch import load as st_load
        from concurrent.futures import ThreadPoolExecutor
        eng = offload_engine(model)
        eng.sync()
        layers, src = decoder_layers(model), snap["__src__"]
        t0 = time.time()

        def rd(li):
            path, sha = src["files"][li]
            return li, st_load(_read_verified(path, sha))
        from collections import deque
        with ThreadPoolExecutor(src["threads"]) as ex:     # at most `threads` layers in flight
            q, it = deque(), iter(range(len(layers)))
            for li in it:
                q.append(ex.submit(rd, li))
                if len(q) >= src["threads"]:
                    break
            while q:
                li, sd = q.popleft().result()
                nxt = next(it, None)
                if nxt is not None:
                    q.append(ex.submit(rd, nxt))
                pre = f"model.layers.{li}."
                for k, t in sd.items():
                    assert k.startswith(pre), k
                    mod_name, leaf = k[len(pre):].rsplit(".", 1)
                    prm = layers[li].get_submodule(mod_name)._parameters[leaf]
                    prm.data.copy_(t.to(prm.device))
                del sd
                if snap.get("awq_ops"):
                    with resident(layers[li]):     # replay on the same device as the original transform
                        for op in snap["awq_ops"][li]:
                            _awq_apply(layers[li], _awq_lin(layers[li]), op)
        eng.invalidate()
        log(f"restore from source files: {time.time() - t0:.0f}s {host_mem_str()}")
        return
    if "__disk__" in snap:
        eng = offload_engine(model)
        eng.sync()
        for li, l in enumerate(decoder_layers(model)):
            f = os.path.join(snap["__disk__"], f"L{li:03d}.pt")
            sd = torch.load(f)
            for n, w in sd.items():
                m = get_sub(l, n)
                m.weight.data.copy_(w.to(m.weight.device))
            del sd
            _drop_page_cache(f)
        eng.invalidate()
        return
    for (li, n), w in snap.items():
        get_sub(decoder_layers(model)[li], n).weight.data.copy_(w.to(get_sub(decoder_layers(model)[li], n).weight.device))


def finish(extra=None):
    PROV["device"] = device_info()
    PROV["wall_seconds"] = time.time() - T0
    if extra:
        PROV.update(extra)
    dump_json("provenance.json", PROV)
    log("DONE")
