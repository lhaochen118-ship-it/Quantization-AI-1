# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh claude/adoring-knuth-kq9at3, đường dẫn research/shared/lmio.py (blob 9e80976), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
"""Shared LLM I/O for V17.5 (CKVC) and V17.6 (CellGuard): asset discovery, model loading, document sampling.
Pure infrastructure: no track-specific logic. Works on Kaggle (offline datasets or internet) and locally."""
import os, glob, json, hashlib, random, time

INPUT_ROOT = os.environ.get("QR_INPUT_ROOT", "/kaggle/input")


def asset_roots():
    man = sorted(glob.glob(INPUT_ROOT + "/**/qlab_assets_manifest.json", recursive=True))
    return [os.path.dirname(m) for m in man]


def find_asset(rel):
    """rel like 'Qwen__Qwen3-1.7B-Base' or 'allenai__c4/en/c4-train.00000-of-01024.json'"""
    for r in asset_roots():
        p = os.path.join(r, rel)
        if os.path.exists(p):
            return p
    return None


def sha16(s):
    return hashlib.sha256(s.encode("utf-8", "ignore") if isinstance(s, str) else s).hexdigest()[:16]


def load_model(model_id, dtype="float32", device="cpu", attn=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    local = find_asset(model_id.replace("/", "__"))
    src = local or model_id
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(src)
    kw = dict(dtype=getattr(torch, dtype))
    if attn:
        kw["attn_implementation"] = attn
    if device != "cpu":
        kw["device_map"] = device       # load shards straight to GPU (T4 load took 10-12 min via CPU)
    model = AutoModelForCausalLM.from_pretrained(src, **kw).to(device).eval()
    prov = {"model_id": model_id, "source": "asset" if local else "hub", "load_s": round(time.time() - t0, 1),
            "dtype": dtype, "device": device,
            "revision": getattr(model.config, "_commit_hash", None),
            "config_sha": sha16(json.dumps(model.config.to_dict(), sort_keys=True, default=str))}
    return model, tok, prov


def _iter_jsonl(path, limit):
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            yield json.loads(line)["text"]


def c4_docs(split, n, min_tokens, tok, seed, max_scan=20000, exclude=()):
    """n documents from C4 `split` ('train'|'validation') with >= min_tokens tokens, seeded, document-hash split.
    Returns list of (doc_hash, token_ids[:min_tokens])."""
    rel = {"train": "allenai__c4/en/c4-train.00000-of-01024.json",
           "validation": "allenai__c4/en/c4-validation.00000-of-00008.json"}[split]
    p = find_asset(rel)
    if p is None:
        from datasets import load_dataset   # internet fallback
        it = (r["text"] for r in load_dataset("allenai/c4", "en", split=split, streaming=True).take(max_scan))
    else:
        it = _iter_jsonl(p, max_scan)
    texts = list(it)
    rng = random.Random(seed)
    rng.shuffle(texts)
    out, ex = [], set(exclude)
    for t in texts:
        h = sha16(t)
        if h in ex:
            continue
        ids = tok(t, add_special_tokens=False)["input_ids"]
        if len(ids) >= min_tokens:
            out.append((h, ids[:min_tokens]))
        if len(out) >= n:
            break
    return out


def concat_docs(split, n, seqlen, tok, seed, max_scan=20000, exclude=()):
    """n windows of exactly seqlen tokens built by concatenating shuffled documents (EOS separated); the window
    id hashes its member documents. Used when long single documents are scarce."""
    rel = {"train": "allenai__c4/en/c4-train.00000-of-01024.json",
           "validation": "allenai__c4/en/c4-validation.00000-of-00008.json"}[split]
    p = find_asset(rel)
    texts = list(_iter_jsonl(p, max_scan))
    rng = random.Random(seed)
    rng.shuffle(texts)
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    out, buf, hs, ex = [], [], [], set(exclude)
    for t in texts:
        h = sha16(t)
        if h in ex:
            continue
        buf += tok(t, add_special_tokens=False)["input_ids"] + [eos]
        hs.append(h)
        while len(buf) >= seqlen:
            out.append((sha16("|".join(hs)), buf[:seqlen], list(hs)))
            buf, hs = buf[seqlen:], []
            if len(out) >= n:
                return out
    return out


def _part(rows, part):
    """disjoint halves by text hash (part 0 = fit, 1 = eval); None keeps all rows"""
    return rows if part is None else [r for r in rows if int(sha16(r), 16) % 2 == part]


def gsm8k_windows(n, seqlen, tok, seed, part=None):
    p = find_asset("openai__gsm8k/main/train-00000-of-00001.parquet")
    import pandas as pd
    df = pd.read_parquet(p)
    rows = _part([q + "\n" + a for q, a in zip(df["question"], df["answer"])], part)
    random.Random(seed).shuffle(rows)
    eos = tok.eos_token_id or 0
    out, buf = [], []
    for t in rows:
        buf += tok(t, add_special_tokens=False)["input_ids"] + [eos]
        while len(buf) >= seqlen:
            out.append((sha16(str(buf[:16])), buf[:seqlen]))
            buf = buf[seqlen:]
            if len(out) >= n:
                return out
    return out


def code_windows(n, seqlen, tok, seed, part=None):
    """Code-domain shift set: offline asset code__codeparrot-clean-valid.jsonl first, else internet; [] if unavailable."""
    ap = find_asset("code__codeparrot-clean-valid.jsonl")
    if ap:
        rows = _part(list(_iter_jsonl(ap, 4000)), part)
        random.Random(seed).shuffle(rows)
        eos = tok.eos_token_id or 0
        out, buf = [], []
        for t in rows:
            buf += tok(t, add_special_tokens=False)["input_ids"] + [eos]
            while len(buf) >= seqlen:
                out.append((sha16(str(buf[:16])), buf[:seqlen]))
                buf = buf[seqlen:]
                if len(out) >= n:
                    return out, "codeparrot/codeparrot-clean-valid(asset)"
        if out:
            return out, "codeparrot/codeparrot-clean-valid(asset)"
    cands = [("codeparrot/codeparrot-clean-valid", None, "content"), ("bigcode/the-stack-smol", "data/python", "content")]
    for name, cfg, field in cands:
        try:
            from datasets import load_dataset
            kw = {"data_dir": cfg} if cfg else {}
            ds = load_dataset(name, split="train", streaming=True, **kw).take(4000)
            rows = _part([r[field] for r in ds], part)
            random.Random(seed).shuffle(rows)
            eos = tok.eos_token_id or 0
            out, buf = [], []
            for t in rows:
                buf += tok(t, add_special_tokens=False)["input_ids"] + [eos]
                while len(buf) >= seqlen:
                    out.append((sha16(str(buf[:16])), buf[:seqlen]))
                    buf = buf[seqlen:]
                    if len(out) >= n:
                        return out, name
            if out:
                return out, name
        except Exception as e:   # noqa: BLE001 -- record and try next source
            print("code source failed", name, repr(e)[:200], flush=True)
    return [], None


def env_info():
    import platform
    info = {"python": platform.python_version(), "host_cpus": os.cpu_count()}
    try:
        import torch, transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__,
                    cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as e:  # noqa: BLE001
        info["err"] = repr(e)
    return info
