"""Document-hash splits from C4 English train (CONTRACT section 5). Final test sets are never read here.
bucket = sha256(text) mod 4: {0,1} calibration, 2 dev, 3 mechanism holdout -> splits are disjoint for every seed.
Within a bucket documents are ordered by sha256(f"{seed}:{doc_hash}") and the first documents with >= seq_len tokens
are taken (truncated to exactly seq_len tokens, one sequence per document)."""
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))
import lmio  # noqa: E402

C4_FILES = ["allenai/c4/en/c4-train.00000-of-01024.json", "allenai/c4/en/c4-train.00001-of-01024.json"]
BUCKET = {"cal": (0, 1), "dev": (2,), "mech": (3,)}
OOD = {"code": ("codeparrot/codeparrot-clean-valid/file-000000000001.json", "content"),
       "wiki_vi": ("wikimedia/wikipedia/20231101.vi/train-00000-of-00004.parquet", "text"),
       "wiki_de": ("wikimedia/wikipedia/20231101.de/train-00000-of-00020.parquet", "text")}


def _h(s):
    return hashlib.sha256(s.encode("utf-8", "ignore")).hexdigest()


def _c4_candidates(max_docs=120_000, min_chars=1200):
    seen = set()
    out = []
    for rel in C4_FILES:
        p = lmio.find_data(rel)
        if p is None:
            continue
        with open(p) as f:
            for line in f:
                t = json.loads(line)["text"]
                if len(t) < min_chars:
                    continue
                h = _h(t)
                if h in seen:
                    continue
                seen.add(h)
                out.append((h, t))
                if len(out) >= max_docs:
                    return out
    return out


def build_splits(tok, seed, n=None, seq_len=512, smoke=False, vocab=None):
    """Returns {split: {"ids": LongTensor[n_s, seq_len], "doc": [doc_hash...]}} plus "manifest"."""
    n = n or {"cal": 256, "dev": 128, "mech": 128}
    cands = [] if smoke else _c4_candidates()
    if not cands:
        if not smoke:
            lmio.fail("missing asset allenai/c4 train shards (qtri-asset-data)")
        g = torch.Generator().manual_seed(seed)
        res = {}
        for i, (s, k) in enumerate(n.items()):
            ids = torch.randint(3, vocab - 1, (k, seq_len), generator=g)
            res[s] = {"ids": ids, "doc": [_h(f"smoke:{s}:{seed}:{j}") for j in range(k)]}
        res["manifest"] = {"source": "synthetic-smoke", "seed": seed}
        return res
    res = {}
    for s, k in n.items():
        pool = [(h, t) for h, t in cands if int(h[:8], 16) % 4 in BUCKET[s]]
        pool.sort(key=lambda x: _h(f"{seed}:{x[0]}"))
        ids, docs = [], []
        for h, t in pool:
            x = tok(t, add_special_tokens=False)["input_ids"]
            if len(x) >= seq_len:
                ids.append(x[:seq_len]); docs.append(h)
                if len(ids) == k:
                    break
        if len(ids) < k:
            lmio.fail(f"insufficient C4 docs for split {s}: {len(ids)}/{k}")
        res[s] = {"ids": torch.tensor(ids, dtype=torch.long), "doc": docs}
    allh = [d for s in n for d in res[s]["doc"]]
    assert len(set(allh)) == len(allh), "document leakage across splits"
    res["manifest"] = {"source": "c4-en-train shards 0,1", "seed": seed, "seq_len": seq_len,
                       "n": n, "split_sha": {s: lmio.sha16("".join(res[s]["doc"])) for s in n}}
    return res


def ood_docs(tok, name, n=128, seq_len=512, seed=17):
    """Optional OOD dev slice; returns None if the asset is absent (required:false)."""
    rel, field = OOD[name]
    p = lmio.find_data(rel)
    if p is None:
        return None
    if p.endswith(".parquet"):
        import pandas as pd
        texts = pd.read_parquet(p, columns=[field])[field].tolist()[:50_000]
    else:
        texts = []
        with open(p) as f:
            for line in f:
                texts.append(json.loads(line)[field])
                if len(texts) >= 50_000:
                    break
    order = sorted(range(len(texts)), key=lambda i: _h(f"{seed}:{_h(texts[i])}"))
    ids, docs = [], []
    for i in order:
        x = tok(texts[i], add_special_tokens=False)["input_ids"]
        if len(x) >= seq_len:
            ids.append(x[:seq_len]); docs.append(_h(texts[i]))
            if len(ids) == n:
                break
    if not ids:
        return None
    return {"ids": torch.tensor(ids, dtype=torch.long), "doc": docs}
