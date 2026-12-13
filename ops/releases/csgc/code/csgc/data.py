"""Fresh document splits for CSGC-KV (split rule csgc-split-v1, A0-01 firewall). Disjoint from all AKV evidence.

Source: allenai/c4 en/c4-validation.00000-of-00008.json — a shard AKV never read (AKV: c4-train.00000 for fit/dev,
c4-validation.00001 for mech, plus synthetic seeds 17/29). doc id = sha256(text)[:16] (the AKV id convention, so
overlap is checkable). Exclusion: every doc id appearing in any tracks/akv results docs.json / static_calib.json
(frozen list in frozen_splits.json). Eligibility: len(text) >= 3*T chars and >= T+1 tokens under the model's own
tokenizer. Bucket = int(sha256('csgc-v1|'+text)) % 3 -> 0 fit / 1 val / 2 heldout; first n per bucket in file order.
WikiText-2 (validation) NLL windows and synthetic key-value retrieval docs (seed 5003, never used by AKV) are
additional evaluation-only sets. synth_kv is copied from tracks/akv/code/akv/data.py (read-only reuse)."""
import gzip
import hashlib
import json
import random

C4_FILE = "allenai/c4/en/c4-validation.00000-of-00008.json"
WIKI_FILE = "Salesforce/wikitext/wikitext-2-raw-v1/validation-00000-of-00001.parquet"
SALT = "csgc-v1|"
SPLITS = ("fit", "val", "heldout")
RET_SEED = 5003


def h16(text):
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()[:16]


def bucket(text):
    return int(hashlib.sha256((SALT + text).encode("utf-8", "ignore")).hexdigest(), 16) % 3


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def select_docs(path, tok, T, n_per_split, exclude=(), skip_ids=()):
    """Deterministic fresh split. Returns {split: [{'id','src','ids'(T+1 tokens),'sha256'}]} and scan stats."""
    exclude, skip_ids = set(exclude), set(skip_ids)
    out = {s: [] for s in SPLITS}
    st = {"scanned": 0, "too_short": 0, "excluded_old_akv": 0, "skipped_reserved": 0}
    with _open(path) as f:
        for line in f:
            text = json.loads(line)["text"]
            st["scanned"] += 1
            if len(text) < 3 * T:
                st["too_short"] += 1
                continue
            hid = h16(text)
            if hid in exclude:
                st["excluded_old_akv"] += 1
                continue
            if hid in skip_ids:
                st["skipped_reserved"] += 1
                continue
            sp = SPLITS[bucket(text)]
            if len(out[sp]) >= n_per_split:
                if all(len(v) >= n_per_split for v in out.values()):
                    break
                continue
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) < T + 1:
                st["too_short"] += 1
                continue
            out[sp].append({"id": hid, "src": f"c4val0-{sp}", "ids": ids[: T + 1],
                            "sha256": hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()})
    return out, st


def wiki_windows(path, tok, T, n):
    import pyarrow.parquet as pq
    txt = "\n".join(pq.read_table(path, columns=["text"]).column("text").to_pylist())
    ids = tok.encode(txt, add_special_tokens=False)
    return [{"id": f"wt2val-{i}", "src": "wikitext2-val", "ids": ids[i * T: i * T + T + 1]} for i in range(n)
            if (i + 1) * T + 1 <= len(ids)]


def synth_kv(n, T, tok, seed=RET_SEED):
    """Random key-value associative lookup docs (verbatim logic of akv/data.py synth_kv; fresh seed)."""
    out = []
    for i in range(n):
        rng = random.Random(seed * 1000 + i)
        pairs, lines = [], []
        alpha = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        while True:
            k = "".join(rng.choice(alpha) for _ in range(6))
            v = str(rng.randint(1000, 9999))
            pairs.append((k, v))
            lines.append(f"key {k} : value {v}.")
            if len(pairs) % 8 == 0:
                qk, qv = rng.choice(pairs)
                lines.append(f"Question: what is the value of key {qk}? Answer: {qv}.")
            text = "\n".join(lines)
            if len(lines) % 16 == 0:
                ids = tok.encode(text, add_special_tokens=False)
                if len(ids) >= T + 1:
                    break
        out.append({"id": h16(text), "src": "synth-kv", "ids": ids[: T + 1], "answer_mask": _answer_mask(text, tok, T + 1)})
    return out


def _answer_mask(text, tok, n):
    """1 at token positions that overlap an answer value after 'Answer: ' (retrieval probe targets), via offsets."""
    import re
    spans = [m.span(1) for m in re.finditer(r"Answer: (\d+)", text)]
    try:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"][:n]
    except Exception:  # tokenizer without offsets (smoke ByteTok): character == token
        offs = [(i, i + 1) for i in range(min(n, len(text)))]
    return [int(any(a < e and b > s0 for s0, e in spans)) for a, b in offs]
