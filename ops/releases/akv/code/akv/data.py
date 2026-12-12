"""Document sources and hash splits (plan §06, CONTRACT §5). Nothing here touches any final test split.
  dev  : C4 train shard 00000, sha256(text) % 4 == 2  (fit = 0/1, 3 reserved)
  mech : C4 validation shard 00001 (dedicated mechanism holdout, different shard)
  synth: synthetic random key-value associative lookup, generated in code (seeded)
  shift: mech doc prefix + out-of-distribution continuation (wikipedia de / code / other C4 doc) for K06."""
import hashlib
import json
import os
import random
import sys

FILES = {"dev": "allenai/c4/en/c4-train.00000-of-01024.json", "fit": "allenai/c4/en/c4-train.00000-of-01024.json",
         "mech": "allenai/c4/en/c4-validation.00001-of-00008.json"}
SHIFT_FILES = [[f"wikimedia/wikipedia/20231101.de/train-00000-of-{k:05d}.parquet" for k in range(1, 65)],
               ["codeparrot/codeparrot-clean-valid/file-000000000001.json"]]


def _lmio():
    from .model_io import _shared_dir
    sys.path.insert(0, _shared_dir())
    import lmio
    return lmio


def h16(text):
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()[:16]


def _split_ok(split, h):
    r = int(h, 16) % 4
    return {"dev": r == 2, "fit": r in (0, 1), "mech": True}[split]


def _smoke_text(seed, n_chars):
    rng = random.Random(seed)
    words = ["the", "cache", "value", "key", "model", "token", "river", "stone", "light", "number", "seven"]
    return " ".join(rng.choice(words) for _ in range(n_chars // 5))


def docs(split, n, T, tok, smoke=False, skip=0):
    """First n eligible docs (file order) with >= T tokens, truncated to T. Returns [{'id','src','ids'}]."""
    if n <= 0:
        return []
    if smoke:
        return [{"id": h16(f"smoke{split}{i}"), "src": f"smoke-{split}", "ids": tok.encode(_smoke_text(i + 99 * len(split), 6 * T))[:T]}
                for i in range(skip, skip + n)]
    lmio = _lmio()
    path = lmio.find_data(FILES[split])
    if path is None:
        lmio.fail(f"missing asset {FILES[split]}")
    out, seen = [], 0
    with open(path) as f:
        for line in f:
            text = json.loads(line)["text"]
            if len(text) < 3 * T:
                continue
            hh = h16(text)
            if not _split_ok(split, hh):
                continue
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) < T:
                continue
            seen += 1
            if seen <= skip:
                continue
            out.append({"id": hh, "src": f"c4-{split}", "ids": ids[:T]})
            if len(out) >= n:
                break
    if len(out) < n:
        lmio.fail(f"only {len(out)} {split} docs with >= {T} tokens (need {n})")
    return out


def synth_kv(n, T, tok, seed=17):
    """Random key-value associative lookup documents: 'key <k> : value <v>' lines, queries re-ask earlier keys."""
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
                if len(ids) >= T:
                    break
        out.append({"id": h16(text), "src": "synth-kv", "ids": ids[:T], "n_pairs": len(pairs)})
    return out


def shift_docs(base, T, tok, smoke=False):
    """For each base doc: first half tokens of base + second half from an OOD source (task/language shift)."""
    half = T // 2
    pool = []
    if not smoke:
        lmio = _lmio()
        for cands in SHIFT_FILES:
            rel, p = cands[0], None
            for rel in cands:
                p = lmio.find_data(rel)
                if p is not None:
                    break
            if p is None:
                continue
            try:
                if p.endswith(".parquet"):
                    import pyarrow.parquet as pq
                    col = pq.read_table(p, columns=["text"]).column("text").to_pylist()[:4000]
                    pool += [("wiki-de", t) for t in col if len(t) > 3 * half][:len(base)]
                else:
                    with open(p) as f:
                        for line in f:
                            t = json.loads(line).get("content", "")
                            if len(t) > 3 * half:
                                pool.append(("code", t))
                            if sum(1 for s, _ in pool if s == "code") >= len(base):
                                break
            except Exception as e:  # noqa: BLE001
                print(f"shift source {rel} unreadable: {e!r}", flush=True)
    out = []
    for i, d in enumerate(base):
        if pool:
            src, t = pool[i % len(pool)]
            tail = tok.encode(t, add_special_tokens=False)[: T - half]
        else:
            src, tail = "c4-other", base[(i + 1) % len(base)]["ids"][half:]
        if len(tail) < T - half:
            tail = (tail + base[(i + 1) % len(base)]["ids"])[: T - half]
        out.append({"id": h16(d["id"] + src), "src": f"shift-{src}", "ids": d["ids"][:half] + tail, "shift_at": half})
    return out
