"""Shared helpers for the CCIPQ track (Branch C, V0.4). Clean-room: written for this track; no imports from other tracks.
Hashing / split helpers follow the generic pattern of tracks/cdq/code/cdq/common.py (sha16 + rank split), re-written
here rather than imported (clean-room contract, tracks/CONTRACT.md §1)."""
import hashlib
import json
import os
import time

import numpy as np


def sha16(x):
    if not isinstance(x, (bytes, bytearray)):
        x = str(x).encode("utf-8", "ignore")
    return hashlib.sha256(x).hexdigest()[:16]


def sha256_file(p, n=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def stable_int(*parts):
    """Deterministic 63-bit integer from arbitrary parts (seed derivation; never Python hash())."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:15], 16)


def rng(*parts):
    return np.random.default_rng(stable_int(*parts))


def rank_split(keys, namespace, quotas):
    """Assign each key to a split by SHA-256 rank within `namespace`. quotas = [(split, fraction), ...] summing to 1.
    Returns dict key -> split. Deterministic, independent of input order."""
    ks = sorted(set(keys), key=lambda k: sha16(f"{namespace}:{k}"))
    n = len(ks)
    out, i = {}, 0
    bounds = []
    acc = 0.0
    for name, fr in quotas:
        acc += fr
        bounds.append((name, int(round(acc * n))))
    for name, hi in bounds:
        while i < hi:
            out[ks[i]] = name
            i += 1
    while i < n:  # rounding remainder
        out[ks[i]] = quotas[-1][0]
        i += 1
    return out


def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=_np_default) + "\n")
        f.flush()


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_np_default)
    os.replace(tmp, path)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class Timer:
    def __init__(self):
        self.t0 = time.time()
        self.marks = {}

    def mark(self, k):
        self.marks[k] = round(time.time() - self.t0, 2)
        return self.marks[k]


def entropy(p, axis=-1):
    p = np.asarray(p, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, -p * np.log(p), 0.0)
    return t.sum(axis=axis)


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).statistic)
