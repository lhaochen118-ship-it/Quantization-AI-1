"""Batch-size fallback: find the largest batch that fits, fastest-first (owner request 2026-12-13).

Usage (inside a GPU job):
    from bs_fallback import run_with_fallback
    out = run_with_fallback(lambda bs: step(bs), key="qwen0.5b-calib-fwd")

Tries candidates in descending order (512, 500, 450, 400, ...); on CUDA OOM frees memory and tries the next.
The working size is cached per (key, GPU name, total memory) in $BS_CACHE (default /kaggle/working/bs_cache.json,
else ./bs_cache.json) so later calls/shards start at the known-good size. Numerical results must not depend on
batch size (reductions over the batch must be order-independent or recomputed per item); callers own that.
"""
import json, os

DEFAULT = (512, 500, 450, 400, 350, 300, 256, 224, 200, 160, 128, 100, 96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1)


def _cache_path():
    p = os.environ.get("BS_CACHE")
    if p:
        return p
    return "/kaggle/working/bs_cache.json" if os.path.isdir("/kaggle/working") else "bs_cache.json"


def _device_tag():
    try:
        import torch
        if torch.cuda.is_available():
            pr = torch.cuda.get_device_properties(0)
            return f"{pr.name}|{pr.total_memory // 2**20}MiB"
    except Exception:
        pass
    return "cpu"


def _is_oom(e):
    if type(e).__name__ in ("OutOfMemoryError",):
        return True
    m = str(e).lower()
    return "out of memory" in m or "cuda error: out of memory" in m or "cublas_status_alloc_failed" in m


def _free():
    try:
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load():
    try:
        return json.load(open(_cache_path()))
    except Exception:
        return {}


def _save(c):
    try:
        json.dump(c, open(_cache_path(), "w"), indent=1)
    except Exception:
        pass


def run_with_fallback(fn, key, candidates=DEFAULT, max_bs=None, log=print):
    """Call fn(bs) with the largest bs that does not OOM. Returns (result, bs)."""
    tag = f"{key}|{_device_tag()}"
    cache = _load()
    cands = [b for b in candidates if (max_bs is None or b <= max_bs)]
    if tag in cache:
        cands = [b for b in cands if b <= cache[tag]] or cands[-1:]
    last = None
    for bs in cands:
        try:
            out = fn(bs)
            if cache.get(tag) != bs:
                cache[tag] = bs
                _save(cache)
            log(f"[bs_fallback] {key}: bs={bs} OK")
            return out, bs
        except Exception as e:  # noqa: BLE001
            if not _is_oom(e):
                raise
            last = e
            log(f"[bs_fallback] {key}: bs={bs} OOM -> next")
            _free()
    raise RuntimeError(f"[bs_fallback] {key}: OOM even at bs={cands[-1]}") from last


def iter_batches(items, fn, key, candidates=DEFAULT, log=print):
    """Process a list in chunks with the largest feasible chunk size; shrinks mid-stream on OOM."""
    out, i, cap = [], 0, None
    while i < len(items):
        def step(bs):
            return fn(items[i:i + bs])
        res, bs = run_with_fallback(step, key, candidates, max_bs=cap, log=log)
        out.append(res)
        i += bs
        cap = bs
    return out
