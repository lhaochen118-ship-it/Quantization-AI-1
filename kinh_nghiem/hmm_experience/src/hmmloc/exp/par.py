"""Exact intra-job parallelism for calibration grid searches (research/reports/CHIEN_LUOC_CHIA_VIEC.md, tầng C3).
pmap(fn, items) == [fn(x) for x in items] (same order, same values): with HMMLOC_PAR = n > 1 the items are evaluated by a
FORK pool, so workers inherit the already-loaded episodes / similarity matrices copy-on-write (no reload, no pickling of
data; only the small results travel back). Every grid point is an independent deterministic HMM run, and the caller
still picks the minimum by iterating in the original order -> the selection is identical to the serial loop.
Set OMP_NUM_THREADS so that HMMLOC_PAR x threads <= vCPU (the CPU runner does this)."""
import os

_FN = None
_ITEMS = None


def _call(i):
    return _FN(_ITEMS[i])


def workers():
    return max(1, int(os.environ.get("HMMLOC_PAR", "1")))


def _oom_first():
    """Worker initializer: make the kernel's OOM killer pick a WORKER, never the parent (raising the score is allowed
    without privileges). A killed worker is then detected below instead of hanging the session (ISSUES A92)."""
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass


def pmap(fn, items):
    """[fn(x) for x in items], evaluated by a fork pool of HMMLOC_PAR workers. If a worker dies (e.g. OOM-killed:
    multiprocessing.Pool then waits forever, A92), the finished results are kept and the REMAINING items are evaluated
    again with half the workers (down to the serial loop in the parent). Every item is an independent deterministic
    computation, so the returned list is identical whatever the number of workers or retries."""
    global _FN, _ITEMS
    items = list(items); n = min(workers(), len(items))
    if n <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp, sys
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    out, todo = [None] * len(items), list(range(len(items)))
    _FN, _ITEMS = fn, items
    try:
        while todo and n > 1:
            futs = {}
            try:
                with ProcessPoolExecutor(n, mp_context=mp.get_context("fork"), initializer=_oom_first) as ex:
                    futs = {i: ex.submit(_call, i) for i in todo}
                    for i in todo:
                        out[i] = futs[i].result()
                todo = []
            except BrokenProcessPool:
                done = [i for i, f in futs.items() if f.done() and not f.cancelled() and f.exception() is None]
                for i in done:
                    out[i] = futs[i].result()
                todo = [i for i in todo if i not in set(done)]
                print(f"[par] a worker died (likely OOM); {len(todo)} items left, workers {n} -> {n // 2}",
                      file=sys.stderr, flush=True)
                n = n // 2
        for i in todo:                                  # serial fallback in the parent
            out[i] = fn(items[i])
        return out
    finally:
        _FN = _ITEMS = None


def argmin_first(grid, values):
    """(value, *grid_point) of the FIRST strict minimum in grid order — the exact rule of the serial loops."""
    best = None
    for g, v in zip(grid, values):
        if best is None or v < best[0]:
            best = (v,) + tuple(g)
    return best
