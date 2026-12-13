"""CCIPQ track entry point: python run.py '<cfg json>' (tracks/CONTRACT.md §3).
Nodes: C0-01 (novelty audit record), C0-02 (benchmark + estimator spec validation), C1-01 (CPU synthetic
falsification), C2-01 (Qwen2.5-0.5B W3A16 source-stratified micro-pilot; GPU, prepared, not launched by this agent)."""
import os

# single-threaded BLAS per worker process (CPU jobs parallelise over worlds; oversubscription made them 100x slower)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _shared_dir():
    for c in (os.path.join(os.path.dirname(os.path.dirname(HERE)), "shared"), os.path.join(os.path.dirname(HERE), "shared"),
              os.path.join(HERE, "shared")):
        if os.path.exists(os.path.join(c, "lmio.py")):
            return c
    return os.path.join(os.path.dirname(os.path.dirname(HERE)), "shared")


sys.path.insert(0, _shared_dir())
import lmio  # noqa: E402

NODES = ("C0-01", "C0-02", "C1-01", "C2-01")


def _world_worker(args):
    seed, out, mode, lam = args
    from ccipq import c1
    sub = os.path.join(out, "worlds", str(seed))
    os.makedirs(sub, exist_ok=True)
    done = os.path.join(sub, "DONE")
    if not os.path.exists(done):
        for f in os.listdir(sub):
            os.remove(os.path.join(sub, f))
        c1.run_world(seed, sub, mode, lam_sel=lam)
        open(done, "w").write("ok")
    return seed


def run_worlds(seeds, out, mode, lam, workers):
    """Parallel over worlds (one process per world, single-threaded); per-world dirs merged afterwards."""
    from multiprocessing import get_context
    args = [(s, out, mode, lam) for s in seeds]
    n = 0
    if workers <= 1:
        for a in args:
            _world_worker(a)
            n += 1
            lmio.progress(mode, n, len(args))
    else:
        with get_context("spawn").Pool(workers) as pool:
            for _ in pool.imap_unordered(_world_worker, args):
                n += 1
                lmio.progress(mode, n, len(args))
    # merge jsonl files deterministically (sorted by seed)
    names = set()
    for s in seeds:
        names |= {f for f in os.listdir(os.path.join(out, "worlds", str(s))) if f.endswith(".jsonl")}
    for nm in sorted(names):
        with open(os.path.join(out, nm), "w") as fo:
            for s in seeds:
                p = os.path.join(out, "worlds", str(s), nm)
                if os.path.exists(p):
                    fo.write(open(p).read())
    import shutil
    shutil.rmtree(os.path.join(out, "worlds"))


def main(cfg):
    node = cfg.get("node")
    out = cfg.get("out") or os.environ.get("QTRI_OUT") or "/kaggle/working/out"
    cfg["out"] = out
    os.makedirs(out, exist_ok=True)
    if node not in NODES:
        lmio.fail(f"unknown node {node}")
    t0 = time.time()
    timings, extra = {}, {}
    try:
        if node == "C0-01":
            from ccipq.audit import write_audit
            extra["verdict"] = write_audit(out)
        elif node == "C0-02":
            from ccipq.c0 import run_c0_02
            timings, extra = run_c0_02(cfg, out, run_worlds)
        elif node == "C1-01":
            from ccipq import c1
            seeds = c1.HELDOUT_SEEDS[: int(cfg.get("n_worlds", len(c1.HELDOUT_SEEDS)))]
            if cfg.get("smoke"):
                seeds = [7]
            lam = cfg.get("lam") or {"ord": 1e-3, "onehot": 1e-3, "pair": 1e-3}
            run_worlds(seeds, out, "heldout", lam, int(cfg.get("workers", 3)))
            timings["worlds_s"] = round(time.time() - t0, 1)
            extra["lam"] = lam
        elif node == "C2-01":
            from ccipq.pilot import run_c2_01
            timings, extra = run_c2_01(cfg, out)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "OutOfMemoryError":
            print("QTRI_OOM", flush=True)
        traceback.print_exc()
        lmio.fail(f"{type(e).__name__}: {str(e)[:300]}")
    timings["total_s"] = round(time.time() - t0, 1)
    lmio.write_meta(out, cfg, timings, extra=extra)
    print(f"QTRI_DONE {node} {timings['total_s']}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        lmio.fail("usage: run.py '<cfg json>'")
    main(json.loads(sys.argv[1]))
