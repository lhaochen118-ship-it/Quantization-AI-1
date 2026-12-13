"""CSGC track entry point: python run.py '<cfg json>' (tracks/CONTRACT.md §3)."""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from csgc.model_io import shared_dir  # noqa: E402

sys.path.insert(0, shared_dir())
import lmio  # noqa: E402

NODES = {"A0_01": "a0", "A1_01": "a1", "A2_01": "a2"}


def main(cfg):
    node = cfg.get("node")
    out = cfg.get("out") or os.environ.get("QTRI_OUT") or "/kaggle/working/out"
    cfg["out"] = out
    os.makedirs(out, exist_ok=True)
    if not os.path.isdir("/kaggle/working"):
        os.environ.setdefault("BS_CACHE", os.path.join(out, "bs_cache.json"))
    if node not in NODES:
        lmio.fail(f"unknown or not-yet-implemented node {node}")
    import torch
    torch.manual_seed(int(cfg.get("seed", 17)))
    t0 = time.time()
    extra = {}
    try:
        kind = NODES[node]
        if kind == "a0":
            from csgc import a0
            extra["a0"] = a0.run(out)
            timings = {}
        elif kind == "a1":
            from csgc import a1
            summ, timings = a1.run(out)
            extra["a1_summary"] = summ
        else:
            from csgc import a2
            timings, prov = a2.run_a2(cfg, out)
            extra["model"] = prov
    except torch.cuda.OutOfMemoryError:
        print("QTRI_OOM", flush=True)
        traceback.print_exc()
        lmio.fail("OOM")
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        lmio.fail(f"{type(e).__name__}: {str(e)[:300]}")
    timings["total_s"] = round(time.time() - t0, 1)
    lmio.write_meta(out, cfg, timings, extra=extra)
    print(f"QTRI_DONE {node} {timings['total_s']}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        lmio.fail("usage: run.py '<cfg json>'")
    main(json.loads(sys.argv[1]))
