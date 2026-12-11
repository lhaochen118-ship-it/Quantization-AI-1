"""AKV track entry point: python run.py '<cfg json>' (tracks/CONTRACT.md §3)."""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from akv.model_io import _shared_dir  # noqa: E402

sys.path.insert(0, _shared_dir())
import lmio  # noqa: E402

NODES = {"K01": "k01", "K02": "k02", "K03_Q": "k03", "K03_L": "k03", "K04_Q": "k04", "K04_L": "k04",
         "K05_Q": "k05", "K05_L": "k05", "K06_Q": "k06", "K06_L": "k06", "K07_Q": "k07", "K07_L": "k07",
         "K09R_Q": "k09r", "K09R_L": "k09r", "K09T_Q": "k09t", "K09T_L": "k09t",
         "K13_Q": "k13", "K13_L": "k13", "K14_Q": "k14", "K14_L": "k14", "K15_Q": "k15", "K15_L": "k15",
         "K17_Q": "k17", "K17_L": "k17"}


def main(cfg):
    node = cfg.get("node")
    out = cfg.get("out") or os.environ.get("QTRI_OUT") or "/kaggle/working/out"
    cfg["out"] = out
    os.makedirs(out, exist_ok=True)
    if node not in NODES:
        lmio.fail(f"unknown or not-yet-implemented node {node}")
    import torch
    torch.manual_seed(int(cfg.get("seed", 17)))
    t0 = time.time()
    extra = {}
    try:
        kind = NODES[node]
        if kind == "k01":
            from akv.k01 import run_k01
            timings, allpass = run_k01(cfg, out)
            extra["a01_all_pass"] = allpass
        else:
            from akv import nodes, nodes2, nodes3
            fn = {"k02": nodes.run_k02, "k03": nodes.run_k03, "k04": nodes.run_k04, "k05": nodes.run_k05,
                  "k06": nodes.run_k06, "k07": nodes2.run_k07, "k09r": nodes2.run_k09r, "k09t": nodes2.run_k09t,
                  "k13": nodes3.run_k13, "k14": nodes3.run_k14, "k15": nodes3.run_k15, "k17": nodes3.run_k17}[kind]
            timings, prov = fn(cfg, out)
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
