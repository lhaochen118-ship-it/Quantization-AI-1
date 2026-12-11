"""CDQ track entry point (tracks/CONTRACT.md §3):  python run.py '<cfg json>'
Writes everything into cfg["out"]; meta.json is written LAST by lmio.write_meta on success."""
import os
import sys
import json
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main(argv):
    if len(argv) < 2:
        print("usage: python run.py '<cfg json>'")
        return 2
    cfg = json.loads(argv[1])
    from cdq.common import lmio
    out = cfg.get("out") or "/kaggle/working/out"
    cfg["out"] = out
    os.makedirs(out, exist_ok=True)
    node = cfg.get("node")
    try:
        import torch
        from cdq import nodes
        if node not in nodes.RUNNERS:
            lmio.fail(f"no runner for node {node}")
        torch.manual_seed(int(cfg.get("seed", 17)))
        t0 = time.time()
        timings = nodes.RUNNERS[node](cfg, out)
        timings["total_s"] = round(time.time() - t0, 1)
        lmio.write_meta(out, cfg, timings, extra={"track": "CDQ"})
        print(f"QTRI_DONE {node} {cfg.get('job_id')} {timings['total_s']}s", flush=True)
        return 0
    except SystemExit:
        raise
    except BaseException as e:  # noqa: BLE001
        import torch
        if isinstance(e, torch.cuda.OutOfMemoryError):
            print("QTRI_OOM", flush=True)
        traceback.print_exc()
        print(f"QTRI_JOB_FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
