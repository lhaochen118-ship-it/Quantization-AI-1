"""REQ track entry point: python run.py '<cfg json>'  (CONTRACT section 3)."""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "shared"))
import lmio  # noqa: E402

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main(argv):
    cfg = json.loads(argv[1]) if len(argv) > 1 else {}
    if "node" not in cfg:
        lmio.fail("cfg missing node")
    cfg.setdefault("out", "/kaggle/working/out")
    os.makedirs(cfg["out"], exist_ok=True)
    node = cfg["node"]
    base = node.split("_")[0]
    if "_" in node and "family" not in cfg:
        cfg["family"] = node.split("_")[1]
    t0 = time.time()
    import torch
    torch.manual_seed(int(cfg.get("seed", 17)))
    if cfg.get("smoke"):
        torch.set_num_threads(1)  # tiny CPU tensors: threading only adds contention
    if base == "R01":
        from req.synth import run_r01
        res, rows = run_r01(cfg["out"], smoke=bool(cfg.get("smoke")))
        for row in rows:
            lmio.append_jsonl(os.path.join(cfg["out"], "toy_rows.jsonl"), row)
        json.dump(res, open(os.path.join(cfg["out"], "r01_summary.json"), "w"), indent=1, default=float)
        timings = {"total_s": round(time.time() - t0, 1)}
        lmio.write_meta(cfg["out"], cfg, timings, extra={"pass": res["pass"]})
        print(f"R01 pass={res['pass']}", flush=True)
        return 0
    from req import runner, phase2
    runner.NODES.update(phase2.NODES)
    if base not in runner.NODES:
        lmio.fail(f"node {node} has no code in this release")
    r = runner.Run(cfg)
    runner.NODES[base](r)
    r.t["total_s"] = round(time.time() - t0, 1)
    lmio.write_meta(cfg["out"], cfg, r.t, extra={"prov": getattr(r, "prov", None)})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        import torch
        if isinstance(e, torch.cuda.OutOfMemoryError):
            print("QTRI_OOM", flush=True)
        print(f"QTRI_JOB_FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
        traceback.print_exc()
        sys.exit(1)
