"""FQGQ track entry point: python run.py '<cfg json>' (tracks/CONTRACT.md §3). Writes everything into cfg['out'];
out/meta.json is written LAST. Exit 0 means DONE, never scientific PASS (see gates.py)."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _shared_dir():
    for p in (os.environ.get("QTRI_SHARED", ""), os.path.join(HERE, "..", "..", "shared"), os.path.join(HERE, "..", "shared"),
              os.path.join(HERE, "shared")):
        if p and os.path.exists(os.path.join(p, "lmio.py")):
            return os.path.abspath(p)
    return os.path.join(HERE, "..", "..", "shared")


sys.path.insert(0, _shared_dir())
import lmio  # noqa: E402

NODES = {"B0-01", "B0-02", "B1-01", "B2-01"}


def track_root():
    return os.environ.get("QTRI_TRACK_ROOT") or os.path.dirname(HERE)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def code_hashes():
    out = {}
    for root, _, files in os.walk(HERE):
        if "__pycache__" in root:
            continue
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(root, f)
                out[os.path.relpath(p, HERE)] = sha(p)
    return out


def manifest(cfg, out, extra=None):
    st = os.path.join(track_root(), "state")
    m = {"job_id": cfg.get("job_id"), "node": cfg.get("node"), "branch": "B · FQGQ", "plan": "V0.4",
         "threshold_version": "fqgq-prereg-v1", "candidate": "fqgq-v1-cd-r32", "cfg": cfg,
         "prereg_sha256": sha(os.path.join(st, "PREREG.md")) if os.path.exists(os.path.join(st, "PREREG.md")) else None,
         "spec_sha256": sha(os.path.join(st, "SPEC.md")) if os.path.exists(os.path.join(st, "SPEC.md")) else None,
         "code_sha256": code_hashes(), "env": lmio.env_info(),
         "hardware": {"machine": platform.machine(), "processor": platform.processor(), "cpus": os.cpu_count(),
                      "node": platform.node()},
         "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    try:
        m["pip_freeze"] = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                                         timeout=60).stdout.splitlines()
    except Exception as e:  # noqa: BLE001
        m["pip_freeze_err"] = repr(e)
    if extra:
        m.update(extra)
    json.dump(m, open(os.path.join(out, "job_manifest.json"), "w"), indent=1, default=str)
    return m


def run_b0_01(cfg, out):
    src = os.path.join(track_root(), "state", "novelty", "B0-01_audit.md")
    shutil.copy(src, os.path.join(out, "B0-01_audit.md"))
    txt = open(src).read()
    verdict = "NARROWED-GO" if "**NARROWED GO**" in txt else ("NO-GO" if "NO-GO" in txt.split("## 4.")[1][:200] else "GO")
    json.dump({"verdict": verdict, "audit_sha256": sha(src)}, open(os.path.join(out, "verdict.json"), "w"), indent=1)
    return {}


def run_b0_02(cfg, out):
    src = os.path.join(track_root(), "state", "SPEC.md")
    shutil.copy(src, os.path.join(out, "SPEC.md"))
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-W", "ignore", os.path.join(HERE, "tests")],
                       capture_output=True, text=True, cwd=HERE)
    open(os.path.join(out, "pytest.txt"), "w").write(r.stdout + r.stderr)
    json.dump({"pytest_rc": r.returncode, "spec_sha256": sha(src)}, open(os.path.join(out, "spec_check.json"), "w"), indent=1)
    return {"pytest_s": round(time.time() - t, 1)}


def run_b1_01(cfg, out):
    from fqgq.synth import run_b1
    info = run_b1(out, smoke=bool(cfg.get("smoke")), workers=int(cfg.get("workers", os.cpu_count() or 1)))
    return {"b1_wall_s": info["wall_s"], "n_tasks": info["n_tasks"], "workers": info["workers"]}


def run_b2_01(cfg, out):
    from fqgq.llm import run_b2
    return run_b2(cfg, out)


def main(cfg):
    node = cfg.get("node")
    out = cfg.get("out") or os.environ.get("QTRI_OUT") or "/kaggle/working/out"
    cfg["out"] = out
    os.makedirs(out, exist_ok=True)
    if node not in NODES:
        lmio.fail(f"unknown node {node}")
    manifest(cfg, out)
    t0 = time.time()
    try:
        fn = {"B0-01": run_b0_01, "B0-02": run_b0_02, "B1-01": run_b1_01, "B2-01": run_b2_01}[node]
        timings = fn(cfg, out) or {}
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ == "OutOfMemoryError":
            print("QTRI_OOM", flush=True)
        traceback.print_exc()
        lmio.fail(f"{type(e).__name__}: {str(e)[:300]}")
    timings["total_s"] = round(time.time() - t0, 1)
    lmio.write_meta(out, cfg, timings, extra={"threshold_version": "fqgq-prereg-v1"})
    print(f"QTRI_DONE {node} {timings['total_s']}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        lmio.fail("usage: run.py '<cfg json>'")
    main(json.loads(sys.argv[1]))
