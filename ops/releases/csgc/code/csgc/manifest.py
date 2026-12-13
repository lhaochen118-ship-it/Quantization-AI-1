"""Per-job manifests (plan §7.2): job_manifest.json (env lock, hardware, code/PREREG/data hashes, timings, artifact
hashes) next to a job's out/ files. Usage: python -m csgc.manifest <out_dir> <node> [gate_evidence.json]"""
import glob
import hashlib
import json
import os
import platform
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK = os.path.dirname(os.path.dirname(HERE))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def env_lock():
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for m in ("torch", "numpy", "scipy", "transformers"):
        try:
            out[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            out[m] = None
    return out


def hardware():
    hw = {"cpus": os.cpu_count(), "machine": platform.machine()}
    try:
        hw["mem_total_kb"] = int([x for x in open("/proc/meminfo") if x.startswith("MemTotal")][0].split()[1])
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        hw["cuda"] = torch.cuda.is_available()
        if hw["cuda"]:
            hw["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return hw


def write(out, node, gate_ev=None):
    meta_p = os.path.join(out, "meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    code = {os.path.relpath(p, TRACK): sha(p) for p in sorted(glob.glob(os.path.join(TRACK, "code", "**", "*.py"), recursive=True)
                                                       + glob.glob(os.path.join(TRACK, "code", "csgc", "*.json")))
            if "__pycache__" not in p}
    arts = {os.path.relpath(p, out): sha(p) for p in sorted(glob.glob(os.path.join(out, "**", "*"), recursive=True))
            if os.path.isfile(p) and not p.endswith(("job_manifest.json", "gate_evidence.json"))}
    man = {"node": node, "job_id": meta.get("job_id"), "candidate": "csgc-v1", "threshold_version": "csgc-prereg-v1",
           "prereg_sha256": sha(os.path.join(TRACK, "state", "PREREG.md")), "code_sha256": code,
           "env_lock": env_lock(), "hardware": hardware(), "timings": meta.get("timings"), "wall_s": meta.get("wall_s"),
           "cfg": meta.get("cfg"), "artifacts_sha256": arts, "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(man, open(os.path.join(out, "job_manifest.json"), "w"), indent=1, default=str)
    if gate_ev:
        shutil.copyfile(gate_ev, os.path.join(out, "gate_evidence.json"))
    return man


if __name__ == "__main__":
    write(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
