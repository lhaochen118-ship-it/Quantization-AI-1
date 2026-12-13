"""Write results/<job>/job_manifest.json and gate_evidence.json for every finished CCIPQ job (local runs)."""
import glob
import hashlib
import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GATE = {"C0-01": "C0-01", "C0-02": "C0-02", "C1-01": "C1-01", "C2-01": "C2-01"}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(extra_inputs):
    code = {os.path.relpath(p, ROOT): sha(p) for p in sorted(glob.glob(os.path.join(ROOT, "code", "**", "*.py"),
                                                                        recursive=True)) if "__pycache__" not in p}
    hw = {"platform": platform.platform(), "cpus": os.cpu_count(), "python": platform.python_version(),
          "note": "local container CPU shared with other branches' jobs (timings are contended wall-clock)"}
    for res in ("results", "results_superseded"):
        for m in sorted(glob.glob(os.path.join(ROOT, res, "*", "out", "meta.json"))):
            meta = json.load(open(m))
            job = os.path.dirname(os.path.dirname(m))
            man = {"job_id": meta.get("job_id"), "node": meta.get("node"), "status_process": meta.get("status"),
                   "superseded": res == "results_superseded", "cfg": meta.get("cfg"), "timings": meta.get("timings"),
                   "wall_s": meta.get("wall_s"), "env": meta.get("env"), "hardware": hw, "utc": meta.get("utc"),
                   "artifacts_sha256": meta.get("artifacts"), "code_sha256": code,
                   "prereg_sha256": sha(os.path.join(ROOT, "state", "PREREG.md")),
                   "prereg_hash_history": open(os.path.join(ROOT, "state", "evidence",
                                                            "PREREG_hash_history.txt")).read().splitlines(),
                   "external_inputs_sha256": extra_inputs,
                   "stdout_sha256": sha(os.path.join(job, "stdout.txt")) if os.path.exists(os.path.join(job, "stdout.txt")) else None,
                   "stderr_sha256": sha(os.path.join(job, "stderr.txt")) if os.path.exists(os.path.join(job, "stderr.txt")) else None,
                   "note": "exit code 0 is not a scientific PASS; see gate_evidence.json"}
            json.dump(man, open(os.path.join(job, "job_manifest.json"), "w"), indent=1, default=str)
            node = meta.get("node")
            evp = os.path.join(ROOT, "state", "evidence", f"{node}.json")
            if res == "results_superseded":
                evp = os.path.join(ROOT, "state", "evidence", f"{node}_v1_superseded.json")
            if os.path.exists(evp):
                json.dump(json.load(open(evp)), open(os.path.join(job, "gate_evidence.json"), "w"), indent=1)
            print(job, "ok")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
