"""Evidence contract helpers (V0.2 §5): job_manifest.json, gate_evidence.json, hashes.

A gate is PASS only when explicit criteria are evaluated against recorded measurements;
a process exit code is never evidence.
"""
import hashlib, json, os, platform, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return os.environ.get("QV02_SOURCE_COMMIT", "unknown")


def env_info():
    info = {"python": sys.version, "platform": platform.platform()}
    for m in ("numpy", "torch", "transformers", "scipy"):
        try:
            info[m] = __import__(m).__version__
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return info


def run_dir(job_id, stamp=None):
    stamp = stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    d = os.path.join(ROOT, "runs", job_id, stamp)
    os.makedirs(d, exist_ok=True)
    return d


def write_manifest(d, job_id, deps, config, extra=None):
    m = {"job_id": job_id, "dependencies": deps, "source_commit": git_commit(),
         "config": config, "config_hash": sha256_json(config), "environment": env_info(),
         "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if extra:
        m.update(extra)
    json.dump(m, open(os.path.join(d, "job_manifest.json"), "w"), indent=1, default=str)
    return m


def write_gate(d, job_id, gate, status, criteria, measured, rationale, artifacts=None):
    """status in PASS/FAIL/BLOCKED. criteria: list of {id, desc, passed}."""
    assert status in ("PASS", "FAIL", "BLOCKED")
    if status == "PASS":
        assert criteria and all(c["passed"] for c in criteria), "PASS requires every criterion passed"
    arts = {}
    for a in artifacts or []:
        p = a if os.path.isabs(a) else os.path.join(d, a)
        if os.path.isfile(p):
            arts[os.path.relpath(p, d)] = sha256_file(p)
    g = {"job_id": job_id, "gate": gate, "status": status, "criteria": criteria, "measured": measured,
         "rationale": rationale, "artifact_sha256": arts, "source_commit": git_commit(),
         "threshold_version": "V0.2", "decided_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(g, open(os.path.join(d, "gate_evidence.json"), "w"), indent=1, default=str)
    return g
