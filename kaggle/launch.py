"""Kaggle launcher for V0.2 jobs: push / status / fetch, with per-account session caps.

Credentials are read from a local file OUTSIDE the repo (default /root/.kaggle_accts/accounts.tsv:
"username<TAB>KGAT_token" per line). Nothing secret is written to the repo or to kernels.

Policy (user instruction): never fill an account's session slots; leave >=1 free.
Kaggle allows 2 concurrent GPU sessions -> we use at most 1 GPU per account; CPU at most 2.
"""
import argparse, base64, io, json, os, subprocess, sys, tarfile, time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACCTS = os.environ.get("QV02_ACCTS", "/root/.kaggle_accts/accounts.tsv")
LEDGER = os.path.join(REPO, "state", "kaggle_runs.json")
CAP = {"gpu": 1, "cpu": 2}


def accounts():
    out = {}
    for line in open(ACCTS):
        if line.strip():
            u, t = line.split()
            out[u] = t
    return out


def kenv(user):
    e = dict(os.environ)
    e["KAGGLE_USERNAME"], e["KAGGLE_API_TOKEN"] = user, accounts()[user]
    return e


def kaggle(user, *args, check=True):
    r = subprocess.run(["kaggle", *args], env=kenv(user), capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"kaggle {' '.join(args)} -> {r.returncode}\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def load_ledger():
    return json.load(open(LEDGER)) if os.path.exists(LEDGER) else []


def save_ledger(L):
    os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
    json.dump(L, open(LEDGER + ".tmp", "w"), indent=1)
    os.replace(LEDGER + ".tmp", LEDGER)


def status_of(user, ref):
    import re
    s = kaggle(user, "kernels", "status", ref, check=False)
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", s)
    if m:
        return m.group(1)
    return None  # API error (e.g. 429 rate limit): keep previous state


def active(user, kind):
    n = 0
    for r in load_ledger():
        if r["user"] == user and r["kind"] == kind and r.get("state") in ("RUNNING", "QUEUED", "PUSHED"):
            n += 1
    return n


def foreign_active(user, hours=30):
    """Sessions on this account that are NOT in our ledger (the accounts are shared with another orchestrator).
    Every kernel run in the last `hours` is status-checked; unknown kind counts as GPU (conservative).
    Returns (n_active, [(ref, state)]); an API error counts as active (never assume a slot is free)."""
    import datetime as dt
    ours = {r["ref"] for r in load_ledger()}
    out = kaggle(user, "kernels", "list", "--mine", "--page-size", "100", "--csv", check=False)
    now = dt.datetime.utcnow()
    act = []
    for line in out.splitlines()[1:]:
        f = line.split(",")
        if len(f) < 4 or "/" not in f[0] or f[0] in ours or "qtri-asset" in f[0]:
            continue
        try:
            t = dt.datetime.fromisoformat(f[3].strip()[:19])
        except ValueError:
            continue
        if (now - t).total_seconds() > hours * 3600:
            continue
        time.sleep(1.5)
        st = status_of(user, f[0])
        if st in (None, "RUNNING", "QUEUED"):
            act.append((f[0], st or "UNKNOWN"))
    return len(act), act


def bundle(paths):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in paths:
            tf.add(os.path.join(REPO, p), arcname=p,
                   filter=lambda ti: None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti)
    return base64.b64encode(buf.getvalue()).decode()


RUNNER = '''import base64, io, os, subprocess, sys, tarfile, time, json
print("QV02_START", flush=True)
try:
    print(subprocess.run("find /kaggle/input -maxdepth 5 | head -80", shell=True, capture_output=True, text=True).stdout, flush=True)
except Exception as e:
    print("list inputs failed", e)
if NEED_GPU:
    try:
        import torch
        ok = torch.cuda.is_available()
        print("QV02_GPU", ok, torch.cuda.get_device_name(0) if ok else "-", torch.__version__, flush=True)
    except Exception as e:
        ok = False
        print("QV02_GPU_ERR", repr(e), flush=True)
    if not ok:
        json.dump({"returncode": 99, "error": "NO_GPU"}, open("/kaggle/working/qv02_exit.json", "w"))
        print("QV02_NO_GPU", flush=True)
        sys.exit(0)
SRC = "/kaggle/working/src"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(B64)), mode="r:gz").extractall(SRC)
os.environ["QV02_SOURCE_COMMIT"] = COMMIT
if OFFLINE:
    os.environ.update(QV02_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
os.environ["PYTHONHASHSEED"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
t0 = time.time()
rc = subprocess.call([sys.executable, "-u", ENTRY, *ARGS], cwd=SRC)
json.dump({"returncode": rc, "seconds": time.time() - t0, "entry": ENTRY, "args": ARGS, "commit": COMMIT},
          open("/kaggle/working/qv02_exit.json", "w"))
print("QV02_EXIT", rc, flush=True)
'''


RTX_SOURCES = ["qtri-asset-data", "qtri-asset-qwen-small"]


def push(job, user, entry, args, gpu, sources, include, timeout=None, rtx=False, datasets=()):
    refresh(quiet=True)   # ledger states must be current before the cap check
    gpu = gpu or rtx
    kind = "gpu" if gpu else "cpu"
    if active(user, kind) >= CAP[kind]:
        raise SystemExit(f"cap: {user} already has {active(user, kind)} {kind} sessions (cap {CAP[kind]})")
    nf, fl = foreign_active(user)
    if kind == "gpu" and active(user, "gpu") + nf >= CAP["gpu"]:
        raise SystemExit(f"cap: {user} has foreign active sessions {fl}; GPU slot kept free")
    if rtx and not sources:
        sources = RTX_SOURCES
    commit = subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    stamp = time.strftime("%m%d%H%M%S", time.gmtime())
    slug = f"qv02-{job.lower()}-{stamp}"
    d = os.path.join(REPO, "kaggle", "build", slug)
    os.makedirs(d, exist_ok=True)
    code = (f"B64 = {bundle(include)!r}\nCOMMIT = {commit!r}\nENTRY = {entry!r}\nARGS = {list(args)!r}\n"
            f"NEED_GPU = {bool(gpu)!r}\nOFFLINE = {bool(rtx)!r}\n" + RUNNER)
    open(os.path.join(d, "run.py"), "w").write(code)
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": not rtx,
            "dataset_sources": [f"{user}/{x}" for x in datasets], "competition_sources": ["generalist-gaming-agent"] if rtx else [], "model_sources": [],
            "kernel_sources": [f"{user}/{s}" for s in sources]}
    if rtx:   # RTX PRO 6000 = machine_shape + competition grant, offline (kinh_nghiem QL-A17/A18); no --accelerator
        meta["machine_shape"] = "NvidiaRtxPro6000"
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    cmd = ["kernels", "push", "-p", d]
    if gpu and not rtx:
        cmd += ["--accelerator", "NvidiaTeslaT4"]
    if timeout:
        cmd += ["-t", str(timeout)]
    out = kaggle(user, *cmd)
    L = load_ledger()
    L.append({"job": job, "user": user, "ref": f"{user}/{slug}", "kind": kind, "commit": commit,
              "entry": entry, "args": list(args), "sources": sources, "datasets": list(datasets), "machine": "rtx" if rtx else ("t4" if gpu else "cpu"), "pushed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "state": "PUSHED", "push_out": out.strip()[-300:]})
    save_ledger(L)
    print(out)
    return f"{user}/{slug}"


def refresh(quiet=False):
    L = load_ledger()
    for r in L:
        if r.get("state") in ("PUSHED", "RUNNING", "QUEUED"):
            st = status_of(r["user"], r["ref"])
            if st:
                r["state"] = st
            else:
                r["status_api_error_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            r["checked_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save_ledger(L)
    for r in L if not quiet else []:
        print(f"{r['job']:6s} {r['kind']} {r['state']:10s} {r['ref']}")
    return L


def fetch(ref, dest):
    user = ref.split("/")[0]
    os.makedirs(dest, exist_ok=True)
    return kaggle(user, "kernels", "output", ref, "-p", dest, "-o", check=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd")
    p = sp.add_parser("push")
    p.add_argument("job"); p.add_argument("user"); p.add_argument("entry")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--rtx", action="store_true", help="RTX PRO 6000 via competition grant; offline, mounts qtri-asset-*")
    p.add_argument("--sources", nargs="*", default=[])
    p.add_argument("--datasets", nargs="*", default=[], help="own private datasets to mount, e.g. qv02-assets")
    p.add_argument("--include", nargs="*", default=["qv02", "jobs", "tests"])
    p.add_argument("--timeout", type=int)
    p.add_argument("args", nargs="*")
    sp.add_parser("status")
    f = sp.add_parser("fetch"); f.add_argument("ref"); f.add_argument("dest")
    a = ap.parse_args()
    if a.cmd == "push":
        push(a.job, a.user, a.entry, a.args, a.gpu, a.sources, a.include, a.timeout, a.rtx, a.datasets)
    elif a.cmd == "status":
        refresh()
    elif a.cmd == "fetch":
        print(fetch(a.ref, a.dest))
