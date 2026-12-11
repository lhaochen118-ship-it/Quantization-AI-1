# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh claude/adoring-knuth-kq9at3, đường dẫn research/ops/kq.py (blob c60e471), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
"""kq: lean Kaggle launcher for the V17.5 / V17.6 research tracks.

Rules implemented (quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md, experience_faults QL-A49/A57/A59):
  * tokens ONLY from env QR_ACC (space separated, owner's order); never written to disk; usernames resolved live
  * fill one account (2 GPU + 5 CPU) before the next; push a new job as soon as a slot frees (one loop = 30 s)
  * >= 1.6 s between Kaggle API calls (process-wide gate); 429 -> 90 s pause, job not failed
  * slot counts re-synced from Kaggle (`kernels status` of our own running jobs) at start (QL-A59)
  * RTX: machine_shape NvidiaRtxPro6000 + competition grant, no internet; cancel only when surely QUEUED > 35 min
  * failure classes: INFRA (re-push), CODE (traceback / *_JOB_FAILED: stop, needs fix), never blind re-push
  * repo copies of state/logs carry account aliases kNN only (QL-A31/A55)
Usage:  QR_ACC="tok1 tok2 ..." python3 research/ops/kq.py loop|status|once  [plan.json ...]"""
import os, sys, json, time, base64, io, tarfile, subprocess, threading, re, glob

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
WORK = os.environ.get("QR_WORK", "/tmp/claude-0/s/334961436035/scratchpad/kqwork")
STATE = os.path.join(WORK, "state.json")
ANON_STATE = os.path.join(ROOT, "research", "ops", "state_anon.json")
EVLOG = os.path.join(WORK, "events.log")
GAP = float(os.environ.get("QR_API_GAP", "1.6"))
MAXG, MAXC = 2, 5
RTX_TIMEOUT = 2100
SHARED_DS = os.environ.get("QR_SHARED_DS", "")          # owner/slug of the public asset dataset (env, not repo)
_last = [0.0]
_lock = threading.Lock()


def ev(msg):
    os.makedirs(WORK, exist_ok=True)
    line = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + msg
    print(line, flush=True)
    open(EVLOG, "a").write(line + "\n")


def kg(token, *args, timeout=180):
    """one Kaggle CLI call behind the global gap; 429 -> wait 90 s and retry (max 3)"""
    env = {k: v for k, v in os.environ.items() if k not in ("QR_ACC", "KAGGLE_USERNAME", "KAGGLE_KEY")}
    env["KAGGLE_API_TOKEN"] = token
    for attempt in range(4):
        with _lock:
            w = _last[0] + GAP - time.time()
            if w > 0:
                time.sleep(w)
            try:
                r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout, env=env)
                out = r.stdout + r.stderr
                rc = r.returncode
            except subprocess.TimeoutExpired:
                out, rc = "TIMEOUT", 124
            _last[0] = time.time()
        if "429" in out and "Too Many" in out:
            ev("429 from Kaggle: pause 90 s")
            time.sleep(90)
            continue
        return rc, out
    return rc, out


def accounts():
    toks = os.environ.get("QR_ACC", "").split()
    t4toks = os.environ.get("QR_ACC_T4", "").split()          # T4-only accounts (owner: only T4 x2 available)
    if not toks:
        sys.exit("QR_ACC empty: refuse to run with 0 accounts (QL-A57)")
    cache_f = os.path.join(WORK, "users.json")
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    accs = []
    for i, (t, t4) in enumerate([(t, False) for t in toks] + [(t, True) for t in t4toks]):
        key = t[-6:]
        if key not in cache:
            rc, out = kg(t, "config", "view")
            m = re.search(r"username:\s*(\S+)", out)
            cache[key] = m.group(1) if m else None
        alias = f"t{i - len(toks) + 1:02d}" if t4 else f"k{i + 1:02d}"
        accs.append({"alias": alias, "user": cache[key], "token": t, "t4_only": t4})
    json.dump(cache, open(cache_f, "w"))
    return accs


def load_plan(paths):
    jobs = []
    for p in paths:
        jobs += json.load(open(p))
    return jobs


def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {}


def save_state(st, accs):
    os.makedirs(WORK, exist_ok=True)
    json.dump(st, open(STATE + ".tmp", "w"), indent=1)
    os.replace(STATE + ".tmp", STATE)
    alias = {a["user"]: a["alias"] for a in accs}
    anon = {jid: {k: (alias.get(v, v) if k == "owner" else v) for k, v in s.items() if k not in ("log_tail",)}
            for jid, s in st.items()}
    json.dump(anon, open(ANON_STATE, "w"), indent=1, sort_keys=True)


def slug(jid):
    return re.sub(r"[^a-z0-9-]", "-", jid.lower())[:48]


def code_bundle(job):
    """tar.gz (base64) of research/shared + the job's track code; built from the working tree after tests pass"""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in ["research/shared"] + job["code_dirs"]:
            for f in sorted(glob.glob(os.path.join(ROOT, rel, "**", "*.py"), recursive=True)):
                tf.add(f, arcname=os.path.relpath(f, ROOT))
    return base64.b64encode(buf.getvalue()).decode()


BOOT = r'''# kq bootstrap (auto-generated). job: __JID__
import os, sys, json, base64, io, tarfile, subprocess, time
print("KQ_START", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)
NEED_GPU = __GPU__
if NEED_GPU:
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
        print(r.stdout, flush=True)
        ok = r.returncode == 0 and r.stdout.strip()
    except Exception as e:
        ok = False
    if not ok:
        print("KQ_NO_GPU", flush=True); sys.exit(3)
src = "/kaggle/working/src"
os.makedirs(src, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall(src)
PIPS = __PIPS__
if PIPS:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIPS], capture_output=True, text=True)
    print("pip rc", r.returncode, r.stderr[-1500:], flush=True)
cfg = __CFG__
cfg["out"] = "/kaggle/working/out"
cmd = [sys.executable, os.path.join(src, __ENTRY__), json.dumps(cfg)]
env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(src, d) for d in __PATHS__]))
rc = subprocess.call(cmd, env=env)
print("KQ_EXIT", rc, flush=True)
sys.exit(rc)
'''


def build(job, owner, shape):
    d = os.path.join(WORK, "kernels", job["id"])
    os.makedirs(d, exist_ok=True)
    gpu = job["kind"] == "gpu"
    src = BOOT.replace("__JID__", job["id"]).replace("__GPU__", repr(gpu)) \
        .replace("__CFG__", repr(job["cfg"])).replace("__ENTRY__", repr(job["entry"])) \
        .replace("__PATHS__", repr(["research/shared"] + job["code_dirs"])).replace("__PIPS__", repr(job.get("pip", [])))
    src = "BUNDLE = " + repr(code_bundle(job)) + "\n" + src
    open(os.path.join(d, "script.py"), "w").write(src)
    meta = {"id": f"{owner}/{slug(job['id'])}", "title": slug(job["id"]), "code_file": "script.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": gpu,
            "enable_tpu": False, "enable_internet": shape != "rtx",
            "dataset_sources": [SHARED_DS if x == "@SHARED" else os.environ.get("QR_EXTRA_DS", "") if x == "@EXTRA" else x
                                for x in job.get("datasets", [])],
            "kernel_sources": job.get("kernel_sources", []), "model_sources": [],
            "competition_sources": ["generalist-gaming-agent"] if shape == "rtx" else []}
    if shape == "rtx":
        meta["machine_shape"] = "NvidiaRtxPro6000"
    elif shape == "t4":
        meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    return d


def pick(accs, st, kind, accel=None):
    """CPU: any account in order. GPU t4: T4-only accounts first, then the others. GPU rtx: never T4-only accounts."""
    order = [a for a in accs if a["alias"] not in os.environ.get("QR_RETIRE", "").split()]   # handed back to owner
    cpu_ok = os.environ.get("QR_CPU_ALIASES", "").split()     # QR-A01: CPU only on accounts proven to start CPU
    if kind == "cpu" and cpu_ok:
        order = [a for a in order if a["alias"] in cpu_ok]
    if kind == "gpu" and accel == "t4":
        order = [a for a in order if a.get("t4_only")] + [a for a in order if not a.get("t4_only")]
    elif kind == "gpu":
        order = [a for a in order if not a.get("t4_only")]
    for a in order:
        n = sum(1 for s in st.values() if s.get("owner") == a["user"] and s["status"] in ("QUEUED", "RUNNING", "PUSHED")
                and s["kind"] == kind)
        if n < (MAXG if kind == "gpu" else MAXC) and not a.get("cool_until", 0) > time.time():
            return a
    return None


def deps_ok(job, st):
    return all(st.get(dj, {}).get("status") == "DONE" for dj in job.get("deps", []))


def push(job, accs, st):
    if "@EXTRA" in job.get("datasets", []) and not os.environ.get("QR_EXTRA_DS"):
        return False                       # wait until the offline extra-asset dataset is published
    a = pick(accs, st, job["kind"], job.get("accel"))
    shape = (job.get("accel") or "rtx") if job["kind"] == "gpu" else "cpu"
    if a is None and job["kind"] == "gpu" and shape == "rtx" and job.get("t4_ok"):   # QR-G02: only jobs that fit 16 GB
        a = next((x for x in [pick([y for y in accs if y.get("t4_only")], st, "gpu", "t4")] if x), None)
        shape = "t4"
    if a is None:
        return False
    d = build(job, a["user"], shape)
    rc, out = kg(a["token"], "kernels", "push", "-p", d, timeout=600)
    if rc != 0 or "error" in out.lower() and "successfully" not in out.lower():
        ev(f"PUSHFAIL {job['id']} {a['alias']} rc={rc} {out.strip()[-300:]}")
        if "Maximum" in out and "session" in out:
            a["cool_until"] = time.time() + 300
        st.setdefault(job["id"], {"kind": job["kind"]})
        st[job["id"]].update(status="TODO", last_pushfail=out.strip()[-200:])
        return False
    s = st.setdefault(job["id"], {})
    s.update(kind=job["kind"], owner=a["user"], slug=slug(job["id"]), status="PUSHED", pushed_at=time.time(),
             tries=s.get("tries", 0) + 1, track=job.get("track"))
    ev(f"PUSH {job['id']} -> {a['alias']} ({shape})")
    return True


def poll(job, accs, st):
    s = st[job["id"]]
    a = next(x for x in accs if x["user"] == s["owner"])
    rc, out = kg(a["token"], "kernels", "status", f"{s['owner']}/{s['slug']}")
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?([A-Za-z_]+)', out)
    stt = (m.group(1).upper() if m else "UNKNOWN")
    now = time.time()
    if stt in ("QUEUED", "RUNNING"):
        if stt == "RUNNING" and s["status"] != "RUNNING":
            s["started_at"] = now
            ev(f"RUNNING {job['id']} on {a['alias']}")
        s["status"] = stt
    elif stt in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
        download(job, a, s, stt)
    else:
        s["unknown"] = s.get("unknown", 0) + 1


def download(job, a, s, stt):
    dest = os.path.join(ROOT, job["results_dir"], job["id"])
    os.makedirs(dest, exist_ok=True)
    rc, out = kg(a["token"], "kernels", "output", f"{s['owner']}/{s['slug']}", "-p", dest, "-o", timeout=1200)
    log = ""
    for f in glob.glob(os.path.join(dest, "*.log")) + glob.glob(os.path.join(dest, "**", "*.log"), recursive=True):
        try:
            log += open(f, errors="ignore").read()
        except OSError:
            pass
    anonymize(dest, a)
    if stt == "COMPLETE" and os.path.exists(os.path.join(dest, "out", "meta.json")):
        s["status"] = "DONE"
    elif "KQ_NO_GPU" in log or "NO_GPU" in log:
        s["status"] = "TODO"; s["infra"] = s.get("infra", 0) + 1
    elif "JOB_FAILED" in log or "Traceback" in log:
        s["status"] = "CODE_FAIL"
    else:
        s["status"] = "INFRA_FAIL" if stt != "COMPLETE" else "NO_OUTPUT"
    s["finished_at"] = time.time()
    s["kaggle_state"] = stt
    ev(f"{s['status']} {job['id']} ({stt}) -> {os.path.relpath(dest, ROOT)}")


def anonymize(dest, a):
    for f in glob.glob(os.path.join(dest, "**", "*"), recursive=True):
        if os.path.isfile(f) and os.path.getsize(f) < 50e6 and f.endswith((".log", ".json", ".txt", ".csv")):
            t = open(f, errors="ignore").read()
            if a["user"] and a["user"] in t:
                open(f, "w").write(t.replace(a["user"], a["alias"]))


def cycle(plan, accs, st):
    byid = {j["id"]: j for j in plan}
    for jid, s in list(st.items()):
        if s["status"] in ("PUSHED", "QUEUED", "RUNNING") and jid in byid:
            poll(byid[jid], accs, st)
    for j in sorted(plan, key=lambda j: j.get("prio", 5)):
        s = st.get(j["id"], {})
        if s.get("status", "TODO") == "TODO" and deps_ok(j, st) and not j.get("hold"):
            push(j, accs, st)
    save_state(st, accs)


def main():
    cmd = sys.argv[1]
    plan = load_plan(sys.argv[2:]) if len(sys.argv) > 2 else []
    accs = accounts()
    st = load_state()
    if cmd == "users":
        for a in accs:
            print(a["alias"], a["user"])
    elif cmd == "status":
        for jid, s in sorted(st.items()):
            print(jid, s["status"], next((a["alias"] for a in accs if a["user"] == s.get("owner")), "-"))
    elif cmd == "once":
        cycle(plan, accs, st)
    elif cmd == "loop":
        ev(f"LOOP start jobs={len(plan)}")
        while True:
            cycle(plan, accs, st)
            if all(st.get(j["id"], {}).get("status") not in ("TODO", "PUSHED", "QUEUED", "RUNNING", None)
                   for j in plan):
                ev("LOOP all jobs finished")
                break
            time.sleep(30)


if __name__ == "__main__":
    main()
