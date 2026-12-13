#!/usr/bin/env python3
"""qtri — event-driven Kaggle orchestrator for the three clean-room tracks (CDQ / AKV / REQ), V3.1 critical-first.

Scientific readiness = handoff_v3.1/scheduler_reference.py + priority_scheduler.py (unchanged, imported).
Resource dispatch = this file. Rules implemented (kinh_nghiem/quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md + experience IDs):
  * tokens ONLY from env QTRI_ACC (space separated, owner's order); never written anywhere; repo copies use aliases kNN
  * GPU tiers (owner 2026-12-13): accounts with L4x4 (QTRI_L4) -> NvidiaL4 + gemma-4-developer-agent grant (4x L4, 96 GB),
    others -> RTX PRO 6000 (NvidiaRtxPro6000 + generalist-gaming-agent); internet OFF; bootstrap verifies the tier (QL-A17/A18/A20)
  * 2 GPU + 5 CPU sessions per account, fill one account before the next (T6/T7); push as soon as a slot frees
  * >= 1.6 s between Kaggle API calls, 429 -> 90 s pause, never treated as job failure (QL-A49, QL-B10, HMM-OPS-13)
  * QUEUED > 20 min (L4x4) / 40 min (RTX) -> cancel only when status surely QUEUED, full code check, re-push on the SAME
    account; 3 such misses or 3 failed pushes on one account -> move job to another account (owner 2026-12-13);
    "Maximum batch GPU session" -> cool account 5 min, not a try
  * NO_GPU / wrong tier twice on one account -> that account gets no GPU for 2 h (QL-A51)
  * failure classes: INFRA (re-push once), CODE (hold node + siblings until code changes, QL-A58), OOM (hold)
  * offline assets per account (private asset kernels, HMM-OPS-18); jobs only go to accounts whose assets are COMPLETE;
    missing assets are pushed automatically (QL-A54, QR-A03)
  * release discipline: a track's code is bundled only after its pytest suite passes for that exact code hash (QL-B1)
  * node finished -> gates.py -> PASS/FAIL/BLOCKED/NEEDS_REVIEW; newly READY nodes dispatched in the same cycle
  * the process EXITS (re-invoking the agent) only when a decision is needed (review / code fix / missing code) and either
    nothing is running or the attention item is older than QTRI_ATTN_WINDOW s, or when all work is finished.
Usage: QTRI_ACC="tok1 tok2 ..." python3 ops/qtri.py loop|once|status|review <TRACK> <NODE> <STATUS> <reason>
"""
import base64, csv, glob, hashlib, importlib.util, io, json, os, re, subprocess, sys, tarfile, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HO = os.path.join(ROOT, "handoff_v3.1")
WORK = os.environ.get("QTRI_WORK") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "qtri_work")
STATE = os.path.join(WORK, "state.json")
EVLOG = os.path.join(WORK, "events.log")
ANON_STATE = os.path.join(ROOT, "ops", "state", "jobs_anon.json")
NODE_STATE = os.path.join(ROOT, "ops", "state", "nodes.json")
EVLOG_REPO = os.path.join(ROOT, "ops", "state", "events_anon.log")
GAP = float(os.environ.get("QTRI_API_GAP", "1.6"))
MAXG, MAXC = 2, 5
RTX_QUEUE_TIMEOUT = int(os.environ.get("QTRI_RTX_QUEUE_TIMEOUT", "2400"))     # 40 min (owner 2026-12-13; was 60)
L4_QUEUE_TIMEOUT = int(os.environ.get("QTRI_L4_QUEUE_TIMEOUT", "1200"))       # 20 min (owner 2026-12-13)
MISS_MOVE, PUSHFAIL_MOVE = 3, 3        # owner 2026-12-13: 3 queue-timeouts or 3 push failures on one account -> other account
GPU_SHAPES = ("rtx", "t4", "l4")
TIERS = {"l4": ("NvidiaL4", ["gemma-4-developer-agent"]), "rtx": ("NvidiaRtxPro6000", ["generalist-gaming-agent"]),
         "t4": ("NvidiaTeslaT4", [])}  # HMM-OPS-01: one table for shape + grant ("NvidiaL4X4" does not exist)
CPU_QUEUE_TIMEOUT = int(os.environ.get("QTRI_CPU_QUEUE_TIMEOUT", "2100"))
POLL_S = int(os.environ.get("QTRI_POLL_S", "30"))
ATTN_WINDOW = int(os.environ.get("QTRI_ATTN_WINDOW", "1200"))
TRACKS = {"CDQ": "cdq", "AKV": "akv", "REQ": "req", "CSGC": "csgc", "FQGQ": "fqgq", "CCIPQ": "ccipq"}
V04 = {"CSGC": "A", "FQGQ": "B", "CCIPQ": "C"}   # V0.4 branches: DAG = handoff_v0.4/V04_THREE_BRANCH_DAG.csv


def v04_graph(tr):
    """{node: [deps]} for one V0.4 branch; job ids A0-01 -> node A0_01."""
    out = {}
    with open(os.path.join(ROOT, "handoff_v0.4", "V04_THREE_BRANCH_DAG.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["job_id"].startswith(V04[tr]):
                d = r["dependencies"].strip()
                out[r["job_id"].replace("-", "_")] = [] if d in ("", "None") else [x.strip().replace("-", "_") for x in d.split(",")]
    return out
FAKE = os.environ.get("QTRI_FAKE") == "1"                                       # policy tests without Kaggle
_last = [0.0]
_lock = threading.Lock()
_pause_until = [0.0]
sys.path.insert(0, HO)
import scheduler_reference as SR      # noqa: E402  (unchanged handoff code)
import priority_scheduler as PS       # noqa: E402

ASSET_SPECS = json.load(open(os.path.join(ROOT, "ops", "assets", "specs.json")))
ASSET_SRC = os.path.join(ROOT, "ops", "assets", "asset_kernel.py")


# ----------------------------------------------------------------------------------------------- utilities
def now():
    return time.time()


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t or now()))


_ALIAS = {}


def anon(s):
    for u, a in _ALIAS.items():
        if u:
            s = s.replace(u, a)
    return s


def ev(msg):
    os.makedirs(WORK, exist_ok=True)
    line = utc() + " " + msg
    print(line, flush=True)
    with open(EVLOG, "a") as f:
        f.write(line + "\n")
    if FAKE:
        return
    os.makedirs(os.path.dirname(EVLOG_REPO), exist_ok=True)
    with open(EVLOG_REPO, "a") as f:
        f.write(anon(line) + "\n")


def kg(token, *args, timeout=240):
    """One Kaggle CLI call behind the process-wide gap; 429 -> 90 s pause and retry (max 4)."""
    if FAKE:
        return FAKE_KG(token, *args)
    env = {k: v for k, v in os.environ.items() if k not in ("QTRI_ACC", "KAGGLE_USERNAME", "KAGGLE_KEY")}
    env["KAGGLE_API_TOKEN"] = token
    out, rc = "", 1
    for _ in range(4):
        with _lock:
            w = max(_last[0] + GAP, _pause_until[0]) - now()
            if w > 0:
                time.sleep(w)
            try:
                r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout, env=env)
                out, rc = r.stdout + r.stderr, r.returncode
            except subprocess.TimeoutExpired:
                out, rc = "TIMEOUT", 124
            _last[0] = now()
        if "429" in out or "Too Many Requests" in out:
            ev("API 429: pause 90 s")
            _pause_until[0] = now() + 90
            continue
        return rc, out
    return rc, out


FAKE_KG = None   # set by tests


def slug(s):
    return re.sub(r"[^a-z0-9-]", "-", s.lower())[:50].strip("-")


def sha_dir(d, pats=("*.py", "*.json", "*.md", "*.csv", "*.txt")):
    h = hashlib.sha256()
    for p in sorted(sum((glob.glob(os.path.join(d, "**", q), recursive=True) for q in pats), [])):
        if "__pycache__" in p or "/tests/" in p and p.endswith(".json"):
            continue
        h.update(os.path.relpath(p, d).encode())
        h.update(open(p, "rb").read())
    return h.hexdigest()[:12]


# ----------------------------------------------------------------------------------------------- accounts
def accounts():
    toks = os.environ.get("QTRI_ACC", "").split()
    if not toks:
        sys.exit("QTRI_ACC empty: refuse to run with 0 accounts (QL-A57)")
    cache_f = os.path.join(WORK, "users.json")
    os.makedirs(WORK, exist_ok=True)
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    no_rtx = set(os.environ.get("QTRI_NO_RTX", "").split())          # aliases without competition acceptance
    l4 = set(os.environ.get("QTRI_L4", "").split())                   # aliases entered in the L4x4 competition (probe 2026-12-13)
    t4_only = set(os.environ.get("QTRI_T4_ONLY", "").split())        # aliases that only get T4 x2 (owner info)
    retired = set(os.environ.get("QTRI_RETIRE", "").split())         # polled, never given new jobs (QL-A50)
    accs = []
    for i, t in enumerate(toks):
        key = hashlib.sha256(t.encode()).hexdigest()[:12]
        if key not in cache:
            rc, out = kg(t, "config", "view")
            m = re.search(r"username:\s*(\S+)", out)
            cache[key] = m.group(1) if m else None
        alias = f"k{i + 1:02d}"
        accs.append({"alias": alias, "user": cache[key], "token": t, "rtx": alias not in no_rtx and alias not in t4_only,
                     "t4": alias in t4_only, "l4": alias in l4, "retired": alias in retired})
        _ALIAS[cache[key]] = alias
    json.dump(cache, open(cache_f, "w"))
    bad = [a["alias"] for a in accs if not a["user"]]
    if bad:
        ev(f"WARN accounts without username (token invalid?): {bad}")
    return [a for a in accs if a["user"]]


# ----------------------------------------------------------------------------------------------- state
def load_state():
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    st.setdefault("jobs", {})
    st.setdefault("assets", {})          # "<user>/<asset>" -> {status, pushed_at}
    st.setdefault("acc", {})             # user -> {cool_until, rtx_cool_until, no_gpu}
    st.setdefault("attn", {})            # key -> {msg, since}
    st.setdefault("code_ok", {})         # track -> code hash whose tests passed
    if os.path.exists(NODE_STATE):
        st["nodes"] = json.load(open(NODE_STATE))
    else:
        tmpl = json.load(open(os.path.join(HO, "state_template.json")))["tracks"]
        st["nodes"] = {t: {i: {"status": v["status"]} for i, v in d.items()} for t, d in tmpl.items()}
    for tr in V04:
        nd = st["nodes"].setdefault(tr, {})
        for i in v04_graph(tr):
            nd.setdefault(i, {"status": "PENDING"})
    return st


def save_state(st):
    os.makedirs(WORK, exist_ok=True)
    nodes = st["nodes"]
    tmp = STATE + ".tmp"
    json.dump({k: v for k, v in st.items() if k != "nodes"}, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)
    os.makedirs(os.path.dirname(NODE_STATE), exist_ok=True)
    json.dump(nodes, open(NODE_STATE + ".tmp", "w"), indent=1, sort_keys=True)
    os.replace(NODE_STATE + ".tmp", NODE_STATE)
    anon_jobs = {j: {k: (anon(v) if isinstance(v, str) else v) for k, v in s.items() if k not in ("log_tail", "owner")}
                 for j, s in st["jobs"].items()}
    if not any(_ALIAS):          # CLI without accounts: cannot anonymize -> leave the repo copy untouched
        return
    txt = anon(json.dumps(anon_jobs, indent=1, sort_keys=True))   # also dict keys (e.g. per-account misses)
    open(ANON_STATE + ".tmp", "w").write(txt)
    os.replace(ANON_STATE + ".tmp", ANON_STATE)


def attn(st, key, msg):
    if key not in st["attn"]:
        st["attn"][key] = {"msg": msg, "since": now()}
        ev(f"ATTENTION {key}: {msg}")


# ----------------------------------------------------------------------------------------------- track code
def track_dir(tr):
    return os.path.join(ROOT, "tracks", TRACKS[tr])


REL = os.path.join(ROOT, "ops", "releases")


def rel_code(tr):
    """Released snapshot of the track code (QL-B1: kernels are built only from a tested release)."""
    return os.path.join(REL, TRACKS[tr], "code")


def rel_shared(tr):
    return os.path.join(REL, TRACKS[tr], "shared")


def release(tr):
    import shutil
    src = os.path.join(track_dir(tr), "code")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests"], cwd=src, capture_output=True, text=True, timeout=1800)
    print((r.stdout + r.stderr)[-800:])
    if r.returncode != 0:
        sys.exit(f"RELEASE {tr} refused: tests fail")
    dst = os.path.join(REL, TRACKS[tr])
    shutil.rmtree(dst, ignore_errors=True)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    shutil.copytree(src, os.path.join(dst, "code"), ignore=ign)
    shutil.copytree(os.path.join(ROOT, "tracks", "shared"), os.path.join(dst, "shared"), ignore=ign)
    h = sha_dir(os.path.join(dst, "code")) + "-" + sha_dir(os.path.join(dst, "shared"))
    json.dump({"track": tr, "hash": h, "utc": utc()}, open(os.path.join(dst, "RELEASE.json"), "w"))
    print(f"RELEASED {tr} {h}")


def selections(tr):
    p = os.path.join(track_dir(tr), "state", "selections.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def track_jobs(tr):
    """jobs(sel) from tracks/<t>/code/jobs.py; [] if the track has no code yet."""
    p = os.path.join(rel_code(tr), "jobs.py")
    if not os.path.exists(p):
        return []
    spec = importlib.util.spec_from_file_location(f"jobs_{tr}", p)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(p))
    try:
        spec.loader.exec_module(m)
        js = m.jobs(selections(tr))
    finally:
        sys.path.pop(0)
    for j in js:
        j["track"] = tr
        assert re.fullmatch(r"[a-z0-9-]{3,40}", j["id"]), j["id"]
        assert j["kind"] in ("gpu", "cpu", "local"), j
        assert j.get("est_h", 1) < 11.5, j
    ids = [j["id"] for j in js]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    return js


def code_tests_ok(st, tr):
    """Release hash of the track (tests already passed at `qtri.py release`)."""
    p = os.path.join(REL, TRACKS[tr], "RELEASE.json")
    if not os.path.exists(p):
        return False, None
    return True, json.load(open(p))["hash"]


def bundle(tr):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for d, arc in [(rel_shared(tr), "tracks/shared"), (rel_code(tr), f"tracks/{TRACKS[tr]}/code")]:
            for f in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True)):
                if os.path.isfile(f) and "__pycache__" not in f and "/tests/" not in f and f.endswith((".py", ".json", ".txt", ".csv")):
                    tf.add(f, arcname=os.path.join(arc, os.path.relpath(f, d)))
    return base64.b64encode(buf.getvalue()).decode()


BOOT = r'''# qtri bootstrap (auto-generated) job __JID__ code __SHA__
import os, sys, json, base64, io, tarfile, subprocess, time
print("QTRI_START", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), flush=True)
SHAPE = __SHAPE__
ngpu = 0
if SHAPE in ("rtx", "t4", "l4"):
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        gpu = r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        gpu = ""
    names = [g for g in gpu.splitlines() if g.strip()]
    ngpu = len(names)
    print("QTRI_GPU", ngpu, "|".join(names), flush=True)
    want = {"l4": ("L4", 4), "rtx": ("RTX PRO 6000", 1), "t4": ("T4", 1)}[SHAPE]
    if ngpu < want[1] or not all(want[0] in g for g in names):      # silent downgrade (QL-A17) -> requeue, never run slow
        print("QTRI_NO_GPU wrong tier", SHAPE, flush=True); sys.exit(3)
src = "/kaggle/working/src"
os.makedirs(src, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall(src)
cfg = json.loads(__CFG__)
cfg["out"] = "/kaggle/working/out"; cfg["job_id"] = __JID_R__
os.makedirs(cfg["out"], exist_ok=True)
env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(src, "tracks/shared"), os.path.join(src, __CODE__)]),
           QTRI_CODE_SHA=__SHA_R__, PYTHONUNBUFFERED="1", QTRI_NGPU=str(ngpu), QTRI_SHAPE=SHAPE)
mon = None
if ngpu:                                              # GPU utilisation every 30 s (HMM-OPS-57): proves all GPUs work
    mon = subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                            "-l", "30"], stdout=open("/kaggle/working/gpu_util.csv", "w"), stderr=subprocess.DEVNULL)
rc = subprocess.call([sys.executable, os.path.join(src, __CODE__, "run.py"), json.dumps(cfg)], env=env, cwd=os.path.join(src, __CODE__))
if mon is not None:
    mon.kill()
    try:
        agg = {}
        for ln in open("/kaggle/working/gpu_util.csv"):
            i, u, m = [x.strip() for x in ln.split(",")]
            a = agg.setdefault(i, [0, 0.0, 0.0]); a[0] += 1; a[1] += float(u); a[2] = max(a[2], float(m))
        print("QTRI_GPU_UTIL", " ".join(f"gpu{i}:mean{a[1] / a[0]:.0f}%/peak{a[2] / 1024:.1f}GB" for i, a in sorted(agg.items())), flush=True)
    except Exception as e:
        print("QTRI_GPU_UTIL n/a", e, flush=True)
print("QTRI_EXIT", rc, flush=True)
import shutil; shutil.rmtree(src, ignore_errors=True)
sys.exit(rc)
'''


def build_kernel(job, owner, shape, code_sha, st):
    d = os.path.join(WORK, "kernels", job["id"])
    os.makedirs(d, exist_ok=True)
    code = f"tracks/{TRACKS[job['track']]}/code"
    src = BOOT.replace("__JID__", job["id"]).replace("__SHA__", code_sha).replace("__SHAPE__", repr(shape)) \
        .replace("__CFG__", repr(json.dumps(job["cfg"]))).replace("__JID_R__", repr(job["id"])) \
        .replace("__CODE__", repr(code)).replace("__SHA_R__", repr(code_sha))
    src = "BUNDLE = " + repr(bundle(job["track"])) + "\n" + src
    assert len(src) < 900_000, "kernel script too large (HMM-OPS-09)"
    open(os.path.join(d, "script.py"), "w").write(src)
    ks = [f"{owner}/{a}" for a in job.get("assets", [])]
    ks += [f"{owner}/{st['jobs'][p]['slug']}" for p in job.get("inputs_from", []) if p in st["jobs"]]
    meta = {"id": f"{owner}/{slug(job['id'])}", "title": slug(job["id"]), "code_file": "script.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": shape in GPU_SHAPES, "enable_tpu": False,
            "enable_internet": shape not in ("rtx", "l4"), "dataset_sources": [], "kernel_sources": ks, "model_sources": [],
            "competition_sources": TIERS[shape][1] if shape in TIERS else []}
    if shape in TIERS:
        meta["machine_shape"] = TIERS[shape][0]
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    return d


# ----------------------------------------------------------------------------------------------- assets
def asset_ok(st, a, name):
    return st["assets"].get(f"{a['user']}/{name}", {}).get("status") == "COMPLETE"


def push_asset(st, a, name):
    d = os.path.join(WORK, "assets", a["alias"], name)
    os.makedirs(d, exist_ok=True)
    spec = dict(ASSET_SPECS[name], name=name)
    open(os.path.join(d, "script.py"), "w").write("import os, json\nos.environ['QTRI_ASSET_SPEC']=json.dumps(" + repr(spec) + ")\n" + open(ASSET_SRC).read())
    meta = {"id": f"{a['user']}/{name}", "title": name, "code_file": "script.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
            "kernel_sources": [], "model_sources": [], "competition_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"))
    rc, out = kg(a["token"], "kernels", "push", "-p", d, timeout=600)
    ok = rc == 0 and "successfully" in out.lower()
    st["assets"][f"{a['user']}/{name}"] = {"status": "PUSHED" if ok else "PUSHFAIL", "pushed_at": now(), "tries":
                                         st["assets"].get(f"{a['user']}/{name}", {}).get("tries", 0) + 1}
    ev(f"ASSET-PUSH {a['alias']}/{name} {'ok' if ok else 'FAIL ' + out.strip()[-160:]}")
    return ok


def kstatus(a, ref):
    rc, out = kg(a["token"], "kernels", "status", ref)
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?([A-Za-z_]+)', out)
    return m.group(1).upper() if m else ("NOTFOUND" if "404" in out or "not found" in out.lower() else "UNKNOWN")


def refresh_assets(st, accs, wanted):
    """Poll unfinished asset kernels; push wanted-but-missing ones (CPU slot permitting)."""
    for a in accs:
        if a["retired"] or not (a["rtx"] or a.get("t4") or a.get("l4")):
            continue
        for name in sorted(wanted):
            key = f"{a['user']}/{name}"
            s = st["assets"].get(key)
            if s is None:
                if cpu_used(st, a) < MAXC:
                    stt = kstatus(a, key)          # maybe pushed by hand earlier
                    if stt in ("COMPLETE", "RUNNING", "QUEUED"):
                        st["assets"][key] = {"status": stt, "pushed_at": now()}
                    else:
                        push_asset(st, a, name)
                continue
            if s["status"] in ("PUSHED", "QUEUED", "RUNNING", "UNKNOWN"):
                stt = kstatus(a, key)
                if stt != s["status"]:
                    ev(f"ASSET {a['alias']}/{name} {stt}")
                s["status"] = stt
                if stt in ("ERROR", "CANCEL_ACKNOWLEDGED"):
                    if s.get("tries", 1) < 3:
                        push_asset(st, a, name)
                    else:
                        attn(st, f"asset-{a['alias']}-{name}", "asset kernel failed 3x")
            elif s["status"] == "PUSHFAIL" and now() - s["pushed_at"] > 600 and s.get("tries", 1) < 3:
                push_asset(st, a, name)


def cpu_used(st, a):
    n = sum(1 for k, s in st["assets"].items() if k.startswith(a["user"] + "/") and s["status"] in ("PUSHED", "QUEUED", "RUNNING"))
    return n + sum(1 for s in st["jobs"].values() if s.get("owner") == a["user"] and s.get("shape") == "cpu"
                   and s["status"] in ("PUSHED", "QUEUED", "RUNNING"))


def gpu_used(st, a):
    return sum(1 for s in st["jobs"].values() if s.get("owner") == a["user"] and s.get("shape") in GPU_SHAPES
               and s["status"] in ("PUSHED", "QUEUED", "RUNNING"))


# ----------------------------------------------------------------------------------------------- scheduling
def node_status(st, tr, n):
    return st["nodes"][tr].get(n, {}).get("status", "PENDING")


def dispatchable_nodes(st):
    """[(type, track, node)] READY per scientific DAG + V3.1 priority overlay."""
    out = []
    force = set(os.environ.get("QTRI_FORCE", "").split())   # owner-approved overlay overrides "TR/NODE"
    hold = set(os.environ.get("QTRI_HOLD", "").split())     # "TR/NODE": never dispatch until owner removes it (Q19)
    for tr in TRACKS:
        if tr in V04:   # V0.4: strict DAG, all deps PASS; failure prunes only this branch
            for i, dps in v04_graph(tr).items():
                nd = st["nodes"][tr]
                if f"{tr}/{i}" in hold or nd.get(i, {}).get("status", "PENDING") != "PENDING":
                    continue
                if all(nd.get(d, {}).get("status") == "PASS" for d in dps):
                    out.append((1, tr, i, "READY"))
            continue
        g, p = PS.validate_policy(tr)
        for i in g:
            if f"{tr}/{i}" in hold:
                continue
            if f"{tr}/{i}!" in force:  # owner-approved descriptive run despite FAILed parent (2026-12-13; cannot unblock gates)
                v = "READY" if st["nodes"][tr].get(i, {}).get("status") == "PENDING" else "DONE"
            elif f"{tr}/{i}" in force:   # scientific DAG only (priority overlay waived by owner decision)
                v, _ = PS.check_node(g, st["nodes"][tr], i)
            else:
                v, _ = PS.dispatch(tr, g, p, st["nodes"][tr], i)
            if v in ("READY", "READY_REVIEW"):
                out.append((int(p[i]["priority_type"]), tr, i, v))
    return out


CRIT = {  # critical-path order inside Type 1 / Type 2 (PRIORITY_POLICY primary lanes)
    "CDQ": ["E01", "E02", "CN", "E03_Q", "E05", "E06", "E07", "E08_Q", "E09_Q", "CG_Q", "E04_Q", "E03_L", "E04_L", "E08_L", "E09_L", "CG_L", "CG_ALL"],
    "AKV": ["K01", "K02", "K08", "K03_Q", "K04_Q", "K05_Q", "K06_Q", "K07_Q", "K09R_Q", "K09T_Q", "KG_Q", "K03_L", "K04_L", "K05_L", "K06_L", "K07_L", "K09R_L", "K09T_L", "KG_L", "KG_ALL"],
    "CSGC": ["A0_01", "A0_02", "A1_01", "A2_01", "A3_01", "A4_01", "A5_01"],
    "FQGQ": ["B0_01", "B0_02", "B1_01", "B2_01", "B3_01", "B4_01", "B5_01"],
    "CCIPQ": ["C0_01", "C0_02", "C1_01", "C2_01", "C3_01", "C4_01", "C5_01"],
    "REQ": ["R01", "R03N", "R02_O", "R03_O", "R04_O", "R05_O", "R06_O", "R07_O", "R09_O", "R08_O", "RG_O", "R02_Q", "R03_Q", "R04_Q", "R05_Q", "R06_Q", "R07_Q", "R09_Q", "R08_Q", "RG_Q"],
}


def order_key(job, ptype, rr):
    tr = job["track"]
    pos = CRIT[tr].index(job["node"]) if job["node"] in CRIT[tr] else 99
    return (ptype, pos, rr.get(tr, 0), job.get("prio", 5), -job.get("est_h", 1))


def pick_account(st, accs, kind, job):
    """GPU: rtx accounts with assets ready, not cooled, fewer than 5 misses for this job; fill one account first."""
    js = st["jobs"].get(job["id"], {})
    avoid = set(js.get("avoid", []))
    pinned = None
    if job.get("inputs_from"):
        src = st["jobs"].get(job["inputs_from"][0], {})
        pinned = src.get("owner")
    cands = [a for a in accs if not a["retired"] and (pinned is None or a["user"] == pinned)]
    if kind == "gpu":
        t4 = [a for a in cands if a.get("t4")] if job.get("t4_ok") and not job.get("no_t4") else []
        cands = t4 + [a for a in cands if (a["rtx"] or a.get("l4")) and st["acc"].get(a["user"], {}).get("rtx_cool_until", 0) < now()]
    if len(avoid) < len(cands):            # only go back to avoided accounts when all are avoided (rule update 4)
        cands = [a for a in cands if a["user"] not in avoid]
    miss = js.get("misses", {})
    if kind == "gpu":   # SPREAD (owner 2026-12-12): Kaggle queues heavily-used accounts for 50-60+ min while
        # fresh accounts start at once -> fewest misses, then fewest live GPU jobs, then fewest pushes in 12 h
        recent = {}
        for s in st["jobs"].values():
            if s.get("owner") and now() - s.get("pushed_at", 0) < 43200:
                recent[s["owner"]] = recent.get(s["owner"], 0) + 1
        # owner 2026-12-13: L4x4 accounts first; a job that timed out goes back to the same account (sticky) until 3 misses
        sticky = js.get("sticky")
        cands = sorted(cands, key=lambda a: (a["user"] != sticky, not a.get("l4"), miss.get(a["user"], 0),
                                             gpu_used(st, a), recent.get(a["user"], 0)))
    else:
        cands = sorted(cands, key=lambda a: miss.get(a["user"], 0))
    for a in cands:
        acc = st["acc"].get(a["user"], {})
        if acc.get("cool_until", 0) > now():
            continue
        if not all(asset_ok(st, a, x) for x in job.get("assets", [])):
            continue
        if kind == "gpu" and gpu_used(st, a) < MAXG:
            return a
        if kind == "cpu" and cpu_used(st, a) < MAXC:
            return a
    return None


def push_job(st, accs, job, code_sha):
    kind = job["kind"]
    a = pick_account(st, accs, kind, job)
    if a is None:
        return False
    shape = ("t4" if a.get("t4") else "l4" if a.get("l4") else "rtx") if kind == "gpu" else "cpu"
    d = build_kernel(job, a["user"], shape, code_sha, st)
    rc, out = kg(a["token"], "kernels", "push", "-p", d, timeout=900)
    s = st["jobs"].setdefault(job["id"], {"track": job["track"], "node": job["node"], "kind": kind, "tries": 0, "misses": {}, "status": "TODO"})
    if rc != 0 or "successfully" not in out.lower():
        msg = out.strip()[-240:]
        ev(f"PUSHFAIL {job['id']} {a['alias']} {anon(msg)}")
        acc = st["acc"].setdefault(a["user"], {})
        if "Maximum" in out and "session" in out:
            acc["cool_until"] = now() + 300                 # slot drift (QL-A59): not a try
        elif "accept this competition" in out:
            a["l4" if shape == "l4" else "rtx"] = False
            attn(st, f"rules-{a['alias']}", f"{a['alias']} has not accepted competition rules: {shape} disabled for this account")
        else:
            acc["cool_until"] = now() + 120
            s["pushfails"] = s.get("pushfails", 0) + 1
            pf = s.setdefault("pushfails_acc", {})
            pf[a["user"]] = pf.get(a["user"], 0) + 1
            if pf[a["user"]] >= PUSHFAIL_MOVE:             # owner 2026-12-13: 3 failed pushes -> other account
                s.setdefault("avoid", []).append(a["user"])
                s.pop("sticky", None)
                ev(f"MOVE-ACC {job['id']} away from {a['alias']} after {PUSHFAIL_MOVE} push failures")
            if s["pushfails"] >= 3 * PUSHFAIL_MOVE:
                s["status"] = "NEEDS_FIX"
                attn(st, f"pushfail-{job['id']}", msg)
        return False
    s.update(owner=a["user"], alias=a["alias"], slug=slug(job["id"]), status="PUSHED", pushed_at=now(), shape=shape,
             code_sha=code_sha, est_h=job.get("est_h"))
    s["tries"] += 1
    ev(f"PUSH {job['id']} [{job['track']}/{job['node']}] -> {a['alias']} ({shape}) code {code_sha}")
    return True


def run_local(st, job, code_sha):
    tr = job["track"]
    dest = os.path.join(track_dir(tr), "results", job["id"])
    out = os.path.join(dest, "out")
    os.makedirs(out, exist_ok=True)
    cfg = dict(job["cfg"], out=out, job_id=job["id"])
    code = rel_code(tr)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([rel_shared(tr), code]), QTRI_CODE_SHA=code_sha)
    env.pop("QTRI_ACC", None)
    s = st["jobs"].setdefault(job["id"], {"track": tr, "node": job["node"], "kind": "local", "tries": 0})
    s.update(status="RUNNING", started_at=now(), code_sha=code_sha, tries=s["tries"] + 1)
    ev(f"LOCAL {job['id']} [{tr}/{job['node']}]")
    try:
        r = subprocess.run([sys.executable, os.path.join(code, "run.py"), json.dumps(cfg)], cwd=code, env=env,
                           capture_output=True, text=True, timeout=900)
        log = r.stdout + r.stderr
        rc = r.returncode
    except subprocess.TimeoutExpired as e:
        log, rc = f"TIMEOUT {e}", 124
    open(os.path.join(dest, "run.log"), "w").write(log)
    ok = rc == 0 and os.path.exists(os.path.join(out, "meta.json")) and json.load(open(os.path.join(out, "meta.json"))).get("status") == "DONE"
    s.update(status="DONE" if ok else "CODE_FAIL", finished_at=now())
    ev(f"{s['status']} {job['id']} (local rc={rc})")
    if not ok:
        attn(st, f"code-{job['id']}", log[-500:])


def poll_job(st, accs, jid, job):
    s = st["jobs"][jid]
    a = next((x for x in accs if x["user"] == s["owner"]), None)
    if a is None:
        attn(st, f"orphan-{jid}", "owner account not in QTRI_ACC (do not remove tokens with live kernels, QL-A50)")
        return
    stt = kstatus(a, f"{s['owner']}/{s['slug']}")
    t = now()
    if stt in ("QUEUED", "RUNNING"):
        if stt == "RUNNING" and s["status"] != "RUNNING":
            s["started_at"] = t
            ev(f"RUNNING {jid} on {a['alias']} (queued {int((t - s['pushed_at']) / 60)} min)")
        s["status"] = stt
        limit = L4_QUEUE_TIMEOUT if s["shape"] == "l4" else RTX_QUEUE_TIMEOUT if s["shape"] in GPU_SHAPES else CPU_QUEUE_TIMEOUT
        if stt == "QUEUED" and t - s["pushed_at"] > limit:
            cancel_requeue(st, a, jid, "QUEUE-TIMEOUT")
        if stt == "RUNNING" and s.get("est_h") and t - s["started_at"] > max(2 * s["est_h"], s["est_h"] + 2) * 3600:
            attn(st, f"hang-{jid}", f"RUNNING {int((t - s['started_at']) / 3600)} h > 2x estimate")
    elif stt in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
        download(st, a, jid, job, stt)
    else:
        s["unknown"] = s.get("unknown", 0) + 1          # never cancel on UNKNOWN (QL-B10)


def cancel_requeue(st, a, jid, why):
    s = st["jobs"][jid]
    stt = kstatus(a, f"{s['owner']}/{s['slug']}")
    if stt != "QUEUED":                                   # only cancel when surely QUEUED
        return
    rc, out = kg(a["token"], "kernels", "delete", f"{s['owner']}/{s['slug']}", "-y")
    m = s.setdefault("misses", {})
    m[a["user"]] = m.get(a["user"], 0) + 1
    if m[a["user"]] >= MISS_MOVE:
        s.setdefault("avoid", []).append(a["user"])
        ev(f"MOVE-ACC {jid} away from {a['alias']} after {MISS_MOVE} misses")
        s.pop("sticky", None)
    else:
        s["sticky"] = a["user"]                           # owner 2026-12-13: re-push on the SAME account until 3 misses
    s["status"] = "TODO"
    s["needs_codecheck"] = True
    ev(f"{why} {jid} on {a['alias']} cancelled (rc={rc}); miss {m[a['user']]} on this account")


def classify(log, stt, has_meta_done):
    if has_meta_done and stt == "COMPLETE":
        return "DONE"
    if "QTRI_NO_GPU" in log:
        return "NO_GPU"
    if "QTRI_OOM" in log or "OutOfMemoryError" in log or "CUDA out of memory" in log:
        return "OOM"
    if "QTRI_JOB_FAILED" in log or "Traceback" in log:
        return "CODE_FAIL"
    return "INFRA_FAIL"


def download(st, a, jid, job, stt):
    s = st["jobs"][jid]
    dest = os.path.join(track_dir(job["track"]), "results", jid)
    os.makedirs(dest, exist_ok=True)
    rc, out = kg(a["token"], "kernels", "output", f"{s['owner']}/{s['slug']}", "-p", dest, "-o", timeout=1800)
    log = ""
    for f in glob.glob(os.path.join(dest, "**", "*.log"), recursive=True):
        try:
            raw = open(f, errors="ignore").read()
            try:
                raw = "".join(e.get("data", "") for e in json.loads(raw))
                open(f.replace(".log", ".txt"), "w").write(raw)
            except ValueError:
                pass
            log += raw
        except OSError:
            pass
    for f in glob.glob(os.path.join(dest, "**", "*"), recursive=True):    # anonymize (QL-A31/A55)
        if os.path.isfile(f) and os.path.getsize(f) < 50e6 and f.endswith((".log", ".json", ".txt", ".csv", ".jsonl", ".md", ".html")):
            t = open(f, errors="ignore").read()
            t2 = anon(t)
            if t2 != t:
                open(f, "w").write(t2)
    for f in glob.glob(os.path.join(dest, "**", "*.html"), recursive=True):
        os.remove(f)
    mp = os.path.join(dest, "out", "meta.json")
    done = os.path.exists(mp) and json.load(open(mp)).get("status") == "DONE"
    c = classify(log, stt, done)
    s.update(finished_at=now(), kaggle_state=stt, log_tail=anon(log[-1500:]))
    if c == "DONE":
        s["status"] = "DONE"
        s["wall_h"] = round((now() - s.get("started_at", s["pushed_at"])) / 3600, 2)
    elif c == "NO_GPU":
        acc = st["acc"].setdefault(a["user"], {})
        acc["no_gpu"] = acc.get("no_gpu", 0) + 1
        if acc["no_gpu"] >= 2:
            acc["rtx_cool_until"] = now() + 7200
            ev(f"TIER-COOL {a['alias']}: NO_GPU/wrong tier twice -> no GPU for 2 h")
            attn(st, f"nogpu-{a['alias']}", f"{a['alias']} got a machine without GPU twice on RTX (verify/accept competition rules?)")
        s["status"] = "TODO"
    elif c == "INFRA_FAIL" and s.get("infra", 0) < 1:
        s["infra"] = s.get("infra", 0) + 1
        s["status"] = "TODO"                              # retry once with identical config (ORCHESTRATION §5)
    else:
        s["status"] = c if c != "INFRA_FAIL" else "BLOCKED_INFRA"
        attn(st, f"fail-{jid}", f"{c}: {anon(log[-700:])}")
    ev(f"{s['status']} {jid} ({stt}, {c}) on {a['alias']}")


def node_done(st, tr, node, js):
    shards = [j for j in js if j["node"] == node]
    return bool(shards) and all(st["jobs"].get(j["id"], {}).get("status") == "DONE" for j in shards)


def run_gate(st, tr, node):
    code = rel_code(tr)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([rel_shared(tr), code]), QTRI_TRACK_ROOT=track_dir(tr))
    env.pop("QTRI_ACC", None)
    try:
        r = subprocess.run([sys.executable, os.path.join(code, "gates.py"), node, os.path.join(track_dir(tr), "results")],
                           cwd=code, env=env, capture_output=True, text=True, timeout=1800)
        line = [x for x in r.stdout.strip().splitlines() if x.startswith("{")][-1]
        res = json.loads(line)
    except Exception as e:  # noqa: BLE001
        attn(st, f"gate-{tr}-{node}", f"gates.py crashed: {repr(e)[:200]} {locals().get('r') and (r.stderr or '')[-400:]}")
        return
    stt = res.get("status")
    n = st["nodes"][tr].setdefault(node, {})
    n["gate_result"] = {"status": stt, "utc": utc()}
    if stt in ("PASS", "FAIL", "BLOCKED"):
        n["status"] = stt
        n["evidence_ref"] = f"tracks/{TRACKS[tr]}/state/evidence/{node}.json"
        ev(f"GATE {tr}/{node} -> {stt}")
        st["attn"].pop(f"review-{tr}-{node}", None)
    else:
        n["status"] = "READY_REVIEW"
        attn(st, f"review-{tr}-{node}", f"gates.py says {stt}: {json.dumps(res)[:400]}")


def evidence_file(tr, node):
    p = os.path.join(track_dir(tr), "state", "evidence", f"{node}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def cycle(st, accs, final=False):
    # 1. poll live jobs
    plan = {}
    for tr in TRACKS:
        try:
            for j in track_jobs(tr):
                plan[j["id"]] = j
        except Exception as e:  # noqa: BLE001
            attn(st, f"jobs-{tr}", f"jobs.py failed: {repr(e)[:300]}")
    for jid, s in list(st["jobs"].items()):
        if s["status"] in ("PUSHED", "QUEUED", "RUNNING") and s["kind"] != "local":
            poll_job(st, accs, jid, plan.get(jid, {"track": s["track"], "node": s["node"]}))
    # 2. node completion -> gates
    by_track = {tr: [j for j in plan.values() if j["track"] == tr] for tr in TRACKS}
    gated = set()
    for tr in TRACKS:
        for node, n in st["nodes"][tr].items():
            if n.get("status") in ("PENDING", "READY", "RUNNING") and node_done(st, tr, node, by_track[tr]):
                run_gate(st, tr, node)
                gated.add(tr)
            if n.get("status") in ("PENDING", "READY", "RUNNING"):
                if any(st["jobs"].get(j["id"], {}).get("status") in ("CODE_FAIL", "OOM", "BLOCKED_INFRA", "NEEDS_FIX")
                       for j in by_track[tr] if j["node"] == node):
                    n["held"] = True                        # QL-A58: hold siblings until code changes
    # 2b. a gate may have written selections.json -> rebuild job configs BEFORE dispatch
    #     (bug 2026-12-12: R03_O was pushed with the pre-gate cfg, gptq instead of the locked rtn)
    for tr in gated:
        try:
            for j in track_jobs(tr):
                plan[j["id"]] = j
        except Exception as e:  # noqa: BLE001
            attn(st, f"jobs-{tr}", f"jobs.py failed: {repr(e)[:300]}")
        by_track[tr] = [j for j in plan.values() if j["track"] == tr]
    # 3. dispatch
    ready = dispatchable_nodes(st)
    wanted_assets = set()
    rr = {}
    queue = []
    for ptype, tr, node, v in ready:
        n = st["nodes"][tr].setdefault(node, {})
        shards = [j for j in by_track[tr] if j["node"] == node]
        if v == "READY_REVIEW":                              # gate nodes: evidence file or review needed
            evd = evidence_file(tr, node)
            if node in ("CN", "K08", "R03N") and evd is None:
                continue                                      # audit agent still working
            if n.get("status") != "READY_REVIEW":
                n["status"] = "READY_REVIEW"
            attn(st, f"review-{tr}-{node}", "gate node ready for evidence review" + (f" (evidence {evd.get('status')})" if evd else ""))
            continue
        if not shards:
            attn(st, f"nocode-{tr}-{node}", "node READY but jobs.py has no shards (phase-2 code needed)")
            continue
        if n.get("held"):
            ok, h = code_tests_ok(st, tr)
            held_sha = {st["jobs"].get(j["id"], {}).get("code_sha") for j in shards}
            if h in held_sha or not ok:
                continue
            n["held"] = False                                  # code changed and tests pass -> release
            for j in shards:
                js = st["jobs"].get(j["id"])
                if js and js["status"] in ("CODE_FAIL", "OOM", "BLOCKED_INFRA", "NEEDS_FIX"):
                    js["status"] = "TODO"
                    ev(f"REQUEUE {j['id']} after code change")
        n["active"] = True                                     # scheduler status stays PENDING until gates.py decides
        for j in shards:
            s = st["jobs"].get(j["id"], {})
            if s.get("status", "TODO") == "TODO" and all(k in flat(selections(tr)) for k in j.get("needs", [])):
                queue.append((order_key(j, ptype, rr), j))
                wanted_assets.update(j.get("assets", []))
    # assets wanted by any shard of a non-terminal node of wave 1 (pre-stage, so Type-2 can start the moment it unlocks)
    for j in plan.values():
        if node_status(st, j["track"], j["node"]) not in ("PASS", "FAIL", "BLOCKED", "NOT_APPLICABLE"):
            wanted_assets.update(j.get("assets", []))
    refresh_assets(st, accs, wanted_assets)
    queue.sort(key=lambda x: x[0])
    for _, j in queue:
        ok, h = code_tests_ok(st, j["track"])
        if not ok:
            continue
        if j["kind"] == "local":
            run_local(st, j, h)
            continue
        if push_job(st, accs, j, h):
            rr[j["track"]] = rr.get(j["track"], 0) + 1
    save_state(st)
    return plan


def flat(d, p=""):
    out = set()
    for k, v in d.items():
        out.add(p + k)
        if isinstance(v, dict):
            out |= flat(v, p + k + ".")
    return out


def live(st):
    return [j for j, s in st["jobs"].items() if s["status"] in ("PUSHED", "QUEUED", "RUNNING")] + \
           [k for k, s in st["assets"].items() if s["status"] in ("PUSHED", "QUEUED", "RUNNING")]


def git_sync(msg):
    """Commit results/state (anonymized) and push to the session branch; retries with backoff."""
    if FAKE or os.environ.get("QTRI_NO_GIT") == "1":
        return
    names = [u for u in _ALIAS if u]
    subprocess.run(["git", "add", "-A", "tracks", "ops/state"], cwd=ROOT, capture_output=True)
    diff = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    if not diff:
        return
    for f in diff:                                          # QL-A55: never commit real account names / tokens
        p = os.path.join(ROOT, f)
        if os.path.isfile(p) and os.path.getsize(p) < 50e6:
            t = open(p, errors="ignore").read()
            if any(n in t for n in names) or "KGAT_" in t:
                subprocess.run(["git", "reset", "-q", "HEAD", f], cwd=ROOT)
                ev(f"GIT-SKIP {f}: contains account name/token")
    trailer = "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_013SmcSzhSaeeqfG78jtshQ3"
    subprocess.run(["git", "commit", "-q", "-m", msg + trailer], cwd=ROOT, capture_output=True)
    br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for k in range(4):
        r = subprocess.run(["git", "push", "-q", "-u", "origin", br], cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            return
        time.sleep(2 ** (k + 1))
    ev(f"GIT-PUSH failed: {r.stderr[-200:]}")


def main():
    cmd = sys.argv[1]
    if cmd == "release":
        release(sys.argv[2])
        return
    accs = accounts()
    st = load_state()
    if cmd == "status":
        for jid, s in sorted(st["jobs"].items()):
            print(jid, s["status"], s.get("alias", "-"), s.get("node"))
        for tr in TRACKS:
            print(tr, {k: v["status"] for k, v in st["nodes"][tr].items() if v.get("status") != "PENDING"})
        print("ATTN", json.dumps(st["attn"], indent=1))
        return
    if cmd == "review":                                     # agent-reviewed decision for a gate / node
        tr, node, stt, reason = sys.argv[2], sys.argv[3], sys.argv[4], " ".join(sys.argv[5:])
        assert stt in ("PASS", "FAIL", "BLOCKED", "NOT_APPLICABLE", "PENDING", "STALE")
        n = st["nodes"][tr].setdefault(node, {})
        n.update(status=stt, review={"by": "orchestrator-agent", "reason": reason, "utc": utc()})
        ref = f"tracks/{TRACKS[tr]}/state/evidence/{node}.json"
        if os.path.exists(os.path.join(ROOT, ref)):
            n["evidence_ref"] = ref
        for k in [k for k in st["attn"] if k.endswith(f"-{tr}-{node}")]:
            st["attn"].pop(k)
        ev(f"REVIEW {tr}/{node} -> {stt}: {reason}")
        save_state(st)
        return
    if cmd == "release":
        release(sys.argv[2])
        return
    if cmd == "unattn":
        for k in sys.argv[2:]:
            st["attn"].pop(k, None)
        save_state(st)
        return
    if cmd == "requeue":                                   # after a fix: job ids back to TODO
        for jid in sys.argv[2:]:
            if jid in st["jobs"]:
                st["jobs"][jid]["status"] = "TODO"
                st["attn"].pop(f"fail-{jid}", None)
                st["attn"].pop(f"code-{jid}", None)
        save_state(st)
        return
    ev(f"START accounts={len(accs)} l4={sum(bool(a.get('l4')) for a in accs)} rtx={sum(a['rtx'] for a in accs)} t4={sum(bool(a.get('t4')) for a in accs)} pid={os.getpid()}")
    last_sync = 0
    while True:
        n_done_before = sum(1 for s in st["jobs"].values() if s["status"] == "DONE")
        cycle(st, accs)
        n_done = sum(1 for s in st["jobs"].values() if s["status"] == "DONE")
        if n_done != n_done_before or now() - last_sync > 1800:
            git_sync(f"qtri: results/state sync ({n_done} jobs done)")
            last_sync = now()
        if cmd == "once":
            return
        old = [k for k, v in st["attn"].items() if now() - v["since"] > ATTN_WINDOW]
        gpu_live = [j for j in live(st) if not j.count("/")]
        quiet = tuple(x for x in os.environ.get("QTRI_QUIET", "").split(",") if x)
        loud = {k: v for k, v in st["attn"].items() if not (quiet and k.startswith(quiet))}
        old = [k for k in old if k in loud]
        # Never stop while any job is live or dispatchable work exists (lost 8 h on 2026-12-11):
        # attention is logged to WORK/attention.json for the agent; exit only when stuck.
        json.dump(st["attn"], open(os.path.join(WORK, "attention.json"), "w"), indent=1)
        if loud and old and not live(st):
            ev(f"EXIT for attention: {sorted(st['attn'])}")
            git_sync("qtri: state before attention exit")
            sys.exit(10)
        if not live(st) and not st["attn"]:
            ev("EXIT: nothing running, nothing dispatchable")
            git_sync("qtri: idle")
            sys.exit(0)
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
