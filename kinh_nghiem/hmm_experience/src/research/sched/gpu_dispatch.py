#!/usr/bin/env python3
"""GPU commit dispatcher: the user's mandatory GPU policy (ke_hoach/KE_HOACH_V9.md section 1, 03/12/2026) for EVERY GPU kernel.

Policy (per job):
  tier 1  RTX PRO 6000   machine_shape NvidiaRtxPro6000 + competition generalist-gaming-agent   (1 GPU expected)
  tier 2  L4 x4          machine_shape NvidiaL4         + competition gemma-4-developer-agent   (4 GPUs; NOT acc27)
  tier 3  T4 x2          machine_shape NvidiaTeslaT4    (no competition)                         (2 GPUs)
  * Competition sources are MERGED with the kernel's own sources (dataset/kernel/model sources are kept as they are).
  * kaggle/gpu_guard.py is prepended to the code file: it prints "GPU_OK <names> <count>" (flushed) or "NO_GPU ..." and
    exits 97. No GPU_OK within NO_OUTPUT_S (10 min) of the push -> cancel (official SDK cancel_kernel_session) + re-push;
    NO_GPU -> cancel/re-push at once. Each such failure is one attempt; 3 attempts per tier, then the next tier.
  * Infra failures (stuck queue, NO_GPU, machine OOM, error before the guard ran, externally cancelled) -> re-push.
    CODE errors (Python traceback / non-zero exit after GPU_OK, SyntaxError, invalid sources, run-time limit) -> stop,
    report (out_dir/<job>/ERROR.log), never re-push.
  * "Maximum batch GPU session count" -> that account cools down 5 min, the job goes to another account (not an attempt);
    "must accept this competition's rules" -> (account, tier) excluded for good (shared book), not an attempt.
  * <= 2 GPU sessions per account (RTX + L4 + T4 + orchestrate.py "l4" CPU-on-GPU-VM sessions combined), counted in the
    shared book $SP/gpu_slots.json (fcntl lock) by every dispatcher of every agent; stale entries are released only when
    Kaggle reports the session terminal (`slots --cleanup`).
  * Every Kaggle call passes the cross-process gate of orchestrate.py ($SP/orch/.kaggle_gate, >= 1.5 s, 90 s cooldown on a
    rate limit; A70). CLI calls go through $SP/kag.sh; SDK-only calls (session id, status, logs, cancel) build a KaggleClient
    from the account's token, read in-process from $SP/secrets/accounts.tsv and never printed.
  * Pool mode: N jobs over an account pool, slots refilled every tick, outputs downloaded into out_dir/<job>/ on success,
    stragglers (> 2 x median GPU run time, or > 2 x expect_min) replicated once on another account; the first successful
    copy wins and the other copies are cancelled (D33). The state file is written atomically after every change: re-running
    the same command resumes (running sessions are re-attached, nothing is pushed twice).
  * Every finished attempt appends one line to research/sched/gpu_ledger.jsonl (old keys account/kernel/start_utc/wall_min/
    gpus/task kept; new: machine, tier, attempt, queue_s, run_s, outcome, reason, job, tag, sid, replica). queue_s = push ->
    the poll that saw GPU_OK (poll grid: 60 s, then every 90 s plus one poll at the deadline; GPU_OK runs: >= 120 s).
  * Kernel parameters: job "params" -> os.environ["GPU_JOB_PARAMS"] (JSON) set by the prepended header, plus GPU_JOB_ID
    and GPU_TIER; the guard writes /kaggle/working/gpu_guard.json (downloaded with the outputs).
Live-verified 03/12 (acc21, acc24): RTX probe GPU_OK seen, outputs + log downloaded, ledger lines written,
  slots released; SDK cancel of a QUEUED RTX session -> CANCELLED; a CPU-only session running the guard -> status ERROR
  with NO_GPU in the log -> judged infra/no_gpu.
Session id: the SDK has no direct getter; DownloadKernelOutput(owner, slug, version) answers with a redirect to
  .../download_zip/<kernel_session_id> even while the session is QUEUED (verified 03/12), which is what cancel and the
  log stream (GetKernelSessionLogsStream: SSE while running, persisted JSON after the end) need.

CLI (export SP=<scratchpad> first):
  python3 -m research.sched.gpu_dispatch run --state S.json --kdir DIR [--kdir DIR2 ..] | --jobs jobs.json
        --pool extract|compute|all|acc1,acc2 --out OUTDIR [--tag w9x1] [--params P.jsonl] [--no-output-min 10]
        [--poll 60] [--no-replicate] [--max-polls-per-min 20] [--no-download]
     jobs.json = [{"id": "j01", "kdir": "...", "params": {...}, "label": "...", "expect_min": 30, "download": true,
                   "public": false, "expect_gpus": true}, ..]   (only id + kdir required)
     --params P.jsonl with ONE --kdir = one job per JSON line (the kernel reads json.loads(os.environ["GPU_JOB_PARAMS"])).
  python3 -m research.sched.gpu_dispatch status --state S.json        # per-job summary
  python3 -m research.sched.gpu_dispatch slots [--cleanup]            # shared slot book (cleanup checks real status)
  python3 -m research.sched.gpu_dispatch stage --kdir DIR --acc A --tier rtx --dest D   # write a staged copy, no push
Python API:
  from research.sched.gpu_dispatch import dispatch
  st = dispatch([{"id": "j01", "kdir": "kaggle/x"}], state="S.json", pool="extract", out_dir="OUT", tag="w9x1")
  st["jobs"][0]["status"] in ("done", "code_error", "failed"); ["winner"] = "acc/slug"; ["result_dir"] = OUT/j01
Pools: accounts.tsv order; extract = accounts 1-10 (GPU extraction lane), compute = 11-20 (GPU compute lane)."""
import os, sys, json, time, re, shutil, fcntl, statistics, collections, threading, contextlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path: sys.path.insert(0, ROOT)

TIERS = (
    {"tier": "rtx", "machine_shape": "NvidiaRtxPro6000", "competition": "generalist-gaming-agent", "gpus": 1},
    {"tier": "l4", "machine_shape": "NvidiaL4", "competition": "gemma-4-developer-agent", "gpus": 4},
    {"tier": "t4", "machine_shape": "NvidiaTeslaT4", "competition": None, "gpus": 2},
)
ATTEMPTS_PER_TIER = 3
NO_OUTPUT_S = 600.0                     # user policy: no output 10 min after the push -> cancel + re-push
GPU_SLOTS = 2                           # GPU commit sessions per account (RTX and L4 combined; Kaggle limit)
T4_ONLY = {"acc29", "acc16"}        # user 04-05/12: these accounts can only use T4 x2 (never RTX / L4)
NO_RULES = {"l4": {"acc27"} | T4_ONLY, "rtx": set(T4_ONLY)}   # accounts excluded from a tier (03/12 probe; user)
GPU_LIMIT_COOLDOWN_S = 300.0
MAX_SESSION_S = 12.5 * 3600             # a Kaggle GPU session cannot run longer than 12 h: older book entries are stale
WAIT_POLL_S = 90.0                      # poll interval while waiting for GPU_OK (plus one poll right at the 10-min deadline)
MAX_PUSH_ERRORS = 6
GUARD_FILE = os.path.join(ROOT, "kaggle", "gpu_guard.py")
LEDGER = os.environ.get("GPU_LEDGER") or os.path.join(ROOT, "research", "sched", "gpu_ledger.jsonl")
TERMINAL_JOB = ("done", "code_error", "failed")
LIVE = ("pushing", "pushed", "running", "downloading")


def sp_dir():
    sp = os.environ.get("SP")
    if not sp: raise SystemExit("gpu_dispatch: export SP=<scratchpad> first (kag.sh, tokens, gate and slot book live there)")
    return sp


def atomic_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def utc(t): return time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(t))


def pool_accounts(spec, tsv=None):
    from research.sched.accounts import granted
    if isinstance(spec, (list, tuple)): return list(spec)
    g = granted(tsv)
    if spec == "extract": return g[:10]
    if spec == "compute": return g[10:20]
    if spec == "all": return g
    return [a.strip() for a in spec.split(",") if a.strip()]


# ----------------------------------------------------------------------------------------------------------- log parsing
def log_text(raw):
    """Kaggle log (persisted JSON array, SSE 'data: {...}' lines, or plain text) -> plain text."""
    if not raw: return ""
    s = raw.strip()
    if s.startswith("["):
        try:
            return "".join(e.get("data", "") for e in json.loads(s) if isinstance(e, dict))
        except ValueError:
            pass
    out = []
    for ln in raw.splitlines():
        if ln.startswith("data:"):
            p = ln[5:].strip()
            if p == "END_OF_LOG": continue
            try:
                e = json.loads(p); out.append(e.get("data", "") if isinstance(e, dict) else str(e)); continue
            except ValueError:
                ln = p
        out.append(ln + "\n")
    return "".join(out)


GPU_OK_RE = re.compile(r"^GPU_OK (.*) (\d+)\s*$", re.M)
NO_GPU_RE = re.compile(r"^NO_GPU\b(.*)$", re.M)
TRACE_RE = re.compile(r"Traceback \(most recent call last\)|^(SyntaxError|IndentationError|TabError): ", re.M)


def parse_log(raw):
    t = log_text(raw)
    m = GPU_OK_RE.search(t); n = NO_GPU_RE.search(t); tb = TRACE_RE.search(t)
    tail = "\n".join([l for l in t.splitlines() if l.strip()][-30:])
    err = ""
    if tb:
        errs = [l for l in t[tb.start():].splitlines() if re.match(r"^[A-Za-z_][\w.]*(Error|Exception|Interrupt|Exit)\b", l)]
        err = (errs[-1] if errs else "traceback")[:300]
    return {"gpu_ok": bool(m), "gpu_names": m.group(1).split(" | ") if m else [], "gpus": int(m.group(2)) if m else None,
            "no_gpu": bool(n), "no_gpu_msg": n.group(0)[:200] if n else "", "traceback": bool(tb),
            "traceback_after_ok": bool(tb and m and tb.start() > m.start()), "error_line": err, "tail": tail}


def judge(status, info, failure="", marker=None):
    """Terminal session -> (category, reason). category: ok | infra | code."""
    failure = failure or ""
    if info["no_gpu"] or (marker is not None and not marker.get("ok", True)):
        return "infra", "no_gpu " + (info["no_gpu_msg"] or "marker")[:150]
    if status == "complete":
        return "ok", "" if (info["gpu_ok"] or (marker or {}).get("ok")) else "complete (GPU_OK line not seen in the log)"
    if status == "cancelled":
        return "infra", "cancelled externally"
    fl = failure.lower()
    if re.search(r"time ?limit|timeout|timed out|exceeded the maximum|maximum run ?time", fl):
        return "code", "run-time limit: " + failure[:200]
    if info["traceback"]:
        return "code", "traceback: " + (info["error_line"] or failure)[:250]
    if re.search(r"memory|oom|killed", fl) and not info["traceback"]:
        return "infra", "machine OOM/killed: " + failure[:200]
    if not info["gpu_ok"]:
        return "infra", "error before gpu_guard ran: " + (failure or "no log")[:200]
    return "code", "non-zero exit after GPU_OK: " + (failure or info["tail"][-200:])[:250]


def parse_push(out):
    """CLI push output -> (kind, detail). kind: ok | gpu_limit | no_rules | rate | config | transient."""
    o = out or ""; ol = o.lower()
    if "successfully pushed" in ol:
        if re.search(r"not valid (dataset|competition|kernel|model) sources", ol):
            return "config", o.strip()[-400:]
        m = re.search(r"version (\d+) successfully", ol)
        return "ok", int(m.group(1)) if m else None
    if "maximum batch gpu session count" in ol: return "gpu_limit", o.strip()[-200:]
    if "accept this competition" in ol or "accept the competition" in ol: return "no_rules", o.strip()[-200:]
    if "rate limit" in ol or "429" in ol or "too many requests" in ol: return "rate", o.strip()[-200:]
    if re.search(r"not valid|invalid|does not exist|not found|no such file|code_file|kernel-metadata", ol):
        return "config", o.strip()[-400:]
    return "transient", (o.strip()[-300:] or "empty push output")


# ------------------------------------------------------------------------------------------------------------- staging
SLUG_RE = re.compile(r"[^a-z0-9-]+")


def make_slug(*parts):
    s = SLUG_RE.sub("-", "-".join(str(p) for p in parts if p != "").lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return s[:50].strip("-")


def guard_header(expect, job_id="", tier="", params=None, guard_file=GUARD_FILE):
    src = open(guard_file).read()
    h = ["# ---- prepended by research/sched/gpu_dispatch.py (GPU policy, KE_HOACH_V9 section 1) ----", src,
         f"_gpu_guard({int(expect)})",
         "import os as _gd_os",
         f"_gd_os.environ['GPU_JOB_ID'] = {json.dumps(str(job_id))}",
         f"_gd_os.environ['GPU_TIER'] = {json.dumps(str(tier))}",
         f"_gd_os.environ['GPU_JOB_PARAMS'] = {json.dumps(json.dumps(params if params is not None else {}, sort_keys=True))}",
         "# ---- end of gpu_dispatch header ----", ""]
    return "\n".join(h)


def inject_py(code, header):
    lines = code.splitlines(keepends=True)
    fut = [i for i, l in enumerate(lines) if l.startswith("from __future__")]
    k = fut[-1] + 1 if fut else 0
    return "".join(lines[:k]) + ("\n" if k and not lines[k - 1].endswith("\n") else "") + header + "".join(lines[k:])


def inject_ipynb(nb_text, header):
    nb = json.loads(nb_text)
    cell = {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": header.splitlines(keepends=True)}
    nb["cells"] = [cell] + list(nb.get("cells", []))
    return json.dumps(nb, indent=1)


def stage(kdir, dest, acc, slug, tier, job_id="", params=None, expect=True, guard_file=GUARD_FILE, public=None):
    """Copy kernel dir `kdir` to `dest`, rewrite kernel-metadata.json for (acc, slug, tier) and prepend the guard.
    public=True/False overrides is_private (outputs mounted by other accounts' CPU jobs need a PUBLIC kernel)."""
    if os.path.exists(dest): shutil.rmtree(dest)
    shutil.copytree(kdir, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints"))
    mp = os.path.join(dest, "kernel-metadata.json"); meta = json.load(open(mp))
    # A96 (05/12): drop every OTHER tier's grant competition first. build.py writes gemma-4 (the L4 grant) into the base
    # metadata; merging it with the RTX grant made Kaggle start every "RTX" extraction kernel on T4 x2 (29/29 on 04/12).
    tier_comps = {t["competition"] for t in TIERS if t.get("competition")}
    comps = [c for c in (meta.get("competition_sources") or []) if c not in tier_comps]
    if tier.get("competition"): comps.append(tier["competition"])
    meta.update(id=f"{acc}/{slug}", title=slug, enable_gpu=True, enable_tpu=False, machine_shape=tier["machine_shape"],
                competition_sources=comps)
    for k in ("dataset_sources", "kernel_sources", "model_sources"):
        meta[k] = list(meta.get(k) or [])
    if public is not None: meta["is_private"] = not public
    json.dump(meta, open(mp, "w"), indent=1)
    cf = os.path.join(dest, meta["code_file"]); code = open(cf).read()
    hdr = guard_header(tier["gpus"] if expect else 0, job_id, tier["tier"], params, guard_file)
    open(cf, "w").write(inject_ipynb(code, hdr) if cf.endswith(".ipynb") else inject_py(code, hdr))
    return dest


# ------------------------------------------------------------------------------------------------------- slot book
class SlotBook:
    """Shared per-account GPU slot book ($SP/gpu_slots.json, fcntl lock). Entries: slots[acc] = [{ref, owner, tier, t}];
    cool[acc] = until (after 'Maximum batch GPU session count'); no_rules[acc] = [tiers]. orchestrate.py 'l4' sessions
    (CPU work on an L4x4 VM, pushed/running in a state file touched in the last 24 h) count as occupied slots too."""

    def __init__(self, path=None, orch_dir=None, cap=GPU_SLOTS, clock=time.time):
        self.path = path or os.path.join(sp_dir(), "gpu_slots.json"); self.lock = self.path + ".lock"
        self.orch_dir = orch_dir; self.cap = cap; self.clock = clock; self._ext = (0.0, {})

    @contextlib.contextmanager
    def _locked(self, write=True):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.lock, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                try:
                    d = json.load(open(self.path))
                except (OSError, ValueError):
                    d = {}
                for k in ("slots", "cool", "no_rules"): d.setdefault(k, {})
                yield d
                if write: atomic_json(self.path, d)
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

    def external(self):
        """acc -> number of orchestrate.py GPU-VM ('l4' kind) sessions pushed/running (read-only; cached 60 s)."""
        if not self.orch_dir or not os.path.isdir(self.orch_dir): return {}
        t, c = self._ext
        if self.clock() - t < 60: return c
        c = collections.Counter()
        for fn in os.listdir(self.orch_dir):
            p = os.path.join(self.orch_dir, fn)
            if not (fn.startswith("state_") and fn.endswith(".json")) or time.time() - os.path.getmtime(p) > 86400: continue
            try:
                for s in json.load(open(p)).get("sessions", []):
                    if s.get("kind") == "l4" and s.get("status") in ("pushed", "running") and s.get("acc"): c[s["acc"]] += 1
            except (OSError, ValueError):
                pass
        self._ext = (self.clock(), dict(c)); return self._ext[1]

    def used(self, acc, d=None):
        if d is None:
            with self._locked(write=False) as d: return self.used(acc, d)
        now = self.clock()
        return sum(1 for e in d["slots"].get(acc, []) if now - e["t"] < MAX_SESSION_S) + self.external().get(acc, 0)

    def free(self, acc):
        with self._locked(write=False) as d:
            if d["cool"].get(acc, 0) > self.clock(): return 0
            return max(0, self.cap - self.used(acc, d))

    def acquire(self, acc, ref, owner, tier):
        with self._locked() as d:
            L = d["slots"].setdefault(acc, [])
            if any(e["ref"] == ref for e in L): return True
            if d["cool"].get(acc, 0) > self.clock() or self.used(acc, d) >= self.cap: return False
            L.append({"ref": ref, "owner": owner, "tier": tier, "t": self.clock()}); return True

    def ensure(self, acc, ref, owner, tier):
        """Re-attach a live session's slot on resume (even above cap: the session is real)."""
        with self._locked() as d:
            L = d["slots"].setdefault(acc, [])
            if not any(e["ref"] == ref for e in L): L.append({"ref": ref, "owner": owner, "tier": tier, "t": self.clock()})

    def release(self, ref):
        with self._locked() as d:
            for acc in list(d["slots"]):
                d["slots"][acc] = [e for e in d["slots"][acc] if e["ref"] != ref]
                if not d["slots"][acc]: del d["slots"][acc]

    def owned(self, owner):
        with self._locked(write=False) as d:
            return [(acc, e["ref"]) for acc, L in d["slots"].items() for e in L if e["owner"] == owner]

    def cooldown(self, acc, s=GPU_LIMIT_COOLDOWN_S):
        with self._locked() as d: d["cool"][acc] = max(d["cool"].get(acc, 0), self.clock() + s)

    def mark_no_rules(self, acc, tier):
        with self._locked() as d:
            L = d["no_rules"].setdefault(acc, [])
            if tier not in L: L.append(tier)

    def no_rules(self, acc, tier):
        if acc in NO_RULES.get(tier, ()): return True
        with self._locked(write=False) as d: return tier in d["no_rules"].get(acc, [])

    def snapshot(self):
        with self._locked(write=False) as d: return json.loads(json.dumps(d))

    def cleanup(self, status_fn, min_age_s=120.0):
        """Release entries whose session Kaggle reports terminal (complete/error/cancelled). status_fn(acc, slug) -> str."""
        freed = []
        for acc, L in self.snapshot()["slots"].items():
            for e in L:
                if self.clock() - e["t"] < min_age_s: continue
                try:
                    st = status_fn(acc, e["ref"].split("/", 1)[1])
                except Exception:
                    continue
                if st in ("complete", "error", "cancelled"):
                    self.release(e["ref"]); freed.append((e["ref"], st))
        return freed


# ------------------------------------------------------------------------------------------------------ Kaggle backend
class RateLimited(Exception):
    pass


class KaggleGPU:
    """Real Kaggle. CLI calls (push, output) via orchestrate.KaggleBackend._k (kag.sh + shared gate); SDK calls via a
    KaggleClient built from the token read in-process (never printed), each preceded by the same shared gate."""

    def __init__(self, sp=None, gate_dir=None):
        from research.sched.orchestrate import KaggleBackend
        self.sp = sp or sp_dir()
        self.kb = KaggleBackend(os.path.join(self.sp, "kag.sh"), gate_dir or os.path.join(self.sp, "orch"))
        os.makedirs(self.kb.scratch, exist_ok=True)
        self._c = {}

    def _client(self, acc):
        if acc not in self._c:
            from kagglesdk import KaggleClient
            tok = None
            with open(os.path.join(self.sp, "secrets", "accounts.tsv")) as f:
                for ln in f:
                    p = ln.rstrip("\n").split("\t")
                    if p[0].strip() == acc and len(p) > 1: tok = p[1].strip()
            if not tok: raise RuntimeError(f"no token for {acc}")
            self._c[acc] = KaggleClient(api_token=tok)
        return self._c[acc]

    def _sdk(self, acc, fn):
        import requests
        self.kb._gate()
        try:
            return fn(self._client(acc))
        except requests.exceptions.HTTPError as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code == 429 or "429" in str(e) or "rate limit" in str(e).lower():
                self.kb._gate(cooldown=True); raise RateLimited(str(e)[:200])
            raise

    def push(self, acc, kdir):
        return self.kb._k(acc, "kernels", "push", "-p", kdir, timeout=300)

    def session_id(self, acc, slug, version=None):
        from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest

        def f(c):
            q = ApiDownloadKernelOutputRequest(); q.owner_slug = acc; q.kernel_slug = slug
            if version: q.version_number = int(version)
            http = c._http_client; http._init_session()
            req = http._prepare_request("kernels.KernelsApiService", "DownloadKernelOutput", q)
            r = http._session.send(req, allow_redirects=False, timeout=60)
            if r.status_code == 429: raise __import__("requests").exceptions.HTTPError("429", response=r)
            m = re.search(r"download_zip/(\d+)", r.headers.get("Location", ""))
            return int(m.group(1)) if m else None
        return self._sdk(acc, f)

    def status(self, acc, slug):
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest

        def f(c):
            q = ApiGetKernelSessionStatusRequest(); q.user_name = acc; q.kernel_slug = slug
            r = c.kernels.kernels_api_client.get_kernel_session_status(q)
            return str(r.status).split(".")[-1].lower(), (r.failure_message or "")
        try:
            k, msg = self._sdk(acc, f)
        except RateLimited:
            return "unknown", "rate limited"
        except Exception as e:
            return "unknown", str(e)[:200]
        if k.startswith("complete"): return "complete", msg
        if k.startswith("error"): return "error", msg
        if k.startswith("cancel"): return "cancelled", msg
        if k.startswith("running"): return "running", msg
        if k.startswith("queued") or k.startswith("new"): return "queued", msg
        return "unknown", msg

    def log(self, acc, slug, sid, live=False, budget_s=20.0):
        """Session log as raw text. live=True: read the SSE stream for at most budget_s (it replays from the start)."""
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionLogsStreamRequest, \
            ApiListKernelSessionOutputRequest
        if sid:
            def f(c):
                q = ApiGetKernelSessionLogsStreamRequest(); q.kernel_session_id = int(sid); q.wait_for_logs_url_seconds = 5
                http = c._http_client; http._init_session()
                req = http._prepare_request("kernels.KernelsApiService", "GetKernelSessionLogsStream", q)
                r = http._session.send(req, stream=True, timeout=(15, 10))
                if r.status_code != 200: r.close(); return ""
                out, t0 = [], time.time()
                try:
                    for ln in r.iter_lines(decode_unicode=True):
                        if ln is None: continue
                        out.append(ln)
                        if "END_OF_LOG" in ln or time.time() - t0 > budget_s: break
                        if live and ("GPU_OK" in ln or "NO_GPU" in ln) and len(out) > 1: break
                except Exception:
                    pass
                finally:
                    r.close()
                return "\n".join(out)
            try:
                t = self._sdk(acc, f)
                if t or live: return t
            except Exception:
                if live: return ""
        def g(c):
            q = ApiListKernelSessionOutputRequest(); q.user_name = acc; q.kernel_slug = slug
            return c.kernels.kernels_api_client.list_kernel_session_output(q).log or ""
        try:
            return self._sdk(acc, g)
        except Exception:
            return ""

    def cancel(self, acc, sid):
        from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest

        def f(c):
            q = ApiCancelKernelSessionRequest(); q.kernel_session_id = int(sid)
            return c.kernels.kernels_api_client.cancel_kernel_session(q).error_message or ""
        return self._sdk(acc, f)

    def output(self, acc, slug, dest):
        os.makedirs(dest, exist_ok=True)
        return self.kb._k(acc, "kernels", "output", f"{acc}/{slug}", "-p", dest, "-o", timeout=3600)


# ------------------------------------------------------------------------------------------------------- dispatcher
class Dispatcher:
    def __init__(self, state_path, backend, slots, pool, out_dir=None, tag="gd", owner=None, no_output_s=NO_OUTPUT_S,
                 poll_s=60.0, tick=10.0, replicate=True, ledger=LEDGER, clock=time.time, sleep=time.sleep, tiers=TIERS,
                 attempts_per_tier=ATTEMPTS_PER_TIER, max_polls_per_min=20, stage_root=None, log=None, threads=True,
                 guard_file=GUARD_FILE):
        self.sp_path = state_path; self.b = backend; self.slots = slots; self.out_dir = out_dir; self.tag = tag
        self.no_output_s = no_output_s; self.poll_s = poll_s; self.tick = tick; self.replicate = replicate
        self.ledger = ledger; self.clock = clock; self.sleep = sleep; self.tiers = tiers; self.apt = attempts_per_tier
        self.max_polls = max_polls_per_min; self.polls = []; self.threads = threads; self.guard_file = guard_file
        self.stage_root = stage_root or os.path.join(os.path.dirname(os.path.abspath(state_path)), "gd_stage")
        self.logf = log or (lambda m: print(f"[gpu_dispatch {time.strftime('%H:%M:%S')}] {m}", flush=True))
        self._lock = threading.RLock(); self._dl = {}
        if os.path.exists(state_path):
            self.st = json.load(open(state_path)); self.logf(f"resume {state_path}: {self._counts()}")
        else:
            self.st = {"tag": tag, "owner": owner or f"{tag}:{os.path.abspath(state_path)}", "created": clock(),
                       "pool": list(pool), "out_dir": out_dir, "jobs": []}
        if pool: self.st["pool"] = list(pool)
        self.owner = self.st["owner"]
        self._reconcile()

    # -- state helpers
    def _counts(self):
        return dict(collections.Counter(j["status"] for j in self.st["jobs"]))

    def save(self):
        with self._lock: atomic_json(self.sp_path, self.st)

    def add_jobs(self, jobs):
        have = {j["id"] for j in self.st["jobs"]}
        for j in jobs:
            if j["id"] in have: continue
            self.st["jobs"].append({"id": str(j["id"]), "kdir": os.path.abspath(j["kdir"]), "params": j.get("params"),
                                    "label": j.get("label", str(j["id"])), "expect_min": j.get("expect_min"),
                                    "download": j.get("download", True), "expect_gpus": j.get("expect_gpus", True),
                                    "public": j.get("public"),
                                    "status": "queued", "need": True, "tier_idx": 0, "tier_tries": 0, "push_errs": 0,
                                    "attempts": [], "avoid": []})
        self.save()

    def _live(self, job):
        return [a for a in job["attempts"] if a["state"] in LIVE]

    def _reconcile(self):
        """Resume: slots of this owner without a live attempt are released; live attempts get their slot back."""
        live = {a["ref"]: a for j in self.st["jobs"] for a in j["attempts"] if a["state"] in LIVE}
        for acc, ref in self.slots.owned(self.owner):
            if ref not in live: self.slots.release(ref)
        for a in live.values():
            self.slots.ensure(a["acc"], a["ref"], self.owner, a["tier"])
            if a["state"] == "downloading": a["state"] = "pushed"; a["next_poll"] = 0      # re-check + re-download

    def _ledger(self, job, a):
        rec = {"account": a["acc"], "kernel": a["ref"], "start_utc": utc(a["t_push"]),
               "wall_min": round((a["t_end"] - a["t_push"]) / 60.0, 2), "gpus": a.get("gpus"), "task": job["label"],
               "machine": a["machine"], "tier": a["tier"], "attempt": a["n"], "tier_attempt": a["k"],
               "queue_s": round((a.get("t_gpu_ok") or a["t_end"]) - a["t_push"], 1),
               "run_s": round(a["t_end"] - a["t_gpu_ok"], 1) if a.get("t_gpu_ok") else 0.0,
               "outcome": a["outcome"], "reason": a.get("reason", ""), "job": job["id"], "tag": self.st["tag"],
               "sid": a.get("sid"), "replica": a.get("replica", False), "gpu_names": a.get("gpu_names", [])}
        if not self.ledger: return
        with open(self.ledger, "a") as f:
            fcntl.flock(f, fcntl.LOCK_EX); f.write(json.dumps(rec) + "\n"); f.flush(); fcntl.flock(f, fcntl.LOCK_UN)

    # -- eligibility
    def _eligible(self, acc, tier):
        return not self.slots.no_rules(acc, tier["tier"])

    def _tier_possible(self, tier):
        return any(self._eligible(a, tier) for a in self.st["pool"])

    def _advance_tier(self, job, why):
        job["tier_idx"] += 1; job["tier_tries"] = 0
        while job["tier_idx"] < len(self.tiers) and not self._tier_possible(self.tiers[job["tier_idx"]]):
            job["tier_idx"] += 1
        if job["tier_idx"] >= len(self.tiers):
            if not self._live(job):
                job.update(status="failed", need=False, error=f"all tiers exhausted ({why})")
                self.logf(f"FAILED {job['id']}: all tiers exhausted ({why})")
            return False
        self.logf(f"{job['id']}: fallback to tier {self.tiers[job['tier_idx']]['tier']} ({why})")
        return True

    # -- push
    def _push(self, job, now, replica=False):
        tier = self.tiers[job["tier_idx"]]
        if not self._tier_possible(tier):
            if not self._advance_tier(job, f"no account in the pool may use {tier['tier']}"): return "none"
            tier = self.tiers[job["tier_idx"]]
        used_by_job = {a["acc"] for a in job["attempts"]}
        live_accs = {a["acc"] for a in self._live(job)}
        cand = [a for a in self.st["pool"] if self._eligible(a, tier) and a not in live_accs and self.slots.free(a) > 0]
        if not cand: return "noslot"
        cand.sort(key=lambda a: (a in job["avoid"], a in used_by_job, self.st["pool"].index(a)))
        acc = cand[0]
        k = 1 + sum(1 for a in job["attempts"] if a["tier"] == tier["tier"])
        slug = make_slug(self.st["tag"], job["id"], f"{tier['tier']}{k}")
        ref = f"{acc}/{slug}"
        if not self.slots.acquire(acc, ref, self.owner, tier["tier"]): return "noslot"
        a = {"n": len(job["attempts"]) + 1, "k": k, "acc": acc, "slug": slug, "ref": ref, "tier": tier["tier"],
             "machine": tier["machine_shape"], "state": "pushing", "t_push": now, "replica": replica, "next_poll": 0}
        job["attempts"].append(a); self.save()
        try:
            kdir = stage(job["kdir"], os.path.join(self.stage_root, slug), acc, slug, tier, job["id"], job.get("params"),
                         job.get("expect_gpus", True), self.guard_file, job.get("public"))
            out = self.b.push(acc, kdir)
        except Exception as e:
            out = f"push exception: {e}"
        kind, det = parse_push(out)
        if kind == "ok":
            a.update(state="pushed", ver=det, t_push=self.clock(), next_poll=self.clock() + min(60.0, self.poll_s))
            job.update(status="active", need=False if not replica else job["need"])
            self.logf(f"push {ref} [{tier['tier']} try {job['tier_tries'] + 1}/{self.apt}{' replica' if replica else ''}] "
                      f"job {job['id']}")
            self.save(); return "ok"
        job["attempts"].remove(a); self.slots.release(ref)
        if kind == "gpu_limit":
            self.slots.cooldown(acc); self.logf(f"{acc}: GPU session limit reached -> cooldown, job {job['id']} elsewhere")
        elif kind == "no_rules":
            self.slots.mark_no_rules(acc, tier["tier"]); self.logf(f"{acc}: competition rules not accepted for {tier['tier']}")
        elif kind == "rate":
            self.logf("rate limited on push -> pause"); self.save(); return "rate"
        elif kind == "config":
            job.update(status="code_error", need=False, error="push rejected (config): " + det)
            self._write_error(job, job["error"]); self.logf(f"CODE/CONFIG ERROR {job['id']}: {det[:200]}")
        else:
            job["push_errs"] += 1; job["avoid"].append(acc)
            self.logf(f"push error {ref} ({job['push_errs']}/{MAX_PUSH_ERRORS}): {det[:200]}")
            if job["push_errs"] >= MAX_PUSH_ERRORS and not self._live(job):
                job.update(status="failed", need=False, error="push errors: " + det[:300])
        self.save(); return kind

    def _write_error(self, job, text):
        if not self.out_dir: return
        d = os.path.join(self.out_dir, job["id"]); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "ERROR.log"), "w").write(text + "\n")

    # -- end of an attempt
    def _end(self, job, a, cat, reason, cancel=False, outcome=None):
        if cancel and a.get("sid"):
            try:
                em = self.b.cancel(a["acc"], a["sid"])
                if em: reason += f" (cancel: {em[:80]})"
            except Exception as e:
                reason += f" (cancel failed: {str(e)[:80]})"
        a.update(state="done", outcome=outcome or {"ok": "ok", "infra": "infra", "code": "code_error"}.get(cat, cat),
                 reason=reason, t_end=self.clock())
        self.slots.release(a["ref"]); self._ledger(job, a)
        self.logf(f"end {a['ref']} job {job['id']}: {a['outcome']} {reason[:160]}")
        if job["status"] in TERMINAL_JOB: return
        others = [o for o in self._live(job) if o is not a]
        if cat == "ok":
            job.update(status="done", need=False, winner=a["ref"], tier_done=a["tier"],
                       result_dir=a.get("result_dir"))
            for o in others: self._end(job, o, "replica", f"lost to {a['ref']} (D33)", cancel=True, outcome="cancelled_replica")
        elif cat == "code":
            job.update(status="code_error", need=False, error=f"{a['ref']}: {reason}")
            self._write_error(job, f"{a['ref']} ({a['machine']}): {reason}\n\n--- log tail ---\n{a.get('tail', '')}")
            for o in others: self._end(job, o, "replica", "sibling hit a code error", cancel=True, outcome="cancelled_replica")
        elif cat == "infra":
            if others: return                               # a replica is still alive: let it run
            if a["tier"] == self.tiers[min(job["tier_idx"], len(self.tiers) - 1)]["tier"]:
                job["tier_tries"] += 1
            job["need"] = True
            if job["tier_tries"] >= self.apt:
                self._advance_tier(job, f"{self.apt} failed attempts on {a['tier']}")

    # -- poll one attempt
    def _poll(self, job, a, now):
        if a["state"] == "pushing":          # crashed between state save and push: does the kernel exist?
            st, msg = self.b.status(a["acc"], a["slug"])
            if st == "unknown":
                a["pushing_checks"] = a.get("pushing_checks", 0) + 1; a["next_poll"] = now + 30.0
                if re.search(r"404|not found|denied|403", msg or "", re.I) or a["pushing_checks"] >= 3:
                    job["attempts"].remove(a); self.slots.release(a["ref"]); job["need"] = not self._live(job)
                return
            a["state"] = "pushed"
        if not a.get("sid"):
            try:
                a["sid"] = self.b.session_id(a["acc"], a["slug"], a.get("ver"))
            except Exception:
                pass
        st, fail = self.b.status(a["acc"], a["slug"])
        a["last_status"] = st
        deadline = a["t_push"] + self.no_output_s
        a["next_poll"] = (min(now + max(self.poll_s, WAIT_POLL_S), deadline + 1.0) if a["state"] == "pushed" and now < deadline
                          else now + self.poll_s)
        if st == "unknown": return
        if st in ("queued", "running"):
            if st == "running" and not a.get("t_run"): a["t_run"] = now
            if a["state"] == "pushed" and st == "running":
                info = parse_log(self.b.log(a["acc"], a["slug"], a.get("sid"), live=True))
                if info["no_gpu"]:
                    a["tail"] = info["tail"]; return self._end(job, a, "infra", "no_gpu " + info["no_gpu_msg"], cancel=True)
                if info["gpu_ok"]:
                    a.update(state="running", t_gpu_ok=now, gpus=info["gpus"], gpu_names=info["gpu_names"])
                    self.logf(f"GPU_OK {a['ref']}: {info['gpus']} x {info['gpu_names'][:1]}"); return
            if a["state"] == "pushed" and now - a["t_push"] >= self.no_output_s:
                return self._end(job, a, "infra", f"no output {int(now - a['t_push'])} s after push ({st})", cancel=True,
                                 outcome="stuck")
            if a["state"] == "running":            # slow down polling of long runs
                med = self._median_run()
                exp = (job.get("expect_min") or 0) * 60 or med or 600
                rem = max(0.0, exp - (now - a["t_gpu_ok"]))
                a["next_poll"] = now + max(self.poll_s, 120.0, min(600.0, 0.25 * rem))
            return
        # terminal
        info = parse_log(self.b.log(a["acc"], a["slug"], a.get("sid"), live=False))
        a["tail"] = info["tail"]
        if info["gpu_ok"] and not a.get("t_gpu_ok"):
            a.update(t_gpu_ok=a.get("t_run") or now, gpus=info["gpus"], gpu_names=info["gpu_names"])
        cat, reason = judge(st, info, fail)
        if cat == "ok" and job.get("download", True) and self.out_dir:
            a["state"] = "downloading"; self.save(); return self._download(job, a, st, info, fail)
        return self._end(job, a, cat, reason or st)

    def _download(self, job, a, st, info, fail):
        dest = os.path.join(self.out_dir, job["id"]); a["result_dir"] = dest

        def work():
            tmp = dest + f".part_{a['slug']}"
            if os.path.exists(tmp): shutil.rmtree(tmp)
            out = ""
            try:
                out = self.b.output(a["acc"], a["slug"], tmp)
            except Exception as e:
                out = str(e)
            with self._lock:
                if a["state"] == "done":                      # ended meanwhile (lost to a winner, D33): not imported
                    shutil.rmtree(tmp, ignore_errors=True); return
                marker = None
                mp = os.path.join(tmp, "gpu_guard.json")
                if os.path.exists(mp):
                    try: marker = json.load(open(mp))
                    except ValueError: marker = None
                cat, reason = judge(st, info, fail, marker)
                if job["status"] in TERMINAL_JOB:           # another copy already won (D33): not imported
                    shutil.rmtree(tmp, ignore_errors=True)
                    return self._end(job, a, "replica", "finished after the winner", outcome="cancelled_replica")
                got = os.path.isdir(tmp) and len(os.listdir(tmp)) > 0
                if cat == "ok" and not got:                      # download failed: retry at the next poll (3 x)
                    a["dl_err"] = (out or "")[-200:]; a["dl_tries"] = a.get("dl_tries", 0) + 1
                    a["state"] = "pushed"; a["next_poll"] = self.clock() + self.poll_s
                    if a["dl_tries"] >= 3: return self._end(job, a, "infra", "output download failed: " + a["dl_err"])
                    self.save(); return
                if cat == "ok":
                    if os.path.exists(dest): shutil.rmtree(dest)
                    os.replace(tmp, dest)
                    json.dump({k: a.get(k) for k in ("ref", "sid", "tier", "machine", "gpus", "gpu_names", "t_push",
                                                      "t_gpu_ok")} | {"job": job["id"], "params": job.get("params")},
                              open(os.path.join(dest, ".gpu_dispatch.json"), "w"), indent=1)
                self._end(job, a, cat, reason or "complete")
                self.save()
        if self.threads:
            th = threading.Thread(target=work, daemon=True); self._dl[a["ref"]] = th; th.start()
        else:
            work()

    def _median_run(self):
        rs = [a["t_end"] - a["t_gpu_ok"] for j in self.st["jobs"] for a in j["attempts"]
              if a.get("outcome") == "ok" and a.get("t_gpu_ok")]
        return statistics.median(rs) if len(rs) >= 3 else None

    def _replicate_stragglers(self, now):
        if not self.replicate or any(j["need"] and j["status"] not in TERMINAL_JOB for j in self.st["jobs"]): return
        med = self._median_run()
        for j in self.st["jobs"]:
            if j["status"] != "active" or j.get("replicated"): continue
            live = self._live(j)
            if len(live) != 1 or live[0]["state"] != "running": continue
            ref_s = med or ((j.get("expect_min") or 0) * 60) or None
            if not ref_s or now - live[0]["t_gpu_ok"] <= 2.0 * ref_s: continue
            if self._push(j, now, replica=True) == "ok":
                j["replicated"] = True; self.logf(f"straggler {j['id']}: replica pushed (> 2 x {ref_s / 60:.1f} min)")

    # -- main loop
    def step(self):
        with self._lock:
            now = self.clock()
            self.polls = [t for t in self.polls if now - t < 60]
            due = sorted([(a["next_poll"], j["id"], j, a) for j in self.st["jobs"] for a in j["attempts"]
                          if a["state"] in ("pushing", "pushed", "running") and a["next_poll"] <= now], key=lambda x: x[:2])
            for _, _, j, a in due:
                if len(self.polls) >= self.max_polls: break
                self.polls.append(now); self._poll(j, a, now); self.save()
            for j in self.st["jobs"]:
                if j["status"] in TERMINAL_JOB or not j["need"]: continue
                r = self._push(j, self.clock())
                if r in ("noslot", "rate"): break
            self._replicate_stragglers(self.clock())
            self.save()
            return all(j["status"] in TERMINAL_JOB for j in self.st["jobs"])

    def run(self, max_ticks=None):
        n = 0
        while True:
            if self.step() and not any(t.is_alive() for t in self._dl.values()): break
            n += 1
            if max_ticks and n >= max_ticks: break
            self.sleep(self.tick)
        self.logf(f"finished: {self._counts()}")
        return self.st

    def summary(self):
        rows = []
        for j in self.st["jobs"]:
            rows.append({"id": j["id"], "status": j["status"], "tier": self.tiers[min(j["tier_idx"], len(self.tiers) - 1)]["tier"],
                         "attempts": len(j["attempts"]), "winner": j.get("winner"), "error": (j.get("error") or "")[:200],
                         "live": [f"{a['ref']}:{a['state']}" for a in self._live(j)]})
        return rows


def dispatch(jobs, state, pool="extract", out_dir=None, tag="gd", backend=None, slots=None, **kw):
    """Blocking pool run (Python API). Returns the final state dict."""
    sp = sp_dir()
    b = backend or KaggleGPU(sp)
    sb = slots or SlotBook(os.path.join(sp, "gpu_slots.json"), orch_dir=os.path.join(sp, "orch"))
    d = Dispatcher(state, b, sb, pool_accounts(pool), out_dir=out_dir, tag=tag, **kw)
    d.add_jobs(jobs)
    return d.run()


def _cli(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--state", required=True); r.add_argument("--kdir", action="append", default=[])
    r.add_argument("--jobs"); r.add_argument("--params"); r.add_argument("--pool", default="extract")
    r.add_argument("--out"); r.add_argument("--tag", default="gd"); r.add_argument("--no-output-min", type=float, default=10.0)
    r.add_argument("--poll", type=float, default=60.0); r.add_argument("--tick", type=float, default=10.0)
    r.add_argument("--no-replicate", action="store_true"); r.add_argument("--max-polls-per-min", type=int, default=20)
    r.add_argument("--no-download", action="store_true"); r.add_argument("--expect-min", type=float)
    r.add_argument("--public", action="store_true", help="make every pushed kernel public (outputs mounted elsewhere)")
    s = sub.add_parser("status"); s.add_argument("--state", required=True)
    sl = sub.add_parser("slots"); sl.add_argument("--cleanup", action="store_true")
    g = sub.add_parser("stage"); g.add_argument("--kdir", required=True); g.add_argument("--acc", required=True)
    g.add_argument("--tier", default="rtx"); g.add_argument("--dest", required=True); g.add_argument("--slug", default="gd-stage")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        st = json.load(open(a.state)); print(json.dumps(collections.Counter(j["status"] for j in st["jobs"])))
        for j in st["jobs"]:
            live = [f"{x['ref']}:{x['state']}" for x in j["attempts"] if x["state"] in LIVE]
            print(f"{j['id']:<24} {j['status']:<11} tier {TIERS[min(j['tier_idx'], 2)]['tier']:<4} attempts {len(j['attempts'])}"
                  f" winner {j.get('winner') or '-'} {' '.join(live)} {(j.get('error') or '')[:120]}")
        return 0
    if a.cmd == "slots":
        sp = sp_dir(); sb = SlotBook(os.path.join(sp, "gpu_slots.json"), orch_dir=os.path.join(sp, "orch"))
        if a.cleanup:
            b = KaggleGPU(sp); print("released:", sb.cleanup(lambda acc, slug: b.status(acc, slug)[0]))
        snap = sb.snapshot(); print(json.dumps(snap, indent=1)); print("external (orchestrate l4):", sb.external())
        return 0
    if a.cmd == "stage":
        tier = {t["tier"]: t for t in TIERS}[a.tier]
        print(stage(a.kdir, a.dest, a.acc, a.slug, tier, "stage-test", None)); return 0
    jobs = []
    if a.jobs:
        jobs = json.load(open(a.jobs))
    elif a.params:
        assert len(a.kdir) == 1, "--params needs exactly one --kdir"
        for i, ln in enumerate(l for l in open(a.params) if l.strip()):
            p = json.loads(ln); jobs.append({"id": str(p.get("id", f"p{i:03d}")), "kdir": a.kdir[0], "params": p})
    else:
        for i, k in enumerate(a.kdir):
            jobs.append({"id": make_slug(os.path.basename(os.path.normpath(k))) or f"k{i:03d}", "kdir": k})
    for j in jobs:
        if a.expect_min and not j.get("expect_min"): j["expect_min"] = a.expect_min
        if a.no_download: j["download"] = False
        if a.public and j.get("public") is None: j["public"] = True
    dispatch(jobs, a.state, pool=a.pool, out_dir=a.out, tag=a.tag, no_output_s=a.no_output_min * 60.0, poll_s=a.poll,
             tick=a.tick, replicate=not a.no_replicate, max_polls_per_min=a.max_polls_per_min)
    st = json.load(open(a.state))
    print(json.dumps(collections.Counter(j["status"] for j in st["jobs"])))
    return 0 if all(j["status"] == "done" for j in st["jobs"]) else 1


if __name__ == "__main__":
    sys.exit(_cli(sys.argv[1:]))
