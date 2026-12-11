# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh 17, đường dẫn experiments/qlab/orchestrate.py (blob 1d80542), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
# orchestrate.py — runs locally (detached) and drives all Kaggle jobs to completion.
# Credentials are read from a file OUTSIDE the repository (path in QLAB_ACCOUNTS); never committed.
# GPU policy per job (user rule, 10/12/2026; quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md):
#   RTX PRO 6000: 5 attempts, an attempt that is still QUEUED after 15 min is cancelled (kernel deleted) and re-pushed;
#   after 5 failed RTX attempts -> automatic code/metadata check (code_check) -> L4 x4: 5 attempts of 15 min each
#   -> back to the RTX loop (RTX <-> L4 cycle, no automatic fall to T4).
#   T4 x2 runs only jobs marked t4_ok / t4_only (or needing internet); they go first to the T4-only accounts
#   (account_rules.json "t4_only", currently the two T4x2-only accounts) so RTX/L4 accounts stay free for big jobs.
# Slot filling: up to 2 GPU + 5 CPU sessions per account; fill one account completely before using the next.
import json, os, sys, time, shutil, subprocess, threading, traceback
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_jobs import write_kernel

ACC_FILE = os.environ.get("QLAB_ACCOUNTS")   # V15: accounts come from env QLAB_ACC_ENV (never a file)
WORK = os.environ.get("QLAB_WORK", "/tmp/qlab_work")
RESULTS = os.environ.get("QLAB_RESULTS", os.path.join(HERE, "..", "results"))
PLAN = os.environ.get("QLAB_PLAN", os.path.join(HERE, "plan.json"))
# (machine_shape, attempts, competition grant). Verified in HMM-Develop's ledger (107 RTX runs on 21 accounts): RTX PRO 6000
# and L4 x4 are only granted with the competition source; "NvidiaL4X4" does not exist (server records None -> T4/CPU). A18.
TIER_TRIES = int(os.environ.get("QLAB_TIER_TRIES", "5"))
STAGES = [("NvidiaRtxPro6000", TIER_TRIES, "generalist-gaming-agent"), ("NvidiaL4", TIER_TRIES, "gemma-4-developer-agent"),
          ("NvidiaTeslaT4", 10**9, None)]
# Per-account hardware rules live OUTSIDE the (public) repo, next to the account tokens (A31):
#   {"t4_only": [users whose RTX/L4 requests run on a CPU machine], "no_l4": [users without the L4 competition rules],
#    "retired": [users replaced by the owner: keep their token in QLAB_ACC_ENV until their kernels finish, never push]}
# A missing file is fatal: an empty rule set would silently send RTX/L4 jobs to accounts that cannot run them.
RULES_F = os.environ.get("QLAB_ACCOUNT_RULES", os.path.join(WORK, "account_rules.json"))
if not os.path.exists(RULES_F):
    sys.exit(f"missing account rules file {RULES_F} (set QLAB_ACCOUNT_RULES)")
_RULES = json.load(open(RULES_F))
T4_ONLY = set(_RULES.get("t4_only", []))
RETIRED = set(_RULES.get("retired", []))   # still polled (their RUNNING kernels are never abandoned), never pushed to
STATIC_EXCL = {"NvidiaRtxPro6000": set(T4_ONLY), "NvidiaL4": set(_RULES.get("no_l4", [])) | T4_ONLY}   # HMM NO_RULES
# A30 measured 610-1940 s to first output on a congested RTX queue; the owner's rule (10/12) is nonetheless to cancel an
# attempt that is still QUEUED after 15 min and re-push. Only a confirmed QUEUED status triggers it (never RUNNING).
QUEUE_TIMEOUT = int(os.environ.get("QLAB_QUEUE_TIMEOUT", "900"))
# owner rule 10/12 (2nd): an RTX PRO attempt still QUEUED after 35 min is cancelled, the code is checked (and fixed if
# broken) before the re-push; 5 such RTX attempts -> fallback to L4 x4 for every job (rtx_only included).
USE_L4 = os.environ.get("QLAB_USE_L4", "0") == "1"   # owner 10/12 (3rd): no L4 at all, RTX rounds only (all accounts have RTX)
QUEUE_TIMEOUT_BY = {"NvidiaRtxPro6000": int(os.environ.get("QLAB_QUEUE_TIMEOUT_RTX", "2100"))}
MAX_GPU_PER_ACC = int(os.environ.get("QLAB_MAX_GPU_PER_ACC", "2"))
MAX_CPU_PER_ACC = int(os.environ.get("QLAB_MAX_CPU_PER_ACC", "5"))
POLL = int(os.environ.get("QLAB_POLL", "30"))          # V15: a freed slot is refilled within ~POLL s
# Kaggle rate-limits GetKernelSessionStatus per client IP (B10 in LESSONS_LEARNED): ~110 calls/min got us blocked
# for hours and every "unknown" status was then mistaken for "no output" -> healthy kernels deleted.
# Now: completion is read from the (not rate-limited) logs endpoint, status is polled sparsely, a rate-limit
# answer blocks all status calls for STATUS_BACKOFF s, and an unknown status never triggers a deletion.
LOG_EVERY = int(os.environ.get("QLAB_LOG_EVERY", "90"))   # logs endpoint is not rate-limited (B10)
STATUS_EVERY = 600
STATUS_EVERY_QUEUED = 300   # GPU attempts not yet started: frequent enough for the 15-min queue rule
STATUS_BACKOFF = 900
STATUS_BLOCK = [0.0]
os.makedirs(WORK, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
STATE_F = os.path.join(WORK, "state.json")
NOGPU_F = os.path.join(WORK, "nogpu.json")   # accounts with no GPU at all, even when T4 is requested (A14)
# {"dataset": "owner/slug" (public, shared by every account) | "slug" + "ready": [accounts with a private kernel copy],
#  "models": [...]}
ASSET_F = os.path.join(WORK, "assets.json")
EXCL_F = os.path.join(WORK, "excluded.json")  # {shape: [accounts]} learned from "must accept this competition's rules"
STRIKE_F = os.path.join(WORK, "nogpu_strikes.json")
T4 = STAGES[-1][0]
QUOTA_STALL_S = 3600   # a GPU kernel running this long while its account's GPU quota has not moved -> no GPU
EV_F = os.path.join(WORK, "events.log")
lock = threading.Lock()


def ev(msg):
    line = time.strftime("%H:%M:%S", time.gmtime()) + " " + msg
    with lock:
        with open(EV_F, "a") as fh:
            fh.write(line + "\n")
    print(line, flush=True)


def load_accounts():
    acc = []
    src = os.environ["QLAB_ACC_ENV"].strip().splitlines() if os.environ.get("QLAB_ACC_ENV") else open(ACC_FILE)
    for line in src:
        p = line.split()
        if len(p) == 2:                          # V15 env form "user token" (token "user:key" = legacy key)
            p = p + ["0"]
        if len(p) >= 3:
            acc.append({"user": p[0], "token": p[1], "gpu_h": float(p[2]), "gpu_active": 0, "cpu_active": 0,
                        "cooldown": 0})
    return acc


API_GAP = float(os.environ.get("QLAB_API_GAP", "1.5"))
_api_lock = threading.Lock()
_API_T = [0.0]
QUOTA_F = os.path.join(WORK, "quota_cache.json")   # last good quota per user: a restart or a 429 never zeroes it


def kg(token, *args, timeout=180):
    env = {k: v for k, v in os.environ.items() if k not in ("QLAB_ACC_ENV", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY")}
    if token.startswith("KGAT_"):
        env["KAGGLE_API_TOKEN"] = token
    else:                                        # legacy username:key
        env["KAGGLE_USERNAME"], env["KAGGLE_KEY"] = token.split(":", 1)
    for att in range(4):
        with _api_lock:                          # V15: one Kaggle call per API_GAP s across all threads (ops rule)
            w = _API_T[0] + API_GAP - time.time()
            if w > 0:
                time.sleep(w)
            _API_T[0] = time.time()
        try:
            r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return 124, "timeout"
        out = (r.stdout or "") + (r.stderr or "")
        if "429" in out and "Too Many Requests" in out and att < 3:   # rate limited: every thread pauses 90 s
            with _api_lock:                                              # (HMM-OPS-32), the job is never failed
                _API_T[0] = max(_API_T[0], time.time() + 90)
            ev(f"RATE-LIMIT 429 on '{args[0]} {args[1] if len(args) > 1 else ''}' -> all API calls pause 90 s")
            continue
        return r.returncode, out


def save_state(jobs):
    with lock:
        json.dump(jobs, open(STATE_F + ".tmp", "w"), indent=1)
        os.replace(STATE_F + ".tmp", STATE_F)


def load_nogpu():
    return set(json.load(open(NOGPU_F))) if os.path.exists(NOGPU_F) else set()


def load_assets():
    """RTX/L4 (competition-grant) kernels cannot use the internet (A20): they need the account's own private asset
    kernel (assets_kernel.py output) as a kernel source, and only for the models staged in it."""
    return json.load(open(ASSET_F)) if os.path.exists(ASSET_F) else {"slug": None, "models": [], "ready": []}


def asset_sources(user, model=None, zs=False, layered=False):
    """(kernel_sources, dataset_sources) that give an offline kernel of `user` the staged assets: the shared dataset
    (data, wheels, open models) plus, for a model under "model_kernels" (licence-restricted weights kept private:
    Llama-3.2, Qwen2.5), that account's own private model kernel."""
    a = load_assets()
    mk = a.get("model_kernels", {}).get(model)
    if a.get("dataset"):
        zk = [f"{user}/{a['zs_kernel']['slug']}"] if zs and a.get("zs_kernel") else []
        mks = (mk.get("slugs") or [mk["slug"]]) if mk else []        # V13: a model may be split over several kernels
        ds = a["dataset"] if isinstance(a["dataset"], list) else [a["dataset"]]   # V15: several shared datasets
        if mk and mk.get("public_ready"):             # V15: PUBLIC copies for all accounts (owner 10/12), parts may
            lay = list(mk.get("layered_refs", [])) if layered else []   # V15: per-layer parts for the offload engine
            return list(mk["public_refs"]) + lay + zk, ds   # live on different owners: full "owner/slug" refs
        return [f"{user}/{s}" for s in mks] + zk, ds
    return [f"{user}/{a['slug']}"], []


def offline_ok(job):
    a = load_assets()
    if job["cfg"].get("job") == "speed":       # V13: synthetic weights, needs no staged model
        return True
    return job["cfg"].get("model") in a["models"] or job["cfg"].get("model") in a.get("model_kernels", {})


def needs_zs(cfg):
    """the zs-data kernel carries the zero-shot sets and (V13) the WikiText2 train split used for calibration"""
    return bool(cfg.get("zeroshot")) or cfg.get("calib") == "wikitext2"


def asset_holders(job):
    """Accounts that can run `job` offline: None = any (shared dataset), else the set holding the private copy."""
    a = load_assets()
    mk = a.get("model_kernels", {}).get(job["cfg"].get("model"))
    zk = set(a["zs_kernel"].get("ready", [])) if (needs_zs(job["cfg"]) and a.get("zs_kernel")) else None   # V15: zs data in the shared dataset
    if mk is not None and mk.get("public_ready"):
        return zk                                   # public copy: every account can run it
    if mk is not None:
        return set(mk.get("ready", [])) & zk if zk is not None else set(mk.get("ready", []))
    if zk is not None:
        return zk
    if a.get("dataset"):
        return None
    return set(a.get("ready", []))


def excluded(shape):
    learned = json.load(open(EXCL_F)) if os.path.exists(EXCL_F) else {}
    return STATIC_EXCL.get(shape, set()) | set(learned.get(shape, []))


def exclude(user, shape, why):
    learned = json.load(open(EXCL_F)) if os.path.exists(EXCL_F) else {}
    learned[shape] = sorted(set(learned.get(shape, [])) | {user})
    with lock:
        json.dump(learned, open(EXCL_F, "w"))
    ev(f"EXCLUDE {user} from {shape}: {why}")


def strike_t4(user, why):
    """~10 % of GPU sessions come up CPU-only at random (HMM gpu_guard.py): a T4 NO_GPU is a strike; 2 strikes -> ban."""
    k = json.load(open(STRIKE_F)) if os.path.exists(STRIKE_F) else {}
    k[user] = k.get(user, 0) + 1
    with lock:
        json.dump(k, open(STRIKE_F, "w"))
    if k[user] >= 2:
        with lock:
            json.dump(sorted(load_nogpu() | {user}), open(NOGPU_F, "w"))
        ev(f"NOGPU-BAN {user}: {why} ({k[user]} strikes on T4)")
    else:
        ev(f"NOGPU-STRIKE {user}: {why} (strike {k[user]}/2)")


TIER_COOL_S = int(os.environ.get("QLAB_TIER_COOL_S", "7200"))
TIER_STRIKES = {}      # (user, accel) -> consecutive NO_GPU count; TIER_COOL[(user, accel)] = until (in memory)
TIER_COOL = {}


def strike_tier(user, accel, why):
    """V15 (QL-A51): an account whose RTX/L4 request comes up without a GPU twice in a row stops receiving that
    accelerator for TIER_COOL_S, so the job goes to another account instead of cycling on the broken one."""
    k = (user, accel)
    TIER_STRIKES[k] = TIER_STRIKES.get(k, 0) + 1
    if TIER_STRIKES[k] >= 2:
        TIER_COOL[k] = time.time() + TIER_COOL_S; TIER_STRIKES[k] = 0
        ev(f"TIER-COOL {user} off {accel} for {TIER_COOL_S // 60} min: {why}")


def pick_account(accs, job, only=None):
    """Fill-first (user rule): the first account, in accounts-file order, that still has a free slot of the right kind.
    T4 jobs go to the T4-only accounts first. `only`: restrict to these users."""
    cands = []
    if job["kind"] == "gpu":
        nogpu = load_nogpu() | excluded(STAGES[job["stage"]][0])
        holders = asset_holders(job) if STAGES[job["stage"]][0] != T4 else None
        if holders is not None:                                            # private copies: holders only
            nogpu |= {a["user"] for a in accs} - holders
    else:
        nogpu = set()
    on_t4 = job["kind"] == "gpu" and STAGES[job["stage"]][0] == T4
    avoid = set(job.get("avoid_acc", []))
    for i, a in enumerate(accs):
        if job["kind"] == "gpu" and TIER_COOL.get((a["user"], STAGES[job["stage"]][0]), 0) > time.time():
            continue
        if job["kind"] == "gpu" and a["user"] in avoid and len(avoid) < len(accs):
            continue                                   # owner rule 11/12: 5 failed RTX tries on an account -> other account
        if a["cooldown"] > time.time() or a["user"] in nogpu or a["user"] in RETIRED or (only is not None and a["user"] not in only):
            continue
        if job["kind"] == "gpu":
            if a["gpu_active"] < MAX_GPU_PER_ACC and a["gpu_h"] >= job["est_h"] * 1.3 + 0.3:
                cands.append((0 if (on_t4 and a["user"] in T4_ONLY) else 1, i, a))
        else:
            if a["cpu_active"] < MAX_CPU_PER_ACC:
                cands.append((0, i, a))
    if not cands:
        return None
    cands.sort(key=lambda x: x[:2])
    return cands[0][2]


def push(job, acc):
    stage_i = job["stage"]
    accel, comp = (STAGES[stage_i][0], STAGES[stage_i][2]) if job["kind"] == "gpu" else (None, None)
    slug = f"{job['id']}-{job['attempt_total']}".lower().replace("_", "-")[:50]
    d = os.path.join(WORK, "k", slug)
    shutil.rmtree(d, ignore_errors=True)               # no stale files from an earlier build of the same slug
    offline = bool(accel) and accel != T4
    ksrc, dsrc = asset_sources(acc["user"], job["cfg"].get("model"), needs_zs(job["cfg"]),
                               bool(job["cfg"].get("layered"))) if offline else ([], [])
    write_kernel(d, acc["user"], slug, job["cfg"], gpu=(job["kind"] == "gpu"), machine_shape=accel,
                 competitions=[comp] if comp else [], internet=not offline, kernel_sources=ksrc, dataset_sources=dsrc)
    job["release_sha"] = release_sha()
    args = ["kernels", "push", "-p", d]                # hardware comes from the metadata (machine_shape + grant)
    rc, out = kg(acc["token"], *args)
    ok = rc == 0 and "successfully pushed" in out
    if ok:
        job.update({"slug": slug, "owner": acc["user"], "pushed_at": time.time(), "status": "PUSHED",
                    "accel": accel, "seen_output": False, "started_at": None, "kstatus": None,
                    "last_log": time.time(), "last_status": time.time(),   # fresh attempt: no stale timers
                    "nogpu": False, "quota_at_push": acc["gpu_h"],
                    "quota_period_at_push": acc.get("quota_period")})
        if job["kind"] == "gpu":
            acc["gpu_active"] += 1
        else:
            acc["cpu_active"] += 1
        ev(f"PUSH {job['id']} -> {acc['user']}/{slug} accel={accel} (stage {stage_i}, try {job['stage_try']})")
    else:
        ev(f"PUSHFAIL {job['id']} on {acc['user']}: {out.strip()[-300:]}")
        if accel and accel != T4 and "accept" in out.lower() and "competition" in out.lower():
            exclude(acc["user"], accel, "competition rules not accepted")   # not an attempt, account stays usable
        else:
            acc["cooldown"] = time.time() + 300
    return ok


def release(job, accs):
    for a in accs:
        if a["user"] == job.get("owner"):
            if job["kind"] == "gpu":
                a["gpu_active"] = max(0, a["gpu_active"] - 1)
            else:
                a["cpu_active"] = max(0, a["cpu_active"] - 1)


def token_of(accs, user):
    return next(a["token"] for a in accs if a["user"] == user)


def logs_text(raw):
    """Kaggle logs come as a JSON list of {stream_name, time, data}; return the concatenated text."""
    if "[" not in raw:
        return ""
    try:
        return "".join(x.get("data", "") for x in json.loads(raw[raw.index("["):]))
    except Exception:
        return raw


def check(job, accs):
    """Return COMPLETE / ERROR / RUNNING / QUEUED / CANCEL_* or None (unknown; never acted upon destructively)."""
    tok = token_of(accs, job["owner"])
    ref = f"{job['owner']}/{job['slug']}"
    now = time.time()
    st = None
    if now - job.get("last_log", 0) >= LOG_EVERY:
        job["last_log"] = now
        rc2, raw = kg(tok, "kernels", "logs", ref)
        txt = logs_text(raw)
        if txt.strip() and not job["seen_output"]:
            job["seen_output"] = True
            job["started_at"] = job.get("started_at") or now
            ev(f"OUTPUT {job['id']} {ref} after {now - job['pushed_at']:.0f}s (logs)")
        if "QLAB_NO_GPU" in txt:
            job["nogpu"] = True
        if "__results__.html" in txt:          # notebook finished (logs are only served once it has ended)
            ok = "] DONE" in txt and "worker failure" not in txt
            st = "COMPLETE" if ok else "ERROR"
    every = STATUS_EVERY_QUEUED if (job["kind"] == "gpu" and not job["seen_output"]) else STATUS_EVERY
    if st is None and now > STATUS_BLOCK[0] and now - job.get("last_status", 0) >= every:
        job["last_status"] = now
        rc, out = kg(tok, "kernels", "status", ref)
        if "rate limit" in out.lower():
            STATUS_BLOCK[0] = now + STATUS_BACKOFF
            ev(f"RATELIMIT status endpoint -> no status calls for {STATUS_BACKOFF}s")
        elif "KernelWorkerStatus." in out:
            st = out.strip().split("KernelWorkerStatus.")[-1].strip().strip('"')
            if st in ("RUNNING", "COMPLETE", "ERROR") and not job["seen_output"]:
                job["seen_output"] = True
                job["started_at"] = job.get("started_at") or now
                ev(f"OUTPUT {job['id']} {ref} after {now - job['pushed_at']:.0f}s (status {st})")
            if st in ("COMPLETE", "ERROR"):
                # a COMPLETE notebook may still carry a failed worker: trust the logs for the verdict
                rc2, raw = kg(tok, "kernels", "logs", ref)
                txt = logs_text(raw)
                if st == "COMPLETE" and ("worker failure" in txt or ("__results__.html" in txt and "] DONE" not in txt)):
                    st = "ERROR"
                if "QLAB_NO_GPU" in txt:
                    job["nogpu"] = True
    if st is not None:
        job["kstatus"] = st
    return st


def code_check(j, why=None):
    """Run after every full round of RTX attempts (user rule: 5 failed RTX attempts -> check the code for errors).
    Automatic part: the shipped release files compile and the kernel metadata of the next tier is well formed.
    The event CODECHECK also asks the agent to read the job's code and last logs by hand. Returns False -> NEEDS_FIX."""
    import py_compile, tempfile
    problems = []
    for f in ("qlab.py", "jobs.py"):
        p = os.path.join(SRC_DIR, f)
        if os.path.exists(p):
            try:
                py_compile.compile(p, doraise=True)
            except py_compile.PyCompileError as e:
                problems.append(f"{f}: {e.msg.strip()[:200]}")
    for shape, _, comp in STAGES[:2]:
        with tempfile.TemporaryDirectory() as d:
            try:
                write_kernel(d, "check", "check", j["cfg"], gpu=True, machine_shape=shape, competitions=[comp],
                             internet=False)
                problems += [f"{shape}: {p}" for p in meta_problems(os.path.join(d, "kernel-metadata.json"), shape, comp)]
                src = open(os.path.join(d, "job.py")).read()
                compile(src, "job.py", "exec")
            except Exception as e:                      # build_source itself failed or job.py is not valid Python
                problems.append(f"{shape}: build {type(e).__name__}: {str(e)[:200]}")
    if problems:
        j["status"] = "NEEDS_FIX"; j["error_class"] = "CODE"; j["error_last"] = "; ".join(problems)[:400]
        ev(f"CODECHECK-FAIL {j['id']}: {j['error_last']}")
        return False
    ev(f"CODECHECK {j['id']}: {why or f'{STAGES[0][1]} RTX attempts failed'}; compile + metadata OK -> agent: review code/logs")
    return True


def meta_problems(path, shape, comp):
    """Metadata mistakes that silently turn an RTX/L4 request into T4 or CPU (A16-A18, A20)."""
    m = json.load(open(path))
    out = []
    if m.get("machine_shape") != shape:
        out.append(f"machine_shape={m.get('machine_shape')!r}")
    if m.get("competition_sources") != [comp]:
        out.append(f"competition_sources={m.get('competition_sources')!r}")
    if m.get("enable_internet") is not False:
        out.append("enable_internet must be false with a competition grant (400 Bad Request)")
    if m.get("enable_gpu") is not True:
        out.append("enable_gpu must be true")
    return out


def advance_stage(j):
    """One failed attempt in the current tier (stuck queue or NO_GPU). After STAGES[i][1] attempts:
    RTX -> code_check -> L4, L4 -> RTX (cycle). Pinned jobs (rtx_only / l4_only) stay in their tier (code_check after
    each RTX round). T4 has no attempt limit."""
    j["stage_try"] += 1
    s = j["stage"]
    if STAGES[s][0] == T4 or j["stage_try"] < STAGES[s][1]:
        return
    j["stage_try"] = 0
    if s == 0 and not code_check(j):
        return
    if s == 0 and j.get("owner"):                      # owner rule 11/12: after 5 RTX tries + code check -> another account
        j.setdefault("avoid_acc", [])
        if j["owner"] not in j["avoid_acc"]:
            j["avoid_acc"].append(j["owner"])
        ev(f"MOVE-ACC {j['id']}: avoid {j['avoid_acc']}")
    if s == 0 and not USE_L4:                          # owner rule: never L4 -> another RTX round (code checked above)
        ev(f"RETRY {j['id']} on {STAGES[0][0]} (L4 disabled: new RTX round, other account)")
        return
    if j.get("l4_only"):                               # V13 speed jobs: hardware must not change
        ev(f"RETRY {j['id']} on {STAGES[s][0]} (l4_only: new round)")
        return
    # owner rule 10/12 (2nd): rtx_only jobs also fall back RTX -> L4 x4 after 5 RTX attempts (then cycle back)
    j["stage"] = 1 - s
    ev(f"{'FALLBACK' if s == 0 else 'CYCLE'} {j['id']} -> {STAGES[j['stage']][0]}")


def requeue_nogpu(job, accs, why, delete):
    """NO_GPU / quota stall = infra failure (HMM policy): re-push. On RTX/L4 it counts as an attempt of that tier;
    on T4 it is a strike against the account (2 strikes -> no GPU for that account)."""
    if delete:
        rc, _ = kg(token_of(accs, job["owner"]), "kernels", "delete", "-y", f"{job['owner']}/{job['slug']}")
        why += f" (kernel deleted rc={rc})"
    release(job, accs)
    job["status"] = "TODO"; job["attempt_total"] += 1; job["nogpu"] = False
    if job.get("accel") == T4:
        strike_t4(job["owner"], why)
    else:
        advance_stage(job)
        strike_tier(job["owner"], job.get("accel"), why)
    ev(f"REQUEUE {job['id']} after NO_GPU on {job['owner']} accel={job.get('accel')}: {why}")


SRC_DIR = os.environ.get("QLAB_SRC_DIR") or os.path.join(HERE, "release")
OOM_MARKERS = ("rc=[-9", ", -9]", "SIGKILL", "Killed", "OutOfMemoryError", "CUDA out of memory", "MemoryError",
               "No space left on device")


def release_sha():
    """Identity of the code a push ships: sha256 over the frozen release files."""
    import hashlib
    h = hashlib.sha256()
    for f in ("qlab.py", "jobs.py", "tier_slim.py", "v15_jobs.py", "speed.py"):
        p = os.path.join(SRC_DIR, f)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def classify_error(job):
    """ERROR -> CODE | OOM_SUSPECT | INFRA, from the logs of THIS attempt only (kaggle log + kernel log + run.log;
    older attempts' <slug>.log files in the same results dir are ignored). HMM A_OPS gap #1 / LESSONS A20 A22 A26."""
    d = os.path.join(RESULTS, job["id"])
    txt = ""
    for f in ("kaggle_log.txt", f"{job['slug']}.log", "run.log"):
        p = os.path.join(d, f)
        if os.path.exists(p):
            txt += open(p, errors="replace").read()
    txt = txt.replace("\\n", "\n")
    if any(m in txt for m in OOM_MARKERS):
        cls = "OOM_SUSPECT"
    elif "Traceback (most recent call last)" in txt:
        cls = "CODE"
    else:
        cls = "INFRA"
    last = ""
    for line in txt.splitlines():
        line = line.strip()
        if '"data":"' in line:                         # kaggle JSON log record -> its text
            line = line.split('"data":"', 1)[1]
        line = line.strip().rstrip('"},').strip()
        if (line.endswith("Error") or "Error:" in line or "Exception:" in line) and "SyntaxWarning" not in line:
            last = line[-240:]
    try:
        open(os.path.join(d, "ERROR_CLASS.txt"), "w").write(f"{cls}\n{last}\n")
    except OSError:
        pass
    return cls, last


def sib_key(j):
    """QL-A58: jobs sharing model + engine path fail the same way on the same release."""
    c = j.get("cfg", {})
    return (j.get("kind"), c.get("model"), bool(c.get("layered")), j.get("type") or c.get("job"))


def held_by_sibling(j, jobs, cur_sha=None):
    """QL-A58: a sibling hit NEEDS_FIX CODE on the CURRENT release -> do not push j until a new release."""
    cur_sha = cur_sha or release_sha()
    k = sib_key(j)
    return any(x is not j and x["status"] == "NEEDS_FIX" and x.get("error_class") == "CODE"
               and x.get("release_sha") == cur_sha and sib_key(x) == k for x in jobs)


def requeue_fixed(jobs, cur_sha=None):
    """NEEDS_FIX jobs with a CODE error go back to TODO once the release they failed on has been replaced."""
    cur_sha = cur_sha or release_sha()
    for j in jobs:
        if (j["status"] == "NEEDS_FIX" and j.get("error_class") == "CODE" and j.get("release_sha")
                and j["release_sha"] != cur_sha):
            j["retries"] += 1
            if j["retries"] <= j.get("max_retries", 1) + 2:           # code fixes get 2 extra attempts
                j["status"] = "TODO"; j["attempt_total"] += 1
                ev(f"FIXED-REQUEUE {j['id']}: release {j['release_sha']} -> {cur_sha}")
            else:
                j["status"] = "FAILED"; ev(f"FAILED {j['id']} (CODE, attempts exhausted after fixes)")


def download(job, accs, final_status):
    tok = token_of(accs, job["owner"])
    ref = f"{job['owner']}/{job['slug']}"
    d = os.path.join(RESULTS, job["id"])
    os.makedirs(d, exist_ok=True)
    rc, out = kg(tok, "kernels", "output", ref, "-p", d, "-o", timeout=1800)
    rc2, lg = kg(tok, "kernels", "logs", ref)
    open(os.path.join(d, "kaggle_log.txt"), "w").write(lg)
    meta = {k: job.get(k) for k in ("id", "owner", "slug", "accel", "gpu_seen", "pushed_at", "started_at",
                                    "attempt_total", "kstatus")}
    meta["finished_at"] = time.time(); meta["final_status"] = final_status
    json.dump(meta, open(os.path.join(d, "orchestrator_meta.json"), "w"), indent=1)
    ev(f"DOWNLOAD {job['id']} rc={rc} -> {d}")


def refresh_quota(accs):
    """returns the number of accounts whose quota could not be read (they keep their last good value)"""
    cache = json.load(open(QUOTA_F)) if os.path.exists(QUOTA_F) else {}
    for a in accs:
        if not a.get("quota_ok_at") and a["user"] in cache and a["gpu_h"] <= 0:
            a["gpu_h"] = cache[a["user"]]          # pessimistic only through the 1.3x margin of pick_account
    fails = 0
    for a in accs:
        rc, out = kg(a["token"], "quota", "--csv")
        if not any(l.startswith("GPU,") for l in out.splitlines()):
            fails += 1
        for line in out.splitlines():
            if line.startswith("GPU,"):
                try:
                    a["gpu_h"] = float(line.split(",")[2].rstrip("h"))
                    a["quota_period"] = line.split(",")[4].strip()   # refreshAt: changes at the weekly reset
                    a["quota_ok_at"] = time.time()   # stale values must never feed the quota-stall test
                    cache[a["user"]] = a["gpu_h"]
                except Exception:
                    pass
    with lock:
        json.dump(cache, open(QUOTA_F, "w"))
    return fails


def quota_stall_check(jobs, accs):
    """Belt and braces for A14: a GPU kernel that has run > QUOTA_STALL_S without its account's GPU quota moving
    is on CPU (kernels pushed before the in-kernel guard existed, or a guard false negative)."""
    now = time.time()
    for j in jobs:
        if j["status"] != "RUNNING" or j["kind"] != "gpu" or j.get("quota_at_push") is None:
            continue
        if j.get("accel") != T4:      # RTX/L4 come from a competition grant: not proven to draw the weekly quota
            continue
        t0 = j.get("started_at") or j["pushed_at"]          # queue time does not consume quota
        a = next((x for x in accs if x["user"] == j.get("owner")), None)
        if (a is not None and now - t0 > QUOTA_STALL_S and a.get("quota_ok_at", 0) > t0 + QUOTA_STALL_S
                and a.get("quota_period") == j.get("quota_period_at_push") is not None   # weekly reset refills quota
                and abs(a["gpu_h"] - j["quota_at_push"]) < 1e-6):
            requeue_nogpu(j, accs, f"GPU quota stuck at {a['gpu_h']:.2f}h after {(now - t0) / 3600:.1f}h of RUNNING",
                          delete=True)


def main():
    accs = load_accounts()
    plan = json.load(open(PLAN))
    jobs = json.load(open(STATE_F)) if os.path.exists(STATE_F) else []
    known = {j["id"] for j in jobs}
    # V15 live re-planning: a job not yet pushed takes the plan's current definition; one dropped from the plan is DROPPED
    pid = {p["id"]: p for p in plan}
    for j in jobs:
        if j["status"] == "TODO" and j["id"] in pid:
            for k, v in pid[j["id"]].items():
                j[k] = v
        elif j["status"] == "TODO" and j["id"] not in pid:
            j["status"] = "DROPPED"; ev(f"DROPPED {j['id']} (no longer in plan)")
    for p in plan:
        if p["id"] not in known:
            jobs.append({**p, "status": "TODO", "stage": len(STAGES) - 1 if p.get("t4_only") else (1 if p.get("l4_only") else 0), "stage_try": 0,
                         "attempt_total": 0, "retries": 0})   # t4_only: same accelerator/dtype as that model's seed 0
    # re-attach running jobs after a restart (status polls spread over STATUS_EVERY, not all at once)
    for j in jobs:
        if j["status"] in ("PUSHED", "RUNNING"):
            j.setdefault("last_status", time.time() - STATUS_EVERY * (hash(j["id"]) % 100) / 100)
            for a in accs:
                if a["user"] == j["owner"]:
                    a["gpu_active" if j["kind"] == "gpu" else "cpu_active"] += 1
    ev(f"START orchestrator: {len(jobs)} jobs, {len(accs)} accounts")
    last_quota = 0
    pool = ThreadPoolExecutor(12)
    dlpool = ThreadPoolExecutor(4)          # V15: outputs download in the background; the freed slot is refilled at once
    while True:
        if time.time() - last_quota > 900:
            nf = refresh_quota(accs)
            last_quota = time.time() - (780 if nf else 0)   # unread accounts: retry in ~2 min, not 15
            if nf:
                ev(f"QUOTA-READ-FAIL {nf} accounts (kept last good value, retry in 2 min)")
            ev("QUOTA " + " ".join(f"{a['user']}={a['gpu_h']:.1f}" for a in accs if a["gpu_h"] > 0))
            quota_stall_check(jobs, accs)
        active = [j for j in jobs if j["status"] in ("PUSHED", "RUNNING")]
        sts = list(pool.map(lambda j: (j, check(j, accs)), active))
        for j, st in sts:
            if st == "COMPLETE":
                j["status"] = "DONE"; release(j, accs); dlpool.submit(download, j, accs, "COMPLETE")
                ev(f"COMPLETE {j['id']} ({(time.time() - j['pushed_at']) / 3600:.2f}h since push)")
            elif st == "ERROR" and j.get("nogpu"):
                requeue_nogpu(j, accs, "kernel reported QLAB_NO_GPU", delete=False)
            elif st in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
                release(j, accs); download(j, accs, st)
                cls, last = classify_error(j) if st == "ERROR" else ("CANCEL", "")
                j["error_class"] = cls; j["error_last"] = last
                if cls in ("CODE", "OOM_SUSPECT"):
                    # deterministic: an identical re-push repeats it (A20 7 GPU-h, A22, A26 ~8 h). CODE waits for a
                    # new release (auto-requeued below when release_sha changes); OOM_SUSPECT waits for a human.
                    j["status"] = "NEEDS_FIX"
                    ev(f"NEEDS_FIX {j['id']} {cls} ({j['owner']}/{j['slug']}, release {j.get('release_sha')}): {last}")
                else:
                    j["retries"] += 1
                    if j["retries"] <= j.get("max_retries", 1) and st == "ERROR" and j.get("retry_on_error", True):
                        j["status"] = "TODO"; j["attempt_total"] += 1
                        ev(f"ERROR {j['id']} {cls} -> retry {j['retries']}")
                    else:
                        j["status"] = "FAILED"; ev(f"FAILED {j['id']} status={st} {cls}")
            elif st == "RUNNING" or j["seen_output"]:
                j["status"] = "RUNNING"
            elif (st == "QUEUED" and j["kind"] == "gpu" and j.get("accel") != T4
                  and time.time() - j["pushed_at"] > QUEUE_TIMEOUT_BY.get(j.get("accel"), QUEUE_TIMEOUT)):
                # only a *confirmed* QUEUED RTX/L4 kernel is abandoned (user rule 10/12: 15 min x 5 per tier).
                # T4 is never cancelled for queueing: re-pushing it would only lose the queue position.
                tok = token_of(accs, j["owner"])
                rc, out = kg(tok, "kernels", "delete", "-y", f"{j['owner']}/{j['slug']}")
                tmo = QUEUE_TIMEOUT_BY.get(j.get("accel"), QUEUE_TIMEOUT)
                ev(f"STUCK {j['id']} {j['owner']}/{j['slug']} accel={j['accel']} QUEUED > {tmo // 60} min -> deleted ({rc})")
                release(j, accs)
                j["status"] = "TODO"; j["attempt_total"] += 1
                if j.get("accel") == STAGES[0][0] and not code_check(j, why="RTX queue timeout"):
                    continue                    # NEEDS_FIX: no re-push before the code is fixed (owner rule)
                advance_stage(j)
        requeue_fixed(jobs)
        for j in sorted([j for j in jobs if j["status"] == "TODO"], key=lambda j: j.get("prio", 5)):
            if j["kind"] == "gpu" and STAGES[j["stage"]][0] != T4 and not offline_ok(j) and not j.get("no_t4"):
                j["stage"] = len(STAGES) - 1; j["stage_try"] = 0     # needs internet -> only T4 can run it
                ev(f"ONLINE-ONLY {j['id']} ({j['cfg'].get('model')} not in offline assets) -> {T4}")
            if j.get("after") and any(x["id"] in j["after"] and x["status"] != "DONE" for x in jobs):
                continue
            if held_by_sibling(j, jobs):
                if not j.get("_held_logged"):
                    ev(f"HOLD-SIBLING {j['id']}: a sibling failed CODE on this release (QL-A58)"); j["_held_logged"] = 1
                continue
            j.pop("_held_logged", None)
            if j.get("no_t4") and not offline_ok(j):
                continue                       # offline-only job whose model is not staged yet: wait for assets
            if (j["kind"] == "gpu" and j.get("t4_ok") and not j.get("no_t4") and STAGES[j["stage"]][0] != T4 and T4_ONLY
                    and pick_account(accs, {**j, "stage": len(STAGES) - 1}, only=T4_ONLY) is not None):
                j["stage"] = len(STAGES) - 1; j["stage_try"] = 0       # fits on T4 x2: use the T4-only accounts first
                ev(f"T4-PREFERRED {j['id']} -> T4-only account")
            a = pick_account(accs, j)
            if a is None:
                if j["kind"] == "gpu" and j["stage"] == 1 and pick_account(
                        [dict(x, gpu_active=0, cooldown=0) for x in accs], j) is None:
                    j["stage"] = 0; j["stage_try"] = 0     # no account could EVER take it on L4 (quota/rules): back to RTX
                    ev(f"L4-INFEASIBLE {j['id']} (no account with L4 + {j['est_h'] * 1.3 + 0.3:.1f}h quota) -> RTX")
                continue
            push(j, a)
        save_state(jobs)
        left = [j for j in jobs if j["status"] not in ("DONE", "FAILED", "DROPPED")]
        if not left:
            ev("ALLDONE")
            break
        time.sleep(POLL)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ev("CRASH " + traceback.format_exc().replace("\n", " | "))
        raise
