#!/usr/bin/env python3
"""Online, resumable orchestrator for a wave of Kaggle CPU sessions (research/reports/CHIEN_LUOC_CHIA_VIEC.md, tầng C4).
  orchestrate.py <plan.json> <state_dir> --wave <tag> [--backend kaggle|fake] [--kag <kag.sh>] [--max-polls-per-min 30]
Guarantees: <= SLOTS running sessions per account (never more pushes than free slots), longest sessions pushed first,
each free slot refilled within one loop tick, adaptive polling (no poll storms), every finished session collected +
merged at once (idempotent), failures retried ONCE on another account (OOM -> jobs split into solo sessions), and a
state file written atomically after every change -> after a container restart, re-running the same command resumes
(nothing is pushed twice; running kernels are re-attached)."""
import os, sys, json, time, random, subprocess, shutil, collections

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from research.sched.plan import CPU_ACCOUNTS

SLOTS = 5                                     # CPU commit sessions per account
SLOTS_BY_KIND = {"cpu": 5, "l4": 2}           # D29: every account runs 5 CPU + 2 GPU (L4x4) commit sessions at once
TERMINAL = ("collected", "failed")
T4_ONLY = {"acc29", "acc16", "acc27"}   # never L4: T4-only accounts (user, D48) + acc27 (L4 rules not accepted)


def atomic_json(path, obj):
    tmp = path + ".tmp"; json.dump(obj, open(tmp, "w"), indent=1); os.replace(tmp, path)


class KaggleBackend:
    """Real Kaggle via the token wrapper (`kag.sh <account> <kaggle args>`; tokens never printed)."""
    MIN_GAP_S = 1.5          # >= 1.5 s between ANY two Kaggle API calls of ALL orchestrators on this machine (<= 40/min)
    COOLDOWN_S = 90.0        # after a "rate limited" reply every orchestrator waits this long (Kaggle limits per IP)

    def __init__(self, kag, scratch):
        self.kag, self.scratch = kag, scratch
        if not os.environ.get("SP"):              # A74: kag.sh reads the token file under $SP; without it every call fails
            raise SystemExit("orchestrate.py: export SP=<scratchpad> before running (kag.sh needs it; A74)")

    def _gate(self, cooldown=False):
        """Cross-process token gate (01/12: 6 orchestrators polling at once hit Kaggle's per-IP rate limit). A lock file in
        the shared state dir holds 'last_call_time cooldown_until'; callers serialise on it and sleep as needed."""
        import fcntl
        p = os.path.join(self.scratch, ".kaggle_gate")
        with open(p, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0); v = (f.read().split() + ["0", "0"])[:2]; last, cool = float(v[0]), float(v[1])
                now = time.time()
                if cooldown: cool = max(cool, now + self.COOLDOWN_S)
                else:
                    wait = max(0.0, last + self.MIN_GAP_S - now, cool - now)
                    if wait > 0: time.sleep(wait)
                    last = time.time()
                f.seek(0); f.truncate(); f.write(f"{last} {cool}"); f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _k(self, acc, *a, timeout=600):
        self._gate()
        r = subprocess.run([self.kag, acc, *a], capture_output=True, text=True, timeout=timeout,
                           env=dict(os.environ, KAG_TIMEOUT=str(timeout)))
        o = (r.stdout + r.stderr).strip()
        if "rate limit" in o.lower() or "429" in o:
            if a[:2] == ("kernels", "status"):      # only the status endpoint is limited: use the file listing for a while
                open(os.path.join(self.scratch, ".status_blocked"), "w").write(str(time.time()))
            else:
                self._gate(cooldown=True)
        return o

    def _status_blocked(self, ttl=600.0):
        p = os.path.join(self.scratch, ".status_blocked")
        return os.path.exists(p) and time.time() - os.path.getmtime(p) < ttl

    def build(self, sess, acc, slug):
        out = os.path.join(self.scratch, "cpu", slug); jj = out + ".jobs.json"
        os.makedirs(os.path.dirname(out), exist_ok=True); json.dump(sess["jobs"], open(jj, "w"))
        subprocess.run([sys.executable, os.path.join(ROOT, "kaggle", "cpu", "build_cpu.py"), out, f"{acc}/{slug}",
                        str(sess["lanes"]), sess["sources"], "--jobs-json", jj] + (["--l4"] if sess.get("kind") == "l4" else []),
                       check=True, capture_output=True)
        return out

    def push(self, acc, slug, kdir):
        o = self._k(acc, "kernels", "push", "-p", kdir, timeout=300)
        # A74 (02/12): a push is accepted ONLY on the CLI's explicit success line; any other output (missing SP for the
        # token wrapper, auth error, empty output) used to pass silently and the session was recorded as pushed.
        if "successfully" not in o.lower(): raise RuntimeError(o[-300:] or "empty push output")

    def status(self, acc, slug):
        """Parse ONLY the CLI's 'has status "KernelWorkerStatus.X"' line (01/12 fix: a rate-limit / HTTP error text such as
        '429 Client Error' contains 'error' and was read as a FAILED kernel -> a running kernel was retried elsewhere).
        Anything else (rate limit, network, unexpected text) -> 'unknown' = poll again later."""
        import re
        o = "" if self._status_blocked() else self._k(acc, "kernels", "status", f"{acc}/{slug}", timeout=120)
        m = re.search(r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"', o)
        if not m:
            # 01/12: Kaggle rate-limits the status endpoint per IP for long periods while `kernels files` still answers; the
            # CPU runner writes cpu_manifest.json as its LAST step, so its presence in the output listing = complete.
            f = self._k(acc, "kernels", "files", f"{acc}/{slug}", "--page-size", "200", timeout=120)
            return "complete" if "cpu_manifest.json" in f else "unknown"
        k = m.group(1).lower()
        if k.startswith("complete"): return "complete"
        if k.startswith("error") or k.startswith("cancel"): return "error"
        if k.startswith("running"): return "running"
        if k.startswith("queued"): return "queued"
        return "unknown"

    def kernel_done(self, kid):
        """Status of a dependency kernel 'owner/slug' (e.g. a PUBLIC GPU extraction kernel whose output CPU jobs mount)."""
        return self.status(kid.split("/")[0], kid.split("/")[1])

    def collect(self, acc, slug):
        out = os.path.join(self.scratch, "cpu", f"out_{slug}")
        if os.path.exists(os.path.join(out, ".merged")): return out
        os.makedirs(out, exist_ok=True)
        self._k(acc, "kernels", "output", f"{acc}/{slug}", "-p", out, timeout=600)
        return out


class FakeBackend:
    """Simulation for tests / dry runs: a session takes est_min x U(0.8, 1.2) x `scale` seconds; optional failures."""
    def __init__(self, scale=0.01, fail=(), seed=0):
        self.scale, self.fail, self.rng = scale, set(fail), random.Random(seed); self.t = {}; self.running = {}

    def build(self, sess, acc, slug):
        self.est = getattr(self, "est", {}); self.est[slug] = sess["est_min"]
        self.kind = getattr(self, "kind", {}); self.kind[slug] = sess.get("kind", "cpu"); return slug

    def push(self, acc, slug, kdir):
        k = self.kind.get(slug, "cpu")
        n = sum(1 for (a, s), v in self.running.items() if a == acc and v and self.kind.get(s, "cpu") == k)
        assert n < SLOTS_BY_KIND[k], f"{k} slot violation on {acc}: {n} running"
        self.t[(acc, slug)] = (time.time(), self.est[slug] * self.rng.uniform(0.8, 1.2) * self.scale)
        self.running[(acc, slug)] = True

    def status(self, acc, slug):
        t0, d = self.t[(acc, slug)]
        if time.time() - t0 < d: return "running"
        self.running[(acc, slug)] = False
        return "error" if slug in self.fail else "complete"          # `fail` = slugs whose FIRST attempt fails

    def collect(self, acc, slug): return None

    def kernel_done(self, kid):                  # dependency kernels (GPU) finish `dep_delay` seconds after start
        self.t0 = getattr(self, "t0", time.time())
        return "complete" if time.time() - self.t0 >= getattr(self, "dep_delay", 0.0) else "running"


def merge(out, kid, state_dir):
    """Merge a finished kernel's runs into the registry (idempotent) and append per-job measurements for the cost model."""
    if out is None or os.path.exists(os.path.join(out, ".merged")): return 0
    r = subprocess.run([sys.executable, os.path.join(ROOT, "research", "merge_remote_runs.py"), out, kid], capture_output=True, text=True)
    mp = os.path.join(out, "cpu_manifest.json")
    if os.path.exists(mp):
        man = json.load(open(mp))
        with open(os.path.join(ROOT, "research", "sched", "observed.jsonl"), "a") as f:
            for j in man.get("per_job", []):
                f.write(json.dumps(dict(j, kernel=kid, mount_s=man.get("mount_s"), lanes=man.get("lanes"))) + "\n")
    open(os.path.join(out, ".merged"), "w").close()
    return r.stdout.count("merged ")


def run(plan_path, state_dir, wave, backend, accounts=CPU_ACCOUNTS, max_polls_per_min=30, tick=5.0, commit=None,
        max_ticks=None):
    os.makedirs(state_dir, exist_ok=True); sp = os.path.join(state_dir, f"state_{wave}.json")
    if os.path.exists(sp):
        st = json.load(open(sp)); print(f"[orch] resume {sp}: " + json.dumps({k: sum(1 for s in st['sessions'] if s['status'] == k) for k in {s['status'] for s in st['sessions']}}), flush=True)
    else:
        plan = json.load(open(plan_path))
        st = {"wave": wave, "created": time.time(), "accounts": plan.get("accounts_used") or list(accounts),
              "sessions": [dict(s, sid=i, status="planned", attempts=0, acc=None) for i, s in enumerate(plan["sessions"])]}
        atomic_json(sp, st)
    accounts = st.get("accounts") or list(accounts)            # parsimony: only the accounts the plan chose (D16)
    polls = []; ticks = 0; deps = {}; dep_next = 0.0
    while True:
        S = st["sessions"]; now = time.time()
        if all(s["status"] in TERMINAL for s in S): break
        running = collections.Counter((s["acc"], s.get("kind", "cpu")) for s in S if s["acc"] and s["status"] in ("pushed", "running"))
        # 0) dependencies (C7): a session waits until every kernel in its "after" list is COMPLETE (polled <= 1/min)
        waiting = {k for s in S if s["status"] == "planned" for k in s.get("after", []) if deps.get(k) != "complete"}
        if waiting and now >= dep_next:
            for k in sorted(waiting):
                deps[k] = backend.kernel_done(k); polls.append(now)
            dep_next = now + 60.0 * backend_scale(backend)
        # 1) fill free slots: longest ready session first, highest-priority account with a free slot (pinned -> owner)
        ready = [s for s in S if s["status"] == "planned" and all(deps.get(k) == "complete" for k in s.get("after", []))]
        for s in sorted(ready, key=lambda s: -s["est_min"]):
            kind = s.get("kind", "cpu")
            cand = [s["pin"]] if s.get("pin") else [a for a in accounts if a not in s.get("avoid", [])] or accounts
            if kind == "l4":                # accounts reserved for GPU extraction (file, one name per line; read every tick)
                cand = [a for a in cand if a not in T4_ONLY]           # user: these accounts get T4 x2 only, never L4
                xf = os.path.join(state_dir, "l4_exclude.txt")
                if os.path.exists(xf): cand = [a for a in cand if a not in set(open(xf).read().split())]
            cand = [a for a in cand if running[(a, kind)] < SLOTS_BY_KIND[kind]]      # fill-first: priority order below
            if not cand: continue
            owners = {q.get("pin") for q in ready if q.get("pin") and q is not s}
            cand = sorted(cand, key=lambda x: (x in owners and not s.get("pin"), accounts.index(x) if x in accounts else -1))
            a = cand[0]               # user priority order (D16); owners of pending pinned work are kept for that work
            slug = f"hmm-{'l4cpu' if kind == 'l4' else 'cpu'}-{wave}-{s['sid']:03d}" + (f"-r{s['attempts']}" if s["attempts"] else "")
            try:
                kdir = backend.build(s, a, slug); backend.push(a, slug, kdir)
            except Exception as e:
                print(f"[orch] push failed {a}/{slug}: {str(e)[:200]}", flush=True); s.setdefault("avoid", []).append(a)
                atomic_json(sp, st); continue
            s.update(status="pushed", acc=a, slug=slug, t_push=now, next_poll=now + max(60.0, 0.5 * s["est_min"] * 60) * backend_scale(backend))
            running[(a, kind)] += 1; atomic_json(sp, st)
            print(f"[orch] push {a}/{slug} [{kind}] est {s['est_min']:.0f} min ({len(s['jobs'])} jobs, lanes {s['lanes']})", flush=True)
        # 2) adaptive polling with a global budget
        polls = [t for t in polls if now - t < 60]
        due = sorted([s for s in S if s["status"] in ("pushed", "running") and s["next_poll"] <= now], key=lambda s: s["next_poll"])
        for s in due:
            if len(polls) >= max_polls_per_min: break
            polls.append(now); k = backend.status(s["acc"], s["slug"])
            el = (now - s["t_push"]) / 60.0 / backend_scale(backend); rem = max(0.0, s["est_min"] - el)
            s["next_poll"] = now + max(60.0, min(600.0, 0.25 * rem * 60)) * backend_scale(backend)
            if k in ("running", "queued", "unknown"):
                s["status"] = "running" if k == "running" else s["status"]
            elif k == "complete":
                try:
                    out = backend.collect(s["acc"], s["slug"]); n = merge(out, f"{s['acc']}/{s['slug']}", state_dir)
                except Exception as e:      # a hung / failed download must not kill the wave: retry the collect later
                    print(f"[orch] collect retry {s['slug']}: {str(e)[:160]}", flush=True); s["next_poll"] = now + 120; continue
                s.update(status="collected", t_done=now, merged=n); print(f"[orch] done {s['acc']}/{s['slug']} merged {n} runs", flush=True)
                if commit: commit(s)
            elif k == "error":
                s["attempts"] += 1; s.setdefault("avoid", []).append(s["acc"])
                if s["attempts"] >= 2:
                    s["status"] = "failed"; print(f"[orch] FAILED twice {s['slug']}", flush=True)
                else:
                    s.update(status="planned"); print(f"[orch] error {s['acc']}/{s['slug']} -> retry on another account", flush=True)
            atomic_json(sp, st)
        ticks += 1
        if max_ticks and ticks >= max_ticks: return st
        time.sleep(tick)
    print(f"[orch] wave {wave} finished: {sum(1 for s in st['sessions'] if s['status'] == 'collected')} collected, "
          f"{sum(1 for s in st['sessions'] if s['status'] == 'failed')} failed", flush=True)
    return st


def backend_scale(b):
    return getattr(b, "scale", 1.0) / 60.0 if isinstance(b, FakeBackend) else 1.0


def git_commit_push(branches):
    def f(s):
        subprocess.run(["git", "-C", ROOT, "add", "research"], capture_output=True)
        if subprocess.run(["git", "-C", ROOT, "commit", "-qm", f"Merge remote CPU session {s['slug']}"], capture_output=True).returncode == 0:
            for b in branches:
                for i in range(4):
                    if subprocess.run(["git", "-C", ROOT, "push", "-q", "origin", f"HEAD:refs/heads/{b}"], capture_output=True).returncode == 0: break
                    time.sleep(2 ** (i + 1))
    return f


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    wave = opt("--wave"); state_dir = a[1]
    if opt("--backend", "kaggle") == "fake":
        b = FakeBackend(scale=float(opt("--scale", "0.01")))
    else:
        b = KaggleBackend(opt("--kag"), opt("--scratch", state_dir))
    br = opt("--push-branches", "")
    run(a[0], state_dir, wave, b, max_polls_per_min=int(opt("--max-polls-per-min", "30")),
        commit=git_commit_push(br.split(",")) if br else None)
