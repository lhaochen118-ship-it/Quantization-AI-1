#!/usr/bin/env python3
"""Mock-based tests of research/sched/gpu_dispatch.py (no Kaggle calls, simulated clock).
Run: python3 research/sched/test_gpu_dispatch.py"""
import os, sys, json, tempfile, subprocess, collections, shutil, py_compile, multiprocessing, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, ROOT)
from research.sched import gpu_dispatch as G

PROBE = os.path.join(ROOT, "kaggle", "gpu_probe")


class Clock:
    def __init__(self): self.t = 1_000_000.0
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


class FakeKaggle:
    """Simulated Kaggle. `scen(acc, slug, meta, n)` -> dict(queue_s, run_s, end, gpu, log_extra, push, stuck, failure)
    where n = number of pushes so far. Enforces <= 2 live GPU sessions per account like Kaggle does."""

    def __init__(self, clock, scen):
        self.clock, self.scen = clock, scen; self.s = {}; self.pushes = []; self.cancels = []; self.sid = 1000
        self.calls = collections.Counter(); self.max_live = collections.Counter()

    def _live(self, acc):
        return [r for r, x in self.s.items() if r.startswith(acc + "/") and self._state(x) in ("queued", "running")]

    def _state(self, x):
        if x["cancelled"]: return "cancelled"
        if x["sc"].get("stuck"): return "queued"
        dt = self.clock() - x["t"]
        if dt < x["sc"].get("queue_s", 30): return "queued"
        if dt < x["sc"].get("queue_s", 30) + x["sc"].get("run_s", 60): return "running"
        return x["sc"].get("end", "complete")

    def push(self, acc, kdir):
        self.calls["push"] += 1
        meta = json.load(open(os.path.join(kdir, "kernel-metadata.json"))); code = open(os.path.join(kdir, meta["code_file"])).read()
        assert meta["id"].startswith(acc + "/"), meta["id"]
        sc = dict(self.scen(acc, meta["id"].split("/")[1], meta, len(self.pushes)))
        self.pushes.append({"acc": acc, "meta": meta, "code": code, "t": self.clock()})
        if sc.get("push"): return sc["push"]
        if len(self._live(acc)) >= 2: return "Kernel push error: Maximum batch GPU session count of 2 reached."
        self.sid += 1; self.s[meta["id"]] = {"t": self.clock(), "sc": sc, "sid": self.sid, "cancelled": False, "meta": meta}
        self.max_live[acc] = max(self.max_live[acc], len(self._live(acc)))
        return f"Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/{meta['id']}"

    def session_id(self, acc, slug, version=None):
        self.calls["sid"] += 1; x = self.s.get(f"{acc}/{slug}"); return x["sid"] if x else None

    def status(self, acc, slug):
        self.calls["status"] += 1; x = self.s.get(f"{acc}/{slug}")
        if not x: return "unknown", "404"
        st = self._state(x); return st, (x["sc"].get("failure", "") if st == "error" else "")

    def _logtext(self, x, live):
        sc = x["sc"]; n = {"NvidiaRtxPro6000": 1, "NvidiaL4": 4, "NvidiaTeslaT4": 2}[x["meta"]["machine_shape"]]
        first = (f"NO_GPU no CUDA device (torch_cuda=False, nvidia-smi=0, cpus=4)\n" if sc.get("gpu") is False
                 else f"GPU_OK {' | '.join(['FAKE GPU'] * n)} {n}\n")
        ev = [{"stream_name": "stdout", "time": 7.0, "data": first}]
        if not live: ev.append({"stream_name": "stderr", "time": 9.0, "data": sc.get("log_extra", "")})
        return ev

    def log(self, acc, slug, sid, live=False, budget_s=20):
        self.calls["log"] += 1; x = self.s.get(f"{acc}/{slug}")
        if not x or sid != x["sid"]: return ""
        st = self._state(x)
        if st == "queued": return ""
        if st == "running": return "\n".join("data: " + json.dumps(e) for e in self._logtext(x, True))
        return json.dumps(self._logtext(x, False))

    def cancel(self, acc, sid):
        self.calls["cancel"] += 1; self.cancels.append((acc, sid))
        for x in self.s.values():
            if x["sid"] == sid and self._state(x) in ("queued", "running"): x["cancelled"] = True; return ""
        return "session not active"

    def output(self, acc, slug, dest):
        self.calls["output"] += 1; os.makedirs(dest, exist_ok=True); x = self.s[f"{acc}/{slug}"]
        json.dump({"ok": x["sc"].get("gpu", True) is not False}, open(os.path.join(dest, "gpu_guard.json"), "w"))
        open(os.path.join(dest, "result.txt"), "w").write(f"{acc}/{slug}\n"); return "Output file downloaded"


def mk(tmp, scen, pool=("acc21", "acc24"), jobs=1, clock=None, **kw):
    clock = clock or Clock(); fk = FakeKaggle(clock, scen)
    sb = G.SlotBook(os.path.join(tmp, "slots.json"), orch_dir=kw.pop("orch_dir", None), clock=clock)
    d = G.Dispatcher(os.path.join(tmp, "state.json"), fk, sb, list(pool), out_dir=os.path.join(tmp, "out"), tag="t9",
                     clock=clock, sleep=clock.sleep, ledger=os.path.join(tmp, "ledger.jsonl"), threads=False,
                     log=lambda m: None, **kw)
    d.add_jobs([{"id": f"j{i:02d}", "kdir": PROBE, "label": f"job {i}"} for i in range(jobs)])
    return d, fk, sb, clock


def ledger(tmp):
    p = os.path.join(tmp, "ledger.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def test_happy(tmp):
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"queue_s": 120, "run_s": 300})
    st = d.run(max_ticks=500)
    j = st["jobs"][0]
    assert j["status"] == "done" and j["winner"].startswith("acc21/"), j
    p = fk.pushes[0]
    assert p["meta"]["machine_shape"] == "NvidiaRtxPro6000" and p["meta"]["competition_sources"] == ["generalist-gaming-agent"]
    assert p["meta"]["enable_gpu"] is True and p["code"].index("\n_gpu_guard(1)\n") < p["code"].index("import time, json, os, subprocess")
    assert os.path.exists(os.path.join(tmp, "out", "j00", "result.txt")) and os.path.exists(os.path.join(tmp, "out", "j00", ".gpu_dispatch.json"))
    L = ledger(tmp); assert len(L) == 1 and L[0]["outcome"] == "ok" and L[0]["machine"] == "NvidiaRtxPro6000", L
    for k in ("account", "kernel", "start_utc", "wall_min", "gpus", "task", "attempt", "queue_s", "run_s", "reason"): assert k in L[0], k
    assert L[0]["gpus"] == 1 and 100 <= L[0]["queue_s"] <= 200 and 150 <= L[0]["run_s"] <= 400, L[0]
    assert sb.snapshot()["slots"] == {}, "slot released"
    assert fk.cancels == []


def test_stuck_fallback_chain(tmp):
    """Queue never starts: 3 x RTX (cancel at 10 min each) -> 3 x L4 (gemma) -> 3 x T4 (no competition) -> failed."""
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"stuck": True})
    st = d.run(max_ticks=5000)
    j = st["jobs"][0]
    assert j["status"] == "failed" and "exhausted" in j["error"], j
    shapes = [p["meta"]["machine_shape"] for p in fk.pushes]
    assert shapes == ["NvidiaRtxPro6000"] * 3 + ["NvidiaL4"] * 3 + ["NvidiaTeslaT4"] * 3, shapes
    comps = [p["meta"]["competition_sources"] for p in fk.pushes]
    assert comps[3] == ["gemma-4-developer-agent"] and comps[6] == [] and comps[0] == ["generalist-gaming-agent"], comps
    assert len(fk.cancels) == 9, fk.cancels
    L = ledger(tmp); assert [x["outcome"] for x in L] == ["stuck"] * 9
    gaps = [b["t"] - a["t"] for a, b in zip(fk.pushes, fk.pushes[1:])]
    assert all(600 <= g <= 700 for g in gaps), gaps        # re-push right after the 10-min cancel
    assert [p["code"].count("_gpu_guard(") for p in fk.pushes][0] >= 2 and "_gpu_guard(4)" in fk.pushes[3]["code"] \
        and "_gpu_guard(2)" in fk.pushes[6]["code"]
    assert sb.snapshot()["slots"] == {}


def test_stuck_then_ok(tmp):
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"stuck": n == 0, "queue_s": 60, "run_s": 120})
    st = d.run(max_ticks=1000); j = st["jobs"][0]
    assert j["status"] == "done" and len(fk.pushes) == 2 and fk.pushes[1]["meta"]["machine_shape"] == "NvidiaRtxPro6000"
    assert fk.pushes[1]["acc"] == "acc24", "re-push prefers an account this job has not used"
    assert [x["outcome"] for x in ledger(tmp)] == ["stuck", "ok"]


def test_no_gpu_running(tmp):
    """NO_GPU seen while running -> cancel + re-push at once (one attempt); then a GPU session succeeds."""
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"gpu": n != 0, "queue_s": 30, "run_s": 900})
    st = d.run(max_ticks=2000); j = st["jobs"][0]
    assert j["status"] == "done" and len(fk.pushes) == 2, (j, len(fk.pushes))
    L = ledger(tmp); assert L[0]["outcome"] == "infra" and L[0]["reason"].startswith("no_gpu"), L[0]
    assert L[0]["wall_min"] < 3, "re-pushed right away, not after 10 min"
    assert len(fk.cancels) == 1


def test_no_gpu_terminal(tmp):
    """Session too short to be seen running: NO_GPU in the persisted log of an ERROR session (exit 97) -> infra."""
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"gpu": n != 0, "queue_s": 5, "run_s": 5, "end": "error" if n == 0 else "complete",
                                                  "failure": "exit code 97" if n == 0 else ""}, poll_s=60)
    st = d.run(max_ticks=2000)
    assert st["jobs"][0]["status"] == "done" and len(fk.pushes) == 2
    assert ledger(tmp)[0]["reason"].startswith("no_gpu")


def test_code_error(tmp):
    tb = 'Traceback (most recent call last):\n  File "probe.py", line 9, in <module>\nValueError: shapes do not match\n'
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"queue_s": 30, "run_s": 200, "end": "error", "log_extra": tb,
                                                  "failure": "exit code 1"})
    st = d.run(max_ticks=2000); j = st["jobs"][0]
    assert j["status"] == "code_error" and len(fk.pushes) == 1 and "ValueError" in j["error"], j
    assert "ValueError" in open(os.path.join(tmp, "out", "j00", "ERROR.log")).read()
    assert ledger(tmp)[0]["outcome"] == "code_error" and sb.snapshot()["slots"] == {}


def test_infra_error_before_guard(tmp):
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"queue_s": 30, "run_s": 5, "end": "error" if n == 0 else "complete",
                                                  "gpu": True, "failure": "Kernel failed to start" if n == 0 else ""})
    # make the first session's log empty (died before the guard printed)
    orig = fk._logtext
    fk._logtext = lambda x, live: [] if x["sid"] == 1001 else orig(x, live)
    st = d.run(max_ticks=2000)
    assert st["jobs"][0]["status"] == "done" and len(fk.pushes) == 2 and ledger(tmp)[0]["outcome"] == "infra"


def test_slot_limit_pool(tmp):
    """7 jobs on 2 accounts: never more than 2 live GPU sessions per account; all done; slot book empty at the end."""
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"queue_s": 60, "run_s": 600}, jobs=7, replicate=False)
    st = d.run(max_ticks=5000)
    assert all(j["status"] == "done" for j in st["jobs"]), d.summary()
    assert max(fk.max_live.values()) <= 2 and len(fk.pushes) == 7, (fk.max_live, len(fk.pushes))
    assert sb.snapshot()["slots"] == {}
    assert sorted(os.listdir(os.path.join(tmp, "out"))) == [f"j{i:02d}" for i in range(7)]


def test_external_slots_and_gpu_limit(tmp):
    """orchestrate.py l4 sessions occupy slots; a 'Maximum batch GPU session count' push error cools the account down
    and the job goes elsewhere without counting an attempt."""
    orch = os.path.join(tmp, "orch"); os.makedirs(orch)
    json.dump({"sessions": [{"kind": "l4", "status": "running", "acc": "acc21"},
                            {"kind": "l4", "status": "pushed", "acc": "acc21"},
                            {"kind": "cpu", "status": "running", "acc": "acc24"}]}, open(os.path.join(orch, "state_w9x.json"), "w"))
    calls = []

    def scen(a, s, m, n):
        calls.append(a)
        return {"push": "Kernel push error: Maximum batch GPU session count of 2 reached."} if a == "acc24" and n == 0 else {"queue_s": 30, "run_s": 60}
    d, fk, sb, clk = mk(tmp, scen, pool=("acc21", "acc24", "acc25"), orch_dir=orch)
    assert sb.free("acc21") == 0 and sb.free("acc24") == 2
    st = d.run(max_ticks=1000); j = st["jobs"][0]
    assert calls[:2] == ["acc24", "acc25"], calls
    assert j["status"] == "done" and j["winner"].startswith("acc25/") and j["tier_tries"] == 0
    assert sb.snapshot()["cool"].get("acc24", 0) > 0


def test_no_rules_exclusion(tmp):
    """acc27 never gets an L4 push (gemma rules not accepted); a pool of only that account skips L4 -> T4.
    A 'must accept this competition's rules' push error excludes (account, tier) in the shared book."""
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"stuck": True}, pool=("acc27",))
    st = d.run(max_ticks=5000)
    shapes = [p["meta"]["machine_shape"] for p in fk.pushes]
    assert shapes == ["NvidiaRtxPro6000"] * 3 + ["NvidiaTeslaT4"] * 3, shapes
    t2 = os.path.join(tmp, "b"); os.makedirs(t2)
    d2, fk2, sb2, _ = mk(t2, lambda a, s, m, n: {"push": "Kernel push error: You must accept this competition's rules before you'll be able to add it as a datasource: generalist-gaming-agent"} if a == "acc21" else {"queue_s": 30, "run_s": 60})
    st2 = d2.run(max_ticks=1000)
    assert st2["jobs"][0]["winner"].startswith("acc24/") and sb2.no_rules("acc21", "rtx") and not sb2.no_rules("acc21", "t4")
    assert st2["jobs"][0]["tier_tries"] == 0


def test_resume(tmp):
    """Stop the loop mid-run, build a new Dispatcher on the same state file: live sessions re-attached, nothing pushed twice."""
    clk = Clock(); scen = lambda a, s, m, n: {"queue_s": 60, "run_s": 1200}
    d, fk, sb, _ = mk(tmp, scen, jobs=3, clock=clk, replicate=False)
    d.run(max_ticks=20)
    live = [a["ref"] for j in d.st["jobs"] for a in j["attempts"] if a["state"] in G.LIVE]
    assert len(fk.pushes) == 3 and len(live) == 3
    # a crashed run left a stray slot of this owner + the book lost one live entry
    sb.acquire("acc24", "acc24/stray", d.owner, "rtx"); sb.release(live[0])
    d2 = G.Dispatcher(os.path.join(tmp, "state.json"), fk, sb, ["acc21", "acc24"], out_dir=os.path.join(tmp, "out"),
                      tag="t9", clock=clk, sleep=clk.sleep, ledger=os.path.join(tmp, "ledger.jsonl"), threads=False,
                      log=lambda m: None, replicate=False)
    refs = {e["ref"] for L in sb.snapshot()["slots"].values() for e in L}
    assert refs == set(live), (refs, live)
    st = d2.run(max_ticks=5000)
    assert all(j["status"] == "done" for j in st["jobs"]) and len(fk.pushes) == 3, (d2.summary(), len(fk.pushes))
    assert sb.snapshot()["slots"] == {}


def test_resume_pushing(tmp):
    """Crash between 'pushing' saved and the push: the attempt is dropped and re-pushed (kernel unknown to Kaggle)."""
    d, fk, sb, clk = mk(tmp, lambda a, s, m, n: {"queue_s": 30, "run_s": 60})
    j = d.st["jobs"][0]
    j["attempts"].append({"n": 1, "k": 1, "acc": "acc21", "slug": "t9-j00-rtx1", "ref": "acc21/t9-j00-rtx1",
                          "tier": "rtx", "machine": "NvidiaRtxPro6000", "state": "pushing", "t_push": clk(), "replica": False,
                          "next_poll": 0})
    j["need"] = False; j["status"] = "active"; d.save()
    d2 = G.Dispatcher(os.path.join(tmp, "state.json"), fk, sb, ["acc21", "acc24"], out_dir=os.path.join(tmp, "out"),
                      tag="t9", clock=clk, sleep=clk.sleep, ledger=os.path.join(tmp, "ledger.jsonl"), threads=False, log=lambda m: None)
    st = d2.run(max_ticks=1000)
    assert st["jobs"][0]["status"] == "done" and len(fk.pushes) == 1
    # a rate-limited status ('unknown' without 404) must NOT drop a 'pushing' attempt at once (orphan-session guard)
    j = st["jobs"][0]; a = dict(j["attempts"][0], state="pushing", next_poll=0, ref="acc21/t9-j00-rtx9", slug="t9-j00-rtx9")
    j["attempts"].append(a); j["status"] = "active"
    fk.status = lambda acc, slug: ("unknown", "rate limited")
    d2._poll(j, a, clk()); assert a in j["attempts"] and a["pushing_checks"] == 1
    fk.status = lambda acc, slug: ("unknown", "404 Client Error: Not Found")
    d2._poll(j, a, clk()); assert a not in j["attempts"]


def test_straggler(tmp):
    """3 jobs finish in ~5 min, the 4th runs 60 min -> replicated on another account after 2 x median; the replica wins
    and the original is cancelled (D33)."""
    def scen(a, s, m, n):
        if "j03" in s and "rtx1" in s: return {"queue_s": 30, "run_s": 3600}
        return {"queue_s": 30, "run_s": 300}
    d, fk, sb, clk = mk(tmp, scen, pool=("acc21", "acc24", "acc25"), jobs=4)
    st = d.run(max_ticks=5000)
    j3 = st["jobs"][3]
    assert j3["status"] == "done" and j3.get("replicated") and "rtx2" in j3["winner"], j3
    out = [x["outcome"] for x in ledger(tmp) if x["job"] == "j03"]
    assert sorted(out) == ["cancelled_replica", "ok"], out
    assert sb.snapshot()["slots"] == {} and len(fk.cancels) == 1


def test_stage_and_parsers(tmp):
    k = os.path.join(tmp, "k"); os.makedirs(k)
    json.dump({"id": "x/y", "title": "y", "code_file": "main.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": False, "dataset_sources": ["u/data1"], "competition_sources": ["some-comp"],
               "kernel_sources": ["u/k1"]}, open(os.path.join(k, "kernel-metadata.json"), "w"))
    open(os.path.join(k, "main.py"), "w").write('from __future__ import annotations\nimport os, json\nP = json.loads(os.environ["GPU_JOB_PARAMS"])\n')
    dst = G.stage(k, os.path.join(tmp, "s"), "acc1", "t9-j00-l41", G.TIERS[1], "j00", {"a": 1, "b": "x'y\""})
    m = json.load(open(os.path.join(dst, "kernel-metadata.json")))
    assert m["id"] == "acc1/t9-j00-l41" and m["title"] == "t9-j00-l41" and m["machine_shape"] == "NvidiaL4" and m["enable_gpu"]
    assert m["competition_sources"] == ["some-comp", "gemma-4-developer-agent"] and m["dataset_sources"] == ["u/data1"]
    assert m["kernel_sources"] == ["u/k1"] and m["is_private"] is True
    m2 = json.load(open(os.path.join(G.stage(k, os.path.join(tmp, "s0"), "acc1", "z", G.TIERS[0], public=True), "kernel-metadata.json")))
    assert m2["is_private"] is False and m2["competition_sources"] == ["some-comp", "generalist-gaming-agent"]
    code = open(os.path.join(dst, "main.py")).read()
    assert code.startswith("from __future__ import annotations\n") and "_gpu_guard(4)" in code
    py_compile.compile(os.path.join(dst, "main.py"), doraise=True)
    # the staged script, run here (no GPU), must stop at the guard with NO_GPU / exit 97 and write the marker
    r = subprocess.run([sys.executable, "-I", os.path.join(dst, "main.py")], capture_output=True, text=True,
                       env={"GPU_GUARD_DIR": tmp, "PATH": os.environ.get("PATH", "")})
    assert r.returncode == 97 and r.stdout.startswith("NO_GPU"), (r.returncode, r.stdout, r.stderr[-300:])
    assert json.load(open(os.path.join(tmp, "gpu_guard.json")))["ok"] is False
    # params reach the kernel exactly (no GPU check: expect=False stage, fake torch with one CUDA device)
    ft = os.path.join(tmp, "faketorch", "torch"); os.makedirs(ft)
    open(os.path.join(ft, "__init__.py"), "w").write(
        "class cuda:\n  n = int(__import__('os').environ.get('FAKE_NGPU', '1'))\n  is_available = staticmethod(lambda: cuda.n > 0)\n"
        "  device_count = staticmethod(lambda: cuda.n)\n  get_device_name = staticmethod(lambda i: 'Fake GPU %d' % i)\n")
    open(os.path.join(k, "main.py"), "a").write("print('PARAMS', json.dumps(P, sort_keys=True), os.environ['GPU_TIER'])\n")
    dst = G.stage(k, os.path.join(tmp, "s2"), "acc1", "t9-j00-rtx1", G.TIERS[0], "j00", {"a": 1, "b": "x'y\""})
    env = {"GPU_GUARD_DIR": tmp, "PYTHONPATH": os.path.dirname(ft), "PATH": os.environ.get("PATH", "")}
    r = subprocess.run([sys.executable, os.path.join(dst, "main.py")], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and r.stdout.splitlines()[0] == "GPU_OK Fake GPU 0 1", r
    assert 'PARAMS {"a": 1, "b": "x\'y\\""} rtx' in r.stdout, r.stdout
    info = G.parse_log(json.dumps([{"stream_name": "stdout", "data": l + "\n"} for l in r.stdout.splitlines()]))
    assert info["gpu_ok"] and info["gpus"] == 1 and info["gpu_names"] == ["Fake GPU 0"]
    # L4 tier expects 4 GPUs: a VM with 1 GPU is NO_GPU (infra), not success
    dst = G.stage(k, os.path.join(tmp, "s3"), "acc1", "t9-j00-l41", G.TIERS[1], "j00", {})
    r = subprocess.run([sys.executable, os.path.join(dst, "main.py")], capture_output=True, text=True, env=env)
    assert r.returncode == 97 and "expected 4 GPUs, got 1" in r.stdout, r.stdout
    env["FAKE_NGPU"] = "4"
    r = subprocess.run([sys.executable, os.path.join(dst, "main.py")], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and r.stdout.startswith("GPU_OK Fake GPU 0 | Fake GPU 1 | Fake GPU 2 | Fake GPU 3 4"), r.stdout
    # notebooks: guard cell first
    nbk = os.path.join(tmp, "nb"); os.makedirs(nbk)
    json.dump({"id": "x/n", "title": "n", "code_file": "n.ipynb", "language": "python", "kernel_type": "notebook"},
              open(os.path.join(nbk, "kernel-metadata.json"), "w"))
    json.dump({"cells": [{"cell_type": "code", "source": ["print(1)\n"], "metadata": {}, "outputs": [], "execution_count": None}],
               "metadata": {}, "nbformat": 4, "nbformat_minor": 5}, open(os.path.join(nbk, "n.ipynb"), "w"))
    dn = G.stage(nbk, os.path.join(tmp, "s4"), "acc1", "t9-nb-t41", G.TIERS[2], "nb", None)
    nb = json.load(open(os.path.join(dn, "n.ipynb")))
    assert len(nb["cells"]) == 2 and "_gpu_guard(2)" in "".join(nb["cells"][0]["source"]) and nb["cells"][1]["source"] == ["print(1)\n"]
    assert json.load(open(os.path.join(dn, "kernel-metadata.json")))["competition_sources"] == []
    # parsers
    assert G.parse_push("Kernel version 3 successfully pushed.  Please check progress at ...") == ("ok", 3)
    assert G.parse_push("Kernel push error: Maximum batch GPU session count of 2 reached.")[0] == "gpu_limit"
    assert G.parse_push("Kernel push error: You must accept this competition's rules before ...")[0] == "no_rules"
    assert G.parse_push("429 Client Error: Too Many Requests")[0] == "rate"
    assert G.parse_push("Kernel push error: An error occurred while saving the entity changes.")[0] == "transient"
    assert G.parse_push("")[0] == "transient"
    assert G.parse_push("The following are not valid dataset sources and could not be added to the kernel: u/x\n"
                        "Kernel version 1 successfully pushed.")[0] == "config"
    ok = G.parse_log("data: " + json.dumps({"data": "GPU_OK NVIDIA RTX PRO 6000 Blackwell Server Edition 1\n"}) + "\ndata: END_OF_LOG")
    assert ok["gpu_ok"] and ok["gpus"] == 1 and not ok["traceback"]
    warn = G.parse_log(json.dumps([{"data": "GPU_OK A 1\n"}, {"data": "mistune.py:435: SyntaxWarning: invalid escape sequence\n"}]))
    assert G.judge("complete", warn) == ("ok", "") and not warn["traceback"]
    tb = G.parse_log(json.dumps([{"data": "GPU_OK A 1\n"}, {"data": "Traceback (most recent call last):\n  File \"x\", line 1\n"
                                                                     "torch.OutOfMemoryError: CUDA out of memory\n"}]))
    assert G.judge("error", tb, "")[0] == "code" and "OutOfMemoryError" in G.judge("error", tb, "")[1]
    syn = G.parse_log(json.dumps([{"data": '  File "main.py", line 3\n    x = (\n        ^\nSyntaxError: \'(\' was never closed\n'}]))
    assert G.judge("error", syn, "")[0] == "code"
    assert G.judge("error", G.parse_log(""), "Your notebook tried to allocate more memory than is available")[0] == "infra"
    assert G.judge("error", G.parse_log(""), "")[0] == "infra"
    assert G.judge("error", G.parse_log(json.dumps([{"data": "GPU_OK A 1\n"}])), "exit 3")[0] == "code"
    assert G.judge("cancelled", G.parse_log(""), "")[0] == "infra"
    assert G.judge("error", G.parse_log(json.dumps([{"data": "NO_GPU no CUDA device\n"}])), "")[1].startswith("no_gpu")
    assert G.make_slug("W9B1", "caseseq dump/03", "rtx1") == "w9b1-caseseq-dump-03-rtx1" and len(G.make_slug("x" * 80)) <= 50


def _hammer(args):
    path, acc, i = args
    sb = G.SlotBook(path); got = sb.acquire(acc, f"{acc}/k{i}", f"p{i}", "rtx")
    return got


def test_slotbook_concurrency(tmp):
    """24 processes race for 2 slots of one account: exactly 2 win (fcntl lock)."""
    path = os.path.join(tmp, "slots.json")
    with multiprocessing.Pool(8) as p:
        res = p.map(_hammer, [(path, "acc1", i) for i in range(24)])
    assert sum(res) == 2, sum(res)
    sb = G.SlotBook(path)
    assert sb.used("acc1") == 2 and sb.free("acc1") == 0
    for acc, ref in [("acc1", e["ref"]) for e in sb.snapshot()["slots"]["acc1"]]: sb.release(ref)
    assert sb.free("acc1") == 2
    # stale cleanup asks the real status and frees only terminal sessions
    clk = Clock(); sb = G.SlotBook(path, clock=clk)
    sb.acquire("acc1", "acc1/a", "o", "rtx"); sb.acquire("acc1", "acc1/b", "o", "rtx"); clk.t += 1000
    freed = sb.cleanup(lambda acc, slug: {"a": "complete", "b": "running"}[slug])
    assert freed == [("acc1/a", "complete")] and sb.used("acc1") == 1
    clk.t += G.MAX_SESSION_S + 1                                    # > 12.5 h old: cannot be a live GPU session
    assert sb.used("acc1") == 0 and sb.free("acc1") == 2


def test_pools():
    names = [f"a{i:02d}" for i in range(20)]
    with tempfile.TemporaryDirectory() as t:
        tsv = os.path.join(t, "accounts.tsv"); open(tsv, "w").write("".join(f"{n}\tTOKEN_NOT_READ\n" for n in names))
        assert G.pool_accounts("extract", tsv) == names[:10] and G.pool_accounts("compute", tsv) == names[10:]
        assert G.pool_accounts("all", tsv) == names and G.pool_accounts("a03,a05", tsv) == ["a03", "a05"]


if __name__ == "__main__":
    tests = [test_happy, test_stuck_fallback_chain, test_stuck_then_ok, test_no_gpu_running, test_no_gpu_terminal,
             test_code_error, test_infra_error_before_guard, test_slot_limit_pool, test_external_slots_and_gpu_limit,
             test_no_rules_exclusion, test_resume, test_resume_pushing, test_straggler, test_stage_and_parsers,
             test_slotbook_concurrency]
    only = sys.argv[1:]
    for t in tests:
        if only and t.__name__ not in only: continue
        with tempfile.TemporaryDirectory() as tmp:
            t(tmp); print("ok", t.__name__, flush=True)
    if not only: test_pools(); print("ok test_pools")
    print("GPU DISPATCH TESTS PASSED")
