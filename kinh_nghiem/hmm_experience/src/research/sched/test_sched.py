#!/usr/bin/env python3
"""Tests of the multi-account scheduler (no Kaggle calls). Run: python3 research/sched/test_sched.py"""
import os, sys, json, tempfile, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from research.sched.costs import CostModel
from research.sched.plan import plan, naive, registry_jobs, plan_gpu, SESSION, plan_mixed, L4VM
from research.sched import orchestrate as O


def test_costs(cm):
    assert cm.minutes("hmmloc.exp.e07_motionev boreas:8 netvlad 0") > 10 * cm.minutes("hmmloc.exp.e07_motionev qut-sb netvlad 0")
    a, b = cm.minutes("hmmloc.exp.e07_motionev nclt salad 0", 1), cm.minutes("hmmloc.exp.e07_motionev nclt salad 0", 4)
    assert b < 0.5 * a, (a, b)
    assert 8 < cm.mem_gb("hmmloc.exp.e07_motionev boreas:8 netvlad 0") < 13      # R15 was > 13 GB; 30/11 chunked true_speed: measured ~9.4


def test_plan(cm):
    jobs = registry_jobs(("E18", "E37")); p = plan(jobs, cm); nv = naive(jobs, cm)
    cmds = collections.Counter(j["cmd"] for s in p["sessions"] for j in s["jobs"])
    assert sorted(cmds) == sorted(j["cmd"] for j in jobs) and max(cmds.values()) == 1, "every job exactly once"
    use = SESSION["mem_gb"] - SESSION["reserve_gb"]
    for s in p["sessions"]:
        assert s["lanes"] * max(j["ipar"] for j in s["jobs"]) <= SESSION["vcpu"], s
        assert s["est_min"] <= SESSION["max_min"]
        conc = sorted((cm.mem_gb(j["cmd"], j["ipar"]) for j in s["jobs"]), reverse=True)[:s["lanes"]]
        assert sum(conc) <= use + 1e-6, (s["lanes"], conc)
        if s.get("pin"): assert s["account"] == s["pin"]
    per = collections.Counter(s["account"] for s in p["sessions"])
    assert p["makespan_min"] < nv["makespan_min"], (p["makespan_min"], nv["makespan_min"])
    return p, nv


def test_gpu():
    tasks = [{"name": "rc", "t4_min": 120, "datasets": {"robotcar-seasons-v2": 22}},
             {"name": "cmu", "t4_min": 300, "datasets": {"extended-cmu-seasons": 178}},
             {"name": "nord", "t4_min": 200, "datasets": {"nordland-full-47-6gb": 47.6}},
             {"name": "rc-k09", "t4_min": 60, "datasets": {"robotcar-seasons-v2": 22}}]
    g = plan_gpu(tasks)
    names = [n for s in g["sessions"] for n in s["tasks"]]
    assert sorted(names) == sorted(t["name"] for t in tasks)
    for s in g["sessions"]:                     # dataset affinity: both RobotCar tasks in the same session
        if "rc" in s["tasks"]: assert "rc-k09" in s["tasks"]
    assert len({s["account"] for s in g["sessions"]}) == len(g["sessions"])
    return g


def test_orchestrator(p):
    d = tempfile.mkdtemp(); pp = os.path.join(d, "plan.json"); json.dump(p, open(pp, "w"))
    fail = {"hmm-cpu-t-000", "hmm-cpu-t-005"}
    b = O.FakeBackend(scale=0.002, fail=fail, seed=1)
    st = O.run(pp, d, "t", b, tick=0.001, max_ticks=40)                        # interrupted mid-wave ("restart")
    assert any(s["status"] in ("pushed", "running") for s in st["sessions"])
    b2 = O.FakeBackend(scale=0.002, fail=fail, seed=1); b2.t, b2.running, b2.est = b.t, b.running, getattr(b, "est", {})
    st = O.run(pp, d, "t", b2, tick=0.001)                                     # resume from the state file
    assert all(s["status"] == "collected" for s in st["sessions"]), collections.Counter(s["status"] for s in st["sessions"])
    pushes = collections.Counter(slug for (_, slug) in b2.t)
    assert max(pushes.values()) == 1, "nothing pushed twice"
    assert len(b2.t) == len(p["sessions"]) + len(fail), (len(b2.t), len(p["sessions"]))
    for s in st["sessions"]:
        if s["sid"] in (0, 5): assert s["attempts"] == 1 and s["acc"] not in [] and s["slug"].endswith("-r1")
    return st


def test_parsimony_and_deps(p):
    """Small wave: plan must use a PREFIX of the priority list (fewest accounts within 5 % of the best makespan), the
    orchestrator must fill higher-priority accounts first, and sessions with "after" must wait for their dependency."""
    from research.sched.accounts import cpu_priority
    acc = cpu_priority()
    assert acc[:6] == ["acc21", "acc30", "acc26", "acc14", "acc15", "acc11"], acc[:6]
    assert p["accounts_used"] == acc[:len(p["accounts_used"])], "accounts must be a prefix of the priority list"
    small = {"sessions": [{"sources": "x", "lanes": 4, "jobs": [{"cmd": f"m d{i} e", "ipar": 1, "est_min": 5}], "est_min": 8.0}
                          for i in range(7)], "accounts_used": acc[:2]}
    small["sessions"][0]["after"] = ["acc21/hmm-l4-extract-x"]
    d = tempfile.mkdtemp(); pp = os.path.join(d, "plan.json"); json.dump(small, open(pp, "w"))
    b = O.FakeBackend(scale=0.002, seed=2); b.dep_delay = 0.05
    st = O.run(pp, d, "p", b, tick=0.001)
    used = collections.Counter(s["acc"] for s in st["sessions"])
    first5 = [s["acc"] for s in sorted(st["sessions"], key=lambda s: s["t_push"])[:5]]
    assert set(used) <= set(acc[:2]) and first5 == [acc[0]] * 5, (used, first5)   # priority account filled first
    # (<= 5 concurrent per account is asserted inside FakeBackend.push)
    t_dep = st["sessions"][0]["t_push"]; t_first = min(s["t_push"] for s in st["sessions"])
    assert t_dep - t_first >= 0.04, "dependent session pushed before its GPU kernel completed"
    return used


def test_mixed_fill_first(cm):
    """D28/D29 + user rule 01/12: heavy jobs on L4x4 VMs when faster; both pools filled account by account in priority order
    (2 L4 + 5 CPU sessions on account 1 before account 2 gets any)."""
    from research.sched.accounts import cpu_priority
    from research.sched.sources import sources
    acc = cpu_priority()
    cmds = [l.strip() for l in open(os.path.join(os.path.dirname(HERE), "sched", "waves", "jobs_w6a.txt")) if l.strip() and not l.startswith("#")]
    jobs = [{"cmd": c, "sources": sources(c), "pin": None} for c in cmds]
    p = plan_mixed(jobs, cm, accounts=acc)
    got = collections.Counter(j["cmd"] for s in p["sessions"] for j in s["jobs"])
    assert sorted(got) == sorted(cmds) and max(got.values()) == 1, "every job exactly once"
    from research.sched.plan import Infeasible
    base = {"makespan_min": float("inf")}
    try:                     # with the observed W6a costs some E53 jobs exceed one CPU session: CPU-only is infeasible
        base = plan(jobs, cm, accounts=acc, eps=0.0)
        assert p["makespan_min"] <= base["makespan_min"] + 1e-6, (p["makespan_min"], base["makespan_min"])
    except Infeasible:
        assert p["n_l4_sessions"] > 0, "a CPU-infeasible job set must be split onto L4 VMs"
    for s in p["sessions"]:
        if s.get("kind") == "l4":
            assert s["lanes"] <= L4VM["max_lanes"] and all(j["ipar"] == max(L4VM["ipar"], L4VM["vcpu"] // s["lanes"]) for j in s["jobs"])
            assert s["lanes"] * s["jobs"][0]["ipar"] <= L4VM["vcpu"]
    # orchestrator: mixed kinds, fill-first per kind, slot limits per kind (asserted inside FakeBackend.push)
    ses = [dict(kind="l4", sources="x", lanes=1, jobs=[{"cmd": f"m l{i} e", "ipar": 15, "est_min": 5}], est_min=9.0) for i in range(5)] + \
          [dict(kind="cpu", sources="x", lanes=4, jobs=[{"cmd": f"m c{i} e", "ipar": 1, "est_min": 5}], est_min=8.0) for i in range(12)]
    small = {"sessions": ses, "accounts_used": acc}
    d = tempfile.mkdtemp(); pp = os.path.join(d, "plan.json"); json.dump(small, open(pp, "w"))
    b = O.FakeBackend(scale=0.002, seed=3); st = O.run(pp, d, "m", b, tick=0.001)
    assert all(s["status"] == "collected" for s in st["sessions"])
    first = lambda k, n: [s["acc"] for s in sorted([s for s in st["sessions"] if s.get("kind", "cpu") == k], key=lambda s: s["t_push"])[:n]]
    assert first("l4", 4) == [acc[0]] * 2 + [acc[1]] * 2, first("l4", 4)
    assert first("cpu", 10) == [acc[0]] * 5 + [acc[1]] * 5, first("cpu", 10)
    assert all(s["slug"].startswith("hmm-l4cpu-") for s in st["sessions"] if s.get("kind") == "l4")
    return p, base


if __name__ == "__main__":
    cm = CostModel(); test_costs(cm)
    p, nv = test_plan(cm)
    g = test_gpu()
    test_orchestrator(p)
    used = test_parsimony_and_deps(p)
    pm, pb = test_mixed_fill_first(cm)
    print(f"W6a mixed plan: {pm['n_l4_sessions']} L4 + {pm['n_sessions'] - pm['n_l4_sessions']} CPU sessions, makespan {pm['makespan_min']} min "
          f"(CPU only {pb['makespan_min']} min) | L4 jobs {[c[18:] for c in pm['l4_jobs']]}")
    print(f"accounts used by the E18+E37 plan: {p['accounts_used']} | small wave fill order {dict(used)}")
    print(f"SCHED TESTS PASSED | E18+E37 re-run: plan {p['n_sessions']} sessions {p['makespan_min']} min vs old dispatcher "
          f"{nv['n_sessions']} sessions {nv['makespan_min']} min | GPU plan {[(s['tasks'], s['account'], s['wall_min']) for s in g['sessions']]}")
