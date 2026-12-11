#!/usr/bin/env python3
"""Planner: turn a list of CPU jobs into Kaggle CPU sessions and a predicted makespan across accounts, and plan GPU
sessions across the GPU accounts (research/reports/CHIEN_LUOC_CHIA_VIEC.md). Pure functions + CLI; results of the jobs
are NOT affected (only placement / parallelism; intra-job parallelism is exact, hmmloc/exp/par.py).
CLI:  plan.py <jobs.txt|registry:E18,E37> <out_plan.json> [--accounts a,b,...] [--slots 5] [--eps 0.05] [--l4]
      --l4: mixed plan (D28/D29): the longest jobs go to L4x4 VM sessions when that shortens the wave; fill-first."""
import os, sys, json, math, collections, heapq

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from research.sched.costs import CostModel, parse

from research.sched.accounts import cpu_priority, GPU_ACCOUNTS
T4_ONLY = {"acc29", "acc16"}   # = gpu_dispatch / orchestrate T4_ONLY
L4VM = {"vcpu": 48, "mem_gb": 189.0, "reserve_gb": 12.0, "ipar": 15, "max_lanes": 3, "overhead_min": 6.0, "slots": 2,
        "mem_calib": 0.65}    # L4x4 VM (measured 01/12: 48 vCPU, 189 GB); overhead = queue + boot + mount (W6a: ~2-6 min);
                              # mem_calib: measured peak / cost-model memory on Kaggle (nord u1 0.62, W6a) -> lanes guard
CPU_ACCOUNTS = cpu_priority()          # D16: every granted account, user priority order (acc21, acc30, ...)
EPS = 0.05                             # parsimony: fewest accounts / sessions whose makespan is within 5 % of the best
SESSION = {"vcpu": 4, "mem_gb": 30.0, "reserve_gb": 4.0, "max_min": 11 * 60, "overhead_min": 3.0, "push_s": 8.0}
LONG_MIN = 20.0                                   # jobs at least this long (serial) are candidates for a solo session
TARGETS = [5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360]


def annotate(jobs, cm):
    out = []
    for j in jobs:
        j = dict(j); j["t1"] = cm.minutes(j["cmd"], 1); j["m1"] = cm.mem_gb(j["cmd"], 1); out.append(j)
    return out


def best_ipar(j, cm, S=SESSION):
    use = S["mem_gb"] - S["reserve_gb"]
    for ip in (4, 2, 1):
        if ip <= S["vcpu"] and cm.mem_gb(j["cmd"], ip) <= use: return ip
    return 1


def lanes_for(j, S=SESSION):
    use = S["mem_gb"] - S["reserve_gb"]
    return max(1, min(S["vcpu"], int(use // max(j["m1"], 0.1))))


def lpt_lanes(durs, lanes):
    h = [0.0] * lanes
    for d in sorted(durs, reverse=True):
        heapq.heapreplace(h, h[0] + d)
    return max(h) if durs else 0.0


def pack(jobs, cm, target, solo=True, S=SESSION):
    """jobs -> sessions. Long jobs (>= LONG_MIN) get a solo session with exact intra-job parallelism (ipar) when `solo`;
    the rest are grouped by (data sources, lanes) and packed longest-first into sessions whose lane-makespan <= target."""
    sessions = []; buckets = collections.defaultdict(list)
    for j in jobs:
        if solo and j["t1"] >= LONG_MIN:
            ip = best_ipar(j, cm, S)
            sessions.append({"sources": j["sources"], "pin": j.get("pin"), "lanes": 1,
                             "jobs": [dict(cmd=j["cmd"], ipar=ip, est_min=round(cm.minutes(j["cmd"], ip), 2))]})
        else:
            buckets[(j["sources"], lanes_for(j, S), j.get("pin"))].append(j)
    for (src, ln, pin), js in buckets.items():
        js = sorted(js, key=lambda x: -x["t1"]); cur = []
        for j in js:
            if cur and lpt_lanes([x["t1"] for x in cur] + [j["t1"]], ln) > max(target, j["t1"]):
                sessions.append({"sources": src, "pin": pin, "lanes": ln, "jobs": [dict(cmd=x["cmd"], ipar=1, est_min=round(x["t1"], 2)) for x in cur]}); cur = []
            cur.append(j)
        if cur:
            sessions.append({"sources": src, "pin": pin, "lanes": ln, "jobs": [dict(cmd=x["cmd"], ipar=1, est_min=round(x["t1"], 2)) for x in cur]})
    for s in sessions:
        s["est_min"] = round(S["overhead_min"] + lpt_lanes([j["est_min"] for j in s["jobs"]], s["lanes"]), 2)
    return sorted(sessions, key=lambda s: -s["est_min"])          # LPT: longest sessions are pushed first


def simulate(sessions, accounts, slots=5, S=SESSION, all_at_once=False):
    """Event simulation of the orchestrator: pushes are sequential (push_s each); a session starts when pushed into a
    free slot of the account with the most free slots; returns (makespan_min, assignment). all_at_once=True models the
    old dispatcher (everything pushed at t=0 round-robin; each account runs <= `slots` FIFO)."""
    if all_at_once:
        per = collections.defaultdict(list)
        for i, s in enumerate(sessions): per[accounts[i % len(accounts)]].append(s)
        mk = 0.0
        for a, ss in per.items():
            h = [0.0] * slots
            for s in ss: t = heapq.heappop(h) + s["est_min"]; heapq.heappush(h, t); mk = max(mk, t)
        return mk, None
    pins = {s.get("pin") for s in sessions if s.get("pin")}
    free = {a: [0.0] * slots for a in list(accounts) + [p for p in pins if p not in accounts]}; tpush = 0.0; mk = 0.0; asg = []
    for s in sessions:
        cand = [s["pin"]] if s.get("pin") else accounts            # data only mountable by its owner -> that account
        owners = {q.get("pin") for q in sessions[sessions.index(s) + 1:] if q.get("pin")}   # still-pending pinned work
        a = min(cand, key=lambda x: (min(free[x]), x in owners and not s.get("pin"), cand.index(x)))
        # earliest free slot; ties -> leave owners of pending pinned work free, then user priority
        t_slot = min(free[a]); tpush = max(tpush + S["push_s"] / 60.0, t_slot)
        free[a].remove(t_slot); end = tpush + s["est_min"]; free[a].append(end); mk = max(mk, end); asg.append((a, tpush, end))
    return mk, asg


LOCAL_MAX_MIN = 2.0                 # a Kaggle session costs ~3 min of start-up: shorter jobs run here if their data is here


def local_ok(job, fb=None):
    """True if every feature-bank folder the job needs exists locally (HMMLOC_FB) -> run it in this container."""
    fb = fb or os.environ.get("HMMLOC_FB", "")
    if not fb or not os.path.isdir(fb) or not job.get("sources"): return False
    names = []
    for src in job["sources"].split(","):
        names += src.split("=")[1].split("+") if src.startswith("ds:") else [src.split("/")[1]]
    return all(os.path.isdir(os.path.join(fb, n)) for n in names)


class Infeasible(ValueError):
    """No packing of the jobs into CPU sessions respects the session time limit."""


def plan(jobs, cm=None, accounts=CPU_ACCOUNTS, slots=5, S=SESSION, fb=None, eps=EPS):
    """Parsimonious plan: among all (solo, target, #accounts = prefix of the priority list) the makespan floor is found;
    then the FEWEST accounts, then the FEWEST sessions whose makespan <= (1 + eps) x floor are chosen."""
    cm = cm or CostModel(); jobs = annotate(jobs, cm)
    local = [j for j in jobs if j["t1"] <= LOCAL_MAX_MIN and local_ok(j, fb)]
    jobs = [j for j in jobs if j not in local]
    cands = []
    packs = [(solo, T, pack(jobs, cm, T, solo=solo, S=S)) for solo in (True, False) for T in TARGETS]
    packs = [p for p in packs if not any(s["est_min"] > S["max_min"] for s in p[2])]
    for k in range(1, len(accounts) + 1):
        for solo, T, ss in packs:
            mk, asg = simulate(ss, accounts[:k], slots, S)
            cands.append((k, len(ss), mk, ss, asg, T, solo))
    if not cands:   # every packing has a session above S["max_min"]: no CPU-only plan exists (plan_mixed then tries L4)
        raise Infeasible(f"no CPU-session packing fits max_min={S['max_min']} for {len(jobs)} jobs")
    floor = min(c[2] for c in cands)
    k, ns, mk, ss, asg, T, solo = min((c for c in cands if c[2] <= (1 + eps) * floor), key=lambda c: (c[0], c[1], c[2]))
    mk = round(mk, 1)
    for s, (a, t0, t1) in zip(ss, asg): s.update(account=a, pred_start_min=round(t0, 1), pred_end_min=round(t1, 1))
    return {"makespan_min": mk, "sessions": ss, "target_min": T, "solo_long_jobs": solo, "n_sessions": ns,
            "local_jobs": [j["cmd"] for j in local], "local_core_min": round(sum(j["t1"] for j in local), 1),
            "core_min_total": round(sum(j["t1"] for j in jobs), 1), "accounts_used": accounts[:k],
            "makespan_floor_min": round(floor, 1), "slots": k * slots}


def pack_l4(jobs, cm, V=L4VM):
    """Heavy jobs -> L4x4 VM sessions: up to max_lanes jobs per VM at ipar 15 (threads 1), memory-guarded, LPT."""
    use = V["mem_gb"] - V["reserve_gb"]; ses = []
    for j in sorted(jobs, key=lambda j: -cm.minutes(j["cmd"], V["ipar"])):
        m = cm.mem_gb(j["cmd"], V["ipar"]) * V["mem_calib"]; t = cm.minutes(j["cmd"], V["ipar"])
        fit = [x for x in ses if x["lanes"] < V["max_lanes"] and x["mem"] + m <= use and x["sources"] == j["sources"]]
        if not fit: fit = [x for x in ses if x["lanes"] < V["max_lanes"] and x["mem"] + m <= use]
        if fit:
            x = min(fit, key=lambda x: x["work"]); x["jobs"].append(dict(cmd=j["cmd"], ipar=V["ipar"], est_min=round(t, 2)))
            x["lanes"] += 1; x["mem"] += m; x["work"] = max(x["work"], t)
            x["sources"] = ",".join(dict.fromkeys(x["sources"].split(",") + j["sources"].split(",")))
        else:
            ses.append({"kind": "l4", "sources": j["sources"], "pin": None, "lanes": 1, "mem": m, "work": t,
                        "jobs": [dict(cmd=j["cmd"], ipar=V["ipar"], est_min=round(t, 2))]})
    for x in ses:                                   # give every lane its share of the 48 vCPU (1 lane -> ipar 48; exact parallelism)
        ip = max(V["ipar"], V["vcpu"] // x["lanes"])
        for j in x["jobs"]: j["ipar"] = ip; j["est_min"] = round(cm.minutes(j["cmd"], ip), 2)
        x["est_min"] = round(V["overhead_min"] + max(j["est_min"] for j in x["jobs"]), 2); x["mem"] = round(x["mem"], 1); x.pop("work")
    return sorted(ses, key=lambda x: -x["est_min"])


def simulate_fill_first(sessions, accounts, slots):
    """Fill-first (user rule 01/12): a session starts on the FIRST account in priority order with a free slot of its kind;
    sessions in LPT order. Returns (makespan, [(account, start, end)])."""
    free = {a: [0.0] * slots for a in accounts}; mk = 0.0; asg = []
    for s in sessions:
        t0 = min(min(v) for v in free.values()); a = next(a for a in accounts if min(free[a]) <= t0)
        free[a].remove(min(free[a])); end = t0 + s["est_min"]; free[a].append(end); mk = max(mk, end); asg.append((a, t0, end))
    return mk, asg


def plan_mixed(jobs, cm=None, accounts=CPU_ACCOUNTS, l4_accounts=None, eps=0.0, V=L4VM):
    """D28/D29: CPU sessions (5 per account) + L4x4 VM sessions (2 per account). For k = 0, 1, 2, ... the k longest jobs
    (by their best CPU-session time) move to L4 VMs; the plan with the smallest predicted makespan wins (ties: fewer L4
    sessions). Both pools are filled account by account in priority order."""
    cm = cm or CostModel(); l4_accounts = l4_accounts or accounts
    l4_accounts = [a for a in l4_accounts if a not in T4_ONLY | {"acc27"}]   # T4-only (user, D48); acc27: L4 rules not accepted
    ann = annotate(jobs, cm)
    cpu_t = {j["cmd"]: cm.minutes(j["cmd"], best_ipar(j, cm)) for j in ann}
    order = sorted(ann, key=lambda j: -cpu_t[j["cmd"]]); best = None
    for k in range(0, min(len(order), V["max_lanes"] * V["slots"] * len(l4_accounts)) + 1):
        heavy = order[:k]
        if k and cpu_t[heavy[-1]["cmd"]] < 15: break                                   # short jobs never benefit
        rest = [{x: j[x] for x in ("cmd", "sources", "pin")} for j in order[k:]]
        try:
            p = plan(rest, cm, accounts=accounts, eps=eps) if rest else {"makespan_min": 0.0, "sessions": [], "accounts_used": [],
                                                                        "core_min_total": 0.0, "local_jobs": [], "target_min": None, "solo_long_jobs": None}
        except Infeasible:
            continue                                    # some job of `rest` cannot run within one CPU session: move more to L4
        for ml in range(1, V["max_lanes"] + 1):     # 05/12: fewer lanes per VM = more vCPU per job when L4 slots are free
            l4 = pack_l4(heavy, cm, dict(V, max_lanes=ml)); l4mk, l4asg = simulate_fill_first(l4, l4_accounts, V["slots"]) if l4 else (0.0, [])
            mk = max(p["makespan_min"], l4mk)
            if best is None or mk < best[0] - 1e-9 or (abs(mk - best[0]) < 1e-9 and len(l4) < len(best[2])):
                best = (mk, p, l4, l4asg, k)
            if not l4: break
    if best is None: raise Infeasible("no CPU / L4 split fits the session limits")
    mk, p, l4, l4asg, k = best
    for s, (a, t0, t1) in zip(l4, l4asg): s.update(account=a, pred_start_min=round(t0, 1), pred_end_min=round(t1, 1))
    p = dict(p); p["sessions"] = l4 + p["sessions"]; p["makespan_min"] = round(mk, 1); p["n_l4_sessions"] = len(l4)
    p["l4_jobs"] = [j["cmd"] for s in l4 for j in s["jobs"]]; p["n_sessions"] = len(p["sessions"])
    p["accounts_used"] = list(accounts)          # the orchestrator fills every account in priority order (D29)
    return p


def naive(jobs, cm=None, accounts=CPU_ACCOUNTS, slots=5, S=SESSION):
    """The pre-29/11 dispatcher (research/dispatch_e18_wave.py): 2 jobs per kernel (1 if heavy), lanes = #jobs, no
    intra-job parallelism, registry order, round-robin accounts, all pushed at once."""
    cm = cm or CostModel(); jobs = annotate(jobs, cm); groups = collections.defaultdict(list)
    for j in jobs:
        heavy = j["cmd"].split()[1].startswith("boreas") or ("seqvlad" in j["cmd"] and "msls" in j["cmd"])
        groups[(j["sources"], heavy)].append(j)
    ss = []
    for (src, heavy), js in groups.items():
        step = 1 if heavy else 2
        for i in range(0, len(js), step):
            part = js[i:i + step]
            ss.append({"est_min": S["overhead_min"] + max(x["t1"] for x in part) * (1.0 if len(part) == 1 else 1.0)})
    mk, _ = simulate(ss, accounts, slots, S, all_at_once=True)
    return {"makespan_min": round(mk, 1), "n_sessions": len(ss)}


# ---------------------------------------------------------------- GPU sessions across the 5 GPU accounts
GPU = {"speed_vs_t4": 10.0, "boot_min": 4.0, "mount_min_per_gb": 0.08, "gpu_h_tolerance": 1.25}
# speed: k09 10.3x / k11 14.4x one T4 [V]; mount: ~17 min for ~200 GB on k09 [V] -> 0.08 min/GB; boot ~4 min [V]


def plan_gpu(tasks, accounts=GPU_ACCOUNTS, quota_left_h=None, G=GPU):
    """tasks: [{"name", "t4_min", "datasets": {"slug": GB, ...}}]. Groups tasks that share datasets (mount once), then
    chooses the number of parallel L4x4 sessions S (<= #accounts) that minimises wall among the splits whose total GPU-hours
    stay within gpu_h_tolerance x the cheapest split (start-up is paid once per session), and assigns sessions to the
    accounts with the most remaining quota."""
    parent = {}
    def f(x):
        while parent.setdefault(x, x) != x: x = parent[x]
        return x
    for t in tasks:
        ds = list(t["datasets"]) or [t["name"]]
        for d in ds[1:]: parent[f(d)] = f(ds[0])
    groups = collections.defaultdict(list)
    for t in tasks: groups[f((list(t["datasets"]) or [t["name"]])[0])].append(t)
    groups = sorted(groups.values(), key=lambda g: -sum(t["t4_min"] for t in g))
    cands = []
    for S in range(1, len(accounts) + 1):
        bins = [[] for _ in range(S)]
        for g in groups:                                           # LPT over groups (dataset affinity kept)
            min(bins, key=lambda b: sum(t["t4_min"] for t in b)).extend(g)
        out = []
        for b in bins:
            if not b: continue
            gb = sum({d: v for t in b for d, v in t["datasets"].items()}.values())
            start = G["boot_min"] + G["mount_min_per_gb"] * gb; work = sum(t["t4_min"] for t in b) / G["speed_vs_t4"]
            out.append({"tasks": [t["name"] for t in b], "mount_gb": gb, "start_min": round(start, 1), "work_min": round(work, 1),
                        "wall_min": round(start + work * 1.3, 1)})
        wall = max(o["wall_min"] for o in out); gpuh = sum(4 * o["wall_min"] / 60 for o in out)
        cands.append((wall, gpuh, out))
    cheapest = min(c[1] for c in cands)
    wall, gpuh, out = min((c for c in cands if c[1] <= G["gpu_h_tolerance"] * cheapest), key=lambda c: (c[0], c[1]))
    q = dict(quota_left_h or {a: 30.0 for a in accounts})
    for o in sorted(out, key=lambda o: -o["wall_min"]):
        a = max(q, key=q.get); o["account"] = a; o["gpu_h"] = round(4 * o["wall_min"] / 60, 2); q[a] -= o["gpu_h"]
        o["quota_ok"] = q[a] >= 0
    return {"wall_min": wall, "gpu_hours": round(gpuh, 2), "sessions": out}


def registry_jobs(tags=("E18", "E37")):
    """Every current (latest ok) cell of the given experiments as a re-run job list (realistic workload)."""
    ROOT = os.path.dirname(os.path.dirname(HERE)); cells = collections.OrderedDict()
    mod = {"E18": "hmmloc.exp.e07_motionev", "E37": "hmmloc.exp.e21_offline"}
    for l in open(os.path.join(ROOT, "research", "registry", "runs.jsonl")):
        r = json.loads(l); tag = r["run_id"].split("_")[1]
        if tag in tags and r.get("status") == "ok":
            seed = "" if tag == "E37" else f" {r.get('seed', 0)}"
            cells[(tag, r["dataset"], r["descriptor"], seed)] = f"{mod[tag]} {r['dataset']} {r['descriptor']}{seed}"
    from research.sched.sources import sources, pinned_account
    return [{"cmd": c, "sources": sources(c), "pin": pinned_account(c)} for c in cells.values()]


if __name__ == "__main__":
    import research.sched.sources as srcmod
    a = sys.argv[1:]
    jobs = registry_jobs(tuple(a[0].split(":")[1].split(","))) if a[0].startswith("registry:") else \
        [{"cmd": l.strip(), "sources": srcmod.sources(l.strip()), "pin": srcmod.pinned_account(l.strip())}
         for l in open(a[0]) if l.strip() and not l.startswith("#")]
    acc = a[a.index("--accounts") + 1].split(",") if "--accounts" in a else CPU_ACCOUNTS
    sl = int(a[a.index("--slots") + 1]) if "--slots" in a else 5
    ep_ = float(a[a.index("--eps") + 1]) if "--eps" in a else EPS          # D25 (01/12): --eps 0 = smallest makespan
    p = plan_mixed(jobs, accounts=acc, eps=ep_) if "--l4" in a else plan(jobs, accounts=acc, slots=sl, eps=ep_)
    nv = naive(jobs, accounts=acc, slots=sl)
    p["naive_makespan_min"] = nv["makespan_min"]; p["naive_sessions"] = nv["n_sessions"]
    json.dump(p, open(a[1], "w"), indent=1)
    print(f"{len(jobs)} jobs, {p['core_min_total']} core-min | plan: {p['n_sessions']} sessions, makespan {p['makespan_min']} min "
          f"(target {p['target_min']}, solo={p['solo_long_jobs']}) | old dispatcher: {nv['n_sessions']} sessions, {nv['makespan_min']} min")
