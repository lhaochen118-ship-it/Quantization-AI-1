"""Z02 TC-Z02-03: parse every historical/current job graph, check acyclicity, missing parents,
duplicate ids, view consistency; emit reconciled_dag.json. Read-only on the snapshot.
Usage: python -I dag_audit.py <snapshot_dir> <z00_dir> <out_json>
"""
import csv, hashlib, json, re, sys, time
from collections import defaultdict, deque
from pathlib import Path

SNAP = Path(sys.argv[1]); Z00 = Path(sys.argv[2]); OUT = Path(sys.argv[3])
V31 = SNAP / "Quantization_Triple_Research_Handoff_V3.1_CriticalFirst"
V02 = SNAP / "Quantization_AI_Agent_Execution_Plan_V0.2_Package"
inputs = {}


def sha(p):
    h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs[str(Path(p).relative_to(SNAP)) if str(p).startswith(str(SNAP)) else str(p)] = h
    return h


def read_csv(p):
    sha(p)
    with open(p, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def split_deps(s, sep=";"):
    s = (s or "").strip()
    if not s or s.lower() == "none":
        return []
    return [x.strip() for x in s.split(sep) if x.strip()]


def analyse(rows, idkey="id", depkey="prerequisites", sep=";", wavekey="wave", universe=None):
    ids = [r[idkey] for r in rows]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    nodes = {r[idkey]: r for r in rows}
    edges, missing, external = [], [], []
    for r in rows:
        for d in split_deps(r[depkey], sep):
            if d in nodes:
                edges.append((d, r[idkey]))
            elif universe is not None and d in universe:
                external.append({"child": r[idkey], "parent": d, "resolved_in": "full graph"})
            else:
                missing.append({"child": r[idkey], "parent": d})
    indeg = defaultdict(int); ch = defaultdict(list)
    for a, b in edges:
        indeg[b] += 1; ch[a].append(b)
    q = deque([n for n in nodes if indeg[n] == 0]); order = []; depth = {n: 0 for n in nodes}
    while q:
        n = q.popleft(); order.append(n)
        for c in ch[n]:
            depth[c] = max(depth[c], depth[n] + 1); indeg[c] -= 1
            if indeg[c] == 0:
                q.append(c)
    cyc = sorted(set(nodes) - set(order))
    parents = {n for e in edges for n in [e[0]]}
    same_wave = back_wave = 0
    if wavekey:
        for a, b in edges:
            wa, wb = int(nodes[a][wavekey]), int(nodes[b][wavekey])
            same_wave += wa == wb; back_wave += wa > wb
    return {"node_count": len(nodes), "edge_count": len(edges), "duplicate_ids": dup,
            "missing_parents": missing, "external_parents_resolved_elsewhere": external,
            "acyclic": not cyc, "nodes_in_cycles": cyc,
            "roots": [n for n in nodes if not split_deps(nodes[n][depkey], sep)],
            "sinks": sorted(set(nodes) - parents), "longest_path_edges": max(depth.values()) if depth else 0,
            "same_wave_edges": same_wave, "backward_wave_edges": back_wave,
            "topological_order": order}


checks = []


def check(cid, desc, ok, detail=None):
    checks.append({"id": cid, "desc": desc, "passed": bool(ok), "detail": detail})


# ---------------- V3.1
tracks = {"CDQ": "01_CDQ", "AKV": "02_AKV", "REQ": "03_REQ"}
allrows = read_csv(V31 / "job_graph_all.csv")
pall = read_csv(V31 / "PRIORITY_ALL.csv")
state = json.loads((V31 / "state_template.json").read_text()); sha(V31 / "state_template.json")
universe = {r["id"] for r in allrows}
v31 = {"graphs": {}, "views": {}}
for t, folder in tracks.items():
    rows = read_csv(V31 / folder / "job_graph.csv")
    a = analyse(rows)
    sub = [r for r in allrows if r["track"] == t]
    check(f"V31-{t}-ALLEQ", f"{t}/job_graph.csv rows identical to job_graph_all.csv track={t}", rows == sub)
    fams = sorted({re.match(r"([A-Z]+\d+)", r["id"]).group(1) for r in rows if re.match(r"[EKR]\d+", r["id"])})
    a["experiment_families"] = fams; a["experiment_family_count"] = len(fams)
    a["wave_counts"] = {w: sum(r["wave"] == w for r in rows) for w in sorted({r["wave"] for r in rows})}
    a["kind_counts"] = {k: sum(r["kind"] == k for r in rows) for k in sorted({r["kind"] for r in rows})}
    st = state["tracks"][t]
    check(f"V31-{t}-STATE", f"state_template node set == {t} graph node set and all PENDING",
          set(st) == {r["id"] for r in rows} and all(v["status"] == "PENDING" and v["evidence_ref"] is None for v in st.values()),
          {"state_only": sorted(set(st) - {r['id'] for r in rows}), "graph_only": sorted({r['id'] for r in rows} - set(st))})
    pw = read_csv(V31 / folder / "PRIORITY_WAVE1.csv")
    pt = {r["id"]: r for r in pall if r["track"] == t}
    check(f"V31-{t}-PW1", f"{folder}/PRIORITY_WAVE1.csv == wave-1 subset of PRIORITY_ALL.csv",
          pw == [r for r in pall if r["track"] == t and r["wave"] == "1"])
    a["priority_wave1_view"] = analyse(pw)
    prow = {r["id"]: r for r in pall if r["track"] == t}
    a["nodes"] = [{"id": r["id"], "wave": int(r["wave"]), "kind": r["kind"], "scope": r["scope"],
                   "prerequisites": split_deps(r["prerequisites"]), "release_criteria": r["release_criteria"],
                   "job": r["job"], "priority_type": int(prow[r["id"]]["priority_type"]),
                   "dispatch_stage": prow[r["id"]]["dispatch_stage"],
                   "additional_dispatch_pass": split_deps(prow[r["id"]]["additional_dispatch_pass"]),
                   "state_template_status": st[r["id"]]["status"]} for r in rows]
    v31["graphs"][t] = a
# PRIORITY_ALL base columns equal graph
base_cols = ["track", "id", "wave", "prerequisites", "kind", "scope", "release_criteria", "job"]
check("V31-PALL-BASE", "PRIORITY_ALL.csv base columns identical to job_graph_all.csv",
      [{k: r[k] for k in base_cols} for r in pall] == allrows)
merged = [dict(r, prerequisites=";".join(dict.fromkeys(split_deps(r["prerequisites"]) + split_deps(r["additional_dispatch_pass"])))) for r in pall]
v31["merged_scientific_plus_dispatch_graph"] = {k: v for k, v in analyse(merged).items() if k != "topological_order"}
v31["job_graph_all"] = {k: v for k, v in analyse(allrows).items() if k != "topological_order"}
cross = [(d, r["id"]) for r in allrows for d in split_deps(r["prerequisites"])
         if next(x for x in allrows if x["id"] == d)["track"] != r["track"]]
check("V31-NOCROSS", "no cross-track dependency edges in job_graph_all.csv", not cross, cross)
n1 = sum(r["priority_type"] == "1" for r in pall)
w1 = sum(r["wave"] == "1" for r in pall); w2 = sum(r["wave"] == "2" for r in pall)
t2w1 = sum(r["priority_type"] == "2" and r["wave"] == "1" for r in pall)
check("V31-COUNTS", "README/PRIORITY_POLICY counts: 148 nodes, 45/50/53, 69 families, 21 Type-1 (7/track), 36 Type-2 wave-1, 91 wave-2",
      len(allrows) == 148 and [v31["graphs"][t]["node_count"] for t in tracks] == [45, 50, 53]
      and sum(v31["graphs"][t]["experiment_family_count"] for t in tracks) == 69 and n1 == 21 and t2w1 == 36 and w2 == 91,
      {"nodes": len(allrows), "per_track": [v31["graphs"][t]["node_count"] for t in tracks],
       "families": [v31["graphs"][t]["experiment_family_count"] for t in tracks], "type1": n1, "type2_wave1": t2w1,
       "wave1": w1, "wave2": w2})
# REQ wave views
req = {r["id"]: r for r in allrows if r["track"] == "REQ"}
d1 = read_csv(V31 / "03_REQ" / "DOT_1_JOBS.csv"); d2 = read_csv(V31 / "03_REQ" / "DOT_2_JOBS.csv")
gd = read_csv(V31 / "03_REQ" / "GATE_DOT_1_TO_DOT_2.csv")
check("V31-REQ-DOTS", "DOT_1 ∪ DOT_2 == REQ job_graph (disjoint, rows identical)",
      sorted([r["id"] for r in d1 + d2]) == sorted(req) and all(r == req[r["id"]] for r in d1 + d2)
      and all(r["wave"] == "1" for r in d1) and all(r["wave"] == "2" for r in d2))
expected = sorted((p, r["id"]) for r in d2 for p in split_deps(r["prerequisites"]) if req[p]["wave"] == "1")
got = sorted((r["wave1_job_or_gate"], r["direct_wave2_job"]) for r in gd)
check("V31-REQ-GATEVIEW", "GATE_DOT_1_TO_DOT_2 lists exactly the direct wave1->wave2 edges with full prerequisites",
      expected == got and all(r["all_prerequisites"] == req[r["direct_wave2_job"]]["prerequisites"] for r in gd),
      {"missing": sorted(set(expected) - set(got)), "extra": sorted(set(got) - set(expected))})
v31["views"]["REQ_DOT_1"] = {k: v for k, v in analyse(d1, universe=universe).items() if k != "topological_order"}
v31["views"]["REQ_DOT_2"] = {k: v for k, v in analyse(d2, universe=universe).items() if k != "topological_order"}
v31["views"]["REQ_GATE_DOT_1_TO_DOT_2"] = {"edges": len(gd), "matches_graph": expected == got}

# ---------------- V0.2
m = read_csv(V02 / "RESEARCH_JOB_MATRIX_V0.2.csv")
tc = read_csv(V02 / "RESEARCH_TEST_CASES_V0.2.csv")
a02 = analyse(m, idkey="job_id", depkey="dependencies", sep=",")
check("V02-ACYCLIC", "V0.2 job matrix acyclic, no missing parents, no duplicate ids",
      a02["acyclic"] and not a02["missing_parents"] and not a02["duplicate_ids"])
check("V02-SAMEWAVE", "V0.2 has zero same-wave and zero backward-wave dependencies (70% rule satisfied by construction)",
      a02["same_wave_edges"] == 0 and a02["backward_wave_edges"] == 0)
wc = {w: sum(r["wave"] == w for r in m) for w in "0123"}
check("V02-COUNTS", "24 jobs (5/7/6/6) and 109 test cases; per-job test_case_count matches test-case CSV",
      len(m) == 24 and [wc[w] for w in "0123"] == [5, 7, 6, 6] and len(tc) == 109
      and all(int(r["test_case_count"]) == sum(t["job_id"] == r["job_id"] for t in tc) for r in m),
      {"jobs": len(m), "wave_counts": wc, "test_cases": len(tc)})
code = {r["job_id"]: r["job_code"] for r in m}
z00_gate = json.loads((Z00 / "gate_evidence.json").read_text()); sha(Z00 / "gate_evidence.json")
status = {"Z00": f"{z00_gate['status']} (runs/Z00/20261212T142037Z/gate_evidence.json)",
          "Z02": "THIS RUN (see runs/Z02 gate)", "L01": "PARALLEL RUN (see runs/L01 gate)"}
v02nodes = [{"job_id": r["job_id"], "code": r["job_code"], "wave": int(r["wave"]), "track": r["track"],
             "dependencies": split_deps(r["dependencies"], ","), "dependency_codes": [code[d] for d in split_deps(r["dependencies"], ",")],
             "gate": r["gate"], "estimated_gpu_hours_plan_estimate": r["estimated_gpu_hours"],
             "test_cases": [t["test_case_id"] for t in tc if t["job_id"] == r["job_id"]],
             "observed_status": status.get(r["job_code"], "NOT_RUN (no run directory / gate evidence)")} for r in m]
# PDF dependency table vs CSV (text extracted with pdftotext -layout, passed as optional 4th arg)
if len(sys.argv) > 4:
    txt = Path(sys.argv[4]).read_text()
    pdfdeps = {}
    for mm in re.finditer(r"^\s*(W\d-\d\d) ([A-Z]\d\d)\s+(\d)\s+(None|[W\d\-, ]+?)\s{2,}0%", txt, re.M):
        pdfdeps[mm.group(1)] = split_deps(mm.group(4), ",")
    check("V02-PDF-CSV", "V0.2 PDF §3 dependency table == RESEARCH_JOB_MATRIX_V0.2.csv dependencies",
          len(pdfdeps) == 24 and all(pdfdeps[n["job_id"]] == n["dependencies"] for n in v02nodes),
          {"parsed_rows": len(pdfdeps)})

out = {"job_id": "Z02", "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "inputs_sha256": inputs, "consistency_checks": checks,
       "v3_1": v31, "v0_2": {"analysis": a02, "nodes": v02nodes}}
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
for c in checks:
    print(("OK  " if c["passed"] else "FAIL"), c["id"], c["desc"], "" if c["passed"] else c["detail"])
