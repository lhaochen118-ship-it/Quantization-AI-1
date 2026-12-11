#!/usr/bin/env python3
"""Import the rows that the orchestrator merged into a wave WORKTREE registry into the MAIN registry.

Why: a wave's kernels are built from its worktree (e.g. $SP/wt_w1), and the orchestrator merges each collected session
into that worktree as it finishes, so later kernels inherit earlier sessions' rows. Comparing kernel registries against
the MAIN registry (merge_remote_runs.py) re-merges those inherited rows as if new (30/11: 6 009 rows for 242 runs).
The worktree registry holds each remote row exactly once, tagged with remote_kernel / remote_run_id: import those.

Rows are renumbered to the next main id (same suffix), the run folder and remote log are copied, and the worktree id is
kept as `wave_run_id`. Idempotent: rows whose (remote id, timestamp, cell) is already in main are skipped.
Usage: import_worktree.py <worktree_root> <kernel-substring, e.g. -w1-> [...]"""
import sys, os, json, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REG = os.path.join(ROOT, "research", "registry", "runs.jsonl")
wt, pats = sys.argv[1], sys.argv[2:]
main = [json.loads(l) for l in open(REG)]
KEY = lambda r: (r.get("remote_run_id"), r.get("date_utc"), r["experiment_id"], r["dataset"], r["descriptor"], r.get("seed"))
have = {KEY(r) for r in main if r.get("remote_kernel")}   # not keyed on remote_kernel: a row a kernel INHERITED from the
                                                          # worktree snapshot carries the wrong kernel tag (A53)
n = len(main); added = 0
with open(REG, "a") as f:
    for line in open(os.path.join(wt, "research", "registry", "runs.jsonl")):
        r = json.loads(line); k = r.get("remote_kernel") or ""
        if not any(p in k for p in pats) or KEY(r) in have:
            continue
        old = r["run_id"]; n += 1; new = f"{old.split('-')[0]}-{n:03d}_{old.split('_', 1)[1]}"
        src = os.path.join(wt, "research", "runs", old)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(ROOT, "research", "runs", new), dirs_exist_ok=True)
        lg = os.path.join(wt, "research", "logs", f"remote_{old}.log")
        if os.path.exists(lg):
            shutil.copy(lg, os.path.join(ROOT, "research", "logs", f"remote_{new}.log"))
        r.update(run_id=new, wave_run_id=old, artifacts=f"research/runs/{new}")
        f.write(json.dumps(r, default=float) + "\n"); have.add(KEY(r)); added += 1
print("imported", added, "rows from", wt)
