#!/usr/bin/env python3
"""Append the runs of LOCAL scratch copies (each with its own registry, so parallel runs cannot race on run ids) to the
MAIN registry, one by one, with fresh ids (same suffix); the run folder is copied and the scratch id kept as `local_run_id`.
Idempotent (a row whose local id + date + cell is already in main is skipped). Usage: import_local.py <copy_dir> [...]"""
import sys, os, json, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
REG = os.path.join(ROOT, "research", "registry", "runs.jsonl")
main = [json.loads(l) for l in open(REG)]
KEY = lambda r: (r.get("local_run_id", r["run_id"]), r.get("date_utc"), r["experiment_id"], r["dataset"], r["descriptor"])
have = {KEY(r) for r in main if r.get("local_run_id")}
n = len(main); added = 0
with open(REG, "a") as f:
    for d in sys.argv[1:]:
        reg = os.path.join(d, "research", "registry", "runs.jsonl")
        if not os.path.exists(reg): continue
        for line in open(reg):
            r = json.loads(line); r["local_run_id"] = r["run_id"]
            if KEY(r) in have: continue
            old = r["run_id"]; n += 1; new = f"{old.split('-')[0]}-{n:03d}_{old.split('_', 1)[1]}"
            src = os.path.join(d, "research", "runs", old)
            if os.path.isdir(src): shutil.copytree(src, os.path.join(ROOT, "research", "runs", new))
            r.update(run_id=new, artifacts=f"research/runs/{new}")
            if r.get("git_commit") in (None, "", "nogit", "unknown"):       # copies have no .git: code = main HEAD at import
                import subprocess
                r["git_commit"] = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "(local-copy)"
            f.write(json.dumps(r, default=float) + "\n"); have.add(KEY(r)); added += 1; print("imported", old, "->", new)
print("imported", added)
