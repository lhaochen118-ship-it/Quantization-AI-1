#!/bin/bash
# Import every run of the given waves into the MAIN registry from the wave WORKTREE ($SP/wt_<wave>, where the orchestrator
# merged each session as it finished) with import_worktree.py (A53: running merge_remote_runs.py against MAIN re-merged
# rows the kernels inherited from the worktree snapshot), then append the per-job measurements to the main observed.jsonl
# (deduplicated). Usage: SP=<scratchpad> consolidate.sh w0 w1 ...
set -e
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
for w in "$@"; do
  python3 "$ROOT/research/sched/waves/import_worktree.py" "$SP/wt_${w}" "-${w}-"
  python3 - "$SP/orch/state_${w}.json" > "$SP/consolidate_${w}.txt" <<'EOF'
import json, sys
st = json.load(open(sys.argv[1]))
for s in sorted(st["sessions"], key=lambda s: s.get("t_done") or 1e18):
    if s["status"] == "collected": print(f"{s['acc']}/{s['slug']}")
EOF
  while read kid; do
    slug=${kid#*/}
    python3 - "$SP/orch/cpu/out_${slug}/cpu_manifest.json" "$kid" "$ROOT/research/sched/observed.jsonl" <<'EOF'
import json, sys, os
mp, kid, obs = sys.argv[1:]
if not os.path.exists(mp): sys.exit()
man = json.load(open(mp)); have = set(open(obs).read().splitlines()) if os.path.exists(obs) else set()
with open(obs, "a") as f:
    for j in man.get("per_job", []):
        line = json.dumps(dict(j, kernel=kid, mount_s=man.get("mount_s"), lanes=man.get("lanes")))
        if line not in have: f.write(line + "\n")
EOF
  done < "$SP/consolidate_${w}.txt"
done
