#!/usr/bin/env python3
"""Install the HMM feature bank in a NEW container from the PUBLIC Kaggle datasets, with exactly the folder layout the
code expects ($HMMLOC_FB/<fb name>/dump/<descriptor>/<file>) and the same per-file UNION rule as the Kaggle CPU runner
(kaggle/cpu/build_cpu.py): several datasets may provide the same feature-bank folder.
Usage: SP=<scratchpad> HMMLOC_FB=<dir> python3 handoff/Process/fetch_feature_bank.py [--only slug,slug] [--list]
Needs $SP/kag.sh (token wrapper; tokens are never printed). Downloads go to $SP/fbsrc/<slug> (kept, re-runs skip them).
DO NOT move or delete $SP/fbsrc afterwards: the feature bank is made of symlinks into it.
Verified 29/11: stlucia-vpr-dump installed this way reproduces registry run 20261128-423 bit-for-bit.
Not covered (only in private kernel outputs, download with `kag.sh <owner> kernels output <owner>/<kernel>` if needed):
  hmm-k12-seqvlad/dump/seqvlad_raw (per-dataset k12 kernels), hmm-k01-nordseg video-rate dumps beyond hmm-featbank-extra."""
import os, sys, subprocess, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
from research.sched import sources as S

SP = os.environ["SP"]; FB = os.environ.get("HMMLOC_FB", os.path.join(SP, "fb")); SRC = os.path.join(SP, "fbsrc")
SPECS = {}                                            # slug -> feature-bank names it provides (alias list)
for spec in [S.VDD, S.EXTRA, S.V4, "ds:acc21/hmm-seqvlad-frames=hmm-k12-seqvlad"] + \
        [f"ds:acc21/{x}={x}" for x in ("stlucia-vpr-dump", "boreas-vpr-dump", "nclt-vpr-dump", "oxford-robotcar-vpr-dump")]:
    ref, names = spec[3:].split("="); SPECS[ref] = names.split("+")


def union(root, name):
    tgt = os.path.join(FB, name, "dump"); os.makedirs(tgt, exist_ok=True); n = 0
    for c in os.listdir(root):
        src, dst = os.path.join(root, c), os.path.join(tgt, c)
        if os.path.isdir(src):
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                if not os.path.lexists(os.path.join(dst, f)): os.symlink(os.path.join(src, f), os.path.join(dst, f)); n += 1
        elif not os.path.lexists(dst):
            os.symlink(src, dst); n += 1
    return n


def install(ref):
    slug = ref.split("/")[1]; d = os.path.join(SRC, slug)
    if not os.path.isdir(d) or not os.listdir(d):
        os.makedirs(d, exist_ok=True)
        r = subprocess.run([os.path.join(SP, "kag.sh"), ref.split("/")[0], "datasets", "download", ref, "-p", d, "--unzip"],
                           capture_output=True, text=True, env=dict(os.environ, KAG_TIMEOUT="7200"))
        print(f"[fb] download {ref}: rc {r.returncode} {(r.stdout + r.stderr).strip().splitlines()[-1:]}", flush=True)
    names = SPECS[ref]; linked = 0
    for dd, subs, fs in os.walk(d, followlinks=True):          # same rule as the CPU runner
        b = os.path.basename(dd)
        if "dump" not in subs and "meta" not in subs: continue
        targets = [b] if b in names else (names if dd == d else [])
        for name in targets:
            linked += union(os.path.join(dd, "dump") if "dump" in subs else dd, name)
        subs[:] = []
    print(f"[fb] {ref} -> {names[:4]}{'…' if len(names) > 4 else ''}: {linked} files linked", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--list" in a:
        print(json.dumps(SPECS, indent=1)); sys.exit()
    only = a[a.index("--only") + 1].split(",") if "--only" in a else None
    for ref in SPECS:
        if only and ref.split("/")[1] not in only: continue
        install(ref)
    print("[fb] feature bank:", FB, sorted(os.listdir(FB)))
