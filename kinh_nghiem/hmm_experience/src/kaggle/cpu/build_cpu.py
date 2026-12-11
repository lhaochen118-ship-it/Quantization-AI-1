#!/usr/bin/env python3
"""Build a Kaggle CPU kernel that runs hmmloc experiment jobs on the cached feature bank (no GPU quota; immune to
restarts of the local container). Feature-bank dumps are mounted as kernel_sources (outputs of the owner's kernels).
Usage: build_cpu.py <out_dir> <owner/slug> <par> <source,...> JOB [JOB ...]
       build_cpu.py <out_dir> <owner/slug> <par> <source,...> --jobs-json <file>   (from research/sched/plan.py)
par  = LANES: jobs running at the same time in the session (list scheduling, longest estimated job first).
--jobs-json: [{"cmd": "<module> <args>", "ipar": k, "est_min": t}, ...]; ipar = processes INSIDE the job (exact parallel
grid search, hmmloc/exp/par.py). Threads per process = max(1, vCPU // (lanes * ipar)) -> no oversubscription.
source = owner/kernel-slug                        (kernel output mounted; its folder name is the feature-bank name)
       | ds:owner/dataset-slug=fbname1+fbname2   (public dataset with a dump/ folder, aliased under these names;
         e.g. ds:acc21/vpr-descriptor-dumps=dive-vpr-nb15a-dump+dive-vpr-nb15c-dump lets OTHER accounts run)
JOB = "<module> <args...>" e.g. "hmmloc.exp.e07_motionev msls-cph megaloc 0".
Each job runs in its OWN copy of the repo subset (separate registry, no run-id race); outputs land in
/kaggle/working/jobs/<i>/research/{runs,registry,logs}. Merge locally with research/merge_remote_runs.py."""
import os, sys, io, json, tarfile, base64, zlib, hashlib, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def code_identity():
    """(commit, code_sha): git HEAD (+dirty flag) and a content hash of the shipped code (mtime-independent)."""
    h = hashlib.sha256()
    for d, subs, fs in sorted(os.walk(os.path.join(ROOT, "hmmloc"))):
        subs[:] = sorted(s for s in subs if s != "__pycache__")
        for f in sorted(fs):
            if f.endswith((".py", ".json")):                       # .json: e.g. hmmloc/exp/e53_e52sel.json (E53 reuse mode)
                p = os.path.join(d, f); h.update(os.path.relpath(p, ROOT).encode()); h.update(open(p, "rb").read())
    g = lambda *a: subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()
    commit = g("rev-parse", "--short", "HEAD") + ("+dirty" if g("status", "--porcelain", "hmmloc") else "")
    return commit, h.hexdigest()[:16]


def pack():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for d, subs, fs in os.walk(os.path.join(ROOT, "hmmloc")):
            subs[:] = [s for s in subs if s != "__pycache__"]
            for f in fs:
                if f.endswith((".py", ".json")):
                    p = os.path.join(d, f); tf.add(p, arcname=os.path.relpath(p, ROOT))
        # 02/12 (A74): pilot modules run as `python -m research.pilots.<name>` -> ship research/pilots/*.py (top level only)
        # and the small stage-1 JSONs a stage-2 pilot reads (research/pilots/out_v8/metric/*.json).
        pdir = os.path.join(ROOT, "research", "pilots")
        for f in sorted(os.listdir(pdir)):
            if f.endswith(".py"): tf.add(os.path.join(pdir, f), arcname=f"research/pilots/{f}")
        mdir = os.path.join(pdir, "out_v8", "metric")
        if os.path.isdir(mdir):
            for f in sorted(os.listdir(mdir)):
                if f.endswith(".json"): tf.add(os.path.join(mdir, f), arcname=f"research/pilots/out_v8/metric/{f}")
        mdir = os.path.join(pdir, "out_v9", "multimap")          # 03/12: V9-4 step 2 reads the step-1 JSONs (~230 KB, top level)
        if os.path.isdir(mdir):
            for f in sorted(os.listdir(mdir)):
                if f.endswith(".json"): tf.add(os.path.join(mdir, f), arcname=f"research/pilots/out_v9/multimap/{f}")
        # 02/12: ship an EMPTY registry. The full one (3.2 MB) pushed run.py past Kaggle's ~1 MiB script limit (400 Bad Request
        # on SaveKernel). Kernels only append their own rows (new_run_id numbers them from 1; merge_remote_runs.py gives every
        # row of the kernel registry a fresh local id), so nothing else changes; no job reads the registry on Kaggle.
        ti = tarfile.TarInfo("research/registry/runs.jsonl"); ti.size = 0; ti.mtime = 0
        tf.addfile(ti, io.BytesIO(b""))
    return base64.b64encode(buf.getvalue()).decode()


RUNNER = r'''
import os, sys, io, json, time, tarfile, base64, subprocess, shutil, threading
from concurrent.futures import ThreadPoolExecutor
T0 = time.time(); W = "/kaggle/working"; FB = os.path.join(W, "fb"); os.makedirs(FB, exist_ok=True)
NCPU = os.cpu_count() or 4
def meminfo(k):
    for l in open("/proc/meminfo"):
        if l.startswith(k + ":"): return int(l.split()[1]) / 2**20          # GB
    return 0.0
print("[cpu] vCPU", NCPU, "| RAM", round(meminfo("MemTotal"), 1), "GB | jobs", len(JOBS), "| lanes", PAR, "| commit", BUILD_COMMIT, flush=True)
# feature bank = UNION of every mounted source that provides a feature-bank folder: /kaggle/working/fb/<name>/dump/<x>/<file>
# is a symlink to the first source that has that file (several datasets may provide the same folder, e.g. 322-px dumps in
# vpr-descriptor-dumps and native dumps in hmm-featbank-v4 for dive-vpr-nb15c-dump: a whole-folder link would hide one)
def _union(root, name):
    tgt = os.path.join(FB, name, "dump"); os.makedirs(tgt, exist_ok=True)
    for c in os.listdir(root):
        src, dst = os.path.join(root, c), os.path.join(tgt, c)
        if os.path.isdir(src):
            os.makedirs(dst, exist_ok=True)
            for f in os.listdir(src):
                if not os.path.lexists(os.path.join(dst, f)): os.symlink(os.path.join(src, f), os.path.join(dst, f))
        elif not os.path.lexists(dst):
            os.symlink(src, dst)
for d, subs, fs in os.walk("/kaggle/input", followlinks=True):   # mounts are dirs on Kaggle, symlinks in local tests
    if d.count(os.sep) > 6: subs[:] = []; continue
    b = os.path.basename(d)
    if "dump" not in subs and "meta" not in subs: continue
    for name in ALIASES.get(b, [b] if b in SOURCES else []):
        _union(os.path.join(d, "dump") if "dump" in subs else d, name)   # flat dataset: its root is the dump
    subs[:] = []
T_MOUNT = time.time() - T0
print("[cpu] feature bank:", sorted(os.listdir(FB)), "missing:", sorted(set(SOURCES) - set(os.listdir(FB))), f"({T_MOUNT:.0f}s)", flush=True)
def tree_rss_gb(pid):
    # sum of VmRSS over the job's process tree (upper bound: fork children share pages copy-on-write)
    kids = {}
    for p in os.listdir("/proc"):
        if not p.isdigit(): continue
        try:
            for l in open(f"/proc/{p}/status"):
                if l.startswith("PPid:"): kids.setdefault(int(l.split()[1]), []).append(int(p)); break
        except OSError: pass
    tot, st = 0, [pid]
    while st:
        q = st.pop(); st += kids.get(q, [])
        try:
            for l in open(f"/proc/{q}/status"):
                if l.startswith("VmRSS:"): tot += int(l.split()[1]); break
        except OSError: pass
    return tot / 2**20
MIN_AVAIL = [meminfo("MemAvailable")]
def run(i):
    j = JOBS[i]; jd = os.path.join(W, "jobs", f"{i:02d}"); os.makedirs(jd, exist_ok=True)
    tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall(jd, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
    os.makedirs(os.path.join(jd, "research", "logs"), exist_ok=True)
    ipar = max(1, min(j["ipar"], NCPU // PAR))           # A92: never more workers than vCPUs (pmap is exact for any count)
    thr = str(max(1, NCPU // (PAR * ipar)))
    env = dict(os.environ, HMMLOC_FB=FB, HMMLOC_PAR=str(ipar), OMP_NUM_THREADS=thr, OPENBLAS_NUM_THREADS=thr,
               MKL_NUM_THREADS=thr, PYTHONPATH=jd)
    t = time.time(); log = os.path.join(jd, "research", "logs", "job.log"); peak = [0.0]
    p = subprocess.Popen([sys.executable, "-m"] + j["cmd"].split(), cwd=jd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    hb = time.time()
    while p.poll() is None:
        peak[0] = max(peak[0], tree_rss_gb(p.pid)); MIN_AVAIL[0] = min(MIN_AVAIL[0], meminfo("MemAvailable")); time.sleep(2)
        if time.time() - hb >= 600:                       # A92: heartbeat, so a stalled job is visible in the live log
            hb = time.time(); print(f"[cpu] hb job {i} {(hb - t) / 60:.0f} min | rss {tree_rss_gb(p.pid):.1f} GB | "
                                    f"avail {meminfo('MemAvailable'):.1f} GB | min avail {MIN_AVAIL[0]:.1f} GB", flush=True)
    rc = p.returncode; tail = open(log).read().strip().splitlines()[-3:]
    rec = {"i": i, "cmd": j["cmd"], "ipar": ipar, "ipar_req": j["ipar"], "threads": int(thr), "est_min": j.get("est_min"), "rc": rc,
           "wall_min": round((time.time() - t) / 60, 2), "peak_rss_gb": round(peak[0], 2), "oom_suspect": rc in (-9, 137)}
    print(f"[cpu] job {i} '{j['cmd']}' rc={rc} {rec['wall_min']} min peak {rec['peak_rss_gb']} GB | {tail}", flush=True)
    return rec
order = sorted(range(len(JOBS)), key=lambda i: -(JOBS[i].get("est_min") or 0))     # LPT inside the session
with ThreadPoolExecutor(PAR) as ex:
    recs = sorted(ex.map(run, order), key=lambda r: r["i"])
man = {"jobs": [r["cmd"] for r in recs], "rc": [r["rc"] for r in recs], "per_job": recs, "lanes": PAR, "vcpu": NCPU,
       "mem_total_gb": round(meminfo("MemTotal"), 1), "min_mem_available_gb": round(MIN_AVAIL[0], 1),
       "t_start_epoch": T0, "mount_s": round(T_MOUNT, 1), "wall_min": (time.time() - T0) / 60,
       "build_commit": BUILD_COMMIT, "code_sha": CODE_SHA}
json.dump(man, open(os.path.join(W, "cpu_manifest.json"), "w"), indent=1)
for i in range(len(JOBS)):                               # keep only results (code copies are not needed)
    jd = os.path.join(W, "jobs", f"{i:02d}"); shutil.rmtree(os.path.join(jd, "hmmloc"), ignore_errors=True)
if not os.environ.get("HMMLOC_KEEP_FB"): shutil.rmtree(FB, ignore_errors=True)
print("CPU_DONE rc", man["rc"], f"{man['wall_min']:.1f} min", flush=True)
'''


def main(a):
    out, kid, par, srcs = a[0], a[1], int(a[2]), [s for s in a[3].split(",") if s]   # "" = no data source (synthetic jobs)
    if a[4:5] == ["--jobs-json"]:
        jobs = json.load(open(a[5]))
    else:                                                  # legacy: plain job strings, one process each
        jobs = [{"cmd": c, "ipar": 1} for c in a[4:] if c != "--l4"]
    for j in jobs:
        j.setdefault("ipar", 1)
    commit, csha = code_identity()
    os.makedirs(out, exist_ok=True)
    ksrc = [s for s in srcs if not s.startswith("ds:")]; dsrc = [s[3:] for s in srcs if s.startswith("ds:")]
    aliases = {d.split("=")[0].split("/")[1]: d.split("=")[1].split("+") for d in dsrc}
    slugs = [s.split("/")[1] for s in ksrc] + [a for v in aliases.values() for a in v]
    with open(os.path.join(out, "run.py"), "w") as f:
        f.write(f'"""hmmloc CPU jobs (kaggle/cpu/build_cpu.py, branch claude/nice-fermi-l7bzd6)"""\n'
                f"JOBS = {json.dumps(jobs)}\nPAR = {par}\nSOURCES = {json.dumps(slugs)}\nALIASES = {json.dumps(aliases)}\n"
                f"BUILD_COMMIT = {json.dumps(commit)}\nCODE_SHA = {json.dumps(csha)}\nCODE = \"{pack()}\"\n" + RUNNER)
    l4 = "--l4" in a                                     # D26: the same CPU runner on the VM of an L4x4 session (48 vCPU, 189 GB)
    meta = {"id": kid, "title": kid.split("/")[1], "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": l4, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": [d.split("=")[0] for d in dsrc], "kernel_sources": ksrc,
            "competition_sources": ["gemma-4-developer-agent"] if l4 else [], "model_sources": []}
    if l4: meta["machine_shape"] = "NvidiaL4"
    json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
    print(f"built {out}: {len(jobs)} jobs, lanes {par}, ipar {[j['ipar'] for j in jobs]}, commit {commit}, sources {slugs}, "
          f"run.py {os.path.getsize(os.path.join(out, 'run.py')) / 1e3:.0f} KB")


if __name__ == "__main__":
    main(sys.argv[1:])
