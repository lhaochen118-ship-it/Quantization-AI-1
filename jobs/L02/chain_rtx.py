"""One-session chain for Kaggle RTX (saves a second ~15 min boot):
  1. Z03 harness on Qwen2.5-0.5B-Instruct (L02 P3 needs the Instruct GPTQ W3 g128 checksum + FP32 ppl);
  2. L02 shard, seed 17 (all preregistered arms), --z03-metrics from step 1;
  3. L02 aggregate of that shard (seed-17 interim / futility rule decides whether seeds 29/43 are needed).
Each step is an ordinary invocation of the job scripts; this wrapper adds no logic and writes no evidence itself."""
import glob, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run(*a):
    print(time.strftime("%H:%M:%S"), "CHAIN", *a, flush=True)
    rc = subprocess.call([sys.executable, "-u", *a], cwd=ROOT)
    print(time.strftime("%H:%M:%S"), "CHAIN rc", rc, flush=True)
    return rc


before = set(glob.glob(os.path.join(ROOT, "runs", "Z03", "*")))
run("jobs/Z03/run.py", "Qwen__Qwen2.5-0.5B-Instruct")
new = sorted(set(glob.glob(os.path.join(ROOT, "runs", "Z03", "*"))) - before)
zm = os.path.join(new[-1], "baseline_metrics.json") if new else None
print("CHAIN z03 instruct metrics:", zm, flush=True)
shard = os.path.join(ROOT, "runs", "L02", "shard_s17")
args = ["jobs/L02/run.py", "--seed", "17", "--arms", ",".join(sys.argv[1:] or ["A0", "A1", "A2", "A3", "A4"]),
        "--out", shard]
args += ["--z03-metrics", zm] if zm and os.path.exists(zm) else ["--defer-p3"]
run(*args)
agg = ["jobs/L02/run.py", "--aggregate", shard] + (["--z03-metrics", zm] if zm and os.path.exists(zm) else [])
run(*agg)
