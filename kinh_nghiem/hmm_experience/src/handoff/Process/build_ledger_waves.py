#!/usr/bin/env python3
"""Resource ledger of the orchestrated waves (30/11: W0, W1, W3 CPU; W2, W4 GPU), from the orchestrator state files
($SP/orch/state_<wave>.json: push / done timestamps per session, account) and research/sched/gpu_ledger.jsonl. Session
minutes = done − push (includes Kaggle queue + start-up). Tokens are never read.
Usage: SP=<scratchpad> python3 handoff/Process/build_ledger_waves.py w0 w1 w3 >> handoff/Process/RESOURCE_LEDGER.md"""
import os, sys, json, collections, datetime
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SP = os.environ["SP"]
L = ["\n## Đợt có điều phối 30/11 (W0–W4) — sinh bởi `handoff/Process/build_ledger_waves.py`\n",
     "*Phút phiên = thời điểm thu − thời điểm đẩy (gồm hàng đợi và khởi động Kaggle). Nguồn: `$SP/orch/state_<wave>.json` "
     "(container 30/11) và `research/sched/gpu_ledger.jsonl`.*\n",
     "| Đợt | Bắt đầu (UTC) | Wall (phút) | Phiên | Job | Tài khoản: phiên / phút phiên |", "|---|---|---|---|---|---|"]
tot = collections.Counter(); totm = collections.Counter()
for w in sys.argv[1:]:
    st = json.load(open(os.path.join(SP, "orch", f"state_{w}.json")))
    ss = [s for s in st["sessions"] if s["status"] == "collected"]
    t0, t1 = min(s["t_push"] for s in ss), max(s["t_done"] for s in ss)
    acc = collections.Counter(s["acc"] for s in ss); m = collections.Counter()
    for s in ss: m[s["acc"]] += (s["t_done"] - s["t_push"]) / 60
    tot.update(acc); totm.update(m)
    L.append(f"| {w.upper()} | {datetime.datetime.fromtimestamp(t0, datetime.timezone.utc):%Y-%m-%d %H:%M} | {(t1 - t0) / 60:.0f} | {len(ss)} | "
             f"{sum(len(s['jobs']) for s in ss)} | " + ", ".join(f"{a}: {acc[a]} / {m[a]:.0f}" for a in acc) + " |")
L += ["", f"Tổng CPU: {sum(tot.values())} phiên, {sum(totm.values()):.0f} phút phiên ({sum(totm.values()) / 60:.1f} giờ); "
      "theo tài khoản: " + ", ".join(f"{a} {tot[a]} / {totm[a]:.0f} phút" for a in tot) + ".", "",
      "| GPU | Tài khoản | Kernel | Bắt đầu (UTC) | Wall (phút) | GPU | GPU-giờ | Việc |", "|---|---|---|---|---|---|---|---|"]
g = 0
for l in open(os.path.join(ROOT, "research", "sched", "gpu_ledger.jsonl")):
    r = json.loads(l); gh = r["wall_min"] * r["gpus"] / 60; g += gh
    L.append(f"| L4x4 | {r['account']} | `{r['kernel']}` | {r['start_utc']} | {r['wall_min']:.1f} | {r['gpus']} | {gh:.2f} | {r['task']} |")
L.append(f"\nTổng GPU 30/11: {g:.2f} L4-GPU-giờ.")
print("\n".join(L))
