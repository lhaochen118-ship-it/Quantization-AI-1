#!/usr/bin/env python3
"""Resource ledger (Ops Plan §7.2 'Process/ — sổ tài nguyên') built ONLY from artefacts of the kernels that ran:
GPU kernel logs (Kaggle JSON log: 'time' = seconds since the kernel started, i.e. queue/boot excluded), monitor logs
(account that completed), launcher manifests (L4x4), CPU runner manifests, and the RUN_REPORT table for k01–k08.
Usage: SP=<scratchpad> python3 handoff/Process/build_ledger.py   -> handoff/Process/RESOURCE_LEDGER.md
Tokens are never read (only account NAMES that appear in logs / job lists)."""
import os, re, json, glob, collections
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SP = os.environ["SP"]
rows = []                                   # (kind, account, kernel, device, gpus, minutes, source)

# --- which account completed each GPU kernel + tier (monitor logs, job files)
acc_of, tier_of = {}, {}
for f in glob.glob(f"{SP}/l4/monitor_*.log"):
    for l in open(f):
        m = re.search(r"\]\s+([\w.-]+)/([\w.-]+)[: ]+KernelWorkerStatus\.COMPLETE", l)
        if m: acc_of[m.group(2)] = m.group(1)
for f in glob.glob(f"{SP}/l4/jobs_*.json"):
    for j in json.load(open(f)): tier_of[j["slug"]] = j.get("tier", "t4")


# fallback: the kernel-metadata.json of the LAST push (the monitor rewrites "id" before each push; newest file wins)
meta_acc = {}
for f in sorted(glob.glob(f"{SP}/**/kernel-metadata.json", recursive=True), key=os.path.getmtime):
    try:
        kid = json.load(open(f))["id"]; meta_acc[kid.split("/")[1]] = kid.split("/")[0]
    except Exception:
        pass
GPU5 = {"acc21", "acc25", "acc30", "acc22", "acc11"}


def log_minutes(path):
    try:
        t = json.load(open(path)); return max(e.get("time", 0) for e in t) / 60.0
    except Exception:
        return None


for d in sorted(glob.glob(f"{SP}/out/*")):
    slug = os.path.basename(d); lg = glob.glob(f"{d}/*.log")
    mins = log_minutes(lg[0]) if lg else None
    tier = tier_of.get(slug, "l4" if slug.endswith("-l4") else "t4")
    rows.append(("GPU", acc_of.get(slug) or meta_acc.get(slug, "?"), slug, "L4 x4" if tier == "l4" else "T4", 4 if tier == "l4" else 1, mins, "kernel log"))
for name, acc in (("k11", "acc21"), ("k09", "acc25")):
    lg = glob.glob(f"{SP}/l4/out_{name}/*.log")
    rows.append(("GPU", acc, f"hmm-l4-{name}", "L4 x4", 4, log_minutes(lg[0]) if lg else None, "kernel log"))
# --- k01..k08 (before the monitor existed): RUN_REPORT table A, all on acc21
rr = open(os.path.join(ROOT, "research", "reports", "RUN_REPORT.md")).read()
for m in re.finditer(r"^\| (hmm-k0[1-8][\w -]*?(?: v\d)?) \| [^|]+ \| (T4[^|]*|CPU) \| ([\d.≈]+)[^|]* \| ([^|]+) \|", rr, re.M):
    dev = "CPU" if m.group(2).strip() == "CPU" else "T4"
    try: mins = float(m.group(3).replace("≈", ""))
    except ValueError: mins = None
    rows.append(("GPU" if dev == "T4" else "CPU", "acc21", m.group(1).strip() + f" [{m.group(4).strip()[:12]}]", dev, 1 if dev == "T4" else 0, mins, "RUN_REPORT"))
# --- CPU kernels (runner manifests) + account from job lists
cacc = {}
for f in glob.glob(f"{SP}/cpu/*.tsv"):
    for l in open(f):
        p = l.strip().split("\t")
        if len(p) >= 2: cacc[p[1]] = p[0]
for d in sorted(glob.glob(f"{SP}/cpu/out_*")):
    slug = os.path.basename(d)[4:]; mp = f"{d}/cpu_manifest.json"
    if not os.path.exists(mp): continue
    man = json.load(open(mp))
    rows.append(("CPU", cacc.get(slug) or meta_acc.get(slug, "?"), slug, "CPU 4 vCPU", 0, man.get("wall_min"), "cpu_manifest"))

gpu_h = collections.Counter(); cpu_n = collections.Counter(); cpu_min = collections.Counter(); unknown = 0
for k, a, s, dev, g, m, src in rows:
    if m is None: unknown += 1; continue
    if k == "GPU": gpu_h[a] += g * m / 60.0
    else: cpu_n[a] += 1; cpu_min[a] += m
out = ["# Sổ tài nguyên (resource ledger) — sinh tự động từ log của các kernel đã chạy", "",
       "*Nguồn: log kernel Kaggle (thời gian tính từ lúc kernel bắt đầu chạy, **không** gồm hàng đợi / khởi động), log monitor, "
       "manifest của launcher L4x4 và runner CPU, bảng A của `research/reports/RUN_REPORT.md` (k01–k08). Sinh bởi "
       "`handoff/Process/build_ledger.py` ngày 29/11/2026. Kernel không còn log trong scratchpad thì không được tính.*", "",
       "## Tổng theo tài khoản", "", "| Tài khoản | GPU-giờ (đo từ log) | Phiên CPU | Phút CPU (wall trong phiên) |", "|---|---|---|---|"]
for a in sorted(set(gpu_h) | set(cpu_n), key=lambda x: (-gpu_h[x], -cpu_min[x])):
    out.append(f"| {a} | {gpu_h[a]:.2f} | {cpu_n[a]} | {cpu_min[a]:.0f} |")
out += ["", f"**Tổng:** {sum(gpu_h.values()):.2f} GPU-giờ, {sum(cpu_n.values())} phiên CPU, {sum(cpu_min.values()) / 60:.1f} giờ CPU-phiên. "
        f"{unknown} kernel không có thời lượng đo được.", "",
        "Ghi chú:",
        "- Hạn mức GPU Kaggle tính theo tuần (30 GPU-giờ/tài khoản [R]); số ở đây là tổng toàn dự án (27–29/11), không phải theo tuần.",
        "- Trước D13 (28/11 sáng), k09 v1 đã chạy trên ~10 tài khoản rồi bị thay bằng bản no-op (A29); các kernel đó không còn log nên không có trong sổ.",
        "- Phút CPU là thời gian chạy bên trong phiên (sau khi khởi động); phiên CPU không tốn hạn mức GPU.",
        "- **GPU trên tài khoản ngoài 5 tài khoản GPU:** chỉ xảy ra TRƯỚC D13 (28/11 sáng), khi D10 cho phép dùng các tài khoản lab "
        "cho GPU song song (k09/k11/k12 T4). Từ D13, GPU chỉ chạy trên 5 tài khoản GPU (đánh dấu `trước D13` ở bảng chi tiết).",
        "- Tài khoản suy ra từ log monitor, hoặc từ `kernel-metadata.json` của lần push cuối khi không có log monitor.", "",
        "## Chi tiết từng kernel", "", "| Loại | Tài khoản | Kernel | Thiết bị | Phút | GPU-giờ | Nguồn số |", "|---|---|---|---|---|---|---|"]
for k, a, s, dev, g, m, src in sorted(rows, key=lambda r: (r[0], r[1], r[2])):
    note = " (trước D13)" if k == "GPU" and a not in GPU5 and a != "?" else ""
    out.append(f"| {k} | {a}{note} | {s} | {dev} | {'–' if m is None else f'{m:.1f}'} | {'–' if m is None or not g else f'{g * m / 60:.2f}'} | {src} |")
open(os.path.join(ROOT, "handoff", "Process", "RESOURCE_LEDGER.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out[:30]))
