#!/usr/bin/env python3
"""Kiểm tra: mọi ID `### <ID> —` của experience_faults/ và experience_good/ ở MỌI nhánh repo cũ đều có trong bản gộp.
Dùng: python3 check_id_coverage.py [/đường/dẫn/repo_cũ]   (mặc định /home/user/Quantization-AI-)
Đồng thời quét token Kaggle (KGAT_...) trong toàn bộ kinh_nghiem/. Không sửa repo cũ (chỉ `git show`/`git ls-tree`)."""
import os, re, subprocess, sys
OLD = sys.argv[1] if len(sys.argv) > 1 else "/home/user/Quantization-AI-"
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))           # kinh_nghiem/
BRANCHES = ["origin/main", "origin/17", "origin/claude/adoring-knuth-kq9at3", "origin/claude/focused-sagan-wln53f",
            "origin/claude/robust-fisher-seqnorm-allocation", "origin/claude/trusting-euler-xidv0f", "origin/gpu-tier-quant"]
ID_RE = re.compile(r"^### +(\S+)\s+[—-]", re.M)

def git(*a):
    return subprocess.run(["git", "-C", OLD, *a], capture_output=True, text=True).stdout

merged = {}
for d in ("experience_faults", "experience_good"):
    for f in os.listdir(os.path.join(HERE, d)):
        if f.startswith("experiences_"):
            for i in ID_RE.findall(open(os.path.join(HERE, d, f), encoding="utf-8").read()):
                merged.setdefault(i, []).append(f"{d}/{f}")
dups = {i: v for i, v in merged.items() if len(v) > 1}
missing, seen = [], set()
for b in BRANCHES:
    files = [p for p in git("ls-tree", "-r", "--name-only", b).split("\n")
             if re.match(r"experience_(faults|good)/experiences_\w+\.md$", p)]
    n = 0
    for p in files:
        for i in ID_RE.findall(git("show", f"{b}:{p}")):
            n += 1; seen.add(i)
            if i not in merged:
                missing.append((b, p, i))
    print(f"{b:52s} {len(files):2d} file, {n:3d} mục")
print(f"ID khác nhau ở mọi nhánh: {len(seen)}; ID trong bản gộp: {len(merged)}; thiếu: {len(missing)}; trùng trong bản gộp: {len(dups)}")
for m in missing: print("THIẾU", *m)
for i, v in dups.items(): print("TRÙNG", i, v)
tok = []
for root, _, fs in os.walk(HERE):
    for f in fs:
        p = os.path.join(root, f)
        try: s = open(p, encoding="utf-8", errors="ignore").read()
        except Exception: continue
        if re.search(r"KGAT_[A-Za-z0-9]{8,}", s): tok.append(p)
print("Token KGAT_ thật trong kinh_nghiem/:", tok or "không có")
sys.exit(1 if (missing or dups or tok) else 0)
