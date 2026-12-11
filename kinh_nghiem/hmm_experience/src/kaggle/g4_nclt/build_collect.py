#!/usr/bin/env python3
"""V9-8 / G4: build a CPU 'collector' kernel that mounts the public stage-1 kernels and re-outputs only their small files
(meta/, sensors/, stats/) plus the image tars (img/img_<s>.tar). Reason: `kernels output` lists EVERY file of a kernel output
page by page, and a stage-1 output has ~5 k JPEGs, so pulling 15 of them hit HTTP 429 (ListKernelSessionOutput) every time;
the collector's output has ~60 files.  Usage: build_collect.py <kdir> <owner/slug> <s1 kernel ref>[,...]"""
import os, sys, json
kdir, slug, refs = sys.argv[1], sys.argv[2], [x for x in sys.argv[3].split(",") if x]
src = r'''import os, shutil, json, hashlib
W = "/kaggle/working"; n = {}
for d, subs, fs in os.walk("/kaggle/input"):
    if "g4-nclt-s1" not in d: continue
    b = os.path.basename(d)
    for f in fs:
        if b in ("meta", "sensors", "stats"): sub = b
        elif f.startswith("img_") and f.endswith(".tar"): sub = "img"
        else: continue
        os.makedirs(os.path.join(W, sub), exist_ok=True); shutil.copy(os.path.join(d, f), os.path.join(W, sub, f)); n[sub] = n.get(sub, 0) + 1
    if b == "img": subs[:] = []
print("G4_COLLECT_DONE", json.dumps(n), flush=True)
'''
os.makedirs(kdir, exist_ok=True); open(os.path.join(kdir, "run.py"), "w").write(src)
json.dump({"id": slug, "title": slug.split("/")[1], "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": False, "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": refs, "model_sources": []}, open(os.path.join(kdir, "kernel-metadata.json"), "w"), indent=2)
print("built", kdir, len(refs), "sources")
