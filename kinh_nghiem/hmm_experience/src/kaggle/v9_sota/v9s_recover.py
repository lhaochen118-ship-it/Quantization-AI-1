#!/usr/bin/env python3
"""Recover the V9-7 GPU-job inputs from kernels that already ran (the scratchpad that held them is gone, A93).

  v9s_recover.py <spec_dir> <assets.json> <pulled run.py> [<pulled run.py> ...]
     every pulled file is a v9s kernel as pushed (gpu_dispatch header + run.py of v9s_build.py); its embedded CFG holds
     the zlib/base64 spec + stream files of its groups and the pinned asset lists. Writes <spec_dir>/specfull_<g>.json,
     <spec_dir>/streamsfull_<g>.npz (byte-identical to the files the kernel was built from; identical copies across
     kernels are asserted) and <assets.json> = {method: assets} (asserted identical across kernels of one method)."""
import sys, os, re, ast, json, zlib, base64


def cfg_of(path):
    s = open(path).read()
    m = re.search(r'SRC = zlib\.decompress\(base64\.b64decode\("([^"]+)"\)\)', s)
    src = zlib.decompress(base64.b64decode(m.group(1))).decode()
    first = src.split("\n", 1)[0]
    assert first.startswith("CFG = "), path
    return ast.literal_eval(first[6:])


def main(a):
    spec_dir, assets_out, files = a[0], a[1], a[2:]
    os.makedirs(spec_dir, exist_ok=True); assets, specs = {}, {}
    for f in files:
        c = cfg_of(f)
        if c["method"] in assets: assert assets[c["method"]] == c["assets"], (f, "assets differ")
        assets[c["method"]] = c["assets"]
        for g, sp in c["specs"].items():
            if g in specs: assert specs[g] == sp, (f, g, "spec differs")
            specs[g] = sp
    for g, sp in specs.items():
        open(os.path.join(spec_dir, f"specfull_{g}.json"), "wb").write(zlib.decompress(base64.b64decode(sp["spec"])))
        open(os.path.join(spec_dir, f"streamsfull_{g}.npz"), "wb").write(zlib.decompress(base64.b64decode(sp["streams"])))
    json.dump(assets, open(assets_out, "w"), indent=1)
    print("specs", sorted(specs), "assets", sorted(assets))


if __name__ == "__main__":
    main(sys.argv[1:])
