"""Asset staging kernel (CPU, internet ON) for OFFLINE RTX kernels (not a V0.2 gate job).

Stages real files (no symlinks) under /kaggle/working so an RTX kernel can mount this kernel's output via
kernel_sources and find them with qv02.lm.find_dir / find_file:
  Qwen__Qwen2.5-0.5B-Instruct/   (HF snapshot at the pinned main revision)
  wheels/bitsandbytes-*.whl      (B01 KCQ native contract; not in the Kaggle image)
  qtri_assets_manifest.json      (revision + sha256 of every file; same layout as qtri-asset-*)
"""
import hashlib, json, os, subprocess, sys, time

OUT = "/kaggle/working"
MODELS = ["Qwen/Qwen2.5-0.5B-Instruct"]
WHEELS = ["bitsandbytes==0.51.0"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time()
    from huggingface_hub import HfApi, snapshot_download
    api, man = HfApi(), {}
    for m in MODELS:
        d = os.path.join(OUT, m.replace("/", "__"))
        rev = api.model_info(m).sha
        snapshot_download(m, revision=rev, local_dir=d,
                          allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "LICENSE*", "*.safetensors"])
        for junk in (".cache",):
            subprocess.run(["rm", "-rf", os.path.join(d, junk)])
        man[m] = {"kind": "model", "revision": rev,
                  "files": {f: sha256(os.path.join(d, f)) for f in sorted(os.listdir(d))
                            if os.path.isfile(os.path.join(d, f))}}
    wd = os.path.join(OUT, "wheels")
    r = subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary", ":all:",
                        "-d", wd, *WHEELS], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:])
    assert r.returncode == 0
    man["wheels"] = {"kind": "wheels", "files": {f: sha256(os.path.join(wd, f)) for f in sorted(os.listdir(wd))}}
    man["_meta"] = {"seconds": time.time() - t0, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "commit": os.environ.get("QV02_SOURCE_COMMIT")}
    json.dump(man, open(os.path.join(OUT, "qtri_assets_manifest.json"), "w"), indent=1)
    print(json.dumps(man, indent=1))
    print("QV02_ASSET_DONE", flush=True)


if __name__ == "__main__":
    main()
