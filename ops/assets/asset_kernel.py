# asset_kernel.py — Kaggle CPU kernel (internet ON) that stages model weights / data as REAL files for OFFLINE
# RTX PRO 6000 kernels (competition grant => no internet; QL-A20, QR-A03). Output is mounted by GPU kernels through
# `kernel_sources` (kernel is PUBLIC so every account can mount it; HMM-OPS-18). Layout:
#   /kaggle/working/<owner>__<name>/...   + /kaggle/working/qtri_assets_manifest.json (revision + sha256 per file)
# .gz files are decompressed (QL-A24). Big models can be split over several kernels with SHARD_PATTERNS (<=~19 GB each);
# every part carries config/tokenizer so lmio.find_model() can merge parts by symlink.
import hashlib, json, os, sys, time, gzip, shutil, traceback

OUT = "/kaggle/working"
SPEC = json.loads(os.environ.get("QTRI_ASSET_SPEC") or open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "spec.json")).read())


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time()
    from huggingface_hub import snapshot_download, hf_hub_download, HfApi
    api, man, fails = HfApi(), {}, []
    try:
        import torch, transformers
        man["_image"] = {"torch": torch.__version__, "transformers": transformers.__version__, "python": sys.version}
    except Exception as e:  # noqa: BLE001
        man["_image"] = {"err": repr(e)}
    print("IMAGE", man["_image"], flush=True)
    for m in SPEC.get("models", []):
        repo, pats = m["repo"], m.get("patterns", ["*.safetensors"])
        d = os.path.join(OUT, repo.replace("/", "__"))
        rev = api.model_info(repo).sha
        snapshot_download(repo, revision=rev, local_dir=d, max_workers=8,
                          allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "LICENSE*", "USE_POLICY*",
                                          "*.py", *pats])
        shutil.rmtree(os.path.join(d, ".cache"), ignore_errors=True)
        man[repo] = {"kind": "model", "revision": rev, "patterns": pats,
                     "files": {f: sha256(os.path.join(d, f)) for f in sorted(os.listdir(d)) if os.path.isfile(os.path.join(d, f))}}
        print("MODEL", repo, rev, len(man[repo]["files"]), "files", round(time.time() - t0), "s", flush=True)
    for x in SPEC.get("data", []):
        repo, fn = x["repo"], x["file"]
        d = os.path.join(OUT, repo.replace("/", "__"))
        try:
            rev = api.dataset_info(repo).sha
            p = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=d)
            if p.endswith(".gz"):
                q = p[:-3]
                with gzip.open(p, "rb") as fi, open(q, "wb") as fo:
                    shutil.copyfileobj(fi, fo, 1 << 24)
                os.remove(p)
                p, fn = q, fn[:-3]
            man.setdefault(repo, {"kind": "data", "revision": rev, "files": {}})["files"][fn] = sha256(p)
            print("DATA", repo, fn, rev, os.path.getsize(p), flush=True)
        except Exception as e:  # noqa: BLE001 -- optional data: record, keep going
            fails.append({"repo": repo, "file": fn, "err": repr(e)[:300], "required": x.get("required", True)})
            print("DATA_FAIL", repo, fn, repr(e)[:300], flush=True)
        shutil.rmtree(os.path.join(d, ".cache"), ignore_errors=True)
    man["_fails"] = fails
    man["_built_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man["_spec_name"] = SPEC.get("name")
    json.dump(man, open(os.path.join(OUT, "qtri_assets_manifest.json"), "w"), indent=1)
    if any(f["required"] for f in fails):
        print("ASSETS_REQUIRED_FAIL", flush=True)
        sys.exit(2)
    print(f"ASSETS_DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
