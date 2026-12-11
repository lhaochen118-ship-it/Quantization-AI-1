# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh 17, đường dẫn experiments/qlab/assets_kernel.py (blob 93403c1), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
# assets_kernel.py — Kaggle CPU kernel (internet ON) that stages everything an OFFLINE qlab kernel needs (A20):
# competition-grant tiers (RTX PRO 6000 / L4 x4) forbid internet, so model weights, eval/calibration data and the pinned
# wheels are staged here as REAL files (no HF-cache symlinks, which kernel outputs may not preserve) and mounted by the
# GPU kernels as a kernel source. Layout: <out>/<owner>__<name>/<file>, <out>/wheels/, <out>/qlab_assets_manifest.json.
import hashlib, json, os, subprocess, sys, time

OUT = os.environ.get("QLAB_ASSET_OUT", "/kaggle/working")
PIN = ["transformers==5.26.0", "huggingface_hub==2.6.0", "tokenizers==0.23.3", "safetensors==0.8.0"]
MODELS = json.loads(os.environ.get("QLAB_ASSET_MODELS", '["Qwen/Qwen3-4B-Base"]'))
# QLAB_ASSET_DATA=0: model-only kernel (V11 per-account private model copies); data + wheels come from the shared dataset
# QLAB_ASSET_DATA=zs: zero-shot task data only (V12; per-account private kernel, mounted next to the shared dataset)
_MODE = os.environ.get("QLAB_ASSET_DATA", "1")
WITH_DATA = _MODE == "1"
DATA = [("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet"),
        ("allenai/c4", "en/c4-train.00000-of-01024.json.gz"),
        ("allenai/c4", "en/c4-validation.00000-of-00008.json.gz"),
        ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
        ("openai/gsm8k", "main/train-00000-of-00001.parquet")]
# V13: model shards can be split over several kernels (Kaggle output <= ~20 GB): QLAB_ASSET_FILES = JSON list of
# extra patterns; config/tokenizer files are always included so every part carries a complete manifest entry
PATTERNS = json.loads(os.environ.get("QLAB_ASSET_FILES", '["*.safetensors"]'))
ZS_DATA = [("Salesforce/wikitext", "wikitext-2-raw-v1/train-00000-of-00001.parquet"),   # V13 SliM-LLM validation calib
           ("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"),
           ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
           ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet"),
           ("baber/piqa", "piqa_validation.parquet"),
           ("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet"),
           ("EleutherAI/lambada_openai", "default/test/default.parquet")]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", *PIN], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    os.makedirs(OUT, exist_ok=True)
    if WITH_DATA:
        # wheels for the SAME interpreter/platform as the GPU kernels (same Kaggle image), dependencies included
        r = subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-input", "--only-binary", ":all:",
                            "-d", os.path.join(OUT, "wheels"), *PIN], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
    from huggingface_hub import snapshot_download, hf_hub_download, HfApi
    api, man = HfApi(), {}
    for m in MODELS:
        d = os.path.join(OUT, m.replace("/", "__"))
        rev = api.model_info(m).sha
        snapshot_download(m, revision=rev, local_dir=d,
                          allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "LICENSE*", "USE_POLICY*", *PATTERNS])
        man[m] = {"revision": rev, "files": {f: sha256(os.path.join(d, f)) for f in sorted(os.listdir(d))
                                            if os.path.isfile(os.path.join(d, f))}}
        print("model", m, rev, len(man[m]["files"]), "files", flush=True)
    for repo, fn in (DATA if WITH_DATA else ZS_DATA if _MODE == "zs" else []):
        d = os.path.join(OUT, repo.replace("/", "__"))
        rev = man.get(repo, {}).get("revision") or api.dataset_info(repo).sha
        p = hf_hub_download(repo, fn, repo_type="dataset", revision=rev, local_dir=d)
        man.setdefault(repo, {"revision": rev, "files": {}})["files"][fn] = sha256(p)
        print("data", repo, fn, rev, flush=True)
    import shutil
    for k in man:                                     # remove HF bookkeeping (.cache/huggingface) from the output
        shutil.rmtree(os.path.join(OUT, k.replace("/", "__"), ".cache"), ignore_errors=True)
    man["_pins"] = PIN
    man["_wheels"] = sorted(os.listdir(os.path.join(OUT, "wheels"))) if WITH_DATA else []
    man["_python"] = sys.version; man["_built_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(man, open(os.path.join(OUT, "qlab_assets_manifest.json"), "w"), indent=1)
    print(f"ASSETS_DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
