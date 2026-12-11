# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh 17, đường dẫn experiments/qlab/reshard_kernel.py (blob 19e7ed2), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
# reshard_kernel.py — Kaggle CPU kernel (internet ON, no GPU quota) that stages one PART of a large model for the V14
# streaming engine: every decoder layer is written as ONE safetensors file (layers/L###.safetensors, original tensor
# names), so a GPU kernel reads each layer exactly once, sequentially (lesson A40: lazy mmap access over the mounted
# /kaggle/input cost 38.5 % of V13 GPU hours). Part 0 also carries embed_tokens, the final norm and lm_head
# (top.safetensors). Every part carries config/tokenizer files and a qlab manifest (revision + sha256 per file).
# Licence-restricted weights: run only as a PRIVATE kernel; never publish the output.
# Env: QLAB_RS_REPO, QLAB_RS_REV (full commit sha), QLAB_RS_PART (int), QLAB_RS_LAYERS ("a,b" -> layers a..b-1).
import hashlib, json, os, shutil, subprocess, sys, time

OUT = os.environ.get("QLAB_ASSET_OUT", "/kaggle/working")
TMP = os.environ.get("QLAB_RS_TMP", "/tmp/qlab_rs")
REPO = os.environ["QLAB_RS_REPO"]
REV = os.environ["QLAB_RS_REV"]
PART = int(os.environ["QLAB_RS_PART"])
A, B = (int(x) for x in os.environ["QLAB_RS_LAYERS"].split(","))
PIN = ["huggingface_hub==2.6.0", "safetensors==0.8.0"]
META = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "model.safetensors.index.json"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def layer_of(name):
    return int(name.split(".")[2]) if name.startswith("model.layers.") else None


def main():
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", *PIN], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    d = os.path.join(OUT, REPO.replace("/", "__"))
    os.makedirs(os.path.join(d, "layers"), exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    for f in META:
        try:
            p = hf_hub_download(REPO, f, revision=REV, local_dir=TMP)
            shutil.copyfile(p, os.path.join(d, f))
        except Exception as e:                      # generation_config / special_tokens_map may be absent
            print("meta missing", f, repr(e), flush=True)
    wm = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
    want = {k: v for k, v in wm.items() if (layer_of(k) is not None and A <= layer_of(k) < B)
            or (PART == 0 and layer_of(k) is None)}
    per_layer = {}
    for k in want:
        per_layer.setdefault(layer_of(k), set()).add(k)
    shards = sorted(set(want.values()))
    print(f"part {PART}: layers [{A},{B}) + {'top' if PART == 0 else 'no top'}: {len(want)} tensors in {len(shards)} shards",
          flush=True)
    buf, written = {}, []

    def flush_complete():
        for li in sorted(buf, key=lambda x: -1 if x is None else x):
            if set(buf[li]) == per_layer[li]:
                fn = f"layers/L{li:03d}.safetensors" if li is not None else "top.safetensors"
                save_file(buf.pop(li), os.path.join(d, fn), metadata={"repo": REPO, "revision": REV})
                written.append(fn)
                print("wrote", fn, f"{time.time() - t0:.0f}s", flush=True)

    for s in shards:
        t = time.time()
        p = hf_hub_download(REPO, s, revision=REV, local_dir=TMP)
        with safe_open(p, framework="pt") as fh:
            for k in fh.keys():
                if k in want:
                    buf.setdefault(layer_of(k), {})[k] = fh.get_tensor(k).clone()
        os.remove(p)
        print(f"shard {s} done in {time.time() - t:.0f}s", flush=True)
        flush_complete()
    assert not buf, f"incomplete layers: {list(buf)}"
    exp = sorted([f"layers/L{li:03d}.safetensors" for li in range(A, B)] + (["top.safetensors"] if PART == 0 else []))
    assert sorted(written) == exp, (written, exp)
    files = {}
    for root, _, fs in os.walk(d):
        for f in fs:
            rel = os.path.relpath(os.path.join(root, f), d)
            files[rel] = sha256(os.path.join(root, f))
    man = {REPO: {"revision": REV, "format": "qlab-per-layer-v14", "part": PART, "layers": [A, B],
                  "has_top": PART == 0, "files": files}}
    man["_built_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); man["_python"] = sys.version
    json.dump(man, open(os.path.join(OUT, "qlab_assets_manifest.json"), "w"), indent=1)
    shutil.rmtree(TMP, ignore_errors=True)
    tot = sum(os.path.getsize(os.path.join(d, f)) for f in files) / 1e9
    print(f"RESHARD_DONE part {PART} {len(files)} files {tot:.2f} GB in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
