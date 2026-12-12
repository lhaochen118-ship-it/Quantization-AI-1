"""lmio — shared, algorithm-free infrastructure for the three clean-room tracks (CDQ/AKV/REQ).
Asset discovery (offline Kaggle kernel outputs), model loading, data file lookup, hashing, run metadata.
NO quantization / method logic here (clean-room contract, tracks/CONTRACT.md)."""
import os, glob, json, hashlib, time, sys, tempfile

INPUT_ROOT = os.environ.get("QTRI_INPUT_ROOT", "/kaggle/input")
_T0 = time.time()


def _roots():
    return sorted(os.path.dirname(m) for m in glob.glob(INPUT_ROOT + "/**/qtri_assets_manifest.json", recursive=True))


def find_data(rel):
    """rel = '<hf_repo>/<file>' e.g. 'allenai/c4/en/c4-train.00000-of-01024.json' -> absolute path or None."""
    owner, name, *rest = rel.split("/")
    sub = os.path.join(f"{owner}__{name}", *rest)
    for r in _roots():
        p = os.path.join(r, sub)
        if os.path.exists(p):
            return p
    return None


def find_model(repo):
    """Directory holding the full HF snapshot of `repo`. Multi-part assets (e.g. qmoe-p0/p1) are merged into a temp
    dir of symlinks. Returns None if absent (caller must fail with QTRI_JOB_FAILED missing asset on GPU)."""
    key = repo.replace("/", "__")
    parts = [os.path.join(r, key) for r in _roots() if os.path.isdir(os.path.join(r, key))]
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    merged = os.path.join(tempfile.gettempdir(), "qtri_merged", key)
    os.makedirs(merged, exist_ok=True)
    for p in parts:
        for f in os.listdir(p):
            dst = os.path.join(merged, f)
            if not os.path.exists(dst):
                os.symlink(os.path.join(p, f), dst)
    return merged


def find_prev(job_id):
    """out/ dir of an earlier job mounted via kernel_sources (same account), else None."""
    for m in glob.glob(INPUT_ROOT + "/**/out/meta.json", recursive=True):
        try:
            if json.load(open(m)).get("job_id") == job_id:
                return os.path.dirname(m)
        except (OSError, ValueError):
            pass
    return None


def sha256_file(p, n=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def sha16(x):
    if isinstance(x, str):
        x = x.encode("utf-8", "ignore")
    return hashlib.sha256(x).hexdigest()[:16]


def manifest_revision(repo):
    for r in _roots():
        try:
            man = json.load(open(os.path.join(r, "qtri_assets_manifest.json")))
        except (OSError, ValueError):
            continue
        if repo in man:
            return man[repo].get("revision")
    return None


def load_model(repo, dtype="bfloat16", device="cuda", attn=None, allow_hub=False, **kw):
    """(model, tokenizer, provenance). Loads straight to `device` (device_map) to avoid CPU staging (QL-A40)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src = find_model(repo)
    if src is None:
        if not allow_hub:
            raise FileNotFoundError(f"missing asset {repo}")
        src = repo
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(src)
    args = dict(dtype=getattr(torch, dtype))
    if attn:
        args["attn_implementation"] = attn
    if device not in (None, "cpu"):
        args["device_map"] = device
    args.update(kw)
    model = AutoModelForCausalLM.from_pretrained(src, **args).eval()
    prov = {"repo": repo, "src": "asset" if src != repo else "hub", "revision": manifest_revision(repo),
            "dtype": dtype, "device": str(device), "load_s": round(time.time() - t0, 1),
            "config_sha": sha16(json.dumps(model.config.to_dict(), sort_keys=True, default=str))}
    print(f"QTRI_LOAD {repo} {prov['load_s']}s", flush=True)
    return model, tok, prov


def iter_jsonl(path, limit=None, field="text"):
    with open(path) as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            yield json.loads(line)[field] if field else json.loads(line)


def env_info():
    import platform
    info = {"python": platform.python_version(), "host_cpus": os.cpu_count(), "kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))}
    try:
        import torch, transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception as e:  # noqa: BLE001
        info["err"] = repr(e)[:200]
    return info


def peak_vram_gb():
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0
    except Exception:  # noqa: BLE001
        return None


def progress(phase, i, n):
    print(f"QTRI_PROGRESS {phase} {i}/{n} {time.time() - _T0:.0f}", flush=True)


def append_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
        f.flush()


def write_meta(out, cfg, timings, status="DONE", extra=None):
    """Write out/meta.json LAST (orchestrator treats its presence + status DONE as success)."""
    arts = {}
    for p in sorted(glob.glob(os.path.join(out, "**", "*"), recursive=True)):
        if os.path.isfile(p) and not p.endswith("meta.json"):
            arts[os.path.relpath(p, out)] = sha256_file(p)
    meta = {"status": status, "node": cfg.get("node"), "job_id": cfg.get("job_id"), "cfg": cfg, "env": env_info(),
            "timings": timings, "wall_s": round(time.time() - _T0, 1), "peak_vram_gb": peak_vram_gb(), "artifacts": arts,
            "code_sha": os.environ.get("QTRI_CODE_SHA"), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if extra:
        meta.update(extra)
    tmp = os.path.join(out, "meta.json.tmp")
    json.dump(meta, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, os.path.join(out, "meta.json"))
    return meta


def fail(msg):
    print(f"QTRI_JOB_FAILED {msg}", flush=True)
    sys.exit(1)
