"""Descriptor EXTRACTION task for the L4x4 runner (multi-GPU replacement of the single-process dump notebooks nb15/nb16/
k02-k04/k13; guide research/reports/HUONG_DAN_L4x4.md sections 4-5; fixes A33/R16 by construction).
A task = one dataset; parts = image lists (one per output file `<tag>.npy`); a unit = a contiguous chunk of one part.
Each image is decoded ONCE (aspect kept, long side DECODE_LONG px, or a fixed `decode_size` for mixed-size datasets) and
every model consumes the same uint8 batch, resized ON GPU to its own official input:
    netvlad / cosplace : the decoded native-aspect size (A33: these CNNs are evaluated at full / native resolution)
    salad / megaloc / dinov2 : 322 x 322      mixvpr : 320 x 320
Batch size: measured per worker by an automatic probe (bs = 8, 16, 32, ... on the real decode size and the real model set,
until OOM or this worker's VRAM share (1-HEADROOM)*VRAM/WPG is exceeded; smallest bs within 3 % of peak images/s);
any OOM during the run splits the batch in two instead of failing. BF16 autocast except NetVLAD (FP32, as the original
dumps), kept only if BF16-vs-FP32 min cosine >= 0.999 and nearest neighbours agree on real images (logged per model).
Outputs (merge): dump/<model>/<tag>.npy (float16, L2-normalised), rows in the part's item order; coverage checked.
cfg: {"kind": "extract", "task_id", "slug" (path substring of the image dataset), "key_depth" (1: file stem; 2: parent
dir + stem), "key_digits" (stem reduced to its integer, e.g. Nordland frames), "models": [...], "decode_size": [H, W]|None,
"parts": [{"tag": str, "items": [key, ...]}], "path_filter": optional substring every image path must contain,
"model_size": optional {model: [H, W] | None} overriding MODEL_SIZE for THIS task only (e.g. netvlad/cosplace at 322x322
as the standard 322-px dumps; absent = MODEL_SIZE, behaviour unchanged), "out_name": optional {model: folder} writing
dump/<folder>/ instead of dump/<model>/ (multi-scale variants, e.g. megaloc at 518x518 -> megaloc518; absent = unchanged)}"""
import os, json, time
import numpy as np

KIND = "extract"; NEEDS_LG = False
DECODE_LONG = 640
MODEL_SIZE = {"salad": (322, 322), "megaloc": (322, 322), "dinov2": (322, 322), "mixvpr": (320, 320),
              "netvlad": None, "cosplace": None, "boq": (322, 322)}                     # None = decoded native-aspect size
BF16_EXCLUDE = {"netvlad"}                                         # never BF16 (may still use TF32 if verified)


def model_size(cfg, name):
    """Model input size for a task: cfg["model_size"][name] if the task overrides it, else MODEL_SIZE[name]
    (None = the decoded native-aspect size)."""
    ov = (cfg or {}).get("model_size") or {}
    if name in ov: return None if ov[name] is None else tuple(int(v) for v in ov[name])
    return MODEL_SIZE.get(name)


def key(cfg, d, f):
    stem = os.path.splitext(f)[0]
    if cfg.get("key_digits"):
        dg = "".join(ch for ch in stem if ch.isdigit()); stem = str(int(dg)) if dg else stem
    if cfg.get("key_depth", 1) == 2:
        return os.path.basename(d.rstrip("/")) + "/" + stem
    return stem


def accept(cfg, d, f):
    if not f.lower().endswith((".jpg", ".jpeg", ".png")): return False
    if cfg.get("slug") and cfg["slug"] not in d: return False
    if cfg.get("path_filter") and cfg["path_filter"] not in d: return False
    return "/sources" not in d and "/checkpoints" not in d


def needed(cfg):
    return {k for p in cfg["parts"] for k in p["items"]}


def make_units(task_id, cfg, unit_imgs=768, smoke=False):
    units = []
    for pi, p in enumerate(cfg["parts"]):
        n = len(p["items"]); per = 32 if smoke else cfg.get("unit_imgs", unit_imgs)
        for s in range(0, n, per):
            e = min(n, s + per)
            units.append({"task": task_id, "uid": f"{task_id}-{pi:03d}-{s:07d}", "part": pi, "rows": [s, e],
                          "cost": (e - s) * 0.02 * len(cfg["models"])})
            if smoke: break
    return units


# ------------------------------------------------------------------ worker side
def _find(root, pred, depth=5):
    for d, subs, fs in os.walk(root):
        if d.count(os.sep) - root.count(os.sep) >= depth: subs[:] = []
        if pred(d, subs, fs): return d
    return None


def build_model(name, dev):
    import sys, torch
    if os.environ.get("EXTRACT_FAKE"):       # local CPU test: deterministic tiny CNN with the right output layout
        torch.manual_seed(len(name)); net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, stride=4), torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten()).eval().to(dev)
        return lambda x: net(x)
    inp = "/kaggle/input"
    bundle = _find(inp, lambda d, s, f: "checkpoints" in s and "sources" in s)
    if name in ("salad", "dinov2"):
        for sub in ("salad", "dinov2", ""):
            p = os.path.join(bundle, "sources", sub) if sub else os.path.join(bundle, "sources")
            if os.path.isdir(p) and p not in sys.path: sys.path.insert(0, p)
    if name == "salad":                      # serizba/salad helper, released dino_salad.ckpt (8448-d) — as nb15
        from models import helper
        bb = helper.get_backbone("dinov2_vitb14", {"num_trainable_blocks": 4, "return_token": True, "norm_layer": True})
        ag = helper.get_aggregator("SALAD", {"num_channels": 768, "num_clusters": 64, "cluster_dim": 128, "token_dim": 256})
        sd = torch.load(os.path.join(bundle, "checkpoints", "dino_salad.ckpt"), map_location="cpu"); sd = sd.get("state_dict", sd)
        bb.load_state_dict({k[9:]: v for k, v in sd.items() if k.startswith("backbone.")}, strict=False)
        ag.load_state_dict({k[11:]: v for k, v in sd.items() if k.startswith("aggregator.")}, strict=False)
        m = torch.nn.Sequential(); m.bb = bb; m.ag = ag; m.eval().to(dev)
        return lambda x: m.ag(m.bb(x))
    if name == "dinov2":                     # CLS ⊕ mean patch token (naive feature, F24) — as nb15
        vit_base = __import__("dinov2.models.vision_transformer", fromlist=["vit_base"]).vit_base
        vit = vit_base(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)
        sd = torch.load(os.path.join(bundle, "checkpoints", "dinov2_vitb14_pretrain.pth"), map_location="cpu")
        vit.load_state_dict(sd.get("state_dict", sd), strict=False); vit.eval().to(dev)
        def fwd(x):
            f = vit.forward_features(x); return torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], 1)
        return fwd
    if name == "boq":                        # BoQ (Ali-bey CVPR'24), DINOv2-B/14 + BoQ 12288-d, release dinov2_12288.pth, 322x322
        for sub in ("dinov2", ""):           # dataset boq-weights: boq.py + dinov2_12288.pth (no internet / torch.hub)
            p = os.path.join(bundle, "sources", sub) if sub else os.path.join(bundle, "sources")
            if os.path.isdir(p) and p not in sys.path: sys.path.insert(0, p)
        broot = _find(inp, lambda d, s, f: "dinov2_12288.pth" in f and "boq.py" in f)
        if broot not in sys.path: sys.path.insert(0, broot)
        return _build_boq(broot, dev)
    wroot = _find(inp, lambda d, s, f: "vpr_extra.py" in f)          # vpr-descriptor-weights: mixvpr/cosplace/netvlad/megaloc
    if wroot not in sys.path: sys.path.insert(0, wroot)
    import vpr_extra
    return vpr_extra.BUILDERS[name](wroot, dev)


def _build_boq(broot, dev):
    """Official BoQ architecture (hubconf get_trained_boq('dinov2', 12288)) with the DINOv2 ViT-B/14 built from local
    sources instead of torch.hub; the checkpoint holds every weight (backbone.dino.*, aggregator.*): strict load."""
    import torch
    from boq import BoQ
    vit_base = __import__("dinov2.models.vision_transformer", fromlist=["vit_base"]).vit_base

    class Dino(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.dino = vit_base(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)
            self.out_channels = self.dino.embed_dim

        def forward(self, x):
            B, _, H, W = x.shape; x = self.dino.prepare_tokens_with_masks(x)
            for blk in self.dino.blocks: x = blk(x)
            x = x[:, 1:]; return x.permute(0, 2, 1).reshape(B, x.shape[2], H // 14, W // 14)

    m = torch.nn.Module(); m.backbone = Dino()
    m.aggregator = BoQ(in_channels=768, proj_channels=384, num_queries=64, num_layers=2, row_dim=12288 // 384)
    sd = torch.load(os.path.join(broot, "dinov2_12288.pth"), map_location="cpu"); sd = sd.get("state_dict", sd)
    m.load_state_dict(sd, strict=True); m.eval().to(dev)
    return lambda x: m.aggregator(m.backbone(x))[0]


class State:
    pass


def prepare(cfg, ctx):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    st = State(); st.cfg = cfg; st.idx = ctx["index"][cfg["task_id"]]
    st.dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True          # fixed shapes per (size, model) -> autotuned kernels are reused
    _set_mode("fp32")                              # TRUE FP32 by default (PyTorch enables TF32 convs by default!)
    if "models" not in ctx:                        # build every model ONCE per worker (shared by all tasks)
        ctx["models"] = {}
    for n in cfg["models"]:
        if n not in ctx["models"]:
            t = time.time(); ctx["models"][n] = build_model(n, st.dev)
            print(f"[{ctx['worker']}] built {n} in {time.time() - t:.0f}s", flush=True)
    if "pool" not in ctx:                          # persistent decode threads (PIL releases the GIL while decoding /
        nw = max(2, int(os.environ.get("CV_THREADS", "4")))     # resizing): no per-unit process start-up
        ctx["pool"] = ThreadPoolExecutor(nw); ctx["asm"] = ThreadPoolExecutor(2)
    ctx.setdefault("prec", {}); ctx.setdefault("bs", {}); ctx.setdefault("sizes", {})
    st.models = ctx["models"]; st.prec = ctx["prec"]; st.bs = ctx["bs"]; st.sizes = ctx["sizes"]
    st.pool, st.asm = ctx["pool"], ctx["asm"]; st.worker = ctx["worker"]; st.job = os.environ["HMMJOB_DIR"]
    return st


def _set_mode(mode):
    """fp32 = true FP32; tf32 = TF32 tensor cores for FP32 matmul/conv; bf16 handled by autocast (TF32 off)."""
    import torch
    t = mode == "tf32"
    torch.backends.cuda.matmul.allow_tf32 = t; torch.backends.cudnn.allow_tf32 = t


def _decode_size(st, part, paths=None):
    """ONE decode size per PART (cfg decode_size, else the first readable image of the part: long side 640, multiple of
    16). Per part, not per unit, so the output never depends on how the part was cut into units."""
    if st.cfg.get("decode_size"): return tuple(st.cfg["decode_size"])
    key = (st.cfg["task_id"], part["tag"])
    if key not in st.sizes:
        from PIL import Image
        for k in part["items"]:
            p = st.idx.get(k)
            if not p: continue
            try:
                w, h = Image.open(p).size; break
            except Exception:
                continue
        else:
            w, h = 640, 480
        sc = DECODE_LONG / max(w, h)
        st.sizes[key] = (max(16, int(round(h * sc / 16)) * 16), max(16, int(round(w * sc / 16)) * 16))
    return st.sizes[key]


def _decode(path, size):
    from PIL import Image
    try:
        im = Image.open(path).convert("RGB").resize((size[1], size[0]), Image.BILINEAR); return np.asarray(im), 1
    except Exception:
        return np.zeros((size[0], size[1], 3), np.uint8), 0


def _batches(st, paths, size, bs, depth=3):
    """Ordered uint8 NCHW batches decoded by the persistent thread pool, `depth` batches ahead. The LAST batch is
    zero-padded to `bs` (eval-mode networks process images independently -> padded rows are dropped, outputs exact;
    every batch has the same shape, so cudnn.benchmark never re-tunes). Pinned on CUDA for async H2D.
    Yields (x_uint8 [bs,3,H,W], start_row, n_valid, n_unreadable)."""
    import torch
    from collections import deque
    pin = st.dev == "cuda"

    def assemble(fs, n):
        arr = np.zeros((bs, size[0], size[1], 3), np.uint8); bad = 0
        for r, f in enumerate(fs):
            a, ok = f.result(); arr[r] = a; bad += 1 - ok
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()   # NHWC -> NCHW (one copy, in a helper thread)
        return (x.pin_memory() if pin else x), bad
    q = deque()
    for s0 in range(0, len(paths), bs):
        fs = [st.pool.submit(_decode, p, size) for p in paths[s0:s0 + bs]]
        q.append((s0, len(fs), st.asm.submit(assemble, fs, len(fs))))
        if len(q) > depth:
            s1, n1, fut = q.popleft(); x, bad = fut.result(); yield x, s1, n1, bad
    while q:
        s1, n1, fut = q.popleft(); x, bad = fut.result(); yield x, s1, n1, bad


_NORM = {}


def _prep_dev(xg, size):
    """uint8 batch already on the device -> float, bilinear-antialias resize to the model input, ImageNet norm."""
    import torch, torch.nn.functional as F
    dev = xg.device
    if dev not in _NORM:
        _NORM[dev] = (torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1),
                      torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1))
    m, s = _NORM[dev]; x = xg.float().div_(255)
    if size is not None and tuple(x.shape[-2:]) != tuple(size):
        x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return ((x - m) / s).contiguous()


def _prep(xu8, size, dev):                      # kept for tests / single use
    return _prep_dev(xu8.to(dev, non_blocking=True), size)


# ------------------------------------------------------------------ precision, batch probe, OOM safety
HEADROOM = float(os.environ.get("EXTRACT_HEADROOM", "0.10"))    # keep 10 % of this worker's VRAM share free
BS_START, BS_CAP = 8, int(os.environ.get("EXTRACT_BS_CAP", "1024"))
SAT = 0.97                                                      # smallest batch reaching 97 % of peak throughput
GAIN_STOP = 1.03                                                # stop doubling once a doubling gains < 3 %


def choose_batch(table, sat=SAT):
    """table {bs: images/s} of the batches that FIT -> smallest bs with ips >= sat * max (pure, unit-tested)."""
    best = max(table.values())
    return min(b for b, v in table.items() if v >= sat * best)


def _fallback_bs(size):                       # rule used on CPU / when probing is disabled (R16: batch ~ 1/pixels)
    return max(4, int(48 * 322 * 322 / (size[0] * size[1])))


def _run_models(st, xu8, models):
    """ONE host->device copy per batch, ONE resize per distinct input size (SALAD/MegaLoc/DINOv2 share 322x322),
    each model in its own verified mode. Returns {model: float16 tensor ON THE DEVICE} (no per-model sync)."""
    import torch, torch.nn.functional as F
    xg = xu8.to(st.dev, non_blocking=True); cache = {}; out = {}
    for n in models:
        sz = model_size(getattr(st, "cfg", None), n) or tuple(xg.shape[-2:])
        if sz not in cache: cache[sz] = _prep_dev(xg, sz)
        mode = st.prec[n][0] if n in st.prec else "fp32"; _set_mode(mode)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
            out[n] = F.normalize(st.models[n](cache[sz]).float(), dim=1).half()
    _set_mode("fp32")
    return out


def _forward_safe(st, xu8, models):
    """Forward every model; on CUDA OOM split the batch in two and retry (recursively), so one oversized batch never
    kills a unit. Returns ({model: float16 device tensor}, n_splits)."""
    import torch
    try:
        return _run_models(st, xu8, models), 0
    except torch.cuda.OutOfMemoryError:
        if xu8.shape[0] == 1: raise
        torch.cuda.empty_cache(); h = xu8.shape[0] // 2
        a, ka = _forward_safe(st, xu8[:h], models); b, kb = _forward_safe(st, xu8[h:], models)
        return {n: torch.cat([a[n], b[n]]) for n in models}, ka + kb + 1


def _agree(y_ref, y):
    """(min cosine, nearest-neighbour agreement inside the batch) between two L2-normalised descriptor sets."""
    c = float((y_ref * y).sum(1).min())
    if len(y) <= 2: return c, 1.0
    a, b = y_ref @ y_ref.T, y @ y.T; a.fill_diagonal_(-9); b.fill_diagonal_(-9)
    return c, float((a.argmax(1) == b.argmax(1)).float().mean())


def _ensure_precision(st, xu8, models):
    """Fastest mode that is numerically equivalent to TRUE FP32 on real images, once per model per worker:
    ladder bf16 -> tf32 -> fp32; a mode is accepted iff min cosine >= 0.999 AND every image keeps its nearest
    neighbour. NetVLAD never tries bf16 (VLAD residual sums, as the original dumps). CPU -> fp32."""
    import torch, torch.nn.functional as F
    for n in models:
        if n in st.prec: continue
        sz = model_size(getattr(st, "cfg", None), n) or tuple(xu8.shape[-2:])
        x = _prep(xu8, sz, st.dev); tried = []
        with torch.inference_mode():
            _set_mode("fp32"); y32 = F.normalize(st.models[n](x).float(), dim=1)
            chosen = ("fp32", 1.0, 1.0)
            if st.dev == "cuda":
                ladder = (["bf16"] if n not in BF16_EXCLUDE else []) + (["tf32"] if torch.cuda.get_device_capability()[0] >= 8 else [])
                for mode in ladder:
                    _set_mode(mode)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
                        y = F.normalize(st.models[n](x).float(), dim=1)
                    _set_mode("fp32"); c, nn = _agree(y32, y); tried.append([mode, round(c, 5), nn])
                    if c >= 0.999 and nn == 1.0:
                        chosen = (mode, c, nn); break
        st.prec[n] = chosen
        print(f"[{st.worker}] {n}: mode {chosen[0]} (tried {tried}, {len(x)} real images)", flush=True)


def _probe_batch(st, size, models):
    """Measure images/s of ALL models of the task together for bs = 8, 16, 32, ... on a random uint8 batch of the decode
    size (throughput does not depend on pixel content); stop at OOM, when the peak reserved memory of this process
    exceeds its share (1-HEADROOM)*VRAM/WPG, or when a doubling gains < 3 % (saturated). Choose the smallest batch
    within 3 % of the best throughput."""
    import torch
    if st.dev == "cpu" and not os.environ.get("EXTRACT_PROBE_CPU"):
        return _fallback_bs(size), {"rule": "cpu_fallback"}
    wpg = max(1, int(os.environ.get("WPG", "1")))
    total = torch.cuda.get_device_properties(0).total_memory if st.dev == "cuda" else 64 * 2**30
    budget = (1 - HEADROOM) * total / wpg
    table, peaks, bs, stop = {}, {}, BS_START, "cap"
    cap = BS_CAP if st.dev == "cuda" else min(BS_CAP, 32)
    while bs <= cap:
        try:
            if st.dev == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            x = torch.randint(0, 256, (bs, 3, size[0], size[1]), dtype=torch.uint8, device=st.dev)
            with torch.inference_mode():
                _run_models(st, x, models)                                   # warm-up (cudnn autotune)
                if st.dev == "cuda": torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(2): _run_models(st, x, models)
                if st.dev == "cuda": torch.cuda.synchronize()
            ips = 2 * bs / (time.perf_counter() - t)
            peak = torch.cuda.max_memory_reserved() if st.dev == "cuda" else 0
            del x
            if peak > budget: stop = "memory_share"; break                   # does not fit this worker's share
            table[bs], peaks[bs] = round(ips, 1), round(peak / 2**30, 2)
            if bs // 2 in table and ips < GAIN_STOP * table[bs // 2]: stop = "saturated"; break
            bs *= 2
        except torch.cuda.OutOfMemoryError:
            stop = "oom"; break
    if st.dev == "cuda": torch.cuda.empty_cache()
    if not table:
        return BS_START // 2, {"rule": "nothing_fits", "budget_gb": round(budget / 2**30, 2)}
    b = choose_batch(table)
    info = {"rule": "probe", "ips": table, "peak_reserved_gb": peaks, "budget_gb": round(budget / 2**30, 2), "wpg": wpg,
            "stop": stop, "chosen": b}
    print(f"[{st.worker}] batch probe {size}: {table} img/s, peak GB {peaks}, budget {info['budget_gb']} GB, stop {stop} -> bs {b}", flush=True)
    return b, info


def run_unit(st, unit, hb):
    import torch
    part = st.cfg["parts"][unit["part"]]; s, e = unit["rows"]
    paths = [st.idx.get(k) for k in part["items"][s:e]]
    missing = sum(p is None for p in paths); paths = [p or "" for p in paths]
    size = _decode_size(st, part); models = list(st.cfg["models"]); probe_info = None
    if any(n not in st.prec for n in models):                   # precision first (the probe runs in the chosen modes)
        xs, _, _, _ = next(_batches(st, paths[:16], size, min(16, len(paths))))
        _ensure_precision(st, xs, models)
    key = f"{size[0]}x{size[1]}|{','.join(models)}"
    if st.cfg.get("model_size"):                                # overridden input sizes change the memory profile
        key += "|" + ",".join(f"{m}:{model_size(st.cfg, m)}" for m in models)
    if key not in st.bs:
        st.bs[key], probe_info = _probe_batch(st, size, models)
    bs = st.bs[key]; n = e - s
    out = {m: None for m in models}; bad = 0; splits = 0; t0 = time.time()
    with torch.inference_mode():
        for xu8, r0, nv, b_bad in _batches(st, paths, size, bs):
            bad += b_bad
            ys, k = _forward_safe(st, xu8, models); splits += k
            for m, y in ys.items():                              # stays on the device: no sync per batch / model
                if out[m] is None: out[m] = torch.empty((n, y.shape[1]), dtype=torch.float16, device=y.device)
                out[m][r0:r0 + nv] = y[:nv]
            hb(done=min(r0 + nv, n), total=n)
        out = {m: t.cpu().numpy() for m, t in out.items()}      # ONE device->host copy per model per unit
    if splits:                                                  # an OOM happened despite the probe: halve for next units
        st.bs[key] = max(1, bs // 2); print(f"[{st.worker}] OOM splits {splits} -> batch {st.bs[key]}", flush=True)
    for m, a in out.items():
        assert a is not None and np.isfinite(a.astype(np.float32)).all(), (unit["uid"], m)
    np.savez(os.path.join(st.job, "parts", unit["uid"] + ".npz"), **out)
    sec = time.time() - t0
    return {"rows": [s, e], "part": unit["part"], "unreadable": bad,
            "missing": missing, "size": list(size), "batch": bs, "oom_splits": splits, "probe": probe_info,
            "img_per_s": round(n / max(sec, 1e-6), 1),
            "precision": {m: [v[0], round(v[1], 5), v[2]] for m, v in st.prec.items()}, "sec": sec}


def merge(task_id, cfg, parts):
    job = os.environ["HMMJOB_DIR"]; OUT = os.environ.get("HMMJOB_OUT", "/kaggle/working")
    chk = {"parts": {}, "missing": 0, "dup": 0, "unreadable": 0, "images_not_found": 0, "oom_splits": 0,
           "batch_probe": {}, "precision": {}, "img_per_s_median": None}
    for p in parts:
        chk["oom_splits"] += p.get("oom_splits", 0)
        if p.get("probe"): chk["batch_probe"][f"{p.get('worker', '?')}|{p['size'][0]}x{p['size'][1]}"] = p["probe"]
        chk["precision"].update(p.get("precision", {}))
    if parts: chk["img_per_s_median"] = float(np.median([p.get("img_per_s", 0) for p in parts]))
    by_part = {}
    for p in parts:
        by_part.setdefault(p["part"], []).append(p)
    for pi, pdef in enumerate(cfg["parts"]):
        n = len(pdef["items"]); cover = np.zeros(n, int); arr = {}
        for p in sorted(by_part.get(pi, []), key=lambda q: q["rows"][0]):
            s, e = p["rows"]; cover[s:e] += 1; chk["unreadable"] += p["unreadable"]; chk["images_not_found"] += p["missing"]
            uid = f"{task_id}-{pi:03d}-{s:07d}"; z = np.load(os.path.join(job, "parts", uid + ".npz"))
            for m in cfg["models"]:
                arr.setdefault(m, np.zeros((n, z[m].shape[1]), np.float16))[s:e] = z[m]
        miss, dup = int((cover == 0).sum()), int((cover > 1).sum()); chk["missing"] += miss; chk["dup"] += dup
        chk["parts"][pdef["tag"]] = {"n": n, "missing": miss, "dup": dup}
        for m, a in arr.items():                                  # every written row must be finite and unit-norm
            nrm = np.linalg.norm(a.astype(np.float32), axis=1); covered = cover > 0
            dev_ = float(np.abs(nrm[covered] - 1).max()) if covered.any() else 0.0
            chk["parts"][pdef["tag"]].setdefault("max_norm_dev", {})[m] = round(dev_, 5)
            if dev_ > 1e-2: chk["norm_fail"] = chk.get("norm_fail", 0) + 1
        if miss == 0 and not chk.get("norm_fail"):
            for m, a in arr.items():
                on = (cfg.get("out_name") or {}).get(m, m)       # optional output descriptor name (multi-scale: megaloc518)
                os.makedirs(os.path.join(OUT, "dump", on), exist_ok=True); np.save(os.path.join(OUT, "dump", on, pdef["tag"] + ".npy"), a)
    return f"extract_{task_id}.json", {"task": task_id, "models": cfg["models"], "check": chk}, chk
