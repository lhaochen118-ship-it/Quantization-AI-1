"""Wave-2 trace nodes (dev only, no final test): K13 bitwidth matrix, K14 mechanistic factorial, K15 anchor design,
K17 GQA / post-W_O interaction diagnostics. All reuse the K05/K06 trace protocol (one model load, traces once/doc)."""
import json
import os
import time
import torch

from .nodes import P, TraceRunner, static_calibration, _clean, _sync, lmio
from .quant import Codec


def _row(rec, d, name, s, mt, **kw):
    lmio.append_jsonl(rec, {"doc": d["id"], "src": d["src"], "arm": name, **kw, **_clean(mt),
                            "encode_s": round(s["encode_s"], 3), "moves": s["moves"],
                            "future_probe_blocks": sum(int(x["probe_max"] > x["seal"]) for x in s["audit"]
                                                       if x["policy"] != "oracle")})


def _dev_docs(tr, cfg, skip_real=224):
    return tr.docset("dev", P(cfg, "n_dev", 48, 2), skip=P(cfg, "dev_skip", skip_real, 4)) + \
        tr.docset("synth", P(cfg, "n_synth", 16, 1), seed=int(cfg.get("seed", 43)))


def run_k13(cfg, out):
    """Bitwidth sensitivity (one shard per bit-width): rtn / static / separate / origkey / coupled, identical metadata."""
    tr = TraceRunner(cfg, out)
    bits, m = int(cfg["bits"]), int(cfg.get("m", tr.m))
    docs = _dev_docs(tr, cfg)
    tr.write_docs(docs)
    c = tr.codec(bits)
    clip, calib = static_calibration(tr, c, P(cfg, "n_fit", 8, 1))
    json.dump(calib, open(os.path.join(out, f"static_calib_b{bits}.json"), "w"))
    rec = os.path.join(out, f"k13_b{bits}.jsonl")
    arms = [("rtn", "rtn", {}), ("static_calib", "rtn", {"clip": clip}), ("separate", "separate", {}),
            ("origkey", "origkey", {}), ("coupled", "coupled", {})]
    for i, d in enumerate(docs):
        Qg, K, V = tr.traces(d)
        y = yk = None
        for name, arm, kw in arms:
            s = tr.sim(Qg, K, V, c, arm, m=m, **kw)
            mt, y2, yk2 = tr.ev(Qg, K, V, s, y_ref=y, yk_cache=None if name == "static_calib" else yk)
            if y is None:
                y, yk = y2, yk2
            _row(rec, d, name, s, mt, bits=bits, m=m)
        lmio.progress(f"k13_b{bits}", i + 1, len(docs))
    return tr.finish()


def run_k14(cfg, out):
    """Mechanistic factorial at fixed bytes: true target vs shuffled, unconditioned (separate), original-key,
    lambda grid, ridge warm start, direct joint STE, and a code-move budget (1 vs 3 sweeps)."""
    tr = TraceRunner(cfg, out)
    bits, m = int(cfg.get("bits", 2)), int(cfg.get("m", tr.m))
    docs = _dev_docs(tr, cfg)
    tr.write_docs(docs)
    c = tr.codec(bits)
    rec = os.path.join(out, f"k14_b{bits}.jsonl")
    arms = [("rtn", "rtn", {}), ("separate", "separate", {}), ("origkey", "origkey", {}), ("coupled", "coupled", {}),
            ("coupled_sw1", "coupled", {"sweeps": 1}), ("separate_sw1", "separate", {"sweeps": 1}),
            ("coupled_l0.01", "coupled", {"lam": 0.01}), ("coupled_l0.1", "coupled", {"lam": 0.1}),
            ("shuffled", "shuffled", {}), ("ridgepolish", "ridgepolish", {}),
            ("joint", "joint", {"joint_steps": tr.joint_steps})]
    for i, d in enumerate(docs):
        Qg, K, V = tr.traces(d)
        y = yk = None
        for name, arm, kw in arms:
            s = tr.sim(Qg, K, V, c, arm, m=m, **kw)
            mt, y2, yk2 = tr.ev(Qg, K, V, s, y_ref=y, yk_cache=None if arm == "joint" else yk)
            if y is None:
                y, yk = y2, yk2
            _row(rec, d, name, s, mt, bits=bits, m=m)
        lmio.progress(f"k14_b{bits}", i + 1, len(docs))
    return tr.finish()


def run_k15(cfg, out):
    """Causal anchor design on dev: m x residual window R x probe policy (causal-linspace, stride, random, historical).
    Probe-state bytes differ by design and are reported (stride keeps ~m queries; linspace keeps the window)."""
    tr = TraceRunner(cfg, out)
    bits = int(cfg.get("bits", 2))
    ms = P(cfg, "ms", [8, 16, 32], [4, 8])
    Rs = P(cfg, "Rs", [64, 128, 256], [32, 64])
    pols = cfg.get("policies", ["causal", "stride", "random", "historical"])
    docs = _dev_docs(tr, cfg)
    tr.write_docs(docs)
    rec = os.path.join(out, f"k15_b{bits}.jsonl")
    for i, d in enumerate(docs):
        Qg, K, V = tr.traces(d)
        for R in Rs:
            c = Codec("kivi", bits, B=tr.B, R=R, group=tr.G)
            s0 = tr.sim(Qg, K, V, c, "rtn")
            mt0, y, yk = tr.ev(Qg, K, V, s0, t_eval0=max(Rs) + tr.B)  # common eval window across R
            _row(rec, d, "rtn", s0, mt0, bits=bits, R=R, m=0, policy="none")
            for m in ms:
                for pol in pols:
                    for arm in ("separate", "coupled"):
                        if pol != "causal" and arm == "separate":
                            continue
                        s = tr.sim(Qg, K, V, c, arm, m=m, policy=pol)
                        mt, _, _ = tr.ev(Qg, K, V, s, y_ref=y, yk_cache=yk, t_eval0=max(Rs) + tr.B)
                        _row(rec, d, arm, s, mt, bits=bits, R=R, m=m, policy=pol)
        lmio.progress("k15", i + 1, len(docs))
    return tr.finish()


def _k17_setup(tr, cfg):
    bits, m = int(cfg.get("bits", 2)), int(cfg.get("m", tr.m))
    tr.model.requires_grad_(False)                       # inference only: no autograd graph through W_O
    return {"bits": bits, "m": m, "c": tr.codec(bits), "Wo": [l.self_attn.o_proj.weight.float() for l in tr.model.model.layers]}


@torch.no_grad()
def _k17_doc(tr, ctx, d):
    from .attn import mixed_attention
    bits, m, c, Wo = ctx["bits"], ctx["m"], ctx["c"], ctx["Wo"]
    Qg, K, V = tr.traces(d)
    L, Hkv, g, T, hd = Qg.shape
    sims = {a: tr.sim(Qg, K, V, c, a, m=m) for a in ("rtn", "separate", "coupled")}
    t0 = sims["rtn"]["blocks"][0][2] + 1
    q, qpos = Qg[..., t0:, :], torch.arange(t0, T, device=K.device)
    y = mixed_attention(q, K, V, q_pos=qpos)
    yk = mixed_attention(q, K, V, kq=sims["rtn"]["Kw"], q_pos=qpos, seal=sims["rtn"]["seal"])
    rows = []
    for a, s in sims.items():
        yq = mixed_attention(q, K, V, kq=s["Kw"], vq=s["Vw"], q_pos=qpos, seal=s["seal"])
        r = {"doc": d["id"], "src": d["src"], "arm": a, "bits": bits, "m": m, "layers": []}
        for l in range(L):
            H = Hkv * g
            to_tok = lambda x: x[l].reshape(H, -1, hd).transpose(0, 1)  # [Tq, H, d]
            e, a_, b_, yy = to_tok(yq - y), to_tok(yk - y), to_tok(yq - yk), to_tok(y)
            W = Wo[l].reshape(Wo[l].shape[0], H, hd)  # [hidden, H, d]
            proj = lambda x: torch.einsum("thd,ohd->tho", x, W)  # per-head projected [Tq, H, hidden]
            pe, pa, pb, py = proj(e), proj(a_), proj(b_), proj(yy)
            sig_p = py.sum(1).pow(2).sum()
            r["layers"].append({
                "head_local": float(e.pow(2).sum() / yy.pow(2).sum()),
                "projected": float(pe.sum(1).pow(2).sum() / sig_p),
                "cancel_ratio": float(pe.sum(1).pow(2).sum() / pe.pow(2).sum().clamp_min(1e-30)),
                "proj_cross": float(2 * (pa.sum(1) * pb.sum(1)).sum() / sig_p),
                "gqa_cross_within_group": float(2 * (a_ * b_).sum() / yy.pow(2).sum())})
        rows.append(r)
    return rows


def run_k17(cfg, out):
    """GQA shared-head conflict and post-W_O interaction: head-local vs projected (o_proj) error, cross-head
    cancellation ratio ||sum_h e_h W_h||^2 / sum_h ||e_h W_h||^2, for rtn / separate / coupled.
    Documents are independent -> spread over every visible GPU (owner 2026-12-13, L4x4); rows merged in doc order."""
    return _doc_parallel(cfg, out, "k17", lambda tr: _dev_docs(tr, cfg), _k17_setup, _k17_doc,
                         f"k17_b{int(cfg.get('bits', 2))}.jsonl")


# ----------------------------------------------------------------------------------------------- multi-GPU documents
_PER_DOC = {"k17": (_k17_setup, _k17_doc)}


def _n_workers(cfg):
    if cfg.get("workers"):
        return int(cfg["workers"])
    if cfg.get("smoke") or not torch.cuda.is_available():
        return 1
    return max(1, torch.cuda.device_count())


def _atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _do(tr, ctx, par, i, d, fn, wid, t_all):
    t = time.time()
    rows = fn(tr, ctx, d)
    _atomic_save({"rows": rows, "worker": wid, "wall_s": round(time.time() - t, 2)}, os.path.join(par, "parts", f"{i:05d}.pt"))
    print(f"QTRI_PROGRESS doc {i} w{wid} {time.time() - t_all:.0f}", flush=True)


def _work(tr, ctx, par, docs, fn, wid, t_all):
    """Claim documents atomically (os.rename todo -> claimed; HMM-OPS-49) until none is left."""
    while True:
        todo = sorted(os.listdir(os.path.join(par, "todo")))
        if not todo:
            return
        for f in todo:
            try:
                os.rename(os.path.join(par, "todo", f), os.path.join(par, "claimed", f"w{wid}_{f}"))
            except FileNotFoundError:
                continue
            i = int(f)
            _do(tr, ctx, par, i, docs[i], fn, wid, t_all)
            break


def _doc_parallel(cfg, out, node, make_docs, setup, fn, rec_name):
    """Parent = worker 0. Workers 1..n-1 start FIRST (their model load overlaps the parent's), each loads its own
    model copy on its own GPU, waits for the parent's doc list, then claims documents. A document claimed by a worker
    that died is re-run by the parent. With one GPU this is the plain serial loop."""
    import shutil
    import subprocess
    import sys
    t_all = time.time()
    nw = _n_workers(cfg)
    par = os.path.join(out, "_par")
    shutil.rmtree(par, ignore_errors=True)
    for d in ("todo", "claimed", "parts"):
        os.makedirs(os.path.join(par, d))
    thr = str(max(1, (os.cpu_count() or 4) // nw))     # no BLAS oversubscription (lesson Q20)
    procs = {}
    for w in range(1, nw):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if cfg.get("smoke") else str(w), QTRI_DOC_WORKER=str(w),
                   QTRI_DOC_NODE=node, BS_CACHE=os.path.join(par, f"bs_cache_w{w}.json"), OMP_NUM_THREADS=thr)
        procs[w] = subprocess.Popen([sys.executable, "-m", "akv.nodes3", json.dumps(cfg), out], env=env,
                                    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        if nw > 1:
            torch.set_num_threads(int(thr))
        tr = TraceRunner(cfg, out)
        docs = make_docs(tr)
        tr.write_docs(docs)
        ctx = setup(tr, cfg)
        for i in range(len(docs)):
            open(os.path.join(par, "todo", f"{i:05d}"), "w").close()
        _atomic_save(docs, os.path.join(par, "docs.pt"))
        _work(tr, ctx, par, docs, fn, 0, t_all)
        while True:                                          # barrier; re-run documents of dead workers
            missing = [i for i in range(len(docs)) if not os.path.exists(os.path.join(par, "parts", f"{i:05d}.pt"))]
            if not missing:
                break
            owner = {int(f.split("_", 1)[1]): int(f.split("_", 1)[0][1:]) for f in os.listdir(os.path.join(par, "claimed"))}
            for i in missing:
                w = owner.get(i)
                if w is None or (w in procs and procs[w].poll() is not None):
                    print(f"QTRI_WARN doc {i} of worker {w} re-run on worker 0", flush=True)
                    _do(tr, ctx, par, i, docs[i], fn, 0, t_all)
            time.sleep(0.5)
        rcs = {w: p_.wait() for w, p_ in procs.items()}
        rec = os.path.join(out, rec_name)
        walls = ["doc,worker,wall_s"]
        for i in range(len(docs)):
            pt = torch.load(os.path.join(par, "parts", f"{i:05d}.pt"), map_location="cpu", weights_only=False)
            for r in pt["rows"]:
                lmio.append_jsonl(rec, r)
            walls.append(f"{i},{pt['worker']},{pt['wall_s']}")
        open(os.path.join(out, "doc_walls.csv"), "w").write("\n".join(walls) + "\n")
        shutil.rmtree(par, ignore_errors=True)
        tm, prov = tr.finish()
        tm.update(workers=nw, worker_rc=rcs, parallel_wall_s=round(time.time() - t_all, 1))
        return tm, prov
    finally:
        for p_ in procs.values():
            if p_.poll() is None:
                p_.kill()


def _worker_main(cfg, out):
    wid, node = int(os.environ["QTRI_DOC_WORKER"]), os.environ["QTRI_DOC_NODE"]
    setup, fn = _PER_DOC[node]
    par = os.path.join(out, "_par")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    tr = TraceRunner(cfg, out)
    ppid, t0 = os.getppid(), time.time()
    while not os.path.exists(os.path.join(par, "docs.pt")):
        if os.getppid() != ppid or time.time() - t0 > 4 * 3600:
            raise SystemExit(5)                              # parent gone: never linger
        time.sleep(0.5)
    docs = torch.load(os.path.join(par, "docs.pt"), map_location="cpu", weights_only=False)
    _work(tr, setup(tr, cfg), par, docs, fn, wid, time.time())


if __name__ == "__main__":
    import sys
    _worker_main(json.loads(sys.argv[1]), sys.argv[2])
