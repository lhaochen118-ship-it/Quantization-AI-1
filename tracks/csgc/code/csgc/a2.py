"""A2-01 (gate A-G3): Qwen2.5-0.5B micro-pilot, 2-bit KV, 1K context, fresh docs (8 fit / 8 val / 8 held-out).
Screen only. Arms: rtn, static_calib, sc_separate, csgc, shuffled (identical bytes). PREREG csgc-prereg-v1 §6."""
import json
import os
import shutil
import subprocess
import sys
import time
import torch

from . import codec as C
from . import data as D
from . import model_io as MI
from .quant import Codec, payload_bytes

MODELS = {"Q05": "Qwen/Qwen2.5-0.5B"}


def _lmio():
    sys.path.insert(0, MI.shared_dir())
    import lmio
    return lmio


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")
        f.flush()


def _smoke_docs(tok, T, n):
    import random
    out = {}
    for si, sp in enumerate(D.SPLITS):
        out[sp] = []
        for i in range(n):
            rng = random.Random(100 * si + i)
            txt = " ".join(rng.choice(["the", "cache", "key", "value", "model", "river", "seven"]) for _ in range(T))
            out[sp].append({"id": D.h16(txt), "src": f"smoke-{sp}", "ids": tok.encode(txt)[: T + 1]})
    return out


def run_a2(cfg, out):
    """Multi-GPU (owner 2026-12-13, L4x4): one worker per visible GPU, each with its own model copy. Workers start
    first (model load overlaps the parent's doc selection), then claim units from a file queue (os.rename, LPT order):
    phase 1 = per-fit-doc calibration errors, barrier (parent sums them in doc order -> clip, bit-identical to the
    serial loop), phase 2 = per-doc traces / per-arm NLL / bs parity. Outputs are merged in the serial order.
    With one GPU the same units run in-process (identical code path)."""
    smoke = bool(cfg.get("smoke"))
    lmio = _lmio()
    t_all = time.time()
    tm = {}
    pc = dict(C.PREREG_V1)
    T = int(cfg.get("T", 1024 if not smoke else 256))
    if smoke:
        pc.update(R=int(cfg.get("R", 64)), m_fit=4, m_val=4)
    n = int(cfg.get("n_per_split", 8 if not smoke else 2))
    nw = _n_workers(cfg)
    par = os.path.join(out, "_par")
    shutil.rmtree(par, ignore_errors=True)
    for d in ("q1/todo", "q2/todo", "claimed", "parts"):
        os.makedirs(os.path.join(par, d))
    procs = {}
    for w in range(1, nw):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if smoke else str(w), QTRI_A2_WORKER=str(w),
                   BS_CACHE=os.path.join(par, f"bs_cache_w{w}.json"), OMP_NUM_THREADS=_threads(nw))
        procs[w] = subprocess.Popen([sys.executable, "-m", "csgc.a2", json.dumps(cfg), out], env=env,
                                    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if nw > 1:
        torch.set_num_threads(int(_threads(nw)))
    try:
        return _parent(cfg, out, par, procs, nw, smoke, lmio, t_all, tm, pc, T, n)
    finally:
        for p_ in procs.values():
            if p_.poll() is None:
                p_.kill()


def _parent(cfg, out, par, procs, nw, smoke, lmio, t_all, tm, pc, T, n):
    model, tok, prov, dev = MI.load(cfg, MODELS[cfg.get("model", "Q05")])
    model.requires_grad_(False)                          # inference only: no autograd graph through W_O
    tm["model_load_s"] = prov["load_s"]
    print(f"QTRI_PROGRESS load 1/1 {time.time() - t_all:.0f}", flush=True)
    frozen = json.load(open(os.path.join(os.path.dirname(__file__), "frozen_splits.json")))
    old = set(frozen["old_akv_doc_ids"])
    if smoke:
        sp, scan = _smoke_docs(tok, T, n), {"smoke": True}
        frozen_ok = True
    else:
        path = lmio.find_data(D.C4_FILE)
        if path is None:
            lmio.fail(f"missing asset {D.C4_FILE}")
        sp, scan = D.select_docs(path, tok, T, n, exclude=old)
        frozen_ok = all([x["id"] for x in sp[s]] == [x["id"] for x in frozen["splits"][s]] for s in D.SPLITS)
        if not frozen_ok:
            lmio.fail("fresh split does not reproduce frozen_splits.json ids (data/tokenizer drift)")
    all_ids = [x["id"] for s in D.SPLITS for x in sp[s]]
    json.dump({"scan": scan, "splits": {s: [{"id": x["id"], "src": x["src"]} for x in sp[s]] for s in D.SPLITS},
               "frozen_ids_match": frozen_ok, "old_overlap": len(set(all_ids) & old)},
              open(os.path.join(out, "docs.json"), "w"), indent=1)
    extra = []
    if not smoke:
        wp = lmio.find_data(D.WIKI_FILE)
        if wp is not None:
            extra += D.wiki_windows(wp, tok, T, n)
    extra += D.synth_kv(n, T, tok)
    evald = sp["heldout"] + extra
    ctx = {"model": model, "pc": pc, "clip": None, "sp": sp, "evald": evald, "T": T, "t_all": t_all}
    # ---- phase 1: static calibration on FIT docs only, one unit per document
    t = time.time()
    u1 = [("calib", i) for i in range(len(sp["fit"]))]
    _enqueue(par, "q1", u1)
    _atomic_save({"sp": sp, "evald": evald, "pc": pc, "T": T}, os.path.join(par, "shared.pt"))
    _work(ctx, par, "q1", 0)
    p1 = _collect(ctx, par, u1, procs)
    clip, cinfo = C.calib_select([{tuple(float(x) for x in k.split("|")): v.to(dev) for k, v in p1[_uname(u)]["errs"].items()}
                                  for u in u1])
    json.dump(dict(cinfo, fit_docs=[x["id"] for x in sp["fit"]], bs_used=[b for u in u1 for b in p1[_uname(u)]["bs"]]),
              open(os.path.join(out, "static_calib.json"), "w"))
    tm["calib_s"] = round(time.time() - t, 1)
    print(f"QTRI_PROGRESS calib 1/1 {time.time() - t_all:.0f}", flush=True)
    # ---- phase 2: per-doc traces (val + held-out), per-arm end-to-end NLL, bs parity
    t = time.time()
    ctx["clip"] = clip
    u2 = _make_units(sp)
    _enqueue(par, "q2", u2)
    _atomic_save(clip, os.path.join(par, "clip.pt"))
    _work(ctx, par, "q2", 0)
    p2 = _collect(ctx, par, u2, procs)
    rcs = {w: p_.wait() for w, p_ in procs.items()}
    tm.update(phase2_s=round(time.time() - t, 1), workers=nw, worker_rc=rcs)
    with open(os.path.join(out, "unit_walls.csv"), "w") as f:
        f.write("unit,worker,wall_s\n")
        for u, pr in [(u, p1) for u in u1] + [(u, p2) for u in u2]:
            f.write(f"{_uname(u)},{pr[_uname(u)]['worker']},{pr[_uname(u)]['wall_s']}\n")
    # ---- merge in the canonical (single-process) order
    rec = os.path.join(out, "a2_traces.jsonl")
    for split in ("val", "heldout"):
        for di in range(len(sp[split])):
            for r in p2[_uname(("trace", split, di))]["rows"]:
                _append(rec, r)
    h0 = p2[_uname(("trace", "heldout", 0))]
    keep, fut = h0["keep"], h0["fut"]
    nrec = os.path.join(out, "a2_nll.jsonl")
    for arm in ("fp",) + C.ARMS:
        pa = p2[_uname(("nll", arm))]
        for r in pa["rows"]:
            _append(nrec, r)
        _append(os.path.join(out, "a2_nll_audit.jsonl"), pa["audit"])
    bsp = p2[_uname(("bsparity",))]
    shutil.rmtree(par, ignore_errors=True)
    layers = model.model.layers
    cod = Codec("kivi", pc["bits"], B=pc["B"], R=pc["R"], group=pc["group"])
    L, Hkv = len(layers), model.config.num_key_value_heads
    hd = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
    pb = payload_bytes(cod, T, Hkv, hd, L)
    viol = sum(json.loads(x)["probe_violations"] for x in open(rec)) + \
        sum(json.loads(x).get("probe_violations", 0) for x in open(os.path.join(out, "a2_nll_audit.jsonl")))
    inv = {"payload_bytes": {a: pb for a in C.ARMS}, "payload_identical": True,
           "pack_parity_max": max(v["pack_parity"] for v in keep.values()), "probe_violations": viol,
           "future_maxdiff": fut["maxdiff"], "future_acc_mismatch": fut["acc_mismatch"],
           "old_overlap": len(set(all_ids) & old), "frozen_ids_match": frozen_ok, "workers": nw,
           "split_overlap": len(all_ids) - len(set(all_ids)),
           "bs_parity": {k: bsp[k] for k in ("bs_capture_used", "bs_nll_used", "trace_maxabs", "code_mismatch_frac",
                                             "nll_rel_maxdiff")},
           "probe_workspace_bytes_per_pending_block": (pc["m_fit"] + pc["m_val"]) * (model.config.num_attention_heads // Hkv) * hd * 2 * Hkv * L,
           "prereg": pc}
    json.dump(inv, open(os.path.join(out, "a2_invariants.json"), "w"), indent=1, default=float)
    tm["total_s"] = round(time.time() - t_all, 1)
    return tm, prov


# ----------------------------------------------------------------------------------------------- multi-GPU units
def _n_workers(cfg):
    """One worker per visible GPU (L4x4 -> 4, RTX PRO 6000 -> 1); cfg['workers'] overrides (CPU tests)."""
    if cfg.get("workers"):
        return int(cfg["workers"])
    if cfg.get("smoke") or not torch.cuda.is_available():
        return 1
    return max(1, torch.cuda.device_count())


def _threads(nw):
    return str(max(1, (os.cpu_count() or 4) // nw))     # no BLAS oversubscription across workers (lesson Q20)


def _make_units(sp):
    """LPT order (heaviest first): simulated-cache NLL per arm, held-out doc 0 (+future test), docs, bs parity, fp NLL."""
    u = [("nll", a) for a in C.ARMS] + [("trace", "heldout", 0)]
    u += [("trace", s, i) for s in ("val", "heldout") for i in range(len(sp[s])) if (s, i) != ("heldout", 0)]
    return u + [("bsparity",), ("nll", "fp")]


def _uname(u):
    return "_".join(str(x) for x in u)


def _part(par, u):
    return os.path.join(par, "parts", _uname(u) + ".pt")


def _atomic_save(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _enqueue(par, q, units):
    for i, u in enumerate(units):
        json.dump(list(u), open(os.path.join(par, q, "todo", f"{i:03d}_{_uname(u)}.json"), "w"))


def _do(ctx, par, u, wid):
    t = time.time()
    res = _run_unit(ctx, u)
    res.update(worker=wid, wall_s=round(time.time() - t, 2))
    _atomic_save(res, _part(par, u))
    print(f"QTRI_PROGRESS unit {_uname(u)} w{wid} {time.time() - ctx['t_all']:.0f}", flush=True)


def _work(ctx, par, q, wid):
    """Claim units atomically (os.rename todo -> claimed; HMM-OPS-49) until the queue is empty."""
    qd = os.path.join(par, q, "todo")
    while True:
        todo = sorted(os.listdir(qd))
        if not todo:
            return
        for f in todo:
            dst = os.path.join(par, "claimed", f"{q}__w{wid}__{f}")
            try:
                os.rename(os.path.join(qd, f), dst)
            except FileNotFoundError:
                continue
            _do(ctx, par, tuple(json.load(open(dst))), wid)
            break


def _collect(ctx, par, units, procs, poll=0.5):
    """Barrier: wait for every unit's part; a unit claimed by a worker that has exited is re-run here."""
    while True:
        missing = [u for u in units if not os.path.exists(_part(par, u))]
        if not missing:
            return {_uname(u): torch.load(_part(par, u), map_location="cpu", weights_only=False) for u in units}
        claimed = {}
        for f in os.listdir(os.path.join(par, "claimed")):
            claimed[f.split("__", 2)[2].split("_", 1)[1][:-5]] = int(f.split("__")[1][1:])
        for u in missing:
            w = claimed.get(_uname(u))
            if w is None or (w in procs and procs[w].poll() is not None):
                rc = procs[w].poll() if w in procs else None
                print(f"QTRI_WARN unit {_uname(u)} of worker {w} (rc={rc}) re-run on worker 0", flush=True)
                _do(ctx, par, u, 0)
        time.sleep(poll)


def _wait_file(path, poll=0.5, limit=4 * 3600):
    t, ppid = time.time(), os.getppid()
    while not os.path.exists(path):
        if os.getppid() != ppid or time.time() - t > limit:
            sys.exit(5)                                  # parent gone: never linger
        time.sleep(poll)


@torch.no_grad()
def _run_unit(ctx, u):
    model, pc, clip, sp, T = ctx["model"], ctx["pc"], ctx["clip"], ctx["sp"], ctx["T"]
    if u[0] == "calib":                   # one fit document: errors for every grid cell (summed in doc order by the parent)
        trs, bs_used = MI.capture(model, [sp["fit"][int(u[1])]], T, key="csgc-a2-capture")
        return {"errs": {f"{k[0]}|{k[1]}": v for k, v in C.calib_errors(*trs[0], pc).items()}, "bs": bs_used}
    if u[0] == "trace":
        split, di = u[1], int(u[2])
        d = sp[split][di]
        trs, bs_used = MI.capture(model, [d], T, key="csgc-a2-capture")
        Qg, K, V = trs[0]
        Wo = [l.self_attn.o_proj.weight.float() for l in model.model.layers]
        first = split == "heldout" and di == 0
        rows, keep, y_ref = [], {}, None
        for arm in C.ARMS:
            sim = C.simulate(Qg, K, V, arm, pc, clip=None if arm == "rtn" else clip, store_codes=first)
            mt, y = C.evaluate(Qg, K, V, sim, Wo=Wo, y_ref=y_ref)
            y_ref = y
            mt.pop("_lh")
            au = sim["audit"]
            rows.append({"doc": d["id"], "src": d["src"], "split": split, "arm": arm, **mt, "encode_s": round(sim["encode_s"], 3),
                         "accepted": sum(a["accepted"] for a in au), "inst_blocks": sum(a["n_inst"] for a in au),
                         "moves": sum(a["moves"] for a in au), "probe_violations": sum(int(a["probe_max"] > a["seal"]) for a in au),
                         "bs_capture": bs_used})
            if first:
                keep[arm] = {"pack_parity": C.pack_parity(sim["codes"], pc["bits"])}
        res = {"rows": rows}
        if first:                        # future perturbation on this held-out doc (block 3) for every corrected arm
            fut = {"maxdiff": 0.0, "acc_mismatch": 0}
            for arm in ("sc_separate", "csgc", "shuffled"):
                a = C.simulate(Qg, K, V, arm, pc, clip=clip, store_codes=True)
                if len(a["blocks"]) > 4:
                    s3 = a["blocks"][3][2]
                    g = torch.Generator().manual_seed(3)
                    Q2, K2, V2 = Qg.clone(), K.clone(), V.clone()
                    Q2[..., s3 + 1:, :] = torch.randn(Q2[..., s3 + 1:, :].shape, generator=g).to(Q2.device)
                    K2[..., s3 + 1:, :] *= -1.0
                    V2[..., s3 + 1:, :] += 1.0
                    c = C.simulate(Q2, K2, V2, arm, pc, clip=clip, store_codes=True)
                    for bi in range(4):
                        fut["maxdiff"] = max(fut["maxdiff"], float((a["codes"][bi]["vcode"] - c["codes"][bi]["vcode"]).abs().max()),
                                             float((a["codes"][bi]["kcode"] - c["codes"][bi]["kcode"]).abs().max()))
                        fut["acc_mismatch"] += int(a["audit"][bi].get("acc_mask") != c["audit"][bi].get("acc_mask"))
            res.update(keep=keep, fut=fut)
        return res
    if u[0] == "nll":
        arm, evald = u[1], ctx["evald"]
        fp, _, _ = MI.nll_docs(model, evald, T, mode="ref", key="csgc-a2-nll")    # cheap; recomputed per unit
        if arm == "fp":
            res, st = fp, {}
        else:
            res, _, st = MI.nll_docs(model, evald, T, mode="sim", arm=arm, cfg=pc, clip=None if arm == "rtn" else clip,
                                     key="csgc-a2-nll")
        rows = []
        for d, r_, f_ in zip(evald, res, fp):
            row = {"doc": d["id"], "src": d["src"], "arm": arm, "nll": float(r_["nll"].mean()),
                   "top1_agree_fp": float((r_["argmax"] == f_["argmax"]).float().mean())}
            if "answer_mask" in d:
                m = torch.tensor(d["answer_mask"][1:T + 1], dtype=torch.bool)[: r_["argmax"].numel()]
                tg = torch.tensor(d["ids"][1:T + 1])[: m.numel()]
                row["retrieval_acc"] = float((r_["argmax"][: m.numel()][m] == tg[m]).float().mean()) if m.any() else None
            rows.append(row)
        return {"rows": rows, "audit": {"arm": arm, **st}}
    if u[0] == "bsparity":               # bs=1 vs the batch actually used, on 2 held-out docs (traces + static_calib NLL)
        two = sp["heldout"][:2]
        tr1, _ = MI.capture(model, two, T, key="csgc-a2-bs1", max_bs=1)
        trB, bsB = MI.capture(model, two, T, key="csgc-a2-capture")
        mism, tot, tmax = 0, 0, 0.0
        for (q1, k1, v1), (qb, kb, vb) in zip(tr1, trB):
            tmax = max(tmax, float((k1 - kb).abs().max()), float((v1 - vb).abs().max()), float((q1 - qb).abs().max()))
            s1 = C.simulate(q1, k1, v1, "csgc", pc, clip=clip, store_codes=True)
            sb = C.simulate(qb, kb, vb, "csgc", pc, clip=clip, store_codes=True)
            for c1, cb in zip(s1["codes"], sb["codes"]):
                for k in ("kcode", "vcode"):
                    mism += int((c1[k] != cb[k]).sum())
                    tot += c1[k].numel()
        n1, _, _ = MI.nll_docs(model, two, T, mode="sim", arm="static_calib", cfg=pc, clip=clip, key="csgc-a2-bs1", max_bs=1)
        nB, bsN, _ = MI.nll_docs(model, two, T, mode="sim", arm="static_calib", cfg=pc, clip=clip, key="csgc-a2-nll")
        nrel = max(abs(float(a["nll"].mean()) / float(b["nll"].mean()) - 1) for a, b in zip(n1, nB))
        return {"bs_capture_used": bsB, "bs_nll_used": bsN, "trace_maxabs": tmax, "code_mismatch_frac": mism / max(tot, 1),
                "nll_rel_maxdiff": nrel}
    raise ValueError(f"unknown unit {u}")


def _worker_main(cfg, out):
    """Worker w>=1: own model copy on its own GPU; shared state and clip from the parent; same queues."""
    wid = int(os.environ["QTRI_A2_WORKER"])
    par = os.path.join(out, "_par")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model, tok, prov, dev = MI.load(cfg, MODELS[cfg.get("model", "Q05")])
    model.requires_grad_(False)
    _wait_file(os.path.join(par, "shared.pt"))
    sh = torch.load(os.path.join(par, "shared.pt"), map_location=dev, weights_only=False)
    ctx = {"model": model, "pc": sh["pc"], "clip": None, "sp": sh["sp"], "evald": sh["evald"], "T": sh["T"],
           "t_all": time.time()}
    _work(ctx, par, "q1", wid)
    _wait_file(os.path.join(par, "clip.pt"))
    ctx["clip"] = torch.load(os.path.join(par, "clip.pt"), map_location=dev, weights_only=False)
    _work(ctx, par, "q2", wid)


if __name__ == "__main__":
    _worker_main(json.loads(sys.argv[1]), sys.argv[2])
