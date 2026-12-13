"""A2-01 (gate A-G3): Qwen2.5-0.5B micro-pilot, 2-bit KV, 1K context, fresh docs (8 fit / 8 val / 8 held-out).
Screen only. Arms: rtn, static_calib, sc_separate, csgc, shuffled (identical bytes). PREREG csgc-prereg-v1 §6."""
import json
import os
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
    smoke = bool(cfg.get("smoke"))
    lmio = _lmio()
    t_all = time.time()
    tm = {}
    pc = dict(C.PREREG_V1)
    T = int(cfg.get("T", 1024 if not smoke else 256))
    if smoke:
        pc.update(R=int(cfg.get("R", 64)), m_fit=4, m_val=4)
    n = int(cfg.get("n_per_split", 8 if not smoke else 2))
    model, tok, prov, dev = MI.load(cfg, MODELS[cfg.get("model", "Q05")])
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
    layers = model.model.layers
    Wo = [l.self_attn.o_proj.weight.float() for l in layers]
    # ---- static calibration on FIT docs only
    t = time.time()
    fit_tr, bs_fit = MI.capture(model, sp["fit"], T, key="csgc-a2-capture")
    clip, cinfo = C.static_calibration(fit_tr, pc)
    del fit_tr
    json.dump(dict(cinfo, fit_docs=[x["id"] for x in sp["fit"]], bs_used=bs_fit), open(os.path.join(out, "static_calib.json"), "w"))
    tm["calib_s"] = round(time.time() - t, 1)
    print(f"QTRI_PROGRESS calib 1/1 {time.time() - t_all:.0f}", flush=True)
    # ---- trace-level primary metric on val + held-out docs (all arms, per doc)
    rec = os.path.join(out, "a2_traces.jsonl")
    t = time.time()
    keep = None
    for split in ("val", "heldout"):
        trs, bs_used = MI.capture(model, sp[split], T, key="csgc-a2-capture")
        for di, (d, (Qg, K, V)) in enumerate(zip(sp[split], trs)):
            y_ref = None
            for arm in C.ARMS:
                sim = C.simulate(Qg, K, V, arm, pc, clip=None if arm == "rtn" else clip,
                                 store_codes=(split == "heldout" and di == 0))
                mt, y = C.evaluate(Qg, K, V, sim, Wo=Wo, y_ref=y_ref)
                y_ref = y
                mt.pop("_lh")
                au = sim["audit"]
                r = {"doc": d["id"], "src": d["src"], "split": split, "arm": arm, **mt, "encode_s": round(sim["encode_s"], 3),
                     "accepted": sum(a["accepted"] for a in au), "inst_blocks": sum(a["n_inst"] for a in au),
                     "moves": sum(a["moves"] for a in au), "probe_violations": sum(int(a["probe_max"] > a["seal"]) for a in au),
                     "bs_capture": bs_used}
                _append(rec, r)
                if split == "heldout" and di == 0:
                    keep = keep or {}
                    keep[arm] = {"pack_parity": C.pack_parity(sim["codes"], pc["bits"])}
            if split == "heldout" and di == 0:
                keep["_trace"] = (Qg, K, V)
            print(f"QTRI_PROGRESS traces_{split} {di + 1}/{len(trs)} {time.time() - t_all:.0f}", flush=True)
        del trs
    tm["trace_eval_s"] = round(time.time() - t, 1)
    # ---- future perturbation on one held-out doc (block 3) for every corrected arm
    Qg, K, V = keep.pop("_trace")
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
    del Qg, K, V
    # ---- end-to-end NLL (errors propagate across layers): held-out C4, WikiText-2 windows, retrieval docs
    t = time.time()
    extra = []
    if not smoke:
        wp = lmio.find_data(D.WIKI_FILE)
        if wp is not None:
            extra += D.wiki_windows(wp, tok, T, n)
    extra += D.synth_kv(n, T, tok)
    evald = sp["heldout"] + extra
    nrec = os.path.join(out, "a2_nll.jsonl")
    fp, _, _ = MI.nll_docs(model, evald, T, mode="ref", key="csgc-a2-nll")
    for arm in ("fp",) + C.ARMS:
        if arm == "fp":
            res, st = fp, {}
        else:
            res, used, st = MI.nll_docs(model, evald, T, mode="sim", arm=arm, cfg=pc, clip=None if arm == "rtn" else clip,
                                        key="csgc-a2-nll")
        for d, r_, f_ in zip(evald, res, fp):
            row = {"doc": d["id"], "src": d["src"], "arm": arm, "nll": float(r_["nll"].mean()),
                   "top1_agree_fp": float((r_["argmax"] == f_["argmax"]).float().mean())}
            if "answer_mask" in d:
                m = torch.tensor(d["answer_mask"][1:T + 1], dtype=torch.bool)[: r_["argmax"].numel()]
                tg = torch.tensor(d["ids"][1:T + 1])[: m.numel()]
                row["retrieval_acc"] = float((r_["argmax"][: m.numel()][m] == tg[m]).float().mean()) if m.any() else None
            _append(nrec, row)
        _append(os.path.join(out, "a2_nll_audit.jsonl"), {"arm": arm, **st})
        print(f"QTRI_PROGRESS nll {arm} {time.time() - t_all:.0f}", flush=True)
    tm["nll_s"] = round(time.time() - t, 1)
    # ---- batch-size parity: bs=1 vs the batch actually used, on 2 held-out docs (traces + static_calib NLL)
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
    cod = Codec("kivi", pc["bits"], B=pc["B"], R=pc["R"], group=pc["group"])
    L, Hkv = len(layers), model.config.num_key_value_heads
    hd = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
    pb = payload_bytes(cod, T, Hkv, hd, L)
    viol = sum(json.loads(x)["probe_violations"] for x in open(rec)) + \
        sum(json.loads(x).get("probe_violations", 0) for x in open(os.path.join(out, "a2_nll_audit.jsonl")))
    inv = {"payload_bytes": {a: pb for a in C.ARMS}, "payload_identical": True,
           "pack_parity_max": max(v["pack_parity"] for v in keep.values()), "probe_violations": viol,
           "future_maxdiff": fut["maxdiff"], "future_acc_mismatch": fut["acc_mismatch"],
           "old_overlap": len(set(all_ids) & old), "frozen_ids_match": frozen_ok,
           "split_overlap": len(all_ids) - len(set(all_ids)),
           "bs_parity": {"bs_capture_used": bsB, "bs_nll_used": bsN, "trace_maxabs": tmax,
                         "code_mismatch_frac": mism / max(tot, 1), "nll_rel_maxdiff": nrel},
           "probe_workspace_bytes_per_pending_block": (pc["m_fit"] + pc["m_val"]) * (model.config.num_attention_heads // Hkv) * hd * 2 * Hkv * L,
           "prereg": pc}
    json.dump(inv, open(os.path.join(out, "a2_invariants.json"), "w"), indent=1, default=float)
    tm["total_s"] = round(time.time() - t_all, 1)
    return tm, prov
