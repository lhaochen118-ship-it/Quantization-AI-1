"""Phase-2 nodes: K07 (incremental codec end-to-end, A07), K09R (seed replication, A10), K09T (runtime, A09).
End-to-end = errors propagate through all layers (attention function 'akv' in sim/inc mode inside the real model)."""
import gc
import json
import os
import random
import time
import torch

from . import data as D
from .model_io import load, run_tf, generate, CTL, logits_stats, forward_hidden
from .quant import Codec, payload_bytes
from .nodes import P, MODELS, TraceRunner, static_calibration, _clean, _sync, _tf32, lmio
from .stream import simulate, evaluate
from .stats import rel_gain

WIKI_VAL = "Salesforce/wikitext/wikitext-2-raw-v1/validation-00000-of-00001.parquet"


def wiki_windows(tok, T, n, smoke):
    """Contiguous non-overlapping WikiText-2 VALIDATION windows (dev PPL only; test split untouched)."""
    if smoke:
        ids = []
        for i in range(n + 2):
            ids += tok.encode(D._smoke_text(500 + i, 6 * T))
    else:
        p = lmio.find_data(WIKI_VAL)
        if p is None:
            lmio.fail(f"missing asset {WIKI_VAL}")
        import pyarrow.parquet as pq
        text = "".join(pq.read_table(p, columns=["text"]).column("text").to_pylist())
        ids = tok.encode(text, add_special_tokens=False)
    out = []
    for i in range(n):
        w = ids[i * (T + 1): (i + 1) * (T + 1)]
        if len(w) < T + 1:
            break
        out.append({"id": f"wiki-val-{T}-{i}", "src": "wikitext2-val", "ids": w})
    if len(out) < n and not smoke:
        lmio.fail(f"only {len(out)} wikitext windows of {T}")
    return out


def retrieval_items(tok, T, n, seed):
    """Synthetic key-value associative lookup at context ~T: many 'key K : value V.' lines, then a question about a
    uniformly drawn key (often in a sealed, quantized block). Scored by teacher-forced exact match of the answer
    tokens (== greedy-decoding exact match)."""
    items = []
    alpha = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    for i in range(n):
        rng = random.Random(seed * 100003 + T * 7 + i)
        lines, pairs = [], []
        q_ids = None
        while True:
            for _ in range(16):
                k = "".join(rng.choice(alpha) for _ in range(6))
                v = str(rng.randint(1000, 9999))
                pairs.append((k, v))
                lines.append(f"key {k} : value {v}.")
            ids = tok.encode("\n".join(lines), add_special_tokens=False)
            if len(ids) >= T - 40:
                break
        qk, qv = pairs[rng.randrange(len(pairs))]
        q_ids = tok.encode("\n".join(lines) + f"\nQuestion: what is the value of key {qk}? Answer:", add_special_tokens=False)
        a_ids = tok.encode(f" {qv}", add_special_tokens=False)
        depth = [p[0] for p in pairs].index(qk) / len(pairs)
        items.append({"id": f"kv-{seed}-{T}-{i}", "src": "synth-kv-retrieval", "prompt": q_ids, "answer": a_ids,
                      "depth": depth})
    return items


def probe_count(c, T):
    """Retained probe queries per layer at the end of a T-token sequence (AKV arms only)."""
    if c.mode != "kivi" or c.arm == "rtn":
        return 0
    from .model_io import StreamCache
    nq = max(0, (T - c.R) // c.B) * c.B
    return int(StreamCache(c)._keep(torch.arange(nq, T)).sum())


def arms_for(cfg, bits, R, G, m):
    names = cfg.get("arms", ["fp", "kivi", "separate", "coupled"])
    lam = float(cfg.get("lam", 0.0))
    out = []
    for n in names:
        if n == "fp":
            out.append((n, Codec("fp")))
        elif n == "kivi":
            out.append((n, Codec("kivi", bits, R=R, group=G)))
        elif n == "coupled_iso":
            out.append((n, Codec("kivi", bits, R=R, group=G, arm="coupled", m=m, isolated=True, lam=lam)))
        else:
            out.append((n, Codec("kivi", bits, R=R, group=G, arm=n, m=m, lam=lam)))
    return out


def _model_dims(model):
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads, hd


def run_k07(cfg, out):
    smoke = bool(cfg.get("smoke"))
    repo = MODELS[cfg.get("model", "M1")]
    model, tok, prov, dev = load(cfg, repo)
    timings = {"model_load_s": prov["load_s"]}
    bits, m = int(cfg.get("bits", 2)), int(cfg.get("m", 16))
    R, G = P(cfg, "R", 128, 64), cfg.get("group", 32)
    T = int(P(cfg, "T", 2048, 192))
    arms = arms_for(cfg, bits, R, G, m)
    L, H, Hkv, hd = _model_dims(model)
    rec = os.path.join(out, f"k07_T{T}.jsonl")
    tasks = []
    for w in wiki_windows(tok, T, P(cfg, "n_ppl", 32, 2), smoke):
        tasks.append(("ppl", w))
    for d in D.docs("dev", P(cfg, "n_c4", 16, 1), T + 1, tok, smoke=smoke, skip=P(cfg, "c4_skip", 160, 3)):
        tasks.append(("c4", d))
    for it in retrieval_items(tok, T, P(cfg, "n_ret", 48, 2), int(cfg.get("seed", 17))):
        tasks.append(("ret", it))
    json.dump([{"kind": k, "id": d["id"], "src": d["src"]} for k, d in tasks], open(os.path.join(out, "docs.json"), "w"))
    t0 = time.time()
    for i, (kind, d) in enumerate(tasks):
        ids = d["ids"] if kind != "ret" else d["prompt"] + d["answer"]
        for name, c in arms:
            if name == "coupled_iso" and kind != "ppl":
                continue
            ts = time.time()
            nll, am, _ = run_tf(model, ids, "sim" if c.mode != "fp" else "ref", c if c.mode != "fp" else None)
            enc = CTL.last_encode_s
            _sync()
            r = {"kind": kind, "doc": d["id"], "src": d["src"], "arm": name, "T": len(ids), "bits": bits, "m": m,
                 "s": round(time.time() - ts, 2), "encode_s": round(enc, 2)}
            if kind == "ret":
                pl, al = len(d["prompt"]), len(d["answer"])
                pred = am[pl - 1: pl - 1 + al].tolist()
                r.update({"correct": int(pred == d["answer"]), "ans_nll": float(nll[pl - 1: pl - 1 + al].sum()),
                          "depth": d["depth"]})
            else:
                tgt = torch.as_tensor(ids[1:], device=am.device)
                r.update({"nll": float(nll.mean()), "top1": float((am[:-1] == tgt).float().mean()), "n_tok": int(tgt.numel())})
            lmio.append_jsonl(rec, r)
        lmio.progress(f"k07_T{T}", i + 1, len(tasks))
    timings["eval_s"] = round(time.time() - t0, 1)
    # packed payload parity (true incremental cache vs one-pass simulation) + leak check
    t1 = time.time()
    # parity in fp32 / TF32 off (bf16 GEMMs differ with chunk shape and flip 2-bit codes; see K02 note)
    model.float()
    _tf32(False)
    prec = os.path.join(out, f"k07_parity_T{T}.jsonl")
    pdocs = [d for k, d in tasks if k == "ppl"][: P(cfg, "n_parity", 2, 1)]
    for d in pdocs:
        ids = d["ids"]
        for name, c in arms:
            if c.mode == "fp" or name == "coupled_iso":
                continue
            ch = P(cfg, "inc_chunk", 256, 40)
            nll_1, am_1, _ = run_tf(model, ids, "sim", c)  # one-pass reference (different GEMM shapes): reported
            nll_s, am_s, _ = run_tf(model, ids, "simc", c, chunk=ch)  # same semantics, identical chunk schedule
            mem = []
            for rep in range(P(cfg, "leak_reps", 3, 2)):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    mem.append(torch.cuda.memory_allocated())
                nll_i, am_i, caches = run_tf(model, ids, "inc", c, chunk=ch)
                pb = sum(cc.persistent_bytes() for cc in caches.values())
                resid = max(cc.fp_tokens() for cc in caches.values())
                par = max(cc.parity_max for cc in caches.values())
                del caches
            fb = payload_bytes(c, len(ids), Hkv, hd, L, probe_queries=probe_count(c, len(ids)), n_q=H)
            lmio.append_jsonl(prec, {"doc": d["id"], "arm": name, "T": len(ids), "precision": "fp32",
                                     "rel_dppl": float(torch.exp(nll_i.mean() - nll_s.mean()) - 1),
                                     "top1_agree": float((am_i == am_s).float().mean()), "parity_max": par,
                                     "reference": "simc_same_chunks",
                                     "onepass_rel_dppl": float(torch.exp(nll_i.mean() - nll_1.mean()) - 1),
                                     "onepass_top1_agree": float((am_i == am_1).float().mean()),
                                     "resid_max": resid, "resid_limit": c.R + c.B, "bytes": pb, "formula_bytes": fb["total"],
                                     "eff_bits": fb["eff_bits"], "mem_alloc_reps": mem,
                                     "leak_bytes": (mem[-1] - mem[0]) if len(mem) > 1 else 0})
    timings["parity_s"] = round(time.time() - t1, 1)
    return timings, prov


def run_k09r(cfg, out):
    """Replication shard for one seed: fresh mechanism-holdout docs (trace protocol of K06, causal probes, primary
    contrast coupled vs strongest same-grid control) + end-to-end retrieval at 2k with seed-specific tasks."""
    seed = int(cfg.get("seed", 17))
    torch.manual_seed(seed)
    tr = TraceRunner(cfg, out)
    bits, m = int(cfg.get("bits", 2)), int(cfg.get("m", tr.m))
    k = {17: 0, 29: 1, 43: 2}.get(seed, 0)
    n = P(cfg, "n_mech", 48, 2)
    skip = P(cfg, "mech_skip", 256, 4) + k * n
    docs = tr.docset("mech", n, skip=skip)
    tr.write_docs(docs)
    c = tr.codec(bits)
    t = time.time()
    clip, calib = static_calibration(tr, c, P(cfg, "n_fit", 8, 1))
    tr.timings["calib_s"] = time.time() - t
    json.dump(calib, open(os.path.join(out, "static_calib.json"), "w"))
    rec = os.path.join(out, f"k09r_s{seed}.jsonl")
    arms = [("rtn", "rtn", {}), ("static_calib", "rtn", {"clip": clip}), ("separate", "separate", {}),
            ("origkey", "origkey", {}), ("coupled", "coupled", {})]
    for i, d in enumerate(docs):
        Qg, K, V = tr.traces(d)
        y = yk = None
        for name, arm, kw in arms:
            s = tr.sim(Qg, K, V, c, arm, m=m, seed=seed, **kw)
            mt, y2, yk2 = tr.ev(Qg, K, V, s, y_ref=y, yk_cache=yk if name not in ("static_calib",) else None)
            if y is None:
                y, yk = y2, yk2
            lmio.append_jsonl(rec, {"part": "trace", "doc": d["id"], "src": d["src"], "arm": name, "seed": seed, "m": m,
                                    "bits": bits, **_clean(mt), "encode_s": round(s["encode_s"], 3),
                                    "future_probe_blocks": sum(int(x["probe_max"] > x["seal"]) for x in s["audit"])})
        lmio.progress(f"k09r_s{seed}_trace", i + 1, len(docs))
    T2 = int(P(cfg, "T_ret", 2048, 192))
    items = retrieval_items(tr.tok, T2, P(cfg, "n_ret", 32, 2), seed)
    R, G = tr.R, tr.G
    for i, it in enumerate(items):
        ids = it["prompt"] + it["answer"]
        for name, cc in arms_for({"arms": ["kivi", "separate", "coupled"], "lam": tr.lam}, bits, R, G, m):
            _, am, _ = run_tf(tr.model, ids, "sim", cc)
            pl, al = len(it["prompt"]), len(it["answer"])
            lmio.append_jsonl(rec, {"part": "ret", "doc": it["id"], "src": it["src"], "arm": name, "seed": seed,
                                    "correct": int(am[pl - 1: pl - 1 + al].tolist() == it["answer"])})
        lmio.progress(f"k09r_s{seed}_ret", i + 1, len(items))
    return tr.finish()


def run_k09t(cfg, out):
    """Runtime pilot of the REFERENCE implementation (python/pytorch, no fused kernel): prefill, seal overhead,
    per-token decode p50/p95, persistent bytes, peak memory. Same backend for every codec."""
    smoke = bool(cfg.get("smoke"))
    repo = MODELS[cfg.get("model", "M1")]
    model, tok, prov, dev = load(cfg, repo)
    bits, m = int(cfg.get("bits", 2)), int(cfg.get("m", 16))
    R, G = P(cfg, "R", 128, 64), cfg.get("group", 32)
    Ts = P(cfg, "Ts", [2048, 8192], [128, 256])
    n_dec = P(cfg, "n_decode", 64, 8)
    reps = P(cfg, "reps", 3, 1)
    arms = arms_for({"arms": ["fp", "kivi", "coupled"], "lam": cfg.get("lam", 0.0)}, bits, R, G, m)
    L, H, Hkv, hd = _model_dims(model)
    rec = os.path.join(out, "k09t.jsonl")
    src = wiki_windows(tok, max(Ts), 1, smoke)[0]["ids"]
    cuda = torch.cuda.is_available()
    sync = (lambda: torch.cuda.synchronize()) if cuda else (lambda: None)
    # warmup (kernel autotune / allocator) on a short prompt, all codecs
    for _, c in arms:
        generate(model, src[: min(Ts)], 2, c, prefill_chunk=P(cfg, "prefill_chunk", 512, 64))
    for T in Ts:
        prompt = src[:T]
        for name, c in arms:
            for rep in range(reps):
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    base_mem = torch.cuda.memory_allocated()
                CTL.reset("inc", c)
                sync()
                t0 = time.time()
                pc = P(cfg, "prefill_chunk", 512, 64)
                h = None
                for c0 in range(0, T, pc):
                    h = forward_hidden(model, prompt[c0:c0 + pc], pos0=c0)
                sync()
                prefill_s = time.time() - t0
                seal_pre = sum(cc.seal_s for cc in CTL.caches.values())
                nxt = int(model.lm_head(h[-1:]).float().argmax(-1))
                lat = []
                for j in range(n_dec):
                    sync()
                    ts = time.time()
                    h = forward_hidden(model, [nxt], pos0=T + j)
                    nxt = int(model.lm_head(h[-1:]).float().argmax(-1))
                    sync()
                    lat.append(time.time() - ts)
                seal_dec = sum(cc.seal_s for cc in CTL.caches.values()) - seal_pre
                pb = sum(cc.persistent_bytes() for cc in CTL.caches.values())
                ws = sum(cc.mir_k.numel() * 4 * 2 for cc in CTL.caches.values() if getattr(cc, "mir_k", None) is not None)
                CTL.reset("ref")
                ls = sorted(lat)
                q = lambda p: ls[min(len(ls) - 1, int(p * len(ls)))]
                lmio.append_jsonl(rec, {"T": T, "arm": name, "rep": rep, "prefill_s": prefill_s, "seal_prefill_s": seal_pre,
                                        "decode_p50_s": q(0.5), "decode_p95_s": q(0.95),
                                        "decode_mean_s": sum(lat) / len(lat), "seal_decode_s": seal_dec,
                                        "persistent_bytes": pb, "decode_workspace_bytes": ws,
                                        "fp16_cache_bytes": 2 * L * Hkv * hd * (T + n_dec) * 2,
                                        "peak_mem_gb": (torch.cuda.max_memory_allocated() - base_mem) / 2 ** 30 if cuda else None})
            lmio.progress("k09t", Ts.index(T) * len(arms) + arms.index((name, c)) + 1, len(Ts) * len(arms))
    return {"model_load_s": prov["load_s"], "backend": "reference pytorch (seal-mask attention), not a fused kernel"}, prov
