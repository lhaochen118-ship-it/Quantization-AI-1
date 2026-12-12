"""GPU nodes K02-K06 (one model load per shard; traces captured once per doc and reused by every arm)."""
import json
import os
import sys
import time
import torch

from . import data as D
from .attn import group_q, mixed_attention
from .model_io import (load, run_tf, generate, capture, use_akv, CTL, quantize_seq, _shared_dir, chunk_schedule)
from .quant import Codec, payload_bytes
from .stream import simulate, evaluate, metrics_from, DISCRETE

sys.path.insert(0, _shared_dir())
import lmio  # noqa: E402

MODELS = {"M0": "Qwen/Qwen2.5-0.5B", "M1": "Qwen/Qwen2.5-1.5B", "M2": "unsloth/Llama-3.2-3B"}


def P(cfg, key, real, smoke):
    return cfg.get(key, smoke if cfg.get("smoke") else real)


def _jsonl(out, name):
    return os.path.join(out, name)


def _clean(m):
    return {k: v for k, v in m.items() if not k.startswith("_")}


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _set_impl(model, name):
    try:
        model.set_attn_implementation(name)
    except Exception:
        model.config._attn_implementation = name


# ================================================================================================ K02 (A02)
def _tf32(on):
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = on
        torch.backends.cudnn.allow_tf32 = on
    torch.set_float32_matmul_precision("high" if on else "highest")


@torch.no_grad()
def run_parity(model, docs, ctxs, codecs, cfg, rec, dev, n_kv, hd, nl, R, n_parity):
    from .model_io import logits_stats
    for di, d in enumerate(docs):
        for T in ctxs:
            ids = d["ids"][: T + 1]
            _set_impl(model, "sdpa")
            x = torch.as_tensor(ids, device=dev).view(1, -1)
            h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
            nll_sdpa, am_sdpa = logits_stats(model, h, x[0, 1:])
            use_akv(model)
            nll_ref, am_ref, _ = run_tf(model, ids, "ref")
            lmio.append_jsonl(rec, {"doc": d["id"], "src": d["src"], "T": T, "codec": "sdpa_native", "precision": "fp32",
                                    "nll": float(nll_sdpa.mean()), "nll_ref_akv": float(nll_ref.mean()),
                                    "top1_agree_ref": float((am_sdpa == am_ref).float().mean())})
            if di >= n_parity:
                continue
            for name, c in codecs:
                if name not in ("kivi2", "rtn2", "kivi4"):
                    continue
                ch = P(cfg, "inc_chunk", 96, 40)
                nll1, am1, _ = run_tf(model, ids, "sim", c)  # one-pass (different GEMM shapes): reported only
                nll, am, _ = run_tf(model, ids, "simc", c, chunk=ch)  # reference semantics, same chunk schedule
                nll_i, am_i, caches = run_tf(model, ids, "inc", c, chunk=ch)
                lmio.append_jsonl(rec, {"doc": d["id"], "src": d["src"], "T": T, "codec": name, "mode": "parity",
                                        "reference": "simc_same_chunks", "precision": "fp32", "nll": float(nll.mean()),
                                        "inc_nll": float(nll_i.mean()),
                                        "inc_top1_agree_sim": float((am_i == am).float().mean()),
                                        "inc_max_abs_dnll": float((nll_i - nll).abs().max()),
                                        "onepass_nll": float(nll1.mean()),
                                        "onepass_top1_agree_inc": float((am_i == am1).float().mean()),
                                        "inc_resid_max": max(cc.fp_tokens() for cc in caches.values()),
                                        "inc_parity_max": max(cc.parity_max for cc in caches.values()),
                                        "inc_bytes": sum(cc.persistent_bytes() for cc in caches.values()),
                                        "formula_bytes": payload_bytes(c, len(ids), n_kv, hd, nl)["total"],
                                        "resid_limit": R + 32})
        lmio.progress("k02_parity_fp32", di + 1, len(docs))
def run_k02(cfg, out):
    smoke = bool(cfg.get("smoke"))
    repo = MODELS[cfg.get("model", "M0")]
    model, tok, prov, dev = load(cfg, repo)
    timings = {"model_load_s": prov["load_s"]}
    ctxs = P(cfg, "ctxs", [512, 2048], [96, 192])
    n_docs = P(cfg, "n_docs", 16, 2)
    R = P(cfg, "R", 128, 64)
    G = cfg.get("group", 32)
    gen_n = P(cfg, "gen_tokens", 32, 6)
    n_parity = P(cfg, "n_parity_docs", 4, 1)
    docs = D.docs("dev", n_docs, max(ctxs) + 1, tok, smoke=smoke)
    json.dump([{"id": d["id"], "src": d["src"]} for d in docs], open(os.path.join(out, "docs.json"), "w"))
    codecs = [("fp", Codec("fp"))] + [(f"{m}{b}", Codec(m, b, B=32, R=R, group=G)) for m in ("rtn", "kivi") for b in (2, 3, 4)]
    nl = model.config.num_hidden_layers
    n_kv = model.config.num_key_value_heads
    hd = getattr(model.config, "head_dim", None) or model.config.hidden_size // model.config.num_attention_heads
    rec = _jsonl(out, "k02_tf.jsonl")
    t0 = time.time()
    tot = len(docs) * len(ctxs)
    k = 0
    for di, d in enumerate(docs):  # phase A: quality numbers in the deployment precision (bf16 weights)
        for T in ctxs:
            ids = d["ids"][: T + 1]
            nll_ref, am_ref, _ = run_tf(model, ids, "ref")
            for name, c in codecs:
                ts = time.time()
                nll, am, _ = run_tf(model, ids, "sim", c) if c.mode != "fp" else (nll_ref, am_ref, None)
                _sync()
                lmio.append_jsonl(rec, {"doc": d["id"], "src": d["src"], "T": T, "codec": name, "mode": "sim",
                                        "precision": str(next(model.parameters()).dtype), "nll": float(nll.mean()),
                                        "top1_agree_fp": float((am == am_ref).float().mean()),
                                        "s": round(time.time() - ts, 3), "bytes": payload_bytes(c, T, n_kv, hd, nl),
                                        "resid_limit": R + 32})
            k += 1
            lmio.progress("k02_tf", k, tot)
    timings["tf_s"] = round(time.time() - t0, 1)
    # phase B: numerics parity in fp32 (A02 'matched baseline numerics'). In bf16 the q/k/v projections of a 96-token
    # chunk and of the full sequence differ in the last bits (GEMM shape-dependent), flipping 2-bit codes and
    # near-tie argmaxes (first real run: even codec-free fp generation disagreed 6% between the two paths).
    # Parity is a property of the codec path, so it is measured with fp32 weights/activations, TF32 off, so both
    # paths see the same inputs; quality numbers above stay bf16.
    t1 = time.time()
    model.float()
    _tf32(False)
    prev = run_parity(model, docs, ctxs, codecs, cfg, rec, dev, n_kv, hd, nl, R, n_parity)
    timings["parity_s"] = round(time.time() - t1, 1)
    # generation through the true incremental cache + consistency with the one-pass simulation (fp32, see above)
    t1 = time.time()
    grec = _jsonl(out, "k02_gen.jsonl")
    for di, d in enumerate(docs[:n_parity]):
        for T in ctxs:
            prompt = d["ids"][:T]
            gens = {}
            for name in ("fp", "kivi2", "kivi4", "rtn2"):
                c = dict(codecs)[name]
                ts = time.time()
                pc = P(cfg, "gen_prefill_chunk", 256, 64)
                g, caches = generate(model, prompt, gen_n, c, prefill_chunk=pc)
                _sync()
                gens[name] = g
                seq = prompt + g
                # reference semantics replayed with the identical schedule (prefill chunks, then 1-token steps)
                _, am_sim, _ = run_tf(model, seq, "simc", c, schedule=chunk_schedule(len(seq), pc, prefix=len(prompt)))
                pred = am_sim[len(prompt) - 1: len(prompt) - 1 + len(g)].tolist()
                lmio.append_jsonl(grec, {"doc": d["id"], "T": T, "codec": name, "precision": "fp32",
                                         "gen_s": round(time.time() - ts, 3),
                                         "tok_per_s": len(g) / max(time.time() - ts, 1e-9),
                                         "sim_consistency": sum(int(a == b) for a, b in zip(pred, g)) / len(g), "reference": "simc_same_schedule",
                                         "agree_fp": sum(int(a == b) for a, b in zip(g, gens.get("fp", g))) / len(g),
                                         "resid_max": max(cc.fp_tokens() for cc in caches.values()), "resid_limit": R + 32,
                                         "parity_max": max(cc.parity_max for cc in caches.values())})
    timings["gen_s"] = round(time.time() - t1, 1)
    # codec-level no-future perturbation test on REAL traces (AKV causal arms)
    t2 = time.time()
    d = docs[0]
    T = ctxs[0]
    Q, K, V = capture(model, d["ids"][:T])
    Qg = group_q(Q, K.shape[1])
    c = Codec("kivi", 2, B=32, R=R, group=G)
    nf = {"violations": 0, "max_diff": 0.0}
    for arm in ("coupled", "separate", "joint"):
        a = simulate(Qg, K, V, c, arm, m=16, joint_steps=4)
        nf["violations"] += sum(int(r["probe_max"] > r["seal"]) for r in a["audit"])
        if len(a["blocks"]) < 2:
            continue
        cut = a["blocks"][0][2] + 1
        Q2, K2, V2 = Qg.clone(), K.clone(), V.clone()
        g = torch.Generator().manual_seed(0)
        Q2[..., cut:, :] = torch.randn(Q2[..., cut:, :].shape, generator=g).to(Q2.device)
        K2[..., cut:, :] *= -1.0
        V2[..., cut:, :] += 1.0
        b = simulate(Q2, K2, V2, c, arm, m=16, joint_steps=4)
        st, en, s = a["blocks"][0]
        nf["max_diff"] = max(nf["max_diff"], float((a["Vw"][..., st:en, :] - b["Vw"][..., st:en, :]).abs().max()),
                             float((a["Kw"][..., st:en, :] - b["Kw"][..., st:en, :]).abs().max()))
    json.dump(nf, open(os.path.join(out, "k02_nofuture.json"), "w"))
    timings["nofuture_s"] = round(time.time() - t2, 1)
    return timings, prov


# ================================================================================================ trace helpers
class TraceRunner:
    def __init__(self, cfg, out):
        self.cfg, self.out = cfg, out
        self.smoke = bool(cfg.get("smoke"))
        self.repo = MODELS[cfg.get("model", "M1")]
        self.model, self.tok, self.prov, self.dev = load(cfg, self.repo)
        self.T = P(cfg, "T", 1024, 192)
        self.R = P(cfg, "R", 128, 64)
        self.B = cfg.get("B", 32)
        self.G = cfg.get("group", 32)
        self.m = P(cfg, "m", 16, 8)
        self.joint_steps = P(cfg, "joint_steps", 32, 4)
        self.lam = float(cfg.get("lam", 0.0))
        self.timings = {"model_load_s": self.prov["load_s"], "capture_s": 0.0, "sim_s": 0.0, "eval_s": 0.0}

    def codec(self, bits):
        return Codec("kivi", bits, B=self.B, R=self.R, group=self.G)

    def docset(self, name, n, skip=0, seed=17):
        if name == "synth":
            return D.synth_kv(n, self.T, self.tok, seed=seed)
        return D.docs(name, n, self.T, self.tok, smoke=self.smoke, skip=skip)

    def traces(self, d):
        t = time.time()
        Q, K, V = capture(self.model, d["ids"][: self.T])
        _sync()
        self.timings["capture_s"] += time.time() - t
        return group_q(Q, K.shape[1]), K, V

    def sim(self, *a, **k):
        """All discrete same-grid arms get the candidate's lambda (cfg 'lam', selected by K04 rescue) unless given."""
        if len(a) > 4 and a[4] in DISCRETE and "lam" not in k:
            k["lam"] = self.lam
        t = time.time()
        r = simulate(*a, **k)
        _sync()
        self.timings["sim_s"] += time.time() - t
        return r

    def ev(self, *a, **k):
        t = time.time()
        r = evaluate(*a, **k)
        _sync()
        self.timings["eval_s"] += time.time() - t
        return r

    def write_docs(self, docs):
        json.dump([{"id": d["id"], "src": d["src"]} for d in docs], open(os.path.join(self.out, "docs.json"), "w"))

    def finish(self):
        return {k: round(v, 1) for k, v in self.timings.items()}, self.prov


# ================================================================================================ K03 (A03)
def run_k03(cfg, out):
    tr = TraceRunner(cfg, out)
    bits = int(cfg["bits"])
    n_dev, n_syn, n_mech = P(cfg, "n_dev", 48, 2), P(cfg, "n_synth", 16, 1), P(cfg, "n_mech", 128, 2)
    docs = [dict(x, set="dev") for x in tr.docset("dev", n_dev) + tr.docset("synth", n_syn)] + \
           [dict(x, set="mech") for x in tr.docset("mech", n_mech)]
    tr.write_docs(docs)
    c = tr.codec(bits)
    rec = _jsonl(out, f"k03_b{bits}.jsonl")
    for i, d in enumerate(docs):
        Qg, K, V = tr.traces(d)
        T = K.shape[-2]
        kq, vq = quantize_seq(c, K, V)
        seal = c.seal_time(T, K.device)
        t0 = int(seal.min()) + 1
        q, qpos = Qg[..., t0:, :], torch.arange(t0, T, device=K.device)
        ts = time.time()
        y, ex = mixed_attention(q, K, V, q_pos=qpos, want_entropy=True)
        yk = mixed_attention(q, K, V, kq=kq, q_pos=qpos, seal=seal)
        yv = mixed_attention(q, K, V, vq=vq, q_pos=qpos, seal=seal)
        yq = mixed_attention(q, K, V, kq=kq, vq=vq, q_pos=qpos, seal=seal)
        a, b, b0, e = yk - y, yq - yk, yv - y, yq - y
        L = y.shape[0]
        hsum = lambda x: x.reshape(L, -1, x.shape[-2], x.shape[-1]).sum((2, 3))  # [L, H]
        dot = (a * b).sum(-1)  # [L,Hkv,g,Tq]
        H = y.shape[1] * y.shape[2]
        rr = {"doc": d["id"], "src": d["src"], "set": d["set"], "bits": bits, "T": T, "t_eval0": t0,
              "sig": hsum(y * y).tolist(), "ek": hsum(a * a).tolist(), "ev_given_k": hsum(b * b).tolist(),
              "ev_only": hsum(b0 * b0).tolist(), "cross": (2 * dot.reshape(L, H, -1).sum(-1)).tolist(),
              "abs_cross": (2 * dot.abs().reshape(L, H, -1).sum(-1)).tolist(),
              "frac_neg_cross": (dot < 0).float().reshape(L, H, -1).mean(-1).tolist(),
              "joint": hsum(e * e).tolist(), "entropy": ex["entropy"].reshape(L, H, -1).mean(-1).tolist()}
        tot = lambda key: sum(sum(r) for r in rr[key])
        rr["identity_relerr"] = abs(tot("joint") - tot("ek") - tot("ev_given_k") - tot("cross")) / max(tot("joint"), 1e-30)
        tr.timings["eval_s"] += time.time() - ts
        lmio.append_jsonl(rec, rr)
        lmio.progress(f"k03_b{bits}", i + 1, len(docs))
    return tr.finish()


# ================================================================================================ K04 (A04)
def run_k04(cfg, out):
    tr = TraceRunner(cfg, out)
    bits = int(cfg.get("bits", 2))
    ms = P(cfg, "ms", [8, 16, 32], [4, 8])
    lams = P(cfg, "ridge_lams", [1e-3, 1e-2, 1e-1], [1e-2])
    rescue = cfg.get("rescue_lams")  # PREREG addendum 2026-12-12: [0.01, 0.1]
    docs = tr.docset("dev", P(cfg, "n_dev", 48, 2)) + tr.docset("synth", P(cfg, "n_synth", 16, 1))
    tr.write_docs(docs)
    c = tr.codec(bits)
    rec = _jsonl(out, f"k04_b{bits}.jsonl")
    for i, d in enumerate(docs):
        Qg, K, V = tr.traces(d)
        s0 = tr.sim(Qg, K, V, c, "rtn", m=ms[0])
        m0, y, yk = tr.ev(Qg, K, V, s0)
        lmio.append_jsonl(rec, {"doc": d["id"], "src": d["src"], "arm": "rtn", "m": 0, "bits": bits,
                                "split": "select" if i % 2 == 0 else "eval", **_clean(m0)})
        split = "select" if i % 2 == 0 else "eval"  # rescue: dev-only lambda selection half / A04 evaluation half
        for m in ms:
            if rescue:
                runs = [(a, {"lam": l}) for l in rescue for a in ("coupled", "separate")] + \
                       [("ridge", {"ridge_lam": l}) for l in lams] + \
                       [("ridgepolish", {"ridge_lam": 1e-2, "lam": l}) for l in rescue] + [("ridge_rtn", {"ridge_lam": 1e-2})]
            else:
                runs = [("coupled", {}), ("separate", {})] + [("ridge", {"ridge_lam": l}) for l in lams] + \
                       [("ridgepolish", {"ridge_lam": 1e-2})]
            for arm, kw in runs:
                s = tr.sim(Qg, K, V, c, arm, m=m, want_spectrum=(arm == "coupled"), **kw)
                mt, _, _ = tr.ev(Qg, K, V, s, y_ref=y, yk_cache=yk)
                an = s["anchor"]
                r = {"doc": d["id"], "src": d["src"], "arm": arm, "m": m, "bits": bits, "split": split,
                     "candidate": cfg.get("candidate", "akv-v1"), **kw, **_clean(mt),
                     "anchor_obj_rtn": sum(x["obj_rtn"] for x in an) / len(an),
                     "anchor_obj_final": sum(x["obj_final"] for x in an) / len(an), "moves": s["moves"],
                     "encode_s": round(s["encode_s"], 3)}
                if s["spectrum"]:
                    sp = s["spectrum"]
                    r.update({"erank_mean": sum(x["erank_mean"] for x in sp) / len(sp),
                              "cond_median": sorted(x["cond_median"] for x in sp)[len(sp) // 2],
                              "cond_max": max(x["cond_max"] for x in sp)})
                lmio.append_jsonl(rec, r)
        lmio.progress(f"k04_b{bits}", i + 1, len(docs))
    return tr.finish()


# ================================================================================================ K05 (A05)
def static_calibration(tr, c, n_fit, grid=(1.0, 0.9, 0.8, 0.7)):
    """Argus/WKVQuant-style static control: per-(layer, kv-head) K/V grid-range factors fitted OFFLINE on fit-split
    docs to the joint output error; runtime codes stay RTN (nearest code). Same grid family, same bytes."""
    fit = tr.docset("fit", n_fit)
    acc = {}
    for d in fit:
        Qg, K, V = tr.traces(d)
        L, Hkv = K.shape[0], K.shape[1]
        for ak in grid:
            for av in grid:
                cl = (torch.full((L, Hkv), ak, device=K.device), torch.full((L, Hkv), av, device=K.device))
                s = simulate(Qg, K, V, c, "rtn", m=1, clip=cl)
                mt, _, _ = evaluate(Qg, K, V, s)
                e = mt["_lh"]["err"] / mt["_lh"]["sig"].clamp_min(1e-30)
                acc[(ak, av)] = acc.get((ak, av), 0) + e
    keys = list(acc)
    stack = torch.stack([acc[k] for k in keys])  # [n, L, Hkv]
    best = stack.argmin(0)
    aK = torch.tensor([k[0] for k in keys], device=stack.device)[best]
    aV = torch.tensor([k[1] for k in keys], device=stack.device)[best]
    return (aK, aV), {"fit_docs": [d["id"] for d in fit], "aK": aK.tolist(), "aV": aV.tolist()}


def run_k05(cfg, out):
    tr = TraceRunner(cfg, out)
    bits = int(cfg.get("bits", 2))
    m = int(cfg.get("m", tr.m))
    skip = P(cfg, "dev_skip", 64, 2)  # fresh dev docs (K03/K04 used the first 48 C4 dev docs)
    docs = tr.docset("dev", P(cfg, "n_dev", 48, 2), skip=skip) + tr.docset("synth", P(cfg, "n_synth", 16, 1), seed=29)
    tr.write_docs(docs)
    c = tr.codec(bits)
    t = time.time()
    clip, calib = static_calibration(tr, c, P(cfg, "n_fit", 8, 1))
    tr.timings["calib_s"] = time.time() - t
    json.dump(calib, open(os.path.join(out, "static_calib.json"), "w"))
    arms = [("rtn", {}), ("static_calib", {"clip": clip}), ("separate", {}), ("origkey", {}), ("coupled", {}),
            ("coupled_l0.01", {"lam": 0.01}), ("coupled_l0.1", {"lam": 0.1}), ("ridgepolish", {"ridge_lam": 1e-2}),
            ("joint", {"joint_steps": tr.joint_steps}), ("shuffled", {})]
    rec = _jsonl(out, f"k05_b{bits}.jsonl")
    for i, d in enumerate(docs):
        Qg, K, V = tr.traces(d)
        y = yk = None
        for name, kw in arms:
            arm = name.split("_")[0] if name.startswith("coupled") else ("rtn" if name == "static_calib" else name)
            s = tr.sim(Qg, K, V, c, arm, m=m, **kw)
            same_k = arm != "joint" and name != "static_calib"
            mt, y2, yk2 = tr.ev(Qg, K, V, s, y_ref=y, yk_cache=yk if same_k else None)
            if y is None:
                y, yk = y2, yk2
            an = s["anchor"]
            lmio.append_jsonl(rec, {"doc": d["id"], "src": d["src"], "arm": name, "m": m, "bits": bits, **_clean(mt),
                                    "anchor_obj_final": sum(x["obj_final"] for x in an) / len(an),
                                    "moves": s["moves"], "encode_s": round(s["encode_s"], 3),
                                    "probe_violations": sum(int(x["probe_max"] > x["seal"]) for x in s["audit"])})
        lmio.progress(f"k05_b{bits}", i + 1, len(docs))
    n_kv = tr.model.config.num_key_value_heads
    hd = K.shape[-1]
    json.dump({"payload_bytes_all_arms": payload_bytes(c, tr.T, n_kv, hd, K.shape[0]),
               "note": "all arms share codec grid layout, code count and fp16 scale/zero count; only code values differ"},
              open(os.path.join(out, "bytes.json"), "w"))
    return tr.finish()


# ================================================================================================ K06 (A06)
def run_k06(cfg, out):
    tr = TraceRunner(cfg, out)
    bits = int(cfg.get("bits", 2))
    m = int(cfg.get("m", tr.m))
    part = cfg.get("part", "mech")
    c = tr.codec(bits)
    rec = _jsonl(out, f"k06_{part}_b{bits}.jsonl")
    if part == "mech":
        docs = tr.docset("mech", P(cfg, "n_mech", 128, 2))
        arms = [("rtn", "rtn", "causal", {}), ("separate", "separate", "causal", {}), ("origkey", "origkey", "causal", {}),
                ("coupled", "coupled", "causal", {}), ("shuffled", "shuffled", "causal", {}),
                ("coupled_random", "coupled", "random", {}), ("coupled_historical", "coupled", "historical", {}),
                ("coupled_oracle", "coupled", "oracle", {}), ("separate_oracle", "separate", "oracle", {})]
    else:
        base = tr.docset("mech", P(cfg, "n_shift", 64, 2), skip=P(cfg, "shift_skip", 128, 2))
        docs = D.shift_docs(base, tr.T, tr.tok, smoke=tr.smoke)
        arms = [("rtn", "rtn", "causal", {}), ("separate", "separate", "causal", {}), ("origkey", "origkey", "causal", {}),
                ("coupled", "coupled", "causal", {}), ("shuffled", "shuffled", "causal", {})]
    tr.write_docs(docs)
    for i, d in enumerate(docs):
        Qg, K, V = tr.traces(d)
        y = yk = None
        t_eval0 = d.get("shift_at")
        if t_eval0 is not None:
            t_eval0 = max(t_eval0, tr.B + tr.R)  # first sealed-block-visible query after the shift
        for name, arm, pol, kw in arms:
            s = tr.sim(Qg, K, V, c, arm, m=m, policy=pol, **kw)
            mt, y2, yk2 = tr.ev(Qg, K, V, s, y_ref=y, yk_cache=yk, t_eval0=t_eval0)
            if y is None:
                y, yk = y2, yk2
            fut = sum(int(x["probe_max"] > x["seal"]) for x in s["audit"])
            lmio.append_jsonl(rec, {"doc": d["id"], "src": d["src"], "part": part, "arm": name, "policy": pol, "m": m,
                                    "bits": bits, **_clean(mt), "future_probe_blocks": fut,
                                    "encode_s": round(s["encode_s"], 3)})
        lmio.progress(f"k06_{part}", i + 1, len(docs))
    return tr.finish()
