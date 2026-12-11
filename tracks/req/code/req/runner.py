"""Node implementations R01-R06 (phase 1). One model load per shard; all arms of a node run inside it; teacher
captures are computed once per shard and reused; partial results are appended to jsonl as soon as available."""
import json
import os
import sys
import time

import numpy as np
import torch

from . import data as D
from . import moe as M
from . import oracle as O
from . import router as R
from . import stats as S

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))
import lmio  # noqa: E402

REPO = {"O": "allenai/OLMoE-1B-7B-0924", "Q": "Qwen/Qwen1.5-MoE-A2.7B"}
ARM_CFG_DEFAULT = {"T": 1.0, "lam": 1e-5, "mu": 0.0, "lr": 5e-4}


class Run:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = cfg["out"]
        os.makedirs(self.out, exist_ok=True)
        self.smoke = bool(cfg.get("smoke"))
        self.t = {}
        self.t0 = time.time()

    def tick(self, name, t0):
        self.t[name] = round(time.time() - t0, 2)

    def log(self, rec, fn="results.jsonl"):
        lmio.append_jsonl(os.path.join(self.out, fn), rec)

    def save_json(self, name, obj):
        p = os.path.join(self.out, name)
        json.dump(obj, open(p + ".tmp", "w"), indent=1, default=float)
        os.replace(p + ".tmp", p)


# ------------------------------------------------------------------ setup
def setup(r, quant=None):
    if getattr(r, "_setup", None) is not None:  # one model load per shard (R08 runs R05+R06 arms in one load)
        return r._setup
    r._setup = _setup(r, quant)
    return r._setup


def prev_dir(cfg, marker):
    """out/ of the upstream job (cfg prev_dir override for local tests, else lmio.find_prev(inputs_from[0]))."""
    src = cfg.get("prev_dir") or cfg.get("r03_dir") or (lmio.find_prev(cfg["inputs_from"][0]) if cfg.get("inputs_from") else None)
    if src is None or not os.path.exists(os.path.join(src, marker)):
        lmio.fail(f"missing input {marker} from {cfg.get('inputs_from')}")
    return src


def _setup(r, quant=None):
    cfg = r.cfg
    fam = cfg.get("family", "O")
    t0 = time.time()
    if r.smoke:
        model = M.tiny_model(fam, seed=cfg.get("model_seed", 0))
        tok, prov = None, {"repo": f"tiny-random-{fam}", "load_s": 0.0}
    else:
        if not torch.cuda.is_available():
            lmio.fail("no CUDA device for GPU node")
        if lmio.find_model(REPO[fam]) is None:
            lmio.fail(f"missing asset {REPO[fam]}")
        model, tok, prov = lmio.load_model(REPO[fam], dtype="bfloat16", device="cuda")
    model.requires_grad_(False)
    r._tok = tok
    r.tick("model_load_s", t0)
    ctx = M.install(model)
    r.prov = prov
    r.save_json("arch.json", {"prov": prov, "moe": ctx.info, "config": {k: v for k, v in model.config.to_dict().items()
                                                                          if isinstance(v, (int, float, str, bool))}})
    seed = int(cfg.get("seed", 17))
    if r.smoke:
        n = {"cal": 8, "dev": 4, "mech": 4}; L = 32
    else:
        n = cfg.get("n_docs", {"cal": 256, "dev": 128, "mech": 128}); L = cfg.get("seq_len", 512)
    t0 = time.time()
    sp = D.build_splits(tok, seed, n=n, seq_len=L, smoke=r.smoke, vocab=model.config.vocab_size)
    r.tick("data_s", t0)
    r.save_json("splits.json", {"manifest": sp["manifest"], "docs": {s: sp[s]["doc"] for s in n}})
    if quant:
        t0 = time.time()
        qrep = M.quantize_experts(ctx, sp["cal"]["ids"], method=quant, bits=int(cfg.get("bits", 3)),
                                  bs=cfg.get("bs", 8), hess_budget_gb=cfg.get("hess_gb", 20.0))
        r.tick("quantize_s", t0)
        qrep["bytes"] = M.byte_accounting(ctx, qrep)
        r.qrep = qrep
        r.save_json("quant.json", qrep)
    return ctx, sp


def pick_layers(ctx, n=6):
    nl = len(ctx.layers)
    return sorted(set(np.linspace(0, nl - 1, min(n, nl)).round().astype(int).tolist()))


def flat_doc_pos(N, Sq):
    return np.repeat(np.arange(N), Sq), np.tile(np.arange(Sq), N)


def native_route_feats(L, logits):
    """logits [T,E] fp32 -> probs, top-k ids, gain g0, normalised a0, margin (k-th minus (k+1)-th logit), top1."""
    probs = torch.softmax(logits.float(), -1)
    tv, ti = torch.topk(probs, L.k, -1)
    g0 = torch.ones(len(tv), device=tv.device) if L.norm else tv.sum(-1)
    srt = torch.sort(logits.float(), -1, descending=True).values
    margin = srt[:, L.k - 1] - srt[:, L.k] if L.E > L.k else torch.zeros(len(tv), device=tv.device)
    return probs, ti, g0, tv / tv.sum(-1, keepdim=True), margin, ti[:, 0]


def pool_of(L, logits, m):
    return torch.topk(logits.float(), m, -1).indices  # sorted by logit desc; first k = native set


@torch.no_grad()
def gram_cpu(V, y, g0, chunk=1024):
    Gs, bs_, cs = [], [], []
    for s in range(0, V.shape[0], chunk):
        G, b, c = O.gram_from_outputs(V[s:s + chunk], y[s:s + chunk], g0[s:s + chunk])
        Gs.append(G.cpu()); bs_.append(b.cpu()); cs.append(c.cpu())
    return torch.cat(Gs), torch.cat(bs_), torch.cat(cs)


@torch.no_grad()
def collect(ctx, ids, layers, mode, bs):
    caps, _ = M.run(ctx, ids, mode, bs=bs, capture=layers, stop_after=max(layers))
    return caps


@torch.no_grad()
def layer_oracle(L, x, y_t, logits, m, n_small=None, seed=0):
    """Oracle capacity for tokens with block inputs x (any prefix), target routed output y_t, native logits."""
    probs, ti, g0, a0, margin, top1 = native_route_feats(L, logits)
    pool = pool_of(L, logits, m)
    V = L.expert_outputs(x, pool, quant=True)
    G, b, c = gram_cpu(V, y_t, g0)
    cap = O.capacity(G, b, c, a0.double().cpu(), L.k, n_small=n_small, gen=torch.Generator().manual_seed(seed))
    return cap, dict(pool=pool.cpu(), g0=g0.cpu(), a0=a0.cpu(), margin=margin.cpu(), top1=top1.cpu(),
                     probs0=probs.cpu(), G=G, b=b, c=c), V


# ------------------------------------------------------------------ R02
def r02(r):
    cfg = r.cfg
    ctx, sp = setup_smoke_sized(r)
    dev = sp["dev"]["ids"]; bs = 4
    res = {}
    # (1) passive hooks on native forward must be bit-identical
    model = ctx.model
    ctx.mode = "native"
    with torch.no_grad():
        x = dev[:bs].to(ctx.device)
        a = model(input_ids=x).logits.float()
        store = []
        hs = [L.orig.register_forward_hook(lambda m, i, o: store.append(1)) for L in ctx.layers]
        b = model(input_ids=x).logits.float()
        for h in hs:
            h.remove()
    res["hook_parity_max_rel"] = float(((a - b).abs().max() / a.abs().max()).item())
    res["hook_calls"] = len(store)
    # (2) REQ forward (teacher mode) vs native: block-level on identical inputs + final logits
    blk = []
    route_eq, route_n, ties = 0, 0, 0
    nat_in = {}
    hooks = [L.orig.register_forward_hook(lambda m, i, o, l=L.idx: nat_in.__setitem__(l, (i[0].detach(), (o[0] if isinstance(o, tuple) else o).detach())))
             for L in ctx.layers]
    with torch.no_grad():
        ctx.mode = "native"; model(input_ids=x)
    for h in hooks:
        h.remove()
    with torch.no_grad():
        for L in ctx.layers:
            hin, hout = nat_in[L.idx]
            xx = hin.reshape(-1, L.H)
            logits, w, topi, probs = L.route(xx)
            mine = L.expert_fwd(xx, topi, w, quant=False)
            sh = L.shared_out(xx)
            mine = mine + sh if sh is not None else mine
            ref = hout.reshape(-1, L.H)
            blk.append(float(((mine.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-30)).item()))
            g = L.gate(xx)
            nidx = g[2] if isinstance(g, tuple) and len(g) >= 3 else torch.topk(torch.softmax(
                (g[0] if isinstance(g, tuple) else g).float(), -1), L.k, -1).indices
            sp_ = torch.sort(probs, -1, descending=True).values
            tie = (sp_[:, L.k - 1] - sp_[:, L.k]).abs() <= 1e-6 if L.E > L.k else torch.zeros(len(xx), dtype=torch.bool, device=xx.device)
            same = (torch.sort(nidx, -1).values == torch.sort(topi, -1).values).all(-1)
            route_eq += int((same | tie).sum()); route_n += len(xx); ties += int(tie.sum())
        ctx.mode = "teacher"
        c_ = model(input_ids=x).logits.float()
    res["block_rel_err_max"] = max(blk)
    res["block_rel_err"] = blk
    res["route_agree_excl_ties"] = route_eq / route_n
    res["route_ties"] = ties
    res["logits_rel_err_req_vs_native"] = float(((c_ - a).abs().max() / a.abs().max()).item())
    r.log({"phase": "parity", **res})
    lmio.progress("r02_parity", 1, 4)
    # (3) dev NLL for FP, RTN, GPTQ (W3 g128); checksum determinism
    def dev_nll(mode):
        _, hid = M.run(ctx, dev, mode, bs=bs, return_hidden=True)
        nll, acc, _ = M.token_logprobs(model, hid, dev)
        return float(nll.mean()), float(acc.mean())
    t0 = time.time(); res["fp_nll"], res["fp_acc"] = dev_nll("teacher"); r.tick("fp_eval_s", t0)
    qs = {}
    for meth in ("rtn", "gptq"):
        t0 = time.time()
        q1 = M.quantize_experts(ctx, sp["cal"]["ids"], method=meth, bits=int(cfg.get("bits", 3)), bs=bs)
        r.tick(f"quant_{meth}_s", t0)
        nll, acc = dev_nll("student")
        q2 = M.quantize_experts(ctx, sp["cal"]["ids"], method=meth, bits=int(cfg.get("bits", 3)), bs=bs)
        qs[meth] = {"dev_nll": nll, "dev_acc": acc, "code_sha256": q1["code_sha256"],
                    "deterministic": q1["code_sha256"] == q2["code_sha256"], "quant_s": q1["quant_s"],
                    "bytes": M.byte_accounting(ctx, q1), "min_tokens_per_expert": q1.get("min_tokens_per_expert")}
        r.log({"phase": "quant", "method": meth, **qs[meth]})
        lmio.progress("r02_quant", 2 if meth == "rtn" else 3, 4)
    res["quant"] = qs
    res["primary_quant"] = min(qs, key=lambda k: qs[k]["dev_nll"])
    # leave the primary quantizer installed
    q = M.quantize_experts(ctx, sp["cal"]["ids"], method=res["primary_quant"], bits=int(cfg.get("bits", 3)), bs=bs)
    # (4) no teacher dependency: student forward with FP expert views removed
    keep = [(L.Wgu, L.Wd) for L in ctx.layers]
    for L in ctx.layers:
        L.Wgu = L.Wd = None
    try:
        s_nll, _ = dev_nll("student"); res["student_without_fp_weights_ok"] = bool(np.isfinite(s_nll))
        res["student_nll_recheck_equal"] = abs(s_nll - qs[res["primary_quant"]]["dev_nll"]) < 1e-6
    except Exception as e:  # noqa: BLE001
        res["student_without_fp_weights_ok"] = False; res["no_teacher_err"] = repr(e)[:300]
    for L, (a_, b_) in zip(ctx.layers, keep):
        L.Wgu, L.Wd = a_, b_
    # (5) throughput probes for shard sizing
    L = ctx.layers[len(ctx.layers) // 2]
    caps = collect(ctx, sp["mech"]["ids"], [L.idx], "teacher", bs)
    xx = caps[L.idx]["h"][:1024]; yy = caps[L.idx]["y"][:1024]
    m = min(L.E, L.k + 4)
    t0 = time.time()
    cap, info, _ = layer_oracle(L, xx, yy, caps[L.idx]["logits"][:1024], m, n_small=min(L.E, L.k + 2))
    res["oracle_s_per_1k_tokens"] = round(time.time() - t0, 2)
    res["oracle_violations"] = O.check_nesting(cap)
    res["all_finite"] = bool(np.isfinite(res["fp_nll"]) and all(np.isfinite(v["dev_nll"]) for v in qs.values()))
    res["moe"] = ctx.info
    res["peak_vram_gb"] = lmio.peak_vram_gb()
    r.log({"phase": "summary", **{k: v for k, v in res.items() if k != "quant"}})
    r.save_json("r02_summary.json", res)
    lmio.progress("r02_done", 4, 4)
    return res


def setup_smoke_sized(r):
    """R02 uses 32 sequences x 128 tokens per split (smoke: tiny)."""
    if not r.smoke:
        r.cfg.setdefault("n_docs", {"cal": 32, "dev": 32, "mech": 32})
        r.cfg.setdefault("seq_len", 128)
    return setup(r, quant=None)


# ------------------------------------------------------------------ R03 capacity
def r03(r):
    cfg = r.cfg
    ctx, sp = setup(r, quant=cfg.get("quant", "gptq"))
    seed = int(cfg.get("seed", 17)); bs = cfg.get("bs", 8)
    layers = pick_layers(ctx, cfg.get("n_layers", 6))
    ntok = 64 if r.smoke else cfg.get("tokens_per_layer", 8192)
    ids = sp["mech"]["ids"]; N, Sq = ids.shape
    doc, pos = flat_doc_pos(N, Sq)
    t0 = time.time()
    T = collect(ctx, ids, layers, "teacher", bs)
    Sd = collect(ctx, ids, layers, "student", bs)
    r.tick("trace_s", t0)
    summary = []
    for li, l in enumerate(layers):
        L = ctx.layers[l]
        m = min(L.E, L.k + 4)
        n_small = min(L.E, L.k + 2)
        tl = T[l]["logits"]
        _, tsel, _, _, tmargin, ttop1 = native_route_feats(L, tl)
        idx, pi, stratum = S.stratified_sample(tmargin.cpu().numpy(), ttop1.cpu().numpy(), ntok, seed * 1000 + l)
        it = torch.from_numpy(idx).to(ctx.device)
        yT = T[l]["y"][it] + (T[l]["sh"][it] if T[l]["sh"] is not None else 0)
        for setting, src in (("clean", T[l]), ("qprefix", Sd[l])):
            t1 = time.time()
            x = src["h"][it]
            shx = src["sh"][it] if src["sh"] is not None else 0
            y_t = yT - shx
            cap, info, V = layer_oracle(L, x, y_t, src["logits"][it], m, n_small=n_small, seed=seed + l)
            # FP route replay oracle: teacher route + teacher weights applied to quantized experts at x
            _, tw, ti, _ = L.route(T[l]["h"][it])
            rep = L.expert_fwd(x, ti, tw, quant=True)
            D_replay = ((rep.float() - y_t.float()) ** 2).sum(-1).double().cpu()
            viol = O.check_nesting(cap)
            pool = info["pool"]
            tin = (tsel.cpu()[idx].unsqueeze(-1) == pool.unsqueeze(1)).any(-1)  # recall: teacher experts present in pool
            np.savez_compressed(os.path.join(r.out, f"trace_L{l}_{setting}.npz"),
                                doc=doc[idx], pos=pos[idx], pi=pi, stratum=stratum,
                                D_native=cap["D_native"].numpy(), D_weight=cap["D_weight"].numpy(),
                                D_swap=cap["D_swap"].numpy(), D_pool=cap.get("D_pool", cap["D_swap"]).numpy(),
                                D_rand=cap["D_rand"].numpy() if "D_rand" in cap else cap["D_weight"].numpy(),
                                D_rand_native_w=cap.get("D_rand_native_w", cap["D_native"]).numpy(),
                                D_replay=D_replay.numpy(), swapped=cap["swapped"].numpy(), swap_set=cap["swap_set"].numpy(),
                                kkt=cap["kkt"].numpy(), G=info["G"].float().numpy(), b=info["b"].float().numpy(),
                                c=info["c"].numpy(), pool=pool.numpy(), g0=info["g0"].numpy(), a0=info["a0"].numpy(),
                                margin=info["margin"].numpy(), top1=info["top1"].numpy(), teacher_in_pool=tin.numpy(),
                                clean_margin=tmargin.cpu().numpy()[idx], k=L.k, m=m, E=L.E)
            w = 1.0 / pi
            Dn = float((w * cap["D_native"].numpy()).sum())
            rec = {"layer": l, "setting": setting, "n_tok": int(len(idx)), "violations": viol,
                   "kkt_max": float(cap["kkt"].max()),
                   "reweight_frac": float((w * (cap["D_native"] - cap["D_weight"]).numpy()).sum() / Dn),
                   "exchange_frac": float((w * (cap["D_weight"] - cap["D_swap"]).numpy()).sum() / Dn),
                   "pool_frac": float((w * (cap["D_native"] - cap.get("D_pool", cap["D_swap"])).numpy()).sum() / Dn),
                   "rand_vs_weight": float((w * (cap["D_rand"] - cap["D_weight"]).numpy()).sum() / Dn) if "D_rand" in cap else None,
                   "replay_frac": float((w * (cap["D_native"].numpy() - D_replay.numpy())).sum() / Dn),
                   "swap_rate": float(cap["swapped"].float().mean()), "energy_frac_native": float(Dn / (w * info["c"].numpy()).sum()),
                   "gain_mean": float(info["g0"].mean()), "gain_p05": float(info["g0"].quantile(0.05)),
                   "teacher_pool_recall": float(tin.float().mean()), "secs": round(time.time() - t1, 1)}
            r.log(rec)
            summary.append(rec)
            lmio.progress("r03_layer", li * 2 + (setting == "qprefix") + 1, 2 * len(layers))
        del V
    r.save_json("r03_summary.json", {"layers": layers, "rows": summary, "quant": r.qrep["code_sha256"]})
    return summary


# ------------------------------------------------------------------ R04 geometry controls (from R03 traces)
def r04(r):
    cfg = r.cfg
    src = prev_dir(cfg, "r03_summary.json")
    from scipy.stats import spearmanr
    files = sorted(f for f in os.listdir(src) if f.startswith("trace_") and f.endswith(".npz"))
    rows = []
    for f in files:
        z = np.load(os.path.join(src, f))
        w = 1 / z["pi"]
        Dn, Dw, Ds = z["D_native"], z["D_weight"], z["D_swap"]
        rel = (Dw - Ds) / np.maximum(Dn, 1e-30)
        G, b, c = z["G"].astype(np.float64), z["b"].astype(np.float64), z["c"]
        k = int(z["k"]); m = int(z["m"])
        diag = np.sqrt(np.maximum(np.einsum("tii->ti", G), 1e-30))
        cos = G / (diag[:, :, None] * diag[:, None, :])
        cos_in_out = cos[:, :k, k:].max(-1).mean(-1) if m > k else np.zeros(len(c))
        a0 = z["a0"].astype(np.float64)
        ynat_y = (b[:, :k] * a0).sum(-1); ynat_n = np.einsum("ti,tij,tj->t", a0, G[:, :k, :k], a0)
        cos_native = ynat_y / np.sqrt(np.maximum(ynat_n * c, 1e-30))
        expo = np.bincount(z["top1"], minlength=int(z["E"]))[z["top1"]] / len(z["top1"])
        hull = Dw / np.maximum(c, 1e-30)
        preds = {"neg_margin": -z["margin"], "gain": z["g0"], "exposure": expo, "cos_in_out": cos_in_out,
                 "hull_dist": hull, "native_rel_mse": Dn / np.maximum(c, 1e-30)}
        sp_ = {k_: float(spearmanr(v, rel).statistic) if np.std(v) > 0 and np.std(rel) > 0 else float("nan") for k_, v in preds.items()}
        # matched: within D_native/c quintiles (same MSE), exchange increment by margin half
        mse_bin = np.searchsorted(np.quantile(Dn / np.maximum(c, 1e-30), [.2, .4, .6, .8]), Dn / np.maximum(c, 1e-30))
        mlow = z["margin"] <= np.median(z["margin"])
        matched = []
        for q in range(5):
            s_ = mse_bin == q
            if (s_ & mlow).sum() >= 5 and (s_ & ~mlow).sum() >= 5:
                matched.append(float(rel[s_ & mlow].mean() - rel[s_ & ~mlow].mean()))
        strata = {}
        for s in np.unique(z["stratum"]):
            sel = z["stratum"] == s
            strata[int(s)] = {"n": int(sel.sum()), "rel_exchange": float((w[sel] * (Dw - Ds)[sel]).sum() / max((w[sel] * Dn[sel]).sum(), 1e-30))}
        rec = {"file": f, "n": int(len(c)), "spearman_rel_exchange": sp_,
               "matched_lowmargin_minus_high_by_mse_quintile": matched,
               "rand_swap_beats_reweight_frac": float((z["D_rand"] < Dw - 1e-12).mean()),
               "rand_swap_native_w_vs_native": float((z["D_rand_native_w"] - Dn).mean() / max(Dn.mean(), 1e-30)),
               "cos_native_mean": float(np.nanmean(cos_native)), "strata": strata,
               "finite": bool(np.isfinite(rel).all() and np.isfinite(cos_native).all()),
               "projected_metric": "NOT_RUN (needs Jacobian sketch; deferred to R14/R17 per plan)"}
        rows.append(rec)
        r.log(rec)
    valid = bool(rows) and all(x["finite"] for x in rows)
    r.save_json("r04_summary.json", {"valid": valid, "n_files": len(rows), "src": os.path.basename(os.path.normpath(src))})
    return rows


# ------------------------------------------------------------------ R05 oracle-to-router fitting
def arm_configs_staged(score_fn, base):
    """Staged dev selection: T in {1,.7,2} (lam 1e-5, mu 0) -> lam 1e-3 -> mu 0.1. Exactly 5 configs."""
    tried = []
    best = None
    for T in (1.0, 0.7, 2.0):
        c = dict(base, T=T, lam=1e-5, mu=0.0); s = score_fn(c); tried.append((s, c))
        if best is None or s < best[0]:
            best = (s, c)
    c = dict(best[1], lam=1e-3); s = score_fn(c); tried.append((s, c))
    if s < best[0]:
        best = (s, c)
    c = dict(best[1], mu=0.1); s = score_fn(c); tried.append((s, c))
    if s < best[0]:
        best = (s, c)
    return best, tried


def _split_layer_data(ctx, L, Tc, Sc, idx):
    it = torch.as_tensor(idx, device=ctx.device)
    yT = Tc["y"][it] + (Tc["sh"][it] if Tc["sh"] is not None else 0)
    x = Sc["h"][it]
    y_t = yT - (Sc["sh"][it] if Sc["sh"] is not None else 0)
    return x, y_t, Sc["logits"][it], Tc["logits"][it]


def train_inputs(ctx, L, x, y_t, logits, tlogits, m, seed, nval):
    """Oracle targets on calibration tokens (h_q). Returns tr dict, cap, V pool (device)."""
    cap, info, V = layer_oracle(L, x, y_t, logits, m, seed=seed)
    tprobs = torch.softmax(tlogits.float(), -1).cpu()
    tsel = torch.topk(tprobs, L.k, -1).indices
    tr = dict(probs0=info["probs0"], tprobs=tprobs, pool=info["pool"], g0=info["g0"].float(), a0=info["a0"],
              margin=info["margin"], tsel=tsel, k=L.k)
    return tr, cap, V


def r05(r):
    cfg = r.cfg
    ctx, sp = setup(r, quant=cfg.get("quant", "gptq"))
    seed = int(cfg.get("seed", 17)); bs = cfg.get("bs", 8)
    layers = pick_layers(ctx, cfg.get("n_layers", 6))
    ntr, nval, ndev, nmech = (48, 16, 32, 64) if r.smoke else (cfg.get("n_train", 8192), 1024, 4096, cfg.get("tokens_per_layer", 8192))
    tcfg = dict(steps=60 if r.smoke else 1500, batch=256 if not r.smoke else 16, check_every=10 if r.smoke else 100, patience=3,
                lr=5e-4, seed=seed)
    ncal = 8 if r.smoke else cfg.get("n_cal_docs", 128)
    cal_ids = sp["cal"]["ids"][:ncal]
    rng = np.random.default_rng(seed)
    t0 = time.time()
    per = {}
    for split, ids in (("cal", cal_ids), ("dev", sp["dev"]["ids"]), ("mech", sp["mech"]["ids"])):
        Tc = collect(ctx, ids, layers, "teacher", bs)
        Sc = collect(ctx, ids, layers, "student", bs)
        N, Sq = ids.shape
        doc, pos = flat_doc_pos(N, Sq)
        for l in layers:
            L = ctx.layers[l]
            if split == "mech":
                _, _, _, _, tm, tt = native_route_feats(L, Tc[l]["logits"])
                idx, pi, _ = S.stratified_sample(tm.cpu().numpy(), tt.cpu().numpy(), nmech, seed * 1000 + l)
            else:
                n = ntr + nval if split == "cal" else ndev
                idx = np.sort(rng.choice(N * Sq, size=min(n, N * Sq), replace=False)); pi = np.ones(len(idx))
            x, y_t, lg, tlg = _split_layer_data(ctx, L, Tc[l], Sc[l], idx)
            per[(split, l)] = dict(x=x, y=y_t, logits=lg, tlogits=tlg, doc=doc[idx], pi=pi)
        del Tc, Sc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    r.tick("trace_s", t0)
    lmio.progress("r05_traces", 1, 4)
    # ---- oracle targets and training inputs per layer
    prep = {}
    for l in layers:
        L = ctx.layers[l]; m = min(L.E, L.k + 4)
        c = per[("cal", l)]
        perm = rng.permutation(len(c["x"]))
        tri, vai = torch.as_tensor(np.sort(perm[nval:])), torch.as_tensor(np.sort(perm[:nval]))
        tr, cap, V = train_inputs(ctx, L, c["x"][tri.to(ctx.device)], c["y"][tri.to(ctx.device)], c["logits"][tri.to(ctx.device)],
                                  c["tlogits"][tri.to(ctx.device)], m, seed + l, nval)
        prep[l] = dict(tr=tr, cap=cap, V=V, htr=c["x"][tri.to(ctx.device)], ytr=c["y"][tri.to(ctx.device)],
                       hval=c["x"][vai.to(ctx.device)], yval=c["y"][vai.to(ctx.device)])
        r.log({"phase": "cal_oracle", "layer": l, "swap_rate": float(cap["swapped"].float().mean()),
               "exchange_frac": float((cap["D_weight"] - cap["D_swap"]).sum() / cap["D_native"].sum()),
               "violations": O.check_nesting(cap)})
    lmio.progress("r05_targets", 2, 4)
    dev_native = {l: R.block_mse(ctx.layers[l], per[("dev", l)]["x"], per[("dev", l)]["y"]).mean().item() for l in layers}
    trained = {}  # (arm, cfg_key, l) -> dW

    def fit(arm, c):
        key = json.dumps(c, sort_keys=True)
        tot = 0.0
        for l in layers:
            L = ctx.layers[l]; p = prep[l]
            d = dict(htr=p["htr"], ytr=p["ytr"], hval=p["hval"], yval=p["yval"])
            if arm == "direct":
                d.update(V=p["V"], pool=p["tr"]["pool"].to(ctx.device))
            else:
                Z, wt = R.make_targets(arm, p["tr"], p["cap"], seed=seed + l)
                d.update(Z=Z.to(ctx.device).float(), wt=wt.to(ctx.device).float())
            dW, info = R.train_arm(L, arm, d, dict(tcfg, **c))
            trained[(arm, key, l)] = (dW, info)
            dv = R.block_mse(L, per[("dev", l)]["x"], per[("dev", l)]["y"], W=R.fold(L.Wr, dW)).mean().item()
            tot += dv / max(dev_native[l], 1e-30)
            r.log({"phase": "fit", "arm": arm, "cfg": c, "layer": l, "dev_rel_mse": dv / max(dev_native[l], 1e-30), **info},
                  "fits.jsonl")
        return tot / len(layers)

    selected = {}
    fixed = cfg.get("fixed_cfg")  # R08: frozen candidate configs, no re-selection
    for ai, arm in enumerate(R.TRAINED_ARMS):
        if fixed:
            c = dict(ARM_CFG_DEFAULT, lr=tcfg["lr"], **fixed.get(arm, {}))
            selected[arm] = {"cfg": c, "dev_rel_mse": fit(arm, c), "n_configs": 1, "frozen": True}
        else:
            best, tried = arm_configs_staged(lambda c, a=arm: fit(a, c), {"lr": tcfg["lr"]})
            selected[arm] = {"cfg": best[1], "dev_rel_mse": best[0], "n_configs": len(tried)}
        r.log({"phase": "select", "arm": arm, **selected[arm]})
        lmio.progress("r05_arm", ai + 1, len(R.TRAINED_ARMS))
    # ---- held-out mechanism evaluation (selected config per arm; same tokens for all arms)
    for l in layers:
        L = ctx.layers[l]; e = per[("mech", l)]; m = min(L.E, L.k + 4)
        cap, info, _ = layer_oracle(L, e["x"], e["y"], e["logits"], m, seed=seed + l)
        cols = {"D_native": cap["D_native"].numpy(), "D_weight": cap["D_weight"].numpy(), "D_swap": cap["D_swap"].numpy()}
        cols["native"] = R.block_mse(L, e["x"], e["y"]).numpy()
        dWs = {}
        for arm in R.TRAINED_ARMS:
            dW, _ = trained[(arm, json.dumps(selected[arm]["cfg"], sort_keys=True), l)]
            dWs[arm] = dW
            cols[arm] = R.block_mse(L, e["x"], e["y"], W=R.fold(L.Wr, dW)).numpy()
        g = torch.Generator(device="cpu").manual_seed(seed + 31 * l)
        nz = torch.randn(dWs["swap"].shape, generator=g).to(dWs["swap"].device)
        nz = nz / nz.norm().clamp(min=1e-30) * dWs["swap"].norm()
        cols["noise"] = R.block_mse(L, e["x"], e["y"], W=R.fold(L.Wr, nz)).numpy()
        tl = e["tlogits"].float()
        tp = torch.softmax(tl, -1); tv, tix = torch.topk(tp, L.k, -1)
        if L.norm:
            tv = tv / tv.sum(-1, keepdim=True)
        rep = L.expert_fwd(e["x"], tix, tv.to(e["x"].dtype), quant=True)
        cols["oracle_fp_replay"] = ((rep.float() - e["y"].float()) ** 2).sum(-1).double().cpu().numpy()
        cols["oracle_binary_replay"] = np.minimum(cols["native"], cols["oracle_fp_replay"])
        # routing change rate, load, AUC for beneficial swaps
        s0 = torch.topk(e["logits"].float(), L.k, -1).indices
        extra = {}
        ben = (cap["swapped"].numpy()) & (((cap["D_weight"] - cap["D_swap"]) / cap["D_native"].clamp(min=1e-30)).numpy() > 1e-3)
        for arm, dW in list(dWs.items()) + [("noise", nz)]:
            lg = (e["x"].float() @ R.fold(L.Wr, dW).float().t())
            si = torch.topk(lg, L.k, -1).indices
            changed = (torch.sort(si, -1).values != torch.sort(s0, -1).values).any(-1)
            load = torch.bincount(si.reshape(-1), minlength=L.E).float()
            srt = torch.sort(lg.gather(1, s0), -1).values[:, 0]
            nonmem = lg.scatter(1, s0, float("-inf")).max(-1).values
            score = (nonmem - srt).cpu().numpy()
            extra[arm] = {"route_change_rate": float(changed.float().mean()), "load_max_over_mean": float(load.max() / load.mean()),
                          "auc_beneficial_swap": R.auc(score, ben)}
        extra["margin_feature_auc"] = R.auc(-info["margin"].numpy(), ben)
        n0 = torch.bincount(s0.reshape(-1), minlength=L.E).float()
        extra["native_load_max_over_mean"] = float(n0.max() / n0.mean())
        np.savez_compressed(os.path.join(r.out, f"mech_L{l}.npz"), doc=e["doc"], pi=e["pi"], **cols)
        w = 1 / e["pi"]
        summ = {a: float((w * v).sum() / (w * cols["D_native"]).sum()) for a, v in cols.items()}
        r.log({"phase": "mech", "layer": l, "rel_to_D_native": summ, "diag": extra})
    lmio.progress("r05_eval", 4, 4)
    sel_cfg = {a: v["cfg"] for a, v in selected.items()}
    r.save_json("r05_summary.json", {"layers": layers, "selected": selected, "selected_cfg": sel_cfg,
                                     "code_sha256": r.qrep["code_sha256"], "train_tokens_per_layer": ntr, "val_tokens": nval})
    return selected


# ------------------------------------------------------------------ R06 causal transfer (progressive, all MoE layers)
R06_LAYER_ARMS = ("swap", "imitation", "direct", "reweight", "placebo")
R06_LM_ARMS = ("lm_ft", "router_kd")


def _fingerprint(ctx):
    return float(sum(float(L.Wgu_q.double().sum() + L.Wd_q.double().abs().sum()) for L in ctx.layers))


def r06(r):
    cfg = r.cfg
    ctx, sp = setup(r, quant=cfg.get("quant", "gptq"))
    seed = int(cfg.get("seed", 17)); bs = cfg.get("bs", 8)
    sel_cfg = cfg.get("arm_cfg") or {}
    nL = len(ctx.layers)
    ntr, nval = (48, 16) if r.smoke else (cfg.get("n_train", 8192), 1024)
    tcfg = dict(steps=60 if r.smoke else 1500, batch=16 if r.smoke else 256, check_every=10 if r.smoke else 100, patience=3,
                lr=5e-4, seed=seed)
    ncal = 8 if r.smoke else cfg.get("n_cal_docs", 64)
    cal = sp["cal"]["ids"][:ncal]; N, Sq = cal.shape
    rng = np.random.default_rng(seed)
    fp0 = _fingerprint(ctx)
    # teacher captures on calibration docs, all layers, subsampled once (reused by every arm)
    t0 = time.time()
    Tc = collect(ctx, cal, list(range(nL)), "teacher", bs)
    tsamp = {}
    for l in range(nL):
        idx = np.sort(rng.choice(N * Sq, size=min(ntr + nval, N * Sq), replace=False))
        it = torch.as_tensor(idx, device=ctx.device)
        tsamp[l] = dict(idx=it, yT=Tc[l]["y"][it] + (Tc[l]["sh"][it] if Tc[l]["sh"] is not None else 0),
                        tlogits=Tc[l]["logits"][it], perm=rng.permutation(len(idx)))
    del Tc
    r.tick("teacher_trace_s", t0)
    routers = {"native": {}}
    want = cfg.get("r06_arms")
    layer_arms = [a for a in R06_LAYER_ARMS if not want or a in want]
    lm_arms = [a for a in R06_LM_ARMS if not want or a in want]
    n_arms = len(layer_arms) + len(lm_arms) + 1
    for ai, arm in enumerate(layer_arms):
        c = dict(ARM_CFG_DEFAULT, **sel_cfg.get(arm, {}))
        ctx.router_w = {}
        t1 = time.time()
        for l in range(nL):
            L = ctx.layers[l]; m = min(L.E, L.k + 4)
            Sc = collect(ctx, cal, [l], "student", bs)[l]
            ts = tsamp[l]; it = ts["idx"]
            x = Sc["h"][it]; y_t = ts["yT"] - (Sc["sh"][it] if Sc["sh"] is not None else 0)
            lg = Sc["logits"][it]
            tri = torch.as_tensor(np.sort(ts["perm"][nval:]), device=ctx.device)
            vai = torch.as_tensor(np.sort(ts["perm"][:nval]), device=ctx.device)
            d = dict(htr=x[tri], ytr=y_t[tri], hval=x[vai], yval=y_t[vai])
            if arm == "direct":
                pool = pool_of(L, lg[tri], m)
                d.update(V=L.expert_outputs(x[tri], pool, quant=True), pool=pool)
            else:
                tr, cap, V = train_inputs(ctx, L, x[tri], y_t[tri], lg[tri], ts["tlogits"][tri], m, seed + l, nval)
                del V
                Z, wt = R.make_targets(arm, tr, cap, seed=seed + l)
                d.update(Z=Z.to(ctx.device).float(), wt=wt.to(ctx.device).float())
            dW, info = R.train_arm(L, arm, d, dict(tcfg, **c))
            ctx.router_w[l] = R.fold(L.Wr, dW)
            r.log({"phase": "progressive", "arm": arm, "layer": l, **info}, "fits.jsonl")
            del Sc, d
        routers[arm] = dict(ctx.router_w)
        r.log({"phase": "arm_trained", "arm": arm, "secs": round(time.time() - t1, 1)})
        lmio.progress("r06_arm", ai + 1, n_arms)
    # end-to-end router-only fine-tuning controls (same trainable params: Delta W of every router)
    for i, arm in enumerate(lm_arms):
        routers[arm] = lm_router_ft(r, ctx, cal, arm, tcfg, seed)
        lmio.progress("r06_arm", len(layer_arms) + i + 1, n_arms)
    ctx.router_w = {}
    torch.save({a: {l: w.cpu() for l, w in d.items()} for a, d in routers.items()}, os.path.join(r.out, "routers.pt"))
    # ---- evaluation: teacher-forced replay (dev + mech) and free-run suffix KL (dev)
    ev = {}
    ndrift = 4 if r.smoke else 16
    for split in ("dev", "mech"):
        ids = sp[split]["ids"]
        ctx.router_w = {}
        _, th = M.run(ctx, ids, "teacher", bs=bs, return_hidden=True)
        tnll, tacc, _ = M.token_logprobs(ctx.model, th, ids)
        dcap_T = collect(ctx, ids[:ndrift], list(range(nL)), "teacher", bs)
        for arm, rw in routers.items():
            ctx.router_w = rw
            ctx.count_load = True; ctx.load = {}; ctx.routes_k = {}
            _, sh = M.run(ctx, ids, "student", bs=bs, return_hidden=True)
            ctx.count_load = False
            nll, acc, kl = M.token_logprobs(ctx.model, sh, ids, teacher_hidden=th)
            exact_k = all(all(k == ctx.layers[l].k for k in v) for l, v in ctx.routes_k.items())
            loads = {l: float(v.max().float() / v.float().mean()) for l, v in ctx.load.items()}
            dcap = collect(ctx, ids[:ndrift], list(range(nL)), "student", bs)
            drift = [float(((dcap[l]["h"].float() - dcap_T[l]["h"].float()).norm() / dcap_T[l]["h"].float().norm()).item()) for l in range(nL)]
            del dcap
            np.savez_compressed(os.path.join(r.out, f"eval_{split}_{arm}.npz"), nll=nll.numpy(), acc=acc.numpy(), kl=kl.numpy(),
                                doc=np.array(sp[split]["doc"]))
            rec = {"phase": "eval", "split": split, "arm": arm, "nll": float(nll.mean()), "acc": float(acc.mean()),
                   "kl": float(kl.mean()), "teacher_nll": float(tnll.mean()), "exact_k": exact_k,
                   "load_max_over_mean_mean": float(np.mean(list(loads.values()))), "drift_by_layer": drift}
            ev[(split, arm)] = rec
            r.log(rec)
        del th, dcap_T
    # free-run on dev prefixes
    dev = sp["dev"]["ids"]
    P = dev.shape[1] // 2; G = 8 if r.smoke else cfg.get("gen_tokens", 64)
    for arm, rw in routers.items():
        ctx.router_w = rw
        gen = M.greedy_generate(ctx, dev[:, :P], G, "student", bs=bs * 2)
        _, sh = M.run(ctx, gen, "student", bs=bs, return_hidden=True)
        ctx.router_w = {}
        _, th = M.run(ctx, gen, "teacher", bs=bs, return_hidden=True)
        tn, _, kl = M.token_logprobs(ctx.model, sh, gen, teacher_hidden=th)
        tnll_gen, _, _ = M.token_logprobs(ctx.model, th, gen)
        suf = slice(P - 1, P - 1 + G - 1)
        np.savez_compressed(os.path.join(r.out, f"freerun_{arm}.npz"), kl=kl[:, suf].numpy(),
                            teacher_nll_gen=tnll_gen[:, suf].numpy(), doc=np.array(sp["dev"]["doc"]))
        r.log({"phase": "freerun", "arm": arm, "suffix_kl": float(kl[:, suf].mean()),
               "teacher_nll_of_gen": float(tnll_gen[:, suf].mean())})
    ctx.router_w = {}
    fp1 = _fingerprint(ctx)
    r.save_json("r06_summary.json", {"arms": list(routers), "codes_unchanged": fp0 == fp1, "fingerprint": fp0,
                                     "code_sha256": r.qrep["code_sha256"], "arm_cfg": sel_cfg,
                                     "eval": {f"{k[0]}:{k[1]}": v for k, v in ev.items()}})


def lm_router_ft(r, ctx, cal, arm, tcfg, seed):
    """GEMQ-style router-only FT (LM loss) / Router-KD (teacher next-token KL): Delta W for every router, jointly."""
    model = ctx.model
    dev = ctx.device
    dWs = {L.idx: torch.zeros(L.E, L.H, device=dev, requires_grad=True) for L in ctx.layers}
    opt = torch.optim.AdamW(list(dWs.values()), lr=tcfg["lr"], weight_decay=0.0)
    nval = max(1, cal.shape[0] // 8)
    tr_ids, va_ids = cal[nval:], cal[:nval]
    steps = 20 if r.smoke else r.cfg.get("lm_steps", 750)
    bsz = 2
    g = torch.Generator().manual_seed(seed)

    def set_router():
        ctx.router_w = {L.idx: (lambda L=L: R.fold(L.Wr, dWs[L.idx])) for L in ctx.layers}

    def loss_on(ids, grad=True):
        x = ids.to(dev)
        if arm == "router_kd":
            with torch.no_grad():
                ctx.mode = "teacher"; ctx.router_w = {}
                tlog = model(input_ids=x).logits.float()
        set_router(); ctx.mode = "student"
        with torch.set_grad_enabled(grad):
            lg = model(input_ids=x).logits.float()
            if arm == "lm_ft":
                loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
            else:
                tl = torch.log_softmax(tlog, -1)
                loss = (tl.exp() * (tl - torch.log_softmax(lg, -1))).sum(-1).mean()
            loss = loss + tcfg.get("lam", 1e-5) * sum((d ** 2).sum() for d in dWs.values())
        return loss

    def val():
        with torch.no_grad():
            return float(np.mean([loss_on(va_ids[i:i + bsz], grad=False).item() for i in range(0, len(va_ids), bsz)]))

    best = (val(), {l: d.detach().clone() for l, d in dWs.items()}, 0); bad = 0
    check = max(1, tcfg["check_every"] // 2)
    for step in range(1, steps + 1):
        ix = torch.randint(0, tr_ids.shape[0], (bsz,), generator=g)
        loss = loss_on(tr_ids[ix])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % check == 0:
            v = val()
            if v < best[0]:
                best = (v, {l: d.detach().clone() for l, d in dWs.items()}, step); bad = 0
            else:
                bad += 1
                if bad >= tcfg["patience"]:
                    break
    ctx.router_w = {}
    r.log({"phase": "lm_ft", "arm": arm, "best_step": best[2], "val": best[0], "steps_run": step}, "fits.jsonl")
    return {L.idx: R.fold(L.Wr, best[1][L.idx]) for L in ctx.layers}


NODES = {"R02": r02, "R03": r03, "R04": r04, "R05": r05, "R06": r06}
