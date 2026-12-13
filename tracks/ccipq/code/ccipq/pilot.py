"""C2-01 — Qwen2.5-0.5B-Instruct source-stratified W3A16 micro-pilot (PREREG §1 C-G3, §4). GPU job, prepared only.

Pipeline (one shard, model loaded once):
  1 benchmark (bench.build from staged CounterFact) -> FP teacher eligibility -> calib pool (n_cal prompts/stratum) and
    eval set (32 eligible pairs/stratum), disjoint splits (asserted);
  2 FP references: candidate scores, WikiText-2 test PPL;
  3 uniform GPTQ W2/W3/W4 (asym g128) on 128x2048 C4 tokens -> weight banks; single-group swaps around W3 ->
    per-source / pooled normalised information drops on the calib pool (cross-fitted candidate probe);
  4 allocations: ccipq (minimax), infoq_style (pooled sum), prism_style (attention-high prior), exhaustive 3^8 search
    under the exact-byte budget; final arms re-quantised sequentially with GPTQ at their allocation;
  5 baselines awq_w3, fidelityq_style; validation arms gptq_w4_sym / awq_w4 vs official AutoGPTQ / AutoAWQ checkpoints;
  6 every arm: calib-pool + eval candidate scores, held-out normalised info loss per source, accuracy, WikiText-2 PPL,
    exact bytes -> arms.jsonl; per-example eval scores -> eval_scores.jsonl.
All batched GPU passes go through bs_fallback.run_with_fallback (batch size never changes results: fp32, right
padding, per-sequence reductions)."""
import itertools
import json
import os
import time

import numpy as np

from . import bench, llm, quant
from .common import append_jsonl, write_json, sha16, sha256_file

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REF_GPTQ = "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4"
REF_AWQ = "Qwen/Qwen2.5-0.5B-Instruct-AWQ"
C4 = "allenai/c4/en/c4-train.00000-of-01024.json"
WT2 = "Salesforce/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet"
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
SUBSEQ = [("q_proj", "k_proj", "v_proj"), ("o_proj",), ("gate_proj", "up_proj"), ("down_proj",)]
BITS = (2, 3, 4)
N_EVAL_PAIRS = 32
SEED = 17


# ----------------------------------------------------------------------------------------------- groups / bytes
def groups(n_layers):
    q = n_layers // 4
    G = {}
    for i in range(4):
        layers = range(i * q, (i + 1) * q if i < 3 else n_layers)
        G[f"A{i + 1}"] = [f"model.layers.{l}.self_attn.{m}" for l in layers for m in ATTN]
        G[f"M{i + 1}"] = [f"model.layers.{l}.mlp.{m}" for l in layers for m in MLP]
    return G


def alloc_bytes(alloc, G, shapes):
    return sum(quant.linear_bytes(*shapes[m], alloc[g]) for g in G for m in G[g])


def enumerate_allocs(G, shapes, budget):
    names = sorted(G)
    for bits in itertools.product(BITS, repeat=len(names)):
        a = dict(zip(names, bits))
        b = alloc_bytes(a, G, shapes)
        if b <= budget:
            yield a, b


def choose(G, shapes, budget, base_l, delta, kind, pooled_base=None, pooled_delta=None):
    """Exhaustive argmin. base_l[s], delta[(g, b)][s] (additive model around uniform W3)."""
    S = sorted(base_l)
    best, bk = None, None
    for a, by in enumerate_allocs(G, shapes, budget):
        if kind == "pooled":
            v = pooled_base + sum(pooled_delta[(g, a[g])] for g in a if a[g] != 3)
            key = (v, by, tuple(a[g] for g in sorted(a)))
        else:
            ls = [base_l[s] + sum(delta[(g, a[g])][s] for g in a if a[g] != 3) for s in S]
            key = ((max(ls), sum(ls)) if kind == "minimax" else (sum(ls) / len(ls), max(ls))) + \
                  (by, tuple(a[g] for g in sorted(a)))
        if bk is None or key < bk:
            best, bk = a, key
    return best, bk


def prism_alloc(G, shapes, budget, pooled_delta):
    a = {g: (4 if g.startswith("A") else 3) for g in G}
    mlps = sorted([g for g in G if g.startswith("M")], key=lambda g: (pooled_delta[(g, 2)], g))
    for g in mlps:
        if alloc_bytes(a, G, shapes) <= budget:
            break
        a[g] = 2
    if alloc_bytes(a, G, shapes) > budget:   # still infeasible -> lower attention, least sensitive first
        for g in sorted([g for g in G if g.startswith("A")], key=lambda g: (pooled_delta[(g, 3)] if (g, 3) in
                                                                               pooled_delta else 0, g)):
            a[g] = 3
            if alloc_bytes(a, G, shapes) <= budget:
                break
    return a


# ----------------------------------------------------------------------------------------------- model plumbing
class _Stop(Exception):
    pass


class Runner:
    def __init__(self, model, tok, device, log=print):
        import torch
        self.torch = torch
        self.model, self.tok, self.device, self.log = model, tok, device, log
        self.fp_state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
        self.lin = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "layers." in n}
        self.shapes = {n: (m.out_features, m.in_features) for n, m in self.lin.items()}

    def restore_fp(self):
        self.model.load_state_dict({k: v.to(self.device) for k, v in self.fp_state.items()})

    def set_weights(self, wmap):
        with self.torch.no_grad():
            for n, W in wmap.items():
                self.lin[n].weight.copy_(W.to(self.device, self.lin[n].weight.dtype))

    def set_state(self, state):
        with self.torch.no_grad():
            sd = self.model.state_dict()
            for k, v in state.items():
                sd[k].copy_(v.to(self.device, sd[k].dtype))

    # ---------------- candidate scoring (hidden states + lm_head only at candidate positions)
    def _score(self, seqs):
        torch = self.torch
        L = max(len(s) for s, _ in seqs)
        ids = torch.zeros((len(seqs), L), dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, (s, _) in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
        ids, att = ids.to(self.device), att.to(self.device)
        with torch.no_grad():
            h = self.model.model(input_ids=ids, attention_mask=att).last_hidden_state
            sums, ns = [], []
            for i, (s, nc) in enumerate(seqs):
                T = len(s)
                lg = self.model.lm_head(h[i, T - nc - 1:T - 1]).float()
                lp = torch.log_softmax(lg, -1).gather(1, ids[i, T - nc:T, None]).squeeze(1)
                sums.append(float(lp.sum()))
                ns.append(nc)
        return sums, ns

    def score(self, items, key):
        from bs_fallback import iter_batches
        enc = llm.encode(self.tok, items)
        seqs = [(p + c, len(c)) for p, cs in enc for c in cs]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))   # length-sorted, results re-ordered
        res = iter_batches([seqs[i] for i in order], self._score, key)
        sums = [x for r in res for x in r[0]]
        ns = [x for r in res for x in r[1]]
        S = np.empty(len(seqs))
        N = np.empty(len(seqs))
        S[order] = sums
        N[order] = ns
        return S.reshape(-1, 4), N.reshape(-1, 4)

    # ---------------- WikiText-2 PPL (chunked lm_head)
    def ppl(self, windows):
        from bs_fallback import iter_batches
        torch = self.torch

        def f(batch):
            x = torch.stack(batch).to(self.device)
            out = []
            with torch.no_grad():
                h = self.model.model(input_ids=x).last_hidden_state
                for i in range(len(x)):
                    nll = 0.0
                    for j in range(0, x.shape[1] - 1, 512):
                        lg = self.model.lm_head(h[i, j:min(j + 512, x.shape[1] - 1)]).float()
                        tgt = x[i, j + 1:min(j + 513, x.shape[1])]
                        nll += float(torch.nn.functional.cross_entropy(lg, tgt, reduction="sum"))
                    out.append(nll)
            return out
        res = iter_batches(list(windows), f, "ccipq-q05-ppl")
        tot = sum(x for r in res for x in r)
        ntok = sum(len(w) - 1 for w in windows)
        return float(np.exp(tot / ntok))

    # ---------------- layer-wise calibration helpers
    def layer_inputs(self, calib):
        """Inputs to decoder layer 0 for every calibration sequence + captured kwargs (batch-1 broadcastable)."""
        torch = self.torch
        layers = self.model.model.layers
        store = {}

        def pre(mod, args, kwargs):
            store["h"] = args[0] if args else kwargs["hidden_states"]
            store["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
            raise _Stop
        hdl = layers[0].register_forward_pre_hook(pre, with_kwargs=True)
        hs = []
        kw = None
        for x in calib:
            try:
                with torch.no_grad():
                    self.model(input_ids=x[None].to(self.device))
            except _Stop:
                pass
            hs.append(store["h"].detach())
            kw = store["kw"]
        hdl.remove()
        kw = {k: v for k, v in kw.items() if k in ("attention_mask", "position_ids", "position_embeddings",
                                                     "cache_position")}
        return torch.cat(hs), kw

    def layer_forward(self, layer, h, kw, reset=None):
        """Run one decoder layer over all calibration rows with bs fallback; returns outputs [n, T, d].
        reset(): called at the start of every attempt so hook accumulators never double-count after an OOM retry."""
        from bs_fallback import run_with_fallback
        torch = self.torch

        def f(bs):
            if reset is not None:
                reset()
            outs = []
            for i in range(0, len(h), bs):
                with torch.no_grad():
                    o = layer(h[i:i + bs], **kw)
                outs.append(o[0] if isinstance(o, tuple) else o)
            return torch.cat(outs)
        out, _ = run_with_fallback(f, "ccipq-q05-layerfwd")
        return out


def gptq_model(R, calib, bits_of, sym=False, log=print):
    """Sequential GPTQ over all decoder layers. bits_of: module name -> bits. Returns {name: dequantized W (cpu)}."""
    torch = R.torch
    R.restore_fp()
    h, kw = R.layer_inputs(calib)
    out = {}
    for li, layer in enumerate(R.model.model.layers):
        for sub in SUBSEQ:
            mods = {}
            for m in sub:
                full = f"model.layers.{li}.{'self_attn' if m in ATTN else 'mlp'}.{m}"
                mods[full] = R.lin[full]
            Hs = {n: torch.zeros(m.in_features, m.in_features, device=R.device, dtype=torch.float64)
                  for n, m in mods.items()}
            cnt = {"n": 0}

            def mk(n):
                def hook(mod, inp):
                    x = inp[0].reshape(-1, inp[0].shape[-1]).double()
                    Hs[n] += x.t() @ x
                    if n == next(iter(mods)):
                        cnt["n"] += x.shape[0]
                return hook
            hds = [mods[n].register_forward_pre_hook(mk(n)) for n in mods]

            def reset():
                for n in Hs:
                    Hs[n].zero_()
                cnt["n"] = 0
            R.layer_forward(layer, h, kw, reset=reset)
            for hd in hds:
                hd.remove()
            for n, m in mods.items():
                Q = quant.gptq(m.weight.data.float(), (Hs[n] / cnt["n"]).float(), bits_of[n], sym=sym)
                m.weight.data.copy_(Q.to(m.weight.dtype))
                out[n] = Q.cpu()
        h = R.layer_forward(layer, h, kw)
        if li % 6 == 0:
            log(f"[gptq] layer {li} done")
    return out


def awq_model(R, calib, bits, n_tok=16384, log=print):
    """AWQ-style reimplementation: per scaling group, grid-search alpha for s = mean|x|^alpha on the linear-output
    reconstruction loss, then per-group clip search (q/k excluded) ; o_proj unscaled (GQA)."""
    torch = R.torch
    R.restore_fp()
    h, kw = R.layer_inputs(calib)
    out = {}
    for li, layer in enumerate(R.model.model.layers):
        caps = {}

        def cap(n):
            def hook(mod, inp):   # every 16th token position (deterministic subsample)
                caps.setdefault(n, []).append(inp[0][:, ::16].reshape(-1, inp[0].shape[-1]).detach())
            return hook
        names = {m: f"model.layers.{li}.{'self_attn' if m in ATTN else 'mlp'}.{m}" for m in ATTN + MLP}
        hds = [R.lin[names[m]].register_forward_pre_hook(cap(m)) for m in ("q_proj", "o_proj", "gate_proj",
                                                                           "down_proj")]
        R.layer_forward(layer, h, kw, reset=caps.clear)
        for hd in hds:
            hd.remove()
        g = torch.Generator(device="cpu").manual_seed(SEED)
        X = {}
        for k, v in caps.items():
            v = torch.cat(v).float()
            idx = torch.randperm(v.shape[0], generator=g)[:n_tok].to(v.device)
            X[k] = v[idx]
        plan = [(("q_proj", "k_proj", "v_proj"), "q_proj", True), (("o_proj",), "o_proj", False),
                (("gate_proj", "up_proj"), "gate_proj", True), (("down_proj",), "down_proj", True)]
        for mods, xin, scaled in plan:
            x = X[xin]
            Ws = {m: R.lin[names[m]].weight.data.float() for m in mods}
            ref = {m: x @ Ws[m].t() for m in mods}
            s_best = torch.ones(x.shape[1], device=x.device)
            if scaled:
                xm = x.abs().mean(0)
                best = None
                for a in [i / 20 for i in range(20)]:
                    s = xm.pow(a).clamp(min=1e-4)
                    s = s / (s.max() * s.min()).sqrt()
                    err = sum(float(((x @ (quant.rtn(Ws[m] * s[None], bits) / s[None]).t()) - ref[m]).pow(2).mean())
                              for m in mods)
                    if best is None or err < best:
                        best, s_best = err, s
            for m in mods:
                Wsc = Ws[m] * s_best[None]
                xs = x / s_best[None]
                clip = None
                if m not in ("q_proj", "k_proj"):
                    clip = _clip_search(Wsc, xs, bits)
                Q = quant.rtn(Wsc, bits, clip=clip) / s_best[None]
                R.lin[names[m]].weight.data.copy_(Q.to(R.lin[names[m]].weight.dtype))
                out[names[m]] = Q.cpu()
        h = R.layer_forward(layer, h, kw)
        if li % 6 == 0:
            log(f"[awq] layer {li} done")
    return out


def _clip_search(W, x, bits, gs=quant.GS, grid=(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)):
    torch = __import__("torch")
    ng = W.shape[1] // gs
    xs = x[:2048]
    best = torch.full((W.shape[0], ng), float("inf"), device=W.device)
    clip = torch.ones((W.shape[0], ng), device=W.device)
    for c in grid:
        cc = torch.full((W.shape[0], ng), c, device=W.device)
        Q = quant.rtn(W, bits, clip=cc)
        for gi in range(ng):
            sl = slice(gi * gs, (gi + 1) * gs)
            e = ((xs[:, sl] @ (Q[:, sl] - W[:, sl]).t()) ** 2).mean(0)
            m = e < best[:, gi]
            best[m, gi] = e[m]
            clip[m, gi] = c
    return clip


def official_state(path, kind):
    """Full state dict of an official AutoGPTQ / AutoAWQ checkpoint with linears dequantized (norms / biases with
    folded AWQ scales are taken from the checkpoint too)."""
    from safetensors.torch import load_file
    st = {}
    for f in sorted(os.listdir(path)):
        if f.endswith(".safetensors"):
            st.update(load_file(os.path.join(path, f)))
    out = {}
    for k in list(st):
        if k.endswith(".qweight"):
            base = k[:-len(".qweight")]
            if kind == "gptq":
                W = quant.dequant_autogptq(st[base + ".qweight"], st[base + ".qzeros"], st[base + ".scales"],
                                           st[base + ".g_idx"])
            else:
                W = quant.dequant_autoawq(st[base + ".qweight"], st[base + ".qzeros"], st[base + ".scales"])
            out[base + ".weight"] = W
        elif not any(k.endswith(x) for x in (".qzeros", ".scales", ".g_idx")):
            out[k] = st[k]
    return out


# ----------------------------------------------------------------------------------------------- information metrics
def info_losses(Sfp_cal, Ncal, ycal, scal, Sa_cal, Nacal, Sfp_ev=None, Nev=None, yev=None, sev=None, Sa_ev=None,
                Naev=None, folds=None):
    """Per-source and pooled normalised information drop. Calibration mode (eval args None): cross-fitted on the
    calib pool. Eval mode: probes trained on the calib pool of the SAME arm, scored on eval (held-out)."""
    Ffp, Fa = llm.features(Sfp_cal, Ncal), llm.features(Sa_cal, Nacal)
    out = {}
    srcs = sorted(set(scal))
    pooled = {"num": [], "den": []}
    for s in srcs + ["pooled"]:
        m = np.ones(len(ycal), bool) if s == "pooled" else (scal == s)
        if Sfp_ev is None:
            nfp = llm.crossfit_probe_nll(Ffp[m], ycal[m], folds[m])
            na = llm.crossfit_probe_nll(Fa[m], ycal[m], folds[m])
            mg = np.zeros(m.sum())
            for k in np.unique(folds[m]):
                tr, te = folds[m] != k, folds[m] == k
                mg[te] = llm.marginal_nll(ycal[m][tr], ycal[m][te])
        else:
            me = np.ones(len(yev), bool) if s == "pooled" else (sev == s)
            Fe_fp, Fe_a = llm.features(Sfp_ev, Nev)[me], llm.features(Sa_ev, Naev)[me]
            nfp = llm.heldout_probe_nll(Ffp[m], ycal[m], Fe_fp, yev[me])
            na = llm.heldout_probe_nll(Fa[m], ycal[m], Fe_a, yev[me])
            mg = llm.marginal_nll(ycal[m], yev[me])
        Ifp = float((mg - nfp).mean())
        D = float((na - nfp).mean())
        out[s] = {"I_fp": Ifp, "D": D, "l": D / max(Ifp, 1e-6)}
    _ = pooled
    return out


# ----------------------------------------------------------------------------------------------- main
def run_c2_01(cfg, out):
    import torch
    import lmio
    t0 = time.time()
    T = {}
    smoke = bool(cfg.get("smoke"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.environ.setdefault("BS_CACHE", os.path.join(out, "bs_cache.json"))
    n_cal = int(cfg.get("n_cal", 512))
    n_seq, seqlen = (int(cfg.get("calib_seqs", 128)), int(cfg.get("calib_len", 2048)))
    log = print

    # ---------------- assets
    mpath = cfg.get("model_path") or lmio.find_model(MODEL)
    cf_path = cfg.get("cf_path") or lmio.find_data(bench.CF_FILE)
    c4_path = cfg.get("c4_path") or lmio.find_data(C4)
    wt_path = cfg.get("wt2_path") or lmio.find_data(WT2)
    ref_g = cfg.get("ref_gptq_path") or lmio.find_model(REF_GPTQ)
    ref_a = cfg.get("ref_awq_path") or lmio.find_model(REF_AWQ)
    missing = [k for k, v in (("model", mpath), ("counterfact", cf_path), ("c4", c4_path), ("wikitext2", wt_path),
                              ("ref_gptq", ref_g), ("ref_awq", ref_a)) if v is None]
    if missing and not smoke:
        lmio.fail(f"missing asset {missing}")
    if cf_path and sha256_file(cf_path) != bench.CF_SHA256 and not smoke:
        lmio.fail("missing asset counterfact sha256 mismatch")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.get("tokenizer_path") or mpath)
    model = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.float32).to(device).eval()
    R = Runner(model, tok, device, log)
    T["load_s"] = round(time.time() - t0, 1)
    log(f"QTRI_LOAD {MODEL} {T['load_s']}s")
    G = groups(len(model.model.layers))
    shapes = R.shapes
    budget = alloc_bytes({g: 3 for g in G}, G, shapes)
    other_bytes = sum(v.numel() * 2 for k, v in R.fp_state.items()
                      if not any(k == n + ".weight" for n in R.lin))

    # ---------------- benchmark, teacher eligibility, pools
    if smoke:
        items = cfg["smoke_items"]
    else:
        items, aud = bench.build(bench.load_cf(cf_path))
        write_json(os.path.join(out, "bench_audit.json"), aud)
        assert aud["total_overlap"] == 0 and aud["calib_name_in_heldout_prompt"] == 0
    # pair groups: P<->X counterfactual pairs span two strata (PREREG v1.1); C and M pairs are within-stratum
    GRP = {"P": "PX", "X": "PX", "C": "C", "M": "M"}
    pairs = {}
    for it in items:
        pairs.setdefault((it["split"], GRP[it["stratum"]]), {}).setdefault(it["pair_id"], []).append(it)
    n_ev = int(cfg.get("n_eval_pairs", N_EVAL_PAIRS))
    need = {("calib", "PX"): n_cal, ("calib", "C"): n_cal // 2, ("calib", "M"): n_cal // 2,
            ("eval", "PX"): 2 * n_ev, ("eval", "C"): n_ev, ("eval", "M"): n_ev}   # = n_cal / 64 prompts per stratum
    pools = {}
    for (split, grp), k_need in sorted(need.items()):
        pids = sorted(pairs.get((split, grp), {}), key=lambda p: sha16(f"{SEED}:{split}:{p}"))
        chosen, i = [], 0
        while len(chosen) < k_need and i < len(pids):
            chunk = pids[i:i + 4 * k_need]
            i += len(chunk)
            its = [x for p in chunk for x in sorted(pairs[(split, grp)][p], key=lambda z: z["member"])]
            S, _ = R.score(its, "ccipq-q05-score")
            ok = {}
            for x, srow in zip(its, S):
                ok.setdefault(x["pair_id"], []).append(int(np.argmax(srow)) == x["y"])
            elig = [p for p in chunk if (all(ok[p]) and len(ok[p]) == 2) or smoke]   # smoke: random model
            chosen += elig[:k_need - len(chosen)]
        pools[(split, grp)] = chosen
        append_jsonl(os.path.join(out, "pools.jsonl"), {"split": split, "group": grp, "n_pairs": len(chosen),
                                                        "needed": k_need, "scanned_pairs": i,
                                                        "pair_ids_sha": sha16("|".join(chosen))})
        if len(chosen) < k_need and not smoke:
            lmio.fail(f"BLOCKED: only {len(chosen)}/{k_need} eligible pairs for {split}:{grp}")
    cal = [x for g in ("PX", "C", "M") for p in pools[("calib", g)] for x in pairs[("calib", g)][p]]
    ev = [x for g in ("PX", "C", "M") for p in pools[("eval", g)] for x in pairs[("eval", g)][p]]
    assert not ({x["pair_id"] for x in cal} & {x["pair_id"] for x in ev})
    ycal = np.array([x["y"] for x in cal])
    scal = np.array([x["stratum"] for x in cal])
    yev = np.array([x["y"] for x in ev])
    sev = np.array([x["stratum"] for x in ev])
    folds = np.array([int(sha16(f"fold:{x['pair_id']}"), 16) % 5 for x in cal])   # pair-grouped folds
    T["pools_s"] = round(time.time() - t0, 1)

    # ---------------- calibration text + PPL windows
    if smoke:
        calib = [torch.randint(0, len(tok), (seqlen,)) for _ in range(n_seq)]
        windows = [torch.randint(0, len(tok), (seqlen,)) for _ in range(2)]
    else:
        calib = c4_calib(tok, c4_path, n_seq, seqlen)
        windows = wt2_windows(tok, wt_path, seqlen)
    write_json(os.path.join(out, "data_hashes.json"), {
        "calib_tokens_sha": sha16(b"".join(x.numpy().tobytes() for x in calib)),
        "wt2_tokens_sha": sha16(b"".join(x.numpy().tobytes() for x in windows)),
        "cal_prompts_sha": sha16("|".join(x["prompt_sha"] for x in cal)),
        "eval_prompts_sha": sha16("|".join(x["prompt_sha"] for x in ev)),
        "n_cal": len(cal), "n_eval": len(ev), "budget_bytes": budget, "other_fp16_bytes": other_bytes})

    def measure(arm, extra=None, bits=None, nbytes=None):
        Sc, Nc = R.score(cal, "ccipq-q05-score")
        Se, Ne = R.score(ev, "ccipq-q05-score")
        rec = {"arm": arm, "bytes": nbytes, "bits": bits, **(extra or {})}
        rec["ppl_wt2"] = R.ppl(windows)
        rec["acc"] = {st: float((Se[sev == st].argmax(1) == yev[sev == st]).mean()) for st in bench.STRATA}
        rec["model_nll"] = {st: float(llm.model_nll(Se[sev == st], yev[sev == st]).mean()) for st in bench.STRATA}
        if arm != "fp":
            rec["info"] = info_losses(FP["Sc"], FP["Nc"], ycal, scal, Sc, Nc, FP["Se"], FP["Ne"], yev, sev, Se, Ne)
            rec["worst_l"] = max(rec["info"][st]["l"] for st in bench.STRATA)
            rec["worst_src"] = max(bench.STRATA, key=lambda st: rec["info"][st]["l"])
        append_jsonl(os.path.join(out, "arms.jsonl"), rec)
        for x, s_, n_ in zip(ev, Se, Ne):
            append_jsonl(os.path.join(out, "eval_scores.jsonl"), {"arm": arm, "id": x["id"], "S": s_.tolist(),
                                                                   "N": n_.tolist()})
        log(f"[c2] arm {arm} worst_l={rec.get('worst_l')} ppl={rec['ppl_wt2']:.3f} {time.time() - t0:.0f}s")
        return rec, Sc, Nc

    FP = {}
    FP["Sc"], FP["Nc"] = R.score(cal, "ccipq-q05-score")
    FP["Se"], FP["Ne"] = R.score(ev, "ccipq-q05-score")
    measure("fp")
    T["fp_s"] = round(time.time() - t0, 1)

    # ---------------- weight banks + single-group sensitivities on the calib pool (cross-fitted)
    allmods = list(R.lin)
    bank = {}
    for b in BITS:
        bank[b] = gptq_model(R, calib, {n: b for n in allmods}, log=log)
        T[f"gptq_w{b}_s"] = round(time.time() - t0, 1)
    base_w = {n: bank[3][n] for n in allmods}

    def cal_losses(wmap):
        R.restore_fp()
        R.set_weights(wmap)
        Sc, Nc = R.score(cal, "ccipq-q05-score")
        return info_losses(FP["Sc"], FP["Nc"], ycal, scal, Sc, Nc, folds=folds)
    sens = {"base": cal_losses(base_w)}
    for g in sorted(G):
        for b in (2, 4):
            w = dict(base_w)
            w.update({n: bank[b][n] for n in G[g]})
            sens[f"{g}:{b}"] = cal_losses(w)
            append_jsonl(os.path.join(out, "sensitivity.jsonl"), {"group": g, "bits": b, **sens[f"{g}:{b}"]})
    append_jsonl(os.path.join(out, "sensitivity.jsonl"), {"group": "base", "bits": 3, **sens["base"]})
    T["sens_s"] = round(time.time() - t0, 1)
    base_l = {st: sens["base"][st]["l"] for st in bench.STRATA}
    delta = {(g, b): {st: sens[f"{g}:{b}"][st]["l"] - base_l[st] for st in bench.STRATA} for g in G for b in (2, 4)}
    pb = sens["base"]["pooled"]["l"]
    pdel = {(g, b): sens[f"{g}:{b}"]["pooled"]["l"] - pb for g in G for b in (2, 4)}
    a_c, kc = choose(G, shapes, budget, base_l, delta, "minimax")
    a_p, kp = choose(G, shapes, budget, base_l, delta, "pooled", pb, pdel)
    a_avg, _ = choose(G, shapes, budget, base_l, delta, "average")
    a_pr = prism_alloc(G, shapes, budget, pdel)
    allocs = {"ccipq": a_c, "infoq_style": a_p, "prism_style": a_pr, "avg_ablation": a_avg}
    write_json(os.path.join(out, "allocations.json"), {k: {"alloc": v, "bytes": alloc_bytes(v, G, shapes)}
                                                       for k, v in allocs.items()} | {"budget": budget,
                                                                                       "groups": G})

    # ---------------- arms
    def modbits(a):
        return {n: a[g] for g in G for n in G[g]}
    measure_q = {}
    R.restore_fp()
    R.set_weights(base_w)
    measure_q["gptq_w3"] = measure("gptq_w3", bits={g: 3 for g in G}, nbytes=budget)
    for name in ("ccipq", "infoq_style", "prism_style", "avg_ablation"):
        a = allocs[name]
        w = gptq_model(R, calib, modbits(a), log=log)
        R.restore_fp()
        R.set_weights(w)
        measure_q[name] = measure(name, bits=a, nbytes=alloc_bytes(a, G, shapes))
    # FidelityQ-style (KIC-inspired calibration selection)
    sel = kic_select(R, tok, c4_path, seqlen, n_seq, smoke)
    w = gptq_model(R, sel, {n: 3 for n in allmods}, log=log)
    R.restore_fp()
    R.set_weights(w)
    measure_q["fidelityq_style"] = measure("fidelityq_style", bits={g: 3 for g in G}, nbytes=budget)
    w = awq_model(R, calib, 3, log=log)
    R.restore_fp()
    R.set_weights(w)
    measure_q["awq_w3"] = measure("awq_w3", bits={g: 3 for g in G}, nbytes=budget)
    T["arms_s"] = round(time.time() - t0, 1)
    # ---------------- standard-library validation (W4)
    b4 = alloc_bytes({g: 4 for g in G}, G, shapes)
    w = gptq_model(R, calib, {n: 4 for n in allmods}, sym=True, log=log)
    R.restore_fp()
    R.set_weights(w)
    measure("gptq_w4_sym", nbytes=b4)
    w = awq_model(R, calib, 4, log=log)
    R.restore_fp()
    R.set_weights(w)
    measure("awq_w4", nbytes=b4)
    for name, p, kind in (("official_gptq_int4", ref_g, "gptq"), ("official_awq_int4", ref_a, "awq")):
        if p is None:
            continue
        R.restore_fp()
        R.set_state(official_state(p, kind))
        measure(name, nbytes=b4)
    R.restore_fp()
    T["validation_s"] = round(time.time() - t0, 1)
    return T, {"model": MODEL, "device": device, "n_cal": n_cal, "allocs": {k: v for k, v in allocs.items()}}


def c4_calib(tok, path, n, seqlen):
    import torch
    docs = []
    with open(path) as f:
        for line in f:
            docs.append(json.loads(line)["text"])
            if len(docs) >= 20000:
                break
    docs = sorted(docs, key=lambda d: sha16("c4cal:" + d))
    out = []
    for d in docs:
        ids = tok(d, add_special_tokens=False)["input_ids"]
        if len(ids) >= seqlen:
            out.append(torch.tensor(ids[:seqlen]))
        if len(out) >= n:
            break
    return out


def c4_pool(tok, path, n, seqlen, skip):
    import torch
    out = []
    docs = []
    with open(path) as f:
        for line in f:
            docs.append(json.loads(line)["text"])
            if len(docs) >= 40000:
                break
    docs = sorted(docs, key=lambda d: sha16("c4pool:" + d))
    for d in docs:
        ids = tok(d, add_special_tokens=False)["input_ids"]
        if len(ids) >= seqlen:
            out.append(torch.tensor(ids[:seqlen]))
        if len(out) >= n:
            break
    return out


def wt2_windows(tok, path, seqlen):
    import pandas as pd
    import torch
    text = "\n\n".join(pd.read_parquet(path)["text"].tolist())
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return [torch.tensor(ids[i:i + seqlen]) for i in range(0, len(ids) - seqlen + 1, seqlen)]


def kic_select(R, tok, c4_path, seqlen, n_seq, smoke):
    """KIC-inspired: rank 4*n_seq C4 candidates by the 99th-percentile token KL(FP || RTN-W3); keep the top n_seq."""
    import torch
    if smoke:
        pool = [torch.randint(0, len(tok), (seqlen,)) for _ in range(4 * n_seq)]
    else:
        pool = c4_pool(tok, c4_path, 4 * n_seq, seqlen, None)

    import copy
    R.restore_fp()
    qmodel = copy.deepcopy(R.model)
    with torch.no_grad():
        for n, m in qmodel.named_modules():
            if isinstance(m, torch.nn.Linear) and "layers." in n:
                m.weight.copy_(quant.rtn(m.weight.data.float(), 3).to(m.weight.dtype))

    def kl_q99(batch):
        x = torch.stack(batch).to(R.device)
        out = []
        with torch.no_grad():
            ha = R.model.model(input_ids=x).last_hidden_state
            hb = qmodel.model(input_ids=x).last_hidden_state
            for i in range(len(x)):
                kls = []
                for j in range(0, x.shape[1], 512):
                    a = torch.log_softmax(R.model.lm_head(ha[i, j:j + 512]).float(), -1)
                    b = torch.log_softmax(qmodel.lm_head(hb[i, j:j + 512]).float(), -1)
                    kls.append((a.exp() * (a - b)).sum(-1))
                out.append(float(torch.quantile(torch.cat(kls), 0.99)))
        return out
    from bs_fallback import iter_batches
    score = [x for r in iter_batches(pool, kl_q99, "ccipq-q05-kic") for x in r]
    del qmodel
    order = sorted(range(len(pool)), key=lambda i: (-score[i], i))
    return [pool[i] for i in order[:n_seq]]
