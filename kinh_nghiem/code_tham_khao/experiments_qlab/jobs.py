# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh 17, đường dẫn experiments/qlab/jobs.py (blob 4a333be), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
# jobs.py — Step-5 pilot jobs (V10). Inlined after qlab.py by build_jobs.py; CFG is injected.
#   wq    : SA-01 Tiered Waterfilling  x  M04-02 PGRE (global granularity control)  + RTN/GPTQ baselines
#   forq  : M04-03 SEA-lite / X-FORQ / X-B  (calibration objective for reasoning; flip + divergence audit)
#   kv    : SA-02 sigma-delta KV, SA-03 causal block-DCT KV (STaMP-style), KIVI-style, X-I2 context law
#   cnrg  : M04-01 CNRG  (pairwise block interactions; additive vs pairwise allocation)  — CPU job


# ==============================================================================================
# Allocation (Lagrangian + exact greedy budget fill)
# ==============================================================================================
def lagrangian_alloc(D, C, budget):
    """D, C: [N, K] float64 numpy (distortion, cost) per item/option; choose one option per item,
    minimise sum D subject to sum C <= budget. Returns chosen option index per item (int array)."""
    N, K = D.shape
    cmin = C.min(1).sum()
    if cmin > budget:
        raise ValueError(f"infeasible budget {budget} < min cost {cmin}")

    def choose(lam):
        return np.argmin(D + lam * C, axis=1)

    def cost(ch):
        return C[np.arange(N), ch].sum()

    lo, hi = 0.0, 1.0
    while cost(choose(hi)) > budget:
        hi *= 4.0
        if hi > 1e30:
            raise RuntimeError("lambda search diverged")
    if cost(choose(lo)) <= budget:
        return choose(lo)
    for _ in range(200):
        mid = math.sqrt(lo * hi) if lo > 0 else hi / 1e6
        if cost(choose(mid)) > budget:
            lo = mid
        else:
            hi = mid
        if hi / max(lo, 1e-300) < 1 + 1e-12:
            break
    ch = choose(hi)                      # feasible
    # greedy fill of the remaining slack with the most efficient single-item upgrades
    slack = budget - cost(ch)
    cur_d = D[np.arange(N), ch]; cur_c = C[np.arange(N), ch]
    dD = cur_d[:, None] - D                 # distortion reduction
    dC = C - cur_c[:, None]                 # extra cost
    ok = (dC > 0) & (dD > 0)
    eff = np.where(ok, dD / np.where(dC > 0, dC, 1), -np.inf)
    best = eff.argmax(1)
    order = np.argsort(-eff[np.arange(N), best])
    for i in order:
        k = best[i]
        if not np.isfinite(eff[i, k]):
            break
        if dC[i, k] <= slack:
            ch[i] = k; slack -= dC[i, k]
    assert cost(ch) <= budget + 1e-6
    return ch


# ==============================================================================================
# Zero-shot multiple-choice / LAMBADA scorer (V12). Faithful to lm-evaluation-harness v0.4 defaults:
#   prompts, choices, target delimiter " ", no BOS (add_special_tokens=False), context/continuation split on the
#   joint encoding, acc = argmax summed loglik, acc_norm = argmax loglik / len(choice chars), winogrande = partial
#   scoring, lambada_openai = greedy exact match of the last word (+ perplexity of the target).
# ==============================================================================================
ZS_FILES = {"arc_easy": ("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"),
            "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
            "hellaswag": ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet"),
            "piqa": ("baber/piqa", "piqa_validation.parquet"),
            "winogrande": ("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet"),
            "lambada_openai": ("EleutherAI/lambada_openai", "default/test/default.parquet")}


def _hs_pre(text):
    import re
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def zs_docs(task):
    """-> list of (requests [(context, continuation)], gold index, choice strings) ; lambada: one request each."""
    import pandas as pd
    df = pd.read_parquet(hf_file(*ZS_FILES[task]))
    out = []
    for d in df.to_dict("records"):
        if task in ("arc_easy", "arc_challenge"):
            labels = list(d["choices"]["label"]); texts = list(d["choices"]["text"])
            ctx = f"Question: {d['question']}\nAnswer:"
            out.append(([(ctx, " " + t) for t in texts], labels.index(d["answerKey"]), texts))
        elif task == "hellaswag":
            ctx = _hs_pre(d["activity_label"] + ": " + d["ctx_a"] + " " + d["ctx_b"].capitalize())
            ch = [_hs_pre(e) for e in d["endings"]]
            out.append(([(ctx, " " + c) for c in ch], int(d["label"]), ch))
        elif task == "piqa":
            ch = [d["sol1"], d["sol2"]]
            out.append(([(f"Question: {d['goal']}\nAnswer:", " " + c) for c in ch], int(d["label"]), ch))
        elif task == "winogrande":
            i = d["sentence"].index("_")
            cont = " " + d["sentence"][i + 1:].strip()
            ctxs = [d["sentence"][:i] + o for o in (d["option1"], d["option2"])]
            out.append(([(c, cont) for c in ctxs], int(d["answer"]) - 1, ctxs))
        elif task == "lambada_openai":
            ctx, last = d["text"].rsplit(" ", 1)
            out.append(([(ctx, " " + last)], 0, [last]))
    return out


def _zs_encode(tok, ctx, cont):
    # lm-eval: trailing spaces of the context move to the continuation; split the JOINT encoding
    n = len(ctx) - len(ctx.rstrip())
    if n:
        cont = ctx[-n:] + cont; ctx = ctx[:-n]
    whole = tok(ctx + cont, add_special_tokens=False).input_ids
    c = tok(ctx, add_special_tokens=False).input_ids
    return whole[:len(c)], whole[len(c):]


@torch.no_grad()
def zs_loglik(model, tok, reqs, dev, max_len=2048, tok_budget=32768):
    """reqs: [(ctx, cont)] -> [(sum loglik of cont, greedy exact)] ; batched by length, logits only at cont positions."""
    enc = []
    for ctx, cont in reqs:
        c, t = _zs_encode(tok, ctx, cont)
        ids = (c + t)[-(max_len + 1):]
        enc.append((ids, len(t)))
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i][0]))
    res = [None] * len(enc)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    i = 0
    while i < len(order):
        L = len(enc[order[i]][0]) - 1
        bs = max(1, tok_budget // max(L, 1))
        idx = order[i:i + bs]; i += bs
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        for r, k in enumerate(idx):
            ids = enc[k][0][:-1]; x[r, :len(ids)] = torch.tensor(ids)
        hs = model.model(x.to(dev)).last_hidden_state            # right padding + causal mask: prefix unaffected
        for r, k in enumerate(idx):
            ids, nt = enc[k]
            n_in = len(ids) - 1
            pos = torch.arange(n_in - nt, n_in, device=dev)
            lp = F.log_softmax(model.lm_head(hs[r, pos]).float(), -1)
            tgt = torch.tensor(ids[-nt:], device=dev)
            res[k] = (float(lp.gather(-1, tgt[:, None]).sum()), bool((lp.argmax(-1) == tgt).all()))
        del hs
    return res


def zeroshot_eval(model, tok, dev, tasks=None, tok_budget=32768):
    """-> {task: {"acc", "acc_norm"?, "n", "correct": [0/1 per doc], "correct_norm": [...]}} (lambada: + ppl)."""
    out = {}
    for task in tasks or list(ZS_FILES):
        t0 = time.time()
        docs = zs_docs(task)
        flat = [rq for d in docs for rq in d[0]]
        ll = zs_loglik(model, tok, flat, dev, tok_budget=tok_budget)
        o, cor, corn, nll = 0, [], [], []
        for reqs, gold, choices in docs:
            r = ll[o:o + len(reqs)]; o += len(reqs)
            if task == "lambada_openai":
                cor.append(int(r[0][1])); nll.append(-r[0][0]); continue
            s = np.array([x[0] for x in r])
            cor.append(int(s.argmax() == gold))
            if task != "winogrande":
                corn.append(int((s / np.array([len(c) for c in choices], dtype=np.float64)).argmax() == gold))
        rec = {"acc": float(np.mean(cor)), "n": len(cor), "correct": cor, "s": time.time() - t0}
        if corn:
            rec["acc_norm"] = float(np.mean(corn)); rec["correct_norm"] = corn
        if nll:
            rec["ppl"] = float(math.exp(np.mean(nll)))
        out[task] = rec
        log(f"  zeroshot {task}: acc={rec['acc']:.4f}" + (f" acc_norm={rec['acc_norm']:.4f}" if corn else "")
            + (f" ppl={rec['ppl']:.3f}" if nll else "") + f" n={len(cor)} ({rec['s']:.0f}s)")
    return out


# ==============================================================================================
# JOB wq — weight quantization suite
# ==============================================================================================
TIERS_FULL = [0, 2, 3, 4, 8, 16]
GPTQ_TIERS = [2, 3, 4, 8]
KAPPA_TIERS = [2, 3, 4]


@torch.no_grad()
def t1_check(model, layers, fis, E_rtn, wins, dev, TG, sel_layers=None):
    """PLAN_V14 T1. For each of the 7 module types in 4 layers (first, 1/3, 2/3, last unless given) and each RTN
    bit width in KAPPA_TIERS: quantize that ONE matrix, measure dL = mean token NLL change on held-out windows
    (C4-val eval windows; never calibration), and compare with pred = 1/2 * sum_r f_r * E_r(b) (output Fisher x
    per-row output error, both per token). Writes t1_check.json: rows + Spearman rho(pred, dL) and the measured
    cross-row share |2 dL - sum f E| / sum f E (median). Pre-registered: rho >= 0.8, median share <= 0.2."""
    L = len(layers)
    sel = sel_layers or sorted({0, L // 3, (2 * L) // 3, L - 1})

    def mean_nll():
        tot, n = 0.0, 0
        for w in wins:
            x = w.view(1, -1).to(dev)
            hs = model.model(x).last_hidden_state
            v = token_nll(model.lm_head, hs[0, :-1], x[0, 1:])
            tot += float(v.double().sum()); n += v.numel()
        return tot / n
    t = time.time()
    base = mean_nll()
    rows = [{"layer": li, "name": n, "bits": b,
             "pred": 0.5 * float((fis[(li, n)].double().cpu() * E_rtn[(li, n)][:, j]).sum()), "dl": None}
            for li in sel for n in LINEAR_NAMES for j, b in enumerate(KAPPA_TIERS)]
    for r in rows:                             # one matrix quantized at a time, restored exactly afterwards
        m = get_sub(layers[r["layer"]], r["name"])
        with resident(layers[r["layer"]]):
            W0 = m.weight.data.clone()
            m.weight.data.copy_(rtn_quantize_weight(W0, [r["bits"]] * W0.shape[0], TG).to(W0.dtype))
        r["dl"] = mean_nll() - base
        with resident(layers[r["layer"]]):
            m.weight.data.copy_(W0)
        del W0
    pred = np.array([r["pred"] for r in rows]); dl = np.array([r["dl"] for r in rows])

    def rank(a):
        o = np.argsort(a, kind="stable"); rk = np.empty(len(a)); rk[o] = np.arange(len(a)); return rk
    rho = float(np.corrcoef(rank(pred), rank(dl))[0, 1]) if len(rows) > 2 else float("nan")
    share = np.abs(dl - pred) / np.maximum(pred, 1e-30)      # = |2 dL - sum f E| / sum f E
    out = {"rows": rows, "base_nll": base, "spearman_rho": rho, "cross_row_share_median": float(np.median(share)),
           "pass_rho": rho >= 0.8, "pass_share": float(np.median(share)) <= 0.2, "layers": sel, "n_windows": len(wins),
           "s": time.time() - t}
    dump_json("t1_check.json", out)
    PROV["t1_check"] = {k: out[k] for k in ("spearman_rho", "cross_row_share_median", "pass_rho", "pass_share", "s")}
    log(f"T1 check: rho={rho:.3f} share_median={out['cross_row_share_median']:.3f} ({out['s']:.0f}s)")
    return out


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64); rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


def fisher_diag(fis, fis_alt, keys, E, tiers):
    """V16: per estimator vs the main Fisher -- global rank corr over all rows, per-matrix median rank corr, mass share
    of the top 1% rows, mass by module type, and rank corr of the marginal 2->3 bit benefit f*(E2-E3)."""
    j2, j3 = tiers.index(2), tiers.index(3)

    def flat(F):
        return np.concatenate([F[k].double().cpu().numpy() for k in keys])

    def gain(F):
        return np.concatenate([F[k].double().cpu().numpy() * (E[k][:, j2] - E[k][:, j3]).numpy() for k in keys])

    def top1(x):
        x = np.sort(x)[::-1]
        return float(x[: max(1, len(x) // 100)].sum() / max(x.sum(), 1e-300))

    def by_type(F):
        tot = sum(float(F[k].double().sum()) for k in keys)
        out = {}
        for k in keys:
            out[k[1]] = out.get(k[1], 0.0) + float(F[k].double().sum()) / max(tot, 1e-300)
        return out
    base, gbase = flat(fis), gain(fis)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(base), size=min(len(base), 200000), replace=False)
    out = {"main": {"top1_mass": top1(base), "mass_by_type": by_type(fis)}}
    for sp, F in fis_alt.items():
        x, gx = flat(F), gain(F)
        out[sp] = {"spearman_rows": _spearman(base[sub], x[sub]), "spearman_gain23": _spearman(gbase[sub], gx[sub]),
                   "median_spearman_within": float(np.median([_spearman(fis[k].double().cpu().numpy(),
                                                                         F[k].double().cpu().numpy()) for k in keys])),
                   "top1_mass": top1(x), "mass_by_type": by_type(F),
                   "total_ratio": float(x.sum() / max(base.sum(), 1e-300))}
    return out


def job_wq(cfg):
    dev = DEV
    seed = int(cfg.get("seed", 0))             # calibration-sample seed (V11: >=3 seeds per main cell)
    TG = int(cfg.get("tier_group", 128))       # group size of the TIER variants (PGRE design: 128; secondary arm: target g)
    set_seed(seed)
    TAO = bool(cfg.get("tier_act_order", True))   # GPTQ act_order inside the tier path (E curves + final quantize)
    PROV["calib_seed"] = seed; PROV["tier_group"] = TG; PROV["tier_act_order"] = TAO
    if cfg.get("layered"):                     # V14 WP2: per-layer checkpoint + offload engine (Llama-3-70B)
        model, tok = load_model_layered(cfg["model"], dev, reserve_gb=cfg.get("reserve_gb", 30.0),
                                        threads=cfg.get("threads", 16))
    else:
        model, tok = load_model(cfg["model"], dtype={"fp32": torch.float32, "fp16": torch.float16,
                                                     "bf16": torch.bfloat16}.get(cfg.get("dtype")))
    EBS, ZTB = int(cfg.get("eval_bs", 1)), int(cfg.get("zs_tok_budget", 32768))   # V14: 70B batching (protocol)
    seqlen, nsamp = cfg.get("seqlen", 2048), cfg.get("nsamples", 128)
    wt = eval_windows_wikitext(tok, seqlen)[: cfg.get("max_eval_windows")]
    c4 = eval_windows_c4(tok, seqlen)[: cfg.get("max_eval_windows")]
    calib = {"wikitext2": calib_wikitext2, "gsm8k": calib_gsm8k}.get(cfg.get("calib"), calib_c4)(tok, nsamp, seqlen, seed=seed)
    PROV["calib_source"] = cfg.get("calib", "c4")
    FISHER_DET["on"] = bool(cfg.get("fisher_det", False)); PROV["fisher_det"] = FISHER_DET["on"]
    SFX = cfg.get("tag_suffix", "")
    PROV["calib_sha256"] = sha256_tensor(torch.stack(calib))
    PROV["eval_sha256"] = {"wikitext2": sha256_tensor(torch.stack(wt)), "c4": sha256_tensor(torch.stack(c4))}
    log(f"model={cfg['model']} wt={len(wt)} c4={len(c4)} calib={len(calib)} {host_mem_str()}")
    snap = snapshot_weights(model, from_source=True)      # weights == loaded files (no-op flag for resident models)
    layers = decoder_layers(model)
    shapes = {(li, n): tuple(get_sub(l, n).weight.shape) for li, l in enumerate(layers) for n in LINEAR_NAMES}
    total_w = sum(r * c for r, c in shapes.values())

    def bpw_uniform(b, g):
        return sum(matrix_bits([b] * r, c, g, True) for (r, c) in shapes.values()) / total_w

    def bpw_uniform_rtn(b, g):                  # V13: RTN/AWQ storage (no act-order permutation index)
        return sum(matrix_bits([b] * r, c, g, False) for (r, c) in shapes.values()) / total_w

    def evaluate(tag, extra):
        t = time.time()
        p_wt, n_wt = eval_ppl(model, wt, dev, bs=EBS)
        p_c4, n_c4 = eval_ppl(model, c4, dev, bs=EBS)
        row = {"tag": tag, "model": cfg["model"], "ppl_wikitext2": p_wt, "ppl_c4": p_c4,
               "eval_s": time.time() - t, **extra}
        if cfg.get("zeroshot") and not tag.startswith("rtn"):      # V12: downstream zero-shot (lm-eval conventions)
            t = time.time()
            zs = zeroshot_eval(model, tok, dev, cfg.get("zeroshot_tasks"), tok_budget=ZTB)
            row["zeroshot"] = {k: {m: v[m] for m in ("acc", "acc_norm", "ppl", "n") if m in v} for k, v in zs.items()}
            row["zeroshot_s"] = time.time() - t
            torch.save({k: {m: v[m] for m in ("correct", "correct_norm") if m in v} for k, v in zs.items()},
                       os.path.join(OUT, f"zs_{tag}.pt"))
        if cfg.get("gsm_eval") and not tag.startswith("rtn") and not (tag == "bf16" and cfg.get("gsm_skip_bf16")):   # V15 E07: GSM8K CoT accuracy (greedy, non-thinking)
            t = time.time()
            acc, corr, ntok = gsm_eval(model, tok, dev, int(cfg["gsm_eval"]), int(cfg.get("gsm_max_new", 1024)))
            row["gsm8k"] = {"acc": acc, "n": len(corr), "mean_new_tokens": ntok}
            row["gsm_s"] = time.time() - t
            torch.save(torch.tensor(corr, dtype=torch.bool), os.path.join(OUT, f"gsm_{tag}.pt"))
            log(f"GSM8K {tag}: acc={acc:.4f} n={len(corr)} ({row['gsm_s']:.0f}s)")
        if torch.cuda.is_available():
            row["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 2**30   # since the last reset (quantization)
            torch.cuda.reset_peak_memory_stats()
        append_jsonl("results.jsonl", row)
        torch.save({"wikitext2": n_wt, "c4": n_c4}, os.path.join(OUT, f"nll_{tag}.pt"))
        log(f"RESULT {tag}: wt2={p_wt:.4f} c4={p_c4:.4f} {json.dumps({k: v for k, v in extra.items() if k in ('bpw', 'method')})}")
        log(f"  host mem after {tag}: {host_mem_str()}")
        return n_wt, n_c4

    ref = {}
    if not cfg.get("skip_bf16"):               # V14 W2: 70B bf16 eval runs in its own job (L70-B)
        ref["bf16"] = evaluate("bf16", {"method": "bf16", "bpw": 16.0})
    base = cfg.get("base")                      # V13: tier on top of another quantizer's reparametrisation
    PROV["base"] = base
    if base == "awq":
        t = time.time()
        awq_transform(model, calib, cfg["target"][0], cfg["target"][1], dev)
        PROV["awq_s"] = time.time() - t
        log(f"awq transform done in {PROV['awq_s']:.0f}s")
        snap = snapshot_weights(model, from_source="awq")   # quantizers start from the AWQ-transformed FP weights
    elif base == "rot":
        ROT["on"] = True; ROT["seed"] = seed
    elif base is not None:
        raise ValueError(f"unknown base {base}")
    if cfg.get("fisher_probe"):                 # V13: is the output Fisher bit-reproducible on this GPU?
        f1 = output_fisher(model, calib[: cfg["fisher_probe"]], dev)
        f2 = output_fisher(model, calib[: cfg["fisher_probe"]], dev)
        PROV["fisher_probe"] = {"n": cfg["fisher_probe"], "max_rel_diff": max(
            float(((f1[k] - f2[k]).abs().max() / f1[k].abs().max().clamp_min(1e-30))) for k in f1),
            "identical": all(torch.equal(f1[k], f2[k]) for k in f1)}
        log(f"fisher probe: {PROV['fisher_probe']}")
        del f1, f2
    want = cfg.get("variants", ["rtn", "gptq", "tier_row_fisher", "tier_row_mse", "tier_layer_fisher", "tier_row_fisher_234"])
    if cfg.get("extra_tiers"):                 # V15 E03: E curves at extra bit widths (e.g. 5, 6) for shifted bit sets
        TIERS_FULL[:] = sorted(set(TIERS_FULL) | {int(b) for b in cfg["extra_tiers"]})
        GPTQ_TIERS[:] = sorted(set(GPTQ_TIERS) | {int(b) for b in cfg["extra_tiers"]})
        PROV["tiers_full"] = list(TIERS_FULL)

    b0, g0 = cfg["target"]                      # uniform config that defines this shard's byte budget
    budget_bpw = bpw_uniform(b0, g0)
    if cfg.get("budget_bpw") is not None:       # V13 deviation 1: explicit byte budget (e.g. SliM's measured bpw)
        assert float(cfg["budget_bpw"]) >= budget_bpw - 1e-9, "budget override may only add bytes"
        budget_bpw = float(cfg["budget_bpw"]); PROV["budget_bpw_override"] = budget_bpw
    if cfg.get("budget_add_bpw"):              # V16 D13: rate sweep between uniform grid points (tier only)
        budget_bpw += float(cfg["budget_add_bpw"]); PROV["budget_add_bpw"] = float(cfg["budget_add_bpw"])
    budget_bits = budget_bpw * total_w
    log(f"target W{b0}g{g0}: bpw={budget_bpw:.6f}")

    # ---------------- uniform RTN and GPTQ at the target ------------------------------------
    if "rtn" in want:
        for li, l in enumerate(layers):
            with resident(l):                   # V14: offloaded layers are quantized on the GPU
                for n in LINEAR_NAMES:
                    m = get_sub(l, n)
                    m.weight.data.copy_(rtn_quantize_weight(m.weight.data, [b0] * m.out_features, g0).to(m.weight.dtype))
        ref["rtn"] = evaluate(f"rtn_w{b0}g{g0}" + SFX, {"method": "rtn", "bits": b0, "group": g0, "bpw": bpw_uniform(b0, g0)})
        restore_weights(model, snap)
    if "awq_rtn" in want:                       # official AWQ quantizer on the AWQ-transformed weights
        for li, l in enumerate(layers):
            with resident(l):                   # V14: offloaded layers are quantized on the GPU
                for n in LINEAR_NAMES:
                    m = get_sub(l, n)
                    m.weight.data.copy_(awq_pseudo_quantize(m.weight.data, b0, g0))
        ref["awq_rtn"] = evaluate(f"awq_rtn_w{b0}g{g0}" + SFX, {"method": "awq_rtn", "bits": b0, "group": g0,
                                                               "bpw": bpw_uniform_rtn(b0, g0)})
        restore_weights(model, snap)
    slim_ref_alloc = cfg.get("slim_ref_alloc")  # V14 W5: V13 alloc_slim.pt patterns ({"li|name": [bits]} or a .pt path)
    if isinstance(slim_ref_alloc, str):
        slim_ref_alloc = torch.load(slim_ref_alloc)
    if "slim" in want:                          # SliM-LLM (GPTQ-based), same calibration set and driver
        t = time.time()
        alloc_s, bpw_s = slim_sequential(model, calib, b0, g0, dev)
        qt = time.time() - t
        ref["slim"] = evaluate(f"slim_w{b0}g{g0}" + SFX, {"method": "slim", "bits": b0, "group": g0, "bpw": bpw_s,
                                                          "budget_bpw": budget_bpw,
                                                          "quant_s": qt})
        torch.save({f"{k[0]}|{k[1]}": torch.tensor(v, dtype=torch.int8) for k, v in alloc_s.items()},
                   os.path.join(OUT, "alloc_slim.pt"))
        slim_ref_alloc = alloc_s                 # V14 W5: reference patterns for the in-job S10 gate
        restore_weights(model, snap)
    if "gptq" in want:
        t = time.time()
        ao, pd = cfg.get("act_order", True), cfg.get("percdamp", 0.01)
        sequential_quantize(model, calib, lambda li, names, mods, H: gptq_group(
            mods, H, [[b0] * m.out_features for m in mods], group=g0, act_order=ao, percdamp=pd), dev)
        qt = time.time() - t
        ref["gptq"] = evaluate(f"gptq_w{b0}g{g0}" + SFX,
                               {"method": "gptq", "bits": b0, "group": g0, "bpw": bpw_uniform(b0, g0), "quant_s": qt,
                                "act_order": ao, "percdamp": pd, "dtype": PROV["model"]["dtype"]})
        restore_weights(model, snap)
    if "gptq_noact" in want:                   # second GPTQ setting in the SAME job (same calib/seed): best-GPTQ pool
        t = time.time()
        sequential_quantize(model, calib, lambda li, names, mods, H: gptq_group(
            mods, H, [[b0] * m.out_features for m in mods], group=g0, act_order=False), dev)
        qt = time.time() - t
        ref["gptq_noact"] = evaluate(f"gptq_w{b0}g{g0}_noact" + SFX, {"method": "gptq", "bits": b0, "group": g0,
                                                                "bpw": bpw_uniform(b0, g0), "quant_s": qt, "act_order": False,
                                                                "percdamp": 0.01, "dtype": PROV["model"]["dtype"]})
        restore_weights(model, snap)
    fis_ts = None
    if "tier_slim" in want:                     # V14 WP4 (reuse jobs: variants = ["gptq", "tier_slim"], S3)
        fis_ts = run_tier_slim(cfg, want, model, calib, dev, snap, shapes, total_w, b0, g0, SFX, ref, evaluate,
                               slim_ref_alloc)
    if not any(v.startswith("tier") and v != "tier_slim" for v in want):
        finish({"job": "wq", "cfg": cfg})
        return

    # ---------------- pass 1: operational distortion-rate curves (FP inputs) --------------------
    t = time.time()
    E = {}      # (li, name) -> [rows, len(TIERS_FULL)] float64 per-row output error (per token)
    E_rq = {}   # V13: AWQ-quantizer per-row output error for tiers [2,3,4]
    E_rtn = {}  # (li, name) -> [rows, len(KAPPA_TIERS)] RTN per-row output error (for kappa calibration)

    SAL, OUTL = {}, {}   # V15 E20(a): MixLLM-like salience and CLAQ-like outlier row scores

    def per_group(li, names, mods, H):
        W = torch.cat([m.weight.data.float() for m in mods], 0)
        R = W.shape[0]
        hd = torch.diagonal(H).float().clone()
        sal = (W.pow(2) * hd[None, :]).sum(1).double().cpu()
        rms2 = W.pow(2).mean(1).clamp_min(1e-30)
        outl = ((W.abs().amax(1).pow(2) / rms2) * W.pow(2).sum(1)).double().cpu()
        Wrep = W.repeat(len(GPTQ_TIERS), 1)
        bits = torch.cat([torch.full((R,), b, device=W.device) for b in GPTQ_TIERS])
        Q = gptq_quantize(Wrep, H, bits, group=TG, act_order=TAO)
        errs = {0: row_output_error(W, torch.zeros_like(W), H), 16: torch.zeros(R, device=W.device)}
        for k, b in enumerate(GPTQ_TIERS):
            errs[b] = row_output_error(W, Q[k * R:(k + 1) * R], H)
        M = torch.stack([errs[b] for b in TIERS_FULL], 1).double().cpu()
        Mr = torch.stack([row_output_error(W, rtn_quantize_weight(W, [b] * R, TG), H) for b in KAPPA_TIERS], 1).double().cpu()
        if "tier_row_fisher_234_rtnq" in want:   # V13: curves for the AWQ (zero-point, no zero-in-range) RTN quantizer
            Mq = torch.stack([row_output_error(W, awq_rtn_rows(W, [b] * R, TG), H) for b in KAPPA_TIERS], 1).double().cpu()
        o = 0
        for n, m in zip(names, mods):
            E[(li, n)] = M[o:o + m.out_features]; E_rtn[(li, n)] = Mr[o:o + m.out_features]
            SAL[(li, n)] = sal[o:o + m.out_features]; OUTL[(li, n)] = outl[o:o + m.out_features]
            if "tier_row_fisher_234_rtnq" in want: E_rq[(li, n)] = Mq[o:o + m.out_features]
            o += m.out_features
        del Q, Wrep

    collect_fp_layer_stats(model, calib, dev, per_group)
    t_pass1 = time.time() - t
    log(f"pass1 done in {t_pass1:.1f}s")
    t = time.time()
    fis = fis_ts if fis_ts is not None else output_fisher(model, calib[: cfg.get("fisher_samples", 128)], dev)
    t_fisher = time.time() - t
    log(f"fisher done in {t_fisher:.1f}s")
    torch.save({"E": {f"{k[0]}|{k[1]}": v for k, v in E.items()},
                "F": {f"{k[0]}|{k[1]}": v.cpu() for k, v in fis.items()}, "tiers": TIERS_FULL},
               os.path.join(OUT, "dr_curves.pt"))

    # ---------------- V16: alternative Fisher estimators (same E curves / Hessian / calibration for the quantizer) --
    fis_alt = {}

    def fisher_samples_for(src, n, s_):
        if src == "oracle":
            return wt[:n]
        if src in ("c4A", "c4B"):               # V17 DIAGNOSTIC ONLY: selection split A = C4-val windows [0,128),
            o = 0 if src == "c4A" else 128      # confirmation B = [128,256). Never used to fit a method that is then
            return c4[o:o + n]                  # judged on the same split (PROTOCOL_V17 §3).
        if src == "c4":
            return calib_c4(tok, n, seqlen, seed=s_)
        if src == "wikitext2":
            return calib_wikitext2(tok, n, seqlen, seed=s_)
        if src == "gsm8k":
            return calib_gsm8k(tok, n, seqlen, seed=s_)
        if src == "mixgsm":                     # half C4, half GSM8K-train (instruct models, E07 trade-off)
            return calib_c4(tok, n - n // 2, seqlen, seed=s_) + calib_gsm8k(tok, n // 2, seqlen, seed=s_)
        if src == "mixwt":                      # half C4, half WikiText-2 train
            return calib_c4(tok, n - n // 2, seqlen, seed=s_) + calib_wikitext2(tok, n // 2, seqlen, seed=s_)
        raise ValueError(f"unknown fisher source {src}")

    def fisher_from_spec(spec):
        """spec = <src>[_true][_skip<k>][_seqnorm|_mom][_n<N>][_s<seed>]; src in c4|wikitext2|gsm8k|mixgsm|mixwt|oracle"""
        parts = spec.split("_")
        src, n, s_, skip, true, agg = parts[0], int(cfg.get("fisher_samples", 128)), seed, 0, False, "mean"
        for q in parts[1:]:
            if q == "true":
                true = True
            elif q.startswith("skip"):
                skip = int(q[4:])
            elif q in ("seqnorm", "mom", "multi"):
                agg = q
            elif q.startswith("n"):
                n = int(q[1:])
            elif q.startswith("s"):
                s_ = int(q[1:])
            else:
                raise ValueError(f"bad fisher spec {spec}")
        samples = fisher_samples_for(src, n, s_)
        FISHER_OPTS.update({"skip_first": skip, "true": true, "seed": 7000 + s_, "agg": agg})
        if agg == "multi":                       # V17: all beta-estimators + MoM + telemetry in one backward pass
            FISHER_MULTI["dump"] = (os.path.join(OUT, f"fisher_seqZ__{spec}.pt") if cfg.get("fisher_dump") else None)
            if cfg.get("fisher_betas"):
                FISHER_MULTI["betas"] = tuple(float(b) for b in cfg["fisher_betas"])
            FISHER_MULTI["extra"] = bool(cfg.get("fisher_extra"))       # V17 W2: robust / E04 estimators
        try:
            return output_fisher(model, samples, dev)
        finally:
            FISHER_OPTS.update({"skip_first": 0, "true": False, "seed": 0, "agg": "mean"})
            FISHER_MULTI["dump"] = None
            FISHER_MULTI["extra"] = False

    seq_diag = {}                              # V17 E02: per-sequence telemetry of every agg="multi" spec
    for spec in cfg.get("fisher_srcs", []):
        t = time.time()
        fis_alt[spec] = fisher_from_spec(spec)
        if spec.split("_")[1:] and "multi" in spec.split("_"):
            mo = FISHER_MULTI["out"]; FISHER_MULTI["out"] = None
            del fis_alt[spec]                    # == spec__b0 (pooled); keep one copy
            for est, fv in mo["est"].items():
                fis_alt[f"{spec}__{est}"] = fv
            seq_diag[spec] = {"summary": mo["summary"], "sequences": mo["tel"],
                              "betas": list(FISHER_MULTI["betas"]), "ctx": PROV.get("fisher_ctx"),
                              "loss_scale": PROV.get("fisher_loss_scale"), "dtype": str(next(model.parameters()).dtype)}
            dump_json("fisher_sequence_diag.json", seq_diag)
        log(f"fisher[{spec}] done in {time.time() - t:.1f}s")
    if fis_alt:
        torch.save({sp: {f"{k[0]}|{k[1]}": v.cpu() for k, v in fa.items()} for sp, fa in fis_alt.items()},
                   os.path.join(OUT, "fisher_alt.pt"))

    if cfg.get("t1_check"):                    # V14 WP3 T1 (S6): measured dL vs the Fisher-diagonal prediction
        t1_check(model, layers, fis, E_rtn, c4[: cfg.get("t1_windows", 32)], dev, TG, cfg.get("t1_layers"))

    keys = sorted(E.keys())
    kappa, kraw, kpool = {}, {}, {}

    @torch.no_grad()
    def mean_nll(probe):
        tot = 0.0
        for s in probe:
            x = s.view(1, -1).to(dev)
            hs = model.model(x).last_hidden_state
            tot += float(token_nll(model.lm_head, hs[0, :-1], x[0, 1:]).mean())
        return tot / len(probe)

    def measure_kappa():
        """kappa_m(b) = measured dNLL(RTN-b on matrix m only) / Fisher-proxy prediction for that RTN-b."""
        probe = calib[: cfg.get("kappa_samples", 8)]
        base_nll = mean_nll(probe)
        for k in keys:
            m = get_sub(layers[k[0]], k[1]); W0 = m.weight.data.clone()
            f = fis[k].double().cpu()
            kap, dls, preds = [], [], []
            try:
                for j_, b in enumerate(KAPPA_TIERS):
                    m.weight.data.copy_(rtn_quantize_weight(W0, [b] * W0.shape[0], TG).to(W0.dtype))
                    dl = mean_nll(probe) - base_nll
                    pred = float((f * E_rtn[k][:, j_]).sum())
                    kap.append((max(dl, 0.0) + 1e-7) / (pred + 1e-7))
                    dls.append(dl); preds.append(pred)
            finally:
                m.weight.data.copy_(W0)
            kappa[k] = kap
            kraw[k] = (dls, preds)
        # robust pooled kappa (used by *_kcal): one scalar per matrix = sum_b dL+ / sum_b pred (dominated by the
        # high-SNR 2-bit probe), shrunk by clipping to [1/4, 4] x the median over layers of the same matrix type.
        # Per-tier ratios (*_calib) are kept as an ablation: at 4 bit the measured dL is often <= 0 (noise), which
        # makes kappa = 0 and lets the allocator prune whole matrices for free.
        raw = {k: max(sum(max(d, 0.0) for d in kraw[k][0]), 0.0) / max(sum(kraw[k][1]), 1e-12) for k in keys}
        allpos = [v for v in raw.values() if v > 0]
        gmed = float(np.median(allpos)) if allpos else 1.0
        for k in keys:
            typ = [raw[q] for q in keys if q[1] == k[1] and raw[q] > 0]
            med = float(np.median(typ)) if typ else gmed
            kpool[k] = float(min(max(raw[k], med / 4), med * 4))

    if any(v.endswith("_calib") or "_kcal" in v for v in want):
        t = time.time()
        try:
            measure_kappa()
            log(f"kappa calibration done in {time.time() - t:.1f}s ({len(keys)} matrices x {len(KAPPA_TIERS)} tiers)")
            torch.save({"kappa_per_tier": {f"{k[0]}|{k[1]}": v for k, v in kappa.items()},
                        "kappa_pool": {f"{k[0]}|{k[1]}": v for k, v in kpool.items()},
                        "dl_pred": {f"{k[0]}|{k[1]}": v for k, v in kraw.items()}, "tiers": KAPPA_TIERS},
                       os.path.join(OUT, "kappa.pt"))
        except Exception:
            import traceback
            log("kappa calibration FAILED -> dropping *_calib/*_kcal variants:\n" + traceback.format_exc())
            kappa, kpool = {}, {}
            want = [v for v in want if not (v.endswith("_calib") or "_kcal" in v)]
            PROV["kappa_failed"] = True
        t_kappa = time.time() - t

    def kfac(k, tiers, mode="tier"):
        if mode == "pool":
            return np.full((1, len(tiers)), kpool[k])
        # tier -> kappa tier: 0,2 -> 2 ; 3 -> 3 ; 4,8,16 -> 4
        mp = {0: 2, 2: 2, 3: 3, 4: 4, 8: 4, 16: 4}
        return np.array([kappa[k][KAPPA_TIERS.index(mp[b])] for b in tiers])[None, :]

    def build_rows(weighted, tiers, calib_k=False):
        cols_idx = [TIERS_FULL.index(b) for b in tiers]
        Ds, Cs, idx = [], [], []
        for k in keys:
            r, c = shapes[k]
            e = E[k][:, cols_idx].numpy()
            f = fis[k].double().cpu().numpy()[:, None] if weighted else 1.0
            Ds.append(e * f * (kfac(k, tiers, calib_k) if calib_k else 1.0))
            Cs.append(np.tile(np.array([row_bits_cost(b, c, TG) for b in tiers], dtype=np.float64), (r, 1)))
            idx.append((k, r))
        return np.concatenate(Ds), np.concatenate(Cs), idx

    fixed_tier_overhead = sum(32 * c + 20 * r for (r, c) in shapes.values())

    def alloc_rows(weighted, tiers, calib_k=False):
        D, C, idx = build_rows(weighted, tiers, calib_k)
        ch = lagrangian_alloc(D, C, budget_bits - fixed_tier_overhead)
        bits = {}
        o = 0
        for k, r in idx:
            bits[k] = [tiers[j] for j in ch[o:o + r]]; o += r
        pred = float(D[np.arange(len(ch)), ch].sum())
        return bits, pred

    def alloc_layers(weighted, tiers, calib_k=False):
        cols_idx = [TIERS_FULL.index(b) for b in tiers]
        D = np.zeros((len(keys), len(tiers))); C = np.zeros_like(D)
        for i, k in enumerate(keys):
            r, c = shapes[k]
            e = E[k][:, cols_idx].numpy()
            f = fis[k].double().cpu().numpy()[:, None] if weighted else 1.0
            D[i] = (e * f * (kfac(k, tiers, calib_k) if calib_k else 1.0)).sum(0)
            C[i] = [matrix_bits([b] * r, c, TG, True) for b in tiers]
        ch = lagrangian_alloc(D, C, budget_bits)
        bits = {k: [tiers[ch[i]]] * shapes[k][0] for i, k in enumerate(keys)}
        return bits, float(D[np.arange(len(keys)), ch].sum())

    def alloc_rows_rtnq(tiers=(2, 3, 4)):
        """V13: tier allocation for an RTN quantizer (AWQ base): distortion curves = RTN per-row output error."""
        Ds, Cs, idx = [], [], []
        for k in keys:
            r, c = shapes[k]
            e = E_rq[k][:, [KAPPA_TIERS.index(b) for b in tiers]].numpy()
            Ds.append(e * fis[k].double().cpu().numpy()[:, None])
            Cs.append(np.tile(np.array([row_bits_cost(b, c, TG) for b in tiers], dtype=np.float64), (r, 1)))
            idx.append((k, r))
        D, C = np.concatenate(Ds), np.concatenate(Cs)
        ch = lagrangian_alloc(D, C, bpw_uniform_rtn(b0, g0) * total_w - sum(20 * r for (r, c) in shapes.values()))   # AWQ-RTN's bytes; no g_idx
        bits, o = {}, 0
        for k, r in idx:
            bits[k] = [tiers[j] for j in ch[o:o + r]]; o += r
        return bits, float(D[np.arange(len(ch)), ch].sum())

    def exact_bpw(bits, act_order=True):
        tot = 0.0
        for k in keys:
            r, c = shapes[k]
            tot += matrix_bits(bits[k], c, TG, act_order)
        return tot / total_w

    def pred_uniform(weighted):
        j = TIERS_FULL.index(b0) if b0 in TIERS_FULL else None
        if j is None or g0 != TG:
            return None
        s = 0.0
        for k in keys:
            f = fis[k].double().cpu().numpy() if weighted else 1.0
            s += float((E[k][:, j].numpy() * f).sum())
        return s

    # ---------------- V15 (E01 controls, E20(a) allocation rules, E03 bit sets) -----------------
    _cache = {}

    def tier234():
        if "t234" not in _cache:
            _cache["t234"] = alloc_rows(True, [2, 3, 4])
        return _cache["t234"]

    def alloc_rows_D(dfun, tiers):
        """knapsack on an arbitrary per-row distortion model dfun(k, tiers) -> [rows, len(tiers)] (same ledger)"""
        Ds, Cs, idx = [], [], []
        for k in keys:
            r, c = shapes[k]
            Ds.append(np.asarray(dfun(k, tiers), dtype=np.float64))
            Cs.append(np.tile(np.array([row_bits_cost(b, c, TG) for b in tiers], dtype=np.float64), (r, 1)))
            idx.append((k, r))
        D, C = np.concatenate(Ds), np.concatenate(Cs)
        ch = lagrangian_alloc(D, C, budget_bits - fixed_tier_overhead)
        bits, o = {}, 0
        for k, r in idx:
            bits[k] = [tiers[j] for j in ch[o:o + r]]; o += r
        return bits, float(D[np.arange(len(ch)), ch].sum())

    def fE(k, tiers, f=None):
        f = fis[k].double().cpu().numpy() if f is None else f
        return E[k][:, [TIERS_FULL.index(b) for b in tiers]].numpy() * f[:, None]

    def model_rd(score, tiers, b_ref=None):
        sc = score.numpy()[:, None]
        return sc * np.power(4.0, -(np.array(tiers, dtype=np.float64)[None, :] - (b_ref or 0)))

    def ctl_random():
        bits_t, _ = tier234()
        rng = np.random.default_rng(1000 + seed)
        return {k: [int(x) for x in rng.permutation(np.array(bits_t[k]))] for k in keys}, None

    def ctl_shuffled():
        rng = np.random.default_rng(2000 + seed)
        return alloc_rows_D(lambda k, t: fE(k, t, rng.permutation(fis[k].double().cpu().numpy())), [2, 3, 4])

    def ctl_module(tiers=(2, 3, 4)):
        """one bit width per module type over the whole model; exact search over len(tiers)**ntypes choices"""
        import itertools
        types = sorted({k[1] for k in keys})
        Dt = {t: [sum(float(fE(k, [b]).sum()) for k in keys if k[1] == t) for b in tiers] for t in types}
        Ct = {t: [sum(matrix_bits([b] * shapes[k][0], shapes[k][1], TG, True) for k in keys if k[1] == t)
                  for b in tiers] for t in types}
        best = None
        for ch in itertools.product(range(len(tiers)), repeat=len(types)):
            c = sum(Ct[t][j] for t, j in zip(types, ch))
            if c <= budget_bits:
                d = sum(Dt[t][j] for t, j in zip(types, ch))
                if best is None or d < best[0]:
                    best = (d, ch)
        if best is None:
            raise ValueError("ctl_module: no feasible per-type assignment")
        pick = dict(zip(types, best[1]))
        return {k: [tiers[pick[k[1]]]] * shapes[k][0] for k in keys}, best[0]

    def ctl_oracle():
        n = int(cfg.get("fisher_samples", 128))
        fo = output_fisher(model, wt[:n], dev)      # Fisher on the evaluation windows themselves (cheating bound)
        torch.save({f"{k[0]}|{k[1]}": v.cpu() for k, v in fo.items()}, os.path.join(OUT, "fisher_oracle.pt"))
        return alloc_rows_D(lambda k, t: fE(k, t, fo[k].double().cpu().numpy()), [2, 3, 4])

    def fis_np(k):
        return fis[k].double().cpu().numpy()

    def f_pow(alpha):                         # tempered Fisher f^alpha (alpha=1: tier, 0: hmse)
        return lambda k, t: fE(k, t, np.power(np.maximum(fis_np(k), 0.0), alpha))

    def f_shrink(lam):                        # James-Stein-like shrinkage of row Fisher to its matrix mean
        return lambda k, t: fE(k, t, (1 - lam) * fis_np(k) + lam * fis_np(k).mean())

    def f_clip(q):                            # winsorise row Fisher at the q-quantile of its matrix
        return lambda k, t: fE(k, t, np.minimum(fis_np(k), np.quantile(fis_np(k), q)))

    def refish(mode):
        """V16 closed loop: Fisher re-estimated at the tier-quantized operating point, then re-allocated"""
        if "fq" not in _cache:
            bits_t, _ = tier234()
            sequential_quantize(model, calib, lambda li, names, mods, H: gptq_group(
                mods, H, [bits_t[(li, n)] for n in names], group=TG, act_order=TAO), dev)
            try:
                _cache["fq"] = output_fisher(model, calib[: cfg.get("fisher_samples", 128)], dev)
            finally:
                restore_weights(model, snap)
            torch.save({f"{k[0]}|{k[1]}": v.cpu() for k, v in _cache["fq"].items()}, os.path.join(OUT, "fisher_q.pt"))
        fq = _cache["fq"]
        if mode == "q":
            return alloc_rows_D(lambda k, t: fE(k, t, fq[k].double().cpu().numpy()), [2, 3, 4])
        return alloc_rows_D(lambda k, t: fE(k, t, np.sqrt(np.maximum(fis_np(k), 0) *
                                                          np.maximum(fq[k].double().cpu().numpy(), 0))), [2, 3, 4])

    def plan_file(name):
        """V17 stage 2 (DARQ/CIR candidates computed on CPU): alloc file plan_<name>.pt (same format as alloc_*.pt) in
        cfg['plan_dir'] or any attached Kaggle input. The bits are used as given; the byte budget is asserted below."""
        import glob as _g
        roots = [cfg.get("plan_dir")] if cfg.get("plan_dir") else []
        cands = [p for r in roots + ["/kaggle/input"] for p in _g.glob(os.path.join(r, "**", f"plan_{name}.pt"), recursive=True)]
        if not cands:
            raise FileNotFoundError(f"plan_{name}.pt not found")
        d = torch.load(cands[0], map_location="cpu")
        PROV.setdefault("plan_files", {})[name] = {"path": cands[0], "sha256": hashlib.sha256(open(cands[0], "rb").read()).hexdigest()}
        bits = {}
        for k in keys:
            b = d[f"{k[0]}|{k[1]}"].tolist()
            assert len(b) == shapes[k][0], (name, k)
            bits[k] = [int(x) for x in b]
        return bits, None

    def dyn_variant(v):
        if v.startswith("tierPlan__"):
            return lambda: plan_file(v[len("tierPlan__"):])
        if v.startswith("tierF__"):
            sp = v[len("tierF__"):]
            return lambda: alloc_rows_D(lambda k, t: fE(k, t, fis_alt[sp][k].double().cpu().numpy()), [2, 3, 4])
        if v.startswith("tierP__"):
            return lambda: alloc_rows_D(f_pow(int(v[7:]) / 100.0), [2, 3, 4])
        if v.startswith("tierS__"):
            return lambda: alloc_rows_D(f_shrink(int(v[7:]) / 100.0), [2, 3, 4])
        if v.startswith("tierC__"):
            return lambda: alloc_rows_D(f_clip(int(v[7:]) / 100.0), [2, 3, 4])
        if v == "tierM":
            return lambda: alloc_rows_D(f_shrink(1.0), [2, 3, 4])
        if v == "tier_row_kcal_234":
            return lambda: alloc_rows(True, [2, 3, 4], "pool")
        if v == "tier_refish_234":
            return lambda: refish("q")
        if v == "tier_refishgm_234":
            return lambda: refish("gm")
        if v.startswith("tier_row_fisher_") and v[16:].isdigit():
            ts = [int(c) for c in v[16:]]
            assert all(b in TIERS_FULL for b in ts), (v, TIERS_FULL)
            return lambda: alloc_rows(True, ts)
        return None

    variants = [v for v in [
        ("tier_row_fisher", lambda: alloc_rows(True, TIERS_FULL)),
        ("tier_row_mse", lambda: alloc_rows(False, TIERS_FULL)),
        ("tier_layer_fisher", lambda: alloc_layers(True, TIERS_FULL)),
        ("tier_row_fisher_234", lambda: alloc_rows(True, [2, 3, 4])),
        ("tier_row_fisher_234_rtnq", lambda: alloc_rows_rtnq()),
        ("tier_row_calib", lambda: alloc_rows(True, TIERS_FULL, "tier")),
        ("tier_layer_calib", lambda: alloc_layers(True, TIERS_FULL, "tier")),
        ("tier_row_kcal", lambda: alloc_rows(True, TIERS_FULL, "pool")),
        ("tier_layer_kcal", lambda: alloc_layers(True, TIERS_FULL, "pool")),
        ("ctl_random_234", ctl_random),
        ("ctl_shuffled_234", ctl_shuffled),
        ("ctl_module_234", ctl_module),
        ("ctl_oracle_234", ctl_oracle),
        ("tier_layer_fisher_234", lambda: alloc_layers(True, [2, 3, 4])),
        ("rule_hmse_234", lambda: alloc_rows(False, [2, 3, 4])),
        ("rule_closedform_234", lambda: alloc_rows_D(
            lambda k, t: model_rd(torch.from_numpy(fE(k, [3])[:, 0]), t, 3), [2, 3, 4])),
        ("rule_salience_234", lambda: alloc_rows_D(lambda k, t: model_rd(SAL[k], t), [2, 3, 4])),
        ("rule_outlier_234", lambda: alloc_rows_D(lambda k, t: model_rd(OUTL[k], t), [2, 3, 4])),
        ("tier_row_fisher_2345", lambda: alloc_rows(True, [2, 3, 4, 5])),
        ("tier_row_fisher_345", lambda: alloc_rows(True, [3, 4, 5])),
        ("tier_row_fisher_3456", lambda: alloc_rows(True, [3, 4, 5, 6])),
    ] if v[0] in want]
    _fixed = {v[0] for v in variants}
    variants += [(v, dyn_variant(v)) for v in want if v not in _fixed and dyn_variant(v) is not None]
    _known = _fixed | {v for v, _ in variants} | {"rtn", "gptq", "gptq_noact", "awq_rtn", "slim", "tier_slim"}
    assert not [v for v in want if v not in _known and not v.startswith("tier_row_") and not v.startswith("tier_layer_")], \
        ("unknown variants", [v for v in want if v not in _known])
    if fis_alt:                                # V16 diagnostics: how far is each estimator from the main Fisher?
        dump_json("fisher_diag.json", fisher_diag(fis, fis_alt, keys, E, TIERS_FULL))
    def alpha_sweep(name, bits):
        """E11: finite perturbation scale. Needs resident weights (snap = CPU copy of W_fp); the quantized weights stay
        in place at the end (a = 1 is the ordinary evaluation that follows)."""
        if "__src__" in snap:
            log(f"alpha sweep {name}: skipped (offloaded model)"); PROV.setdefault("alpha_skipped", []).append(name)
            return
        mods_ = {(li, n): get_sub(l, n) for li, l in enumerate(layers) for n in LINEAR_NAMES}
        Wq = {k: m.weight.data.detach().clone() for k, m in mods_.items()}
        for a in [float(x) for x in cfg.get("alpha_sweep", [0.125, 0.25, 0.5, 0.75])]:
            for k, m in mods_.items():
                w0 = snap[k].to(Wq[k].device, torch.float32)
                m.weight.data.copy_((w0 + a * (Wq[k].float() - w0)).to(m.weight.dtype))
            evaluate(f"{name}__a{int(round(a * 1000)):04d}_at_w{b0}g{g0}" + SFX,
                     {"method": name, "alpha": a, "e11": True})
        for k, m in mods_.items():
            m.weight.data.copy_(Wq[k])
        del Wq

    # ---------------- V17 W3 E12: FAR = Finite-bit Anchor Repair (PDF M3, I22) ----------------------------------
    # Moves = equal-cost row blocks of one matrix: "up" (+1 bit) or "down" (-1 bit) w.r.t. the anchor plan a0.
    # Alternatives of every candidate row are GPTQ-quantized with the anchor's Hessians during the anchor pass (rows of a
    # GPTQ matrix are independent given H), so one query = swap rows in place + mean NLL on an independent C4-train fit
    # set (never the eval windows). Three procedures with the SAME query budget Q:
    #   far       : measure every single move of a proxy-guided stratified pool, choose pairs by MEASURED gain/loss,
    #               verify the combination, back off (keep the top half) on failure; singles + verifications <= Q.
    #   dswap_prox: direct hill-climb, Q sequential pair queries from the same proxy pool (accept iff fit NLL drops).
    #   dswap_rand: direct hill-climb, Q pairs of random equal-cost blocks (accept iff fit NLL drops).
    # Each final plan is re-quantized from scratch (full sequential GPTQ) and evaluated like any other variant.
    FAR = dict(cfg.get("far") or {})
    FAR_ON = bool(FAR)
    far_anchor = FAR.get("anchor", "tier_row_fisher_234")
    far_st = {}

    def far_prepare(bits):
        rng = np.random.default_rng(int(FAR.get("seed", 9000 + seed)))
        blk = float(FAR.get("block_frac", 1e-4)) * budget_bits
        P, R = int(FAR.get("pool", 64)), int(FAR.get("n_rand", 64))
        used = {k: np.zeros(shapes[k][0], bool) for k in keys}

        def dcost(k, b, d):
            c = shapes[k][1]
            return row_bits_cost(b + d, c, TG) - row_bits_cost(b, c, TG)

        def block(k, rows, d):
            b = np.asarray(bits[k])[rows]
            used[k][rows] = True
            return {"k": k, "rows": np.asarray(rows, np.int64), "d": d,
                    "cost": float(sum(dcost(k, int(x), d) for x in b))}

        def take(k, order, d):                     # rows in `order` (eligible, unused) until the block cost is reached
            out, acc = [], 0.0
            for i in order:
                if used[k][i]:
                    continue
                out.append(int(i)); acc += abs(dcost(k, int(bits[k][i]), d))
                if acc >= blk:
                    return out
            return None
        eff = {}
        for k in keys:
            D = fE(k, [2, 3, 4]); b = np.asarray(bits[k]); j = b - 2; n = np.arange(len(b))
            up = np.where(b < 4, (D[n, j] - D[n, np.minimum(j + 1, 2)]) / np.maximum(dcost(k, 2, 1), 1), -np.inf)
            dn = np.where(b > 2, (D[n, np.maximum(j - 1, 0)] - D[n, j]) / np.maximum(dcost(k, 2, 1), 1), np.inf)
            eff[k] = (up, dn)
        types = sorted({k[1] for k in keys})

        def pool(d):                                # proxy-best blocks, round-robin over module types (stratified)
            cand = {t: [] for t in types}
            for k in keys:
                e = eff[k][0] if d > 0 else -eff[k][1]
                order = np.argsort(-e)
                order = order[np.isfinite(e[order])]
                if len(order) == 0:
                    continue
                cand[k[1]].append((float(np.mean(e[order[:max(1, int(blk // (shapes[k][1] + 1))) ]])), k, order))
            for t in types:
                cand[t].sort(key=lambda x: -x[0])
            out, it = [], {t: iter(cand[t]) for t in types}
            while len(out) < P and it:
                for t in list(it):
                    nx = next(it[t], None)
                    if nx is None:
                        it.pop(t); continue
                    rows = take(nx[1], nx[2], d)
                    if rows:
                        out.append(block(nx[1], rows, d))
                    if len(out) >= P:
                        break
            return out
        ups, dns = pool(+1), pool(-1)

        def rand_blocks(d, n):
            out, tries = [], 0
            while len(out) < n and tries < 50 * n:
                tries += 1
                k = keys[int(rng.integers(len(keys)))]
                b = np.asarray(bits[k])
                elig = np.where((b < 4) if d > 0 else (b > 2))[0]
                if len(elig) == 0:
                    continue
                rows = take(k, rng.permutation(elig), d)
                if rows:
                    out.append(block(k, rows, d))
            return out
        rups, rdns = rand_blocks(+1, R), rand_blocks(-1, R)
        need = {}
        for bl in ups + dns + rups + rdns:
            need.setdefault(bl["k"], []).append(bl)
        far_st.update(ups=ups, dns=dns, rups=rups, rdns=rdns, need=need, alt={}, a0={})
        PROV["far"] = {"cfg": FAR, "block_bits": blk, "n_up": len(ups), "n_dn": len(dns), "n_rup": len(rups),
                       "n_rdn": len(rdns)}
        log(f"FAR pools: up={len(ups)} dn={len(dns)} rand up={len(rups)} dn={len(rdns)} block={blk:.3g} bits")

    def far_capture(li, names, mods, H, bits, out):
        ks = [(li, n) for n in names]
        if not any(k in far_st["need"] for k in ks):
            return
        for d in (+1, -1):
            bb = [np.clip(np.asarray(bits[k]) + d, 2, 4).tolist() for k in ks]
            alt = gptq_group(mods, H, bb, group=TG, act_order=TAO)
            for k, q, q0 in zip(ks, alt, out):
                for bl in far_st["need"].get(k, []):
                    if bl["d"] == d:
                        r = torch.as_tensor(bl["rows"], device=q.device)
                        far_st["alt"][id(bl)] = q.index_select(0, r).to(mods[0].weight.dtype).cpu()
                        far_st["a0"][id(bl)] = q0.index_select(0, r).to(mods[0].weight.dtype).cpu()

    def far_run(bits0):
        fit = calib_c4(tok, int(FAR.get("n_fit", 32)), seqlen, seed=int(FAR.get("fit_seed", 7000 + seed)))
        PROV["far"]["fit_sha256"] = sha256_tensor(torch.stack(fit))
        Q = int(FAR.get("queries", 64))
        mods_ = {(li, n): get_sub(l, n) for li, l in enumerate(layers) for n in LINEAR_NAMES}

        def put(bl, on):
            m = mods_[bl["k"]]
            src = far_st["alt" if on else "a0"][id(bl)]
            m.weight.data[torch.as_tensor(bl["rows"], device=m.weight.device)] = src.to(m.weight.device)

        def nll():
            return float(np.mean(eval_ppl(model, fit, dev, bs=EBS)[1]))
        base = nll()
        slack = budget_bits - fixed_tier_overhead - sum(row_bits_cost(b, shapes[k][1], TG) for k in keys for b in bits0[k])
        res = {"base_fit_nll": base, "slack_bits": slack}

        def plan_of(acc):
            b = {k: list(v) for k, v in bits0.items()}
            for bl in acc:
                for r in bl["rows"]:
                    b[bl["k"]][int(r)] += bl["d"]
            return b

        def hill(pairs, tag):
            acc, cur, used_q, trace, sl = [], base, 0, [], slack
            for u, d in pairs:
                if used_q >= Q:
                    break
                if u["cost"] + d["cost"] > sl:
                    continue
                put(u, True); put(d, True)
                v = nll(); used_q += 1
                ok = v < cur
                trace.append(v - cur)
                if ok:
                    acc += [u, d]; cur = v; sl -= u["cost"] + d["cost"]
                else:
                    put(u, False); put(d, False)
            for bl in acc:
                put(bl, False)
            res[tag] = {"queries": used_q, "accepted_pairs": len(acc) // 2, "fit_gain": cur - base, "trace": trace}
            return plan_of(acc)
        # far: singles on the first half of each pool, then measured pairing + verification with back-off
        n1 = min(len(far_st["ups"]), len(far_st["dns"]), (Q - int(FAR.get("verify", 8))) // 2)
        U, Dn = far_st["ups"][:n1], far_st["dns"][:n1]
        mu, md = [], []
        for bl in U:
            put(bl, True); mu.append(nll() - base); put(bl, False)
        for bl in Dn:
            put(bl, True); md.append(nll() - base); put(bl, False)
        used_q = 2 * n1
        ou = sorted(range(n1), key=lambda i: mu[i] / max(U[i]["cost"], 1))          # most negative (gain) per bit first
        od = sorted(range(n1), key=lambda i: md[i] / max(-Dn[i]["cost"], 1))         # cheapest loss per saved bit first
        chosen, sl = [], slack
        for iu, idn in zip(ou, od):
            if mu[iu] + md[idn] >= 0 or mu[iu] >= 0:
                break
            if U[iu]["cost"] + Dn[idn]["cost"] > sl:
                continue
            chosen.append((iu, idn)); sl -= U[iu]["cost"] + Dn[idn]["cost"]
        best, best_v, tried = [], base, []
        cand = chosen
        while cand and used_q < Q:
            for iu, idn in cand:
                put(U[iu], True); put(Dn[idn], True)
            v = nll(); used_q += 1
            for iu, idn in cand:
                put(U[iu], False); put(Dn[idn], False)
            tried.append({"pairs": len(cand), "fit_delta": v - base,
                          "pred_additive": float(sum(mu[i] + md[j] for i, j in cand))})
            if v < best_v:
                best, best_v = cand, v
                break
            cand = cand[: len(cand) // 2]
        res["far"] = {"queries": used_q, "single_up": mu, "single_dn": md, "chosen_pairs": len(chosen),
                      "verify": tried, "accepted_pairs": len(best), "fit_gain": best_v - base}
        plans = {"far": plan_of([x for i, j in best for x in (U[i], Dn[j])])}
        P2 = list(zip(far_st["ups"], far_st["dns"]))
        plans["dswap_prox"] = hill(P2, "dswap_prox")
        plans["dswap_rand"] = hill(list(zip(far_st["rups"], far_st["rdns"])), "dswap_rand")
        dump_json("far.json", res)
        log("FAR " + json.dumps({t: {x: res[t][x] for x in ("queries", "accepted_pairs", "fit_gain")}
                                 for t in ("far", "dswap_prox", "dswap_rand")}))
        return plans

    summary = {"target": [b0, g0], "budget_bpw": budget_bpw, "t_pass1": t_pass1, "t_fisher": t_fisher,
               "pred_uniform_fisher": pred_uniform(True), "pred_uniform_mse": pred_uniform(False), "variants": {}}
    for name, fn in variants:
        try:
            bits, pred = fn()
        except Exception as e:  # infeasible budget or any allocator failure: skip this variant, keep the others
            import traceback
            log(f"skip {name}: {e!r}\n{traceback.format_exc()}")
            summary["variants"][name] = {"skipped": repr(e)}
            continue
        try:                                    # V15: the same Fisher x measured-E proxy for every allocation
            pred_f = float(sum((fis[k].double().cpu().numpy()
                                * E[k].numpy()[np.arange(shapes[k][0]), [TIERS_FULL.index(b) for b in bits[k]]]).sum()
                               for k in keys))
        except Exception:
            pred_f = None
        if name == "tier_row_fisher_234":
            _cache["t234"] = (bits, pred)
        bpw = exact_bpw(bits, act_order=not name.endswith("_rtnq"))   # RTN tier stores no act-order index
        assert bpw <= (bpw_uniform_rtn(b0, g0) if name.endswith("_rtnq") else budget_bpw) + 1e-9, (name, bpw, budget_bpw)
        hist = {}
        for k in keys:
            for b in bits[k]:
                hist[b] = hist.get(b, 0) + shapes[k][1]
        frac = {str(b): v / total_w for b, v in sorted(hist.items())}
        per_mod = {}
        for k in keys:
            per_mod.setdefault(k[1], []).append(float(np.mean(bits[k])))
        t = time.time()

        cap = False
        if name.endswith("_rtnq"):              # RTN quantizer: no calibration pass needed
            for li, l in enumerate(layers):
                with resident(l):               # V14
                    for n in LINEAR_NAMES:
                        m = get_sub(l, n)
                        m.weight.data.copy_(awq_rtn_rows(m.weight.data, bits[(li, n)], TG).to(m.weight.dtype))
        else:
            cap = FAR_ON and name == far_anchor
            if cap:
                far_prepare(bits)

            def qfn(li, names, mods, H, bits=bits, cap=cap):
                out = gptq_group(mods, H, [bits[(li, n)] for n in names], group=TG, act_order=TAO)
                if cap:
                    far_capture(li, names, mods, H, bits, out)
                return out
            sequential_quantize(model, calib, qfn, dev)
        qt = time.time() - t
        if name in cfg.get("alpha_variants", []):   # V17 E11 (I21): W(a) = W_fp + a (W_q - W_fp), same plan and E
            alpha_sweep(name, bits)
        nwt, nc4 = evaluate(f"{name}_at_w{b0}g{g0}" + SFX, {"method": name, "bpw": bpw, "budget_bpw": budget_bpw,
                                                      "pred_distortion": pred, "pred_fisher_E": pred_f,
                                                      "weight_frac_by_tier": frac,
                                                      "mean_bits_by_module": {m: float(np.mean(v)) for m, v in per_mod.items()},
                                                      "quant_s": qt})
        if cap:                                 # V17 E12: repair queries on the quantized anchor (fit set only)
            t = time.time()
            for t_, b_ in far_run(bits).items():
                variants.append((t_, lambda b_=b_: (b_, None)))
            PROV["far"]["far_s"] = time.time() - t
            far_st.clear()
        restore_weights(model, snap)
        summary["variants"][name] = {"bpw": bpw, "pred": pred, "pred_fisher_E": pred_f, "frac": frac}
        if "gptq" in ref:
            summary["variants"][name].update({"vs_gptq_wt2": paired_bootstrap(ref["gptq"][0], nwt),
                                              "vs_gptq_c4": paired_bootstrap(ref["gptq"][1], nc4)})
        torch.save({f"{k[0]}|{k[1]}": torch.tensor(v, dtype=torch.int8) for k, v in bits.items()},
                   os.path.join(OUT, f"alloc_{name}.pt"))
        dump_json("summary.json", summary)
    # theory: predicted frontier (row-tier vs uniform-per-tier) on a dense rate grid, Fisher-weighted
    grid = []
    D, C, _ = build_rows(True, TIERS_FULL, "pool" if kpool else False)
    for R in np.linspace(2.0, 4.5, 26):
        bb = R * total_w - fixed_tier_overhead
        try:
            ch = lagrangian_alloc(D, C, bb)
            grid.append({"bpw": float(R), "pred_tier": float(D[np.arange(len(ch)), ch].sum())})
        except ValueError:
            grid.append({"bpw": float(R), "pred_tier": None})
    summary["theory_grid"] = grid
    summary["uniform_pred_points"] = {}
    for b in [2, 3, 4, 8]:
        j = TIERS_FULL.index(b)
        summary["uniform_pred_points"][str(b)] = {
            "bpw": bpw_uniform(b, TG),
            "pred": float(sum((E[k][:, j].numpy() * fis[k].double().cpu().numpy()).sum()
                              * (float(kfac(k, [b], "pool")[0, 0]) if kpool else 1.0) for k in keys))}
    dump_json("summary.json", summary)
    finish({"job": "wq", "cfg": cfg})


# ==============================================================================================
# V14 WP4 — tier_slim inside job_wq (code in tier_slim.py, inlined after this file by build_jobs.py)
#   1. S10/W5 gate (ii): slim pass with the FAST search at (b0, g0); its patterns must equal the reference patterns
#      (in-job slim pass, or V13 alloc_slim.pt via cfg["slim_ref_alloc"]) on every matrix; on a mismatch tier_slim
#      falls back to the reference search (logged; result correct, slower).
#   2. budget = SliM's bytes (ledger of the reference patterns == SliM's measured bpw); tolerance +0.0005 bpw.
#   3. pass 1 (FP inputs, one statistics pass): per-row SliM D-R curves at t in {2,3,4} for every tg.
#   4. per tg: Lagrangian row allocation (Fisher x curves), final sequential pass with the budget tracker;
#      W5 gate (i) on layer 0: every row forced to tier b == slim at b (b0/g0 vs the reference slim_quantize,
#      b in {2,3,4} at tg vs slim with the same search), asserted -> the variant is skipped on failure.
# ==============================================================================================
def run_tier_slim(cfg, want, model, calib, dev, snap, shapes, total_w, b0, g0, SFX, ref, evaluate, slim_ref_alloc):
    TS_TG = [int(x) for x in cfg.get("tier_slim_groups", [64, 128])]
    tol = float(cfg.get("tier_slim_tol_bpw", 0.0005))
    info = {"tgs": TS_TG, "tol_bpw": tol, "variants": {}}
    PROV["tier_slim"] = info
    # ---- (1) S10 gate: fast-search slim pass vs reference patterns
    t = time.time()
    a_fast, bpw_fast = slim_sequential_fast(model, calib, b0, g0, dev)
    info["t_slim_fast"] = time.time() - t
    torch.save({f"{k[0]}|{k[1]}": torch.tensor(v, dtype=torch.int8) for k, v in a_fast.items()},
               os.path.join(OUT, "alloc_slim_fast.pt"))
    if cfg.get("tier_slim_eval_slim_fast"):     # optional extra anchor: == V13 slim per-window NLL if the gate passes
        evaluate(f"slim_fast_w{b0}g{g0}" + SFX, {"method": "slim_fast", "bits": b0, "group": g0, "bpw": bpw_fast,
                                                 "quant_s": info["t_slim_fast"]})
    restore_weights(model, snap)
    search = "fast"
    if slim_ref_alloc is not None:
        ok, det = gate_fast_vs_reference(a_fast, slim_ref_alloc)
        info["gate_fast_vs_ref"] = {"ok": ok, "n": det["n"], "mismatch": det["mismatch"][:100],
                                    "missing": det["missing"][:100]}
        if not ok:
            search = "reference"
            log(f"S10 GATE MISMATCH on {len(det['mismatch'])} matrices ({len(det['missing'])} missing): "
                f"tier_slim falls back to the reference search")
        else:
            log(f"S10 gate: fast-search patterns == reference on all {det['n']} matrices")
        slim_bits = slim_bits_from_alloc(slim_ref_alloc, shapes, g0)
    else:
        info["gate_fast_vs_ref"] = None
        log("S10 gate NOT RUN: no reference SliM patterns (cfg slim_ref_alloc / in-job slim) -> reference search")
        search = "reference"
        slim_bits = bpw_fast * total_w
    info["search"] = search; info["slim_bpw"] = slim_bits / total_w; info["slim_fast_bpw"] = bpw_fast
    budget_bpw_ts = slim_bits / total_w
    log(f"tier_slim budget = SliM bytes: {budget_bpw_ts:.6f} bpw (+{tol} tolerance), search={search}")
    # ---- (2) pass 1: per-row SliM D-R curves (FP inputs), every tg
    t = time.time()
    curves = tier_slim_curves(model, calib, dev, tgs=TS_TG, search=search)
    info["t_pass1"] = time.time() - t
    for tg, cv in curves.items():
        torch.save({"E": {f"{k[0]}|{k[1]}": v["E"] for k, v in cv.items()},
                    "C": {f"{k[0]}|{k[1]}": v["C"] for k, v in cv.items()},
                    "patterns": {f"{k[0]}|{k[1]}": {t_: torch.tensor(p, dtype=torch.int8) for t_, p in v["patterns"].items()}
                                 for k, v in cv.items()}, "tiers": list(TS_TIERS), "tg": tg},
                   os.path.join(OUT, f"dr_curves_tier_slim_tg{tg}.pt"))
    t = time.time()
    fis = output_fisher(model, calib[: cfg.get("fisher_samples", 128)], dev)
    info["t_fisher"] = time.time() - t
    # ---- (3) allocation + final pass per tg
    for tg in TS_TG:
        name = f"tier_slim_tg{tg}"
        try:
            alloc, pred, planned, fixed = alloc_tier_slim(curves[tg], fis, tg, slim_bits, allocator=lagrangian_alloc)
        except ValueError as e:             # infeasible budget: skip this tg, keep the other
            log(f"skip {name}: {e!r}")
            info["variants"][name] = {"skipped": repr(e)}
            continue
        tracker = BudgetTracker(alloc, planned, fis)
        # b in {2,3,4} at tg vs slim with the same search (tier machinery); tier_slim_gate_ref_all: vs the reference
        gates = [(b, tg, "reference" if cfg.get("tier_slim_gate_ref_all") else search) for b in TS_TIERS]
        if tg == TS_TG[0]:
            gates = [(b0, g0, "reference")] + gates
        t = time.time()
        try:
            res = tier_slim_sequential(model, calib, tracker, tg, dev, search=search, gate_forced=gates)
        except AssertionError as e:         # W5 gate (i) failed on layer 0: do not report this variant
            log(f"GATE FAILED {name}: {e}")
            info["variants"][name] = {"gate_failed": str(e)[:2000]}
            restore_weights(model, snap)
            continue
        qt = time.time() - t
        bpw = res["bpw"]
        over = bpw > budget_bpw_ts + tol
        if over:
            log(f"WARNING {name}: bpw {bpw:.6f} > budget {budget_bpw_ts:.6f} + {tol}")
        hist = {}
        for k, tr in res["alloc"].items():
            for b in tr:
                hist[b] = hist.get(b, 0) + shapes[k][1]
        frac = {str(b): v / total_w for b, v in sorted(hist.items())}
        tag = f"{name}_at_w{b0}g{g0}" + SFX
        nwt, nc4 = evaluate(tag, {"method": "tier_slim", "tier_group": tg, "bpw": bpw, "budget_bpw": budget_bpw_ts,
                                  "over_budget": over, "pred_distortion": pred, "weight_frac_by_tier": frac,
                                  "search": search, "tracker_moves": dict(tracker.moves),
                                  "tracker_carry_bits": tracker.carry, "gates": res["gates"], "quant_s": qt})
        restore_weights(model, snap)
        v = {"bpw": bpw, "budget_bpw": budget_bpw_ts, "over_budget": over, "pred": pred, "frac": frac,
             "planned_bpw": (sum(planned.values()) + fixed) / total_w, "gates": res["gates"],
             "tracker_moves": dict(tracker.moves), "quant_s": qt}
        for rn in ("gptq", "slim"):
            if rn in ref:
                v[f"vs_{rn}_wt2"] = paired_bootstrap(ref[rn][0], nwt); v[f"vs_{rn}_c4"] = paired_bootstrap(ref[rn][1], nc4)
        info["variants"][name] = v
        torch.save({"tiers": {f"{k[0]}|{k[1]}": torch.tensor(tr, dtype=torch.int8) for k, tr in res["alloc"].items()},
                    "patterns": {f"{k[0]}|{k[1]}": {t_: torch.tensor(p, dtype=torch.int8) for t_, p in pt.items()}
                                 for k, pt in res["patterns"].items()}},
                   os.path.join(OUT, f"alloc_{name}.pt"))
        info["fast_stats"] = dict(FAST_STATS)
        dump_json("summary_tier_slim.json", info)
    info["fast_stats"] = dict(FAST_STATS)
    dump_json("summary_tier_slim.json", info)
    return fis


# ==============================================================================================
# JOB forq — calibration objective for reasoning (SEA-lite flip audit, X-FORQ, X-B divergence)
# ==============================================================================================
GSM_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def calib_gsm8k(tok, nsamples, seqlen, seed=0):
    """V15 E07 in-domain calibration: chat-formatted GSM8K TRAIN question + reference solution, concatenated and cut
    into nsamples windows of seqlen tokens (test questions are never used)."""
    tr = load_gsm8k("train")
    rng = random.Random(seed)
    idx = list(range(len(tr))); rng.shuffle(idx)
    ids, out = [], []
    for i in idx:
        q, a = tr[i]["question"], tr[i]["answer"]
        msgs = [{"role": "user", "content": q + GSM_SUFFIX}, {"role": "assistant", "content": a.replace("####", "The answer is")}]
        try:
            txt = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        except Exception:
            txt = q + "\n" + a
        ids.extend(tok(txt, add_special_tokens=False).input_ids)
        while len(ids) >= seqlen and len(out) < nsamples:
            out.append(torch.tensor(ids[:seqlen])); ids = ids[seqlen:]
        if len(out) >= nsamples:
            break
    assert len(out) == nsamples, (len(out), nsamples)
    return out


def gsm_eval(model, tok, dev, n, max_new):
    te = load_gsm8k("test")[:n]
    prompts = [gsm_prompt(tok, r["question"]) for r in te]
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    _, outs = generate_batched(model, tok, prompts, dev, max_new)
    corr = []
    for r, o in zip(te, outs):
        a, g = extract_answer(tok.decode(o, skip_special_tokens=True)), gold_answer(r["answer"])
        corr.append(a is not None and g is not None and abs(a - g) < 1e-4)
    return float(np.mean(corr)), corr, float(np.mean([len(o) for o in outs]))


def gsm_prompt(tok, q):
    msgs = [{"role": "user", "content": q + GSM_SUFFIX}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def _num(s):
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").strip()
    s = s.replace("\\!", "").replace("{", "").replace("}", "").replace("\\text", "").strip()
    try:
        return float(s)
    except ValueError:
        import re
        m = re.findall(r"-?\d+(?:\.\d+)?", s)
        return float(m[-1]) if m else None


def extract_answer(text):
    import re
    i = text.rfind("\\boxed{")
    if i >= 0:
        j, depth = i + 7, 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0); j += 1
        v = _num(text[i + 7:j - 1])
        if v is not None:
            return v
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return _num(m[-1]) if m else None


def gold_answer(ans):
    return _num(ans.split("####")[-1])


def eos_ids(tok):
    e = {tok.eos_token_id}
    if "<|im_end|>" in tok.get_vocab():
        e.add(tok.convert_tokens_to_ids("<|im_end|>"))
    return e


@torch.no_grad()
def generate_batched(model, tok, prompts, dev, max_new, sample=False, seed=0, bs=None):
    tok.padding_side = "left"
    enc = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    if bs is None:
        # KV-cache bytes per sequence at full length, against half of the memory not held by weights
        c = model.config
        hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        esz = next(model.parameters()).element_size()
        per_seq = 2 * c.num_hidden_layers * c.num_key_value_heads * hd * (max(map(len, enc)) + max_new) * esz
        if torch.cuda.is_available():
            free = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
        else:
            free = 8 * 2**30
        bs = int(max(1, min(192, 0.45 * free // per_seq)))
        log(f"generate: bs={bs} (kv/seq={per_seq / 2**20:.0f} MiB)")
    order = sorted(range(len(prompts)), key=lambda i: -len(enc[i]))
    out = [None] * len(prompts)
    eos = eos_ids(tok)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(enc[i]):] = torch.tensor(enc[i]); att[r, L - len(enc[i]):] = 1
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=list(eos), use_cache=True)
        if sample:
            set_seed(seed + s)
            kw.update(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        g = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), **kw)[:, L:].cpu()
        for r, i in enumerate(idx):
            toks = g[r].tolist()
            cut = len(toks)
            for t_i, t in enumerate(toks):
                if t in eos:
                    cut = t_i + 1; break
            out[i] = toks[:cut]
    return enc, out


@torch.no_grad()
def token_stats(model, seqs, dev):
    """For each token sequence: per-position next-token entropy, fisher (1-sum p^2), margin (p1-p2)."""
    res = []
    for s in seqs:
        x = torch.tensor(s, device=dev).view(1, -1)
        hs = model.model(x).last_hidden_state[0]
        ent, fis, mar = [], [], []
        for a in range(0, hs.shape[0], 512):              # chunked fp32 softmax over the vocabulary
            lp = F.log_softmax(model.lm_head(hs[a:a + 512]).float(), -1)
            p = lp.exp()
            ent.append(-(p * lp).sum(-1)); fis.append(1 - (p * p).sum(-1))
            top2 = p.topk(2, -1).values; mar.append(top2[:, 0] - top2[:, 1])
            del lp, p
        res.append({"entropy": torch.cat(ent).cpu(), "fisher": torch.cat(fis).cpu(), "margin": torch.cat(mar).cpu()})
        del hs
    return res


def job_forq(cfg):
    dev = DEV
    set_seed(0)
    model, tok = load_model(cfg["model"])
    snap = snapshot_weights(model)
    test = load_gsm8k("test")
    train = load_gsm8k("train")
    if cfg.get("n_test"):
        test = test[: cfg["n_test"]]
    prompts = [gsm_prompt(tok, r["question"]) for r in test]
    golds = [gold_answer(r["answer"]) for r in test]
    max_new = cfg.get("max_new", 1024)
    wt = eval_windows_wikitext(tok, 2048)[: cfg.get("max_eval_windows")]

    def eval_model(tag, extra):
        t = time.time()
        enc, outs = generate_batched(model, tok, prompts, dev, max_new)
        texts = [tok.decode(o, skip_special_tokens=True) for o in outs]
        preds = [extract_answer(x) for x in texts]
        corr = [p is not None and g is not None and abs(p - g) < 1e-6 for p, g in zip(preds, golds)]
        ntoks = [len(o) for o in outs]
        eos = eos_ids(tok)
        trunc = [len(o) >= max_new and o[-1] not in eos for o in outs]
        p_wt, n_wt = eval_ppl(model, wt, dev)
        row = {"tag": tag, "acc": float(np.mean(corr)), "n": len(corr), "mean_tokens": float(np.mean(ntoks)),
               "tokens_per_correct": float(sum(ntoks) / max(1, sum(corr))), "trunc_rate": float(np.mean(trunc)),
               "ppl_wikitext2": p_wt, "gen_s": time.time() - t, **extra}
        append_jsonl("results.jsonl", row)
        torch.save({"outs": outs, "correct": corr, "preds": preds, "nll_wt": n_wt}, os.path.join(OUT, f"gen_{tag}.pt"))
        log(f"RESULT {tag}: acc={row['acc']:.4f} tok={row['mean_tokens']:.1f} wt2={p_wt:.3f}")
        return enc, outs, corr

    enc, fp_outs, fp_corr = eval_model("bf16", {"method": "bf16"})
    fp_stats = token_stats(model, [enc[i] + fp_outs[i] for i in range(len(enc))], dev)

    # ---- on-policy calibration traces (sampled at deployment temperature) ----
    rng = random.Random(0)
    tr_idx = rng.sample(range(len(train)), cfg.get("n_traces", 1200))
    tr_prompts = [gsm_prompt(tok, train[i]["question"]) for i in tr_idx]
    tenc, touts = generate_batched(model, tok, tr_prompts, dev, cfg.get("trace_max_new", 768), sample=True, seed=1234)
    budget = cfg.get("nsamples", 128) * cfg.get("seqlen", 2048)
    seqs, tot = [], 0
    for e, o in zip(tenc, touts):
        s = e + o
        if tot + len(s) > budget:
            s = s[: budget - tot]
        if len(s) < 16:
            break
        seqs.append(s); tot += len(s)
        if tot >= budget:
            break
    log(f"on-policy calibration: {len(seqs)} sequences, {tot} tokens")
    st = token_stats(model, seqs, dev)
    allw = {k: torch.cat([x[k] for x in st]) for k in ("fisher", "margin")}

    def norm_w(w):
        w = w.double() / w.double().mean()
        w = w.clamp_min(0.01)
        return (w / w.mean()).float()

    wf = norm_w(allw["fisher"])
    wm = norm_w(1 - allw["margin"])
    g = torch.Generator().manual_seed(1)
    wr = wf[torch.randperm(wf.numel(), generator=g)]

    def split(w):
        out, o = [], 0
        for s in seqs:
            out.append(w[o:o + len(s)]); o += len(s)
        return out

    onp = [torch.tensor(s) for s in seqs]
    c4cal = calib_c4(tok, cfg.get("nsamples", 128), cfg.get("seqlen", 2048), seed=0)
    calib_variants = {"c4": (c4cal, None), "onpolicy": (onp, None), "forq_fisher": (onp, split(wf)),
                      "random_perm": (onp, split(wr)), "margin_c08": (onp, split(wm))}
    PROV["calib"] = {"onpolicy_tokens": tot, "onpolicy_seqs": len(seqs),
                     "fisher_w_stats": [float(wf.min()), float(wf.median()), float(wf.max())],
                     "margin_w_stats": [float(wm.min()), float(wm.median()), float(wm.max())],
                     "onpolicy_sha256": hashlib.sha256(json.dumps(seqs).encode()).hexdigest()}
    dump_json("calib_info.json", PROV["calib"])
    for bits, name in cfg["runs"]:
        samples, tw = calib_variants[name]
        if True:
            t = time.time()
            sequential_quantize(model, samples, lambda li, names, mods, H: gptq_group(
                mods, H, [[bits] * m.out_features for m in mods], group=128), dev, token_weights=tw)
            qt = time.time() - t
            tag = f"gptq_w{bits}g128_{name}"
            _, q_outs, q_corr = eval_model(tag, {"method": "gptq", "bits": bits, "calib": name, "quant_s": qt})
            # flip audit (SEA-lite) and first-divergence audit (X-B / FORQ-H1)
            harmful = sum(1 for a, b in zip(fp_corr, q_corr) if a and not b)
            helpful = sum(1 for a, b in zip(fp_corr, q_corr) if b and not a)
            pct, ent_at = [], []
            for i in range(len(fp_outs)):
                a, b = fp_outs[i], q_outs[i]
                d = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None)
                if d is None:
                    if len(a) == len(b):
                        continue
                    d = min(len(a), len(b))
                    if d >= len(a):
                        continue
                e = fp_stats[i]["entropy"][len(enc[i]) - 1:len(enc[i]) - 1 + len(a)]  # entropy of dist. predicting a[j]
                pct.append(float((e < e[d]).float().mean()))
                ent_at.append(float(e[d]))
            div = {"n_diverged": len(pct), "frac_top20_entropy": float(np.mean([p >= 0.8 for p in pct])) if pct else None,
                   "mean_entropy_percentile": float(np.mean(pct)) if pct else None,
                   "median_entropy_at_div": float(np.median(ent_at)) if ent_at else None}
            append_jsonl("audit.jsonl", {"tag": tag, "harmful_flips": harmful, "helpful_flips": helpful,
                                         "net": helpful - harmful, **div})
            log(f"AUDIT {tag}: harmful={harmful} helpful={helpful} {div}")
            restore_weights(model, snap)
    finish({"job": "forq", "cfg": cfg})


# ==============================================================================================
# JOB kv — KV-cache quantization through a custom attention function (exact causal emulation)
#   Tokens of the query's own block (B tokens) stay FP (KIVI-style residual window); tokens of
#   completed earlier blocks are read from the quantized cache. Identical policy for all methods.
# ==============================================================================================
KVCFG = {"k": "fp", "v": "fp", "bits": 4, "B": 128, "k_hi": 8}


def _q_tok(x, bits):
    """per-token (last dim group) asym quant, fp16 scale. x [..., d]"""
    sh = x.shape
    x2 = x.reshape(-1, sh[-1]).float()
    maxq = torch.full((x2.shape[0], 1), 2.0 ** bits - 1, device=x.device)
    s, z = qparams(x2, maxq)
    return qdq(x2, s, z, maxq).reshape(sh)


def _q_tok_bits(x, bits_vec):
    """per-token quant with per-token bit width; x [N, d], bits_vec [N]"""
    maxq = (2.0 ** bits_vec.float().view(-1, 1)) - 1
    s, z = qparams(x.float(), maxq)
    return qdq(x.float(), s, z, maxq)


def _blocks(T, B):
    return T // B  # number of complete blocks


def kv_quant(x, method, bits, B, k_hi):
    """x [b, h, T, d] -> quantized copy (only complete blocks matter; tail returned unchanged)."""
    if method == "fp":
        return x
    b, h, T, d = x.shape
    nb = _blocks(T, B)
    out = x.float().clone()
    if nb == 0:
        return out.to(x.dtype)
    xb = x[:, :, : nb * B].float().reshape(b, h, nb, B, d)
    if method == "tok":
        q = _q_tok(xb, bits)
    elif method == "chan":       # per-channel over the B tokens of each completed block (KIVI keys)
        q = _q_tok(xb.transpose(-1, -2), bits).transpose(-1, -2)
    elif method in ("sd", "sdc"):  # first-order sigma-delta (error feedback) along the token axis
        # sd : plain error feedback.  sdc: feedback clipped per element to half the current token's plain step.
        # Both explode on K (not on V): heavy-tailed attention-score errors hijack the softmax
        # (see experiments/KV_SD_MECHANISM.md); sdc was the test of the (rejected) sink-propagation hypothesis.
        flat = x[:, :, : nb * B].float()
        e = torch.zeros_like(flat[:, :, 0])
        qs = torch.empty_like(flat)
        maxq = 2.0 ** bits - 1
        for t in range(flat.shape[2]):
            xt = flat[:, :, t]
            if method == "sdc":
                hs = (xt.amax(-1, keepdim=True).clamp_min(0) - xt.amin(-1, keepdim=True).clamp_max(0)) / (2 * maxq)
                e = torch.maximum(torch.minimum(e, hs), -hs)
            u = xt + e
            qt = _q_tok(u, bits)
            e = u - qt
            qs[:, :, t] = qt
        q = qs.reshape(b, h, nb, B, d)
    elif method == "dct":        # orthonormal DCT-II along tokens per block; k_hi low-freq rows at 8 bit
        D = _dct_matrix(B, x.device)
        c = torch.einsum("ij,bhnjd->bhnid", D, xb)
        bitsv = torch.full((B,), float(bits), device=x.device); bitsv[:k_hi] = 8
        cq = _q_tok_bits(c.permute(0, 1, 2, 3, 4).reshape(-1, d), bitsv.repeat(b * h * nb)).reshape(c.shape)
        q = torch.einsum("ji,bhnjd->bhnid", D, cq)
    elif method == "topk":       # control: keep k_hi largest-norm tokens of each block at 8 bit
        nrm = xb.norm(dim=-1)                                   # [b,h,nb,B]
        top = nrm.topk(k_hi, dim=-1).indices
        bitsv = torch.full_like(nrm, float(bits)).scatter_(-1, top, 8.0)
        q = _q_tok_bits(xb.reshape(-1, d), bitsv.reshape(-1)).reshape(xb.shape)
    else:
        raise ValueError(method)
    out[:, :, : nb * B] = q.reshape(b, h, nb * B, d)
    return out


_DCT = {}


def _dct_matrix(B, dev):
    key = (B, str(dev))
    if key not in _DCT:
        n = torch.arange(B, dtype=torch.float64)
        k = n.view(-1, 1)
        M = torch.cos(math.pi * (n + 0.5) * k / B) * math.sqrt(2.0 / B)
        M[0] /= math.sqrt(2.0)
        _DCT[key] = M.float().to(dev)
    return _DCT[key]


def kv_avg_bits(method, bits, B, k_hi, d):
    over = 32.0 / (d if method != "chan" else B)
    if method == "fp":
        return 16.0
    if method in ("tok", "chan", "sd", "sdc"):
        return bits + over
    if method == "dct":
        return (k_hi * 8 + (B - k_hi) * bits) / B + over
    if method == "topk":
        return (k_hi * 8 + (B - k_hi) * bits) / B + over + k_hi * math.ceil(math.log2(B)) / (B * d)
    raise ValueError(method)


def qkv_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    c = KVCFG
    B = c["B"]
    bq, H, T, d = query.shape
    Hkv = key.shape[1]
    rep = H // Hkv
    if scaling is None:
        scaling = d ** -0.5
    kq = kv_quant(key, c["k"], c["bits"], B, c["k_hi"]).to(query.dtype)
    vq = kv_quant(value, c["v"], c["bits"], B, c["k_hi"]).to(query.dtype)
    K, V = key.repeat_interleave(rep, 1), value.repeat_interleave(rep, 1)
    Kq, Vq = kq.repeat_interleave(rep, 1), vq.repeat_interleave(rep, 1)
    pos = torch.arange(T, device=query.device)
    blk = pos // B
    out = torch.empty((bq, H, T, d), device=query.device, dtype=query.dtype)
    CH = c.get("qchunk", 512)
    for s in range(0, T, CH):
        e = min(T, s + CH)
        qc = query[:, :, s:e].float()
        sq = torch.matmul(qc, Kq.float().transpose(-1, -2)) * scaling
        sf = torch.matmul(qc, K.float().transpose(-1, -2)) * scaling
        old = (blk[None, :] < blk[s:e, None])                  # [q, k] use quantized cache
        causal = (pos[None, :] <= pos[s:e, None])
        sc = torch.where(old, sq, sf).masked_fill(~causal, float("-inf"))
        P = torch.softmax(sc, -1)
        Pq = P * old
        o = torch.matmul(Pq, Vq.float()) + torch.matmul(P - Pq, V.float())
        out[:, :, s:e] = o.to(query.dtype)
    return out.transpose(1, 2).contiguous(), None


def register_qkv():
    from transformers import AttentionInterface
    AttentionInterface.register("qkv", qkv_attention)
    try:
        from transformers import AttentionMaskInterface
        from transformers.masking_utils import sdpa_mask
        AttentionMaskInterface.register("qkv", sdpa_mask)
    except Exception:
        pass


def token_nll(lm, hs, tgt, chunk=1024):
    """per-token NLL of tgt given hidden states hs [T, d] (memory-safe: logits computed in chunks, fp32 softmax)."""
    out = []
    for a in range(0, hs.shape[0], chunk):
        lp = F.log_softmax(lm(hs[a:a + chunk]).float(), -1)
        out.append(-lp.gather(-1, tgt[a:a + chunk].unsqueeze(-1)).squeeze(-1))
        del lp
    return torch.cat(out)


@torch.no_grad()
def eval_nll_positions(model, windows, dev, bs):
    """Per-window mean NLL and per-position NLL sum (for context-length analysis)."""
    nll_w, pos_sum = [], None
    lm = model.lm_head
    for i in range(0, len(windows), bs):
        x = torch.stack(windows[i:i + bs]).to(dev)
        hs = model.model(x).last_hidden_state
        for r in range(x.shape[0]):
            nll = token_nll(lm, hs[r, :-1], x[r, 1:]).double()
            nll_w.append(float(nll.mean()))
            pos_sum = nll.cpu() if pos_sum is None else pos_sum + nll.cpu()
    return nll_w, (pos_sum / len(windows)).tolist()


def job_kv(cfg):
    dev = DEV
    set_seed(0)
    register_qkv()
    model, tok = load_model(cfg["model"], attn="qkv")
    seqlen = cfg.get("seqlen", 2048)
    wins = eval_windows_wikitext(tok, seqlen)
    if cfg.get("max_windows"):
        wins = wins[: cfg["max_windows"]]
    d = model.config.head_dim if getattr(model.config, "head_dim", None) else model.config.hidden_size // model.config.num_attention_heads
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 8
    bs = cfg.get("bs") or max(1, int((16 if mem > 80 else 4 if mem > 20 else 2) * 2048 / seqlen))
    log(f"kv job: {len(wins)} windows x {seqlen}, bs={bs}, head_dim={d}")
    ref = None
    confs = [("fp", "fp", 16)] + [tuple(c) for c in cfg["configs"] if not (c[0] == "fp" and c[1] == "fp")]
    for (km, vm, bits) in confs:
        # sigma-delta runs a T-step recurrence per layer; its cost is kernel-launch bound and independent of the
        # batch, so SD configs use a 4x batch with 4x smaller query chunks (same attention memory, ~4x faster).
        sd = bool({"sd", "sdc"} & {km, vm})
        bs_c = bs * 4 if sd else bs
        KVCFG.update({"k": km, "v": vm, "bits": bits, "B": cfg.get("B", 128), "k_hi": cfg.get("k_hi", 8),
                      "qchunk": 128 if sd else 512})
        t = time.time()
        nll_w, pos = eval_nll_positions(model, wins, dev, bs_c)
        ppl = math.exp(float(np.mean(nll_w)))
        tag = f"K{km}_V{vm}_b{bits}"
        row = {"tag": tag, "k": km, "v": vm, "bits": bits, "B": KVCFG["B"], "k_hi": KVCFG["k_hi"],
               "seqlen": seqlen, "ppl": ppl, "k_avg_bits": kv_avg_bits(km, bits, KVCFG["B"], KVCFG["k_hi"], d),
               "v_avg_bits": kv_avg_bits(vm, bits, KVCFG["B"], KVCFG["k_hi"], d), "s": time.time() - t}
        if ref is None and km == "fp" and vm == "fp":
            ref = nll_w
        elif ref is not None:
            row["vs_fp"] = paired_bootstrap(ref, nll_w)
        append_jsonl("results.jsonl", row)
        torch.save({"nll_w": nll_w, "pos_mean_nll": pos}, os.path.join(OUT, f"kv_{tag}.pt"))
        log(f"RESULT {tag}: ppl={ppl:.4f} ({row['s']:.0f}s)")
    # sanity: custom attention with fp/fp must match sdpa
    if cfg.get("sdpa_check", True):
        model.set_attn_implementation("sdpa")
        p_sdpa = eval_ppl(model, wins[: min(8, len(wins))], dev, return_per_window=False)
        model.set_attn_implementation("qkv")
        KVCFG.update({"k": "fp", "v": "fp"})
        nl, _ = eval_nll_positions(model, wins[: min(8, len(wins))], dev, 1)
        append_jsonl("results.jsonl", {"tag": "sanity_sdpa_vs_qkv_fp", "ppl_sdpa": p_sdpa,
                                       "ppl_qkv_fp": math.exp(float(np.mean(nl)))})
    finish({"job": "kv", "cfg": cfg})


# ==============================================================================================
# JOB cnrg — pairwise interactions between quantized blocks (CPU). Prefix-cached exact evaluation.
# ==============================================================================================
def job_cnrg(cfg):
    dev = "cpu"
    torch.set_num_threads(os.cpu_count())
    set_seed(0)
    model, tok = load_model(cfg["model"], dtype=torch.float32, device="cpu", attn="sdpa")
    L = len(decoder_layers(model))
    seqlen, nw = cfg.get("seqlen", 512), cfg.get("n_windows", 16)
    sets = {"A_c4": eval_windows_c4(tok, seqlen, nsamples=nw)[:nw], "B_wt2": eval_windows_wikitext(tok, seqlen)[:nw]}
    layers = decoder_layers(model)
    fpw = {(li, n): get_sub(l, n).weight.data.clone() for li, l in enumerate(layers) for n in LINEAR_NAMES}
    qw = {k: rtn_quantize_weight(w, [cfg.get("bits", 3)] * w.shape[0], 128).to(w.dtype) for k, w in fpw.items()}
    caches = {}
    with torch.no_grad():
        for sname, wins in sets.items():
            x = torch.stack(wins)
            st = capture_layer0_inputs(model, [x], dev)        # batch of all windows as one sample
            hs, kw = st[0][0], st[0][1]
            per = [hs]
            for l in layers:
                hs = run_layer(l, hs, kw)
                per.append(hs)
            caches[sname] = (per, kw, x)

    def set_q(blocks, on):
        for li in blocks:
            for n in LINEAR_NAMES:
                get_sub(layers[li], n).weight.data.copy_(qw[(li, n)] if on else fpw[(li, n)])

    @torch.no_grad()
    def nll_of(blocks):
        res = {}
        start = min(blocks) if blocks else L
        set_q(blocks, True)
        for sname, (per, kw, x) in caches.items():
            hs = per[start]
            for li in range(start, L):
                hs = run_layer(layers[li], hs, kw)
            hs = model.model.norm(hs)
            tot = 0.0
            for r in range(x.shape[0]):
                tot += float(token_nll(model.lm_head, hs[r, :-1], x[r, 1:]).mean())
            res[sname] = tot / x.shape[0]
        set_q(blocks, False)
        return res

    for item in cfg["items"]:
        t = time.time()
        r = nll_of(list(item))
        append_jsonl("results.jsonl", {"blocks": list(item), **r, "s": time.time() - t})
        log(f"RESULT {list(item)}: {r} ({time.time() - t:.0f}s)")
    finish({"job": "cnrg", "cfg": {k: v for k, v in cfg.items() if k != "items"}, "n_items": len(cfg["items"])})


# ----------------------------------------------------------------------------------------------
# V14 gate session jobs (PLAN_V14 W3). mode "offload_gate": Qwen2.5-3B resident vs offloaded must be bit-identical
# (+ GPU check of the fast SliM search on the first layers). mode "dry70b": RTX kernel bench (optional, first, GPU
# otherwise idle), then the full 80-layer 70B load and every 70B code path on a few samples, timed.
# ----------------------------------------------------------------------------------------------
def _gate_sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _gate_pipeline(model, tok, calib, wins, zsreq, dev, R, tag):
    t = time.time()
    R[tag + "_fisher"] = {f"{k[0]}|{k[1]}": _gate_sha(v) for k, v in output_fisher(model, calib, dev).items()}
    R.setdefault("time", {})[tag + "_fisher"] = time.time() - t; t = time.time()
    hs = {}
    collect_fp_layer_stats(model, calib, dev, lambda li, nm, ms, H: hs.__setitem__(f"{li}|{nm[0]}", _gate_sha(H)))
    R[tag + "_H"] = hs; R["time"][tag + "_stats"] = time.time() - t; t = time.time()
    snap = snapshot_weights(model)
    sequential_quantize(model, calib, lambda li, nm, ms, H: [gptq_quantize(m.weight.data.float(), H, [3] * m.out_features,
                                                                             group=128) for m in ms], dev)
    R[tag + "_gptq_w"] = {f"{li}|{n}": _gate_sha(get_sub(l, n).weight.data)
                          for li, l in enumerate(decoder_layers(model)) for n in LINEAR_NAMES}
    R["time"][tag + "_gptq"] = time.time() - t; t = time.time()
    R[tag + "_nll_q_bs1"] = eval_ppl(model, wins, dev, bs=1)[1]
    R[tag + "_nll_q_bs4"] = eval_ppl(model, wins, dev, bs=4)[1]
    R["time"][tag + "_eval"] = time.time() - t; t = time.time()
    restore_weights(model, snap)
    R[tag + "_restored_w"] = {f"{li}|{n}": _gate_sha(get_sub(l, n).weight.data)
                              for li, l in enumerate(decoder_layers(model)) for n in LINEAR_NAMES}
    R[tag + "_zs"] = zs_loglik(model, tok, zsreq, dev)
    R["time"][tag + "_zs_restore"] = time.time() - t


def _cu(fn):
    """torch.cuda.<fn>() on GPU machines, 0 on CPU (tests)."""
    return getattr(torch.cuda, fn)() if torch.cuda.is_available() else 0


# ==============================================================================================
# V17 E06 (I11/I12) — estimator semantics, CPU job (Kaggle CPU sessions). Small model, short context.
# For every decoder linear and every output row r, with delta_r = RTN-b error of the row and P = X delta^T:
#   proxy   : f_r * E_r            f_r = sum_t g_tr^2 (the qlab output Fisher), E_r = sum_t P_tr^2 / ntok
#   tokdiag : sum_t g_tr^2 P_tr^2  (token-diagonal, no factorisation between gradient and activation)
#   seqcoh  : sum_s (sum_t g_tr P_tr)^2   (sequence-coherent: keeps the cross-token terms of the first-order change)
#   seqcoh_true: same with targets sampled from the model (true Fisher)
#   lin     : sum_s sum_t g_tr P_tr   (signed first-order loss change, the linear term the proxy drops)
# Then the row plans each score induces at a W3 budget (tiers 2/3/4, RTN), and their actual held-out NLL.
# ==============================================================================================
def job_estsem(cfg):
    dev = "cpu"
    torch.set_num_threads(os.cpu_count())
    set_seed(int(cfg.get("seed", 0)))
    model, tok = load_model(cfg["model"], dtype=torch.float32, device="cpu", attn="sdpa")
    L, n_fit, n_ev = cfg.get("seqlen", 128), cfg.get("n_fit", 64), cfg.get("n_eval", 64)
    fit = calib_c4(tok, n_fit, L, seed=int(cfg.get("seed", 0)))
    ev = [w[:L] for w in eval_windows_c4(tok, L, nsamples=n_ev)][:n_ev]
    layers = decoder_layers(model)
    mods = {(li, n): get_sub(l, n) for li, l in enumerate(layers) for n in LINEAR_NAMES}
    keys = sorted(mods)
    TB = list(cfg.get("tiers", [2, 3, 4])); G = int(cfg.get("group", 128))
    W0 = {k: m.weight.data.clone() for k, m in mods.items()}
    # V17 fix (QL-A65): caching the RTN deltas of every tier costs 3x the fp32 model (Qwen3-1.7B: 34 GB > Kaggle CPU 30 GB).
    # Above ~0.8B params recompute them per module and sequence instead: identical values, minimal memory.
    n_par = sum(W0[k].numel() for k in keys)
    cache_del = cfg.get("cache_del", n_par < 8e8)
    def _delta(k, b):
        return rtn_quantize_weight(W0[k], [b] * W0[k].shape[0], G).to(W0[k].dtype) - W0[k]
    DEL = {k: {b: _delta(k, b) for b in TB} for k in keys} if cache_del else None
    log(f"estsem: linear params {n_par/1e6:.0f}M, cache_del={cache_del}")
    for p in model.parameters():
        p.requires_grad_(False)
    acts, grads = {}, {}
    hs_ = []
    for k, m in mods.items():
        hs_.append(m.register_forward_hook(lambda mod, i, o, k=k: acts.__setitem__(k, i[0].detach()[0])))
        hs_.append(m.register_full_backward_hook(lambda mod, gi, go, k=k: grads.__setitem__(k, go[0].detach()[0])))
    emb = model.get_input_embeddings()
    eh = emb.register_forward_hook(lambda mod, i, o: o.requires_grad_(True))
    S = {name: {k: {b: torch.zeros(W0[k].shape[0], dtype=torch.float64) for b in TB} for k in keys}
         for name in ("tokdiag", "seqcoh", "seqcoh_true", "lin", "E")}
    f = {k: torch.zeros(W0[k].shape[0], dtype=torch.float64) for k in keys}
    ntok = 0
    gen = torch.Generator().manual_seed(17)
    for si, s in enumerate(fit):
        ids = s.view(1, -1)
        for mode in ("emp", "true"):
            out = model(ids)
            logits = out.logits[0, :-1].float()
            tgt = ids[0, 1:]
            if mode == "true":
                with torch.no_grad():
                    tgt = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).view(-1)
            loss = F.cross_entropy(logits, tgt, reduction="sum")
            model.zero_grad(set_to_none=True)
            loss.backward()
            for k in keys:
                g = grads[k][:-1].double() if grads[k].shape[0] == ids.shape[1] else grads[k].double()
                x = acts[k][: g.shape[0]].double()
                for b in TB:
                    dk = DEL[k][b] if DEL is not None else _delta(k, b)
                    P = x @ dk.double().T            # [T, rows]
                    gp = (g * P).sum(0)                      # first-order change of the sequence loss, per row
                    if mode == "emp":
                        if b == TB[0]:
                            f[k] += (g * g).sum(0)
                        S["tokdiag"][k][b] += (g * g * P * P).sum(0)
                        S["seqcoh"][k][b] += gp * gp
                        S["lin"][k][b] += gp
                        S["E"][k][b] += (P * P).sum(0)
                    else:
                        S["seqcoh_true"][k][b] += gp * gp
            if mode == "emp":
                ntok += int(tgt.numel())
        if si % 8 == 0:
            log(f"estsem fit seq {si + 1}/{len(fit)}")
    eh.remove()
    for h in hs_:
        h.remove()
    score = {"proxy": {k: {b: f[k] * S["E"][k][b] / ntok for b in TB} for k in keys}}
    for name in ("tokdiag", "seqcoh", "seqcoh_true"):
        score[name] = {k: S[name][k] for k in keys}
    # agreement of the row scores (2->3 marginal benefit, all rows pooled)
    def gain(sc):
        return np.concatenate([(sc[k][TB[0]] - sc[k][TB[1]]).numpy() for k in keys])
    names = list(score)
    agree = {f"{a}~{b}": _spearman(gain(score[a]), gain(score[b])) for i, a in enumerate(names) for b in names[i + 1:]}
    lin_share = float(sum(S["lin"][k][TB[1]].abs().sum() for k in keys) /
                      max(float(sum(score["seqcoh"][k][TB[1]].sqrt().sum() for k in keys)), 1e-300))
    # plans at the W3 budget for each score, actual held-out NLL (RTN tiers)
    shapes = {k: tuple(W0[k].shape) for k in keys}
    total_w = sum(r * c for r, c in shapes.values())
    budget = 3 * total_w

    @torch.no_grad()
    def mean_nll():
        tot = 0.0
        for w in ev:
            x = w.view(1, -1)
            lg = model(x).logits[0, :-1].float()
            tot += float(F.cross_entropy(lg, x[0, 1:]))
        return tot / len(ev)
    res = {"ntok_fit": ntok, "agree_spearman_gain23": agree, "lin_over_rms_first_order": lin_share, "plans": {}}
    base = mean_nll(); res["nll_fp"] = base
    for name in names:
        D = np.concatenate([np.stack([score[name][k][b].numpy() for b in TB], 1) for k in keys])
        C = np.concatenate([np.tile(np.array([b * shapes[k][1] for b in TB], dtype=np.float64), (shapes[k][0], 1)) for k in keys])
        ch = lagrangian_alloc(D, C, budget)
        o = 0
        for k in keys:
            r = shapes[k][0]
            bits = [TB[j] for j in ch[o:o + r]]; o += r
            mods[k].weight.data.copy_(rtn_quantize_weight(W0[k], bits, G).to(W0[k].dtype))
        nl = mean_nll()
        res["plans"][name] = {"nll": nl, "dnll": nl - base,
                              "frac": {str(b): float((np.array([TB[j] for j in ch]) == b).mean()) for b in TB}}
        for k in keys:
            mods[k].weight.data.copy_(W0[k])
        log(f"estsem plan {name}: nll={nl:.4f} (fp {base:.4f})")
    for b in (3,):
        for k in keys:
            mods[k].weight.data.copy_(rtn_quantize_weight(W0[k], [b] * W0[k].shape[0], G).to(W0[k].dtype))
        res["plans"][f"uniform{b}"] = {"nll": mean_nll()}
        for k in keys:
            mods[k].weight.data.copy_(W0[k])
    res["plans"]["uniform3"]["dnll"] = res["plans"]["uniform3"]["nll"] - base
    dump_json("estsem.json", res)
    finish({"job": "estsem", "cfg": cfg})


def job_gate_v14(cfg):
    dev = DEV
    R = {"mode": cfg["mode"]}

    def save():
        dump_json("gate_summary.json", R)
    if cfg["mode"] == "offload_gate":
        FISHER_DET["on"] = True
        model, tok = load_model(cfg["model"])
        calib = calib_c4(tok, cfg.get("nsamples", 16), 2048, seed=0)
        wins = eval_windows_wikitext(tok, 2048)[: cfg.get("windows", 8)]
        zsreq = [rq for d in zs_docs("arc_easy")[: cfg.get("zs_docs", 100)] for rq in d[0]]
        _gate_pipeline(model, tok, calib, wins, zsreq, dev, R, "res"); save()
        del model; gc.collect(); _cu("empty_cache")
        model, tok = load_model(cfg["model"])
        offload_model(model, dev, cfg.get("n_resident", 18))
        _gate_pipeline(model, tok, calib, wins, zsreq, dev, R, "off")
        R["offload_stats"] = dict(offload_engine(model).stats)
        keys = [k[4:] for k in R if k.startswith("res_")]
        R["equal"] = {k: R["res_" + k] == R["off_" + k] for k in keys}
        R["GATE_OFFLOAD_PASS"] = all(R["equal"].values())
        log("offload gate:", json.dumps(R["equal"]), "PASS" if R["GATE_OFFLOAD_PASS"] else "FAIL"); save()
        # fast SliM search on GPU numerics (TF32 reference): first n layers, both cells, patterns must be identical
        del model; gc.collect(); _cu("empty_cache")
        model, tok = load_model(cfg["model"])
        model.model.layers = model.model.layers[: cfg.get("slim_layers", 4)]
        model.config.num_hidden_layers = len(model.model.layers)
        snap = snapshot_weights(model)
        R["slim_fast_gate"] = {}
        for b, g in ((2, 64), (3, 128)):
            t = time.time(); ref, bref = slim_sequential(model, calib, b, g, dev); tr = time.time() - t
            restore_weights(model, snap)
            t = time.time(); fast, bfast = slim_sequential_fast(model, calib, b, g, dev); tf = time.time() - t
            restore_weights(model, snap)
            ok, info = gate_fast_vs_reference(fast, ref)
            R["slim_fast_gate"][f"W{b}g{g}"] = {"ok": ok, "info": info, "bpw": [bref, bfast], "t_ref": tr, "t_fast": tf}
            log(f"slim fast gate W{b}g{g}: ok={ok} ref {tr:.0f}s fast {tf:.0f}s"); save()
        R["GATE_SLIM_FAST_PASS"] = all(v["ok"] for v in R["slim_fast_gate"].values())
    elif cfg["mode"] == "dry70b":
        if cfg.get("bench"):
            t = time.time(); R["bench"] = {"hspeed": bench_v14(cfg.get("bench_cfg")).get("hspeed"), "s": time.time() - t}
            save(); _cu("empty_cache")
        FISHER_DET["on"] = True
        import resource
        t = time.time()
        model, tok = load_model_layered(cfg["model"], dev, threads=cfg.get("threads", 16), reserve_gb=cfg.get("reserve_gb", 24.0))
        R["load"] = dict(PROV["offload"], s=time.time() - t)
        R["mem_after_load"] = {"cuda_alloc_gb": _cu("memory_allocated") / 1e9,
                               "rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
        log("70B loaded", json.dumps(R["load"])); save()
        tm = R.setdefault("time", {})
        wins = eval_windows_wikitext(tok, 2048)[: cfg.get("windows", 4)]
        t = time.time(); p, nll = eval_ppl(model, wins, dev, bs=cfg.get("eval_bs", 2)); tm["eval_per_window"] = (time.time() - t) / len(wins)
        R["nll_bf16"] = nll; save()
        calib = calib_c4(tok, cfg.get("nsamples", 128), 2048, seed=0)
        _cu("reset_peak_memory_stats")
        t = time.time(); f = output_fisher(model, calib[: cfg.get("fisher_samples", 2)], dev)
        tm["fisher_per_sample"] = (time.time() - t) / cfg.get("fisher_samples", 2)
        R["fisher_peak_gb"] = _cu("max_memory_allocated") / 1e9
        R["fisher_finite"] = all(bool(torch.isfinite(v).all()) for v in f.values()); del f; save()
        zsreq = [rq for d in zs_docs("hellaswag")[: cfg.get("zs_docs", 200)] for rq in d[0]]
        ntok = sum(len(c) + len(x) for c, x in zsreq)
        t = time.time(); zs_loglik(model, tok, zsreq, dev, tok_budget=cfg.get("zs_tok_budget", 262144))
        tm["zs_hellaswag_s_per_doc"] = (time.time() - t) / cfg.get("zs_docs", 200); R["zs_chars"] = ntok
        R["offload_stats_full"] = dict(offload_engine(model).stats); save()
        # per-layer paths on 2 layers: the first (GPU-resident) and the last (offloaded)
        L = decoder_layers(model)
        model.model.layers = nn.ModuleList([L[0], L[len(L) - 1]]); model.config.num_hidden_layers = 2
        _cu("reset_peak_memory_stats")
        t = time.time(); snap = snapshot_weights(model); tm["snapshot_2l"] = time.time() - t
        n_dr = [0]

        def dr(li, nm, ms, H):          # pass-1 cost: GPTQ at 3 tiers for every module (as the tier D-R curves)
            for m in ms:
                for b in (2, 3, 4):
                    gptq_quantize(m.weight.data.float(), H, [b] * m.out_features, group=128); n_dr[0] += 1
        t = time.time(); collect_fp_layer_stats(model, calib, dev, dr); tm["pass1_dr_per_layer"] = (time.time() - t) / 2
        t = time.time(); sequential_quantize(model, calib, lambda li, nm, ms, H: [gptq_quantize(m.weight.data.float(), H,
                                             [3] * m.out_features, group=128) for m in ms], dev)
        tm["gptq_seq_per_layer"] = (time.time() - t) / 2
        t = time.time(); restore_weights(model, snap); tm["restore_2l"] = time.time() - t
        t = time.time(); awq_transform(model, calib, 3, cfg.get("awq_group", 128), dev); tm["awq_per_layer"] = (time.time() - t) / 2
        restore_weights(model, snap)
        ROT["on"] = True
        t = time.time(); sequential_quantize(model, calib, lambda li, nm, ms, H: [gptq_quantize(m.weight.data.float(), H,
                                             [3] * m.out_features, group=128) for m in ms], dev)
        tm["rot_gptq_seq_per_layer"] = (time.time() - t) / 2; ROT["on"] = False
        R["perlayer_peak_gb"] = _cu("max_memory_allocated") / 1e9
        R["rss_max_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        R["DRY70B_PASS"] = True
        log("dry70b times", json.dumps(tm))
    save()
    finish({"job": "gate_v14", "mode": cfg["mode"]})


SPLIT_KEY = {"wq": "variants", "forq": "runs", "kv": "configs"}


def job_multi(cfg):
    """V14 S11: several jobs in one GPU session, one process each (bit-identical to solo runs, Phase 0).
    cfg = {"job": "multi", "jobs": {name: sub_cfg}}; outputs in OUT/<name>/."""
    path = "/tmp/qlab_job_self.py"
    with open(path, "w") as fh:
        fh.write(globals()["_SELF_SRC"])
    procs = {}
    for name, sub in cfg["jobs"].items():
        d = os.path.join(OUT, name); os.makedirs(d, exist_ok=True)
        env = dict(os.environ, QLAB_OUT=d, QLAB_CFG_JSON=json.dumps(sub))
        ng = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if ng > 1:                              # V15: T4 x2 -> one child per GPU (round robin), no variant split
            env["CUDA_VISIBLE_DEVICES"] = str(len(procs) % ng)
        procs[name] = subprocess.Popen([sys.executable, path], env=env, stdout=open(os.path.join(d, "stdout.txt"), "w"),
                                       stderr=subprocess.STDOUT)
        log(f"multi: started {name}")
    rcs = {n: p.wait() for n, p in procs.items()}
    log(f"multi: finished rc={rcs}")
    finish({"job": "multi", "names": list(cfg["jobs"]), "rc": rcs})
    if any(rcs.values()):
        raise SystemExit(f"multi: failure rc={rcs}")


def main():
    if os.environ.get("QLAB_CFG_JSON"):        # V14 job_multi child: its own cfg
        CFG.clear(); CFG.update(json.loads(os.environ["QLAB_CFG_JSON"]))
    PROV["start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log("device:", json.dumps(device_info()))
    key = SPLIT_KEY.get(CFG["job"])
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    wid = os.environ.get("QLAB_WORKER")
    big = ngpu == 1 and torch.cuda.get_device_properties(0).total_memory / 2**30 > 80
    if key and wid is None and (ngpu > 1 or big) and len(CFG[key]) > 1 and "_SELF_SRC" in globals():
        per_gpu = CFG.get("big_gpu_workers", 1) if big else 1
        nw = min(ngpu * per_gpu, len(CFG[key]))
        if nw <= 1:
            nw = 0
    else:
        nw = 0
    if nw:
        path = "/tmp/qlab_job_self.py"
        with open(path, "w") as fh:
            fh.write(globals()["_SELF_SRC"])
        procs = []
        for i in range(nw):
            env = dict(os.environ, QLAB_WORKER=str(i), QLAB_NWORKERS=str(nw), CUDA_VISIBLE_DEVICES=str(i % ngpu),
                       QLAB_OUT=os.path.join(OUT, f"w{i}"))
            procs.append(subprocess.Popen([sys.executable, path], env=env))
            log(f"spawned worker {i}/{nw} for {CFG[key][i::nw]}")
        rcs = [p.wait() for p in procs]
        log(f"workers finished rc={rcs}")
        finish({"job": CFG["job"], "cfg": CFG, "workers": nw, "worker_rc": rcs})
        if any(rcs):
            raise SystemExit(f"worker failure rc={rcs}")
        return
    if wid is not None:
        i, n = int(wid), int(os.environ["QLAB_NWORKERS"])
        CFG[key] = CFG[key][i::n]
        PROV["worker"] = [i, n]
    {"wq": job_wq, "forq": job_forq, "kv": job_kv, "cnrg": job_cnrg,
     "speed": lambda c: globals()["job_speed"](c), "speed_v14": lambda c: globals()["job_speed_v14"](c),
     "gate_v14": job_gate_v14, "multi": job_multi,
     "kdiag": lambda c: globals()["job_kdiag"](c), "kvq": lambda c: globals()["job_kvq"](c),
     "margin": lambda c: globals()["job_margin"](c), "estsem": job_estsem}[CFG["job"]](CFG)
