"""W2-04 L02 — CDQ matched-pair vs shuffled-pair falsification (gate L-CDQ-1). Runs on Kaggle T4 (fp16).

Preregistered spec (frozen, L01-SPEC-1.0): runs/L01/20261212T142331Z/legacy_reproduction_specs.md "### L02",
"Common statistical rules", preflights P1/P2/P3/P-fp16. Test cases TC-L02-01..05 (RESEARCH_TEST_CASES_V0.2.csv).

Two modes
  shard      python jobs/L02/run.py --seed 17 --arms A0,A1,A2 [--z03-metrics Z03.json | --defer-p3] [--out DIR]
             (seeds 29/43 additionally need --interim <seed-17 aggregate dir>: preregistered stopping rule)
             -> preflights, teacher cache, GPTQ W3 init (Z03 harness), Solver A per arm, held-out evaluation,
                byte audit; raw per-arm results in DIR/raw/. Re-running with the same --out resumes (finished
                arms are skipped; teacher cache and GPTQ init codes are reloaded from DIR/cache).
  aggregate  python jobs/L02/run.py --aggregate DIR [DIR ...] [--z03-metrics Z03.json] [--out DIR]
             -> preregistered gate from shard outputs only (paired cluster bootstrap, 10k, seed 12345),
                incl. the seed-17 futility stop. Emits job_manifest.json, gate_evidence.json, L02_GATE.md,
                report.md, aggregate_metrics.json, per_cluster_primary.csv, byte_report.json.
A process exit code is never evidence; the gate is PASS only if every preregistered criterion holds and
BLOCKED (never FAIL) when a preflight / validity condition is unmet. --smoke shrinks everything for a CPU
code-path test (outputs under runs/L02_SMOKE; never evidence).
"""
import argparse, csv, glob, json, math, os, random, shutil, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np
import torch
from qv02 import lm, cdq
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file, sha256_json

SPEC_REL = "runs/L01/20261212T142331Z/legacy_reproduction_specs.md"
SPEC_SHA256 = "52464ee48792dcd7c9ecd0ad79008098ebf3df88daa93186c22a06e1976e3d06"
ARMS = ("A0", "A1", "A2", "A3", "A4")
REFINED = ("A1", "A2", "A3", "A4")
ARM_DEF = {"A0": {"objective": "none (GPTQ init reference)", "edges": None},
           "A1": {"objective": "KL + 0.25 anchor (lamD=0)", "edges": "true", "lamD": 0.0},
           "A2": {"objective": "KL + 0.25 anchor + 0.3 diff", "edges": "true", "lamD": 0.3},
           "A3": {"objective": "KL + 0.25 anchor + 0.3 diff", "edges": "shuffled", "lamD": 0.3},
           "A4": {"objective": "KL + 0.25 anchor + 0.3 diff", "edges": "random_edit", "lamD": 0.3}}
SEEDS = (17, 29, 43)


def make_cfg(smoke):
    c = {"spec": "L01-SPEC-1.0 section L02 (gate L-CDQ-1)", "spec_sha256": SPEC_SHA256,
         "model_primary": "Qwen__Qwen2.5-0.5B-Instruct", "model_fallback": "Qwen__Qwen2.5-1.5B-Instruct",
         "precision": "teacher+student fp16 weights/activations on CUDA, logits & losses fp32 (CPU smoke: fp32)",
         "quant": {"bits": 3, "group": 128, "asymmetric": True, "scope": "all 7 linears in every block; embeddings/lm_head fp16",
                   "init": "Z03 GPTQ harness: qv02.lm.quantize_model('gptq') in fp32, damp 0.01, blocksize 128, no act-order",
                   "calib": {"source": "c4 train shard 0", "n": 128, "seqlen": 2048, "seed": 0},
                   "frozen": "scales and zero-points frozen; only integer codes change"},
         "z03_reference_eval": {"split": "wikitext-2 test", "seqlen": 2048, "dtype": "float32", "max_windows": None},
         "p3_ppl_rel_tol": 1e-6,
         "lam": {"K": 1.0, "A": 0.25, "D_A2_A3_A4": 0.3, "D_A1": 0.0, "M": 0.0}, "huber_delta": 1.0,
         "diff_normaliser": "max(1, |D_teacher|)", "arms": ARM_DEF,
         "solver": {"name": "V3.1 Solver A", "sweeps": 2, "proposals": 4, "K_max": 4096, "K_frac": 0.001,
                    "mb_pairs": 16, "mb_ord_windows": 8, "accept_pairs": 64, "accept_ord_windows": 8,
                    "accept_rule": "L_trial <= L_current (true loss, arm objective, rotating accept subset of fit)",
                    "K_on_reject": "halve for the next proposal batch of the same block visit (reset to K0 per visit)",
                    "gn_diag": "1 Rademacher/MC-Fisher probe per proposal: E[P^2]=diag Gauss-Newton (KL term: softmax Fisher)",
                    "move": "+-1 code, score g*d + 0.5*h*d^2 with d=+-scale; K most negative, distinct coordinates",
                    "loss_scale": 1024.0, "ep_chunk": 16, "ord_chunk": 2},
         "data": {"fit_pairs": 1024, "dev_pairs": 256, "heldout_pairs": 1000, "fit_subset": 900,
                  "ordinary": {"source": "wikitext-2-raw-v1 train", "n": 64, "seqlen": 512,
                               "selection": "evenly spaced non-overlapping windows over the tokenized split"},
                  "nll": {"source": "wikitext-2-raw-v1 validation", "seqlen": 512, "max_windows": None}},
         "kl": {"pairs": "answer position of every endpoint", "ordinary": "all positions",
                "approx": "teacher top-64 + residual-mass bucket", "topk": 64, "pooling": "mean over all KL positions"},
         "eligibility": {"teacher_correct_both": True, "min_abs_margin_both": 0.5},
         "p2": {"family_rate": 0.30, "min_families": 3, "min_heldout_eligible": 300,
                "population": "held-out relevant pairs (teacher only)"},
         "p_fp16": {"n_seq": 32, "seqlen": 512, "source": "first 32 ordinary windows", "batch": 4},
         "seeds": list(SEEDS), "seed_controls": ["fit subset (900/1024) and its visiting order", "A3 permutation",
                                                 "accept-subset rotation", "GN probe randomness"],
         "bootstrap": {"B": 10000, "seed": 12345, "ci": "percentile 95%",
                       "cluster": "world_id (pairs); 512-token window (NLL)"},
         "gate": {"R_min": 0.10, "nll_ci_hi_max": math.log(1.02), "acc_ci_lo_min_pp": -1.0, "budget_tol": 0.01},
         "eval_batch": 32, "smoke": bool(smoke)}
    if smoke:
        c["quant"]["calib"] = {"source": "c4 train shard 0", "n": 2, "seqlen": 128, "seed": 0}
        c["z03_reference_eval"].update(seqlen=256, max_windows=2)
        c["solver"].update(proposals=2, K_max=8, mb_pairs=4, mb_ord_windows=2, accept_pairs=8, accept_ord_windows=2,
                           ep_chunk=4, ord_chunk=2)
        c["data"].update(fit_pairs=32, dev_pairs=8, heldout_pairs=24, fit_subset=28)
        c["data"]["ordinary"].update(n=8, seqlen=64)
        c["data"]["nll"].update(seqlen=64, max_windows=4)
        c["p_fp16"].update(n_seq=4, seqlen=64)
        c["eligibility"] = {"teacher_correct_both": False, "min_abs_margin_both": 0.0,
                            "note": "SMOKE ONLY: random-weight model cannot be teacher-eligible"}
        c["p2"]["enforced"] = False
        c["eval_batch"] = 8
    return c


def science_hash(cfg):
    return sha256_json(cfg)


class Log:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *a):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")
        self.f.flush()


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


def spec_sha_on_disk():
    p = os.path.join(ROOT, SPEC_REL)
    return sha256_file(p) if os.path.isfile(p) else None


# ============================================================================ preflight helpers
def ordinary_windows(tok, cfg):
    ids, p = lm.wikitext_tokens(tok, "train")
    n, L = cfg["data"]["ordinary"]["n"], cfg["data"]["ordinary"]["seqlen"]
    stride = ids.numel() // n
    assert stride >= L, "train split too short for ordinary windows"
    return torch.stack([ids[i * stride:i * stride + L] for i in range(n)]), sha256_file(p)


def _cast_tree(x, dt):
    if torch.is_tensor(x) and x.is_floating_point():
        return x.to(dt)
    if isinstance(x, tuple):
        return tuple(_cast_tree(v, dt) for v in x)
    if isinstance(x, list):
        return [_cast_tree(v, dt) for v in x]
    if isinstance(x, dict):
        return {k: _cast_tree(v, dt) for k, v in x.items()}
    return x


def apply_upcast(model, policy, low_dtype):
    """Preregistered P-fp16 remedy: run every module of the offending type in fp32 (all arms + teacher)."""
    if policy in (None, "none"):
        return 0
    suffix = {"upcast_rmsnorm": "RMSNorm", "upcast_attention": "Attention"}[policy]
    n = 0
    for mod in model.modules():
        if type(mod).__name__.endswith(suffix):
            mod.float()
            mod.register_forward_pre_hook(lambda m, a, k: (_cast_tree(a, torch.float32), _cast_tree(k, torch.float32)),
                                          with_kwargs=True)
            mod.register_forward_hook(lambda m, a, o: _cast_tree(o, low_dtype))
            n += 1
    return n


@torch.no_grad()
def hidden_states_finite(model, x, dev, bs):
    first = []
    hooks = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if any(cls.endswith(s) for s in ("RMSNorm", "Attention", "MLP", "DecoderLayer")):
            def mk(nm, c):
                def h(m, i, o):
                    t = o[0] if isinstance(o, (tuple, list)) else o
                    if not first and torch.is_tensor(t) and not bool(torch.isfinite(t).all()):
                        first.append((nm, c))
                return h
            hooks.append(mod.register_forward_hook(mk(name, cls)))
    ok = True
    try:
        for i in range(0, x.shape[0], bs):
            out = model.model(input_ids=x[i:i + bs].to(dev), output_hidden_states=True)
            ok &= all(bool(torch.isfinite(h).all()) for h in out.hidden_states)
    finally:
        for h in hooks:
            h.remove()
    kind = None
    if first:
        c = first[0][1]
        kind = "rmsnorm" if c.endswith("RMSNorm") else "attention" if c.endswith("Attention") else "other:" + c
    return bool(ok), kind, first[:1]


def p_fp16(model, x, dev, bs, low_dtype):
    """P-fp16 on the teacher, decided once before any arm. Returns policy + record."""
    ok, kind, where = hidden_states_finite(model, x, dev, bs)
    rec = {"dtype": str(low_dtype), "all_finite": ok, "offending": where, "policy": "none"}
    if ok:
        rec["passed"] = True
        return rec
    if kind not in ("rmsnorm", "attention"):
        rec.update(passed=False, reason=f"non-finite first produced by {kind}; preregistered policy covers only RMSNorm/attention softmax")
        return rec
    rec["policy"] = "upcast_" + kind
    apply_upcast(model, rec["policy"], low_dtype)
    ok2, kind2, where2 = hidden_states_finite(model, x, dev, bs)
    rec.update(after_policy_all_finite=ok2, after_policy_offending=where2, passed=ok2)
    return rec


@torch.no_grad()
def teacher_cache(model, ds, ord_ids, cfg, dev, log):
    k = cfg["kl"]["topk"]
    la, lb = ds["label_ids"]
    order = sorted(range(len(ds["nodes"])), key=lambda i: len(ds["nodes"][i]["ids"]))
    N = len(ds["nodes"])
    tm = [0.0] * N
    ti = torch.zeros(N, k, dtype=torch.int32)
    tl = torch.zeros(N, k)
    tr = torch.zeros(N)
    bs = cfg["eval_batch"]
    for s in range(0, N, bs):
        ch = order[s:s + bs]
        z = cdq.answer_logits(model, [ds["nodes"][i]["ids"] for i in ch], dev)
        mm = (z[:, la] - z[:, lb]).cpu().tolist()
        a, b, c = cdq.topk_cache(z, k)
        for j, i in enumerate(ch):
            tm[i] = mm[j]
        ti[ch], tl[ch], tr[ch] = a, b, c
    oi = torch.zeros(*ord_ids.shape, k, dtype=torch.int32)
    ol = torch.zeros(*ord_ids.shape, k)
    orr = torch.zeros(*ord_ids.shape)
    for s in range(0, ord_ids.shape[0], 2):
        z = cdq.seq_logits(model, ord_ids[s:s + 2], dev)
        a, b, c = cdq.topk_cache(z.reshape(-1, z.shape[-1]), k)
        oi[s:s + 2] = a.view(-1, ord_ids.shape[1], k)
        ol[s:s + 2] = b.view(-1, ord_ids.shape[1], k)
        orr[s:s + 2] = c.view(-1, ord_ids.shape[1])
    log(f"teacher cache: {N} endpoints, {ord_ids.numel()} ordinary tokens")
    return {"tm": tm, "ttop": (ti, tl, tr), "otop": (oi, ol, orr)}


def eligible(ds, tm, p, cfg):
    e = cfg["eligibility"]
    out = True
    for ni in (p["minus"], p["plus"]):
        n = ds["nodes"][ni]
        m = tm[ni]
        corr = (m > 0) if n["label"] == "A" else (m < 0)
        if e["teacher_correct_both"] and not corr:
            out = False
        if abs(m) < e["min_abs_margin_both"]:
            out = False
    return out


def preflight_p2(ds, tm, cfg):
    c = cfg["p2"]
    rec = {"population": c["population"], "by_split": {}}
    for split in ("fit", "dev", "heldout"):
        per = {}
        for fam in cdq.FAMILIES:
            ps = [p for p in ds["pairs"] if p["split"] == split and p["family"] == fam and p["edit_type"] == "relevant"]
            ne = sum(eligible(ds, tm, p, cfg) for p in ps)
            per[fam] = {"n": len(ps), "eligible": ne, "rate": ne / len(ps) if ps else float("nan")}
        rec["by_split"][split] = per
    h = rec["by_split"]["heldout"]
    fam_ok = [f for f in cdq.FAMILIES if h[f]["rate"] >= c["family_rate"]]
    n_el = sum(h[f]["eligible"] for f in cdq.FAMILIES)
    rec.update(families_ge_rate=fam_ok, n_heldout_eligible=n_el,
               passed=len(fam_ok) >= c["min_families"] and n_el >= c["min_heldout_eligible"])
    return rec


def _z03_w3_record(z):
    for path in (("baselines", "gptq_w3g128"), ("quant", "gptq_w3g128"), ("gptq_w3g128",)):
        r = z
        for k in path:
            r = r.get(k) if isinstance(r, dict) else None
        if isinstance(r, dict):
            return r
    return None


def p3_check(z03_path, a0, model_name, cfg):
    """P3: A0 reproduces the Z03 GPTQ W3 bytes (packed-checkpoint sha256 in the Z03 layout) and outputs
    (FP32 wikitext-2 test ppl, seqlen 2048). Status PASS / MISMATCH / MISSING."""
    rec = {"z03_metrics": z03_path, "a0": a0}
    if not z03_path or not os.path.isfile(z03_path):
        rec.update(status="MISSING", reason="no Z03 metrics JSON supplied/found (Z03 has not produced evidence)")
        return rec
    z = json.load(open(z03_path))
    rec["z03_sha256"] = sha256_file(z03_path)
    zm = z.get("model")
    w3 = _z03_w3_record(z) or {}
    ppl = w3.get("wikitext_ppl")
    sha = w3.get("checkpoint_sha256") or (z.get("bytes_w3") or {}).get("checkpoint_sha256") or z.get("w3_checkpoint_sha256")
    rec.update(z03_model=zm, z03_w3_wikitext_ppl=ppl, z03_w3_checkpoint_sha256=sha)
    if zm != model_name or ppl is None or sha is None:
        rec.update(status="MISSING", reason="Z03 evidence lacks a W3 g128 GPTQ record with wikitext_ppl + checkpoint_sha256 "
                                            f"for model {model_name} (got model={zm}, ppl={ppl}, sha={sha})")
        return rec
    ppl_ok = abs(a0["fp32_wikitext_test_ppl"] - ppl) <= cfg["p3_ppl_rel_tol"] * abs(ppl)
    bytes_ok = a0["w3_checkpoint_sha256"] == sha
    rec.update(ppl_match=ppl_ok, bytes_match=bytes_ok, status="PASS" if ppl_ok and bytes_ok else "MISMATCH")
    return rec


def w3_checkpoint(codes, path):
    from safetensors.torch import save_file
    t = {}
    for name in sorted(codes):
        Q, S, Z = codes[name]
        for k, v in lm.pack_layer(Q, S, Z, 3).items():
            t[f"{name}.{k}"] = v.contiguous()
    save_file(t, path)
    out = {"bytes": os.path.getsize(path), "sha256": sha256_file(path)}
    os.remove(path)
    return out


# ============================================================================ shard
def scratch_dir(d):
    p = "/kaggle/working/l02_tmp" if os.path.isdir("/kaggle/working") else os.path.join(d, "cache")
    os.makedirs(p, exist_ok=True)
    return p


def evaluate(model, ds, tc, codes, ctx, log, tag):
    cfg, dev = ctx["cfg"], ctx["dev"]
    la, lb = ds["label_ids"]
    held = ctx["held_nodes"]
    m, kl = [], []
    t0 = time.time()
    with torch.no_grad():
        bs = cfg["eval_batch"]
        for i in range(0, len(held), bs):
            ch = held[i:i + bs]
            z = cdq.answer_logits(model, [ds["nodes"][e]["ids"] for e in ch], dev)
            k, _ = cdq.bucket_kl(z, tc["ttop"][0][ch].to(z.device), tc["ttop"][1][ch].to(z.device),
                                 tc["ttop"][2][ch].to(z.device))
            m += (z[:, la] - z[:, lb]).cpu().tolist()
            kl += k.cpu().tolist()
    nc = cfg["data"]["nll"]
    _, nll = lm.perplexity(model, ctx["val_ids"], seqlen=nc["seqlen"], device=dev, max_windows=nc["max_windows"],
                           return_nll=True)
    nll_w = nll.view(-1, nc["seqlen"] - 1).mean(1).tolist()
    t_eval = time.time() - t0

    def probe():
        with torch.no_grad():
            a = cdq.answer_logits(model, [ds["nodes"][e]["ids"] for e in held[:4]], dev)
            b = cdq.seq_logits(model, ctx["ord_ids"][:1], dev)[0, -8:]
            return torch.cat([a, b]).cpu()
    t0 = time.time()
    byt = cdq.bytes_audit(model, codes, lm.LINEARS, 3, 128, os.path.join(scratch_dir(ctx["d"]), f"{tag}.safetensors"),
                          probe)
    log(f"[{tag}] eval: mean|m|={np.mean(np.abs(m)):.3f} nll={np.mean(nll_w):.4f} bytes={byt['file_bytes']} "
        f"reload_ok={byt['reload_outputs_identical']}")
    return {"heldout_nodes": held, "heldout_margins": m, "heldout_answer_kl": kl, "nll_windows": nll_w,
            "nll_tokens_per_window": nc["seqlen"] - 1, "bytes": byt,
            "timings_s": {"eval": round(t_eval, 1), "bytes_audit": round(time.time() - t0, 1)}}


def make_plan(ds, tc, cfg, seed, arm, fit_pairs, sub, perm):
    s = cfg["solver"]
    tm = tc["tm"]
    n_sub = len(sub)
    acc_perm = random.Random(seed * 1000 + 3).sample(sub, n_sub)
    n_ord = cfg["data"]["ordinary"]["n"]
    nch = n_ord // s["mb_ord_windows"]
    mode = ARM_DEF[arm]["edges"]

    def edges_for(js):
        eps, edges = [], []
        for j in js:
            p = fit_pairs[j]
            if mode == "true":
                a, b = p["minus"], p["plus"]
            elif mode == "shuffled":
                a, b = p["minus"], fit_pairs[perm[j]]["plus"]
            else:
                a, b = ds["a4"][p["idx"]]
            eps += [a, b]
            edges.append((len(eps) - 2, len(eps) - 1, tm[b] - tm[a]))
        return eps, edges

    def plan(r):
        gj = [sub[(r * s["mb_pairs"] + t) % n_sub] for t in range(s["mb_pairs"])]
        gset, aj, k = set(gj), [], (r * s["accept_pairs"]) % n_sub
        while len(aj) < min(s["accept_pairs"], n_sub - len(gset)):
            c = acc_perm[k % n_sub]
            k += 1
            if c not in gset:
                aj.append(c)
        ge, gd = edges_for(gj)
        ae, ad = edges_for(aj)
        gc, ac = r % nch, (r + nch // 2) % nch
        w = s["mb_ord_windows"]
        return ge, gd, list(range(gc * w, gc * w + w)), ae, ad, list(range(ac * s["accept_ord_windows"],
                                                                            ac * s["accept_ord_windows"] + s["accept_ord_windows"]))
    return plan


def shard(args):
    cfg = make_cfg(args.smoke)
    seed = args.seed
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    assert seed in SEEDS, f"seed must be one of {SEEDS}"
    assert all(a in ARMS for a in arms), arms
    job = "L02_SMOKE" if args.smoke else "L02"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    d = args.out or run_dir(job, f"{stamp}_seed{seed}_{'-'.join(arms)}")
    os.makedirs(os.path.join(d, "raw"), exist_ok=True)
    os.makedirs(os.path.join(d, "cache"), exist_ok=True)
    log = Log(os.path.join(d, "log.txt"))
    lm.set_deterministic(0)
    dev = lm.DEVICE
    low = torch.float16 if dev == "cuda" else torch.float32
    T = {}
    spec_disk = spec_sha_on_disk()
    write_manifest(d, "L02", ["L01 (L0 PASS)", "Z03 (G2 PASS)", "Z04 (G3 PASS)"], cfg,
                   {"mode": "shard", "seed": seed, "arms": arms, "science_config_hash": science_hash(cfg),
                    "spec_sha256_on_disk": spec_disk, "spec_sha256_expected": SPEC_SHA256,
                    "argv": sys.argv, "smoke": args.smoke, "not_evidence": args.smoke})
    status_p = os.path.join(d, "shard_status.json")

    def finish(state, reason=None, extra=None):
        st = {"seed": seed, "arms": arms, "state": state, "reason": reason, "timings_s": T,
              "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        st.update(extra or {})
        jdump(st, status_p)
        log("SHARD", state, reason or "")

    if seed != 17 and not args.smoke:   # preregistered stopping rule: seeds 29/43 only after seed-17 futility check
        fm = os.path.join(args.interim or "", "aggregate_metrics.json")
        fut = json.load(open(fm)).get("futility_seed17_R_A3") if os.path.isfile(fm) else None
        if not fut or fut.get("triggered") is not False:
            return finish("BLOCKED", "stopping rule: seeds 29/43 need --interim <seed-17 aggregate dir> whose futility check "
                                     "ran and did not trigger (got %s)" % (None if not fut else fut.get("triggered")))
        log("interim futility check OK:", fm, fut.get("R"), fut.get("ci"))
    if spec_disk is not None and spec_disk != SPEC_SHA256:
        return finish("BLOCKED", f"spec file hash {spec_disk} != preregistered {SPEC_SHA256}")
    from transformers import AutoTokenizer
    pre_p = os.path.join(d, "preflight.json")
    resume = os.path.isfile(pre_p) and json.load(open(pre_p)).get("status") == "OK" and \
        os.path.isfile(os.path.join(d, "cache", "teacher.pt")) and os.path.isfile(os.path.join(d, "cache", "init.pt"))
    t0 = time.time()
    if resume:
        pre = json.load(open(pre_p))
        mname = pre["model"]
        path = lm.find_dir(mname)
        tok = AutoTokenizer.from_pretrained(path)
        ds = cdq.build_dataset(tok, args.smoke)
        assert cdq.dataset_hashes(ds)["dataset_tokens_sha256"] == pre["dataset"]["dataset_tokens_sha256"], "dataset drift"
        ord_ids, _ = ordinary_windows(tok, cfg)
        tc = torch.load(os.path.join(d, "cache", "teacher.pt"))
        init = torch.load(os.path.join(d, "cache", "init.pt"))
        init_codes = init["codes"]
        log("resumed from cache:", mname)
    else:
        pre = {"status": "RUNNING", "seed": seed, "arms": arms, "smoke": args.smoke, "attempts": []}
        chosen = None
        for mi, mname in enumerate((cfg["model_primary"], cfg["model_fallback"])):
            try:
                path = lm.find_dir(mname)
            except FileNotFoundError:
                pre["attempts"].append({"model": mname, "error": "asset not found"})
                pre["status"] = "BLOCKED"
                jdump(pre, pre_p)
                return finish("BLOCKED", f"model asset {mname} not found" + (" (P2 fallback)" if mi else ""))
            att = {"model": mname, "path": path}
            pre["attempts"].append(att)
            tok = AutoTokenizer.from_pretrained(path)
            ds = cdq.build_dataset(tok, args.smoke)
            man = cdq.dataset_manifest(ds, mname)
            att["dataset"] = {k: man[k] for k in ("dataset_text_sha256", "dataset_tokens_sha256", "generator_source_sha256")}
            att["P1"] = cdq.preflight_p1(ds, tok)
            log(mname, "P1", att["P1"]["passed"], att["P1"])
            if not att["P1"]["passed"]:
                pre["status"] = "BLOCKED"
                jdump(pre, pre_p)
                return finish("BLOCKED", "P1 failed")
            jdump(man, os.path.join(d, "cdq_pair_dataset_manifest.json"))   # frozen before any quantization
            ord_ids, ord_sha = ordinary_windows(tok, cfg)
            teacher, _ = lm.load_model(path, dtype=low)
            pf = cfg["p_fp16"]
            att["P-fp16"] = p_fp16(teacher, ord_ids[:pf["n_seq"], :pf["seqlen"]], dev, pf["batch"], low)
            log(mname, "P-fp16", att["P-fp16"])
            if not att["P-fp16"]["passed"]:
                pre["status"] = "BLOCKED"
                jdump(pre, pre_p)
                return finish("BLOCKED", "P-fp16 failed: " + att["P-fp16"].get("reason", "non-finite after policy"))
            tc = teacher_cache(teacher, ds, ord_ids, cfg, dev, log)
            att["P2"] = preflight_p2(ds, tc["tm"], cfg)
            log(mname, "P2", att["P2"]["passed"], att["P2"]["n_heldout_eligible"], att["P2"]["families_ge_rate"])
            if att["P2"]["passed"] or (args.smoke and not cfg["p2"].get("enforced", True)):
                chosen = mname
                break
            del teacher
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        if chosen is None:
            pre["status"] = "BLOCKED"
            jdump(pre, pre_p)
            return finish("BLOCKED", "P2 failed on primary and fallback model (generator revision needed -> new spec version)")
        nc = cfg["data"]["nll"]
        val_ids, val_p = lm.wikitext_tokens(tok, "validation")
        _, tnll = lm.perplexity(teacher, val_ids, seqlen=nc["seqlen"], device=dev, max_windows=nc["max_windows"],
                                return_nll=True)
        tc["teacher_nll_windows"] = tnll.view(-1, nc["seqlen"] - 1).mean(1).tolist()
        del teacher
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        T["teacher"] = round(time.time() - t0, 1)
        torch.save(tc, os.path.join(d, "cache", "teacher.pt"))
        # ---- GPTQ W3 init with the Z03 harness (fp32), and the Z03-style FP32 reference eval for P3
        t0 = time.time()
        q = cfg["quant"]
        calib, calib_p = lm.c4_calibration(tok, n=q["calib"]["n"], seqlen=q["calib"]["seqlen"], seed=q["calib"]["seed"])
        m32, _ = lm.load_model(path)
        packed, errs = lm.quantize_model(m32, calib, "gptq", q["bits"], q["group"], log=lambda *a: None)
        zr = cfg["z03_reference_eval"]
        test_ids, test_p = lm.wikitext_tokens(tok, "test")
        ppl32 = lm.perplexity(m32, test_ids, seqlen=zr["seqlen"], max_windows=zr["max_windows"])
        del m32, calib
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        init_codes = {k: (Q.to(torch.uint8), S.float(), Z.to(torch.uint8)) for k, (Q, S, Z) in packed.items()}
        ck = w3_checkpoint(init_codes, os.path.join(scratch_dir(d), "a0_w3.safetensors"))
        init = {"codes": init_codes, "info": {"model": mname, "init_codes_sha256": cdq.codes_sha(init_codes),
                                              "w3_checkpoint_sha256": ck["sha256"], "w3_checkpoint_bytes": ck["bytes"],
                                              "fp32_wikitext_test_ppl": ppl32, "n_linears": len(init_codes),
                                              "calib_sha256": sha256_file(calib_p), "test_sha256": sha256_file(test_p)}}
        T["gptq_init"] = round(time.time() - t0, 1)
        log("GPTQ W3 init", init["info"])
        torch.save(init, os.path.join(d, "cache", "init.pt"))
        att = pre["attempts"][-1]
        pre.update(model=chosen, model_path=path, dataset=att["dataset"], P1=att["P1"], P2=att["P2"],
                   P_fp16=att["P-fp16"], a0=init["info"], ordinary_sha256=ord_sha, val_sha256=sha256_file(val_p),
                   teacher_nll_mean=float(np.mean(tc["teacher_nll_windows"])))
        pre["P3"] = p3_check(args.z03_metrics, init["info"], chosen, cfg)
        log("P3", pre["P3"]["status"], pre["P3"].get("reason", ""))
        if pre["P3"]["status"] == "MISMATCH" or (pre["P3"]["status"] == "MISSING" and not args.defer_p3):
            pre["status"] = "BLOCKED"
            jdump(pre, pre_p)
            return finish("BLOCKED", "P3: " + pre["P3"].get("reason", pre["P3"]["status"]))
        if pre["P3"]["status"] == "MISSING":
            pre["P3"]["deferred_to_aggregation"] = True
        pre["status"] = "OK"
        jdump(pre, pre_p)
        # dataset files used by the aggregator (held-out labels; full pair provenance)
        held_pairs = [{k: p[k] for k in ("idx", "pair_id", "world_id", "family", "template_id", "edit_type", "minus", "plus")}
                      | {"label_minus": ds["nodes"][p["minus"]]["label"], "label_plus": ds["nodes"][p["plus"]]["label"]}
                      for p in ds["pairs"] if p["split"] == "heldout"]
        jdump({"heldout_pairs": held_pairs, "teacher_margins": tc["tm"], "teacher_nll_windows": tc["teacher_nll_windows"],
               "eligibility": cfg["eligibility"]}, os.path.join(d, "teacher_and_heldout.json"))
        with open(os.path.join(d, "pairs.jsonl"), "w") as f:
            for p in ds["pairs"]:
                f.write(json.dumps(p | {"x_minus": ds["nodes"][p["minus"]]["text"], "x_plus": ds["nodes"][p["plus"]]["text"],
                                        "label_minus": ds["nodes"][p["minus"]]["label"],
                                        "label_plus": ds["nodes"][p["plus"]]["label"],
                                        "teacher_m_minus": tc["tm"][p["minus"]], "teacher_m_plus": tc["tm"][p["plus"]]}) + "\n")
    # ---- student (fp16) from frozen init codes
    mname = pre["model"]
    path = pre["model_path"] if os.path.isdir(pre.get("model_path", "")) else lm.find_dir(mname)
    model, _ = lm.load_model(path, dtype=low)
    apply_upcast(model, pre["P_fp16"]["policy"], low)
    cdq.set_weights_from_codes(model, init_codes, 128, lm.LINEARS)
    pf = cfg["p_fp16"]
    a0_ok, a0_kind, a0_where = hidden_states_finite(model, ord_ids[:pf["n_seq"], :pf["seqlen"]], dev, pf["batch"])
    if not a0_ok:
        return finish("BLOCKED", f"P-fp16: A0 student hidden states non-finite under policy ({a0_where})")
    val_ids, _ = lm.wikitext_tokens(tok, "validation")
    held = [n["idx"] for n in ds["nodes"] if n["split"] == "heldout"]
    ctx = {"cfg": cfg, "dev": dev, "held_nodes": held, "val_ids": val_ids, "ord_ids": ord_ids, "d": d}
    fit_pairs = [p for p in ds["pairs"] if p["split"] == "fit"]
    sub = cdq.fit_subset(len(fit_pairs), cfg["data"]["fit_subset"], seed)
    tD = [tc["tm"][p["plus"]] - tc["tm"][p["minus"]] for p in fit_pairs]
    plen = [len(ds["nodes"][p["plus"]]["ids"]) for p in fit_pairs]
    perm, perm_info = cdq.shuffle_partners(fit_pairs, sub, tD, plen, seed)
    common = {"seed": seed, "model": mname, "science_config_hash": science_hash(cfg),
              "dataset_tokens_sha256": pre["dataset"]["dataset_tokens_sha256"],
              "init_codes_sha256": init["info"]["init_codes_sha256"], "fp16_policy": pre["P_fp16"]["policy"],
              "smoke": args.smoke}
    for arm in arms:
        rp = os.path.join(d, "raw", f"arm_{arm}.json" if arm == "A0" else f"arm_{arm}_seed{seed}.json")
        if os.path.isfile(rp) and json.load(open(rp)).get("complete"):
            log(f"[{arm}] already complete, skipping")
            continue
        t0 = time.time()
        log(f"[{arm}] start (seed {seed})")
        if arm == "A0":
            res = evaluate(model, ds, tc, init_codes, ctx, log, "A0")
            res.update(common, arm="A0", seed=None, final_codes_sha256=init["info"]["init_codes_sha256"], n_changed_codes=0)
        else:
            codes = {k: (Q.clone(), S, Z) for k, (Q, S, Z) in init_codes.items()}
            counters = {}
            s = cfg["solver"]
            obj = cdq.Objective(model, ds["nodes"], ds["label_ids"], tc["tm"], tc["ttop"], tc["otop"], ord_ids,
                                (cfg["lam"]["K"], cfg["lam"]["A"], ARM_DEF[arm]["lamD"]), dev, s["ep_chunk"],
                                s["ord_chunk"], counters)
            plan = make_plan(ds, tc, cfg, seed, arm, fit_pairs, sub, perm)
            scfg = {"bits": 3, **s}
            trace = cdq.run_solver(model, codes, obj, scfg, plan, seed, lm.LINEARS, 128, log=log)
            t_ref = time.time() - t0
            res = evaluate(model, ds, tc, codes, ctx, log, f"{arm}_s{seed}")
            changed = sum(int((codes[k][0] != init_codes[k][0]).sum()) for k in codes)
            scales_frozen = all(torch.equal(codes[k][1], init_codes[k][1]) and torch.equal(codes[k][2], init_codes[k][2])
                                for k in codes)
            res.update(common, arm=arm, final_codes_sha256=cdq.codes_sha(codes), n_changed_codes=changed,
                       scales_zeros_frozen=scales_frozen, solver_counts=counters, solver_trace=trace,
                       n_accepted=sum(t["accepted"] for t in trace), n_proposals=len(trace),
                       n_moves_accepted=sum(t["n_moves"] for t in trace if t["accepted"]),
                       a3_permutation=perm_info if arm == "A3" else None, fit_subset_sha256=sha256_json(sub))
            res["timings_s"]["refine"] = round(t_ref, 1)
            cdq.set_weights_from_codes(model, init_codes, 128, lm.LINEARS)
        res["complete"] = True
        res["timings_s"]["arm_total"] = round(time.time() - t0, 1)
        jdump(res, rp)
        T[arm] = res["timings_s"]["arm_total"]
        log(f"[{arm}] done in {T[arm]} s")
    finish("COMPLETE", None, {"model": mname, "P3": pre["P3"]["status"]})
    if not args.keep_cache:
        shutil.rmtree(os.path.join(d, "cache"), ignore_errors=True)


# ============================================================================ aggregation
def find_shards(dirs):
    out = []
    for root in dirs:
        for p in glob.glob(os.path.join(root, "**", "shard_status.json"), recursive=True):
            out.append(os.path.dirname(p))
    return sorted(set(out))


def load_shard(sd):
    s = {"dir": sd, "status": json.load(open(os.path.join(sd, "shard_status.json")))}
    pp = os.path.join(sd, "preflight.json")
    s["pre"] = json.load(open(pp)) if os.path.isfile(pp) else None
    th = os.path.join(sd, "teacher_and_heldout.json")
    s["th"] = json.load(open(th)) if os.path.isfile(th) else None
    s["man"] = json.load(open(os.path.join(sd, "job_manifest.json")))
    s["raw"] = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(sd, "raw", "*.json")))]
    s["raw"] = [r for r in s["raw"] if r.get("complete")]
    return s


def per_pair(rec, th, cfg):
    """Per held-out pair quantities for one arm-seed, against the shard's own teacher margins."""
    tm = th["teacher_margins"]
    mq = dict(zip(rec["heldout_nodes"], rec["heldout_margins"]))
    kl = dict(zip(rec["heldout_nodes"], rec["heldout_answer_kl"]))
    out = []
    sgn = lambda x: (x > 0) - (x < 0)
    for p in th["heldout_pairs"]:
        a, b = p["minus"], p["plus"]
        Dq, Dt = mq[b] - mq[a], tm[b] - tm[a]
        corr = lambda m, l: (m > 0) if l == "A" else (m < 0)
        out.append({"delta2": (Dq - Dt) ** 2, "abs_delta": abs(Dq - Dt),
                    "pair_correct": float(corr(mq[a], p["label_minus"]) and corr(mq[b], p["label_plus"])),
                    "dir_ret": float(sgn(Dq) == sgn(Dt) and sgn(Dq) != 0),
                    "sign_ret": float(sgn(mq[a]) == sgn(tm[a]) and sgn(mq[b]) == sgn(tm[b])),
                    "kl": 0.5 * (kl[a] + kl[b])})
    return out


def aggregate(args):
    smoke = args.smoke
    cfg = make_cfg(smoke)
    gc = cfg["gate"]
    job = "L02_SMOKE" if smoke else "L02"
    d = args.out or run_dir(job, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_aggregate")
    os.makedirs(d, exist_ok=True)
    log = Log(os.path.join(d, "log.txt"))
    shard_dirs = find_shards(args.aggregate)
    shards = [load_shard(s) for s in shard_dirs]
    write_manifest(d, "L02", ["L01 (L0 PASS)", "Z03 (G2 PASS)", "Z04 (G3 PASS)"], cfg,
                   {"mode": "aggregate", "shards": shard_dirs, "science_config_hash": science_hash(cfg),
                    "spec_sha256_expected": SPEC_SHA256, "spec_sha256_on_disk": spec_sha_on_disk(),
                    "argv": sys.argv, "smoke": smoke, "not_evidence": smoke})
    log("shards:", shard_dirs)
    crit, M, notes = [], {"shards": {}}, []

    def C(cid, desc, passed, **kw):
        crit.append({"id": cid, "desc": desc, "passed": bool(passed), **kw})
        return bool(passed)

    for s in shards:
        M["shards"][s["dir"]] = {"state": s["status"]["state"], "reason": s["status"].get("reason"),
                                 "seed": s["status"].get("seed"), "arms_complete": [(r["arm"], r.get("seed")) for r in s["raw"]]}
    ok_shards = [s for s in shards if s["pre"] and s["pre"].get("status") == "OK" and s["th"]]
    blocked = [s for s in shards if s["status"]["state"] == "BLOCKED"]
    # ---------------- preflights (from shard records)
    pre0 = ok_shards[0]["pre"] if ok_shards else None
    C("P1", "single-token labels; no world/template/node id shared across splits",
      bool(ok_shards) and all(s["pre"]["P1"]["passed"] for s in ok_shards),
      blocked_shards=[(s["dir"], s["status"].get("reason")) for s in blocked])
    p2_ok = bool(ok_shards) and all(s["pre"]["P2"]["passed"] for s in ok_shards)
    if smoke and ok_shards:
        notes.append("SMOKE: P2 not enforced (random-weight model)")
        p2_ok = True
    C("P2", "teacher eligibility >=30% of relevant pairs in >=3/4 families and >=300 eligible held-out relevant pairs",
      p2_ok, measured=pre0["P2"] if pre0 else None, model=pre0["model"] if pre0 else None)
    C("P-fp16", "all hidden states finite on 32 fixed sequences (teacher, fixed policy for all arms) and A0 finite",
      bool(ok_shards) and all(s["pre"]["P_fp16"]["passed"] for s in ok_shards),
      policy=sorted({s["pre"]["P_fp16"]["policy"] for s in ok_shards}))
    p3s = [s["pre"]["P3"] for s in ok_shards]
    p3 = next((r for r in p3s if r["status"] == "PASS"), None)
    if p3 is None and args.z03_metrics and ok_shards:
        p3 = p3_check(args.z03_metrics, pre0["a0"], pre0["model"], cfg)
        M["P3_at_aggregation"] = p3
    C("P3", "A0 reproduces Z03 GPTQ W3 bytes (checkpoint sha256) and outputs (FP32 wikitext-2 test ppl)",
      p3 is not None and p3["status"] == "PASS", measured=p3 or (p3s[0] if p3s else None))
    # ---------------- validity / consistency
    cons = {}
    for key, get in (("model", lambda s: s["pre"]["model"]),
                     ("dataset_tokens_sha256", lambda s: s["pre"]["dataset"]["dataset_tokens_sha256"]),
                     ("init_codes_sha256", lambda s: s["pre"]["a0"]["init_codes_sha256"]),
                     ("fp16_policy", lambda s: s["pre"]["P_fp16"]["policy"]),
                     ("science_config_hash", lambda s: s["man"].get("science_config_hash"))):
        cons[key] = sorted({str(get(s)) for s in ok_shards})
    ref = sorted(ok_shards, key=lambda s: (s["status"]["seed"], s["dir"]))[0] if ok_shards else None
    elig_sets = []
    for s in ok_shards:
        th = s["th"]
        el = []
        for p in th["heldout_pairs"]:
            if p["edit_type"] != "relevant":
                continue
            good = True
            for ni, lab in ((p["minus"], p["label_minus"]), (p["plus"], p["label_plus"])):
                m = th["teacher_margins"][ni]
                corr = (m > 0) if lab == "A" else (m < 0)
                if cfg["eligibility"]["teacher_correct_both"] and not corr:
                    good = False
                if abs(m) < cfg["eligibility"]["min_abs_margin_both"]:
                    good = False
            if good:
                el.append(p["pair_id"])
        elig_sets.append(tuple(el))
    cons["eligible_sets_distinct"] = len(set(elig_sets))
    if ref is not None:
        tmax = 0.0
        for s in ok_shards:
            tmax = max(tmax, max(abs(a - b) for a, b in zip(s["th"]["teacher_margins"], ref["th"]["teacher_margins"])))
        cons["teacher_margin_max_abs_diff_across_shards"] = tmax
    consistent = bool(ok_shards) and all(len(v) == 1 for k, v in cons.items() if isinstance(v, list)) and \
        cons["eligible_sets_distinct"] == 1
    C("V-consistent", "all shards: same model, dataset hash, GPTQ init codes, fp16 policy, config, eligible set",
      consistent, measured=cons)
    # collect arm records
    recs = {}
    dup = []
    for s in ok_shards:
        for r in s["raw"]:
            key = (r["arm"], r.get("seed"))
            if key in recs:
                dup.append(key)
                continue
            recs[key] = (r, s["th"])
    if dup:
        notes.append(f"duplicate arm-seed records ignored (first kept): {dup}")
    have = sorted(recs, key=str)
    M["arm_seed_records"] = [list(k) for k in have]
    budget = {}
    budget_ok = True
    for sd in SEEDS:
        cs = {a: recs[(a, sd)][0]["solver_counts"] for a in REFINED if (a, sd) in recs}
        if len(cs) < 2:
            continue
        keys = sorted({k for c in cs.values() for k in c})
        b = {}
        for k in keys:
            vals = [c.get(k, 0) for c in cs.values()]
            rel = (max(vals) - min(vals)) / max(1, min(vals))
            b[k] = {"by_arm": {a: c.get(k, 0) for a, c in cs.items()}, "rel_spread": rel}
            if k.endswith("_calls") or k == "bwd_calls":
                budget_ok &= rel <= gc["budget_tol"]
        budget[sd] = b
    C("V-budget", "forward/backward pass counts match across refined arms within +-1% (per seed)", budget_ok and bool(budget),
      measured=budget)
    complete = ("A0", None) in recs and all((a, sd) in recs for a in REFINED for sd in SEEDS)
    C("V-complete", "A0 and A1-A4 x seeds 17/29/43 all present and complete", complete,
      missing=[f"{a}/s{sd}" for a in REFINED for sd in SEEDS if (a, sd) not in recs] + ([] if ("A0", None) in recs else ["A0"]))
    # ---------------- metrics
    pre_ok = all(c["passed"] for c in crit if c["id"] in ("P1", "P2", "P3", "P-fp16", "V-consistent", "V-budget"))
    if ref is None:
        reasons = sorted({str(s["status"].get("reason")) for s in shards}) or ["no shard outputs found"]
        return _finish_gate(d, log, crit, M, notes, "BLOCKED", "no shard passed preflight: " + "; ".join(reasons), smoke)
    th_ref = ref["th"]
    hp = th_ref["heldout_pairs"]
    worlds = sorted({p["world_id"] for p in hp})
    widx = {w: i for i, w in enumerate(worlds)}
    elig = set(elig_sets[ok_shards.index(ref)])
    rel_i = [i for i, p in enumerate(hp) if p["edit_type"] == "relevant" and p["pair_id"] in elig]
    inv_i = [i for i, p in enumerate(hp) if p["edit_type"] == "invariant"]
    M["n_heldout_pairs"], M["n_eligible_relevant"], M["n_worlds"] = len(hp), len(rel_i), len(worlds)
    PP = {k: per_pair(r, th, cfg) for k, (r, th) in recs.items()}

    def prim(arm, seeds):
        """per-cluster (world) primary delta^2 averaged over available seeds; None if no seed."""
        rows = [[PP[(arm, sd)][i]["delta2"] for i in rel_i] for sd in seeds if (arm, sd) in PP]
        return np.mean(np.array(rows), 0) if rows else None

    def acc_cl(arm, seeds):
        rows = []
        for sd in seeds:
            if (arm, sd) not in PP:
                continue
            v = np.zeros(len(worlds))
            c = np.zeros(len(worlds))
            for i, p in enumerate(hp):
                v[widx[p["world_id"]]] += PP[(arm, sd)][i]["pair_correct"]
                c[widx[p["world_id"]]] += 1
            rows.append(v / c)
        return np.mean(np.array(rows), 0) if rows else None

    def nll_w(arm, seeds):
        rows = [recs[(arm, sd)][0]["nll_windows"] for sd in seeds if (arm, sd) in recs]
        return np.mean(np.array(rows), 0) if rows else None

    arm_seeds = {a: ([None] if a == "A0" else list(SEEDS)) for a in ARMS}
    B, bs = cfg["bootstrap"]["B"], cfg["bootstrap"]["seed"]
    # interim futility on seed 17 (preregistered stopping rule)
    fut = None
    if ("A2", 17) in PP and ("A3", 17) in PP:
        fut = cdq.ratio_R(prim("A2", [17]), prim("A3", [17]), B, bs)
        fut["triggered"] = bool(np.isfinite(fut["ci"][1]) and fut["ci"][1] < 0)
        M["futility_seed17_R_A3"] = fut
        C("FUT-17", "seed-17 futility: 95% CI upper bound of R_A3 is not < 0", not fut["triggered"], measured=fut)
    primary = {a: (float(np.mean(prim(a, arm_seeds[a]))) if prim(a, arm_seeds[a]) is not None and len(rel_i) else None)
               for a in ARMS}
    M["primary_mean_delta2_pooled"] = primary
    R = {}
    for ctrl in ("A1", "A3", "A0", "A4"):
        a2, c = prim("A2", list(SEEDS)), prim(ctrl, arm_seeds[ctrl])
        if a2 is not None and c is not None:
            R[ctrl] = cdq.ratio_R(a2, c, B, bs)
            R[ctrl]["per_seed"] = {}
            for sd in SEEDS:
                cs = [None] if ctrl == "A0" else [sd]
                if ("A2", sd) in PP and prim(ctrl, cs) is not None:
                    R[ctrl]["per_seed"][sd] = cdq.ratio_R(prim("A2", [sd]), prim(ctrl, cs), B, bs)
    M["R"] = R
    c1 = all(c in R and R[c]["R"] >= gc["R_min"] and R[c]["ci"][0] > 0 for c in ("A1", "A3"))
    C("C1", "R_A1 >= 10% and R_A3 >= 10%, both 95% cluster-bootstrap CI lower bounds > 0", c1,
      measured={c: R.get(c) and {k: R[c][k] for k in ("R", "ci", "n_clusters")} for c in ("A1", "A3")})
    c2 = all(c in R and all(sd in R[c]["per_seed"] and R[c]["per_seed"][sd]["R"] > 0 for sd in SEEDS) for c in ("A1", "A3"))
    C("C2", "same (positive) sign of R_A1 and R_A3 in each of seeds 17, 29, 43", c2,
      measured={c: {sd: R[c]["per_seed"][sd]["R"] for sd in R[c]["per_seed"]} for c in R if c in ("A1", "A3")})
    na2, na1 = nll_w("A2", SEEDS), nll_w("A1", SEEDS)
    nll = cdq.mean_diff(na2, na1, B, bs) if na2 is not None and na1 is not None else None
    M["nll"] = {"per_arm_mean": {a: (float(np.mean(nll_w(a, arm_seeds[a]))) if nll_w(a, arm_seeds[a]) is not None else None)
                                for a in ARMS},
                "teacher_mean": float(np.mean(th_ref["teacher_nll_windows"])), "A2_minus_A1": nll}
    C("C3", f"wikitext-2 validation NLL(A2)-NLL(A1): 95% CI upper bound <= ln(1.02)={gc['nll_ci_hi_max']:.6f} nats/token",
      nll is not None and nll["ci"][1] <= gc["nll_ci_hi_max"], measured=nll)
    aa2, aa1 = acc_cl("A2", SEEDS), acc_cl("A1", SEEDS)
    acc = cdq.mean_diff(aa2, aa1, B, bs) if aa2 is not None and aa1 is not None else None
    if acc:
        acc = {k: (v * 100 if k == "diff" else [x * 100 for x in v] if k == "ci" else v) for k, v in acc.items()}
        acc["unit"] = "percentage points"
    M["pair_accuracy"] = {"per_arm_pooled": {a: (float(np.mean(acc_cl(a, arm_seeds[a]))) if acc_cl(a, arm_seeds[a]) is not None else None)
                                             for a in ARMS}, "A2_minus_A1": acc}
    C("C4", "held-out pair task accuracy (both endpoints correct): A2-A1 95% CI lower bound >= -1 pp",
      acc is not None and acc["ci"][0] >= gc["acc_ci_lo_min_pp"], measured=acc)
    # bytes
    byt = {f"{k[0]}/s{k[1]}": r["bytes"] for k, (r, _) in recs.items()}
    ref_b = next(iter(byt.values()), None)
    same = ref_b is not None and all(b["file_bytes"] == ref_b["file_bytes"] and b["component_bytes"] == ref_b["component_bytes"]
                                     and all(b["component_sha256"][k] == ref_b["component_sha256"][k] for k in ("scales", "zeros", "shape"))
                                     for b in byt.values())
    reload_ok = bool(byt) and all(b["reload_codes_equal"] and b["reload_weights_bit_equal"] and b["reload_outputs_identical"]
                                  for b in byt.values())
    frozen = all(r.get("scales_zeros_frozen", True) for r, _ in recs.values())
    jdump(byt, os.path.join(d, "byte_report.json"))
    C("C5", "serialized bytes of A0-A4 identical (sizes, per-component bytes, frozen scales/zeros); reload outputs match pre-save",
      same and reload_ok and frozen and complete, measured={"file_bytes": sorted({b["file_bytes"] for b in byt.values()}),
                                                            "identical": same, "reload_ok": reload_ok, "scales_zeros_frozen": frozen})
    # ---------------- secondary (not gate)
    sec = {"per_arm": {}, "per_family": {}, "per_seed_primary": {}}
    for a in ARMS:
        ks = [k for k in PP if k[0] == a]
        if not ks:
            continue
        g = lambda f, idx: float(np.mean([PP[k][i][f] for k in ks for i in idx])) if idx else None
        sec["per_arm"][a] = {"contrast_direction_retention_eligible": g("dir_ret", rel_i),
                             "pair_sign_retention_eligible": g("sign_ret", rel_i),
                             "answer_kl_heldout_all_pairs": g("kl", list(range(len(hp)))),
                             "invariant_mean_delta2": g("delta2", inv_i), "invariant_mean_abs_drift": g("abs_delta", inv_i),
                             "all_relevant_mean_delta2": g("delta2", [i for i, p in enumerate(hp) if p["edit_type"] == "relevant"]),
                             "n_changed_codes": [recs[k][0].get("n_changed_codes") for k in ks],
                             "accepted_proposals": [recs[k][0].get("n_accepted") for k in ks]}
        sec["per_seed_primary"][a] = {str(k[1]): float(np.mean([PP[k][i]["delta2"] for i in rel_i])) if rel_i else None for k in ks}
    for fam in cdq.FAMILIES:
        fi = [j for j, i in enumerate(rel_i) if hp[i]["family"] == fam]
        sec["per_family"][fam] = {"n_eligible": len(fi)}
        a2 = prim("A2", list(SEEDS))
        for ctrl in ("A1", "A3", "A4"):
            c = prim(ctrl, list(SEEDS))
            if a2 is not None and c is not None and fi:
                sec["per_family"][fam][f"R_{ctrl}"] = cdq.ratio_R(a2[fi], c[fi], B, bs)
    if "A4" in R:
        sec["A4_vs_A2"] = {"R_A4": R["A4"]["R"], "ci": R["A4"]["ci"],
                           "flag_novelty_threat": bool(primary.get("A4") is not None and primary.get("A2") is not None
                                                       and primary["A4"] <= primary["A2"]),
                           "rule": "flag if A4 >= A2, i.e. mean delta^2(A4) <= mean delta^2(A2)"}
    M["secondary"] = sec
    # per-cluster csv
    with open(os.path.join(d, "per_cluster_primary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        cols = [f"{a}_s{sd}" for a in ARMS for sd in arm_seeds[a] if (a, sd) in PP]
        w.writerow(["world_id", "pair_id", "family"] + cols)
        for i in rel_i:
            w.writerow([hp[i]["world_id"], hp[i]["pair_id"], hp[i]["family"]] +
                       [PP[(c.split("_s")[0], None if c.endswith("None") else int(c.split("_s")[1]))][i]["delta2"] for c in cols])
    # ---------------- decision
    if not pre_ok:
        status, why = "BLOCKED", "preflight/validity unmet: " + ", ".join(c["id"] for c in crit if not c["passed"] and
                                                                         c["id"] in ("P1", "P2", "P3", "P-fp16", "V-consistent", "V-budget"))
    elif fut and fut["triggered"]:
        status, why = "FAIL", "preregistered seed-17 futility stop: R_A3 95% CI upper bound < 0"
    elif not complete:
        status, why = "BLOCKED", "INCOMPLETE (interim): futility not triggered -> run remaining seeds/arms, then decide once"
    else:
        status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
        why = "all preregistered criteria hold" if status == "PASS" else "unmet: " + ", ".join(c["id"] for c in crit if not c["passed"])
    if smoke:
        notes.append("SMOKE RUN: tiny random-weight model, shrunken sizes, eligibility override; NOT EVIDENCE")
    return _finish_gate(d, log, crit, M, notes, status, why, smoke)


def _finish_gate(d, log, crit, M, notes, status, why, smoke):
    M["notes"] = notes
    jdump(M, os.path.join(d, "aggregate_metrics.json"))
    g = write_gate(d, "L02", "L-CDQ-1 — CDQ matched-pair vs shuffled-pair falsification", status, crit, M,
                   f"{why}. Gate computed only from recorded shard measurements (paired cluster bootstrap, 10k resamples, "
                   f"seed 12345; intersection-union over C1-C5). Preflight failures are BLOCKED, never FAIL. "
                   f"Spec L01-SPEC-1.0 sha256 {SPEC_SHA256}." + (" SMOKE — NOT EVIDENCE." if smoke else ""),
                   ["aggregate_metrics.json", "per_cluster_primary.csv", "byte_report.json", "job_manifest.json"])
    g["preregistration_sha256"] = SPEC_SHA256
    jdump(g, os.path.join(d, "gate_evidence.json"))
    fmt = lambda x: "n/a" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))
    lines = [f"# L02 gate L-CDQ-1 — {status}", "", f"{why}.", ""]
    if smoke:
        lines += ["**SMOKE RUN — code-path test only, NOT EVIDENCE.**", ""]
    lines += ["| id | passed | criterion |", "|---|---|---|"]
    lines += [f"| {c['id']} | {'PASS' if c['passed'] else 'FAIL'} | {c['desc']} |" for c in crit]
    R = M.get("R", {})
    lines += ["", "## Key numbers", ""]
    for c in ("A1", "A3", "A0", "A4"):
        if c in R:
            lines.append(f"- R_{c} = {fmt(R[c]['R'])}  95% CI [{fmt(R[c]['ci'][0])}, {fmt(R[c]['ci'][1])}]  "
                         f"(clusters {R[c]['n_clusters']}); per seed: " +
                         ", ".join(f"{sd}: {fmt(v['R'])}" for sd, v in R[c]["per_seed"].items()))
    if M.get("nll"):
        lines.append(f"- NLL(A2)-NLL(A1): {fmt((M['nll']['A2_minus_A1'] or {}).get('diff'))} CI {(M['nll']['A2_minus_A1'] or {}).get('ci')}")
    if M.get("pair_accuracy"):
        lines.append(f"- pair accuracy A2-A1 (pp): {fmt((M['pair_accuracy']['A2_minus_A1'] or {}).get('diff'))} "
                     f"CI {(M['pair_accuracy']['A2_minus_A1'] or {}).get('ci')}")
    if M.get("futility_seed17_R_A3"):
        f = M["futility_seed17_R_A3"]
        lines.append(f"- seed-17 futility R_A3 = {fmt(f['R'])} CI {f['ci']} triggered={f['triggered']}")
    lines += ["", "Notes: " + "; ".join(notes) if notes else ""]
    open(os.path.join(d, "L02_GATE.md"), "w").write("\n".join(lines) + "\n")
    rep = ["# L02 report", "", f"Status: **{status}** — {why}", "",
           "Secondary results (not part of the gate):", "", "```json", json.dumps(M.get("secondary", {}), indent=1, default=str)[:20000], "```",
           "", "Primary mean delta^2 (pooled): " + json.dumps(M.get("primary_mean_delta2_pooled"), default=str),
           "", "Shards: " + json.dumps(M.get("shards"), default=str)]
    open(os.path.join(d, "report.md"), "w").write("\n".join(rep) + "\n")
    log("GATE", status, why, "->", d)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--arms", default="A0,A1,A2,A3,A4")
    ap.add_argument("--out", default=None, help="shard/aggregate output dir (re-use a shard dir to resume)")
    ap.add_argument("--z03-metrics", default=None, help="Z03 baseline JSON with a gptq_w3g128 record (wikitext_ppl, checkpoint_sha256)")
    ap.add_argument("--defer-p3", action="store_true", help="run arms although Z03 evidence is missing; P3 must then pass at aggregation")
    ap.add_argument("--aggregate", nargs="+", default=None, help="shard dirs (or parents) to aggregate")
    ap.add_argument("--interim", default=None, help="seed-17 aggregate dir (required for seeds 29/43: futility not triggered)")
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU code-path test; outputs under runs/L02_SMOKE; never evidence")
    args = ap.parse_args()
    if args.aggregate:
        aggregate(args)
    else:
        if args.seed is None:
            ap.error("--seed is required in shard mode")
        shard(args)


if __name__ == "__main__":
    main()
