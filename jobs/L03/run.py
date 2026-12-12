"""W2-05 L03 — AKV causal K/V interaction test (gate L-AKV-1). Runs on Kaggle T4 (fp16).

Preregistered spec (frozen): runs/L01/20261212T142331Z/legacy_reproduction_specs.md, "### L03" + common rules,
L01-SPEC-1.0 (sha256 checked against the L01 gate before anything runs).

Two modes
- shard (default): one context length (2048|8192), one seed, a list of arms, one shard of the windows. Writes raw
  per-sequence records, causality audit, preflights (P-fp16, P1, P2), physical byte report, timings, log.
  `--shard-index 0,1` spawns one child per index, each on its own GPU (T4 x2).
- --aggregate: reads shard dirs, applies prerequisites/preflights/audit (BLOCKED), the stopping rule, the
  strongest-control rule and the PASS criteria with paired cluster bootstrap CIs; writes job_manifest.json,
  gate_evidence.json, report.md, per_cluster_metrics.csv.

--smoke shrinks sizes (prefix 320/448, suffix 64, 3+2 windows) for a CPU code-path test only; never evidence.
"""
import argparse, csv, glob, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np
import torch
from qv02 import lm, akv
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file, sha256_json, git_commit, env_info

JOB = "L03"
GATE = "L-AKV-1"
MODEL = "Qwen__Qwen2.5-0.5B"
SPEC_PATH = os.path.join(ROOT, "runs", "L01", "20261212T142331Z", "legacy_reproduction_specs.md")
SPEC_SHA = "52464ee48792dcd7c9ecd0ad79008098ebf3df88daa93186c22a06e1976e3d06"
DEF_L01 = os.path.join(ROOT, "runs", "L01", "20261212T142331Z", "gate_evidence.json")
DEF_Z04 = os.path.join(ROOT, "runs", "Z04", "20261212T143800Z", "gate_evidence.json")

# Frozen preregistered values (L01-SPEC-1.0 §L03). Do not edit: a change needs L01-SPEC-1.1 with a written reason.
FROZEN = {
    "spec": "L01-SPEC-1.0 §L03", "gate": GATE, "model": "Qwen/Qwen2.5-0.5B (base), fp16 frozen weights",
    "codec": {"bits": 2, "K": "per-channel asymmetric over sealed blocks, post-RoPE", "B": akv.B_BLOCK,
              "V": "per-token asymmetric, groups of G features", "G": akv.G_V, "scale_zero_dtype": "fp16",
              "residual_R": akv.R_RESID, "layers": "all"},
    "anchors_m": akv.M_ANCHORS, "budget_per_block_per_kv_head": "2*B*d_v (=4096 at d_v=64)",
    "arms": {"C1": "RTN K,V", "C2": "separate output-aware: K for anchor logit error, V to P'V; 50/50",
             "C3": "direct joint output: K then V coordinate moves vs Y with exact softmax recompute; 50/50",
             "M": "coupled causal AKV: K=RTN, V coordinate descent to Y (2 sweeps)",
             "O": "oracle diagnostic: M with the 256 in-domain suffix queries as anchors (NON-CAUSAL, excluded)"},
    "data": {"in_domain": "wikitext-2-raw-v1 train, articles concatenated in order ('\\n\\n' join), non-overlapping windows, seed 17",
             "contexts": {"2048": 48, "8192": 24}, "suffix": 256,
             "query_shift": "same prefixes; suffix = first 256 tokens of the first 72 C4-en validation shard-0 docs with >=256 tokens"},
    "primary": "per-sequence mean next-token KL(fp16 full cache || compressed) over 256 in-domain suffix positions; 2k+8k pooled; cluster = sequence",
    "strongest_control": "lowest pooled mean primary among C1,C2,C3", "R": "1 - KL(M)/KL(strongest control)",
    "pass": {"R_min": 0.05, "R_ci_lower_gt": 0.0, "R_2k_gt": 0.0, "R_8k_gt": 0.0, "attn_relmse_M_lt_S": True,
             "bytes_equal_C1": True, "audit_violations": 0, "encoder_flops_ratio_8k_max": 0.25},
    "seeds": {"main": 17, "extra": [29, 43], "extra_subset": "first 16 windows of the 2k set"},
    "bootstrap": {"n": 10000, "seed": 12345, "ci": "percentile 95%"},
    "preflights": {"P1_tol_max_abs_logit": 1e-2, "P2": "byte formula == serialized dump", "P_fp16_n_sequences": 32},
    "stopping": "2k first; R_2k CI upper < 0 -> stop FAIL; else run 8k and decide once",
}
FULL = {"prefix": {2048: 2048, 8192: 8192}, "n_windows": {2048: 48, 8192: 24}, "suffix": 256, "subset": 16,
        "pfp16_n": 32, "shift_docs": 72, "batch": {2048: 8, 8192: 4}}
SMOKE = {"prefix": {2048: 320, 8192: 448}, "n_windows": {2048: 3, 8192: 2}, "suffix": 64, "subset": 2,
         "pfp16_n": 2, "shift_docs": 5, "batch": {2048: 2, 8192: 2}}
SEED_MAIN, SEEDS_EXTRA = 17, (29, 43)


class Tee:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *a):
        msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def _load(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------------------------- prerequisites
def check_prereqs(a):
    """Release prerequisites (V0.2 matrix): L01 PASS (with this spec's hash), Z03 G2 PASS, Z04 G3 PASS with AKV
    KEEP/REVISE; plus the spec file hash. Returns (ok, details)."""
    det, reasons = {}, []
    sha = sha256_file(SPEC_PATH) if os.path.isfile(SPEC_PATH) else None
    det["spec_sha256"] = sha
    if sha != SPEC_SHA:
        reasons.append(f"spec file hash {sha} != preregistered {SPEC_SHA}")
    g = _load(a.l01_gate) if a.l01_gate else None
    det["L01"] = {"path": a.l01_gate, "status": g and g.get("status"), "spec_sha": g and g.get("preregistration_spec_sha256")}
    if not g or g.get("status") != "PASS" or g.get("preregistration_spec_sha256") != SPEC_SHA:
        reasons.append("L01 L0 gate not PASS for this spec hash")
    g = _load(a.z04_gate) if a.z04_gate else None
    akv_dec = ((g or {}).get("measured") or {}).get("decisions", {}).get("AKV")
    det["Z04"] = {"path": a.z04_gate, "status": g and g.get("status"), "AKV_decision": akv_dec}
    if not g or g.get("status") != "PASS" or not akv_dec or not str(akv_dec).upper().startswith(("KEEP", "REVISE")):
        reasons.append("Z04 G3 not PASS with AKV KEEP/REVISE")
    g = _load(a.z03_gate) if a.z03_gate else None
    det["Z03"] = {"path": a.z03_gate, "status": g and g.get("status"), "gate": g and g.get("gate"),
                  "sha256": sha256_file(a.z03_gate) if g else None}
    if not g:
        reasons.append("Z03 G2 gate evidence absent (pass --z03-gate PATH)")
    elif g.get("status") != "PASS" or g.get("job_id") != "Z03":
        reasons.append(f"Z03 G2 status {g.get('status')} (PASS required)")
    det["reasons"] = reasons
    return not reasons, det


# ---------------------------------------------------------------------------------------------- data
def draw_windows(n_tokens, sz, seed=17):
    """Non-overlapping windows (prefix+suffix) drawn with `seed`: the 2k set first, then the 8k set; every window
    is disjoint from every other window of both sets (rejection sampling on uniform starts)."""
    rng = np.random.default_rng(seed)
    taken, out = [], {}
    for ctx in (2048, 8192):
        Lw = sz["prefix"][ctx] + sz["suffix"]
        lst, tries = [], 0
        while len(lst) < sz["n_windows"][ctx]:
            tries += 1
            if tries > 1_000_000:
                raise RuntimeError("cannot place non-overlapping windows")
            st = int(rng.integers(0, n_tokens - Lw + 1))
            if all(st + Lw <= a or st >= b for a, b in taken):
                taken.append((st, st + Lw))
                lst.append(st)
        out[ctx] = lst
    return out


def shift_doc_index(ctx, k, sz):
    return k if ctx == 2048 else sz["n_windows"][2048] + k


def load_data(tok, sz, log):
    wt, wt_p = lm.wikitext_tokens(tok, split="train")
    windows = draw_windows(wt.numel(), sz)
    docs, c4_p = lm._c4_docs("c4-validation.00000-of-00008.json")
    shift, used = [], 0
    for d in docs:
        used += 1
        ids = tok(d).input_ids
        if len(ids) >= sz["suffix"]:
            shift.append(torch.tensor(ids[:sz["suffix"]]))
            if len(shift) == sz["shift_docs"]:
                break
    if len(shift) < sz["shift_docs"]:
        raise RuntimeError("not enough C4 validation docs with >= suffix tokens")
    info = {"wikitext_train_path": wt_p, "wikitext_train_sha256": sha256_file(wt_p), "n_wikitext_train_tokens": int(wt.numel()),
            "wikitext_tokens_sha256": __import__("hashlib").sha256(wt.numpy().tobytes()).hexdigest(),
            "c4_val_path": c4_p, "c4_val_sha256": sha256_file(c4_p), "c4_docs_scanned": used,
            "windows": {str(k): v for k, v in windows.items()}}
    log("data", {k: v for k, v in info.items() if k != "windows"})
    return wt, windows, shift, info


# ---------------------------------------------------------------------------------------------- shard
def parse_arms(s, seed):
    if not s:
        return ["C1", "C2", "C3", "M", "O"] if seed == SEED_MAIN else ["C1", "C2", "C3", "M"]
    arms = [x.strip() for x in s.split(",") if x.strip()]
    assert all(x in akv.ARMS for x in arms), arms
    return arms


def shard_windows(a, sz):
    ctx = a.context_length
    if a.seed == SEED_MAIN:
        idx = list(range(sz["n_windows"][ctx]))
    else:
        assert ctx == 2048, "seeds 29/43 are re-run only on the fixed 16-sequence subset at 2k"
        idx = list(range(sz["subset"]))
    return idx[a.shard_index::a.num_shards]


def block_and_exit(base, d, log, reasons, det):
    st = {"status": "BLOCKED", "reasons": reasons, "details": det}
    json.dump(st, open(os.path.join(d, "shard_status.json"), "w"), indent=1, default=str)
    write_gate(base, JOB, GATE, "BLOCKED",
               [{"id": "PREREQ", "desc": "release prerequisites / preflights", "passed": False}],
               {"reasons": reasons, "details": det}, "BLOCKED before evaluation: " + "; ".join(reasons))
    log("BLOCKED", reasons)
    return 0


def shard_main(a):
    sz = SMOKE if a.smoke else FULL
    ctx, seed = a.context_length, a.seed
    assert ctx in (2048, 8192) and seed in (SEED_MAIN, *SEEDS_EXTRA)
    arms = parse_arms(a.arms, seed)
    wins = shard_windows(a, sz)
    job = "L03_SMOKE" if a.smoke else JOB
    base = a.out or run_dir(job, a.stamp)
    os.makedirs(base, exist_ok=True)
    d = os.path.join(base, f"shard_ctx{ctx}_seed{seed}_{'-'.join(arms)}_{a.shard_index}of{a.num_shards}")
    os.makedirs(d, exist_ok=True)
    log = Tee(os.path.join(d, "log.txt"))
    P, Ns = sz["prefix"][ctx], sz["suffix"]
    log("L03 shard", {"ctx": ctx, "P": P, "seed": seed, "arms": arms, "windows": wins, "smoke": a.smoke})
    ok, det = check_prereqs(a)
    cfg = {"frozen": FROZEN, "sizes": {k: (v if not isinstance(v, dict) else {str(i): j for i, j in v.items()}) for k, v in sz.items()},
           "smoke": a.smoke, "context_length": ctx, "prefix_tokens": P, "suffix_tokens": Ns, "seed": seed, "arms": arms,
           "shard_index": a.shard_index, "num_shards": a.num_shards, "windows": wins, "batch": a.batch or sz["batch"][ctx]}
    man = {"job_id": JOB, "kind": "shard", "config": cfg, "config_hash": sha256_json(cfg), "prereqs": det,
           "source_commit": git_commit(), "environment": env_info(), "argv": sys.argv,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(man, open(os.path.join(d, "shard_manifest.json"), "w"), indent=1, default=str)
    if not ok and not a.smoke:
        return block_and_exit(base, d, log, det["reasons"], det)
    if not ok:
        log("SMOKE: prerequisites not met (recorded, not enforced):", det["reasons"])
    if torch.cuda.is_available():
        dev, dtype = "cuda", torch.float16
    elif a.smoke:
        dev, dtype = "cpu", torch.float32
    else:
        return block_and_exit(base, d, log, ["no CUDA GPU: the spec requires fp16 on T4"], det)
    lm.set_deterministic(0)
    T = {}
    t0 = time.time()
    path = lm.find_dir(MODEL)
    model_files = {f: sha256_file(os.path.join(path, f)) for f in sorted(os.listdir(path)) if os.path.isfile(os.path.join(path, f))}
    model, tok = akv.load_model_sdpa(path, dtype, dev)
    cfgm = model.config
    L, Hq, Hkv = cfgm.num_hidden_layers, cfgm.num_attention_heads, cfgm.num_key_value_heads
    hd = getattr(cfgm, "head_dim", None) or cfgm.hidden_size // Hq
    W32 = model.lm_head.weight.detach().float()
    wt, windows, shift, dinfo = load_data(tok, sz, log)
    man.update({"model_path": path, "model_file_sha256": model_files, "data": dinfo, "device": dev, "dtype": str(dtype),
                "model_dims": {"L": L, "Hq": Hq, "Hkv": Hkv, "head_dim": hd},
                "model_config": {k: getattr(cfgm, k, None) for k in ("num_hidden_layers", "hidden_size", "num_attention_heads",
                                                                      "num_key_value_heads", "intermediate_size", "head_dim")}})
    json.dump(man, open(os.path.join(d, "shard_manifest.json"), "w"), indent=1, default=str)
    T["setup"] = round(time.time() - t0, 2)

    def seq_ids(c, k):
        st = windows[c][k]
        return wt[st: st + sz["prefix"][c] + Ns].to(dev)

    # ---------------- P-fp16 (one fixed policy for all arms, decided before any arm runs)
    t0 = time.time()
    pf_seqs = [seq_ids(2048, k) for k in range(sz["pfp16_n"])]
    pf = akv.check_finite(model, pf_seqs)
    policy = "none"
    if pf["n_nonfinite_sequences"]:
        cls = (pf["first_nonfinite_module"] or ("", ""))[1]
        if cls.endswith("RMSNorm"):
            akv.set_rmsnorm_fp32(model)
            policy = "rmsnorm_fp32"
        elif cls.endswith("Attention"):
            akv.CAP.upcast_attn = True
            policy = "attention_fp32"
        else:
            policy = "unrecoverable"
        if policy != "unrecoverable":
            pf["after_policy"] = akv.check_finite(model, pf_seqs)
            if pf["after_policy"]["n_nonfinite_sequences"]:
                policy = "unrecoverable"
    pf["policy"] = policy
    pf["passed"] = policy != "unrecoverable"
    del pf_seqs
    T["preflight_fp16"] = round(time.time() - t0, 2)
    log("P-fp16", pf)
    pre = {"P-fp16": pf, "P1": [], "P2": {}}
    if not pf["passed"]:
        json.dump(pre, open(os.path.join(d, "preflight.json"), "w"), indent=1, default=str)
        return block_and_exit(base, d, log, ["P-fp16: non-finite hidden states not fixable by the RMSNorm/softmax upcast policy"], det)

    bytes_formula = akv.persistent_bytes(P, L, Hkv, hd)
    rec_f = open(os.path.join(d, "records.jsonl"), "a")
    aud_f = open(os.path.join(d, "causality_audit.jsonl"), "a")
    timings = {"setup": T, "batches": []}
    audit = akv.CausalAudit()
    bs = a.batch or sz["batch"][ctx]
    sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
    p2_done = set()
    for bi in range(0, len(wins), bs):
        batch = wins[bi:bi + bs]
        tb = {"windows": batch, "arms": {}}
        t0 = time.time()
        refs = []
        for k in batch:
            ids = seq_ids(ctx, k)
            pre_ids, sin = ids[:P], ids[P:]
            ssh = shift[shift_doc_index(ctx, k, sz)].to(dev)
            h_full = akv.forward_full(model, ids)
            lg_full = akv.logits32(W32, h_full[P:])
            del h_full
            Q, K, V, mcache = akv.prefill_capture(model, pre_ids)
            p1b = all(torch.equal(akv.cache_layer_kv(mcache, li)[0][0], K[li]) and
                      torch.equal(akv.cache_layer_kv(mcache, li)[1][0], V[li]) for li in range(L))
            r_in = akv.run_suffix(model, K, V, sin, capture=True, layer_out=True)
            lg_in = akv.logits32(W32, r_in["hidden"])
            r_own = akv.run_suffix(model, K, V, sin, cache=mcache)  # model's own cache object
            lg_own = akv.logits32(W32, r_own["hidden"])
            del mcache, r_own
            p1 = float((lg_in - lg_full).abs().max())
            p1c = float((lg_in - lg_own).abs().max())
            del lg_full, lg_own
            r_sh = akv.run_suffix(model, K, V, ssh, capture=True, layer_out=True)
            lg_sh = akv.logits32(W32, r_sh["hidden"])
            ref = {"k": k, "cluster": f"{ctx}_{k:03d}", "key": (ctx, k), "sin": sin, "ssh": ssh, "Q": Q, "K": K, "V": V,
                   "lg_in": lg_in, "lg_sh": lg_sh, "in": r_in, "sh": r_sh,
                   "y_in": akv.attn_outputs(r_in["q"], K, V, r_in["k"], r_in["v"]),
                   "y_sh": akv.attn_outputs(r_sh["q"], K, V, r_sh["k"], r_sh["v"]),
                   "nll_ref_in": float(akv.nll_next(lg_in, sin).mean()), "nll_ref_sh": float(akv.nll_next(lg_sh, ssh).mean())}
            pre["P1"].append({"cluster": ref["cluster"], "max_abs_logit_diff_vs_full_forward": p1,
                              "max_abs_logit_diff_vs_model_own_cache": p1c, "captured_kv_equal_model_cache": p1b,
                              "passed": p1 <= FROZEN["preflights"]["P1_tol_max_abs_logit"] and p1b})
            refs.append(ref)
        sync()
        tb["reference_s"] = round(time.time() - t0, 2)
        log(f"batch {bi // bs}: refs done {tb['reference_s']}s; P1 max", max(x["max_abs_logit_diff_vs_full_forward"] for x in pre["P1"]))
        Qp = torch.stack([r["Q"] for r in refs])
        Kp = torch.stack([r["K"] for r in refs])
        Vp = torch.stack([r["V"] for r in refs])
        keys = [r["key"] for r in refs]
        for arm in arms:
            sync()
            base_mem = torch.cuda.memory_allocated() if dev == "cuda" else 0
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            Qor = torch.stack([r["in"]["q"] for r in refs]) if arm == "O" else None
            n_aud = len(audit.records)
            try:
                Kh, Vh, codes, st = akv.encode(arm, Qp, Kp, Vp, seed, keys, audit, Qor=Qor, first_suffix=P,
                                               log=log if a.smoke else None)
            except akv.CausalityViolation as e:
                for r in audit.records[n_aud:]:
                    aud_f.write(json.dumps(r, default=str) + "\n")
                aud_f.close()
                return block_and_exit(base, d, log, [f"causality audit violation: {e}"], det)
            sync()
            enc_s = time.time() - t0
            peak = (torch.cuda.max_memory_allocated() - base_mem) if dev == "cuda" else None
            for r in audit.records[n_aud:]:
                r.update({"seed": seed})
                aud_f.write(json.dumps(r, default=str) + "\n")
            aud_f.flush()
            t1 = time.time()
            kls = []
            for si, r in enumerate(refs):
                m = {"cluster": r["cluster"], "ctx": ctx, "window": r["k"], "seed": seed, "arm": arm, "P": P, "Ns": Ns,
                     "encode_seconds_per_seq": enc_s / len(refs), "encode_peak_workspace_bytes": peak,
                     "evals_per_block_head": sorted(set(st["evals_per_block_head"])) if st["evals_per_block_head"] else [0],
                     "budget_per_block_head": st["budget_per_block_head"], "n_sealed": st["n_sealed"],
                     "persistent_bytes_formula": bytes_formula["total"],
                     "nll_ref_in": r["nll_ref_in"], "nll_ref_shift": r["nll_ref_sh"]}
                if st["anchor_rel_err_rtn"]:
                    m["anchor_rel_err_rtn"] = float(np.mean([x[si] for x in st["anchor_rel_err_rtn"]]))
                    m["anchor_rel_err_final"] = float(np.mean([x[si] for x in st["anchor_rel_err_final"]]))
                for tag, sfx, lgr, rr, yref in (("in", r["sin"], r["lg_in"], r["in"], r["y_in"]),
                                                ("shift", r["ssh"], r["lg_sh"], r["sh"], r["y_sh"])):
                    out = akv.run_suffix(model, Kh[si], Vh[si], sfx, layer_out=True)
                    lg = akv.logits32(W32, out["hidden"])
                    m[f"kl_{tag}"] = float(akv.kl_pos(lgr, lg).mean())
                    m[f"nll_{tag}"] = float(akv.nll_next(lg, sfx).mean())
                    y = akv.attn_outputs(rr["q"], Kh[si], Vh[si], rr["k"], rr["v"])
                    al = akv.rel_mse_per_layer(y, yref)
                    lo_ = akv.rel_mse_per_layer(out["layer_out"], rr["layer_out"])
                    m[f"attn_relmse_{tag}"] = float(np.mean(al))
                    m[f"attn_relmse_{tag}_per_layer"] = al
                    m[f"layer_out_relmse_{tag}"] = float(np.mean(lo_))
                    m[f"layer_out_relmse_{tag}_per_layer"] = lo_
                    del out, lg, y
                if arm not in p2_done:  # P2: serialized dump of the first sequence of the shard, per arm
                    p2_done.add(arm)
                    one = {kk: v[si] for kk, v in codes.items()}
                    tens = akv.serialize_cache(one, P, hd)
                    from safetensors.torch import save_file, load_file
                    fp = os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else d, f"_p2_{arm}.safetensors")
                    save_file(tens, fp)
                    fsize = os.path.getsize(fp)
                    tbytes = sum(x.numel() * x.element_size() for x in tens.values())
                    K2, V2 = akv.deserialize_cache(load_file(fp), L, Hkv, P, hd)
                    exact = bool(torch.equal(K2, Kh[si].half().cpu()) and torch.equal(V2, Vh[si].half().cpu()))
                    comp = {}
                    for name, x in tens.items():
                        c = name.split(".", 1)[1]
                        comp[c] = comp.get(c, 0) + x.numel() * x.element_size()
                    pre["P2"][arm] = {"cluster": r["cluster"], "tensor_bytes": tbytes, "file_bytes": fsize,
                                      "container_header_bytes": fsize - tbytes, "formula_bytes": bytes_formula["total"],
                                      "components_dump": comp, "dump_sha256": sha256_file(fp), "reload_dequant_bit_exact": exact,
                                      "passed": tbytes == bytes_formula["total"] and exact}
                    os.remove(fp)
                    m["persistent_bytes_dump"] = tbytes
                kls.append(m["kl_in"])
                rec_f.write(json.dumps(m) + "\n")
                rec_f.flush()
            tb["arms"][arm] = {"encode_s": round(enc_s, 2), "eval_s": round(time.time() - t1, 2), "peak_workspace_bytes": peak,
                               "accepted_moves": st["accepted_moves"]}
            log(f"  arm {arm}: encode {enc_s:.1f}s eval {time.time() - t1:.1f}s; mean KL_in {np.mean(kls):.5g}")
            del Kh, Vh, codes, st
        timings["batches"].append(tb)
        del refs, Qp, Kp, Vp
        if dev == "cuda":
            torch.cuda.empty_cache()
    rec_f.close()
    aud_f.close()
    pre["P1_passed"] = all(x["passed"] for x in pre["P1"])
    pre["P2_passed"] = all(v["passed"] for v in pre["P2"].values())
    json.dump(pre, open(os.path.join(d, "preflight.json"), "w"), indent=1, default=str)
    json.dump({"formula": bytes_formula, "P2_dumps": pre["P2"],
               "formula_text": "per layer: Hkv*nb*B*d*2/8 (K codes) + Hkv*nb*d*2*2 (K scale+min fp16) + Hkv*nb*B*d*2/8 (V codes)"
                               " + Hkv*nb*B*(d/G)*2*2 (V scale+min fp16) + Hkv*(P-nb*B)*d*2*2 (fp16 residual K,V); nb=floor((P-R)/B)"},
              open(os.path.join(d, "bytes_report.json"), "w"), indent=1)
    timings["analytic_flops"] = {arm: akv.analytic_flops_per_token(cfgm, P, arm) for arm in arms if arm != "O"}
    json.dump(timings, open(os.path.join(d, "timings.json"), "w"), indent=1)
    status = {"status": "COMPLETE", "n_windows": len(wins), "audit_records": len(audit.records),
              "audit_violations": audit.violations, "P1_passed": pre["P1_passed"], "P2_passed": pre["P2_passed"],
              "P_fp16_policy": policy, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    json.dump(status, open(os.path.join(d, "shard_status.json"), "w"), indent=1)
    log("shard COMPLETE", status)
    return 0


# ---------------------------------------------------------------------------------------------- aggregate
def _find_shards(paths):
    out = []
    for p in paths:
        out += [os.path.dirname(x) for x in glob.glob(os.path.join(p, "**", "shard_status.json"), recursive=True)]
    return sorted(set(out))


def _ratio(rows, arm, ctrl, key="kl_in"):
    num = [r[arm][key] for r in rows]
    den = [r[ctrl][key] for r in rows]
    return num, den


def aggregate(a):
    shards = _find_shards(a.inputs)
    assert shards, f"no shard dirs under {a.inputs}"
    mans = {s: _load(os.path.join(s, "shard_manifest.json")) for s in shards}
    smoke = any(m["config"]["smoke"] for m in mans.values())
    assert all(m["config"]["smoke"] == smoke for m in mans.values()), "mixed smoke/full shards"
    sz = SMOKE if smoke else FULL
    out = a.out or run_dir("L03_SMOKE" if smoke else JOB, a.stamp)
    os.makedirs(out, exist_ok=True)
    blocked = []
    ok, det = check_prereqs(a)
    if not ok:
        blocked += det["reasons"]
    statuses = {s: _load(os.path.join(s, "shard_status.json")) for s in shards}
    pres = {s: _load(os.path.join(s, "preflight.json")) or {} for s in shards}
    for s, st in statuses.items():
        if st.get("status") != "COMPLETE":
            blocked.append(f"shard {os.path.basename(s)}: {st.get('status')} {st.get('reasons')}")
    policies = sorted({str(st.get("P_fp16_policy")) for st in statuses.values() if st.get("status") == "COMPLETE"})
    if len(policies) > 1:
        blocked.append(f"P-fp16 policy differs across shards: {policies}")
    if any(p.get("P-fp16", {}).get("passed") is False for p in pres.values()):
        blocked.append("P-fp16 failed")
    p1 = [x for p in pres.values() for x in p.get("P1", [])]
    p2 = {f"{os.path.basename(s)}:{arm}": v for s, p in pres.items() for arm, v in p.get("P2", {}).items()}
    if p1 and not all(x["passed"] for x in p1):
        blocked.append(f"P1 failed on {sum(not x['passed'] for x in p1)} sequences (max |dlogit| "
                       f"{max(x['max_abs_logit_diff_vs_full_forward'] for x in p1):.4g} > {FROZEN['preflights']['P1_tol_max_abs_logit']})")
    if p2 and not all(v["passed"] for v in p2.values()):
        blocked.append("P2 failed: byte formula != serialized dump or dequant not bit-exact")
    audit_n, audit_viol, oracle_n = 0, 0, 0
    for s in shards:
        fp = os.path.join(s, "causality_audit.jsonl")
        if os.path.exists(fp):
            for line in open(fp):
                r = json.loads(line)
                if r.get("non_causal_by_design"):
                    oracle_n += 1
                    continue
                audit_n += 1
                audit_viol += (not r["ok"])
    if audit_viol:
        blocked.append(f"causality audit: {audit_viol} violations")
    # ---- records (latest shard wins on duplicates; duplicates counted)
    recs, dup = {}, 0
    for s in sorted(shards, key=lambda x: os.path.getmtime(os.path.join(x, "shard_status.json"))):
        fp = os.path.join(s, "records.jsonl")
        if not os.path.exists(fp):
            continue
        for line in open(fp):
            r = json.loads(line)
            kk = (r["cluster"], r["seed"], r["arm"])
            dup += kk in recs
            recs[kk] = r
    bad_budget = [k for k, r in recs.items() if r["arm"] != "C1" and r["evals_per_block_head"] != [r["budget_per_block_head"]]]
    if bad_budget:
        blocked.append(f"coordinate-evaluation budget mismatch in {len(bad_budget)} records")
    # ---- expected clusters
    exp_main = {2048: [f"2048_{k:03d}" for k in range(sz["n_windows"][2048])],
                8192: [f"8192_{k:03d}" for k in range(sz["n_windows"][8192])]}
    subset = [f"2048_{k:03d}" for k in range(sz["subset"])]
    need = ("C1", "C2", "C3", "M")

    def have(clusters, seed, arms=need):
        return all((c, seed, arm) in recs for c in clusters for arm in arms)

    complete_2k = have(exp_main[2048], SEED_MAIN)
    complete_8k = have(exp_main[8192], SEED_MAIN)
    complete_seeds = all(have(subset, s) for s in SEEDS_EXTRA)
    # ---- seed-pooled per-cluster means
    metrics = ("kl_in", "kl_shift", "attn_relmse_in", "attn_relmse_shift", "nll_in", "nll_shift", "layer_out_relmse_in",
               "layer_out_relmse_shift", "anchor_rel_err_rtn", "anchor_rel_err_final", "nll_ref_in", "nll_ref_shift")
    pooled = {}
    for (c, sd, arm), r in recs.items():
        pooled.setdefault(c, {}).setdefault(arm, {}).setdefault("_seeds", []).append(sd)
        for mt in metrics:
            if mt in r:
                pooled[c][arm].setdefault(mt, []).append(r[mt])
    for c in pooled:
        for arm in pooled[c]:
            for mt in list(pooled[c][arm]):
                if mt != "_seeds":
                    pooled[c][arm][mt] = float(np.mean(pooled[c][arm][mt]))

    def rows_for(clusters, arms=need):
        return [pooled[c] for c in clusters if c in pooled and all(x in pooled[c] for x in arms)]

    bs_cfg = FROZEN["bootstrap"]
    M_ = {"n_shards": len(shards), "shards": [os.path.basename(s) for s in shards], "duplicate_records": dup,
          "complete": {"2k_seed17": complete_2k, "8k_seed17": complete_8k, "seeds_29_43_subset": complete_seeds},
          "prereqs": det, "P_fp16_policies": policies, "P1": {"n": len(p1), "max_abs_logit_diff": max([x["max_abs_logit_diff_vs_full_forward"] for x in p1], default=None),
                                                             "max_abs_vs_model_own_cache": max([x["max_abs_logit_diff_vs_model_own_cache"] for x in p1], default=None),
                                                             "all_passed": bool(p1) and all(x["passed"] for x in p1)},
          "P2": p2, "causality_audit": {"causal_block_checks": audit_n, "violations": audit_viol,
                                        "oracle_blocks_non_causal_by_design": oracle_n}}
    rows2k = rows_for(exp_main[2048])
    # ---- stopping rule (2k first): strongest control among 2k pooled means
    stop = None
    if rows2k:
        means2k = {arm: float(np.mean([r[arm]["kl_in"] for r in rows2k])) for arm in CONTROLS_}
        S2k = min(means2k, key=means2k.get)
        r2k = akv.cluster_bootstrap_ratio(*_ratio(rows2k, "M", S2k), n=bs_cfg["n"], seed=bs_cfg["seed"])
        stop = {"strongest_control_2k": S2k, "control_means_2k": means2k, **r2k, "stop_fail": r2k["ci95"][1] < 0}
        M_["stopping_rule_2k"] = stop
    final = complete_2k and complete_8k and complete_seeds
    crit = []
    status_unblocked = None
    if stop and stop["stop_fail"] and complete_2k:
        status_unblocked = "FAIL"
        crit.append({"id": "STOP-2k", "desc": "stopping rule: R at 2k 95% CI upper bound < 0 -> stop, FAIL", "passed": False})
    elif final:
        rows = rows_for(exp_main[2048] + exp_main[8192])
        means = {arm: float(np.mean([r[arm]["kl_in"] for r in rows])) for arm in CONTROLS_ + ("M",)}
        S = min(CONTROLS_, key=lambda x: means[x])
        rr = akv.cluster_bootstrap_ratio(*_ratio(rows, "M", S), n=bs_cfg["n"], seed=bs_cfg["seed"])
        r2 = akv.cluster_bootstrap_ratio(*_ratio(rows2k, "M", S), n=bs_cfg["n"], seed=bs_cfg["seed"])
        r8 = akv.cluster_bootstrap_ratio(*_ratio(rows_for(exp_main[8192]), "M", S), n=bs_cfg["n"], seed=bs_cfg["seed"])
        att = {arm: float(np.mean([r[arm]["attn_relmse_in"] for r in rows])) for arm in CONTROLS_ + ("M",)}
        # seeds: R per seed (unpooled), strongest control fixed to S
        per_seed = {}
        for sd, cl in ((SEED_MAIN, exp_main[2048] + exp_main[8192]), (SEED_MAIN, subset), *((s, subset) for s in SEEDS_EXTRA)):
            num = [recs[(c, sd, "M")]["kl_in"] for c in cl]
            den = [recs[(c, sd, S)]["kl_in"] for c in cl]
            per_seed[f"seed{sd}_{'all' if len(cl) > len(subset) else 'subset16'}"] = 1 - np.mean(num) / np.mean(den)
        sgn = np.sign(per_seed[f"seed{SEED_MAIN}_all"])
        seed_ok = all(np.sign(per_seed[f"seed{s}_subset16"]) == sgn for s in SEEDS_EXTRA)
        # criterion 5 is analytic: recomputed here from the model config recorded by the shards (single source of truth)
        from types import SimpleNamespace
        mc = mans[shards[0]].get("model_config") or {}
        fl = akv.analytic_flops_per_token(SimpleNamespace(**mc), sz["prefix"][8192], "M")
        bytes_ok = all(r["persistent_bytes_formula"] == recs[(r["cluster"], r["seed"], "C1")]["persistent_bytes_formula"]
                       for r in recs.values() if (r["cluster"], r["seed"], "C1") in recs)
        dump_ok = bool(p2) and all(v["passed"] for v in p2.values())
        dump_c1 = {}
        for kname, v in p2.items():
            dump_c1.setdefault(kname.split(":")[0], {})[kname.split(":")[1]] = v["tensor_bytes"]
        dump_eq = all(len(set(x.values())) == 1 for x in dump_c1.values())
        M_.update({"pooled_means_kl_in": means, "strongest_control": S, "R": rr, "R_2k": r2, "R_8k": r8,
                   "attn_relmse_in_pooled": att, "R_per_seed": per_seed, "encoder_flops_8k": fl})
        crit += [
            {"id": "L-AKV-1.1", "desc": f"R >= {FROZEN['pass']['R_min']} and 95% CI lower bound > 0 (pooled 2k+8k, strongest control {S})",
             "passed": rr["R"] >= FROZEN["pass"]["R_min"] and rr["ci95"][0] > 0},
            {"id": "L-AKV-1.2", "desc": "R point estimate > 0 separately at 2k and 8k (TC-L03-04)", "passed": r2["R"] > 0 and r8["R"] > 0},
            {"id": "L-AKV-1.3", "desc": "all-layer mean attention-output rel. MSE on suffix queries: M < strongest control",
             "passed": att["M"] < att[S]},
            {"id": "L-AKV-1.4", "desc": "persistent bytes identical to C1 (formula all records + serialized dumps per arm) and causality audit 0 violations",
             "passed": bytes_ok and dump_ok and dump_eq and audit_viol == 0 and audit_n > 0},
            {"id": "L-AKV-1.5", "desc": "analytic encoder FLOPs <= 25% of model prefill FLOPs per token at 8k (M)",
             "passed": fl["ratio"] <= FROZEN["pass"]["encoder_flops_ratio_8k_max"]},
            {"id": "L-AKV-1.S", "desc": "seeds 29 and 43 (16-sequence 2k subset): R has the same sign as seed 17",
             "passed": bool(seed_ok)},
        ]
        status_unblocked = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    # ---- reported (not gated)
    rep = {}
    allrows = rows_for(exp_main[2048] + exp_main[8192])
    arms_all = [x for x in akv.ARMS if allrows and all(x in r for r in allrows)]
    for arm in arms_all:
        rep[arm] = {mt: float(np.mean([r[arm][mt] for r in allrows if mt in r[arm]])) for mt in metrics
                    if any(mt in r[arm] for r in allrows)}
        rep[arm]["shift_degradation_kl"] = rep[arm]["kl_shift"] / max(rep[arm]["kl_in"], 1e-30)
    if allrows and "O" in arms_all:
        rep["oracle_gap_NON_CAUSAL"] = {"kl_in_O": rep["O"]["kl_in"], "kl_in_M": rep["M"]["kl_in"],
                                        "R_O_vs_M": 1 - rep["O"]["kl_in"] / rep["M"]["kl_in"],
                                        "label": "NON-CAUSAL diagnostic; never deployable; excluded from the gate"}
    if "strongest_control" in M_:
        S = M_["strongest_control"]
        rep["R_query_shift"] = akv.cluster_bootstrap_ratio(*_ratio(allrows, "M", S, "kl_shift"), n=bs_cfg["n"], seed=bs_cfg["seed"])
    sysm = {}
    for s in shards:
        tm = _load(os.path.join(s, "timings.json")) or {}
        for b in tm.get("batches", []):
            for arm, v in b["arms"].items():
                kk = f"{mans[s]['config']['context_length']}:{arm}"
                sysm.setdefault(kk, {"encode_s_per_seq": [], "peak_workspace_bytes": []})
                sysm[kk]["encode_s_per_seq"].append(v["encode_s"] / len(b["windows"]))
                if v["peak_workspace_bytes"] is not None:
                    sysm[kk]["peak_workspace_bytes"].append(v["peak_workspace_bytes"])
    for kk, v in sysm.items():
        sysm[kk] = {"encode_s_per_seq_mean": float(np.mean(v["encode_s_per_seq"])),
                    "peak_workspace_bytes_max": max(v["peak_workspace_bytes"]) if v["peak_workspace_bytes"] else None}
    M_["reported_not_gated"] = rep
    M_["systems"] = sysm
    M_["status_if_unblocked"] = status_unblocked
    # ---- outputs
    with open(os.path.join(out, "per_cluster_metrics.csv"), "w", newline="") as f:
        cols = ["cluster", "seed", "arm"] + [m for m in metrics] + ["encode_seconds_per_seq", "persistent_bytes_formula"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for kk in sorted(recs):
            w.writerow(recs[kk])
    cfg = {"frozen": FROZEN, "smoke": smoke, "inputs": a.inputs, "shards": [os.path.basename(s) for s in shards]}
    write_manifest(out, JOB, ["L01", "Z03", "Z04"], cfg, {"kind": "aggregate", "preregistration_spec_sha256": SPEC_SHA,
                                                          "shard_config_hashes": {os.path.basename(s): mans[s]["config_hash"] for s in shards}})
    json.dump(M_, open(os.path.join(out, "aggregate_metrics.json"), "w"), indent=1, default=str)
    arts = ["job_manifest.json", "per_cluster_metrics.csv", "aggregate_metrics.json", "report.md"]
    if blocked:
        status = "BLOCKED"
    elif status_unblocked in ("PASS", "FAIL"):
        status = status_unblocked
    else:
        status = None
    _report(out, status or "INCOMPLETE", blocked, crit, M_, smoke)
    if status is None:
        json.dump({"decision": "CONTINUE" if stop is None or not stop["stop_fail"] else "STOP",
                   "complete": M_["complete"], "stopping_rule_2k": stop}, open(os.path.join(out, "interim_decision.json"), "w"), indent=1)
        print("INCOMPLETE: no gate written;", M_["complete"], "stop rule:", stop and stop.get("stop_fail"))
        return 0
    if status == "BLOCKED":
        crit = [{"id": "PREREQ/PREFLIGHT", "desc": "; ".join(blocked), "passed": False}] + crit
    rationale = ("Preregistered L01-SPEC-1.0 §L03; seed-pooled per-cluster means; paired cluster bootstrap (10k, seed 12345); "
                 "strongest control = lowest pooled mean KL among C1-C3; O is non-causal and excluded."
                 + (" SMOKE run: code-path test only, not evidence." if smoke else "")
                 + (f" BLOCKED: {'; '.join(blocked)}" if blocked else ""))
    write_gate(out, JOB, GATE, status, crit, M_, rationale, arts)
    print("GATE", status, "(if unblocked:", status_unblocked, ")")
    return 0


CONTROLS_ = akv.CONTROLS


def _report(out, status, blocked, crit, M_, smoke):
    L = [f"# L03 — AKV causal K/V interaction test (gate {GATE}) — {status}", ""]
    if smoke:
        L += ["**SMOKE RUN — tiny random model, code-path test only. NOT EVIDENCE.**", ""]
    if blocked:
        L += ["## BLOCKED", ""] + [f"- {b}" for b in blocked] + [""]
    L += [f"Status if unblocked: {M_.get('status_if_unblocked')}", "", "## Criteria", ""]
    L += [f"- {c['id']}: {'PASS' if c['passed'] else 'FAIL'} — {c['desc']}" for c in crit] or ["- (not evaluated: incomplete)"]
    for k in ("strongest_control", "pooled_means_kl_in", "R", "R_2k", "R_8k", "attn_relmse_in_pooled", "R_per_seed",
              "encoder_flops_8k", "stopping_rule_2k", "complete", "P1", "causality_audit", "P_fp16_policies"):
        if k in M_:
            L += ["", f"### {k}", "", "```", json.dumps(M_[k], indent=1, default=str), "```"]
    L += ["", "## Reported, not gated (TC-L03-03/05; oracle O is NON-CAUSAL)", "", "```",
          json.dumps(M_.get("reported_not_gated"), indent=1, default=str), "```", "", "## Systems (measured; reference code, unoptimised)",
          "", "```", json.dumps(M_.get("systems"), indent=1, default=str), "```", "", "## Physical bytes (P2 dumps)", "", "```",
          json.dumps(M_.get("P2"), indent=1, default=str), "```"]
    open(os.path.join(out, "report.md"), "w").write("\n".join(L) + "\n")


# ---------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--context-length", type=int, choices=(2048, 8192), default=2048)
    ap.add_argument("--arms", default=None, help="comma list of C1,C2,C3,M,O (default: all for seed 17, C1-C3,M otherwise)")
    ap.add_argument("--seed", type=int, default=SEED_MAIN, choices=(SEED_MAIN, *SEEDS_EXTRA))
    ap.add_argument("--shard-index", default="0", help="int, or comma list -> one child process per index/GPU")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=None, help="sequences encoded together (default 8 @2k, 4 @8k)")
    ap.add_argument("--stamp", default=None, help="run-dir stamp shared by shards/aggregate")
    ap.add_argument("--out", default=None, help="explicit output dir (overrides runs/L03/<stamp>)")
    ap.add_argument("--z03-gate", default=None, help="path to Z03 gate_evidence.json (G2 PASS required)")
    ap.add_argument("--l01-gate", default=DEF_L01)
    ap.add_argument("--z04-gate", default=DEF_Z04)
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, CPU allowed; never evidence")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--inputs", nargs="*", default=[], help="(aggregate) shard dirs or parents")
    a = ap.parse_args()
    if a.aggregate:
        return aggregate(a)
    idx = [int(x) for x in str(a.shard_index).split(",")]
    if len(idx) == 1:
        a.shard_index = idx[0]
        return shard_main(a)
    a.stamp = a.stamp or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    ngpu = max(1, torch.cuda.device_count())
    procs = []
    for j, i in enumerate(idx):
        argv = [x for x in sys.argv[1:]]
        k = argv.index("--shard-index")
        argv[k + 1] = str(i)
        if "--stamp" not in argv:
            argv += ["--stamp", a.stamp]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(j % ngpu)) if torch.cuda.is_available() else dict(os.environ)
        procs.append(subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), *argv], env=env))
    rc = [p.wait() for p in procs]
    print("children exit codes", rc)
    return max(rc)


if __name__ == "__main__":
    sys.exit(main())
