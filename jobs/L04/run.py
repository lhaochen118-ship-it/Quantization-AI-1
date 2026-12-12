"""W2-06 L04 — REQ oracle-to-learned-router gap test (gate L-REQ-1). Spec: L01-SPEC-1.0 section L04 (frozen).

Model allenai/OLMoE-1B-7B-0924, fp16, layers 0-7 on cuda:0 and 8-15 on cuda:1 (Kaggle T4 x2).
Routed expert weights only: W3 asymmetric RTN g128 (fp16 scales), codes frozen and hash-checked in every stage.

Stages (each resumable: an existing artifact is skipped unless --force; artifacts may also be read from
--inputs dirs, e.g. outputs of earlier Kaggle sessions):
  prepare                         CPU   doc-level splits (train 384 / val 64 C4-train, test 128 C4-val, shift 64 wiki)
  preflight --z03 PATH            GPU   Z03 PASS check, norm_topk_prob, P-fp16, P1, P2, P3, codes + byte audit
  trace --split S --shard i/n     GPU   fp16-teacher NLL pass + native-quantised student pass; h_q/logits at 32 tok/doc
  label --layers a:b              GPU   oracle (pool m=k+4, native + k(m-k) one-swap supports, simplex QP), recall@12
  capacity                        CPU   preregistered futility rule (val pooled oracle gain >= 2%) -> else FAIL
  train --layers a:b              GPU*  E1 ridge, E2 ridge+router features, E3 MLP x3 seeds; SECONDARY gate-retrain ctrl
  blockeval --split val --layers  GPU   all estimators on validation (selection data only)
  select                          CPU   highest validation F -> selection.json (written once, never overwritten)
  blockeval --split test|shift    GPU   selected estimator once + random legal swap + secondary gate-retrain control
  deploy --split test|shift --shard i/n  GPU  suffix NLL (pos 256-511), estimator at all 16 layers simultaneously
  aggregate                       CPU   bootstrap CIs (10k, seed 12345, doc clusters) -> gate_evidence.json, report.md
  all                             runs every stage in order (single session), skipping completed ones
"""
import argparse, csv, glob, json, os, shutil, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import torch

from qv02 import lm, req
from qv02.evidence import ROOT, write_manifest, write_gate, sha256_file, git_commit, env_info

SPEC = os.path.join(ROOT, "runs", "L01", "20261212T142331Z", "legacy_reproduction_specs.md")
Z04_DECISION = os.path.join(ROOT, "runs", "Z04", "20261212T143800Z", "NOVELTY_DECISION_V02.md")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Missing(Exception):
    pass


# ====================================================================== context
class Ctx:
    def __init__(self, a):
        self.a, self.smoke = a, a.smoke
        self.job = "L04_SMOKE" if a.smoke else "L04"
        self.cfg = req.config(a.smoke)
        self.work = os.path.abspath(a.work or os.path.join(ROOT, "runs", self.job, "work"))
        os.makedirs(self.work, exist_ok=True)
        self.inputs = [os.path.abspath(p) for p in (a.inputs or [])]
        if a.assets:
            lm.ASSET_ROOTS.insert(0, os.path.abspath(a.assets))
        self.dev = a.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._dims = None
        self._traces = {}

    def out(self, name):
        return os.path.join(self.work, name)

    def find(self, name):
        p = self.out(name)
        if os.path.exists(p):
            return p
        for d in self.inputs:
            hits = sorted(glob.glob(os.path.join(d, "**", name), recursive=True))
            if hits:
                return hits[0]
        return None

    def find_all(self, pattern):
        got = {}
        for d in [self.work] + self.inputs:
            for p in sorted(glob.glob(os.path.join(d, "**", pattern), recursive=True)):
                got.setdefault(os.path.basename(p), p)
        return [got[k] for k in sorted(got)]

    def shard_set(self, prefix):
        """One complete, consistent shard set `{prefix}_{i}of{n}.pt` (i = 0..n-1). Sets in the work dir are preferred;
        mixing shardings is never allowed. Returns the list of paths or raises Missing."""
        files = self.find_all(f"{prefix}_*of*.pt")
        by_n = {}
        for p in files:
            i, n = os.path.basename(p)[len(prefix) + 1:-3].split("of")
            by_n.setdefault(int(n), {})[int(i)] = p
        complete = [(n, d) for n, d in by_n.items() if sorted(d) == list(range(n))]
        if not complete:
            raise Missing(f"{prefix}_*: no complete shard set (found {sorted(os.path.basename(p) for p in files)})")
        complete.sort(key=lambda nd: (not all(p.startswith(self.work + os.sep) for p in nd[1].values()), nd[0]))
        return [complete[0][1][i] for i in range(complete[0][0])]

    def need(self, name):
        p = self.find(name)
        if p is None:
            raise Missing(name)
        return req.load_any(p)

    def done(self, name):
        return (not self.a.force) and self.find(name) is not None

    def model_path(self):
        return lm.find_dir(req.MODEL)

    def dims(self):
        if self._dims is None:
            from transformers import AutoConfig
            self._dims = req.model_dims(AutoConfig.from_pretrained(self.model_path()))
        return self._dims

    def m(self):
        return self.dims()["k"] + self.cfg["pool_extra"]

    def meta(self, stage, key, t0, extra=None):
        d = {"stage": stage, "key": key, "seconds": round(time.time() - t0, 2), "peak_mem": req.peak_mem(),
             "argv": sys.argv, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": git_commit(),
             "device": self.dev}
        d.update(extra or {})
        req.save_atomic(d, self.out(f"meta/{stage}__{key}.json"))
        return d

    def codes(self):
        return self.need("codes_manifest.json")["digests"]

    def preflight_ok(self):
        pf = self.need("preflight.json")
        if not pf["pass"]:
            raise SystemExit(f"preflight not passed ({pf.get('blocked_reasons')}); run `aggregate` (BLOCKED)")
        return pf

    def traces(self, split):
        if split not in self._traces:
            self._traces[split] = load_split_traces(self, split)
        return self._traces[split]


def parse_layers(s, L):
    if not s or s == "all":
        return list(range(L))
    a, b = s.split(":")
    return list(range(int(a), min(int(b), L)))


def parse_shard(s):
    i, n = (int(x) for x in (s or "0/1").split("/"))
    assert 0 <= i < n
    return i, n


# ====================================================================== prepare
def st_prepare(ctx):
    if ctx.done("splits.pt"):
        return log("prepare: exists")
    t0 = time.time()
    import pandas as pd
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ctx.model_path())
    tok_fn = lambda t: tok(t).input_ids  # noqa: E731
    files = {"c4_train": lm.find_file("en/c4-train.00000-of-01024.json"),
             "c4_val": lm.find_file("en/c4-validation.00000-of-00008.json"),
             "wiki_val": lm.find_file("wikitext-2-raw-v1/validation-00000-of-00001.parquet")}

    def it(p):
        with open(p) as f:
            for i, line in enumerate(f):
                yield i, json.loads(line)["text"]
    rows = pd.read_parquet(files["wiki_val"])["text"].tolist()
    sp, info = req.build_splits(tok_fn, ctx.cfg, it(files["c4_train"]), it(files["c4_val"]), rows)
    disj = req.check_disjoint(sp)
    out, meta = {}, {}
    for s, docs in sp.items():
        pos = np.stack([req.sample_positions(s, d, ctx.cfg) for d in range(len(docs))])
        out[s] = {"ids": torch.tensor([d["ids"] for d in docs], dtype=torch.long), "pos": torch.tensor(pos, dtype=torch.long),
                  "cluster": [d["cluster"] for d in docs]}
        meta[s] = [{k: v for k, v in d.items() if k != "ids"} for d in docs]
    req.save_atomic(out, ctx.out("splits.pt"))
    tokf = {f: sha256_file(os.path.join(ctx.model_path(), f)) for f in sorted(os.listdir(ctx.model_path()))
            if f.startswith(("tokenizer", "special_tokens", "config"))}
    req.save_atomic({"docs": meta, "disjoint": disj, "info": info, "data_files": {k: {"path": v, "sha256": sha256_file(v)}
                     for k, v in files.items()}, "tokenizer_files_sha256": tokf,
                     "splits_pt_sha256": sha256_file(ctx.out("splits.pt"))}, ctx.out("splits.json"))
    spec_sha = sha256_file(SPEC) if os.path.exists(SPEC) else None
    write_manifest(ctx.work, ctx.job, ["L01", "Z03", "Z04"], ctx.cfg,
                   {"spec_path": SPEC, "spec_sha256": spec_sha, "stage": "prepare"})
    ctx.meta("prepare", "all", t0, {"disjoint": disj})
    log("prepare: done", {s: len(v) for s, v in sp.items()}, disj)


# ====================================================================== preflight
def check_z03(path):
    if not path or not os.path.exists(path):
        return {"ok": False, "path": path, "reason": "Z03 gate evidence not provided / not found"}
    try:
        g = json.load(open(path))
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "path": path, "reason": f"unreadable: {e!r}"}
    ok = g.get("job_id") in ("Z03", "Z03_SMOKE") and g.get("status") == "PASS"
    return {"ok": ok, "path": path, "sha256": sha256_file(path), "status": g.get("status"), "job_id": g.get("job_id"),
            "reason": None if ok else "Z03 gate status is not PASS"}


def _capture(model, ids_list, with_out=True):
    """Per layer: MoE input h, module gate logits / indices, module output (fp16 tensors on CPU)."""
    cap = {l: {"h": [], "lg": [], "idx": [], "out": []} for l in range(len(model.model.layers))}
    hs = []
    for l, layer in enumerate(model.model.layers):
        def pre(mod, args, l=l):
            cap[l]["h"].append(args[0][0].detach().cpu())

        def post(mod, args, out, l=l):
            o = out[0] if isinstance(out, (tuple, list)) else out
            cap[l]["out"].append(o[0].detach().cpu())

        def gate(mod, args, out, l=l):
            cap[l]["lg"].append(req.gate_logits(out).detach().cpu())
            if isinstance(out, (tuple, list)) and len(out) >= 3:
                cap[l]["idx"].append(out[2].detach().cpu())
        hs += [layer.mlp.register_forward_pre_hook(pre), layer.mlp.gate.register_forward_hook(gate)]
        if with_out:
            hs.append(layer.mlp.register_forward_hook(post))
    try:
        for ids in ids_list:
            req.doc_nll(model, ids)
    finally:
        for h in hs:
            h.remove()
    return {l: {k: (torch.cat(v) if v else None) for k, v in d.items()} for l, d in cap.items()}


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


@torch.no_grad()
def p1_check(model, ck, dims, cfg, ids_list, quant):
    """P1: hooked/label-path MoE outputs equal module outputs (rel err <= 1e-3); native routes identical except ties."""
    cap = _capture(model, ids_list)
    k, norm = dims["k"], dims["norm"]
    rows, digests = [], []
    for l, layer in enumerate(model.model.layers):
        c = cap[l]
        dev = req.block_device(layer.mlp)
        bank = req.LayerBank(ck, l, dims, cfg, dev, teacher=True)
        digests.append(bank.digest)
        h, lg, out = c["h"].to(dev), c["lg"].to(dev), c["out"].to(dev)
        nidx, nw, _, p = req.route_native(lg, k, norm)
        mod_idx = c["idx"].to(dev) if c["idx"] is not None else nidx
        my_lg = torch.nn.functional.linear(h, bank.Wr)
        my_idx, _, _, my_p = req.route_native(my_lg, k, norm)
        mism = req.swapped(my_idx, mod_idx)
        sp = torch.sort(my_p, -1, descending=True).values
        tie = (sp[:, k - 1] - sp[:, k]).abs() <= 1e-3 * sp[:, k - 1]
        mod_vs_recomputed = int(req.swapped(nidx, mod_idx).sum())
        y_label = bank.mixture(h, nidx, nw, quant=quant)  # fp32 label path (used for D / oracle)
        y_rep = bank.mixture(h, nidx, nw, quant=quant, fp16_replica=True)  # same experts, module fp16 numerics
        counter = {"tokens": 0, "expert_evals": 0, "swapped": 0}
        y_patch = req.make_patched_forward(layer.mlp, k, norm, k + cfg["pool_extra"], None, counter)(h[None])
        y_patch = y_patch[0] if isinstance(y_patch, tuple) else y_patch
        rows.append({"layer": l, "rel_err_label_path_fp16_replica": _rel(y_rep, out), "rel_err_label_path_fp32": _rel(y_label, out),
                     "rel_err_patched_forward": _rel(y_patch[0], out),
                     "route_mismatch_nontie": int((mism & ~tie).sum()), "route_mismatch_tie": int((mism & tie).sum()),
                     "module_idx_vs_recomputed_from_logits": mod_vs_recomputed,
                     "logit_max_abs_diff_ckpt_router": float((my_lg.float() - lg.float()).abs().max()),
                     "patched_expert_evals_per_token": counter["expert_evals"] / max(1, counter["tokens"])})
        del bank
    tol = cfg["thresholds"]["p1_rel"]
    ok = all(r["rel_err_label_path_fp16_replica"] <= tol and r["rel_err_patched_forward"] <= tol and r["route_mismatch_nontie"] == 0
             and r["module_idx_vs_recomputed_from_logits"] == 0 and r["patched_expert_evals_per_token"] == k for r in rows)
    return {"pass": ok, "tol": tol, "per_layer": rows,
            "criterion": "patched (hooked) forward and fp16-replica label path vs module output, rel err <= tol; the fp32 "
                         "label-path error (fp32 instead of fp16 accumulation; reported) is a precision upgrade, not a check",
            "max_rel_err": max(max(r["rel_err_label_path_fp16_replica"], r["rel_err_patched_forward"]) for r in rows),
            "max_rel_err_fp32_label_path": max(r["rel_err_label_path_fp32"] for r in rows)}, digests


def st_preflight(ctx):
    if ctx.done("preflight.json"):
        return log("preflight: exists")
    t0 = time.time()
    req.reset_peak()
    cfg = ctx.cfg
    res = {"blocked_reasons": [], "z03": check_z03(ctx.a.z03)}
    if not res["z03"]["ok"]:
        res["blocked_reasons"].append("Z03: " + str(res["z03"]["reason"]))
        res["pass"] = False
        req.save_atomic(res, ctx.out("preflight.json"))
        ctx.meta("preflight", "all", t0)
        return log("preflight: BLOCKED (Z03)")
    path, dims = ctx.model_path(), ctx.dims()
    res["config"] = {"norm_topk_prob": dims["norm"], "num_experts": dims["E"], "top_k": dims["k"], "layers": dims["L"],
                     "hidden": dims["H"], "intermediate": dims["I"], "act": dims["act"],
                     "gain_policy": "renormalised top-k (g=1)" if dims["norm"] else "native gain g=sum(top-k probs) held fixed"}
    if not ctx.smoke and (dims["E"], dims["k"], dims["L"]) != (64, 8, 16):
        res["blocked_reasons"].append(f"architecture mismatch {dims}")
    res["model_file_sha256"] = {f: sha256_file(os.path.join(path, f)) for f in sorted(os.listdir(path))
                                if os.path.isfile(os.path.join(path, f))}
    sp = ctx.need("splits.pt")
    tr_ids = sp["train"]["ids"]
    model, tok, dm = req.load_model_split(path)
    res["device_map"] = dm
    import transformers
    res["transformers"] = transformers.__version__
    res["fused_experts"] = req.is_fused(model.model.layers[0].mlp)
    ck = req.Ckpt(path)
    # ---- P-fp16 (teacher): decide the one fixed policy before any arm runs
    seqs = [tr_ids[i] for i in range(cfg["pfp16_n_seq"])]
    scan_t = req.finite_scan(model, seqs)
    policy = {"upcast": []}
    if not scan_t["all_finite"]:
        policy["upcast"] = [k for k in scan_t["nonfinite_kinds"] if k in ("rmsnorm", "attention")]
    req.apply_fp16_policy(model, policy)
    scan_t2 = req.finite_scan(model, seqs) if policy["upcast"] else scan_t
    # ---- P2 teacher
    p2t = [req.suffix_mean(req.doc_nll(model, tr_ids[i]), cfg) for i in range(cfg["p2_n_docs"])]
    # ---- P1 teacher
    p1_ids = [tr_ids[i] for i in range(cfg["p1_n_docs"])]
    p1t, dig_ck = p1_check(model, ck, dims, cfg, p1_ids, quant=False)
    # ---- quantise in place (frozen codes) ; digests must equal the checkpoint-path digests
    dig_live = req.quantize_live(model, cfg)
    codes_equal = dig_live == dig_ck
    # ---- P-fp16 (student)
    scan_s = req.finite_scan(model, seqs)
    if not scan_s["all_finite"]:
        extra = [k for k in scan_s["nonfinite_kinds"] if k in ("rmsnorm", "attention") and k not in policy["upcast"]]
        if extra:
            policy["upcast"] += extra
            for mod in model.modules():
                if req.module_kind(mod) in extra:
                    req.upcast_module(mod)
            scan_s = req.finite_scan(model, seqs)
    p2s = [req.suffix_mean(req.doc_nll(model, tr_ids[i]), cfg) for i in range(cfg["p2_n_docs"])]
    p1s, _ = p1_check(model, ck, dims, cfg, p1_ids, quant=True)
    peaks = req.peak_mem()
    lim = cfg["thresholds"]["p3_peak_gb"]
    p3 = {"limit_gb": lim, "peaks": peaks, "pass": all(v["reserved_gb"] <= lim for v in peaks.values()),
          "note": "CPU smoke: no GPU" if not peaks else "max_memory_reserved per GPU during load+preflight"}
    res.update({
        "pfp16": {"teacher_scan": scan_t, "teacher_scan_after_policy": scan_t2, "student_scan": scan_s, "policy": policy,
                  "pass": scan_t2["all_finite"] and scan_s["all_finite"]},
        "p2": {"teacher_suffix_nll": p2t, "student_suffix_nll": p2s,
               "pass": bool(np.all(np.isfinite(p2t)) and np.all(np.isfinite(p2s)))},
        "p1_teacher": p1t, "p1_student": p1s, "codes_ckpt_equals_live": codes_equal, "p3": p3})
    res["p1"] = {"pass": p1t["pass"] and p1s["pass"] and codes_equal}
    for k in ("pfp16", "p2", "p1", "p3"):
        if not res[k]["pass"]:
            res["blocked_reasons"].append(f"{k.upper()} failed")
    res["pass"] = not res["blocked_reasons"]
    # ---- byte audit (formula, every layer) + physical pack of one expert's matrices
    E, H, I = dims["E"], dims["H"], dims["I"]
    rows = []
    for l in range(dims["L"]):
        for r in req.byte_audit_layer(E, H, I, cfg["quant"]["bits"], cfg["quant"]["group"]):
            rows.append(dict(r, layer=l))
    _, gu0, d0 = ck.layer(0, E)
    phys = {"gate_proj": req.physical_pack_check(gu0[0, :I]), "up_proj": req.physical_pack_check(gu0[0, I:]),
            "down_proj": req.physical_pack_check(d0[0])}
    other = sum(p.numel() for n, p in model.named_parameters() if "experts" not in n)
    tot = {k: sum(r[k] for r in rows) for k in ("codes_bytes", "scales_bytes", "zeros_bytes", "fp16_bytes")}
    byte_rep = {"per_matrix": rows, "totals_routed_experts": tot, "physical_pack_layer0_expert0": phys,
                "unquantised_params": other, "unquantised_fp16_bytes": other * 2,
                "quantised_model_bytes": tot["codes_bytes"] + tot["scales_bytes"] + tot["zeros_bytes"] + other * 2,
                "fp16_model_bytes": tot["fp16_bytes"] + other * 2,
                "note": "3-bit codes and 3-bit zero points bit-packed per matrix; scales fp16; router/attn/norm/emb fp16"}
    req.save_atomic(byte_rep, ctx.out("byte_report.json"))
    req.save_atomic({"digests": dig_live, "bits": cfg["quant"]["bits"], "group": cfg["quant"]["group"]},
                    ctx.out("codes_manifest.json"))
    req.save_atomic(res, ctx.out("preflight.json"))
    ctx.meta("preflight", "all", t0, {"pass": res["pass"]})
    log("preflight:", "PASS" if res["pass"] else f"BLOCKED {res['blocked_reasons']}")


# ====================================================================== trace
def check_codes(ctx, digests, layers=None):
    ref = ctx.codes()
    if layers is None:
        ok = digests == ref
    else:
        ok = all(digests[i] == ref[l] for i, l in enumerate(layers))
    if not ok:
        raise SystemExit("FROZEN CODE HASH MISMATCH — codes differ from codes_manifest.json")
    return True


def st_trace(ctx, split, shard):
    i, n = parse_shard(shard)
    name = f"trace_{split}_{i}of{n}.pt"
    if ctx.done(name):
        return log(f"trace {split} {i}/{n}: exists")
    t0 = time.time()
    req.reset_peak()
    pf, cfg, dims = ctx.preflight_ok(), ctx.cfg, ctx.dims()
    sp = ctx.need("splits.pt")[split]
    docs = [d for d in range(sp["ids"].shape[0]) if d % n == i]
    model, _, _ = req.load_model_split(ctx.model_path())
    req.apply_fp16_policy(model, pf["pfp16"]["policy"])
    nll_t = torch.stack([req.doc_nll(model, sp["ids"][d]) for d in docs])  # fp16 teacher pass (run once)
    log(f"trace {split}: teacher pass done ({len(docs)} docs)")
    check_codes(ctx, req.quantize_live(model, cfg))
    L, T, H, E, k = dims["L"], cfg["tokens_per_doc"], dims["H"], dims["E"], dims["k"]
    hbuf = torch.empty(len(docs), L, T, H, dtype=torch.float16)
    lbuf = torch.empty(len(docs), L, T, E, dtype=torch.float16)
    mism = [0] * L
    cur = {"j": 0, "pos": None}
    hooks = []
    for l, layer in enumerate(model.model.layers):
        def pre(mod, args, l=l):
            hbuf[cur["j"], l] = args[0][0, cur["pos"].to(args[0].device)].detach().cpu()

        def gate(mod, args, out, l=l):
            lg = req.gate_logits(out)
            pos = cur["pos"].to(lg.device)
            lbuf[cur["j"], l] = lg[pos].detach().cpu()
            if isinstance(out, (tuple, list)) and len(out) >= 3:
                mism[l] += int(req.swapped(out[2][pos], req.route_native(lg[pos], k, dims["norm"])[0]).sum())
        hooks += [layer.mlp.register_forward_pre_hook(pre), layer.mlp.gate.register_forward_hook(gate)]
    nll_s = []
    try:
        for j, d in enumerate(docs):
            cur["j"], cur["pos"] = j, sp["pos"][d]
            nll_s.append(req.doc_nll(model, sp["ids"][d]))
    finally:
        for h in hooks:
            h.remove()
    req.save_atomic({"split": split, "docs": torch.tensor(docs), "pos": sp["pos"][docs], "h": hbuf, "logits": lbuf,
                     "nll_teacher": nll_t, "nll_student": torch.stack(nll_s), "route_mismatch_module_vs_logits": mism},
                    ctx.out(name))
    ctx.meta("trace", f"{split}_{i}of{n}", t0, {"route_mismatch": sum(mism), "n_docs": len(docs)})
    log(f"trace {split} {i}/{n}: done in {time.time() - t0:.0f}s")


def load_split_traces(ctx, split):
    files = ctx.shard_set(f"trace_{split}")
    parts = [req.load_any(f) for f in files]
    docs = torch.cat([p["docs"] for p in parts])
    n = ctx.need("splits.pt")[split]["ids"].shape[0]
    if sorted(docs.tolist()) != list(range(n)):
        raise Missing(f"trace_{split}: incomplete or overlapping shards ({len(docs)} docs of {n})")
    order = torch.argsort(docs)
    cat = lambda key: torch.cat([p[key] for p in parts])[order]  # noqa: E731
    return {"h": cat("h"), "logits": cat("logits"), "pos": cat("pos"), "nll_teacher": cat("nll_teacher"),
            "nll_student": cat("nll_student"), "route_mismatch": [sum(x) for x in zip(*[p["route_mismatch_module_vs_logits"] for p in parts])],
            "n_docs": n}


def layer_tokens(tr, l):
    n, _, T, H = tr["h"].shape
    h = tr["h"][:, l].reshape(n * T, H).contiguous()
    lg = tr["logits"][:, l].reshape(n * T, -1).contiguous()
    doc = torch.arange(n).repeat_interleave(T)
    return h, lg, doc


# ====================================================================== label (oracle)
@torch.no_grad()
def st_label(ctx, layers):
    cfg, dims = ctx.cfg, ctx.dims()
    ctx.preflight_ok()
    k, E, norm, m = dims["k"], dims["E"], dims["norm"], ctx.m()
    sup = req.swap_supports(k, m)
    ck = req.Ckpt(ctx.model_path())
    for l in layers:
        name = f"labels_L{l:02d}.pt"
        if ctx.done(name):
            log(f"label L{l}: exists")
            continue
        t0 = time.time()
        req.reset_peak()
        bank = req.LayerBank(ck, l, dims, cfg, ctx.dev, teacher=True)
        check_codes(ctx, [bank.digest], [l])
        out, Elayer = {"layer": l, "supports_pool_ranks": sup, "m": m}, None
        solver = {"max_kkt": 0.0, "n_qp": 0, "max_iter_used": 0, "nested_violations": 0}
        for split in req.SPLITS:
            tr = ctx.traces(split)
            h, lg, doc = layer_tokens(tr, l)
            N = h.shape[0]
            nidx, nw, g, p = req.route_native(lg, k, norm)
            pool = req.pool_ranks(p, nidx, m)
            rmask = torch.from_numpy(req.recall_token_mask(tr["n_docs"], cfg)) if split == "test" else torch.zeros(N, dtype=torch.bool)
            yy, G12, c12, G64r, c64r = [], [], [], [], []
            for sl, yy_c, cv, G in req.layer_stats(bank, h, nidx, nw, cfg["chunk"]):
                pl = pool[sl].to(G.device)
                ar = torch.arange(pl.shape[0], device=G.device)
                G12.append(G[ar[:, None, None], pl[:, :, None], pl[:, None, :]].cpu())
                c12.append(cv.gather(1, pl).cpu())
                yy.append(yy_c.cpu())
                rm = rmask[sl].to(G.device)
                if bool(rm.any()):
                    G64r.append(G[rm].cpu()), c64r.append(cv[rm].cpu())
            yy, G12, c12 = torch.cat(yy), torch.cat(G12), torch.cat(c12)
            if split == "train":
                Elayer = float(yy.mean())
            ranks = torch.arange(k).expand(N, k)
            Dn_raw = req.quad_err(G12, c12, yy, ranks, nw)
            # ---- pool oracle: native support (reweight-only) + k(m-k) one-swap supports, simplex scaled by g
            Gn, cn, b, phi, res, iters = req.pool_oracle(G12, c12, yy, g, sup, cfg, ctx.dev)
            S = sup.shape[0]
            gd = g.double()
            solver["max_kkt"] = max(solver["max_kkt"], float(res.max()))
            solver["n_qp"] += N * S
            solver["max_iter_used"] = max(solver["max_iter_used"], iters)
            phi_nat = Dn_raw / yy.clamp_min(1e-300)
            solver["nested_violations"] += int((phi[:, 0] > phi_nat + cfg["qp"]["kkt_tol"]).sum())  # same tolerance as KKT
            solver["max_weight_minus_native"] = max(solver.get("max_weight_minus_native", -1e9), float((phi[:, 0] - phi_nat).max()))
            best = torch.argmin(phi, 1)
            ar = torch.arange(N)
            best_b = b[ar, best]
            best_e = pool.gather(1, sup[best])
            rec = {"doc": doc, "g": g, "nidx": nidx, "pool": pool, "yy": yy,
                   "D_native": Dn_raw / Elayer, "D_weight": phi[:, 0] * yy / Elayer, "D_oracle": phi[ar, best] * yy / Elayer,
                   "best_support": best, "best_b": best_b, "best_e": best_e, "kkt_max_token": res.max(1).values}
            if split == "train":
                rec.update({"G12": G12, "c12": c12})
            if split == "val":  # exhaustive cross-check of the PG solver
                ti = torch.from_numpy(req.exhaustive_token_idx(N, l, dims["L"], cfg))
                Ge = Gn[ti][:, sup[:, :, None], sup[:, None, :]].reshape(-1, k, k)
                ce = cn[ti][:, sup].reshape(-1, k)
                _, oe = req.exhaustive_simplex(Ge, ce)
                gap = (phi[ti].reshape(-1) - (oe + 1)).cpu()
                rec["exhaustive"] = {"tokens": ti, "n_qp": int(gap.numel()), "max_pg_minus_exh": float(gap.max()),
                                     "min_pg_minus_exh": float(gap.min())}
            if split == "test":  # candidate recall: unrestricted one-swap oracle over all E experts
                G64, c64 = torch.cat(G64r), torch.cat(c64r)
                ri = torch.nonzero(rmask).squeeze(1)
                n_r = len(ri)
                nat = nidx[ri]
                non = torch.stack([torch.tensor([e for e in range(E) if e not in set(row.tolist())]) for row in nat])
                sets = nat[:, None, :].repeat(1, k * (E - k), 1)
                for op in range(k):
                    sets[:, op * (E - k):(op + 1) * (E - k), op] = non
                gr = gd[ri]
                G64n = G64 * (gr * gr / yy[ri])[:, None, None]
                c64n = c64 * (gr / yy[ri])[:, None]
                a0 = torch.arange(n_r)[:, None, None, None]
                Gu = G64n[a0, sets[:, :, :, None], sets[:, :, None, :]].reshape(-1, k, k).to(ctx.dev)
                cu = c64n[torch.arange(n_r)[:, None, None], sets].reshape(-1, k).to(ctx.dev)
                _, pu, ru, _ = req.qp_batched(Gu, cu, cfg)
                pu = (pu + 1).view(n_r, -1).cpu()
                solver["max_kkt"] = max(solver["max_kkt"], float(ru.max()))
                solver["n_qp"] += int(ru.numel())
                bs = torch.argmin(pu, 1)
                op, col = bs // (E - k), bs % (E - k)
                swap_in = non[torch.arange(n_r), col]
                in_pool = (pool[ri][:, k:] == swap_in[:, None]).any(1)
                D_unres = torch.minimum(pu.min(1).values, phi[ri, 0]) * yy[ri] / Elayer
                rec["recall"] = {"tokens": ri, "swap_in": swap_in, "in_pool": in_pool, "D_unrestricted": D_unres,
                                 "recall_at_m": float(in_pool.double().mean()),
                                 "pool_minus_unrestricted_over_native": float((rec["D_oracle"][ri] - D_unres).sum() / rec["D_native"][ri].sum())}
            out[split] = rec
            log(f"label L{l} {split}: N={N} pooled oracle gain {float((rec['D_native'] - rec['D_oracle']).sum() / rec['D_native'].sum()):.4f} "
                f"maxKKT {float(res.max()):.2e}")
        out["E_layer"] = Elayer
        out["solver"] = solver
        out["digest"] = bank.digest
        del bank
        req.save_atomic(out, ctx.out(name))
        ctx.meta("label", f"L{l:02d}", t0, {"solver": solver})


# ====================================================================== capacity (preregistered futility)
def st_capacity(ctx):
    if ctx.done("capacity.json"):
        return log("capacity: exists")
    t0 = time.time()
    L = ctx.dims()["L"]
    num = den = 0.0
    per = []
    for l in range(L):
        v = ctx.need(f"labels_L{l:02d}.pt")["val"]
        a, b = float((v["D_native"] - v["D_oracle"]).sum()), float(v["D_native"].sum())
        num, den = num + a, den + b
        per.append(a / b)
    gain = num / den
    thr = ctx.cfg["thresholds"]["capacity_min"]
    res = {"pooled_val_oracle_gain": gain, "threshold": thr, "pass": gain >= thr, "per_layer": per,
           "rule": "(D_native - D_oracle)/D_native pooled over validation docs/layers/tokens >= 2%; else stop, FAIL"}
    req.save_atomic(res, ctx.out("capacity.json"))
    ctx.meta("capacity", "all", t0)
    log("capacity:", res["pass"], f"{gain:.4f}")


# ====================================================================== train
def st_train(ctx, layers):
    cap = ctx.need("capacity.json")
    if not cap["pass"]:
        return log("train: capacity precondition FAILED -> no estimator is trained (early stop)")
    cfg, dims = ctx.cfg, ctx.dims()
    k, E, m = dims["k"], dims["E"], ctx.m()
    tr = ctx.traces("train")
    for l in layers:
        name = f"est_L{l:02d}.pt"
        if ctx.done(name):
            log(f"train L{l}: exists")
            continue
        t0 = time.time()
        req.reset_peak()
        lab = ctx.need(f"labels_L{l:02d}.pt")
        lt = lab["train"]
        h, lg, _ = layer_tokens(tr, l)
        hf, r = h.float(), lg.float()
        Z = req.soft_label(lt["best_e"], lt["best_b"], E, cfg["smoothing"])
        lz = torch.log(Z)
        tgt = (lz - lz.mean(1, keepdim=True)) - (r.double() - r.double().mean(1, keepdim=True))
        est = {}
        for kind in ("E1", "E2"):
            X = req.feats(kind, hf, r, m).to(ctx.dev)
            W, b, lam = req.ridge_fit(X, tgt.to(ctx.dev), cfg["ridge_lambda_coef"])
            est[kind] = {"kind": "ridge", "feat": kind, "W": W.cpu(), "b": b.cpu(), "lambda": lam}
        X3 = req.feats("E3", hf, r, m)
        est["E3"] = {s: req.train_e3(X3, r, Z, s, l, cfg, ctx.dev) for s in cfg["seeds"]}
        est["GR"] = {s: req.train_gr(hf, r, lt["G12"], lt["c12"], lt["yy"], lt["pool"], lt["g"].float(), lab["E_layer"],
                                     k, s, l, cfg, ctx.dev) for s in cfg["seeds"]}
        est["cost"] = {"E1": req.est_cost(est["E1"], dims["H"], E, m), "E2": req.est_cost(est["E2"], dims["H"], E, m),
                       "E3": req.est_cost(est["E3"][cfg["seeds"][0]], dims["H"], E, m),
                       "GR": req.est_cost(est["GR"][cfg["seeds"][0]], dims["H"], E, m)}
        req.save_atomic(est, ctx.out(name))
        ctx.meta("train", f"L{l:02d}", t0)
        log(f"train L{l}: done in {time.time() - t0:.0f}s")


# ====================================================================== block-level evaluation
def arm_routes(lg, h, ests, k, norm, m, dev, chunk=4096):
    idx, w = [], []
    for s in range(0, lg.shape[0], chunk):
        x, r = h[s:s + chunk].to(dev), lg[s:s + chunk].to(dev)
        d = None if ests is None else req.est_delta(ests, x, r, m)
        i, ww = req.corrected_route(r, d, k, norm)
        idx.append(i.cpu()), w.append(ww.cpu())
    return torch.cat(idx), torch.cat(w)


def load_maxmean(idx, E):
    c = torch.bincount(idx.reshape(-1), minlength=E).double()
    return float(c.max() / c.mean())


@torch.no_grad()
def st_blockeval(ctx, split, layers):
    cfg, dims = ctx.cfg, ctx.dims()
    k, E, norm, m, seeds = dims["k"], dims["E"], dims["norm"], ctx.m(), cfg["seeds"]
    if not ctx.need("capacity.json")["pass"]:
        return log("blockeval: capacity FAIL -> nothing to evaluate")
    if split == "val":
        sel = None
    else:
        sel = ctx.need("selection.json")["selected"]
    ck = req.Ckpt(ctx.model_path())
    tr = ctx.traces(split)
    for l in layers:
        name = f"beval_{split}_L{l:02d}.pt"
        if ctx.done(name):
            log(f"blockeval {split} L{l}: exists")
            continue
        t0 = time.time()
        req.reset_peak()
        lab, est = ctx.need(f"labels_L{l:02d}.pt"), ctx.need(f"est_L{l:02d}.pt")
        ls = lab[split]
        h, lg, doc = layer_tokens(tr, l)
        nidx, nw, _, _ = req.route_native(lg, k, norm)
        arms = {}  # name -> {seed: (idx, w)}
        if split == "val":
            for kind in ("E1", "E2"):
                r = arm_routes(lg, h, est[kind], k, norm, m, ctx.dev)
                arms[kind] = {s: r for s in seeds}
            arms["E3"] = {s: arm_routes(lg, h, est["E3"][s], k, norm, m, ctx.dev) for s in seeds}
        else:
            if sel == "E3":
                arms["SEL"] = {s: arm_routes(lg, h, est["E3"][s], k, norm, m, ctx.dev) for s in seeds}
            else:
                r = arm_routes(lg, h, est[sel], k, norm, m, ctx.dev)
                arms["SEL"] = {s: r for s in seeds}
            arms["GR"] = {s: arm_routes(lg, h, est["GR"][s], k, norm, m, ctx.dev) for s in seeds}
            arms["RAND"], rates = {}, {}
            for s in seeds:
                rate = float(req.swapped(arms["SEL"][s][0], nidx).double().mean())
                n_sw = int(round(rate * len(nidx)))
                gen = torch.Generator().manual_seed(req.layer_seed(s, l, 20 + req.SPLIT_CODE[split]))
                i, w, _ = req.random_swap_route(lg, k, m, norm, n_sw, gen)
                arms["RAND"][s] = (i, w)
                rates[s] = {"target_rate": rate, "n_swapped": n_sw}
        bank = req.LayerBank(ck, l, dims, cfg, ctx.dev, teacher=True)
        check_codes(ctx, [bank.digest], [l])
        Dn = torch.zeros(len(nidx), dtype=torch.float64)
        D = {a: {s: torch.zeros(len(nidx), dtype=torch.float64) for s in v} for a, v in arms.items()}
        cache = {}
        for sl, yy, cv, G in req.layer_stats(bank, h, nidx, nw, cfg["chunk"]):
            Dn[sl] = req.quad_err(G, cv, yy, nidx[sl].to(G.device), nw[sl].to(G.device)).cpu()
            for a, v in arms.items():
                for s, (i, w) in v.items():
                    key = (id(i), sl.start)
                    if key not in cache:
                        cache[key] = req.quad_err(G, cv, yy, i[sl].to(G.device), w[sl].to(G.device)).cpu()
                    D[a][s][sl] = cache[key]
        del bank
        El = lab["E_layer"]
        Dn /= El
        for a in D:
            for s in D[a]:
                D[a][s] /= El
        out = {"layer": l, "split": split, "doc": doc, "D_native": Dn, "D_oracle": ls["D_oracle"], "D_weight": ls["D_weight"],
               "D_native_label_maxabsdiff": float((Dn - ls["D_native"]).abs().max()),
               "load_native": load_maxmean(nidx, E), "arms": {}}
        for a, v in arms.items():
            out["arms"][a] = {s: {"D": D[a][s], "swap_rate": float(req.swapped(i, nidx).double().mean()),
                                  "load_maxmean": load_maxmean(i, E), "k_active": int(i.shape[1])} for s, (i, w) in v.items()}
        if split != "val":
            out["rand_rate_match"] = rates
        req.save_atomic(out, ctx.out(name))
        ctx.meta("blockeval", f"{split}_L{l:02d}", t0)
        log(f"blockeval {split} L{l}: done in {time.time() - t0:.0f}s (Dn label diff {out['D_native_label_maxabsdiff']:.2e})")


# ====================================================================== select (preregistered rule)
def st_select(ctx):
    if ctx.find("selection.json"):
        return log("select: selection.json exists (frozen; never overwritten)")
    t0 = time.time()
    L, seeds = ctx.dims()["L"], ctx.cfg["seeds"]
    num = {e: 0.0 for e in req.ESTIMATORS}
    den = 0.0
    per_seed = {e: {s: 0.0 for s in seeds} for e in req.ESTIMATORS}
    for l in range(L):
        b = ctx.need(f"beval_val_L{l:02d}.pt")
        den += float((b["D_native"] - b["D_oracle"]).sum())
        for e in req.ESTIMATORS:
            Ds = [b["arms"][e][s]["D"] for s in seeds]
            num[e] += float((b["D_native"] - torch.stack(Ds).mean(0)).sum())
            for s, d in zip(seeds, Ds):
                per_seed[e][s] += float((b["D_native"] - d).sum())
    F = {e: num[e] / den for e in req.ESTIMATORS}
    best = max(req.ESTIMATORS, key=lambda e: (F[e], -req.ESTIMATORS.index(e)))
    res = {"rule": "highest validation F (seed-pooled per-token means for E3); ties -> E1<E2<E3", "F_val": F,
           "F_val_per_seed": {e: {s: v / den for s, v in per_seed[e].items()} for e in per_seed}, "selected": best,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    req.save_atomic(res, ctx.out("selection.json"))
    ctx.meta("select", "all", t0)
    log("select:", best, F)


# ====================================================================== deploy (suffix NLL)
def st_deploy(ctx, split, shard):
    i, n = parse_shard(shard)
    name = f"deploy_{split}_{i}of{n}.pt"
    if ctx.done(name):
        return log(f"deploy {split} {i}/{n}: exists")
    if not ctx.need("capacity.json")["pass"]:
        return log("deploy: capacity FAIL -> nothing to deploy")
    t0 = time.time()
    req.reset_peak()
    pf, cfg, dims = ctx.preflight_ok(), ctx.cfg, ctx.dims()
    sel, seeds, L, m = ctx.need("selection.json")["selected"], cfg["seeds"], dims["L"], ctx.m()
    ests = [ctx.need(f"est_L{l:02d}.pt") for l in range(L)]
    sp = ctx.need("splits.pt")[split]
    docs = [d for d in range(sp["ids"].shape[0]) if d % n == i]
    model, _, _ = req.load_model_split(ctx.model_path())
    req.apply_fp16_policy(model, pf["pfp16"]["policy"])
    check_codes(ctx, req.quantize_live(model, cfg))
    res = {"split": split, "docs": docs, "selected": sel, "nll": {}, "counters": {}}
    res["nll"]["native"] = [req.suffix_mean(req.doc_nll(model, sp["ids"][d]), cfg) for d in docs]
    with req.Patch(model, dims, None, m) as P:  # patched forward with delta=None must reproduce native
        nll0 = req.suffix_mean(req.doc_nll(model, sp["ids"][docs[0]]), cfg)
    res["patched_native_absdiff_doc0"] = abs(nll0 - res["nll"]["native"][0])
    res["counters"]["patched_native"] = P.counter
    plan = []
    if sel == "E3":
        plan += [(f"SEL_{s}", [e["E3"][s] for e in ests]) for s in seeds]
    else:
        plan += [("SEL_det", [e[sel] for e in ests])]
    plan += [(f"GR_{s}", [e["GR"][s] for e in ests]) for s in seeds]
    for arm, el in plan:
        with req.Patch(model, dims, el, m) as P:
            res["nll"][arm] = [req.suffix_mean(req.doc_nll(model, sp["ids"][d]), cfg) for d in docs]
        res["counters"][arm] = P.counter
        log(f"deploy {split} {arm}: mean dNLL {np.mean(np.array(res['nll'][arm]) - np.array(res['nll']['native'])):+.5f}")
    res["k"] = dims["k"]
    req.save_atomic(res, ctx.out(name))
    ctx.meta("deploy", f"{split}_{i}of{n}", t0)


def load_deploy(ctx, split):
    files = ctx.shard_set(f"deploy_{split}")
    parts = [req.load_any(f) for f in files]
    n = ctx.need("splits.pt")[split]["ids"].shape[0]
    docs = sum([p["docs"] for p in parts], [])
    if sorted(docs) != list(range(n)):
        raise Missing(f"deploy_{split}: incomplete shards")
    arms = parts[0]["nll"].keys()
    nll = {a: np.zeros(n) for a in arms}
    for p in parts:
        for a in arms:
            nll[a][p["docs"]] = p["nll"][a]
    counters = {}
    for p in parts:
        for a, c in p["counters"].items():
            t = counters.setdefault(a, {"tokens": 0, "expert_evals": 0, "swapped": 0})
            for kk in t:
                t[kk] += c[kk]
    return {"nll": nll, "counters": counters, "selected": parts[0]["selected"], "k": parts[0]["k"],
            "patched_native_absdiff": max(p["patched_native_absdiff_doc0"] for p in parts)}


# ====================================================================== aggregate (gate)
def per_doc(ctx, split, n_docs):
    """Per-document sums over layers/tokens: native, oracle, weight, and per-arm per-seed learned D; per-layer sums."""
    L, seeds = ctx.dims()["L"], ctx.cfg["seeds"]
    acc = {"nat": np.zeros(n_docs), "orc": np.zeros(n_docs), "wgt": np.zeros(n_docs)}
    arm, layer_rows, swap = {}, [], {}
    for l in range(L):
        b = ctx.need(f"beval_{split}_L{l:02d}.pt")
        d = b["doc"].numpy()
        add = lambda key, v: np.add.at(acc[key], d, v.numpy())  # noqa: E731
        add("nat", b["D_native"]), add("orc", b["D_oracle"]), add("wgt", b["D_weight"])
        row = {"layer": l, "D_native": float(b["D_native"].sum()), "D_oracle": float(b["D_oracle"].sum()),
               "D_weight": float(b["D_weight"].sum()), "load_native": b["load_native"],
               "D_native_label_maxabsdiff": b["D_native_label_maxabsdiff"]}
        for a, v in b["arms"].items():
            for s, r in v.items():
                arr = arm.setdefault(a, {}).setdefault(s, np.zeros(n_docs))
                np.add.at(arr, d, r["D"].numpy())
                swap.setdefault(a, {}).setdefault(s, []).append(r["swap_rate"])
            row[f"{a}_D_seedmean"] = float(np.mean([r["D"].sum().item() for r in v.values()]))
            row[f"{a}_swap_rate"] = float(np.mean([r["swap_rate"] for r in v.values()]))
            row[f"{a}_load_maxmean"] = float(np.mean([r["load_maxmean"] for r in v.values()]))
            row[f"{a}_k_active"] = min(r["k_active"] for r in v.values())
        den = row["D_native"] - row["D_oracle"]
        for a in b["arms"]:
            row[f"{a}_F"] = (row["D_native"] - row[f"{a}_D_seedmean"]) / den if den > 0 else float("nan")
        layer_rows.append(row)
    return acc, arm, layer_rows, swap


def st_aggregate(ctx):
    t0 = time.time()
    cfg, a = ctx.cfg, ctx.a
    d = ctx.work
    pf = ctx.need("preflight.json")
    spec_sha = sha256_file(SPEC) if os.path.exists(SPEC) else None
    M = {"spec_sha256_preregistration": spec_sha, "spec": cfg["spec"], "smoke": ctx.smoke, "z03": pf.get("z03"),
         "secondary_label": "Entries under measured.secondary_* are NOT part of gate L-REQ-1."}
    arts = ["preflight.json"]
    crit_valid = [{"id": "V-Z03", "desc": "Z03 G2 gate evidence present with status PASS", "passed": bool(pf["z03"]["ok"])}]
    if pf["z03"]["ok"]:
        M["preflight"] = {k: pf[k] for k in ("config", "p1", "p2", "p3", "pfp16", "codes_ckpt_equals_live") if k in pf}
        M["preflight"]["p1_max_rel_err"] = max(pf["p1_teacher"]["max_rel_err"], pf["p1_student"]["max_rel_err"])
        crit_valid += [
            {"id": "P1", "desc": "hooked fp16 MoE block output == module output (rel<=1e-3); routes identical except ties",
             "passed": bool(pf["p1"]["pass"])},
            {"id": "P2", "desc": "fp16 suffix NLL on 16 docs finite and P-fp16 holds", "passed": bool(pf["p2"]["pass"] and pf["pfp16"]["pass"])},
        ]
    if not pf["pass"]:
        if "p3" in pf:
            crit_valid.append({"id": "P3", "desc": "peak memory <= 14 GB per GPU", "passed": bool(pf["p3"]["pass"])})
        return finish(ctx, "BLOCKED", crit_valid, M, "Preflight failed: " + "; ".join(pf["blocked_reasons"]), arts)
    # ---- validity checks over all stages (BLOCKED if unmet)
    metas = [json.load(open(p)) for p in ctx.find_all("*__*.json") if "/meta/" in p.replace("\\", "/")]
    lim = cfg["thresholds"]["p3_peak_gb"]
    peaks = {f"{x['stage']}:{x['key']}": x["peak_mem"] for x in metas}
    p3_all = all(v["reserved_gb"] <= lim for pm in peaks.values() for v in pm.values())
    M["p3_peak_reserved_gb_by_stage"] = {k: {g: round(v["reserved_gb"], 3) for g, v in pm.items()} for k, pm in peaks.items()}
    M["timings_s"] = {f"{x['stage']}:{x['key']}": x["seconds"] for x in metas}
    crit_valid.append({"id": "P3", "desc": "peak memory <= 14 GB per GPU in every GPU stage", "passed": p3_all})
    sj = ctx.need("splits.json")
    M["splits"] = {"disjoint": sj["disjoint"], "info": sj["info"], "data_files": sj["data_files"]}
    crit_valid.append({"id": "V-SPLIT", "desc": "document-level splits disjoint (text hash + window hash)", "passed": bool(sj["disjoint"]["all"])})
    L = ctx.dims()["L"]
    try:
        labs = [ctx.need(f"labels_L{l:02d}.pt") for l in range(L)]
    except Missing as e:
        raise SystemExit(f"aggregate: missing artifact {e} (run the label stage first)")
    max_kkt = max(x["solver"]["max_kkt"] for x in labs)
    exh = max(x["val"]["exhaustive"]["max_pg_minus_exh"] for x in labs)
    exh_min = min(x["val"]["exhaustive"]["min_pg_minus_exh"] for x in labs)
    nested = sum(x["solver"]["nested_violations"] for x in labs)
    n_exh = sum(x["val"]["exhaustive"]["n_qp"] for x in labs)
    M["oracle_solver"] = {"max_kkt_residual": max_kkt, "n_qp": sum(x["solver"]["n_qp"] for x in labs),
                          "exhaustive_tokens": sum(len(x["val"]["exhaustive"]["tokens"]) for x in labs),
                          "exhaustive_qp": n_exh, "max_pg_minus_exhaustive": exh, "min_pg_minus_exhaustive": exh_min,
                          "nested_violations": nested}
    tol = cfg["qp"]["kkt_tol"]
    crit_valid.append({"id": "V-QP", "desc": f"oracle QP KKT residual <= {tol} on every solve; PG within {tol} of exhaustive "
                       "optimum on the cross-check tokens; D_oracle<=D_weight<=D_native", "passed": max_kkt <= tol and exh <= tol and nested == 0})
    route_mm = {}
    for s in req.SPLITS:
        route_mm[s] = sum(ctx.traces(s)["route_mismatch"])
    M["trace_route_mismatch_module_vs_recomputed"] = route_mm
    crit_valid.append({"id": "V-ROUTE", "desc": "trace: native routes recomputed from captured logits == module routes",
                       "passed": sum(route_mm.values()) == 0})
    digs = {x["digest"] for x in labs}
    codes_ok = [x["digest"] for x in labs] == ctx.codes()
    arts += ["splits.json", "codes_manifest.json", "byte_report.json"]
    M["bytes"] = {k: v for k, v in ctx.need("byte_report.json").items() if k != "per_matrix"}
    # ---- oracle measurements (reported)
    cap = ctx.need("capacity.json")
    M["capacity"] = cap
    arts.append("capacity.json")
    rec = [x["test"]["recall"] for x in labs]
    M["recall"] = {"recall_at_m_mean_over_layers": float(np.mean([r["recall_at_m"] for r in rec])),
                   "per_layer_recall_at_m": [r["recall_at_m"] for r in rec], "m": ctx.m(),
                   "pool_minus_unrestricted_over_native_per_layer": [r["pool_minus_unrestricted_over_native"] for r in rec],
                   "n_tokens_per_layer": len(rec[0]["tokens"])}
    for s in ("val", "test", "shift"):
        Dn = sum(float(x[s]["D_native"].sum()) for x in labs)
        Dw = sum(float(x[s]["D_weight"].sum()) for x in labs)
        Do = sum(float(x[s]["D_oracle"].sum()) for x in labs)
        M[f"oracle_decomposition_{s}"] = {"reweight_only_gain_over_native": (Dn - Dw) / Dn, "exchange_increment_over_native": (Dw - Do) / Dn,
                                          "total_oracle_gain_over_native": (Dn - Do) / Dn, "label": "oracle upper bound — never a method"}
    if any(not c["passed"] for c in crit_valid):
        return finish(ctx, "BLOCKED", crit_valid, M, "A preregistered validity check failed (see criteria).", arts)
    cap_crit = {"id": "L04-CAP", "desc": "capacity precondition: pooled validation oracle gain (D_native-D_oracle)/D_native >= 2%",
                "passed": bool(cap["pass"])}
    if not cap["pass"]:
        return finish(ctx, "FAIL", crit_valid + [cap_crit], M,
                      "FAIL (no oracle capacity): preregistered futility rule; no estimator trained. REQ retired, L07 pruned.", arts)
    # ---- selection, block-level test, deployment
    sel = ctx.need("selection.json")
    arts.append("selection.json")
    M["selection"] = sel
    est0 = ctx.need("est_L00.pt")
    M["estimator_cost"] = est0["cost"]
    seeds = cfg["seeds"]
    sp = ctx.need("splits.pt")
    clusters = {s: sp[s]["cluster"] for s in ("test", "shift")}
    rows_csv, layer_csv = [], []
    res = {}
    for split in ("test", "shift"):
        n = sp[split]["ids"].shape[0]
        acc, arm, lrows, swap = per_doc(ctx, split, n)
        dep = load_deploy(ctx, split)
        tr = ctx.traces(split)
        nll_t = np.array([req.suffix_mean(tr["nll_teacher"][j], cfg) for j in range(n)])
        den = acc["nat"] - acc["orc"]
        lrn = {s: acc["nat"] - arm["SEL"][s] for s in seeds}
        num = np.mean([lrn[s] for s in seeds], 0)
        cl = None if split == "test" else clusters[split]
        F, Fci = req.boot_ratio(num, den, cfg, cl)
        Fs = {s: float(lrn[s].sum() / den.sum()) for s in seeds}
        diff_rand = np.mean([arm["RAND"][s] - arm["SEL"][s] for s in seeds], 0)
        dr, drci = req.boot_mean(diff_rand, cfg, cl)
        sel_arms = [f"SEL_{s}" for s in seeds] if dep["selected"] == "E3" else ["SEL_det"]
        dnll = np.mean([dep["nll"][x] for x in sel_arms], 0) - dep["nll"]["native"]
        dn, dnci = req.boot_mean(dnll, cfg, cl)
        Fr, Frci = req.boot_ratio(np.mean([acc["nat"] - arm["RAND"][s] for s in seeds], 0), den, cfg, cl)
        # secondary (Z04) gate-retraining control
        Fg, Fgci = req.boot_ratio(np.mean([acc["nat"] - arm["GR"][s] for s in seeds], 0), den, cfg, cl)
        dg, dgci = req.boot_mean(np.mean([arm["GR"][s] - arm["SEL"][s] for s in seeds], 0), cfg, cl)
        gnll = np.mean([dep["nll"][f"GR_{s}"] for s in seeds], 0) - dep["nll"]["native"]
        lg_minus_gr_nll = np.mean([dep["nll"][x] for x in sel_arms], 0) - np.mean([dep["nll"][f"GR_{s}"] for s in seeds], 0)
        gn, gnci = req.boot_mean(gnll, cfg, cl)
        lgn, lgnci = req.boot_mean(lg_minus_gr_nll, cfg, cl)
        res[split] = {
            "F": F, "F_ci95": Fci, "F_per_seed": Fs, "learned_minus_random_gain_per_doc": dr, "learned_minus_random_ci95": drci,
            "random_swap_F": Fr, "random_swap_F_ci95": Frci,
            "dNLL_learned_minus_native": dn, "dNLL_ci95": dnci,
            "dNLL_per_seed": {x: float(np.mean(np.array(dep["nll"][x]) - dep["nll"]["native"])) for x in sel_arms},
            "nll_native_quant": float(np.mean(dep["nll"]["native"])), "nll_fp16_teacher": float(np.mean(nll_t)),
            "excess_nll_native_quant": float(np.mean(np.array(dep["nll"]["native"]) - nll_t)),
            "oracle_gap_uncaptured_fraction": 1 - F,
            "swap_rate_mean": {a2: float(np.mean([np.mean(v) for v in swap[a2].values()])) for a2 in swap},
            "deploy_counters": dep["counters"], "patched_native_absdiff": dep["patched_native_absdiff"],
            "per_layer": lrows,
            "secondary_gate_retrain": {"F": Fg, "F_ci95": Fgci, "learned_minus_GR_gain_per_doc": dg, "ci95": dgci,
                                       "dNLL_GR_minus_native": gn, "dNLL_GR_ci95": gnci,
                                       "dNLL_learned_minus_GR": lgn, "dNLL_learned_minus_GR_ci95": lgnci},
        }
        for j in range(n):
            r = {"split": split, "doc": j, "cluster": sp[split]["cluster"][j], "D_native": acc["nat"][j], "D_oracle": acc["orc"][j],
                 "D_weight": acc["wgt"][j], "nll_native": dep["nll"]["native"][j], "nll_fp16_teacher": nll_t[j]}
            for a2 in arm:
                for s in seeds:
                    r[f"D_{a2}_{s}"] = arm[a2][s][j]
            for x in dep["nll"]:
                r[f"nll_{x}"] = dep["nll"][x][j]
            rows_csv.append(r)
        for r in lrows:
            layer_csv.append(dict(r, split=split))
    for name, rows in (("per_doc_metrics.csv", rows_csv), ("per_layer_metrics.csv", layer_csv)):
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(d, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        arts.append(name)
    t, th = res["test"], cfg["thresholds"]
    dep_t = load_deploy(ctx, "test")
    k = dep_t["k"]
    k_ok = all(c["expert_evals"] == k * c["tokens"] for c in dep_t["counters"].values()) and \
        all(r.get("SEL_k_active", k) == k for r in t["per_layer"])
    crit = crit_valid + [cap_crit,
        {"id": "L04-C1", "desc": f"F >= {th['F_min']} and 95% CI of F excludes 0 (seed-pooled per-doc means; doc bootstrap); "
         "point F > 0 in 3/3 seeds", "passed": bool(t["F"] >= th["F_min"] and t["F_ci95"][0] > 0 and all(v > 0 for v in t["F_per_seed"].values()))},
        {"id": "L04-C2", "desc": "learned layer gain > random legal swap gain (95% CI lower bound of difference > 0)",
         "passed": bool(t["learned_minus_random_ci95"][0] > 0)},
        {"id": "L04-C3", "desc": f"suffix NLL (pos 256-511, all {L} layers deployed) learned - native quantised: 95% CI upper <= +{th['nll_noninf_nats']}",
         "passed": bool(t["dNLL_ci95"][1] <= th["nll_noninf_nats"])},
        {"id": "L04-C4", "desc": "active k preserved; no extra expert evaluation; expert codes/hashes unchanged in every stage",
         "passed": bool(k_ok and codes_ok and len(digs) == L)}]
    M["test_in_domain"] = {kk: v for kk, v in t.items() if kk != "secondary_gate_retrain"}
    M["domain_shift_reported"] = {kk: v for kk, v in res["shift"].items() if kk != "secondary_gate_retrain"}
    z04 = t["secondary_gate_retrain"]
    M["secondary_z04_gate_retraining_control"] = {
        "label": "SECONDARY ANALYSIS (Z04 NOVELTY_DECISION_V02 REQ revision) — not part of preregistered gate L-REQ-1",
        "test": z04, "shift": res["shift"]["secondary_gate_retrain"],
        "z04_retire_condition_met": bool(t["F"] < th["F_min"] or z04["ci95"][0] <= 0),
        "z04_rule": "retire REQ if best bounded estimator captures < preregistered fraction of oracle gap, or does not beat the "
                    "gate-retraining control (here: 95% CI lower bound of learned-minus-GR block gain <= 0)"}
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    why = ("All preregistered criteria hold." if status == "PASS" else
           "At least one preregistered criterion failed; FAIL retires REQ and prunes L07.")
    return finish(ctx, status, crit, M, why, arts)


def finish(ctx, status, crit, M, rationale, arts):
    d = ctx.work
    M["stage_aggregate_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    spec_sha = M.get("spec_sha256_preregistration")
    write_manifest(d, ctx.job, ["L01", "Z03", "Z04"], ctx.cfg,
                   {"spec_path": SPEC, "spec_sha256": spec_sha, "z04_decision": Z04_DECISION, "stage": "aggregate",
                    "inputs": ctx.inputs})
    if ctx.smoke:
        rationale = "SMOKE (tiny random model, CPU) — code-path test only, NOT evidence. " + rationale
    write_report(ctx, status, crit, M, rationale)
    g = write_gate(d, ctx.job, "L-REQ-1 — REQ oracle-to-learned-router gap", status, crit, M, rationale,
                   arts + ["report.md", "job_manifest.json"])
    log("GATE", status)
    return g


def _f(x, p=4):
    return "n/a" if x is None else (f"{x:.{p}f}" if isinstance(x, float) else str(x))


def write_report(ctx, status, crit, M, rationale):
    L = []
    L.append(f"# L04 — REQ oracle-to-learned-router gap test (gate L-REQ-1): **{status}**\n")
    if ctx.smoke:
        L.append("> SMOKE RUN on a tiny random OLMoE config (CPU). Not evidence.\n")
    L.append(f"Spec: {ctx.cfg['spec']} (sha256 `{M.get('spec_sha256_preregistration')}`). {rationale}\n")
    L.append("## Criteria\n")
    for c in crit:
        L.append(f"- **{c['id']}** {'PASS' if c['passed'] else 'FAIL'} — {c['desc']}")
    t = M.get("test_in_domain")
    if t:
        L.append("\n## Primary (in-domain test, C4 validation, 128 docs)\n")
        L.append(f"- Selected estimator: **{M['selection']['selected']}** (validation F: "
                 + ", ".join(f"{k}={v:.4f}" for k, v in M["selection"]["F_val"].items()) + ")")
        L.append(f"- F = {t['F']:.4f}, 95% CI [{t['F_ci95'][0]:.4f}, {t['F_ci95'][1]:.4f}]; per seed "
                 + ", ".join(f"{s}: {v:.4f}" for s, v in t["F_per_seed"].items()))
        L.append(f"- Random legal swap F = {t['random_swap_F']:.4f}; learned − random gain/doc = {t['learned_minus_random_gain_per_doc']:.5g} "
                 f"CI [{t['learned_minus_random_ci95'][0]:.5g}, {t['learned_minus_random_ci95'][1]:.5g}]")
        L.append(f"- Suffix ΔNLL (learned − native quantised) = {t['dNLL_learned_minus_native']:+.5f} nats/token, "
                 f"CI [{t['dNLL_ci95'][0]:+.5f}, {t['dNLL_ci95'][1]:+.5f}]")
        L.append(f"- NLL fp16 teacher {t['nll_fp16_teacher']:.4f}, native W3 {t['nll_native_quant']:.4f} (excess {t['excess_nll_native_quant']:+.4f})")
        L.append(f"- Swap rates: {json.dumps({k: round(v, 4) for k, v in t['swap_rate_mean'].items()})}; uncaptured oracle gap 1−F = {t['oracle_gap_uncaptured_fraction']:.4f}")
        s = M["domain_shift_reported"]
        L.append("\n## Reported (not gate)\n")
        L.append(f"- Domain shift (wikitext-2 val, article clusters): F = {s['F']:.4f} CI [{s['F_ci95'][0]:.4f}, {s['F_ci95'][1]:.4f}], "
                 f"ΔNLL {s['dNLL_learned_minus_native']:+.5f} CI [{s['dNLL_ci95'][0]:+.5f}, {s['dNLL_ci95'][1]:+.5f}]")
        L.append("- Per-layer F (test): " + ", ".join(f"L{r['layer']}={_f(r.get('SEL_F'), 3)}" for r in t["per_layer"]))
        L.append("- Load max/mean (test, native → selected): " + ", ".join(
            f"L{r['layer']} {r['load_native']:.2f}→{r.get('SEL_load_maxmean', float('nan')):.2f}" for r in t["per_layer"]))
        z = M["secondary_z04_gate_retraining_control"]
        L.append("\n## SECONDARY — Z04 gate-retraining control (NOT part of gate L-REQ-1)\n")
        L.append(f"- GR control F = {z['test']['F']:.4f} CI [{z['test']['F_ci95'][0]:.4f}, {z['test']['F_ci95'][1]:.4f}]; "
                 f"learned − GR gain/doc {z['test']['learned_minus_GR_gain_per_doc']:.5g} CI [{z['test']['ci95'][0]:.5g}, {z['test']['ci95'][1]:.5g}]; "
                 f"ΔNLL GR−native {z['test']['dNLL_GR_minus_native']:+.5f}")
        L.append(f"- Z04 retire condition met: **{z['z04_retire_condition_met']}**")
    for s in ("val", "test", "shift"):
        o = M.get(f"oracle_decomposition_{s}")
        if o:
            L.append(f"- Oracle (upper bound, never a method) {s}: reweight-only {o['reweight_only_gain_over_native']:.4f}, "
                     f"exchange increment {o['exchange_increment_over_native']:.4f}, total {o['total_oracle_gain_over_native']:.4f} of D_native")
    if "recall" in M:
        L.append(f"- recall@{M['recall']['m']} (mean over layers) {M['recall']['recall_at_m_mean_over_layers']:.4f}; "
                 f"pool−unrestricted oracle gap/D_native per layer: " + ", ".join(f"{x:.4f}" for x in M["recall"]["pool_minus_unrestricted_over_native_per_layer"]))
    if "capacity" in M:
        L.append(f"- Capacity precondition: pooled val oracle gain {M['capacity']['pooled_val_oracle_gain']:.4f} (≥ {M['capacity']['threshold']})")
    if "oracle_solver" in M:
        L.append(f"- Oracle solver: {json.dumps(M['oracle_solver'])}")
    if "bytes" in M:
        b = M["bytes"]
        L.append(f"- Bytes: quantised model {b['quantised_model_bytes']:,} vs fp16 {b['fp16_model_bytes']:,}; routed-expert totals {json.dumps(b['totals_routed_experts'])}")
    if "timings_s" in M:
        L.append("\n## Timings (s) / peak memory\n")
        L.append("```\n" + json.dumps(M["timings_s"], indent=0) + "\n```")
    open(os.path.join(ctx.work, "report.md"), "w").write("\n".join(L) + "\n")


# ====================================================================== main
def st_all(ctx):
    L = ctx.dims()["L"]
    st_prepare(ctx)
    st_preflight(ctx)
    if not ctx.need("preflight.json")["pass"]:
        return st_aggregate(ctx)
    for s in req.SPLITS:
        st_trace(ctx, s, "0/1")
    st_label(ctx, range(L))
    st_capacity(ctx)
    if not ctx.need("capacity.json")["pass"]:
        return st_aggregate(ctx)
    st_train(ctx, range(L))
    st_blockeval(ctx, "val", range(L))
    st_select(ctx)
    st_blockeval(ctx, "test", range(L))
    st_blockeval(ctx, "shift", range(L))
    st_deploy(ctx, "test", "0/1")
    st_deploy(ctx, "shift", "0/1")
    return st_aggregate(ctx)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "preflight", "trace", "label", "capacity", "train", "blockeval", "select",
                                      "deploy", "aggregate", "all"])
    ap.add_argument("--work", help="artifact/evidence dir (default runs/L04[_SMOKE]/work)")
    ap.add_argument("--inputs", nargs="*", help="extra read-only dirs searched recursively for earlier artifacts")
    ap.add_argument("--assets", help="extra asset root (model dir + data), prepended to /kaggle/input search")
    ap.add_argument("--z03", help="path to Z03 gate_evidence.json (must be PASS, else BLOCKED)")
    ap.add_argument("--split", choices=list(req.SPLITS))
    ap.add_argument("--shard", default="0/1", help="i/n doc shard (trace, deploy)")
    ap.add_argument("--layers", default="all", help="a:b layer range (label, train, blockeval)")
    ap.add_argument("--device", help="device for label/train/blockeval (default cuda:0 or cpu)")
    ap.add_argument("--force", action="store_true", help="recompute even if artifact exists (never for selection.json)")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU code-path test (scaled counts); never evidence")
    a = ap.parse_args(argv)
    lm.set_deterministic(0)
    ctx = Ctx(a)
    L = None
    if a.stage in ("label", "train", "blockeval"):
        L = parse_layers(a.layers, ctx.dims()["L"])
    if a.stage in ("trace", "deploy", "blockeval") and not a.split:
        ap.error("--split required")
    try:
        {"prepare": lambda: st_prepare(ctx), "preflight": lambda: st_preflight(ctx),
         "trace": lambda: st_trace(ctx, a.split, a.shard), "label": lambda: st_label(ctx, L),
         "capacity": lambda: st_capacity(ctx), "train": lambda: st_train(ctx, L),
         "blockeval": lambda: st_blockeval(ctx, a.split, L), "select": lambda: st_select(ctx),
         "deploy": lambda: st_deploy(ctx, a.split, a.shard), "aggregate": lambda: st_aggregate(ctx),
         "all": lambda: st_all(ctx)}[a.stage]()
    except Missing as e:
        raise SystemExit(f"missing prerequisite artifact: {e}")


if __name__ == "__main__":
    main()
