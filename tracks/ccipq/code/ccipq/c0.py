"""C0-02: source-stratified benchmark build + leak audit, synthetic estimator validation on dev worlds (lambda
selection), and LLM measurability of the source modes on the DEV split only (FP teacher, CPU allowed)."""
import gzip
import json
import os
import time

import numpy as np

from . import bench, c1, llm
from .common import write_json, sha256_file, append_jsonl

MEAS_PAIRS = 48          # pairs per stratum on dev (<= 96 prompts, PREREG C-G1 item 3)
REQ_CALIB_PAIRS = 1024
REQ_EVAL_PAIRS = 32


def _find(cfg, key, rel, kind):
    p = cfg.get(key)
    if p and os.path.exists(p):
        return p
    import lmio
    return lmio.find_data(rel) if kind == "data" else lmio.find_model(rel)


def run_c0_02(cfg, out, run_worlds):
    t0 = time.time()
    timings, extra = {}, {}
    # ---------------- benchmark
    cf_path = _find(cfg, "cf_path", bench.CF_FILE, "data")
    items = None
    if cf_path is None:
        write_json(os.path.join(out, "bench_audit.json"), {"status": "BLOCKED", "reason": "CounterFact missing"})
    else:
        sha = sha256_file(cf_path)
        if sha != bench.CF_SHA256:
            write_json(os.path.join(out, "bench_audit.json"), {"status": "INVALID", "reason": f"sha mismatch {sha}"})
        else:
            cf = bench.load_cf(cf_path)
            items, aud = bench.build(cf)
            aud.update(status="OK", cf_sha256=sha, n_items=len(items))
            write_json(os.path.join(out, "bench_audit.json"), aud)
            with gzip.open(os.path.join(out, "bench_manifest.jsonl.gz"), "wt") as f:
                for it in items:
                    f.write(json.dumps({k: it[k] for k in ("id", "pair_id", "stratum", "split", "prompt_sha", "y",
                                                           "wrapper", "relation_id")}) + "\n")
            with open(os.path.join(out, "bench_examples.json"), "w") as f:
                ex = {}
                for it in items:
                    k = f"{it['split']}:{it['stratum']}"
                    if len(ex.setdefault(k, [])) < 2:
                        ex[k].append({x: it[x] for x in ("id", "prompt", "cands", "y")})
                json.dump(ex, f, indent=1)
    timings["bench_s"] = round(time.time() - t0, 1)
    # ---------------- synthetic estimator validation (dev worlds only)
    if not cfg.get("skip_synth"):
        seeds = c1.DEV_SEEDS if not cfg.get("smoke") else [11]
        sub = os.path.join(out, "lam")
        os.makedirs(sub, exist_ok=True)
        run_worlds(seeds, sub, "devlam", None, int(cfg.get("workers", 3)))
        lam = select_lambda(os.path.join(sub, "lamsel.jsonl"))
        write_json(os.path.join(out, "lam_selection.json"), lam)
        os.replace(os.path.join(sub, "lamsel.jsonl"), os.path.join(out, "lamsel.jsonl"))
        for f in os.listdir(sub):
            os.remove(os.path.join(sub, f))
        os.rmdir(sub)
        run_worlds(seeds, out, "dev", lam["lam"], int(cfg.get("workers", 3)))
        extra["lam"] = lam["lam"]
    timings["synth_s"] = round(time.time() - t0 - timings["bench_s"], 1)
    # ---------------- LLM measurability on dev split (FP teacher)
    t1 = time.time()
    mp = _find(cfg, "model_path", "Qwen/Qwen2.5-0.5B-Instruct", "model")
    if items is None or mp is None or cfg.get("skip_llm"):
        write_json(os.path.join(out, "measurability.json"),
                   {"status": "BLOCKED", "reason": "no benchmark" if items is None else "model unavailable/skipped"})
    else:
        write_json(os.path.join(out, "measurability.json"), measurability(items, mp, out, cfg))
    timings["meas_s"] = round(time.time() - t1, 1)
    return timings, extra


def select_lambda(path):
    rows = [json.loads(x) for x in open(path)]
    lam, table = {}, {}
    for probe in sorted({r["probe"] for r in rows}):
        m = {}
        for r in rows:
            if r["probe"] == probe:
                m.setdefault(r["lam"], []).append(r["mean_ce"])
        table[probe] = {str(k): float(np.mean(v)) for k, v in m.items()}
        lam[probe] = float(min(m, key=lambda k: (np.mean(m[k]), k)))
    return {"lam": lam, "mean_ce": table, "rule": "argmin mean cross-fitted CE over dev cells at n=512"}


def measurability(items, model_path, out, cfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(int(cfg.get("torch_threads", 2)))
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32).eval()
    res = {"status": "OK", "model_path_basename": os.path.basename(model_path.rstrip("/")), "strata": {}}
    split_pairs = {}
    for it in items:
        split_pairs.setdefault((it["split"], it["stratum"]), set()).add(it["pair_id"])
    n_pairs = MEAS_PAIRS if not cfg.get("smoke") else 2
    # P<->X counterfactual pairs span two strata (PREREG v1.1 fix): measured as one group, eligibility per pair
    for grp in (("P", "X"), ("C",), ("M",)):
        dev = [it for it in items if it["split"] == "dev" and it["stratum"] in grp]
        pids = sorted({it["pair_id"] for it in dev}, key=lambda p: bench.sha16("meas:" + p))[:n_pairs]
        sel = [it for it in dev if it["pair_id"] in set(pids)]
        S, N = llm.score_items(model, tok, sel, batch=8)
        correct = (S.argmax(1) == np.array([it["y"] for it in sel]))
        for it, s_, n_, c_ in zip(sel, S, N, correct):
            append_jsonl(os.path.join(out, "meas_scores.jsonl"), {"id": it["id"], "stratum": it["stratum"],
                                                                  "y": it["y"], "S": s_.tolist(), "N": n_.tolist(),
                                                                  "correct": bool(c_)})
        byp = {}
        for it, c_ in zip(sel, correct):
            byp.setdefault(it["pair_id"], []).append(bool(c_))
        elig = float(np.mean([all(v) and len(v) == 2 for v in byp.values()]))
        for st in grp:
            m = np.array([it["stratum"] == st for it in sel])
            y = np.array([it["y"] for it in sel])[m]
            nll = llm.model_nll(S[m], y)
            k = int(correct[m].sum())
            n_calib_pairs = len(split_pairs[("calib", st)])
            n_eval_pairs = len(split_pairs[("eval", st)])
            res["strata"][st] = {
                "n_prompts": int(m.sum()), "acc": k / int(m.sum()), "wilson_lb95": llm.wilson_lb(k, int(m.sum())),
                "model_nll": float(nll.mean()), "I_hat_model_head": float(np.log(4) - nll.mean()),
                "pair_group": "+".join(grp), "n_pairs_measured": len(byp), "pair_eligible_rate": elig,
                "projected_eligible_calib_pairs": elig * n_calib_pairs,
                "projected_eligible_eval_pairs": elig * n_eval_pairs}
            ok = (res["strata"][st]["wilson_lb95"] > 0.25 and
                  res["strata"][st]["projected_eligible_calib_pairs"] >= REQ_CALIB_PAIRS and
                  res["strata"][st]["projected_eligible_eval_pairs"] >= REQ_EVAL_PAIRS)
            res["strata"][st]["measurable"] = bool(ok)
    res["all_measurable"] = all(v["measurable"] for v in res["strata"].values())
    return res
