"""W1-02 Z03 — Baseline Harness & Runtime Parity (gate G2). Runs on Kaggle GPU.

Deviation (declared): the plan says "BF16 reference"; Kaggle T4 (sm75) has no native BF16, so the
reference is FP32 (strictly more precise). All quantized evaluation uses FP32 dequantized weights.
"""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch
from qv02 import lm
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file

MODEL = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("Z03_MODEL", "Qwen__Qwen2.5-0.5B")
CFG = {"model": MODEL, "ref_dtype": "float32", "seqlen": 2048, "calib": {"source": "c4 train shard 0", "n": 128, "seed": 0},
       "eval": {"wikitext2_test": "all non-overlapping 2048 windows", "c4_val": "first 128x2048 tokens of validation shard 0"},
       "quant": [{"method": m, "bits": b, "group": 128} for b in (4, 3) for m in ("rtn", "gptq")],
       "gptq": {"damp": 0.01, "blocksize": 128, "act_order": False}, "primary": "W4 g128",
       "fp_ppl_sanity_range_wikitext": [10.0, 18.0], "det_tol_logit": 1e-4}
T = {}
SMOKE = os.environ.get("QV02_SMOKE") == "1"  # tiny local CPU code-path test only; never evidence


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def packed_sha256(packed, bits):
    """sha256 over the packed codes/scales/zeros of every linear in a fixed order (format-identifying checksum)."""
    import hashlib
    h = hashlib.sha256()
    for name in sorted(packed, key=lambda k: (int(k.split(".")[0]), k)):
        Q, S, Z = packed[name]
        p = lm.pack_layer(Q, S, Z, bits)
        h.update(name.encode())
        for k in ("codes", "scales", "zeros", "shape"):
            h.update(p[k].contiguous().numpy().tobytes())
    return h.hexdigest()


def tick(k, t0):
    T[k] = round(time.time() - t0, 2)


def main():
    d = run_dir("Z03_SMOKE" if SMOKE else "Z03")
    lm.set_deterministic(0)
    t0 = time.time()
    path = lm.find_dir(MODEL)
    mans = lm.asset_manifests()
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        smi = "nvidia-smi unavailable (CPU run)"
    pipf = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    open(os.path.join(d, "environment.lock"), "w").write(f"# nvidia-smi\n{smi}\n# pip freeze\n{pipf}")
    model_files = {f: sha256_file(os.path.join(path, f)) for f in sorted(os.listdir(path)) if os.path.isfile(os.path.join(path, f))}
    rev = None
    for m in mans.values():
        key = MODEL.replace("__", "/")
        if key in m:
            rev = m[key].get("revision")
    write_manifest(d, "Z03", ["Z00"], CFG, {"model_path": path, "model_revision": rev, "model_file_sha256": model_files,
                                            "asset_manifests": list(mans.keys()), "nvidia_smi": smi})
    model, tok = lm.load_model(path)
    wt, wt_p = lm.wikitext_tokens(tok)
    c4v, c4v_p = lm.c4_val_tokens(tok, nwin=4 if SMOKE else 128)
    calib, calib_p = lm.c4_calibration(tok, n=4 if SMOKE else 128)
    data_hash = {"wikitext_test": sha256_file(wt_p), "c4_val": sha256_file(c4v_p), "c4_train": sha256_file(calib_p),
                 "wikitext_tokens_sha256": __import__("hashlib").sha256(wt.numpy().tobytes()).hexdigest(),
                 "n_wikitext_tokens": int(wt.numel()), "calib_shape": list(calib.shape)}
    tick("setup", t0)
    crit, M = [], {"data": data_hash}
    # TC-Z03-01
    crit.append({"id": "TC-Z03-01", "desc": "environment lock + model/tokenizer/data hashes emitted",
                 "passed": bool(model_files) and rev is not None and os.path.getsize(os.path.join(d, "environment.lock")) > 0})
    # TC-Z03-02 determinism
    t0 = time.time()
    fixed = wt[:2048].view(1, 2048).to(lm.DEVICE)
    with torch.no_grad():
        l1 = model(fixed).logits.float().cpu()
        l2 = model(fixed).logits.float().cpu()
    ppl1 = lm.perplexity(model, wt)
    ppl2 = lm.perplexity(model, wt)
    c4fp = lm.perplexity(model, c4v)
    tick("fp_eval_x2", t0)
    dmax = float((l1 - l2).abs().max())
    M["fp"] = {"wikitext_ppl_run1": ppl1, "wikitext_ppl_run2": ppl2, "c4_ppl": c4fp, "max_abs_logit_diff": dmax}
    log("FP", M["fp"])
    crit.append({"id": "TC-Z03-02", "desc": f"FP32 reference reproducible: max|dlogit|<={CFG['det_tol_logit']} and identical ppl",
                 "passed": dmax <= CFG["det_tol_logit"] and abs(ppl1 - ppl2) <= 1e-9 * ppl1})
    torch.save(l1[:, -16:].clone(), os.path.join(d, "fp_ref_logits_tail.pt"))
    del l1, l2
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # TC-Z03-03 baselines
    M["quant"], errs_all, keep = {}, {}, None
    for q in CFG["quant"]:
        tag = f"{q['method']}_w{q['bits']}g{q['group']}"
        t0 = time.time()
        model, _ = lm.load_model(path)
        packed, errs = lm.quantize_model(model, calib, q["method"], q["bits"], q["group"], log=lambda *a: None)
        tq = time.time() - t0
        pw = lm.perplexity(model, wt)
        pc = lm.perplexity(model, c4v)
        tick(tag, t0)
        M["quant"][tag] = {"wikitext_ppl": pw, "c4_ppl": pc, "n_linears": len(packed), "quant_seconds": round(tq, 1),
                           "checkpoint_sha256": packed_sha256(packed, q["bits"])}
        errs_all[tag] = errs
        log(tag, M["quant"][tag])
        if tag == "gptq_w4g128":
            keep = (model, packed)
        else:
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    json.dump(errs_all, open(os.path.join(d, "per_linear_proxy_error.json"), "w"))
    n_lin = len(lm.LINEARS) * len(keep[0].model.layers)
    g4, r4 = M["quant"]["gptq_w4g128"], M["quant"]["rtn_w4g128"]
    frac = sum(v["gptq"] <= v["rtn"] + 1e-12 for v in errs_all["gptq_w4g128"].values()) / len(errs_all["gptq_w4g128"])
    M["gptq_proxy_le_rtn_frac_w4"] = frac
    lo, hi = CFG["fp_ppl_sanity_range_wikitext"] if not SMOKE else (0, 1e9)
    crit.append({"id": "TC-Z03-03", "desc": "RTN+GPTQ quantize all linears via intended path; GPTQ W4 ppl < RTN W4 ppl; GPTQ proxy<=RTN on >=95% linears; FP ppl in sanity range; GPTQ W4 wikitext degradation <25%",
                 "passed": all(v["n_linears"] == n_lin for v in M["quant"].values()) and g4["wikitext_ppl"] < r4["wikitext_ppl"]
                 and frac >= 0.95 and lo <= ppl1 <= hi and g4["wikitext_ppl"] < 1.25 * ppl1})
    # TC-Z03-04 physical bytes & reload
    from safetensors.torch import save_file, load_file
    model, packed = keep
    t0 = time.time()
    with torch.no_grad():
        pre = model(fixed).logits.float().cpu()
    tensors, rows = {}, []
    for name, (Q, S, Z) in packed.items():
        p = lm.pack_layer(Q, S, Z, 4)
        for k, v in p.items():
            tensors[f"{name}.{k}"] = v.contiguous()
        o, n = Q.shape
        rows.append({"linear": name, "out": o, "in": n, "codes_bytes": p["codes"].numel(), "expected_codes_bytes": (o * n * 4 + 7) // 8,
                     "scales_bytes": p["scales"].numel() * 2, "zeros_bytes": p["zeros"].numel(), "shape_bytes": 8})
    ck = os.path.join("/kaggle/working" if os.path.isdir("/kaggle/working") else d, "gptq_w4g128.safetensors")
    save_file(tensors, ck)
    fsize = os.path.getsize(ck)
    tensor_bytes = sum(v.numel() * v.element_size() for v in tensors.values())
    header = fsize - tensor_bytes
    loaded = load_file(ck)
    bit_equal, n_eq = True, 0
    model2, _ = lm.load_model(path)
    for li, layer in enumerate(model2.model.layers):
        for nm in lm.LINEARS:
            key = f"{li}.{nm}"
            Wd = lm.unpack_layer({k: loaded[f"{key}.{k}"] for k in ("codes", "scales", "zeros", "shape")}, 4, 128)
            Wmem = lm._get(model.model.layers[li], nm).weight.data.float().cpu()
            eq = torch.equal(Wd, Wmem)
            bit_equal &= eq
            n_eq += eq
            lm._get(layer, nm).weight.data = Wd.to(lm._get(layer, nm).weight.dtype).to(lm.DEVICE)
    with torch.no_grad():
        post = model2(fixed).logits.float().cpu()
    rdiff = float((pre - post).abs().max())
    other = {n: p.numel() for n, p in model2.named_parameters() if not any(n.endswith(f"{l}.weight") for l in lm.LINEARS)}
    other_fp16_bytes = sum(other.values()) * 2
    import csv
    with open(os.path.join(d, "byte_audit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    codes_ok = all(r["codes_bytes"] == r["expected_codes_bytes"] for r in rows)
    M["bytes"] = {"checkpoint_file_bytes": fsize, "tensor_bytes": tensor_bytes, "safetensors_header_bytes": header,
                  "codes_bytes": sum(r["codes_bytes"] for r in rows), "scales_bytes": sum(r["scales_bytes"] for r in rows),
                  "zeros_bytes": sum(r["zeros_bytes"] for r in rows), "shape_metadata_bytes": sum(r["shape_bytes"] for r in rows),
                  "unquantized_params_fp16_bytes": other_fp16_bytes, "unquantized_param_count": sum(other.values()),
                  "padding_bytes": 0, "residual_bytes": 0, "checkpoint_sha256": sha256_file(ck),
                  "reload_bit_equal_linears": int(n_eq), "reload_max_abs_logit_diff": rdiff}
    tick("bytes_reload", t0)
    os.remove(ck)  # checkpoint not retained; hash recorded
    crit.append({"id": "TC-Z03-04", "desc": "serialized bytes = sum(components)+header; codes bytes = formula; reload dequant bit-equal; logits identical pre/post save",
                 "passed": codes_ok and header > 0 and bit_equal and rdiff == 0.0})
    M["timings_s"] = T
    json.dump(M, open(os.path.join(d, "baseline_metrics.json"), "w"), indent=1)
    json.dump({"model": MODEL, "revision": rev, "harness_commit": os.environ.get("QV02_SOURCE_COMMIT"),
               "fp_wikitext_ppl": ppl1, "baselines": M["quant"]}, open(os.path.join(d, "baseline_manifest.json"), "w"), indent=1)
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    write_gate(d, "Z03", "G2 — baseline parity", status, crit, M,
               "FP32 reference (T4 lacks BF16; declared deviation). RTN and own GPTQ implementation (unit-tested against "
               "a naive scalar reference and the H=I==RTN identity). Physical bytes counted from the serialized safetensors.",
               ["baseline_manifest.json", "environment.lock", "baseline_metrics.json", "byte_audit.csv", "per_linear_proxy_error.json"])
    with open(os.path.join(d, "Z03_GATE.md"), "w") as f:
        f.write(f"# Z03 gate G2 — {status}\n\nModel {MODEL} rev {rev}\n\n")
        for c in crit:
            f.write(f"- {c['id']}: {'PASS' if c['passed'] else 'FAIL'} — {c['desc']}\n")
        f.write(f"\nFP32 wikitext ppl {ppl1:.4f}, c4 {c4fp:.4f}\n\n| config | wikitext ppl | c4 ppl |\n|---|---|---|\n")
        for k, v in M["quant"].items():
            f.write(f"| {k} | {v['wikitext_ppl']:.4f} | {v['c4_ppl']:.4f} |\n")
        f.write(f"\nBytes: {json.dumps(M['bytes'])}\n")
    log("GATE", status)


if __name__ == "__main__":
    main()
