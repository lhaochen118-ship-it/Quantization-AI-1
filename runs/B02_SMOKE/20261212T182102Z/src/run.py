"""W2-02 B02 — Bit-Accurate Emulator vs Native Kernel Parity (KCQ, wave 2, gate B2 — exact parity).

Backend: bitsandbytes 0.51.0 NF4 / blocksize 64, CUDA (contract: B01 PASS run runs/B01/20261212T163445Z, copied with
sha256 check to jobs/B02/b01_contract/). Emulator: jobs/B01/bnb_nf4_reference.py. Preregistration: PREREG below and
jobs/B02/PREREG_B02.md (written before any run).

Usage:  python -u jobs/B02/run.py            (full; needs the CUDA GPU; cwd = repo root)
        python -u jobs/B02/run.py --smoke    (or QV02_SMOKE=1: CPU harness check; NON-EVIDENCE; runs/B02_SMOKE/)
bitsandbytes: imported if installed, else installed offline from the first match of
glob('/kaggle/input/**/wheels/bitsandbytes-*.whl', recursive=True) (or $QV02_BNB_WHEEL) with
`pip install --no-index --no-deps` (smoke: `--target` a temp dir).
"""
import json, os, resource, shutil, sys, tempfile, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "jobs", "B01"))

SMOKE = os.environ.get("QV02_SMOKE") == "1" or "--smoke" in sys.argv
if SMOKE:
    os.environ.setdefault("QV02_OFFLINE", "1")   # never download in smoke mode

import torch  # noqa: E402
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file  # noqa: E402
import b02_lib as L  # noqa: E402
import bnb_nf4_reference as R  # noqa: E402

# ---------------------------------------------------------------- preregistration (frozen before any run)
PREREG = {
    "seed": 20261212,
    "rank_seed_base": 20261213,
    "dtypes_quant": ["float16", "bfloat16", "float32"],
    "dtypes_gemm": ["float16", "bfloat16"],
    "full": {"tc1_n": (1 << 24) + 33, "tc1_gemm_shapes": [[896, 896], [128, 896], [4864, 896], [896, 4864]],
             "tc1_M": [1, 2, 3], "tie_n": 128,
             "tc4_numel": [1, 2, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1023, 1024, 1025, 4095, 4096, 4097, 16481],
             "tc4_2d": [[3, 21], [7, 63], [5, 65], [129, 64]], "tc4_N": [1, 3, 4, 5, 8, 9, 129],
             "tc4_K": [64, 960, 1024, 1088, 2048, 2112], "tc4_M": [1, 3], "tc4_M_above": [4, 5, 8],
             "tc4_K_unaligned": [32, 96],
             "rank_model": "Qwen__Qwen2.5-0.5B", "rank_layers": [0, 12, 23],
             "rank_linears": ["self_attn.q_proj", "mlp.down_proj"], "rank_trials_per_linear": 4, "rank_P": 6,
             "calib_n": 4, "calib_seqlen": 256, "calib_seed": 0},
    "smoke": {"tc1_n": (1 << 16) + 33, "tc1_gemm_shapes": [[128, 896], [64, 1088]], "tc1_M": [1], "tie_n": 32,
              "tc4_numel": [1, 63, 64, 65, 129, 1025], "tc4_2d": [[3, 21], [5, 65]], "tc4_N": [1, 4, 5],
              "tc4_K": [64, 1024, 1088], "tc4_M": [1, 3], "tc4_M_above": [4], "tc4_K_unaligned": [96],
              "rank_model": "Qwen__Qwen2.5-0.5B", "rank_layers": [0], "rank_linears": ["self_attn.q_proj"],
              "rank_trials_per_linear": 2, "rank_P": 4, "calib_n": 2, "calib_seqlen": 64, "calib_seed": 0},
    "real_discrepancy": "top1_fq != top1_nat AND native_regret >= 0.01 * native_score_spread AND all native-emulator "
                        "outputs of the trial bitwise-verified against bnb gemm_4bit",
    "kcq_classification": ">=1 real discrepancy -> RANKING_DISCREPANCY_DEMONSTRATED; else PARITY_ONLY_ENGINEERING "
                          "(gate decision: KCQ method claim stops)",
    "rel_threshold": 0.01,
}
CFG = PREREG["smoke" if SMOKE else "full"]
SEED = PREREG["seed"]
TCS = ["TC-B02-01", "TC-B02-02", "TC-B02-03", "TC-B02-04", "TC-B02-05"]
F16, BF16, F32 = torch.float16, torch.bfloat16, torch.float32


class Log:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(time.strftime("%H:%M:%S ") + s + "\n")
        self.f.flush()


# ================================================================ test cases
def tc01(ctx):
    A, nat, hw = ctx["atlas"], ctx["native"], ctx["hw_rcp"]
    import gpu_contract_tests as G
    out = {"quant": {}, "gemm": [], "note": "NF4 has no integer accumulation (/activation_quantization/enabled=false, "
                                              "/accumulation/accumulator_dtype=FP32): the exact check is the bitwise "
                                              "fp32-accumulated, fp16/bf16-cast SIMT output"}
    for dn in PREREG["dtypes_quant"]:
        dt = L.DT[dn]
        X = L.random_mixture(CFG["tc1_n"], SEED, dt)
        out["quant"][f"random_mixture:{dn}"] = L.quant_parity(A, "TC-B02-01", "random_mixture", X, nat, hw)
        sets = G.input_sets(dt)
        for nm in ("b00_values", "random_normal_odd", "random_scaled"):
            out["quant"][f"gt_set:{nm}:{dn}"] = L.quant_parity(A, "TC-B02-01", f"gt_set:{nm}", sets[nm], nat, hw)
        ctx["log"]("TC-01 quant", dn, "done")
    g = torch.Generator().manual_seed(SEED + 10)
    for N, K in CFG["tc1_gemm_shapes"]:
        for dn in PREREG["dtypes_gemm"]:
            dt = L.DT[dn]
            for nested in (False, True):
                W = (torch.randn(N, K, generator=g) * 0.05).to(dt)
                q, st = nat.quantize(W, nested=nested)
                if nested:
                    scale = R.nested_absmax_fused(st.absmax.cpu(), st.state2.absmax.cpu().float(),
                                                  st.offset.cpu().float(), st.state2.code.cpu().float())
                    ns = (st.absmax, st.state2.absmax, st.state2.code, st.offset)
                else:
                    scale, ns = st.absmax.cpu().float(), None
                for M in CFG["tc1_M"]:
                    for bias in (False, True):
                        Aa = (torch.randn(M, K, generator=g) * 2).to(dt)
                        b = (torch.randn(N, generator=g) * 0.1).to(dt) if bias else None
                        r = L.gemm_parity(A, "TC-B02-01", f"random:{N}x{K}:M{M}:nested{int(nested)}:bias{int(bias)}",
                                          Aa, q, scale, N, K, nat, bias=b, nested_state=ns,
                                          fakequant_model=(not nested and M == 1))
                        r["dtype"] = dn
                        out["gemm"].append(r)
        ctx["log"]("TC-01 gemm", N, K, "done")
    return out


def _gemm_rows(ctx, tc, case, A_rows, rows, dt, bias=None):
    Aa, pk, am, N, K, b = L.rows_gemm_case(A_rows, rows, dt, bias)
    r = L.gemm_parity(ctx["atlas"], tc, case, Aa, pk, am, N, K, ctx["native"], bias=b)
    r.update({"case": case, "dtype": L.dname(dt)})
    return r


def tc02(ctx):
    A, nat, hw = ctx["atlas"], ctx["native"], ctx["hw_rcp"]
    out = {"quant": {}, "dequant": [], "gemm": []}
    TC = "TC-B02-02"
    for dn in PREREG["dtypes_quant"]:
        dt = L.DT[dn]
        Xb, _ = R.nf4_boundary_vectors(dt)
        out["quant"][f"nf4_threshold_boundary:{dn}"] = L.quant_parity(A, TC, "nf4_threshold_boundary", Xb, nat, hw, models=True)
        out["quant"][f"nf4_threshold_boundary_negated:{dn}"] = L.quant_parity(A, TC, "nf4_threshold_boundary_negated",
                                                                             -Xb, nat, hw, models=True)
    # literal discriminators: absmax 1 (rcp exact), values at direct-fp32 and fp64-parsed thresholds +-1 ulp
    vals = []
    for t_dir, t64 in zip(R.NF4_THRESHOLDS.tolist(), L.THRESH_FP64_PARSE.tolist()):
        for t in {t_dir, t64}:
            tt = torch.tensor(t, dtype=F32)
            vals += [t, torch.nextafter(tt, torch.tensor(1e9)).item(), torch.nextafter(tt, torch.tensor(-1e9)).item()]
    blocks = []
    for s in range(0, len(vals), 63):
        ch = vals[s:s + 63]
        blocks += [1.0] + ch + [0.0] * (63 - len(ch))
    Xd = torch.tensor(blocks, dtype=F32)
    out["quant"]["threshold_literal_discriminators:float32"] = L.quant_parity(A, TC, "threshold_literal_discriminators",
                                                                             Xd, nat, hw, models=True)
    # dequantize ties: absmax exactly halfway between adjacent fp16/bf16 values (+-1 fp32 ulp), all 16 codes
    for an, adt in (("float16", F16), ("bfloat16", BF16)):
        hv = L.f16_halfway_values(adt, CFG["tie_n"], SEED + 20)
        codes = torch.arange(16, dtype=torch.uint8).repeat(4).repeat(hv.numel())
        for dn in PREREG["dtypes_quant"]:
            r = L.dequant_direct_parity(A, TC, f"dequant_absmax_halfway_{an}", codes, hv, L.DT[dn], nat)
            r.update({"absmax_halfway_of": an, "out_dtype": dn, "exact_ties_in_set": CFG["tie_n"]})
            out["dequant"].append(r)
    # SIMT ties
    for dn in PREREG["dtypes_gemm"]:
        dt = L.DT[dn]
        a, rows_t, rows_n = L.product_tie_rows(dt, SEED + 30, CFG["tie_n"])
        out["gemm"].append(_gemm_rows(ctx, TC, "simt_product_tie", [a], rows_t, dt) | {"rows": len(rows_t)})
        out["gemm"].append(_gemm_rows(ctx, TC, "simt_product_near_tie", [a], rows_n, dt) | {"rows": len(rows_n)})
        e0 = [1.0] + [0.0] * 63
        hv = L.f16_halfway_values(dt, CFG["tie_n"], SEED + 31)
        rows = [(float(h), [(0, 15 if i % 2 == 0 else 0)]) for i, h in enumerate(hv.tolist())]
        out["gemm"].append(_gemm_rows(ctx, TC, "simt_scale_cast_tie", [e0], rows, dt) | {"rows": len(rows)})
        lt, ln = L.lut_tie_rows(dt, SEED + 32, CFG["tie_n"])
        out["gemm"].append(_gemm_rows(ctx, TC, "simt_weight_lut_product_tie", [e0], lt, dt) | {"rows": len(lt)})
        out["gemm"].append(_gemm_rows(ctx, TC, "simt_weight_lut_product_near_tie", [e0], ln, dt) | {"rows": len(ln)})
        rows, bias = L.bias_tie_rows(dt, SEED + 33, CFG["tie_n"])
        sums = torch.tensor([(s if c[0][1] == 15 else -s) + b for (s, c), b in zip(rows, bias)], dtype=torch.float64)
        n_ties = int((L.tie_distance(sums.float(), dt) == 0).sum()) if torch.equal(sums.float().double(), sums) else None
        out["gemm"].append(_gemm_rows(ctx, TC, "simt_output_cast_bias_tie", [e0], rows, dt, bias=bias) |
                           {"rows": len(rows), "exact_output_ties": n_ties})
    return out


EXTREMES = [3.4028234663852886e38, 3e38, 1e38, 65504.0, 65520.0, 1e5, 1.0, 1e-5, 6e-8, 1.1754943508222875e-38,
            1e-40, 1.4e-45]


def tc03(ctx):
    A, nat, hw = ctx["atlas"], ctx["native"], ctx["hw_rcp"]
    TC = "TC-B02-03"
    out = {"quant": {}, "dequant": [], "gemm": []}
    g = torch.Generator().manual_seed(SEED + 40)
    for dn in PREREG["dtypes_quant"]:
        dt = L.DT[dn]
        Xs, names = R.special_value_blocks(dt)
        out["quant"][f"special_values:{dn}"] = L.quant_parity(A, TC, "special_values", Xs, nat, hw)
        out["quant"][f"special_values:{dn}"]["blocks"] = names
        ext, sat = [], []
        for a in EXTREMES:
            u = torch.rand(63, generator=g) * 2 - 1
            ext += [a] + (a * u).tolist()
            sat += [a, -a] * 32 + [-a] + [a] * 63
        out["quant"][f"extreme_scale:{dn}"] = L.quant_parity(A, TC, "extreme_scale", torch.tensor(ext, dtype=F32).to(dt), nat, hw)
        out["quant"][f"saturation_pm_absmax:{dn}"] = L.quant_parity(A, TC, "saturation_pm_absmax",
                                                                   torch.tensor(sat, dtype=F32).to(dt), nat, hw)
    am = torch.tensor(EXTREMES + [65519.0, 0.0, float("inf"), float("nan")], dtype=F32)
    codes = torch.arange(16, dtype=torch.uint8).repeat(4).repeat(am.numel())
    for dn in PREREG["dtypes_quant"]:
        r = L.dequant_direct_parity(A, TC, "dequant_extreme_absmax", codes, am, L.DT[dn], nat)
        r["out_dtype"] = dn
        out["dequant"].append(r)
    for dn in PREREG["dtypes_gemm"]:
        dt = L.DT[dn]
        a = (torch.randn(64, generator=g) * 0.5).tolist()
        a[0], a[1], a[2], a[3], a[4], a[5], a[6] = 2.0, 4.0, 1.0, 1.0, 2.0, 1e-3, 1e-4
        big = 60000.0 if dt == F16 else 3e38
        rows = [(s, [(p, p) for p in range(16)]) for s in (65504.0, 65519.0, 65520.0, 1e5, 3e38, 3.4028234663852886e38)]
        rows += [(big, [(0, 15)]), (big, [(1, 0)]),                       # product overflow (fp16: 120000; bf16: 1.2e39)
                 (40000.0 if dt == F16 else 2e38, [(2, 15), (3, 15)]),     # finite products, overflowing sum / cast
                 (big, [(0, 15), (4, 0)]),                                # +inf + -inf -> NaN
                 (6e-8, [(5, 15)]), (1e-4, [(6, 15)]), (1e-8, [(5, 15)]), (1e-40, [(2, 15)]), (0.0, [(2, 15)])]
        out["gemm"].append(_gemm_rows(ctx, TC, "simt_extremes", [a], rows, dt))
        an = (torch.randn(3, 64, generator=g)).tolist()
        an[0][10] = float("nan")
        an[1][11] = float("inf")
        an[2][12] = -float("inf")
        rows = [(1.0, [(p, (p * 7 + n) % 16) for p in range(64)]) for n in range(8)]
        out["gemm"].append(_gemm_rows(ctx, TC, "simt_nonfinite_activation", an, rows, dt))
    return out


def tc04(ctx):
    A, nat, hw = ctx["atlas"], ctx["native"], ctx["hw_rcp"]
    TC = "TC-B02-04"
    out = {"quant": {}, "gemm": [], "out_of_scope": []}
    g = torch.Generator().manual_seed(SEED + 50)
    for dn in PREREG["dtypes_quant"]:
        dt = L.DT[dn]
        for n in CFG["tc4_numel"]:
            out["quant"][f"numel={n}:{dn}"] = L.quant_parity(A, TC, f"numel={n}", torch.randn(n, generator=g).to(dt), nat, hw)
        for shp in CFG["tc4_2d"]:
            X = torch.randn(*shp, generator=g).to(dt)
            out["quant"][f"shape={shp}:{dn}"] = L.quant_parity(A, TC, f"shape={shp[0]}x{shp[1]}", X, nat, hw)
    for dn in PREREG["dtypes_gemm"]:
        dt = L.DT[dn]
        for N in CFG["tc4_N"]:
            for K in CFG["tc4_K"]:
                W = (torch.randn(N, K, generator=g) * 0.05).to(dt)
                q, st = nat.quantize(W)
                for M in CFG["tc4_M"]:
                    Aa = torch.randn(M, K, generator=g).to(dt)
                    r = L.gemm_parity(A, TC, f"N{N}:K{K}:M{M}", Aa, q, st.absmax.cpu().float(), N, K, nat)
                    r["dtype"] = dn
                    out["gemm"].append(r)
        N, K = 129, 1088
        W = (torch.randn(N, K, generator=g) * 0.05).to(dt)
        q, st = nat.quantize(W)
        for M in CFG["tc4_M_above"]:
            Aa = torch.randn(M, K, generator=g).to(dt)
            r = L.gemm_out_of_scope(A, TC, f"above_tile_m:N{N}:K{K}:M{M}", Aa, q, st.absmax.cpu().float(), N, K, nat, "M")
            r["dtype"] = dn
            out["out_of_scope"].append(r)
        for K in CFG["tc4_K_unaligned"]:
            N, M = 5, 1
            W = (torch.randn(N, K, generator=g) * 0.05).to(dt)
            Aa = torch.randn(M, K, generator=g).to(dt)
            try:
                q, st = nat.quantize(W)
                r = L.gemm_out_of_scope(A, TC, f"k_unaligned:N{N}:K{K}:M{M}", Aa, q, st.absmax.cpu().float(), N, K, nat, "K")
            except Exception as e:  # noqa: BLE001  (a rejection is contract-consistent: /padding/rule)
                r = {"N": N, "K": K, "M": M, "reason": "K", "native_rejected": repr(e)[:300]}
                A.add(TC, f"k_unaligned:N{N}:K{K}:M{M}", dn, "gemm_4bit(non-SIMT)", "call", "native_rejects_shape", 1, [])
            r["dtype"] = dn
            out["out_of_scope"].append(r)
    return out


# ---------------------------------------------------------------- TC-B02-05
def _calibration(lm, tok, n, seqlen, seed, log):
    try:
        ids, p = lm.c4_calibration(tok, n=n, seqlen=seqlen, seed=seed)
        return ids, {"source": p, "deviation": None}
    except FileNotFoundError as e:
        import random
        docs, p = lm.c4_val_docs()
        rng = random.Random(seed)
        out = []
        while len(out) < n:
            d = docs[rng.randrange(len(docs))]
            t = tok(d, return_tensors="pt").input_ids[0]
            if t.numel() <= seqlen:
                continue
            s = rng.randrange(t.numel() - seqlen)
            out.append(t[s:s + seqlen])
        log("calibration: c4 train shard missing -> c4 validation shard", p)
        return torch.stack(out), {"source": p, "deviation": f"c4 train shard not found ({e}); same sampler on c4 validation"}


def _get(mod, path):
    for p in path.split("."):
        mod = getattr(mod, p)
    return mod


def tc05(ctx):
    log, nat, hw = ctx["log"], ctx["native"], ctx["hw_rcp"]
    A = ctx["atlas"]
    TC = "TC-B02-05"
    import qv02.lm as lm
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {"trials": [], "assets": {}}
    try:
        path = lm.find_dir(CFG["rank_model"], download=not SMOKE)
    except FileNotFoundError:
        if not SMOKE:
            raise
        path = None
    caps = {}
    if path is not None:
        model, tok = lm.load_model(path, dtype=torch.float32, device=dev)
        out["assets"]["model_dir"] = path
        out["assets"]["model_revision"] = open(os.path.join(path, "REVISION")).read().strip() \
            if os.path.exists(os.path.join(path, "REVISION")) else None
        st = os.path.join(path, "model.safetensors")
        out["assets"]["model_safetensors_sha256"] = sha256_file(st) if os.path.isfile(st) else None
        ids, cinfo = _calibration(lm, tok, CFG["calib_n"], CFG["calib_seqlen"], CFG["calib_seed"], log)
        out["assets"]["calibration"] = cinfo
        out["assets"]["calibration_ids_sha256"] = L.sha256_bytes(ids.numpy().tobytes())
        hooks = []
        for li in CFG["rank_layers"]:
            for name in CFG["rank_linears"]:
                key = f"layers.{li}.{name}"
                mod = _get(model.model.layers[li], name)

                def mk(k):
                    def h(m, inp):
                        caps[k] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float().cpu()
                    return h
                hooks.append(mod.register_forward_pre_hook(mk(key)))
        with torch.no_grad():
            model(ids.to(dev))
        for h in hooks:
            h.remove()
        lin = {k: _get(model.model.layers[int(k.split(".")[1])], k.split(".", 2)[2]) for k in caps}
        Ws = {k: (m.weight.detach().to(F16).cpu(), None if m.bias is None else m.bias.detach().to(F16).cpu())
              for k, m in lin.items()}
        del model
    else:   # smoke without the model asset: synthetic layer (labelled)
        out["assets"]["model_dir"] = "MISSING (smoke: synthetic 896x896 layer, random activations)"
        g = torch.Generator().manual_seed(SEED + 60)
        Ws = {"synthetic.0": ((torch.randn(896, 896, generator=g) * 0.03).to(F16), (torch.randn(896, generator=g) * 0.1).to(F16))}
        caps = {"synthetic.0": torch.randn(CFG["calib_n"] * CFG["calib_seqlen"], 896, generator=g)}
    li_index = {n: i for i, n in enumerate(CFG["rank_linears"])}
    for key, (W16, b16) in Ws.items():
        X16 = caps[key].to(F16)
        out["assets"][f"{key}:input_nonfinite"] = int((~torch.isfinite(X16.float())).sum())
        N, K = W16.shape
        wq = L.quant_parity(A, TC, f"weights:{key}", W16, nat, hw)       # weight quantization parity on real weights
        q, st = nat.quantize(W16)
        codes = R.unpack_nibbles(q, N * K)
        am = st.absmax.cpu().float()
        parts = key.split(".")
        lidx = int(parts[1]) if parts[0] == "layers" else 0
        lin_i = li_index.get(key.split(".", 2)[-1], 0)
        g = torch.Generator().manual_seed(PREREG["rank_seed_base"] + 100 * lidx + lin_i)
        rows = torch.randint(0, N, (CFG["rank_trials_per_linear"],), generator=g).tolist()
        blks = torch.randint(0, K // L.BS, (CFG["rank_trials_per_linear"],), generator=g).tolist()
        for n, b in zip(rows, blks):
            t0 = time.time()
            tr = L.ranking_trial(X16, W16[n], None if b16 is None else b16[n:n + 1], codes[n * K:(n + 1) * K],
                                 am[n * K // L.BS:(n + 1) * K // L.BS], b, CFG["rank_P"],
                                 hw if hw is not None else "RN", nat, dev)
            met = L.ranking_metrics(tr, PREREG["rel_threshold"])
            A.add_counts(TC, f"{key}:row{n}:blk{b}", "float16", "gemm_4bit(SIMT)", "output(float16 bits)",
                         "native_vs_emulator(candidates)", tr["native_verified_outputs"],
                         {"UNEXPLAINED": tr["native_bit_mismatch"]}, {"UNEXPLAINED": tr["mismatch_examples"]})
            rec = {"linear": key, "N": N, "K": K, "row": n, "block": b, "weight_quant_parity": wq, "seconds": round(time.time() - t0, 2)}
            rec.update({k: tr[k] for k in ("positions", "alt_codes", "midpoint_distance", "C", "T", "native_verified_outputs",
                                           "native_bit_mismatch", "s_fq", "s_nat", "s_fq32")})
            rec["metrics"] = met
            out["trials"].append(rec)
            log("TC-05", key, "row", n, "blk", b, "top1 fq/nat", met["top1_fq"], met["top1_nat"], "tau", round(met["kendall_tau_b"], 4),
                "regret/spread", round(met["regret_over_spread"], 4), "verified", met["verified_bitwise"])
    ms = [t["metrics"] for t in out["trials"]]
    n_real = sum(m["real_discrepancy"] for m in ms)
    out["summary"] = {
        "n_trials": len(ms), "n_candidates_per_trial": 1 << CFG["rank_P"],
        "all_verified_bitwise": all(m["verified_bitwise"] for m in ms) and len(ms) > 0,
        "n_top1_disagree": sum(not m["top1_agree"] for m in ms),
        "n_real_discrepancy": n_real,
        "mean_kendall_tau_b": sum(m["kendall_tau_b"] for m in ms) / max(1, len(ms)),
        "max_regret_over_spread": max((m["regret_over_spread"] for m in ms), default=None),
        "max_regret_over_best_native_score": max((m["regret_over_best_native_score"] or 0 for m in ms), default=None),
        "control_fq32_top1_disagree": sum(not m["control_fq32_top1_agree"] for m in ms),
        "classification": "RANKING_DISCREPANCY_DEMONSTRATED" if n_real >= 1 else "PARITY_ONLY_ENGINEERING",
    }
    return out


# ================================================================ B01 GT suite failures -> atlas
def gt_to_atlas(atlas, gt):
    """Every failed B01 GT test becomes an atlas row; it is explained only if it is confined to input sets with
    non-finite values (GT-Q4/GT-DQ4/GT-SPECIAL) and B02's own classified comparisons of those sets have no
    UNEXPLAINED mismatch."""
    rows = {}
    nonfinite_sets = {"special", "b00_values"}
    b02_ok = atlas.unexplained("TC-B02-01") == 0 and atlas.unexplained("TC-B02-03") == 0
    for tid, r in (gt.get("tests") or {}).items():
        if r.get("passed"):
            continue
        if tid == "GT-RCP" and r.get("note") == "no rcp oracle":
            rows[tid] = "NOT_RUN(no rcp oracle)"
            continue
        key = "UNEXPLAINED"
        if "error" not in r and tid in ("GT-Q4", "GT-DQ4", "GT-SPECIAL"):
            failing = set()
            for case, e in (r.get("measured") or {}).items():
                if tid == "GT-Q4":
                    m = e.get("HW") or e.get("RN")
                    bad = (not m["packed_bytes_equal"] or m["absmax_bit_mismatch"]) if "HW" in e else \
                        (m["mismatch_outside_rcp_ambiguity"] or m["absmax_bit_mismatch"])
                    if bad:
                        failing.add(case.split(":")[0])
                elif tid == "GT-DQ4":
                    if e.get("bit_mismatch"):
                        failing.add(case.split(":")[0])
                else:
                    if case == "nan_activation_propagates":
                        if not e:
                            failing.add("nan_activation")
                    elif any(not v["codes_equal"] or not (v["absmax_gpu"] == v["absmax_ref"] or
                                                          (v["absmax_gpu"] != v["absmax_gpu"] and v["absmax_ref"] != v["absmax_ref"]))
                             for v in e.values()):
                        failing.add("special")
            if failing and failing <= nonfinite_sets and b02_ok:
                key = "NONFINITE_UB"
        atlas.add("B01-GT", tid, "-", "gpu_contract_tests", "test", "B01 GT suite", 1, [key],
                  [json.dumps(r.get("error") or "", default=str)[:300]])
        rows[tid] = L.CLASS_OF[key]
    return rows


# ================================================================ reporting
def write_report(d, status, gate_text, ctx, rep, criteria, kcq, smoke):
    A = ctx["atlas"]
    lines = [f"# B02 — Bit-Accurate Emulator vs Native Kernel Parity — gate B2: **{status}**{' (SMOKE — NON-EVIDENCE)' if smoke else ''}",
             "", f"Run dir: `{os.path.relpath(d, ROOT)}` · job W2-02 · wave 2 · track KCQ · {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", ""]
    if smoke:
        lines += ["> **SMOKE RUN — NOT EVIDENCE.** CPU only; 'native' is the bitsandbytes CPU backend (a different "
                  "implementation from the CUDA kernel the contract describes) or the emulator itself. Mismatches here say "
                  "nothing about the CUDA contract.", ""]
    lines += ["## Question", "Does the B01 emulator reproduce the native bitsandbytes 0.51.0 NF4 CUDA kernels bit-for-bit on the "
              "target GPU, is every mismatch explained by a named contract field, and does kernel-exact scoring change a "
              "code-candidate ranking compared with fake-quant scoring?", "",
              "## Environment", "```", json.dumps(rep.get("env", {}), indent=1, default=str)[:4000], "```", "",
              "## Criteria", "", "| id | passed | criterion | measured |", "|---|---|---|---|"]
    for c in criteria:
        lines.append(f"| {c['id']} | {'yes' if c['passed'] else 'NO'} | {c['desc']} | {json.dumps(c.get('measured'), default=str)[:300]} |")
    lines += ["", "## Mismatch atlas summary (per test case; counts of mismatching elements by class)", "",
              "| tc | compared | EXPLAINED | EXPLAINED_UB | OUT_OF_PRIMARY_SCOPE | UNEXPLAINED |", "|---|---|---|---|---|---|"]
    for tc in TCS + ["B01-GT"]:
        s = A.summary(tc)
        lines.append(f"| {tc} | {A.n_compared(tc)} | {s.get('EXPLAINED', 0)} | {s.get('EXPLAINED_UB', 0)} | "
                     f"{s.get('OUT_OF_PRIMARY_SCOPE', 0)} | {s.get('UNEXPLAINED', 0)} |")
    lines += ["", "Rows by comparison (mismatch rows only; full list in `mismatch_atlas.csv`):", "",
              "| tc | case | dtype | comparison | quantity | n | mismatches | class | contract fields |", "|---|---|---|---|---|---|---|---|---|"]
    for r in A.rows[:200]:
        lines.append(f"| {r['tc']} | {r['case']} | {r['dtype']} | {r['comparison']} | {r['quantity']} | {r['n_compared']} | "
                     f"{r['n_mismatch']} | {r['classification']} | {r['contract_fields']} |")
    if len(A.rows) > 200:
        lines.append(f"| … | {len(A.rows) - 200} more rows in mismatch_atlas.csv | | | | | | | |")
    t5 = rep.get("tc", {}).get("TC-B02-05", {})
    if t5.get("summary"):
        s = t5["summary"]
        lines += ["", "## TC-B02-05 candidate ranking (fake-quant vs native-emulator, fp16 SIMT decode path)", "",
                  f"- trials {s['n_trials']}, candidates/trial {s['n_candidates_per_trial']}, all native scores bitwise-verified: "
                  f"{s['all_verified_bitwise']}", f"- top-1 disagreements: {s['n_top1_disagree']}; real discrepancies (prereg): "
                  f"{s['n_real_discrepancy']}; mean Kendall tau_b {s['mean_kendall_tau_b']:.4f}; max regret/spread "
                  f"{s['max_regret_over_spread']}; max regret/best native score {s['max_regret_over_best_native_score']}",
                  f"- control (fake-quant fp64 vs fp32 matmul) top-1 disagreements: {s['control_fq32_top1_disagree']}",
                  f"- classification: **{s['classification']}**", "",
                  "| linear | row | blk | top1 fq | top1 nat | tau_b | reversals | regret/spread | verified | real |", "|---|---|---|---|---|---|---|---|---|---|"]
        for t in t5["trials"]:
            m = t["metrics"]
            lines.append(f"| {t['linear']} | {t['row']} | {t['block']} | {m['top1_fq']} | {m['top1_nat']} | {m['kendall_tau_b']:.4f} | "
                         f"{m['pairwise_reversals']}/{m['n_pairs']} | {m['regret_over_spread']:.4g} | {m['verified_bitwise']} | {m['real_discrepancy']} |")
    errs = {k: v for k, v in rep.get("errors", {}).items()}
    if errs:
        lines += ["", "## Errors", "```", json.dumps(errs, indent=1)[:6000], "```"]
    lines += ["", "## Decision", gate_text, "", f"KCQ method-claim status: **{kcq}**", "",
              f"Timing (s): {json.dumps(rep.get('timings', {}))}", ""]
    txt = "\n".join(lines)
    open(os.path.join(d, "B02_GATE.md"), "w").write(txt)
    open(os.path.join(d, "report.md"), "w").write(txt + "\n## Method\nSee jobs/B02/PREREG_B02.md (copied to src/). "
                                                 "Raw per-comparison results: native_parity_report.json; per-mismatch "
                                                 "classification: mismatch_atlas.csv; B01 GT suite: b01_gpu_contract_tests/.\n")


def main():
    t_start = time.time()
    d = run_dir("B02_SMOKE" if SMOKE else "B02")
    log = Log(os.path.join(d, "run_log.txt"))
    log("B02 start", "SMOKE (non-evidence)" if SMOKE else "FULL", d)
    os.makedirs(os.path.join(d, "src"), exist_ok=True)
    for f in ("run.py", "b02_lib.py", "test_b02.py", "PREREG_B02.md"):
        if os.path.exists(os.path.join(HERE, f)):
            shutil.copy(os.path.join(HERE, f), os.path.join(d, "src", f))
    if SMOKE:
        open(os.path.join(d, "NON_EVIDENCE.md"), "w").write(
            "SMOKE RUN — NOT EVIDENCE. CPU harness check of jobs/B02/run.py. 'native' = bitsandbytes CPU backend "
            "(not the CUDA kernel of the contract) or the emulator itself. Do not cite.\n")
    timings, errors, rep = {}, {}, {"mode": "smoke" if SMOKE else "full", "prereg": PREREG,
                                     "prereg_md_sha256": sha256_file(os.path.join(HERE, "PREREG_B02.md"))}
    contracts = L.load_contracts()
    invalid = L.validate_explanations(contracts["contracts"])
    rep["contract_files"] = {"files": contracts["files"], "b01_sources": contracts["b01_sources"], "all_ok": contracts["all_ok"],
                             "invalid_explanation_pointers": invalid, "b01_run": L.B01_RUN}
    atlas = L.Atlas(invalid)
    cuda = torch.cuda.is_available()
    env = {"cuda_available": cuda, "torch": torch.__version__, "torch_cuda": torch.version.cuda, "python": sys.version}
    if cuda:
        p = torch.cuda.get_device_properties(0)
        env.update({"device": p.name, "capability": f"sm_{p.major}{p.minor}", "total_mem_gb": round(p.total_memory / 2 ** 30, 1),
                    "sms": p.multi_processor_count})
        try:
            import subprocess
            env["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()
        except Exception:  # noqa: BLE001
            env["driver"] = None
    blocked = None
    # ---- bitsandbytes
    t0 = time.time()
    if not cuda and not SMOKE:
        blocked = "NO_GPU"
        bnb, binfo = None, {"how": "not attempted (no GPU)"}
    else:
        target = tempfile.mkdtemp(prefix="b02_bnb_") if SMOKE else os.environ.get("QV02_BNB_TARGET")
        try:
            bnb, binfo = L.ensure_bnb(target=target, log=log)
        except Exception as e:  # noqa: BLE001
            bnb, binfo = None, {"how": "error", "error": traceback.format_exc()}
        if bnb is None and not SMOKE:
            blocked = "NO_BNB_WHEEL" if binfo.get("how") == "missing" else "BNB_IMPORT_FAILED"
        elif bnb is not None and bnb.__version__ != L.PINNED_VERSION and not SMOKE:
            blocked = f"BNB_VERSION_MISMATCH({bnb.__version__} != {L.PINNED_VERSION})"
    env["bitsandbytes"] = binfo
    timings["bnb"] = round(time.time() - t0, 1)
    # ---- native probe
    native, hw = None, None
    if blocked is None:
        dev = "cuda" if cuda else "cpu"
        if bnb is not None:
            try:
                nt = L.Native(bnb, dev)
                X = torch.randn(4, 64, generator=torch.Generator().manual_seed(1)).half()
                q, st = nt.quantize(X)
                nt.gemm(torch.randn(1, 64).half(), q, st.absmax, 4, 64)
                nt.dequantize(q, st.absmax, (4, 64), F16)
                if cuda:
                    torch.cuda.synchronize()
                native = nt
                env["native"] = f"bitsandbytes {bnb.__version__} {dev} backend"
            except Exception:  # noqa: BLE001
                env["native_probe_error"] = traceback.format_exc()[-3000:]
                if not SMOKE:
                    blocked = "NATIVE_KERNEL_UNAVAILABLE_ON_TARGET"
        if native is None and SMOKE:
            native = L.EmuNative()
            env["native"] = "EMULATOR (smoke: bitsandbytes unavailable) — self-parity only"
        if cuda:
            libs = L.loaded_bnb_libs()
            env["loaded_libs"] = {lb: L.sha256_path(lb) for lb in libs}
            arch = json.load(open(os.path.join(L.CONTRACT_DIR, "sass_arch_list.json")))["arch_list"]
            cap = env.get("capability")
            env["sm_code_in_wheel_B01_static"] = {os.path.basename(lb): (cap in arch.get(os.path.basename(lb), []), arch.get(os.path.basename(lb)))
                                                  for lb in libs}
            rt = {}
            for lb in libs:
                rt[os.path.basename(lb)] = L.cuobjdump_arches(lb)
            env["sm_code_runtime_cuobjdump"] = rt
            env["sm120_code_kind"] = ("SASS (cubin for this arch ships in the loaded lib; no PTX JIT needed)"
                                      if any(v[0] for v in env["sm_code_in_wheel_B01_static"].values()) else
                                      "NO matching cubin in B01's static list for the loaded lib: PTX JIT or unsupported")
            try:
                import gpu_contract_tests as G
                if G.hw_rcp(torch.tensor([1.0])) is not None:
                    hw = G.hw_rcp
                env["hw_rcp_oracle"] = G._RCP["how"]
                env["hw_rcp_error"] = G._RCP["error"]
            except Exception:  # noqa: BLE001
                env["hw_rcp_error"] = traceback.format_exc()[-1500:]
    rep["env"] = env
    ctx = {"atlas": atlas, "native": native, "hw_rcp": hw, "log": log}
    log("env", json.dumps({k: v for k, v in env.items() if k != "bitsandbytes"}, default=str)[:1500])
    log("bnb", json.dumps(binfo, default=str)[:800])
    t0 = time.time()
    import subprocess
    pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "test_b02.py"),
                         f"--junitxml={os.path.join(d, 'test_junit.xml')}"], capture_output=True, text=True, cwd=ROOT)
    open(os.path.join(d, "test_log.txt"), "w").write(pt.stdout + pt.stderr)
    rep["cpu_tests"] = {"returncode": pt.returncode, "tail": pt.stdout.strip().splitlines()[-1:] if pt.stdout else []}
    timings["cpu_tests"] = round(time.time() - t0, 1)
    log("cpu tests", rep["cpu_tests"])
    rep["tc"] = {}
    gt = {}
    if blocked is None:
        if cuda and native is not None and isinstance(native, L.Native):
            t0 = time.time()
            try:
                import gpu_contract_tests as G
                gt = G.main(os.path.join(d, "b01_gpu_contract_tests"))
            except Exception:  # noqa: BLE001
                errors["B01-GT"] = traceback.format_exc()[-3000:]
            timings["b01_gt_suite"] = round(time.time() - t0, 1)
        for tc, fn in zip(TCS, (tc01, tc02, tc03, tc04, tc05)):
            t0 = time.time()
            try:
                rep["tc"][tc] = fn(ctx)
            except Exception:  # noqa: BLE001
                errors[tc] = traceback.format_exc()[-4000:]
                log(tc, "ERROR", errors[tc][-800:])
            timings[tc] = round(time.time() - t0, 1)
            log(tc, "done", timings[tc], "s", "unexplained", atlas.unexplained(tc), "summary", atlas.summary(tc))
        rep["b01_gt_suite"] = {k: {"passed": v.get("passed"), "seconds": v.get("seconds"), "error": v.get("error")}
                               for k, v in (gt.get("tests") or {}).items()}
        rep["b01_gt_suite_error"] = gt.get("error")
        rep["b01_gt_failures_classified"] = gt_to_atlas(atlas, gt) if gt else {}
    rep["errors"] = errors
    rep["atlas_comparisons"] = atlas.comparisons
    rep["atlas_summary"] = {tc: atlas.summary(tc) for tc in TCS + ["B01-GT"]}
    # ---- criteria
    t5 = rep["tc"].get("TC-B02-05", {}).get("summary", {})
    crit = [{"id": "ENV", "desc": "bnb 0.51.0 imported and its CUDA kernels ran on the target GPU; B01 contract + emulator "
                                  "sha256 verified; every explanation pointer resolves in the contract",
             "passed": blocked is None and cuda and isinstance(native, L.Native) and bnb is not None and
             bnb.__version__ == L.PINNED_VERSION and contracts["all_ok"] and not invalid,
             "measured": {"blocked": blocked, "contracts_ok": contracts["all_ok"], "invalid_pointers": invalid,
                          "native": env.get("native"), "hw_rcp": env.get("hw_rcp_oracle")}}]
    desc = {"TC-B02-01": "random arithmetic parity (quantize codes/packed/absmax, dequantize, SIMT gemm incl. nested) "
                         "for fp16/bf16/fp32 inputs: zero UNEXPLAINED mismatches",
            "TC-B02-02": "rounding-tie parity (threshold ties, literal discriminators, dequant/scale/product/output-cast "
                         "ties, both signs): zero UNEXPLAINED mismatches",
            "TC-B02-03": "saturation/overflow/non-finite parity: native matches contract (zero UNEXPLAINED; UB only where "
                         "the contract declares UB)",
            "TC-B02-04": "packing/tile parity: packed bytes (incl. odd tail), absmax, dequantized values and SIMT outputs "
                         "around tile boundaries match; out-of-scope shapes within tolerance"}
    for tc in TCS[:4]:
        crit.append({"id": tc, "desc": desc[tc], "passed": tc in rep["tc"] and tc not in errors and atlas.n_compared(tc) > 0
                     and atlas.unexplained(tc) == 0 and blocked is None,
                     "measured": {"compared": atlas.n_compared(tc), "by_class": atlas.summary(tc), "error": tc in errors}})
    crit.append({"id": "TC-B02-05", "desc": "candidate ranking: every native-emulator score bitwise-verified against bnb "
                                            "gemm_4bit and KCQ classified (real discrepancy demonstrated, or parity-only)",
                 "passed": "TC-B02-05" not in errors and bool(t5.get("all_verified_bitwise")) and atlas.unexplained("TC-B02-05") == 0
                 and blocked is None, "measured": t5})
    crit.append({"id": "B01_GT_SUITE", "desc": "B01 gpu_contract_tests.py executed on the GPU; every failed GT test is "
                                               "explained (none UNEXPLAINED)",
                 "passed": bool(gt.get("tests")) and atlas.unexplained("B01-GT") == 0 and "B01-GT" not in errors,
                 "measured": {"suite": rep.get("b01_gt_suite"), "failures": rep.get("b01_gt_failures_classified")}})
    crit.append({"id": "CPU_TESTS", "desc": "jobs/B02/test_b02.py (harness logic) passes",
                 "passed": rep["cpu_tests"]["returncode"] == 0, "measured": rep["cpu_tests"]})
    crit.append({"id": "ATLAS", "desc": "no UNEXPLAINED contract mismatch anywhere", "passed": atlas.unexplained() == 0
                 and blocked is None and not errors, "measured": {"unexplained": atlas.unexplained(), "errors": list(errors)}})
    kcq_cls = t5.get("classification")
    if SMOKE:
        status = "BLOCKED"
        gate_text = ("SMOKE RUN — NON-EVIDENCE. Harness exercised on CPU; no statement about the CUDA contract. "
                     f"(criteria evaluated for harness checking only; unexplained here = {atlas.unexplained()})")
        kcq = "N/A (smoke)"
    elif blocked:
        status = "BLOCKED"
        gate_text = f"Gate B2: **BLOCKED** — {blocked}. No parity claim; B03 not released."
        kcq = "UNDETERMINED (blocked)"
    elif all(c["passed"] for c in crit):
        status = "PASS"
        if kcq_cls == "RANKING_DISCREPANCY_DEMONSTRATED":
            kcq = "CONTINUE (RANKING_DISCREPANCY_DEMONSTRATED)"
            gate_text = ("Gate B2: **PASS** — no unexplained contract mismatch remains and a real (preregistered) ranking "
                         "discrepancy between fake-quant and native-exact scoring was demonstrated and bitwise-verified on "
                         "the native kernel. KCQ method claim may proceed to B03.")
        else:
            kcq = "STOP (PARITY_ONLY_ENGINEERING)"
            gate_text = ("Gate B2: **PASS (parity)** — no unexplained contract mismatch remains, but no real ranking "
                         "discrepancy was found: KCQ is classified as parity-only engineering and, per the B2 rule, the "
                         "KCQ METHOD CLAIM STOPS (B03 must not run as a method claim).")
    else:
        status = "FAIL"
        failed = [c["id"] for c in crit if not c["passed"]]
        gate_text = f"Gate B2: **FAIL** — criteria not met: {failed}. Unexplained mismatches: {atlas.unexplained()}. B03 not released."
        kcq = f"UNDETERMINED (gate failed; ranking classification measured: {kcq_cls})"
    rep["gate"] = {"status": status, "blocked_reason": blocked, "kcq_method_claim": kcq, "kcq_classification": kcq_cls,
                   "b03_release": status == "PASS" and kcq.startswith("CONTINUE")}
    timings["total"] = round(time.time() - t_start, 1)
    rep["timings"] = timings
    rep["resources"] = {"max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                        "cuda_max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None}
    json.dump(rep, open(os.path.join(d, "native_parity_report.json"), "w"), indent=1, default=str)
    atlas.write_csv(os.path.join(d, "mismatch_atlas.csv"))
    write_report(d, status, gate_text, ctx, rep, crit, kcq, SMOKE)
    write_manifest(d, "B02_SMOKE" if SMOKE else "B02", ["B01", "B00"], {"prereg": PREREG, "mode": rep["mode"]},
                   extra={"b01_run": L.B01_RUN, "contract_files": contracts["files"], "b01_sources": contracts["b01_sources"],
                          "prereg_md_sha256": rep["prereg_md_sha256"], "bitsandbytes": binfo,
                          "model_assets": rep["tc"].get("TC-B02-05", {}).get("assets"), "non_evidence": SMOKE})
    arts = ["native_parity_report.json", "mismatch_atlas.csv", "B02_GATE.md", "report.md", "run_log.txt", "job_manifest.json",
            "b01_gpu_contract_tests/gpu_contract_results.json", "test_junit.xml", "test_log.txt"] + [f"src/{f}" for f in os.listdir(os.path.join(d, "src"))]
    write_gate(d, "B02", "B2", status, [{k: c[k] for k in ("id", "desc", "passed")} for c in crit],
               {"atlas_summary": rep["atlas_summary"], "unexplained": atlas.unexplained(), "kcq_method_claim": kcq,
                "ranking": t5, "blocked_reason": blocked, "smoke_non_evidence": SMOKE, "env": {k: env.get(k) for k in
                ("device", "capability", "sm120_code_kind", "hw_rcp_oracle", "native")}},
               gate_text, artifacts=arts)
    log("GATE", status, "| KCQ:", kcq, "| unexplained", atlas.unexplained(), "| total s", timings["total"])
    return status


if __name__ == "__main__":
    main()
