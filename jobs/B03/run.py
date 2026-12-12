"""W3-02 B03 — KCQ Bounded Native-Semantics Code Refinement (KCQ, wave 3, gate B3 — native benefit).

Arms at identical physical bytes (same bnb NF4 storage + bit-identical quant_state; only the 4-bit codes differ):
  K0  bitsandbytes' own NF4 quantization (native quantize_4bit)
  K1  bounded coordinate-descent refinement scored with fake-quant math (stored scale, fp32, no bf16 rounding)
  K2  the same refinement scored with the bit-exact NATIVE inference-path math (B01 emulator, checked vs native)
  K1n secondary diagnostic: fake-quant with the pre-double-quantization absmax
Quality is measured with the native bnb kernel (wikitext-2 / C4 ppl, top-1 next-token accuracy, paired bootstrap).
Preregistration: PREREG below and jobs/B03/PREREG_B03.md (written before any run).

Usage:  python -u jobs/B03/run.py            (full; needs the CUDA GPU; cwd = repo root)
        python -u jobs/B03/run.py --smoke    (or QV02_SMOKE=1: CPU harness check; NON-EVIDENCE; runs/B03_SMOKE/)
bitsandbytes: imported if installed, else installed offline from the first match of
glob('/kaggle/input/**/wheels/bitsandbytes-*.whl', recursive=True) (or $QV02_BNB_WHEEL), as in jobs/B02/run.py.
"""
import csv, json, os, resource, shutil, subprocess, sys, tempfile, time, traceback
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "jobs", "B01"))
sys.path.insert(0, os.path.join(ROOT, "jobs", "B02"))

SMOKE = os.environ.get("QV02_SMOKE") == "1" or "--smoke" in sys.argv
if SMOKE:
    os.environ.setdefault("QV02_OFFLINE", "1")   # never download in smoke mode

import torch  # noqa: E402
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file  # noqa: E402
from qv02 import lm  # noqa: E402
import b03_lib as L  # noqa: E402
import bnb_nf4_reference as R  # noqa: E402

# ---------------------------------------------------------------- preregistration (frozen before any run)
PREREG = {
    "seed": 20261212,
    "bootstrap_seed_quality": 20261214,
    "bootstrap_seed_latency": 20261215,
    "b02_gate": {"path": "runs/B02/20261212T204939Z/gate_evidence.json",
                 "sha256": "a6fc85170cfacd173f3029bbeef95f4c712df810d718d49052ec91a2d517e7ea",
                 "status": "PASS", "kcq_method_claim": "CONTINUE (RANKING_DISCREPANCY_DEMONSTRATED)"},
    "emulator_sha256": "b31908c20155423e7d5302766f399ccc058ac5b9f8a1bc0dbcd99eebb358b738",
    "bnb_version": "0.51.0",
    "format": {"quant_type": "nf4", "blocksize": 64, "compress_statistics": True, "state2_blocksize": 256,
               "quant_storage": "uint8", "compute_dtype": "bfloat16"},
    "arms": {"K0": "bnb native quantize_4bit (RTN wrt fp32 absmax)",
             "K1": "CD refinement, fake-quant table fp32(lut_f32[c]*s_unfused[b]) (control)",
             "K2": "CD refinement, native table RN_bf16(FMUL.FTZ(lut_f32[c], s_unfused[b])) (treatment)",
             "K1n": "CD refinement, naive fake-quant table fp32(lut_f32[c]*absmax_fp32[b]) (secondary, non-gating)"},
    "refinement": {"method": "cyclic coordinate descent, all 16 codes per element, accept iff fp64 delta < 0, "
                             "exact per-sweep recompute with row revert", "column_block": 128,
                   "objective": "sum_rows (T[C]-W) H (T[C]-W)^T, H = (1/T) sum x x^T of bf16 FP-model inputs, no damping"},
    "gain_rule": {"quality": "both datasets x both comparators {K1,K0}: CI95_upper(mean dNLL(K2-X)) < 0 and "
                             "NOT CI95_upper(dacc(K2-X)) < 0",
                  "pareto": "bytes(K2)<=bytes(X) and (prefill or decode) mean paired latency diff <= -2% of X with "
                            "CI95_upper<0 for both X in {K1,K0}, and CI95_lower(dNLL(K2-X)) <= 0 on both datasets",
                  "pareto_rel_threshold": 0.02},
    "full": {"model": "Qwen__Qwen2.5-0.5B", "refine_layers": "all", "sweeps": 8,
             "calib_n": 128, "calib_seqlen": 2048, "calib_seed": 0, "seqlen": 2048, "wt_windows": "all",
             "c4_windows": 128, "bootstrap_B": 10000, "tc3_layers": [0, 12, 23], "tc3_M": [1, 3],
             "prefill_warmup": 3, "prefill_reps": 30, "decode_prompt": 128, "decode_steps": 64,
             "decode_warmup": 2, "decode_reps": 10,
             "budget_elements_per_sweep": 357826560},
    "smoke": {"model": "Qwen__Qwen2.5-0.5B", "refine_layers": [0], "sweeps": 1,
              "calib_n": 4, "calib_seqlen": 128, "calib_seed": 0, "seqlen": 128, "wt_windows": 4,
              "c4_windows": 4, "bootstrap_B": 1000, "tc3_layers": [0], "tc3_M": [1, 3],
              "prefill_warmup": 1, "prefill_reps": 3, "decode_prompt": 16, "decode_steps": 4,
              "decode_warmup": 1, "decode_reps": 2, "budget_elements_per_sweep": None},
}
CFG = PREREG["smoke" if SMOKE else "full"]
SEED = PREREG["seed"]
ARMS = ["K0", "K1", "K2", "K1n"]
REFINE_ARMS = ["K1", "K2", "K1n"]
BF16 = torch.bfloat16
TCS = ["TC-B03-01", "TC-B03-02", "TC-B03-03", "TC-B03-04", "TC-B03-05"]


class Log:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(time.strftime("%H:%M:%S ") + s + "\n")
        self.f.flush()


# ================================================================ backends
class BnbBackend:
    def __init__(self, bnb, device):
        self.bnb, self.device, self.name = bnb, device, f"bitsandbytes {bnb.__version__} {device} backend"

    def quantize(self, W):
        q, qs = L.quantize_k0(self.bnb, W, self.device)
        return q.flatten(), qs

    def dequant(self, packed, qs):
        return L.native_dequant(self.bnb, packed.to(self.device), qs)

    def gemm(self, packed, qs, A, bias):
        return L.native_gemm(packed.to(self.device), qs, A.to(self.device), None if bias is None else bias.to(self.device))

    def linear(self, packed, qs, bias):
        return L.make_linear4bit(self.bnb, packed.to(self.device), qs, bias)


class EmuBackend:
    """Smoke-only stand-in when bitsandbytes is unavailable (self-parity; never evidence)."""
    name = "EMULATOR (smoke: bitsandbytes unavailable) - self-parity only"

    def __init__(self, device):
        self.device = device

    def quantize(self, W):
        packed, q8, am2, off, code8, _ = R.quantize_nf4_nested(W.cpu())
        N, K = W.shape
        qs = NS(absmax=q8, state2=NS(absmax=am2, code=code8, blocksize=256), offset=off, shape=torch.Size([N, K]),
                blocksize=64, dtype=W.dtype, quant_type="nf4", code=R.NF4_LUT.clone(), nested=True)
        return packed.flatten(), qs

    def dequant(self, packed, qs):
        s = L.unfused_scale(qs.absmax, qs.state2.absmax, qs.offset, qs.state2.code)
        return R.dequantize_nf4(packed.flatten().cpu(), s.cpu(), tuple(qs.shape), qs.dtype)

    def gemm(self, packed, qs, A, bias):
        N, K = qs.shape
        s = L.fused_scale(qs.absmax, qs.state2.absmax, qs.offset, qs.state2.code)
        return R.gemm_simt(A.cpu(), packed.flatten().cpu(), s.cpu(), N, K, bias=None if bias is None else bias.cpu())

    def linear(self, packed, qs, bias):
        s = L.unfused_scale(qs.absmax, qs.state2.absmax, qs.offset, qs.state2.code)
        return L.EmuLinear4bit(packed.cpu(), s.cpu(), tuple(qs.shape), bias)


# ================================================================ assets
def load_assets(log, dev):
    """Model + data. Full mode: anything missing -> BLOCKED. Smoke: labelled fallbacks."""
    info, blocked = {}, None
    try:
        path = lm.find_dir(CFG["model"])
        info["model"] = CFG["model"]
    except FileNotFoundError:
        path = None
        if SMOKE:
            try:
                path = lm.find_dir("Qwen__Qwen2.5-0.5B-Instruct")
                info["model"] = "Qwen__Qwen2.5-0.5B-Instruct (SMOKE FALLBACK)"
            except FileNotFoundError:
                info["model"] = "SYNTHETIC 2-layer Qwen2 (SMOKE FALLBACK)"
        else:
            return None, None, None, info, "MISSING_MODEL"
    if path is not None:
        info["model_dir"] = path
        info["model_revision"] = open(os.path.join(path, "REVISION")).read().strip() \
            if os.path.exists(os.path.join(path, "REVISION")) else None
        info["model_safetensors_sha256"] = {f: sha256_file(os.path.join(path, f)) for f in sorted(os.listdir(path))
                                            if f.endswith(".safetensors")}
        model, tok = lm.load_model(path, dtype=BF16, device=dev)
    else:
        from transformers import Qwen2Config, Qwen2ForCausalLM
        torch.manual_seed(SEED)
        cfg = Qwen2Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                          tie_word_embeddings=True)
        model, tok = Qwen2ForCausalLM(cfg).to(BF16).to(dev).eval(), None
        model.config.use_cache = False
    vocab = model.config.vocab_size
    data = {}
    sl = CFG["seqlen"]
    g = torch.Generator().manual_seed(SEED + 1)
    try:
        if tok is None:
            raise FileNotFoundError("no tokenizer")
        ids, p = lm.wikitext_tokens(tok)
        info["wikitext_file_sha256"] = sha256_file(p)
    except FileNotFoundError:
        if not SMOKE:
            return None, None, None, info, "MISSING_WIKITEXT"
        ids = torch.randint(0, vocab, (sl * CFG["wt_windows"],), generator=g)
        info["wikitext"] = "SYNTHETIC random tokens (SMOKE FALLBACK)"
    nwt = ids.numel() // sl if CFG["wt_windows"] == "all" else min(CFG["wt_windows"], ids.numel() // sl)
    data["wikitext2"] = (ids, nwt)
    try:
        if tok is None:
            raise FileNotFoundError("no tokenizer")
        c4, p = lm.c4_val_tokens(tok, nwin=CFG["c4_windows"], seqlen=sl)
        info["c4_val_file_sha256"] = sha256_file(p)
        info["c4_val_file"] = os.path.basename(p)
    except FileNotFoundError:
        if not SMOKE:
            return None, None, None, info, "MISSING_C4_VAL"
        c4 = torch.randint(0, vocab, (sl * CFG["c4_windows"],), generator=g)
        info["c4_val"] = "SYNTHETIC random tokens (SMOKE FALLBACK)"
    data["c4"] = (c4, c4.numel() // sl)
    try:
        if tok is None:
            raise FileNotFoundError("no tokenizer")
        calib, p = lm.c4_calibration(tok, n=CFG["calib_n"], seqlen=CFG["calib_seqlen"], seed=CFG["calib_seed"])
        info["c4_train_file_sha256"] = sha256_file(p)
    except FileNotFoundError:
        if not SMOKE:
            return None, None, None, info, "MISSING_C4_TRAIN (no fallback: c4 validation is an eval set)"
        calib = torch.randint(0, vocab, (CFG["calib_n"], CFG["calib_seqlen"]), generator=g)
        info["calibration"] = "SYNTHETIC random tokens (SMOKE FALLBACK)"
    data["calib"] = calib
    for k in ("wikitext2", "c4"):
        info[f"{k}_tokens_sha256"] = L.sha256_tensor(data[k][0][:data[k][1] * sl])
        info[f"{k}_windows"] = data[k][1]
    info["calib_shape"] = list(calib.shape)
    info["calib_sha256"] = L.sha256_tensor(calib)
    return model, tok, data, info, blocked


# ================================================================ science
def science(ctx):
    log, be, dev, rep = ctx["log"], ctx["backend"], ctx["device"], ctx["rep"]
    model, data = ctx["model"], ctx["data"]
    T = ctx["timings"]
    nL = len(model.model.layers)
    refine_layers = list(range(nL)) if CFG["refine_layers"] == "all" else [li for li in CFG["refine_layers"] if li < nL]
    sl = CFG["seqlen"]
    # ---- FP bf16 reference (diagnostic)
    t0 = time.time()
    fp_metrics = {k: L.window_metrics(model, data[k][0], sl, data[k][1], dev) for k in ("wikitext2", "c4")}
    T["fp_eval"] = round(time.time() - t0, 1)
    log("FP bf16 ppl", {k: round(float(torch.exp(torch.tensor([w[0] for w in v]).mean())), 4) for k, v in fp_metrics.items()})
    # ---- calibration second moments (one H set for every arm)
    t0 = time.time()
    Hs, rows, cnt = L.capture_hessians(model, data["calib"], refine_layers, dev)
    T["hessians"] = round(time.time() - t0, 1)
    rep["hessians"] = {"groups": len(Hs), "tokens_per_group": sorted(set(cnt.values())),
                       "sha256_all_H_fp64": L.sha256_tensors([Hs[k] for k in sorted(Hs)]),
                       "note": "one H set, computed once and passed to every refinement arm"}
    log("H captured", len(Hs), "groups", T["hessians"], "s")
    # ---- K0 (native quantization) + tables
    t0 = time.time()
    lin = {}
    k0_rn_code_mismatch = 0
    table_mism = 0
    for li in range(nL):
        layer = model.model.layers[li]
        for name in L.LINEARS:
            m = L.getmod(layer, name)
            W = m.weight.detach().to(BF16)
            N, K = W.shape
            packed, qs = be.quantize(W)
            codes0 = R.unpack_nibbles(packed.to(dev), N * K).view(N, K)
            s_unf = L.unfused_scale(qs.absmax.to(dev), qs.state2.absmax.to(dev), qs.offset.to(dev), qs.state2.code.to(dev))
            am = L.true_absmax(W.to(dev))
            e = {"N": N, "K": K, "packed": packed, "qs": qs, "codes0": codes0,
                 "bias": None if m.bias is None else m.bias.detach().to(BF16), "s_unf": s_unf, "am": am,
                 "repack_equal": L.bits_equal(R.pack_nibbles(codes0.flatten()), packed.flatten().to(dev))}
            # diagnostic: emulator quantization (RN reciprocal model) vs native codes
            _, am_e, _, c_e = R.quantize_nf4(W.to(dev))
            e["k0_emu_rn_code_mismatch"] = int((c_e.view(N, K) != codes0).sum())
            e["k0_emu_absmax_equal"] = L.bits_equal(am_e, am)
            k0_rn_code_mismatch += e["k0_emu_rn_code_mismatch"]
            # TC-02: the K2 scoring table equals native dequantization for every (block, code)
            tc = L.table_check_codes(N, K, dev)
            nat = be.dequant(R.pack_nibbles(tc.flatten()), qs).to(dev)
            emu = L.gather_w(L.native_table(s_unf), tc).to(BF16)
            e["table_bit_mismatch"] = L.n_bit_mismatch(nat.view(N, K), emu)
            table_mism += e["table_bit_mismatch"]
            lin[(li, name)] = e
    T["k0_and_tables"] = round(time.time() - t0, 1)
    log("K0 quantized", len(lin), "linears; emulator(RN) code mismatches", k0_rn_code_mismatch,
        "; native-table bit mismatches", table_mism, T["k0_and_tables"], "s")
    # ---- refinement (bounded, identical for every refinement arm)
    codes = {a: {} for a in ARMS}
    for key, e in lin.items():
        codes["K0"][key] = e["codes0"]
    tables = {"K1": lambda e: L.fq_table(e["s_unf"]), "K2": lambda e: L.native_table(e["s_unf"]),
              "K1n": lambda e: L.fq_table(e["am"])}
    refine_stats = {a: {} for a in REFINE_ARMS}
    proposals = {a: 0 for a in REFINE_ARMS}
    t_ref = {}
    for arm in REFINE_ARMS:
        t0 = time.time()
        for li in range(nL):
            for g, names in L.GROUPS:
                keys = [(li, n) for n in names]
                if li not in refine_layers:
                    for k in keys:
                        codes[arm][k] = lin[k]["codes0"]
                    continue
                Wg = torch.cat([L.getmod(model.model.layers[li], n).weight.detach().to(BF16).to(dev) for n in names])
                tab = torch.cat([tables[arm](lin[k]) for k in keys])
                c0 = torch.cat([lin[k]["codes0"] for k in keys])
                cg, st, _ = L.refine_cd(Wg, Hs[(li, g)], tab, c0, CFG["sweeps"])
                proposals[arm] += st["proposals"]
                refine_stats[arm][f"{li}.{g}"] = st
                r0 = 0
                for k in keys:
                    codes[arm][k] = cg[r0:r0 + lin[k]["N"]]
                    r0 += lin[k]["N"]
            if li % 6 == 0 or li == nL - 1:
                log(f"refine {arm} layer {li} done ({round(time.time() - t0, 1)} s)")
        t_ref[arm] = round(time.time() - t0, 1)
    T["refine"] = t_ref
    # ---- per-linear objectives: own (arm table) and native (emulator) for every arm's final codes
    obj_rows = []
    for li in refine_layers:
        for g, names in L.GROUPS:
            H = Hs[(li, g)]
            for n in names:
                e = lin[(li, n)]
                W = L.getmod(model.model.layers[li], n).weight.detach().to(BF16).to(dev)
                denom = float(L.row_objective(W.double(), torch.zeros_like(W, dtype=torch.float64), H).sum())
                tn = L.native_table(e["s_unf"])
                row = {"layer": li, "linear": n, "N": e["N"], "K": e["K"], "wHw": denom}
                for arm in ARMS:
                    c = codes[arm][(li, n)].to(dev)
                    row[f"native_obj_{arm}"] = float(L.row_objective(L.gather_w(tn, c), W, H).sum())
                    if arm != "K0":
                        tab = tables[arm](e)
                        row[f"own_obj_{arm}"] = float(L.row_objective(L.gather_w(tab, c), W, H).sum())
                        row[f"own_obj_K0_under_{arm}"] = float(L.row_objective(L.gather_w(tab, e["codes0"]), W, H).sum())
                        row[f"changed_vs_K0_{arm}"] = int((c != e["codes0"]).sum())
                row["K2_vs_K1_codes_differ"] = int((codes["K2"][(li, n)] != codes["K1"][(li, n)]).sum())
                obj_rows.append(row)
    rep["objectives"] = obj_rows
    # ---- pack + bytes/state identity (TC-01) + native dequant parity (TC-03a)
    t0 = time.time()
    packed = {a: {} for a in ARMS}
    qstates = {a: {} for a in ARMS}
    tc01 = {"packed_len_equal": True, "qs_identical": True, "k0_repack_equal": True, "per_arm_packed_bytes": {}}
    tc03a = {a: {"linears": 0, "bit_mismatch": 0} for a in ARMS}
    import copy
    for key, e in lin.items():
        tc01["k0_repack_equal"] &= e["repack_equal"]
        for arm in ARMS:
            if arm == "K0":
                pk, qs = e["packed"].to(dev), e["qs"]
            else:
                pk = R.pack_nibbles(codes[arm][key].to(dev).flatten())
                try:
                    qs = copy.deepcopy(e["qs"])
                except Exception:  # noqa: BLE001
                    qs = e["qs"]
            packed[arm][key], qstates[arm][key] = pk, qs
            tc01["packed_len_equal"] &= pk.numel() == e["packed"].numel() and pk.dtype == e["packed"].dtype
            same = L.qs_identical(qs, e["qs"])
            tc01["qs_identical"] &= all(same.values())
            tc01["per_arm_packed_bytes"][arm] = tc01["per_arm_packed_bytes"].get(arm, 0) + pk.numel() * pk.element_size()
            nat = be.dequant(pk, qs).to(dev).view(e["N"], e["K"])
            emu = L.gather_w(L.native_table(e["s_unf"]), codes[arm][key].to(dev)).to(BF16)
            tc03a[arm]["linears"] += 1
            tc03a[arm]["bit_mismatch"] += L.n_bit_mismatch(nat, emu)
    T["pack_and_dequant_parity"] = round(time.time() - t0, 1)
    log("TC-01", {k: v for k, v in tc01.items()}, "TC-03a", tc03a)
    # ---- TC-03b: SIMT decode kernel vs emulator on real calibration rows
    t0 = time.time()
    tc03b = {"cases": 0, "outputs": 0, "bit_mismatch": 0, "examples": []}
    for li in CFG["tc3_layers"]:
        if li not in refine_layers:
            continue
        for g, names in L.GROUPS:
            Arows = rows[(li, g)].to(BF16)
            for n in names:
                e = lin[(li, n)]
                for arm in ARMS:
                    for M in CFG["tc3_M"]:
                        A = Arows[:M].contiguous()
                        out = be.gemm(packed[arm][(li, n)], qstates[arm][(li, n)], A, e["bias"]).to(dev)
                        sf = L.fused_scale(e["qs"].absmax.to(dev), e["qs"].state2.absmax.to(dev), e["qs"].offset.to(dev),
                                           e["qs"].state2.code.to(dev))
                        emu = R.gemm_simt(A.to(dev), packed[arm][(li, n)].to(dev), sf, e["N"], e["K"],
                                          bias=None if e["bias"] is None else e["bias"].to(dev))
                        mm = L.n_bit_mismatch(out.view(M, e["N"]), emu.view(M, e["N"]))
                        tc03b["cases"] += 1
                        tc03b["outputs"] += out.numel()
                        tc03b["bit_mismatch"] += mm
                        if mm and len(tc03b["examples"]) < 10:
                            tc03b["examples"].append(f"{li}.{n}:{arm}:M{M}:{mm}")
    T["tc03b_simt"] = round(time.time() - t0, 1)
    log("TC-03b", tc03b)
    # ---- build arm models (native bnb Linear4bit) and the emulated-weight twin for TC-03c
    t0 = time.time()
    arm_models = {}
    for arm in ARMS:
        m = L.clone_model(model)
        for (li, n), e in lin.items():
            L.setmod(m.model.layers[li], n, be.linear(packed[arm][(li, n)], qstates[arm][(li, n)], e["bias"]))
        m.eval()
        arm_models[arm] = m
    tc03c = {}
    for arm in ["K0", "K1", "K2"]:
        twin = L.clone_model(model)
        for (li, n), e in lin.items():
            mod = L.getmod(twin.model.layers[li], n)
            mod.weight.data = L.gather_w(L.native_table(e["s_unf"]), codes[arm][(li, n)].to(dev)).to(BF16).to(mod.weight.device)
        a = L.window_logits(arm_models[arm], data["wikitext2"][0], sl, dev)
        b = L.window_logits(twin, data["wikitext2"][0], sl, dev)
        tc03c[arm] = {"bitwise_equal": L.bits_equal(a, b), "max_abs_logit_diff": float((a - b).abs().max())}
        del twin
    T["build_and_tc03c"] = round(time.time() - t0, 1)
    log("TC-03c", tc03c)
    # ---- TC-04 quality with the native kernel
    t0 = time.time()
    win = {"FP_bf16": fp_metrics}
    for arm in ARMS:
        win[arm] = {k: L.window_metrics(arm_models[arm], data[k][0], sl, data[k][1], dev) for k in ("wikitext2", "c4")}
        log("eval", arm, {k: round(float(torch.exp(torch.tensor([w[0] for w in v]).mean())), 4) for k, v in win[arm].items()})
    T["eval"] = round(time.time() - t0, 1)
    B = CFG["bootstrap_B"]
    comps = [("K2", "K1"), ("K2", "K0"), ("K1", "K0"), ("K2", "K1n"), ("K1", "K1n"), ("K1n", "K0")]
    boot = {}
    for a, b in comps:
        for ds in ("wikitext2", "c4"):
            dn = [x[0] - y[0] for x, y in zip(win[a][ds], win[b][ds])]
            da = [x[2] - y[2] for x, y in zip(win[a][ds], win[b][ds])]
            boot[f"{a}-{b}:{ds}:nll"] = L.paired_bootstrap(dn, B, PREREG["bootstrap_seed_quality"])
            boot[f"{a}-{b}:{ds}:acc"] = L.paired_bootstrap(da, B, PREREG["bootstrap_seed_quality"])
    rep["bootstrap_quality"] = boot
    # ---- TC-05 deployment
    t0 = time.time()
    deploy = {a: {} for a in ARMS}
    bnb_mod = ctx.get("bnb")
    for arm in ARMS:
        deploy[arm]["bytes"] = L.module_physical_bytes(arm_models[arm], bnb_mod if isinstance(be, BnbBackend) else None)
        deploy[arm]["serialized_state_dict_bytes"] = L.serialized_bytes(arm_models[arm])
        deploy[arm]["packed_sha256"] = L.sha256_tensor(torch.cat([packed[arm][k].flatten().cpu() for k in sorted(packed[arm])]))
    x = data["wikitext2"][0][:sl].unsqueeze(0).to(dev)
    cuda = str(dev).startswith("cuda")
    for arm in ARMS:
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            with torch.no_grad():
                arm_models[arm](x)
            torch.cuda.synchronize()
            deploy[arm]["peak_mem_above_resident_bytes"] = torch.cuda.max_memory_allocated() - base
        else:
            deploy[arm]["peak_mem_above_resident_bytes"] = None
    for _ in range(CFG["prefill_warmup"]):
        for arm in ARMS:
            L.time_prefill(arm_models[arm], x, dev)
    pre = {a: [] for a in ARMS}
    for r in range(CFG["prefill_reps"]):
        order = ARMS[r % len(ARMS):] + ARMS[:r % len(ARMS)]
        for arm in order:
            pre[arm].append(L.time_prefill(arm_models[arm], x, dev))
    prompt = data["wikitext2"][0][:CFG["decode_prompt"]].unsqueeze(0).to(dev)
    for _ in range(CFG["decode_warmup"]):
        for arm in ARMS:
            L.time_decode(arm_models[arm], prompt, CFG["decode_steps"], dev)
    dec = {a: [] for a in ARMS}
    for r in range(CFG["decode_reps"]):
        order = ARMS[r % len(ARMS):] + ARMS[:r % len(ARMS)]
        for arm in order:
            dec[arm].append(L.time_decode(arm_models[arm], prompt, CFG["decode_steps"], dev))
    lat_boot = {}
    for arm in ARMS:
        deploy[arm]["prefill_s"] = pre[arm]
        deploy[arm]["decode_s_per_token"] = dec[arm]
        deploy[arm]["prefill_mean_s"] = sum(pre[arm]) / len(pre[arm])
        deploy[arm]["decode_mean_s_per_token"] = sum(dec[arm]) / len(dec[arm])
        deploy[arm]["prefill_tokens_per_s"] = sl / deploy[arm]["prefill_mean_s"]
        deploy[arm]["decode_tokens_per_s"] = 1.0 / deploy[arm]["decode_mean_s_per_token"]
    for a, b in [("K2", "K1"), ("K2", "K0"), ("K1", "K0")]:
        for kind, src in (("prefill", pre), ("decode", dec)):
            lat_boot[f"{a}-{b}:{kind}"] = L.paired_bootstrap([p - q for p, q in zip(src[a], src[b])], B,
                                                             PREREG["bootstrap_seed_latency"])
            lat_boot[f"{a}-{b}:{kind}"]["ref_mean_s"] = sum(src[b]) / len(src[b])
    rep["bootstrap_latency"] = lat_boot
    T["deploy"] = round(time.time() - t0, 1)
    log("deploy", {a: {k: deploy[a][k] for k in ("prefill_mean_s", "decode_mean_s_per_token")} for a in ARMS})
    # ---- assemble
    budget = None
    if CFG["budget_elements_per_sweep"] is not None:
        budget = CFG["sweeps"] * CFG["budget_elements_per_sweep"] * 16
    else:
        budget = CFG["sweeps"] * 16 * sum(lin[(li, n)]["N"] * lin[(li, n)]["K"] for li in refine_layers for n in L.LINEARS)
    mono = {}
    for arm in REFINE_ARMS:
        ok = all(all(b <= a for a, b in zip(st["objective_by_sweep"], st["objective_by_sweep"][1:]))
                 for st in refine_stats[arm].values())
        ok_final = all(r[f"own_obj_{arm}"] <= r[f"own_obj_K0_under_{arm}"] for r in obj_rows)
        mono[arm] = {"objective_non_increasing_every_group": ok, "final_le_K0_every_linear": ok_final,
                     "reverted_rows": sum(sum(st["reverted_rows_by_sweep"]) for st in refine_stats[arm].values())}
    rep.update({"lin_summary": {f"{li}.{n}": {"N": e["N"], "K": e["K"], "k0_emu_rn_code_mismatch": e["k0_emu_rn_code_mismatch"],
                                               "k0_emu_absmax_equal": e["k0_emu_absmax_equal"],
                                               "table_bit_mismatch": e["table_bit_mismatch"], "repack_equal": e["repack_equal"]}
                                for (li, n), e in lin.items()},
                "refine_stats": refine_stats, "proposals": proposals, "budget": budget, "monotone": mono,
                "tc01": tc01, "tc03a": tc03a, "tc03b": tc03b, "tc03c": tc03c, "deploy": deploy,
                "table_bit_mismatch_total": table_mism, "k0_emu_rn_code_mismatch_total": k0_rn_code_mismatch,
                "refine_layers": refine_layers, "n_layers": nL})
    ctx["win"] = win
    ctx["codes_sha"] = {a: deploy[a]["packed_sha256"] for a in ARMS}
    return rep


# ================================================================ decision
def ppl(ws):
    return float(torch.exp(torch.tensor([w[0] for w in ws], dtype=torch.float64).mean()))


def decide(rep, blocked, errors, cpu_ok, smoke):
    crit = []
    env = rep.get("env", {})
    crit.append({"id": "ENV", "desc": "CUDA GPU + bitsandbytes 0.51.0 CUDA backend + model/data assets present; B02 "
                                      "prerequisite PASS (CONTINUE) recorded",
                 "passed": blocked is None and env.get("cuda_available", False) and env.get("bnb_version") == PREREG["bnb_version"]
                 and rep.get("dependency", {}).get("ok", False),
                 "measured": {"blocked": blocked, "device": env.get("device"), "bnb": env.get("bnb_version"),
                              "dependency": rep.get("dependency")}})
    sci = "science" not in errors and "tc01" in rep
    t1 = rep.get("tc01", {})
    tb = t1.get("per_arm_packed_bytes", {})
    dep = rep.get("deploy", {})
    tot = {a: dep.get(a, {}).get("bytes", {}).get("total_bytes") for a in ARMS}
    crit.append({"id": "TC-B03-01", "desc": "matched baselines: every arm's packed bytes == K0, quant_state bit-identical, "
                                            "total physical bytes equal; one H set + one calibration tensor for all arms",
                 "passed": sci and t1.get("packed_len_equal", False) and t1.get("qs_identical", False)
                 and t1.get("k0_repack_equal", False) and len(set(tb.values())) == 1 and len(set(tot.values())) == 1
                 and None not in tot.values(),
                 "measured": {"packed_bytes": tb, "total_bytes": tot, "qs_identical": t1.get("qs_identical"),
                              "hessians": rep.get("hessians"), "calib_sha256": rep.get("assets", {}).get("calib_sha256")}})
    mono = rep.get("monotone", {})
    props = rep.get("proposals", {})
    crit.append({"id": "TC-B03-02", "desc": "bounded refinement: proposals == preregistered budget for K1/K2/K1n; exact "
                                            "own objective non-increasing per sweep and final <= K0 per linear; K2 table "
                                            "== native dequant for every (block, code); every final candidate re-scored "
                                            "with the emulator's native objective",
                 "passed": sci and all(props.get(a) == rep.get("budget") for a in REFINE_ARMS)
                 and all(m["objective_non_increasing_every_group"] and m["final_le_K0_every_linear"] for m in mono.values())
                 and len(mono) == 3 and rep.get("table_bit_mismatch_total") == 0 and len(rep.get("objectives", [])) > 0,
                 "measured": {"proposals": props, "budget": rep.get("budget"), "monotone": mono,
                              "table_bit_mismatch_total": rep.get("table_bit_mismatch_total")}})
    a3, b3, c3 = rep.get("tc03a", {}), rep.get("tc03b", {}), rep.get("tc03c", {})
    crit.append({"id": "TC-B03-03", "desc": "native execution confirmation (tolerance 0): native dequantize_4bit of every "
                                            "serialized linear == emulator; native SIMT gemm_4bit == emulator on the sample; "
                                            "native-model logits == emulated-weight-model logits",
                 "passed": sci and len(a3) == 4 and all(v["linears"] > 0 and v["bit_mismatch"] == 0 for v in a3.values())
                 and b3.get("cases", 0) > 0 and b3.get("bit_mismatch", 1) == 0
                 and len(c3) == 3 and all(v["bitwise_equal"] for v in c3.values()),
                 "measured": {"dequant": a3, "simt": {k: b3.get(k) for k in ("cases", "outputs", "bit_mismatch", "examples")},
                              "e2e_logits": c3}})
    bq = rep.get("bootstrap_quality", {})
    crit.append({"id": "TC-B03-04", "desc": "model quality measured with the native kernel (ppl/NLL + top-1 accuracy, "
                                            "wikitext-2 + C4) for all arms, paired bootstrap CIs computed",
                 "passed": sci and all(f"K2-{x}:{d}:{m}" in bq for x in ("K1", "K0") for d in ("wikitext2", "c4")
                                       for m in ("nll", "acc")),
                 "measured": {k: v for k, v in bq.items() if k.startswith(("K2-K1:", "K2-K0:"))}})
    lb = rep.get("bootstrap_latency", {})
    crit.append({"id": "TC-B03-05", "desc": "deployment measured on the same device: bytes, peak memory, prefill/decode "
                                            "latency, throughput for all arms",
                 "passed": sci and all(f"K2-{x}:{k}" in lb for x in ("K1", "K0") for k in ("prefill", "decode"))
                 and all(dep.get(a, {}).get("peak_mem_above_resident_bytes") is not None for a in ARMS),
                 "measured": {a: {k: dep.get(a, {}).get(k) for k in ("bytes", "serialized_state_dict_bytes",
                                                                       "peak_mem_above_resident_bytes", "prefill_mean_s",
                                                                       "decode_mean_s_per_token", "prefill_tokens_per_s",
                                                                       "decode_tokens_per_s")} for a in ARMS}})
    crit.append({"id": "CPU_TESTS", "desc": "jobs/B03/test_b03.py passes", "passed": cpu_ok, "measured": rep.get("cpu_tests")})
    # ---- benefit
    q_detail = {}
    q_gain = sci and bool(bq)
    for x in ("K1", "K0"):
        for d in ("wikitext2", "c4"):
            n_ = bq.get(f"K2-{x}:{d}:nll")
            a_ = bq.get(f"K2-{x}:{d}:acc")
            ok = n_ is not None and a_ is not None and n_["ci95"][1] < 0 and not (a_["ci95"][1] < 0)
            q_detail[f"K2-{x}:{d}"] = ok
            q_gain = q_gain and ok
    p_detail = {}
    p_gain = sci and bool(lb)
    rel = PREREG["gain_rule"]["pareto_rel_threshold"]
    for x in ("K1", "K0"):
        bytes_ok = tot.get("K2") is not None and tot.get(x) is not None and tot["K2"] <= tot[x]
        lat_ok = False
        for kind in ("prefill", "decode"):
            s = lb.get(f"K2-{x}:{kind}")
            if s and s["mean"] <= -rel * s["ref_mean_s"] and s["ci95"][1] < 0:
                lat_ok = True
        qual_ok = all((bq.get(f"K2-{x}:{d}:nll") or {"ci95": [1, 1]})["ci95"][0] <= 0 for d in ("wikitext2", "c4"))
        p_detail[x] = {"bytes_ok": bytes_ok, "latency_gain": lat_ok, "quality_not_worse": qual_ok}
        p_gain = p_gain and bytes_ok and lat_ok and qual_ok
    crit.append({"id": "B3_NATIVE_BENEFIT", "desc": "QUALITY_GAIN (K2 beats K1 and K0 on native NLL, CI95 excludes 0, both "
                                                    "datasets, task metric not significantly worse) OR PARETO_GAIN",
                 "passed": bool(q_gain or p_gain), "measured": {"quality_gain": bool(q_gain), "quality_detail": q_detail,
                                                                "pareto_gain": bool(p_gain), "pareto_detail": p_detail}})
    eng_ok = all(c["passed"] for c in crit if c["id"] not in ("B3_NATIVE_BENEFIT",))
    if smoke:
        status, cls = "BLOCKED", "SMOKE_NON_EVIDENCE"
        text = "SMOKE RUN — NON-EVIDENCE. CPU harness check only; no statement about KCQ."
    elif blocked:
        status, cls = "BLOCKED", f"BLOCKED_{blocked}"
        text = f"Gate B3: **BLOCKED** — {blocked}. No KCQ benefit claim."
    elif all(c["passed"] for c in crit):
        status, cls = "PASS", "KCQ_NATIVE_BENEFIT_DEMONSTRATED"
        text = ("Gate B3: **PASS** — at identical physical bytes the native-semantics refinement (K2) "
                + ("improves native-kernel quality over both the fake-quant-scored refinement (K1) and bnb's own NF4 (K0)"
                   if q_gain else "gives a measured quality/latency Pareto gain") + " with paired-bootstrap CIs excluding 0.")
    elif eng_ok:
        status, cls = "FAIL", "KCQ_ENGINEERING_PARITY_FINDING"
        text = ("Gate B3: **FAIL** — every engineering criterion passed (same bytes, bounded refinement, native kernel == "
                "emulator) but the native-scored refinement K2 did not beat both K1 and K0 with CIs excluding 0 and gave no "
                "measured Pareto gain: **KCQ remains an engineering parity finding** (no native-benefit method claim).")
    else:
        status, cls = "FAIL", "HARNESS_OR_CONTRACT_FAILURE"
        failed = [c["id"] for c in crit if not c["passed"]]
        text = f"Gate B3: **FAIL** — criteria not met: {failed}; errors: {list(errors)}. No KCQ conclusion can be drawn."
    return status, cls, text, crit


# ================================================================ outputs
def write_outputs(d, rep, ctx, status, cls, text, crit):
    win = ctx.get("win", {})
    dep = rep.get("deploy", {})
    sl = CFG["seqlen"]
    # native_model_metrics.csv
    with open(os.path.join(d, "native_model_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "dataset", "n_windows", "seqlen", "ppl", "mean_nll", "top1_acc", "physical_bytes_total",
                    "packed_code_bytes", "quant_state_bytes", "serialized_state_dict_bytes", "peak_mem_above_resident_bytes",
                    "prefill_mean_s", "prefill_tokens_per_s", "decode_mean_s_per_token", "decode_tokens_per_s", "kernel"])
        for arm in ["FP_bf16"] + ARMS:
            for ds in ("wikitext2", "c4"):
                ws = win.get(arm, {}).get(ds)
                if not ws:
                    continue
                dp = dep.get(arm, {})
                by = dp.get("bytes", {})
                w.writerow([arm, ds, len(ws), sl, ppl(ws), sum(x[0] for x in ws) / len(ws), sum(x[2] for x in ws) / len(ws),
                            by.get("total_bytes"), by.get("packed_code_bytes"), by.get("quant_state_bytes"),
                            dp.get("serialized_state_dict_bytes"), dp.get("peak_mem_above_resident_bytes"),
                            dp.get("prefill_mean_s"), dp.get("prefill_tokens_per_s"), dp.get("decode_mean_s_per_token"),
                            dp.get("decode_tokens_per_s"),
                            "torch bf16 (unquantized)" if arm == "FP_bf16" else rep.get("env", {}).get("native")])
    with open(os.path.join(d, "per_window_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "dataset", "window", "mean_nll", "sum_nll", "top1_acc", "n_tokens"])
        for arm, dd in win.items():
            for ds, ws in dd.items():
                for i, x in enumerate(ws):
                    w.writerow([arm, ds, i, *x])
    objs = rep.get("objectives", [])
    if objs:
        with open(os.path.join(d, "layer_objectives.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(objs[0].keys()))
            w.writeheader()
            w.writerows(objs)
    man = {"job": "B03", "smoke_non_evidence": SMOKE, "format": PREREG["format"], "arms": PREREG["arms"],
           "refinement": PREREG["refinement"], "sweeps": CFG["sweeps"], "budget_proposals": rep.get("budget"),
           "proposals_used": rep.get("proposals"), "refine_layers": rep.get("refine_layers"),
           "calibration": {k: rep.get("assets", {}).get(k) for k in ("calib_shape", "calib_sha256", "c4_train_file_sha256")},
           "hessians": rep.get("hessians"), "candidates": {}}
    for arm in ARMS:
        man["candidates"][arm] = {
            "description": PREREG["arms"][arm], "packed_sha256": dep.get(arm, {}).get("packed_sha256"),
            "physical_bytes": dep.get(arm, {}).get("bytes"),
            "codes_changed_vs_K0": sum(r.get(f"changed_vs_K0_{arm}", 0) for r in objs) if arm != "K0" else 0,
            "native_objective_total": sum(r[f"native_obj_{arm}"] for r in objs) if objs else None,
            "own_objective_total": sum(r[f"own_obj_{arm}"] for r in objs) if objs and arm != "K0" else None,
            "own_objective_total_K0": sum(r[f"own_obj_K0_under_{arm}"] for r in objs) if objs and arm != "K0" else None,
            "refine_objective_by_sweep_total": ([sum(st["objective_by_sweep"][s] for st in rep["refine_stats"][arm].values())
                                                 for s in range(CFG["sweeps"] + 1)] if arm in rep.get("refine_stats", {})
                                                and rep["refine_stats"][arm] else None),
            "reverted_rows": rep.get("monotone", {}).get(arm, {}).get("reverted_rows")}
    if objs:
        man["wHw_total"] = sum(r["wHw"] for r in objs)
        man["K2_vs_K1_codes_differ"] = sum(r["K2_vs_K1_codes_differ"] for r in objs)
    json.dump(man, open(os.path.join(d, "kcq_candidate_manifest.json"), "w"), indent=1, default=str)
    # ---- gate markdown
    lines = [f"# B03 — KCQ Bounded Native-Semantics Code Refinement — gate B3: **{status}**"
             f"{' (SMOKE — NON-EVIDENCE)' if SMOKE else ''}", "",
             f"Run dir: `{os.path.relpath(d, ROOT)}` · job W3-02 · wave 3 · track KCQ · classification **{cls}** · "
             f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", ""]
    if SMOKE:
        lines += ["> **SMOKE RUN — NOT EVIDENCE.** CPU only; 'native' is the bitsandbytes CPU backend (not the CUDA kernel) "
                  "or the emulator itself; tiny sizes, possibly synthetic model/data. Do not cite.", ""]
    lines += ["## Question", "At identical physical bytes, does refining NF4 codes with an objective scored by the bit-exact "
              "native inference math (K2) beat the identical refinement scored with fake-quant math (K1) and bnb's own NF4 (K0) "
              "on native-kernel quality, or give a real quality/latency Pareto gain?", "",
              "## Criteria", "", "| id | passed | criterion |", "|---|---|---|"]
    for c in crit:
        lines.append(f"| {c['id']} | {'yes' if c['passed'] else 'NO'} | {c['desc']} |")
    lines += ["", "## Native-kernel quality (ppl; top-1 next-token accuracy)", "",
              "| arm | wikitext-2 ppl | C4 ppl | wikitext-2 acc | C4 acc | bytes |", "|---|---|---|---|---|---|"]
    for arm in ["FP_bf16"] + ARMS:
        if arm in win:
            wv, cv = win[arm]["wikitext2"], win[arm]["c4"]
            lines.append(f"| {arm} | {ppl(wv):.4f} | {ppl(cv):.4f} | {sum(x[2] for x in wv) / len(wv):.5f} | "
                         f"{sum(x[2] for x in cv) / len(cv):.5f} | {dep.get(arm, {}).get('bytes', {}).get('total_bytes', '-')} |")
    bq = rep.get("bootstrap_quality", {})
    if bq:
        lines += ["", "## Paired bootstrap over windows (mean per-window difference, 95 % CI)", "",
                  "| comparison | dataset | ΔNLL mean | ΔNLL CI95 | Δacc mean | Δacc CI95 |", "|---|---|---|---|---|---|"]
        for k in bq:
            if k.endswith(":nll"):
                a, ds, _ = k.split(":")
                n_, a_ = bq[k], bq[f"{a}:{ds}:acc"]
                lines.append(f"| {a}{' (primary)' if a in ('K2-K1', 'K2-K0') else ''} | {ds} | {n_['mean']:+.6f} | "
                             f"[{n_['ci95'][0]:+.6f}, {n_['ci95'][1]:+.6f}] | {a_['mean']:+.6f} | "
                             f"[{a_['ci95'][0]:+.6f}, {a_['ci95'][1]:+.6f}] |")
    lb = rep.get("bootstrap_latency", {})
    if lb:
        lines += ["", "## Deployment (same device; paired bootstrap over repetitions)", "",
                  "| arm | prefill s (2048 tok) | prefill tok/s | decode ms/tok | decode tok/s | peak MB above resident |",
                  "|---|---|---|---|---|---|"]
        for arm in ARMS:
            dp = dep[arm]
            pm = dp.get("peak_mem_above_resident_bytes")
            lines.append(f"| {arm} | {dp['prefill_mean_s']:.4f} | {dp['prefill_tokens_per_s']:.0f} | "
                         f"{1e3 * dp['decode_mean_s_per_token']:.3f} | {dp['decode_tokens_per_s']:.1f} | "
                         f"{'-' if pm is None else round(pm / 2 ** 20, 1)} |")
        lines += ["", "| comparison | Δ mean s | CI95 | rel. to ref |", "|---|---|---|---|"]
        for k, v in lb.items():
            lines.append(f"| {k} | {v['mean']:+.6f} | [{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}] | {v['mean'] / v['ref_mean_s']:+.4%} |")
    if objs:
        lines += ["", "## Layer proxy (never sufficient for a pass)", "",
                  "Σ native objective / Σ wHw: " + ", ".join(f"{a} {sum(r[f'native_obj_{a}'] for r in objs) / man['wHw_total']:.6e}"
                                                         for a in ARMS),
                  "; codes changed vs K0: " + ", ".join(f"{a} {man['candidates'][a]['codes_changed_vs_K0']}" for a in REFINE_ARMS),
                  f"; K2 vs K1 codes differ: {man['K2_vs_K1_codes_differ']}"]
    lines += ["", "## Native execution confirmation", "", "```", json.dumps({"dequant": rep.get("tc03a"), "simt": rep.get("tc03b"),
                                                                            "e2e_logits": rep.get("tc03c"),
                                                                            "table_bit_mismatch_total": rep.get("table_bit_mismatch_total"),
                                                                            "k0_emulator_RN_code_mismatch_total (diagnostic)":
                                                                                rep.get("k0_emu_rn_code_mismatch_total")},
                                                                           indent=1, default=str), "```"]
    if rep.get("errors"):
        lines += ["", "## Errors", "```", json.dumps(rep["errors"], indent=1)[:6000], "```"]
    lines += ["", "## Decision", text, "", f"Classification: **{cls}**", "",
              f"Timing (s): {json.dumps(rep.get('timings', {}))}", ""]
    txt = "\n".join(lines)
    open(os.path.join(d, "B03_GATE.md"), "w").write(txt)
    open(os.path.join(d, "report.md"), "w").write(
        txt + "\n## Method\nSee jobs/B03/PREREG_B03.md (copied to src/). Raw: b03_results.json, per_window_metrics.csv, "
              "layer_objectives.csv, kcq_candidate_manifest.json, native_model_metrics.csv.\n\n## Limitations\n"
              "- Held-out task metric is top-1 next-token accuracy (no downstream task datasets are staged offline).\n"
              "- H from the unquantized bf16 model (non-sequential); one model (Qwen2.5-0.5B), one format (NF4 bs64 nested).\n"
              "- The refinement objective targets the prefill (dequant+cuBLAS) path; the decode SIMT path is verified and "
              "timed but not optimized.\n")


# ================================================================ main
def main():
    t_start = time.time()
    d = run_dir("B03_SMOKE" if SMOKE else "B03")
    log = Log(os.path.join(d, "run_log.txt"))
    log("B03 start", "SMOKE (non-evidence)" if SMOKE else "FULL", d)
    os.makedirs(os.path.join(d, "src"), exist_ok=True)
    for f in ("run.py", "b03_lib.py", "test_b03.py", "PREREG_B03.md"):
        if os.path.exists(os.path.join(HERE, f)):
            shutil.copy(os.path.join(HERE, f), os.path.join(d, "src", f))
    if SMOKE:
        open(os.path.join(d, "NON_EVIDENCE.md"), "w").write(
            "SMOKE RUN — NOT EVIDENCE. CPU harness check of jobs/B03/run.py at tiny sizes. 'native' = bitsandbytes CPU "
            "backend (not the CUDA kernel) or the emulator itself; model/data may be fallbacks. Do not cite.\n")
    timings, errors = {}, {}
    rep = {"mode": "smoke" if SMOKE else "full", "prereg": PREREG, "prereg_md_sha256": sha256_file(os.path.join(HERE, "PREREG_B03.md")),
           "timings": timings, "errors": errors}
    # ---- dependency (B02 gate) and emulator hash
    gp = os.path.join(ROOT, PREREG["b02_gate"]["path"])
    dep = {"prereg_recorded": PREREG["b02_gate"]}
    if os.path.exists(gp):
        g = json.load(open(gp))
        dep.update({"file_present": True, "sha256": sha256_file(gp), "status": g.get("status"),
                    "kcq": g.get("measured", {}).get("kcq_method_claim")})
        dep["ok"] = dep["sha256"] == PREREG["b02_gate"]["sha256"] and dep["status"] == "PASS" and \
            str(dep["kcq"]).startswith("CONTINUE")
    else:
        dep.update({"file_present": False, "ok": True,
                    "note": "runs/ not shipped with this kernel; prerequisite recorded at preregistration (sha256 above)"})
    emu_sha = sha256_file(os.path.join(ROOT, "jobs", "B01", "bnb_nf4_reference.py"))
    dep["emulator_sha256_ok"] = emu_sha == PREREG["emulator_sha256"]
    dep["ok"] = dep["ok"] and dep["emulator_sha256_ok"]
    rep["dependency"] = dep
    # ---- environment
    cuda = torch.cuda.is_available()
    env = {"cuda_available": cuda, "torch": torch.__version__, "torch_cuda": torch.version.cuda, "python": sys.version}
    if cuda:
        p = torch.cuda.get_device_properties(0)
        env.update({"device": p.name, "capability": f"sm_{p.major}{p.minor}", "total_mem_gb": round(p.total_memory / 2 ** 30, 1)})
    blocked = None
    dev = "cuda" if cuda else "cpu"
    bnb, binfo = None, {"how": "not attempted (no GPU)"}
    if not cuda and not SMOKE:
        blocked = "NO_GPU"
    else:
        try:
            import b02_lib
            target = tempfile.mkdtemp(prefix="b03_bnb_") if SMOKE else os.environ.get("QV02_BNB_TARGET")
            bnb, binfo = b02_lib.ensure_bnb(target=target, log=log)
        except Exception:  # noqa: BLE001
            bnb, binfo = None, {"how": "error", "error": traceback.format_exc()[-2000:]}
        if bnb is None and not SMOKE:
            blocked = "NO_BNB_WHEEL" if binfo.get("how") == "missing" else "BNB_IMPORT_FAILED"
        elif bnb is not None and bnb.__version__ != PREREG["bnb_version"] and not SMOKE:
            blocked = f"BNB_VERSION_MISMATCH({bnb.__version__})"
    env["bitsandbytes"] = binfo
    env["bnb_version"] = getattr(bnb, "__version__", None)
    backend = None
    if blocked is None:
        if bnb is not None:
            try:
                be = BnbBackend(bnb, dev)
                Wt = (torch.randn(8, 128, generator=torch.Generator().manual_seed(1)) * 0.05).to(BF16)
                q, qs = be.quantize(Wt)
                be.dequant(q, qs)
                be.gemm(q, qs, torch.randn(1, 128).to(BF16).to(dev), None)
                backend = be
            except Exception:  # noqa: BLE001
                env["native_probe_error"] = traceback.format_exc()[-3000:]
                if not SMOKE:
                    blocked = "NATIVE_KERNEL_UNAVAILABLE_ON_TARGET"
        if backend is None and SMOKE:
            backend = EmuBackend(dev)
    env["native"] = getattr(backend, "name", None)
    rep["env"] = env
    log("env", json.dumps({k: v for k, v in env.items() if k != "bitsandbytes"}, default=str)[:1500])
    # ---- CPU tests
    t0 = time.time()
    pt = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "test_b03.py"),
                         f"--junitxml={os.path.join(d, 'test_junit.xml')}"], capture_output=True, text=True, cwd=ROOT)
    open(os.path.join(d, "test_log.txt"), "w").write(pt.stdout + pt.stderr)
    rep["cpu_tests"] = {"returncode": pt.returncode, "tail": pt.stdout.strip().splitlines()[-1:] if pt.stdout else []}
    timings["cpu_tests"] = round(time.time() - t0, 1)
    log("cpu tests", rep["cpu_tests"])
    # ---- assets + science
    ctx = {"log": log, "backend": backend, "device": dev, "rep": rep, "timings": timings, "bnb": bnb}
    if blocked is None:
        t0 = time.time()
        lm.set_deterministic(SEED)
        try:
            model, tok, data, ainfo, ab = load_assets(log, dev)
        except Exception:  # noqa: BLE001
            model, data, ainfo, ab = None, None, {"error": traceback.format_exc()[-3000:]}, "ASSET_LOAD_ERROR"
        rep["assets"] = ainfo
        timings["assets"] = round(time.time() - t0, 1)
        if ab:
            blocked = ab
        else:
            log("assets", json.dumps(ainfo, default=str)[:1200])
            ctx.update({"model": model, "data": data})
            try:
                science(ctx)
            except Exception:  # noqa: BLE001
                errors["science"] = traceback.format_exc()[-5000:]
                log("SCIENCE ERROR", errors["science"][-2000:])
    timings["total"] = round(time.time() - t_start, 1)
    rep["resources"] = {"max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                        "cuda_max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if cuda else None}
    status, cls, text, crit = decide(rep, blocked, errors, rep["cpu_tests"]["returncode"] == 0, SMOKE)
    rep["gate"] = {"status": status, "classification": cls, "blocked_reason": blocked}
    json.dump(rep, open(os.path.join(d, "b03_results.json"), "w"), indent=1, default=str)
    write_outputs(d, rep, ctx, status, cls, text, crit)
    write_manifest(d, "B03_SMOKE" if SMOKE else "B03", ["B02", "B01", "Z03", "Z04"], {"prereg": PREREG, "mode": rep["mode"]},
                   extra={"prereg_md_sha256": rep["prereg_md_sha256"], "dependency": dep, "bitsandbytes": binfo,
                          "model_data_assets": rep.get("assets"), "non_evidence": SMOKE})
    arts = ["kcq_candidate_manifest.json", "native_model_metrics.csv", "B03_GATE.md", "report.md", "b03_results.json",
            "per_window_metrics.csv", "layer_objectives.csv", "run_log.txt", "job_manifest.json", "test_junit.xml",
            "test_log.txt"] + [f"src/{f}" for f in os.listdir(os.path.join(d, "src"))]
    write_gate(d, "B03_SMOKE" if SMOKE else "B03", "B3", status, [{k: c[k] for k in ("id", "desc", "passed")} for c in crit],
               {"criteria_measured": {c["id"]: c.get("measured") for c in crit}, "classification": cls,
                "blocked_reason": blocked, "smoke_non_evidence": SMOKE},
               text, artifacts=arts)
    log("GATE", status, "|", cls, "| total s", timings["total"])
    return status


if __name__ == "__main__":
    main()
