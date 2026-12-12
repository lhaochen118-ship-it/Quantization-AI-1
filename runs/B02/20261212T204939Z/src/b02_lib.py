"""B02 harness logic: contract loading, native-backend wrapper, bitwise comparison + mismatch classification,
input-vector builders for TC-B02-01..04, and the TC-B02-05 candidate-ranking machinery.

Pure torch + the B01 emulator (jobs/B01/bnb_nf4_reference.py). bitsandbytes is only touched through `Native`.
"""
import csv, glob, hashlib, importlib, io, json, math, os, subprocess, sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
B01_DIR = os.path.join(ROOT, "jobs", "B01")
sys.path.insert(0, B01_DIR)
import bnb_nf4_reference as R  # noqa: E402

CONTRACT_DIR = os.path.join(HERE, "b01_contract")
# sha256 recorded in runs/B01/20261212T163445Z/gate_evidence.json (B01 gate B1 PASS)
B01_RUN = "runs/B01/20261212T163445Z"
B01_SHA = {
    "native_kernel_contract.json": "4dd602283286e1ddb7393d3fda8a3bf149aa8f2e11374d38206f9ad237c0a3f4",
    "contract_variants/nested_dq_fp16_simt.json": "e6786349e0fa0f3ff9e484d19cb95b853b0e65d04c3e6e478d5ca3ee15a1c8ae",
    "contract_variants/bf16_simt.json": "2a2a79be54307bc82a6636f049a42ffda2ac3f566515114c6a768b08536da878",
    "contract_variants/mma_sm80.json": "de3cbd6113dc6cb5ba2d7832aa6e49acaf9c52ab08eebd7a91b6316f27f99e2f",
    "contract_variants/mma_sm75_fp16.json": "05b48e87453af608e87f810160b5201de43bb0b02e955f5b549c0f6ea1069b58",
    "contract_variants/dequant_linear_fallback.json": "28f68820eca7d825d0e83f643f0fcf50dbf0957fac129e955ca1be14a3a98c59",
}
B01_SRC_SHA = {
    "bnb_nf4_reference.py": "b31908c20155423e7d5302766f399ccc058ac5b9f8a1bc0dbcd99eebb358b738",
    "gpu_contract_tests.py": "b00169a82290dc18b4205feedb6e4ad76fef66d77b7038c838f400b9390e52b8",
}
PINNED_VERSION = "0.51.0"
BS = R.BLOCKSIZE
DT = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def dname(dt):
    return str(dt).split(".")[-1]


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_path(p):
    return sha256_bytes(open(p, "rb").read())


# ============================================================ contract
def load_contracts():
    """Primary + variant contracts (copied from B01) with sha256 verification against B01's gate evidence."""
    out = {"files": {}, "contracts": {}}
    for rel, want in B01_SHA.items():
        p = os.path.join(CONTRACT_DIR, rel)
        got = sha256_path(p)
        out["files"][rel] = {"sha256": got, "expected": want, "ok": got == want}
        key = "primary" if rel == "native_kernel_contract.json" else os.path.basename(rel)[:-5]
        out["contracts"][key] = json.load(open(p))
    srcs = {}
    for f, want in B01_SRC_SHA.items():
        got = sha256_path(os.path.join(B01_DIR, f))
        srcs[f] = {"sha256": got, "expected": want, "ok": got == want}
    out["b01_sources"] = srcs
    out["all_ok"] = all(v["ok"] for v in out["files"].values()) and all(v["ok"] for v in srcs.values())
    return out


def resolve(contract, pointer):
    """JSON-pointer lookup ('/a/b'); raises KeyError if absent."""
    o = contract
    for part in pointer.strip("/").split("/"):
        if isinstance(o, list):
            o = o[int(part)]
        else:
            o = o[part]
    return o


# Explanation catalogue: key -> (contract key, [pointers], text). Pointers are validated by `validate_explanations`.
EXPLAIN = {
    "RCP_APPROX": ("primary", ["/code_rounding/quotient_computation", "/scale/computation/expression"],
                   "RN-reciprocal model vs MUFU.RCP (rcp.approx.ftz.f32): element inside the +-1 ulp reciprocal "
                   "ambiguity set and the HW-reciprocal emulator matches native"),
    "RCP_APPROX_UNVERIFIED": ("primary", ["/code_rounding/quotient_computation", "/scale/computation/expression"],
                              "RN-reciprocal model; element inside the +-1 ulp reciprocal ambiguity set (no HW "
                              "reciprocal oracle available to confirm)"),
    "NONFINITE_UB": ("primary", ["/nonfinite_policy/nan_weight", "/nonfinite_policy/inf_weight"],
                     "block/row has non-finite weights or a non-finite (overflowed) scale: contract declares UB"),
    "THRESHOLD_LITERAL": ("primary", ["/code_rounding/rule", "/scale/computation/expression"],
                          "model parses the threshold literals via fp64 (double rounding); the kernel uses the direct "
                          "decimal->fp32 immediates (T0,T8,T12,T14 differ); HW emulator matches native"),
    "THRESHOLD_NOT_MIDPOINT": ("primary", ["/code_rounding/rule", "/code_rounding/codebook_tie_break",
                                           "/weight_code/codebook"],
                               "nearest-codebook (exact midpoint) model vs the kernel's fp32 threshold table with "
                               "strict '>' (ties -> low index); HW emulator matches native"),
    "SIMT_PRODUCT_ROUNDING": ("primary", ["/dequant/operation_order", "/accumulation/product_dtype",
                                          "/accumulation/reduction_order"],
                              "fake-quant fp32 GEMM model ignores fp16 scale cast, fp16 weight/product rounding and "
                              "the SIMT lane/shfl reduction order; contract emulator matches native"),
    "OUT_OF_SCOPE_M": ("mma_sm80", ["/accumulation/reduction_order", "/tiling/shape_constraints"],
                       "M > tile_m=3 leaves the primary SIMT contract (primary /tiling/tile_m); MMA path accumulation "
                       "order is not specified; within the GT-PATH tolerance bound"),
    "OUT_OF_SCOPE_K": ("dequant_linear_fallback", ["/padding/rule", "/accumulation/reduction_order"],
                       "K % 64 != 0 violates the primary /padding/rule (NO_PADDING_REQUIRE_DIVISIBLE); dispatched to "
                       "dequant+F.linear whose accumulation is not specified; within the GT-PATH tolerance bound"),
    "UNEXPLAINED": (None, [], "no contract field accounts for this mismatch"),
}
CLASS_OF = {k: ("UNEXPLAINED" if k == "UNEXPLAINED" else "EXPLAINED_UB" if k == "NONFINITE_UB" else
                "OUT_OF_PRIMARY_SCOPE" if k.startswith("OUT_OF_SCOPE") else "EXPLAINED") for k in EXPLAIN}
EXTRA_POINTERS = {"primary": ["/tiling/tile_m", "/padding/rule", "/padding/pad_code", "/epilogue/output_saturation",
                              "/nonfinite_policy/nan_activation", "/activation_quantization/enabled",
                              "/accumulation/accumulator_dtype", "/scale/overflow"]}


def validate_explanations(contracts):
    bad = []
    for k, (ck, ptrs, _) in EXPLAIN.items():
        for p in ptrs:
            try:
                resolve(contracts[ck], p)
            except (KeyError, IndexError, ValueError):
                bad.append(f"{k}:{ck}{p}")
    for ck, ptrs in EXTRA_POINTERS.items():
        for p in ptrs:
            try:
                resolve(contracts[ck], p)
            except (KeyError, IndexError, ValueError):
                bad.append(f"extra:{ck}{p}")
    return bad


# ============================================================ atlas
class Atlas:
    """Collects comparisons (all, incl. zero-mismatch ones) and mismatch rows (grouped by explanation key)."""
    COLS = ["tc", "case", "dtype", "op", "quantity", "comparison", "n_compared", "n_mismatch", "classification",
            "explanation_key", "contract_file", "contract_fields", "explanation", "examples"]

    def __init__(self, invalid_pointers=()):
        self.rows, self.comparisons = [], []
        self.invalid = set(k.split(":")[0] for k in invalid_pointers)

    def add(self, tc, case, dtype, op, quantity, comparison, n_compared, keys, examples=None):
        """keys: list (one per mismatching element) of EXPLAIN keys; examples: parallel list of short strings."""
        counts, exs = {}, {}
        examples = list(examples or [])
        for i, k in enumerate(keys):
            counts[k] = counts.get(k, 0) + 1
            if i < len(examples) and examples[i] and len(exs.setdefault(k, [])) < 5:
                exs[k].append(examples[i])
        self.add_counts(tc, case, dtype, op, quantity, comparison, n_compared, counts, exs)

    def add_counts(self, tc, case, dtype, op, quantity, comparison, n_compared, counts, ex_by_key=None):
        """counts = {EXPLAIN key: n mismatching elements}, ex_by_key = {key: [example strings]}."""
        ex_by_key = ex_by_key or {}
        total = sum(counts.values())
        self.comparisons.append({"tc": tc, "case": case, "dtype": dtype, "op": op, "quantity": quantity,
                                 "comparison": comparison, "n_compared": int(n_compared), "n_mismatch": int(total)})
        groups = {}
        for k, c in counts.items():
            if not c:
                continue
            kk = "UNEXPLAINED" if k in self.invalid else k   # explanation whose pointer does not resolve
            g = groups.setdefault(kk, [0, []])
            g[0] += int(c)
            g[1] += list(ex_by_key.get(k, []))
        for k, (c, ex) in groups.items():
            ck, ptrs, text = EXPLAIN[k]
            self.rows.append({"tc": tc, "case": case, "dtype": dtype, "op": op, "quantity": quantity,
                              "comparison": comparison, "n_compared": int(n_compared), "n_mismatch": c,
                              "classification": CLASS_OF[k], "explanation_key": k,
                              "contract_file": {"primary": "native_kernel_contract.json", None: ""}.get(
                                  ck, f"contract_variants/{ck}.json"),
                              "contract_fields": ";".join(ptrs), "explanation": text,
                              "examples": " | ".join(e for e in ex[:5] if e)})

    def unexplained(self, tc=None):
        return sum(r["n_mismatch"] for r in self.rows if r["classification"] == "UNEXPLAINED" and (tc is None or r["tc"] == tc))

    def n_compared(self, tc):
        return sum(c["n_compared"] for c in self.comparisons if c["tc"] == tc)

    def summary(self, tc=None):
        s = {}
        for r in self.rows:
            if tc is None or r["tc"] == tc:
                s[r["classification"]] = s.get(r["classification"], 0) + r["n_mismatch"]
        return s

    def write_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.COLS)
            w.writeheader()
            for r in self.rows:
                w.writerow(r)


# ============================================================ bitwise helpers
def neq_float(a, b):
    """Elementwise 'different' for float tensors: bitwise, except NaN == NaN (any payload/sign)."""
    a, b = a.detach().cpu().flatten(), b.detach().cpu().flatten()
    assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
    if a.dtype == torch.float32:
        ia, ib = a.view(torch.int32), b.view(torch.int32)
    elif a.dtype in (torch.float16, torch.bfloat16):
        ia, ib = a.view(torch.int16), b.view(torch.int16)
    else:
        return a != b
    both_nan = torch.isnan(a) & torch.isnan(b)
    return (ia != ib) & ~both_nan


def fmt(v):
    if isinstance(v, float):
        return f"{v:.9g}"
    return str(v)


def block_nonfinite(x32, n_padded_blocks=None):
    """Per 64-block flag: any non-finite input (zero padding of the last partial block is finite)."""
    n = x32.numel()
    nb = n_padded_blocks or -(-n // BS)
    flag = torch.zeros(nb * BS, dtype=torch.bool)
    flag[:n] = ~torch.isfinite(x32.flatten().cpu())
    return flag.view(nb, BS).any(1)


# ============================================================ native backend
def locate_wheel():
    env = os.environ.get("QV02_BNB_WHEEL")
    if env and os.path.isfile(env):
        return env, [env]
    cands = sorted(glob.glob("/kaggle/input/**/wheels/bitsandbytes-*.whl", recursive=True))
    pinned = [c for c in cands if f"bitsandbytes-{PINNED_VERSION}-" in os.path.basename(c)]
    return ((pinned or cands)[0] if cands else None), cands


def ensure_bnb(target=None, log=print):
    """Import bitsandbytes; if missing, install the located wheel offline (pip --no-index --no-deps)."""
    info = {}
    try:
        import bitsandbytes  # noqa: F401
        info["how"] = "preinstalled"
    except ImportError:
        whl, cands = locate_wheel()
        info["wheel_candidates"] = cands
        if whl is None:
            info["how"] = "missing"
            info["error"] = "no wheel matched glob('/kaggle/input/**/wheels/bitsandbytes-*.whl') and QV02_BNB_WHEEL unset"
            return None, info
        info["wheel"] = whl
        info["wheel_sha256"] = sha256_path(whl)
        cmd = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check", whl]
        if target:
            os.makedirs(target, exist_ok=True)
            cmd += ["--target", target]
        r = subprocess.run(cmd, capture_output=True, text=True)
        info["pip_cmd"] = " ".join(cmd)
        info["pip_rc"] = r.returncode
        info["pip_tail"] = (r.stdout + r.stderr)[-1500:]
        log("pip install rc", r.returncode)
        if target and target not in sys.path:
            sys.path.insert(0, target)
        importlib.invalidate_caches()
        info["how"] = "installed_offline_from_wheel"
    try:
        import bitsandbytes as bnb
        info["version"] = bnb.__version__
        info["file"] = bnb.__file__
        return bnb, info
    except Exception as e:  # noqa: BLE001
        info["import_error"] = repr(e)
        return None, info


def loaded_bnb_libs():
    if not os.path.exists("/proc/self/maps"):
        return []
    maps = open("/proc/self/maps").read()
    return sorted({ln.split()[-1] for ln in maps.splitlines() if "libbitsandbytes" in ln})


def cuobjdump_arches(lib):
    """Runtime check of the cubins embedded in the loaded library (if a CUDA toolkit is present)."""
    import re
    for exe in ("cuobjdump", "/usr/local/cuda/bin/cuobjdump"):
        try:
            r = subprocess.run([exe, "--list-elf", lib], capture_output=True, text=True, timeout=120)
        except Exception:  # noqa: BLE001
            continue
        if r.returncode == 0:
            return sorted(set(re.findall(r"sm_\d+", r.stdout))), exe
    return None, None


class Native:
    """Thin wrapper around the bitsandbytes ops actually used by Linear4bit (device 'cuda' = evidence; 'cpu' = smoke)."""

    def __init__(self, bnb, device):
        import bitsandbytes.functional as F
        self.bnb, self.F, self.device = bnb, F, device

    def quantize(self, X, nested=False):
        q, s = self.F.quantize_4bit(X.to(self.device), blocksize=BS, quant_type="nf4", compress_statistics=nested)
        return q.detach().cpu().flatten(), s

    def dequantize(self, packed, absmax, shape, dtype):
        out = torch.ops.bitsandbytes.dequantize_4bit.default(packed.to(self.device).view(-1, 1), absmax.to(self.device),
                                                             BS, "nf4", list(shape), dtype)
        return out.detach().cpu()

    def gemm(self, A, packed, absmax, N, K, bias=None, nested_state=None):
        kw = {}
        if bias is not None:
            kw["bias"] = bias.to(self.device)
        if nested_state is not None:
            q8, am2, code8, off = nested_state
            kw.update(absmax_8bit=q8.to(self.device), absmax_code=code8.to(self.device),
                      absmax_offset=off.to(self.device))
            absmax = am2
        out = torch.ops.bitsandbytes.gemm_4bit.default(A.to(self.device), packed.to(self.device).view(-1, 1), [N, K],
                                                       absmax.to(self.device), BS, "nf4", **kw)
        return out.detach().cpu()


class EmuNative:
    """Smoke-only stand-in when bitsandbytes is unavailable: the emulator itself (self-parity; never evidence)."""
    device = "cpu"

    def quantize(self, X, nested=False):
        from types import SimpleNamespace as NS
        if not nested:
            p, a, _, _ = R.quantize_nf4(X.cpu())
            return p.flatten(), NS(absmax=a)
        packed, q8, am2, off, code8, _ = R.quantize_nf4_nested(X.cpu())
        return packed.flatten(), NS(absmax=q8, state2=NS(absmax=am2, code=code8, blocksize=256), offset=off)

    def dequantize(self, packed, absmax, shape, dtype):
        return R.dequantize_nf4(packed.cpu().flatten(), absmax.cpu().float(), tuple(shape), dtype)

    def gemm(self, A, packed, absmax, N, K, bias=None, nested_state=None):
        if nested_state is not None:
            q8, am2, code8, off = nested_state
            absmax = R.nested_absmax_fused(q8.cpu(), am2.cpu().float(), off.cpu().float(), code8.cpu().float())
        A, packed, absmax = A.cpu(), packed.cpu().flatten(), absmax.cpu().float()
        if A.shape[0] <= 3 and K % BS == 0 and A.dtype in (torch.float16, torch.bfloat16):
            return R.gemm_simt(A, packed, absmax, N, K, bias=None if bias is None else bias.cpu())
        W = R.dequantize_nf4(packed, absmax, (N, K), A.dtype)
        y = A.float() @ W.float().t()
        if bias is not None:
            y = y + bias.cpu().float()
        return y.to(A.dtype)


# ============================================================ quantize / dequantize parity
def emu_quantize(X, rcp):
    """Emulator quantize_4bit: returns (packed, absmax, codes over the padded nibble length)."""
    p, a, _, _ = R.quantize_nf4(X.cpu(), rcp=rcp)
    p = p.flatten()
    return p, a, R.unpack_nibbles(p, p.numel() * 2)


def model_encode(X, rcp, thresholds):
    """Alternative-encoder model: same absmax / reciprocal / FMUL, different threshold table."""
    x32 = X.cpu().contiguous().flatten().to(torch.float32)
    am, xp, _ = R.block_absmax(x32, BS)
    r = R.rcp_rn(am) if rcp == "RN" else R.ftz(rcp(am))
    v = R.fmul(xp, r.unsqueeze(1)).flatten()
    codes = (v.unsqueeze(-1) > thresholds).sum(-1).to(torch.uint8)
    m = -(-x32.numel() // 2) * 2
    return codes[:m]


THRESH_FP64_PARSE = torch.tensor([float(s) for s in R.NF4_THRESHOLD_LITERALS], dtype=torch.float32)
THRESH_MIDPOINT = torch.tensor([(R.NF4_LUT[i].double() + R.NF4_LUT[i + 1].double()).item() / 2 for i in range(15)],
                               dtype=torch.float64)


def midpoint_encode(X, rcp):
    """Nearest-codebook model: v compared in fp64 against exact LUT midpoints (tie -> lower code)."""
    x32 = X.cpu().contiguous().flatten().to(torch.float32)
    am, xp, _ = R.block_absmax(x32, BS)
    r = R.rcp_rn(am) if rcp == "RN" else R.ftz(rcp(am))
    v = R.fmul(xp, r.unsqueeze(1)).flatten().double()
    codes = (v.unsqueeze(-1) > THRESH_MIDPOINT).sum(-1).to(torch.uint8)
    m = -(-x32.numel() // 2) * 2
    return codes[:m]


def _tally(store, name, masks, ex_fn):
    """Accumulate per-key mismatch counts (masks: {key: bool tensor}) and up to 5 examples per key."""
    st = store.setdefault(name, {"counts": {}, "ex": {}})
    for k, msk in masks.items():
        c = int(msk.sum())
        if not c:
            continue
        st["counts"][k] = st["counts"].get(k, 0) + c
        lst = st["ex"].setdefault(k, [])
        if len(lst) < 5:
            for i in torch.nonzero(msk).flatten()[:5 - len(lst)].tolist():
                lst.append(ex_fn(i))


def quant_parity(atlas, tc, case, X, native, hw_rcp, models=False, chunk=1 << 20):
    """quantize_4bit + dequantize_4bit native vs emulator (+ RN model, + optional alternative models).
    Large inputs are processed in 64-aligned chunks (blocks are independent). Classification is vectorised."""
    dt = dname(X.dtype)
    X = X.contiguous().flatten()
    n = X.numel()
    res = {"n": n, "packed_bytes_equal": True, "absmax_bits_equal": True, "dequant_bits_equal": True}
    store = {}
    nbytes_total = 0
    prim = hw_rcp if hw_rcp is not None else "RN"
    for s in range(0, n, chunk):
        Xc = X[s:s + chunk]
        nc = Xc.numel()
        qn, st = native.quantize(Xc)
        an = st.absmax.detach().cpu().float()
        nbytes_total += qn.numel()
        m = qn.numel() * 2
        cn = R.unpack_nibbles(qn, m)
        x32 = Xc.float()
        nf = block_nonfinite(x32)
        nfe = nf.repeat_interleave(BS)[:m]
        pe, ae, ce = emu_quantize(Xc, prim)
        if pe.numel() != qn.numel():
            raise RuntimeError(f"packed size differs native {qn.numel()} emu {pe.numel()}")
        res["packed_bytes_equal"] &= bool(torch.equal(pe, qn))
        amb = torch.zeros(m, dtype=torch.bool)
        amb[R.nf4_rcp_ambiguity(Xc)] = True
        xs = lambda i: fmt(float(x32[i])) if i < nc else "pad"  # noqa: E731
        bad = cn != ce
        if hw_rcp is not None:
            masks = {"NONFINITE_UB": bad & nfe, "UNEXPLAINED": bad & ~nfe}
        else:
            masks = {"NONFINITE_UB": bad & nfe, "RCP_APPROX_UNVERIFIED": bad & ~nfe & amb, "UNEXPLAINED": bad & ~nfe & ~amb}
        _tally(store, "code", masks, lambda i: f"i={s + i} x={xs(i)} nat={int(cn[i])} emu={int(ce[i])}")
        am_bad = neq_float(an, ae)
        res["absmax_bits_equal"] &= not bool(am_bad.any())
        _tally(store, "absmax", {"NONFINITE_UB": am_bad & nf, "UNEXPLAINED": am_bad & ~nf},
               lambda b: f"blk={s // BS + b} nat={fmt(float(an[b]))} emu={fmt(float(ae[b]))}")
        if hw_rcp is not None:     # RN-reciprocal model as a secondary comparison
            _, _, cr = emu_quantize(Xc, "RN")
            badr = cn != cr
            ok = (cn == ce) & amb
            _tally(store, "code_rn", {"NONFINITE_UB": badr & nfe, "RCP_APPROX": badr & ~nfe & ok,
                                      "UNEXPLAINED": badr & ~nfe & ~ok},
                   lambda i: f"i={s + i} x={xs(i)} nat={int(cn[i])} rn={int(cr[i])}")
        if models:
            for name, cm, key in (("fp64lit", model_encode(Xc, prim, THRESH_FP64_PARSE), "THRESHOLD_LITERAL"),
                                  ("midpoint", midpoint_encode(Xc, prim), "THRESHOLD_NOT_MIDPOINT")):
                badm = cn != cm
                _tally(store, name, {"NONFINITE_UB": badm & nfe, key: badm & ~nfe & ~bad,
                                     "UNEXPLAINED": badm & ~nfe & bad},
                       lambda i, cm=cm: f"i={s + i} x={xs(i)} nat={int(cn[i])} model={int(cm[i])}")
        dn = native.dequantize(qn, st.absmax, (nc,), X.dtype)
        de = R.dequantize_nf4(qn, an, (nc,), X.dtype)
        badd = neq_float(dn, de)
        res["dequant_bits_equal"] &= not bool(badd.any())
        ube = (nf | ~torch.isfinite(an)).repeat_interleave(BS)[:nc]
        _tally(store, "deq", {"NONFINITE_UB": badd & ube, "UNEXPLAINED": badd & ~ube},
               lambda i: f"i={s + i} nat={fmt(float(dn[i]))} emu={fmt(float(de[i]))}")
    m = nbytes_total * 2
    nblk = -(-n // BS)
    emu_name = "native_vs_emulator_HW" if hw_rcp is not None else "native_vs_emulator_RN"
    g = lambda k: store.get(k, {"counts": {}, "ex": {}})  # noqa: E731
    atlas.add_counts(tc, case, dt, "quantize_4bit", "code(nibble, incl. pad)", emu_name, m, g("code")["counts"], g("code")["ex"])
    atlas.add_counts(tc, case, dt, "quantize_4bit", "absmax(fp32 bits)", emu_name, nblk, g("absmax")["counts"], g("absmax")["ex"])
    if hw_rcp is not None:
        atlas.add_counts(tc, case, dt, "quantize_4bit", "code(nibble, incl. pad)", "native_vs_emulator_RN", m,
                         g("code_rn")["counts"], g("code_rn")["ex"])
    if models:
        atlas.add_counts(tc, case, dt, "quantize_4bit", "code(nibble, incl. pad)", "native_vs_model_fp64_literals", m,
                         g("fp64lit")["counts"], g("fp64lit")["ex"])
        atlas.add_counts(tc, case, dt, "quantize_4bit", "code(nibble, incl. pad)", "native_vs_model_midpoint", m,
                         g("midpoint")["counts"], g("midpoint")["ex"])
    atlas.add_counts(tc, case, dt, "dequantize_4bit", f"value({dt} bits)", "native_vs_emulator", n, g("deq")["counts"], g("deq")["ex"])
    tot = lambda k: sum(g(k)["counts"].values())  # noqa: E731
    res.update({"code_mismatch": tot("code"), "rn_model_code_mismatch": tot("code_rn"), "absmax_mismatch": tot("absmax"),
                "dequant_mismatch": tot("deq"), "fp64lit_model_mismatch": tot("fp64lit"),
                "midpoint_model_mismatch": tot("midpoint"), "by_key": {k: v["counts"] for k, v in store.items()}})
    return res


def dequant_direct_parity(atlas, tc, case, codes, absmax, dtype, native):
    """dequantize_4bit with caller-chosen packed codes and absmax (no quantize step)."""
    dt = dname(dtype)
    n = codes.numel()
    packed = R.pack_nibbles(codes)
    dn = native.dequantize(packed, absmax, (n,), dtype)
    de = R.dequantize_nf4(packed, absmax, (n,), dtype)
    bad = neq_float(dn, de)
    anf = ~torch.isfinite(absmax)
    keys, ex = [], []
    for i in torch.nonzero(bad).flatten().tolist():
        keys.append("NONFINITE_UB" if anf[i // BS] else "UNEXPLAINED")
        ex.append(f"i={i} c={int(codes[i])} absmax={fmt(float(absmax[i // BS]))} nat={fmt(float(dn[i]))} emu={fmt(float(de[i]))}")
    atlas.add(tc, case, dt, "dequantize_4bit", f"value({dt} bits)", "native_vs_emulator", n, keys, ex)
    return {"n": n, "mismatch": len(keys)}


# ============================================================ GEMM parity
def simt_scale_rows_nonfinite(scale_f32, N, K, T):
    s = scale_f32.float().view(N, K // BS).to(T)
    return ~torch.isfinite(s.float()).all(1)


def gemm_parity(atlas, tc, case, A, packed, scale_f32, N, K, native, bias=None, nested_state=None,
                fakequant_model=False):
    """gemm_4bit native vs the SIMT emulator (primary contract: M <= 3, K % 64 == 0) -- bitwise."""
    T = A.dtype
    dt = dname(T)
    M = A.shape[0]
    o_n = native.gemm(A, packed, scale_f32 if nested_state is None else None, N, K, bias=bias, nested_state=nested_state)
    o_e = R.gemm_simt(A.cpu(), packed.cpu(), scale_f32.cpu(), N, K, bias=None if bias is None else bias.cpu())
    bad = neq_float(o_n, o_e).view(M, N)
    rnf = simt_scale_rows_nonfinite(scale_f32, N, K, T)
    keys, ex = [], []
    for m, nn in torch.nonzero(bad).tolist():
        keys.append("NONFINITE_UB" if rnf[nn] else "UNEXPLAINED")
        ex.append(f"m={m} n={nn} nat={fmt(float(o_n[m, nn]))} emu={fmt(float(o_e[m, nn]))}")
    atlas.add(tc, case, dt, "gemm_4bit(SIMT)", f"output({dt} bits)", "native_vs_emulator", M * N, keys, ex)
    out = {"M": M, "N": N, "K": K, "nested": nested_state is not None, "bias": bias is not None,
           "bit_mismatch": len(keys), "nonfinite_out_native": int((~torch.isfinite(o_n.float())).sum())}
    if fakequant_model:
        W32 = R.NF4_LUT[R.unpack_nibbles(packed.cpu(), N * K).long()].view(N, K) * \
            scale_f32.cpu().float().repeat_interleave(BS).view(N, K)
        yf = A.cpu().float() @ W32.t()
        if bias is not None:
            yf = yf + bias.cpu().float()
        yf = yf.to(T)
        badf = neq_float(o_n, yf).view(M, N)
        kf, exf = [], []
        for m, nn in torch.nonzero(badf).tolist():
            kf.append("NONFINITE_UB" if rnf[nn] else ("SIMT_PRODUCT_ROUNDING" if not bad[m, nn] else "UNEXPLAINED"))
            exf.append(f"m={m} n={nn} nat={fmt(float(o_n[m, nn]))} fq={fmt(float(yf[m, nn]))}")
        atlas.add(tc, case, dt, "gemm_4bit(SIMT)", f"output({dt} bits)", "native_vs_model_fakequant_fp32", M * N, kf, exf)
        out["fakequant_model_mismatch"] = len(kf)
    return out


def gemm_out_of_scope(atlas, tc, case, A, packed, absmax, N, K, native, reason):
    """M > 3 or K % 64 != 0: not in the primary bit contract. Tolerance vs fp64 (GT-PATH bound); bitwise vs SIMT
    emulation reported for information when K % 64 == 0."""
    T = A.dtype
    dt = dname(T)
    o_n = native.gemm(A, packed, absmax, N, K).float().double()
    Wt = R.dequantize_nf4(packed.cpu(), absmax.cpu(), (N, K), T)
    ref = R.gemm_dequant_fp64(A.cpu(), Wt)
    bound = (A.cpu().double().abs() @ Wt.double().abs().t()) * (K * 2.0 ** -23 + 2.0 ** -8) + 1e-30
    err = (o_n - ref).abs()
    over = (err > bound) | ~torch.isfinite(o_n)
    key = "OUT_OF_SCOPE_M" if reason == "M" else "OUT_OF_SCOPE_K"
    simt_eq = None
    if K % BS == 0:
        o_e = R.gemm_simt(A.cpu(), packed.cpu(), absmax.cpu(), N, K)
        simt_eq = int((~neq_float(o_n.to(T), o_e)).sum())
        diff = neq_float(o_n.to(T), o_e).view(o_n.shape)
    else:
        diff = torch.zeros_like(over)
    keys, ex = [], []
    for m, nn in torch.nonzero(diff | over).tolist():
        keys.append("UNEXPLAINED" if over[m, nn] else key)
        ex.append(f"m={m} n={nn} nat={fmt(float(o_n[m, nn]))} ref64={fmt(float(ref[m, nn]))}")
    atlas.add(tc, case, dt, "gemm_4bit(non-SIMT)", f"output({dt})", "native_vs_SIMT_emulator+tolerance",
              o_n.numel(), keys, ex)
    return {"M": A.shape[0], "N": N, "K": K, "reason": reason, "bitwise_equal_to_simt_emulation": simt_eq,
            "n": o_n.numel(), "max_err_over_bound": float((err / bound).max()), "outside_bound": int(over.sum())}


# ============================================================ vector builders
def random_mixture(n, seed, dtype):
    """Deterministic mixture of 7 distributions in 64-blocks (fp32 master, then cast to dtype)."""
    g = torch.Generator().manual_seed(seed)
    nb = -(-n // BS)
    kind = torch.randint(0, 7, (nb,), generator=g)
    base = torch.randn(nb, BS, generator=g)
    out = base.clone()
    t3 = torch.randn(nb, BS, generator=g) / torch.sqrt(torch.distributions.Chi2(3.0).sample((nb, BS)).clamp_min(1e-6) / 3)
    uni = torch.rand(nb, BS, generator=g) * 2 - 1
    scale = torch.exp(torch.empty(nb, 1).uniform_(math.log(1e-6), math.log(1e4), generator=g))
    sparse = base * (torch.rand(nb, BS, generator=g) < 0.1)
    ints = torch.randint(-8, 9, (nb, BS), generator=g).float()
    nearmax = torch.sign(base) * (1 - torch.rand(nb, BS, generator=g) * 1e-3)
    for k, v in enumerate([base, t3, uni, base * scale, sparse, ints, nearmax]):
        out = torch.where((kind == k).view(nb, 1), v, out)
    return out.flatten()[:n].to(dtype)


def f16_halfway_values(dtype, count, seed):
    """fp32 values exactly halfway between adjacent `dtype` values (positive), plus +-1 fp32 ulp."""
    g = torch.Generator().manual_seed(seed)
    if dtype == torch.float16:
        bits = torch.randint(0x0400, 0x7BFF, (count,), generator=g).to(torch.int16)
        lo = bits.view(torch.float16).float()
        hi = (bits + 1).view(torch.float16).float()
    else:
        bits = torch.randint(0x0080, 0x7F7F, (count,), generator=g).to(torch.int16)
        lo = bits.view(torch.bfloat16).float()
        hi = (bits + 1).view(torch.bfloat16).float()
    mid = (lo.double() + hi.double()) / 2
    mid32 = mid.float()
    assert torch.equal(mid32.double(), mid)
    up = torch.nextafter(mid32, torch.full_like(mid32, math.inf))
    dn = torch.nextafter(mid32, torch.full_like(mid32, -math.inf))
    return torch.cat([mid32, up, dn])


def rows_gemm_case(A_rows, rows, dtype, bias=None):
    """GEMM with K = 64: row n has exactly one 64-block (flat block n) with absmax s_n; codes are 7 (lut 0.0)
    except the listed (position, code) pairs. Per contract out[m, n] = RN_T(sum_j RN_T(a_mj * RN_T(lut_T[c_j] *
    RN_T(s_n))) + bias_n). A_rows: [M][64] floats. Returns A (dtype), packed, absmax (fp32), N, K, bias (dtype)."""
    N, K = len(rows), BS
    codes = torch.full((N, K), 7, dtype=torch.uint8)
    absmax = torch.empty(N, dtype=torch.float32)
    for n, (s, pcs) in enumerate(rows):
        absmax[n] = s
        for p, c in pcs:
            codes[n, p] = c
    A = torch.tensor(A_rows, dtype=torch.float32).to(dtype)
    b = torch.tensor(bias, dtype=torch.float32).to(dtype) if bias is not None else None
    return A, R.pack_nibbles(codes.flatten()), absmax, N, K, b


def _neighbors(f, dtype):
    """Adjacent representable `dtype` values below/above f (f finite, nonzero, given in `dtype`)."""
    bits = f.contiguous().view(torch.int16).int()
    pos = f.float() > 0
    upb = torch.where(pos, bits + 1, bits - 1)
    dnb = torch.where(pos, bits - 1, bits + 1)
    up = upb.to(torch.int16).view(dtype).float()
    dn = dnb.to(torch.int16).view(dtype).float()
    return dn, up


def tie_distance(p32, dtype):
    """For exact fp32 values p: distance to the nearest rounding midpoint of `dtype`, in units of ulp_fp32(p)
    (0 = exact tie). Values exactly representable in dtype get +inf."""
    f = p32.to(dtype)
    dn, up = _neighbors(f, dtype)
    ff = f.float()
    mid_dn, mid_up = (ff + dn) / 2, (ff + up) / 2      # exact in fp32 for 16-bit neighbours
    d = torch.minimum((p32.double() - mid_dn.double()).abs(), (p32.double() - mid_up.double()).abs())
    ulp = (torch.nextafter(p32.abs(), torch.full_like(p32, math.inf)) - p32.abs()).double()
    out = d / ulp
    return torch.where(ff == p32, torch.full_like(out, math.inf), out)


def product_tie_rows(dtype, seed, n_each=128):
    """(a-set [64], rows) for SIMT product ties: rows (s, [(j, 15 or 0)]) with a_j * (+-s) an exact fp32 tie of dtype
    (dist 0) or a near tie (smallest nonzero distance), both signs. s is dtype-representable so RN_T(s) = s."""
    g = torch.Generator().manual_seed(seed)
    a = (torch.rand(64, generator=g) * 8 + 0.125) * torch.where(torch.rand(64, generator=g) < 0.5, -1.0, 1.0)
    a = a.to(dtype)
    a[0] = 1.0
    s = (torch.rand(4096, generator=g) * 8 + 0.125).to(dtype).float()
    rows_t, rows_n = [], []
    P = a.float().view(-1, 1) * s.view(1, -1)                 # exact in fp32 (11+11 or 8+8 significant bits)
    d = tie_distance(P.flatten(), dtype).view(P.shape)
    d[0, :] = math.inf                                         # a_0 = 1 is reserved for scale-cast ties
    ties = torch.nonzero(d == 0).tolist()
    fin = d[torch.isfinite(d) & (d > 0)]
    near = torch.nonzero(d == fin.min()).tolist() if fin.numel() else []
    for lst, out in ((ties, rows_t), (near, rows_n)):
        for k, (j, i) in enumerate(lst[:n_each]):
            code = 15 if k % 2 == 0 else 0                     # lut +1.0 or -1.0 -> both product signs
            out.append((float(s[i]), [(j, code)]))
    return a.float().tolist(), rows_t, rows_n


def lut_tie_rows(dtype, seed, n_each=128):
    """Weight-formation ties: RN_T(lut_T[c] * s) is an exact tie (dist 0) / near tie, read out with a_0 = 1."""
    g = torch.Generator().manual_seed(seed)
    s = (torch.rand(8192, generator=g) * 8 + 0.125).to(dtype).float()
    lutT = R.NF4_LUT.to(dtype).float()
    rows_t, rows_n = [], []
    for c in list(range(1, 7)) + list(range(8, 15)):
        P = lutT[c] * s
        d = tie_distance(P, dtype)
        ti = torch.nonzero(d == 0).flatten().tolist()[: max(1, n_each // 13)]
        fin = d[torch.isfinite(d) & (d > 0)]
        ni = torch.nonzero(d == fin.min()).flatten().tolist()[: max(1, n_each // 13)] if fin.numel() else []
        rows_t += [(float(s[i]), [(0, c)]) for i in ti]
        rows_n += [(float(s[i]), [(0, c)]) for i in ni]
    return rows_t, rows_n


def bias_tie_rows(dtype, seed, n=128):
    """Output-cast ties: out = RN_T(p + bias) with p = +-k*ulp_T(h)/2 (k odd: exact tie) or p*(1 +- 2^-(mant)) (near
    tie); bias = h. Read out through a_0 = 1, code 15/0. Returns rows, bias list."""
    g = torch.Generator().manual_seed(seed)
    mant = 10 if dtype == torch.float16 else 7
    h = (torch.rand(n, generator=g) * 8 + 0.25).to(dtype).float()
    e = torch.floor(torch.log2(h))
    ulp = torch.pow(2.0, e - mant)
    rows, bias = [], []
    for i in range(n):
        k = [1, 3][i % 2]
        base = k * float(ulp[i]) / 2
        kind = i % 4
        s = base if kind < 2 else base * (1 + 2.0 ** -(mant)) if kind == 2 else base * (1 - 2.0 ** -(mant + 1))
        s = float(torch.tensor(s).to(dtype).float())
        code = 15 if (i // 4) % 2 == 0 else 0
        rows.append((s, [(0, code)]))
        bias.append(float(h[i]))
    return rows, bias


# ============================================================ TC-B02-05 ranking
def kendall_tau_b(x, y):
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    dx = torch.sign(x.view(-1, 1) - x.view(1, -1))
    dy = torch.sign(y.view(-1, 1) - y.view(1, -1))
    iu = torch.triu_indices(len(x), len(x), 1)
    dx, dy = dx[iu[0], iu[1]], dy[iu[0], iu[1]]
    s = (dx * dy).sum().item()
    n0 = dx.numel()
    tx = int((dx == 0).sum())
    ty = int((dy == 0).sum())
    den = math.sqrt((n0 - tx) * (n0 - ty))
    return s / den if den > 0 else float("nan"), int(((dx * dy) < 0).sum())


def near_tie_positions(x_block, absmax_b, base_codes, rcp, P):
    """P positions of a 64-block with the smallest distance of v = x*rcp(absmax) to the midpoint between the
    encoder's code and its second-nearest code. Returns (positions, alt_codes, distances)."""
    r = R.rcp_rn(absmax_b.view(1)) if rcp == "RN" else R.ftz(rcp(absmax_b.view(1)))
    v = R.fmul(x_block.float(), r).double()
    c0 = base_codes.long()
    lut = R.NF4_LUT.double()
    alt = torch.where(v > lut[c0], c0 + 1, c0 - 1)
    alt = torch.where(c0 == 0, torch.ones_like(alt), alt)
    alt = torch.where(c0 == 15, torch.full_like(alt, 14), alt)
    alt = alt.clamp(0, 15)
    mid = (lut[c0] + lut[alt]) / 2
    d = (v - mid).abs()
    order = sorted(range(len(d)), key=lambda i: (float(d[i]), i))[:P]
    return order, alt[order].to(torch.uint8), [float(d[i]) for i in order]


def candidate_codes(row_codes, block, positions, alts):
    """All 2^P assignments of {base, alt} at positions (inside `block`); index bit j <-> position j."""
    P = len(positions)
    C = 1 << P
    out = row_codes.view(1, -1).repeat(C, 1)
    for c in range(C):
        for j, (p, a) in enumerate(zip(positions, alts.tolist())):
            if (c >> j) & 1:
                out[c, block * BS + p] = a
    return out


def ranking_trial(X16, W16, bias16, row_codes, row_absmax, block, P, rcp, native, emu_device, verify_chunk=3,
                  emu_chunk=16):
    """Scores of the 2^P candidates under fake-quant (fp64 matmul of fp32-dequant weights) and the native emulator
    (SIMT fp16), with bitwise verification of every native-emulator output against bnb gemm_4bit."""
    K = W16.numel()
    xb = W16[block * BS:(block + 1) * BS].float()
    pos, alts, dist = near_tie_positions(xb, row_absmax[block], row_codes[block * BS:(block + 1) * BS], rcp, P)
    C_codes = candidate_codes(row_codes, block, pos, alts)            # [C, K]
    C = C_codes.shape[0]
    X64 = X16.double().cpu()
    b64 = bias16.double().cpu() if bias16 is not None else None
    yref = X64 @ W16.double().cpu()
    if b64 is not None:
        yref = yref + b64
    sc_rep = row_absmax.float().repeat_interleave(BS)                  # [K]
    Wfq32 = R.NF4_LUT[C_codes.long()] * sc_rep.view(1, K)                # fp32 dequant weights [C, K]
    yfq = X64 @ Wfq32.double().t()
    yfq32 = (X16.float().cpu() @ Wfq32.t()).double()
    if b64 is not None:
        yfq = yfq + b64
        yfq32 = yfq32 + bias16.float().cpu().double()
    packed = R.pack_nibbles(C_codes.flatten())
    scale = row_absmax.float().repeat(C)                                # [C * K/64]
    brep = bias16.repeat(C) if bias16 is not None else None
    T = X16.shape[0]
    ynat = torch.empty(T, C, dtype=torch.float16)
    for s in range(0, T, emu_chunk):
        ynat[s:s + emu_chunk] = R.gemm_simt(X16[s:s + emu_chunk].to(emu_device), packed.to(emu_device),
                                            scale.to(emu_device), C, K,
                                            bias=None if brep is None else brep.to(emu_device)).cpu()
    verified, mism, ex = 0, 0, []
    if native is not None:
        pk_d, sc_d = packed.to(native.device), scale.to(native.device)
        bd = brep.to(native.device) if brep is not None else None
        for s in range(0, T, verify_chunk):
            on = native.gemm(X16[s:s + verify_chunk], pk_d, sc_d, C, K, bias=bd)
            bad = neq_float(on, ynat[s:s + verify_chunk]).view(on.shape)
            verified += on.numel()
            if bad.any():
                for m, c in torch.nonzero(bad).tolist()[:5 - len(ex)]:
                    ex.append(f"t={s + m} cand={c} nat={fmt(float(on[m, c]))} emu={fmt(float(ynat[s + m, c]))}")
                mism += int(bad.sum())
    y = ynat.double()
    s_fq = ((yfq - yref.view(-1, 1)) ** 2).sum(0)
    s_fq32 = ((yfq32 - yref.view(-1, 1)) ** 2).sum(0)
    s_nat = ((y - yref.view(-1, 1)) ** 2).sum(0)
    return {"positions": pos, "alt_codes": alts.tolist(), "midpoint_distance": dist, "C": C, "T": T,
            "s_fq": s_fq.tolist(), "s_fq32": s_fq32.tolist(), "s_nat": s_nat.tolist(),
            "native_verified_outputs": verified, "native_bit_mismatch": mism, "mismatch_examples": ex}


def ranking_metrics(tr, rel_threshold=0.01):
    s_fq, s_nat, s_fq32 = (torch.tensor(tr[k], dtype=torch.float64) for k in ("s_fq", "s_nat", "s_fq32"))

    def argmin_low(t):
        m = t.min()
        return int(torch.nonzero(t == m).flatten()[0])
    t1f, t1n, t1f32 = argmin_low(s_fq), argmin_low(s_nat), argmin_low(s_fq32)
    tau, disc = kendall_tau_b(s_fq, s_nat)
    tau32, disc32 = kendall_tau_b(s_fq, s_fq32)
    spread = float(s_nat.max() - s_nat.min())
    regret = float(s_nat[t1f] - s_nat[t1n])
    rel = regret / spread if spread > 0 else 0.0
    verified = tr["native_verified_outputs"] > 0 and tr["native_bit_mismatch"] == 0
    real = (t1f != t1n) and rel >= rel_threshold and verified
    return {"top1_fq": t1f, "top1_nat": t1n, "top1_agree": t1f == t1n, "kendall_tau_b": tau,
            "pairwise_reversals": disc, "n_pairs": tr["C"] * (tr["C"] - 1) // 2, "native_regret": regret,
            "native_score_spread": spread, "regret_over_spread": rel,
            "regret_over_best_native_score": regret / float(s_nat[t1n]) if float(s_nat[t1n]) > 0 else None,
            "verified_bitwise": verified, "real_discrepancy": bool(real),
            "control_fq32_top1_agree": t1f == t1f32, "control_fq32_tau": tau32, "control_fq32_reversals": disc32}
