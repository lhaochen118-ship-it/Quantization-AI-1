"""B01 CPU tests: pinned-source parsing, reference self-consistency, contract/provenance integrity.

Env: B01_SCRATCH (pinned clone + wheel site dir), B01_RUN_DIR (run directory with the produced artifacts).
Nothing here executes a CUDA kernel.
"""
import json, math, os, re, subprocess, sys
from fractions import Fraction as Fr

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "jobs", "B00"))
import bnb_nf4_reference as R  # noqa: E402
import contract_spec as CS  # noqa: E402

SCR = os.environ.get("B01_SCRATCH", "/tmp/claude-0/s/451481194147/scratchpad/b01")
CLONE = os.path.join(SCR, "bnb_src")
RUN = os.environ.get("B01_RUN_DIR")


def src(path):
    return open(os.path.join(CLONE, path), encoding="utf-8").read()


def _func_body(text, header, end_marker):
    i = text.index(header)
    j = text.index(end_marker, i)
    return text[i:j + len(end_marker)]


# ------------------------------------------------------------------ provenance
def test_target_has_no_cuda():
    # B01 is CPU-only: the contract's backend.native_available_on_target=False is this observation
    assert not torch.cuda.is_available()


def test_pinned_clone_is_tag():
    head = subprocess.run(["git", "-C", CLONE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    tag = subprocess.run(["git", "-C", CLONE, "rev-parse", "0.51.0^{commit}"], capture_output=True, text=True).stdout.strip()
    assert head == tag == CS.PINNED_COMMIT == R.PINNED_COMMIT


def test_lut_literals_match_all_sources():
    k = _func_body(src("csrc/kernels.cu"), "nf4_dequantization_lut[16] = {", "};")
    g = _func_body(src("csrc/gemm_4bit_common.cuh"), "NF4_LUT_F32[16] = {", "};")
    py = _func_body(src("bitsandbytes/functional.py"), 'if typename == "nf4":', "]")
    lit_k = re.findall(r"(-?\d+\.\d+)f", k)
    lit_g = re.findall(r"(-?\d+\.\d+)f", g)
    lit_py = re.findall(r"^\s*(-?\d+\.\d+),\s*$", py, re.M)
    assert lit_k == lit_g == lit_py == R.NF4_LUT_LITERALS
    # the LUT literals are exact fp32 values (no double-rounding hazard), and match the codebook in the contract
    assert all(R.fp32_from_decimal(s) == float(torch.tensor(float(s), dtype=torch.float32)) for s in lit_k)
    assert R.NF4_LUT.tolist() == [float(torch.tensor(v, dtype=torch.float32)) for v in CS.NF4_LUT_VALUES]


def _tree_python():
    body = _func_body(src("csrc/kernels.cu"), "__device__ unsigned char dQuantizeNF4(float x) {", "return 0b0000;\n}")
    lines = ["def tree(x):"]
    for ln in body.splitlines()[1:]:
        ln = re.sub(r"//.*", "", ln).rstrip()
        if not ln.strip() or ln.strip() == "}":
            continue
        ind = len(ln) - len(ln.lstrip())
        s = ln.strip()
        m = re.match(r"(else )?if \(x > (-?[0-9.]+)f\)$", s)
        if m:
            kw = "elif" if m.group(1) else "if"
            s = f"{kw} x > T('{m.group(2)}'):"
        elif s == "else":
            s = "else:"
        elif s.startswith("return"):
            s = s.rstrip(";")
        else:
            raise AssertionError("unparsed line: " + s)
        lines.append(" " * ind + s)
    ns = {"T": R.fp32_from_decimal}
    exec("\n".join(lines), ns)
    lits = re.findall(r"if \(x > (-?[0-9.]+)f\)", body)
    return ns["tree"], lits


def test_threshold_literals_parsed_from_source():
    _, lits = _tree_python()
    assert sorted(lits, key=float) == R.NF4_THRESHOLD_LITERALS and len(lits) == 15


def test_tree_equals_threshold_count():
    tree, _ = _tree_python()
    vals = []
    for t in R.NF4_THRESHOLDS.tolist():
        x = torch.tensor(t)
        for d in range(-3, 4):
            y = x
            for _ in range(abs(d)):
                y = torch.nextafter(y, torch.tensor(math.inf if d > 0 else -math.inf))
            vals.append(y.item())
    g = torch.Generator().manual_seed(1)
    vals += (torch.rand(20000, generator=g) * 2.2 - 1.1).tolist() + [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan]
    v = torch.tensor(vals, dtype=torch.float32)
    vec = R.nf4_encode(v).tolist()
    for x, c in zip(v.tolist(), vec):
        assert tree(x) == c == R.nf4_encode_tree_scalar(x), x


def test_threshold_vs_midpoint():
    L = R.NF4_LUT.tolist()
    above, below, equal, dbl = [], [], [], []
    for i, s in enumerate(R.NF4_THRESHOLD_LITERALS):
        t = R.NF4_THRESHOLDS[i].item()
        m = (Fr(L[i]) + Fr(L[i + 1])) / 2
        (above if Fr(t) > m else below if Fr(t) < m else equal).append(i)
        # |T - m| <= 1/2 ulp: the literal is a correctly rounded midpoint (up to the literal's 16-17 digits)
        ulp = Fr(abs(float(torch.nextafter(torch.tensor(t), torch.tensor(math.inf)).item()) - abs(t)))
        assert abs(Fr(t) - m) <= ulp
        if float(torch.tensor(float(s), dtype=torch.float32)) != t:
            dbl.append(i)
    assert above == [1, 3, 4, 8]          # kernel returns the lower code for x == T_i although upper is nearer
    assert dbl == [0, 8, 12, 14]          # parsing the literal via fp64 (double rounding) gives a different fp32
    if RUN and os.path.isfile(os.path.join(RUN, "sass_checks.json")):
        assert json.load(open(os.path.join(RUN, "sass_checks.json")))["checks"]["SASS_Q4_THRESH"]["passed"]


def test_tie_goes_low():
    t = R.NF4_THRESHOLDS
    up = torch.nextafter(t, torch.full_like(t, math.inf))
    assert R.nf4_encode(t).tolist() == list(range(15))
    assert R.nf4_encode(up).tolist() == list(range(1, 16))
    # through the full quantizer: absmax 1 -> r = 1 exactly
    X = torch.cat([torch.tensor([1.0]), t, up, torch.zeros(64 - 31)])
    _, a, _, c = R.quantize_nf4(X)
    assert a.item() == 1.0 and c[1:16].tolist() == list(range(15)) and c[16:31].tolist() == list(range(1, 16))


def test_absmax_model():
    nan, inf = float("nan"), float("inf")
    x = torch.tensor([nan, -3.0, 2.0] + [0.0] * 61 + [1e-40] * 64 + [nan] * 64 + [-0.5, 0.25], dtype=torch.float32)
    am, _, _ = R.block_absmax(x, 64)
    assert am.tolist() == [3.0, 0.0, -3.4028234663852886e38, 0.5]   # NaN ignored; FTZ; all-NaN; partial block
    # scalar re-implementation
    for b in range(4):
        blk = x[b * 64:(b + 1) * 64].tolist()
        blk += [0.0] * (64 - len(blk))
        m = -3.4028234663852886e38
        for v in blk:
            a = 0.0 if abs(v) < 2 ** -126 else abs(v)
            if not math.isnan(a):
                m = max(m, a)
        assert am[b].item() == m


def test_special_blocks_model():
    X, names = R.special_value_blocks(torch.float32)
    p, a, _, c = R.quantize_nf4(X)
    c = c.view(-1, 64)
    d = R.dequantize_nf4(p, a, (X.numel(),), torch.float32).view(-1, 64)
    ix = {n: i for i, n in enumerate(names)}
    z = ix["all_zero"]
    assert a[z] == 0 and (c[z] == 0).all() and all(math.copysign(1, v) < 0 and v == 0 for v in d[z].tolist())
    o = ix["one_nan"]
    assert a[o] == 0.5 and c[o, 0] == 0 and (c[o, 1:32] == 15).all()
    pi = ix["pos_inf"]
    assert a[pi] == math.inf and c[pi, 0] == 0 and (c[pi, 1:] == 7).all()
    assert d[pi, 0].item() == -math.inf and all(math.isnan(v) for v in d[pi, 1:].tolist())
    s = ix["subnormal_only"]
    assert a[s] == 0 and (c[s] == 0).all()
    an = ix["all_nan"]
    assert a[an].item() == -3.4028234663852886e38 and (c[an] == 0).all()


def test_packing_high_nibble_first():
    codes = torch.tensor([1, 2, 15, 0, 7, 8], dtype=torch.uint8)
    p = R.pack_nibbles(codes)
    assert p.tolist() == [0x12, 0xF0, 0x78]
    assert R.unpack_nibbles(p, 6).tolist() == codes.tolist()
    # kernel source: element 2j -> << 4 (high), element 2j+1 -> low; SIMT comment: hi nibble = lower K index
    k = src("csrc/kernels.cu")
    assert "qvals[j] = dQuantizeNF4(((float)vals[2 * j]) * local_abs_max) << 4;" in k
    assert "vals[j * 2] = dDequantizeNF4(qvals[j] >> 4) * local_abs_max;" in k


def test_odd_tail_padding_code():
    X = torch.tensor([0.5, -1.0, 0.25], dtype=torch.float16)
    p, a, _, c = R.quantize_nf4(X)
    assert p.numel() == 2 and (p.flatten()[1].item() & 0x0F) == 7
    Z = torch.zeros(3, dtype=torch.float16)
    p, a, _, c = R.quantize_nf4(Z)
    assert (p.flatten()[1].item() & 0x0F) == 0 and a.item() == 0


def test_dynamic_map_matches_bnb():
    code = (
        "import sys, torch; sys.path.insert(0, sys.argv[1]); import bitsandbytes.functional as F; "
        "print(F.create_dynamic_map().view(torch.int32).tolist())")
    r = subprocess.run([sys.executable, "-c", code, os.path.join(SCR, "site")], capture_output=True, text=True,
                       env=dict(os.environ, HF_HUB_OFFLINE="1"))
    assert r.returncode == 0, r.stderr[-2000:]
    bnb_bits = json.loads(r.stdout.strip().splitlines()[-1])
    assert bnb_bits == R.create_dynamic_map().view(torch.int32).tolist()


def test_nested_fused_vs_unfused():
    g = torch.Generator().manual_seed(3)
    am = torch.rand(4096, generator=g) * 3 + 1e-3
    off = am.mean()
    code8 = R.create_dynamic_map()
    q8, am2 = R.quantize_blockwise8(am - off, code8, 256)
    fus = R.nested_absmax_fused(q8, am2, off, code8)
    unf = R.nested_absmax_unfused(q8, am2, off, code8)
    idx = torch.arange(q8.numel())
    exact = [Fr(a) * Fr(b) + Fr(off.item()) for a, b in zip(code8[q8.long()].tolist(), am2[idx >> 8].tolist())]
    assert fus.tolist() == [R._round_fr_fp32(e) for e in exact]
    # unfused = RN(RN(c*a) + off): differs from the fused single rounding by at most 1/2 ulp(product) + 1/2 ulp(result);
    # measured in ulps of the *result* this can be large where c*a ~ -off (cancellation for small absmax)
    prod = R.fmul(code8[q8.long()], am2[idx >> 8])
    sp = lambda t: (torch.nextafter(t.abs(), torch.full_like(t, math.inf)) - t.abs())
    assert ((fus.double() - unf.double()).abs() <= 0.5 * (sp(prod).double() + sp(fus).double() + sp(unf).double()) + 1e-45).all()
    assert (R.bits32(fus) != R.bits32(unf)).any()   # the two paths really differ on some blocks
    # nested absmax error is ABSOLUTE (absmax2 * code gap / 2), so relative error is large for absmax << mean
    gap = (code8.sort().values[1:] - code8.sort().values[:-1]).max().item()
    assert ((unf - am).abs() <= am2[idx >> 8] * gap / 2 * 1.001 + 1e-6).all()


def _simt_inputs(dt, M, N, K, seed, big=False):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(N, K, generator=g).to(dt)
    A = (torch.randn(M, K, generator=g) * (300.0 if big else 1.0)).to(dt)
    b = torch.randn(N, generator=g).to(dt)
    p, a, _, _ = R.quantize_nf4(W)
    return A, p.flatten(), a, b


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_simt_vector_equals_scalar(dt):
    for (M, N, K, seed, big, bias) in ((1, 3, 64, 1, False, True), (2, 2, 1088, 2, False, False),
                                        (3, 2, 128, 3, True, True)):
        A, p, a, b = _simt_inputs(dt, M, N, K, seed, big)
        bb = b if bias else None
        v = R.gemm_simt(A, p, a, N, K, bias=bb)
        s = R.gemm_simt_scalar(A, p, a, N, K, bias=bb)
        assert torch.equal(v.view(torch.int16), s.view(torch.int16)), (M, N, K)


def test_simt_close_to_fp64_and_products_rounded():
    A, p, a, b = _simt_inputs(torch.float16, 2, 16, 4096, 7)
    out = R.gemm_simt(A, p, a, 16, 4096, bias=b)
    Wd = R.mma_weights(p, a, 16, 4096, torch.float16)
    ref = R.gemm_dequant_fp64(A, Wd, b)
    bound = (A.double().abs() @ Wd.double().abs().t()) * 2.0 ** -9 + ref.abs() * 2.0 ** -10 + 1e-3
    assert ((out.double() - ref).abs() <= bound).all()
    # SIMT weights (double rounding through fp16 scale) differ from dequantize_4bit weights on some elements
    codes = R.unpack_nibbles(p, 16 * 4096).long()
    w_simt = (R.NF4_LUT.half()[codes].float() * a.half().repeat_interleave(64).float()).half()
    assert (w_simt.view(torch.int16) != Wd.flatten().view(torch.int16)).any()


def test_reference_roundtrip_error():
    g = torch.Generator().manual_seed(5)
    X = torch.randn(64 * 100, generator=g)
    p, a, _, _ = R.quantize_nf4(X)
    d = R.dequantize_nf4(p, a, (X.numel(),), torch.float32)
    gap = (R.NF4_LUT[1:] - R.NF4_LUT[:-1]).max().item()
    assert ((d - X).abs() <= a.repeat_interleave(64) * gap / 2 * (1 + 1e-6)).all()


def test_gpu_tests_registry():
    import gpu_contract_tests as GT
    assert set(GT.TESTS) == set(CS.GPU_TESTS) and all(callable(f) for f in GT.TESTS.values())


def test_b00_inputs_hash_pinned():
    import b00_inputs as BI
    _, meta = BI.load_b00()
    assert meta["sha256"] is not None
    assert BI.b00_values(torch.float16).numel() > 500


@pytest.mark.skipif(not RUN, reason="needs B01_RUN_DIR")
def test_contract_artifacts():
    import jsonschema
    import contract_schema as B00S
    sch = B00S.build_schema()
    V = jsonschema.Draft202012Validator(sch)
    prim = json.load(open(os.path.join(RUN, "native_kernel_contract.json")))
    assert not list(V.iter_errors(prim))
    assert prim["status"] == "EXTRACTED" and prim["backend"]["source_commit"] == CS.PINNED_COMMIT
    fe = json.load(open(os.path.join(RUN, "field_evidence.json")))
    for f, r in fe["primary"].items():
        assert not r["unresolved"], (f, r["unresolved"])
        if r["basis"] == "OBSERVED_ON_TARGET":       # environment fact: needs a passing probe test, not a source line
            assert r["cpu_tests"] and r["gpu_tests_pending"] and prim["provenance"][f]["kind"] == "DIRECT_TEST", f
            continue
        assert r["source_urls"], f
        assert all(u.startswith(f"{CS.REPO}/blob/{CS.PINNED_COMMIT}/") for u in r["source_urls"])
        assert not r["unresolved"], (f, r["unresolved"])
        assert prim["provenance"][f]["kind"] in ("SOURCE_CODE",)
    for v in CS.VARIANTS:
        assert not list(V.iter_errors(json.load(open(os.path.join(RUN, "contract_variants", v + ".json")))))


@pytest.mark.skipif(not RUN, reason="needs B01_RUN_DIR")
def test_cpu_backend_mismatches_all_attributed():
    cmp = json.load(open(os.path.join(RUN, "cpu_backend_compare.json")))
    assert cmp.get("cases"), cmp
    for k, v in cmp["cases"].items():
        assert v["mismatch_unattributed"] == 0, (k, v)
        assert v["thresholds_where_fp32_midpoint_differs_from_kernel_literal"] == [0, 8, 12, 14]
