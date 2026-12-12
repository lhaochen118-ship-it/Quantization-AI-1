"""B01 direct GPU contract tests for bitsandbytes 0.51.0 NF4 (blocksize 64) -- PENDING (need a CUDA GPU).

Run on a GPU box (e.g. Kaggle T4 = sm_75, RTX PRO 6000 = sm_120) after `pip install bitsandbytes==0.51.0`:
    python3 jobs/B01/gpu_contract_tests.py OUT_DIR
Writes OUT_DIR/gpu_contract_results.json. Every test compares the native kernels BITWISE against the pure-torch
reference jobs/B01/bnb_nf4_reference.py (except GT-PATH, which is a tolerance diagnostic by design). A process
exit code is not evidence: read `passed` and the recorded mismatches per test.

Reciprocal: the quantize kernels use MUFU.RCP (rcp.approx.ftz.f32). GT-Q4/GT-NEST/GT-SPECIAL evaluate the
reference twice: (a) with the hardware reciprocal obtained from Triton inline PTX `rcp.approx.ftz.f32` (EXACT
mode; criterion: zero mismatches) and (b) with the correctly rounded reciprocal (MODEL; criterion: mismatches only
inside nf4_rcp_ambiguity). If Triton is unavailable, only (b) is evaluated and the test is marked so.
"""
import hashlib, json, math, os, platform, sys, time, traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bnb_nf4_reference as R  # noqa: E402
import b00_inputs as BI  # noqa: E402

SEED = 20261212


def _bits(t):
    return R.bits32(t.detach().cpu().float())


def _bits16(t):
    return t.detach().cpu().contiguous().view(torch.int16)


# ------------------------------------------------------------------ hardware reciprocal oracle
_RCP = {"fn": None, "how": None, "error": None}


def hw_rcp(x):
    """rcp.approx.ftz.f32 on the GPU for an fp32 tensor (returned on CPU)."""
    if _RCP["fn"] is None and _RCP["error"] is None:
        try:
            import triton
            import triton.language as tl

            @triton.jit
            def _k(X, Y, n, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                msk = offs < n
                v = tl.load(X + offs, mask=msk, other=1.0)
                y = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=r,r", [v], dtype=tl.float32,
                                              is_pure=True, pack=1)
                tl.store(Y + offs, y, mask=msk)

            def fn(t):
                t = t.contiguous().float().cuda()
                y = torch.empty_like(t)
                n = t.numel()
                _k[(triton.cdiv(n, 1024),)](t, y, n, BLOCK=1024)
                return y.cpu()
            fn(torch.tensor([3.0]))
            _RCP["fn"], _RCP["how"] = fn, f"triton {triton.__version__} inline_asm rcp.approx.ftz.f32"
        except Exception as e:  # noqa: BLE001
            _RCP["error"] = repr(e)
    if _RCP["fn"] is None:
        return None
    return _RCP["fn"](x.reshape(-1)).reshape(x.shape)


def _rcp_modes():
    modes = {"RN": "RN"}
    if hw_rcp(torch.tensor([1.0])) is not None:
        modes["HW"] = lambda t: hw_rcp(t)
    return modes


# ------------------------------------------------------------------ input sets
def input_sets(dtype):
    g = torch.Generator().manual_seed(SEED)
    sets = {
        "b00_values": BI.b00_values(dtype),
        "nf4_boundary": R.nf4_boundary_vectors(dtype)[0],
        "special": R.special_value_blocks(dtype)[0],
        "random_normal_odd": torch.randn(64 * 257 + 33, generator=g).to(dtype),
        "random_scaled": (torch.randn(64 * 64, generator=g) * torch.logspace(-6, 4, 64 * 64)).to(dtype),
    }
    return sets


# ------------------------------------------------------------------ tests
def t_env(F, bnb):
    maps = open("/proc/self/maps").read() if os.path.exists("/proc/self/maps") else ""
    libs = sorted({ln.split()[-1] for ln in maps.splitlines() if "libbitsandbytes" in ln})
    p = torch.cuda.get_device_properties(0)
    m = {"bitsandbytes": bnb.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
         "device": p.name, "cc": f"{p.major}.{p.minor}", "sms": p.multi_processor_count, "python": sys.version,
         "platform": platform.platform(), "loaded_libs": {l: hashlib.sha256(open(l, "rb").read()).hexdigest() for l in libs},
         "driver": _driver(), "rcp_oracle": _RCP["how"], "rcp_oracle_error": _RCP["error"]}
    return {"passed": bnb.__version__ == "0.51.0" and bool(libs), "measured": m}


def _driver():
    try:
        import subprocess
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def t_q4(F, bnb):
    res, ok = {}, True
    modes = _rcp_modes()
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        for name, X in input_sets(dt).items():
            q, s = F.quantize_4bit(X.cuda(), blocksize=64, quant_type="nf4")
            qc, ac = q.cpu().flatten(), s.absmax.cpu()
            amb = set(R.nf4_rcp_ambiguity(X).tolist())
            e = {"n": X.numel()}
            for mode, rc in modes.items():
                p, a, _, c = R.quantize_nf4(X, rcp=rc)
                cg = R.unpack_nibbles(qc, X.numel())
                mism = torch.nonzero(cg != c).flatten().tolist()
                e[mode] = {"packed_bytes_equal": bool(torch.equal(qc, p.flatten())), "code_mismatch": len(mism),
                           "absmax_bit_mismatch": int((_bits(ac) != _bits(a)).sum()),
                           "mismatch_outside_rcp_ambiguity": len([i for i in mism if i not in amb]),
                           "first_mismatches": [(i, int(cg[i]), int(c[i]), float(X.flatten()[i])) for i in mism[:8]]}
            e["rcp_ambiguous_elements"] = len(amb)
            if "HW" in e:
                ok &= e["HW"]["packed_bytes_equal"] and e["HW"]["absmax_bit_mismatch"] == 0
            else:
                ok &= e["RN"]["mismatch_outside_rcp_ambiguity"] == 0 and e["RN"]["absmax_bit_mismatch"] == 0
            res[f"{name}:{str(dt).split('.')[-1]}"] = e
    return {"passed": bool(ok), "measured": res, "modes": list(modes)}


def t_rcp(F, bnb):
    if hw_rcp(torch.tensor([1.0])) is None:
        return {"passed": False, "measured": {"error": _RCP["error"]}, "note": "no rcp oracle"}
    g = torch.Generator().manual_seed(SEED)
    x = torch.cat([torch.ldexp(torch.rand(200000, generator=g) + 0.5, torch.randint(-120, 120, (200000,), generator=g)),
                   torch.tensor([1.0, 2.0, 0.5, 3.0, 65504.0, 2.0 ** -126, 1e-40, 0.0, -0.0, math.inf, -1.0])])
    h, r = hw_rcp(x), R.rcp_rn(x)
    fin = torch.isfinite(h) & torch.isfinite(r) & (r != 0)
    ulp = (_bits(h)[fin].long() - _bits(r)[fin].long()).abs()
    m = {"n": int(x.numel()), "equal_bits_fraction": float((_bits(h) == _bits(r)).float().mean()),
         "max_ulp_diff_finite": int(ulp.max()) if ulp.numel() else None,
         "specials": {str(v): (float(a), float(b)) for v, a, b in zip(x[-11:].tolist(), h[-11:].tolist(), r[-11:].tolist())}}
    return {"passed": m["max_ulp_diff_finite"] is not None and m["max_ulp_diff_finite"] <= 1, "measured": m}


def t_dq4(F, bnb):
    res, ok = {}, True
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        for name, X in input_sets(dt).items():
            q, s = F.quantize_4bit(X.cuda(), blocksize=64, quant_type="nf4")
            d = F.dequantize_4bit(q, s).cpu()
            ref = R.dequantize_nf4(q.cpu().flatten(), s.absmax.cpu(), tuple(X.shape), dt)
            eq = d.view(-1).float().view(torch.int32) == ref.view(-1).float().view(torch.int32)
            nan_both = torch.isnan(d.view(-1).float()) & torch.isnan(ref.view(-1).float())
            mism = int((~(eq | nan_both)).sum())
            res[f"{name}:{str(dt).split('.')[-1]}"] = {"n": X.numel(), "bit_mismatch": mism}
            ok &= mism == 0
    return {"passed": bool(ok), "measured": res}


def t_nest(F, bnb):
    res, ok = {}, True
    modes = _rcp_modes()
    g = torch.Generator().manual_seed(SEED + 1)
    for name, X in {"normal_1M": torch.randn(1024 * 1024, generator=g).half(),
                    "scaled_rows": (torch.randn(512, 4096, generator=g) * torch.logspace(-3, 2, 512).view(-1, 1)).half()}.items():
        _, s0 = F.quantize_4bit(X.cuda(), blocksize=64, quant_type="nf4")
        q, s = F.quantize_4bit(X.cuda(), blocksize=64, quant_type="nf4", compress_statistics=True)
        am, off = s0.absmax.cpu(), s.offset.cpu().float()
        e = {"offset": float(off), "offset_cpu_mean_model": float(am.mean()),
             "state2_blocksize": s.state2.blocksize}
        code8 = R.create_dynamic_map()
        e["code8_equal"] = bool(torch.equal(_bits(s.state2.code), _bits(code8)))
        for mode, rc in modes.items():
            q8, am2 = R.quantize_blockwise8(am - off, code8, 256, rcp=rc)
            e[mode] = {"q8_mismatch": int((s.absmax.cpu() != q8).sum()), "absmax2_bit_mismatch": int((_bits(s.state2.absmax) != _bits(am2)).sum())}
        unf = R.nested_absmax_unfused(s.absmax.cpu(), s.state2.absmax.cpu(), off, code8)
        fus = R.nested_absmax_fused(s.absmax.cpu(), s.state2.absmax.cpu(), off, code8)
        d = F.dequantize_4bit(q, s).cpu()
        ref = R.dequantize_nf4(q.cpu().flatten(), unf, tuple(X.shape), X.dtype)
        e["dequant_bit_mismatch_vs_unfused_scale"] = int((_bits16(d) != _bits16(ref)).sum())
        e["fused_vs_unfused_scale_bits_differ"] = int((_bits(fus) != _bits(unf)).sum())
        ok &= e["code8_equal"] and e["dequant_bit_mismatch_vs_unfused_scale"] == 0 and \
            (e["HW"] if "HW" in e else e["RN"])["absmax2_bit_mismatch"] == 0 and (e["HW"] if "HW" in e else e["RN"])["q8_mismatch"] == 0
        res[name] = e
    return {"passed": bool(ok), "measured": res}


def _simt_case(F, bnb, dt, M, N, K, nested, bias, g, sm75_bf16):
    W = torch.randn(N, K, generator=g).to(dt)
    A = (torch.randn(M, K, generator=g) * 2).to(dt)
    b = torch.randn(N, generator=g).to(dt) if bias else None
    q, s = F.quantize_4bit(W.cuda(), blocksize=64, quant_type="nf4", compress_statistics=nested)
    if nested:
        out = torch.ops.bitsandbytes.gemm_4bit.default(A.cuda(), q.view(-1, 1), s.shape, s.state2.absmax, 64, "nf4",
                                                       bias=None if b is None else b.cuda(), absmax_8bit=s.absmax,
                                                       absmax_code=s.state2.code, absmax_offset=s.offset)
        scale = R.nested_absmax_fused(s.absmax.cpu(), s.state2.absmax.cpu(), s.offset.cpu().float(), s.state2.code.cpu())
    else:
        out = torch.ops.bitsandbytes.gemm_4bit.default(A.cuda(), q.view(-1, 1), s.shape, s.absmax, 64, "nf4",
                                                       bias=None if b is None else b.cuda())
        scale = s.absmax.cpu()
    ref = R.gemm_simt(A, q.cpu().flatten(), scale, N, K, bias=b, sm75_bf16_ftz=sm75_bf16)
    o = out.cpu()
    mm = int((_bits16(o) != _bits16(ref)).sum())
    via_module = None
    if not nested and M == 1:
        lin = bnb.nn.Linear4bit(K, N, bias=bias, compute_dtype=dt, compress_statistics=False, quant_type="nf4")
        lin.weight = bnb.nn.Params4bit(W, requires_grad=False, compress_statistics=False, quant_type="nf4", blocksize=64,
                                          module=lin)
        if bias:
            lin.bias = torch.nn.Parameter(b.clone(), requires_grad=False)
        lin = lin.cuda()
        with torch.no_grad():
            om = lin(A.cuda()).cpu()
        via_module = int((_bits16(om) != _bits16(ref)).sum())
    return {"M": M, "N": N, "K": K, "nested": nested, "bias": bias, "bit_mismatch": mm,
            "linear4bit_module_bit_mismatch": via_module,
            "max_abs_diff": float((o.float() - ref.float()).abs().max())}


def t_simt(F, bnb):
    p = torch.cuda.get_device_properties(0)
    g = torch.Generator().manual_seed(SEED + 2)
    dts = [torch.float16, torch.bfloat16]
    res, ok = [], True
    for dt in dts:
        sm75_bf16 = dt == torch.bfloat16 and p.major < 8
        for M in (1, 2, 3):
            for (N, K) in ((129, 64), (64, 1088), (257, 4160), (128, 4096)):
                for nested in (False, True):
                    for bias in (False, True):
                        if nested and N * K // 64 < 2:
                            continue
                        r = _simt_case(F, bnb, dt, M, N, K, nested, bias, g, sm75_bf16)
                        r["dtype"] = str(dt).split(".")[-1]
                        res.append(r)
                        ok &= r["bit_mismatch"] == 0 and r["linear4bit_module_bit_mismatch"] in (None, 0)
    return {"passed": bool(ok), "measured": res}


def t_path(F, bnb):
    from bitsandbytes.backends.cuda import ops as cuda_ops
    g = torch.Generator().manual_seed(SEED + 3)
    res = []
    for dt in (torch.float16, torch.bfloat16):
        for M in (4, 16, 64, 256, 2048):
            N, K = 4096, 4096
            W = torch.randn(N, K, generator=g).to(dt)
            A = torch.randn(M, K, generator=g).to(dt)
            q, s = F.quantize_4bit(W.cuda(), blocksize=64, quant_type="nf4")
            out = torch.ops.bitsandbytes.gemm_4bit.default(A.cuda(), q.view(-1, 1), s.shape, s.absmax, 64, "nf4").cpu()
            Wt = R.mma_weights(q.cpu().flatten(), s.absmax.cpu(), N, K, dt)
            ref = R.gemm_dequant_fp64(A, Wt)
            bound = (A.double().abs() @ Wt.double().abs().t()) * (K * 2.0 ** -23 + 2.0 ** -8) + 1e-30
            err = (out.double() - ref).abs()
            custom = M <= cuda_ops._gemm_4bit_custom_max_m and cuda_ops._gemm_4bit_use_custom_fn(0, dt, M, N, K)
            f32ref = (A.float() @ Wt.float().t()).to(dt)
            res.append({"dtype": str(dt).split(".")[-1], "M": M, "N": N, "K": K, "python_custom_kernel": bool(custom),
                        "max_err_over_bound": float((err / bound).max()),
                        "bitwise_equal_fp32_matmul_then_cast": float((_bits16(out) == _bits16(f32ref)).float().mean())})
    return {"passed": all(r["max_err_over_bound"] <= 1.0 for r in res), "measured": res,
            "note": "diagnostic: MMA/cuBLAS accumulation order is not part of the bit-exact contract"}


def t_special(F, bnb):
    res, ok = {}, True
    modes = _rcp_modes()
    mode = "HW" if "HW" in modes else "RN"
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        X, names = R.special_value_blocks(dt)
        q, s = F.quantize_4bit(X.cuda(), blocksize=64, quant_type="nf4")
        p, a, _, c = R.quantize_nf4(X, rcp=modes[mode])
        cg = R.unpack_nibbles(q.cpu().flatten(), X.numel()).view(-1, 64)
        per = {}
        for i, nm in enumerate(names):
            per[nm] = {"absmax_gpu": float(s.absmax[i]), "absmax_ref": float(a[i]),
                       "codes_equal": bool(torch.equal(cg[i], c.view(-1, 64)[i]))}
            ok &= per[nm]["codes_equal"] and (_bits(s.absmax[i:i + 1]) == _bits(a[i:i + 1])).all().item()
        res[str(dt).split(".")[-1]] = per
    # NaN activation through the SIMT kernel
    W = torch.randn(8, 64).half()
    q, s = F.quantize_4bit(W.cuda(), blocksize=64, quant_type="nf4")
    A = torch.zeros(1, 64).half()
    A[0, 5] = float("nan")
    out = torch.ops.bitsandbytes.gemm_4bit.default(A.cuda(), q.view(-1, 1), s.shape, s.absmax, 64, "nf4").cpu()
    res["nan_activation_propagates"] = bool(torch.isnan(out).all())
    ok &= res["nan_activation_propagates"]
    return {"passed": bool(ok), "measured": res, "rcp_mode": mode}


TESTS = {"GT-ENV": t_env, "GT-Q4": t_q4, "GT-RCP": t_rcp, "GT-DQ4": t_dq4, "GT-NEST": t_nest, "GT-SIMT": t_simt,
         "GT-PATH": t_path, "GT-SPECIAL": t_special}


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tests": {}}
    if not torch.cuda.is_available():
        out["error"] = "no CUDA device: tests not run"
    else:
        import bitsandbytes as bnb
        import bitsandbytes.functional as F
        hw_rcp(torch.tensor([1.0]))
        for tid, fn in TESTS.items():
            t0 = time.time()
            try:
                r = fn(F, bnb)
            except Exception:  # noqa: BLE001
                r = {"passed": False, "error": traceback.format_exc()}
            r["seconds"] = round(time.time() - t0, 2)
            out["tests"][tid] = r
            print(tid, "passed" if r.get("passed") else "FAILED", r["seconds"], "s", flush=True)
    json.dump(out, open(os.path.join(out_dir, "gpu_contract_results.json"), "w"), indent=1, default=str)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
