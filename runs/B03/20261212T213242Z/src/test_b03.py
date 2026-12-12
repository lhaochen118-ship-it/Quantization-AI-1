"""B03 CPU tests of the harness logic (no GPU, no bitsandbytes, no model): exact FMA, dequant tables, coordinate-descent
refinement vs a naive transcription, packing layout, emulator backend round trip, bootstrap and the gate decision rule."""
import math, os, sys

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b03_lib as L  # noqa: E402
import bnb_nf4_reference as R  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("b03_run", os.path.join(HERE, "run.py"))   # not jobs/B0x/run.py
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def _problem(N=5, K=192, seed=0, cond=3.0):
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(N, K, generator=g) * 0.05).to(torch.bfloat16)
    X = torch.randn(400, K, generator=g) * torch.linspace(0.2, cond, K)
    X[:, 1:] += 0.5 * X[:, :-1]                                   # correlated inputs -> off-diagonal H
    H = (X.t() @ X / 400).double()
    return W, H


def _naive_cd(W, H, table, codes0, sweeps):
    N, K = codes0.shape
    t = table.view(N, K // 64, 16)
    c = codes0.long().clone()
    W64 = W.double()
    for _ in range(sweeps):
        for k in range(K):
            for r in range(N):
                wq = t[r].gather(1, c[r].view(K // 64, 64)).view(K)
                g = ((wq - W64[r]) @ H)[k]
                cur = t[r, k // 64, c[r, k]]
                dl = torch.stack([2 * (t[r, k // 64, j] - cur) * g + (t[r, k // 64, j] - cur) ** 2 * H[k, k]
                                  for j in range(16)])
                m, a = dl.min(0)
                if m < 0:
                    c[r, k] = a
    return c


def test_fma_f32_matches_fraction_reference():
    g = torch.Generator().manual_seed(1)
    a = (torch.randn(3000, generator=g) * torch.exp(torch.randn(3000, generator=g) * 4)).float()
    b = torch.randn(3000, generator=g).float()
    c = (torch.randn(3000, generator=g) * torch.exp(torch.randn(3000, generator=g) * 4)).float()
    a = torch.cat([a, torch.tensor([1 + 2 ** -23, 1.0, 3.0, 1e-30, 2.0])])
    b = torch.cat([b, torch.tensor([1 + 2 ** -23, 1 + 2 ** -23, 1 / 3, 1e-10, 0.5])])
    c = torch.cat([c, torch.tensor([-1.0, 2 ** -24, -1.0, 1e-39, -1.0])])
    assert L.bits_equal(L.fma_f32(a, b, c), R.fp32_fma_exact(a, b, c))


def test_fused_scale_matches_b01_reference():
    W = (torch.randn(4, 64 * 300, generator=torch.Generator().manual_seed(2)) * 0.03).to(torch.bfloat16)
    _, q8, am2, off, code8, _ = R.quantize_nf4_nested(W)
    assert L.bits_equal(L.fused_scale(q8, am2, off, code8), R.nested_absmax_fused(q8, am2, off, code8))
    assert L.bits_equal(L.unfused_scale(q8, am2, off, code8), R.nested_absmax_unfused(q8, am2, off, code8))


def test_tables_and_gather_layout():
    N, K = 3, 256
    W = (torch.randn(N, K, generator=torch.Generator().manual_seed(3)) * 0.05).to(torch.bfloat16)
    _, q8, am2, off, code8, am = R.quantize_nf4_nested(W)
    s = L.unfused_scale(q8, am2, off, code8)
    codes = torch.randint(0, 16, (N, K), generator=torch.Generator().manual_seed(4)).to(torch.uint8)
    emu = R.dequantize_nf4(R.pack_nibbles(codes.flatten()), s, (N, K), torch.bfloat16)
    assert L.bits_equal(L.gather_w(L.native_table(s), codes).to(torch.bfloat16), emu)
    tc = L.table_check_codes(N, K, "cpu")
    assert all(sorted(tc[0, b * 64:(b + 1) * 64].tolist()) == sorted(list(range(16)) * 4) for b in range(K // 64))
    fq = L.gather_w(L.fq_table(s), codes)
    assert torch.equal(fq, (R.NF4_LUT[codes.long()] * s.repeat_interleave(64).view(N, K)).double())
    assert L.bits_equal(L.true_absmax(W), am)
    # native and fake-quant tables differ only by the bf16 rounding of the product
    assert (L.native_table(s) - L.fq_table(s)).abs().max() <= L.fq_table(s).abs().max() * 2 ** -8


def test_pack_layout_is_bnb_high_nibble_first():
    c = torch.tensor([1, 2, 15, 0], dtype=torch.uint8)
    assert R.pack_nibbles(c).tolist() == [0x12, 0xF0]
    assert torch.equal(R.unpack_nibbles(R.pack_nibbles(c), 4), c)


@pytest.mark.parametrize("blk", [32, 128])
def test_refine_cd_equals_naive_sequential_cd(blk):
    W, H = _problem()
    am = L.true_absmax(W)
    tab = L.native_table(am)
    _, _, _, c0 = R.quantize_nf4(W)
    c0 = c0.view(W.shape)
    codes, st, f = L.refine_cd(W, H, tab, c0, 2, blk=blk)
    assert torch.equal(codes.long(), _naive_cd(W, H, tab, c0, 2))
    ob = st["objective_by_sweep"]
    assert all(b <= a for a, b in zip(ob, ob[1:])) and ob[-1] < ob[0]
    assert st["proposals"] == 2 * W.numel() * 16
    assert math.isclose(float(f.sum()), ob[-1], rel_tol=1e-12)


def test_refine_cd_zero_sweeps_and_optimum_fixed_point():
    W, H = _problem(N=3, K=128, seed=5)
    tab = L.fq_table(L.true_absmax(W))
    _, _, _, c0 = R.quantize_nf4(W)
    c0 = c0.view(W.shape)
    c_none, st0, _ = L.refine_cd(W, H, tab, c0, 0)
    assert torch.equal(c_none, c0) and st0["proposals"] == 0
    c1, _, _ = L.refine_cd(W, H, tab, c0, 6)
    c2, st2, _ = L.refine_cd(W, H, tab, c1, 1)     # converged codes stay (no strictly improving move)
    if st2["changed_elements_by_sweep"][0] == 0:
        assert torch.equal(c1, c2)
    assert st2["objective_by_sweep"][1] <= st2["objective_by_sweep"][0]


def test_identity_H_refinement_is_nearest_code():
    """With H = I the objective is separable: CD must reach the nearest table value per element in one sweep."""
    W, _ = _problem(N=4, K=128, seed=6)
    H = torch.eye(128, dtype=torch.float64)
    s = L.true_absmax(W) * 1.013                               # a scale mismatch: RTN codes are not nearest
    tab = L.native_table(s)
    _, _, _, c0 = R.quantize_nf4(W)
    c, _, _ = L.refine_cd(W, H, tab, c0.view(W.shape), 1)
    vals = tab.view(4, 2, 16)
    dist = (vals.unsqueeze(2) - W.double().view(4, 2, 64, 1)).abs()       # [N, blocks, 64, 16]
    best = dist.min(-1).values
    got = dist.gather(-1, c.long().view(4, 2, 64, 1)).squeeze(-1)
    assert torch.equal(got, best)


def test_emu_backend_round_trip():
    be = B.EmuBackend("cpu")
    W = (torch.randn(8, 128, generator=torch.Generator().manual_seed(7)) * 0.05).to(torch.bfloat16)
    packed, qs = be.quantize(W)
    s = L.unfused_scale(qs.absmax, qs.state2.absmax, qs.offset, qs.state2.code)
    tc = L.table_check_codes(8, 128, "cpu")
    nat = be.dequant(R.pack_nibbles(tc.flatten()), qs)
    assert L.n_bit_mismatch(nat, L.gather_w(L.native_table(s), tc).to(torch.bfloat16)) == 0
    A = torch.randn(3, 128, generator=torch.Generator().manual_seed(8)).to(torch.bfloat16)
    out = be.gemm(packed, qs, A, None)
    assert out.shape == (3, 8) and torch.isfinite(out.float()).all()
    lin = be.linear(packed, qs, None)
    y = lin(A)
    ref = A.float() @ R.dequantize_nf4(packed, s, (8, 128), torch.bfloat16).float().t()
    assert (y.float() - ref).abs().max() < 0.05
    assert L.qs_bytes(qs) > 0 and all(L.qs_identical(qs, qs).values())


def test_paired_bootstrap():
    d = [-0.01 + 0.001 * math.sin(i) for i in range(100)]
    r = L.paired_bootstrap(d, 2000, 3)
    assert r["ci95"][0] <= r["mean"] <= r["ci95"][1] < 0
    assert r == L.paired_bootstrap(d, 2000, 3)
    z = L.paired_bootstrap([0.01 * math.sin(i) for i in range(100)], 2000, 3)
    assert z["ci95"][0] < 0 < z["ci95"][1]


def _rep(nll_k2_k1=-0.01, nll_hi=-0.001, engineering_ok=True, lat=(0.0, -1e-4, 1e-4)):
    arms = B.ARMS
    bq = {}
    for a, b in [("K2", "K1"), ("K2", "K0")]:
        for ds in ("wikitext2", "c4"):
            bq[f"{a}-{b}:{ds}:nll"] = {"mean": nll_k2_k1, "ci95": [nll_k2_k1 * 2, nll_hi]}
            bq[f"{a}-{b}:{ds}:acc"] = {"mean": 0.0, "ci95": [-0.001, 0.001]}
    lb = {f"K2-{x}:{k}": {"mean": lat[0], "ci95": [lat[1], lat[2]], "ref_mean_s": 0.1}
          for x in ("K1", "K0") for k in ("prefill", "decode")}
    dep = {a: {"bytes": {"total_bytes": 100}, "peak_mem_above_resident_bytes": 5} for a in arms}
    return {"env": {"cuda_available": True, "bnb_version": "0.51.0", "device": "x"}, "dependency": {"ok": True},
            "tc01": {"packed_len_equal": True, "qs_identical": engineering_ok, "k0_repack_equal": True,
                     "per_arm_packed_bytes": {a: 50 for a in arms}},
            "deploy": dep, "proposals": {a: 7 for a in B.REFINE_ARMS}, "budget": 7,
            "monotone": {a: {"objective_non_increasing_every_group": True, "final_le_K0_every_linear": True}
                         for a in B.REFINE_ARMS},
            "table_bit_mismatch_total": 0, "objectives": [{}],
            "tc03a": {a: {"linears": 1, "bit_mismatch": 0} for a in arms},
            "tc03b": {"cases": 1, "bit_mismatch": 0}, "tc03c": {a: {"bitwise_equal": True} for a in ("K0", "K1", "K2")},
            "bootstrap_quality": bq, "bootstrap_latency": lb}


def test_decision_rule():
    st, cls, _, crit = B.decide(_rep(), None, {}, True, False)
    assert st == "PASS" and cls == "KCQ_NATIVE_BENEFIT_DEMONSTRATED"
    st, cls, _, _ = B.decide(_rep(nll_hi=0.002), None, {}, True, False)          # CI crosses 0 -> parity
    assert st == "FAIL" and cls == "KCQ_ENGINEERING_PARITY_FINDING"
    st, cls, _, _ = B.decide(_rep(engineering_ok=False), None, {}, True, False)
    assert st == "FAIL" and cls == "HARNESS_OR_CONTRACT_FAILURE"
    st, cls, _, _ = B.decide(_rep(), "NO_GPU", {}, True, False)
    assert st == "BLOCKED"
    st, _, _, _ = B.decide(_rep(), None, {}, True, True)
    assert st == "BLOCKED"
    # Pareto: 5 % faster with CI < 0, quality not worse -> PASS even without a quality gain
    st, cls, _, crit = B.decide(_rep(nll_k2_k1=0.0, nll_hi=0.001, lat=(-0.005, -0.006, -0.004)), None, {}, True, False)
    assert st == "PASS" and [c for c in crit if c["id"] == "B3_NATIVE_BENEFIT"][0]["measured"]["pareto_gain"]
    # 1 % faster is below the preregistered 2 % threshold
    st, _, _, _ = B.decide(_rep(nll_k2_k1=0.0, nll_hi=0.001, lat=(-0.001, -0.0012, -0.0008)), None, {}, True, False)
    assert st == "FAIL"
    # an accuracy that is significantly worse blocks the quality gain
    r = _rep()
    r["bootstrap_quality"]["K2-K1:c4:acc"] = {"mean": -0.01, "ci95": [-0.02, -0.001]}
    assert B.decide(r, None, {}, True, False)[0] == "FAIL"
