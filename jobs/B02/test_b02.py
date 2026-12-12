"""B02 CPU tests of the harness logic (no GPU, no bitsandbytes): contract loading, mismatch classification,
vector builders, ranking machinery and the GT-failure mapping. The emulator stands in for the native backend."""
import math, os, sys
from types import SimpleNamespace as NS

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b02_lib as L  # noqa: E402
import bnb_nf4_reference as R  # noqa: E402


def test_contracts_hash_and_pointers():
    c = L.load_contracts()
    assert c["all_ok"], (c["files"], c["b01_sources"])
    assert L.validate_explanations(c["contracts"]) == []
    assert c["contracts"]["primary"]["backend"]["version"] == L.PINNED_VERSION


def test_invalid_pointer_turns_unexplained():
    A = L.Atlas(invalid_pointers=["RCP_APPROX:primary/nope"])
    A.add("T", "c", "f", "op", "q", "cmp", 10, ["RCP_APPROX", "NONFINITE_UB"])
    assert A.unexplained() == 1 and A.summary() == {"UNEXPLAINED": 1, "EXPLAINED_UB": 1}


def test_neq_float_nan_equal_but_signed_zero_differs():
    a = torch.tensor([float("nan"), 0.0, 1.0], dtype=torch.float16)
    b = torch.tensor([-float("nan"), -0.0, 1.0], dtype=torch.float16)
    assert L.neq_float(a, b).tolist() == [False, True, False]


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
def test_self_parity_quant_is_clean(dt):
    A = L.Atlas()
    X = torch.cat([L.random_mixture(64 * 40 + 33, 3, dt), R.special_value_blocks(dt)[0]])
    r = L.quant_parity(A, "T", "mix", X, L.EmuNative(), None, models=True, chunk=1024)
    assert r["code_mismatch"] == 0 and r["absmax_mismatch"] == 0 and r["dequant_mismatch"] == 0
    assert A.unexplained() == 0


class CorruptNative(L.EmuNative):
    """Flips the code of chosen flat elements (to probe classification)."""

    def __init__(self, idx):
        self.idx = idx

    def quantize(self, X, nested=False):
        p, st = super().quantize(X, nested)
        c = R.unpack_nibbles(p, p.numel() * 2)
        for i in self.idx:
            c[i] = (int(c[i]) + 1) % 16
        return R.pack_nibbles(c), st


def test_classification_ub_vs_unexplained():
    X = torch.randn(64 * 4)
    X[64 * 2 + 3] = float("nan")              # block 2 non-finite
    A = L.Atlas()
    L.quant_parity(A, "T", "c", X, CorruptNative([5, 64 * 2 + 10]), None)
    rows = {(r["comparison"], r["explanation_key"]): r["n_mismatch"] for r in A.rows}
    assert rows[("native_vs_emulator_RN", "UNEXPLAINED")] == 1
    assert rows[("native_vs_emulator_RN", "NONFINITE_UB")] == 1


def test_rn_mode_ambiguity_is_explained():
    # find an element in the +-1ulp reciprocal ambiguity set and emulate a native that used rcp(RN)-1ulp
    X, _ = R.nf4_boundary_vectors(torch.float32)
    amb = R.nf4_rcp_ambiguity(X)
    assert amb.numel() > 0
    lo = lambda t: torch.nextafter(R.rcp_rn(t), torch.full_like(t, -math.inf))  # noqa: E731

    class LoNative(L.EmuNative):
        def quantize(self, Xi, nested=False):
            p, a, _, _ = R.quantize_nf4(Xi.cpu(), rcp=lo)
            return p.flatten(), NS(absmax=a)
    A = L.Atlas()
    r = L.quant_parity(A, "T", "amb", X, LoNative(), None)
    assert r["code_mismatch"] > 0
    assert A.unexplained() == 0 and A.summary().get("EXPLAINED", 0) == r["code_mismatch"]
    # with an HW oracle that disagrees with the native reciprocal, the same mismatches are unexplained
    A2 = L.Atlas()
    L.quant_parity(A2, "T", "amb", X, LoNative(), lambda t: R.rcp_rn(t))
    assert A2.unexplained("T") >= r["code_mismatch"]


def test_alt_models_explained_when_emulator_matches():
    X, _ = R.nf4_boundary_vectors(torch.float32)
    A = L.Atlas()
    r = L.quant_parity(A, "T", "b", X, L.EmuNative(), None, models=True)
    assert r["fp64lit_model_mismatch"] > 0 and r["midpoint_model_mismatch"] > 0
    assert A.unexplained() == 0


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_tie_builders_are_exact(dt):
    hv = L.f16_halfway_values(dt, 16, 1)
    assert (L.tie_distance(hv[:16], dt) == 0).all()
    assert (L.tie_distance(hv[16:], dt) > 0).all()
    a, rt, rn = L.product_tie_rows(dt, 2, 16)
    assert len(rt) == 16 and len(rn) == 16
    for s, [(j, c)] in rt:
        p = torch.tensor([a[j] * s * (1 if c == 15 else -1)], dtype=torch.float32)
        assert float(L.tie_distance(p, dt)[0]) == 0.0
    A = L.Atlas()
    Aa, pk, am, N, K, b = L.rows_gemm_case([a], rt, dt)
    out = L.EmuNative().gemm(Aa, pk, am, N, K)
    ref = torch.tensor([a[j] * s * (1 if c == 15 else -1) for s, [(j, c)] in rt], dtype=torch.float32).to(dt)
    assert torch.equal(out.flatten().float(), ref.float())      # contract: out = RN_T(a*w), ties to even
    L.gemm_parity(A, "T", "t", Aa, pk, am, N, K, L.EmuNative(), fakequant_model=True)
    assert A.unexplained() == 0


def test_gemm_self_parity_nested_and_out_of_scope():
    g = torch.Generator().manual_seed(0)
    nat = L.EmuNative()
    W = (torch.randn(9, 1088, generator=g) * 0.05).half()
    q, st = nat.quantize(W, nested=True)
    scale = R.nested_absmax_fused(st.absmax, st.state2.absmax, st.offset, st.state2.code)
    A = L.Atlas()
    r = L.gemm_parity(A, "T", "n", torch.randn(3, 1088, generator=g).half(), q, scale, 9, 1088, nat,
                      bias=torch.randn(9, generator=g).half(), nested_state=(st.absmax, st.state2.absmax, st.state2.code, st.offset))
    assert r["bit_mismatch"] == 0
    q, st = nat.quantize(W)
    o = L.gemm_out_of_scope(A, "T", "m", torch.randn(5, 1088, generator=g).half(), q, st.absmax, 9, 1088, nat, "M")
    assert o["outside_bound"] == 0 and A.unexplained() == 0


def test_kendall_tau_b_matches_scipy():
    scipy = pytest.importorskip("scipy.stats")
    g = torch.Generator().manual_seed(5)
    x = torch.randint(0, 6, (30,), generator=g).double()
    y = torch.randint(0, 6, (30,), generator=g).double()
    assert abs(L.kendall_tau_b(x, y)[0] - scipy.kendalltau(x.numpy(), y.numpy()).statistic) < 1e-12


def test_candidates_and_near_ties():
    g = torch.Generator().manual_seed(1)
    W = (torch.randn(1, 256, generator=g) * 0.05).half()
    q, st = L.EmuNative().quantize(W)
    codes = R.unpack_nibbles(q, 256)
    pos, alts, dist = L.near_tie_positions(W[0, 64:128].float(), st.absmax[1], codes[64:128], "RN", 4)
    assert len(pos) == 4 and dist == sorted(dist)
    assert all(abs(int(a) - int(codes[64 + p])) == 1 for p, a in zip(pos, alts))
    C = L.candidate_codes(codes, 1, pos, alts)
    assert C.shape == (16, 256) and torch.equal(C[0], codes)
    diff = (C != codes.view(1, -1)).sum(1)
    assert diff.tolist() == [bin(i).count("1") for i in range(16)]
    assert (C[:, :64] == codes[:64]).all() and (C[:, 128:] == codes[128:]).all()


def test_ranking_trial_and_metrics():
    g = torch.Generator().manual_seed(2)
    K = 128
    W = (torch.randn(K, generator=g) * 0.05).half()
    q, st = L.EmuNative().quantize(W)
    X = torch.randn(20, K, generator=g).half()
    tr = L.ranking_trial(X, W, torch.tensor([0.1]).half(), R.unpack_nibbles(q, K), st.absmax, 1, 3, "RN",
                         L.EmuNative(), "cpu")
    assert tr["C"] == 8 and tr["native_verified_outputs"] == 20 * 8 and tr["native_bit_mismatch"] == 0
    m = L.ranking_metrics(tr)
    assert m["verified_bitwise"] and -1 <= m["kendall_tau_b"] <= 1


def test_real_discrepancy_rule():
    base = {"C": 3, "native_verified_outputs": 9, "native_bit_mismatch": 0}
    tr = dict(base, s_fq=[1.0, 2.0, 3.0], s_fq32=[1.0, 2.0, 3.0], s_nat=[5.0, 1.0, 9.0])
    m = L.ranking_metrics(tr)
    assert m["top1_fq"] == 0 and m["top1_nat"] == 1 and m["real_discrepancy"]
    assert abs(m["regret_over_spread"] - 0.5) < 1e-12
    assert not L.ranking_metrics(dict(tr, native_bit_mismatch=1))["real_discrepancy"]       # must be verified
    small = dict(tr, s_nat=[1.0 + 1e-4, 1.0, 2.0])
    assert not L.ranking_metrics(small)["real_discrepancy"]                                # regret < 1% of spread
    tie = dict(tr, s_nat=[1.0, 1.0, 2.0])
    assert L.ranking_metrics(tie)["top1_nat"] == 0                                          # ties -> lowest index


def test_gt_failure_mapping():
    import importlib.util
    spec = importlib.util.spec_from_file_location("b02_run", os.path.join(HERE, "run.py"))
    RUN = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RUN)
    A = L.Atlas()
    gt = {"tests": {"GT-ENV": {"passed": True},
                    "GT-DQ4": {"passed": False, "measured": {"special:float16": {"bit_mismatch": 3},
                                                             "random_scaled:float16": {"bit_mismatch": 0}}},
                    "GT-SIMT": {"passed": False, "measured": []},
                    "GT-RCP": {"passed": False, "note": "no rcp oracle"}}}
    out = RUN.gt_to_atlas(A, gt)
    assert out == {"GT-DQ4": "EXPLAINED_UB", "GT-SIMT": "UNEXPLAINED", "GT-RCP": "NOT_RUN(no rcp oracle)"}


def test_locate_wheel_env(tmp_path, monkeypatch):
    w = tmp_path / "bitsandbytes-0.51.0-py3-none-any.whl"
    w.write_bytes(b"x")
    monkeypatch.setenv("QV02_BNB_WHEEL", str(w))
    assert L.locate_wheel()[0] == str(w)
    monkeypatch.delenv("QV02_BNB_WHEEL")
    if not os.path.isdir("/kaggle/input"):
        assert L.locate_wheel() == (None, [])
