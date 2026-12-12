from cdq import mathcore as M


def _ok(res):
    bad = [r for r in res if not r["pass"]]
    assert not bad, bad


def test_identities_exact():
    _ok(M.identities())


def test_graph_psd_nullspace():
    _ok(M.graph_checks())


def test_gradients_and_offset_invariance():
    _ok(M.gradient_checks())


def test_pack_and_legality():
    _ok(M.pack_checks())


def test_toy_reference_reproduces_handoff():
    r = M.toy_reference()
    for k in ("common_mode", "opposite_mode"):
        for m, v in M.REF[k].items():
            assert abs(r[k][m] - v) < 5e-6
    for m, v in M.REF["lattice_mean"].items():
        assert abs(r["lattice"]["mean"][m] - v) < 5e-6


def test_toy_lattice_bits_runs_small():
    out = M.toy_lattice_bits(bits_list=(2,), dim=3, seeds=range(3))
    assert set(out) == {"W2"} and len(out["W2"]["test_point_mse"]) == 3
