import pytest
from cdq import worlds as W


def test_template_splits_disjoint_and_cover():
    seen = {}
    for s in W.SPLITS:
        for ft in W.templates_for(s):
            assert ft not in seen
            seen[ft] = s
    assert len(seen) == 4 * W.N_TEMPLATES


def test_checker_invariants_all_templates():
    for f in W.FAMILIES:
        for t in range(W.N_TEMPLATES):
            for i in range(25):
                w = W.make_world(29, f, t, "fit", i)  # asserts relevant flips / nuisance keeps inside
                lab = {n["kind"]: n["label"] for n in w["nodes"]}
                assert lab["base"] != lab["rel"] and lab["base"] == lab["nui"] == lab["para"]


def test_graph_deterministic_and_split_clean():
    g1 = W.build_graph(17, {"fit": 60, "dev": 30, "mech": 30})
    g2 = W.build_graph(17, {"fit": 60, "dev": 30, "mech": 30})
    assert W.manifest(g1)["graph_sha"] == W.manifest(g2)["graph_sha"]
    assert W.split_checks(g1)["ok"]
    assert W.manifest(W.build_graph(29, {"fit": 60}))["graph_sha"] != W.manifest(W.build_graph(17, {"fit": 60}))["graph_sha"]


def test_final_test_locked():
    with pytest.raises(PermissionError):
        W.build_split("test", 10, 17)


def test_label_balance():
    nodes, _ = W.graph_rows(W.build_graph(17, {"fit": 600}))
    a = sum(n["label"] == "A" for n in nodes) / len(nodes)
    assert 0.4 < a < 0.6
