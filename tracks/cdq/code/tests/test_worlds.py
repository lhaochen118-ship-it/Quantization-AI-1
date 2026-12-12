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


def test_generator_v2_properties():
    import re
    assert W.GENERATOR_VERSION.startswith("v2")
    for t in range(W.N_TEMPLATES):
        for i in range(40):
            w = W.make_world(17, "F3", t, "fit", i)
            for n in w["nodes"]:
                xs = [int(v) for v in re.findall(r"\b(\d+)\b", n["context"])]
                assert len(xs) == 2 and abs(xs[0] - xs[1]) >= 5 and max(xs) <= 25
            w2 = W.make_world(17, "F2", t, "fit", i)
            assert " or they carry a badge." not in w2["nodes"][0]["context"]  # v1 OR-rule wording retired
