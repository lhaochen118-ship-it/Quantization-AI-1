import re
import jobs as J


def test_jobs_contract():
    for sel in ({}, {"E05.lambda_D": 0.3}):
        js = J.jobs(sel)
        ids = [j["id"] for j in js]
        assert len(ids) == len(set(ids))
        for j in js:
            assert re.fullmatch(r"cdq-[a-z0-9-]+", j["id"]) and len(j["id"]) <= 40
            assert j["kind"] in ("gpu", "cpu", "local") and j["cfg"]["node"] == j["node"] and j["est_h"] < 11
            if j["node"] in ("E06", "E07"):
                assert j["needs"] == ["E05.lambda_D"] and j["cfg"]["lambda_D"] == sel.get("E05.lambda_D")
    nodes = {j["node"] for j in J.jobs({})}
    assert {"E01", "E02", "E03_Q", "E05", "E06", "E07"} <= nodes
