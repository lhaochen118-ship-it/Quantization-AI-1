"""End-to-end smoke of every phase-1 node (tiny random models, cfg smoke) + gates + jobs contract."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACK = os.path.dirname(CODE)
REQ = ["track", "job_id", "candidate_version", "status", "threshold_version", "input_hashes", "run_manifest_refs",
       "metric_summary", "confidence_intervals", "decision_reason", "reviewer", "timestamp_utc"]


def _run(cfg):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = subprocess.run([sys.executable, os.path.join(CODE, "run.py"), json.dumps(cfg)], capture_output=True, text=True,
                       timeout=600, env=env)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-3000:]
    meta = json.load(open(os.path.join(cfg["out"], "meta.json")))
    assert meta["status"] == "DONE" and meta["node"] == cfg["node"] and meta["artifacts"]
    return p.stdout


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    sys.path.insert(0, CODE)
    from jobs import jobs
    J = {j["id"]: j for j in jobs({})}
    order = ["req-r01", "req-r02-o", "req-r03-o-s17", "req-r03-o-s29", "req-r03-o-s43", "req-r05-o", "req-r06-o",
             "req-r02-q", "req-r03-q-s17", "req-r05-q", "req-r06-q"]
    for jid in order:
        cfg = dict(J[jid]["cfg"], smoke=True, job_id=jid, out=str(root / jid / "out"))
        _run(cfg)
    for s in (17, 29, 43):
        for node in ("r04", "r14"):
            jid = f"req-{node}-o-s{s}"
            cfg = dict(J[jid]["cfg"], smoke=True, job_id=jid, out=str(root / jid / "out"),
                       prev_dir=str(root / f"req-r03-o-s{s}" / "out"))
            _run(cfg)
        jid = f"req-r08-o-s{s}"
        _run(dict(J[jid]["cfg"], smoke=True, job_id=jid, out=str(root / jid / "out"), arm_cfg={"swap": {"T": 2.0}},
                  best_baseline="direct"))
    for jid in ("req-r13-q-w2", "req-r15-o-n2048"):
        extra = {"n_train": 32} if "r15" in jid else {}
        _run(dict(J[jid]["cfg"], smoke=True, job_id=jid, out=str(root / jid / "out"), best_baseline="router_kd", **extra))
    for jid in ("req-r07-o", "req-r09-o", "req-r07-q", "req-r09-q"):
        fam = jid[-1]
        _run(dict(J[jid]["cfg"], smoke=True, job_id=jid, out=str(root / jid / "out"), prev_dir=str(root / f"req-r06-{fam}" / "out")))
    return root


def test_jobs_contract():
    sys.path.insert(0, CODE)
    from jobs import jobs
    J = jobs({"R02_O.quant": "rtn", "R05_O.arm_cfg": {"swap": {"T": 2.0}}})
    ids = [j["id"] for j in J]
    assert len(ids) == len(set(ids))
    for j in J:
        assert re.fullmatch(r"req-[a-z0-9-]+", j["id"]) and len(j["id"]) <= 40
        assert j["kind"] in ("gpu", "cpu", "local") and 0 < j["est_h"] < 11 and j["cfg"]["node"] == j["node"]
        assert all(a.startswith("qtri-asset-") for a in j["assets"])
    r03 = [j for j in J if j["node"] == "R03_O"]
    assert len(r03) == 3 and all(j["cfg"]["quant"] == "rtn" for j in r03)
    assert [j for j in J if j["node"] == "R06_O"][0]["cfg"]["arm_cfg"]["swap"]["T"] == 2.0


@pytest.mark.parametrize("node,expect", [("R01", {"PASS"}), ("R02_O", {"PASS"}), ("R02_Q", {"PASS"}),
                                         ("R03_O", {"PASS", "FAIL"}), ("R03_Q", {"BLOCKED"}), ("R04_O", {"PASS"}),
                                         ("R05_O", {"PASS", "FAIL"}), ("R05_Q", {"PASS", "FAIL"}),
                                         ("R06_O", {"PASS", "FAIL"}), ("R06_Q", {"PASS", "FAIL"}),
                                         ("R03N", {"NEEDS_REVIEW"}), ("RG_O", {"NEEDS_REVIEW"}),
                                         ("R07_O", {"PASS", "FAIL"}), ("R07_Q", {"PASS", "FAIL"}),
                                         ("R08_O", {"PASS", "FAIL"}), ("R09_O", {"PASS"}), ("R09_Q", {"PASS"}),
                                         ("R14_O", {"PASS"}), ("R13_Q", {"PASS"}), ("R15_O", {"PASS"}), ("RG_Q", {"NEEDS_REVIEW"}), ("R18_O", {"BLOCKED"}),
                                         ("R12_O", {"BLOCKED"})])
def test_gates(results, node, expect, tmp_path):
    os.makedirs(tmp_path / "state")
    shutil.copy(os.path.join(TRACK, "state", "PREREG.md"), tmp_path / "state" / "PREREG.md")
    env = dict(os.environ, QTRI_TRACK_ROOT=str(tmp_path))
    p = subprocess.run([sys.executable, os.path.join(CODE, "gates.py"), node, str(results)], capture_output=True,
                       text=True, env=env, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    d = json.loads(p.stdout.strip().splitlines()[-1])
    assert d["node"] == node and d["status"] in expect, d["evidence"]["decision_reason"]
    for k in REQ:
        assert k in d["evidence"], k
    assert (tmp_path / "state" / "evidence" / f"{node}.json").exists()
    if node == "R02_O":
        assert json.load(open(tmp_path / "state" / "selections.json"))["R02_O.quant"] in ("rtn", "gptq")
    if node == "R05_O":
        assert "R05_O.arm_cfg" in json.load(open(tmp_path / "state" / "selections.json"))
