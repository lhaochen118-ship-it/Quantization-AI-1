"""Phase 2: E04/E08/E09/E12/E14/E15 smoke on tiny models + gates (synthetic E08/CG logic)."""
import os
import json
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import jobs as J  # noqa: E402

SEL = {"E05.lambda_D": 3.0, "E05.objective": "v13", "E07.solver": "code"}


def run(cfg, out):
    cfg = dict(cfg, smoke=True, out=out)
    r = subprocess.run([sys.executable, os.path.join(CODE, "run.py"), json.dumps(cfg)], capture_output=True, text=True,
                       env=dict(os.environ, QTRI_INPUT_ROOT="/nonexistent_qtri_input"))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def gate(node, root, tr):
    r = subprocess.run([sys.executable, os.path.join(CODE, "gates.py"), node, str(root)], capture_output=True, text=True,
                       env=dict(os.environ, QTRI_TRACK_ROOT=str(tr)))
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def track(tmp_path, sel):
    tr = tmp_path / "track"
    (tr / "state" / "evidence").mkdir(parents=True)
    shutil.copy(os.path.join(os.path.dirname(CODE), "state", "PREREG.md"), tr / "state" / "PREREG.md")
    (tr / "state" / "selections.json").write_text(json.dumps(sel))
    return tr


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    root = tmp_path_factory.mktemp("res2")
    js = {j["id"]: j for j in J.jobs(SEL)}
    for jid in ("cdq-e04l", "cdq-e08q-s29", "cdq-e09q", "cdq-e12q-w2", "cdq-e14q-rel", "cdq-e15q-n256"):
        cfg = dict(js[jid]["cfg"])
        if jid == "cdq-e15q-n256":
            cfg["sizes"] = {"fit": 30}
        run(cfg, str(root / jid / "out"))
    return root


def test_phase2_outputs(res):
    bp = pd.read_csv(res / "cdq-e04l" / "out" / "block_probe.csv")
    assert {"reference", "pair_shuffled_null", "matched_rms_code_null", "block_restoration"} <= set(bp.kind)
    assert bp[bp.kind == "matched_rms_code_null"].rms_ratio_median.between(0.8, 1.2).all()
    arms = {json.loads(l)["arm"]: json.loads(l) for l in open(res / "cdq-e09q" / "out" / "arms.jsonl")}
    assert set(arms) == {"gptq_init", "pointwise", "finalist"}
    for a in arms.values():
        ex = a["external"]
        assert np.isfinite(ex["wikitext_val"]["ppl"]) and 0 <= ex["macro"] <= 1
        assert a["info"]["bytes"]["quant_payload_bytes"] == arms["gptq_init"]["info"]["bytes"]["quant_payload_bytes"]
    a = json.loads(open(res / "cdq-e14q-rel" / "out" / "arms.jsonl").readline())
    assert a["spec"]["edge_types"] == ["relevant"] and a["spec"]["solver"] == "code"


def test_phase2_gates_smoke(res, tmp_path):
    tr = track(tmp_path, SEL)
    assert gate("E04_L", res, tr)["status"] in ("PASS", "FAIL")  # tiny model: n_primary=0 -> FAIL (valid evaluation)
    assert gate("E09_Q", res, tr)["status"] in ("PASS", "FAIL")
    assert gate("E08_Q", res, tr)["status"] == "BLOCKED"  # seeds 17 (E05 reuse) and 43 missing
    assert gate("E12_Q", res, tr)["status"] == "BLOCKED"  # w4 shard missing
    out = gate("CG_Q", res, tr)
    assert out["status"] == "NEEDS_REVIEW" and out["evidence"]["status"] in ("BLOCKED", "FAIL")


def _edges(n, noise, seed, prefix):
    r = np.random.default_rng(seed)
    mt_m, mt_p = -r.uniform(1, 3, n), r.uniform(1, 3, n)
    rr = np.random.default_rng(seed + 1000)
    return pd.DataFrame({"edge_id": [f"{prefix}e{i}" for i in range(n)], "world_id": [f"{prefix}w{i // 3}" for i in range(n)],
                         "family": "F1", "edit_type": "relevant", "split": "mech", "template_id": "t", "label_minus": "B",
                         "label_plus": "A", "mt_minus": mt_m, "mt_plus": mt_p, "mq_minus": mt_m + rr.normal(0, noise, n),
                         "mq_plus": mt_p + rr.normal(0, noise, n)})


def _write(root, jid, arm_edges):
    from cdq import metrics
    d = root / jid / "out"
    d.mkdir(parents=True, exist_ok=True)
    for arm, df in arm_edges.items():
        metrics.add_derived(df).to_parquet(d / f"edges_{arm}_mech.parquet")
    (d / "meta.json").write_text(json.dumps({"status": "DONE", "job_id": jid}))


def test_e08_reuse_and_cg_all(tmp_path):
    root = tmp_path / "r"
    for fam in ("Q", "L"):
        for sd in (17, 29, 43):
            if fam == "Q" and sd == 17:  # reused from E05 (code solver)
                _write(root, "cdq-e05v2-pw", {"pointwise": _edges(900, 1.6, sd, "q17")})
                _write(root, "cdq-e05v2-ld3", {"cdq_ld3": _edges(900, 0.5, sd, "q17")})
                continue
            _write(root, f"cdq-e08{fam.lower()}-s{sd}", {f"pointwise_s{sd}": _edges(900, 1.6, sd, f"{fam}{sd}"),
                                                         f"cdq_s{sd}": _edges(900, 0.5, sd, f"{fam}{sd}")})
    tr = track(tmp_path, SEL)
    for fam in ("Q", "L"):
        o = gate(f"E08_{fam}", root, tr)
        assert o["status"] == "PASS", o["evidence"]["decision_reason"]
        assert o["evidence"]["metric_summary"]["targets"]["targets_met"]
    assert "reuse" in json.dumps(json.load(open(tr / "state" / "evidence" / "E08_Q.json"))["metric_summary"]["sources"])
    for e in ("CN", "E03_Q", "E06", "E07", "E09_Q", "E03_L", "E09_L"):
        (tr / "state" / "evidence" / f"{e}.json").write_text(json.dumps({"status": "PASS", "metric_summary": {}}))
    for fam in ("Q", "L"):
        o = gate(f"CG_{fam}", root, tr)
        assert o["status"] == "NEEDS_REVIEW" and o["evidence"]["status"] == "PASS"
    o = gate("CG_ALL", root, tr)
    assert o["status"] == "NEEDS_REVIEW" and o["evidence"]["metric_summary"]["pooled_ok"] is True


def test_jobs_phase2():
    js = J.jobs(SEL)
    ids = [j["id"] for j in js]
    assert len(ids) == len(set(ids))
    assert "cdq-e08q-s17" not in ids and "cdq-e08q-s17" in [j["id"] for j in J.jobs({"E05.lambda_D": 3.0, "E07.solver": "scale"})]
    for j in js:
        if j["node"].startswith(("E08", "E09", "E12", "E14", "E15")):
            assert j["needs"] == ["E05.lambda_D", "E07.solver"] and j["cfg"]["solver"] == "code"
        if j["node"].endswith("_L"):
            assert "qtri-asset-llama32-3b" in j["assets"] and j["cfg"]["model"] == "unsloth/Llama-3.2-3B-Instruct"


def test_v13_objective_inheritance():
    from cdq.nodes import arm_spec
    t = arm_spec({"name": "true", "lamD": "sel"}, 3.0, None, "v13")
    assert (t["diff"], t["edge_types"], t["primary"], t["lamD"]) == ("sq", ["relevant"], True, 3.0)
    assert arm_spec({"name": "d", "lamD": "sel", "diff": "diag"}, 3.0, None, "v13")["diff"] == "sqdiag"
    assert arm_spec({"name": "x", "lamD": "sel", "edges": "dense"}, 3.0, None, "v13")["primary"] is False
    assert arm_spec({"name": "e", "lamD": 0.0}, 3.0, None, "v13")["diff"] == "delta"
    import jobs as J
    e05 = [j for j in J.jobs() if j["node"] == "E05"]
    assert [j["id"] for j in e05] == ["cdq-e05v2-pw", "cdq-e05v2-ld1", "cdq-e05v2-ld3", "cdq-e05v2-ld10"]
    assert all(j["cfg"]["arms"][0]["diff"] == "sq" and j["cfg"]["arms"][0]["primary"] for j in e05)
