"""End-to-end smoke of every Phase-1 node path on tiny random Qwen2/Llama models (no downloads), then gates."""
import os
import json
import shutil
import subprocess
import sys
import pytest

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import jobs as J  # noqa: E402


def run(cfg, out):
    cfg = dict(cfg, smoke=True, out=out)
    r = subprocess.run([sys.executable, os.path.join(CODE, "run.py"), json.dumps(cfg)], capture_output=True, text=True,
                       env=dict(os.environ, QTRI_INPUT_ROOT="/nonexistent_qtri_input"))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["status"] == "DONE"
    return meta


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    sel = {"E05.lambda_D": 0.3}
    js = {j["id"]: j for j in J.jobs(sel)}
    # E01 is exercised in test_math (fast pieces); here write a valid E01 output via the real runner pieces
    for jid in ["cdq-e02-m0", "cdq-e03q-w3", "cdq-e05v2-pw", "cdq-e05v2-ld3", "cdq-e07-code"]:
        run(js[jid]["cfg"], str(root / jid / "out"))
    # all E06 arms in one smoke process (same code path as the per-arm shards)
    arms = [a for k in J.E06_ARMS for a in J.E06_ARMS[k]]
    run(dict(js["cdq-e06-true"]["cfg"], arms=arms), str(root / "e06all" / "out"))
    # Llama family path for E03
    run({"node": "E03_L", "model": "unsloth/Llama-3.2-3B-Instruct", "bits": [2], "methods": ["rtn", "gptq", "awq"]},
        str(root / "e03l" / "out"))
    return root


def test_outputs_present(results):
    assert os.path.exists(results / "cdq-e02-m0" / "out" / "smoke.json")
    sm = json.load(open(results / "cdq-e02-m0" / "out" / "smoke.json"))
    assert all(v for k, v in sm["checks"].items() if k in ("finite_losses", "codes_roundtrip", "unique_split_ids"))
    assert set(sm["teacher_screen"]) == {"Qwen/Qwen2.5-1.5B-Instruct", "unsloth/Llama-3.2-3B-Instruct"}
    assert sm["checks"]["dequant_logit_max_abs_diff"] <= 1e-3
    arms = [json.loads(l)["arm"] for l in open(results / "e06all" / "out" / "arms.jsonl")]
    assert {"true", "shuffled", "random_edit", "endpoint_only", "diag_matched", "dense_allpairs", "nuisance_zero_target",
            "margin_only", "gptq_plain", "gptq_pairs_calib", "fairgptq_a1"} <= set(arms)
    for l in open(results / "e06all" / "out" / "arms.jsonl"):
        r = json.loads(l)
        assert r["info"]["legal"] and r["info"]["pack_roundtrip_ok"]
    man = json.load(open(results / "cdq-e03q-w3" / "out" / "manifest.json"))
    assert man["split_check"]["ok"] and not man["final_test_generated"]
    assert os.path.exists(results / "e03l" / "out" / "edges_awq_w2_mech.parquet")


def _gate(node, results, track_root):
    env = dict(os.environ, QTRI_TRACK_ROOT=str(track_root))
    r = subprocess.run([sys.executable, os.path.join(CODE, "gates.py"), node, str(results)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["node"] == node and out["status"] in ("PASS", "FAIL", "BLOCKED", "NEEDS_REVIEW")
    assert os.path.exists(track_root / "state" / "evidence" / f"{node}.json")
    ev = out["evidence"]
    for k in ("track", "job_id", "candidate_version", "status", "threshold_version", "input_hashes", "run_manifest_refs",
              "metric_summary", "confidence_intervals", "decision_reason", "reviewer", "timestamp_utc"):
        assert k in ev
    return out


def test_gates_on_smoke(results, tmp_path):
    tr = tmp_path / "track"
    (tr / "state").mkdir(parents=True)
    shutil.copy(os.path.join(os.path.dirname(CODE), "state", "PREREG.md"), tr / "state" / "PREREG.md")
    (tr / "state" / "selections.json").write_text(json.dumps({"E05.lambda_D": 0.3}))
    e2 = _gate("E02", results, tr)
    crit = e2["evidence"]["metric_summary"]["criteria"]
    assert "teacher_screen_fit_dev" in crit  # tiny random teacher cannot be eligible -> screen criterion False
    assert all(v for k, v in crit.items() if k != "teacher_screen_fit_dev")
    assert _gate("E03_Q", results, tr)["status"] in ("FAIL", "BLOCKED")  # missing w2/w4 shards -> BLOCKED
    assert _gate("E05", results, tr)["status"] == "BLOCKED"  # ld01/ld1 shards missing
    assert _gate("CN", results, tr)["status"] == "NEEDS_REVIEW"
    assert _gate("CG_Q", results, tr)["status"] == "NEEDS_REVIEW"
    # full-shard evaluation of E03 using the single smoke shard duplicated under the other ids
    for b in (2, 4):
        shutil.copytree(results / "cdq-e03q-w3", results / f"cdq-e03q-w{b}", dirs_exist_ok=True)
    assert _gate("E03_Q", results, tr)["status"] in ("PASS", "FAIL")
