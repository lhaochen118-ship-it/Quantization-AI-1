"""CPU tests: tiny random Qwen2/Llama models, no downloads. End-to-end every phase-1 node with cfg smoke=true."""
import json
import os
import re
import subprocess
import sys

import pytest
import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQ = ["track", "job_id", "candidate_version", "status", "threshold_version", "input_hashes", "run_manifest_refs",
       "metric_summary", "confidence_intervals", "decision_reason", "reviewer", "timestamp_utc"]

SMOKE = [("akv-k01", {"node": "K01"}),
         ("akv-k02-m0", {"node": "K02", "model": "M0"}),
         ("akv-k03-q-b2", {"node": "K03_Q", "model": "M1", "bits": 2}),
         ("akv-k03-l-b3", {"node": "K03_L", "model": "M2", "bits": 3}),
         ("akv-k04-q-b2", {"node": "K04_Q", "model": "M1", "bits": 2}),
         ("akv-k04-q-b2-r1", {"node": "K04_Q", "model": "M1", "bits": 2, "candidate": "akv-v2-regsolver",
                              "rescue_lams": [0.01, 0.1], "n_dev": 3, "n_synth": 1}),
         ("akv-k05-q-b2", {"node": "K05_Q", "model": "M1", "bits": 2, "m": 8}),
         ("akv-k06-q-mech", {"node": "K06_Q", "model": "M1", "bits": 2, "m": 8, "part": "mech"}),
         ("akv-k06-q-shift", {"node": "K06_Q", "model": "M1", "bits": 2, "m": 8, "part": "shift"}),
         # phase 2
         ("akv-k07-q-2k", {"node": "K07_Q", "model": "M1", "bits": 2, "m": 8, "T": 192, "n_ppl": 2, "n_c4": 1, "n_ret": 2,
                           "arms": ["fp", "kivi", "separate", "coupled", "coupled_iso"]}),
         ("akv-k09r-q-s17", {"node": "K09R_Q", "model": "M1", "bits": 2, "m": 8, "seed": 17}),
         ("akv-k09t-l", {"node": "K09T_L", "model": "M2", "bits": 2, "m": 8}),
         # wave-2 prep
         ("akv-k13-q-b2", {"node": "K13_Q", "model": "M1", "bits": 2, "m": 8}),
         ("akv-k14-q-b2", {"node": "K14_Q", "model": "M1", "bits": 2, "m": 8}),
         ("akv-k15-q-b2", {"node": "K15_Q", "model": "M1", "bits": 2, "n_dev": 1, "n_synth": 1}),
         ("akv-k17-q-b2", {"node": "K17_Q", "model": "M1", "bits": 2, "m": 8})]


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    procs = []
    for jid, cfg in SMOKE:  # run shards in parallel (test budget < 3 min)
        c = dict(cfg, smoke=True, out=str(root / jid / "out"), job_id=jid)
        env = dict(os.environ, OMP_NUM_THREADS="1")
        procs.append((jid, cfg, subprocess.Popen([sys.executable, os.path.join(CODE, "run.py"), json.dumps(c)],
                                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)))
    for jid, cfg, p in procs:
        so, se = p.communicate(timeout=300)
        assert p.returncode == 0, so[-2000:] + se[-3000:]
        assert "QTRI_PROGRESS" in so
    for jid, cfg in SMOKE:
        out = root / jid / "out"
        meta = json.load(open(out / "meta.json"))
        assert meta["status"] == "DONE" and meta["node"] == cfg["node"] and meta["job_id"] == jid
        assert meta["artifacts"], "no artifacts recorded"
    return root


def test_jobs_contract():
    sys.path.insert(0, CODE)
    from jobs import jobs
    J = jobs({})
    ids = [j["id"] for j in J]
    assert len(ids) == len(set(ids))
    for j in J:
        assert re.fullmatch(r"akv-[a-z0-9-]+", j["id"]) and len(j["id"]) <= 40
        assert j["kind"] in ("gpu", "cpu", "local") and 0 < j["est_h"] < 11
        assert j["cfg"]["node"] == j["node"]
        for a in j["assets"]:
            assert a.startswith("qtri-asset-")
    assert {j["node"] for j in J} >= {"K01", "K02", "K03_Q", "K04_Q", "K05_Q", "K06_Q"}
    assert any(j["cfg"]["m"] == 32 for j in jobs({"K04_Q.m": 32}) if j["node"] == "K05_Q")


def test_k01_all_pass(results):
    t = json.load(open(results / "akv-k01" / "out" / "tests.json"))
    assert t["all_pass"], [c for c in t["checks"] if not c["pass"]]


@pytest.mark.parametrize("node", ["K01", "K02", "K03_Q", "K03_L", "K04_Q", "K05_Q", "K06_Q", "K08", "KG_Q", "K07_Q",
                                  "K09R_Q", "K09T_L", "K13_Q", "K14_Q", "K15_Q", "K17_Q", "KG_ALL", "K10"])
def test_gates_emit_valid_evidence(results, node, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("QTRI_TRACK_ROOT", str(tmp_path))
    sys.path.insert(0, CODE)
    import gates
    gates.main(node, str(results))
    d = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert d["node"] == node and d["status"] in ("PASS", "FAIL", "BLOCKED", "NEEDS_REVIEW")
    for k in REQ:
        assert k in d["evidence"], k
    if node in ("K08", "KG_Q", "KG_ALL"):
        assert d["status"] == "NEEDS_REVIEW"
    if node == "K10":
        assert d["status"] == "BLOCKED"
    if node in ("K14_Q", "K17_Q"):
        assert d["status"] == "PASS"
    if node == "K07_Q":
        assert d["evidence"]["metric_summary"]["checks"]["parity"], d["evidence"]["metric_summary"]
    if node == "K04_Q":  # rescue shard supersedes v1 shard (immutable candidates)
        ev = d["evidence"]
        assert ev["stale_shards_excluded"] == ["akv-k04-q-b2"] and ev["candidate_version"].startswith("akv-v2")
        assert ev["metric_summary"]["protocol"] == "rescue-v2"
        if d["status"] == "PASS":
            assert {"K04_Q.m", "K04_Q.lam"} <= set(d["selections"])
    if node in ("K01", "K02"):
        assert d["status"] == "PASS", d["evidence"]["decision_reason"]
    if node != "K08":
        assert (tmp_path / "state" / "evidence" / f"{node}.json").exists()


def test_incremental_equals_single_pass_tiny_llama():
    sys.path.insert(0, CODE)
    from akv.model_io import tiny_model, use_akv, run_tf
    from akv.quant import Codec
    m = use_akv(tiny_model("llama"))
    ids = torch.randint(0, 512, (230,), generator=torch.Generator().manual_seed(0)).tolist()
    for c in (Codec("kivi", 2, B=32, R=64, group=16), Codec("rtn", 3, group=16)):
        n1, a1, _ = run_tf(m, ids, "sim", c)
        n2, a2, caches = run_tf(m, ids, "inc", c, chunk=37)
        assert float((n1 - n2).abs().max()) < 1e-4
        assert all(cc.fp_tokens() <= c.R + c.B for cc in caches.values())
        assert all(cc.parity_max == 0 for cc in caches.values())


def test_stream_arms_same_bytes_and_causal():
    sys.path.insert(0, CODE)
    from akv.k01 import _rand_traces
    from akv.quant import Codec
    from akv.stream import simulate, evaluate
    c = Codec("kivi", 2, B=16, R=32, group=8)
    Qg, K, V = _rand_traces(11)
    base = simulate(Qg, K, V, c, "rtn")
    for arm in ("separate", "origkey", "coupled", "shuffled", "ridgepolish", "joint"):
        s = simulate(Qg, K, V, c, arm, m=8, joint_steps=3)
        assert s["blocks"] == base["blocks"]
        assert all(r["probe_max"] <= r["seal"] for r in s["audit"])
        met, _, _ = evaluate(Qg, K, V, s)
        assert met["identity_relerr"] < 1e-4 and met["nmse"] > 0
        # coupled solver can only lower its own anchor objective
        if arm == "coupled":
            assert all(a["obj_final"] <= a["obj_rtn"] + 1e-9 for a in s["anchor"])


def test_akv_incremental_codec_matches_simulation():
    """K07 core: AKV refinement inside the true incremental cache == one-pass simulation; only probe-lattice
    queries are retained and charged; no probe after seal."""
    sys.path.insert(0, CODE)
    from akv.model_io import tiny_model, use_akv, run_tf
    from akv.quant import Codec
    m = use_akv(tiny_model())
    for p in m.parameters():
        p.data *= 3  # sharpen attention so refinement moves codes
    ids = torch.randint(0, 512, (260,), generator=torch.Generator().manual_seed(1)).tolist()
    for arm, pol in (("coupled", "stride"), ("separate", "causal")):
        c = Codec("kivi", 2, B=32, R=64, group=16, arm=arm, m=8, probe_policy=pol)
        n1, _, _ = run_tf(m, ids, "sim", c)
        n2, _, caches = run_tf(m, ids, "inc", c, chunk=37)
        assert float((n1 - n2).abs().max()) < 1e-4
        cc = caches[0]
        assert cc.parity_max == 0 and cc.fp_tokens() <= c.R + c.B
        if pol == "stride":
            assert cc.fp_q.shape[-2] <= c.m + 2  # ~m probe queries retained, not the whole window
    c0 = Codec("kivi", 2, B=32, R=64, group=16)
    assert run_tf(m, ids, "sim", c0)[0].mean() != n1.mean()


def test_lambda_regularises_solver_and_propagates():
    sys.path.insert(0, CODE)
    from akv.k01 import _rand_traces
    from akv.quant import Codec
    from akv.stream import simulate
    from jobs import jobs
    c = Codec("kivi", 2, B=16, R=32, group=8)
    Qg, K, V = _rand_traces(3)
    m0 = simulate(Qg, K, V, c, "coupled", m=8, lam=0.0)["moves"]
    m1 = simulate(Qg, K, V, c, "coupled", m=8, lam=0.1)["moves"]
    assert m1 < m0
    s = simulate(Qg, K, V, c, "ridge_rtn", m=8)
    assert s["Vw"].isfinite().all()
    J = {j["id"]: j for j in jobs({"K04_Q.m": 16, "K04_Q.lam": 0.1})}
    assert "akv-k04-q-b2" not in J and J["akv-k04-q-b2-r1"]["cfg"]["rescue_lams"] == [0.01, 0.1]
    for jid in ("akv-k05-q-b2", "akv-k06-q-mech", "akv-k07-q-2k", "akv-k09r-q-s17", "akv-k14-q-b2"):
        assert J[jid]["cfg"]["lam"] == 0.1 and "K04_Q.lam" in J[jid]["needs"]


def test_k17_multiworker_identical(tmp_path):
    """owner 2026-12-13 (L4x4): documents spread over workers give a byte-identical k17 jsonl."""
    import subprocess
    import sys
    code = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    got = {}
    for w in (1, 3):
        out = tmp_path / f"w{w}"
        out.mkdir()
        cfg = {"node": "K17_L", "job_id": "x", "model": "M2", "bits": 2, "m": 8, "smoke": True, "n_dev": 12, "n_synth": 2,
               "out": str(out), "workers": w}
        env = dict(os.environ, BS_CACHE=str(tmp_path / f"bs{w}.json"), OMP_NUM_THREADS="1")
        r = subprocess.run([sys.executable, "run.py", json.dumps(cfg)], cwd=code, env=env, capture_output=True, text=True,
                           timeout=900)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert not (out / "_par").exists() and json.load(open(out / "meta.json"))["timings"]["workers"] == w
        got[w] = open(out / "k17_b2.jsonl").read()
    assert got[1] == got[3] and got[1]
