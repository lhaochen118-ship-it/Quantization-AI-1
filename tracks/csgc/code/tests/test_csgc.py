"""CPU tests (no downloads): codec invariants, solver vs exhaustive oracle, provenance, job contract, A2 smoke."""
import hashlib
import itertools
import json
import os
import subprocess
import sys

import torch

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
from csgc import codec as C, synth as S  # noqa: E402

DT = torch.float64
CFG = dict(C.PREREG_V1, R=64, m_fit=4, m_val=4)


def _tiny():
    p = dict(S.DEFAULT, L=1, H=2, g=2, d=16, T=256)
    M = S.make_model(5, p)
    return M, S.make_doc(M, 1)


def test_copies_byte_identical():
    root = os.path.abspath(os.path.join(CODE, "..", "..", ".."))
    for a, b in [("tracks/akv/code/akv/quant.py", "quant.py"), ("tracks/akv/code/akv/attn.py", "attn.py"),
                 ("tracks/akv/code/akv/stats.py", "stats.py"), ("ops/shared/bs_fallback.py", "bs_fallback.py")]:
        src = os.path.join(root, a)
        if os.path.exists(src):  # release snapshots carry only the copy
            h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
            assert h(src) == h(os.path.join(CODE, "csgc", b)), b


def test_greedy_vs_exhaustive():
    g = torch.Generator().manual_seed(0)
    B, dv, r = 3, 2, 5
    allz = torch.tensor(list(itertools.product((-1, 0, 1), repeat=B * dv)), dtype=DT).reshape(-1, B, dv)
    caps = []
    for i in range(40):
        A = torch.softmax(2 * torch.randn(1, r, B + 2, generator=g, dtype=DT), -1)[:, :, :B]
        E = 0.3 * torch.randn(1, r, dv, generator=g, dtype=DT)
        Sx = 0.2 + torch.rand(1, B, dv, generator=g, dtype=DT)
        c0 = torch.randint(0, 4, (1, B, dv), generator=g).to(DT)
        bud = 1 + i % 6
        wo, wr = torch.ones(1, dtype=DT), torch.tensor([0.01], dtype=DT)
        dz, _, nnz, _ = C.budgeted_greedy(A, E, Sx, c0, 3, bud, wo, wr, 64)
        assert int(nnz) <= bud and bool(((c0 + dz >= 0) & (c0 + dz <= 3)).all())
        legal = ((c0 + allz >= 0) & (c0 + allz <= 3)).flatten(1).all(1) & ((allz != 0).flatten(1).sum(1) <= bud)
        J = (E + torch.einsum("rb,zbc->zrc", A[0], Sx[0] * allz)).pow(2).sum((1, 2)) + 0.01 * (Sx[0] * allz).pow(2).sum((1, 2))
        Jopt = float(J[legal].min())
        J0 = float(C.objective(A, E, Sx, torch.zeros_like(dz), wo, wr))
        Jg = float(C.objective(A, E, Sx, dz, wo, wr))
        assert Jg <= J0 + 1e-15 and Jg >= Jopt - 1e-12
        if J0 - Jopt > 1e-12:
            caps.append((J0 - Jg) / (J0 - Jopt))
    assert sum(caps) / len(caps) > 0.7


def test_causality_fallback_bytes():
    M, (Qg, K, V) = _tiny()
    clip = (torch.full((1, 2), 0.9, dtype=DT), torch.full((1, 2), 0.8, dtype=DT))
    base = C.simulate(Qg, K, V, "static_calib", CFG, clip=clip, store_codes=True)
    for arm in ("csgc", "sc_separate", "shuffled"):
        a = C.simulate(Qg, K, V, arm, CFG, clip=clip, store_codes=True)
        assert all(x["probe_max"] <= x["seal"] for x in a["audit"])
        assert C.pack_parity(a["codes"], 2) == 0.0
        fr = C.simulate(Qg, K, V, arm, dict(CFG, force_reject=True), clip=clip)
        assert torch.equal(fr["Vw"], base["Vw"]) and torch.equal(fr["Kw"], base["Kw"])
        s1 = a["blocks"][1][2]
        Q2, K2, V2 = Qg.clone(), K.clone(), V.clone()
        Q2[..., s1 + 1:, :] = 0.0
        V2[..., s1 + 1:, :] += 3.0
        b = C.simulate(Q2, K2, V2, arm, CFG, clip=clip, store_codes=True)
        for bi in range(2):
            assert torch.equal(a["codes"][bi]["vcode"], b["codes"][bi]["vcode"])
            assert a["audit"][bi]["acc_mask"] == b["audit"][bi]["acc_mask"]
        mt, _ = C.evaluate(Qg, K, V, a, Wo=M["Wo"])
        assert mt["identity_relerr"] < 1e-9 and mt["nmse_proj"] >= 0


def test_jobs_contract():
    import jobs
    J = jobs.jobs({})
    ids = [j["id"] for j in J]
    assert len(ids) == len(set(ids))
    for j in J:
        assert j["id"].startswith("csgc-") and len(j["id"]) <= 40 and j["est_h"] < 11 and j["cfg"]["node"] == j["node"]
    g = [j for j in J if j["kind"] == "gpu"]
    assert g and all(set(j["assets"]) == {"qtri-asset-data", "qtri-asset-qwen-small"} for j in g)


def test_a2_smoke_end_to_end(tmp_path):
    out = tmp_path / "csgc-a2-01-q05" / "out"
    env = dict(os.environ, BS_CACHE=str(tmp_path / "bs.json"))
    cfg = {"node": "A2_01", "job_id": "csgc-a2-01-q05", "smoke": True, "n_per_split": 1, "out": str(out)}
    r = subprocess.run([sys.executable, os.path.join(CODE, "run.py"), json.dumps(cfg)], capture_output=True, text=True,
                       env=env, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    meta = json.load(open(out / "meta.json"))
    assert meta["status"] == "DONE"
    env["QTRI_TRACK_ROOT"] = str(tmp_path)
    g = subprocess.run([sys.executable, os.path.join(CODE, "gates.py"), "A2_01", str(tmp_path)], capture_output=True,
                       text=True, env=env, timeout=120)
    last = json.loads(g.stdout.strip().splitlines()[-1])
    assert last["status"] in ("PASS", "FAIL", "BLOCKED") and "primary" in last["evidence"]["metric_summary"]


def test_a2_multiworker_identical(tmp_path):
    """owner 2026-12-13 (L4x4): units spread over workers must give byte-identical results to one worker."""
    IGN = {"encode_s", "bs_capture", "bs_used", "workers"}
    res = {}
    for w in (1, 3):
        out = tmp_path / f"w{w}" / "out"
        env = dict(os.environ, BS_CACHE=str(tmp_path / f"bs{w}.json"), OMP_NUM_THREADS="1")
        cfg = {"node": "A2_01", "job_id": "x", "smoke": True, "n_per_split": 3, "out": str(out), "workers": w}
        r = subprocess.run([sys.executable, os.path.join(CODE, "run.py"), json.dumps(cfg)], capture_output=True, text=True,
                           env=env, timeout=900)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert not (out / "_par").exists()
        got = {}
        for f in ("a2_traces.jsonl", "a2_nll.jsonl", "a2_nll_audit.jsonl"):
            got[f] = [{k: v for k, v in json.loads(x).items() if k not in IGN} for x in open(out / f)]
        for f in ("static_calib.json", "a2_invariants.json"):
            got[f] = {k: v for k, v in json.load(open(out / f)).items() if k not in IGN}
        res[w] = got
        assert json.load(open(out / "meta.json"))["timings"]["workers"] == w
    assert res[1] == res[3]
