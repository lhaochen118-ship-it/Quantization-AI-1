"""Fast CPU unit tests (no network): exact MI, estimator leak-freeness/null behaviour, benchmark split audit,
quantizers + official-format dequantizers, allocation enumeration, jobs/gates contract."""
import json
import os

import numpy as np
import pytest

from ccipq import synth, estimator as E, bench, c1
from ccipq.common import entropy, rank_split


def test_transition_rows_and_feasible():
    for b in (None, 2, 3, 4):
        T = synth.transition(b)
        assert np.allclose(T.sum(1), 1)
    assert len(synth.feasible_allocs()) == 395
    assert synth.rank_allocs(9000) == synth.rank_allocs(9000)
    assert (3,) * synth.G in synth.rank_allocs(9001)


def test_exact_info_matches_bruteforce():
    w = synth.make_world(3, regime="mixed", gamma=1.0)
    a = (2, 4, 3, 2, 3, 4)
    for s in range(4):
        z, y = synth.sample(w, s, 200000, "bf")
        q = synth.quantize_obs(w, z, a, "bf")
        key = np.zeros(len(y), dtype=np.int64)
        for g in w.R[s]:
            key = key * 8 + q[:, g]
        J = np.zeros((8 ** len(w.R[s]), 4))
        np.add.at(J, (key, y), 1)
        J /= J.sum()
        pk = J.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            hyz = np.nansum(np.where(J > 0, -J * np.log(J / pk), 0))
        mc = entropy(J.sum(0)) - hyz
        assert abs(mc - synth.exact_info(w, s, a)) < 0.01
        assert synth.exact_info(w, s, a) <= synth.exact_info(w, s, None) + 1e-9   # data processing


def test_crossfit_leak_free_and_null():
    r = np.random.default_rng(0)
    X = r.normal(size=(400, 5))
    y = r.integers(0, 4, size=400)           # independent labels
    folds = E.fold_ids(400, "t")
    models = E.fit_folds(X, y, 4, 1e-2, folds)
    LP = E.apply_folds(models, X, folds, 4)
    iv = E.crossfit_marginal(y, 4, folds) - E.nll_from_lp(LP, y)
    assert iv.mean() < 0.02                  # no spurious information under the null
    W, b = E._fit(X, y, 4, 1e-4)             # in-sample canary is optimistic
    ins = (-np.log(np.bincount(y, minlength=4)[y] / 400) - E.nll_from_lp(E._predict_logp(X, W, b), y)).mean()
    assert ins > iv.mean()


def test_estimator_tracks_exact_on_easy_world():
    w = synth.make_world(11, regime="disjoint", gamma=0.0, class_bias=0.0)
    s = 0
    sd = c1.SourceData(w, s, 2048, "easy")
    est = c1.estimate_source(w, sd, s, [(3,) * 6, (2,) * 3 + (3,) * 3], "onehot", 1e-3, "easy")
    Ihat = float((est["marg"] - est["nll_fp"]).mean())
    assert Ihat <= synth.exact_info(w, s, None) + 0.05
    assert Ihat > 0.5 * synth.exact_info(w, s, None)


def test_rank_split_deterministic():
    a = rank_split(range(20), "x", [("a", 0.5), ("b", 0.5)])
    b = rank_split(list(reversed(range(20))), "x", [("a", 0.5), ("b", 0.5)])
    assert a == b and sum(v == "a" for v in a.values()) == 10


def _fake_cf():
    import pandas as pd
    rows = []
    rels = [f"P{i}" for i in range(10)]
    objs = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta"]
    for ri, r in enumerate(rels):
        for k in range(12):
            subj = f"Subject{ri}x{k}"
            rows.append({"relation": "The thing of {} is", "relation_prefix": "", "relation_suffix": "",
                         "prompt": f"The thing of {subj} is", "relation_id": r, "target_false_id": "",
                         "target_true_id": "", "target_true": " " + objs[k % 6], "target_false": " " + objs[(k + 1) % 6],
                         "subject": " " + subj})
    df = pd.DataFrame(rows)
    for c in ("target_true", "target_false", "subject"):
        df[c] = df[c].str.strip()
    return df


def test_bench_pairs_and_zero_overlap():
    items, aud = bench.build(_fake_cf(), n_fict={"calib": 8, "dev": 4, "eval": 4})
    assert aud["total_overlap"] == 0 and aud["calib_name_in_heldout_prompt"] == 0
    by = {}
    for it in items:
        by.setdefault(it["pair_id"], []).append(it)
        assert it["cands"][it["y"]] in it["cands"] and len(it["cands"]) == 4
    for pid, v in by.items():
        assert len(v) == 2 and v[0]["cands"] == v[1]["cands"] and v[0]["y"] != v[1]["y"]
    assert {it["stratum"] for it in items} == {"P", "C", "X", "M"}


def test_quantizers():
    import torch
    from ccipq import quant
    torch.manual_seed(0)
    W = torch.randn(64, 256)
    X = torch.randn(2048, 256) * torch.linspace(0.1, 3, 256)
    H = X.t() @ X / len(X)
    for b in (2, 3, 4):
        Qr, Qg = quant.rtn(W, b), quant.gptq(W, H, b)
        er = ((X @ (Qr - W).t()) ** 2).mean()
        eg = ((X @ (Qg - W).t()) ** 2).mean()
        assert eg < er                                       # GPTQ beats RTN on output error
        for j in range(0, 256, 128):                         # every group uses <= 2^b distinct levels per row
            assert all(len(torch.unique(Qg[i, j:j + 128])) <= 2 ** b for i in range(4))
    assert quant.linear_bytes(64, 256, 3) == (64 * 256 * 3 + 64 * 2 * 19 + 7) // 8


def test_official_dequant_roundtrip():
    import torch
    from ccipq import quant
    torch.manual_seed(1)
    out_f, in_f, gs = 16, 256, 128
    q = torch.randint(0, 16, (in_f, out_f), dtype=torch.int32)
    z = torch.randint(1, 15, (in_f // gs, out_f), dtype=torch.int32)
    s = torch.rand(in_f // gs, out_f) + 0.1
    g = torch.arange(in_f) // gs
    ref = ((q.float() - z[g].float()) * s[g]).t()
    # AutoGPTQ v1: qweight packs 8 input rows per int32; qzeros stores (z-1) packed along out
    qw = torch.zeros(in_f // 8, out_f, dtype=torch.int64)
    for j in range(8):
        qw |= (q[j::8].long() << (4 * j))
    zz = (z - 1).long()
    qz = torch.zeros(in_f // gs, out_f // 8, dtype=torch.int64)
    for j in range(8):
        qz |= (zz[:, j::8] << (4 * j))
    to32 = lambda t: torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)  # noqa: E731
    W = quant.dequant_autogptq(to32(qw), to32(qz), s, g.int())
    assert torch.allclose(W, ref)
    # AutoAWQ GEMM: 8 output columns per int32 in order [0,2,4,6,1,3,5,7]
    qa = torch.zeros(in_f, out_f // 8, dtype=torch.int64)
    za = torch.zeros(in_f // gs, out_f // 8, dtype=torch.int64)
    for nib, col in enumerate(quant.AWQ_ORDER):
        qa |= (q[:, col::8].long() << (4 * nib))
        za |= (z[:, col::8].long() << (4 * nib))
    W2 = quant.dequant_autoawq(to32(qa), to32(za), s, gs=gs)
    assert torch.allclose(W2, ref)


def test_alloc_enumeration_budget():
    from ccipq import pilot
    G = pilot.groups(8)
    shapes = {n: (64, 128) for g in G for n in G[g]}
    budget = pilot.alloc_bytes({g: 3 for g in G}, G, shapes)
    allocs = list(pilot.enumerate_allocs(G, shapes, budget))
    assert all(b <= budget for _, b in allocs) and any(set(a.values()) == {3} for a, _ in allocs)
    base = {s: 0.1 for s in "PCXM"}
    delta = {(g, b): {s: (0.2 if (b == 2 and g == "M1" and s == "P") else 0.01 * (3 - b)) for s in "PCXM"}
             for g in G for b in (2, 4)}
    a, _ = pilot.choose(G, shapes, budget, base, delta, "minimax")
    assert a["M1"] != 2


def test_jobs_contract():
    import jobs
    J = jobs.jobs({})
    ids = [j["id"] for j in J]
    assert len(ids) == len(set(ids)) and all(i.startswith("ccipq-") and len(i) <= 40 for i in ids)
    for j in J:
        assert j["cfg"]["node"] == j["node"] and j["est_h"] < 11 and j["kind"] in ("gpu", "cpu", "local")
    gpu = [j for j in J if j["kind"] == "gpu"]
    assert len(gpu) == 1 and "qtri-asset-ccipq" in gpu[0]["assets"]


def test_bs_fallback_identical_copy():
    import hashlib
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256(open(os.path.join(here, "bs_fallback.py"), "rb").read()).hexdigest()
    assert h == "24a3b69dbc230d2a15534e1ab61c2899144f539eee8ba81864e33583ff3ea71f"


def test_gate_c0_01(tmp_path, monkeypatch):
    import gates
    from ccipq.audit import write_audit
    d = tmp_path / "res" / "ccipq-c0-01" / "out"
    d.mkdir(parents=True)
    write_audit(str(d))
    json.dump({"status": "DONE", "node": "C0-01", "job_id": "ccipq-c0-01"}, open(d / "meta.json", "w"))
    (tmp_path / "state" / "evidence").mkdir(parents=True)
    monkeypatch.setenv("QTRI_TRACK_ROOT", str(tmp_path))
    gates.main("C0-01", str(tmp_path / "res"))
    ev = json.load(open(tmp_path / "state" / "evidence" / "C0-01.json"))
    assert ev["status"] == "NEEDS_REVIEW" and ev["metric_summary"]["proposed_status"] == "PASS"
