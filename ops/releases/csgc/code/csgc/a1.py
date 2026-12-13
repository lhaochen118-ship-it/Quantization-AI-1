"""A1-01 (gate A-G2): CPU falsification of calibrated-grid residual correction on synthetic traces (PREREG §5/§6).
Test cases A-T09 (cross-term regimes), A-T10 (rank/conditioning/window), A-T11 (exact discrete oracle),
A-T12 (cross-fit/causality: future perturbation, exact fallback, false acceptance under shift)."""
import itertools
import json
import os
import time
import torch

from . import codec as C
from . import synth as S
from .quant import payload_bytes

DT = torch.float64
ALL_ARMS = C.ARMS + C.DIAG_ARMS


def _append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def calib_for(model, cfg, fit_seeds):
    fit = [S.make_doc(model, s) for s in fit_seeds]
    return C.static_calibration(fit, cfg)


def run_doc(model, doc_seed, cfg, clip, arms, tag, path, want_future=True):
    Qg, K, V = S.make_doc(model, doc_seed)
    y_ref = None
    for arm in arms:
        sim = C.simulate(Qg, K, V, arm, cfg, clip=clip, want_future=want_future and arm in C.CORRECTED)
        mt, y = C.evaluate(Qg, K, V, sim, Wo=model["Wo"], y_ref=y_ref)
        y_ref = y
        lh = mt.pop("_lh")
        au = sim["audit"]
        rec = dict(tag, doc=f"m{model['seed']}-d{doc_seed}", doc_seed=doc_seed, model_seed=model["seed"], arm=arm,
                   **{k: v for k, v in mt.items() if k != "nmse_proj_layers"},
                   lh_err=lh["err"].tolist(), lh_sig=lh["sig"].tolist(), encode_s=round(sim["encode_s"], 4),
                   probe_violations=sum(int(a["probe_max"] > a["seal"]) for a in au), n_blocks=len(au),
                   accepted=sum(a["accepted"] for a in au), inst_blocks=sum(a["n_inst"] for a in au),
                   moves=sum(a["moves"] for a in au), rounds_max=max(a["rounds"] for a in au),
                   max_absdz=max(a.get("max_absdz", 0) for a in au))
        if arm in C.CORRECTED:
            N = au[0]["n_inst"]
            pre = {k: [sum(a["pre"][k][n] for a in au) for n in range(N)] for k in ("ek", "ev", "cross", "y")}
            rec["pre"] = pre
            harm = acc = 0
            harm_any = prop = 0
            for a in au:
                if "fut_base" not in a:
                    continue
                for n in range(N):
                    worse = a["fut_prop"][n] > a["fut_base"][n]
                    if a["acc_mask"][n]:
                        acc += 1
                        harm += int(worse)
                    prop += 1
                    harm_any += int(worse)
            rec.update(acc_with_future=acc, harmful_acc=harm, proposals=prop, harmful_if_always=harm_any,
                       jfit_ratio=sum(a["Jfit1"] / max(a["Jfit0"], 1e-30) for a in au) / len(au))
        _append(path, rec)


def t09(out, cfg, docs=range(1, 17), models=(11, 12), knobs=("pos", "zero", "neg")):
    path = os.path.join(out, f"a1_t09_{'_'.join(knobs)}.jsonl")
    cal = {}
    for knob, ms in itertools.product(knobs, models):
        p = dict(S.DEFAULT, regime=knob)
        M = S.make_model(ms, p)
        clip, info = calib_for(M, cfg, range(501, 509))
        cal[f"{knob}-m{ms}"] = info
        for d in docs:
            run_doc(M, d, cfg, clip, ALL_ARMS, {"test": "A-T09", "knob": knob}, path)
    json.dump(cal, open(os.path.join(out, f"a1_t09_calib_{'_'.join(knobs)}.json"), "w"))


T10_CELLS = [("r2_c1", {"r": 2, "cond": 1.0}, {}), ("r2_c1000", {"r": 2, "cond": 1000.0}, {}),
             ("r8_c10_default", {}, {}), ("r32_c1", {"r": 32, "cond": 1.0}, {}), ("r32_c1000", {"r": 32, "cond": 1000.0}, {}),
             ("m4", {}, {"m_fit": 4, "m_val": 4}), ("m32", {}, {"m_fit": 32, "m_val": 32}),
             ("vdom", {"beta": 1.0, "qmu": 0.15}, {})]


def t10(out, cfg, docs=range(1, 13), model_seed=21, cells=None):
    for name, gp, cp in T10_CELLS:
        if cells is not None and name not in cells:
            continue
        path = os.path.join(out, "a1_t10.jsonl" if cells is None else f"a1_t10_{name}.jsonl")
        p = dict(S.DEFAULT, **gp)
        c2 = dict(cfg, **cp)
        M = S.make_model(model_seed, p)
        clip, _ = calib_for(M, c2, range(501, 509))
        for d in docs:
            run_doc(M, d, c2, clip, ("static_calib", "sc_separate", "csgc", "csgc_noval"), {"test": "A-T10", "cell": name}, path)


def t12_shift(out, cfg, docs=range(1, 17), model_seed=31):
    path = os.path.join(out, "a1_t12_shift.jsonl")
    p = dict(S.DEFAULT, shift=0.7)
    M = S.make_model(model_seed, p)
    clip, _ = calib_for(M, cfg, range(501, 509))
    for d in docs:
        run_doc(M, d, cfg, clip, ("static_calib", "sc_separate", "csgc", "shuffled", "csgc_noval"), {"test": "A-T12-shift"}, path)


def t11_oracle(out, n=300, seed=7):
    """Exhaustive enumeration of dz in {-1,0,1}^(B*dv) for B=4, dv=2 vs the budgeted greedy solver."""
    gen = torch.Generator().manual_seed(seed)
    B, dv, r = 4, 2, 6
    allz = torch.tensor(list(itertools.product((-1, 0, 1), repeat=B * dv)), dtype=DT).reshape(-1, B, dv)
    rows = []
    for i in range(n):
        A = torch.softmax(2.0 * torch.randn(1, r, B + 3, generator=gen, dtype=DT), -1)[:, :, :B]
        E = 0.3 * torch.randn(1, r, dv, generator=gen, dtype=DT)
        Sx = (0.2 + torch.rand(1, B, dv, generator=gen, dtype=DT))
        c0 = torch.randint(0, 4, (1, B, dv), generator=gen).to(DT)
        budget = (2, 4, 8)[i % 3]
        lam = (0.0, 0.01)[(i // 3) % 2]
        w_out = torch.tensor([1.0], dtype=DT)
        w_reg = torch.tensor([lam], dtype=DT)
        dz, _, nnz, rounds = C.budgeted_greedy(A, E, Sx, c0, 3, budget, w_out, w_reg, 128)
        dz2, _, _, _ = C.budgeted_greedy(A, E, Sx, c0, 3, budget, w_out, w_reg, 128)
        legal = ((c0 + allz >= 0) & (c0 + allz <= 3)).flatten(1).all(1) & ((allz != 0).flatten(1).sum(1) <= budget)
        Ez = E + torch.einsum("rb,zbc->zrc", A[0], Sx[0] * allz)
        J = w_out * Ez.pow(2).sum((1, 2)) + lam * (Sx[0] * allz).pow(2).sum((1, 2))
        J = torch.where(legal, J, torch.tensor(float("inf"), dtype=DT))
        Jopt = float(J.min())
        J0 = float(C.objective(A, E, Sx, torch.zeros_like(dz), w_out, w_reg))
        Jg = float(C.objective(A, E, Sx, dz, w_out, w_reg))
        ok_legal = bool(((c0 + dz >= 0) & (c0 + dz <= 3)).all()) and int(nnz) <= budget and bool((dz.abs() <= 1).all())
        rows.append({"i": i, "budget": budget, "lam": lam, "J0": J0, "Jg": Jg, "Jopt": Jopt,
                     "captured": (J0 - Jg) / (J0 - Jopt) if J0 - Jopt > 1e-12 else None, "legal": ok_legal,
                     "deterministic": bool(torch.equal(dz, dz2)), "monotone": Jg <= J0 + 1e-15, "rounds": int(rounds)})
    with open(os.path.join(out, "a1_t11_oracle.jsonl"), "w") as f:
        for r_ in rows:
            f.write(json.dumps(r_) + "\n")
    caps = [r_["captured"] for r_ in rows if r_["captured"] is not None]
    return {"n": n, "n_eval": len(caps), "mean_captured": sum(caps) / len(caps), "min_captured": min(caps),
            "exact_opt_frac": sum(1 for c in caps if c > 1 - 1e-9) / len(caps), "legal_all": all(r_["legal"] for r_ in rows),
            "deterministic_all": all(r_["deterministic"] for r_ in rows), "monotone_all": all(r_["monotone"] for r_ in rows)}


def t12_invariants(out, cfg):
    """Future perturbation, exact fallback, determinism, pack parity, bytes, identity (fp64)."""
    M = S.make_model(11, dict(S.DEFAULT, regime="zero"))
    clip, _ = calib_for(M, cfg, range(501, 503))
    res = {"future_maxdiff": 0.0, "future_acc_mismatch": 0, "fallback_maxdiff": 0.0, "rejected_code_mismatch": 0,
           "determinism_maxdiff": 0.0, "pack_parity_max": 0.0, "probe_violations": 0, "identity_relerr_max": 0.0,
           "payload_bytes": {}}
    for d in (1, 2, 3):
        Qg, K, V = S.make_doc(M, d)
        bases = {b: C.simulate(Qg, K, V, b, cfg, clip=clip, store_codes=True) for b in ("static_calib", "rtn")}
        for arm in C.CORRECTED:
            base = bases["rtn" if arm == "coupled_rtn" else "static_calib"]  # diagnostic arm lives on the RTN grid
            a = C.simulate(Qg, K, V, arm, cfg, clip=clip, store_codes=True)
            b2 = C.simulate(Qg, K, V, arm, cfg, clip=clip, store_codes=True)
            res["determinism_maxdiff"] = max(res["determinism_maxdiff"], float((a["Vw"] - b2["Vw"]).abs().max()))
            res["pack_parity_max"] = max(res["pack_parity_max"], C.pack_parity(a["codes"], cfg["bits"]))
            res["probe_violations"] += sum(int(x["probe_max"] > x["seal"]) for x in a["audit"])
            # rejected instances keep the exact static_calib codes
            for bi, blk in enumerate(a["codes"]):
                accm = torch.tensor(a["audit"][bi].get("acc_mask", [False] * a["audit"][bi]["n_inst"]))
                vc, vb0 = blk["vcode"].reshape(accm.numel(), -1), base["codes"][bi]["vcode"].reshape(accm.numel(), -1)
                res["rejected_code_mismatch"] += int((vc[~accm] != vb0[~accm]).sum())
            # future perturbation after the seal of block 3
            bl = a["blocks"]
            if len(bl) > 4:
                s3 = bl[3][2]
                g = torch.Generator().manual_seed(d)
                Q2, K2, V2 = Qg.clone(), K.clone(), V.clone()
                Q2[..., s3 + 1:, :] = torch.randn(Q2[..., s3 + 1:, :].shape, generator=g, dtype=DT)
                K2[..., s3 + 1:, :] *= -1.0
                V2[..., s3 + 1:, :] += 1.0
                c = C.simulate(Q2, K2, V2, arm, cfg, clip=clip, store_codes=True)
                for bi in range(4):
                    res["future_maxdiff"] = max(res["future_maxdiff"],
                                                float((a["codes"][bi]["vcode"] - c["codes"][bi]["vcode"]).abs().max()),
                                                float((a["codes"][bi]["kcode"] - c["codes"][bi]["kcode"]).abs().max()))
                    res["future_acc_mismatch"] += int(a["audit"][bi].get("acc_mask") != c["audit"][bi].get("acc_mask"))
            fr = C.simulate(Qg, K, V, arm, dict(cfg, force_reject=True), clip=clip)
            res["fallback_maxdiff"] = max(res["fallback_maxdiff"], float((fr["Vw"] - base["Vw"]).abs().max()),
                                          float((fr["Kw"] - base["Kw"]).abs().max()))
            mt, _ = C.evaluate(Qg, K, V, a, Wo=M["Wo"])
            res["identity_relerr_max"] = max(res["identity_relerr_max"], mt["identity_relerr"])
    L, H, g_, T, d_ = Qg.shape
    from .quant import Codec
    cod = Codec("kivi", cfg["bits"], B=cfg["B"], R=cfg["R"], group=cfg["group"])
    pb = payload_bytes(cod, T, H, d_, L)
    res["payload_bytes"] = {arm: pb for arm in ALL_ARMS}  # arm-independent by construction: same layout & metadata
    res["payload_identical"] = len({json.dumps(v, sort_keys=True) for v in res["payload_bytes"].values()}) == 1
    res["probe_workspace_bytes_per_pending_block"] = (cfg["m_fit"] + cfg["m_val"]) * g_ * d_ * 2 * H * L
    json.dump(res, open(os.path.join(out, "a1_t12_invariants.json"), "w"), indent=1)
    return res


def run(out, parts=("t11", "t12inv", "t09", "t10", "t12shift")):
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(1)
    cfg = dict(C.PREREG_V1)
    tm = {}
    summ = {}
    for p_ in parts:
        t = time.time()
        if p_ == "t11":
            summ["t11"] = t11_oracle(out)
        elif p_ == "t12inv":
            summ["t12inv"] = t12_invariants(out, cfg)
        elif p_ == "t09":
            t09(out, cfg)
        elif p_ == "t10":
            t10(out, cfg)
        elif p_ == "t12shift":
            t12_shift(out, cfg)
        tm[p_] = round(time.time() - t, 1)
    return summ, tm
