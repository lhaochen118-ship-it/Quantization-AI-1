"""CDQ shard list (tracks/CONTRACT.md §2). Reads NOTHING outside the code dir; locked selections arrive via `sel`.
est_h are planning estimates (to be replaced by measured times after E02 profiling)."""
import re

M0 = "Qwen/Qwen2.5-0.5B-Instruct"
M1 = "Qwen/Qwen2.5-1.5B-Instruct"
M3 = "unsloth/Llama-3.2-3B-Instruct"
A_QWEN = ["qtri-asset-data", "qtri-asset-qwen-small"]
A_LLAMA = ["qtri-asset-data", "qtri-asset-llama32-3b"]
SEED = 17

# E05 objective screen: pointwise KL+anchor vs CDQ lamD 0.1/0.3/1 (lamM=0), Solver A, identical budgets.
# E05-v1 (PREREG v1.2: sigma-scaled Huber, all edge types, lamD 0.1/0.3/1) FAILED 2026-12-12; results kept under
# results/cdq-e05-{pw,ld01,ld03,ld1}. E05-v2 (PREREG v1.3, single pivot): unscaled mean delta^2 on DNR-primary relevant
# edges, lamD grid {1,3,10} fixed before any run; pointwise re-run under the same code for parity.
_V13 = {"diff": "sq", "edge_types": ["relevant"], "primary": True}
E05_ARMS = {"pw": {"name": "pointwise", "lamD": 0.0, **_V13}, "ld1": {"name": "cdq_ld1", "lamD": 1.0, **_V13},
            "ld3": {"name": "cdq_ld3", "lamD": 3.0, **_V13}, "ld10": {"name": "cdq_ld10", "lamD": 10.0, **_V13}}
# E06 pair specificity at the selected lamD. Gate arms: true / shuffled / random / endpoint-only / diag-matched.
# Descriptive CN controls: dense all-pairs, nuisance zero-target, margin-only, Fair-GPTQ-style H+a*dXdX^T, pairs-as-calibration.
E06_ARMS = {"true": [{"name": "true", "lamD": "sel"}],
            "shuf": [{"name": "shuffled", "lamD": "sel", "edges": "shuffled"}],
            "rand": [{"name": "random_edit", "lamD": "sel", "edges": "random"}],
            "endp": [{"name": "endpoint_only", "lamD": 0.0}],
            "diag": [{"name": "diag_matched", "lamD": "sel", "diff": "diag"}],
            "dense": [{"name": "dense_allpairs", "lamD": "sel", "edges": "dense"}],
            "nuis0": [{"name": "nuisance_zero_target", "lamD": "sel", "nuis0": True}],
            "marg": [{"name": "margin_only", "lamD": 0.0, "lamM": 0.1}],
            "gptqv": [{"name": "gptq_plain", "solver": "none"},
                      {"name": "gptq_pairs_calib", "solver": "none", "init": "gptq_pairs"},
                      {"name": "fairgptq_a1", "solver": "none", "init": "fairgptq"}]}
# E07 solver choice: code-only / scale-only / both, each at lamD=0 and selected lamD, equal gradient-eval budget.
E07_ARMS = {k: [{"name": f"gptq_init_{k}", "solver": "none", "lamD": "sel"},
                {"name": f"{k}_ld0", "solver": k, "lamD": 0.0}, {"name": f"{k}_ldsel", "solver": k, "lamD": "sel"}]
            for k in ("code", "scale", "both")}


def _job(jid, node, kind, cfg, assets, est_h, needs=None):
    cfg = dict(cfg, node=node, job_id=jid)
    j = {"id": jid, "node": node, "kind": kind, "cfg": cfg, "assets": assets, "est_h": est_h}
    if needs:
        j["needs"] = needs
    return j


FAM = {"Q": (M1, A_QWEN, 1.0), "L": (M3, A_LLAMA, 1.8)}  # model, assets, runtime multiplier vs M1 (planning)
# E14 factorial / edge-type ablations at the selected lamD and solver (dev only)
E14_ARMS = {"pw": {"name": "pointwise", "lamD": 0.0}, "comb": {"name": "combined", "lamD": "sel"},
            "a0": {"name": "anchor0", "lamA": 0.0, "lamD": "sel"}, "m01": {"name": "margin01", "lamD": "sel", "lamM": 0.1},
            "pwm01": {"name": "pointwise_margin01", "lamD": 0.0, "lamM": 0.1},
            "rel": {"name": "relevant_only", "lamD": "sel", "edge_types": ["relevant"]},
            "nui": {"name": "nuisance_only", "lamD": "sel", "edge_types": ["nuisance", "paraphrase"]}}


def _pair_arms(tag):
    return [{"name": f"pointwise_{tag}", "solver": "sel", "lamD": 0.0}, {"name": f"cdq_{tag}", "solver": "sel", "lamD": "sel"}]


def jobs(sel=None):
    sel = sel or {}
    lam = sel.get("E05.lambda_D")
    obj = sel.get("E05.objective")
    solver = sel.get("E07.solver")
    J = [_job("cdq-e01", "E01", "local", {}, [], 0.02),
         _job("cdq-e02-m0", "E02", "gpu", {"model": M0, "seed": SEED, "screen_models": [M1, M3]},
              ["qtri-asset-data", "qtri-asset-qwen-small", "qtri-asset-llama32-3b"], 0.7)]
    for b in (2, 3, 4):  # E03_Q: one shard per bit-width; RTN/GPTQ/AWQ share one model load + teacher cache
        J.append(_job(f"cdq-e03q-w{b}", "E03_Q", "gpu", {"model": M1, "seed": SEED, "bits": [b], "methods": ["rtn", "gptq", "awq"]},
                      A_QWEN, 1.4))
    for k, a in E05_ARMS.items():
        J.append(_job(f"cdq-e05v2-{k}", "E05", "gpu", {"model": M1, "seed": SEED, "bits": 3, "arms": [a]}, A_QWEN, 1.5))
    for k, arms in E06_ARMS.items():
        J.append(_job(f"cdq-e06-{k}", "E06", "gpu", {"model": M1, "seed": SEED, "bits": 3, "arms": arms, "lambda_D": lam, "objective": obj},
                      A_QWEN, 0.7 if k == "gptqv" else (2.0 if k in ("rand", "dense") else 1.5), needs=["E05.lambda_D"]))
    for k, arms in E07_ARMS.items():
        J.append(_job(f"cdq-e07-{k}", "E07", "gpu", {"model": M1, "seed": SEED, "bits": 3, "arms": arms, "lambda_D": lam, "objective": obj},
                      A_QWEN, 3.0, needs=["E05.lambda_D"]))
    # ---------------------------------------------------------------- Phase 2: Wave-1 remainder
    for b in (2, 3, 4):
        J.append(_job(f"cdq-e03l-w{b}", "E03_L", "gpu", {"model": M3, "seed": SEED, "bits": [b], "methods": ["rtn", "gptq", "awq"]},
                      A_LLAMA, 2.0))
    for f, (m, a, x) in FAM.items():
        J.append(_job(f"cdq-e04{f.lower()}", f"E04_{f}", "gpu", {"model": m, "seed": SEED, "bits": 3}, a, round(1.2 * x, 1)))
    need2 = ["E05.lambda_D", "E07.solver"]
    for f, (m, a, x) in FAM.items():
        for sd in (17, 29, 43):
            if f == "Q" and sd == 17 and solver in (None, "code"):
                continue  # seed-17 Qwen code-solver pair = valid prior E05 runs (cdq-e05-pw + selected cdq-e05-ld*), reused
            J.append(_job(f"cdq-e08{f.lower()}-s{sd}", f"E08_{f}", "gpu",
                          {"model": m, "seed": sd, "bits": 3, "arms": _pair_arms(f"s{sd}"), "lambda_D": lam, "objective": obj, "solver": solver},
                          a, round(2.0 * x, 1), needs=need2))
        J.append(_job(f"cdq-e09{f.lower()}", f"E09_{f}", "gpu",
                      {"model": m, "seed": SEED, "bits": 3, "lambda_D": lam, "objective": obj, "solver": solver, "external_eval": True,
                       "arms": [{"name": "gptq_init", "solver": "none", "lamD": "sel"},
                                {"name": "pointwise", "solver": "sel", "lamD": 0.0},
                                {"name": "finalist", "solver": "sel", "lamD": "sel"}]},
                      a, round(3.0 * x, 1), needs=need2))
    # ---------------------------------------------------------------- Wave-2 prep (small-model nodes; scale models E10/E11 need assets)
    for f, (m, a, x) in FAM.items():
        for b in (2, 4):
            J.append(_job(f"cdq-e12{f.lower()}-w{b}", f"E12_{f}", "gpu",
                          {"model": m, "seed": SEED, "bits": b, "arms": _pair_arms(f"w{b}"), "lambda_D": lam, "objective": obj, "solver": solver},
                          a, round(2.0 * x, 1), needs=need2))
        for k, arm in E14_ARMS.items():
            J.append(_job(f"cdq-e14{f.lower()}-{k}", f"E14_{f}", "gpu",
                          {"model": m, "seed": SEED, "bits": 3, "arms": [dict(arm, solver="sel")], "lambda_D": lam, "objective": obj, "solver": solver},
                          a, round(1.5 * x, 1), needs=need2))
        for n in (256, 512, 1024, 2048):
            J.append(_job(f"cdq-e15{f.lower()}-n{n}", f"E15_{f}", "gpu",
                          {"model": m, "seed": SEED, "bits": 3, "sizes": {"fit": n}, "arms": _pair_arms(f"n{n}"),
                           "lambda_D": lam, "objective": obj, "solver": solver}, a, round(1.5 * x, 1), needs=need2))
    for j in J:
        assert re.fullmatch(r"cdq-[a-z0-9-]{1,36}", j["id"]), j["id"]
        assert j["est_h"] < 11
    return J


if __name__ == "__main__":
    import json
    print(json.dumps(jobs({}), indent=1))
