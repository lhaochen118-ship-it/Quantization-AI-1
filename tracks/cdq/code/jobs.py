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
E05_ARMS = {"pw": {"name": "pointwise", "lamD": 0.0}, "ld01": {"name": "cdq_ld0.1", "lamD": 0.1},
            "ld03": {"name": "cdq_ld0.3", "lamD": 0.3}, "ld1": {"name": "cdq_ld1", "lamD": 1.0}}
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


def jobs(sel=None):
    sel = sel or {}
    lam = sel.get("E05.lambda_D")
    J = [_job("cdq-e01", "E01", "local", {}, [], 0.02),
         _job("cdq-e02-m0", "E02", "gpu", {"model": M0, "seed": SEED}, A_QWEN, 0.6)]
    for b in (2, 3, 4):  # E03_Q: one shard per bit-width; RTN/GPTQ/AWQ share one model load + teacher cache
        J.append(_job(f"cdq-e03q-w{b}", "E03_Q", "gpu", {"model": M1, "seed": SEED, "bits": [b], "methods": ["rtn", "gptq", "awq"]},
                      A_QWEN, 1.2))
    for k, a in E05_ARMS.items():
        J.append(_job(f"cdq-e05-{k}", "E05", "gpu", {"model": M1, "seed": SEED, "bits": 3, "arms": [a]}, A_QWEN, 1.5))
    for k, arms in E06_ARMS.items():
        J.append(_job(f"cdq-e06-{k}", "E06", "gpu", {"model": M1, "seed": SEED, "bits": 3, "arms": arms, "lambda_D": lam},
                      A_QWEN, 0.7 if k == "gptqv" else (2.0 if k in ("rand", "dense") else 1.5), needs=["E05.lambda_D"]))
    for k, arms in E07_ARMS.items():
        J.append(_job(f"cdq-e07-{k}", "E07", "gpu", {"model": M1, "seed": SEED, "bits": 3, "arms": arms, "lambda_D": lam},
                      A_QWEN, 3.0, needs=["E05.lambda_D"]))
    for j in J:
        assert re.fullmatch(r"cdq-[a-z0-9-]{1,36}", j["id"]), j["id"]
        assert j["est_h"] < 11
    return J


if __name__ == "__main__":
    import json
    print(json.dumps(jobs({}), indent=1))
