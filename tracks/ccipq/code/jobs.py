"""CCIPQ shard list (tracks/CONTRACT.md §2). Reads nothing outside the code dir; selections arrive via `sel`.
C0-01 / C0-02 / C1-01 are CPU jobs (run locally by the branch agent). C2-01 is the only GPU job; it is listed with its
dependency keys so the orchestrator holds it until C-G2 PASS has written `C1-01.n_cal` and `C0-02.lam`."""
DATA = "qtri-asset-data"
QWEN = "qtri-asset-qwen-small"
CCIPQ_ASSET = "qtri-asset-ccipq"   # NEW (to be staged by the coordinator): CounterFact parquet + official GPTQ/AWQ refs

CCIPQ_ASSET_SPEC = {
    "qtri-asset-ccipq": {
        "models": [{"repo": "Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4"}, {"repo": "Qwen/Qwen2.5-0.5B-Instruct-AWQ"}],
        "data": [{"repo": "NeelNanda/counterfact-tracing",
                  "file": "data/train-00000-of-00001-36693f2cad948c42.parquet"}]}}


def jobs(sel=None):
    sel = sel or {}
    J = []

    def add(id_, node, kind, cfg, assets, est_h, needs=None, **kw):
        j = {"id": id_, "node": node, "kind": kind, "cfg": dict(cfg, node=node, job_id=id_), "assets": assets,
             "est_h": est_h}
        if needs:
            j["needs"] = needs
        j.update(kw)
        J.append(j)

    add("ccipq-c0-01", "C0-01", "local", {}, [], 0.01)
    add("ccipq-c0-02", "C0-02", "cpu", {"workers": 3}, [CCIPQ_ASSET], 0.8)
    lam = sel.get("C0-02.lam") or {"ord": 1e-3, "onehot": 1e-3, "pair": 1e-3}
    add("ccipq-c1-01", "C1-01", "cpu", {"workers": 3, "lam": lam}, [], 1.5, needs=["C0-02.lam"])
    add("ccipq-c2-01", "C2-01", "gpu", {"n_cal": int(sel.get("C1-01.n_cal", 512)), "calib_seqs": 128,
                                        "calib_len": 2048, "seed": 17},
        [DATA, QWEN, CCIPQ_ASSET], 1.5, needs=["C0-02.lam", "C1-01.n_cal"], no_t4=True)
    return J


if __name__ == "__main__":
    import json
    print(json.dumps(jobs(), indent=1))
