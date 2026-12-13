"""CSGC-KV (Branch A, V0.4) shard list (tracks/CONTRACT.md §2). Reads nothing outside the code dir.
Nodes: A0_01 (A-G0), A0_02 (A-G1, review), A1_01 (A-G2, CPU), A2_01 (A-G3, GPU screen, Qwen2.5-0.5B 2-bit KV).
A2_01 must not be dispatched before A1_01 PASS and owner/coordinator ratification of the narrowed claim (A0_02)."""
DATA = "qtri-asset-data"
QWEN = "qtri-asset-qwen-small"
CAND = "csgc-v1"


def jobs(sel=None):
    sel = sel or {}
    J = []

    def add(id_, node, kind, cfg, assets, est_h, needs=None, **kw):
        j = {"id": id_, "node": node, "kind": kind, "cfg": dict(cfg, node=node, job_id=id_, candidate=CAND),
             "assets": assets, "est_h": est_h}
        if needs:
            j["needs"] = needs
        j.update(kw)
        J.append(j)

    add("csgc-a0-01", "A0_01", "local", {}, [], 0.02)
    add("csgc-a1-01", "A1_01", "cpu", {}, [], 0.6)
    # Wave 2: one GPU job; RTX PRO 6000 96 GB, offline. fp32 compute, batched capture/NLL via bs_fallback.
    add("csgc-a2-01-q05", "A2_01", "gpu", {"model": "Q05", "T": 1024, "n_per_split": 8, "bits": 2}, [DATA, QWEN], 1.0,
        no_t4=True)
    return J


if __name__ == "__main__":
    import json
    print(json.dumps(jobs({}), indent=1))
