"""FQGQ shard list (tracks/CONTRACT.md §2). Reads nothing outside the code dir; selections arrive via `sel`.
Node ids follow the V0.4 job matrix (B0-01 … B2-01). Gate per node: gates.py (B-G0 … B-G3)."""
DATA = "qtri-asset-data"
QWEN = "qtri-asset-qwen-small"
CAND = "fqgq-v1-cd-r32"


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

    # Wave 0 (CPU, local, minutes)
    add("fqgq-b0-01", "B0-01", "local", {}, [], 0.01)
    add("fqgq-b0-02", "B0-02", "local", {}, [], 0.02)
    # Wave 1 (CPU; ~1 h on 4 vCPU; was run locally in the coordinator container on 2026-12-13)
    add("fqgq-b1-01", "B1-01", "cpu", {"workers": 4, "candidate": CAND}, [], 1.0)
    # Wave 2 (GPU) — gated: only dispatchable once gates.py B1-01 wrote selections["B-G2.pass"] = True.
    add("fqgq-b2-01", "B2-01", "gpu",
        {"model": "Qwen/Qwen2.5-0.5B", "bits": 3, "group": 128, "seed": 17, "candidate": CAND,
         "blocks": ["model.layers.2.self_attn.o_proj", "model.layers.2.mlp.down_proj",
                    "model.layers.21.self_attn.o_proj", "model.layers.21.mlp.down_proj"],
         "ranks": [8, 16, 32], "calib_sizes": [8, 16], "n_calib": 16, "n_heldout": 32, "T": 512, "ppl_windows": 32,
         "topk_support": 256},
        [DATA, QWEN], 1.5, needs=["B-G2.pass"], no_t4=True)
    return J


if __name__ == "__main__":
    import json
    print(json.dumps(jobs({}), indent=1))
