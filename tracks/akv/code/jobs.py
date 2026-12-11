"""AKV shard list (tracks/CONTRACT.md §2). Reads nothing outside the code dir; selections arrive via `sel`."""
DATA = "qtri-asset-data"
QWEN = "qtri-asset-qwen-small"
LLAMA = "qtri-asset-llama32-3b"


def jobs(sel=None):
    sel = sel or {}
    J = []

    def add(id_, node, kind, cfg, assets, est_h, needs=None):
        j = {"id": id_, "node": node, "kind": kind, "cfg": dict(cfg, node=node, job_id=id_), "assets": assets, "est_h": est_h}
        if needs:
            j["needs"] = needs
        J.append(j)

    add("akv-k01", "K01", "local", {}, [], 0.05)
    add("akv-k02-m0", "K02", "gpu", {"model": "M0"}, [DATA, QWEN], 0.6)
    for b in (2, 3, 4):  # Q family (M1 = Qwen2.5-1.5B)
        add(f"akv-k03-q-b{b}", "K03_Q", "gpu", {"model": "M1", "bits": b}, [DATA, QWEN], 0.5)
    add("akv-k04-q-b2", "K04_Q", "gpu", {"model": "M1", "bits": 2}, [DATA, QWEN], 1.5)
    m_q = int(sel.get("K04_Q.m", 16))
    add("akv-k05-q-b2", "K05_Q", "gpu", {"model": "M1", "bits": 2, "m": m_q}, [DATA, QWEN], 1.5, needs=["K04_Q.m"])
    add("akv-k06-q-mech", "K06_Q", "gpu", {"model": "M1", "bits": 2, "m": m_q, "part": "mech"}, [DATA, QWEN], 2.0,
        needs=["K04_Q.m"])
    add("akv-k06-q-shift", "K06_Q", "gpu", {"model": "M1", "bits": 2, "m": m_q, "part": "shift"}, [DATA, QWEN], 1.0,
        needs=["K04_Q.m"])
    # L family (M2 = Llama-3.2-3B): same protocol; dispatch policy holds K03_L until K06_Q + K08 (PRIORITY_WAVE1).
    for b in (2, 3, 4):
        add(f"akv-k03-l-b{b}", "K03_L", "gpu", {"model": "M2", "bits": b}, [DATA, LLAMA], 0.8)
    add("akv-k04-l-b2", "K04_L", "gpu", {"model": "M2", "bits": 2}, [DATA, LLAMA], 2.5)
    m_l = int(sel.get("K04_L.m", 16))
    add("akv-k05-l-b2", "K05_L", "gpu", {"model": "M2", "bits": 2, "m": m_l}, [DATA, LLAMA], 2.5, needs=["K04_L.m"])
    add("akv-k06-l-mech", "K06_L", "gpu", {"model": "M2", "bits": 2, "m": m_l, "part": "mech"}, [DATA, LLAMA], 3.0,
        needs=["K04_L.m"])
    add("akv-k06-l-shift", "K06_L", "gpu", {"model": "M2", "bits": 2, "m": m_l, "part": "shift"}, [DATA, LLAMA], 1.5,
        needs=["K04_L.m"])
    return J


if __name__ == "__main__":
    import json
    print(json.dumps(jobs({}), indent=1))
