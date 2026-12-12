"""AKV shard list (tracks/CONTRACT.md §2). Reads nothing outside the code dir; selections arrive via `sel`."""
DATA = "qtri-asset-data"
QWEN = "qtri-asset-qwen-small"
LLAMA = "qtri-asset-llama32-3b"
CAND = "akv-v2-regsolver"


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
    # K04_Q v1 (akv-k04-q-b2) FAILED A04 (audit_K04_Q.md); single plan-§09 rescue = regularized solver (PREREG
    # addendum 2026-12-12). New immutable shard id; old results stay on disk and are excluded by candidate.
    add("akv-k04-q-b2-r1", "K04_Q", "gpu", {"model": "M1", "bits": 2, "candidate": CAND, "rescue_lams": [0.01, 0.1]},
        [DATA, QWEN], 0.5)
    m_q = int(sel.get("K04_Q.m", 16))
    lam_q = float(sel.get("K04_Q.lam", 0.0))
    add("akv-k05-q-b2", "K05_Q", "gpu", {"model": "M1", "bits": 2, "m": m_q, "lam": lam_q, "candidate": CAND}, [DATA, QWEN], 1.5, needs=["K04_Q.m", "K04_Q.lam"])
    add("akv-k06-q-mech", "K06_Q", "gpu", {"model": "M1", "bits": 2, "m": m_q, "lam": lam_q, "candidate": CAND, "part": "mech"}, [DATA, QWEN], 2.0,
        needs=["K04_Q.m", "K04_Q.lam"])
    add("akv-k06-q-shift", "K06_Q", "gpu", {"model": "M1", "bits": 2, "m": m_q, "lam": lam_q, "candidate": CAND, "part": "shift"}, [DATA, QWEN], 1.0,
        needs=["K04_Q.m", "K04_Q.lam"])
    phase2(add, "q", "K", "M1", QWEN, m_q, 1.0, lam_q)
    # L family (M2 = Llama-3.2-3B): same protocol; dispatch policy holds K03_L until K06_Q + K08 (PRIORITY_WAVE1).
    for b in (2, 3, 4):
        add(f"akv-k03-l-b{b}", "K03_L", "gpu", {"model": "M2", "bits": b}, [DATA, LLAMA], 0.8)
    add("akv-k04-l-b2", "K04_L", "gpu", {"model": "M2", "bits": 2, "candidate": CAND, "rescue_lams": [0.01, 0.1]},
        [DATA, LLAMA], 0.8)
    m_l = int(sel.get("K04_L.m", 16))
    lam_l = float(sel.get("K04_L.lam", 0.0))
    add("akv-k05-l-b2", "K05_L", "gpu", {"model": "M2", "bits": 2, "m": m_l, "lam": lam_l, "candidate": CAND}, [DATA, LLAMA], 2.5, needs=["K04_L.m", "K04_L.lam"])
    add("akv-k06-l-mech", "K06_L", "gpu", {"model": "M2", "bits": 2, "m": m_l, "lam": lam_l, "candidate": CAND, "part": "mech"}, [DATA, LLAMA], 3.0,
        needs=["K04_L.m", "K04_L.lam"])
    add("akv-k06-l-shift", "K06_L", "gpu", {"model": "M2", "bits": 2, "m": m_l, "lam": lam_l, "candidate": CAND, "part": "shift"}, [DATA, LLAMA], 1.5,
        needs=["K04_L.m", "K04_L.lam"])
    phase2(add, "l", "K", "M2", LLAMA, m_l, 1.4, lam_l)
    wave2(add, "q", "M1", QWEN, m_q, 1.0, lam_q)
    wave2(add, "l", "M2", LLAMA, m_l, 1.4, lam_l)
    return J


def wave2(add, f, model, asset, m, scale, lam=0.0):
    """Wave-2 dev-only trace nodes (readiness per job_graph.csv / PRIORITY policy is the orchestrator's job).
    K10/K11 (7B/8B scale), K12B (official baselines), K16 (long-context on scale model), K20 (packed serving) are not
    listed: their models/code are not among the offline assets (CONTRACT §5) -> BLOCKED until staged."""
    F = f.upper()
    nd = [f"K04_{F}.m", f"K04_{F}.lam"]
    base = {"model": model, "m": m, "lam": lam, "candidate": CAND}
    for b in (2, 3, 4):
        add(f"akv-k13-{f}-b{b}", f"K13_{F}", "gpu", dict(base, bits=b), [DATA, asset], round(1.0 * scale, 1), needs=nd)
    add(f"akv-k14-{f}-b2", f"K14_{F}", "gpu", dict(base, bits=2), [DATA, asset], round(2.0 * scale, 1), needs=nd)
    add(f"akv-k15-{f}-b2", f"K15_{F}", "gpu", dict(base, bits=2), [DATA, asset], round(3.0 * scale, 1))
    add(f"akv-k17-{f}-b2", f"K17_{F}", "gpu", dict(base, bits=2), [DATA, asset], round(0.8 * scale, 1), needs=nd)


def phase2(add, f, _, model, asset, m, scale, lam=0.0):
    """K07 (2 shards by context), K09R (one shard per seed), K09T (runtime). Family suffix f in {q, l}."""
    F = f.upper()
    nd = [f"K04_{F}.m", f"K04_{F}.lam"]
    base = {"model": model, "bits": 2, "m": m, "lam": lam, "candidate": CAND}
    add(f"akv-k07-{f}-2k", f"K07_{F}", "gpu", dict(base, T=2048, n_ppl=32, n_c4=16, n_ret=48,
        arms=["fp", "kivi", "separate", "coupled", "coupled_iso"]), [DATA, asset], round(2.5 * scale, 1), needs=nd)
    add(f"akv-k07-{f}-8k", f"K07_{F}", "gpu", dict(base, T=8192, n_ppl=8, n_c4=0, n_ret=24,
        arms=["fp", "kivi", "separate", "coupled"]), [DATA, asset], round(3.0 * scale, 1), needs=nd)
    for sd in (17, 29, 43):
        add(f"akv-k09r-{f}-s{sd}", f"K09R_{F}", "gpu", dict(base, seed=sd), [DATA, asset], round(1.2 * scale, 1), needs=nd)
    add(f"akv-k09t-{f}", f"K09T_{F}", "gpu", dict(base), [DATA, asset], round(1.5 * scale, 1), needs=nd)


if __name__ == "__main__":
    import json
    print(json.dumps(jobs({}), indent=1))
