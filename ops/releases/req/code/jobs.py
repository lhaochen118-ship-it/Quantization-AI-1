"""REQ shard list (CONTRACT section 2). Reads nothing outside this code dir; locked selections arrive via `sel`."""

ASSETS = {"O": ["qtri-asset-data", "qtri-asset-olmoe"],
          "Q": ["qtri-asset-data", "qtri-asset-qmoe-p0", "qtri-asset-qmoe-p1"]}
SEEDS = (17, 29, 43)
# planning estimates (hours) before profiling; Q (14.3B, 24 MoE layers) scaled x1.5. Replace with measured R02 times.
EST = {"R02": 0.6, "R03": 1.2, "R04": 0.2, "R05": 2.5, "R06": 3.5, "R07": 1.5, "R08": 2.5, "R09": 0.5, "R14": 0.5}


def _fam(sel, f, est):
    s = 1.0 if f == "O" else 1.5
    return round(est * s, 2)


def jobs(sel):
    sel = sel or {}
    J = [{"id": "req-r01", "node": "R01", "kind": "local", "cfg": {"node": "R01"}, "assets": [], "est_h": 0.05}]
    for f in ("O", "Q"):
        fl = f.lower()
        q = sel.get(f"R02_{f}.quant", "gptq")
        J.append({"id": f"req-r02-{fl}", "node": f"R02_{f}", "kind": "gpu", "cfg": {"node": f"R02_{f}", "seed": 17},
                  "assets": ASSETS[f], "est_h": _fam(sel, f, EST["R02"])})
        for s in SEEDS:
            jid = f"req-r03-{fl}-s{s}"
            J.append({"id": jid, "node": f"R03_{f}", "kind": "gpu", "cfg": {"node": f"R03_{f}", "seed": s, "quant": q},
                      "assets": ASSETS[f], "est_h": _fam(sel, f, EST["R03"]), "needs": [f"R02_{f}.quant"]})
            J.append({"id": f"req-r04-{fl}-s{s}", "node": f"R04_{f}", "kind": "cpu",
                      "cfg": {"node": f"R04_{f}", "seed": s, "inputs_from": [jid]}, "assets": [],
                      "est_h": EST["R04"], "inputs_from": [jid]})
        J.append({"id": f"req-r05-{fl}", "node": f"R05_{f}", "kind": "gpu", "cfg": {"node": f"R05_{f}", "seed": 17, "quant": q},
                  "assets": ASSETS[f], "est_h": _fam(sel, f, EST["R05"]), "needs": [f"R02_{f}.quant"]})
        J.append({"id": f"req-r06-{fl}", "node": f"R06_{f}", "kind": "gpu",
                  "cfg": {"node": f"R06_{f}", "seed": 17, "quant": q, "arm_cfg": sel.get(f"R05_{f}.arm_cfg", {})},
                  "assets": ASSETS[f], "est_h": _fam(sel, f, EST["R06"]), "needs": [f"R02_{f}.quant", f"R05_{f}.arm_cfg"]})
        r06 = f"req-r06-{fl}"
        for node, est in (("R07", EST["R07"]), ("R09", EST["R09"])):
            J.append({"id": f"req-{node.lower()}-{fl}", "node": f"{node}_{f}", "kind": "gpu",
                      "cfg": {"node": f"{node}_{f}", "seed": 17, "quant": q, "inputs_from": [r06]},
                      "assets": ASSETS[f], "est_h": _fam(sel, f, est), "needs": [f"R02_{f}.quant"], "inputs_from": [r06]})
        for s in SEEDS:
            J.append({"id": f"req-r08-{fl}-s{s}", "node": f"R08_{f}", "kind": "gpu",
                      "cfg": {"node": f"R08_{f}", "seed": s, "quant": q, "arm_cfg": sel.get(f"R05_{f}.arm_cfg", {}),
                              "best_baseline": sel.get(f"R06_{f}.best_baseline")},
                      "assets": ASSETS[f], "est_h": _fam(sel, f, EST["R08"]),
                      "needs": [f"R02_{f}.quant", f"R05_{f}.arm_cfg", f"R06_{f}.best_baseline"]})
            src = f"req-r03-{fl}-s{s}"  # noqa: F841
            J.append({"id": f"req-r14-{fl}-s{s}", "node": f"R14_{f}", "kind": "cpu",
                      "cfg": {"node": f"R14_{f}", "seed": s, "inputs_from": [src]}, "assets": [],
                      "est_h": EST["R14"], "inputs_from": [src]})
        # Wave-2 prep (dispatch only when the DAG releases them)
        for b in (2, 4):
            J.append({"id": f"req-r13-{fl}-w{b}", "node": f"R13_{f}", "kind": "gpu",
                      "cfg": {"node": f"R13_{f}", "seed": 17, "quant": q, "bits": b, "arm_cfg": sel.get(f"R05_{f}.arm_cfg", {}),
                              "best_baseline": sel.get(f"R06_{f}.best_baseline")},
                      "assets": ASSETS[f], "est_h": _fam(sel, f, EST["R08"]),
                      "needs": [f"R02_{f}.quant", f"R05_{f}.arm_cfg", f"R06_{f}.best_baseline"]})
        for n in (2048, 32768):
            J.append({"id": f"req-r15-{fl}-n{n}", "node": f"R15_{f}", "kind": "gpu",
                      "cfg": {"node": f"R15_{f}", "seed": 17, "quant": q, "n_train": n, "arm_cfg": sel.get(f"R05_{f}.arm_cfg", {})},
                      "assets": ASSETS[f], "est_h": _fam(sel, f, 1.0 if n < 8192 else 2.0),
                      "needs": [f"R02_{f}.quant", f"R05_{f}.arm_cfg"]})
    return J


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(jobs(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}), indent=1))
