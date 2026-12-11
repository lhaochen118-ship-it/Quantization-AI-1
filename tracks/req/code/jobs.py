"""REQ shard list (CONTRACT section 2). Reads nothing outside this code dir; locked selections arrive via `sel`."""

ASSETS = {"O": ["qtri-asset-data", "qtri-asset-olmoe"],
          "Q": ["qtri-asset-data", "qtri-asset-qmoe-p0", "qtri-asset-qmoe-p1"]}
SEEDS = (17, 29, 43)
# planning estimates (hours) before profiling; Q (14.3B, 24 MoE layers) scaled x1.5. Replace with measured R02 times.
EST = {"R02": 0.6, "R03": 1.2, "R04": 0.2, "R05": 2.5, "R06": 3.5}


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
    return J


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(jobs(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}), indent=1))
