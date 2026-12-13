"""A0-01 (gate A-G0): AKV evidence reconciliation, code-path audit hashes, fresh-data firewall check. CPU, local.
Reads tracks/akv (read-only) and HANDOFF_STATUS.md; writes only under the given out dir."""
import glob
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def repo_root():
    return os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))


def old_evidence_manifest(root):
    files = []
    for pat in ("tracks/akv/results/**/*", "tracks/akv/results_superseded/**/*", "tracks/akv/state/**/*",
                "tracks/akv/REPORT_NEGATIVE.md", "tracks/akv/code/akv/*.py", "tracks/akv/code/*.py",
                "tracks/akv/code/tests/*.py"):
        files += [p for p in glob.glob(os.path.join(root, pat), recursive=True) if os.path.isfile(p)]
    files = sorted(set(files))
    return {os.path.relpath(p, root): sha(p) for p in files if "__pycache__" not in p}


def old_doc_ids(root):
    ids, src = set(), {}
    for p in sorted(glob.glob(os.path.join(root, "tracks/akv/results*/*/out/docs.json"))):
        for x in json.load(open(p)):
            ids.add(x["id"])
            src.setdefault(os.path.relpath(p, root), []).append(x["id"])
    for p in sorted(glob.glob(os.path.join(root, "tracks/akv/results*/*/out/static_calib*.json"))):
        f = json.load(open(p)).get("fit_docs", [])
        ids.update(f)
        src[os.path.relpath(p, root)] = f
    return ids, src


def canonical(root):
    ev = {}
    for p in sorted(glob.glob(os.path.join(root, "tracks/akv/state/evidence/*.json"))):
        d = json.load(open(p))
        ci = d.get("confidence_intervals", {})
        ev[os.path.basename(p)[:-5]] = {"status": d.get("status"), "candidate": d.get("candidate_version"),
                                        "reason": str(d.get("decision_reason"))[:300],
                                        "ci_keys": sorted(ci)[:12] if isinstance(ci, dict) else None,
                                        "sha256": sha(p)}
    k5 = {}
    for fam in ("K05_Q", "K05_L"):
        d = json.load(open(os.path.join(root, f"tracks/akv/state/evidence/{fam}.json")))
        k5[fam] = {k: d["confidence_intervals"].get(k) for k in ("coupled_vs_rtn", "coupled_vs_separate",
                                                                   "coupled_vs_static_calib", "coupled_vs_shuffled")}
        k5[fam]["metric_summary"] = d.get("metric_summary")
    nodes = json.load(open(os.path.join(root, "ops/state/nodes.json")))
    akv_nodes = {k: v.get("status") for k, v in nodes.get("AKV", {}).items()} if isinstance(nodes.get("AKV"), dict) else {}
    return ev, k5, akv_nodes


def run(out):
    root = repo_root()
    os.makedirs(out, exist_ok=True)
    man = old_evidence_manifest(root)
    json.dump(man, open(os.path.join(out, "old_akv_evidence_sha256.json"), "w"), indent=0, sort_keys=True)
    ids, src = old_doc_ids(root)
    fr = json.load(open(os.path.join(HERE, "frozen_splits.json")))
    new = [x["id"] for v in fr["splits"].values() for x in v]
    fire = {"old_doc_ids_n": len(ids), "old_doc_ids_match_frozen": sorted(ids) == sorted(fr["old_akv_doc_ids"]),
            "new_ids_n": len(new), "new_unique": len(set(new)) == len(new), "overlap_with_old": len(set(new) & ids),
            "split_sizes": {k: len(v) for k, v in fr["splits"].items()},
            "pairwise_split_overlap": {f"{a}-{b}": len({x['id'] for x in fr['splits'][a]} & {x['id'] for x in fr['splits'][b]})
                                       for a, b in (("fit", "val"), ("fit", "heldout"), ("val", "heldout"))},
            "source": fr["source"], "source_sha256_gz": fr["source_sha256_gz"], "akv_sources_never_used":
            ["allenai/c4 en/c4-train.00000 (AKV fit/dev)", "allenai/c4 en/c4-validation.00001 (AKV mech)"],
            "old_id_sources": {k: len(v) for k, v in src.items()}}
    json.dump(fire, open(os.path.join(out, "firewall.json"), "w"), indent=1)
    ev, k5, akv_nodes = canonical(root)
    json.dump({"evidence": ev, "k05": k5, "ops_nodes_AKV": akv_nodes}, open(os.path.join(out, "canonical_evidence.json"), "w"),
              indent=1, default=str)
    prov = {}
    pairs = [("tracks/akv/code/akv/quant.py", "quant.py"), ("tracks/akv/code/akv/attn.py", "attn.py"),
             ("tracks/akv/code/akv/stats.py", "stats.py"), ("ops/shared/bs_fallback.py", "bs_fallback.py")]
    for a, b in pairs:
        prov[b] = {"source": a, "source_sha256": sha(os.path.join(root, a)), "copy_sha256": sha(os.path.join(HERE, b))}
        prov[b]["byte_identical"] = prov[b]["source_sha256"] == prov[b]["copy_sha256"]
    for a in ("tracks/akv/code/akv/stream.py", "tracks/akv/code/akv/solver.py", "tracks/akv/code/akv/model_io.py",
              "tracks/akv/code/akv/data.py", "tracks/akv/code/akv/nodes.py"):
        prov["adapted_from:" + a] = {"source_sha256": sha(os.path.join(root, a))}
    json.dump(prov, open(os.path.join(out, "code_provenance.json"), "w"), indent=1)
    ok = (fire["overlap_with_old"] == 0 and fire["new_unique"] and fire["old_doc_ids_match_frozen"]
          and all(v == 0 for v in fire["pairwise_split_overlap"].values())
          and all(p["byte_identical"] for k, p in prov.items() if "copy_sha256" in p)
          and ev.get("K05_Q", {}).get("status") == "FAIL" and ev.get("K05_L", {}).get("status") == "FAIL")
    return {"firewall": fire, "k05_status": {k: ev[k]["status"] for k in ("K05_Q", "K05_L")}, "auto_checks_pass": ok,
            "n_old_files_hashed": len(man)}


if __name__ == "__main__":
    import sys
    print(json.dumps(run(sys.argv[1]), indent=1))
