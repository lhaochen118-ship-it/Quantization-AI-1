"""W0-01 Z00 — Archive Integrity & Source Inventory (gate G0). No source edits."""
import csv, json, os, stat, subprocess, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from qv02.evidence import ROOT, sha256_file, run_dir, write_manifest, write_gate

ZIPS = ["Quantization_Triple_Research_Handoff_V3.1_CriticalFirst.zip",
        "Quantization_AI_Agent_Execution_Plan_V0.2_Package.zip"]
PRIMARY = ZIPS[0]  # V0.2 TC-Z00 targets the V3.1 handoff archive


def git(*a):
    return subprocess.check_output(["git", "-C", ROOT, *a], text=True).strip()


def main():
    d = run_dir("Z00")
    write_manifest(d, "Z00", [], {"zips": ZIPS, "primary": PRIMARY})
    crit, measured = [], {}
    # TC-Z00-01 repository identity
    ident = {"url": git("remote", "get-url", "origin"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
             "commit": git("rev-parse", "HEAD"), "tree": git("ls-tree", "-r", "-l", "HEAD").splitlines(),
             "zip_blobs": {z: git("rev-parse", f"HEAD:{z}") for z in ZIPS}}
    remote_ok = True
    try:
        rc = subprocess.run(["git", "-C", ROOT, "ls-remote", "origin"], capture_output=True, text=True, timeout=60)
        ident["remote_heads"] = rc.stdout.splitlines()
        remote_ok = any(ident["commit"] in l for l in ident["remote_heads"]) or rc.returncode == 0
    except Exception as e:
        ident["remote_err"] = repr(e); remote_ok = False
    crit.append({"id": "TC-Z00-01", "desc": "repo identity pinned (url, branch, commit, tree, blob SHA, size)",
                 "passed": bool(ident["commit"]) and all(ident["zip_blobs"].values()) and remote_ok})
    # TC-Z00-02 archive integrity
    archives, ok2 = {}, True
    for z in ZIPS:
        p = os.path.join(ROOT, z)
        with zipfile.ZipFile(p) as zf:
            bad = zf.testzip()
            ents = [{"name": i.filename, "size": i.file_size, "crc": f"{i.CRC:08x}", "date": list(i.date_time)} for i in zf.infolist()]
        archives[z] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p), "crc_error": bad, "entries": ents}
        ok2 &= bad is None
    crit.append({"id": "TC-Z00-02", "desc": "zip CRC test passes; sha256 + size recorded", "passed": ok2})
    # TC-Z00-03 immutable extraction
    snap = os.path.join(d, "extracted_snapshot")
    inv, nested, ok3 = [], [], True
    for z in ZIPS:
        tgt = os.path.join(snap, os.path.splitext(z)[0])
        if os.path.exists(tgt):
            ok3 = False  # no overwrite allowed
            continue
        with zipfile.ZipFile(os.path.join(ROOT, z)) as zf:
            zf.extractall(tgt)
        for r, _, fs in os.walk(tgt):
            for f in fs:
                fp = os.path.join(r, f)
                rel = os.path.relpath(fp, snap)
                h = sha256_file(fp)
                inv.append({"archive": z, "path": rel, "bytes": os.path.getsize(fp), "sha256": h})
                if f.lower().endswith((".zip", ".tar", ".gz", ".tgz", ".7z")):
                    nested.append(rel)
                os.chmod(fp, stat.S_IRUSR | stat.S_IRGRP)
    # cross-check V3.1 internal manifest
    man_p = os.path.join(snap, os.path.splitext(PRIMARY)[0], "MANIFEST_SHA256.txt")
    mism, listed = [], set()
    for line in open(man_p):
        parts = line.split()
        if len(parts) >= 2:
            h, n = parts[0], parts[-1].lstrip("*")
            listed.add(n)
            fp = os.path.join(snap, os.path.splitext(PRIMARY)[0], n)
            if not os.path.exists(fp) or sha256_file(fp) != h:
                mism.append(n)
    in_zip = {r["path"].split("/", 1)[1] for r in inv if r["archive"] == PRIMARY}
    unlisted = sorted(in_zip - listed - {"MANIFEST_SHA256.txt"})
    measured["internal_manifest"] = {"listed": len(listed), "mismatch": mism, "unlisted_in_zip": unlisted}
    crit.append({"id": "TC-Z00-03", "desc": "fresh extraction, every file hashed, nested archives listed, internal manifest matches",
                 "passed": ok3 and not mism and len(inv) > 0})
    with open(os.path.join(d, "source_inventory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["archive", "path", "bytes", "sha256"]); w.writeheader(); w.writerows(inv)
    # TC-Z00-04 handoff completeness
    names = [r["path"] for r in inv]
    want = {
        "README": ["README.md", "README_V0.2.md"], "continuation_prompt": ["PROMPT_TIEP_TUC.md", "PROMPT_KHOI_TAO_BA_AGENT.md"],
        "orchestration": ["ORCHESTRATION.md", "AGENT_EXECUTION_INSTRUCTIONS_V0.2.md"],
        "dag": ["job_graph.csv", "job_graph_all.csv", "RESEARCH_JOB_MATRIX_V0.2.csv"],
        "handoff_report": ["HANDOFF", "handoff_report"], "findings": ["FINDINGS", "findings"],
        "decisions": ["DECISION", "decisions"], "research_state": ["RESEARCH_STATE.md"],
        "next_actions": ["NEXT_ACTIONS.md"], "gate_evidence_ledger": ["gate_evidence_ledger", "ledger"],
        "logs": ["_log.txt", ".log"], "raw_outputs": ["toy_results.json", "raw_results"],
        "run_manifests": ["run_manifest"],
    }
    found = {k: sorted(n for n in names if any(p in os.path.basename(n) for p in pats)) for k, pats in want.items()}
    missing = [k for k, v in found.items() if not v]
    with open(os.path.join(d, "missing_artifacts.md"), "w") as f:
        f.write("# Missing artifacts (TC-Z00-04)\n\nSearched both archives for each handoff artifact class.\n\n")
        for k in want:
            f.write(f"- **{k}**: " + (", ".join(found[k]) if found[k] else "MISSING") + "\n")
        f.write("\nInterpretation: the V3.1 archive is a *plan* handoff (state_template.json is all PENDING). "
                "No GPU run manifests, gate evidence ledger, RESEARCH_STATE.md or NEXT_ACTIONS.md exist, i.e. no "
                "LLM-level experiment evidence was handed off. Only CPU toy results (toy_results.json) and scheduler "
                "unit-test logs are present. V0.2 Z02 mentions V3/V9/V17 historical records: these are NOT in the "
                "repository or either archive.\n")
    crit.append({"id": "TC-Z00-04", "desc": "handoff completeness audited; missing files explicitly listed",
                 "passed": os.path.exists(os.path.join(d, "missing_artifacts.md"))})
    json.dump({"repository": ident, "archives": archives, "nested_archives": nested, **measured},
              open(os.path.join(d, "archive_manifest.json"), "w"), indent=1)
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    g = write_gate(d, "Z00", "G0 — archive integrity", status, crit,
                   {"files_inventoried": len(inv), "missing_classes": missing, **measured},
                   "ZIP CRC + sha256 + immutable extraction + internal manifest check. Missing handoff classes are "
                   "listed, not a gate failure (V0.2: 'missing artifacts are listed').",
                   ["archive_manifest.json", "source_inventory.csv", "missing_artifacts.md"])
    with open(os.path.join(d, "Z00_GATE.md"), "w") as f:
        f.write(f"# Z00 gate G0 — {status}\n\n")
        for c in crit:
            f.write(f"- {c['id']}: {'PASS' if c['passed'] else 'FAIL'} — {c['desc']}\n")
        f.write(f"\nFiles inventoried: {len(inv)}; nested archives: {nested or 'none'}; internal manifest mismatches: {mism or 'none'}; "
                f"unlisted files in V3.1 zip: {unlisted or 'none'}.\nMissing handoff classes: {missing}.\n")
    print(status, json.dumps(crit, indent=0)); print(d)


if __name__ == "__main__":
    main()
