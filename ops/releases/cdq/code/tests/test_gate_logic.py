"""Synthetic gate-logic tests: E05 selection is written to selections.json only on PASS; E01 failure detection."""
import os
import json
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _edges(n, noise, seed):
    r = np.random.default_rng(seed)
    mt_m, mt_p = -r.uniform(1, 3, n), r.uniform(1, 3, n)
    return pd.DataFrame({"edge_id": [f"e{i}" for i in range(n)], "world_id": [f"w{i // 3}" for i in range(n)], "family": "F1",
                         "edit_type": "relevant", "split": "dev", "template_id": "t", "label_minus": "B", "label_plus": "A",
                         "mt_minus": mt_m, "mt_plus": mt_p, "mq_minus": mt_m + r.normal(0, noise, n), "mq_plus": mt_p + r.normal(0, noise, n)})


def _shard(root, jid, arm, lam, noise, kl):
    d = root / jid / "out"
    d.mkdir(parents=True)
    sys.path.insert(0, CODE)
    from cdq import metrics
    df = metrics.add_derived(_edges(600, noise, 1))
    df.to_parquet(d / f"edges_{arm}_dev.parquet")
    s = metrics.summarize(df)
    rec = {"arm": arm, "spec": {"lamD": lam}, "info": {"init_codes_sha": "x", "legal": True, "pack_roundtrip_ok": True},
           "dev": s, "text_dev": {"kl": kl, "ppl": 10.0}}
    (d / "arms.jsonl").write_text(json.dumps(rec) + "\n")
    (d / "meta.json").write_text(json.dumps({"status": "DONE", "job_id": jid}))


def test_e05_selection(tmp_path):
    res = tmp_path / "res"
    _shard(res, "cdq-e05v2-pw", "pointwise", 0.0, 0.8, 0.10)
    _shard(res, "cdq-e05v2-ld1", "cdq_ld1", 1.0, 0.7, 0.10)
    _shard(res, "cdq-e05v2-ld3", "cdq_ld3", 3.0, 0.4, 0.101)
    _shard(res, "cdq-e05v2-ld10", "cdq_ld10", 10.0, 0.4, 0.2)  # violates KL non-inferiority
    tr = tmp_path / "track"
    (tr / "state").mkdir(parents=True)
    shutil.copy(os.path.join(os.path.dirname(CODE), "state", "PREREG.md"), tr / "state" / "PREREG.md")
    r = subprocess.run([sys.executable, os.path.join(CODE, "gates.py"), "E05", str(res)], capture_output=True, text=True,
                       env=dict(os.environ, QTRI_TRACK_ROOT=str(tr)))
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["status"] == "PASS", out
    assert out["selections"] == {"E05.lambda_D": 3.0, "E05.objective": "v13"}
    assert json.load(open(tr / "state" / "selections.json"))["E05.lambda_D"] == 3.0
    assert out["evidence"]["metric_summary"]["cdq_ld10"]["viable"] is False
