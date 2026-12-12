"""B00 adversarial vectors as NF4 quantizer inputs (shared by CPU comparison, CPU tests and GPU tests).

Loads the pinned B00 run's adversarial_vectors.npz (sha256 checked against B00's gate_evidence.json) or, if
absent (e.g. on a GPU box without runs/), regenerates the vectors with jobs/B00/vectors.py (deterministic).
"""
import hashlib, json, os, sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
B00_RUN = os.path.join(ROOT, "runs", "B00", "20261212T144608Z")
# float-valued inputs of the B00 sets (values only; B00's expected codes are for affine/int grids, not NF4)
KEYS = ["R__x_fp64", "CB__x_fp32", "CB__codebook_fp16", "CL__x_fp32", "PO__x_fp32", "XS__x_fp32", "SR__x_fp32",
        "SC__value_fp32", "SCC__groups_fp32", "DQ__s_fp16"]


def load_b00():
    npz = os.path.join(B00_RUN, "adversarial_vectors.npz")
    if os.path.isfile(npz):
        h = hashlib.sha256(open(npz, "rb").read()).hexdigest()
        ge = json.load(open(os.path.join(B00_RUN, "gate_evidence.json")))
        assert ge["artifact_sha256"]["adversarial_vectors.npz"] == h, "B00 vectors hash mismatch"
        return dict(np.load(npz, allow_pickle=False)), {"source": os.path.relpath(npz, ROOT), "sha256": h}
    sys.path.insert(0, os.path.join(ROOT, "jobs", "B00"))
    import vectors as V  # noqa: E402
    A, _ = V.generate()
    return A, {"source": "regenerated jobs/B00/vectors.py", "sha256": None}


def b00_values(dtype=torch.float32):
    """All B00 float inputs, flattened in KEYS order, cast to dtype (fp64 R inputs round to dtype)."""
    A, _ = load_b00()
    parts = [torch.from_numpy(np.asarray(A[k], dtype=np.float64).reshape(-1)) for k in KEYS if k in A]
    return torch.cat(parts).to(torch.float32).to(dtype)
