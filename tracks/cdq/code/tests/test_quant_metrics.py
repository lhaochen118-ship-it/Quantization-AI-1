import numpy as np
import pandas as pd
import torch
from cdq import quant, pack, metrics


def test_gptq_beats_rtn_on_output_error():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(512, 64, generator=g) * torch.linspace(0.1, 3, 64)
    W = torch.randn(32, 64, generator=g)
    H = X.t() @ X
    r = quant.rtn_tensor(W, 3, 32)
    q = quant.gptq_tensor(W, H, 3, 32)
    err = lambda qt: ((X @ (quant.dequant(qt.q, qt.s, qt.z, 32, torch.float32) - W).t()) ** 2).mean()
    assert err(q) < err(r)
    assert int(q.q.max()) <= 7 and int(q.z.max()) <= 7


def test_bytes_formula():
    assert pack.tensor_payload_bytes(8, 256, 3, 128) == (8 * 256 * 3 + 7) // 8 + 2 * 16 + (16 * 3 + 7) // 8


def _df(n=200, seed=0, noise=0.3, corr=0.0):
    r = np.random.default_rng(seed)
    w = [f"w{i // 2}" for i in range(n)]
    mt_m, mt_p = -r.uniform(1, 3, n), r.uniform(1, 3, n)
    em = r.normal(0, noise, n)
    ep = corr * em + np.sqrt(1 - corr ** 2) * r.normal(0, noise, n)
    df = pd.DataFrame({"edge_id": [f"e{i}" for i in range(n)], "world_id": w, "family": "F1", "edit_type": "relevant",
                       "split": "dev", "template_id": "t", "label_minus": "B", "label_plus": "A",
                       "mt_minus": mt_m, "mt_plus": mt_p, "mq_minus": mt_m + em, "mq_plus": mt_p + ep})
    return metrics.add_derived(df)


def test_metrics_and_bootstrap():
    a, b = _df(corr=0.9), _df(corr=-0.9)
    sa, sb = metrics.summarize(a), metrics.summarize(b)
    assert sa["R_cov_primary"] < sb["R_cov_primary"] and sa["DNR_primary"] < sb["DNR_primary"]
    r = metrics.paired_bootstrap(a, b, "DNR", n_boot=500)
    assert r["hi"] < 0
    z = metrics.paired_bootstrap(a, a, "DNR", n_boot=200)
    assert z["est"] == 0 and z["lo"] == 0 and z["hi"] == 0
    adj = metrics.holm({"x": 0.01, "y": 0.04})
    assert adj["x"] == 0.02 and adj["y"] == 0.04
    fp = metrics.flip_predictor(a)
    assert 0 <= fp["pred_retention"] <= 1
