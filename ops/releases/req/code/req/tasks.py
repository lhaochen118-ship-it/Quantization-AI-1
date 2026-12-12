"""Zero-shot multiple-choice dev evaluation (validation splits only; reimplementation, not lm-eval-harness).
Primary per-task metric (preregistered): acc_norm (continuation log-likelihood / character length) for ARC-E, ARC-C,
HellaSwag, PIQA; acc with partial scoring for WinoGrande. Items: first n by sha256 of the item text."""
import hashlib
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))
import lmio  # noqa: E402

FILES = {"arc_e": "allenai/ai2_arc/ARC-Easy/validation-00000-of-00001.parquet",
         "arc_c": "allenai/ai2_arc/ARC-Challenge/validation-00000-of-00001.parquet",
         "hellaswag": "Rowan/hellaswag/data/validation-00000-of-00001.parquet",
         "piqa": "baber/piqa/piqa_validation.parquet",
         "winogrande": "allenai/winogrande/winogrande_xl/validation-00000-of-00001.parquet"}
PRIMARY = {"arc_e": "acc_norm", "arc_c": "acc_norm", "hellaswag": "acc_norm", "piqa": "acc_norm", "winogrande": "acc"}


def _h(s):
    return hashlib.sha256(str(s).encode()).hexdigest()


def _hs_pre(t):
    t = t.strip().replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ")


def _items_text(name, df):
    out = []
    for _, r in df.iterrows():
        if name in ("arc_e", "arc_c"):
            labels = list(r["choices"]["label"]); texts = list(r["choices"]["text"])
            if r["answerKey"] not in labels:
                continue
            ctx = f"Question: {r['question']}\nAnswer:"
            out.append(([(ctx, " " + t) for t in texts], labels.index(r["answerKey"]), r["question"]))
        elif name == "hellaswag":
            ctx = _hs_pre(r["activity_label"] + ": " + r["ctx_a"] + " " + str(r["ctx_b"]).capitalize())
            out.append(([(ctx, " " + _hs_pre(e)) for e in r["endings"]], int(r["label"]), ctx))
        elif name == "piqa":
            ctx = f"Question: {r['goal']}\nAnswer:"
            out.append(([(ctx, " " + r["sol1"]), (ctx, " " + r["sol2"])], int(r["label"]), r["goal"]))
        elif name == "winogrande":
            s = r["sentence"]; i = s.index("_")
            cont = " " + s[i + 1:].strip()
            out.append(([(s[:i] + r["option1"], cont), (s[:i] + r["option2"], cont)], int(r["answer"]) - 1, s))
    return out


def load_tasks(tok, n_items=500, smoke=False, vocab=512, seed=0):
    """{task: [ {pairs: [(ctx_ids, cont_ids)], label, chars: [len(cont)]} ]}; absent assets are skipped."""
    res = {}
    if smoke:
        g = np.random.default_rng(seed)
        for t in ("arc_e", "piqa"):
            res[t] = [{"pairs": [(g.integers(3, vocab - 1, 12).tolist(), g.integers(3, vocab - 1, 4).tolist()) for _ in range(4)],
                       "label": int(g.integers(0, 4)), "chars": [4] * 4} for _ in range(6)]
        return res
    import pandas as pd
    for t, rel in FILES.items():
        p = lmio.find_data(rel)
        if p is None:
            continue
        items = _items_text(t, pd.read_parquet(p))
        items.sort(key=lambda x: _h(x[2]))
        items = items[:n_items]
        enc = []
        for pairs, lab, _ in items:
            enc.append({"pairs": [(tok(c, add_special_tokens=False)["input_ids"], tok(x, add_special_tokens=False)["input_ids"]) for c, x in pairs],
                        "label": lab, "chars": [len(x) for _, x in pairs]})
        res[t] = enc
    return res


@torch.no_grad()
def score(ctx, items, mode, bs=32, max_len=512):
    """Returns (acc [n], acc_norm [n]) per item. Right padding needs no mask for a causal LM (pads come after)."""
    from .moe import _base
    model = ctx.model
    head = model.get_output_embeddings()
    ctx.mode = mode
    seqs = []
    for ii, it in enumerate(items):
        for ci, (c, x) in enumerate(it["pairs"]):
            full = (c + x)[-max_len:]
            nc = len(full) - len(x)
            seqs.append((ii, ci, full, nc))
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][2]))
    ll = {}
    for s in range(0, len(order), bs):
        batch = [seqs[i] for i in order[s:s + bs]]
        L = max(len(b[2]) for b in batch)
        ids = torch.zeros(len(batch), L, dtype=torch.long)
        for j, b in enumerate(batch):
            ids[j, :len(b[2])] = torch.tensor(b[2])
        o = _base(model)(input_ids=ids.to(ctx.device), use_cache=False)
        hid = o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0]
        for j, (ii, ci, full, nc) in enumerate(batch):
            pos = torch.arange(nc - 1, len(full) - 1, device=hid.device)
            lp = torch.log_softmax(head(hid[j, pos]).float(), -1)
            tgt = torch.tensor(full[nc:], device=hid.device)
            ll[(ii, ci)] = float(lp.gather(1, tgt[:, None]).sum())
    acc, accn = [], []
    for ii, it in enumerate(items):
        v = np.array([ll[(ii, ci)] for ci in range(len(it["pairs"]))])
        acc.append(float(v.argmax() == it["label"]))
        accn.append(float((v / np.maximum(np.array(it["chars"]), 1)).argmax() == it["label"]))
    return np.array(acc), np.array(accn)
