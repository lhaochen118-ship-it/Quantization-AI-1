"""E09 generic dev evaluation (never final test; never used for selection):
- WikiText-2 raw VALIDATION perplexity: docs joined with "\\n\\n", tokenized once, non-overlapping windows of
  `ppl_len` tokens (no BOS added), mean NLL over all predicted tokens.
- Small dev multiple-choice tasks, zero-shot log-likelihood, raw text (no chat template), fixed preregistered scoring:
  ARC-Easy/ARC-Challenge validation ("Question: q\\nAnswer:" + " choice"), HellaSwag validation (ctx + " ending"),
  PIQA validation ("Question: goal\\nAnswer:" + " sol"), score = mean log-prob per continuation token (length
  normalized); WinoGrande validation partial scoring: context = sentence up to '_' with the option substituted,
  continuation = rest of the sentence (sum log-prob, identical continuation across options).
  Fixed subsample of up to `n_items` items per task by SHA-256 rank of the item text (independent of seed / arm).
Per-item correctness is written to tasks_<arm>.parquet for paired bootstrap CIs in gates.py."""
import os
import math
import numpy as np
import pandas as pd
import torch

from .common import lmio, sha16, write_json

TASK_FILES = {
    "arc_easy": "allenai/ai2_arc/ARC-Easy/validation-00000-of-00001.parquet",
    "arc_challenge": "allenai/ai2_arc/ARC-Challenge/validation-00000-of-00001.parquet",
    "hellaswag": "Rowan/hellaswag/data/validation-00000-of-00001.parquet",
    "piqa": "baber/piqa/piqa_validation.parquet",
    "winogrande": "allenai/winogrande/winogrande_xl/validation-00000-of-00001.parquet",
}
WIKI = "Salesforce/wikitext/wikitext-2-raw-v1/validation-00000-of-00001.parquet"


def _hs_clean(t):
    import re
    t = t.replace(" [title]", ". ")
    t = re.sub(r"\[.*?\]", "", t)
    return t.replace("  ", " ").strip()


def items_from_df(task, df):
    """-> list of dict(id, ctxs: [str]*k, conts: [str]*k, label: int, norm: bool)."""
    out = []
    for i, r in df.iterrows():
        if task.startswith("arc"):
            ch = r["choices"]
            texts, labels = list(ch["text"]), list(ch["label"])
            if r["answerKey"] not in labels:
                continue
            ctx = f"Question: {r['question']}\nAnswer:"
            out.append(dict(id=str(r.get("id", i)), ctxs=[ctx] * len(texts), conts=[" " + x for x in texts],
                            label=labels.index(r["answerKey"]), norm=True))
        elif task == "hellaswag":
            ctx = _hs_clean(r["activity_label"] + ": " + r["ctx_a"] + " " + str(r["ctx_b"]).capitalize()) \
                if "ctx_a" in r else _hs_clean(r["ctx"])
            ends = [_hs_clean(e) for e in r["endings"]]
            out.append(dict(id=str(r.get("ind", i)), ctxs=[ctx] * len(ends), conts=[" " + e for e in ends],
                            label=int(r["label"]), norm=True))
        elif task == "piqa":
            ctx = f"Question: {r['goal']}\nAnswer:"
            out.append(dict(id=str(i), ctxs=[ctx, ctx], conts=[" " + r["sol1"], " " + r["sol2"]], label=int(r["label"]), norm=True))
        elif task == "winogrande":
            s = r["sentence"]
            k = s.index("_")
            cont = " " + s[k + 1:].strip()
            out.append(dict(id=str(i), ctxs=[s[:k] + r["option1"], s[:k] + r["option2"]], conts=[cont, cont],
                            label=int(r["answer"]) - 1, norm=False))
    return out


def _smoke_items(task, rng, n=12):
    out = []
    for i in range(n):
        a, b = int(rng.integers(1, 50)), int(rng.integers(1, 50))
        ctx = f"Question: is {a} larger than {b}?\nAnswer:"
        out.append(dict(id=f"{task}{i}", ctxs=[ctx, ctx], conts=[" yes", " no"], label=0 if a > b else 1, norm=task != "winogrande"))
    return out


def load(c):
    cfg, tok = c.cfg, c.tok
    n_items = int(cfg.get("n_task_items", 500 if not cfg.get("smoke") else 12))
    ppl_len = int(cfg.get("ppl_len", 1024 if not cfg.get("smoke") else 64))
    tasks, info = {}, {}
    rng = np.random.default_rng(0)
    for t, rel in TASK_FILES.items():
        if cfg.get("smoke"):
            items = _smoke_items(t, rng)
        else:
            p = lmio.find_data(rel)
            if p is None:
                lmio.fail(f"missing asset {rel}")
            items = items_from_df(t, pd.read_parquet(p))
            items = sorted(items, key=lambda it: sha16(t + "|" + it["ctxs"][0] + it["conts"][0]))[:n_items]
        enc = []
        for it in items:
            ce = tok([x for x in it["ctxs"]], add_special_tokens=False)["input_ids"]
            ke = tok([x for x in it["conts"]], add_special_tokens=False)["input_ids"]
            enc.append([(a, b) for a, b in zip(ce, ke)])
        tasks[t] = (items, enc)
        info[t] = {"n": len(items), "sha": sha16("|".join(it["id"] for it in items)), "source": "smoke" if cfg.get("smoke") else rel}
    if cfg.get("smoke"):
        ids = c.text_dev.reshape(-1)
        info["wikitext"] = {"source": "smoke(text_dev)"}
    else:
        p = lmio.find_data(WIKI)
        if p is None:
            lmio.fail(f"missing asset {WIKI}")
        txt = "\n\n".join(pd.read_parquet(p)["text"].tolist())
        ids = torch.tensor(tok(txt, add_special_tokens=False)["input_ids"])
        info["wikitext"] = {"source": WIKI, "n_tokens": int(ids.numel()), "sha": sha16(ids.numpy().tobytes())}
    nwin = ids.numel() // ppl_len
    wiki = ids[: nwin * ppl_len].view(nwin, ppl_len)
    write_json(os.path.join(c.out, "external_manifest.json"), dict(info, ppl_len=ppl_len, n_windows=nwin))
    return {"tasks": tasks, "wiki": wiki, "info": info}


@torch.no_grad()
def score_continuations(model, pairs, pad_id, device, max_tokens=32768):
    """pairs: list of (ctx_ids, cont_ids) -> (sum logprob, n cont tokens) per pair. Batched; logits only at the
    continuation positions (gathered hidden states -> lm_head), never [B, T, V] for the full batch."""
    from .scoring import batches_by_tokens, pad_batch
    seqs = [a + b for a, b in pairs]
    res_sum = np.zeros(len(pairs))
    res_n = np.array([len(b) for a, b in pairs])
    for bl in batches_by_tokens([len(s) for s in seqs], max_tokens):
        ids, att, _ = pad_batch([seqs[i] for i in bl], pad_id, device)
        h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
        la = np.array([len(pairs[i][0]) for i in bl])
        lb = np.array([len(pairs[i][1]) for i in bl])
        rows_np = np.repeat(np.arange(len(bl)), lb)
        starts = np.repeat(la - 1 - np.concatenate([[0], np.cumsum(lb)[:-1]]), lb)
        pos_np = starts + np.arange(lb.sum())  # = la-1+j within each sequence (vectorized, no per-token loop)
        owner = np.repeat(np.array(bl), lb)
        tgt = torch.tensor(np.concatenate([pairs[i][1] for i in bl]), device=device)
        rows, pos = torch.as_tensor(rows_np, device=device), torch.as_tensor(pos_np, device=device)
        hs = h[rows, pos]
        lp_all = []
        for s in range(0, hs.shape[0], 4096):
            lg = model.lm_head(hs[s:s + 4096]).float()
            lp_all.append(torch.log_softmax(lg, -1).gather(-1, tgt[s:s + 4096, None])[:, 0])
        lp = torch.cat(lp_all).double().cpu().numpy()
        np.add.at(res_sum, owner, lp)
    return res_sum, res_n


@torch.no_grad()
def wiki_ppl(model, wiki, device, bs=4, chunk=256):
    nll, n = 0.0, 0
    for i in range(0, wiki.shape[0], bs):
        x = wiki[i:i + bs].to(device)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        T = x.shape[1]
        for s in range(0, T - 1, chunk):
            e = min(T - 1, s + chunk)
            lp = torch.log_softmax(model.lm_head(h[:, s:e]).float(), -1)
            nll -= lp.gather(-1, x[:, s + 1:e + 1, None]).sum().item()
            n += lp.shape[0] * lp.shape[1]
    return {"nll": nll / max(n, 1), "ppl": math.exp(min(nll / max(n, 1), 50)), "n_tok": n}


def evaluate(c, arm, ext):
    res = {"wikitext_val": wiki_ppl(c.model, ext["wiki"], c.device)}
    rows = []
    for t, (items, enc) in ext["tasks"].items():
        flat = [p for e in enc for p in e]
        s, n = score_continuations(c.model, flat, c.pad, c.device)
        k = 0
        correct = []
        for it in items:
            m = len(it["ctxs"])
            sc = s[k:k + m] / (n[k:k + m] if it["norm"] else 1)
            k += m
            correct.append(int(np.argmax(sc) == it["label"]))
            rows.append({"task": t, "item": it["id"], "correct": correct[-1]})
        res[t] = float(np.mean(correct)) if correct else float("nan")
    accs = [res[t] for t in ext["tasks"]]
    res["macro"] = float(np.mean(accs))
    pd.DataFrame(rows).to_parquet(os.path.join(c.out, f"tasks_{arm}.parquet"), index=False)
    return res
