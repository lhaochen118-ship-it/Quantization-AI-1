"""Prompt construction, label-token validation, batched answer-position scoring and chunked text KL / PPL.
Scalar decision margin m(x) = z_A(x) - z_B(x) at the final answer position (single-token labels ' A' / ' B',
validated per tokenizer + chat template). Logits over the vocabulary are only materialized at answer positions
([B, V]) or in chunks of text positions (never a full [T, V] fp32 tensor for long sequences)."""
import math
import numpy as np
import torch
import torch.nn.functional as F

ANSWER_PREFIX = "Answer:"
LABELS = (" A", " B")
TOPK = 64


def user_text(n):
    return (f"{n['context']}\n\nQuestion: {n['question']}\nA) {n['opt_a']}\nB) {n['opt_b']}\n"
            f"Reply with the letter of the correct option.")


def prompt_text(tok, n):
    msgs = [{"role": "user", "content": user_text(n)}]
    if getattr(tok, "chat_template", None):
        # fixed date_string: Llama-3.x templates otherwise embed today's date (prompts would drift across days/shards)
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, date_string="26 Jul 2024") + ANSWER_PREFIX
    return user_text(n) + "\n" + ANSWER_PREFIX


def label_ids(tok):
    ids = [tok.encode(l, add_special_tokens=False) for l in LABELS]
    if any(len(i) != 1 for i in ids):
        return None
    return ids[0][0], ids[1][0]


def tokenize_nodes(tok, nodes, max_len=512):
    """Returns (list of id lists, valid mask, (idA, idB), n_invalid). Validity: label tokens are single tokens and
    tokenize(prefix + label) == tokenize(prefix) + [label_id] under the actual prefix."""
    lab = label_ids(tok)
    texts = [prompt_text(tok, n) for n in nodes]
    enc = tok(texts, add_special_tokens=False)["input_ids"]
    if lab is None:
        return enc, np.zeros(len(nodes), bool), None, len(nodes)
    encA = tok([t + LABELS[0] for t in texts], add_special_tokens=False)["input_ids"]
    encB = tok([t + LABELS[1] for t in texts], add_special_tokens=False)["input_ids"]
    valid = np.array([(a[:-1] == e and a[-1] == lab[0] and b[:-1] == e and b[-1] == lab[1] and len(e) <= max_len)
                      for e, a, b in zip(enc, encA, encB)])
    return enc, valid, lab, int((~valid).sum())


def batches_by_tokens(lengths, max_tokens, max_bs=256):
    order = np.argsort(lengths)[::-1]
    out, cur, curmax = [], [], 0
    for i in order:
        L = lengths[i]
        if cur and (max(curmax, L) * (len(cur) + 1) > max_tokens or len(cur) >= max_bs):
            out.append(cur)
            cur, curmax = [], 0
        cur.append(int(i))
        curmax = max(curmax, L)
    if cur:
        out.append(cur)
    return out


def pad_batch(seqs, pad_id, device):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    last = att.sum(1) - 1
    return ids.to(device), att.to(device), last.to(device)


def answer_logits(model, ids, att, last):
    """[B, V] fp32 logits at the last real position (right padding)."""
    h = model.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
    hl = h[torch.arange(h.shape[0], device=h.device), last]
    return model.lm_head(hl).float()


def topk_cache(logits, k=TOPK):
    lp = torch.log_softmax(logits.float(), -1)
    v, i = lp.topk(k, -1)
    rest = torch.log1p(-v.exp().sum(-1).clamp(max=1 - 1e-7))
    return i.to(torch.int32), v, rest


def kl_topk(student_logits, t_idx, t_lp, t_rest):
    """KL(p_teacher || q_student) over top-k teacher tokens + one residual bucket (named approximation)."""
    lq = torch.log_softmax(student_logits.float(), -1)
    lq_top = lq.gather(-1, t_idx.long())
    lse_top = torch.logsumexp(lq_top, -1)
    lq_rest = torch.log1p(-lse_top.exp().clamp(max=1 - 1e-7))
    p_top = t_lp.exp()
    kl = (p_top * (t_lp - lq_top)).sum(-1) + t_rest.exp() * (t_rest - lq_rest)
    return kl


@torch.no_grad()
def score_nodes(model, enc, lab, pad_id, device, max_tokens=16384, want_topk=False, progress=None):
    """Margins (and optional teacher top-k cache) for every tokenized node. Returns dict of CPU tensors."""
    n = len(enc)
    m = torch.zeros(n, dtype=torch.float64)
    lpa = torch.zeros(n, dtype=torch.float64)
    lpb = torch.zeros(n, dtype=torch.float64)
    if want_topk:
        ti = torch.zeros(n, TOPK, dtype=torch.int32)
        tv = torch.zeros(n, TOPK)
        tr = torch.zeros(n)
    bl = batches_by_tokens([len(e) for e in enc], max_tokens)
    for bi, b in enumerate(bl):
        ids, att, last = pad_batch([enc[i] for i in b], pad_id, device)
        lg = answer_logits(model, ids, att, last)
        ls = torch.log_softmax(lg, -1)
        idx = torch.tensor(b)
        m[idx] = (lg[:, lab[0]] - lg[:, lab[1]]).double().cpu()
        lpa[idx] = ls[:, lab[0]].double().cpu()
        lpb[idx] = ls[:, lab[1]].double().cpu()
        if want_topk:
            i_, v_, r_ = topk_cache(lg)
            ti[idx], tv[idx], tr[idx] = i_.cpu(), v_.cpu(), r_.cpu()
        if progress and (bi % 20 == 0 or bi == len(bl) - 1):
            progress(bi + 1, len(bl))
    out = {"m": m, "lpa": lpa, "lpb": lpb}
    if want_topk:
        out.update(ti=ti, tv=tv, tr=tr)
    return out


# ------------------------------------------------------------------------------------------------ ordinary text
def load_text_ids(tok, cfg, n_fit, n_dev, seq_len, seed, smoke_texts=None):
    """Fixed-length token blocks from a pinned C4 train shard, split by document hash (fit: h%10<8, dev: h%10==8;
    h%10==9 reserved). WikiText-2 is reserved for E09 PPL. Returns (fit_ids [n_fit,T], dev_ids [n_dev,T], info)."""
    from .common import lmio, stable_int
    if cfg.get("smoke"):
        docs = smoke_texts
        src = "synthetic-smoke"
    else:
        rel = "allenai/c4/en/c4-train.00000-of-01024.json"
        path = lmio.find_data(rel)
        if path is None:
            lmio.fail(f"missing asset {rel}")
        docs = lmio.iter_jsonl(path, limit=60000)
        src = rel
    buf = {"fit": [], "dev": []}
    need = {"fit": n_fit * seq_len, "dev": n_dev * seq_len}
    eos = tok.eos_token_id
    ndocs = {"fit": 0, "dev": 0}
    for d in docs:
        h = stable_int(f"c4doc|{seed}|{d[:200]}") % 10
        sp = "fit" if h < 8 else ("dev" if h == 8 else None)
        if sp is None or len(buf[sp]) >= need[sp]:
            if all(len(buf[s]) >= need[s] for s in buf):
                break
            continue
        buf[sp].extend(tok(d, add_special_tokens=False)["input_ids"] + ([eos] if eos is not None else []))
        ndocs[sp] += 1
    out = {}
    for s, n in (("fit", n_fit), ("dev", n_dev)):
        ids = buf[s][: n * seq_len]
        if len(ids) < n * seq_len:
            reps = math.ceil(n * seq_len / max(len(ids), 1))
            if not cfg.get("smoke"):
                lmio.fail(f"not enough text for {s}")
            ids = (ids * reps)[: n * seq_len]
        out[s] = torch.tensor(ids, dtype=torch.long).view(n, seq_len)
    from .common import sha16
    info = {"source": src, "docs": ndocs, "fit_sha": sha16(out["fit"].numpy().tobytes()),
            "dev_sha": sha16(out["dev"].numpy().tobytes()), "seq_len": seq_len}
    return out["fit"], out["dev"], info


def _text_chunk_stats(model, h, ids_next, chunk):
    """yield (start, end, logits fp32) chunks over positions of hidden states h [b, T, H]."""
    T = h.shape[1]
    for s in range(0, T, chunk):
        e = min(T, s + chunk)
        yield s, e, model.lm_head(h[:, s:e]).float()


@torch.no_grad()
def text_teacher_cache(model, ids, device, bs=4, chunk=128):
    """Top-k teacher cache on every text position + teacher NLL (positions 0..T-2 predict next token)."""
    N, T = ids.shape
    ti = torch.zeros(N, T, TOPK, dtype=torch.int32)
    tv = torch.zeros(N, T, TOPK)
    tr = torch.zeros(N, T)
    nll_sum, n_tok = 0.0, 0
    for i in range(0, N, bs):
        x = ids[i:i + bs].to(device)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        for s, e, lg in _text_chunk_stats(model, h, x, chunk):
            a, b, c = topk_cache(lg)
            ti[i:i + bs, s:e], tv[i:i + bs, s:e], tr[i:i + bs, s:e] = a.cpu(), b.cpu(), c.cpu()
            ee = min(e, T - 1)
            if ee > s:
                lp = torch.log_softmax(lg[:, : ee - s], -1)
                nll_sum += -lp.gather(-1, x[:, s + 1:ee + 1, None]).sum().item()
                n_tok += lp.shape[0] * lp.shape[1]
    return {"ti": ti, "tv": tv, "tr": tr, "nll": nll_sum / max(n_tok, 1), "n_tok": n_tok}


@torch.no_grad()
def text_eval(model, ids, cache, device, bs=4, chunk=128):
    """Student mean token KL(teacher||student) (top-k+residual) and PPL on text blocks."""
    N, T = ids.shape
    kl_sum, nll_sum, n_kl, n_tok = 0.0, 0.0, 0, 0
    for i in range(0, N, bs):
        x = ids[i:i + bs].to(device)
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        for s, e, lg in _text_chunk_stats(model, h, x, chunk):
            kl = kl_topk(lg, cache["ti"][i:i + bs, s:e].to(device), cache["tv"][i:i + bs, s:e].to(device),
                         cache["tr"][i:i + bs, s:e].to(device))
            kl_sum += kl.sum().item()
            n_kl += kl.numel()
            ee = min(e, T - 1)
            if ee > s:
                lp = torch.log_softmax(lg[:, : ee - s], -1)
                nll_sum += -lp.gather(-1, x[:, s + 1:ee + 1, None]).sum().item()
                n_tok += lp.shape[0] * lp.shape[1]
    nll = nll_sum / max(n_tok, 1)
    return {"kl": kl_sum / max(n_kl, 1), "nll": nll, "ppl": math.exp(min(nll, 50)), "n_tok": n_tok}
