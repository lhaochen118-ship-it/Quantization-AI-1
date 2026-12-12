"""Shard pipeline shared by all GPU nodes: build graph, load model ONCE, tokenize, teacher cache ONCE, quantize init,
microbatches, arm edge variants, evaluation and incremental output writing."""
import os
import json
import time
import numpy as np
import torch

from . import worlds, scoring, metrics, quant
from .common import lmio, Timer, append_jsonl, write_json, load_lm, device_of, sha16, stable_int
from .solver import MB, Objective, Lam

FULL = dict(fit=2048, dev=1024, mech=4000,  # v1.2: dev/mech doubled for power (E03 v1: 162 primary mech edges)
            text_fit=128, text_dev=32, seq_len=512, gs=128, mb_worlds=16, text_per_mb=4,
            G=4, A=2, P=4, passes=2, K=None, score_tokens=32768, calib_bs=8)
SMOKE = dict(fit=48, dev=24, mech=24, text_fit=8, text_dev=4, seq_len=64, gs=32, mb_worlds=4, text_per_mb=2,
             G=2, P=1, passes=1, K=None, score_tokens=4096, calib_bs=4)


def sizes(cfg):
    d = dict(SMOKE if cfg.get("smoke") else FULL)
    d.update({k: v for k, v in cfg.get("sizes", {}).items()})
    return d


class PairSet:
    """Tokenized nodes of one split + teacher cache + true edges (node-row indices)."""

    def __init__(self, split, worlds_, tok, max_len):
        nodes, edges = worlds.graph_rows({split: worlds_})
        enc, valid, lab, n_bad = scoring.tokenize_nodes(tok, nodes, max_len)
        bad_worlds = {n["world_id"] for n, v in zip(nodes, valid) if not v}
        self.n_invalid_nodes, self.n_dropped_worlds = int(n_bad), len(bad_worlds)
        keep = [i for i, n in enumerate(nodes) if n["world_id"] not in bad_worlds]
        self.nodes = [nodes[i] for i in keep]
        self.enc = [enc[i] for i in keep]
        self.edges = [e for e in edges if e["world_id"] not in bad_worlds]
        self.index = {n["node_id"]: i for i, n in enumerate(self.nodes)}
        self.split, self.lab = split, lab
        self.worlds = sorted({n["world_id"] for n in self.nodes}, key=lambda w: sha16(w))
        self.world_nodes = {}
        for i, n in enumerate(self.nodes):
            self.world_nodes.setdefault(n["world_id"], []).append(i)
        self.world_edges = {}
        for e in self.edges:
            self.world_edges.setdefault(e["world_id"], []).append(e)
        self.mt = None

    def add_nodes(self, extra, tok, max_len):
        """Append extra (placebo) nodes; returns their row indices (all must tokenize validly)."""
        enc, valid, lab, n_bad = scoring.tokenize_nodes(tok, extra, max_len)
        rows = []
        for n, e, v in zip(extra, enc, valid):
            if not v:
                continue
            self.index[n["node_id"]] = len(self.nodes)
            rows.append(len(self.nodes))
            self.nodes.append(n)
            self.enc.append(e)
        return rows

    def set_teacher(self, sc):
        self.mt = sc["m"]
        self.ti, self.tv, self.tr = sc.get("ti"), sc.get("tv"), sc.get("tr")
        lab = np.array([1.0 if n["label"] == "A" else -1.0 for n in self.nodes])
        self.tcorrect = torch.tensor(np.sign(self.mt.numpy()) == lab)


class Ctx:
    pass


def progress_fn(phase):
    return lambda i, n: lmio.progress(phase, i, n)


def prepare(cfg, out, timer, splits=("fit", "dev", "mech"), topk_splits=("fit", "dev"), text=True, random_edit_nodes=False):
    c = Ctx()
    c.cfg, c.out, c.timer, c.S = cfg, out, timer, sizes(cfg)
    c.seed = int(cfg.get("seed", 17))
    c.device = device_of(cfg)
    with timer("graph_build"):
        g = worlds.build_graph(c.seed, {s: c.S[s] for s in splits})
        c.split_check = worlds.split_checks(g)
        c.manifest = worlds.manifest(g)
    smoke_corpus = None
    if cfg.get("smoke"):
        smoke_corpus = [scoring.user_text(n) for ws in g.values() for w in ws for n in w["nodes"]] + worlds.FILLER * 20
    c.model, c.tok, c.prov = load_lm(cfg, timer, smoke_corpus)
    if cfg.get("smoke"):
        c.model.to(c.device)
    c.pad = c.tok.pad_token_id if c.tok.pad_token_id is not None else 0
    with timer("tokenize"):
        c.P = {s: PairSet(s, g[s], c.tok, c.S["seq_len"] * 2 if cfg.get("smoke") else 1024) for s in splits}
    c.lab = c.P[splits[0]].lab
    if c.lab is None:
        lmio.fail("label tokens ' A'/' B' are not single tokens for this tokenizer")
    if random_edit_nodes and "fit" in c.P:
        c.rand_rows = make_random_edit_nodes(c, c.P["fit"])
    with timer("teacher_pairs"):
        for s in splits:
            sc = scoring.score_nodes(c.model, c.P[s].enc, c.lab, c.pad, c.device, c.S["score_tokens"],
                                     want_topk=s in topk_splits, progress=progress_fn(f"teacher_{s}"))
            c.P[s].set_teacher(sc)
    if text:
        with timer("text_load"):
            smoke_txt = [scoring.user_text(n) for n in c.P[splits[0]].nodes] + worlds.FILLER * 50 if cfg.get("smoke") else None
            c.text_fit, c.text_dev, c.text_info = scoring.load_text_ids(c.tok, cfg, c.S["text_fit"], c.S["text_dev"],
                                                                         c.S["seq_len"], c.seed, smoke_txt)
        with timer("teacher_text"):
            c.tc_fit = scoring.text_teacher_cache(c.model, c.text_fit, c.device)
            c.tc_dev = scoring.text_teacher_cache(c.model, c.text_dev, c.device)
    write_graph(c, splits)
    return c


def write_graph(c, splits):
    path = os.path.join(c.out, "graph.jsonl")
    if os.path.exists(path):
        os.remove(path)
    with open(path, "w") as f:
        for s in splits:
            P = c.P[s]
            for i, n in enumerate(P.nodes):
                r = {k: n[k] for k in ("node_id", "world_id", "family", "template_id", "split", "kind", "label", "checker_hash")}
                r.update(token_count=len(P.enc[i]), teacher_m=float(P.mt[i]) if P.mt is not None else None,
                         source_revision=c.prov.get("revision"))
                f.write(json.dumps(r) + "\n")
    man = dict(c.manifest, split_check=c.split_check, graph_jsonl_sha256=lmio.sha256_file(path),
               dropped_worlds={s: c.P[s].n_dropped_worlds for s in splits},
               invalid_label_nodes={s: c.P[s].n_invalid_nodes for s in splits},
               realized={s: {"nodes": len(c.P[s].nodes), "edges": len(c.P[s].edges),
                             "tokens": int(sum(len(e) for e in c.P[s].enc))} for s in splits},
               seed=c.seed, final_test_generated=False, generator_version=worlds.GENERATOR_VERSION)
    write_json(os.path.join(c.out, "manifest.json"), man)


# ------------------------------------------------------------------------------------------ placebo nodes / edges
def make_random_edit_nodes(c, P):
    """For every fit world, 3 random-token-edit variants of the base prompt (1-2 context words replaced by random
    generator-pool words). Labels unknown by construction (placebo); they are never used as ground truth."""
    pool = worlds.NAMES + worlds.CITIES + worlds.COLORS + worlds.WEATHER
    extra = []
    for w in P.worlds:
        base = P.nodes[[i for i in P.world_nodes[w] if P.nodes[i]["kind"] == "base"][0]]
        rng = np.random.default_rng(stable_int(f"randedit|{c.seed}|{w}"))
        for k in range(3):
            toks = base["context"].split(" ")
            for _ in range(int(rng.integers(1, 3))):
                j = int(rng.integers(len(toks)))
                toks[j] = pool[int(rng.integers(len(pool)))] + ("." if toks[j].endswith(".") else "")
            n = dict(base, context=" ".join(toks), node_id=sha16(f"rand|{w}|{k}"), kind=f"rand{k}")
            extra.append(n)
    rows = P.add_nodes(extra, c.tok, 10 ** 6)
    by_world = {}
    for r in rows:
        by_world.setdefault(P.nodes[r]["world_id"], []).append(r)
    return by_world


def omega_by_type(edges):
    cnt = {}
    for e in edges:
        cnt[e["edit_type"]] = cnt.get(e["edit_type"], 0) + 1
    n, k = len(edges), len(cnt)
    return {t: n / (k * v) for t, v in cnt.items()}


def build_mbs(c, P, arm, pool_worlds, text_rows, nuis_zero=False, edge_types=None, primary=False):
    """Microbatches over a fixed world partition. Arms only change the edge set / targets, never endpoints or text."""
    S = c.S
    mt = P.mt.numpy()
    om = omega_by_type(P.edges)
    mbs = []
    tr = list(text_rows)
    for bi, i in enumerate(range(0, len(pool_worlds), S["mb_worlds"])):
        ws = pool_worlds[i:i + S["mb_worlds"]]
        rows = [r for w in ws for r in P.world_nodes[w]]
        anchor = len(rows)
        src, dst, typ = [], [], []
        if arm in ("true", "shuffled"):
            for w in ws:
                for e in P.world_edges[w]:
                    src.append(P.index[e["src"]]); dst.append(P.index[e["dst"]]); typ.append(e["edit_type"])
            if arm == "shuffled":  # derange dst within (edit_type, family) inside this microbatch; endpoint multiset kept
                rng = np.random.default_rng(stable_int(f"shuf|{c.seed}|{bi}"))
                fam = [P.nodes[s_]["family"] for s_ in src]
                d0 = np.array(dst)
                dnew = d0.copy()
                done = set()
                for key in sorted(set(zip(typ, fam))):
                    idx = [j for j in range(len(src)) if (typ[j], fam[j]) == key and j not in done]
                    if len(idx) < 2:  # fall back to edit_type-only stratum
                        idx = [j for j in range(len(src)) if typ[j] == key[0] and j not in done]
                    if len(idx) >= 2:
                        perm = rng.permutation(idx)
                        dnew[perm] = d0[np.roll(perm, 1)]
                        done.update(idx)
                dst = dnew.tolist()
        elif arm == "random":
            for w in ws:
                b = [r for r in P.world_nodes[w] if P.nodes[r]["kind"] == "base"][0]
                for e, rr in zip(P.world_edges[w], c.rand_rows.get(w, [])):
                    src.append(b); dst.append(rr); typ.append(e["edit_type"])
                rows += c.rand_rows.get(w, [])
        elif arm == "dense":
            for w in ws:
                r = P.world_nodes[w]
                for a in range(len(r)):
                    for b in range(a + 1, len(r)):
                        src.append(r[a]); dst.append(r[b]); typ.append("dense")
        if edge_types:  # relevant-only / nuisance-only ablations (E14); endpoints and anchors unchanged
            keep = [j for j, t_ in enumerate(typ) if t_ in edge_types]
            src, dst, typ = [src[j] for j in keep], [dst[j] for j in keep], [typ[j] for j in keep]
        if primary:  # v1.3: keep only DNR-primary-eligible edges (teacher-correct, |m_t| >= 0.5 at both endpoints; fit split)
            tc = P.tcorrect.numpy()
            keep = [j for j in range(len(src)) if all(tc[x] and abs(mt[x]) >= 0.5 for x in (src[j], dst[j]))]
            src, dst, typ = [src[j] for j in keep], [dst[j] for j in keep], [typ[j] for j in keep]
        # local indices
        loc = {r: k for k, r in enumerate(rows)}
        Dt = np.array([mt[d] - mt[s] for s, d in zip(src, dst)])
        off = None
        if nuis_zero and len(src):
            nz = np.array([t in ("nuisance", "paraphrase") for t in typ])
            off = np.where(nz, Dt, 0.0)
            sig = np.where(nz, 1.0, np.maximum(1.0, np.abs(Dt)))
        else:
            sig = np.maximum(1.0, np.abs(Dt)) if len(src) else np.zeros(0)
        w_ = np.array([om.get(t, 1.0) for t in typ]) if typ else np.zeros(0)
        txt = tr[(bi * S["text_per_mb"]) % max(len(tr), 1):][: S["text_per_mb"]] if tr else []
        am = torch.zeros(len(rows), dtype=torch.bool)
        am[:anchor] = True
        mbs.append(MB(torch.tensor(rows), [loc[s] for s in src], [loc[d] for d in dst], Dt, sig, w_,
                      torch.tensor(txt, dtype=torch.long) if txt else None, anchor_mask=am, off=off))
    return mbs


def fit_pools(c):
    P = c.P["fit"]
    rng = np.random.default_rng(stable_int(f"pools|{c.seed}"))
    ws = list(P.worlds)
    rng.shuffle(ws)
    acc = ws[::4]
    grad = [w for i, w in enumerate(ws) if i % 4]
    nt = c.text_fit.shape[0]
    tg = list(range(0, nt - nt // 4))
    ta = list(range(nt - nt // 4, nt))
    return grad, acc, tg, ta


def make_objective(c, P, lam, text_ids, text_cache, diff_kind="delta"):
    return Objective(c.model, P, text_ids, text_cache, c.lab, c.pad, c.device, lam, diff_kind=diff_kind)


# ----------------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def eval_split(c, split, tag):
    P = c.P[split]
    sc = scoring.score_nodes(c.model, P.enc, c.lab, c.pad, c.device, c.S["score_tokens"])
    df = metrics.edges_frame(P.edges, P.index, P.mt.numpy(), sc["m"].numpy())
    df["cell"] = tag
    return df, metrics.summarize(df)


@torch.no_grad()
def eval_arm(c, tag, splits=("dev", "mech"), dev_objective_lam=None, diff_kind="delta"):
    """Evaluate the current model state; write edges parquet + one metrics jsonl line."""
    rec = {"cell": tag}
    for s in splits:
        if s not in c.P:
            continue
        df, summ = eval_split(c, s, tag)
        df.to_parquet(os.path.join(c.out, f"edges_{tag}_{s}.parquet"), index=False)
        rec[s] = summ
        rec[s]["flip_predictor"] = metrics.flip_predictor(df)
    te = scoring.text_eval(c.model, c.text_dev, c.tc_dev, c.device)
    rec["text_dev"] = te
    rec["teacher_text_dev_nll"] = c.tc_dev["nll"]
    rec["ppl_rel_increase"] = float(np.exp(te["nll"] - c.tc_dev["nll"]) - 1)
    if dev_objective_lam is not None and "dev" in c.P:
        P = c.P["dev"]
        mbs = build_mbs(c, P, "true", P.worlds, list(range(c.text_dev.shape[0])))
        obj = make_objective(c, P, dev_objective_lam, c.text_dev, c.tc_dev, diff_kind)
        tots, comps = [], {}
        for mb in mbs:
            L, comp = obj(mb)
            tots.append(float(L))
            for k, v in comp.items():
                comps.setdefault(k, []).append(float(v))
        rec["dev_objective"] = float(np.mean(tots))
        rec["dev_objective_terms"] = {k: float(np.mean(v)) for k, v in comps.items()}
    append_jsonl(os.path.join(c.out, "cells.jsonl"), rec)
    return rec
