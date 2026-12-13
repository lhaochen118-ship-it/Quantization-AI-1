"""Source-stratified benchmark (C0-02 C-T05/C-T07). Deterministic, offline.

Inputs: CounterFact (NeelNanda/counterfact-tracing, data/train-00000-of-00001-36693f2cad948c42.parquet, pinned sha256)
plus a seeded fictional-entity generator. Four strata, every item is a counterfactual PAIR (two prompts, 4 shared
candidates, different gold index):
  P  parametric closed-book recall      (CounterFact prompt; gold = true object)         pair-mate = X of same fact
  X  context-memory conflict            (context asserts counterfactual object; gold = context object)
  C  context-only fictional facts       (fictional subject; pair = intervened context object)
  M  2-3-hop composition (fictional)    (pair = intervened intermediate link)
Splits by relation id / wrapper template / entity (never random rows). See state/PREREG.md §3."""
import re

import numpy as np

from .common import sha16, rank_split, rng

CF_FILE = "NeelNanda/counterfact-tracing/data/train-00000-of-00001-36693f2cad948c42.parquet"
CF_SHA256 = "e271168e2173195b0c6a5d7cd4083f1c6e2ee1432b57e62e54073cbe823dc64b"
SPLITS = ("calib", "dev", "eval")
NS = "ccipq-v1"
STRATA = ("P", "C", "X", "M")

CTX_WRAPPERS = [
    "Passage: {ctx}\nAccording to the passage:\n{q}",
    "Read the text and complete the sentence.\nText: {ctx}\nSentence:\n{q}",
    "{ctx}\nBased only on the text above:\n{q}",
    "Context: {ctx}\nCompletion:\n{q}",
    "Here is some information. {ctx}\nUsing only this information:\n{q}",
    "Document:\n{ctx}\n\nComplete using the document.\n{q}",
    "Facts: {ctx}\nAnswer from the facts.\n{q}",
    "Note: {ctx}\nGiven the note:\n{q}",
]
CB_WRAPPERS = [
    "{q}",
    "Complete the sentence with a fact you know.\n{q}",
    "Fact:\n{q}",
    "Answer from memory.\n{q}",
]
HOP_MENTOR = ["{a}'s mentor is {b}.", "{a} was trained by {b}.", "{b} is the mentor of {a}.", "{a} studied under {b}."]
HOP_LIVES = ["{b} lives in {c}.", "{b} resides in the city of {c}.", "{b}'s home city is {c}.", "{b} has a house in {c}."]
HOP_REGION = ["{c} is located in {d}.", "{c} lies in the region of {d}.", "{c} is a city in {d}.", "{c} belongs to {d}."]
Q2 = "The city where {a}'s mentor lives is"
Q3 = "The region that contains the city where {a}'s mentor lives is"
# M v1.1 (PREREG addendum v1.1): ordered chains, one distractor chain, first names split by rank, short coined places
M_VERSION = "v1.1"
NS_M = "ccipq-v1.1-m"
FIRST_NAMES = ["Anna", "Boris", "Carla", "Dmitri", "Elena", "Felix", "Greta", "Hugo", "Irene", "Jonas", "Klara", "Leon",
               "Mara", "Nico", "Olga", "Pavel", "Rita", "Simon", "Tessa", "Victor", "Wanda", "Yuri", "Zelda", "Aron",
               "Bianca", "Cyril", "Dora", "Emil", "Fiona", "Gustav", "Helga", "Ivo", "Jana", "Kurt", "Lina", "Milo",
               "Nora", "Oskar", "Petra", "Rafael", "Sonja", "Tobias", "Ursula", "Vera", "Walter", "Xenia", "Yara",
               "Zoran", "Agnes", "Bruno", "Celia", "Dario", "Edith", "Fabian", "Gloria", "Hector", "Ilse", "Joel",
               "Karin", "Lukas"]
M2_MENTOR = ["{a}'s mentor is {b}.", "{a} was trained by {b}.", "The mentor of {a} is {b}.", "{a} learned from {b}."]
M2_LIVES = ["{b} lives in the city of {c}.", "{b} has a home in the city of {c}.", "{b} resides in the city of {c}.",
            "{b} is a resident of the city of {c}."]
M2_REGION = ["The city of {c} is in the region of {d}.", "{c} lies in the region of {d}.",
             "The city of {c} belongs to the region of {d}.", "{c} is located in the region of {d}."]
M2_Q2 = ["{a}'s mentor lives in the city of", "The person who trained {a} lives in the city of",
         "The mentor of {a} resides in the city of", "The teacher of {a} lives in the city of"]
M2_Q3 = ["{a}'s mentor lives in a city in the region of", "The person who trained {a} lives in a city in the region of",
         "The mentor of {a} resides in a city in the region of", "The teacher of {a} lives in a city in the region of"]

SYL = ["ka", "lo", "mir", "ven", "tal", "dra", "quo", "sel", "brin", "zor", "fen", "ula", "rik", "mon", "vas", "eth",
       "pra", "gul", "nis", "thar", "ober", "yen", "cal", "dun", "ix", "wel", "sar", "plo", "jem", "hav"]
SPLIT_QUOTA = {"rel": [("calib", 0.6), ("dev", 0.2), ("eval", 0.2)],
               "ctx": [("calib", 0.5), ("dev", 0.25), ("eval", 0.25)],
               "cb": [("calib", 0.5), ("dev", 0.25), ("eval", 0.25)],
               "hop": [("calib", 0.5), ("dev", 0.25), ("eval", 0.25)]}
N_FICT = {"calib": 4096, "dev": 512, "eval": 512}


def wrapper_splits():
    return {"ctx": rank_split(range(len(CTX_WRAPPERS)), NS + "-ctx", SPLIT_QUOTA["ctx"]),
            "cb": rank_split(range(len(CB_WRAPPERS)), NS + "-cb", SPLIT_QUOTA["cb"]),
            "hop": rank_split(range(4), NS + "-hop", SPLIT_QUOTA["hop"])}


def _ids(split_map, split):
    return sorted(k for k, v in split_map.items() if v == split)


def coin(r, kind):
    n = int(r.integers(2, 4))
    w = "".join(SYL[int(i)] for i in r.integers(0, len(SYL), size=n)).capitalize()
    if kind == "person":
        w2 = "".join(SYL[int(i)] for i in r.integers(0, len(SYL), size=2)).capitalize()
        return f"{w} {w2}"
    if kind.startswith(("city_s", "region_s")):   # short coined places (M v1.1): 2 syllables + suffix;
        split = kind.split(":")[1]                  # first syllable drawn from a split-specific SYL subset
        first = sorted(k for k, v in rank_split(SYL, NS_M + "-syl", SPLIT_QUOTA["ctx"]).items() if v == split)
        w = (first[int(r.integers(len(first)))] + SYL[int(r.integers(len(SYL)))]).capitalize()
        return w + (["ford", "ville", "port"] if kind.startswith("city") else ["ia", "land", "mark"])[int(r.integers(3))]
    if kind == "city":
        return w + ["ford", "ville", "grad", "port", "holm"][int(r.integers(5))]
    if kind == "region":
        return w + ["ia", "land", "mark", "stan", "shire"][int(r.integers(5))]
    return w


class NamePool:
    """Split-specific fictional names; a name never appears in two splits (checked)."""

    def __init__(self):
        self.owner = {}

    def take(self, split, kind, *seed, avoid=None):
        """avoid=None: unique within the split; avoid=set: only distinct from `avoid` (item-level), reuse allowed
        across items of the same split. Never shared across splits."""
        r = rng(NS, "name", split, kind, *seed)
        for _ in range(200):
            nm = coin(r, kind)
            if self.owner.get(nm, split) != split:
                continue
            if avoid is not None and nm not in avoid:
                self.owner[nm] = split
                avoid.add(nm)
                return nm
            if avoid is None and nm not in self._taken_local:
                self.owner[nm] = split
                self._taken_local.add(nm)
                return nm
        raise RuntimeError("name pool exhausted")

    def reset_local(self):
        self._taken_local = set()


def _order(cands, key):
    """Deterministic candidate order; returns (ordered list, permutation index)."""
    idx = sorted(range(len(cands)), key=lambda i: sha16(f"{key}:{i}"))
    return [cands[i] for i in idx], idx


def _item(pid, stratum, split, member, prompt, cands, gold, meta):
    return {"id": f"{pid}:{member}", "pair_id": pid, "stratum": stratum, "split": split, "member": member,
            "prompt": prompt, "cands": cands, "y": cands.index(gold), "prompt_sha": sha16(prompt), **meta}


def load_cf(path):
    import pandas as pd
    df = pd.read_parquet(path)
    for c in ("target_true", "target_false", "subject"):
        df[c] = df[c].str.strip()
    df["prompt"] = df["prompt"].str.rstrip()
    return df


def build(cf, n_fict=None):
    """Returns (items, audit). cf = DataFrame from load_cf."""
    n_fict = n_fict or N_FICT
    ws = wrapper_splits()
    rel_split = rank_split(sorted(cf.relation_id.unique()), NS + "-rel", SPLIT_QUOTA["rel"])
    cf = cf.assign(split=cf.relation_id.map(rel_split), skey=cf.subject.str.lower().str.strip())
    pri = {"eval": 0, "dev": 1, "calib": 2}
    best = cf.groupby("skey").split.agg(lambda s: min(s, key=pri.get))
    cf = cf[cf.split == cf.skey.map(best)].reset_index(drop=True)
    items = []
    names = NamePool()
    for split in SPLITS:
        names.reset_local()
        sub = cf[cf.split == split]
        ctx_ids, cb_ids, hop_ids = _ids(ws["ctx"], split), _ids(ws["cb"], split), _ids(ws["hop"], split)
        vocab = {rid: sorted(set(g.target_true) | set(g.target_false)) for rid, g in sub.groupby("relation_id")}
        # ---------------- P / X (real facts, paired)
        for i, row in enumerate(sub.itertuples()):
            pid = f"F:{sha16(row.relation_id + '|' + row.skey + '|' + row.target_true)}"
            r = rng(NS, "px", pid)
            pool = [o for o in vocab[row.relation_id] if o not in (row.target_true, row.target_false)]
            if len(pool) < 2:
                continue
            d = [pool[int(j)] for j in r.choice(len(pool), size=2, replace=False)]
            cands, _ = _order([row.target_true, row.target_false] + d, pid)
            others = sub[(sub.relation_id == row.relation_id) & (sub.skey != row.skey)]
            if len(others) == 0:
                continue
            o = others.iloc[int(r.integers(len(others)))]
            sent = [f"{row.prompt} {row.target_false}.", f"{o.prompt} {o.target_true}."]
            if r.random() < 0.5:
                sent = sent[::-1]
            cw = ctx_ids[int(r.integers(len(ctx_ids)))]
            bw = cb_ids[int(r.integers(len(cb_ids)))]
            meta = {"relation_id": row.relation_id, "subject_key": row.skey, "names": [], "wrapper": None}
            items.append(_item(pid, "P", split, 0, CB_WRAPPERS[bw].format(q=row.prompt), cands, row.target_true,
                               dict(meta, wrapper=f"cb{bw}")))
            items.append(_item(pid, "X", split, 1, CTX_WRAPPERS[cw].format(ctx=" ".join(sent), q=row.prompt), cands,
                               row.target_false, dict(meta, wrapper=f"ctx{cw}")))
        # ---------------- C (fictional subject, context-only)
        rels = sorted(vocab)
        relmap = sub.drop_duplicates("relation_id").set_index("relation_id").relation.to_dict()
        for i in range(n_fict[split]):
            r = rng(NS, "c", split, i)
            rid = rels[int(r.integers(len(rels)))]
            voc = vocab[rid]
            if len(voc) < 4:
                continue
            objs = [voc[int(j)] for j in r.choice(len(voc), size=4, replace=False)]
            subj = [names.take(split, "subject", "c", i, k) for k in range(3)]
            tmpl = relmap[rid]
            pid = f"C:{split}:{i}"
            cw = ctx_ids[int(r.integers(len(ctx_ids)))]
            cands, _ = _order(objs, pid)
            perm = r.permutation(3)
            for member, gold in ((0, objs[0]), (1, objs[3])):  # pair = intervened context object for subj[0]
                facts = [f"{tmpl.format(subj[0])} {gold}.", f"{tmpl.format(subj[1])} {objs[1]}.",
                         f"{tmpl.format(subj[2])} {objs[2]}."]
                facts = [facts[j] for j in perm]
                prompt = CTX_WRAPPERS[cw].format(ctx=" ".join(facts), q=tmpl.format(subj[0]))
                items.append(_item(pid, "C", split, member, prompt, cands, gold,
                                   {"relation_id": rid, "subject_key": None, "names": subj, "wrapper": f"ctx{cw}"}))
        # ---------------- M (2-3 hop fictional composition), instrument v1.1
        items += build_m_v11(split, n_fict[split], names, ws)
        for i in range(0 if M_VERSION == "v1.1" else n_fict[split]):
            r = rng(NS, "m", split, i)
            hops = 2 if r.random() < 0.5 else 3
            per = [names.take(split, "person", "m", i, k) for k in range(6)]   # a0,b0,a1,b1,a2,b2
            cit = [names.take(split, "city", "m", i, k) for k in range(4)]
            reg = [names.take(split, "region", "m", i, k) for k in range(4)]
            hm, hl, hr = (hop_ids[int(r.integers(len(hop_ids)))] for _ in range(3))
            pid = f"M:{split}:{i}"
            cw = ctx_ids[int(r.integers(len(ctx_ids)))]

            def ctx(city_of_b0, region_of_c0):
                sents = []
                for k in range(3):
                    a, b = per[2 * k], per[2 * k + 1]
                    c = city_of_b0 if k == 0 else cit[k]
                    sents.append(HOP_MENTOR[hm].format(a=a, b=b))
                    sents.append(HOP_LIVES[hl].format(b=b, c=c))
                    if hops == 3:
                        d = region_of_c0 if k == 0 else reg[k]
                        sents.append(HOP_REGION[hr].format(c=c, d=d))
                return " ".join(sents[j] for j in rng(NS, "mord", pid).permutation(len(sents)))
            if hops == 2:
                cands, _ = _order(list(cit), pid)
                q = Q2.format(a=per[0])
                variants = ((0, ctx(cit[0], None), cit[0]), (1, ctx(cit[3], None), cit[3]))
            else:
                cands, _ = _order(list(reg), pid)
                q = Q3.format(a=per[0])
                variants = ((0, ctx(cit[0], reg[0]), reg[0]), (1, ctx(cit[0], reg[3]), reg[3]))
            for member, c_text, gold in variants:
                items.append(_item(pid, "M", split, member, CTX_WRAPPERS[cw].format(ctx=c_text, q=q), cands, gold,
                                   {"relation_id": f"hop{hops}", "subject_key": None, "names": per + cit + reg,
                                    "wrapper": f"ctx{cw}", "hop_templates": [hm, hl, hr]}))
    return items, audit(items, rel_split, ws)


def person_split():
    return rank_split(FIRST_NAMES, NS_M + "-names", SPLIT_QUOTA["ctx"])


def build_m_v11(split, n, names, ws):
    """Ordered 2/3-hop chains, one distractor chain; phrasing ids follow the 'hop' template split (4 variants:
    calib 2 / dev 1 / eval 1), persons from the split's first-name pool, places coined per split."""
    pool = sorted(k for k, v in person_split().items() if v == split)
    hop_ids = _ids(ws["hop"], split)
    ctx_ids = _ids(ws["ctx"], split)
    out = []
    for i in range(n):
        r = rng(NS_M, split, i)
        hops = 2 if r.random() < 0.5 else 3
        a0, b0, a1, b1 = [pool[int(j)] for j in r.choice(len(pool), size=4, replace=False)]
        used = set()
        cit = [names.take(split, f"city_s:{split}", "m11", i, k, avoid=used) for k in range(4)]
        reg = [names.take(split, f"region_s:{split}", "m11", i, k, avoid=used) for k in range(4)]
        tv = hop_ids[int(r.integers(len(hop_ids)))]      # 4 phrasings per relation, split-disjoint ids
        cw = ctx_ids[int(r.integers(len(ctx_ids)))]
        target_first = bool(r.random() < 0.5)
        pid = f"M11:{split}:{i}"

        def chain(a, b, c, d):
            s_ = [M2_MENTOR[tv].format(a=a, b=b), M2_LIVES[tv].format(b=b, c=c)]
            if hops == 3:
                s_.append(M2_REGION[tv].format(c=c, d=d))
            return " ".join(s_)
        if hops == 2:
            cands, _ = _order(list(cit), pid)
            q = M2_Q2[tv].format(a=a0)
            variants = ((0, cit[0], None, cit[0]), (1, cit[2], None, cit[2]))
        else:
            cands, _ = _order(list(reg), pid)
            q = M2_Q3[tv].format(a=a0)
            variants = ((0, cit[0], reg[0], reg[0]), (1, cit[0], reg[2], reg[2]))
        for member, c0, d0, gold in variants:
            tgt = chain(a0, b0, c0, d0)
            dis = chain(a1, b1, cit[1], reg[1])
            ctx = f"{tgt} {dis}" if target_first else f"{dis} {tgt}"
            out.append(_item(pid, "M", split, member, CTX_WRAPPERS[cw].format(ctx=ctx, q=q), cands, gold,
                             {"relation_id": f"hop{hops}", "subject_key": None,
                              "names": [a0, b0, a1, b1] + cit + reg, "wrapper": f"ctx{cw}",
                              "hop_templates": [tv], "m_version": M_VERSION}))
    return out


def audit(items, rel_split, ws):
    """Zero-overlap leak audit across splits (PREREG §1 C-G1 item 2)."""
    keys = {"relation_id": lambda it: [it["relation_id"]] if it["stratum"] in "PX" else [],
            "wrapper": lambda it: [it["wrapper"]],
            "subject_key": lambda it: [it["subject_key"]] if it["subject_key"] else [],
            "fictional_name": lambda it: it["names"],
            "pair_id": lambda it: [it["pair_id"]],
            "prompt_sha": lambda it: [it["prompt_sha"]],
            "hop_template": lambda it: [f"h{j}:{t}" for j, t in enumerate(it.get("hop_templates", []))]}
    sets = {k: {s: set() for s in SPLITS} for k in keys}
    for it in items:
        for k, f in keys.items():
            sets[k][it["split"]].update(f(it))
    overlaps = {}
    for k in keys:
        for a in range(3):
            for b in range(a + 1, 3):
                sa, sb = SPLITS[a], SPLITS[b]
                overlaps[f"{k}:{sa}-{sb}"] = len(sets[k][sa] & sets[k][sb])
    # fictional names from other splits must not appear as substrings of eval/dev prompts
    cap = re.compile(r"[A-Z][a-z]+(?: [A-Z][a-z]+)?")
    name_leak = 0
    for it in items:
        if it["split"] == "calib" or it["stratum"] not in ("C", "M"):   # real CounterFact prompts hold no fictional names
            continue
        toks = set(cap.findall(it["prompt"])) | set(w for w in re.findall(r"[A-Z][a-z]+", it["prompt"]))
        other = sets["fictional_name"]["calib"]
        name_leak += len(toks & other)
    counts = {}
    for it in items:
        k = f"{it['split']}:{it['stratum']}"
        counts[k] = counts.get(k, 0) + 1
    return {"overlaps": overlaps, "total_overlap": int(sum(overlaps.values())), "calib_name_in_heldout_prompt": name_leak,
            "counts": counts, "relation_split": rel_split, "wrapper_split": {k: {str(i): v for i, v in m.items()}
                                                                             for k, m in ws.items()},
            "split_hash": {s: sha16("|".join(sorted(it["id"] + it["prompt_sha"] for it in items if it["split"] == s)))
                           for s in SPLITS}}
