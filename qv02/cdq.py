"""L02 (W2-04) CDQ matched-pair vs shuffled-pair falsification — library code.

Spec (frozen): runs/L01/20261212T142331Z/legacy_reproduction_specs.md, section "### L02" (L01-SPEC-1.0).
Contents:
  1. deterministic programmatic pair generator (F1..F4, relevant + invariant edits, template-disjoint splits)
  2. A3 shuffled-partner permutation and A4 random-edit copies
  3. margin / bucketed-KL / objective utilities
  4. V3.1 Solver A (discrete +-1 code moves, first-order + diagonal Gauss-Newton score, accept-if-not-worse)
  5. byte audit and preregistered cluster-bootstrap statistics
Nothing in this module decides a gate; jobs/L02/run.py does, from recorded measurements only.
"""
import hashlib, inspect, json, math, random

import numpy as np
import torch

# ============================================================================ 1. generator
GEN_VERSION = "L02-GEN-1.0"
GEN_SEED = 1212                       # frozen generator seed (independent of run seeds 17/29/43)
A4_SEED = 4004                        # frozen seed for the A4 random-token substitutions
SYSTEM_PROMPT = ("You are a careful assistant. Read the problem and reply with exactly one letter, "
                 "A or B, naming the correct option.")
ANSWER_SUFFIX = "Answer with only the letter A or B."
LABELS = ("A", "B")
FAMILIES = ("F1", "F2", "F3", "F4")
FAMILY_NAMES = {"F1": "relational lookup", "F2": "rule entailment", "F3": "integer comparison",
                "F4": "variable binding / state"}
SPLIT_TEMPLATES = {"fit": (0, 1, 2), "dev": (3,), "heldout": (4, 5)}   # template indices, disjoint by construction
WORLDS_PER_FAMILY = {"fit": 128, "dev": 32, "heldout": 125}          # x4 families x2 pairs = 1024 / 256 / 1000
SMOKE_WORLDS_PER_FAMILY = {"fit": 4, "dev": 1, "heldout": 3}

NAMES = ["Alice", "Bruno", "Carla", "Diego", "Elena", "Farid", "Grace", "Hiro", "Irene", "Jonas", "Kemal",
         "Laura", "Mateo", "Nadia", "Oscar", "Priya", "Quinn", "Rosa", "Samir", "Tessa", "Umar", "Vera", "Wei",
         "Ximena", "Yusuf", "Zara", "Anton", "Bianca", "Chen", "Dalia", "Emil", "Fiona", "Gavin", "Hana",
         "Ivan", "Julia", "Kofi", "Lena", "Marco", "Nora"]
LOWER_VARS = list("xyzpqrmnkwuv")
UPPER_LABELS = list("CDEFGHJKLMNPRSTUVWXYZ")  # never A/B (option letters), I, O, Q
OBJS = ["key", "coin", "ring", "pen", "cup", "ball", "book", "lamp", "shoe", "hat", "watch", "map"]
ACTS = ["reads a book", "goes hiking", "bakes bread", "plays chess", "visits a museum", "rides a bike",
        "watches a film", "cleans the house", "writes letters", "goes swimming", "paints a picture",
        "calls a friend"]

# F1 relational lookup: (value pool, base phrasing, paraphrase, question)
F1_T = [
    (["Paris", "Rome", "Madrid", "Berlin", "Vienna", "Lisbon", "Prague", "Dublin", "Oslo", "Athens", "Cairo",
      "Lima", "Tokyo", "Seoul", "Delhi", "Toronto", "Sydney", "Nairobi", "Quito", "Hanoi"],
     "{p1} lives in {v1}. {p2} lives in {v2}. {p3} is visiting them this week.",
     "The home of {p1} is in {v1}, while {p2} has a home in {v2}. This week {p3} is visiting them.",
     "In which city does {p1} live?"),
    (["cat", "dog", "parrot", "rabbit", "hamster", "turtle", "goldfish", "horse", "ferret", "lizard", "goat", "pony"],
     "{p1} owns a {v1}. {p2} owns a {v2}. {p3} loves animals.",
     "A {v1} belongs to {p1}, and a {v2} belongs to {p2}. {p3} loves animals.",
     "Which pet does {p1} own?"),
    (["baker", "doctor", "pilot", "teacher", "nurse", "farmer", "lawyer", "painter", "plumber", "writer", "chef",
      "dentist", "banker", "sailor", "tailor", "judge"],
     "{p1} works as a {v1}. {p2} works as a {v2}. {p3} met them at lunch.",
     "By profession {p1} is a {v1} and {p2} is a {v2}. At lunch {p3} met them.",
     "What is the job of {p1}?"),
    (["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "pink", "brown", "gray", "teal"],
     "{p1}'s favorite color is {v1}. {p2}'s favorite color is {v2}. {p3} painted a fence.",
     "The color {p1} likes best is {v1}; the color {p2} likes best is {v2}. {p3} painted a fence.",
     "What is {p1}'s favorite color?"),
    (["piano", "violin", "guitar", "flute", "drum", "cello", "trumpet", "harp", "clarinet", "banjo", "oboe", "tuba"],
     "{p1} plays the {v1}. {p2} plays the {v2}. {p3} sits in the audience.",
     "The {v1} is played by {p1}, and the {v2} is played by {p2}. In the audience sits {p3}.",
     "Which instrument does {p1} play?"),
    (["soup", "pasta", "rice", "salad", "pizza", "curry", "fish", "tacos", "noodles", "stew", "dumplings", "steak"],
     "{p1} ate {v1} for dinner. {p2} ate {v2} for dinner. {p3} made dessert.",
     "At dinner, {p1} had {v1} while {p2} had {v2}. Dessert was made by {p3}.",
     "What did {p1} eat for dinner?"),
]
# F2 rule entailment: (cond1, cond2, fact1, fact2, base, paraphrase, question)
F2_T = [
    ("it rains", "it is sunny", "Today it rains.", "Today it is sunny.",
     "Rule: if {c1}, {p} {a1}; if {c2}, {p} {a2}. Fact: {fact} {p3} wrote down the rule.",
     "{p} has a habit: when {c1}, {p} {a1}, and when {c2}, {p} {a2}. {fact} The rule was written down by {p3}.",
     "What does {p} do today?"),
    ("it is a weekday", "it is the weekend", "Today is a weekday.", "Today is the weekend.",
     "{p} follows a plan. On days when {c1}, {p} {a1}. On days when {c2}, {p} {a2}. {fact} {p3} knows the plan.",
     "The plan says that {p} {a1} when {c1} and that {p} {a2} when {c2}. {fact} {p3} knows the plan.",
     "What does {p} do today?"),
    ("the lamp is on", "the lamp is off", "Right now the lamp is on.", "Right now the lamp is off.",
     "Whenever {c1}, {p} {a1}. Whenever {c2}, {p} {a2}. {fact} {p3} is in the next room.",
     "If {c1} then {p} {a1}, but if {c2} then {p} {a2}. {fact} {p3} is in the next room.",
     "What does {p} do right now?"),
    ("the shop is open", "the shop is closed", "The shop is open at the moment.", "The shop is closed at the moment.",
     "House rule: {p} {a1} if {c1}, and {p} {a2} if {c2}. {fact} {p3} owns the shop.",
     "When {c1}, {p} {a1}; when {c2}, {p} {a2}. {fact} The shop belongs to {p3}.",
     "What does {p} do at the moment?"),
    ("the room is cold", "the room is warm", "This evening the room is cold.", "This evening the room is warm.",
     "It is known that {p} {a1} whenever {c1} and {p} {a2} whenever {c2}. {fact} {p3} checked the heater.",
     "Two facts hold: if {c1}, {p} {a1}; if {c2}, {p} {a2}. {fact} The heater was checked by {p3}.",
     "What does {p} do this evening?"),
    ("the alarm rings", "the alarm stays silent", "This morning the alarm rings.", "This morning the alarm stays silent.",
     "Every morning, if {c1}, {p} {a1}, but if {c2}, {p} {a2}. {fact} {p3} set the alarm.",
     "In the mornings {p} {a1} in case {c1}, and {p} {a2} in case {c2}. {fact} The alarm was set by {p3}.",
     "What does {p} do this morning?"),
]
# F3 integer comparison: (base, paraphrase, question)
F3_T = [
    ("{p1} has {n1} apples. {p2} has {n2} apples. {p3} has no apples.",
     "There are {n1} apples with {p1} and {n2} apples with {p2}. {p3} has no apples.", "Who has more apples?"),
    ("{p1} scored {n1} points. {p2} scored {n2} points. {p3} kept the score.",
     "In the game, {n1} points went to {p1} and {n2} points went to {p2}. The score was kept by {p3}.",
     "Who scored more points?"),
    ("{p1} is {n1} years old. {p2} is {n2} years old. {p3} is their neighbor.",
     "The age of {p1} is {n1} and the age of {p2} is {n2}. Their neighbor is {p3}.", "Who is older?"),
    ("{p1} ran {n1} kilometers. {p2} ran {n2} kilometers. {p3} cheered for them.",
     "A distance of {n1} kilometers was run by {p1}, and {n2} kilometers by {p2}. {p3} cheered for them.",
     "Who ran farther?"),
    ("{p1} paid {n1} dollars. {p2} paid {n2} dollars. {p3} paid nothing.",
     "The bill of {p1} came to {n1} dollars and the bill of {p2} came to {n2} dollars. Nothing was paid by {p3}.",
     "Who paid more?"),
    ("{p1} read {n1} pages. {p2} read {n2} pages. {p3} was asleep.",
     "Over the weekend {p1} got through {n1} pages and {p2} got through {n2} pages. {p3} was asleep.",
     "Who read more pages?"),
]
# F4 variable binding / state: (label kind, value kind, base, paraphrase, question, (op_base kind, text), (op_rel kind, text))
F4_T = [
    ("lower", "int", "Let {a} be {v1} and let {b} be {v2}. Then {op}. {p3} checks the result.",
     "First {a} is {v1} and {b} is {v2}. After that, {op}. The result is checked by {p3}.",
     "What is {a} now?", ("copy_b_a", "{a} is set equal to {b}"), ("copy_a_b", "{b} is set equal to {a}")),
    ("upper", "obj", "Box {a} holds a {v1} and box {b} holds a {v2}. Then {op}. {p3} is watching.",
     "Inside box {a} there is a {v1}, and inside box {b} there is a {v2}. Next, {op}. {p3} is watching.",
     "What is in box {a} now?", ("swap", "the two boxes swap their contents"), ("noop", "nothing is moved")),
    ("name", "obj", "{a} holds a {v1} and {b} holds a {v2}. Then {op}. {p3} is nearby.",
     "A {v1} is in the hands of {a}, and a {v2} is in the hands of {b}. Then {op}. Nearby stands {p3}.",
     "What does {a} hold now?", ("swap", "{a} and {b} trade items"), ("noop", "{a} and {b} keep their items")),
    ("lower", "int", "Variable {a} starts at {v1}; variable {b} starts at {v2}. Next, {op}. {p3} reads the code.",
     "Initially {a} holds {v1} and {b} holds {v2}. In the next step, {op}. The code is read by {p3}.",
     "What value does {a} hold at the end?", ("copy_b_a", "{a} is overwritten with the value of {b}"),
     ("copy_a_b", "{b} is overwritten with the value of {a}")),
    ("upper", "obj", "The {v1} is on shelf {a} and the {v2} is on shelf {b}. Afterwards, {op}. {p3} takes notes.",
     "Shelf {a} carries the {v1}, while shelf {b} carries the {v2}. Afterwards, {op}. Notes are taken by {p3}.",
     "What is on shelf {a} afterwards?", ("swap", "the items on the two shelves are exchanged"),
     ("noop", "the shelves stay untouched")),
    ("upper", "int", "Card {a} shows {v1} and card {b} shows {v2}. Then {op}. {p3} keeps the deck.",
     "The number on card {a} is {v1} and the number on card {b} is {v2}. Then {op}. The deck is kept by {p3}.",
     "What does card {a} show now?", ("copy_b_a", "card {a} is replaced by a copy of card {b}"),
     ("copy_a_b", "card {b} is replaced by a copy of card {a}")),
]


# ---------------------------------------------------------------- checkers (truth from world state, not text)
def check_f1(s):
    return s["bind"][s["p1"]]


def check_f2(s):
    return s["a1"] if s["fact"] == 1 else s["a2"]


def check_f3(s):
    return s["p1"] if s["n1"] > s["n2"] else s["p2"]


def check_f4(s):
    st = {s["a"]: s["v1"], s["b"]: s["v2"]}
    op = s["op"]
    if op == "swap":
        st[s["a"]], st[s["b"]] = st[s["b"]], st[s["a"]]
    elif op == "copy_b_a":
        st[s["a"]] = st[s["b"]]
    elif op == "copy_a_b":
        st[s["b"]] = st[s["a"]]
    elif op != "noop":
        raise ValueError(op)
    return st[s["a"]]


CHECKERS = {"F1": check_f1, "F2": check_f2, "F3": check_f3, "F4": check_f4}


def _render(fam, t, s, para):
    """Return (context, question) text for world state s rendered with template t."""
    if fam == "F1":
        _, base, alt, q = F1_T[t]
        ctx = (alt if para else base).format(p1=s["p1"], p2=s["p2"], p3=s["p3"], v1=s["bind"][s["p1"]],
                                             v2=s["bind"][s["p2"]])
        return ctx, q.format(p1=s["p1"])
    if fam == "F2":
        c1, c2, f1, f2, base, alt, q = F2_T[t]
        ctx = (alt if para else base).format(p=s["p"], p3=s["p3"], c1=c1, c2=c2, a1=s["a1"], a2=s["a2"],
                                             fact=f1 if s["fact"] == 1 else f2)
        return ctx, q.format(p=s["p"])
    if fam == "F3":
        base, alt, q = F3_T[t]
        return (alt if para else base).format(p1=s["p1"], p2=s["p2"], p3=s["p3"], n1=s["n1"], n2=s["n2"]), q
    _, _, base, alt, q, ob, orl = F4_T[t]
    optxt = (ob if s["op"] == ob[0] else orl)[1].format(a=s["a"], b=s["b"])
    ctx = (alt if para else base).format(a=s["a"], b=s["b"], v1=s["v1"], v2=s["v2"], p3=s["p3"], op=optxt)
    return ctx, q.format(a=s["a"])


def _sample_world(fam, t, rng):
    """Base state, relevant-edit state and candidate pair (unordered) for one world."""
    if fam == "F1":
        p1, p2, p3 = rng.sample(NAMES, 3)
        v1, v2 = rng.sample(F1_T[t][0], 2)
        base = {"p1": p1, "p2": p2, "p3": p3, "bind": {p1: v1, p2: v2}}
        rel = dict(base, bind={p1: v2, p2: v1})
        return base, rel, (v1, v2)
    if fam == "F2":
        p, p3 = rng.sample(NAMES, 2)
        a1, a2 = rng.sample(ACTS, 2)
        fact = rng.choice((1, 2))
        base = {"p": p, "p3": p3, "a1": a1, "a2": a2, "fact": fact}
        return base, dict(base, fact=3 - fact), (a1, a2)
    if fam == "F3":
        p1, p2, p3 = rng.sample(NAMES, 3)
        n1 = rng.randint(10, 90)
        n2 = rng.choice([n for n in range(3, 98) if n != n1])
        n2r = rng.randint(n1 + 1, 97) if n1 > n2 else rng.randint(3, n1 - 1)
        base = {"p1": p1, "p2": p2, "p3": p3, "n1": n1, "n2": n2}
        return base, dict(base, n2=n2r), (p1, p2)
    lab, val, _, _, _, ob, orl = F4_T[t]
    p3 = rng.choice(NAMES)
    pool = {"lower": LOWER_VARS, "upper": UPPER_LABELS, "name": [n for n in NAMES if n != p3]}[lab]
    a, b = rng.sample(pool, 2)
    if val == "int":
        v1, v2 = (str(x) for x in rng.sample(range(2, 100), 2))
    else:
        v1, v2 = rng.sample(OBJS, 2)
    base = {"a": a, "b": b, "v1": v1, "v2": v2, "p3": p3, "op": ob[0]}
    return base, dict(base, op=orl[0]), (v1, v2)


def _user_msg(ctx, q, opt_a, opt_b):
    return f"{ctx}\n{q}\nA. {opt_a}\nB. {opt_b}\n{ANSWER_SUFFIX}"


def chat_prompt(tok, user):
    return tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)


def _world_key(fam, t, s):
    return json.dumps([fam, t, s], sort_keys=True)


def generate_worlds(sizes=None):
    """Deterministic list of worlds. Each world -> 3 nodes (base, relevant, invariant) and 2 pairs.
    Pure python (no tokenizer); text-level output."""
    sizes = sizes or WORLDS_PER_FAMILY
    worlds = []
    for sc, split in enumerate(("fit", "dev", "heldout")):
        for fc, fam in enumerate(FAMILIES):
            rng = random.Random(GEN_SEED * 1000 + sc * 10 + fc)
            seen, seen_text = set(), set()
            temps = SPLIT_TEMPLATES[split]
            for i in range(sizes[split]):
                t = temps[i % len(temps)]
                while True:   # redraw until the world structure AND all three node texts are new in this split
                    base, rel, cands = _sample_world(fam, t, rng)
                    k = _world_key(fam, t, base)
                    flip = rng.random() < 0.5                    # per-world label<->meaning mapping
                    opt_a, opt_b = (cands[1], cands[0]) if flip else cands
                    inv_kind = "name_swap" if i % 2 == 0 else "paraphrase"
                    inv = dict(base)
                    if inv_kind == "name_swap":
                        taken = {v for v in base.values() if isinstance(v, str)} | set(base.get("bind", {}).keys())
                        inv["p3"] = rng.choice([n for n in NAMES if n not in taken])
                    texts = {}
                    for role, st, para in (("base", base, False), ("rel", rel, False),
                                           ("inv", inv, inv_kind == "paraphrase")):
                        ctx, q = _render(fam, t, st, para)
                        texts[role] = _user_msg(ctx, q, opt_a, opt_b)
                    if k not in seen and not (set(texts.values()) & seen_text):
                        seen.add(k)
                        seen_text.update(texts.values())
                        break
                chk = CHECKERS[fam]
                ans = {"base": chk(base), "rel": chk(rel), "inv": chk(inv)}
                assert ans["base"] != ans["rel"] and ans["base"] == ans["inv"], (fam, t, base)
                assert len(set(texts.values())) == 3
                worlds.append({"world_id": f"{split}-{fam}-{i:04d}", "split": split, "family": fam,
                               "template_id": f"{fam}-T{t}", "inv_kind": inv_kind, "options": [opt_a, opt_b],
                               "state": {"base": base, "rel": rel, "inv": inv},
                               "labels": {r: ("A" if a == opt_a else "B") for r, a in ans.items()},
                               "user": texts})
    return worlds


def generator_source_sha256():
    src = inspect.getsource(generate_worlds) + inspect.getsource(_sample_world) + inspect.getsource(_render) + \
        "".join(inspect.getsource(f) for f in CHECKERS.values()) + inspect.getsource(_user_msg) + \
        inspect.getsource(make_a4_copies)
    frozen = json.dumps([GEN_VERSION, GEN_SEED, A4_SEED, SYSTEM_PROMPT, ANSWER_SUFFIX, SPLIT_TEMPLATES, NAMES,
                         LOWER_VARS, UPPER_LABELS, OBJS, ACTS, F1_T, F2_T, F3_T, F4_T])
    return hashlib.sha256((src + frozen).encode()).hexdigest()


def build_dataset(tok, smoke=False):
    """Tokenize worlds into nodes/pairs. Returns dict with nodes, pairs, label ids."""
    worlds = generate_worlds(SMOKE_WORLDS_PER_FAMILY if smoke else WORLDS_PER_FAMILY)
    label_ids = [tok.convert_tokens_to_ids(l) for l in LABELS]
    nodes, pairs = [], []
    for w in worlds:
        idx = {}
        for role in ("base", "rel", "inv"):
            text = chat_prompt(tok, w["user"][role])
            ids = tok(text, add_special_tokens=False).input_ids
            idx[role] = len(nodes)
            nodes.append({"idx": len(nodes), "node_id": hashlib.sha256(text.encode()).hexdigest()[:20],
                          "world_id": w["world_id"], "split": w["split"], "family": w["family"],
                          "template_id": w["template_id"], "role": role, "label": w["labels"][role],
                          "text": text, "ids": ids})
        for et, role in (("relevant", "rel"), ("invariant", "inv")):
            pairs.append({"idx": len(pairs), "pair_id": f"{w['world_id']}:{et[:3]}", "world_id": w["world_id"],
                          "split": w["split"], "family": w["family"], "template_id": w["template_id"],
                          "edit_type": et, "inv_kind": w["inv_kind"] if et == "invariant" else None,
                          "minus": idx["base"], "plus": idx[role]})
    ds = {"worlds": worlds, "nodes": nodes, "pairs": pairs, "label_ids": label_ids}
    make_a4_copies(ds, tok)
    return ds


def make_a4_copies(ds, tok):
    """A4 placebo endpoints: for fit pair j (in fit order), source endpoint = minus if j even else plus;
    copy = source token sequence with ONE random user-content token (never an option letter) replaced by a
    uniformly random non-special token. Frozen seed A4_SEED (not a run seed)."""
    rng = random.Random(A4_SEED)
    special = set(tok.all_special_ids)
    vmax = min(special) if special else len(tok)
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    banned_text = {"A", "B", " A", " B", "A.", "B."}
    fit_pairs = [p for p in ds["pairs"] if p["split"] == "fit"]
    ds["a4"] = {}
    for j, p in enumerate(fit_pairs):
        src = ds["nodes"][p["minus"] if j % 2 == 0 else p["plus"]]
        ids = src["ids"]
        starts = [i for i, x in enumerate(ids) if x == im_start]
        u0 = starts[1] + 3                      # skip '<|im_start|>', 'user', '\n'
        u1 = ids.index(im_end, u0)
        cand = [i for i in range(u0, u1) if tok.decode([ids[i]]) not in banned_text]
        pos = rng.choice(cand)
        while True:
            new = rng.randrange(vmax)
            if new != ids[pos] and tok.decode([new]) not in banned_text:
                break
        nid = list(ids)
        nid[pos] = new
        node = {"idx": len(ds["nodes"]), "node_id": hashlib.sha256(json.dumps(nid).encode()).hexdigest()[:20],
                "world_id": src["world_id"], "split": "fit", "family": src["family"],
                "template_id": src["template_id"], "role": "a4copy", "label": None, "text": None, "ids": nid,
                "a4_source": src["idx"], "a4_pos": pos, "a4_old": ids[pos], "a4_new": new}
        ds["nodes"].append(node)
        ds["a4"][p["idx"]] = (src["idx"], node["idx"])


def dataset_hashes(ds):
    text = [[n["node_id"], n["text"], n["label"]] for n in ds["nodes"] if n["role"] != "a4copy"]
    full = [[n["node_id"], n["ids"], n["label"], n["role"]] for n in ds["nodes"]]
    pairs = [[p["pair_id"], p["minus"], p["plus"], p["edit_type"]] for p in ds["pairs"]]
    h = lambda o: hashlib.sha256(json.dumps(o).encode()).hexdigest()
    return {"dataset_text_sha256": h([text, pairs]), "dataset_tokens_sha256": h([full, pairs, ds["label_ids"],
                                                                                sorted(ds["a4"].items())])}


def dataset_manifest(ds, tok_name):
    cnt = {}
    for p in ds["pairs"]:
        k = f"{p['split']}/{p['family']}/{p['edit_type']}"
        cnt[k] = cnt.get(k, 0) + 1
    split_pairs = {s: sum(1 for p in ds["pairs"] if p["split"] == s) for s in ("fit", "dev", "heldout")}
    m = {"generator_version": GEN_VERSION, "generator_seed": GEN_SEED, "a4_seed": A4_SEED,
         "generator_source_sha256": generator_source_sha256(), "tokenizer": tok_name,
         "system_prompt": SYSTEM_PROMPT, "answer_suffix": ANSWER_SUFFIX, "labels": LABELS,
         "label_token_ids": ds["label_ids"], "families": FAMILY_NAMES,
         "templates_by_split": {s: [f"{f}-T{t}" for f in FAMILIES for t in ts] for s, ts in SPLIT_TEMPLATES.items()},
         "invariant_kinds": ["name_swap (irrelevant distractor name replaced)", "paraphrase (template alt phrasing)"],
         "rules": {"relevant": "single controlled state change; checker label flips (A<->B)",
                   "invariant": "name swap or paraphrase; checker label unchanged",
                   "answer": "first assistant token, 'A' or 'B'; option order randomised per world",
                   "a4": "one random non-letter user-content token replaced by a random non-special token"},
         "pairs_per_split": split_pairs, "pair_counts": cnt, "n_nodes": len(ds["nodes"]),
         "n_a4_copies": len(ds["a4"])}
    m.update(dataset_hashes(ds))
    return m


def preflight_p1(ds, tok):
    """P1: single-token labels at the answer position for every prompt; no world/template/node id shared
    across splits."""
    la, lb = ds["label_ids"]
    single = all(len(tok(l, add_special_tokens=False).input_ids) == 1 for l in LABELS) and la != lb
    bad = []
    for n in ds["nodes"]:
        if n["text"] is None:
            continue
        for l, lid in zip(LABELS, (la, lb)):
            if tok(n["text"] + l, add_special_tokens=False).input_ids != n["ids"] + [lid]:
                bad.append(n["node_id"])
    sets = {}
    for key in ("world_id", "template_id", "node_id"):
        per = {s: {n[key] for n in ds["nodes"] if n["split"] == s and n["role"] != "a4copy"} for s in
               ("fit", "dev", "heldout")}
        sets[key] = {f"{a}&{b}": len(per[a] & per[b]) for a, b in (("fit", "dev"), ("fit", "heldout"),
                                                                     ("dev", "heldout"))}
    norm = {s: {" ".join(n["text"].lower().split()) for n in ds["nodes"] if n["split"] == s and n["text"]}
            for s in ("fit", "dev", "heldout")}
    text_overlap = len(norm["fit"] & norm["heldout"]) + len(norm["fit"] & norm["dev"]) + len(norm["dev"] & norm["heldout"])
    dup_nodes = len(ds["nodes"]) - len({n["node_id"] for n in ds["nodes"]})
    ok = single and not bad and all(v == 0 for d in sets.values() for v in d.values()) and text_overlap == 0 \
        and dup_nodes == 0
    return {"passed": bool(ok), "labels_single_token": bool(single), "label_ids": [la, lb],
            "prompts_failing_prefix_check": len(bad), "cross_split_overlap": sets,
            "cross_split_text_overlap": text_overlap, "duplicate_node_ids": dup_nodes}


# ============================================================================ 2. arm edge structures
def fit_subset(n_fit, n_sub, seed):
    """Seed-controlled 900-of-1024 fit subset, in seed-controlled visiting order."""
    rng = random.Random(seed * 1000 + 1)
    sub = rng.sample(range(n_fit), n_sub)
    return sub


def _quantile_bins(vals, q):
    """Equal-count bins (rank-based, ties broken by position) -> bin index per element."""
    order = sorted(range(len(vals)), key=lambda i: (vals[i], i))
    out = [0] * len(vals)
    for r, i in enumerate(order):
        out[i] = min(q - 1, r * q // len(vals))
    return out


def shuffle_partners(fit_pairs, sub, tD, plen, seed, max_tries=20000):
    """A3 permutation over the fit subset: partners (x+) shuffled within family x teacher-|D| quintile x
    length tercile (nested: quintile within family, tercile within family-quintile). Derangement; never
    re-creates a pair from the same world. Returns dict j -> j' (fit-pair positions)."""
    rng = random.Random(seed * 1000 + 2)
    strata = {}
    for fam in FAMILIES:
        js = [j for j in sub if fit_pairs[j]["family"] == fam]
        if not js:
            continue
        qb = _quantile_bins([abs(tD[j]) for j in js], 5)
        for qi in range(5):
            jq = [j for j, b in zip(js, qb) if b == qi]
            if not jq:
                continue
            tb = _quantile_bins([plen[j] for j in jq], 3)
            for ti in range(3):
                jt = [j for j, b in zip(jq, tb) if b == ti]
                if jt:
                    strata[(fam, qi, ti)] = jt
    perm, info = {}, {"n_strata": len(strata), "singleton_strata": 0, "fallback_strata": 0}
    for key in sorted(strata):
        js = strata[key]
        if len(js) == 1:
            perm[js[0]] = js[0]
            info["singleton_strata"] += 1
            continue
        best = None
        for _ in range(max_tries):
            tgt = js[:]
            rng.shuffle(tgt)
            if all(a != b and fit_pairs[a]["world_id"] != fit_pairs[b]["world_id"] for a, b in zip(js, tgt)):
                best = tgt
                break
        if best is None:  # Sattolo cycle: guaranteed derangement (same-world collisions possible, counted)
            info["fallback_strata"] += 1
            best = js[1:] + js[:1]
        for a, b in zip(js, best):
            perm[a] = b
    info["fixed_points"] = sum(1 for a, b in perm.items() if a == b)
    info["same_world"] = sum(1 for a, b in perm.items() if a != b and
                             fit_pairs[a]["world_id"] == fit_pairs[b]["world_id"])
    return perm, info


# ============================================================================ 3. margins / losses
def _pad_right(seqs, pad_id=0):
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return x, torch.tensor([len(s) - 1 for s in seqs])


def answer_logits(model, seqs, device):
    """fp32 logits at the last prompt position (first assistant token). Right padding + causal mask means
    padded positions never influence real ones; lm_head is applied only to the needed rows."""
    x, last = _pad_right(seqs)
    h = model.model(input_ids=x.to(device)).last_hidden_state
    h = h[torch.arange(len(seqs), device=h.device), last.to(h.device)]
    return model.lm_head(h).float()


def seq_logits(model, x, device):
    h = model.model(input_ids=x.to(device)).last_hidden_state
    return model.lm_head(h).float()


def topk_cache(z, k):
    lp = torch.log_softmax(z.float(), -1)
    v, i = lp.topk(k, -1)
    lres = lp.scatter(-1, i, float("-inf")).logsumexp(-1)
    return i.to(torch.int32).cpu(), v.cpu(), lres.cpu()


def bucket_kl(z, t_idx, t_lp, t_lres):
    """KL(p_teacher || p_student) with teacher top-k + one residual-mass bucket (named approximation).
    Returns per-row KL and the student log-probs."""
    lq = torch.log_softmax(z.float(), -1)
    t_idx = t_idx.long()
    lq_top = lq.gather(-1, t_idx)
    lq_rest = lq.scatter(-1, t_idx, float("-inf")).logsumexp(-1)
    rt = t_lres.exp()
    res = torch.where(rt > 0, rt * (t_lres - lq_rest), torch.zeros_like(rt))
    kl = (t_lp.exp() * (t_lp - lq_top)).sum(-1) + res
    return kl, lq


@torch.no_grad()
def _gumbel_sample(lq, dgen):
    """One sample per row from softmax(lq) (Gumbel-max), on lq's device with a seeded generator."""
    u = torch.rand(lq.shape, generator=dgen, device=lq.device).clamp_(1e-20, 1.0)
    return (lq.detach() - torch.log(-torch.log(u))).argmax(-1, keepdim=True)


def huber(x, h=1.0):
    ax = x.abs()
    return torch.where(ax <= h, 0.5 * x * x, h * (ax - 0.5 * h))


# ============================================================================ 4. Solver A
class Objective:
    """L = lamK * KL + lamA * anchor + lamD * diff over one 'batch spec':
       endpoints: list of node indices; edges: list of (pos_minus, pos_plus, D_teacher); ord_rows: window idx.
    KL is the pooled mean over (answer positions of endpoints) + (all positions of ordinary windows)."""

    def __init__(self, model, nodes, label_ids, tm, ttop, otop, ord_ids, lam, device, ep_chunk, ord_chunk,
                 counters):
        self.model, self.nodes, self.tm, self.ttop, self.otop = model, nodes, tm, ttop, otop
        self.label_ids = label_ids
        self.ord_ids, self.lam, self.device = ord_ids, lam, device
        self.ep_chunk, self.ord_chunk, self.c = ep_chunk, ord_chunk, counters

    def _count(self, kind, ntok):
        self.c[kind + "_calls"] = self.c.get(kind + "_calls", 0) + 1
        self.c[kind + "_tokens"] = self.c.get(kind + "_tokens", 0) + int(ntok)

    def _ep_forward(self, eps):
        seqs = [self.nodes[e]["ids"] for e in eps]
        z = answer_logits(self.model, seqs, self.device)
        ti = self.ttop[0][eps].to(z.device)
        tl = self.ttop[1][eps].to(z.device)
        tr = self.ttop[2][eps].to(z.device)
        kl, lq = bucket_kl(z, ti, tl, tr)
        la, lb = self.label_ids
        return z[:, la] - z[:, lb], kl, lq

    def _ord_forward(self, rows):
        x = self.ord_ids[rows]
        z = seq_logits(self.model, x, self.device)
        z = z.reshape(-1, z.shape[-1])
        ti = self.otop[0][rows].reshape(-1, self.otop[0].shape[-1]).to(z.device)
        tl = self.otop[1][rows].reshape(-1, self.otop[1].shape[-1]).to(z.device)
        tr = self.otop[2][rows].reshape(-1).to(z.device)
        kl, lq = bucket_kl(z, ti, tl, tr)
        return kl, lq

    def margin_terms(self, m, eps, edges):
        lamK, lamA, lamD = self.lam
        mt = torch.tensor([self.tm[e] for e in eps], dtype=torch.float32, device=m.device)
        anchor = huber(m - mt).mean()
        if edges:
            im = torch.tensor([a for a, _, _ in edges], device=m.device)
            ip = torch.tensor([b for _, b, _ in edges], device=m.device)
            D = torch.tensor([d for _, _, d in edges], dtype=torch.float32, device=m.device)
            sig = torch.clamp(D.abs(), min=1.0)
            u = (m[ip] - m[im] - D) / sig
            diff = huber(u).mean()
        else:
            u, sig, im, ip, diff = None, None, None, None, torch.zeros((), device=m.device)
        return anchor, diff, (mt, u, sig, im, ip)

    @torch.no_grad()
    def loss(self, eps, edges, rows, kind="accept"):
        lamK, lamA, lamD = self.lam
        ms, kls = [], []
        for i in range(0, len(eps), self.ep_chunk):
            ch = eps[i:i + self.ep_chunk]
            m, kl, _ = self._ep_forward(ch)
            self._count(kind + "_fwd", sum(len(self.nodes[e]["ids"]) for e in ch))
            ms.append(m)
            kls.append(kl)
        m = torch.cat(ms)
        kl_sum, n_kl = torch.cat(kls).sum(), len(eps)
        for i in range(0, len(rows), self.ord_chunk):
            r = rows[i:i + self.ord_chunk]
            kl, _ = self._ord_forward(r)
            self._count(kind + "_fwd", self.ord_ids[r].numel())
            kl_sum, n_kl = kl_sum + kl.sum(), n_kl + kl.numel()
        anchor, diff, _ = self.margin_terms(m, eps, edges)
        KL = kl_sum / n_kl
        L = lamK * KL + lamA * anchor + lamD * diff
        return {"L": float(L), "KL": float(KL), "anchor": float(anchor), "diff": float(diff)}, m

    def grad_and_probe(self, params, eps, edges, rows, gens, loss_scale):
        """Exact gradient g of L wrt params, and one Rademacher/MC Gauss-Newton probe P with E[P^2] = diag GN.
        Pass 1 (no grad) gets all endpoint margins; margin-coupled terms are linear in m, so per-chunk
        backward of sum_k a_k m_k (a = dL/dm) gives the exact gradient."""
        lamK, lamA, lamD = self.lam
        dev = self.device
        with torch.no_grad():
            ms = []
            for i in range(0, len(eps), self.ep_chunk):
                ch = eps[i:i + self.ep_chunk]
                ms.append(self._ep_forward(ch)[0])
                self._count("grad_nograd_fwd", sum(len(self.nodes[e]["ids"]) for e in ch))
            m0 = torch.cat(ms)
        n_kl = len(eps) + self.ord_ids[rows].numel()
        mleaf = m0.detach().clone().requires_grad_(True)
        anchor, diff, (mt, u, sig, im, ip) = self.margin_terms(mleaf, eps, edges)
        a = torch.autograd.grad(lamA * anchor + lamD * diff, mleaf, allow_unused=True)[0]
        a = torch.zeros_like(m0) if a is None else a.detach()
        # GN probe coefficients (Huber'' = 1 inside |r|<=1, 0 outside)
        e = (m0 - mt)
        gen, dgen = gens
        vA = (torch.randint(0, 2, e.shape, generator=gen, device="cpu").float() * 2 - 1).to(dev)
        b = vA * math.sqrt(lamA / len(eps)) * (e.abs() <= 1).float()
        if edges and lamD > 0:
            uu = u.detach()
            vD = (torch.randint(0, 2, uu.shape, generator=gen, device="cpu").float() * 2 - 1).to(dev)
            w = vD * math.sqrt(lamD / len(edges)) * (uu.abs() <= 1).float() / sig
            b = b.index_add(0, ip, w).index_add(0, im, -w)
        cK = math.sqrt(lamK / n_kl)
        G = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        P = [torch.zeros_like(p, dtype=torch.float32) for p in params]

        def harvest(buf):
            ok = True
            for i, p in enumerate(params):
                if p.grad is not None:
                    g = p.grad.float() / loss_scale
                    ok &= bool(torch.isfinite(g).all())
                    buf[i] += g
                    p.grad = None
            return ok

        finite = True
        for i in range(0, len(eps), self.ep_chunk):
            ch = eps[i:i + self.ep_chunk]
            m, kl, lq = self._ep_forward(ch)
            self._count("grad_fwd", sum(len(self.nodes[x]["ids"]) for x in ch))
            s1 = (a[i:i + len(ch)] * m).sum() + (lamK / n_kl) * kl.sum()
            y = _gumbel_sample(lq, dgen)
            vK = (torch.randint(0, 2, (len(ch),), generator=gen).float() * 2 - 1).to(lq.device)
            s2 = (b[i:i + len(ch)] * m).sum() + cK * (vK * lq.gather(-1, y).squeeze(-1)).sum()
            (s1 * loss_scale).backward(retain_graph=True)
            finite &= harvest(G)
            (s2 * loss_scale).backward()
            finite &= harvest(P)
            self._count("bwd", 2 * sum(len(self.nodes[x]["ids"]) for x in ch))
        for i in range(0, len(rows), self.ord_chunk):
            r = rows[i:i + self.ord_chunk]
            kl, lq = self._ord_forward(r)
            self._count("grad_fwd", self.ord_ids[r].numel())
            s1 = (lamK / n_kl) * kl.sum()
            y = _gumbel_sample(lq, dgen)
            vK = (torch.randint(0, 2, (lq.shape[0],), generator=gen).float() * 2 - 1).to(lq.device)
            s2 = cK * (vK * lq.gather(-1, y).squeeze(-1)).sum()
            (s1 * loss_scale).backward(retain_graph=True)
            finite &= harvest(G)
            (s2 * loss_scale).backward()
            finite &= harvest(P)
            self._count("bwd", 2 * self.ord_ids[r].numel())
        return G, P, finite


def block_linears(model, li, names):
    from qv02.lm import _get
    return [_get(model.model.layers[li], n) for n in names]


def set_weights_from_codes(model, codes, group, names, layers=None):
    """weight := dequant_groups(Q,S,Z) cast to the module dtype (bit-identical to the packed/unpacked path)."""
    from qv02.lm import dequant_groups, _get
    for li in (layers if layers is not None else range(len(model.model.layers))):
        for n in names:
            Q, S, Z = codes[f"{li}.{n}"]
            lin = _get(model.model.layers[li], n)
            W = dequant_groups(Q.float().to(lin.weight.device), S.float().to(lin.weight.device),
                               Z.float().to(lin.weight.device), group)
            lin.weight.data = W.to(lin.weight.dtype)


def codes_sha(codes):
    h = hashlib.sha256()
    for k in sorted(codes):
        h.update(k.encode())
        h.update(codes[k][0].to(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def run_solver(model, codes, obj, cfg, plan, seed, names, group, log=print):
    """V3.1 Solver A with the preregistered budget. codes: {name: (Q uint8 cpu, S fp32, Z uint8)} - modified
    in place. plan(r) -> (grad endpoints, grad edges, grad ord rows, acc endpoints, acc edges, acc ord rows).
    Each proposal batch: 1 gradient+GN estimate, K best negative-score legal +-1 moves (disjoint coordinates),
    accept iff L_trial <= L_current on the rotating accept subset; on rejection K halves for the next
    proposal batch of the same block (reset to K0 for every block visit)."""
    dev = obj.device
    nL = len(model.model.layers)
    maxq = 2 ** cfg["bits"] - 1
    for p in model.parameters():
        p.requires_grad_(False)
    trace, r = [], 0
    gens = (torch.Generator().manual_seed(seed * 1000 + 4),
            torch.Generator(device=dev).manual_seed(seed * 1000 + 5))
    for sweep in range(cfg["sweeps"]):
        for li in range(nL):
            lins = block_linears(model, li, names)
            nW = sum(l.weight.numel() for l in lins)
            K0 = int(min(cfg["K_max"], max(1, math.floor(cfg["K_frac"] * nW))))
            K = K0
            Qs = [codes[f"{li}.{n}"][0].to(dev).long() for n in names]
            Ses = [codes[f"{li}.{n}"][1].to(dev).float().repeat_interleave(group, 1) for n in names]
            Zes = [codes[f"{li}.{n}"][2].to(dev).float().repeat_interleave(group, 1) for n in names]
            for pb in range(cfg["proposals"]):
                ge, gd, gr, ae, ad, ar = plan(r)
                params = [l.weight for l in lins]
                for p in params:
                    p.requires_grad_(True)
                G, P, finite = obj.grad_and_probe(params, ge, gd, gr, gens, cfg["loss_scale"])
                for p in params:
                    p.requires_grad_(False)
                    p.grad = None
                rec = {"r": r, "sweep": sweep, "layer": li, "proposal": pb, "K": K, "finite_grad": finite}
                cur, _ = obj.loss(ae, ad, ar)
                if not finite:
                    trial = cur
                    rec.update(n_moves=0, accepted=False, L_cur=cur["L"], L_trial=cur["L"], skipped="nonfinite")
                    obj.loss(ae, ad, ar)  # keep pass counts identical to a normal proposal
                    trace.append(rec)
                    r += 1
                    K = max(1, K // 2)
                    continue
                scores, dirs = [], []
                for g, pp, Q, Se in zip(G, P, Qs, Ses):
                    h = pp * pp
                    quad = 0.5 * h * Se * Se
                    up = g * Se + quad
                    dn = -g * Se + quad
                    up = torch.where(Q >= maxq, torch.full_like(up, float("inf")), up)
                    dn = torch.where(Q <= 0, torch.full_like(dn, float("inf")), dn)
                    best = torch.minimum(up, dn)
                    scores.append(best.flatten())
                    dirs.append(torch.where(up <= dn, 1, -1).flatten())
                allsc = torch.cat(scores)
                k = min(K, allsc.numel())
                vals, idx = torch.topk(allsc, k, largest=False)
                keep = vals < 0
                idx = idx[keep]
                offs = np.cumsum([0] + [s.numel() for s in scores])
                saved = []
                for t, (lin, Q, Se, Ze, d) in enumerate(zip(lins, Qs, Ses, Zes, dirs)):
                    lo, hi = int(offs[t]), int(offs[t + 1])
                    sel = idx[(idx >= lo) & (idx < hi)] - lo
                    if sel.numel() == 0:
                        saved.append(None)
                        continue
                    Qf, Wf = Q.view(-1), lin.weight.data.view(-1)
                    saved.append((sel, Qf[sel].clone(), Wf[sel].clone()))
                    Qf[sel] = Qf[sel] + d[sel]
                    Wf[sel] = (Se.view(-1)[sel] * (Qf[sel].float() - Ze.view(-1)[sel])).to(Wf.dtype)
                trial, _ = obj.loss(ae, ad, ar)
                acc = trial["L"] <= cur["L"]
                if not acc:
                    for lin, Q, sv in zip(lins, Qs, saved):
                        if sv is None:
                            continue
                        sel, q0, w0 = sv
                        Q.view(-1)[sel] = q0
                        lin.weight.data.view(-1)[sel] = w0
                rec.update(n_moves=int(idx.numel()), accepted=bool(acc), L_cur=cur["L"], L_trial=trial["L"],
                           cur=cur, trial=trial, min_score=float(vals[0]) if vals.numel() else None)
                trace.append(rec)
                if not acc:
                    K = max(1, K // 2)
                r += 1
            for n, Q in zip(names, Qs):
                q, S, Z = codes[f"{li}.{n}"]
                codes[f"{li}.{n}"] = (Q.to(torch.uint8).cpu(), S, Z)
            if log:
                acc_n = sum(t["accepted"] for t in trace if t["layer"] == li and t["sweep"] == sweep)
                log(f"  sweep {sweep} layer {li}: accepted {acc_n}/{cfg['proposals']} (K0={K0})")
    return trace


# ============================================================================ 5. bytes and statistics
def bytes_audit(model, codes, names, bits, group, path, probe_fn):
    """Serialize packed codes/scales/zeros (Z03 layout: '<li>.<linear>.<codes|scales|zeros|shape>'),
    reload, check codes + dequantized weights bit-equal and probe outputs identical pre/post reload."""
    from safetensors.torch import save_file, load_file
    from qv02.lm import pack_layer, unpack_bits, unpack_layer, _get
    import os
    from qv02.evidence import sha256_file
    pre = probe_fn()
    tensors, comp = {}, {"codes": 0, "scales": 0, "zeros": 0, "shape": 0}
    hs = {k: hashlib.sha256() for k in comp}
    for name in sorted(codes):
        Q, S, Z = codes[name]
        p = pack_layer(Q, S, Z, bits)
        for k, v in p.items():
            tensors[f"{name}.{k}"] = v.contiguous()
            comp[k] += v.numel() * v.element_size()
            hs[k].update(v.cpu().numpy().tobytes())
    save_file(tensors, path)
    fsize = os.path.getsize(path)
    sha = sha256_file(path)
    loaded = load_file(path)
    codes_eq, w_eq, n = True, True, 0
    for name in sorted(codes):
        Q, S, Z = codes[name]
        d = {k: loaded[f"{name}.{k}"] for k in ("codes", "scales", "zeros", "shape")}
        o, i = d["shape"].tolist()
        q2 = unpack_bits(d["codes"], bits, o * i).view(o, i)
        codes_eq &= torch.equal(q2.to(torch.uint8), Q.to(torch.uint8).cpu())
        li, ln = name.split(".", 1)
        lin = _get(model.model.layers[int(li)], ln)
        Wd = unpack_layer(d, bits, group).to(lin.weight.device).to(lin.weight.dtype)
        w_eq &= torch.equal(Wd, lin.weight.data)
        lin.weight.data = Wd  # outputs below come from the reloaded tensors
        n += 1
    post = probe_fn()
    os.remove(path)
    return {"file_bytes": fsize, "file_sha256": sha, "component_bytes": comp,
            "component_sha256": {k: h.hexdigest() for k, h in hs.items()},
            "tensor_bytes": sum(comp.values()), "header_bytes": fsize - sum(comp.values()),
            "n_linears": n, "reload_codes_equal": bool(codes_eq), "reload_weights_bit_equal": bool(w_eq),
            "reload_max_abs_output_diff": float((pre - post).abs().max()), "reload_outputs_identical": bool(torch.equal(pre, post))}


def boot_idx(n, B=10000, seed=12345):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def pct_ci(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def ratio_R(a2, ctrl, B=10000, seed=12345):
    """R = 1 - mean(a2)/mean(ctrl) over clusters, paired cluster bootstrap percentile CI."""
    a2, ctrl = np.asarray(a2, float), np.asarray(ctrl, float)
    n = a2.size
    if n == 0:
        return {"R": float("nan"), "ci": [float("nan")] * 2, "n_clusters": 0}
    with np.errstate(divide="ignore", invalid="ignore"):
        R = 1 - a2.mean() / ctrl.mean()
        idx = boot_idx(n, B, seed)
        Rb = 1 - a2[idx].mean(1) / ctrl[idx].mean(1)
    return {"R": float(R), "ci": pct_ci(Rb), "n_clusters": int(n), "mean_a2": float(a2.mean()),
            "mean_ctrl": float(ctrl.mean())}


def mean_diff(x, y, B=10000, seed=12345):
    """mean(x - y) over clusters with paired cluster-bootstrap percentile CI."""
    d = np.asarray(x, float) - np.asarray(y, float)
    if d.size == 0:
        return {"diff": float("nan"), "ci": [float("nan")] * 2, "n_clusters": 0}
    idx = boot_idx(d.size, B, seed)
    return {"diff": float(d.mean()), "ci": pct_ci(d[idx].mean(1)), "n_clusters": int(d.size)}
