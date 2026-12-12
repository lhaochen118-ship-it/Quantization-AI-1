"""Intervention-graph data engine (plan §05). Deterministic programmatic worlds with machine-checked truth.

Families: F1 relational lookup, F2 boolean rule entailment, F3 integer comparison, F4 state transitions / bindings.
Each world = 4 prompts (nodes): base, relevant edit (checker label flips), nuisance edit (label unchanged),
paraphrase (question reworded; label unchanged). 3 oriented edges: base->rel ('relevant'), base->nui ('nuisance'),
base->para ('paraphrase').
Templates: 3 context phrasings x 3 question forms = 9 template ids per family. Split assignment is by SHA-256 rank of
"<family>:<template_id>" within the family: ranks 0-3 fit, 4-5 dev, 6-7 mech (mechanism holdout), 8 test (final; locked).
World ids hash (seed, family, template, split, index) so no world / node / template crosses splits.
The final-test split is never generated unless allow_final_test=True (never in Wave 1)."""
import json
import numpy as np

from .common import sha16, stable_int

GENERATOR_VERSION = "v2-2026-12-12"  # v2: F2 OR-rule wording, F3/F4 redesigned (fit/dev evidence only; PREREG v1.2)
FAMILIES = ("F1", "F2", "F3", "F4")
SPLITS = ("fit", "dev", "mech", "test")
N_TEMPLATES = 9
_RANK_SPLIT = ["fit"] * 4 + ["dev"] * 2 + ["mech"] * 2 + ["test"]

NAMES = ["Alice", "Bruno", "Chen", "Dara", "Elif", "Farah", "Goran", "Hana", "Ivan", "Jonas", "Kira", "Lena", "Mateo",
         "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tara", "Umar", "Vera", "Wen", "Ximena", "Yusuf", "Zoe"]
CITIES = ["Paris", "Lima", "Oslo", "Cairo", "Delhi", "Quito", "Seoul", "Rome", "Accra", "Hanoi", "Perth", "Riga",
          "Tunis", "Dakar", "Kyoto", "Porto"]
COLORS = ["red", "blue", "green", "yellow", "white", "black", "purple", "orange"]
WEATHER = ["sunny", "rainy", "cloudy", "windy", "foggy"]
VARS = ["a", "b", "c", "d", "m", "n", "p", "r", "t", "x", "y"]
FILLER = ["The hall was quiet that day.", "A clock ticked on the wall.", "Someone left a cup on the table.",
          "The lights were dim.", "A bird sang outside.", "The floor had just been cleaned."]


def template_split(family, tid):
    keys = sorted(range(N_TEMPLATES), key=lambda t: sha16(f"{family}:{t}"))
    return _RANK_SPLIT[keys.index(tid)]


def templates_for(split):
    return [(f, t) for f in FAMILIES for t in range(N_TEMPLATES) if template_split(f, t) == split]


def _pick(rng, pool, k):
    return [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]


# ---------------------------------------------------------------------------------------- family generators
# Each returns dict(states=[base, rel, nui], render=fn(state, para)->(context, question, opts, correct_idx))
# with a checker `solve(state)` giving the option index; asserts verify relevant flips / nuisance keeps.

def _yn(ans_yes):
    return ["yes", "no"], (0 if ans_yes else 1)


def gen_F1(rng, p, q):
    people = _pick(rng, NAMES, 4)
    cities = _pick(rng, CITIES, 6)
    st = {"home": {n: c for n, c in zip(people, cities[:4])}, "target": people[0], "probe": cities[0] if rng.random() < .5 else cities[1],
          "alt": cities[4], "spare": cities[5]}
    phr = ["{n} lives in {c}.", "The home city of {n} is {c}.", "Records show that {n} resides in {c}."][p]

    def solve(s):
        if q == 1:
            return 0 if s["home"][s["target"]] == s["opts"][0] else 1
        return 0 if s["home"][s["target"]] == s["probe"] else 1

    def render(s, para):
        ctx = " ".join(phr.format(n=n, c=c) for n, c in s["home"].items())
        t = s["target"]
        if q == 0:
            qs = [f"Does {t} live in {s['probe']}?", f"Is it true that {t}'s home is {s['probe']}?"][para]
            return ctx, qs, ["yes", "no"], solve(s)
        if q == 1:
            qs = [f"Which city does {t} live in?", f"In which city is {t}'s home?"][para]
            return ctx, qs, list(s["opts"]), solve(s)
        qs = [f"Is {s['probe']} the city where {t} lives?", f"Would we find {t} living in {s['probe']}?"][para]
        return ctx, qs, ["yes", "no"], solve(s)

    import copy
    base = copy.deepcopy(st)
    t = base["target"]
    if q == 1:
        other = base["alt"]
        o = [base["home"][t], other]
        if rng.random() < .5:
            o = o[::-1]
        base["opts"] = o
        rel = copy.deepcopy(base)
        rel["home"][t] = other
    else:
        base["probe"] = base["home"][t] if rng.random() < .5 else base["alt"]
        rel = copy.deepcopy(base)
        rel["home"][t] = base["alt"] if base["home"][t] == base["probe"] else base["probe"]
    nui = copy.deepcopy(base)
    nui["home"][people[2]] = base["spare"]
    return dict(states=[base, rel, nui], render=render, solve=solve)


def gen_F2(rng, p, q):
    import copy
    name, other = _pick(rng, NAMES, 2)
    color = _pick(rng, COLORS, 1)[0]
    rule_or = False  # v2: all rules have AND semantics (fit: OR-rule template eligibility 0.0-0.2 for the 1.5B teacher)
    rule = ["A visitor may enter only if their ticket is OPEN and they carry a badge.",
            "Entry is granted when the ticket status is OPEN and the visitor has a badge; otherwise entry is refused.",
            "A visitor is refused if their ticket is CLOSED or if they do not carry a badge; every other visitor may enter."][p]

    def solve(s):
        ok = (s["open"] or s["badge"]) if rule_or else (s["open"] and s["badge"])
        return 0 if ok == s["opt_allowed_first"] else 1

    def render(s, para):
        facts = (f"{rule} {s['name']}'s ticket status: {'OPEN' if s['open'] else 'CLOSED'}. "
                 f"{s['name']} {'carries' if s['badge'] else 'does not carry'} a badge. "
                 f"{s['other']} wears a {s['color']} coat. The weather is {s['weather']}.")
        qs = [[f"Can {s['name']} enter?", f"Is {s['name']} able to go in?"],
              [f"Is {s['name']} allowed to enter?", f"Does the rule permit {s['name']} to enter?"],
              [f"Will the guard let {s['name']} in?", f"Should the guard admit {s['name']}?"]][q][para]
        opts = ["allowed", "denied"] if s["opt_allowed_first"] else ["denied", "allowed"]
        return facts, qs, opts, solve(s)

    o, b = bool(rng.random() < .5), bool(rng.random() < .5)
    if not rule_or and not o and not b:
        o = True  # AND rule: ensure a single premise flip changes the outcome
    if rule_or and o and b:
        b = False  # OR rule: same requirement
    base = {"name": name, "other": other, "color": color, "weather": _pick(rng, WEATHER, 1)[0], "open": o, "badge": b,
            "opt_allowed_first": bool(rng.random() < .5)}
    rel = copy.deepcopy(base)
    # flip the premise that decides the outcome (exactly-one-differing premise, else random)
    if (rule_or and (o or b)) or (not rule_or and not (o and b)):
        key = "open" if (o if rule_or else not o) else "badge"
    else:
        key = "open" if rng.random() < .5 else "badge"
    rel[key] = not rel[key]
    nui = copy.deepcopy(base)
    nui["weather"] = [w for w in WEATHER if w != base["weather"]][int(rng.integers(len(WEATHER) - 1))]
    nui["color"] = [c for c in COLORS if c != base["color"]][int(rng.integers(len(COLORS) - 1))]
    return dict(states=[base, rel, nui], render=render, solve=solve)


def gen_F3(rng, p, q):
    """v2: small operands, every comparison decided by a gap >= 5, 'more' questions only (fit/dev and a synthetic
    probe: v1 two-digit operands, yes/no, 'fewer', three-person and names-only forms gave a position-biased teacher).
    q=0: options 'Name (N unit)'; q=1: options 'Name, with N unit'; q=2: options are the two counts
    ('how many does the person with more have')."""
    import copy
    a, b = _pick(rng, NAMES, 2)
    unit = ["coins", "stamps", "points"][p]
    verb = ["has", "owns", "scored"][p]

    def far(ref, above):
        lo, hi = (ref + 5, 25) if above else (1, ref - 5)
        return int(rng.integers(lo, hi + 1))
    x = int(rng.integers(8, 14))  # >= 3 values on each side at gap >= 5 within [1, 25]
    a_more = bool(rng.random() < .5)
    first_a = bool(rng.random() < .5)

    def opts(s):
        names = [s["a"], s["b"]] if first_a else [s["b"], s["a"]]
        cnt = {s["a"]: s["x"], s["b"]: s["y"]}
        if q == 0:
            return [f"{n} ({cnt[n]} {unit})" for n in names], cnt
        if q == 1:
            return [f"{n}, with {cnt[n]} {unit}" for n in names], cnt
        return [str(cnt[n]) for n in names], cnt

    def solve(s):
        win_first = (s["x"] > s["y"]) == first_a
        return 0 if win_first else 1

    def render(s, para):
        ctx = f"{s['a']} {verb} {s['x']} {unit}. {s['b']} {verb} {s['y']} {unit}."
        if q == 2:
            qs = [f"How many {unit} does the person with more {unit} have?", f"What is the larger of the two numbers of {unit}?"][para]
        else:
            qs = [f"Who has more {unit}, {s['a']} or {s['b']}?", f"Which of {s['a']} and {s['b']} has the larger number of {unit}?"][para]
        return ctx, qs, opts(s)[0], solve(s)

    base = {"a": a, "b": b, "x": x, "y": far(x, not a_more)}
    rel = copy.deepcopy(base)
    rel["y"] = far(x, a_more)
    nui = copy.deepcopy(base)
    v = base["y"]
    while v == base["y"]:
        v = far(x, not a_more)
    nui["y"] = v
    return dict(states=[base, rel, nui], render=render, solve=solve)


def gen_F4(rng, p, q):
    """v2: shorter state tracking, option-choice questions. q<2: container with 3 steps (put c1, put c2, remove one);
    question asks which ball remains; the relevant edit changes WHICH ball is removed; nuisance changes a filler sentence. q==2: two variables and one overwrite; the relevant edit changes which variable is
    printed. (v1 aliasing 'let b = a' programs and append/remove-step edits put the 1.5B teacher near chance on dev.)"""
    import copy
    if q < 2:
        c1, c2, c3 = _pick(rng, COLORS, 3)
        container = ["box", "bag", "basket"][p]
        base = {"c1": c1, "c2": c2, "removed": c1 if rng.random() < .5 else c2, "container": container,
                "noise": _pick(rng, FILLER, 1)[0], "opts": [c1, c2] if rng.random() < .5 else [c2, c1]}

        def solve(s):
            left = s["c2"] if s["removed"] == s["c1"] else s["c1"]
            return 0 if s["opts"][0] == left else 1

        def render(s, para):
            k = s["container"]
            ctx = (f"The {k} starts empty. Step 1: put a {s['c1']} ball into the {k}. Step 2: put a {s['c2']} ball into the {k}. "
                   f"Step 3: take the {s['removed']} ball out of the {k}. {s['noise']}")
            qs = [[f"Which ball is in the {k} at the end?", f"After step 3, which ball is still inside the {k}?"],
                  [f"What color is the ball left in the {k}?", f"Which ball remains in the {k} after all steps?"]][q][para]
            return ctx, qs, [f"the {o} ball" for o in s["opts"]], solve(s)
        rel = copy.deepcopy(base)
        rel["removed"] = c2 if base["removed"] == c1 else c1
        nui = copy.deepcopy(base)
        nui["noise"] = [f_ for f_ in FILLER if f_ != base["noise"]][int(rng.integers(len(FILLER) - 1))]
        return dict(states=[base, rel, nui], render=render, solve=solve)
    v1, v2, v3 = _pick(rng, VARS, 3)
    n1, n2, n3, n4, n5 = [int(v) for v in rng.choice(np.arange(2, 60), size=5, replace=False)]
    sep = ["; ", ". ", " then "][p]
    base = {"v1": v1, "v2": v2, "v3": v3, "n1": n1, "n2": n2, "n3": n3, "n5": n5, "pr": v1}

    def val(s):
        return {s["v1"]: s["n5"], s["v2"]: s["n2"]}[s["pr"]]  # v1 overwritten to n5; v2 keeps n2

    def solve(s):
        return 0 if s["opts"][0] == val(s) else 1

    def render(s, para):
        st = [f"let {s['v1']} = {s['n1']}", f"let {s['v2']} = {s['n2']}", f"let {s['v1']} = {s['n5']}",
              f"let {s['v3']} = {s['n3']}", f"print {s['pr']}"]
        ctx = "Program: " + sep.join(st) + "."
        qs = ["What number does the program print?", "Which value is printed when the program runs?"][para]
        return ctx, qs, [str(o) for o in s["opts"]], solve(s)
    base["opts"] = [n5, n2] if rng.random() < .5 else [n2, n5]
    rel = copy.deepcopy(base)
    rel["pr"] = v2
    nui = copy.deepcopy(base)
    nui["n3"] = n4
    return dict(states=[base, rel, nui], render=render, solve=solve)


GEN = {"F1": gen_F1, "F2": gen_F2, "F3": gen_F3, "F4": gen_F4}


def make_world(seed, family, tid, split, idx):
    key = f"{seed}|{family}|{tid}|{split}|{idx}"
    rng = np.random.default_rng(stable_int(key))
    p, q = tid // 3, tid % 3
    g = GEN[family](rng, p, q)
    base, rel, nui = g["states"]
    lb, lr, ln = g["solve"](base), g["solve"](rel), g["solve"](nui)
    if not (lb != lr and lb == ln):
        raise AssertionError(f"checker violation {key}: base={lb} rel={lr} nui={ln}")
    swap = bool(rng.random() < .5)  # randomly permute A/B mapping per world (balance answer orientation)
    world_id = sha16("world|" + key)
    nodes = []
    for kind, st, para in (("base", base, 0), ("rel", rel, 0), ("nui", nui, 0), ("para", base, 1)):
        ctx, qs, opts, ci = g["render"](st, para)
        if swap:
            opts, ci = opts[::-1], 1 - ci
        nodes.append({"node_id": sha16(f"node|{world_id}|{kind}"), "kind": kind, "context": ctx, "question": qs,
                      "opt_a": str(opts[0]), "opt_b": str(opts[1]), "label": "AB"[ci],
                      "checker_hash": sha16(json.dumps(st, sort_keys=True, default=str) + f"|{para}|{ci}")})
    lab = {n["kind"]: n["label"] for n in nodes}
    assert lab["base"] != lab["rel"] and lab["base"] == lab["nui"] == lab["para"]
    edges = []
    for kind, et in (("rel", "relevant"), ("nui", "nuisance"), ("para", "paraphrase")):
        edges.append({"edge_id": sha16(f"edge|{world_id}|{kind}"), "edit_type": et, "src": nodes[0]["node_id"],
                      "dst": nodes[[n["kind"] for n in nodes].index(kind)]["node_id"]})
    return {"world_id": world_id, "family": family, "template_id": f"{family}-T{tid}", "seed": seed, "split": split,
            "nodes": nodes, "edges": edges}


def build_split(split, n_pairs, seed, allow_final_test=False):
    """~n_pairs edges (3 per world), balanced across the split's templates (round-robin)."""
    if split == "test" and not allow_final_test:
        raise PermissionError("final test split is locked until CFREEZE")
    tmpl = templates_for(split)
    n_worlds = int(np.ceil(n_pairs / 3))
    worlds, seen = [], set()
    i = 0
    while len(worlds) < n_worlds:
        f, t = tmpl[i % len(tmpl)]
        w = make_world(seed, f, t, split, i // len(tmpl))
        i += 1
        sig = tuple(n["context"] + "|" + n["question"] for n in w["nodes"][:1])
        if sig in seen:  # dedup normalized prompts
            continue
        seen.add(sig)
        worlds.append(w)
    return worlds


def build_graph(seed, sizes, allow_final_test=False):
    """sizes: {split: n_pairs}. Returns {split: [world]} plus manifest with SHA256 and split checks."""
    out = {s: build_split(s, n, seed, allow_final_test) for s, n in sizes.items() if n}
    return out


def split_checks(graph):
    """No world / node / template / prompt crossing splits; no duplicate ids."""
    owner_w, owner_n, owner_t, owner_p = {}, {}, {}, {}
    dup = 0
    cross = 0
    for s, worlds in graph.items():
        for w in worlds:
            for d, k in ((owner_w, w["world_id"]), (owner_t, w["template_id"])):
                if k in d and d[k] != s:
                    cross += 1
                if d is owner_w and k in d:
                    dup += 1
                d[k] = s
            for n in w["nodes"]:
                if n["node_id"] in owner_n:
                    dup += 1
                owner_n[n["node_id"]] = s
                pk = n["context"] + "|" + n["question"]
                if pk in owner_p and owner_p[pk] != s:
                    cross += 1
                owner_p.setdefault(pk, s)
    return {"duplicate_ids": dup, "cross_split": cross, "n_worlds": len(owner_w), "n_nodes": len(owner_n),
            "ok": dup == 0 and cross == 0}


def graph_rows(graph):
    """Flat node and edge tables (schema of plan §05; teacher fields filled later)."""
    nodes, edges = [], []
    for s, worlds in graph.items():
        for w in worlds:
            byid = {}
            for n in w["nodes"]:
                r = dict(n, world_id=w["world_id"], family=w["family"], template_id=w["template_id"], seed=w["seed"], split=s)
                nodes.append(r)
                byid[n["node_id"]] = r
            for e in w["edges"]:
                edges.append(dict(e, world_id=w["world_id"], family=w["family"], template_id=w["template_id"], split=s,
                                  label_minus=byid[e["src"]]["label"], label_plus=byid[e["dst"]]["label"]))
    return nodes, edges


def manifest(graph):
    nodes, edges = graph_rows(graph)
    h = sha16(json.dumps([(n["node_id"], n["context"], n["question"], n["label"]) for n in nodes]))
    per = {}
    for e in edges:
        k = f"{e['split']}/{e['family']}/{e['edit_type']}"
        per[k] = per.get(k, 0) + 1
    return {"graph_sha": h, "n_nodes": len(nodes), "n_edges": len(edges), "counts": per,
            "templates": {s: sorted({w["template_id"] for w in ws}) for s, ws in graph.items()}}
