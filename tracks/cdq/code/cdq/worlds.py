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
    rule_or = (p == 2)
    rule = ["A visitor may enter only if their ticket is OPEN and they carry a badge.",
            "Entry is granted when the ticket status is OPEN and the visitor has a badge; otherwise entry is refused.",
            "A visitor may enter if their ticket is OPEN or they carry a badge."][p]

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
    import copy
    a, b = _pick(rng, NAMES, 2)
    unit = ["coins", "stamps", "points"][p]
    verb = ["has", "owns", "scored"][p]
    x = int(rng.integers(10, 90))
    y = int(rng.integers(10, 90))
    while abs(x - y) < 3:
        y = int(rng.integers(10, 90))
    bonus = int(rng.integers(1, 6)) if q == 2 else 0

    def total(s):
        return s["x"] + s["bonus"], s["y"]

    def solve(s):
        tx, ty = total(s)
        more_a = tx > ty
        if q == 1:
            return 0 if more_a else 1  # yes/no: does A have more
        return 0 if (s["opts"][0] == s["a"]) == more_a else 1

    def render(s, para):
        ctx = f"{s['a']} {verb} {s['x']} {unit}. {s['b']} {verb} {s['y']} {unit}."
        if q == 2:
            ctx += f" Later, {s['a']} gains {s['bonus']} more {unit}."
        if q == 1:
            qs = [f"Does {s['a']} have more {unit} than {s['b']}?", f"Is {s['a']}'s number of {unit} greater than {s['b']}'s?"][para]
            return ctx, qs, ["yes", "no"], solve(s)
        qs = [f"Who has more {unit}{' now' if q == 2 else ''}?", f"Which person ends up with the larger number of {unit}?"][para]
        return ctx, qs, list(s["opts"]), solve(s)

    base = {"a": a, "b": b, "x": x, "y": y, "bonus": bonus, "opts": [a, b] if rng.random() < .5 else [b, a]}
    tx, ty = total(base)
    rel = copy.deepcopy(base)
    # change operand y so the comparison flips with a clear gap
    rel["y"] = int(tx - int(rng.integers(3, 9))) if ty > tx else int(tx + int(rng.integers(3, 9)))
    if rel["y"] < 1:
        rel["y"] = tx + 4
    nui = copy.deepcopy(base)
    d = int(rng.integers(1, 3))
    nui["y"] = ty + d if ty > tx else max(1, ty - d)  # same side, label unchanged
    if nui["y"] == ty:
        nui["y"] = ty + 1 if ty > tx else ty - 1
    return dict(states=[base, rel, nui], render=render, solve=solve)


def gen_F4(rng, p, q):
    import copy
    if q < 2:  # box state transitions
        c1, c2, c3 = _pick(rng, COLORS, 3)
        container = ["box", "bag", "basket"][p]
        base = {"steps": [("put", c1), ("put", c2), ("remove", c1)] if rng.random() < .5 else [("put", c1), ("put", c2)],
                "ask": c1, "c3": c3, "container": container, "noise": _pick(rng, FILLER, 1)[0]}

        def solve(s):
            inside = set()
            for op, c in s["steps"]:
                if op == "put":
                    inside.add(c)
                elif op == "remove":
                    inside.discard(c)
            return 0 if s["ask"] in inside else 1

        def render(s, para):
            words = {"put": "put a {c} ball into the {k}", "remove": "take the {c} ball out of the {k}"}
            steps = " ".join(f"Step {i + 1}: {words[op].format(c=c, k=s['container'])}." for i, (op, c) in enumerate(s["steps"]))
            ctx = f"The {s['container']} starts empty. {steps} {s['noise']}"
            qs = [[f"Is the {s['ask']} ball in the {s['container']} at the end?", f"After the last step, does the {s['container']} contain the {s['ask']} ball?"],
                  [f"Does the {s['container']} end up holding the {s['ask']} ball?", f"At the end, can the {s['ask']} ball be found in the {s['container']}?"]][q][para]
            return ctx, qs, ["yes", "no"], solve(s)
        rel = copy.deepcopy(base)
        if len(base["steps"]) == 3:
            rel["steps"] = base["steps"][:2]
        else:
            rel["steps"] = base["steps"] + [("remove", c1)]
        nui = copy.deepcopy(base)
        nui["steps"] = [(op, (c3 if c == c2 else c)) for op, c in base["steps"]]
        return dict(states=[base, rel, nui], render=render, solve=solve)
    # variable bindings
    v1, v2, v3 = _pick(rng, VARS, 3)
    n1, n2, n3, n4 = [int(v) for v in rng.choice(np.arange(2, 60), size=4, replace=False)]
    sep = ["; ", ". ", " then "][p]
    base = {"order": 0, "v1": v1, "v2": v2, "v3": v3, "n1": n1, "n2": n2, "n3": n3, "opts": [n1, n2] if rng.random() < .5 else [n2, n1]}

    def stmts(s):
        a = f"let {s['v1']} = {s['n1']}"
        b = f"let {s['v2']} = {s['v1']}"
        c = f"let {s['v1']} = {s['n2']}"
        d = f"let {s['v3']} = {s['n3']}"
        return [a, b, c, d] if s["order"] == 0 else [a, c, b, d]

    def solve(s):
        val = s["n1"] if s["order"] == 0 else s["n2"]
        return 0 if s["opts"][0] == val else 1

    def render(s, para):
        ctx = "Program: " + sep.join(stmts(s)) + "."
        qs = [f"What is the value of {s['v2']} at the end?", f"After the program runs, what does {s['v2']} hold?"][para]
        return ctx, qs, [str(o) for o in s["opts"]], solve(s)
    rel = copy.deepcopy(base)
    rel["order"] = 1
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
