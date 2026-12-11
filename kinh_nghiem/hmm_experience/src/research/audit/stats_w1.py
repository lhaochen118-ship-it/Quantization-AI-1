#!/usr/bin/env python3
"""Phase A/B/C statistics from per-block sufficient statistics (blockstats.npz, A45) of E38 runs (plan v1.1 A3, PROTOCOL v2).
For every cell: paired cluster bootstrap of R@1 / NLL differences, where the resampling unit is the TEST SEQUENCE when a
cell has >= 10 of them, otherwise the 50-frame sub-block (flag "few-cluster"; A38). Non-inferiority vs single image =
one-sided 95 % lower bound of dR@1 > -0.005. Win/tie/loss vs SeqSLAM from two-sided 95 % CIs. Dataset level: every
descriptor of a dataset shares the same test units, so the bootstrap resamples units jointly and averages the
descriptor-level differences (no false independence between descriptors); datasets are pooled by a DerSimonian-Laird
random-effects meta-analysis with a prediction interval. Usage: stats_w1.py <registry.jsonl> <out.md> [--exp E38]"""
import os, sys, json, re, collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
B_REP = 2000
DELTA = 0.005
SE_FLOOR = 1e-3   # a dataset where two methods coincide has bootstrap SE 0 -> infinite DL weight (pooled exactly 0); floor
                  # at ~ the resolution of R@1 / NLL differences (30/11, found when S3-S1 pooled to +0.0000 [0, 0])


def load_bs(path, tag):
    z = np.load(path)
    if f"{tag}|n" not in z.files: return None
    return {k.split("|", 1)[1]: z[k] for k in z.files if k.startswith(tag + "|")}


def units(bs, few_thresh=10):
    """unit id per block: test sequence (ep, seq) if >= few_thresh sequences, else the block itself."""
    key = [f"{e}:{s}" for e, s in zip(bs["ep"], bs["seq"])]
    uniq = sorted(set(key)); few = len(uniq) < few_thresh
    if few: return np.arange(len(key)), True, len(uniq)
    m = {k: i for i, k in enumerate(uniq)}; return np.array([m[k] for k in key]), False, len(uniq)


def unit_sums(bs, uid, nu):
    f = lambda a: np.bincount(uid, weights=a, minlength=nu)
    return f(bs["n"].astype(float)), f(bs["corr"]), f(bs["nll"]), f(bs["cw"].astype(float))


def boot_idx(nu, rng):
    return rng.integers(0, nu, (B_REP, nu))


def ratio(num, den, idx):
    return num[idx].sum(1) / den[idx].sum(1)


def cell_stats(run_dir, methods, ref="single", seed=0, alias=None):
    """alias: {"S3": "F:LVME", ...} -> the stored refit of the family chosen post hoc (reselect_e38.py, A51)."""
    alias = alias or {}
    p = os.path.join(ROOT, run_dir, "blockstats.npz")
    if not os.path.exists(p): return None
    base = load_bs(p, ref)
    if base is None: return None
    uid, few, n_seq = units(base); nu = uid.max() + 1
    rng = np.random.default_rng(seed); idx = boot_idx(nu, rng)
    S = {}
    for m in methods:
        bs = load_bs(p, alias.get(m, m))
        if bs is None: continue
        assert len(bs["n"]) == len(base["n"]) and (bs["n"] == base["n"]).all(), (run_dir, m)
        S[m] = unit_sums(bs, uid, nu)
    out = {"few_cluster": few, "n_test_seq": n_seq, "n_units": int(nu), "r1": {}, "nll": {}, "boot_r1": {}, "boot_nll": {}}
    for m, (n, c, l, cw) in S.items():
        out["r1"][m] = float(c.sum() / n.sum()); out["nll"][m] = float(l.sum() / n.sum())
        out["boot_r1"][m] = ratio(c, n, idx); out["boot_nll"][m] = ratio(l, n, idx)
    return out


def diff(st, a, b, key="r1"):
    d = st["boot_" + key][a] - st["boot_" + key][b]
    return float(st[key][a] - st[key][b]), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float(np.percentile(d, 5)), d


def dl_meta(est, se):
    """DerSimonian-Laird random effects: pooled estimate, CI, tau^2, I^2, 95 % prediction interval."""
    est, se = np.asarray(est), np.maximum(np.asarray(se), SE_FLOOR); w = 1 / se ** 2; k = len(est)
    fe = (w * est).sum() / w.sum(); Q = (w * (est - fe) ** 2).sum()
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0.0
    ws = 1 / (se ** 2 + tau2); mu = (ws * est).sum() / ws.sum(); sm = np.sqrt(1 / ws.sum())
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    from scipy.stats import t as T
    tq = T.ppf(0.975, max(k - 2, 1)); pi = (mu - tq * np.sqrt(tau2 + sm ** 2), mu + tq * np.sqrt(tau2 + sm ** 2))
    return {"mu": float(mu), "ci": (float(mu - 1.96 * sm), float(mu + 1.96 * sm)), "tau2": float(tau2), "I2": float(I2),
            "pi": (float(pi[0]), float(pi[1])), "k": k}


SELS = [("S1_v1", "S1 (v1)"), ("S3", "S3 (v2, primary)"), ("S3u", "S3u† (post-hoc)"), ("S4_stack", "S4 (stacking)")]


def main():
    reg, out_md = sys.argv[1], sys.argv[2]; exp = sys.argv[sys.argv.index("--exp") + 1] if "--exp" in sys.argv else "E38"
    rows = [json.loads(l) for l in open(reg) if l.strip()]
    RS = json.load(open(sys.argv[sys.argv.index("--reselect") + 1])) if "--reselect" in sys.argv else {}
    cells = collections.OrderedDict()
    for r in rows:
        if r.get("experiment_id") == exp and r.get("status") == "ok":
            cells[(r["dataset"], r["descriptor"], r.get("seed"))] = r
    M = ["single", "seqslam", "seqslam_cal", "S1_v1", "S2", "S3", "S3u", "S4_stack"]
    L = []; per_ds = collections.defaultdict(list); tab = []
    for (ds, desc, seed), r in cells.items():
        rs = RS.get(r["run_id"], {})
        alias = {k: "F:" + rs[k] for k in ("S2", "S3", "S3u") if k in rs}
        if "S3u" not in alias: alias["S3u"] = alias.get("S3", "S3")
        st = cell_stats(r["artifacts"], M, alias=alias)
        if st is None: continue
        conf = ds.endswith(":alt") or ":8-16" in ds or (ds.endswith("-tw") and seed in (4, 5)) or (ds == "nordseg1-tw" and seed == 2) or ds == "cmu-q2"
        c = {"pick": rs.get("S3", ""), "pick_u": rs.get("S3u", "")}
        for m, _ in SELS:
            c[m] = {"vs_single": diff(st, m, "single")[:4], "vs_seqslam": diff(st, m, "seqslam")[:3],
                    "vs_S1": diff(st, m, "S1_v1")[:3], "dnll_S1": st["nll"][m] - st["nll"]["S1_v1"]}
        tab.append((ds, desc, seed, conf, st, c))
        per_ds[(re.sub(r":.*$", "", ds), conf)].append((desc, seed, st))
    wtl = lambda t: "W" if t[1] > 0 else ("L" if t[2] < 0 else "T")
    L.append(f"# W1 statistics — {exp} ({len(tab)} cells) — generated by research/audit/stats_w1.py\n")
    L.append("Paired cluster bootstrap (unit = test sequence; 50-frame sub-blocks when < 10 sequences = few-cluster). "
             "NI = non-inferiority vs single (one-sided 95 % lower bound of ΔR@1 > −0.005). W/T/L from two-sided 95 % CIs. "
             "S3 = pre-registered primary; S4 = pre-registered stacking selector; †S3u = post-hoc variant decided after W1 "
             "(one-SE error over protocol units), diagnostic only.\n")
    for grp in (False, True):
        sub = [t for t in tab if t[3] == grp and t[4]["r1"]["single"] < 0.99]
        if not sub: continue
        many = [t for t in sub if not t[4]["few_cluster"]]
        L.append(f"\n## {'CONFIRMATION set (E49, never evaluated before)' if grp else 'Development cells'}: {len(sub)} non-saturated cells "
                 f"({len(many)} with ≥ 10 test sequences)\n")
        L.append("| criterion | " + " | ".join(n for _, n in SELS) + " |\n|---|" + "---|" * len(SELS))
        row = lambda name, f: L.append(f"| {name} | " + " | ".join(f(m) for m, _ in SELS) + " |")
        row("mean R@1", lambda m: f"{np.mean([t[4]['r1'][m] for t in sub]):.3f}")
        row("mean NLL", lambda m: f"{np.mean([t[4]['nll'][m] for t in sub]):.3f}")
        row("non-inferior to single (CI)", lambda m: f"{sum(t[5][m]['vs_single'][3] > -DELTA for t in sub)}/{len(sub)}")
        row("point estimate < single − 0.005", lambda m: f"{sum(t[5][m]['vs_single'][0] < -DELTA for t in sub)}")
        row("B6 #1 on cells with ≥ 10 units", lambda m: f"{sum(t[5][m]['vs_single'][3] > -DELTA for t in many)}/{len(many)}" if many else "—")
        def w(m, key):
            cc = collections.Counter(wtl(t[5][m][key]) for t in sub); return f"{cc['W']}/{cc['T']}/{cc['L']}"
        row("vs causal SeqSLAM W/T/L", lambda m: w(m, "vs_seqslam"))
        row("vs S1 W/T/L", lambda m: "—" if m == "S1_v1" else w(m, "vs_S1"))
        row("NLL ≤ 1.02 × NLL(S1) (cells)", lambda m: "—" if m == "S1_v1" else f"{sum(t[4]['nll'][m] <= 1.02 * t[4]['nll']['S1_v1'] for t in sub)}/{len(sub)}")
    L.append("\n## Dataset level (development cells; descriptors averaged, joint bootstrap over the shared test units)\n")
    CON = {"S3−single": ("S3", "single", "r1"), "S3−S1": ("S3", "S1_v1", "r1"), "NLL S3−S1": ("S3", "S1_v1", "nll"),
           "S4−single": ("S4_stack", "single", "r1"), "S4−S1": ("S4_stack", "S1_v1", "r1"), "NLL S4−S1": ("S4_stack", "S1_v1", "nll"),
           "S1−SeqSLAM": ("S1_v1", "seqslam", "r1"), "S4−SeqSLAM": ("S4_stack", "seqslam", "r1")}
    L.append("| dataset | desc. | units | " + " | ".join(CON) + " |\n|---|---|---|" + "---|" * len(CON))
    meta = collections.defaultdict(lambda: ([], [])); signs = collections.defaultdict(collections.Counter)
    for (base, conf), lst in sorted(per_ds.items()):
        if conf: continue
        lst = [x for x in lst if x[2]["r1"]["single"] < 0.99]
        if not lst: continue
        ok = [x for x in lst if x[2]["n_units"] == lst[0][2]["n_units"] and len(x[2]["boot_r1"]["S3"]) == B_REP]
        cols = []
        for name, (a, b, key) in CON.items():
            e = np.mean([x[2][key][a] - x[2][key][b] for x in ok]); bt = np.mean([x[2]["boot_" + key][a] - x[2]["boot_" + key][b] for x in ok], 0)
            meta[name][0].append(e); meta[name][1].append(bt.std())
            lo, hi = np.percentile(bt, 2.5), np.percentile(bt, 97.5); signs[name]["+" if lo > 0 else ("-" if hi < 0 else "0")] += 1
            cols.append(f"{e:+.3f} [{np.percentile(bt, 2.5):+.3f}, {np.percentile(bt, 97.5):+.3f}]")
        L.append(f"| {base} | {len(ok)} | {ok[0][2]['n_units']}{' (few)' if ok[0][2]['few_cluster'] else ''} | " + " | ".join(cols) + " |")
    L.append(f"\n### Random-effects pooling over datasets (DerSimonian–Laird; SE floored at {SE_FLOOR}) and unweighted mean of datasets\n\n"
             "| contrast | datasets (at SE floor) | DL pooled | 95 % CI | τ² | I² | 95 % prediction interval | unweighted mean [t 95 % CI] | datasets +/0/− (CI) |\n|---|---|---|---|---|---|---|---|---|")
    from scipy.stats import t as T
    for name, (e, se) in meta.items():
        if len(e) < 2: continue
        m = dl_meta(e, se); e = np.asarray(e); k = len(e); h = T.ppf(0.975, k - 1) * e.std(ddof=1) / np.sqrt(k)
        sgn = signs[name]
        L.append(f"| {name} | {m['k']} ({sum(x < SE_FLOOR for x in se)}) | {m['mu']:+.4f} | [{m['ci'][0]:+.4f}, {m['ci'][1]:+.4f}] | {m['tau2']:.5f} | {m['I2']:.2f} | "
                 f"[{m['pi'][0]:+.4f}, {m['pi'][1]:+.4f}] | {e.mean():+.4f} [{e.mean() - h:+.4f}, {e.mean() + h:+.4f}] | {sgn['+']}/{sgn['0']}/{sgn['-']} |")
    L.append("\n## Per cell\n\n| set | dataset | desc | seed | units | single | SeqSLAM | S1 | S3 (pick) | S4 | ΔS3−single (1-sided LB) | NI S3 / S4 | S3 vs SeqSLAM | S3 vs S1 | S4 vs S1 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (ds, desc, seed, conf, st, c) in tab:
        R = st["r1"]; sat = R["single"] >= 0.99
        ni = lambda m: "—" if sat else ("✓" if c[m]["vs_single"][3] > -DELTA else "✗")
        L.append(f"| {'conf' if conf else 'dev'} | {ds} | {desc} | {seed} | {st['n_test_seq']}{'*' if st['few_cluster'] else ''} | {R['single']:.3f} | {R['seqslam']:.3f} | "
                 f"{R['S1_v1']:.3f} | {R['S3']:.3f} ({c['pick']}) | {R['S4_stack']:.3f} | {c['S3']['vs_single'][0]:+.3f} ({c['S3']['vs_single'][3]:+.3f}) | "
                 f"{ni('S3')} / {ni('S4_stack')} | {wtl(c['S3']['vs_seqslam'])} | {wtl(c['S3']['vs_S1'])} | {wtl(c['S4_stack']['vs_S1'])} |")
    L.append("\n`*` = fewer than 10 test sequences: bootstrap over 50-frame sub-blocks (few-cluster, A38).")
    open(out_md, "w").write("\n".join(L) + "\n"); print("\n".join(L[:60]))


if __name__ == "__main__" and "--offline" not in sys.argv:
    main()


def offline(reg, out_md):
    """E37 recount (F28) from block statistics: offline HMM lag-h vs centred SeqSLAM, online filter vs causal SeqSLAM."""
    rows = [json.loads(l) for l in open(reg) if l.strip()]
    cells = collections.OrderedDict()
    for r in rows:
        if r.get("experiment_id") == "E37" and r.get("status") == "ok" and os.path.exists(os.path.join(ROOT, r["artifacts"], "blockstats.npz")):
            cells[(r["dataset"], r["descriptor"])] = r
    M = ["single", "seqslam_causal", "seqslam_centred", "hmm_filter", "hmm_lag_h", "hmm_lag_20"]
    cnt = collections.Counter(); L = [f"# E37 offline recount from block statistics ({len(cells)} cells) — research/audit/stats_w1.py --offline\n",
                                      "| dataset | desc | units | single | SeqSLAM centred | HMM lag-h | Δ CI | W/T/L | causal SeqSLAM | HMM filter | Δ CI | W/T/L |",
                                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (ds, desc), r in cells.items():
        st = cell_stats(r["artifacts"], M)
        if st is None or st["r1"]["single"] >= 0.99: continue
        a = diff(st, "hmm_lag_h", "seqslam_centred"); b = diff(st, "hmm_filter", "seqslam_causal")
        wa = "W" if a[1] > 0 else ("L" if a[2] < 0 else "T"); wb = "W" if b[1] > 0 else ("L" if b[2] < 0 else "T")
        cnt["off_" + wa] += 1; cnt["on_" + wb] += 1
        R = st["r1"]
        L.append(f"| {ds} | {desc} | {st['n_test_seq']}{'*' if st['few_cluster'] else ''} | {R['single']:.3f} | {R['seqslam_centred']:.3f} | {R['hmm_lag_h']:.3f} | "
                 f"[{a[1]:+.3f}, {a[2]:+.3f}] | {wa} | {R['seqslam_causal']:.3f} | {R['hmm_filter']:.3f} | [{b[1]:+.3f}, {b[2]:+.3f}] | {wb} |")
    L.insert(1, f"CI-based counts (two-sided 95 %, cluster bootstrap): offline HMM lag-h vs centred SeqSLAM W/T/L = "
                f"{cnt['off_W']}/{cnt['off_T']}/{cnt['off_L']}; online filter vs causal SeqSLAM = {cnt['on_W']}/{cnt['on_T']}/{cnt['on_L']} "
                f"(F28 point-estimate counts with ±0.005 ties: 49/26/16 and 60/17/14).\n")
    open(out_md, "w").write("\n".join(L) + "\n"); print("\n".join(L[:3]))


if __name__ == "__main__" and "--offline" in sys.argv:
    offline(sys.argv[1], sys.argv[2])
