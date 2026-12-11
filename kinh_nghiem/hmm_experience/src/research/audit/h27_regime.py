#!/usr/bin/env python3
"""H27 / B6 criterion 4: can label-free calibration descriptors (E41: D1..D8) predict (a) which family the selector v2
picks (post-hoc S3, reselect_e38.py) and (b) whether the HMM gains over the single image? Leave-one-DATASET-out with a
depth-2 decision tree vs the majority baseline; also the tree trained on all cells (rules printed, for explanation).
Usage: h27_regime.py <registry.jsonl> <reselect.json> <e41_descriptors.json> <out.md>"""
import os, sys, json, re, collections
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

reg, rsf, e41f, out = sys.argv[1:5]
RS = json.load(open(rsf)); D = json.load(open(e41f))
FEAT = ["D1_disp_nodes", "D2_disp_cv", "D3_stop_share", "D4_seq_len", "D5_spatial", "D6_single_nll", "D6_single_r1", "D7_change_acf", "D8_offmap_share"]
X, Yf, Yg, G, names = [], [], [], [], []
for l in open(reg):
    r = json.loads(l)
    if r.get("experiment_id") != "E38" or r.get("status") != "ok" or r["run_id"] not in RS or "S3" not in RS[r["run_id"]]: continue
    ds, desc, seed = r["dataset"], r["descriptor"], r.get("seed", 0)
    if ds.endswith(":alt") or ":8-16" in ds or (ds.endswith("-tw") and seed in (4, 5)) or (ds == "nordseg1-tw" and seed == 2) or ds == "cmu-q2":
        continue                                            # confirmation cells are not used to build the explanation
    key = f"{ds}:{desc}:{seed}"; d = D.get(key)
    if not d or "error" in d: continue
    m = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), r["artifacts"], "metrics.json")))["results"]
    if m["single"]["R@1"] >= 0.99: continue
    pick = RS[r["run_id"]]["S3"]; s3 = m["F:" + pick]["R@1"]
    X.append([d[f] for f in FEAT]); Yf.append({"fixed": "fixed", "M0": "single"}.get(pick, "velocity-state")); Yg.append(int(s3 - m["single"]["R@1"] > 0.005))
    G.append(re.sub(r"[:].*$", "", ds).replace("-tw", "").split("-q")[0]); names.append(key)
X = np.nan_to_num(np.array(X, float)); G = np.array(G)
L = [f"# H27 — predicting the selector's family choice and the HMM gain from calibration-only regime descriptors ({len(X)} dev cells, {len(set(G))} dataset groups)\n",
     "Target A = family class picked by S3 (fixed kernel / single image / a velocity-state family). Target B = HMM gain over the "
     "single image > 0.005. Leave-one-dataset-out (LODO) accuracy of a depth-2 tree vs the majority class of the training folds.\n"]
for name, Y in (("A: family class", np.array(Yf)), ("B: gain > 0.005", np.array(Yg))):
    acc_t, acc_m = [], []
    for g in sorted(set(G)):
        tr, te = G != g, G == g
        if len(set(Y[tr])) < 2: maj = Y[tr][0]; pred = np.array([maj] * te.sum())
        else: pred = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X[tr], Y[tr]).predict(X[te])
        vals, cnt = np.unique(Y[tr], return_counts=True); maj = vals[np.argmax(cnt)]
        acc_t += list(pred == Y[te]); acc_m += list(Y[te] == maj)
    L.append(f"## {name}\n\nclass counts: {dict(collections.Counter(Y.tolist()))} | LODO accuracy tree **{np.mean(acc_t):.3f}** vs majority "
             f"{np.mean(acc_m):.3f} (criterion B6 #4: tree ≥ 0.70 and above majority)\n")
    if len(set(Y)) > 1:
        t = DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, Y)
        L.append("```\n" + export_text(t, feature_names=FEAT) + "```\n")
open(out, "w").write("\n".join(L)); print("\n".join(L))
