"""Unit tests for the L02 pair generator / control structures (qv02/cdq.py). CPU only.

Tokenizer-dependent tests use a staged Qwen2.5 tokenizer (QV02_ASSETS or /kaggle/input); skipped if absent."""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from qv02 import cdq

_TOK = None


def _tok():
    global _TOK
    if _TOK is None:
        from qv02 import lm
        from transformers import AutoTokenizer
        for name in ("Qwen__Qwen2.5-0.5B-Instruct", "Qwen__Qwen2.5-0.5B", "Qwen__Qwen2.5-1.5B-Instruct"):
            try:
                _TOK = AutoTokenizer.from_pretrained(lm.find_dir(name, must_contain="tokenizer.json"))
                break
            except (FileNotFoundError, OSError):
                continue
    return _TOK


def test_generator_deterministic():
    a, b = cdq.generate_worlds(), cdq.generate_worlds()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert cdq.generator_source_sha256() == cdq.generator_source_sha256()


def test_split_sizes_and_balance():
    w = cdq.generate_worlds()
    for split, n in (("fit", 512), ("dev", 128), ("heldout", 500)):
        ws = [x for x in w if x["split"] == split]
        assert len(ws) == n
        for fam in cdq.FAMILIES:
            assert sum(x["family"] == fam for x in ws) == n // 4
        # each world -> one relevant + one invariant pair => 512/512, 128/128, 500/500
        kinds = [x["inv_kind"] for x in ws]
        assert abs(kinds.count("name_swap") - kinds.count("paraphrase")) <= 4


def test_split_disjointness():
    w = cdq.generate_worlds()
    for key in ("world_id", "template_id"):
        sets = {s: {x[key] for x in w if x["split"] == s} for s in ("fit", "dev", "heldout")}
        assert not (sets["fit"] & sets["dev"]) and not (sets["fit"] & sets["heldout"]) and not (sets["dev"] & sets["heldout"])
    texts = {s: {t for x in w if x["split"] == s for t in x["user"].values()} for s in ("fit", "dev", "heldout")}
    assert not (texts["fit"] & texts["heldout"]) and not (texts["fit"] & texts["dev"]) and not (texts["dev"] & texts["heldout"])
    allt = [t for x in w for t in x["user"].values()]
    assert len(allt) == len(set(allt)), "duplicate node text"


def test_checker_labels_flip_and_hold():
    for x in cdq.generate_worlds():
        lab = x["labels"]
        assert lab["base"] in "AB" and lab["base"] != lab["rel"] and lab["base"] == lab["inv"]
        st, chk = x["state"], cdq.CHECKERS[x["family"]]
        for r in ("base", "rel", "inv"):  # label recomputed from state matches the option shown at that letter
            ans = chk(st[r])
            assert x["options"]["AB".index(lab[r])] == ans
        assert "A. " in x["user"]["base"] and "B. " in x["user"]["base"]


def test_label_mapping_randomised():
    w = [x for x in cdq.generate_worlds() if x["split"] == "fit"]
    frac_a = sum(x["labels"]["base"] == "A" for x in w) / len(w)
    assert 0.4 < frac_a < 0.6


def test_single_token_labels_and_p1():
    tok = _tok()
    if tok is None:
        print("skip (no tokenizer staged)")
        return
    ds = cdq.build_dataset(tok)
    p1 = cdq.preflight_p1(ds, tok)
    assert p1["passed"], p1
    assert p1["labels_single_token"] and p1["prompts_failing_prefix_check"] == 0
    assert all(len(tok(l, add_special_tokens=False).input_ids) == 1 for l in cdq.LABELS)
    assert {s: sum(p["split"] == s for p in ds["pairs"]) for s in ("fit", "dev", "heldout")} == \
        {"fit": 1024, "dev": 256, "heldout": 1000}
    for s, n in (("fit", 512), ("heldout", 500)):
        assert sum(p["split"] == s and p["edit_type"] == "relevant" for p in ds["pairs"]) == n
    ds2 = cdq.build_dataset(tok)
    assert cdq.dataset_hashes(ds) == cdq.dataset_hashes(ds2)
    # A4 copies: exactly one token differs, never an option letter, same length
    for pidx, (src, cp) in ds["a4"].items():
        a, b = ds["nodes"][src]["ids"], ds["nodes"][cp]["ids"]
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1
        assert tok.decode([ds["nodes"][cp]["a4_old"]]).strip() not in ("A", "B")


def test_fit_subset_and_shuffle():
    fit = []
    rng = random.Random(0)
    for w in range(512):
        fam = cdq.FAMILIES[w % 4]
        for et in ("relevant", "invariant"):
            fit.append({"world_id": f"w{w}", "family": fam, "edit_type": et})
    tD = [rng.uniform(2, 8) if p["edit_type"] == "relevant" else rng.uniform(-0.5, 0.5) for p in fit]
    plen = [rng.randint(80, 110) for _ in fit]
    for seed in (17, 29, 43):
        sub = cdq.fit_subset(1024, 900, seed)
        assert len(sub) == 900 == len(set(sub)) and sub == cdq.fit_subset(1024, 900, seed)
        perm, info = cdq.shuffle_partners(fit, sub, tD, plen, seed)
        perm2, _ = cdq.shuffle_partners(fit, sub, tD, plen, seed)
        assert perm == perm2
        assert sorted(perm) == sorted(sub) and sorted(perm.values()) == sorted(sub)   # same endpoint multiset
        assert info["fixed_points"] == 0 and info["same_world"] == 0
        assert all(fit[a]["family"] == fit[b]["family"] for a, b in perm.items())
    assert cdq.fit_subset(1024, 900, 17) != cdq.fit_subset(1024, 900, 29)


def test_quantile_bins():
    b = cdq._quantile_bins([5, 1, 4, 2, 3, 6, 8, 7, 9, 10], 5)
    assert sorted(b) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4] and b[1] == 0 and b[9] == 4


def test_bucket_kl_exact_when_topk_full():
    torch.manual_seed(0)
    zt, zs = torch.randn(3, 11), torch.randn(3, 11)
    i, v, r = cdq.topk_cache(zt, 11)
    kl, _ = cdq.bucket_kl(zs, i, v, torch.full_like(r, float("-inf")))
    pt, lt, ls = zt.softmax(-1), zt.log_softmax(-1), zs.log_softmax(-1)
    assert torch.allclose(kl, (pt * (lt - ls)).sum(-1), atol=1e-5)
    i, v, r = cdq.topk_cache(zt, 4)
    kl4, _ = cdq.bucket_kl(zs, i, v, r)
    assert bool((kl4 >= -1e-6).all()) and bool((kl4 <= kl + 1e-5).all())   # bucketing coarsens (data processing)


def test_bootstrap_stats_deterministic():
    rng = np.random.default_rng(0)
    a, c = rng.gamma(2, 1, 200), rng.gamma(2, 1.5, 200)
    r1, r2 = cdq.ratio_R(a, c), cdq.ratio_R(a, c)
    assert r1 == r2 and r1["ci"][0] < r1["R"] < r1["ci"][1]
    m = cdq.mean_diff(a, c)
    assert abs(m["diff"] - (a - c).mean()) < 1e-12 and m["ci"][0] < m["diff"] < m["ci"][1]


if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            print("ok", k)
