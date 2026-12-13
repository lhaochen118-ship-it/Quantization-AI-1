"""End-to-end CPU smoke of the C2-01 pipeline on a tiny random Qwen2 (no network, no assets)."""
import json
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _tiny_model(d):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    words = ["[UNK]"] + [f"w{i}" for i in range(300)] + ["Passage:", "A", "B", "C", "D", "is", "the", "of", "."]
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[UNK]")
    tok.save_pretrained(d + "_tok")
    cfg = Qwen2Config(vocab_size=len(words), hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=True)
    torch.manual_seed(0)
    Qwen2ForCausalLM(cfg).save_pretrained(d)


def _items():
    import random
    r = random.Random(0)
    items = []
    for split in ("calib", "eval"):
        for grp in ("PX", "C", "M"):
            for p in range(12):
                cands = [f"w{r.randrange(300)}" for _ in range(4)]
                for member in (0, 1):
                    st = grp[member] if grp == "PX" else grp
                    prompt = " ".join(f"w{r.randrange(300)}" for _ in range(12)) + " is"
                    items.append({"id": f"{split}{grp}{p}:{member}", "pair_id": f"{split}{grp}{p}", "stratum": st,
                                  "split": split, "member": member, "prompt": prompt, "cands": cands,
                                  "y": member, "prompt_sha": f"{split}{grp}{p}{member}"})
    return items


def test_pilot_smoke(tmp_path):
    from ccipq.pilot import run_c2_01
    d = str(tmp_path / "m")
    _tiny_model(d)
    out = str(tmp_path / "out")
    os.makedirs(out)
    cfg = {"node": "C2-01", "smoke": True, "model_path": d, "tokenizer_path": d + "_tok", "smoke_items": _items(), "n_cal": 8, "n_eval_pairs": 3,
           "calib_seqs": 4, "calib_len": 128}
    os.environ["BS_CACHE"] = str(tmp_path / "bs.json")
    T, extra = run_c2_01(cfg, out)
    arms = [json.loads(x) for x in open(os.path.join(out, "arms.jsonl"))]
    names = {a["arm"] for a in arms}
    assert {"fp", "gptq_w3", "awq_w3", "infoq_style", "fidelityq_style", "prism_style", "ccipq",
            "gptq_w4_sym", "awq_w4"} <= names
    al = json.load(open(os.path.join(out, "allocations.json")))
    for k in ("ccipq", "infoq_style", "prism_style"):
        assert al[k]["bytes"] <= al["budget"]
    for a in arms:
        if a["arm"] != "fp":
            assert set(a["info"]) == {"P", "C", "X", "M", "pooled"}
