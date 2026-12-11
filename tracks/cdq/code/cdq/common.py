"""Shared helpers for the CDQ track: lmio import, timers, output writers, tiny offline models for smoke tests.
No quantization logic here."""
import os, sys, json, time, hashlib, contextlib

_HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(_HERE)


def _import_lmio():
    try:
        import lmio  # noqa: F401  (bundled next to run.py on Kaggle, or on sys.path)
        return lmio
    except ImportError:
        pass
    cands = [os.environ.get("QTRI_SHARED_DIR", "")]
    d = CODE_DIR
    for _ in range(6):  # walk up: tracks/cdq/code -> tracks/shared ; ops/releases/cdq/code -> .../shared
        cands += [os.path.join(d, "shared"), os.path.join(d, "tracks", "shared")]
        d = os.path.dirname(d)
    for c in cands:
        if c and os.path.exists(os.path.join(c, "lmio.py")):
            sys.path.insert(0, c)
            import lmio  # noqa: F811
            return lmio
    raise ImportError("tracks/shared/lmio.py not found (set QTRI_SHARED_DIR)")


lmio = _import_lmio()


def sha16(x):
    if not isinstance(x, (bytes, bytearray)):
        x = str(x).encode("utf-8")
    return hashlib.sha256(x).hexdigest()[:16]


def stable_int(s, mod=2**63 - 1):
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:16], 16) % mod


class Timer:
    def __init__(self):
        self.t = {}

    @contextlib.contextmanager
    def __call__(self, name):
        t0 = time.time()
        try:
            yield
        finally:
            self.t[name] = round(self.t.get(name, 0.0) + time.time() - t0, 3)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_default)
    os.replace(tmp, path)


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def append_jsonl(path, rec):
    lmio.append_jsonl(path, json.loads(json.dumps(rec, default=_default)))


def device_of(cfg):
    import torch
    if cfg.get("device"):
        return cfg["device"]
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------------------------- tiny offline models
SMOKE_WORDS = None


def tiny_tokenizer(corpus_texts, vocab_size=512):
    """Offline BPE tokenizer (no downloads) with a chat template, for CPU smoke tests only."""
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<unk>", "<pad>", "<eos>", "<|user|>", "<|assistant|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tk.train_from_iterator(list(corpus_texts) + ["Answer: A", "Answer: B", " A", " B"] * 300, tr)
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    tok.chat_template = ("{% for m in messages %}<|user|>{{ m['content'] }}\n{% endfor %}"
                         "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    return tok


def tiny_model(family, vocab_size, seed=0, hidden=64, layers=2, inter=128):
    import torch
    from transformers import Qwen2Config, LlamaConfig, AutoModelForCausalLM
    torch.manual_seed(seed)
    kw = dict(vocab_size=vocab_size, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=True)
    conf = LlamaConfig(**kw) if family == "llama" else Qwen2Config(**kw)
    m = AutoModelForCausalLM.from_config(conf).float().eval()
    with torch.no_grad():  # make logits non-degenerate so margins are informative
        for p in m.parameters():
            if p.dim() == 2:
                p.mul_(3.0)
    return m


def load_lm(cfg, timer, corpus_for_smoke=None):
    """(model, tok, prov). Smoke -> tiny random model built offline; else lmio asset (fail loudly if missing)."""
    import torch
    if cfg.get("smoke"):
        torch.set_num_threads(1)  # tiny CPU models: multi-thread overhead dominates (measured ~50x slower with 4)
        t0 = time.time()
        tok = tiny_tokenizer(corpus_for_smoke or ["hello world"])
        fam = "llama" if "llama" in cfg.get("model", "").lower() else "qwen"
        model = tiny_model(fam, len(tok), seed=cfg.get("seed", 17))
        dt = time.time() - t0
        timer.t["model_load"] = round(dt, 3)
        print(f"QTRI_LOAD tiny-{fam} {dt:.1f}s", flush=True)
        return model, tok, {"repo": f"tiny-{fam}", "load_s": round(dt, 2), "dtype": "float32", "src": "synthetic"}
    repo = cfg["model"]
    if lmio.find_model(repo) is None:
        lmio.fail(f"missing asset {repo}")
    dev = device_of(cfg)
    dtype = "bfloat16" if dev != "cpu" else "float32"
    model, tok, prov = lmio.load_model(repo, dtype=dtype, device=dev, attn=cfg.get("attn", "sdpa"))
    timer.t["model_load"] = prov["load_s"]
    for p in model.parameters():
        p.requires_grad_(False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    torch.backends.cuda.matmul.allow_tf32 = True
    return model, tok, prov


def env_lock():
    """Installed distribution versions (environment.lock); no pip invoked."""
    try:
        from importlib import metadata
        return sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata["Name"])
    except Exception as e:  # noqa: BLE001
        return [f"error: {e!r}"]
