"""Local CPU pre-validation of the C2-01 quantizer reimplementations against the OFFICIAL AutoGPTQ / AutoAWQ
checkpoints of Qwen2.5-0.5B-Instruct (CDQ §8.3 lesson). Small calibration (WikiText-2 train, 16 x 512 tokens) and a
WikiText-2 test subset (40 x 512 tokens) -- a de-risking check, NOT the C2-01 validation (which uses 128 x 2048 C4
tokens and the full test set on GPU). Usage: python tools/validate_quant_cpu.py <out_dir> <model> <gptq_ref> <awq_ref>
<wt2_dir>"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import torch  # noqa: E402
import pandas as pd  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
from ccipq import pilot, quant  # noqa: E402
from ccipq.common import sha16  # noqa: E402

out, mp, gref, aref, wt = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
os.environ["BS_CACHE"] = os.path.join(out, "bs_cache.json")
torch.set_num_threads(2)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(mp)
model = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.float32).eval()
R = pilot.Runner(model, tok, "cpu")


def chunks(path, n, L, skip_empty=True):
    ids = tok("\n\n".join(pd.read_parquet(path)["text"].tolist()), add_special_tokens=False)["input_ids"]
    return [torch.tensor(ids[i:i + L]) for i in range(0, len(ids) - L + 1, L)][:n]


calib = chunks(os.path.join(wt, "train.parquet"), 16, 512)
windows = chunks(os.path.join(wt, "test.parquet"), 40, 512)
res = {"calib_sha": sha16(b"".join(x.numpy().tobytes() for x in calib)),
       "windows_sha": sha16(b"".join(x.numpy().tobytes() for x in windows)), "arms": {}}


def rec(name):
    res["arms"][name] = R.ppl(windows)
    print(name, res["arms"][name], round(time.time() - t0), flush=True)
    json.dump(res, open(os.path.join(out, "validation_cpu.json"), "w"), indent=1)


rec("fp")
allm = list(R.lin)
R.set_weights({n: quant.rtn(m.weight.data.float(), 4, sym=True) for n, m in R.lin.items()})
rec("rtn_w4_sym")
R.restore_fp()
R.set_state(pilot.official_state(gref, "gptq"))
rec("official_gptq_int4")
R.restore_fp()
R.set_state(pilot.official_state(aref, "awq"))
rec("official_awq_int4")
w = pilot.gptq_model(R, calib, {n: 4 for n in allm}, sym=True)
R.restore_fp(); R.set_weights(w)
rec("gptq_w4_sym_ours")
w = pilot.awq_model(R, calib, 4)
R.restore_fp(); R.set_weights(w)
rec("awq_w4_ours")
R.restore_fp()
R.set_weights({n: quant.rtn(m.weight.data.float(), 3) for n, m in R.lin.items()})
rec("rtn_w3")
w = pilot.gptq_model(R, calib, {n: 3 for n in allm})
R.restore_fp(); R.set_weights(w)
rec("gptq_w3_ours")
res["rel_gptq_vs_official"] = res["arms"]["gptq_w4_sym_ours"] / res["arms"]["official_gptq_int4"] - 1
res["rel_awq_vs_official"] = res["arms"]["awq_w4_ours"] / res["arms"]["official_awq_int4"] - 1
res["wall_s"] = round(time.time() - t0)
json.dump(res, open(os.path.join(out, "validation_cpu.json"), "w"), indent=1)
print(json.dumps(res))
