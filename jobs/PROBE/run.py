"""Environment probe (not a V0.2 job): image versions, GPU presence, mounted assets."""
import json, os, subprocess, sys
info = {"python": sys.version}
for m in ("torch", "transformers", "bitsandbytes", "accelerate", "pandas", "pyarrow", "safetensors"):
    try:
        info[m] = __import__(m).__version__
    except Exception as e:
        info[m] = "MISSING " + repr(e)[:80]
try:
    import torch
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        info["capability"] = torch.cuda.get_device_capability(0)
except Exception as e:
    info["torch_err"] = repr(e)
info["inputs"] = subprocess.run("find /kaggle/input -maxdepth 4 | head -60", shell=True, capture_output=True, text=True).stdout
print(json.dumps(info, indent=1))
json.dump(info, open("/kaggle/working/probe.json", "w"), indent=1)
