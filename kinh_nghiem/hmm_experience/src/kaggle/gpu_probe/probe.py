# Tiny GPU canary for research/sched/gpu_dispatch.py (A74: verify one kernel really runs within 5 min). The dispatcher
# prepends kaggle/gpu_guard.py, so by the time this runs "GPU_OK ..." has been printed. Writes /kaggle/working/probe.json.
import time, json, os, subprocess
t0 = time.time(); R = {"start_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "cpus": os.cpu_count()}
try:
    R["nvidia_smi"] = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True,
                                     capture_output=True, text=True, timeout=60).stdout.strip()
except Exception as e:
    R["nvidia_smi"] = repr(e)
import torch
R["torch"] = torch.__version__; R["dev"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
torch.manual_seed(0)
a = torch.randn(2048, 2048, device="cuda", dtype=torch.float64); s = float((a @ a.T).trace().item())
R["checksum_f64"] = s; R["elapsed_s"] = round(time.time() - t0, 2)
print("PROBE", json.dumps(R), flush=True)
json.dump(R, open("/kaggle/working/probe.json", "w"), indent=1)
