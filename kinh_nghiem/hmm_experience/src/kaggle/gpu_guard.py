# GPU_GUARD_V1 -- KE_HOACH_V9.md section 1 (user policy, 03/12/2026): the FIRST thing every GPU kernel runs.
# ~10 % of GPU commit sessions measured on 03/12 came up on a CPU-only VM while Kaggle still reports COMPLETE, so the kernel
# itself must detect it. Prints "GPU_OK <names joined by ' | '> <count>" (flushed) or "NO_GPU <reason>" and then exits
# non-zero (code 97) so research/sched/gpu_dispatch.py re-pushes (an infra failure, not a code error).
# A marker file /kaggle/working/gpu_guard.json (or $GPU_GUARD_DIR) records the result for the dispatcher as well.
# research/sched/gpu_dispatch.py prepends this file (verbatim) + a call `_gpu_guard(<expected count>)` to the kernel's code
# file; kernels may also import it and call gpu_guard() themselves.
def _gpu_guard(expect=0, out_dir=None):
    import os as _os, sys as _sys, json as _json, time as _time, subprocess as _sp
    out_dir = out_dir or _os.environ.get("GPU_GUARD_DIR", "/kaggle/working")
    names, torch_cuda, err = [], None, ""
    try:
        import torch as _torch
        torch_cuda = bool(_torch.cuda.is_available())
        if torch_cuda:
            names = [_torch.cuda.get_device_name(i) for i in range(_torch.cuda.device_count())]
    except Exception as e:                       # torch missing / broken: fall back to nvidia-smi
        err = repr(e)[:200]
    smi = []
    try:
        r = _sp.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        smi = [x.strip() for x in r.stdout.splitlines() if x.strip()]
    except Exception:
        pass
    if torch_cuda is None:                       # no usable torch: trust nvidia-smi
        names = smi
    ok = len(names) > 0 and (not expect or len(names) >= expect)
    rec = {"ok": ok, "names": names, "count": len(names), "expect": expect, "torch_cuda": torch_cuda, "nvidia_smi": smi,
           "cpus": _os.cpu_count(), "utc": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()), "err": err}
    try:
        _os.makedirs(out_dir, exist_ok=True)
        with open(_os.path.join(out_dir, "gpu_guard.json"), "w") as f:
            _json.dump(rec, f)
    except Exception:
        pass
    if not ok:
        why = ("no CUDA device" if not names else f"expected {expect} GPUs, got {len(names)}")
        print(f"NO_GPU {why} (torch_cuda={torch_cuda}, nvidia-smi={len(smi)}, cpus={_os.cpu_count()})", flush=True)
        _sys.stderr.flush()
        _sys.exit(97)
    print(f"GPU_OK {' | '.join(names)} {len(names)}", flush=True)
    return names


gpu_guard = _gpu_guard
