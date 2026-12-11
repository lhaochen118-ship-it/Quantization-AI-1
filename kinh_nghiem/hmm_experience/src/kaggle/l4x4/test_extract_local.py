#!/usr/bin/env python3
"""Local CPU test of task_extract through the real launcher/worker (EXTRACT_FAKE=1: tiny deterministic CNNs instead
of the VPR weights). Checks: key resolution (depth 2 + digits), mixed image sizes with a fixed decode_size and with
native-aspect decode, row order = part item order, coverage, and that the multi-worker result equals a 1-worker run.
Per-task "model_size" override (nuScenes, standard 322-px family): absent -> outputs unchanged (netvlad stays at the
native decode size); present -> netvlad/cosplace consume 322x322; with decode_size [322, 322] the input equals a single
PIL bilinear resize of the original image to 322x322 (= torchvision T.Resize((322, 322)) of the old dump kernels).
Run: python3 kaggle/l4x4/test_extract_local.py"""
import os, sys, json, tempfile, shutil, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def run(root, workers, cfgs, extra_env=None):
    job, out = os.path.join(root, f"job{workers}"), os.path.join(root, f"out{workers}")
    os.makedirs(job); os.makedirs(out)
    for f in ("common.py", "launcher.py", "worker.py", "task_extract.py"):
        shutil.copy(os.path.join(HERE, f), job)
    env = dict(os.environ, HMMJOB_DIR=job, HMMJOB_OUT=out, HMMJOB_INPUT=os.path.join(root, "input"),
               CUDA_VISIBLE_DEVICES="", EXTRACT_FAKE="1", CV_THREADS="2", **(extra_env or {}))
    bundle = {"opts": {"run_id": "xt", "wpg": 1, "cpu_workers": workers, "requested_gpus": 0}, "tasks": cfgs}
    code = f"import sys,json; sys.path.insert(0,{job!r}); import launcher; sys.exit(0 if launcher.main(json.load(open({job!r}+'/b.json'))) else 1)"
    json.dump(bundle, open(os.path.join(job, "b.json"), "w"))
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out, json.load(open(os.path.join(out, "manifest.json")))


def main():
    from PIL import Image
    root = tempfile.mkdtemp(prefix="xt_"); rng = np.random.default_rng(0)
    seasons = ["summer", "winter"]
    for s in seasons:                                                    # nordland-like: same frame ids per season
        d = os.path.join(root, "input", "nordland", s); os.makedirs(d)
        for i in range(70):
            Image.fromarray(rng.integers(0, 255, (120, 160, 3), np.uint8)).save(os.path.join(d, f"{i:05d}.png"))
    d = os.path.join(root, "input", "msls", "cph", "images"); os.makedirs(d)
    msls = []
    for i in range(45):                                                  # mixed camera sizes
        hw = [(90, 120), (120, 90), (72, 128)][i % 3]; k = f"k{i:03d}"; msls.append(k)
        Image.fromarray(rng.integers(0, 255, hw + (3,), np.uint8)).save(os.path.join(d, k + ".jpg"))
    d = os.path.join(root, "input", "mixed", "imgs"); os.makedirs(d); mixed = []
    for i in range(23):                                                  # native-aspect task WITHOUT decode_size, mixed sizes
        hw = [(120, 160), (90, 160), (160, 120)][i % 3]; k = f"m{i:03d}"; mixed.append(k)
        Image.fromarray(rng.integers(0, 255, hw + (3,), np.uint8)).save(os.path.join(d, k + ".png"))
    order = list(rng.permutation(70))
    nord = {"kind": "extract", "task_id": "x_nord", "slug": "nordland", "key_depth": 2, "key_digits": True,
            "models": ["netvlad", "salad"], "parts": [{"tag": f"nord_{s}", "items": [f"{s}/{int(i)}" for i in order]} for s in seasons]}
    ms = {"kind": "extract", "task_id": "x_msls", "slug": "msls", "models": ["cosplace", "mixvpr"], "decode_size": [64, 80],
          "parts": [{"tag": "msls_cph_db", "items": msls[:30]}, {"tag": "msls_cph_q", "items": msls[30:]}]}
    import task_extract as T, copy
    nord["unit_imgs"] = ms["unit_imgs"] = 16                            # small units -> many claims across workers
    mx = {"kind": "extract", "task_id": "x_mixed", "slug": "mixed", "models": ["netvlad", "salad", "megaloc"],
          "parts": [{"tag": "mixed_all", "items": mixed}]}
    ov = {"kind": "extract", "task_id": "x_ovr", "slug": "mixed", "models": ["netvlad", "cosplace", "salad"],
          "model_size": {"netvlad": [322, 322], "cosplace": [322, 322]}, "unit_imgs": 7,
          "parts": [{"tag": "ovr_all", "items": mixed}]}                # native decode (480x640) -> override to 322x322
    ov2 = dict(copy.deepcopy(ov), task_id="x_ovr322", decode_size=[322, 322], parts=[{"tag": "ovr322_all", "items": mixed}])
    outs = {}
    for w in (1, 3):            # 1 worker: CPU fallback batch rule; 3 workers: the automatic batch probe (forced on CPU)
        m2 = copy.deepcopy(mx); m2["unit_imgs"] = 16 if w == 1 else 5   # different unit cuts -> output must not change
        o, man = run(root, w, {"x_nord": nord, "x_msls": ms, "x_mixed": m2, "x_ovr": ov, "x_ovr322": ov2},
                     {"EXTRACT_PROBE_CPU": "1"} if w == 3 else None); outs[w] = o
        ck = man["checks"]
        for tid in ("x_nord", "x_msls", "x_mixed", "x_ovr", "x_ovr322"):
            assert ck[tid]["missing"] == 0 and ck[tid]["dup"] == 0 and ck[tid]["oom_splits"] == 0, ck[tid]
            probes = ck[tid]["batch_probe"]
            if w == 3:
                assert probes and all(v["rule"] == "probe" and str(v["chosen"]) in v["ips"] for v in probes.values()), probes
            else:
                assert all(v["rule"] == "cpu_fallback" for v in probes.values()), probes
        print(w, "workers:", {t: (ck[t]["img_per_s_median"], list(ck[t]["batch_probe"].values())[0]) for t in ck})
    for m, tags in (("netvlad", ["nord_summer", "nord_winter", "mixed_all"]), ("salad", ["nord_summer", "mixed_all"]),
                    ("megaloc", ["mixed_all"]), ("cosplace", ["msls_cph_db", "msls_cph_q"]), ("mixvpr", ["msls_cph_q"]),
                    ("netvlad", ["ovr_all", "ovr322_all"]), ("cosplace", ["ovr_all", "ovr322_all"]), ("salad", ["ovr_all", "ovr322_all"])):
        for t in tags:
            a, b = np.load(f"{outs[1]}/dump/{m}/{t}.npy"), np.load(f"{outs[3]}/dump/{m}/{t}.npy")
            assert a.shape == b.shape and np.allclose(a.astype(np.float32), b.astype(np.float32), atol=2e-3), (m, t)
            assert np.allclose(np.linalg.norm(a.astype(np.float32), axis=1), 1, atol=1e-2)
    # row order: recompute one Nordland row directly with the same fake model
    import torch
    sys.path.insert(0, HERE); os.environ["EXTRACT_FAKE"] = "1"
    fwd = T.build_model("netvlad", "cpu"); sz = (480, 640)              # 160x120 -> long side 640
    def direct(path, size, msize=None, f=fwd):
        im = Image.open(path).convert("RGB")
        x = torch.from_numpy(np.asarray(im.resize((size[1], size[0]), Image.BILINEAR)).copy()).permute(2, 0, 1)[None]
        return torch.nn.functional.normalize(f(T._prep(x, msize, "cpu")), dim=1).detach().numpy()[0]
    for r in (5, 69):                                                    # a middle row and the LAST (padded batch) row
        i = int(order[r]); y = direct(os.path.join(root, "input", "nordland", "winter", f"{i:05d}.png"), sz)
        got = np.load(f"{outs[3]}/dump/netvlad/nord_winter.npy")[r].astype(np.float32)
        assert np.allclose(y, got, atol=2e-3), (r, y[:4], got[:4])
    for r in (1, 22):                                                    # mixed sizes: ONE decode size per part (first image 120x160)
        y = direct(os.path.join(root, "input", "mixed", "imgs", f"m{r:03d}.png"), sz)
        for w in (1, 3):
            got = np.load(f"{outs[w]}/dump/netvlad/mixed_all.npy")[r].astype(np.float32)
            assert np.allclose(y, got, atol=2e-3), ("mixed", r, w)
    # model_size override: (a) absent -> MODEL_SIZE (old behaviour, checked above: netvlad mixed_all = native 480x640);
    # (b) present -> netvlad / cosplace at 322x322, salad unchanged (322x322 either way)
    assert T.model_size(None, "netvlad") is None and T.model_size({}, "cosplace") is None and T.model_size(mx, "mixvpr") == (320, 320)
    assert T.model_size(ov, "netvlad") == (322, 322) and T.model_size(ov, "cosplace") == (322, 322) and T.model_size(ov, "salad") == (322, 322)
    assert T.model_size({"model_size": {"salad": None}}, "salad") is None and T.model_size(ov, "mixvpr") == (320, 320)
    fcos = T.build_model("cosplace", "cpu"); fsal = T.build_model("salad", "cpu")
    for r in (0, 4, 22):
        pth = os.path.join(root, "input", "mixed", "imgs", f"m{r:03d}.png")
        for w in (1, 3):
            nat = np.load(f"{outs[w]}/dump/netvlad/mixed_all.npy")[r].astype(np.float32)
            for tag, dsz in (("ovr_all", sz), ("ovr322_all", (322, 322))):
                for m, f_ in (("netvlad", fwd), ("cosplace", fcos), ("salad", fsal)):
                    got = np.load(f"{outs[w]}/dump/{m}/{tag}.npy")[r].astype(np.float32)
                    y = direct(pth, dsz, (322, 322), f_)
                    assert np.allclose(y, got, atol=2e-3), ("override", tag, m, r, w)
                    if m == "netvlad":
                        assert not np.allclose(direct(pth, dsz, None, f_), got, atol=2e-3) or dsz == (322, 322), (tag, r)
                        assert not np.allclose(nat, got, atol=2e-3), ("override had no effect", tag, r, w)
        # decode_size 322: ONE PIL bilinear resize of the original image straight to 322x322, no second resize
        im = Image.open(pth).convert("RGB").resize((322, 322), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255
        x = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        y = torch.nn.functional.normalize(fwd(x), dim=1).detach().numpy()[0]
        assert np.allclose(y, np.load(f"{outs[3]}/dump/netvlad/ovr322_all.npy")[r].astype(np.float32), atol=2e-3), ("T.Resize-equivalence", r)
    # pure pieces: batch choice and OOM splitting
    assert T.choose_batch({8: 100.0, 16: 180.0, 32: 196.0, 64: 200.0}) == 32       # 196 >= 0.97*200, 180 is not
    assert T.choose_batch({8: 50.0}) == 8

    class St: pass
    st = St(); st.dev = "cpu"; st.prec = {"m": ("fp32", 1.0, 1.0)}; calls = []
    def fake(x):                                     # behaves like a GPU model that runs out of memory above 3 images
        calls.append(len(x))
        if len(x) > 3: raise torch.cuda.OutOfMemoryError("fake OOM")
        return x.mean(dim=(2, 3))
    st.models = {"m": fake}; T.MODEL_SIZE["m"] = None
    xb = torch.randint(0, 256, (10, 3, 8, 8), dtype=torch.uint8)
    y, k = T._forward_safe(st, xb, ["m"])
    ref = torch.nn.functional.normalize(T._prep(xb, None, "cpu").mean(dim=(2, 3)), dim=1).numpy()
    assert tuple(y["m"].shape) == (10, 3) and k > 0 and np.allclose(y["m"].float().numpy(), ref, atol=2e-3), (k, calls)
    print("EXTRACT LOCAL TEST PASSED (decode", sz, f"| OOM split test: {k} splits, calls {calls})")
    shutil.rmtree(root)


if __name__ == "__main__":
    sys.path.insert(0, HERE); main()
