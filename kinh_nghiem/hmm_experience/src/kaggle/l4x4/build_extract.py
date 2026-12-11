#!/usr/bin/env python3
"""Write extraction task specs (for build.py `extract:<json>`) from the feature bank's own meta files, so the new
multi-GPU dumps are row-aligned with the existing ones by construction.
Usage: build_extract.py [--size N] <out.json> <dataset: msls-cph|msls-sf|rc|cmu|nord|4s1|4s2|4s3|newds|stlucia|nclt|kitti_<seq>|nusc> <model,model,...> [nusc meta dir]
nusc: meta npz files of kernel k15 (kaggle/k15_nusc_meta) from the 4th argument, else $NUSC_META, else
$HMMLOC_FB/hmm-k15-nusc/dump/meta; parts nusc_<loc>_map / nusc_<loc>_q, items = CAM_FRONT image stems in meta row order.
Preprocessing = the standard 322-px dumps: every image decoded ONCE by PIL bilinear straight to 322x322 (= T.Resize((322,
322)) of the old dump kernels); salad / megaloc / dinov2 / netvlad / cosplace at 322x322, mixvpr 320x320."""
import sys, os, json, glob
import numpy as np

FB = os.environ.get("HMMLOC_FB", "/tmp/claude-0/-home-user-HMM-Develop/865660f3-ecf6-5c6c-b462-db1884ef1e8f/scratchpad/fb")
A = sys.argv[1:]; SIZE = None                    # --size N: multi-scale variant (decode + model input NxN, outputs <model>N)
if "--size" in A:
    i = A.index("--size"); SIZE = int(A[i + 1]); del A[i:i + 2]
sys.argv = sys.argv[:1] + A
out, ds, models = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
cfg = {"kind": "extract", "task_id": f"x_{ds.replace('-', '')}", "models": models, "parts": [], "key_depth": 1}
if ds.startswith("msls"):
    c = ds.split("-")[1]; z = np.load(f"{FB}/dive-vpr-nb16{'a' if c == 'cph' else 'b'}-msls/dump/meta/msls_{c}.npz", allow_pickle=True)
    cfg.update(slug="msls", decode_size=[480, 640])                 # mixed camera sizes -> one decode size (JIST/SeqVLAD CNNs)
    cfg["parts"] = [{"tag": f"msls_{c}_db", "items": [str(k) for k in z["db_keys"]]}, {"tag": f"msls_{c}_q", "items": [str(k) for k in z["q_keys"]]}]
elif ds == "rc":
    z = np.load(f"{FB}/dive-vpr-nb15a-dump/dump/meta/rc.npz", allow_pickle=True); cfg.update(slug="robotcar", path_filter="/rear")
    stem = lambda n: os.path.splitext(os.path.basename(str(n)))[0]
    cfg["parts"] = [{"tag": "rc_ref", "items": [stem(n) for n in z["ref_names"]]}, {"tag": "rc_q", "items": [stem(n) for n in z["q_names"]]}]
elif ds == "cmu":
    cfg.update(slug="cmu-seasons")
    for f in sorted(glob.glob(f"{FB}/dive-vpr-nb15b-dump/dump/meta/cmu_s*.npz")):
        z = np.load(f, allow_pickle=True); sl = os.path.basename(f)[:-4]
        stem = lambda n: os.path.splitext(str(n))[0]
        cfg["parts"] += [{"tag": f"{sl}_db", "items": [stem(n) for n in z["db_names"]]}, {"tag": f"{sl}_q", "items": [stem(n) for n in z["q_names"]]}]
elif ds == "nord":
    z = np.load(f"{FB}/dive-vpr-nb15a-dump/dump/meta/nord.npz", allow_pickle=True)
    cfg.update(slug="nordland", key_depth=2, key_digits=True)          # same frame number in every season folder
    cfg["parts"] = [{"tag": f"nord_{s}", "items": [f"{s}/{int(f)}" for f in z["frame_ids"]]} for s in [str(x) for x in z["seasons"]]]
elif ds in ("4s1", "4s2", "4s3"):
    kd = {"4s1": "hmm-k02-4s-stopgo", "4s2": "hmm-k03-4s-scene2", "4s3": "hmm-k04-4s-scene3"}[ds]
    cfg.update(slug="4seasons", path_filter="undistorted_images/cam0")
    for f in sorted(glob.glob(f"{FB}/{kd}/dump/meta/4s_*.npz")):
        z = np.load(f, allow_pickle=True); cfg["parts"].append({"tag": os.path.basename(f)[:-4], "items": [str(int(n)) for n in z["ns"]]})
elif ds == "newds":
    cfg.update(slug="", key_depth=2)
    for f in sorted(glob.glob(f"{FB}/hmm-k13-newds/dump/meta/*.npz")):
        z = np.load(f, allow_pickle=True); tag = os.path.basename(f)[:-4]
        folder = "frames" if tag.startswith("bris_") else tag.split("_", 1)[1]
        cfg["parts"].append({"tag": tag, "items": [f"{folder}/{os.path.splitext(str(n))[0]}" for n in z["names"]]})
elif ds in ("stlucia", "nclt", "boreas"):  # images acc21/stlucia-vpr-frames | nclt-cam5-<date> | boreas-vpr-images-* (<trav>/<stem>)
    cfg.update(slug="", key_depth=2)
    for f in sorted(glob.glob(f"{FB}/{ds}-vpr-dump/dump/meta/{ds}_*.npz")):
        z = np.load(f, allow_pickle=True); tag = os.path.basename(f)[:-4]; trav = tag[len(ds) + 1:]
        cfg["parts"].append({"tag": tag, "items": [f"{trav}/{os.path.splitext(str(n))[0]}" for n in z["names"]]})
elif ds == "oxford":                     # images creatorofuniverses/oxfordrobotcar-iprofi-hack-23 (<trav>/.../stereo_centre/<ts>.png)
    cfg.update(slug="oxford_robotcar", path_filter="images_small/stereo_centre")   # NOT segmentation_masks_small/
    for f in sorted(glob.glob(f"{FB}/oxford-robotcar-vpr-dump/dump/meta/oxford_*.npz")):
        z = np.load(f, allow_pickle=True); cfg["parts"].append({"tag": os.path.basename(f)[:-4], "items": [str(n) for n in z["names"]]})
elif ds.startswith("kitti_"):                                       # one task per sequence (stems repeat across sequences)
    sq = ds.split("_", 1)[1]; z = np.load(f"{FB}/hmm-k14-kitti/dump/meta/kitti_{sq}.npz", allow_pickle=True)
    cfg.update(slug="", path_filter=f"/{sq}/image_2")                 # image dataset acc30/vpr-kitti-odometry-loops
    cfg["parts"] = [{"tag": f"kitti_{sq}", "items": [os.path.splitext(str(n))[0] for n in z["names"]]}]
elif ds == "nusc":
    md = sys.argv[4] if len(sys.argv) > 4 else os.environ.get("NUSC_META", f"{FB}/hmm-k15-nusc/dump/meta")
    cfg.update(slug="nuscenes", path_filter="samples/CAM_FRONT", decode_size=[322, 322],
               model_size={"netvlad": [322, 322], "cosplace": [322, 322]})     # standard 322-px family (not "_nat")
    fs = sorted(glob.glob(f"{md}/nusc_*_map.npz") + glob.glob(f"{md}/nusc_*_q.npz"))
    assert fs, f"no nusc meta npz in {md}"
    for f in fs:
        z = np.load(f); items = [str(n) for n in z["names"]]
        assert all("__CAM_FRONT__" in n for n in items) and len(set(items)) == len(items), f
        cfg["parts"].append({"tag": os.path.basename(f)[:-4], "items": items})
else:
    raise SystemExit("unknown dataset " + ds)
if SIZE:
    cfg.update(task_id=f"{cfg['task_id']}_{SIZE}", decode_size=[SIZE, SIZE], model_size={m: [SIZE, SIZE] for m in models},
               out_name={m: f"{m}{SIZE}" for m in models})
json.dump(cfg, open(out, "w"))
print(f"{out}: {cfg['task_id']} {len(cfg['parts'])} parts, {sum(len(p['items']) for p in cfg['parts'])} images, models {models}")
