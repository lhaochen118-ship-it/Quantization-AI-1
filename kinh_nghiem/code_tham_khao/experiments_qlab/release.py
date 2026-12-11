# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh 17, đường dẫn experiments/qlab/release.py (blob bf6c168), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
# release.py — freeze a tested snapshot of qlab.py + jobs.py for the orchestrator.
# Usage: python3 release.py [dest_dir]   (default: ./release). Runs the full test suite first; on any
# failure nothing is copied. The orchestrator/build_jobs only ever read the release directory.
import hashlib, os, shutil, subprocess, sys, time, ast

HERE = os.path.dirname(os.path.abspath(__file__))
dest = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "release")
SRC_FILES = [f for f in ("qlab.py", "speed.py", "jobs.py", "tier_slim.py", "v15_jobs.py") if os.path.exists(os.path.join(HERE, f))]
for f in SRC_FILES:
    ast.parse(open(os.path.join(HERE, f)).read())
r = subprocess.run([sys.executable, os.path.join(HERE, "test_qlab.py")], capture_output=True, text=True)
if r.returncode != 0 or "ALL TESTS PASSED" not in r.stdout:
    print(r.stdout[-3000:], r.stderr[-3000:])
    sys.exit("TESTS FAILED: release not updated")
_smk = os.path.join(HERE, "test_jobs_smoke.py")
if os.path.exists(_smk):
    import tempfile
    with tempfile.TemporaryDirectory() as _td:  # run outside the repo: the smoke writes scratch files to cwd
        r = subprocess.run([sys.executable, _smk], capture_output=True, text=True, cwd=_td, timeout=1800)
    if r.returncode != 0 or "JOBS SMOKE OK" not in r.stdout:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit("JOBS SMOKE FAILED: release not updated")
_tts = os.path.join(HERE, "test_tier_slim.py")
if os.path.exists(_tts):
    r = subprocess.run([sys.executable, _tts], capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or "TIER_SLIM TESTS OK" not in r.stdout:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit("TIER_SLIM TESTS FAILED: release not updated")
for _tf, _ok in (("test_offload.py", "ALL OFFLOAD TESTS PASSED"), ("test_gate_v14.py", "GATE V14 SMOKE OK")):   # V14
    _p = os.path.join(HERE, _tf)
    if os.path.exists(_p):
        r = subprocess.run([sys.executable, _p], capture_output=True, text=True, timeout=1800)
        if r.returncode != 0 or _ok not in r.stdout:
            print(r.stdout[-3000:], r.stderr[-3000:])
            sys.exit(f"{_tf} FAILED: release not updated")
r = subprocess.run([sys.executable, os.path.join(HERE, "test_v15.py")], capture_output=True, text=True)   # V15
if r.returncode != 0 or "V15 SMOKE OK" not in r.stdout:
    sys.exit("test_v15 FAILED:\n" + r.stdout[-3000:] + r.stderr[-3000:])
print("V15 smoke OK")
r = subprocess.run([sys.executable, os.path.join(HERE, "test_v16.py")], capture_output=True, text=True)   # V16
if r.returncode != 0 or "V16 SMOKE OK" not in r.stdout:
    sys.exit("test_v16 FAILED:\n" + r.stdout[-3000:] + r.stderr[-3000:])
print("V16 smoke OK")
r = subprocess.run([sys.executable, os.path.join(HERE, "test_v17.py")], capture_output=True, text=True)   # V17
if r.returncode != 0 or "V17 SMOKE OK" not in r.stdout:
    sys.exit("test_v17 FAILED:\n" + r.stdout[-3000:] + r.stderr[-3000:])
print("V17 smoke OK")
_spt = os.path.join(HERE, "test_speed.py")
if os.path.exists(_spt):
    # kernels must really be exercised: a python with triton (QLAB_SPEED_PYTHON) and QLAB_REQUIRE_TRITON=1
    r = subprocess.run([os.environ.get("QLAB_SPEED_PYTHON", sys.executable), _spt], capture_output=True, text=True, timeout=1800,
                       env=dict(os.environ, TRITON_INTERPRET=os.environ.get("TRITON_INTERPRET", "1"), QLAB_REQUIRE_TRITON="1"))
    if r.returncode != 0 or "SPEED TESTS OK" not in r.stdout:
        print(r.stdout[-3000:], r.stderr[-3000:])
        sys.exit("SPEED TESTS FAILED: release not updated")
tmp = dest + ".tmp"
shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
h = hashlib.sha256()
for f in SRC_FILES:
    shutil.copy2(os.path.join(HERE, f), os.path.join(tmp, f))
    h.update(open(os.path.join(HERE, f), "rb").read())
# plan gate: every job of plan.json must build into a parseable script whose CFG evaluates to the job's cfg
import json
sys.path.insert(0, HERE)
os.environ["QLAB_SRC_DIR"] = tmp
open(os.path.join(tmp, "RELEASE_OK"), "w").write("candidate\n")
from build_jobs import build_source
_jobs = []
for _pf in ("plan.json", "plan_v14.json", "plan_v17.json"):     # V14/V17: these sessions must build too
    plan_f = os.path.join(HERE, _pf)
    _jobs += json.load(open(plan_f)) if os.path.exists(plan_f) else []
for job in _jobs:
    src_txt = build_source(job["cfg"], gpu=(job["kind"] == "gpu"))
    if f"if {job['kind'] == 'gpu'} and (_smi is None" not in src_txt:
        sys.exit(f"PLAN GATE FAILED for {job['id']}: no-GPU guard missing/wrong")
    tree = ast.parse(src_txt)
    node = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "CFG"]
    got = eval(compile(ast.Expression(node[0].value), "cfg", "eval"), {"json": json})
    if len(node) != 1 or got != job["cfg"]:
        sys.exit(f"PLAN GATE FAILED for {job['id']}: release not updated")
import subprocess as _sp
for _gpu in (True, False):
    _hdr = build_source({}, gpu=_gpu).split("_r = subprocess.run(")[0]
    _p = _sp.run([sys.executable, "-c", _hdr], capture_output=True, text=True, timeout=120)
    _has = _sp.run(["nvidia-smi"], capture_output=True).returncode == 0 if shutil.which("nvidia-smi") else False
    _want_abort = _gpu and not _has
    if (_p.returncode == 3) != _want_abort or (("QLAB_NO_GPU" in _p.stdout) != _want_abort):
        sys.exit(f"NO-GPU GUARD TEST FAILED gpu={_gpu} rc={_p.returncode} out={_p.stdout[-300:]}")
print("no-GPU guard test OK")
with open(os.path.join(tmp, "RELEASE_OK"), "w") as fh:
    fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} sha256={h.hexdigest()}\n")
shutil.rmtree(dest, ignore_errors=True); os.replace(tmp, dest)
print("released", open(os.path.join(dest, "RELEASE_OK")).read().strip())
