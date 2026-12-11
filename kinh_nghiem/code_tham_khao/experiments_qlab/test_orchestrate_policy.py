# [kinh_nghiem/code_tham_khao] CODE THAM KHẢO, chép NGUYÊN VĂN (chỉ thêm khối chú thích này).
# Nguồn: repo cũ Quantization-AI-, nhánh 17, đường dẫn experiments/qlab/test_orchestrate_policy.py (blob 7e52b54), lấy ngày 11/12/2026.
# Đường dẫn, biến môi trường QLAB_*/QR_* và tên plan là của repo cũ; đọc để học cách làm, không chạy thẳng trong repo mới.
# Tên tài khoản trong code/dữ liệu là alias (accNN/kNN/tNN); token Kaggle không bao giờ nằm trong file.
# test_orchestrate_policy.py — GPU tier policy and slot filling of orchestrate.py, without Kaggle.
# Rule (quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md): RTX x5 (15 min queue each) -> code_check -> L4 x5 -> RTX ...;
# T4 only for t4_ok/t4_only jobs, T4-only accounts first; up to 2 GPU + 5 CPU per account, fill one account first.
# Run: python3 test_orchestrate_policy.py
import os, sys, json, tempfile, importlib

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp()
ACC = os.path.join(TMP, "accounts.tsv")
with open(ACC, "w") as fh:                     # user token gpu_hours (fake tokens)
    for u in ("acc01", "acc02", "t4a", "t4b"):
        fh.write(f"{u} x 30\n")
json.dump({"t4_only": ["t4a", "t4b"], "no_l4": []}, open(os.path.join(TMP, "rules.json"), "w"))
SRC = os.path.join(TMP, "release")
os.makedirs(SRC)
open(os.path.join(SRC, "qlab.py"), "w").write("X = 1\n")
open(os.path.join(SRC, "jobs.py"), "w").write("def main():\n    pass\n")
open(os.path.join(SRC, "RELEASE_OK"), "w").write("ok\n")
os.environ.update(QLAB_ACCOUNTS=ACC, QLAB_WORK=os.path.join(TMP, "work"), QLAB_RESULTS=os.path.join(TMP, "res"),
                  QLAB_ACCOUNT_RULES=os.path.join(TMP, "rules.json"), QLAB_SRC_DIR=SRC)
os.makedirs(os.environ["QLAB_WORK"])
json.dump({"dataset": "owner/assets", "models": ["m"]}, open(os.path.join(os.environ["QLAB_WORK"], "assets.json"), "w"))
sys.path.insert(0, HERE)
O = importlib.import_module("orchestrate")
O.USE_L4 = True                  # RTX<->L4 cycle tests; the owner default (L4 off) is tested in test_no_l4


def job(**kw):
    j = {"id": "j", "kind": "gpu", "est_h": 1.0, "cfg": {"job": "wq", "model": "m"}, "status": "TODO", "stage": 0,
         "stage_try": 0, "attempt_total": 0, "retries": 0}
    j.update(kw)
    return j


def test_tier_cycle():
    j = job()
    seen = []
    for _ in range(4 * O.TIER_TRIES):
        seen.append(O.STAGES[j["stage"]][0])
        O.advance_stage(j)
        assert j["status"] == "TODO", j
    rtx, l4 = O.STAGES[0][0], O.STAGES[1][0]
    n = O.TIER_TRIES
    assert O.TIER_TRIES == 5 and O.QUEUE_TIMEOUT == 900
    assert seen == [rtx] * n + [l4] * n + [rtx] * n + [l4] * n, seen      # never falls to T4
    assert "CODECHECK " in open(O.EV_F).read()


def test_no_l4():
    O.USE_L4 = False
    try:
        j = job(rtx_only=True)
        for _ in range(3 * O.TIER_TRIES):
            O.advance_stage(j)
            assert j["stage"] == 0 and j["status"] == "TODO"
    finally:
        O.USE_L4 = True


def test_pinned_and_t4():
    j = job(rtx_only=True)                 # owner rule 10/12 (2nd): rtx_only also falls back to L4 x4 after 5 RTX
    seen = []
    for _ in range(2 * O.TIER_TRIES):
        seen.append(j["stage"]); O.advance_stage(j)
    assert seen == [0] * O.TIER_TRIES + [1] * O.TIER_TRIES and j["stage"] == 0, seen
    k = job(l4_only=True, stage=1)
    for _ in range(3 * O.TIER_TRIES):
        O.advance_stage(k)
        assert k["stage"] == 1
    assert O.QUEUE_TIMEOUT_BY[O.STAGES[0][0]] == 2100
    t = job(stage=len(O.STAGES) - 1)
    for _ in range(50):
        O.advance_stage(t)
    assert t["stage"] == len(O.STAGES) - 1


def test_code_check_fails_on_broken_release():
    open(os.path.join(SRC, "jobs.py"), "w").write("def main(:\n")
    try:
        j = job()
        for _ in range(O.TIER_TRIES):
            O.advance_stage(j)
        assert j["status"] == "NEEDS_FIX" and j["error_class"] == "CODE", j
        assert j["stage"] == 0
    finally:
        open(os.path.join(SRC, "jobs.py"), "w").write("def main():\n    pass\n")


def test_meta_problems():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "m.json")
    json.dump({"machine_shape": "NvidiaL4X4", "competition_sources": [], "enable_internet": True, "enable_gpu": True},
              open(p, "w"))
    probs = O.meta_problems(p, "NvidiaL4", "gemma-4-developer-agent")
    assert len(probs) == 3, probs


def test_fill_first_and_t4_preference():
    accs = O.load_accounts()
    cpu = job(kind="cpu")
    picked = []
    for _ in range(12):
        a = O.pick_account(accs, cpu)
        a["cpu_active"] += 1
        picked.append(a["user"])
    assert picked == ["acc01"] * 5 + ["acc02"] * 5 + ["t4a"] * 2, picked
    g = job()                                       # RTX: T4-only accounts are excluded, fill acc01 first
    a = O.pick_account(accs, g); a["gpu_active"] += 1
    b = O.pick_account(accs, g); b["gpu_active"] += 1
    c = O.pick_account(accs, g)
    assert (a["user"], b["user"], c["user"]) == ("acc01", "acc01", "acc02")
    t4 = job(stage=len(O.STAGES) - 1)               # T4 job: T4-only accounts first
    assert O.pick_account(accs, t4)["user"] == "t4a"
    assert O.pick_account(accs, t4, only=set(O.T4_ONLY))["user"] == "t4a"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL OK")
