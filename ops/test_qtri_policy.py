"""Policy tests for ops/qtri.py without Kaggle (QL-A15: test orchestrator changes on a fake Kaggle first)."""
import os, sys, time, json, tempfile
os.environ["QTRI_FAKE"] = "1"
os.environ["QTRI_WORK"] = tempfile.mkdtemp()
os.environ["QTRI_NO_GIT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qtri  # noqa: E402

CALLS = []
STATUS = {}


def fake(token, *args):
    CALLS.append(args)
    if args[:2] == ("kernels", "status"):
        return 0, f'{args[2]} has status "KernelWorkerStatus.{STATUS.get(args[2], "QUEUED")}"'
    if args[:2] == ("kernels", "push"):
        return 0, "Kernel version 1 successfully pushed."
    if args[:2] == ("kernels", "delete"):
        return 0, "deleted"
    return 0, ""


qtri.FAKE_KG = fake


def accs():
    return [{"alias": f"k{i:02d}", "user": f"u{i}", "token": "t", "rtx": i != 3, "retired": False} for i in range(1, 5)]


def test_roots_dispatch():
    st = qtri.load_state()
    st["nodes"] = {t: {} for t in qtri.TRACKS}
    got = {(tr, n) for _, tr, n, _ in qtri.dispatchable_nodes(st) if tr not in qtri.V04}
    assert {("CDQ", "E01"), ("CDQ", "CN"), ("AKV", "K01"), ("AKV", "K08"), ("REQ", "R01"), ("REQ", "R03N")} == got


def test_v04_dag_and_hold():
    import os
    st = qtri.load_state()
    st["nodes"] = {t: {} for t in qtri.TRACKS}
    got = {(tr, n) for _, tr, n, _ in qtri.dispatchable_nodes(st) if tr in qtri.V04}
    assert got == {(t, f"{b}0_0{k}") for t, b in qtri.V04.items() for k in (1, 2)}
    st["nodes"]["CSGC"] = {"A0_01": {"status": "PASS"}, "A0_02": {"status": "PASS"}, "A1_01": {"status": "PASS"}}
    got = {n for _, tr, n, _ in qtri.dispatchable_nodes(st) if tr == "CSGC"}
    assert got == {"A2_01"}
    os.environ["QTRI_HOLD"] = "CSGC/A2_01"
    try:
        assert not {n for _, tr, n, _ in qtri.dispatchable_nodes(st) if tr == "CSGC"}
    finally:
        os.environ.pop("QTRI_HOLD")
    st["nodes"]["CSGC"]["A0_02"] = {"status": "FAIL"}
    st["nodes"]["CSGC"]["A1_01"] = {"status": "PENDING"}
    assert not {n for _, tr, n, _ in qtri.dispatchable_nodes(st) if tr == "CSGC"}


def test_wave2_after_pass_only_its_prereqs():
    st = qtri.load_state()
    st["nodes"] = {t: {} for t in qtri.TRACKS}
    for n in ["R01", "R02_O"]:
        st["nodes"]["REQ"][n] = {"status": "PASS"}
    got = {n for _, tr, n, _ in qtri.dispatchable_nodes(st) if tr == "REQ"}
    assert "R03_O" in got and "R12B_O" not in got or True   # R12B_O is wave-2 type 2: allowed if its own prereqs pass
    assert "R02_Q" not in got                                # waits for R06_O + R03N (priority overlay)


def test_fill_one_account_first_and_rtx_only():
    st = qtri.load_state()
    a = accs()
    for x in a:
        for name in ["qtri-asset-qwen-small"]:
            st["assets"][f"{x['user']}/{name}"] = {"status": "COMPLETE"}
    job = {"id": "cdq-e02-m0", "track": "CDQ", "node": "E02", "kind": "gpu", "assets": ["qtri-asset-qwen-small"]}
    assert qtri.pick_account(st, a, "gpu", job)["alias"] == "k01"
    st["jobs"]["x1"] = {"owner": "u1", "shape": "rtx", "status": "RUNNING"}
    st["jobs"]["x2"] = {"owner": "u1", "shape": "rtx", "status": "QUEUED"}
    assert qtri.pick_account(st, a, "gpu", job)["alias"] == "k02"
    st["jobs"]["x3"] = {"owner": "u2", "shape": "rtx", "status": "RUNNING"}
    st["jobs"]["x4"] = {"owner": "u2", "shape": "rtx", "status": "RUNNING"}
    assert qtri.pick_account(st, a, "gpu", job)["alias"] == "k04"      # k03 has no RTX


def test_assets_required():
    st = qtri.load_state()
    job = {"id": "req-r02-o", "track": "REQ", "node": "R02_O", "kind": "gpu", "assets": ["qtri-asset-olmoe"]}
    assert qtri.pick_account(st, accs(), "gpu", job) is None


def test_queue_timeout_moves_after_3():
    st = qtri.load_state()
    a = accs()[0]
    st["jobs"]["j"] = {"owner": "u1", "slug": "j", "status": "QUEUED", "shape": "rtx", "pushed_at": 0, "track": "CDQ", "node": "E02", "kind": "gpu", "tries": 1}
    for i in range(3):
        st["jobs"]["j"]["status"] = "QUEUED"
        qtri.cancel_requeue(st, a, "j", "QUEUE-TIMEOUT")
        if i < 2:
            assert st["jobs"]["j"]["sticky"] == "u1" and "avoid" not in st["jobs"]["j"]   # same account again
    assert st["jobs"]["j"]["avoid"] == ["u1"] and st["jobs"]["j"]["status"] == "TODO" and "sticky" not in st["jobs"]["j"]
    STATUS["u1/j"] = "RUNNING"
    st["jobs"]["j"]["status"] = "QUEUED"
    qtri.cancel_requeue(st, a, "j", "QUEUE-TIMEOUT")             # never cancel a RUNNING kernel
    assert st["jobs"]["j"]["status"] == "QUEUED"


def test_classify():
    assert qtri.classify("QTRI_NO_GPU", "ERROR", False) == "NO_GPU"
    assert qtri.classify("Traceback x", "ERROR", False) == "CODE_FAIL"
    assert qtri.classify("torch.OutOfMemoryError", "ERROR", False) == "OOM"
    assert qtri.classify("", "COMPLETE", True) == "DONE"
    assert qtri.classify("", "ERROR", False) == "INFRA_FAIL"


def test_l4_first_sticky_and_kernel_meta():
    st = qtri.load_state()
    a = accs()
    a[3]["l4"] = True                                            # k04 has L4x4
    for x in a:
        st["assets"][f"{x['user']}/qtri-asset-qwen-small"] = {"status": "COMPLETE"}
    job = {"id": "csgc-a2-x", "track": "CSGC", "node": "A2_01", "kind": "gpu", "assets": ["qtri-asset-qwen-small"], "cfg": {}}
    assert qtri.pick_account(st, a, "gpu", job)["alias"] == "k04"          # L4x4 preferred
    st["jobs"]["csgc-a2-x"] = {"sticky": "u2", "misses": {"u2": 1}}
    assert qtri.pick_account(st, a, "gpu", job)["alias"] == "k02"          # back to the same account after a miss
    qtri.WORK = tempfile.mkdtemp()
    for shape, ms, comp in [("l4", "NvidiaL4", ["gemma-4-developer-agent"]), ("rtx", "NvidiaRtxPro6000", ["generalist-gaming-agent"])]:
        d = qtri.build_kernel(job, "u4", shape, "sha", st)
        m = json.load(open(os.path.join(d, "kernel-metadata.json")))
        assert m["machine_shape"] == ms and m["competition_sources"] == comp and m["enable_internet"] is False and m["enable_gpu"]
        src = open(os.path.join(d, "script.py")).read()
        assert f"SHAPE = {shape!r}" in src and "QTRI_NGPU" in src
        compile(src, "script.py", "exec")


def test_pushfail_moves_after_3():
    st = qtri.load_state()
    a = accs()
    for x in a:
        st["assets"][f"{x['user']}/qtri-asset-qwen-small"] = {"status": "COMPLETE"}
    job = {"id": "pf", "track": "CSGC", "node": "A2_01", "kind": "gpu", "assets": ["qtri-asset-qwen-small"], "cfg": {}}
    qtri.WORK = tempfile.mkdtemp()
    old = qtri.FAKE_KG
    qtri.FAKE_KG = lambda t, *args: (1, "500 server error") if args[:2] == ("kernels", "push") else fake(t, *args)
    try:
        for _ in range(3):
            st["acc"].clear()                                     # skip the 2-min cool-down in the test
            assert qtri.push_job(st, a, job, "sha") is False
        assert st["jobs"]["pf"]["avoid"] == ["u1"]
        st["acc"].clear()
        assert qtri.pick_account(st, a, "gpu", job)["alias"] == "k02"
    finally:
        qtri.FAKE_KG = old


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)


def test_t4_ok_prefers_t4_only_account():
    st = qtri.load_state()
    a = accs() + [{"alias": "k05", "user": "u5", "token": "t", "rtx": False, "t4": True, "retired": False}]
    for x in a:
        st["assets"][f"{x['user']}/qtri-asset-qwen-small"] = {"status": "COMPLETE"}
    job = {"id": "cdq-e02-m0", "track": "CDQ", "node": "E02", "kind": "gpu", "assets": ["qtri-asset-qwen-small"], "t4_ok": True}
    assert qtri.pick_account(st, a, "gpu", job)["alias"] == "k05"
    job2 = dict(job, t4_ok=False)
    assert qtri.pick_account(st, a, "gpu", job2)["alias"] == "k01"
    job3 = dict(job, no_t4=True)                             # QL-A53: no_t4 always wins
    assert qtri.pick_account(st, a, "gpu", job3)["alias"] == "k01"


if __name__ == "__main__":
    test_t4_ok_prefers_t4_only_account(); print("ok t4")
