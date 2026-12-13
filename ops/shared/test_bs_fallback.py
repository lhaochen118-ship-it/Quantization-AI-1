import os, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__))
os.environ["BS_CACHE"] = os.path.join(tempfile.mkdtemp(), "c.json")
import bs_fallback as B


class OOM(Exception):
    pass
OOM.__name__ = "OutOfMemoryError"


def test_pick_largest_fitting():
    calls = []
    def f(bs):
        calls.append(bs)
        if bs > 300:
            raise OOM("CUDA out of memory")
        return bs * 2
    r, bs = B.run_with_fallback(f, "k", log=lambda *_: None)
    assert (r, bs) == (600, 300) and calls[:4] == [512, 500, 450, 400]
    calls.clear()
    r, bs = B.run_with_fallback(f, "k", log=lambda *_: None)   # cached: starts at 300
    assert calls == [300]


def test_non_oom_raises():
    def f(bs):
        raise ValueError("bug")
    try:
        B.run_with_fallback(f, "k2", log=lambda *_: None)
        assert False
    except ValueError:
        pass


def test_iter_batches():
    def f(chunk):
        if len(chunk) > 100:
            raise OOM("out of memory")
        return sum(chunk)
    out = B.iter_batches(list(range(1000)), f, "k3", log=lambda *_: None)
    assert sum(out) == sum(range(1000))


if __name__ == "__main__":
    test_pick_largest_fitting(); test_non_oom_raises(); test_iter_batches(); print("3 passed")
