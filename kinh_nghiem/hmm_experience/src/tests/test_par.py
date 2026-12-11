"""hmmloc.exp.par.pmap: identical to the serial loop, also when a worker is killed mid-run (ISSUES A92)."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["HMMLOC_PAR"] = "4"
from hmmloc.exp import par

PARENT = os.getpid()


def test_exact():
    f = lambda x: (x * 2654435761) % 1000003 / 7.0
    assert par.pmap(f, range(101)) == [f(x) for x in range(101)]
    assert par.pmap(f, []) == []
    print("PASS test_exact")


def test_worker_death(kill_items=(3, 11, 25)):
    d = tempfile.mkdtemp()

    def g(x):
        flag = os.path.join(d, str(x))
        if x in kill_items and os.getpid() != PARENT and not os.path.exists(flag):
            open(flag, "w").close(); os.kill(os.getpid(), 9)
        return x * x + 0.25
    assert par.pmap(g, range(40)) == [x * x + 0.25 for x in range(40)]
    print("PASS test_worker_death (killed workers recovered, result identical)")


if __name__ == "__main__":
    test_exact(); test_worker_death()
