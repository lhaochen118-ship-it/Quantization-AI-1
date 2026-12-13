import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
for c in (os.path.join(os.path.dirname(os.path.dirname(HERE)), "shared"), os.path.join(os.path.dirname(HERE), "shared")):
    if os.path.exists(os.path.join(c, "lmio.py")):
        sys.path.insert(0, c)
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
