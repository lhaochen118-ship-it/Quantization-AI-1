import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")  # tiny CPU models: avoid thread oversubscription
os.environ.setdefault("MKL_NUM_THREADS", "1")

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "..", "..", "shared"))
