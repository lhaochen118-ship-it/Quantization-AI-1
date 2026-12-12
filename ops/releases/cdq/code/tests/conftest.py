import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("QTRI_INPUT_ROOT", "/nonexistent_qtri_input")  # never touch real assets in tests
import torch
torch.set_num_threads(1)
