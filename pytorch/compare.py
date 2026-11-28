"""Check the PyTorch network against the NumPy one in ../cnn.py.

    python3 pytorch/compare.py

Same weights, same image: do the two networks agree?
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cnn
from data import load_mnist
from model import SmallCNN


# 1. SAME STARTING WEIGHTS
# TODO: NumPy params like cnn.py's run: kernels (3,3,1,4), W (784,10), b (10,)  (rng = np.random.default_rng(0))
# TODO: copy them into SmallCNN. Two traps:
#       - conv kernels: NumPy (kh, kw, c_in, c_out)  vs  PyTorch (c_out, c_in, kh, kw)
#       - dense input: NumPy flattens as (h, w, c)   vs  PyTorch (c, h, w), so W's rows must be reordered
#       use float64 on both sides so any difference is a bug, not rounding


# 2. LOGITS
# TODO: one MNIST image through both networks; compare the 10 logits


# 3. GRADIENTS
# TODO: one training step on each; compare the gradients of the kernels, W and b
#       (hint: cnn.train_step with lr=1.0 changes the weights by exactly the gradient)


# 4. A SHORT RUN
# TODO: the same 200 SGD steps (batch size 1, same image order) in both; compare the weights afterwards
