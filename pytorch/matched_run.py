"""Run the PyTorch network from the NumPy network's starting weights and compare the whole run.

    python3 pytorch/matched_run.py

Everything is matched to the NumPy run in numpy_cnn/make_figures.py and final_test.py: the same starting weights
(NumPy rng seed 0), the same 1,000 / 200 / 500 split, batch size 1, plain SGD with learning rate 0.02,
10 epochs, and the same image order each epoch. It uses float64 like NumPy, so any difference left over
is rounding, not a different starting point.

Compares against numpy_cnn/images/history.json (NumPy per-epoch numbers) and numpy_cnn/images/test_result.json (NumPy test score).
The test split is scored here once more for this matched model; the settings were not changed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from data import load_mnist
from model import SmallCNN, load_numpy_params

N_TRAIN, N_VAL, EPOCHS, LR, SEED = 1000, 200, 10, 0.02, 0


def to_tensor(images):
    return torch.as_tensor(images, dtype=torch.float64).permute(0, 3, 1, 2)


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        return F.cross_entropy(logits, y).item(), (logits.argmax(dim=1) == y).double().mean().item()


if __name__ == "__main__":
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = load_mnist()
    x_tr, y_tr = to_tensor(x_tr[:N_TRAIN]), torch.as_tensor(y_tr[:N_TRAIN]).long()
    x_va, y_va = to_tensor(x_va[:N_VAL]), torch.as_tensor(y_va[:N_VAL]).long()
    x_te, y_te = to_tensor(x_te), torch.as_tensor(y_te).long()

    # the NumPy network's starting weights: same draws as numpy_cnn/make_figures.py
    rng = np.random.default_rng(SEED)
    start = {"kernels": rng.standard_normal((3, 3, 1, 4)) * 0.1,
             "W": rng.standard_normal((14 * 14 * 4, 10)) * 0.1,
             "b": np.zeros(10)}
    model = load_numpy_params(SmallCNN().double(), start)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)

    shuffle = np.random.default_rng(SEED)              # cnn.train draws its image order from this generator
    ours = []
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for i in shuffle.permutation(N_TRAIN):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x_tr[i:i + 1]), y_tr[i:i + 1])
            loss.backward()
            optimizer.step()
            total += loss.item()
        val_loss, val_acc = evaluate(model, x_va, y_va)
        ours.append((total / N_TRAIN, val_loss, val_acc))

    numpy_history = json.loads((HERE.parent / "numpy_cnn" / "images" / "history.json").read_text())["history"]
    print("epoch |   train loss (NumPy / PyTorch) |     val loss (NumPy / PyTorch) | val acc (NumPy / PyTorch)")
    for e, (a, b) in enumerate(zip(numpy_history, ours), 1):
        print(f"{e:5d} |   {a[0]:.6f} / {b[0]:.6f}       |   {a[1]:.6f} / {b[1]:.6f}       |   {a[2]:.4f} / {b[2]:.4f}")
    worst = max(abs(a[k] - b[k]) for a, b in zip(numpy_history, ours) for k in range(3))
    print(f"\nlargest difference in any number above: {worst:.2e}")

    test_loss, test_acc = evaluate(model, x_te, y_te)
    numpy_test = json.loads((HERE.parent / "numpy_cnn" / "images" / "test_result.json").read_text())
    print(f"test: NumPy loss {numpy_test['test_loss']:.6f} accuracy {numpy_test['test_accuracy']:.4f}"
          f"   PyTorch loss {test_loss:.6f} accuracy {test_acc:.4f}")

    (HERE / "matched_run_result.json").write_text(json.dumps(
        {"pytorch_history": ours, "numpy_history": numpy_history, "largest_difference": worst,
         "pytorch_test": {"loss": test_loss, "accuracy": test_acc},
         "numpy_test": {"loss": numpy_test["test_loss"], "accuracy": numpy_test["test_accuracy"]}}, indent=1))
