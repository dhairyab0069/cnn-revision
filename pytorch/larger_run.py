"""Train on all of MNIST and report accuracy, precision, recall and F1.

    python3 pytorch/larger_run.py                    # 50,000 train / 10,000 validation / 10,000 test
    python3 pytorch/larger_run.py --epochs 5 --batch-size 64 --lr 0.05
    python3 pytorch/larger_run.py --skip-test        # train and validate only, never touch the test split

How it works
  * Train and validation are a fixed random split of the 60,000-image MNIST training file; the test split is
    the official 10,000-image test file.
  * Every epoch is scored on validation. The weights from the epoch with the lowest validation loss are kept.
  * The test split is scored once, at the end, with those weights. Change settings only by looking at
    validation; changing them after seeing the test score makes it a validation score.
  * The test report has per-digit precision, recall and F1, their macro and weighted averages, and the
    confusion matrix. Results are written to pytorch/larger_run_result.json.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from data import load_mnist_full
from metrics import confusion_matrix, format_report, report
from model import SmallCNN


def to_images(x):                                     # (N, 28, 28, 1) -> (N, 1, 28, 28)
    return torch.as_tensor(x, dtype=torch.float32).permute(0, 3, 1, 2).contiguous()


def predict(model, x, batch_size=2000):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])


def score(model, x, y):
    logits = predict(model, x)
    return F.cross_entropy(logits, y).item(), (logits.argmax(dim=1) == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--momentum", type=float, default=0.0)
    ap.add_argument("--val-size", type=int, default=10000)
    ap.add_argument("--n-train", type=int, default=None, help="use only the first N training images (for a quick check)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-test", action="store_true", help="do not score the test split")
    a = ap.parse_args()

    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = load_mnist_full(n_val=a.val_size)
    if a.n_train:
        x_tr, y_tr = x_tr[:a.n_train], y_tr[:a.n_train]
    x_tr, x_va, x_te = to_images(x_tr), to_images(x_va), to_images(x_te)
    y_tr, y_va, y_te = (torch.as_tensor(np.array(y)).long() for y in (y_tr, y_va, y_te))   # np.array copies, so it is writable
    print(f"train {len(x_tr)}  validation {len(x_va)}  test {len(x_te)}")

    torch.manual_seed(a.seed)
    model = SmallCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum)

    best_val_loss, best_state, best_epoch = float("inf"), None, 0
    start = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = torch.randperm(len(x_tr))
        total = 0.0
        for i in range(0, len(order), a.batch_size):
            idx = order[i:i + a.batch_size]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        val_loss, val_acc = score(model, x_va, y_va)
        marker = ""
        if val_loss < best_val_loss:
            best_val_loss, best_state, best_epoch, marker = val_loss, copy.deepcopy(model.state_dict()), epoch, "  <- best so far"
        print(f"Epoch {epoch}/{a.epochs} - Loss: {total / len(x_tr):.4f} - Val Loss: {val_loss:.4f} - Val Accuracy: {val_acc:.4f}"
              f"  ({time.time() - start:.0f}s){marker}")

    model.load_state_dict(best_state)
    print(f"\nkept the weights from epoch {best_epoch} (lowest validation loss {best_val_loss:.4f})")

    val_pred = predict(model, x_va).argmax(dim=1).numpy()
    val_report = report(confusion_matrix(y_va.numpy(), val_pred))
    print("\nVALIDATION")
    print(format_report(val_report))

    if a.skip_test:
        print("\n--skip-test: the test split was not used")
        return

    # the test split is used here, once
    test_logits = predict(model, x_te)
    test_loss = F.cross_entropy(test_logits, y_te).item()
    test_matrix = confusion_matrix(y_te.numpy(), test_logits.argmax(dim=1).numpy())
    test_report = report(test_matrix)
    print(f"\nTEST  n={len(x_te)}  loss {test_loss:.4f}  accuracy {test_report['accuracy']:.4f}")
    print(format_report(test_report))
    print("\nconfusion matrix (rows: true digit, columns: predicted digit)")
    print(test_matrix)

    (HERE / "larger_run_result.json").write_text(json.dumps({
        "settings": {"epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr, "momentum": a.momentum,
                     "val_size": a.val_size, "n_train": len(x_tr), "seed": a.seed, "kept_epoch": best_epoch},
        "validation": val_report, "test": {"loss": test_loss, **test_report},
        "confusion_matrix": test_matrix.tolist()}, indent=1))
    print("\nsaved pytorch/larger_run_result.json")


if __name__ == "__main__":
    main()
