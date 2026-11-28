"""Train the PyTorch network with the chosen settings and score it once on the test split.

    python3 pytorch/score_on_test_split.py     # a few seconds; writes pytorch/test_result.json

The settings (batch size 1, learning rate 0.02, 10 epochs, seed 0) were chosen from validation
accuracy only: batch size 1 reached 91.0% and batch size 32 reached 83.5%. Run this once for the
number you report. Changing settings after seeing it makes it a validation score, not a test score.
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
from train import train_images, train_labels, val_images, val_labels, evaluate, setup

if __name__ == "__main__":
    model, optimizer, epochs, batch_size = setup(batch_size=1)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_images))
        for i in range(0, len(train_images), batch_size):
            idx = order[i:i + batch_size]
            optimizer.zero_grad()
            F.cross_entropy(model(train_images[idx]), train_labels[idx]).backward()
            optimizer.step()
    val_loss, val_acc = evaluate(model, val_images, val_labels)
    print(f"validation: loss {val_loss:.4f}  accuracy {val_acc:.4f}")

    # the test split is used here, once
    _, _, (x_test, y_test) = load_mnist()
    x_test = torch.tensor(x_test, dtype=torch.float32).permute(0, 3, 1, 2)
    y_test = torch.tensor(y_test, dtype=torch.long)
    test_loss, test_acc = evaluate(model, x_test, y_test)
    n = len(y_test)
    z = 1.96
    centre = (test_acc + z * z / 2 / n) / (1 + z * z / n)
    half = z * np.sqrt(test_acc * (1 - test_acc) / n + z * z / 4 / n / n) / (1 + z * z / n)
    with torch.no_grad():
        predicted = model(x_test).argmax(dim=1)
    confusion = np.zeros((10, 10), dtype=int)                   # rows: true digit, columns: predicted digit
    for true, pred in zip(y_test.tolist(), predicted.tolist()):
        confusion[true, pred] += 1

    result = {"n_test": n, "test_loss": test_loss, "test_accuracy": test_acc,
              "interval_95": [float(centre - half), float(centre + half)],
              "validation_accuracy": val_acc, "validation_loss": val_loss,
              "settings": {"batch_size": 1, "lr": 0.02, "epochs": 10, "seed": 0},
              "confusion_matrix": confusion.tolist()}
    (HERE / "test_result.json").write_text(json.dumps(result, indent=1))
    print(f"TEST  n={n}  loss {test_loss:.4f}  accuracy {test_acc:.4f}  95% interval {centre - half:.3f} to {centre + half:.3f}")
