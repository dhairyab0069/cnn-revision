"""Train the documented 10-epoch run, then score it once on the test split.

    python3 numpy_cnn/final_test.py     # about 6 minutes; writes images/test_result.json

The settings are the ones in make_figures.py and were fixed before the test split was looked at.
Run it once for the number you report. Changing settings after seeing this score makes it a
validation score, not a test score.
"""
import json
import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder, where data.py lives
import cnn
from data import load_mnist
from make_figures import N_TRAIN, N_VAL, EPOCHS, LR, SEED

HERE = Path(__file__).resolve().parent


def predict(x, params):
    z = cnn.conv_layer(x, params["kernels"], padding=1)
    p = cnn.max_pool(cnn.relu(z))
    return cnn.softmax(cnn.dense(cnn.flatten(p), params["W"], params["b"]))


if __name__ == "__main__":
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = load_mnist()
    one_hot = lambda labels: np.eye(10)[labels]
    rng = np.random.default_rng(SEED)
    params = {
        "kernels": rng.standard_normal((3, 3, 1, 4)) * 0.1,
        "W": rng.standard_normal((14 * 14 * 4, 10)) * 0.1,
        "b": np.zeros(10),
    }
    cnn.train(x_tr[:N_TRAIN], one_hot(y_tr[:N_TRAIN]), x_va[:N_VAL], one_hot(y_va[:N_VAL]),
              params, epochs=EPOCHS, lr=LR, seed=SEED)

    # the test split is used here, once
    test_loss, test_acc = cnn.evaluate(x_te, one_hot(y_te), params)
    preds = np.array([predict(x, params).argmax() for x in x_te])
    confusion = np.zeros((10, 10), dtype=int)                  # rows: true digit, columns: predicted digit
    for true, pred in zip(y_te, preds):
        confusion[true, pred] += 1

    result = {"n_test": len(x_te), "test_loss": test_loss, "test_accuracy": test_acc,
              "settings": {"n_train": N_TRAIN, "n_val": N_VAL, "epochs": EPOCHS, "lr": LR, "seed": SEED},
              "confusion_matrix": confusion.tolist()}
    (HERE / "images" / "test_result.json").write_text(json.dumps(result, indent=1))
    print(f"TEST  n={len(x_te)}  loss {test_loss:.4f}  accuracy {test_acc:.4f}")
    print(confusion)
