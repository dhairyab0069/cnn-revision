"""Precision, recall and F1 from a confusion matrix.

    from metrics import confusion_matrix, report, format_report

The confusion matrix has one row per true class and one column per predicted class.
For class c:
    precision = TP / (TP + FP)   of everything predicted as c, how much really was c
    recall    = TP / (TP + FN)   of everything that really was c, how much was found
    f1        = 2 * precision * recall / (precision + recall)
A class that is never predicted has no precision (0/0); it is reported as 0.
"""
import numpy as np


def confusion_matrix(y_true, y_pred, n_classes=10):
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix


def _divide(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def report(matrix):
    matrix = np.asarray(matrix)
    tp = np.diag(matrix).astype(float)
    predicted = matrix.sum(axis=0)          # column sums: TP + FP
    actual = matrix.sum(axis=1)             # row sums:    TP + FN
    precision = _divide(tp, predicted)
    recall = _divide(tp, actual)
    f1 = _divide(2 * precision * recall, precision + recall)
    weights = actual / actual.sum()
    return {
        "accuracy": float(tp.sum() / matrix.sum()),
        "precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
        "support": actual.tolist(),
        "macro": {"precision": float(precision.mean()), "recall": float(recall.mean()), "f1": float(f1.mean())},
        "weighted": {"precision": float((precision * weights).sum()), "recall": float((recall * weights).sum()),
                     "f1": float((f1 * weights).sum())},
    }


def format_report(rep, labels=None):
    n = len(rep["precision"])
    labels = labels or [str(i) for i in range(n)]
    lines = [f"{'class':>8} {'precision':>10} {'recall':>8} {'f1':>8} {'support':>8}"]
    for i in range(n):
        lines.append(f"{labels[i]:>8} {rep['precision'][i]:10.4f} {rep['recall'][i]:8.4f} {rep['f1'][i]:8.4f} {int(rep['support'][i]):8d}")
    total = int(sum(rep["support"]))
    lines.append(f"{'macro':>8} {rep['macro']['precision']:10.4f} {rep['macro']['recall']:8.4f} {rep['macro']['f1']:8.4f} {total:8d}")
    lines.append(f"{'weighted':>8} {rep['weighted']['precision']:10.4f} {rep['weighted']['recall']:8.4f} {rep['weighted']['f1']:8.4f} {total:8d}")
    lines.append(f"{'accuracy':>8} {'':10} {'':8} {rep['accuracy']:8.4f} {total:8d}")
    return "\n".join(lines)
