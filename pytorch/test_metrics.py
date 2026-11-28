"""Tests for metrics.py.   Run from the project folder:  python3 -m pytest -q"""
import numpy as np
import pytest

from metrics import confusion_matrix, report


def test_confusion_matrix_counts():
    m = confusion_matrix([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], n_classes=3)
    assert m.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]          # rows: true, columns: predicted


def test_precision_recall_f1_on_a_hand_worked_case():
    #           predicted
    #           a   b
    # true a    3   1        recall(a) = 3/4,  precision(a) = 3/5
    # true b    2   4        recall(b) = 4/6,  precision(b) = 4/5
    r = report(np.array([[3, 1], [2, 4]]))
    assert r["precision"] == pytest.approx([3 / 5, 4 / 5])
    assert r["recall"] == pytest.approx([3 / 4, 4 / 6])
    f1_a = 2 * (3 / 5) * (3 / 4) / ((3 / 5) + (3 / 4))
    assert r["f1"][0] == pytest.approx(f1_a)
    assert r["accuracy"] == pytest.approx(7 / 10)
    assert r["macro"]["recall"] == pytest.approx((3 / 4 + 4 / 6) / 2)
    assert r["weighted"]["recall"] == pytest.approx(7 / 10)         # weighted recall equals accuracy


def test_a_class_that_is_never_predicted_scores_zero_not_nan():
    r = report(np.array([[2, 0], [3, 0]]))                          # class b is never predicted
    assert r["precision"][1] == 0.0 and r["f1"][1] == 0.0
    assert not np.isnan(r["macro"]["f1"])


def test_perfect_predictions():
    r = report(np.diag([5, 7, 9]))
    assert r["accuracy"] == 1.0 and r["macro"]["f1"] == 1.0


def test_matches_scikit_learn_if_it_is_installed():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 10, 500)
    y_pred = np.where(rng.random(500) < 0.7, y_true, rng.integers(0, 10, 500))
    r = report(confusion_matrix(y_true, y_pred))
    p, rec, f, _ = sklearn_metrics.precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    assert r["precision"] == pytest.approx(p) and r["recall"] == pytest.approx(rec) and r["f1"] == pytest.approx(f)
