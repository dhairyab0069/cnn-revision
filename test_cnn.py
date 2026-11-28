"""Tests for cnn.py.   Run:  python3 -m pytest -q test_cnn.py"""
import copy

import numpy as np
import pytest

import cnn


def make_params(seed=0, n_filters=4, size=8, channels=3, scale=1.0):
    rng = np.random.default_rng(seed)
    pooled = (size // 2) * (size // 2) * n_filters          # padding 1, one 2x2 pool
    return {"kernels": rng.standard_normal((3, 3, channels, n_filters)) * 0.3 * scale,
            "W": rng.standard_normal((pooled, 10)) * 0.1 * scale,
            "b": np.zeros(10)}


def forward_loss(x, y, params):
    z = cnn.conv_layer(x, params["kernels"], padding=1)
    p = cnn.max_pool(cnn.relu(z))
    probs = cnn.softmax(cnn.dense(cnn.flatten(p), params["W"], params["b"]))
    return cnn.cross_entropy_loss(y[None], probs[None])


# ---- shapes ----------------------------------------------------------------
@pytest.mark.parametrize("stride,padding,expected", [(1, 0, (6, 6, 4)), (1, 1, (8, 8, 4)), (2, 1, (4, 4, 4))])
def test_conv_layer_shape(stride, padding, expected):
    x, k = np.random.rand(8, 8, 3), np.random.rand(3, 3, 3, 4)
    assert cnn.conv_layer(x, k, stride=stride, padding=padding).shape == expected


def test_max_pool_values_and_shape():
    a = np.array([[1, 3, 2, 1], [4, 2, 0, 5], [7, 1, 3, 8], [2, 6, 4, 2]], float).reshape(4, 4, 1)
    assert cnn.max_pool(a)[:, :, 0].tolist() == [[4, 5], [7, 8]]
    assert cnn.max_pool(np.random.rand(7, 7, 2)).shape == (3, 3, 2)      # odd size drops the last row/col


def test_flatten_size():
    assert cnn.flatten(np.zeros((3, 3, 4))).shape == (36,)


def test_max_pool_backward_with_ties_passes_the_gradient_once():
    x = np.ones((2, 2, 1))                                    # all four values tie for the max
    dx = cnn.max_pool_backward(np.array([[[3.0]]]), x)
    assert dx.sum() == 3.0 and (dx != 0).sum() == 1


# ---- layers ----------------------------------------------------------------
def test_relu():
    assert cnn.relu(np.array([-3.0, 0.0, 2.0])).tolist() == [0.0, 0.0, 2.0]


def test_conv_layer_matches_single_kernel_conv2d():
    img = np.random.rand(6, 6)
    k = np.random.rand(3, 3)
    one = cnn.conv_layer(img[:, :, None], k[:, :, None, None])[:, :, 0]
    assert np.allclose(one, cnn.conv2d(img, k))


def test_softmax_sums_to_one_and_ignores_shifts():
    p = cnn.softmax(np.array([2.0, 1.0, 0.0]))
    assert np.isclose(p.sum(), 1.0) and p.argmax() == 0
    assert np.allclose(p, cnn.softmax(np.array([102.0, 101.0, 100.0])))
    assert np.allclose(cnn.softmax(np.zeros(4)), 0.25)


def test_softmax_batch_is_stable():
    out = cnn.softmax(np.array([[1000.0, 0, 0], [0, 0, 0]]))
    assert not np.isnan(out).any() and np.allclose(out.sum(axis=1), 1.0)


# ---- loss ------------------------------------------------------------------
def test_cross_entropy_values():
    assert np.isclose(cnn.cross_entropy_loss(np.eye(10)[[3]], np.full((1, 10), 0.1)), np.log(10))
    assert np.isclose(cnn.cross_entropy_loss(np.array([[1.0, 0.0]]), np.array([[0.9, 0.1]])), -np.log(0.9))
    assert np.isclose(cnn.cross_entropy_loss(np.eye(10)[[3, 3]], np.full((2, 10), 0.1)), np.log(10))


def test_cross_entropy_rejects_1d():
    with pytest.raises(AssertionError):
        cnn.cross_entropy_loss(np.eye(10)[3], np.full(10, 0.1))


# ---- backprop --------------------------------------------------------------
@pytest.mark.parametrize("name", ["W", "b", "kernels"])
def test_gradients_match_numerical(name):
    rng = np.random.default_rng(1)
    x, y, params = rng.standard_normal((8, 8, 3)), np.eye(10)[3], make_params()
    updated = copy.deepcopy(params)
    cnn.train_step(x, y, updated, lr=1.0)                     # lr = 1, so grad = old - new
    analytic = params[name] - updated[name]
    eps = 1e-5
    for _ in range(10):
        i = tuple(rng.integers(0, d) for d in params[name].shape)
        old = params[name][i]
        params[name][i] = old + eps; plus = forward_loss(x, y, params)
        params[name][i] = old - eps; minus = forward_loss(x, y, params)
        params[name][i] = old
        numeric = (plus - minus) / (2 * eps)
        assert np.isclose(analytic[i], numeric, rtol=1e-4, atol=1e-8)


# ---- learning --------------------------------------------------------------
def test_initial_loss_near_log_classes():
    rng = np.random.default_rng(2)
    losses = [forward_loss(rng.random((8, 8, 3)), np.eye(10)[rng.integers(10)], make_params(s, scale=0.2)) for s in range(5)]
    assert abs(np.mean(losses) - np.log(10)) < 0.3


def test_can_overfit_one_example():
    rng = np.random.default_rng(3)
    x, y, params = rng.standard_normal((8, 8, 3)), np.eye(10)[3], make_params()
    losses = [cnn.train_step(x, y, params, lr=0.05) for _ in range(60)]
    assert losses[-1] < 0.01 < losses[0]


def test_evaluate_does_not_change_weights():
    params = make_params()
    before = copy.deepcopy(params)
    cnn.evaluate(np.random.rand(3, 8, 8, 3), np.eye(10)[[1, 2, 3]], params)
    assert all(np.array_equal(before[k], params[k]) for k in params)


def test_shuffled_labels_stay_near_chance():
    """Random labels carry no signal, so held-out accuracy should stay near 10%."""
    rng = np.random.default_rng(4)
    xs = rng.random((60, 8, 8, 3))
    ys = np.eye(10)[rng.integers(0, 10, 60)]
    xv = rng.random((60, 8, 8, 3))
    yv = np.eye(10)[rng.integers(0, 10, 60)]
    params = make_params()
    history = cnn.train(xs, ys, xv, yv, params, epochs=2, lr=0.02)
    assert history[-1][2] < 0.3
