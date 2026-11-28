"""Tests for the PyTorch version.   Run from the project folder:  python3 -m pytest -q pytorch

Some of these pass already. The rest are what you still have to make true:

  * load_numpy_params(model, params)   -> write it in model.py
        params is the dict cnn.py uses: {"kernels": (3,3,1,4), "W": (784,10), "b": (10,)}, NumPy arrays.
        It copies those weights into a SmallCNN and returns the model.
        Two layouts differ from NumPy (conv kernel axis order, and the flatten order of the dense input).
  * evaluate(model, x, y) and setup(...) in train.py are tested as they are now.

Note: train.py is imported by these tests, so once it has the training loop, keep the loop under
    if __name__ == "__main__":
or every test run will train the network.
"""
import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import cnn
from data import load_mnist
from model import SmallCNN


# ---------------------------------------------------------------- helpers
def numpy_params(seed=0):
    rng = np.random.default_rng(seed)
    return {"kernels": rng.standard_normal((3, 3, 1, 4)) * 0.1,
            "W": rng.standard_normal((14 * 14 * 4, 10)) * 0.1,
            "b": rng.standard_normal(10) * 0.1}


def numpy_logits(x, p):
    z = cnn.conv_layer(x, p["kernels"], padding=1)
    return cnn.dense(cnn.flatten(cnn.max_pool(cnn.relu(z))), p["W"], p["b"])


def to_nchw(x):                                    # cnn.py layout (N, 28, 28, 1) -> PyTorch (N, 1, 28, 28)
    return torch.as_tensor(np.asarray(x)).permute(0, 3, 1, 2).contiguous()


def torch_model_from(params):
    from model import load_numpy_params            # you write this one
    return load_numpy_params(SmallCNN().double(), params)


@pytest.fixture(scope="module")
def mnist():
    (x_tr, y_tr), _, _ = load_mnist()
    return x_tr.astype(np.float64), y_tr


# ---------------------------------------------------------------- the model
def test_output_shape():
    assert SmallCNN()(torch.zeros(5, 1, 28, 28)).shape == (5, 10)


def test_parameter_count():
    # 3*3*1*4 conv weights + 784*10 dense weights + 10 dense biases
    assert sum(p.numel() for p in SmallCNN().parameters()) == 3 * 3 * 1 * 4 + 784 * 10 + 10


def test_conv_has_no_bias_like_cnn_py():
    assert SmallCNN().conv.bias is None


def test_returns_logits_not_probabilities():
    out = SmallCNN()(torch.randn(8, 1, 28, 28))
    assert not torch.allclose(out.sum(dim=1), torch.ones(8))     # softmax rows would sum to 1


def test_pooled_map_is_14_by_14_by_4():
    model, x = SmallCNN(), torch.zeros(2, 1, 28, 28)
    assert model.pool(model.conv(x)).shape == (2, 4, 14, 14)


# ---------------------------------------------------------------- same weights, same answers as cnn.py
def test_same_weights_give_same_logits(mnist):
    x, _ = mnist
    p = numpy_params()
    model = torch_model_from(p)
    expected = numpy_logits(x[0], p)
    got = model(to_nchw(x[:1])).detach().numpy()[0]
    assert np.allclose(expected, got)


def test_wrong_flatten_order_is_caught(mnist):
    """Copying W with a plain transpose gives different logits, so the two layouts really differ."""
    x, _ = mnist
    p = numpy_params()
    model = torch_model_from(p)
    with torch.no_grad():
        model.fc.weight.copy_(torch.as_tensor(p["W"]).T)
    assert not np.allclose(numpy_logits(x[0], p), model(to_nchw(x[:1])).detach().numpy()[0])


def test_same_weights_give_same_gradients(mnist):
    x, y = mnist
    p = numpy_params()
    model = torch_model_from(p)
    before = copy.deepcopy(p)
    cnn.train_step(x[3], np.eye(10)[y[3]], p, lr=1.0)             # lr = 1, so the change is exactly the gradient
    F.cross_entropy(model(to_nchw(x[3:4])), torch.tensor([int(y[3])])).backward()

    grad_kernels = model.conv.weight.grad.permute(2, 3, 1, 0).numpy()                          # back to (kh, kw, c_in, c_out)
    grad_W = model.fc.weight.grad.reshape(10, 4, 14, 14).permute(2, 3, 1, 0).reshape(784, 10).numpy()
    assert np.allclose(before["kernels"] - p["kernels"], grad_kernels)
    assert np.allclose(before["W"] - p["W"], grad_W)
    assert np.allclose(before["b"] - p["b"], model.fc.bias.grad.numpy())


def test_sgd_run_matches_numpy(mnist):
    """50 SGD steps, batch size 1, same image order: the PyTorch weights stay with the NumPy ones."""
    x, y = mnist
    p = numpy_params()
    model = torch_model_from(p)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
    for i in np.random.default_rng(0).permutation(50):
        cnn.train_step(x[i], np.eye(10)[y[i]], p, lr=0.02)
        optimizer.zero_grad()
        F.cross_entropy(model(to_nchw(x[i:i + 1])), torch.tensor([int(y[i])])).backward()
        optimizer.step()
    reference = torch_model_from(p)                                # the NumPy weights after training, in PyTorch layout
    assert torch.allclose(model.conv.weight, reference.conv.weight, atol=1e-8)
    assert torch.allclose(model.fc.weight, reference.fc.weight, atol=1e-8)


# ---------------------------------------------------------------- learning
def test_loss_falls_on_one_image():
    torch.manual_seed(0)
    model = SmallCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    image, label = torch.randn(1, 1, 28, 28), torch.tensor([3])
    losses = []
    for _ in range(50):
        loss = F.cross_entropy(model(image), label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]


def test_forgetting_zero_grad_changes_the_result():
    """Gradients add up unless they are cleared. Same data, same start: the results must differ."""
    def run(clear):
        torch.manual_seed(0)
        model = SmallCNN()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        image, label = torch.randn(1, 1, 28, 28), torch.tensor([3])
        for _ in range(5):
            if clear:
                optimizer.zero_grad()
            F.cross_entropy(model(image), label).backward()
            optimizer.step()
        return model.fc.weight.detach().clone()
    assert not torch.allclose(run(True), run(False))


# ---------------------------------------------------------------- train.py: evaluate and setup
def test_evaluate_on_untrained_model_is_chance():
    from train import evaluate, val_images, val_labels
    torch.manual_seed(0)
    loss, accuracy = evaluate(SmallCNN(), val_images, val_labels)
    assert isinstance(loss, float) and isinstance(accuracy, float)
    assert abs(loss - np.log(10)) < 0.2 and 0.0 <= accuracy <= 0.3


def test_evaluate_does_not_train():
    from train import evaluate, val_images, val_labels
    model = SmallCNN()
    before = [p.clone() for p in model.parameters()]
    evaluate(model, val_images, val_labels)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert all(p.grad is None for p in model.parameters())          # no_grad: nothing was recorded


def test_evaluate_accuracy_is_correct_on_a_known_case():
    from train import evaluate
    class Fixed(torch.nn.Module):                                     # always predicts class 2
        def forward(self, x):
            return torch.tensor([[0.0, 0.0, 9.0]]).repeat(len(x), 1)
    x, y = torch.zeros(4, 1, 28, 28), torch.tensor([2, 2, 2, 0])
    assert evaluate(Fixed(), x, y)[1] == 0.75


def test_setup_is_reproducible_and_uses_the_right_learning_rate():
    from train import setup
    model_a, opt_a, epochs, batch_size = setup(seed=0)
    model_b, _, _, _ = setup(seed=0)
    assert opt_a.param_groups[0]["lr"] == 0.02
    assert all(torch.equal(a, b) for a, b in zip(model_a.parameters(), model_b.parameters()))
    assert epochs == 10 and batch_size == 32
