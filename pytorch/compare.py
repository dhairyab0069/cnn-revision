"""Check the PyTorch network against the NumPy one in ../numpy_cnn/cnn.py.

    python3 pytorch/compare.py

Same weights, same image: do the two networks agree?
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))                  # data.py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "numpy_cnn"))    # cnn.py
import cnn
from data import load_mnist
from model import SmallCNN, load_numpy_params



# 1. SAME STARTING WEIGHTS
# TODO: NumPy params like cnn.py's run: kernels (3,3,1,4), W (784,10), b (10,)  (rng = np.random.default_rng(0))
rng = np.random.default_rng(0)
params = {
    "kernels": rng.standard_normal((3, 3, 1, 4)) * 0.1,
    "W": rng.standard_normal((14 * 14 * 4, 10)) * 0.1,
    "b": np.zeros(10),
}

# TODO: copy them into SmallCNN. Two traps:
#       - conv kernels: NumPy (kh, kw, c_in, c_out)  vs  PyTorch (c_out, c_in, kh, kw)
#       - dense input: NumPy flattens as (h, w, c)   vs  PyTorch (c, h, w), so W's rows must be reordered
model = load_numpy_params(SmallCNN().double(), params)

#       use float64 on both sides so any difference is a bug, not rounding
print(model.conv.weight.shape, model.fc.weight.shape)
print(model.conv.weight.dtype)


# 2. LOGITS
# TODO: one MNIST image through both networks; compare the 10 logits
(x_train, y_train), _, _ = load_mnist()
image_numpy = x_train[0].astype(np.float64)                    # (28, 28, 1): the layout cnn.py uses, no batch dimension
image_torch = torch.as_tensor(image_numpy).permute(2, 0, 1)[None]   # (1, 1, 28, 28): channels first, with a batch dimension

# the same chain as train_step: conv -> relu -> pool -> flatten -> dense
z1 = cnn.conv_layer(image_numpy, params["kernels"], padding=1)
logits_numpy = cnn.dense(cnn.flatten(cnn.max_pool(cnn.relu(z1))), params["W"], params["b"])
logits_torch = model(image_torch).detach().numpy()[0]

print("logits_numpy:", logits_numpy)
print("logits_torch:", logits_torch)
print("largest difference:", np.max(np.abs(logits_numpy - logits_torch)))


# 3. GRADIENTS
# TODO: one training step on each; compare the gradients of the kernels, W and b
#       (hint: cnn.train_step with lr=1.0 changes the weights by exactly the gradient)
params_before = {k: v.copy() for k, v in params.items()}   # save the original weights for comparison
label = int(y_train[0])                                     # the label of the same image used in section 2
cnn.train_step(image_numpy, np.eye(10)[label], params, lr=1.0)   # lr = 1, so the change in the weights is the gradient

grad_kernels_numpy = params_before["kernels"] - params["kernels"]
grad_W_numpy = params_before["W"] - params["W"]
grad_b_numpy = params_before["b"] - params["b"]
print("NumPy gradient shapes:", grad_kernels_numpy.shape, grad_W_numpy.shape, grad_b_numpy.shape)

# the PyTorch gradients, from the same starting weights (the model has not been trained yet)
loss = torch.nn.functional.cross_entropy(model(image_torch), torch.tensor([label]))
loss.backward()

# convert them back to the NumPy layout (the inverse of load_numpy_params)
grad_kernels_torch = model.conv.weight.grad.permute(2, 3, 1, 0).numpy()                 # (4, 1, 3, 3) -> (3, 3, 1, 4)
grad_W_torch = model.fc.weight.grad.reshape(10, 4, 14, 14).permute(2, 3, 1, 0).reshape(784, 10).numpy()   # (10, 784) -> (784, 10), rows back in (h, w, c) order
grad_b_torch = model.fc.bias.grad.numpy()

print("largest difference, kernels:", np.max(np.abs(grad_kernels_numpy - grad_kernels_torch)))
print("largest difference, W:      ", np.max(np.abs(grad_W_numpy - grad_W_torch)))
print("largest difference, b:      ", np.max(np.abs(grad_b_numpy - grad_b_torch)))

# 4. A SHORT RUN
# TODO: the same 200 SGD steps (batch size 1, same image order) in both; compare the weights afterwards
