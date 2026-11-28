"""The same network as ../numpy_cnn/cnn.py, written in PyTorch.

conv (3x3, 4 filters, padding 1) -> ReLU -> 2x2 max-pool -> flatten -> dense (784 -> 10)
"""
import torch
from torch import nn
from torch.nn import functional as F


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: create the layers here (a 2D conv, a max-pool, a linear layer)
        #       conv bias: cnn.py has none, so turn it off when you compare the two
        self.conv = nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=False)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(4 * 14 * 14, 10)
    def forward(self, x):
        # TODO: x arrives as (N, 1, 28, 28)
        #       write the shape after each step as a comment
        #       return the raw scores (logits), not probabilities
        x = self.conv(x)  # (N, 4, 28, 28)
        x = torch.relu(x)  # (N, 4, 28, 28)
        x = self.pool(x)  # (N, 4, 14, 14)
        x = self.flatten(x)  # (N, 4*14*14)
        x = self.fc(x)  # (N, 10)
        return x
    def backward(self, x, y_true):
        # TODO: implement the backward pass using PyTorch's autograd
        #       return the loss as a float, not a tensor
        #       you can use the same cross_entropy_loss function from cnn.py
        logits = self.forward(x)
        loss = F.cross_entropy(logits, y_true)   # takes logits and integer labels (no softmax, no one-hot)
        loss.backward()
        return loss.item()
    def update(self, lr):
        # TODO: update the parameters using the gradients computed in backward
        with torch.no_grad():
            for param in self.parameters():
                param -= lr * param.grad
            # zero the gradients after updating
            self.zero_grad()
        
            


def load_numpy_params(model, params):
    """Copy the NumPy network's weights (the dict used by cnn.py) into a SmallCNN and return it."""
    kernels = torch.as_tensor(params["kernels"]).permute(3, 2, 0, 1)    # (3, 3, 1, 4) -> (4, 1, 3, 3)
    W = torch.as_tensor(params["W"]).reshape(14, 14, 4, 10)             # rows were (h, w, c): split them out
    W = W.permute(3, 2, 0, 1).reshape(10, 4 * 14 * 14)                  # -> (classes, c, h, w) -> (10, 784)
    with torch.no_grad():
        model.conv.weight.copy_(kernels)
        model.fc.weight.copy_(W)
        model.fc.bias.copy_(torch.as_tensor(params["b"]))
    return model


if __name__ == "__main__":
    model = SmallCNN()
    x = torch.randn(5, 1, 28, 28)
    print("output shape:", model(x).shape)                                    # (5, 10)
    print("parameters:", sum(p.numel() for p in model.parameters()))          # 3*3*1*4 + 784*10 + 10 = 7886

    # one image, 50 steps: the loss should fall toward 0
    image, label = torch.randn(1, 1, 28, 28), torch.tensor([3])
    for step in range(50):
        loss = model.backward(image, label)
        model.update(lr=0.05)
        if step % 10 == 0:
            print(f"step {step:2d}  loss {loss:.4f}")
