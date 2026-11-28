from pathlib import Path
from PIL import Image

import numpy as np

HERE = Path(__file__).resolve().parent


def conv2d(image, kernel):
    """Apply one kernel with stride 1 and no padding."""
    height, width = image.shape
    kh, kw = kernel.shape
    output = np.zeros((height - kh + 1, width - kw + 1))

    for row in range(output.shape[0]):
        for col in range(output.shape[1]):
            patch = image[row : row + kh, col : col + kw]
            output[row, col] = np.sum(patch * kernel)

    return output
def backprop_conv2d(dout, image, kernel):
    """Compute the gradient of the loss with respect to the input image and kernel."""
    height, width = image.shape
    kh, kw = kernel.shape
    dimage = np.zeros_like(image)
    dkernel = np.zeros_like(kernel)

    for row in range(dout.shape[0]):
        for col in range(dout.shape[1]):
            patch = image[row : row + kh, col : col + kw]
            dkernel += dout[row, col] * patch
            dimage[row : row + kh, col : col + kw] += dout[row, col] * kernel

    return dimage, dkernel
def max_pool(x, pool_size=2, stride=2):
    "Apply max pooling with the given pool size and stride."
    H, W, C = x.shape
    out_h = (H - pool_size) // stride + 1
    out_w = (W - pool_size) // stride + 1
    out = np.zeros((out_h, out_w, C))

    for row in range(out_h):
        for col in range(out_w):
            for c in range(C): 
                patch = x[row * stride:row * stride + pool_size, col * stride:col * stride + pool_size, c]
                out[row, col, c] = np.max(patch)

    return out

def flatten(x):
    "Flatten the input array to a 1D array."
    return x.reshape(-1)

def dense(x, weights, bias):
    "Apply a dense (fully connected) layer."
    return np.dot(x, weights) + bias

def softmax(x):
    "Apply the softmax function to the input array."
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)
def relu(x):
    return np.where(x > 0, x, 0)

def conv_layer(x, kernals, stride=1, padding=0):

    H,W,C_in = x.shape
    K_h, K_w, C_in, C_out = kernals.shape

    x = np.pad(x, ((padding, padding), (padding, padding), (0, 0)), mode='constant')

    out_h = (H + 2 * padding - K_h) // stride + 1
    out_w = (W + 2 * padding - K_w) // stride + 1
    out = np.zeros((out_h, out_w, C_out))

    for row in range(out_h):
        for col in range(out_w):
            for c_out in range(C_out):
                patch = x[row * stride:row * stride + K_h, col * stride:col * stride + K_w, :]
                out[row, col, c_out] = np.sum(patch * kernals[:, :, :, c_out])

    return out


def main():
    with Image.open(HERE / "input.jpeg") as source:
        image = np.asarray(source.convert("L"), dtype=np.float32)

    sobel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ], dtype=np.float32)

    sobel_y = np.array([
    [-1, -2, -1],
    [ 0,  0,  0],
    [ 1,  2,  1],
], dtype=np.float32)

    gx = conv2d(image, sobel_x)
    gy = conv2d(image, sobel_y)

    response_mag = np.sqrt(gx ** 2 + gy ** 2)
    response_dir = np.arctan2(gy, gx)
    edges = np.abs(response_mag)
    peak = edges.max()

    if peak > 0:
        edges = edges * (255 / peak)

    Image.fromarray(edges.astype(np.uint8)).save(HERE / "edges.png")

    # convert to degrees and normalize to [0, 255]
    response_dir = np.degrees(response_dir)
    response_dir = (response_dir + 180) * (255 / 360)
    Image.fromarray(response_dir.astype(np.uint8)).save(HERE / "edges_dir.png")

def cross_entropy_loss(y_true, y_pred):
    """Compute the cross-entropy loss between true labels and predicted probabilities."""
    assert y_true.ndim == 2, "pass shape (N, classes); for one example use y[None]"
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, 1e-12, 1. - 1e-12)
    return -np.sum(y_true * np.log(y_pred)) / y_true.shape[0]

def dense_backward(dout, x, weights):
    """Compute the gradients for a dense layer."""
    dW = np.dot(x.T, dout)
    db = np.sum(dout, axis=0)
    dx = np.dot(dout, weights.T)
    return dx, dW, db
def max_pool_backward(dout, x, pool_size=2, stride=2):
    """Compute the gradient of the loss with respect to the input of a max pooling layer."""
    H, W, C = x.shape
    dX = np.zeros_like(x)

    out_h = (H - pool_size) // stride + 1
    out_w = (W - pool_size) // stride + 1

    for row in range(out_h):
        for col in range(out_w):
            for c in range(C):
                patch = x[row * stride:row * stride + pool_size, col * stride:col * stride + pool_size, c]
                max_val = np.max(patch)
                mask = (patch == max_val)
                dX[row * stride:row * stride + pool_size, col * stride:col * stride + pool_size, c] += dout[row, col, c] * mask

    return dX

def conv_layer_backward(dout, x, kernels, stride=1, padding=0):
    H, W, C_in = x.shape
    K_h, K_w, C_in, C_out = kernels.shape

    # Pad the input and the gradient output
    x_padded = np.pad(x, ((padding, padding), (padding, padding), (0, 0)), mode='constant')
    dX_padded = np.zeros_like(x_padded)
    dKernels = np.zeros_like(kernels)

    out_h = (H + 2 * padding - K_h) // stride + 1
    out_w = (W + 2 * padding - K_w) // stride + 1

    for row in range(out_h):
        for col in range(out_w):
            for c_out in range(C_out):
                patch = x_padded[row * stride:row * stride + K_h, col * stride:col * stride + K_w, :]
                dKernels[:, :, :, c_out] += dout[row, col, c_out] * patch
                dX_padded[row * stride:row * stride + K_h, col * stride:col * stride + K_w, :] += dout[row, col, c_out] * kernels[:, :, :, c_out]

    # Remove padding from dX if necessary
    if padding > 0:
        dX = dX_padded[padding:-padding, padding:-padding, :]
    else:
        dX = dX_padded

    return dX, dKernels

def train_step(x, y_true, params, lr=0.01):
    kernels, W, b = params["kernels"], params["W"], params["b"]

    # forward
    z1 = conv_layer(x, kernels, padding=1)
    a1 = relu(z1)
    p1 = max_pool(a1)
    f = flatten(p1)
    logits = dense(f, W, b)
    y_pred = softmax(logits)
    loss = cross_entropy_loss(y_true[None], y_pred[None])

    # backward
    d_logits = y_pred - y_true
    d_f, dW, db = dense_backward(d_logits, f, W)
    d_p1 = d_f.reshape(p1.shape)
    d_a1 = max_pool_backward(d_p1, a1)
    d_z1 = d_a1 * (z1 > 0)
    _, dkernels = conv_layer_backward(d_z1, x, kernels, padding=1)

    # update
    params["kernels"] -= lr * dkernels
    params["W"] -= lr * dW
    params["b"] -= lr * db

    return loss

if __name__ == "__main__":
    x = np.random.rand(8, 8, 3)
    k = np.random.rand(3, 3, 3, 4)
    print(conv_layer(x, k).shape)                       # (6, 6, 4)
    print(conv_layer(x, k, padding=1).shape)            # (8, 8, 4)
    print(conv_layer(x, k, stride=2, padding=1).shape)  # (4, 4, 4)
    print("params:", k.size)