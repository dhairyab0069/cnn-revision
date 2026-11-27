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


if __name__ == "__main__":
    x = np.random.rand(8, 8, 3)
    k = np.random.rand(3, 3, 3, 4)
    print(conv_layer(x, k).shape)                       # (6, 6, 4)
    print(conv_layer(x, k, padding=1).shape)            # (8, 8, 4)
    print(conv_layer(x, k, stride=2, padding=1).shape)  # (4, 4, 4)
    print("params:", k.size)