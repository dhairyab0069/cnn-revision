"""Download MNIST and save a small train / validation / test subset.

    python3 data.py          # writes data/mnist_subset.npz

    from data import load_mnist
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = load_mnist()
    # x: (N, 28, 28, 1) floats in 0..1     y: (N,) integer labels 0..9
"""
import gzip
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = ["train-images-idx3-ubyte", "train-labels-idx1-ubyte",
         "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte"]
N_TRAIN, N_VAL, N_TEST = 1000, 200, 500
SEED = 0


def _read(name):
    DATA.mkdir(exist_ok=True)
    path = DATA / (name + ".gz")
    if not path.exists():
        urllib.request.urlretrieve(URL + name + ".gz", path)
    with gzip.open(path) as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    return raw[16:].reshape(-1, 28, 28) if "images" in name else raw[8:]


def build():
    rng = np.random.default_rng(SEED)
    imgs, labs, t_imgs, t_labs = (_read(n) for n in FILES)
    # train and validation come from the official 60k training file, test from the official 10k test file
    order = rng.permutation(len(imgs))
    tr, va = order[:N_TRAIN], order[N_TRAIN:N_TRAIN + N_VAL]
    te = rng.permutation(len(t_imgs))[:N_TEST]
    np.savez_compressed(DATA / "mnist_subset.npz",
                        x_train=imgs[tr], y_train=labs[tr], x_val=imgs[va], y_val=labs[va],
                        x_test=t_imgs[te], y_test=t_labs[te])


def load_mnist_full(n_val=10000, seed=SEED):
    """All of MNIST: (train, validation, test) = 50,000 / 10,000 / 10,000 images with the default n_val.

    Train and validation are a random split of the official 60,000-image training file (no overlap);
    test is the official 10,000-image test file. Same layout as load_mnist().
    """
    imgs, labs, t_imgs, t_labs = (_read(n) for n in FILES)
    order = np.random.default_rng(seed).permutation(len(imgs))
    va, tr = order[:n_val], order[n_val:]
    f = lambda x: (x.astype(np.float32) / 255.0)[..., None]
    return (f(imgs[tr]), labs[tr]), (f(imgs[va]), labs[va]), (f(t_imgs), t_labs)


def load_mnist():
    path = DATA / "mnist_subset.npz"
    if not path.exists():
        build()
    d = np.load(path)
    f = lambda x: (x.astype(np.float32) / 255.0)[..., None]
    return (f(d["x_train"]), d["y_train"]), (f(d["x_val"]), d["y_val"]), (f(d["x_test"]), d["y_test"])


if __name__ == "__main__":
    build()
    for name, (x, y) in zip(("train", "val", "test"), load_mnist()):
        print(f"{name:5s} x {x.shape}  range {x.min():.0f}-{x.max():.0f}  labels/class {np.bincount(y).tolist()}")
