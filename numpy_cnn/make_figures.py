"""Make the figures used in the README.

    python3 numpy_cnn/make_figures.py            # trains the 10-epoch run (about 6 minutes), saves both figures
    python3 numpy_cnn/make_figures.py --reuse    # skip training, redraw from images/history.json

Writes images/training_curves.png, images/sobel.png and images/history.json.
Needs matplotlib in addition to numpy and pillow.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the project folder, where data.py lives
import cnn
from data import load_mnist

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "images"

N_TRAIN, N_VAL, EPOCHS, LR, SEED = 1000, 200, 10, 0.02, 0


def train_run():
    (x_tr, y_tr), (x_va, y_va), _ = load_mnist()          # the test split is not touched here
    one_hot = lambda labels: np.eye(10)[labels]
    rng = np.random.default_rng(SEED)
    params = {
        "kernels": rng.standard_normal((3, 3, 1, 4)) * 0.1,
        "W": rng.standard_normal((14 * 14 * 4, 10)) * 0.1,
        "b": np.zeros(10),
    }
    history = cnn.train(x_tr[:N_TRAIN], one_hot(y_tr[:N_TRAIN]), x_va[:N_VAL], one_hot(y_va[:N_VAL]),
                        params, epochs=EPOCHS, lr=LR, seed=SEED)
    settings = {"n_train": N_TRAIN, "n_val": N_VAL, "epochs": EPOCHS, "lr": LR, "seed": SEED}
    (IMAGES / "history.json").write_text(json.dumps({"settings": settings, "history": history}, indent=1))
    return settings, history


def plot_training(settings, history):
    train_loss, val_loss, val_acc = (np.array(col) for col in zip(*history))
    epochs = np.arange(1, len(history) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))

    ax1.plot(epochs, train_loss, marker="o", label="train loss")
    ax1.plot(epochs, val_loss, marker="o", label="validation loss")
    best = int(val_loss.argmin()) + 1
    ax1.axvline(best, color="grey", linestyle=":", linewidth=1)
    ax1.annotate(f"lowest validation loss\n(epoch {best})", (best, val_loss.min()),
                 xytext=(best + 0.4, val_loss.max() * 0.85), fontsize=8, arrowprops={"arrowstyle": "->", "color": "grey"})
    ax1.set_xlabel("epoch"); ax1.set_ylabel("cross-entropy loss"); ax1.set_title("Loss")
    ax1.legend()

    ax2.plot(epochs, val_acc * 100, marker="o", color="tab:green")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("validation accuracy (%)"); ax2.set_title("Validation accuracy")
    ax2.set_ylim(0, 100)

    for ax in (ax1, ax2):
        ax.set_xticks(epochs); ax.grid(alpha=0.3)
    fig.suptitle(f"NumPy CNN on MNIST: {settings['n_train']} train, {settings['n_val']} validation images, "
                 f"lr {settings['lr']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(IMAGES / "training_curves.png", dpi=130)
    plt.close(fig)


def plot_sobel():
    cnn.main()                                            # regenerates edges.png and edges_dir.png
    panels = [("input", HERE / "input.jpeg", None),
              ("edge strength", HERE / "edges.png", "gray"),
              ("edge direction", HERE / "edges_dir.png", "gray")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.4))
    for ax, (title, path, cmap) in zip(axes, panels):
        ax.imshow(Image.open(path), cmap=cmap)
        ax.set_title(title, fontsize=10); ax.axis("off")
    fig.tight_layout()
    fig.savefig(IMAGES / "sobel.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true", help="redraw from images/history.json without training")
    args = parser.parse_args()

    IMAGES.mkdir(exist_ok=True)
    if args.reuse:
        saved = json.loads((IMAGES / "history.json").read_text())
        settings, history = saved["settings"], saved["history"]
    else:
        settings, history = train_run()
    plot_training(settings, history)
    plot_sobel()
    print("saved", *sorted(p.name for p in IMAGES.iterdir()))
