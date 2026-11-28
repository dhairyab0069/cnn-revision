# CNN revision

A small convolutional neural network written from scratch in NumPy, with its own backpropagation, trained on a subset of MNIST. Built to brush my basics on how a CNN works, one layer at a time.

## How this was made

The code was written and tested by hand. I used an AI assistant to tidy this README, and to help me understand mistakes and bugs when runs failed. The bugs that turned up are listed in the commit history and fixed in the code, and the tests below are there to catch them again.

## About

I wrote each piece by hand and checked it before moving on: convolution, ReLU, max-pooling, flatten, a dense layer, softmax and cross-entropy, then the backward pass through every layer and a training loop. The gradients are checked against numerical gradients, and the network can overfit a single example, which is how I know the backward pass is right.

It starts from a Sobel edge detector (`main()` in `cnn.py`), which is one convolution with a hand-picked kernel. The network replaces the hand-picked kernels with learned ones.

![The input photo, the Sobel edge strength and the Sobel edge direction side by side](images/sobel.png)

The network is conv (3×3, 4 filters, padding 1) → ReLU → 2×2 max-pool → flatten → dense (784 → 10) → softmax. It updates the weights one image at a time and uses no batches, so it is slow and only meant for learning.

## What is in the folder

- `cnn.py`: the layers, their backward passes, `train_step`, `evaluate`, `train`, and a short training run
- `data.py`: downloads MNIST and saves a small train, validation and test subset
- `test_cnn.py`: 19 tests (shapes, layer values, gradient checks, overfitting one example)
- `pytorch/`: the same network written in PyTorch, with its own training script, tests and test score (see below)
- `make_figures.py`: trains the 10-epoch run and draws the two figures into `images/`
- `final_test.py`: trains the same run and scores it once on the test split
- `images/`: `training_curves.png`, `sobel.png`, `history.json` (the numbers behind the curves) and `test_result.json` (test score and confusion matrix)
- `pytest.ini`: turns off a pytest plugin that clashes with my conda install
- `input.jpeg`, `edges.png`, `edges_dir.png`: the picture and the Sobel results from the first step

## Getting started

Needs Python 3 with NumPy and Pillow (I used Python 3.13, NumPy 2.5, Pillow 11.3), plus pytest to run the tests, matplotlib to redraw the figures, and PyTorch for the `pytorch/` folder.

```bash
git clone https://github.com/dhairyab0069/cnn-revision.git
cd cnn-revision
python3 -m pip install numpy pillow pytest matplotlib torch
```

## Usage

Train on 200 images for 3 epochs (about 20 seconds). The saved MNIST subset is in `data/mnist_subset.npz`; if it is missing, `data.py` downloads MNIST and rebuilds it.

```bash
python3 cnn.py
```

It prints the training loss, validation loss and validation accuracy for each epoch:

```
Epoch 1/3 - Loss: 2.2668 - Val Loss: 1.9823 - Val Accuracy: 0.2200
Epoch 2/3 - Loss: 1.4400 - Val Loss: 0.8153 - Val Accuracy: 0.7500
Epoch 3/3 - Loss: 0.8446 - Val Loss: 0.7611 - Val Accuracy: 0.7700
```

To train longer, change `n_train`, `n_val` and `epochs` at the bottom of `cnn.py`. With 1,000 training images, 200 validation images, 10 epochs and a learning rate of 0.02, validation accuracy settled around 80 to 85% (one run, and noisy because the split is only 200 images). Validation loss was lowest at epoch 3 and rose to 0.85 by epoch 10 while training loss kept falling to 0.11, which is overfitting.

![Training and validation loss, and validation accuracy, over 10 epochs](images/training_curves.png)

To redo the run and the figures (about 6 minutes, and the numbers come out the same because the seeds are fixed):

```bash
python3 make_figures.py
python3 make_figures.py --reuse   # redraw from images/history.json without training
```

### Test result

Scored on the 500-image test split with the 10-epoch model above (settings fixed before the test split was looked at, trained again by `final_test.py`):

- *Test accuracy:* 85.4% (427 of 500 correct), with a 95% interval of about 82 to 88% for this sample size
- *Test loss:* 0.659

Of the 73 mistakes, 30 were digits predicted as 8, the most common confusion. The full confusion matrix is in `images/test_result.json`. Validation accuracy was 82.5% at epoch 10 and the test accuracy is 85.4%, which agree within the noise of a 200-image and a 500-image split.

The test split was scored twice. The first score (85.2%) came from a version of `max_pool_backward` that gave the gradient to every tied value in a window instead of one, which affects MNIST because many pixels are saturated. I fixed that bug without changing any settings and scored again. The number above is from the fixed code.

```bash
python3 final_test.py   # about 6 minutes
```

### Data

`data.py` takes 1,000 training and 200 validation images from the 60,000-image MNIST training file, and 500 test images from the separate 10,000-image test file. The seed is fixed, so the subsets are the same every time. The test split is not used by the training run.

## Picture credit

`input.jpeg` is an AI-generated picture of a cat that I found online. I don't know which tool made it or who made it: a Google reverse image search found no original source or author. It is only used here as a small test picture for the edge-detection step. If you made it and want it removed or credited, please open an issue and I will do that.

## PyTorch version

`pytorch/` holds the same network written with PyTorch (`nn.Conv2d`, `nn.MaxPool2d`, `nn.Linear`, plain SGD, `F.cross_entropy`), trained on the same data split. Its tests check that, given the same starting weights, it gives the same logits and gradients as `cnn.py` and stays with it over 50 SGD steps. The two layouts differ (kernel axis order, and the order in which the pooled map is flattened), and `load_numpy_params` in `pytorch/model.py` handles that.

```bash
python3 pytorch/train.py          # 1,000 train images, batch size 32, 10 epochs, about 3 seconds
python3 pytorch/score_on_test_split.py     # batch size 1, scores the test split once
```

Choosing the batch size from validation accuracy: batch size 1 reached 91.0% and batch size 32 reached 83.5% after 10 epochs (one run each, on a 200-image split). Batch size 1 was used for the test score:

- *Test accuracy:* 90.0% (450 of 500 correct), with a 95% interval of about 87 to 92%
- *Test loss:* 0.419
- *Validation accuracy of the same model:* 91.0%

Of the 50 mistakes, 14 were digits predicted as 8. The confusion matrix is in `pytorch/test_result.json`.

This is higher than the NumPy network's 85.4%, and a matched run shows why. `pytorch/matched_run.py` starts the PyTorch network from the NumPy network's starting weights and uses the same split, batch size 1, learning rate, epochs and image order, in float64. Every training loss, validation loss and validation accuracy for the 10 epochs agrees with the NumPy run to within 1e-15, and the test score is the same (loss 0.659354, accuracy 85.4%). So the two networks compute the same thing, and the 90.0% against 85.4% above comes entirely from PyTorch's own random starting weights, which happened to train better on this small split. It is not a claim that PyTorch trains better, and a different seed could reverse the gap.

```bash
python3 pytorch/matched_run.py    # about 5 seconds
```

It trains in about 3 seconds against several minutes for the NumPy loops, because the convolution runs in compiled code instead of Python loops.

## Tests

```bash
python3 -m pytest -q    # 34 tests: 19 for the NumPy network, 15 for the PyTorch version
```

## What is next

- Mini-batches and an optimizer such as momentum or Adam
- A bias term in the conv layer, and proper weight initialization
- Regularization (dropout or weight decay) for the overfitting above
- A faster convolution (im2col) in place of the Python loops
- `main()` (the Sobel step) is no longer called from anywhere
