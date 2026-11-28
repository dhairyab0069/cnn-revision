# CNN revision

A small convolutional neural network written from scratch in NumPy, with its own backpropagation, then checked against the same network in PyTorch and trained on all of MNIST. Built to brush my basics on how a CNN works, one layer at a time.

## How this was made

The code was written and tested by hand. I used an AI assistant to tidy this README, and to help me understand mistakes and bugs when runs failed. The bugs that turned up are fixed in the code, and the tests below are there to catch them again.

## About

I wrote each piece by hand and checked it before moving on: convolution, ReLU, max-pooling, flatten, a dense layer, softmax and cross-entropy, then the backward pass through every layer and a training loop. The gradients are checked against numerical gradients, and the network can overfit a single example, which is how I know the backward pass is right.

It starts from a Sobel edge detector (`main()` in `numpy_cnn/cnn.py`), which is one convolution with a hand-picked kernel. The network replaces the hand-picked kernels with learned ones.

![The input photo, the Sobel edge strength and the Sobel edge direction side by side](numpy_cnn/images/sobel.png)

The network is conv (3×3, 4 filters, padding 1) → ReLU → 2×2 max-pool → flatten → dense (784 → 10) → softmax. The NumPy version updates the weights one image at a time and uses no batches, so it is slow and only meant for learning. The PyTorch version is the same network, and its tests show the two give the same logits and gradients from the same weights.

## What is in the folder

```
numpy_cnn/    the network written from scratch in NumPy
  cnn.py            the layers, their backward passes, train_step, evaluate, train, and a short training run
  test_cnn.py       19 tests (shapes, layer values, gradient checks, overfitting one example)
  make_figures.py   trains the 10-epoch run and draws the two figures
  final_test.py     trains the same run and scores it once on the test split
  images/           training curves, the Sobel figure, the numbers behind them, and the test score
  input.jpeg, edges.png, edges_dir.png   the picture and the Sobel results from the first step
pytorch/      the same network in PyTorch
  model.py, train.py, tests, the matched run, and the larger run on all of MNIST (see below)
data.py       downloads MNIST and builds the train / validation / test splits
data/         the saved 1,000 / 200 / 500-image subset
pytest.ini    turns off a pytest plugin that clashes with my conda install
```

## Getting started

Needs Python 3 with NumPy and Pillow (I used Python 3.13, NumPy 2.5, Pillow 11.3), plus pytest to run the tests, matplotlib to redraw the figures, and PyTorch for the `pytorch/` folder.

```bash
git clone https://github.com/dhairyab0069/cnn-revision.git
cd cnn-revision
python3 -m pip install numpy pillow pytest matplotlib torch
```

## The NumPy network

Train on 200 images for 3 epochs (about 20 seconds). The saved MNIST subset is in `data/mnist_subset.npz`; if it is missing, `data.py` downloads MNIST and rebuilds it.

```bash
python3 numpy_cnn/cnn.py
```

It prints the training loss, validation loss and validation accuracy for each epoch:

```
Epoch 1/3 - Loss: 2.2668 - Val Loss: 1.9823 - Val Accuracy: 0.2200
Epoch 2/3 - Loss: 1.4400 - Val Loss: 0.8153 - Val Accuracy: 0.7500
Epoch 3/3 - Loss: 0.8446 - Val Loss: 0.7611 - Val Accuracy: 0.7700
```

To train longer, change `n_train`, `n_val` and `epochs` at the bottom of `numpy_cnn/cnn.py`. With 1,000 training images, 200 validation images, 10 epochs and a learning rate of 0.02, validation accuracy settled around 80 to 85% (one run, and noisy because the split is only 200 images). Validation loss was lowest at epoch 3 and rose to 0.85 by epoch 10 while training loss kept falling to 0.11, which is overfitting.

![Training and validation loss, and validation accuracy, over 10 epochs](numpy_cnn/images/training_curves.png)

To redo the run and the figures (about 6 minutes, and the numbers come out the same because the seeds are fixed):

```bash
python3 numpy_cnn/make_figures.py
python3 numpy_cnn/make_figures.py --reuse   # redraw from numpy_cnn/images/history.json without training
```

### Test result

Scored on the 500-image test split with the 10-epoch model above (settings fixed before the test split was looked at, trained again by `final_test.py`):

- *Test accuracy:* 85.4% (427 of 500 correct), with a 95% interval of about 82 to 88% for this sample size
- *Test loss:* 0.659

Of the 73 mistakes, 30 were digits predicted as 8, the most common confusion. The full confusion matrix is in `numpy_cnn/images/test_result.json`. Validation accuracy was 82.5% at epoch 10 and the test accuracy is 85.4%, which agree within the noise of a 200-image and a 500-image split.

The test split was scored twice. The first score (85.2%) came from a version of `max_pool_backward` that gave the gradient to every tied value in a window instead of one, which affects MNIST because many pixels are saturated. I fixed that bug without changing any settings and scored again. The number above is from the fixed code.

```bash
python3 numpy_cnn/final_test.py   # about 6 minutes
```

### Data

`data.py` takes 1,000 training and 200 validation images from the 60,000-image MNIST training file, and 500 test images from the separate 10,000-image test file. The seed is fixed, so the subsets are the same every time. The test split is not used by the training run.

## PyTorch version

`pytorch/` holds the same network written with PyTorch (`nn.Conv2d`, `nn.MaxPool2d`, `nn.Linear`, plain SGD, `F.cross_entropy`), trained on the same data split. Its tests check that, given the same starting weights, it gives the same logits and gradients as `numpy_cnn/cnn.py` and stays with it over 50 SGD steps. The two layouts differ (kernel axis order, and the order in which the pooled map is flattened), and `load_numpy_params` in `pytorch/model.py` handles that.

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

## Training on all of MNIST

The small split above is only 1,000 images, so `pytorch/larger_run.py` trains the PyTorch network on all of MNIST and reports precision, recall and F1 as well as accuracy.

- *Split:* 50,000 training and 10,000 validation images (a fixed random split of the 60,000-image training file, no overlap), and the official 10,000-image test file.
- *Method:* every epoch is scored on validation and the weights from the epoch with the lowest validation loss are kept. The test split is scored once at the end.
- *Metrics:* per digit, precision (of the images called this digit, how many were), recall (of the real ones, how many were found) and F1 (their harmonic mean), with macro averages. `pytorch/metrics.py` computes them from the confusion matrix, and its tests check them against a hand-worked example and against scikit-learn.

```bash
python3 pytorch/larger_run.py                              # defaults: lr 0.02, batch size 32, 10 epochs, about 20 seconds
python3 pytorch/larger_run.py --epochs 30 --lr 0.05        # the settings used for the numbers below, about a minute
python3 pytorch/larger_run.py --skip-test                  # train and validate only, never touches the test split
```

How the settings were chosen:
1. A first run with the defaults (10 epochs, learning rate 0.02) reached 94.9% on validation. I also scored it on the test split, which gave 95.6%.
2. I then compared three settings on validation only, each for 30 epochs: learning rate 0.02 (96.05%), learning rate 0.02 with momentum 0.9 (96.69%) and learning rate 0.05 (96.77%). The last had the lowest validation loss, so it was chosen. The gap between the last two is within the noise.
3. The test split was scored once more, with the chosen settings. So the test split was scored twice in this setup, once per configuration, and the second number is slightly optimistic because the choice came after seeing the first test score (although it was made from the validation numbers).

Test result with learning rate 0.05, 30 epochs, weights from epoch 26 (10,000 test images):

- *Test accuracy:* 97.18%, with a 95% interval of about 96.8 to 97.5%
- *Test loss:* 0.085
- *Validation accuracy:* 96.77%, so the two agree and there is no sign of overfitting to validation

| digit | precision | recall | F1 | images |
|---|---|---|---|---|
| 0 | 0.979 | 0.989 | 0.984 | 980 |
| 1 | 0.983 | 0.989 | 0.986 | 1135 |
| 2 | 0.960 | 0.972 | 0.966 | 1032 |
| 3 | 0.968 | 0.972 | 0.970 | 1010 |
| 4 | 0.982 | 0.964 | 0.973 | 982 |
| 5 | 0.969 | 0.980 | 0.974 | 892 |
| 6 | 0.980 | 0.973 | 0.976 | 958 |
| 7 | 0.973 | 0.948 | 0.961 | 1028 |
| 8 | 0.967 | 0.957 | 0.962 | 974 |
| 9 | 0.956 | 0.973 | 0.965 | 1009 |
| macro average | 0.972 | 0.972 | 0.972 | 10000 |

The most common mistakes: real 7s read as 2 (22 times) or as 9 (17 times), real 4s read as 9 (19 times), real 3s read as 5 (11 times) and real 9s read as 7 (10 times). These are shapes that look alike when written quickly. The full results and the confusion matrix are in `pytorch/larger_run_result.json`.

## Picture credit

`input.jpeg` is an AI-generated picture of a cat that I found online. I don't know which tool made it or who made it: a Google reverse image search found no original source or author. It is only used here as a small test picture for the edge-detection step. If you made it and want it removed or credited, please open an issue and I will do that.

## Tests

```bash
python3 -m pytest -q    # 39 tests: 19 for the NumPy network, 15 for the PyTorch version, 5 for the metrics
```

## What is next

- Check the trained model on a different handwritten-digit dataset (for example USPS), to see how it holds up away from MNIST
- Mini-batches and an optimizer such as momentum or Adam in the NumPy version
- A bias term in the conv layer, and proper weight initialization
- A faster convolution (im2col) in place of the Python loops
- `main()` (the Sobel step) is no longer called from anywhere
