# PyTorch version

The same network as `../numpy_cnn/cnn.py`, written with PyTorch: conv (3×3, 4 filters, padding 1) → ReLU → 2×2 max-pool → flatten → dense (784 → 10). The softmax is inside the loss, so the model returns logits.

The code was written and tested by hand. An AI assistant helped tidy this README and understand mistakes and bugs when runs failed.

## Files

- `model.py`: the network, plus `load_numpy_params`, which copies the NumPy network's weights into it
- `train.py`: loads the same MNIST subset and trains (batch size 32 by default)
- `score_on_test_split.py`: trains with batch size 1 and scores the test split once
- `matched_run.py`: starts PyTorch from the NumPy weights and compares the whole run with NumPy's (they agree to 1e-15)
- `matched_run_result.json`: the numbers from that comparison
- `test_pytorch.py`: tests, including that the same weights give the same logits and gradients as `../numpy_cnn/cnn.py`
- `compare.py`: a step-by-step comparison with the NumPy network (logits and gradients done; the 200-step run is still a TODO, and `matched_run.py` and the tests already cover it)
- `larger_run.py`: trains on all of MNIST (50,000 / 10,000 / 10,000) and reports precision, recall and F1
- `metrics.py`, `test_metrics.py`: the confusion matrix, precision, recall and F1, and their tests
- `larger_run_result.json`: the results of the last full larger run
- `test_result.json`: the test score and confusion matrix

## Run

From the project folder:

```bash
python3 pytorch/train.py
python3 pytorch/score_on_test_split.py
python3 pytorch/larger_run.py --epochs 30 --lr 0.05
python3 -m pytest -q
```

## Layouts that differ from the NumPy version

- *Conv kernels:* NumPy stores `(kh, kw, c_in, c_out)`, PyTorch `(c_out, c_in, kh, kw)`.
- *Flatten order:* NumPy flattens the pooled map as (height, width, channel), PyTorch as (channel, height, width). Copying the dense weights with a plain transpose gives wrong logits, because the rows are in a different order. A test checks that the naive copy fails.
- *Conv bias:* PyTorch adds one by default and `cnn.py` has none, so the model is built with `bias=False`.

## Result

Test accuracy 90.0% (450 of 500), 95% interval about 87 to 92%, with batch size 1, learning rate 0.02, 10 epochs, seed 0. The main README has the details and the caveats.
