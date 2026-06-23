
## Experiment 1 — reverted ❌ (candidate=0.9087, best=0.9273)
- changed: train.py

Adds training-time data augmentation (random horizontal flip, ±10° rotation, affine shift) to `train.py`'s `get_data_loaders`, using an augmented transform for the train loader while keeping the validation loader unchanged. The goal is to bridge the ~2.3% gap to 95% by forcing the model to learn rotation- and flip-invariant features on Fashion-MNIST.
