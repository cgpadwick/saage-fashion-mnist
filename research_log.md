
## Experiment 1 — reverted ❌ (candidate=0.9087, best=0.9273)
- changed: train.py

Adds training-time data augmentation (random horizontal flip, ±10° rotation, affine shift) to `train.py`'s `get_data_loaders`, using an augmented transform for the train loader while keeping the validation loader unchanged. The goal is to bridge the ~2.3% gap to 95% by forcing the model to learn rotation- and flip-invariant features on Fashion-MNIST.

## Experiment 2 — KEPT ✅ (candidate=0.9307, best=0.9307)
- changed: train.py
- commit: 1abc999e

Replace the Adam optimizer (no weight decay) and StepLR scheduler (which never fires during training) in `train.py` with AdamW (weight_decay=1e-4) and CosineAnnealingLR to add missing L2 regularization and smoothly decay the learning rate, aiming to reduce overfitting (train 96.6% vs val 92.7%) and boost validation accuracy.

## Experiment 3 — reverted ❌ (candidate=0.9289, best=0.9307)
- changed: train.py

Switches cross-entropy loss to label-smoothed cross-entropy (α=0.1) in `train.py` to combat the widening overfitting gap (train 98.6% vs val 93.1%). Soft targets should penalize overconfidence and force more generalizable representations, especially useful for Fashion-MNIST's visually ambiguous classes.

## Experiment 4 — reverted ❌ (candidate=0.9285, best=0.9307)
- changed: model.py

In `model.py`, the three-layer FC classifier head (1152→256→128→10, ~330K params) is replaced with Global Average Pooling + a single linear layer (128→10, 1,290 params). This structural regularizer aims to close the widening train-val gap (98.6% vs 93.1%) by forcing the model to learn channel-wise feature detectors instead of position-specific memorization.

## Experiment 5 — reverted ❌ (candidate=0.9216, best=0.9307)
- changed: train.py

In `train.py`, the training transform is changed from no augmentation to `RandomCrop(28, padding=4)` (random translation ±4px via padding + cropping) before `ToTensor()`/`Normalize()`, while validation stays unchanged. This replaces the prior aggressive rotation+affine transform (Exp 1) which hurt accuracy (0.9087) by blurring fine-grained class boundaries on 28×28 Fashion-MNIST. Pure translation reduces overfitting (train 98.6% vs val 93.1%) without distorting discriminative features, following standard practice for >94% accuracy Fashion-MNIST benchmarks.

## Experiment 6 — KEPT ✅ (candidate=0.9310, best=0.9310)
- changed: train.py
- commit: ea5f2388

Switch optimizer in train.py from AdamW (lr=0.001) to SGD with Nesterov momentum (lr=0.01, momentum=0.9, weight_decay unchanged). SGD is hypothesized to find flatter, more generalizable minima than Adam, improving validation accuracy ~1-2% without additional regularization on this overfitting Fashion-MNIST model.

## Experiment 7 — KEPT ✅ (candidate=0.9346, best=0.9346)
- changed: model.py
- commit: 670757e4

Widen convolutional channels in model.py from 32→64→128 to 64→128→256 and simplify the FC head from 3 layers to 2 (1152→256→128→10 becomes 2304→256→10), to give the conv features more discriminative capacity for Fashion-MNIST's diverse classes while controlling overfitting with a simpler head and existing regularizers.

## Experiment 8 — reverted ❌ (candidate=0.9343, best=0.9346)
- changed: train.py

Adds Cutout augmentation (8×8 mask, p=0.5) to the training transform in train.py, masking random square patches with the normalized mean value. This occludes local regions without distorting global geometry, targeting the ~6% overfitting gap (99.4% train vs 93.5% val) where previous geometric augmentations failed on Fashion-MNIST.

## Experiment 9 — KEPT ✅ (candidate=0.9357, best=0.9357)
- changed: train.py
- commit: 15103b63

Add Mixup data augmentation (α=0.2) to train.py, blending pairs of images and their labels via convex combinations before loss computation. Prior augmentations (rotation, crop, cutout) failed because they destroyed spatial info on 28×28 Fashion-MNIST; Mixup preserves all pixels and forces smooth linear decision boundaries to close the persistent overfitting gap (train 99.4% → val 93.5%).

## Experiment 10 — reverted ❌ (candidate=0.9331, best=0.9357)
- changed: train.py

Replace Mixup with CutMix data augmentation in train.py. CutMix swaps rectangular patches between images instead of globally blending them, preserving fine-grained clothing details (collars, sleeves, sole contours) on Fashion-MNIST that Mixup's blurring destroys. The hypothesis is this spatial structure preservation yields better accuracy than Mixup's marginal gain.
