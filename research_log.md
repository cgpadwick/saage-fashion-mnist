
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

## Experiment 11 — KEPT ✅ (candidate=0.9390, best=0.9390)
- changed: model.py
- commit: 34ba0d6e

Replaces the three plain Conv-BN-ReLU-MaxPool blocks in model.py with pre-activation Basic Residual Blocks (two convs per block plus skip connections), increasing effective depth to ~6 conv layers with channel widths 64→128→256. The hypothesis is that residual connections will break the ~93.5% accuracy plateau by improving gradient flow and letting the network learn residual functions, a paradigm proven to reach 94-95% on Fashion-MNIST.

## Experiment 12 — reverted ❌ (candidate=0.9353, best=0.9390)
- changed: model.py

Adds a Squeeze-and-Excitation (SE) channel-attention block inside each PreActBlock in model.py, applying learned feature recalibration after the residual addition. This aims to boost representation quality by emphasizing discriminative channels (e.g., collar shapes, sole contours) while suppressing noise, with negligible parameter overhead (~10K extra). The hypothesis is that SE is orthogonal to Mixup and helps on small datasets where channel recalibration matters most.

## Experiment 13 — reverted ❌ (candidate=0.9380, best=0.9390)
- changed: model.py

Adds a DropPath (Stochastic Depth) module to model.py, applying linearly decaying drop probabilities (0.0, 0.15, 0.3) across the three PreActBlocks to randomly drop entire residual branches during training. This regularizes the network depth-wise, complementing existing Mixup and Dropout regularization, with the goal of breaking through the 93.9% plateau by a similar margin as the known ResNet-110 CIFAR-10 gain (~1.2%).

## Experiment 14 — reverted ❌ (candidate=0.6974, best=0.9390)
- changed: train.py

Add an Exponential Moving Average (EMA) of model weights in train.py — after each optimizer step, an EMA copy is updated with decay=0.999 and used for validation and saving. The hypothesis is that EMA smooths training as an implicit ensemble, boosting generalization orthogonally to prior interventions and breaking the 93.9% plateau.

## Experiment 15 — reverted ❌ (candidate=0.9387, best=0.9390)
- changed: model.py

Scale convolutional channel width by 1.5× (64→96, 128→192, 256→384) in model.py to give the residual network more representational capacity per spatial location for distinguishing visually similar Fashion-MNIST classes. The FC bottleneck stays at 256 hidden units to control classifier overfitting. This extends the successful trajectory of Experiment 7 (which gained +0.35% from a similar width increase), aiming to push further toward 95%.

## Experiment 16 — reverted ❌ (candidate=0.9374, best=0.9390)
- changed: model.py

Add a 4th PreActBlock at 256 channels in model.py (deepening from ~6 to ~8 conv layers) to test whether the model's accuracy plateau stems from insufficient hierarchical depth for distinguishing visually similar Fashion-MNIST classes. The extra block adds ~295K params (~1.2M→1.5M) while keeping the FC head and all existing regularizers unchanged, aiming for +0.4–0.8% toward the 94.5–95% target.

## Experiment 17 — reverted ❌ (candidate=0.9383, best=0.9390)
- changed: train.py

Stochastic Weight Averaging (SWA) is added to train.py — after 75% of epochs, a running average of the model's state_dict is maintained, then batch-norm statistics are updated before checkpointing. This tests whether averaging SGD trajectories finds flatter minima and pushes past the ~93.9% test accuracy plateau, since recent capacity increases have all failed.

## Experiment 18 — reverted ❌ (candidate=0.9369, best=0.9390)
- changed: model.py

Replace all `F.relu` calls with `F.gelu` in `model.py` (PreActBlock + FashionMNISTClassifier). Since train loss exceeds val loss (0.29 > 0.19), the model is underfitting despite Mixup, suggesting a representation bottleneck rather than a regularization one. GELU's smooth, non-monotonic activation preserves gradient flow for negative values, which should help the pre-activation blocks learn finer decision boundaries for visually similar Fashion-MNIST classes. Expected gain: 0.2–0.5% (toward 94.2–94.5%).

## Experiment 19 — reverted ❌ (candidate=0.9328, best=0.9390)
- changed: model.py

In model.py, replace MaxPool2d (discards 75% of spatial info) with AdaptiveAvgPool2d((1,1)) and slim the FC head from 590K params (2304→256→10) to 33K params (256→128→10). The hypothesis is that the bloated classifier memorizes noise while MaxPool destroys fine-grained patterns, so pooled features plus a tight bottleneck should force the backbone to learn genuinely discriminative representations and break the 93.9% plateau.

## Experiment 20 — reverted ❌ (candidate=0.9363, best=0.9390)
- changed: model.py, train.py

Replace input-level Mixup with Manifold Mixup in `train.py` — blend 256-channel feature maps (7×7) instead of pixels, keeping clean images for the conv backbone. Add `forward_features` and `forward_classifier` to `model.py`. The hypothesis: feature mixing regularizes decision boundaries without input corruption, breaking the 93.9% plateau for ~0.3–0.8% gain.

## Experiment 21 — KEPT ✅ (candidate=0.9397, best=0.9397)
- changed: train.py
- commit: c514819d

In `train.py`, add a 5-epoch linear warmup (0→0.01 LR) before the existing cosine annealing schedule, using a LambdaLR wrapper. The hypothesis is that the abrupt full-LR start destabilizes early training and has kept accuracy stuck at 93.9% — warmup is a standard ResNet practice that lets the model settle into a good basin before high-LR updates, with zero extra training budget.

## Experiment 22 — KEPT ✅ (candidate=0.9400, best=0.9400)
- changed: train.py
- commit: 52b9db8a

Replaced the 5-epoch warmup→cosine LR scheduler in `train.py` with OneCycleLR (max_lr=0.02, pct_start=0.3, div_factor=25, final_div_factor=100). OneCycleLR additionally schedules momentum inversely with LR (0.90→0.80 during warmup/rise, 0.80→0.95 during annealing), which is hypothesized to help escape poor local minima and converge to flatter minima, pushing accuracy from 0.9397 toward 0.944–0.948 on the same 15-epoch budget.

## Experiment 23 — KEPT ✅ (candidate=0.9409, best=0.9409)
- changed: model.py
- commit: 51b3f830

Add a second PreActBlock at the 28×28/64-ch stage in model.py (layer1a+layer1b instead of one layer1), giving two residual blocks at full resolution before downsampling. The hypothesis: earlier capacity additions failed because they targeted low-res stages (7×7) where spatial detail is already lost — Fashion-MNIST needs compositional depth at the highest resolution.

## Experiment 24 — reverted ❌ (candidate=0.9390, best=0.9409)
- changed: train.py

In `train.py`, replace plain `CrossEntropyLoss()` with label smoothing (α=0.1) to complement the existing Mixup. Mixup handles boundary ambiguity between similar classes while label smoothing suppresses overconfidence, together forming a synergistic soft-target regularization that aims to push accuracy from 94.09% toward the 94.4–94.7% range.

## Experiment 25 — KEPT ✅ (candidate=0.9430, best=0.9430)
- changed: train.py
- commit: c7f34db8

Increase weight_decay in train.py from 1e-4 to 5e-4 for the SGD optimizer. The current value was inherited from an old AdamW config and is effectively inactive at this learning rate; standard ResNet practice on small images uses 5e-4, which should add orthogonal parameter-space regularization to complement Mixup and push accuracy toward 95%.

## Experiment 26 — KEPT ✅ (candidate=0.9437, best=0.9437)
- changed: model.py
- commit: 0aa0773c

Add a second PreActBlock (128→128, stride=1) at the 14×14/128ch stage (layer2) in model.py, mirroring Exp 23's successful addition at the 28×28 stage. The hypothesis is that Fashion-MNIST benefits from extra capacity at high spatial resolution where clothing details are visible, and that the 14×14 stage is the next best candidate (avoiding Exp 16's failure adding depth at the too-coarse 7×7 stage). Expected gain: +0.3–0.5%, pushing accuracy from 0.943 toward 0.946–0.948.

## Experiment 27 — reverted ❌ (candidate=0.9436, best=0.9437)
- changed: train.py

Adds gradient clipping (max norm of 5.0) to train.py, one line before the optimizer step, to stabilize OneCycleLR's high-LR warmup phase. The hypothesis is that clipping prevents outlier batches from derailing the optimizer, letting the cosine annealing phase settle into a flatter minimum and pushing accuracy from 0.9437 toward 0.946–0.948.

## Experiment 28 — KEPT ✅ (candidate=0.9449, best=0.9449)
- changed: model.py
- commit: bf115907

Proposal 28 adds DropBlock (block_size=3, drop_prob=0.15) after layer3 in model.py to drop contiguous spatial regions from the 256×7×7 feature maps, testing whether structured spatial dropout on conv features — orthogonal to prior input, parameter, and FC-level regularizers — closes the remaining ~0.6% gap to 95% on Fashion-MNIST.

## Experiment 29 — reverted ❌ (candidate=0.8442, best=0.9449)
- changed: model.py

Add test-time augmentation (horizontal flip) to model.py's forward method in eval mode, averaging original and flipped predictions. Aims to push validation accuracy from 0.9449 to ≥0.947 by smoothing flip-sensitive classification errors, exploiting Fashion-MNIST's natural symmetry as a free inference-time ensemble.

## Experiment 30 — reverted ❌ (candidate=0.9442, best=0.9449)
- changed: model.py

Proposal 30 adds a third PreActBlock (64→64, stride=1) at the 28×28/64-ch stage in model.py, between layer1b and layer2a, to give the model more compositional depth at full resolution where pixel-level clothing details (collars, seams, sole shapes) matter most. This continues the successful trajectory of Exp 23 and Exp 26, which both improved accuracy by adding depth at high-resolution stages, unlike the failed Exp 16 that added depth at the too-coarse 7×7 stage.
