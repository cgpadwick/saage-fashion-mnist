# Proposal 30: Third PreActBlock at the 28×28/64-ch Stage

## Hypothesis
Adding a third PreActBlock (64→64, stride=1) at the full-resolution 28×28 stage will further boost accuracy from 0.9449 toward ≥0.950 by giving the model more compositional depth where pixel-level clothing details (collars, seams, textures, sole shapes) are still at native resolution. This continues the proven trajectory of Exp 23 (+0.19% from a 2nd 28×28 block) and Exp 26 (+0.07% from a 2nd 14×14 block), both of which succeeded precisely because they targeted high-resolution stages — unlike Exp 16 which failed when adding depth at the too-coarse 7×7 stage.

## Change
**File:** `model.py`

Add a third PreActBlock in `FashionMNISTClassifier.__init__` at the 28×28 stage, between `layer1b` and `layer2a`:

```python
self.layer1c = PreActBlock(64, 64, stride=1)   # 28×28 — third block (NEW)
```

And in `forward()`, insert it after layer1b:

```python
x = self.layer1a(x)   # (B, 64, 28, 28)
x = self.layer1b(x)   # (B, 64, 28, 28)
x = self.layer1c(x)   # (B, 64, 28, 28)  ← NEW third block
x = self.layer2a(x)   # (B, 128, 14, 14)
```

No other changes needed. The new block adds ~74K params (two 3×3 convs at 64 channels: 2 × 3×3×64×64 = 73,728 weights + 256 BN params), bringing the total from ~1.2M to ~1.3M — well within reasonable capacity for 60K training images.

## Rationale
- **Consistent with successful pattern:** Both Exp 23 (2nd block at 28×28) and Exp 26 (2nd block at 14×14) improved accuracy. A 3rd block at 28×28 is the natural continuation.
- **High-res is where it matters:** Fashion-MNIST classes are distinguished by fine details (collar shape, sleeve length, heel height, bag strap) visible at 28×28 resolution. Extra depth at lower resolutions (7×7, Exp 16) failed because those details are already destroyed by downsampling.
- **Well-regularized:** The model now has DropBlock, Dropout(0.5), Mixup, weight_decay=5e-4, and OneCycleLR — more than enough regularization to handle the modest ~74K extra params without overfitting.
- **Minimal risk:** This is a safe, incremental, architecture-only change that preserves all existing training hyperparameters. If it fails, the revert is trivial.