# Overfitting Analysis Report

**Date:** 2026-01-27
**Model:** E2VIDRecurrent (UNetRecurrent with ConvLSTM)
**Dataset:** Real event camera data

---

## Problem Statement

The base model trained on real data exhibits overfitting behavior, with validation loss converging higher than training loss.

---

## Current Configuration

- **Architecture:** 3 encoders, 32 base channels, 2 residual blocks, ConvLSTM recurrent blocks
- **Training:** Batch size 16, 112x112 random crops, sequence length 40
- **Validation:** Batch size 1, 160x160 center crops, sequence length 240
- **Optimizer:** AdamW (lr=1e-4, weight_decay=1e-4)
- **Loss:** LPIPS perceptual loss only (VGG)
- **LR Scheduler:** StepLR with gamma=1.0 (effectively no decay)

---

## Regularization Attempts

| Attempt | Configuration | Result |
|---------|--------------|--------|
| 1 | BN + Dropout + AdamW weight decay | Higher val loss convergence |
| 2 | IN + Dropout + AdamW weight decay | Higher val loss convergence |
| 3 | BN + AdamW weight decay | Higher val loss convergence |
| 4 | No norm, no dropout, AdamW weight decay | In progress |
| 5 | Reduced model capacity | Train loss ↑, Val loss ↑, Gap ↓ (underfitting) |

---

## Key Findings

1. **Reduced capacity causes underfitting:** When model capacity was reduced, both training and validation loss increased, though the gap between them decreased. This indicates the model needs its current capacity to learn the task.

2. **Normalization layers hurt performance:** All attempts with BN or IN resulted in worse validation loss convergence.

3. **LR scheduler is effectively disabled:** gamma=1.0 means no learning rate decay occurs, though this primarily affects convergence rather than overfitting.

---

## Recommended Next Steps

### Priority 1: Add Pixel-Level Loss
LPIPS alone may cause overfitting to VGG features. Add L1 loss to provide direct pixel supervision:

```json
"loss_ftns": {
    "perceptual_loss": {"weight": 0.5, "net": "vgg"},
    "l1_loss": {"weight": 0.5}
}
```

### Priority 2: Strengthen Data Augmentation
The model has sufficient capacity; the issue is likely insufficient data diversity. Consider:
- Random intensity scaling on event voxel grid
- Temporal flip (reverse time + flip polarity)
- Larger random crops then resize down
- Gaussian blur

### Priority 3: Address Train/Val Distribution Mismatch
Current discrepancies that may affect validation loss interpretation:
- Crop size: 112 (train) vs 160 (val)
- Sequence length: 40 (train) vs 240 (val)

Consider aligning these or understanding how they affect the loss comparison.

### Lower Priority: Fix LR Scheduler
While not directly addressing overfitting, proper LR decay aids convergence:

```json
"lr_scheduler": {
    "type": "CosineAnnealingLR",
    "args": {"T_max": 200, "eta_min": 1e-6}
}
```

---

## Conclusion

The overfitting is likely caused by:
1. **Loss function:** LPIPS-only training may overfit to VGG feature space
2. **Data diversity:** Insufficient variation in training data for the model capacity

Reducing model capacity is not the solution, as it leads to underfitting. Focus on loss function modification and data augmentation strategies.
