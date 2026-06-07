# Training Report — Model Details & Training Logs

This document reports on the deep-learning model architecture, hyperparameters, CPU training configuration, losses, and training evaluation results.

## Model Selection & Architecture

We deploy **DeepLabV3+** with a **MobileNetV3-Large** encoder backbone. This architecture provides high semantic representation while maintaining a lightweight parameter footprint, ideal for real-time CPU inference.

| Architecture Component | Selection | Description |
|---|---|---|
| Model Class | DeepLabV3Plus | Advanced semantic segmentation decoder |
| Encoder Backbone | MobileNetV3-Large | High efficiency, optimized for CPU |
| Pretrained Weights | ImageNet | Speeds up convergence on small datasets |
| Input Size | 512 × 512 pixels | Standard training grid size |
| Output Classes | 1 | Binary classification (card vs background) |
| Activation | None | Raw logits output (activation handled in loss) |

## Training Configurations & Hyperparameters

The hyperparameters are optimized to prevent overfitting on our small dataset.

| Configuration Area | Parameter | Value | Description |
|---|---|---|---|
| Optimizer | Optimizer | AdamW | Adaptive weight optimization |
| Learning Rate | `lr` | 3.0e-4 | Initial learning rate |
| Weight Decay | `weight_decay` | 1.0e-4 | L2 regularization factor |
| Scheduler | Scheduler | CosineAnnealingLR | Cosine learning rate decay |
| Scheduler Params | `T_max` | 100 | Total epochs for half-period |
| Scheduler Params | `eta_min` | 1.0e-6 | Minimum learning rate limit |
| Loss Balancing | `loss_alpha` | 0.5 | Weight of Focal Loss |
| Loss Balancing | `loss_beta` | 0.5 | Weight of Dice Loss |
| Early Stopping | `patience` | 15 epochs | Checkpoints before early stop |
| Early Stopping | `min_delta` | 0.001 | Minimum validation IoU improvement |

## CPU Training Environment

- **Host Operating System**: Windows (Tested on Windows 11)
- **Execution Engine**: PyTorch CPU
- **Python Version**: Python 3.13.7
- **Estimated Epoch Time**: ~1.5 to 3.0 seconds per epoch (on multi-core CPU, with batch_size=4)
- **Total Training Duration**: ~2 to 5 minutes on CPU

## Metrics Summary

The training process tracks validation IoU to capture the best parameters.

| Metric | Validation Split | Test Split | Description |
|---|---|---|---|
| **Best Epoch** | [TBD] | - | Epoch of optimal weights |
| **Loss** | [TBD] | [TBD] | Compound Focal + Dice Loss |
| **Mean IoU** | [TBD] | [TBD] | Intersection-over-Union at 0.5 threshold |
| **Precision** | [TBD] | [TBD] | Positive predictive value |
| **Recall** | [TBD] | [TBD] | True positive rate |
| **F1 Score** | [TBD] | [TBD] | Harmonic mean of precision and recall |

---

## Technical Rationale: Compound Focal + Dice Loss

To train the model effectively, we combine two different loss functions: **Focal Loss** and **Dice Loss**.

1. **Focal Loss** ($\text{FL}$):
   $$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
   Focal Loss addresses foreground-background class imbalance (since the card target covers a small portion of the 512x512 image area compared to the background). By down-weighting easy-to-classify background pixels (using $\gamma = 2.0$), it forces the network to focus on hard, misclassified card border pixels.

2. **Dice Loss** ($\text{DL}$):
   $$\text{DL}(Y, \hat{Y}) = 1 - \frac{2 \sum Y \hat{Y} + \text{smooth}}{\sum Y + \sum \hat{Y} + \text{smooth}}$$
   Dice Loss measures overlap (F1 score analogue) directly in the continuous prediction space. While cross-entropy/focal loss operates pixel-wise, Dice Loss optimizes the global layout and contour alignment of the segmented shape.

Combining them ($0.5 \times \text{FL} + 0.5 \times \text{DL}$) ensures stable gradient updates, high edge resolution, and prevents local minima during early training epochs on CPU.

## Early Stopping Mechanism

To prevent overfitting, early stopping monitors validation IoU (`val_iou`) at the end of each epoch. If `val_iou` fails to improve by at least `min_delta` (0.001) for `patience` (15) consecutive epochs, training terminates. The weights from the epoch with the highest validation IoU are saved as `outputs/best_model.pth`.
