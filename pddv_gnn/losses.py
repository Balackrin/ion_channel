"""Loss functions: focal loss for class imbalance + multitask weighting."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss(logits: torch.Tensor, target: torch.Tensor,
               gamma: float = 2.0, alpha: float | None = None) -> torch.Tensor:
    """Focal binary cross-entropy for imbalanced hERG labels.

    Args:
        gamma: focusing parameter; down-weights easy examples.
        alpha: positive-class weight. If None, uses batch-empirical positive
               ratio so the loss is auto-balanced per batch (useful when the
               train/val/test class ratios drift under scaffold split).
    """
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(target == 1, p, 1 - p)
    if alpha is None:
        # auto-balance: weight positive class by negative ratio and vice-versa
        pos_ratio = (target == 1).float().mean().clamp(1e-3, 1 - 1e-3)
        alpha = float(pos_ratio)  # weight on positive class
    alpha_t = torch.where(target == 1, alpha, 1.0 - alpha)
    return (alpha_t * (1 - pt) ** gamma * bce).mean()
