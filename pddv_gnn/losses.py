"""Loss functions: focal loss for class imbalance + multitask weighting."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss(logits: torch.Tensor, target: torch.Tensor,
               gamma: float = 2.0, alpha: float = 0.5) -> torch.Tensor:
    """Focal binary cross-entropy for imbalanced hERG labels."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = torch.where(target == 1, p, 1 - p)
    return (alpha * (1 - pt) ** gamma * bce).mean()
