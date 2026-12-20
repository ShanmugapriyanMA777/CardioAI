"""Multi-label loss functions for imbalanced ECG classification."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_pos_weights(y_train: np.ndarray, clip_max: float = 10.0) -> torch.Tensor:
    """Compute per-class positive weights (neg / pos) from training labels only."""
    pos = y_train.sum(axis=0).astype(np.float64)
    neg = (len(y_train) - pos).astype(np.float64)
    weights = neg / np.maximum(pos, 1.0)
    weights = np.clip(weights, 1.0, clip_max)
    return torch.tensor(weights, dtype=torch.float32)


class MultiLabelFocalLoss(nn.Module):
    """Multi-label sigmoid Focal Loss with optional alpha/pos_weight and smoothing."""

    def __init__(
        self,
        gamma: float = 2.0,
        pos_weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_factor = (1.0 - pt).clamp(min=0.0) ** self.gamma
        return (focal_factor * bce).mean()


class SmoothBCEWithLogitsLoss(nn.Module):
    """Binary cross-entropy with logits and optional symmetric label smoothing."""

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.label_smoothing = label_smoothing
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            targets = targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)


def build_loss_fn(
    loss_name: str,
    y_train: Optional[np.ndarray] = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Create loss module for multi-label training."""
    name = loss_name.lower()
    if name == "bce_with_logits":
        loss = SmoothBCEWithLogitsLoss(pos_weight=None, label_smoothing=label_smoothing)
    elif name == "weighted_bce":
        if y_train is None:
            raise ValueError("y_train is required for weighted_bce loss")
        pw = compute_pos_weights(y_train)
        loss = SmoothBCEWithLogitsLoss(pos_weight=pw, label_smoothing=label_smoothing)
    elif name == "focal":
        pw = compute_pos_weights(y_train, clip_max=4.0) if y_train is not None else None
        loss = MultiLabelFocalLoss(gamma=focal_gamma, pos_weight=pw, label_smoothing=label_smoothing)
    else:
        raise ValueError(f"Unknown loss_name: {loss_name}")
    if device is not None:
        loss = loss.to(device)
    return loss
