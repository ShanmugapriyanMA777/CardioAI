"""Model A: 1D Residual Convolutional Neural Network (ResNet1D) for ECG classification."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class ResidualBlock1D(nn.Module):
    """Standard 1D residual block with BatchNorm, ReLU, and Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class ResNet1D(nn.Module):
    """1D ResNet benchmark architecture for 12-lead multi-label ECG classification."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        base_channels: int = 64,
        blocks: Tuple[int, ...] = (2, 2, 2, 2),
        kernel_size: int = 7,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        stages = []
        ch_in = base_channels
        for stage_idx, num_blocks in enumerate(blocks):
            ch_out = base_channels * (2 ** min(stage_idx, 2))
            stride = 1 if stage_idx == 0 else 2
            stage_layers = [
                ResidualBlock1D(ch_in, ch_out, kernel_size=kernel_size, stride=stride, dropout=dropout)
            ]
            for _ in range(1, num_blocks):
                stage_layers.append(
                    ResidualBlock1D(ch_out, ch_out, kernel_size=kernel_size, stride=1, dropout=dropout)
                )
            stages.append(nn.Sequential(*stage_layers))
            ch_in = ch_out

        self.stages = nn.Sequential(*stages)
        self.feature_dim = ch_in
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(ch_in, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the last convolutional block for 1D Grad-CAM."""
        return self.stages[-1][-1].conv2

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stages(h)
        h = self.gap(h).squeeze(-1)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.classifier(self.head_drop(feat))
