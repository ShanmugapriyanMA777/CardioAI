"""Model B: InceptionTime-1D multi-scale temporal convolution network."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class InceptionBlock1D(nn.Module):
    """Multi-scale 1D Inception block with bottleneck and parallel max-pool branch."""

    def __init__(
        self,
        in_channels: int,
        filters: int = 32,
        bottleneck: int = 32,
        kernel_sizes: Tuple[int, ...] = (9, 19, 39),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.use_bottleneck = in_channels > bottleneck
        if self.use_bottleneck:
            self.bottleneck = nn.Conv1d(in_channels, bottleneck, kernel_size=1, bias=False)
            branch_in = bottleneck
        else:
            self.bottleneck = nn.Identity()
            branch_in = in_channels

        self.branches = nn.ModuleList([
            nn.Conv1d(branch_in, filters, kernel_size=k, padding=k // 2, bias=False)
            for k in kernel_sizes
        ])
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_channels, filters, kernel_size=1, bias=False),
        )
        out_ch = filters * (len(kernel_sizes) + 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.out_channels = out_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = self.bottleneck(x)
        outs = [conv(xb) for conv in self.branches]
        outs.append(self.pool_branch(x))
        out = torch.cat(outs, dim=1)
        out = self.drop(self.relu(self.bn(out)))
        return out


class InceptionTime1D(nn.Module):
    """InceptionTime-1D with residual shortcut connections every 3 blocks."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        filters: int = 32,
        depth: int = 6,
        bottleneck: int = 32,
        kernel_sizes: Tuple[int, ...] = (9, 19, 39),
        dropout: float = 0.2,
        stem_stride: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.depth = depth
        self.stem = (
            nn.AvgPool1d(kernel_size=stem_stride, stride=stem_stride)
            if stem_stride > 1
            else nn.Identity()
        )

        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleDict()
        cur_ch = in_channels
        for i in range(depth):
            block = InceptionBlock1D(
                in_channels=cur_ch,
                filters=filters,
                bottleneck=bottleneck,
                kernel_sizes=kernel_sizes,
                dropout=dropout,
            )
            self.blocks.append(block)
            if (i + 1) % 3 == 0:
                res_in = in_channels if i == 2 else block.out_channels
                self.shortcuts[str(i)] = nn.Sequential(
                    nn.Conv1d(res_in, block.out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm1d(block.out_channels),
                )
            cur_ch = block.out_channels

        self.feature_dim = cur_ch
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.relu = nn.ReLU(inplace=True)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(cur_ch, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.blocks[-1].bn

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        res_input = out
        for i, block in enumerate(self.blocks):
            out = block(out)
            if str(i) in self.shortcuts:
                out = self.relu(out + self.shortcuts[str(i)](res_input))
                res_input = out
        return self.gap(out).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.classifier(self.head_drop(feat))
