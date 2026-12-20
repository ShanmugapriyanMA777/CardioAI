"""Model C: 1D EfficientNet with depthwise separable MBConv & Squeeze-and-Excitation."""
from __future__ import annotations

import torch
import torch.nn as nn


class SqueezeExcite1D(nn.Module):
    """Channel-wise Squeeze-and-Excitation attention block."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.pool(x).squeeze(-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w


class MBConv1D(nn.Module):
    """1D Mobile Inverted Residual Bottleneck block with SE attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        expand_ratio: int = 4,
        se_reduction: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        mid_ch = in_channels * expand_ratio

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv1d(in_channels, mid_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(mid_ch),
                nn.SiLU(inplace=True),
            ])
        layers.extend([
            nn.Conv1d(
                mid_ch,
                mid_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=mid_ch,
                bias=False,
            ),
            nn.BatchNorm1d(mid_ch),
            nn.SiLU(inplace=True),
            SqueezeExcite1D(mid_ch, reduction=se_reduction),
            nn.Conv1d(mid_ch, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
        ])
        self.block = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout) if self.use_residual and dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return x + self.drop(out)
        return out


class EfficientNet1D(nn.Module):
    """Efficient 1D convolutional architecture with depthwise convs and SE attention."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        width_mult: float = 1.0,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        def ch(c: int) -> int:
            return max(16, int(round(c * width_mult / 8) * 8))

        c0 = ch(32)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, c0, kernel_size=9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(c0),
            nn.SiLU(inplace=True),
        )

        # (out_ch, kernel, stride, expand_ratio, repeats)
        spec = [
            (ch(32), 5, 1, 2, 1),
            (ch(48), 7, 2, 4, 2),
            (ch(80), 9, 2, 4, 2),
            (ch(128), 7, 2, 4, 2),
            (ch(192), 5, 2, 4, 1),
        ]
        blocks = []
        in_c = c0
        for out_c, k, s, exp, rep in spec:
            for r in range(rep):
                blocks.append(
                    MBConv1D(
                        in_c, out_c, kernel_size=k, stride=(s if r == 0 else 1),
                        expand_ratio=exp, dropout=dropout * 0.5,
                    )
                )
                in_c = out_c
        self.blocks = nn.Sequential(*blocks)

        head_c = ch(256)
        self.head_conv = nn.Sequential(
            nn.Conv1d(in_c, head_c, kernel_size=1, bias=False),
            nn.BatchNorm1d(head_c),
            nn.SiLU(inplace=True),
        )
        self.feature_dim = head_c
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(head_c, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.head_conv[0]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.blocks(h)
        h = self.head_conv(h)
        return self.gap(h).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.classifier(self.head_drop(feat))
