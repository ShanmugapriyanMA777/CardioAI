"""Model D: CNN + Bidirectional LSTM + Attention pooling."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class AdditiveAttentionPool(nn.Module):
    """Learnable temporal attention aggregation over sequence states."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, H)
        scores = self.attn(x).squeeze(-1)  # (B, T)
        weights = torch.softmax(scores, dim=-1)  # (B, T)
        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)  # (B, H)
        return pooled, weights


class CNNBiLSTMAttention(nn.Module):
    """CNN local morphology encoder + BiLSTM temporal model + Attention aggregation."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        cnn_channels: Tuple[int, ...] = (32, 64, 128),
        lstm_hidden: int = 96,
        lstm_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        conv_layers = []
        c_in = in_channels
        kernels = [9, 7, 5]
        for i, c_out in enumerate(cnn_channels):
            k = kernels[i % len(kernels)]
            conv_layers.append(nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, stride=2),
                nn.Dropout(dropout * 0.5),
            ))
            c_in = c_out
        self.cnn = nn.Sequential(*conv_layers)

        self.bilstm = nn.LSTM(
            input_size=c_in,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.attention = AdditiveAttentionPool(lstm_hidden * 2)
        self.feature_dim = lstm_hidden * 2
        self.norm = nn.LayerNorm(self.feature_dim)
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.cnn[-1][0]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x)          # (B, C, T')
        h = h.transpose(1, 2)    # (B, T', C)
        h, _ = self.bilstm(h)    # (B, T', 2H)
        pooled, _ = self.attention(h)
        return self.norm(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.classifier(self.head_drop(feat))

    def forward_with_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, temporal_attention_weights)."""
        h = self.cnn(x).transpose(1, 2)
        h, _ = self.bilstm(h)
        pooled, weights = self.attention(h)
        logits = self.classifier(self.head_drop(self.norm(pooled)))
        return logits, weights
