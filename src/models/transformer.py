"""Models E & F: ECG Transformer and Hybrid CNN-Transformer."""
from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for 1D sequences."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class ECGTransformer(nn.Module):
    """Model E: Patch-based Transformer encoder for long-range ECG dependencies."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        seq_len: int = 1000,
        patch_size: int = 20,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.patch_size = patch_size

        self.patch_embed = nn.Conv1d(
            in_channels, d_model, kernel_size=patch_size, stride=patch_size
        )
        max_patches = max(64, (seq_len // patch_size) + 16)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_patches, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.feature_dim = d_model
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.patch_embed

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).transpose(1, 2)  # (B, N, D)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = self.pos_enc(tokens)
        encoded = self.encoder(tokens)
        # Combine CLS token and mean patch representation for stability
        cls_out = encoded[:, 0]
        mean_out = encoded[:, 1:].mean(dim=1)
        return self.norm(0.5 * (cls_out + mean_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.classifier(self.head_drop(feat))


class HybridCNNTransformer(nn.Module):
    """Model F: Multi-stage Conv1D morphological encoder + Transformer rhythm encoder."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        cnn_channels: Tuple[int, ...] = (32, 64, 128),
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes

        stages = []
        c_in = in_channels
        kernels = [11, 7, 5]
        for i, c_out in enumerate(cnn_channels):
            k = kernels[i % len(kernels)]
            stages.append(nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=k, stride=1, padding=k // 2, bias=False),
                nn.BatchNorm1d(c_out),
                nn.GELU(),
                nn.Conv1d(c_out, c_out, kernel_size=k, stride=2, padding=k // 2, bias=False),
                nn.BatchNorm1d(c_out),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
            ))
            c_in = c_out
        self.cnn = nn.Sequential(*stages)
        self.proj = nn.Linear(c_in, d_model) if c_in != d_model else nn.Identity()
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=512, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn_pool = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.norm = nn.LayerNorm(d_model)
        self.feature_dim = d_model
        self.head_drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.cnn[-1][3]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x).transpose(1, 2)  # (B, T', C)
        h = self.proj(h)
        h = self.pos_enc(h)
        h = self.encoder(h)
        w = torch.softmax(self.attn_pool(h).squeeze(-1), dim=-1)
        pooled = torch.sum(h * w.unsqueeze(-1), dim=1)
        return self.norm(pooled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.classifier(self.head_drop(feat))
