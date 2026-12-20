"""Deep learning architectures for 12-lead multi-label ECG classification."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch.nn as nn

from .cnn_bilstm import CNNBiLSTMAttention
from .efficientnet1d import EfficientNet1D
from .ensemble import ECGEnsemble, fit_stacking_weights
from .inceptiontime import InceptionTime1D
from .resnet1d import ResNet1D
from .transformer import ECGTransformer, HybridCNNTransformer

MODEL_REGISTRY = {
    "resnet1d": ResNet1D,
    "inceptiontime": InceptionTime1D,
    "efficientnet1d": EfficientNet1D,
    "cnn_bilstm": CNNBiLSTMAttention,
    "ecg_transformer": ECGTransformer,
    "hybrid_cnn_transformer": HybridCNNTransformer,
}


def build_model(
    name: str,
    num_classes: int = 5,
    in_channels: int = 12,
    seq_len: int = 1000,
    config: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Instantiate a CardioAI model by registry name."""
    key = name.lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY)}")
    cfg = (config or {}).get("models", {}).get(key, {})

    if key == "resnet1d":
        return ResNet1D(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=int(cfg.get("base_channels", 64)),
            blocks=tuple(cfg.get("blocks", [2, 2, 2, 2])),
            dropout=float(cfg.get("dropout", 0.2)),
        )
    if key == "inceptiontime":
        return InceptionTime1D(
            in_channels=in_channels,
            num_classes=num_classes,
            filters=int(cfg.get("filters", 32)),
            depth=int(cfg.get("depth", 6)),
            bottleneck=int(cfg.get("bottleneck", 32)),
            kernel_sizes=tuple(cfg.get("kernel_sizes", [9, 19, 39])),
            dropout=float(cfg.get("dropout", 0.2)),
            stem_stride=int(cfg.get("stem_stride", 2)),
        )
    if key == "efficientnet1d":
        return EfficientNet1D(
            in_channels=in_channels,
            num_classes=num_classes,
            width_mult=float(cfg.get("width_mult", 1.0)),
            dropout=float(cfg.get("dropout", 0.25)),
        )
    if key == "cnn_bilstm":
        return CNNBiLSTMAttention(
            in_channels=in_channels,
            num_classes=num_classes,
            cnn_channels=tuple(cfg.get("cnn_channels", [32, 64, 128])),
            lstm_hidden=int(cfg.get("lstm_hidden", 96)),
            lstm_layers=int(cfg.get("lstm_layers", 2)),
            dropout=float(cfg.get("dropout", 0.25)),
        )
    if key == "ecg_transformer":
        return ECGTransformer(
            in_channels=in_channels,
            num_classes=num_classes,
            seq_len=seq_len,
            patch_size=int(cfg.get("patch_size", 20)),
            d_model=int(cfg.get("d_model", 128)),
            nhead=int(cfg.get("nhead", 4)),
            num_layers=int(cfg.get("num_layers", 4)),
            dim_feedforward=int(cfg.get("dim_feedforward", 256)),
            dropout=float(cfg.get("dropout", 0.15)),
        )
    if key == "hybrid_cnn_transformer":
        return HybridCNNTransformer(
            in_channels=in_channels,
            num_classes=num_classes,
            cnn_channels=tuple(cfg.get("cnn_channels", [32, 64, 128])),
            d_model=int(cfg.get("d_model", 128)),
            nhead=int(cfg.get("nhead", 4)),
            num_layers=int(cfg.get("num_layers", 3)),
            dim_feedforward=int(cfg.get("dim_feedforward", 256)),
            dropout=float(cfg.get("dropout", 0.2)),
        )
    raise AssertionError("Unreachable")


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = [
    "CNNBiLSTMAttention",
    "ECGEnsemble",
    "ECGTransformer",
    "EfficientNet1D",
    "HybridCNNTransformer",
    "InceptionTime1D",
    "MODEL_REGISTRY",
    "ResNet1D",
    "build_model",
    "count_parameters",
    "fit_stacking_weights",
]
