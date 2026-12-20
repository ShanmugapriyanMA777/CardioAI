"""PyTorch Dataset and clinically safe ECG data augmentation."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class ECGAugmentor:
    """Clinically safe augmentations preserving ECG diagnostic meaning."""

    def __init__(
        self,
        gaussian_noise_std: float = 0.02,
        amplitude_scale_range: Tuple[float, float] = (0.9, 1.1),
        max_shift_samples: int = 20,
        time_mask_prob: float = 0.2,
        time_mask_max_len: int = 50,
        lead_dropout_prob: float = 0.05,
        apply_prob: float = 0.7,
    ) -> None:
        self.gaussian_noise_std = gaussian_noise_std
        self.amplitude_scale_range = amplitude_scale_range
        self.max_shift_samples = max_shift_samples
        self.time_mask_prob = time_mask_prob
        self.time_mask_max_len = time_mask_max_len
        self.lead_dropout_prob = lead_dropout_prob
        self.apply_prob = apply_prob

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Augment a normalized (C, T) ECG array without altering diagnostic label."""
        if np.random.rand() > self.apply_prob:
            return x
        out = x.copy()
        c, t = out.shape

        # 1. Small Gaussian sensor noise
        if self.gaussian_noise_std > 0:
            noise = np.random.normal(0.0, self.gaussian_noise_std, size=out.shape).astype(np.float32)
            out += noise

        # 2. Mild global amplitude scaling (preserves relative R/S/ST ratios)
        lo, hi = self.amplitude_scale_range
        if hi > lo:
            scale = float(np.random.uniform(lo, hi))
            out *= scale

        # 3. Mild temporal shift (circular roll small compared to 10s window)
        if self.max_shift_samples > 0:
            shift = int(np.random.randint(-self.max_shift_samples, self.max_shift_samples + 1))
            if shift != 0:
                out = np.roll(out, shift=shift, axis=-1)

        # 4. Controlled short time masking (<= 0.5 s at 100 Hz)
        if self.time_mask_prob > 0 and np.random.rand() < self.time_mask_prob:
            m_len = int(np.random.randint(5, max(6, self.time_mask_max_len + 1)))
            start = int(np.random.randint(0, max(1, t - m_len)))
            out[:, start : start + m_len] = 0.0

        # 5. Occasional single-lead dropout simulation (never drop all leads)
        if self.lead_dropout_prob > 0 and np.random.rand() < self.lead_dropout_prob:
            drop_lead = int(np.random.randint(0, c))
            out[drop_lead] = 0.0

        return out


class PTBXLTorchDataset(Dataset):
    """Memory-efficient PyTorch Dataset backed by NumPy arrays."""

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        augmentor: Optional[ECGAugmentor] = None,
    ) -> None:
        self.signals = signals
        self.labels = labels.astype(np.float32)
        self.augmentor = augmentor

    def __len__(self) -> int:
        return len(self.signals)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = np.asarray(self.signals[idx], dtype=np.float32)
        if self.augmentor is not None:
            x = self.augmentor(x)
        return torch.from_numpy(x.copy()), torch.from_numpy(self.labels[idx])


def load_split_arrays(processed_dir: str | Path, prefix: str = "ptbxl_100hz") -> Dict[str, np.ndarray]:
    """Load preprocessed train/val/test NumPy arrays."""
    p = Path(processed_dir)
    return {
        "X_train": np.load(p / f"{prefix}_X_train.npy"),
        "y_train": np.load(p / f"{prefix}_y_train.npy"),
        "X_val": np.load(p / f"{prefix}_X_val.npy"),
        "y_val": np.load(p / f"{prefix}_y_val.npy"),
        "X_test": np.load(p / f"{prefix}_X_test.npy"),
        "y_test": np.load(p / f"{prefix}_y_test.npy"),
    }
