"""Biomedical ECG filtering, resampling, and normalization routines.

All input/output signal arrays follow the canonical shape (C, T),
where C = number of leads (typically 12) and T = number of time samples.
"""
from __future__ import annotations

from functools import lru_cache
from math import gcd
from typing import Tuple

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt


@lru_cache(maxsize=64)
def _cached_sos_filter(order: int, btype: str, low_n: float, high_n: float):
    if btype == "bandpass":
        return butter(order, [low_n, high_n], btype="bandpass", output="sos")
    if btype == "lowpass":
        return butter(order, high_n, btype="lowpass", output="sos")
    return butter(order, low_n, btype="highpass", output="sos")


def handle_missing_values(signal: np.ndarray) -> Tuple[np.ndarray, float]:
    """Replace NaN/Inf values via per-lead linear interpolation.

    Returns:
        (cleaned_signal, missing_fraction)
    """
    sig = np.asarray(signal, dtype=np.float32).copy()
    if sig.ndim != 2:
        raise ValueError(f"Expected 2D signal (C, T), got shape {sig.shape}")
    invalid_mask = ~np.isfinite(sig)
    missing_frac = float(invalid_mask.mean()) if sig.size > 0 else 0.0
    if missing_frac == 0.0:
        return sig, 0.0

    t = np.arange(sig.shape[1])
    for c in range(sig.shape[0]):
        bad = invalid_mask[c]
        if not np.any(bad):
            continue
        good = ~bad
        if not np.any(good):
            sig[c] = 0.0
        else:
            sig[c, bad] = np.interp(t[bad], t[good], sig[c, good])
    return sig, missing_frac


def remove_baseline_wander(
    signal: np.ndarray,
    fs: float,
    method: str = "highpass_butter",
    cutoff_hz: float = 0.5,
    order: int = 3,
) -> np.ndarray:
    """Remove low-frequency baseline wander while preserving ST/QRS morphology.

    Supported methods:
      - 'highpass_butter': Zero-phase Butterworth high-pass filter (sosfiltfilt).
      - 'median': Dual-stage median filter subtraction (200 ms + 600 ms windows).
      - 'none': Return signal unchanged.
    """
    sig = np.asarray(signal, dtype=np.float32)
    if method == "none":
        return sig.copy()

    nyquist = 0.5 * fs
    if method == "highpass_butter":
        if cutoff_hz <= 0 or cutoff_hz >= nyquist:
            return sig.copy()
        if sig.shape[1] < max(3 * order * 2, 16):
            return sig.copy()
        sos = butter(order, cutoff_hz / nyquist, btype="highpass", output="sos")
        return sosfiltfilt(sos, sig, axis=-1).astype(np.float32)

    if method == "median":
        w1 = max(3, int(round(0.2 * fs)) | 1)  # 200 ms odd window
        w2 = max(3, int(round(0.6 * fs)) | 1)  # 600 ms odd window
        out = np.empty_like(sig, dtype=np.float32)
        for c in range(sig.shape[0]):
            baseline = median_filter(median_filter(sig[c], size=w1, mode="nearest"), size=w2, mode="nearest")
            out[c] = sig[c] - baseline
        return out

    raise ValueError(f"Unknown baseline wander removal method: {method}")


def apply_notch_filter(
    signal: np.ndarray,
    fs: float,
    freq_hz: float = 50.0,
    quality_factor: float = 30.0,
) -> Tuple[np.ndarray, bool]:
    """Apply zero-phase IIR notch filter for power-line interference reduction.

    Safely skips filtering when freq_hz >= 0.98 * Nyquist (e.g., 50 Hz mains
    interference cannot be notch-filtered on a 100 Hz sampled recording).

    Returns:
        (filtered_signal, was_applied)
    """
    sig = np.asarray(signal, dtype=np.float32)
    nyquist = 0.5 * fs
    if freq_hz <= 0 or freq_hz >= 0.98 * nyquist:
        return sig.copy(), False
    if sig.shape[1] < 24:
        return sig.copy(), False
    b, a = iirnotch(w0=freq_hz, Q=quality_factor, fs=fs)
    filtered = filtfilt(b, a, sig, axis=-1).astype(np.float32)
    return filtered, True


def apply_bandpass_filter(
    signal: np.ndarray,
    fs: float,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 4,
) -> Tuple[np.ndarray, bool]:
    """Apply zero-phase Butterworth bandpass filter (sosfiltfilt).

    Zero-phase filtering avoids QRS/ST phase distortion. Automatically clamps
    high_hz safely below Nyquist (0.95 * nyquist) if needed.
    """
    sig = np.asarray(signal, dtype=np.float32)
    nyquist = 0.5 * fs
    low = max(low_hz, 0.0)
    high = min(high_hz, 0.95 * nyquist)
    if sig.shape[1] < max(3 * order * 2, 24) or low >= high:
        return sig.copy(), False
    if low <= 0.0:
        sos = _cached_sos_filter(order, "lowpass", 0.0, round(high / nyquist, 6))
    else:
        sos = _cached_sos_filter(order, "bandpass", round(low / nyquist, 6), round(high / nyquist, 6))
    filtered = sosfiltfilt(sos, sig, axis=-1).astype(np.float32)
    return filtered, True


def resample_signal(signal: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    """Resample (C, T) signal from orig_fs to target_fs using polyphase filtering."""
    sig = np.asarray(signal, dtype=np.float32)
    if abs(orig_fs - target_fs) < 1e-6:
        return sig.copy()
    orig_i = int(round(orig_fs))
    target_i = int(round(target_fs))
    g = gcd(orig_i, target_i)
    up = target_i // g
    down = orig_i // g
    return resample_poly(sig, up=up, down=down, axis=-1).astype(np.float32)


def normalize_signal(
    signal: np.ndarray,
    method: str = "per_lead_zscore",
    eps: float = 1e-6,
    clip_std: float = 10.0,
) -> np.ndarray:
    """Normalize a 2D (C, T) ECG signal."""
    sig = np.asarray(signal, dtype=np.float32)
    if method == "none":
        return sig.copy()
    if method == "per_lead_zscore":
        mean = sig.mean(axis=-1, keepdims=True)
        std = sig.std(axis=-1, keepdims=True)
        std = np.where(std < eps, 1.0, std)
        return ((sig - mean) / std).astype(np.float32)
    if method == "clip_zscore":
        mean = sig.mean(axis=-1, keepdims=True)
        std = sig.std(axis=-1, keepdims=True)
        std = np.where(std < eps, 1.0, std)
        z = (sig - mean) / std
        return np.clip(z, -clip_std, clip_std).astype(np.float32)
    if method == "global_zscore":
        mean = float(sig.mean())
        std = float(sig.std())
        if std < eps:
            return np.zeros_like(sig, dtype=np.float32)
        return ((sig - mean) / std).astype(np.float32)
    if method == "robust_iqr":
        med = np.median(sig, axis=-1, keepdims=True)
        q75 = np.percentile(sig, 75, axis=-1, keepdims=True)
        q25 = np.percentile(sig, 25, axis=-1, keepdims=True)
        iqr = q75 - q25
        iqr = np.where(iqr < eps, np.maximum(sig.std(axis=-1, keepdims=True), 1.0), iqr)
        return np.clip((sig - med) / iqr, -clip_std, clip_std).astype(np.float32)
    raise ValueError(f"Unknown normalization method: {method}")
