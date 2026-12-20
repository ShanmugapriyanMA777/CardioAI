"""Configurable ECG preprocessing pipeline and before/after visualization."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils import STANDARD_LEADS
from .filters import (
    apply_bandpass_filter,
    apply_notch_filter,
    handle_missing_values,
    normalize_signal,
    remove_baseline_wander,
    resample_signal,
)
from .quality import assess_signal_quality


PREPROCESSING_PROFILES: Dict[str, Dict[str, Any]] = {
    "diagnostic_standard": {
        "description": "Zero-phase 0.5-40 Hz Butterworth bandpass + notch (when < Nyquist) + per-lead z-score.",
        "baseline_method": "highpass_butter",
        "baseline_cutoff_hz": 0.5,
        "bandpass_enabled": True,
        "bandpass_low_hz": 0.5,
        "bandpass_high_hz": 40.0,
        "bandpass_order": 4,
        "notch_enabled": True,
        "notch_freq_hz": 50.0,
        "notch_q": 30.0,
        "normalization": "clip_zscore",
    },
    "st_preserving": {
        "description": "AHA/ESC ST-segment preserving 0.05-40 Hz bandpass + notch + per-lead z-score.",
        "baseline_method": "highpass_butter",
        "baseline_cutoff_hz": 0.05,
        "bandpass_enabled": True,
        "bandpass_low_hz": 0.05,
        "bandpass_high_hz": 40.0,
        "bandpass_order": 3,
        "notch_enabled": True,
        "notch_freq_hz": 50.0,
        "notch_q": 30.0,
        "normalization": "clip_zscore",
    },
    "median_baseline": {
        "description": "Dual-median baseline removal (200ms/600ms) + 40 Hz low-pass + per-lead z-score.",
        "baseline_method": "median",
        "baseline_cutoff_hz": 0.0,
        "bandpass_enabled": True,
        "bandpass_low_hz": 0.0,
        "bandpass_high_hz": 40.0,
        "bandpass_order": 4,
        "notch_enabled": True,
        "notch_freq_hz": 50.0,
        "notch_q": 30.0,
        "normalization": "clip_zscore",
    },
    "wideband": {
        "description": "Wideband 0.5-100 Hz filter (for 500 Hz recordings) + notch + per-lead z-score.",
        "baseline_method": "highpass_butter",
        "baseline_cutoff_hz": 0.5,
        "bandpass_enabled": True,
        "bandpass_low_hz": 0.5,
        "bandpass_high_hz": 100.0,
        "bandpass_order": 4,
        "notch_enabled": True,
        "notch_freq_hz": 50.0,
        "notch_q": 30.0,
        "normalization": "clip_zscore",
    },
    "raw_norm": {
        "description": "Missing value interpolation + per-lead z-score only (no spectral filtering).",
        "baseline_method": "none",
        "baseline_cutoff_hz": 0.0,
        "bandpass_enabled": False,
        "bandpass_low_hz": 0.0,
        "bandpass_high_hz": 0.0,
        "bandpass_order": 0,
        "notch_enabled": False,
        "notch_freq_hz": 0.0,
        "notch_q": 0.0,
        "normalization": "clip_zscore",
    },
}


@dataclass
class ECGPreprocessor:
    """End-to-end configurable ECG preprocessing pipeline."""

    profile: str = "diagnostic_standard"
    target_sampling_rate: int = 100
    target_length: int = 1000
    baseline_method: str = "highpass_butter"
    baseline_cutoff_hz: float = 0.5
    bandpass_enabled: bool = True
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    bandpass_order: int = 4
    notch_enabled: bool = True
    notch_freq_hz: float = 50.0
    notch_q: float = 30.0
    normalization: str = "clip_zscore"
    clip_std: float = 10.0
    expected_leads: int = 12
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_profile(
        cls,
        profile: str = "diagnostic_standard",
        target_sampling_rate: int = 100,
        target_length: int = 1000,
        notch_freq_hz: Optional[float] = None,
    ) -> "ECGPreprocessor":
        if profile not in PREPROCESSING_PROFILES:
            raise ValueError(f"Unknown profile '{profile}'. Choose from: {list(PREPROCESSING_PROFILES)}")
        cfg = PREPROCESSING_PROFILES[profile].copy()
        cfg.pop("description", None)
        if notch_freq_hz is not None:
            cfg["notch_freq_hz"] = notch_freq_hz
        return cls(
            profile=profile,
            target_sampling_rate=target_sampling_rate,
            target_length=target_length,
            **cfg,
        )

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "ECGPreprocessor":
        p = config.get("preprocessing", {})
        bw = p.get("baseline_wander", {})
        bp = p.get("bandpass", {})
        nt = p.get("notch", {})
        nm = p.get("normalization", {})
        return cls(
            profile=p.get("profile", "diagnostic_standard"),
            target_sampling_rate=int(p.get("target_sampling_rate", 100)),
            target_length=int(p.get("target_length", 1000)),
            baseline_method=bw.get("method", "highpass_butter") if bw.get("enabled", True) else "none",
            baseline_cutoff_hz=float(bw.get("cutoff_hz", 0.5)),
            bandpass_enabled=bool(bp.get("enabled", True)),
            bandpass_low_hz=float(bp.get("low_hz", 0.5)),
            bandpass_high_hz=float(bp.get("high_hz", 40.0)),
            bandpass_order=int(bp.get("order", 4)),
            notch_enabled=bool(nt.get("enabled", True)),
            notch_freq_hz=float(nt.get("freq_hz", 50.0)),
            notch_q=float(nt.get("quality_factor", 30.0)),
            normalization=nm.get("method", "clip_zscore"),
            clip_std=float(nm.get("clip_std", 10.0)),
        )

    def _standardize_shape(self, signal: np.ndarray) -> np.ndarray:
        """Ensure signal has shape (12, T) — accepts (12, T) or (T, 12)."""
        sig = np.asarray(signal, dtype=np.float32)
        if sig.ndim != 2:
            raise ValueError(f"ECG signal must be 2D, got shape {sig.shape}")
        if sig.shape[0] != self.expected_leads and sig.shape[1] == self.expected_leads:
            sig = sig.T
        if sig.shape[0] != self.expected_leads:
            raise ValueError(
                f"Expected {self.expected_leads} leads, got shape {sig.shape}"
            )
        return sig

    def _pad_or_crop(self, signal: np.ndarray) -> Tuple[np.ndarray, str]:
        t = signal.shape[1]
        if t == self.target_length:
            return signal, "exact"
        if t > self.target_length:
            start = (t - self.target_length) // 2
            return signal[:, start : start + self.target_length], f"center_crop_{t}_to_{self.target_length}"
        pad_total = self.target_length - t
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        padded = np.pad(signal, ((0, 0), (pad_left, pad_right)), mode="edge")
        return padded, f"edge_pad_{t}_to_{self.target_length}"

    def transform(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        return_report: bool = False,
        return_filtered_mv: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, Dict[str, Any]]:
        """Process a 12-lead ECG recording.

        Returns normalized (12, target_length) float32 array, and optionally a
        detailed preprocessing + quality report.
        """
        sig = self._standardize_shape(signal)
        raw_quality = assess_signal_quality(sig, fs=sampling_rate) if return_report else None

        # 1. Missing value interpolation
        sig, missing_frac = handle_missing_values(sig)

        # 2. Optional resampling BEFORE spectral filtering if orig fs != target fs
        steps_applied: List[str] = []
        if missing_frac > 0:
            steps_applied.append(f"linear_interp_missing({missing_frac:.4f})")

        # Apply notch before downsampling so 50/60 Hz mains is attenuated while < Nyquist
        notch_applied = False
        if self.notch_enabled:
            sig, notch_applied = apply_notch_filter(sig, sampling_rate, self.notch_freq_hz, self.notch_q)
            if notch_applied:
                steps_applied.append(f"notch_{self.notch_freq_hz:.0f}Hz_Q{self.notch_q:.0f}")
            else:
                steps_applied.append(f"notch_{self.notch_freq_hz:.0f}Hz_skipped_nyquist")

        # 3. Resample to target rate
        cur_fs = float(sampling_rate)
        if abs(cur_fs - self.target_sampling_rate) > 1e-6:
            sig = resample_signal(sig, cur_fs, self.target_sampling_rate)
            steps_applied.append(f"resample_{cur_fs:.0f}_to_{self.target_sampling_rate}Hz")
            cur_fs = float(self.target_sampling_rate)

        # 4. Baseline wander / bandpass filtering
        bp_applied = False
        if self.bandpass_enabled:
            # If bandpass low_hz is already active and baseline_method is highpass_butter,
            # avoid double high-pass filtering to preserve ST-segment fidelity.
            if self.baseline_method == "median":
                sig = remove_baseline_wander(sig, cur_fs, method="median")
                steps_applied.append("baseline_median_200_600ms")
                sig, bp_applied = apply_bandpass_filter(
                    sig, cur_fs, 0.0, self.bandpass_high_hz, self.bandpass_order
                )
            else:
                sig, bp_applied = apply_bandpass_filter(
                    sig, cur_fs, self.bandpass_low_hz, self.bandpass_high_hz, self.bandpass_order
                )
            if bp_applied:
                eff_hi = min(self.bandpass_high_hz, 0.95 * 0.5 * cur_fs)
                steps_applied.append(
                    f"zero_phase_butter_bandpass({self.bandpass_low_hz}-{eff_hi:.1f}Hz,order={self.bandpass_order})"
                )
        elif self.baseline_method != "none":
            sig = remove_baseline_wander(
                sig, cur_fs, method=self.baseline_method, cutoff_hz=self.baseline_cutoff_hz
            )
            steps_applied.append(f"baseline_{self.baseline_method}({self.baseline_cutoff_hz}Hz)")

        # 5. Pad/crop to fixed length
        sig, length_action = self._pad_or_crop(sig)
        if length_action != "exact":
            steps_applied.append(length_action)

        filtered_mv = sig.copy()

        # 6. Normalize
        norm_sig = normalize_signal(sig, method=self.normalization, clip_std=self.clip_std)
        steps_applied.append(f"normalize_{self.normalization}")

        if not return_report:
            if return_filtered_mv:
                return norm_sig, {"filtered_mv": filtered_mv}
            return norm_sig

        proc_quality = assess_signal_quality(filtered_mv, fs=cur_fs)
        report: Dict[str, Any] = {
            "profile": self.profile,
            "original_sampling_rate_hz": float(sampling_rate),
            "target_sampling_rate_hz": int(self.target_sampling_rate),
            "target_length": int(self.target_length),
            "missing_fraction": round(missing_frac, 5),
            "notch_applied": notch_applied,
            "bandpass_applied": bp_applied,
            "length_action": length_action,
            "steps_applied": steps_applied,
            "raw_quality": raw_quality,
            "processed_quality": proc_quality,
        }
        if return_filtered_mv:
            report["filtered_mv"] = filtered_mv
        return norm_sig, report

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile": self.profile,
            "target_sampling_rate": self.target_sampling_rate,
            "target_length": self.target_length,
            "baseline_method": self.baseline_method,
            "baseline_cutoff_hz": self.baseline_cutoff_hz,
            "bandpass_enabled": self.bandpass_enabled,
            "bandpass_low_hz": self.bandpass_low_hz,
            "bandpass_high_hz": self.bandpass_high_hz,
            "bandpass_order": self.bandpass_order,
            "notch_enabled": self.notch_enabled,
            "notch_freq_hz": self.notch_freq_hz,
            "notch_q": self.notch_q,
            "normalization": self.normalization,
            "clip_std": self.clip_std,
        }


def plot_before_after(
    raw_signal: np.ndarray,
    processed_signal: np.ndarray,
    fs_raw: float,
    fs_proc: float,
    leads_to_plot: Optional[List[int]] = None,
    title: str = "ECG Before vs. After Preprocessing",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Create a publication-quality before/after comparison figure for ECG leads."""
    if leads_to_plot is None:
        leads_to_plot = [0, 1, 6, 7, 10]  # I, II, V1, V2, V5
    n = len(leads_to_plot)
    fig, axes = plt.subplots(n, 2, figsize=(14, 2.2 * n), sharex=False)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    t_raw = np.arange(raw_signal.shape[1]) / fs_raw
    t_proc = np.arange(processed_signal.shape[1]) / fs_proc

    for row, idx in enumerate(leads_to_plot):
        name = STANDARD_LEADS[idx] if idx < len(STANDARD_LEADS) else f"Lead {idx+1}"
        axes[row, 0].plot(t_raw, raw_signal[idx], color="#334155", linewidth=0.9)
        axes[row, 0].set_ylabel(f"{name}\n(mV)", fontsize=9, fontweight="bold")
        axes[row, 0].grid(True, alpha=0.25, color="#e11d48", linestyle="-", linewidth=0.4)
        if row == 0:
            axes[row, 0].set_title(f"Original Raw ECG ({fs_raw:.0f} Hz)", fontsize=10, fontweight="bold")

        axes[row, 1].plot(t_proc, processed_signal[idx], color="#0284c7", linewidth=0.95)
        axes[row, 1].set_ylabel(f"{name}\n(z)", fontsize=9, fontweight="bold")
        axes[row, 1].grid(True, alpha=0.25, color="#e11d48", linestyle="-", linewidth=0.4)
        if row == 0:
            axes[row, 1].set_title(f"Processed ECG ({fs_proc:.0f} Hz)", fontsize=10, fontweight="bold")

    axes[-1, 0].set_xlabel("Time (s)", fontsize=9)
    axes[-1, 1].set_xlabel("Time (s)", fontsize=9)
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.985])

    if save_path:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150, bbox_inches="tight")
    return fig
