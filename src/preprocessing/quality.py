"""ECG signal quality index (SQI) and artifact detection."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from src.utils import STANDARD_LEADS


@lru_cache(maxsize=32)
def _cached_bandpass_sos(order: int, low_norm: float, high_norm: float):
    return butter(order, [low_norm, high_norm], btype="bandpass", output="sos")


def _estimate_lead_snr_db(lead: np.ndarray, fs: float) -> float:
    """Estimate signal-to-noise ratio (dB) comparing cardiac band vs high-freq/baseline noise."""
    nyq = 0.5 * fs
    if lead.size < 32 or np.std(lead) < 1e-6:
        return -40.0
    # Cardiac diagnostic band (1-20 Hz concentrates QRS/T energy)
    high_sig = min(20.0, 0.85 * nyq)
    if high_sig <= 1.5:
        return 0.0
    sos_sig = _cached_bandpass_sos(3, round(1.0 / nyq, 6), round(high_sig / nyq, 6))
    cardiac = sosfiltfilt(sos_sig, lead)
    noise = lead - cardiac
    p_sig = float(np.mean(cardiac ** 2))
    p_noise = float(np.mean(noise ** 2)) + 1e-12
    return float(10.0 * np.log10((p_sig + 1e-12) / p_noise))


def _estimate_heart_rate_bpm(lead_ii: np.ndarray, fs: float) -> Dict[str, Any]:
    """Estimate heart rate and R-peak regularity using a simple QRS energy detector."""
    nyq = 0.5 * fs
    if lead_ii.size < int(fs * 2) or np.std(lead_ii) < 1e-5:
        return {"estimated_hr_bpm": None, "detected_beats": 0, "rr_cv": None, "hr_plausible": False}
    low = 5.0 / nyq
    high = min(18.0, 0.85 * nyq) / nyq
    if low >= high:
        return {"estimated_hr_bpm": None, "detected_beats": 0, "rr_cv": None, "hr_plausible": False}
    sos = _cached_bandpass_sos(2, round(low, 6), round(high, 6))
    qrs = sosfiltfilt(sos, lead_ii)
    energy = qrs ** 2
    win = max(1, int(round(0.12 * fs)))
    smooth = np.convolve(energy, np.ones(win) / win, mode="same")
    thr = max(float(np.mean(smooth) + 0.5 * np.std(smooth)), float(np.percentile(smooth, 75)) * 0.5)
    min_dist = max(1, int(round(0.28 * fs)))  # max ~214 bpm
    peaks, _ = find_peaks(smooth, distance=min_dist, height=thr)
    n_beats = int(len(peaks))
    if n_beats < 2:
        return {"estimated_hr_bpm": None, "detected_beats": n_beats, "rr_cv": None, "hr_plausible": False}
    rr = np.diff(peaks) / fs
    hr = float(60.0 / np.median(rr))
    rr_cv = float(np.std(rr) / (np.mean(rr) + 1e-9))
    plausible = 30.0 <= hr <= 220.0
    return {
        "estimated_hr_bpm": round(hr, 1),
        "detected_beats": n_beats,
        "rr_cv": round(rr_cv, 3),
        "hr_plausible": plausible,
    }


def _flatline_fraction(lead: np.ndarray, tol: float = 1e-4) -> float:
    if lead.size < 2:
        return 1.0
    diffs = np.abs(np.diff(lead))
    return float(np.mean(diffs < tol))


def assess_signal_quality(
    signal: np.ndarray,
    fs: float,
    lead_names: List[str] | None = None,
    flatline_std_threshold: float = 1e-4,
    high_amp_threshold_mv: float = 10.0,
    max_missing_fraction: float = 0.05,
    min_snr_db: float = -5.0,
) -> Dict[str, Any]:
    """Compute per-lead and overall Signal Quality Index (SQI) for a (C, T) ECG."""
    sig = np.asarray(signal, dtype=np.float32)
    if sig.ndim != 2:
        raise ValueError(f"Expected 2D signal (C, T), got shape {sig.shape}")
    n_leads, n_samples = sig.shape
    names = lead_names if lead_names and len(lead_names) == n_leads else (
        STANDARD_LEADS[:n_leads] if n_leads <= len(STANDARD_LEADS) else [f"L{i+1}" for i in range(n_leads)]
    )

    warnings: List[str] = []
    if n_leads != 12:
        warnings.append(f"Expected 12 leads, received {n_leads}.")

    duration_sec = n_samples / float(fs) if fs > 0 else 0.0
    if duration_sec < 8.0:
        warnings.append(f"Short recording duration ({duration_sec:.1f}s < 10.0s standard).")

    per_lead: List[Dict[str, Any]] = []
    lead_scores: List[float] = []
    bad_leads: List[str] = []
    flatline_leads: List[str] = []
    noisy_leads: List[str] = []

    for i in range(n_leads):
        raw = sig[i]
        invalid_mask = ~np.isfinite(raw)
        missing_frac = float(np.mean(invalid_mask))
        clean = raw[~invalid_mask] if np.any(~invalid_mask) else np.zeros(1, dtype=np.float32)
        std = float(np.std(clean))
        max_abs = float(np.max(np.abs(clean)))
        p2p = float(np.ptp(clean))
        flat_frac = _flatline_fraction(clean) if clean.size > 1 else 1.0

        # Replace non-finite values locally for spectral SNR estimate
        if np.any(invalid_mask) and np.any(~invalid_mask):
            idx = np.arange(n_samples)
            interp_lead = raw.copy()
            interp_lead[invalid_mask] = np.interp(idx[invalid_mask], idx[~invalid_mask], raw[~invalid_mask])
        elif np.any(invalid_mask):
            interp_lead = np.zeros(n_samples, dtype=np.float32)
        else:
            interp_lead = raw

        snr_db = _estimate_lead_snr_db(interp_lead, fs)
        # Saturation / rail clipping heuristic
        sat_frac = float(np.mean(np.abs(clean) >= high_amp_threshold_mv))

        # Per-lead quality score in [0, 1]
        is_flat = std < flatline_std_threshold or flat_frac > 0.85
        score = 1.0
        flags: List[str] = []
        if is_flat:
            score -= 0.75
            flags.append("flatline")
            flatline_leads.append(names[i])
        if missing_frac > max_missing_fraction:
            score -= min(0.6, missing_frac * 2.0)
            flags.append("missing_values")
        if sat_frac > 0.01 or max_abs > high_amp_threshold_mv:
            score -= min(0.5, 0.2 + sat_frac * 5.0)
            flags.append("excessive_amplitude")
        if snr_db < min_snr_db:
            score -= 0.35
            flags.append("low_snr")
            noisy_leads.append(names[i])
        elif snr_db < 0.0:
            score -= 0.15
            flags.append("moderate_noise")

        # Baseline wander proxy: power below 0.5 Hz relative to total variance
        if interp_lead.size >= 32 and std > 1e-6:
            freqs = np.fft.rfftfreq(interp_lead.size, d=1.0 / fs)
            psd = np.abs(np.fft.rfft(interp_lead - np.mean(interp_lead))) ** 2
            total_p = float(np.sum(psd)) + 1e-12
            bw_ratio = float(np.sum(psd[freqs < 0.5]) / total_p)
            if bw_ratio > 0.45:
                score -= 0.15
                flags.append("baseline_drift")
        else:
            bw_ratio = 0.0

        score = float(np.clip(score, 0.0, 1.0))
        lead_scores.append(score)
        if score < 0.45:
            bad_leads.append(names[i])

        per_lead.append({
            "lead": names[i],
            "quality_score": round(score, 3),
            "std_mv": round(std, 4),
            "max_abs_mv": round(max_abs, 4),
            "peak_to_peak_mv": round(p2p, 4),
            "snr_db": round(snr_db, 2),
            "missing_fraction": round(missing_frac, 4),
            "flatline_fraction": round(flat_frac, 4),
            "baseline_drift_ratio": round(bw_ratio, 3),
            "flags": flags,
        })

    # Use Lead II (index 1) or lead with highest SNR for HR plausibility
    hr_idx = 1 if n_leads > 1 and lead_scores[1] >= 0.4 else int(np.argmax(lead_scores))
    hr_info = _estimate_heart_rate_bpm(np.nan_to_num(sig[hr_idx]), fs)

    overall_score = float(np.mean(lead_scores)) if lead_scores else 0.0
    if n_leads != 12:
        overall_score *= 0.6
    if not hr_info["hr_plausible"] and len(flatline_leads) < n_leads:
        overall_score = max(0.0, overall_score - 0.12)
        warnings.append("Heart rate could not be reliably estimated from QRS envelope.")
    if flatline_leads:
        warnings.append(f"Flatline / near-zero signal detected in leads: {', '.join(flatline_leads)}.")
    if noisy_leads:
        warnings.append(f"Low SNR / artifact noise detected in leads: {', '.join(noisy_leads)}.")
    if len(bad_leads) >= 4:
        warnings.append(f"{len(bad_leads)} of {n_leads} leads have poor quality (<0.45).")

    overall_score = float(np.clip(overall_score, 0.0, 1.0))
    if overall_score >= 0.80 and len(bad_leads) == 0:
        status = "GOOD"
    elif overall_score >= 0.60 and len(bad_leads) <= 2:
        status = "ACCEPTABLE"
    elif overall_score >= 0.40:
        status = "POOR"
    else:
        status = "UNUSABLE"

    return {
        "overall_score": round(overall_score, 3),
        "status": status,
        "num_leads": n_leads,
        "num_samples": n_samples,
        "sampling_rate_hz": float(fs),
        "duration_sec": round(duration_sec, 2),
        "bad_leads": bad_leads,
        "flatline_leads": flatline_leads,
        "noisy_leads": noisy_leads,
        "heart_rate": hr_info,
        "warnings": warnings,
        "per_lead": per_lead,
    }
