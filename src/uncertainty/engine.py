"""Calibration, MC Dropout, Ensemble Disagreement, OOD Detection & Abstention Engine."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar

ABSTENTION_MESSAGE = "Unable to provide a reliable classification. ECG review required."


class TemperatureScaler:
    """Post-hoc temperature scaling fitted strictly on validation logits (minimizing NLL)."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(temperature)

    def fit(self, val_logits: np.ndarray, y_val: np.ndarray) -> float:
        def nll(t: float) -> float:
            scaled = np.clip(val_logits / t, -40.0, 40.0)
            probs = 1.0 / (1.0 + np.exp(-scaled))
            probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
            return float(-np.mean(y_val * np.log(probs) + (1.0 - y_val) * np.log(1.0 - probs)))

        res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
        self.temperature = float(res.x)
        return self.temperature

    def calibrate_logits(self, logits: np.ndarray) -> np.ndarray:
        scaled = np.clip(logits / max(self.temperature, 1e-3), -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)


class MahalanobisOODDetector:
    """Diagonal/shrunk covariance Mahalanobis OOD detector in penultimate feature space."""

    def __init__(self, shrinkage: float = 0.05) -> None:
        self.shrinkage = shrinkage
        self.mean: Optional[np.ndarray] = None
        self.prec: Optional[np.ndarray] = None
        self.threshold_99: float = 10.0
        self.dist_mean: float = 0.0
        self.dist_std: float = 1.0

    def fit(self, train_features: np.ndarray, val_features: Optional[np.ndarray] = None) -> Dict[str, float]:
        f = np.asarray(train_features, dtype=np.float64)
        self.mean = f.mean(axis=0)
        centered = f - self.mean
        cov = np.cov(centered, rowvar=False)
        diag = np.diag(np.diag(cov))
        reg_cov = (1.0 - self.shrinkage) * cov + self.shrinkage * diag + 1e-4 * np.eye(cov.shape[0])
        self.prec = np.linalg.inv(reg_cov)

        ref = np.asarray(val_features, dtype=np.float64) if val_features is not None else f
        dists = self.score(ref)
        self.dist_mean = float(np.mean(dists))
        self.dist_std = float(np.std(dists)) + 1e-6
        self.threshold_99 = float(np.quantile(dists, 0.995))
        return {
            "dist_mean": round(self.dist_mean, 3),
            "dist_std": round(self.dist_std, 3),
            "threshold_995": round(self.threshold_99, 3),
        }

    def score(self, features: np.ndarray) -> np.ndarray:
        if self.mean is None or self.prec is None:
            raise RuntimeError("MahalanobisOODDetector is not fitted.")
        f = np.asarray(features, dtype=np.float64)
        if f.ndim == 1:
            f = f[None, :]
        d = f - self.mean[None, :]
        md2 = np.einsum("ij,jk,ik->i", d, self.prec, d)
        return np.sqrt(np.maximum(md2, 0.0)).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.tolist() if self.mean is not None else None,
            "prec": self.prec.tolist() if self.prec is not None else None,
            "threshold_995": self.threshold_99,
            "dist_mean": self.dist_mean,
            "dist_std": self.dist_std,
            "shrinkage": self.shrinkage,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MahalanobisOODDetector":
        det = cls(shrinkage=float(data.get("shrinkage", 0.05)))
        if data.get("mean") is not None:
            det.mean = np.asarray(data["mean"], dtype=np.float64)
        if data.get("prec") is not None:
            det.prec = np.asarray(data["prec"], dtype=np.float64)
        det.threshold_99 = float(data.get("threshold_995", 10.0))
        det.dist_mean = float(data.get("dist_mean", 0.0))
        det.dist_std = float(data.get("dist_std", 1.0))
        return det


def _enable_dropout_only(model: nn.Module) -> None:
    """Switch Dropout layers to train mode while keeping BatchNorm in eval mode."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
            m.train()


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    x: np.ndarray,
    n_samples: int = 15,
    temperature: float = 1.0,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run Monte Carlo Dropout stochastic forward passes.

    Returns:
        (mean_probs, epistemic_std) each of shape (B, C) or (C,) if single input.
    """
    dev = device or next(model.parameters()).device
    arr = np.asarray(x, dtype=np.float32)
    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]
    xt = torch.from_numpy(arr.copy()).to(dev)

    _enable_dropout_only(model)
    samples = []
    for _ in range(max(1, n_samples)):
        logits = model(xt) / max(temperature, 1e-3)
        samples.append(torch.sigmoid(logits).cpu().numpy())
    model.eval()

    stack = np.stack(samples, axis=0)  # (S, B, C)
    mean_p = stack.mean(axis=0)
    std_p = stack.std(axis=0)
    if single:
        return mean_p[0].astype(np.float32), std_p[0].astype(np.float32)
    return mean_p.astype(np.float32), std_p.astype(np.float32)


class UncertaintyEngine:
    """Decision gate combining signal quality, MC dropout, ensemble disagreement, and OOD."""

    def __init__(
        self,
        min_signal_quality: float = 0.45,
        max_epistemic_std: float = 0.18,
        max_ensemble_disagreement: float = 0.22,
        ood_detector: Optional[MahalanobisOODDetector] = None,
    ) -> None:
        self.min_signal_quality = min_signal_quality
        self.max_epistemic_std = max_epistemic_std
        self.max_ensemble_disagreement = max_ensemble_disagreement
        self.ood_detector = ood_detector

    def assess(
        self,
        probs: np.ndarray,
        signal_quality_score: float,
        mc_std: Optional[np.ndarray] = None,
        ensemble_std: Optional[np.ndarray] = None,
        features: Optional[np.ndarray] = None,
        thresholds: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        reasons: List[str] = []

        if signal_quality_score < self.min_signal_quality:
            reasons.append(f"Poor signal quality (SQI {signal_quality_score:.2f} < {self.min_signal_quality:.2f}).")

        max_mc = float(np.max(mc_std)) if mc_std is not None else 0.0
        mean_mc = float(np.mean(mc_std)) if mc_std is not None else 0.0
        if mc_std is not None and max_mc > self.max_epistemic_std:
            reasons.append(f"High MC Dropout epistemic uncertainty (max std {max_mc:.3f}).")

        max_ens = float(np.max(ensemble_std)) if ensemble_std is not None else 0.0
        if ensemble_std is not None and max_ens > self.max_ensemble_disagreement:
            reasons.append(f"High inter-model ensemble disagreement (max std {max_ens:.3f}).")

        ood_score = None
        is_ood = False
        if self.ood_detector is not None and features is not None:
            ood_score = float(self.ood_detector.score(features)[0])
            if ood_score > self.ood_detector.threshold_99 * 1.15:
                is_ood = True
                reasons.append(
                    f"Potential out-of-distribution ECG embedding (Mahalanobis {ood_score:.2f} > "
                    f"{self.ood_detector.threshold_99 * 1.15:.2f})."
                )

        # Predictive entropy across multi-label outputs (binary entropy mean)
        p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
        bin_ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
        mean_entropy = float(np.mean(bin_ent))

        abstain = len(reasons) > 0
        # Check if no label is confidently separated from threshold boundary
        max_prob = float(np.max(probs))
        if not abstain and max_prob < 0.35:
            abstain = True
            reasons.append(f"Low maximum diagnostic probability ({max_prob:.2f}); ambiguous waveform pattern.")

        if abstain:
            reliability = "LOW"
            message = ABSTENTION_MESSAGE
        elif max_mc > 0.10 or max_ens > 0.14 or signal_quality_score < 0.65:
            reliability = "MODERATE"
            message = "Prediction available with moderate uncertainty. Clinical correlation recommended."
        else:
            reliability = "HIGH"
            message = "Model prediction meets signal quality and calibration checks. Physician review still required."

        return {
            "abstain": abstain,
            "reliability_level": reliability,
            "message": message,
            "reasons": reasons,
            "mean_binary_entropy": round(mean_entropy, 4),
            "max_mc_dropout_std": round(max_mc, 4) if mc_std is not None else None,
            "mean_mc_dropout_std": round(mean_mc, 4) if mc_std is not None else None,
            "max_ensemble_disagreement": round(max_ens, 4) if ensemble_std is not None else None,
            "ood_mahalanobis_distance": round(ood_score, 3) if ood_score is not None else None,
            "ood_threshold": round(self.ood_detector.threshold_99 * 1.15, 3) if self.ood_detector is not None else None,
            "is_ood": is_ood,
            "signal_quality_score": round(float(signal_quality_score), 3),
        }
