"""Model G: Multi-model Ensemble (probability averaging & validated stacking)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize


class ECGEnsemble:
    """Combines probability predictions from multiple trained ECG models."""

    def __init__(
        self,
        model_names: List[str],
        weights: Optional[np.ndarray] = None,
        mode: str = "weighted_prob",
    ) -> None:
        self.model_names = model_names
        self.mode = mode
        if weights is None:
            self.weights = np.ones(len(model_names), dtype=np.float64) / max(1, len(model_names))
        else:
            w = np.asarray(weights, dtype=np.float64)
            self.weights = w / (np.sum(w) + 1e-12)

    def predict_proba(self, prob_dict: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Combine predictions and return (ensemble_probs, disagreement_std).

        Each entry in prob_dict has shape (N, C) in [0, 1].
        """
        stack = np.stack([prob_dict[name] for name in self.model_names], axis=0)  # (M, N, C)
        disagreement = np.std(stack, axis=0)  # (N, C)

        if self.mode == "logit_avg":
            eps = 1e-6
            clipped = np.clip(stack, eps, 1.0 - eps)
            logits = np.log(clipped / (1.0 - clipped))
            w = self.weights[:, None, None]
            avg_logit = np.sum(logits * w, axis=0)
            probs = 1.0 / (1.0 + np.exp(-avg_logit))
        else:
            w = self.weights[:, None, None]
            probs = np.sum(stack * w, axis=0)
        return probs.astype(np.float32), disagreement.astype(np.float32)

    def to_dict(self) -> Dict:
        return {
            "model_names": self.model_names,
            "weights": [float(w) for w in self.weights],
            "mode": self.mode,
        }


def fit_stacking_weights(
    val_prob_dict: Dict[str, np.ndarray],
    y_val: np.ndarray,
    model_names: List[str],
) -> np.ndarray:
    """Learn non-negative simplex weights minimizing multi-label BCE on validation fold only."""
    stack = np.stack([np.clip(val_prob_dict[n], 1e-6, 1.0 - 1e-6) for n in model_names], axis=0)
    m = len(model_names)
    init = np.ones(m) / m

    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - np.max(raw_w))
        w /= np.sum(w)
        blend = np.sum(stack * w[:, None, None], axis=0)
        blend = np.clip(blend, 1e-6, 1.0 - 1e-6)
        bce = -np.mean(y_val * np.log(blend) + (1.0 - y_val) * np.log(1.0 - blend))
        return float(bce)

    res = minimize(loss_fn, np.zeros(m), method="BFGS")
    w_opt = np.exp(res.x - np.max(res.x))
    w_opt /= np.sum(w_opt)
    return w_opt
