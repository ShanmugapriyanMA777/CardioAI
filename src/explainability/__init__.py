"""Explainable AI module for 12-lead ECG deep learning models."""
from .xai import (
    compute_explanation_bundle,
    compute_gradcam_1d,
    compute_integrated_gradients,
    compute_lead_occlusion_importance,
    compute_saliency,
    evaluate_explanation_stability,
)

__all__ = [
    "compute_explanation_bundle",
    "compute_gradcam_1d",
    "compute_integrated_gradients",
    "compute_lead_occlusion_importance",
    "compute_saliency",
    "evaluate_explanation_stability",
]
