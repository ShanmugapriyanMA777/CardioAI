"""Comprehensive multi-label classification, calibration, and subgroup evaluation."""
from .metrics import (
    bootstrap_confidence_intervals,
    compute_calibration_metrics,
    compute_error_analysis,
    compute_multilabel_metrics,
    compute_subgroup_metrics,
    optimize_per_class_thresholds,
)
from .plots import (
    plot_confusion_matrices,
    plot_model_comparison,
    plot_pr_curves,
    plot_reliability_diagram,
    plot_roc_curves,
    plot_training_curves,
)

__all__ = [
    "bootstrap_confidence_intervals",
    "compute_calibration_metrics",
    "compute_error_analysis",
    "compute_multilabel_metrics",
    "compute_subgroup_metrics",
    "optimize_per_class_thresholds",
    "plot_confusion_matrices",
    "plot_model_comparison",
    "plot_pr_curves",
    "plot_reliability_diagram",
    "plot_roc_curves",
    "plot_training_curves",
]
