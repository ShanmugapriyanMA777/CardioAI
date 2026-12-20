"""Evaluation metrics, threshold optimization, bootstrap CIs, and calibration analysis."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def optimize_per_class_thresholds(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    metric: str = "f1",
    grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Tune per-class decision thresholds strictly on the validation fold."""
    if grid is None:
        grid = np.linspace(0.10, 0.90, 81)
    n_classes = y_val.shape[1]
    best_thrs = np.full(n_classes, 0.5, dtype=np.float32)

    for c in range(n_classes):
        yt = y_val[:, c]
        yp = probs_val[:, c]
        if len(np.unique(yt)) < 2:
            continue
        best_score = -1.0
        best_t = 0.5
        for t in grid:
            pred = (yp >= t).astype(int)
            if metric == "f1":
                sc = f1_score(yt, pred, zero_division=0)
            elif metric == "youden":
                tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
                sens = tp / max(tp + fn, 1)
                spec = tn / max(tn + fp, 1)
                sc = sens + spec - 1.0
            else:
                raise ValueError(f"Unsupported threshold metric: {metric}")
            if sc > best_score:
                best_score = sc
                best_t = float(t)
        best_thrs[c] = best_t
    return best_thrs


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute Brier score, Expected Calibration Error (ECE), and reliability bins."""
    yt_flat = y_true.reshape(-1)
    yp_flat = np.clip(y_prob.reshape(-1), 0.0, 1.0)
    brier_overall = float(np.mean((yp_flat - yt_flat) ** 2))

    per_class_brier = []
    for c in range(y_true.shape[1]):
        per_class_brier.append(float(brier_score_loss(y_true[:, c], np.clip(y_prob[:, c], 0.0, 1.0))))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n_total = len(yt_flat)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (yp_flat >= lo) & (yp_flat <= hi)
        else:
            mask = (yp_flat >= lo) & (yp_flat < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append({"bin_lo": round(float(lo), 3), "bin_hi": round(float(hi), 3), "count": 0, "mean_conf": None, "accuracy": None})
            continue
        conf = float(yp_flat[mask].mean())
        acc = float(yt_flat[mask].mean())
        ece += (cnt / n_total) * abs(acc - conf)
        bins.append({
            "bin_lo": round(float(lo), 3),
            "bin_hi": round(float(hi), 3),
            "count": cnt,
            "mean_conf": round(conf, 4),
            "accuracy": round(acc, 4),
        })

    return {
        "brier_score": round(brier_overall, 5),
        "per_class_brier": [round(b, 5) for b in per_class_brier],
        "ece": round(float(ece), 5),
        "n_bins": n_bins,
        "reliability_bins": bins,
    }


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
    thresholds: Optional[np.ndarray] = None,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute complete multi-label classification, confusion matrix, and calibration metrics."""
    n_classes = y_true.shape[1]
    if thresholds is None:
        thresholds = np.full(n_classes, 0.5, dtype=np.float32)
    y_pred = (y_prob >= thresholds[None, :]).astype(int)

    per_class: Dict[str, Dict[str, Any]] = {}
    aurocs, auprcs, f1s, precs, recs, specs, bal_accs = [], [], [], [], [], [], []
    roc_data: Dict[str, Dict[str, List[float]]] = {}
    pr_data: Dict[str, Dict[str, List[float]]] = {}

    for c, name in enumerate(class_names):
        yt = y_true[:, c].astype(int)
        yp = y_prob[:, c]
        yd = y_pred[:, c]
        support = int(yt.sum())

        if len(np.unique(yt)) == 2:
            auroc = float(roc_auc_score(yt, yp))
            auprc = float(average_precision_score(yt, yp))
            fpr, tpr, _ = roc_curve(yt, yp)
            prec_c, rec_c, _ = precision_recall_curve(yt, yp)
            # Downsample curve points for compact JSON storage
            roc_step = max(1, len(fpr) // 60)
            pr_step = max(1, len(prec_c) // 60)
            roc_data[name] = {
                "fpr": [round(float(x), 4) for x in fpr[::roc_step]] + [1.0],
                "tpr": [round(float(x), 4) for x in tpr[::roc_step]] + [1.0],
            }
            pr_data[name] = {
                "recall": [round(float(x), 4) for x in rec_c[::pr_step]],
                "precision": [round(float(x), 4) for x in prec_c[::pr_step]],
            }
        else:
            auroc = float("nan")
            auprc = float("nan")

        tn, fp, fn, tp = confusion_matrix(yt, yd, labels=[0, 1]).ravel()
        sens = float(tp / max(tp + fn, 1))
        spec = float(tn / max(tn + fp, 1))
        prec = float(precision_score(yt, yd, zero_division=0))
        rec = float(recall_score(yt, yd, zero_division=0))
        f1 = float(f1_score(yt, yd, zero_division=0))
        bacc = float(balanced_accuracy_score(yt, yd)) if len(np.unique(yt)) == 2 else float("nan")

        if np.isfinite(auroc):
            aurocs.append(auroc)
            auprcs.append(auprc)
        f1s.append(f1)
        precs.append(prec)
        recs.append(rec)
        specs.append(spec)
        if np.isfinite(bacc):
            bal_accs.append(bacc)

        per_class[name] = {
            "threshold": round(float(thresholds[c]), 3),
            "support_pos": support,
            "support_neg": int(len(yt) - support),
            "auroc": round(auroc, 4) if np.isfinite(auroc) else None,
            "auprc": round(auprc, 4) if np.isfinite(auprc) else None,
            "f1": round(f1, 4),
            "precision": round(prec, 4),
            "recall_sensitivity": round(rec, 4),
            "specificity": round(spec, 4),
            "balanced_accuracy": round(bacc, 4) if np.isfinite(bacc) else None,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    macro_auroc = float(np.mean(aurocs)) if aurocs else 0.0
    micro_auroc = float(roc_auc_score(y_true.reshape(-1), y_prob.reshape(-1))) if len(np.unique(y_true)) == 2 else 0.0
    macro_auprc = float(np.mean(auprcs)) if auprcs else 0.0
    micro_auprc = float(average_precision_score(y_true.reshape(-1), y_prob.reshape(-1))) if len(np.unique(y_true)) == 2 else 0.0
    macro_f1 = float(np.mean(f1s))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))

    calib = compute_calibration_metrics(y_true, y_prob, n_bins=n_bins)

    return {
        "n_samples": int(len(y_true)),
        "macro_auroc": round(macro_auroc, 4),
        "micro_auroc": round(micro_auroc, 4),
        "macro_auprc": round(macro_auprc, 4),
        "micro_auprc": round(micro_auprc, 4),
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall_sensitivity": round(float(np.mean(recs)), 4),
        "macro_specificity": round(float(np.mean(specs)), 4),
        "macro_balanced_accuracy": round(float(np.mean(bal_accs)), 4) if bal_accs else None,
        "brier_score": calib["brier_score"],
        "ece": calib["ece"],
        "calibration": calib,
        "per_class": per_class,
        "thresholds": {name: round(float(thresholds[i]), 3) for i, name in enumerate(class_names)},
        "roc_curves": roc_data,
        "pr_curves": pr_data,
    }


def bootstrap_confidence_intervals(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    n_iterations: int = 500,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute stratified-free nonparametric bootstrap CIs for test metrics."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = (y_prob >= thresholds[None, :]).astype(int)

    macro_aurocs, micro_aurocs, macro_f1s, macro_auprcs = [], [], [], []
    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        yd = y_pred[idx]

        # Skip degenerate draws missing a class
        if any(len(np.unique(yt[:, c])) < 2 for c in range(yt.shape[1])):
            continue
        macro_aurocs.append(float(np.mean([roc_auc_score(yt[:, c], yp[:, c]) for c in range(yt.shape[1])])))
        micro_aurocs.append(float(roc_auc_score(yt.reshape(-1), yp.reshape(-1))))
        macro_auprcs.append(float(np.mean([average_precision_score(yt[:, c], yp[:, c]) for c in range(yt.shape[1])])))
        macro_f1s.append(float(f1_score(yt, yd, average="macro", zero_division=0)))

    alpha = 0.5 * (1.0 - confidence)
    def ci(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 4),
            "ci_low": round(float(np.quantile(arr, alpha)), 4),
            "ci_high": round(float(np.quantile(arr, 1.0 - alpha)), 4),
            "std": round(float(arr.std()), 4),
        }

    return {
        "iterations_used": len(macro_aurocs),
        "confidence_level": confidence,
        "macro_auroc": ci(macro_aurocs),
        "micro_auroc": ci(micro_aurocs),
        "macro_auprc": ci(macro_auprcs),
        "macro_f1": ci(macro_f1s),
    }


def compute_subgroup_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    meta_df: pd.DataFrame,
    class_names: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Evaluate macro AUROC across sex and age subgroups when metadata supports it."""
    results: Dict[str, Dict[str, Any]] = {}
    if meta_df is None or len(meta_df) != len(y_true):
        return results

    def _sub_eval(mask: np.ndarray) -> Dict[str, Any]:
        n = int(mask.sum())
        if n < 20:
            return {"n_samples": n, "macro_auroc": None, "note": "insufficient_samples"}
        yt = y_true[mask]
        yp = y_prob[mask]
        scores = []
        for c in range(yt.shape[1]):
            if len(np.unique(yt[:, c])) == 2:
                scores.append(roc_auc_score(yt[:, c], yp[:, c]))
        return {
            "n_samples": n,
            "macro_auroc": round(float(np.mean(scores)), 4) if scores else None,
            "prevalence": {class_names[i]: round(float(yt[:, i].mean()), 3) for i in range(len(class_names))},
        }

    if "sex" in meta_df.columns:
        results["sex_male"] = _sub_eval((meta_df["sex"] == 0).values)
        results["sex_female"] = _sub_eval((meta_df["sex"] == 1).values)
    if "age" in meta_df.columns:
        age = meta_df["age"].values
        results["age_lt_50"] = _sub_eval((age < 50))
        results["age_50_to_69"] = _sub_eval((age >= 50) & (age < 70))
        results["age_ge_70"] = _sub_eval((age >= 70) & np.isfinite(age))
    return results


def compute_error_analysis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    class_names: List[str],
    meta_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Summarize false positives and false negatives per class including top confident errors."""
    y_pred = (y_prob >= thresholds[None, :]).astype(int)
    analysis: Dict[str, Any] = {}
    for c, name in enumerate(class_names):
        fp_idx = np.where((y_pred[:, c] == 1) & (y_true[:, c] == 0))[0]
        fn_idx = np.where((y_pred[:, c] == 0) & (y_true[:, c] == 1))[0]
        top_fp = fp_idx[np.argsort(-y_prob[fp_idx, c])[:5]]
        top_fn = fn_idx[np.argsort(y_prob[fn_idx, c])[:5]]

        def fmt(idxs: np.ndarray) -> List[Dict[str, Any]]:
            items = []
            for i in idxs:
                item = {"index": int(i), "prob": round(float(y_prob[i, c]), 4)}
                if meta_df is not None and i < len(meta_df):
                    item["ecg_id"] = int(meta_df.iloc[i]["ecg_id"])
                    item["raw_sqi"] = float(meta_df.iloc[i].get("raw_sqi", np.nan))
                items.append(item)
            return items

        analysis[name] = {
            "fp_count": int(len(fp_idx)),
            "fn_count": int(len(fn_idx)),
            "mean_prob_fp": round(float(y_prob[fp_idx, c].mean()), 4) if len(fp_idx) else None,
            "mean_prob_fn": round(float(y_prob[fn_idx, c].mean()), 4) if len(fn_idx) else None,
            "top_false_positives": fmt(top_fp),
            "top_false_negatives": fmt(top_fn),
        }
    return analysis
