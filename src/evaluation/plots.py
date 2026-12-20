"""Publication-grade Matplotlib evaluation figures for CardioAI."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _ensure_parent(save_path: str | Path) -> Path:
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_roc_curves(metrics: Dict[str, Any], title: str, save_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    roc_data = metrics.get("roc_curves", {})
    per_class = metrics.get("per_class", {})
    for cls, curve in roc_data.items():
        auc = per_class.get(cls, {}).get("auroc", None)
        label = f"{cls} (AUC = {auc:.3f})" if auc is not None else cls
        ax.plot(curve["fpr"], curve["tpr"], linewidth=2.0, label=label)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.5, label="Chance")
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"{title} — Macro AUROC {metrics['macro_auroc']:.4f}")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(_ensure_parent(save_path), dpi=150)
    plt.close(fig)


def plot_pr_curves(metrics: Dict[str, Any], title: str, save_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    pr_data = metrics.get("pr_curves", {})
    per_class = metrics.get("per_class", {})
    for cls, curve in pr_data.items():
        ap = per_class.get(cls, {}).get("auprc", None)
        label = f"{cls} (AP = {ap:.3f})" if ap is not None else cls
        ax.plot(curve["recall"], curve["precision"], linewidth=2.0, label=label)
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title(f"{title} — Macro AUPRC {metrics['macro_auprc']:.4f}")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    fig.savefig(_ensure_parent(save_path), dpi=150)
    plt.close(fig)


def plot_reliability_diagram(calib: Dict[str, Any], title: str, save_path: str | Path) -> None:
    bins = [b for b in calib["reliability_bins"] if b["count"] > 0]
    confs = [b["mean_conf"] for b in bins]
    accs = [b["accuracy"] for b in bins]
    counts = [b["count"] for b in bins]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 6.5), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Perfect calibration")
    ax1.plot(confs, accs, "o-", color="#0284c7", linewidth=2.0, label="Model reliability")
    ax1.set_ylabel("Empirical Positive Fraction")
    ax1.set_title(f"{title}\nECE = {calib['ece']:.4f} | Brier = {calib['brier_score']:.4f}")
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left")

    widths = [b["bin_hi"] - b["bin_lo"] for b in bins]
    centers = [0.5 * (b["bin_lo"] + b["bin_hi"]) for b in bins]
    ax2.bar(centers, counts, width=widths, alpha=0.65, color="#334155", edgecolor="white")
    ax2.set_xlabel("Predicted Probability")
    ax2.set_ylabel("Count")
    ax2.grid(True, alpha=0.2)
    plt.tight_layout()
    fig.savefig(_ensure_parent(save_path), dpi=150)
    plt.close(fig)


def plot_confusion_matrices(metrics: Dict[str, Any], title: str, save_path: str | Path) -> None:
    per_class = metrics["per_class"]
    names = list(per_class.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.1))
    if len(names) == 1:
        axes = [axes]
    for ax, cls in zip(axes, names):
        cm = per_class[cls]["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(mat, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(mat[r, c]), ha="center", va="center",
                        color="white" if mat[r, c] > mat.max() * 0.5 else "black", fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8)
        ax.set_yticklabels(["True 0", "True 1"], fontsize=8)
        ax.set_title(f"{cls}\n(thr={per_class[cls]['threshold']:.2f})", fontsize=9, fontweight="bold")
    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(_ensure_parent(save_path), dpi=150)
    plt.close(fig)


def plot_model_comparison(results: Dict[str, Dict[str, Any]], save_path: str | Path) -> None:
    names = list(results.keys())
    aurocs = [results[n]["test"]["macro_auroc"] for n in names]
    auprcs = [results[n]["test"]["macro_auprc"] for n in names]
    f1s = [results[n]["test"]["macro_f1"] for n in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(9, 1.5 * len(names)), 5.2))
    ax.bar(x - w, aurocs, width=w, label="Macro AUROC", color="#0284c7")
    ax.bar(x, auprcs, width=w, label="Macro AUPRC", color="#0d9488")
    ax.bar(x + w, f1s, width=w, label="Macro F1 (val-tuned thr)", color="#f59e0b")

    for xi, v in zip(x - w, aurocs):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("CardioAI Held-Out Test Fold (Fold 10) Benchmark Comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(_ensure_parent(save_path), dpi=150)
    plt.close(fig)


def plot_training_curves(histories: List[Dict[str, Any]], save_path: str | Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for h in histories:
        ep = [r["epoch"] for r in h["history"]]
        ax1.plot(ep, [r["val_loss"] for r in h["history"]], label=h["model_name"], linewidth=1.8)
        ax2.plot(ep, [r["val_macro_auroc"] for r in h["history"]], label=h["model_name"], linewidth=1.8)
    ax1.set_title("Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.25)
    ax2.set_title("Validation Macro AUROC (Fold 9)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro AUROC")
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    fig.savefig(_ensure_parent(save_path), dpi=150)
    plt.close(fig)
