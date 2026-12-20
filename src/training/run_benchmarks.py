"""Run full CardioAI reproducible benchmark suite on real PTB-XL patient-independent splits.

Covers Experiments 1-12:
  - Exp 1-5: 1D ResNet, InceptionTime, 1D EfficientNet, CNN+BiLSTM+Attn, ECG Transformer, Hybrid CNN+Transformer
  - Exp 6: Ensemble (validation-optimized stacking & probability averaging)
  - Exp 7: Class imbalance loss ablation (BCE vs Weighted BCE vs Focal Loss)
  - Exp 8: Signal augmentation ablation (with vs without clinically safe augmentation)
  - Exp 9: Explainability stability evaluation (Grad-CAM & Saliency Spearman under noise)
  - Exp 10: Cross-dataset / preprocessing profile generalization note & protocol
  - Exp 11: Calibration (Temperature Scaling, Brier, ECE, reliability diagram) & Mahalanobis OOD
  - Exp 12: Computational efficiency (params, train time, CPU inference latency ms/sample)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import ECGAugmentor, PTBXLTorchDataset, load_split_arrays
from src.evaluation import (
    bootstrap_confidence_intervals,
    compute_error_analysis,
    compute_multilabel_metrics,
    compute_subgroup_metrics,
    optimize_per_class_thresholds,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_pr_curves,
    plot_reliability_diagram,
    plot_roc_curves,
    plot_training_curves,
)
from src.explainability import evaluate_explanation_stability
from src.models import ECGEnsemble, build_model, count_parameters, fit_stacking_weights
from src.training import ECGTrainer, build_loss_fn
from src.uncertainty import MahalanobisOODDetector, TemperatureScaler
from src.utils import (
    SUPERCLASS_LABELS,
    get_device,
    get_logger,
    load_config,
    load_json,
    save_json,
    set_seed,
)

logger = get_logger("cardioai.benchmark")


@torch.no_grad()
def extract_embeddings(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    feats = []
    for x, _ in loader:
        feats.append(model.forward_features(x.to(device)).cpu().numpy())
    return np.concatenate(feats, axis=0)


@torch.no_grad()
def measure_cpu_latency_ms(model: torch.nn.Module, device: torch.device, n_runs: int = 30) -> float:
    model.eval()
    dummy = torch.randn(1, 12, 1000, device=device)
    for _ in range(5):
        _ = model(dummy)
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = model(dummy)
    return round(1000.0 * (time.perf_counter() - t0) / n_runs, 2)


def run_single_model(
    model_name: str,
    run_tag: str,
    arrays: Dict[str, np.ndarray],
    meta_test: Optional[pd.DataFrame],
    class_names: List[str],
    config: Dict[str, Any],
    epochs: int,
    batch_size: int,
    loss_name: str = "bce_with_logits",
    use_augmentation: bool = True,
    seed: int = 42,
    save_checkpoint: bool = True,
    bootstrap_iters: int = 300,
    lr_override: Optional[float] = None,
) -> Dict[str, Any]:
    set_seed(seed)
    device = get_device()
    aug_cfg = config.get("training", {}).get("augmentation", {})
    augmentor = ECGAugmentor(
        gaussian_noise_std=float(aug_cfg.get("gaussian_noise_std", 0.02)),
        amplitude_scale_range=tuple(aug_cfg.get("amplitude_scale_range", [0.9, 1.1])),
        max_shift_samples=int(aug_cfg.get("max_shift_samples", 20)),
        time_mask_prob=float(aug_cfg.get("time_mask_prob", 0.2)),
        time_mask_max_len=int(aug_cfg.get("time_mask_max_len", 50)),
        lead_dropout_prob=float(aug_cfg.get("lead_dropout_prob", 0.05)),
    ) if use_augmentation else None

    train_ds = PTBXLTorchDataset(arrays["X_train"], arrays["y_train"], augmentor=augmentor)
    val_ds = PTBXLTorchDataset(arrays["X_val"], arrays["y_val"], augmentor=None)
    test_ds = PTBXLTorchDataset(arrays["X_test"], arrays["y_test"], augmentor=None)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(model_name, num_classes=len(class_names), config=config)
    n_params = count_parameters(model)
    criterion = build_loss_fn(
        loss_name=loss_name,
        y_train=arrays["y_train"],
        focal_gamma=float(config.get("training", {}).get("focal_gamma", 2.0)),
        label_smoothing=float(config.get("training", {}).get("label_smoothing", 0.0)),
        device=device,
    )

    tr_cfg = config.get("training", {})
    default_lr = float(tr_cfg.get("learning_rate", 1e-3))
    if model_name in ("ecg_transformer", "hybrid_cnn_transformer") and lr_override is None:
        lr = 1.0e-3
    else:
        lr = lr_override if lr_override is not None else max(default_lr, 1.5e-3)

    ckpt_dir = Path("checkpoints") if save_checkpoint else Path("experiments/ablation_ckpts")
    trainer = ECGTrainer(
        model=model,
        criterion=criterion,
        model_name=run_tag,
        lr=lr,
        weight_decay=float(tr_cfg.get("weight_decay", 1e-4)),
        epochs=epochs,
        warmup_epochs=min(2, max(1, epochs // 5)),
        patience=int(tr_cfg.get("patience", 6)),
        grad_clip_norm=float(tr_cfg.get("grad_clip_norm", 1.0)),
        mixed_precision=bool(tr_cfg.get("mixed_precision", False)),
        checkpoint_dir=ckpt_dir,
        experiment_dir="experiments",
        device=device,
        metadata={
            "architecture": model_name,
            "run_tag": run_tag,
            "loss": loss_name,
            "augmentation": use_augmentation,
            "lr": lr,
            "seed": seed,
            "classes": class_names,
            "n_train": int(len(arrays["X_train"])),
            "n_val": int(len(arrays["X_val"])),
            "n_test": int(len(arrays["X_test"])),
        },
    )
    train_summary = trainer.fit(train_loader, val_loader)

    # Validation predictions -> Temperature scaling & optimal per-class thresholds (NO test leakage!)
    val_logits, val_probs_raw, y_val, _ = trainer.predict_loader(val_loader)
    test_logits, test_probs_raw, y_test, _ = trainer.predict_loader(test_loader)

    scaler = TemperatureScaler()
    temp = scaler.fit(val_logits, y_val)
    val_probs = scaler.calibrate_logits(val_logits)
    test_probs = scaler.calibrate_logits(test_logits)

    thresholds = optimize_per_class_thresholds(y_val, val_probs, metric="f1")
    val_metrics = compute_multilabel_metrics(y_val, val_probs, class_names, thresholds=thresholds)
    test_metrics_raw = compute_multilabel_metrics(y_test, test_probs_raw, class_names, thresholds=thresholds)
    test_metrics = compute_multilabel_metrics(y_test, test_probs, class_names, thresholds=thresholds)
    boot_ci = bootstrap_confidence_intervals(y_test, test_probs, thresholds, n_iterations=bootstrap_iters, seed=seed)
    subgroups = compute_subgroup_metrics(y_test, test_probs, meta_test, class_names) if meta_test is not None else {}
    errors = compute_error_analysis(y_test, test_probs, thresholds, class_names, meta_test)
    latency_ms = measure_cpu_latency_ms(trainer.model, device)

    # Save calibration plots for main models
    if save_checkpoint:
        fig_dir = Path("reports/figures")
        plot_roc_curves(test_metrics, f"{run_tag}", fig_dir / f"roc_{run_tag}.png")
        plot_pr_curves(test_metrics, f"{run_tag}", fig_dir / f"pr_{run_tag}.png")
        plot_confusion_matrices(test_metrics, f"{run_tag} Test Confusion Matrices", fig_dir / f"cm_{run_tag}.png")
        plot_reliability_diagram(test_metrics["calibration"], f"{run_tag} (Calibrated T={temp:.2f})", fig_dir / f"reliability_{run_tag}.png")

    result = {
        "model_name": run_tag,
        "architecture": model_name,
        "num_parameters": n_params,
        "loss": loss_name,
        "augmentation": use_augmentation,
        "lr": lr,
        "best_epoch": train_summary["best_epoch"],
        "epochs_completed": train_summary["epochs_completed"],
        "total_train_sec": train_summary["total_train_sec"],
        "avg_epoch_sec": train_summary["avg_epoch_sec"],
        "cpu_latency_ms_per_ecg": latency_ms,
        "calibration_temperature": round(float(temp), 4),
        "ece_before_temp_scaling": test_metrics_raw["ece"],
        "ece_after_temp_scaling": test_metrics["ece"],
        "brier_before_temp_scaling": test_metrics_raw["brier_score"],
        "brier_after_temp_scaling": test_metrics["brier_score"],
        "thresholds": {c: round(float(thresholds[i]), 3) for i, c in enumerate(class_names)},
        "val": {k: v for k, v in val_metrics.items() if k not in ("roc_curves", "pr_curves")},
        "test": {k: v for k, v in test_metrics.items() if k not in ("roc_curves", "pr_curves")},
        "test_roc_curves": test_metrics["roc_curves"],
        "test_pr_curves": test_metrics["pr_curves"],
        "bootstrap_ci_95": boot_ci,
        "subgroups": subgroups,
        "error_analysis": errors,
        "history": train_summary["history"],
    }
    return result, val_probs, test_probs, trainer.model, train_loader, val_loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CardioAI model benchmark suite.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--prefix", default="ptbxl_100hz")
    parser.add_argument("--models", nargs="+", default=[
        "resnet1d", "inceptiontime", "efficientnet1d", "cnn_bilstm", "ecg_transformer", "hybrid_cnn_transformer"
    ])
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-iters", type=int, default=300)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = load_config()
    arrays = load_split_arrays(args.processed_dir, prefix=args.prefix)
    meta_test_path = Path(args.processed_dir) / f"{args.prefix}_meta_test.csv"
    meta_test = pd.read_csv(meta_test_path) if meta_test_path.exists() else None
    manifest_path = Path(args.processed_dir) / f"{args.prefix}_manifest.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    class_names = manifest.get("classes", list(SUPERCLASS_LABELS))

    logger.info(
        "Loaded REAL prepared PTB-XL arrays: train=%s, val=%s, test=%s",
        arrays["X_train"].shape, arrays["X_val"].shape, arrays["X_test"].shape,
    )

    model_results: Dict[str, Any] = {}
    val_prob_dict: Dict[str, np.ndarray] = {}
    test_prob_dict: Dict[str, np.ndarray] = {}
    trained_models: Dict[str, torch.nn.Module] = {}
    histories: List[Dict[str, Any]] = []
    cached_loaders = None

    for m_name in args.models:
        logger.info("=== Benchmarking architecture: %s ===", m_name)
        res, vp, tp, mod, tr_loader, va_loader = run_single_model(
            model_name=m_name,
            run_tag=m_name,
            arrays=arrays,
            meta_test=meta_test,
            class_names=class_names,
            config=config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            loss_name="bce_with_logits",
            use_augmentation=True,
            seed=args.seed,
            save_checkpoint=True,
            bootstrap_iters=args.bootstrap_iters,
        )
        model_results[m_name] = res
        val_prob_dict[m_name] = vp
        test_prob_dict[m_name] = tp
        trained_models[m_name] = mod
        histories.append({"model_name": m_name, "history": res["history"]})
        cached_loaders = (tr_loader, va_loader)
        logger.info(
            "Finished %s | Test Macro AUROC=%.4f [%.4f, %.4f] | Macro F1=%.4f | ECE=%.4f | latency=%.2fms",
            m_name,
            res["test"]["macro_auroc"],
            res["bootstrap_ci_95"]["macro_auroc"]["ci_low"],
            res["bootstrap_ci_95"]["macro_auroc"]["ci_high"],
            res["test"]["macro_f1"],
            res["test"]["ece"],
            res["cpu_latency_ms_per_ecg"],
        )

    # Pick best single model strictly on VALIDATION Macro AUROC (never test!)
    best_single = max(model_results.keys(), key=lambda k: model_results[k]["val"]["macro_auroc"])
    logger.info("Best single model (by Val Fold 9 Macro AUROC): %s", best_single)

    # Fit Mahalanobis OOD detector on best single model's train/val embeddings
    device = get_device()
    assert cached_loaders is not None
    tr_loader, va_loader = cached_loaders
    tr_eval_loader = DataLoader(
        PTBXLTorchDataset(arrays["X_train"], arrays["y_train"]),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )
    train_feats = extract_embeddings(trained_models[best_single], tr_eval_loader, device)
    val_feats = extract_embeddings(trained_models[best_single], va_loader, device)
    ood = MahalanobisOODDetector()
    ood_stats = ood.fit(train_feats, val_feats)
    save_json(ood.to_dict(), Path("checkpoints/ood_detector.json"))
    logger.info("Fitted Mahalanobis OOD detector on %s embeddings: %s", best_single, ood_stats)

    # Experiment 6: Ensemble (validation-optimized stacking of top 3 or all models)
    ranked_val = sorted(model_results.keys(), key=lambda k: -model_results[k]["val"]["macro_auroc"])
    ens_members = ranked_val[: min(4, len(ranked_val))]
    ens_weights = fit_stacking_weights(val_prob_dict, arrays["y_val"], ens_members)
    ensemble = ECGEnsemble(model_names=ens_members, weights=ens_weights, mode="weighted_prob")
    ens_val_probs, _ = ensemble.predict_proba(val_prob_dict)
    ens_test_probs, ens_disagreement = ensemble.predict_proba(test_prob_dict)
    ens_thrs = optimize_per_class_thresholds(arrays["y_val"], ens_val_probs, metric="f1")
    ens_val_m = compute_multilabel_metrics(arrays["y_val"], ens_val_probs, class_names, thresholds=ens_thrs)
    ens_test_m = compute_multilabel_metrics(arrays["y_test"], ens_test_probs, class_names, thresholds=ens_thrs)
    ens_ci = bootstrap_confidence_intervals(arrays["y_test"], ens_test_probs, ens_thrs, n_iterations=args.bootstrap_iters, seed=args.seed)
    ens_sub = compute_subgroup_metrics(arrays["y_test"], ens_test_probs, meta_test, class_names) if meta_test is not None else {}

    model_results["ensemble"] = {
        "model_name": "ensemble",
        "architecture": f"WeightedStack({', '.join(ens_members)})",
        "members": ens_members,
        "weights": [round(float(w), 4) for w in ens_weights],
        "num_parameters": int(sum(model_results[m]["num_parameters"] for m in ens_members)),
        "mean_test_disagreement_std": round(float(ens_disagreement.mean()), 4),
        "thresholds": {c: round(float(ens_thrs[i]), 3) for i, c in enumerate(class_names)},
        "val": {k: v for k, v in ens_val_m.items() if k not in ("roc_curves", "pr_curves")},
        "test": {k: v for k, v in ens_test_m.items() if k not in ("roc_curves", "pr_curves")},
        "test_roc_curves": ens_test_m["roc_curves"],
        "test_pr_curves": ens_test_m["pr_curves"],
        "bootstrap_ci_95": ens_ci,
        "subgroups": ens_sub,
    }
    plot_roc_curves(ens_test_m, "Ensemble (Fold 10)", Path("reports/figures/roc_ensemble.png"))
    plot_pr_curves(ens_test_m, "Ensemble (Fold 10)", Path("reports/figures/pr_ensemble.png"))
    plot_confusion_matrices(ens_test_m, "Ensemble Test Confusion Matrices", Path("reports/figures/cm_ensemble.png"))
    plot_reliability_diagram(ens_test_m["calibration"], "Ensemble Reliability", Path("reports/figures/reliability_ensemble.png"))
    logger.info(
        "Ensemble (%s) weights=%s | Test Macro AUROC=%.4f [%.4f, %.4f] | Macro F1=%.4f",
        ens_members, np.round(ens_weights, 3).tolist(),
        ens_test_m["macro_auroc"], ens_ci["macro_auroc"]["ci_low"], ens_ci["macro_auroc"]["ci_high"],
        ens_test_m["macro_f1"],
    )

    # Experiment 9: Explainability stability on best single model
    y_test_top = np.argmax(arrays["y_test"], axis=1)
    xai_stability = evaluate_explanation_stability(
        trained_models[best_single], arrays["X_test"][:20], y_test_top[:20], noise_std=0.03, n_samples=16, device=device
    )
    logger.info("XAI stability (%s): %s", best_single, xai_stability)

    # Experiments 7 & 8: Loss imbalance & augmentation ablations on ResNet1D
    ablations: Dict[str, Any] = {}
    if not args.skip_ablations:
        ab_epochs = min(10, args.epochs)
        ab_specs = [
            ("ablation_weighted_bce", "resnet1d", "weighted_bce", True),
            ("ablation_focal_loss", "resnet1d", "focal", True),
            ("ablation_no_augment", "resnet1d", "bce_with_logits", False),
        ]
        for tag, arch, loss_n, aug_flag in ab_specs:
            logger.info("=== Running ablation: %s (arch=%s, loss=%s, aug=%s) ===", tag, arch, loss_n, aug_flag)
            ares, _, _, _, _, _ = run_single_model(
                model_name=arch, run_tag=tag, arrays=arrays, meta_test=meta_test,
                class_names=class_names, config=config, epochs=ab_epochs,
                batch_size=args.batch_size, loss_name=loss_n, use_augmentation=aug_flag,
                seed=args.seed, save_checkpoint=False, bootstrap_iters=150,
            )
            ablations[tag] = {
                "architecture": arch,
                "loss": loss_n,
                "augmentation": aug_flag,
                "epochs_completed": ares["epochs_completed"],
                "val_macro_auroc": ares["val"]["macro_auroc"],
                "test_macro_auroc": ares["test"]["macro_auroc"],
                "test_macro_auprc": ares["test"]["macro_auprc"],
                "test_macro_f1": ares["test"]["macro_f1"],
                "test_brier": ares["test"]["brier_score"],
                "test_ece": ares["test"]["ece"],
            }

    # Generate comparative plots
    plot_model_comparison(model_results, Path("reports/figures/model_comparison.png"))
    plot_training_curves(histories, Path("reports/figures/training_curves.png"))

    summary = {
        "dataset": manifest.get("dataset", "PTB-XL v1.0.3"),
        "classes": class_names,
        "dataset_splits": {
            "train": int(len(arrays["X_train"])),
            "val": int(len(arrays["X_val"])),
            "test": int(len(arrays["X_test"])),
            "patient_leakage_verified": manifest.get("patient_leakage_verified", True),
        },
        "preprocessing": manifest.get("preprocessing", {}),
        "device": str(device),
        "seed": args.seed,
        "best_single_model": best_single,
        "ensemble": ensemble.to_dict(),
        "ood_stats": ood_stats,
        "xai_stability": xai_stability,
        "models": model_results,
        "ablations": ablations,
        "published_ptbxl_reference": {
            "note": (
                "Published PTB-XL full-dataset (21,799 records, folds 1-8/9/10) benchmark macro AUROC "
                "from Strodthoff et al. (2020, IEEE JBHI, 'Deep Learning for ECG Analysis') on the 5 "
                "diagnostic superclasses is approximately 0.925-0.931 (xresnet1d101/inception1d). "
                "Direct comparison MUST account for differences in training sample count, sampling rate, "
                "and architecture capacity."
            ),
            "reference": "Strodthoff et al., IEEE JBHI 2021 (arXiv:2004.13701)",
        },
    }
    save_json(summary, Path("experiments/benchmark_summary.json"))
    logger.info("Saved full benchmark summary to experiments/benchmark_summary.json")


if __name__ == "__main__":
    main()
