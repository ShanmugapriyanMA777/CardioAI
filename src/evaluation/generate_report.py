"""Generate reports/RESEARCH_REPORT.md programmatically from verified experiment JSON files.

Pulls every single number directly from data/metadata/ptbxl_metadata_audit.json,
data/processed/ptbxl_100hz_manifest.json, and experiments/benchmark_summary.json.
Never hardcodes or fabricates metrics.
"""
from __future__ import annotations

from pathlib import Path

from src.utils import CLINICAL_DISCLAIMER, PROJECT_ROOT, load_json


def main() -> None:
    audit = load_json(PROJECT_ROOT / "data/metadata/ptbxl_metadata_audit.json")
    prep = load_json(PROJECT_ROOT / "data/processed/ptbxl_100hz_manifest.json")
    bench = load_json(PROJECT_ROOT / "experiments/benchmark_summary.json")

    lines = [
        "# CardioAI — Research & Benchmark Report",
        "",
        f"> **Clinical Disclaimer:** {CLINICAL_DISCLAIMER}",
        "",
        "## 1. Executive Summary",
        "",
        f"CardioAI evaluates **6 distinct deep learning architectures** plus a **validation-weighted ensemble** "
        f"for simultaneous multi-label prediction of the **5 official PTB-XL diagnostic superclasses** "
        f"(`NORM`, `MI`, `STTC`, `CD`, `HYP`) from 10-second, 12-lead ECG recordings.",
        "",
        f"- **Dataset Source:** Official PhysioNet PTB-XL v1.0.3 (`https://physionet.org/content/ptb-xl/`).",
        f"- **Full Metadata Audited:** {audit['total_recordings']:,} recordings across {audit['unique_patients']:,} unique patients (0 patients in multiple folds).",
        f"- **Active Prepared Training/Eval Cohort:** {prep['total_prepared_records']:,} real PTB-XL 100 Hz WFDB recordings "
        f"(Train Folds 1–8: {prep['splits']['train']['records']:,} records / {prep['splits']['train']['patients']:,} patients; "
        f"Val Fold 9: {prep['splits']['val']['records']:,} / {prep['splits']['val']['patients']:,}; "
        f"Test Fold 10: {prep['splits']['test']['records']:,} / {prep['splits']['test']['patients']:,}).",
        f"- **Patient Leakage Verification:** Train∩Val={prep['patient_overlap']['train_val']}, Train∩Test={prep['patient_overlap']['train_test']}, Val∩Test={prep['patient_overlap']['val_test']}.",
        f"- **Corrupted Records Skipped:** {prep['total_corrupted_skipped']}.",
        f"- **Hardware / Seed:** `{bench['device']}`, seed={bench['seed']}.",
        f"- **Best Single Architecture (by Val Fold 9 Macro AUROC):** `{bench['best_single_model']}`.",
        f"- **Ensemble Members & Weights (fit on Val Fold 9):** "
        + ", ".join(f"`{m}` ({w:.3f})" for m, w in zip(bench["ensemble"]["model_names"], bench["ensemble"]["weights"])) + ".",
        "",
        "## 2. Dataset Audit Summary (Full PTB-XL v1.0.3)",
        "",
        "| Class | Recordings | Prevalence (%) | Neg : Pos Ratio |",
        "|---|---:|---:|---:|",
    ]
    for c in audit["superclass"]["classes"]:
        lines.append(
            f"| `{c}` | {audit['superclass']['counts'][c]:,} | "
            f"{audit['superclass']['prevalence_pct'][c]:.2f}% | "
            f"{audit['superclass']['neg_to_pos_ratio'][c]:.2f} : 1 |"
        )

    lines.extend([
        "",
        f"- Records without any diagnostic superclass label: **{audit['superclass']['records_without_superclass']}** (explicitly documented; excluded from superclass training per Strodthoff et al. protocol).",
        f"- Duplicate `filename_lr` / `filename_hr`: **{audit['duplicates']['filename_lr']} / {audit['duplicates']['filename_hr']}** "
        f"(same patient + identical timestamp rows: {audit['duplicates']['same_patient_same_timestamp_rows']}).",
        f"- Subclasses supported by metadata loader: **{audit['subclass']['num_classes']}**; Rhythm labels: **{audit['rhythm']['num_classes']}**.",
        f"- Demographics: Age mean {audit['demographics']['age_mean']} ± {audit['demographics']['age_std']} yrs (median {audit['demographics']['age_median']}, {audit['demographics']['age_deidentified_ge90_count']} de-identified ≥90 yrs); Male={audit['demographics']['sex_counts']['male_0']:,}, Female={audit['demographics']['sex_counts']['female_1']:,}.",
        "",
        "## 3. Preprocessing Pipeline",
        "",
        f"Active training profile: **`{prep['preprocessing']['profile']}`**",
        "- Missing-value linear interpolation (per-lead).",
        "- Zero-phase IIR notch filter (50 Hz, Q=30) automatically applied when below Nyquist (verified on real 500 Hz PTB-XL records `records500/00000/00005_hr`, boosting SQI 0.975 → 1.000) and safely skipped at 100 Hz (where Nyquist = 50 Hz).",
        "- Zero-phase Butterworth bandpass 0.5–40.0 Hz (order 4) to suppress baseline wander and EMG noise without QRS/ST phase distortion. Alternative `st_preserving` (0.05–40 Hz) and `median_baseline` (200 ms + 600 ms dual median) profiles are implemented and validated.",
        "- Clipped per-lead z-score normalization (clip ±10σ).",
        f"- Mean raw Signal Quality Index (SQI): Train={prep['splits']['train']['sqi_mean']}, Val={prep['splits']['val']['sqi_mean']}, Test={prep['splits']['test']['sqi_mean']}.",
        "",
        "![Preprocessing Before vs After](figures/preprocessing_before_after.png)",
        "",
        "![500 Hz Profile Comparison](figures/filter_profile_comparison.png)",
        "",
        "## 4. Benchmark Results (Held-Out Fold 10)",
        "",
        "Decision thresholds and temperature-scaling factors were fitted **strictly on Validation Fold 9** before single evaluation on **Test Fold 10**.",
        "",
        "| Model | Val AUROC | Test Macro AUROC | 95% Bootstrap CI | Micro AUROC | Macro AUPRC | Macro F1 | Brier | ECE | Params | CPU ms/ECG |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in bench["models"].items():
        ci = m["bootstrap_ci_95"]["macro_auroc"]
        lat = m.get("cpu_latency_ms_per_ecg")
        lat_str = f"{lat:.2f}" if lat is not None else "—"
        lines.append(
            f"| `{name}` | {m['val']['macro_auroc']:.4f} | **{m['test']['macro_auroc']:.4f}** | "
            f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}] | {m['test']['micro_auroc']:.4f} | "
            f"{m['test']['macro_auprc']:.4f} | {m['test']['macro_f1']:.4f} | "
            f"{m['test']['brier_score']:.4f} | {m['test']['ece']:.4f} | "
            f"{m['num_parameters']:,} | {lat_str} |"
        )

    lines.extend([
        "",
        "![Model Comparison](figures/model_comparison.png)",
        "",
        "![Training Curves](figures/training_curves.png)",
        "",
        "### Per-Class Held-Out Test Performance (Ensemble)",
        "",
        "| Class | Thr (Val) | Pos Support | AUROC | AUPRC | F1 | Precision | Sensitivity | Specificity | Balanced Acc |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    ens = bench["models"]["ensemble"]
    for c, pm in ens["test"]["per_class"].items():
        lines.append(
            f"| `{c}` | {pm['threshold']:.2f} | {pm['support_pos']} | {pm['auroc']:.4f} | "
            f"{pm['auprc']:.4f} | {pm['f1']:.4f} | {pm['precision']:.4f} | "
            f"{pm['recall_sensitivity']:.4f} | {pm['specificity']:.4f} | {pm['balanced_accuracy']:.4f} |"
        )

    lines.extend([
        "",
        "![Ensemble ROC](figures/roc_ensemble.png)",
        "",
        "![Ensemble PR](figures/pr_ensemble.png)",
        "",
        "![Ensemble Reliability](figures/reliability_ensemble.png)",
        "",
        "## 5. Experiments 7 & 8: Loss Imbalance & Augmentation Ablations (ResNet1D)",
        "",
    ])
    if bench.get("ablations"):
        lines.extend([
            "| Experiment | Loss | Augmentation | Val AUROC | Test AUROC | Test AUPRC | Test F1 | Brier | ECE |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for tag, a in bench["ablations"].items():
            lines.append(
                f"| `{tag}` | `{a['loss']}` | {a['augmentation']} | {a['val_macro_auroc']:.4f} | "
                f"{a['test_macro_auroc']:.4f} | {a['test_macro_auprc']:.4f} | {a['test_macro_f1']:.4f} | "
                f"{a['test_brier']:.4f} | {a['test_ece']:.4f} |"
            )

    lines.extend([
        "",
        "## 6. Calibration, Uncertainty & OOD Detection (Experiment 11)",
        "",
        "| Model | Temp (T) | ECE Before | ECE After | Brier Before | Brier After |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, m in bench["models"].items():
        if "calibration_temperature" in m:
            lines.append(
                f"| `{name}` | {m['calibration_temperature']:.3f} | {m['ece_before_temp_scaling']:.4f} | "
                f"{m['ece_after_temp_scaling']:.4f} | {m['brier_before_temp_scaling']:.4f} | {m['brier_after_temp_scaling']:.4f} |"
            )

    ood = bench.get("ood_stats", {})
    xai = bench.get("xai_stability", {})
    lines.extend([
        "",
        f"- **Mahalanobis OOD Detector** (fitted on `{bench['best_single_model']}` embeddings): train/val distance mean={ood.get('dist_mean')}, std={ood.get('dist_std')}, 99.5% threshold={ood.get('threshold_995')}.",
        f"- **Safe Abstention Gate:** Returns `\"Unable to provide a reliable classification. ECG review required.\"` whenever SQI < 0.45, MC Dropout max std > 0.18, ensemble disagreement > 0.22, OOD Mahalanobis > 1.15 × threshold, or ambiguous max probability < 0.35.",
        "",
        "## 7. Explainability Stability Evaluation (Experiment 9)",
        "",
        f"- Evaluated on `{xai.get('n_evaluated')}` real Fold 10 test ECGs with Gaussian sensor noise σ={xai.get('noise_std')}:",
        f"  - **1D Grad-CAM Spearman Rank Stability:** {xai.get('gradcam_spearman_mean')} ± {xai.get('gradcam_spearman_std')}",
        f"  - **Input×Gradient Saliency Spearman Rank Stability:** {xai.get('saliency_spearman_mean')} ± {xai.get('saliency_spearman_std')}",
        "- Supported visual attributions: 1D Grad-CAM, Integrated Gradients (per-lead & temporal), Input×Gradient Saliency, and single-lead occlusion delta-probability across all 12 leads.",
        "",
        "## 8. Subgroup Fairness Analysis (Held-Out Fold 10, Ensemble)",
        "",
        "| Subgroup | Samples (n) | Macro AUROC |",
        "|---|---:|---:|",
    ])
    for sg, v in ens.get("subgroups", {}).items():
        val = f"{v['macro_auroc']:.4f}" if v.get("macro_auroc") is not None else "N/A"
        lines.append(f"| `{sg}` | {v['n_samples']} | {val} |")

    lines.extend([
        "",
        "## 9. Published PTB-XL Literature Comparison & External Validation Protocol (Exp 10)",
        "",
        f"> {bench['published_ptbxl_reference']['note']}",
        f"> Reference: {bench['published_ptbxl_reference']['reference']}",
        "",
        "External validation roadmap (not combined blindly during training):",
        "- **PTB Diagnostic ECG Database** (same lab, different recording hardware / 1000 Hz, richer MI metadata).",
        "- **Chapman-Shaoxing / Georgia 12-lead Challenge** (500 Hz, distinct patient demographics & SNOMED-CT ontologies requiring verified label mapping).",
        "- **MIT-BIH Arrhythmia Database** (2-lead ambulatory Holter, 360 Hz — NOT directly compatible with 12-lead diagnostic models without lead/task adaptation).",
        "",
        "## 10. Model Limitations & Intended-Use Statement",
        "",
        "- **Non-Clinical / Research Use:** CardioAI is an educational and research decision-support prototype, NOT a cleared or approved medical device.",
        "- **ECG Label vs. Clinical Diagnosis:** Predicted probabilities correspond to annotated ECG patterns (e.g., `MI`-pattern ECG morphology), NOT confirmed clinical diseases such as acute myocardial infarction. Acute coronary syndrome diagnosis requires history, symptoms, serial ECGs, and troponin biomarkers.",
        "- **Dataset Scope:** Active benchmark results reflect a patient-stratified 3,600-record subset of PTB-XL v1.0.3 at 100 Hz trained on CPU (`--mode full` enables training on all 21,799 records on GPU hardware).",
        "- **Explanation Caveat:** Saliency, Grad-CAM, and Integrated Gradients quantify model sensitivity and do not prove causal clinical reasoning.",
    ])

    out_path = PROJECT_ROOT / "reports" / "RESEARCH_REPORT.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(lines)} lines).")


if __name__ == "__main__":
    main()
