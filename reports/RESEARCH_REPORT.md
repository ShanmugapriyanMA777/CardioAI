# CardioAI — Research & Benchmark Report

> **Clinical Disclaimer:** RESEARCH & DECISION-SUPPORT USE ONLY. CardioAI predicts probabilistic ECG diagnostic label categories from 10-second 12-lead ECG signals. It does NOT confirm clinical diseases, does NOT diagnose an acute heart attack (myocardial infarction) on its own, and is NOT a replacement for a licensed physician or cardiologist. Clinical decisions require history, symptoms, serial ECGs, and cardiac biomarkers.

## 1. Executive Summary

CardioAI evaluates **6 distinct deep learning architectures** plus a **validation-weighted ensemble** for simultaneous multi-label prediction of the **5 official PTB-XL diagnostic superclasses** (`NORM`, `MI`, `STTC`, `CD`, `HYP`) from 10-second, 12-lead ECG recordings.

- **Dataset Source:** Official PhysioNet PTB-XL v1.0.3 (`https://physionet.org/content/ptb-xl/`).
- **Full Metadata Audited:** 21,799 recordings across 18,869 unique patients (0 patients in multiple folds).
- **Active Prepared Training/Eval Cohort:** 3,600 real PTB-XL 100 Hz WFDB recordings (Train Folds 1–8: 2,400 records / 2,094 patients; Val Fold 9: 600 / 540; Test Fold 10: 600 / 515).
- **Patient Leakage Verification:** Train∩Val=0, Train∩Test=0, Val∩Test=0.
- **Corrupted Records Skipped:** 0.
- **Hardware / Seed:** `cpu`, seed=42.
- **Best Single Architecture (by Val Fold 9 Macro AUROC):** `hybrid_cnn_transformer`.
- **Ensemble Members & Weights (fit on Val Fold 9):** `hybrid_cnn_transformer` (0.339), `efficientnet1d` (0.298), `resnet1d` (0.362), `inceptiontime` (0.000).

## 2. Dataset Audit Summary (Full PTB-XL v1.0.3)

| Class | Recordings | Prevalence (%) | Neg : Pos Ratio |
|---|---:|---:|---:|
| `NORM` | 9,514 | 43.64% | 1.29 : 1 |
| `MI` | 5,469 | 25.09% | 2.99 : 1 |
| `STTC` | 5,235 | 24.01% | 3.16 : 1 |
| `CD` | 4,898 | 22.47% | 3.45 : 1 |
| `HYP` | 2,649 | 12.15% | 7.23 : 1 |

- Records without any diagnostic superclass label: **411** (explicitly documented; excluded from superclass training per Strodthoff et al. protocol).
- Duplicate `filename_lr` / `filename_hr`: **0 / 0** (same patient + identical timestamp rows: 2).
- Subclasses supported by metadata loader: **23**; Rhythm labels: **12**.
- Demographics: Age mean 59.54 ± 16.76 yrs (median 61.0, 293 de-identified ≥90 yrs); Male=11,354, Female=10,445.

## 3. Preprocessing Pipeline

Active training profile: **`diagnostic_standard`**
- Missing-value linear interpolation (per-lead).
- Zero-phase IIR notch filter (50 Hz, Q=30) automatically applied when below Nyquist (verified on real 500 Hz PTB-XL records `records500/00000/00005_hr`, boosting SQI 0.975 → 1.000) and safely skipped at 100 Hz (where Nyquist = 50 Hz).
- Zero-phase Butterworth bandpass 0.5–40.0 Hz (order 4) to suppress baseline wander and EMG noise without QRS/ST phase distortion. Alternative `st_preserving` (0.05–40 Hz) and `median_baseline` (200 ms + 600 ms dual median) profiles are implemented and validated.
- Clipped per-lead z-score normalization (clip ±10σ).
- Mean raw Signal Quality Index (SQI): Train=0.966, Val=0.959, Test=0.953.

![Preprocessing Before vs After](figures/preprocessing_before_after.png)

![500 Hz Profile Comparison](figures/filter_profile_comparison.png)

## 4. Benchmark Results (Held-Out Fold 10)

Decision thresholds and temperature-scaling factors were fitted **strictly on Validation Fold 9** before single evaluation on **Test Fold 10**.

| Model | Val AUROC | Test Macro AUROC | 95% Bootstrap CI | Micro AUROC | Macro AUPRC | Macro F1 | Brier | ECE | Params | CPU ms/ECG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `resnet1d` | 0.8804 | **0.8840** | [0.868, 0.903] | 0.9153 | 0.7332 | 0.6728 | 0.0909 | 0.0175 | 1,025,733 | 12.53 |
| `inceptiontime` | 0.8761 | **0.8826** | [0.865, 0.900] | 0.9122 | 0.7258 | 0.6584 | 0.0946 | 0.0228 | 94,661 | 79.95 |
| `efficientnet1d` | 0.8822 | **0.8966** | [0.882, 0.914] | 0.9221 | 0.7461 | 0.6933 | 0.0878 | 0.0179 | 556,137 | 18.37 |
| `cnn_bilstm` | 0.8753 | **0.8861** | [0.868, 0.902] | 0.9137 | 0.7374 | 0.6641 | 0.0935 | 0.0227 | 225,526 | 6.81 |
| `ecg_transformer` | 0.8656 | **0.8594** | [0.841, 0.877] | 0.8879 | 0.6751 | 0.6376 | 0.1089 | 0.0212 | 248,261 | 3.87 |
| `hybrid_cnn_transformer` | 0.8857 | **0.8910** | [0.874, 0.909] | 0.9213 | 0.7466 | 0.6823 | 0.0898 | 0.0296 | 258,438 | 8.12 |
| `ensemble` | 0.8905 | **0.8997** | [0.883, 0.916] | 0.9273 | 0.7616 | 0.6917 | 0.0851 | 0.0284 | 1,934,969 | — |

![Model Comparison](figures/model_comparison.png)

![Training Curves](figures/training_curves.png)

### Per-Class Held-Out Test Performance (Ensemble)

| Class | Thr (Val) | Pos Support | AUROC | AUPRC | F1 | Precision | Sensitivity | Specificity | Balanced Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NORM` | 0.52 | 273 | 0.9462 | 0.9299 | 0.8765 | 0.8344 | 0.9231 | 0.8471 | 0.8851 |
| `MI` | 0.52 | 139 | 0.9185 | 0.8090 | 0.6724 | 0.8387 | 0.5612 | 0.9675 | 0.7643 |
| `STTC` | 0.48 | 142 | 0.9382 | 0.8399 | 0.7692 | 0.8015 | 0.7394 | 0.9432 | 0.8413 |
| `CD` | 0.49 | 141 | 0.9162 | 0.8472 | 0.7364 | 0.8120 | 0.6738 | 0.9521 | 0.8129 |
| `HYP` | 0.40 | 64 | 0.7796 | 0.3820 | 0.4040 | 0.5714 | 0.3125 | 0.9720 | 0.6423 |

![Ensemble ROC](figures/roc_ensemble.png)

![Ensemble PR](figures/pr_ensemble.png)

![Ensemble Reliability](figures/reliability_ensemble.png)

## 5. Experiments 7 & 8: Loss Imbalance & Augmentation Ablations (ResNet1D)

| Experiment | Loss | Augmentation | Val AUROC | Test AUROC | Test AUPRC | Test F1 | Brier | ECE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ablation_weighted_bce` | `weighted_bce` | True | 0.8733 | 0.8868 | 0.7288 | 0.6631 | 0.1279 | 0.1356 |
| `ablation_focal_loss` | `focal` | True | 0.8778 | 0.8886 | 0.7420 | 0.6724 | 0.1175 | 0.1190 |
| `ablation_no_augment` | `bce_with_logits` | False | 0.8744 | 0.8842 | 0.7226 | 0.6559 | 0.0938 | 0.0273 |

## 6. Calibration, Uncertainty & OOD Detection (Experiment 11)

| Model | Temp (T) | ECE Before | ECE After | Brier Before | Brier After |
|---|---:|---:|---:|---:|---:|
| `resnet1d` | 1.113 | 0.0188 | 0.0175 | 0.0907 | 0.0909 |
| `inceptiontime` | 1.134 | 0.0198 | 0.0228 | 0.0944 | 0.0946 |
| `efficientnet1d` | 1.283 | 0.0271 | 0.0179 | 0.0882 | 0.0878 |
| `cnn_bilstm` | 1.132 | 0.0243 | 0.0227 | 0.0938 | 0.0935 |
| `ecg_transformer` | 1.098 | 0.0261 | 0.0212 | 0.1095 | 0.1089 |
| `hybrid_cnn_transformer` | 1.087 | 0.0247 | 0.0296 | 0.0898 | 0.0898 |

- **Mahalanobis OOD Detector** (fitted on `hybrid_cnn_transformer` embeddings): train/val distance mean=4.942, std=1.421, 99.5% threshold=9.601.
- **Safe Abstention Gate:** Returns `"Unable to provide a reliable classification. ECG review required."` whenever SQI < 0.45, MC Dropout max std > 0.18, ensemble disagreement > 0.22, OOD Mahalanobis > 1.15 × threshold, or ambiguous max probability < 0.35.

## 7. Explainability Stability Evaluation (Experiment 9)

- Evaluated on `16` real Fold 10 test ECGs with Gaussian sensor noise σ=0.03:
  - **1D Grad-CAM Spearman Rank Stability:** 0.9955 ± 0.0069
  - **Input×Gradient Saliency Spearman Rank Stability:** 0.9979 ± 0.001
- Supported visual attributions: 1D Grad-CAM, Integrated Gradients (per-lead & temporal), Input×Gradient Saliency, and single-lead occlusion delta-probability across all 12 leads.

## 8. Subgroup Fairness Analysis (Held-Out Fold 10, Ensemble)

| Subgroup | Samples (n) | Macro AUROC |
|---|---:|---:|
| `sex_male` | 307 | 0.9116 |
| `sex_female` | 293 | 0.8882 |
| `age_lt_50` | 149 | 0.8880 |
| `age_50_to_69` | 232 | 0.8934 |
| `age_ge_70` | 219 | 0.8722 |

## 9. Published PTB-XL Literature Comparison & External Validation Protocol (Exp 10)

> Published PTB-XL full-dataset (21,799 records, folds 1-8/9/10) benchmark macro AUROC from Strodthoff et al. (2020, IEEE JBHI, 'Deep Learning for ECG Analysis') on the 5 diagnostic superclasses is approximately 0.925-0.931 (xresnet1d101/inception1d). Direct comparison MUST account for differences in training sample count, sampling rate, and architecture capacity.
> Reference: Strodthoff et al., IEEE JBHI 2021 (arXiv:2004.13701)

External validation roadmap (not combined blindly during training):
- **PTB Diagnostic ECG Database** (same lab, different recording hardware / 1000 Hz, richer MI metadata).
- **Chapman-Shaoxing / Georgia 12-lead Challenge** (500 Hz, distinct patient demographics & SNOMED-CT ontologies requiring verified label mapping).
- **MIT-BIH Arrhythmia Database** (2-lead ambulatory Holter, 360 Hz — NOT directly compatible with 12-lead diagnostic models without lead/task adaptation).

## 10. Model Limitations & Intended-Use Statement

- **Non-Clinical / Research Use:** CardioAI is an educational and research decision-support prototype, NOT a cleared or approved medical device.
- **ECG Label vs. Clinical Diagnosis:** Predicted probabilities correspond to annotated ECG patterns (e.g., `MI`-pattern ECG morphology), NOT confirmed clinical diseases such as acute myocardial infarction. Acute coronary syndrome diagnosis requires history, symptoms, serial ECGs, and troponin biomarkers.
- **Dataset Scope:** Active benchmark results reflect a patient-stratified 3,600-record subset of PTB-XL v1.0.3 at 100 Hz trained on CPU (`--mode full` enables training on all 21,799 records on GPU hardware).
- **Explanation Caveat:** Saliency, Grad-CAM, and Integrated Gradients quantify model sensitivity and do not prove causal clinical reasoning.
