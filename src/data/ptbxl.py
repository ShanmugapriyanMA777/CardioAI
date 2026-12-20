"""PTB-XL metadata auditing, multi-label hierarchy mapping, and patient-level splitting."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import wfdb

from src.utils import SUPERCLASS_LABELS, get_logger, save_json

logger = get_logger("cardioai.data")


def load_ptbxl_metadata(raw_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load official PTB-XL database metadata and SCP-ECG statement ontology."""
    raw = Path(raw_dir)
    db_path = raw / "ptbxl_database.csv"
    scp_path = raw / "scp_statements.csv"
    if not db_path.exists() or not scp_path.exists():
        raise FileNotFoundError(f"PTB-XL metadata not found in {raw}")

    df = pd.read_csv(db_path, index_col="ecg_id")
    df["scp_codes_dict"] = df["scp_codes"].apply(ast.literal_eval)

    scp_df = pd.read_csv(scp_path, index_col=0)
    return df, scp_df


def build_label_matrix(
    df: pd.DataFrame,
    scp_df: pd.DataFrame,
    task: str = "superclass",
    min_likelihood: float = 0.0,
) -> Tuple[np.ndarray, List[str], pd.Series]:
    """Build multi-hot label matrix (N, C) for the requested PTB-XL label granularity.

    Tasks:
      - 'superclass': 5 diagnostic superclasses [NORM, MI, STTC, CD, HYP]
      - 'subclass': diagnostic subclasses (23 classes)
      - 'diagnostic': all diagnostic SCP codes (44 classes)
      - 'rhythm': rhythm SCP codes (12 classes)
      - 'form': form SCP codes (19 classes)
      - 'all': all SCP statements present in metadata
    """
    diag_scp = scp_df[scp_df["diagnostic"] == 1]

    if task == "superclass":
        classes = list(SUPERCLASS_LABELS)
        code_to_targets: Dict[str, List[str]] = {}
        for code, row in diag_scp.iterrows():
            sc = row.get("diagnostic_class")
            if pd.notna(sc) and sc in classes:
                code_to_targets[str(code)] = [str(sc)]
    elif task == "subclass":
        classes = sorted([str(c) for c in diag_scp["diagnostic_subclass"].dropna().unique()])
        code_to_targets = {
            str(code): [str(row["diagnostic_subclass"])]
            for code, row in diag_scp.iterrows()
            if pd.notna(row.get("diagnostic_subclass"))
        }
    elif task == "diagnostic":
        classes = sorted([str(c) for c in diag_scp.index])
        code_to_targets = {c: [c] for c in classes}
    elif task == "rhythm":
        r_scp = scp_df[scp_df["rhythm"] == 1]
        classes = sorted([str(c) for c in r_scp.index])
        code_to_targets = {c: [c] for c in classes}
    elif task == "form":
        f_scp = scp_df[scp_df["form"] == 1]
        classes = sorted([str(c) for c in f_scp.index])
        code_to_targets = {c: [c] for c in classes}
    elif task == "all":
        classes = sorted([str(c) for c in scp_df.index])
        code_to_targets = {c: [c] for c in classes}
    else:
        raise ValueError(f"Unsupported label task: {task}")

    cls_idx = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(df), len(classes)), dtype=np.float32)

    for row_i, codes_dict in enumerate(df["scp_codes_dict"].values):
        for code, likelihood in codes_dict.items():
            if float(likelihood) < min_likelihood:
                continue
            if code in code_to_targets:
                for tgt in code_to_targets[code]:
                    y[row_i, cls_idx[tgt]] = 1.0

    has_label = pd.Series(y.sum(axis=1) > 0, index=df.index, name=f"has_{task}")
    return y, classes, has_label


def audit_metadata(df: pd.DataFrame, scp_df: pd.DataFrame, save_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Perform comprehensive dataset quality, missing-value, duplicate, and label-frequency audit."""
    n_records = int(len(df))
    n_patients = int(df["patient_id"].nunique())
    n_folds = int(df["strat_fold"].nunique())

    # Check patient overlap across official strat_folds
    patient_fold_counts = df.groupby("patient_id")["strat_fold"].nunique()
    patients_in_multi_folds = int((patient_fold_counts > 1).sum())

    # Missing value analysis
    missing = {
        col: {"count": int(df[col].isna().sum()), "pct": round(100.0 * float(df[col].isna().mean()), 2)}
        for col in df.columns
        if col != "scp_codes_dict" and df[col].isna().sum() > 0
    }

    # Potential duplicate recording checks
    dup_filenames_lr = int(df["filename_lr"].duplicated().sum())
    dup_filenames_hr = int(df["filename_hr"].duplicated().sum())
    dup_patient_date = int(df.duplicated(subset=["patient_id", "recording_date"], keep=False).sum())

    # Artifact / quality annotation counts present in official metadata
    quality_cols = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "extra_beats", "pacemaker"]
    quality_flags = {
        col: int(df[col].notna().sum()) for col in quality_cols if col in df.columns
    }

    # Sex and age summary (note PTB-XL encodes age=300 for >=90 years old for de-identification)
    age_clean = df["age"].where(df["age"] < 120)
    age_ge90 = int((df["age"] >= 120).sum())
    sex_counts = {
        "male_0": int((df["sex"] == 0).sum()),
        "female_1": int((df["sex"] == 1).sum()),
    }

    # Superclass distribution & co-occurrence
    y_super, super_classes, has_super = build_label_matrix(df, scp_df, task="superclass")
    super_counts = {c: int(y_super[:, i].sum()) for i, c in enumerate(super_classes)}
    super_prev_pct = {c: round(100.0 * float(y_super[:, i].mean()), 2) for i, c in enumerate(super_classes)}
    multi_label_dist = pd.Series(y_super.sum(axis=1).astype(int)).value_counts().sort_index().to_dict()
    co_occurrence = (y_super.T @ y_super).astype(int).tolist()

    # Subclass distribution
    y_sub, sub_classes, has_sub = build_label_matrix(df, scp_df, task="subclass")
    sub_counts = {c: int(y_sub[:, i].sum()) for i, c in enumerate(sub_classes)}

    # Fold distribution
    fold_stats = {}
    for fold in sorted(df["strat_fold"].unique()):
        mask = (df["strat_fold"] == fold).values
        fold_stats[str(int(fold))] = {
            "records": int(mask.sum()),
            "patients": int(df.loc[mask, "patient_id"].nunique()),
            "superclass_counts": {c: int(y_super[mask, i].sum()) for i, c in enumerate(super_classes)},
        }

    # Verify official split integrity (1-8 train, 9 val, 10 test)
    train_pts = set(df.loc[df["strat_fold"].isin(range(1, 9)), "patient_id"])
    val_pts = set(df.loc[df["strat_fold"] == 9, "patient_id"])
    test_pts = set(df.loc[df["strat_fold"] == 10, "patient_id"])

    # Rhythm stats
    y_rhy, rhy_classes, has_rhy = build_label_matrix(df, scp_df, task="rhythm")
    rhy_counts = {c: int(y_rhy[:, i].sum()) for i, c in enumerate(rhy_classes)}

    # Imbalance ratios (pos vs neg)
    imbalance = {}
    for i, c in enumerate(super_classes):
        pos = int(y_super[:, i].sum())
        neg = n_records - pos
        imbalance[c] = round(neg / max(pos, 1), 2)

    audit: Dict[str, Any] = {
        "dataset": "PTB-XL",
        "version": "1.0.3",
        "total_recordings": n_records,
        "unique_patients": n_patients,
        "num_strat_folds": n_folds,
        "patients_in_multiple_folds": patients_in_multi_folds,
        "patient_overlap": {
            "train_val": len(train_pts & val_pts),
            "train_test": len(train_pts & test_pts),
            "val_test": len(val_pts & test_pts),
        },
        "duplicates": {
            "filename_lr": dup_filenames_lr,
            "filename_hr": dup_filenames_hr,
            "same_patient_same_timestamp_rows": dup_patient_date,
        },
        "demographics": {
            "age_valid_count": int(age_clean.notna().sum()),
            "age_mean": round(float(age_clean.mean()), 2),
            "age_std": round(float(age_clean.std()), 2),
            "age_median": round(float(age_clean.median()), 1),
            "age_min": round(float(age_clean.min()), 1),
            "age_max": round(float(age_clean.max()), 1),
            "age_deidentified_ge90_count": age_ge90,
            "sex_counts": sex_counts,
        },
        "missing_values": missing,
        "quality_annotations": quality_flags,
        "superclass": {
            "classes": super_classes,
            "records_with_superclass": int(has_super.sum()),
            "records_without_superclass": int((~has_super).sum()),
            "counts": super_counts,
            "prevalence_pct": super_prev_pct,
            "neg_to_pos_ratio": imbalance,
            "num_labels_per_record": {str(k): int(v) for k, v in multi_label_dist.items()},
            "co_occurrence_matrix": co_occurrence,
        },
        "subclass": {
            "num_classes": len(sub_classes),
            "records_with_subclass": int(has_sub.sum()),
            "counts": dict(sorted(sub_counts.items(), key=lambda kv: -kv[1])),
        },
        "rhythm": {
            "num_classes": len(rhy_classes),
            "records_with_rhythm": int(has_rhy.sum()),
            "counts": dict(sorted(rhy_counts.items(), key=lambda kv: -kv[1])),
        },
        "official_folds": fold_stats,
        "scp_statement_count": int(len(scp_df)),
        "diagnostic_scp_count": int((scp_df["diagnostic"] == 1).sum()),
        "rhythm_scp_count": int((scp_df["rhythm"] == 1).sum()),
        "form_scp_count": int((scp_df["form"] == 1).sum()),
    }

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        save_json(audit, out / "ptbxl_metadata_audit.json")
        logger.info("Saved PTB-XL metadata audit to %s", out / "ptbxl_metadata_audit.json")
    return audit


def create_patient_splits(
    df: pd.DataFrame,
    scp_df: pd.DataFrame,
    splits_dir: str | Path,
    task: str = "superclass",
    train_folds: List[int] = list(range(1, 9)),
    val_folds: List[int] = [9],
    test_folds: List[int] = [10],
    drop_unlabeled: bool = True,
) -> Dict[str, Any]:
    """Generate and persist official patient-stratified train/val/test split manifests."""
    out = Path(splits_dir)
    out.mkdir(parents=True, exist_ok=True)

    y, classes, has_label = build_label_matrix(df, scp_df, task=task)
    work_df = df.copy()
    for i, c in enumerate(classes):
        work_df[f"label_{c}"] = y[:, i].astype(np.int8)

    if drop_unlabeled:
        n_before = len(work_df)
        work_df = work_df[has_label.values].copy()
        n_dropped = n_before - len(work_df)
    else:
        n_dropped = 0

    train_df = work_df[work_df["strat_fold"].isin(train_folds)]
    val_df = work_df[work_df["strat_fold"].isin(val_folds)]
    test_df = work_df[work_df["strat_fold"].isin(test_folds)]

    # Strict assertion: ZERO patient leakage across splits!
    t_pts = set(train_df["patient_id"])
    v_pts = set(val_df["patient_id"])
    s_pts = set(test_df["patient_id"])
    assert len(t_pts & v_pts) == 0, "Patient leakage detected between train and val!"
    assert len(t_pts & s_pts) == 0, "Patient leakage detected between train and test!"
    assert len(v_pts & s_pts) == 0, "Patient leakage detected between val and test!"

    cols = ["patient_id", "age", "sex", "strat_fold", "filename_lr", "filename_hr"] + [f"label_{c}" for c in classes]
    train_df[cols].to_csv(out / f"{task}_train.csv")
    val_df[cols].to_csv(out / f"{task}_val.csv")
    test_df[cols].to_csv(out / f"{task}_test.csv")

    manifest = {
        "task": task,
        "classes": classes,
        "train_folds": train_folds,
        "val_folds": val_folds,
        "test_folds": test_folds,
        "drop_unlabeled": drop_unlabeled,
        "dropped_unlabeled_records": n_dropped,
        "counts": {
            "train": {"records": int(len(train_df)), "patients": len(t_pts)},
            "val": {"records": int(len(val_df)), "patients": len(v_pts)},
            "test": {"records": int(len(test_df)), "patients": len(s_pts)},
        },
        "patient_leakage_verified": True,
    }
    save_json(manifest, out / f"{task}_manifest.json")
    return manifest


def load_wfdb_record(raw_dir: str | Path, filename_rel: str) -> Tuple[np.ndarray, float]:
    """Load a single WFDB ECG record and return ((12, T) float32 array in mV, fs)."""
    rec_path = str(Path(raw_dir) / filename_rel)
    sig, meta = wfdb.rdsamp(rec_path)
    # WFDB returns (T, C); transpose to canonical (C, T)
    return sig.T.astype(np.float32), float(meta["fs"])
