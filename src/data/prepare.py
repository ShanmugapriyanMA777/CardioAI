"""Prepare downloaded real PTB-XL WFDB recordings into preprocessed NumPy arrays."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.ptbxl import build_label_matrix, load_ptbxl_metadata, load_wfdb_record
from src.preprocessing import ECGPreprocessor, plot_before_after
from src.utils import get_logger, save_json

logger = get_logger("cardioai.prepare")


def _load_and_preprocess_split(
    split_df: pd.DataFrame,
    y_split: np.ndarray,
    raw_dir: Path,
    preprocessor: ECGPreprocessor,
    split_name: str,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, List[Dict], Dict]:
    signals: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    meta_rows: List[Dict] = []
    corrupted: List[Dict] = []
    quality_scores: List[float] = []
    status_counts: Dict[str, int] = {}
    sample_raw_pair = None

    # Only iterate downloaded records (major speedup vs checking 17,000 missing files)
    for idx, (ecg_id, row) in enumerate(split_df.iterrows()):
        rel = str(row["filename_lr"])
        rec_dat = raw_dir / f"{rel}.dat"
        rec_hea = raw_dir / f"{rel}.hea"
        if not (rec_dat.exists() and rec_hea.exists()):
            continue
        try:
            raw_sig, fs = load_wfdb_record(raw_dir, rel)
            if not np.isfinite(raw_sig).any():
                raise ValueError("All non-finite signal values")
            from src.preprocessing import assess_signal_quality
            q = assess_signal_quality(raw_sig, fs=fs)
            proc_sig = preprocessor.transform(raw_sig, sampling_rate=fs, return_report=False)
            if not np.isfinite(proc_sig).all():
                raise ValueError("Non-finite output after preprocessing")

            if sample_raw_pair is None:
                sample_raw_pair = (int(ecg_id), raw_sig.copy(), proc_sig.copy(), fs)

            quality_scores.append(float(q["overall_score"]))
            st = q["status"]
            status_counts[st] = status_counts.get(st, 0) + 1

            signals.append(proc_sig)
            labels.append(y_split[idx])
            meta_rows.append({
                "ecg_id": int(ecg_id),
                "patient_id": float(row["patient_id"]),
                "age": float(row["age"]) if pd.notna(row["age"]) else np.nan,
                "sex": int(row["sex"]) if pd.notna(row["sex"]) else -1,
                "strat_fold": int(row["strat_fold"]),
                "filename_lr": rel,
                "filename_hr": str(row["filename_hr"]),
                "raw_sqi": q["overall_score"],
                "raw_status": st,
                "est_hr_bpm": q["heart_rate"]["estimated_hr_bpm"],
            })
            if len(signals) % 500 == 0:
                logger.info("[%s] preprocessed %d records...", split_name, len(signals))
        except Exception as exc:
            corrupted.append({"ecg_id": int(ecg_id), "filename": rel, "error": str(exc)})

    X = np.stack(signals, axis=0).astype(np.float32) if signals else np.empty((0, 12, preprocessor.target_length), dtype=np.float32)
    y = np.stack(labels, axis=0).astype(np.float32) if labels else np.empty((0, y_split.shape[1]), dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)

    summary = {
        "split": split_name,
        "records": int(len(X)),
        "patients": int(meta_df["patient_id"].nunique()) if len(meta_df) else 0,
        "corrupted_skipped": len(corrupted),
        "sqi_mean": round(float(np.mean(quality_scores)), 3) if quality_scores else None,
        "sqi_std": round(float(np.std(quality_scores)), 3) if quality_scores else None,
        "sqi_min": round(float(np.min(quality_scores)), 3) if quality_scores else None,
        "status_counts": status_counts,
        "sample_pair": sample_raw_pair,
    }
    return X, y, meta_df, corrupted, summary


def prepare_dataset(
    raw_dir: str | Path = "data/raw/ptb-xl",
    processed_dir: str | Path = "data/processed",
    splits_dir: str | Path = "data/splits",
    figures_dir: str | Path = "reports/figures",
    profile: str = "diagnostic_standard",
    task: str = "superclass",
    prefix: str = "ptbxl_100hz",
) -> Dict:
    raw = Path(raw_dir)
    proc = Path(processed_dir)
    proc.mkdir(parents=True, exist_ok=True)
    Path(figures_dir).mkdir(parents=True, exist_ok=True)

    df, scp_df = load_ptbxl_metadata(raw)
    y_all, classes, has_label = build_label_matrix(df, scp_df, task=task)
    df_labeled = df[has_label.values].copy()
    y_labeled = y_all[has_label.values]

    preprocessor = ECGPreprocessor.from_profile(profile=profile, target_sampling_rate=100, target_length=1000)

    split_defs = [
        ("train", df_labeled["strat_fold"].isin(range(1, 9)).values),
        ("val", (df_labeled["strat_fold"] == 9).values),
        ("test", (df_labeled["strat_fold"] == 10).values),
    ]

    all_corrupted: List[Dict] = []
    split_summaries: Dict[str, Dict] = {}
    patient_sets: Dict[str, set] = {}

    for split_name, mask in split_defs:
        sub_df = df_labeled[mask]
        sub_y = y_labeled[mask]
        X, y, meta_df, corr, summary = _load_and_preprocess_split(sub_df, sub_y, raw, preprocessor, split_name)
        sample_pair = summary.pop("sample_pair")

        np.save(proc / f"{prefix}_X_{split_name}.npy", X)
        np.save(proc / f"{prefix}_y_{split_name}.npy", y)
        meta_df.to_csv(proc / f"{prefix}_meta_{split_name}.csv", index=False)

        # Class counts for this split
        summary["class_counts"] = {c: int(y[:, i].sum()) for i, c in enumerate(classes)} if len(y) else {}
        split_summaries[split_name] = summary
        patient_sets[split_name] = set(meta_df["patient_id"].tolist()) if len(meta_df) else set()
        all_corrupted.extend(corr)

        if split_name == "train" and sample_pair is not None:
            ecg_id, raw_sig, proc_sig, fs = sample_pair
            fig = plot_before_after(
                raw_sig, proc_sig, fs_raw=fs, fs_proc=preprocessor.target_sampling_rate,
                title=f"PTB-XL Record ecg_id={ecg_id} — Raw vs. {profile} Preprocessed",
                save_path=Path(figures_dir) / "preprocessing_before_after.png",
            )
            import matplotlib.pyplot as plt
            plt.close(fig)

        logger.info(
            "Prepared %s: %d records (%d patients), corrupted=%d, mean SQI=%s",
            split_name, summary["records"], summary["patients"], summary["corrupted_skipped"], summary["sqi_mean"],
        )

    # Assert strict patient independence on actual prepared arrays!
    overlap = {
        "train_val": len(patient_sets["train"] & patient_sets["val"]),
        "train_test": len(patient_sets["train"] & patient_sets["test"]),
        "val_test": len(patient_sets["val"] & patient_sets["test"]),
    }
    assert all(v == 0 for v in overlap.values()), f"Patient leakage detected: {overlap}"

    manifest = {
        "dataset": "PTB-XL v1.0.3",
        "prefix": prefix,
        "task": task,
        "classes": classes,
        "preprocessing": preprocessor.to_dict(),
        "patient_overlap": overlap,
        "patient_leakage_verified": True,
        "total_prepared_records": sum(s["records"] for s in split_summaries.values()),
        "total_corrupted_skipped": len(all_corrupted),
        "splits": split_summaries,
        "corrupted_records": all_corrupted[:50],
    }
    save_json(manifest, proc / f"{prefix}_manifest.json")
    save_json(manifest, Path(splits_dir) / f"{prefix}_prepared_manifest.json")
    logger.info("Saved prepared dataset manifest (%d total real records).", manifest["total_prepared_records"])
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess downloaded PTB-XL WFDB recordings.")
    parser.add_argument("--raw-dir", default="data/raw/ptb-xl")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--figures-dir", default="reports/figures")
    parser.add_argument("--profile", default="diagnostic_standard")
    parser.add_argument("--task", default="superclass")
    parser.add_argument("--prefix", default="ptbxl_100hz")
    args = parser.parse_args()
    prepare_dataset(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        figures_dir=args.figures_dir,
        profile=args.profile,
        task=args.task,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
