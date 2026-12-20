"""Resumable parallel downloader for official PhysioNet PTB-XL v1.0.3 ECG dataset.

Supports:
  - --mode full: Download all 21,799 100 Hz WFDB recordings (.hea + .dat).
  - --mode stratified: Download a patient-independent stratified subset preserving
    official PTB-XL folds (1-8 train, 9 val, 10 test) with zero patient leakage.
  - --sample-500hz N: Also download N matching 500 Hz records to validate resampling
    and 50 Hz notch filtering pipelines.

Sources: Official PhysioNet AWS Open Data S3 mirror with fallback to physionet.org.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from src.data.ptbxl import build_label_matrix, load_ptbxl_metadata
from src.utils import get_logger, save_json

logger = get_logger("cardioai.download")

S3_BASE = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/"
PHYSIONET_BASE = "https://physionet.org/files/ptb-xl/1.0.3/"

_tls = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_tls, "session"):
        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=2)
        s.mount("https://", adapter)
        _tls.session = s
    return _tls.session


def _download_file(rel_path: str, out_dir: Path, timeout: int = 20) -> Tuple[bool, int]:
    dst = out_dir / rel_path
    if dst.exists() and dst.stat().st_size > 0:
        return True, int(dst.stat().st_size)
    dst.parent.mkdir(parents=True, exist_ok=True)
    session = _get_session()
    for base in (S3_BASE, PHYSIONET_BASE):
        try:
            r = session.get(base + rel_path, timeout=timeout)
            if r.status_code == 200 and len(r.content) > 0:
                tmp = dst.with_suffix(dst.suffix + ".tmp")
                tmp.write_bytes(r.content)
                tmp.replace(dst)
                return True, len(r.content)
        except Exception:
            continue
    return False, 0


def _download_record(rel_no_ext: str, out_dir: Path) -> Tuple[str, bool, int]:
    ok1, sz1 = _download_file(rel_no_ext + ".hea", out_dir)
    ok2, sz2 = _download_file(rel_no_ext + ".dat", out_dir)
    return rel_no_ext, (ok1 and ok2), (sz1 + sz2)


def select_patient_stratified_subset(
    df: pd.DataFrame,
    scp_df: pd.DataFrame,
    train_target: int = 2400,
    val_target: int = 600,
    test_target: int = 600,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict]:
    """Select patients within official folds (1-8, 9, 10) maintaining strict independence."""
    rng = np.random.default_rng(seed)
    y, classes, has_super = build_label_matrix(df, scp_df, task="superclass")
    work = df[has_super.values].copy()
    work["n_labels"] = y[has_super.values].sum(axis=1)

    selected_parts = []
    targets = [
        ("train", list(range(1, 9)), train_target),
        ("val", [9], val_target),
        ("test", [10], test_target),
    ]
    split_info = {}
    for split_name, folds, target_n in targets:
        part = work[work["strat_fold"].isin(folds)]
        # Group by patient so every patient's recordings stay strictly inside one split
        unique_patients = part["patient_id"].unique().copy()
        rng.shuffle(unique_patients)
        chosen_pts = []
        running = 0
        for pt in unique_patients:
            if running >= target_n:
                break
            chosen_pts.append(pt)
            running += int((part["patient_id"] == pt).sum())
        sub = part[part["patient_id"].isin(chosen_pts)].copy()
        sub["split_name"] = split_name
        selected_parts.append(sub)
        split_info[split_name] = {
            "folds": folds,
            "records": int(len(sub)),
            "patients": int(sub["patient_id"].nunique()),
        }

    subset_df = pd.concat(selected_parts, axis=0)
    # Double-check zero patient leakage
    tr_p = set(subset_df.loc[subset_df["split_name"] == "train", "patient_id"])
    va_p = set(subset_df.loc[subset_df["split_name"] == "val", "patient_id"])
    te_p = set(subset_df.loc[subset_df["split_name"] == "test", "patient_id"])
    assert not (tr_p & va_p) and not (tr_p & te_p) and not (va_p & te_p), "Patient leakage!"

    return subset_df, {
        "mode": "patient_stratified_subset",
        "seed": seed,
        "total_selected": int(len(subset_df)),
        "total_full_ptbxl": int(len(df)),
        "splits": split_info,
        "patient_leakage_verified": True,
    }


def download_records(
    rel_paths: List[str],
    out_dir: Path,
    max_workers: int = 24,
    label: str = "records100",
) -> Tuple[int, int, float]:
    t0 = time.time()
    ok_count = 0
    fail_count = 0
    total_bytes = 0
    n = len(rel_paths)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_download_record, rp, out_dir) for rp in rel_paths]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            _, ok, sz = fut.result()
            if ok:
                ok_count += 1
                total_bytes += sz
            else:
                fail_count += 1
            if idx % 200 == 0 or idx == n:
                elapsed = max(time.time() - t0, 1e-3)
                rate = ok_count / elapsed
                eta = (n - idx) / max(rate, 0.1)
                logger.info(
                    "[%s] %d/%d done | ok=%d fail=%d | %.2f MB | %.1f rec/s | ETA %.0fs",
                    label, idx, n, ok_count, fail_count, total_bytes / 1e6, rate, eta,
                )

    return ok_count, fail_count, time.time() - t0


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PTB-XL v1.0.3 waveforms from PhysioNet.")
    parser.add_argument("--raw-dir", default="data/raw/ptb-xl")
    parser.add_argument("--splits-dir", default="data/splits")
    parser.add_argument("--mode", choices=["full", "stratified"], default="stratified")
    parser.add_argument("--train-target", type=int, default=2400)
    parser.add_argument("--val-target", type=int, default=600)
    parser.add_argument("--test-target", type=int, default=600)
    parser.add_argument("--sample-500hz", type=int, default=12)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # Ensure metadata files exist
    for fname in ("ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt"):
        ok, sz = _download_file(fname, raw_dir)
        if not ok:
            raise RuntimeError(f"Failed to ensure metadata file: {fname}")

    df, scp_df = load_ptbxl_metadata(raw_dir)

    if args.mode == "full":
        target_df = df
        meta = {
            "mode": "full",
            "total_selected": int(len(df)),
            "total_full_ptbxl": int(len(df)),
        }
    else:
        target_df, meta = select_patient_stratified_subset(
            df, scp_df,
            train_target=args.train_target,
            val_target=args.val_target,
            test_target=args.test_target,
            seed=args.seed,
        )
        # Save exact subset index so experiments are 100% reproducible
        target_df[["patient_id", "strat_fold", "split_name", "filename_lr", "filename_hr"]].to_csv(
            splits_dir / "active_subset_records.csv"
        )

    rel_lr = target_df["filename_lr"].tolist()
    logger.info("Downloading %d real PTB-XL 100 Hz recordings (%s mode)...", len(rel_lr), args.mode)
    ok_lr, fail_lr, dt_lr = download_records(rel_lr, raw_dir, max_workers=args.workers, label="records100")

    ok_hr = fail_hr = 0
    if args.sample_500hz > 0:
        sample_hr = target_df["filename_hr"].head(args.sample_500hz).tolist()
        logger.info("Downloading %d sample 500 Hz recordings for resampling/notch validation...", len(sample_hr))
        ok_hr, fail_hr, _ = download_records(sample_hr, raw_dir, max_workers=min(8, args.workers), label="records500")

    meta["download_results"] = {
        "records100_ok": ok_lr,
        "records100_failed": fail_lr,
        "records100_elapsed_sec": round(dt_lr, 1),
        "records500_sample_ok": ok_hr,
        "records500_sample_failed": fail_hr,
    }
    save_json(meta, splits_dir / "download_manifest.json")
    logger.info("Download complete. Saved manifest to %s", splits_dir / "download_manifest.json")


if __name__ == "__main__":
    main()
