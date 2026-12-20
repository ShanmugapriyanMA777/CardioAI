"""Safe parsing and validation of uploaded ECG signal files (CSV, NPY, JSON)."""
from __future__ import annotations

import io
from typing import Tuple

import numpy as np
import pandas as pd

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def parse_ecg_bytes(content: bytes, filename: str) -> Tuple[np.ndarray, float]:
    """Parse uploaded CSV or NPY ECG file into canonical (12, T) float32 array."""
    if len(content) == 0:
        raise ValueError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    lower = (filename or "").lower()
    if lower.endswith(".npy"):
        arr = np.load(io.BytesIO(content), allow_pickle=False)
        arr = np.asarray(arr, dtype=np.float32)
    elif lower.endswith(".csv") or lower.endswith(".txt"):
        text = content.decode("utf-8", errors="ignore").strip()
        if not text:
            raise ValueError("CSV file contains no readable text.")
        # Attempt parsing with automatic header detection (handles both headed and headerless CSVs)
        try:
            first_line = text.splitlines()[0].strip()
            tokens = [tok.strip() for tok in first_line.replace(";", ",").split(",") if tok.strip() != ""]
            has_header = False
            for tok in tokens:
                try:
                    float(tok)
                except ValueError:
                    has_header = True
                    break

            df = pd.read_csv(io.StringIO(text), header=0 if has_header else None)
            # If first column looks like time/index, drop it when 13 columns exist
            numeric_cols = []
            for col in df.columns:
                converted = pd.to_numeric(df[col], errors="coerce")
                if converted.notna().sum() >= 0.8 * len(df):
                    numeric_cols.append(converted.to_numpy(dtype=np.float32))
            if len(numeric_cols) == 13:
                # Common CSV export format: [time, I, II, ..., V6]
                first_col = numeric_cols[0]
                if np.all(np.diff(np.nan_to_num(first_col)) >= 0):
                    numeric_cols = numeric_cols[1:]
            arr = np.stack(numeric_cols, axis=0) if numeric_cols else np.empty((0, 0), dtype=np.float32)
        except Exception as exc:
            raise ValueError(f"Failed to parse CSV ECG signal: {exc}") from exc
    else:
        raise ValueError("Unsupported file format. Upload a .csv, .txt, or .npy ECG file.")

    return validate_ecg_array(arr), infer_sampling_rate(arr)


def validate_ecg_array(arr: np.ndarray) -> np.ndarray:
    sig = np.asarray(arr, dtype=np.float32)
    if sig.ndim != 2:
        raise ValueError(f"ECG signal must be 2-dimensional, received shape {sig.shape}.")
    if sig.shape[0] == 12:
        out = sig
    elif sig.shape[1] == 12:
        out = sig.T
    else:
        raise ValueError(
            f"Invalid lead count: expected 12 leads as (12, T) or (T, 12), received shape {sig.shape}."
        )
    if out.shape[1] < 100:
        raise ValueError(f"Signal too short ({out.shape[1]} samples). Provide at least 100 samples.")
    if out.shape[1] > 20000:
        raise ValueError(f"Signal too long ({out.shape[1]} samples). Maximum supported is 20,000 samples.")
    return out.astype(np.float32)


def infer_sampling_rate(arr: np.ndarray) -> float:
    """Heuristic default sampling rate for standard 10-second recordings."""
    t = arr.shape[1] if arr.shape[0] == 12 else arr.shape[0]
    if 4500 <= t <= 5500:
        return 500.0
    if 2200 <= t <= 2800:
        return 250.0
    return 100.0
