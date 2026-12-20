"""Shared utilities: seeding, config loading, logging, paths."""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STANDARD_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SUPERCLASS_LABELS = ["NORM", "MI", "STTC", "CD", "HYP"]

LABEL_DESCRIPTIONS = {
    "NORM": "Normal ECG pattern (no significant diagnostic abnormality annotated)",
    "MI": "Myocardial infarction-related ECG pattern (Q-wave, ST/T pattern consistent with prior/acute MI; NOT a confirmed acute heart attack diagnosis)",
    "STTC": "ST/T-wave abnormality (non-specific ST/T changes, ischemia-like pattern, or repolarization changes)",
    "CD": "Conduction disturbance (bundle branch block, AV block, fascicular block, or intraventricular delay)",
    "HYP": "Hypertrophy-related ECG pattern (voltage/repolarization criteria suggestive of LVH/RVH/atrial enlargement)",
}

CLINICAL_DISCLAIMER = (
    "RESEARCH & DECISION-SUPPORT USE ONLY. CardioAI predicts probabilistic ECG diagnostic label "
    "categories from 10-second 12-lead ECG signals. It does NOT confirm clinical diseases, does NOT "
    "diagnose an acute heart attack (myocardial infarction) on its own, and is NOT a replacement for "
    "a licensed physician or cardiologist. Clinical decisions require history, symptoms, serial ECGs, "
    "and cardiac biomarkers."
)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return compute device (CUDA if available and preferred, else CPU)."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not absolute."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON safely with parent directory creation."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def load_json(path: str | Path) -> Any:
    """Load JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def get_logger(name: str = "cardioai", level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
