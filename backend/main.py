"""CardioAI FastAPI application."""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from backend.auth import create_access_token, get_optional_user, hash_password, verify_password
from backend.database import ECGAnalysisRecord, UserRecord, get_db, init_db
from backend.schemas import (
    AuthLoginRequest,
    AuthRegisterRequest,
    ExplainRequest,
    PredictRequest,
    SignalPayload,
)
from backend.services.ecg_parser import parse_ecg_bytes, validate_ecg_array
from src.data.ptbxl import load_wfdb_record
from src.inference import CardioAIPredictor
from src.preprocessing import ECGPreprocessor, PREPROCESSING_PROFILES
from src.utils import (
    CLINICAL_DISCLAIMER,
    PROJECT_ROOT,
    STANDARD_LEADS,
    SUPERCLASS_LABELS,
    get_logger,
    load_json,
)

logger = get_logger("cardioai.api")

predictor: Optional[CardioAIPredictor] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global predictor
    init_db()
    # Seed default local demo account (only if missing) for convenient local review
    db = next(get_db())
    try:
        demo_email = "researcher@cardioai.local"
        if not db.query(UserRecord).filter(UserRecord.email == demo_email).first():
            db.add(UserRecord(
                email=demo_email,
                full_name="CardioAI Researcher",
                password_hash=hash_password("CardioAI2026!"),
                role="researcher",
            ))
            db.commit()
    finally:
        db.close()

    predictor = CardioAIPredictor()
    yield


app = FastAPI(
    title="CardioAI Intelligence Platform API",
    version="1.0.0",
    description=(
        "Research-grade multi-label 12-lead ECG analysis, preprocessing, uncertainty estimation, "
        "and explainable AI API backed by real PyTorch models trained on PhysioNet PTB-XL v1.0.3.\n\n"
        f"**Clinical Notice:** {CLINICAL_DISCLAIMER}"
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated research report figures statically
figures_dir = PROJECT_ROOT / "reports" / "figures"
if figures_dir.exists():
    app.mount("/api/figures", StaticFiles(directory=str(figures_dir)), name="figures")


def _get_predictor() -> CardioAIPredictor:
    global predictor
    if predictor is None:
        predictor = CardioAIPredictor()
    return predictor


# ---------------------------------------------------------------------------
# Health & Model Metadata
# ---------------------------------------------------------------------------
@app.get("/api/health", tags=["System"])
def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
    pred = _get_predictor()
    total_analyses = db.query(ECGAnalysisRecord).count()
    return {
        "status": "healthy",
        "service": "CardioAI API",
        "version": "1.0.0",
        "models_loaded": len(pred.models),
        "best_single_model": pred.best_model_name,
        "ensemble_available": bool(
            pred.ensemble and all(m in pred.models for m in pred.ensemble.model_names)
        ),
        "device": str(pred.device),
        "total_analyses_stored": int(total_analyses),
        "disclaimer": CLINICAL_DISCLAIMER,
    }


@app.get("/api/models", tags=["Models"])
def list_models() -> Dict[str, Any]:
    pred = _get_predictor()
    return {
        "class_names": pred.class_names,
        "preprocessing_profiles": {
            k: v["description"] for k, v in PREPROCESSING_PROFILES.items()
        },
        "models": pred.available_models(),
    }


@app.get("/api/model/performance", tags=["Models"])
def model_performance() -> Dict[str, Any]:
    bench_path = PROJECT_ROOT / "experiments" / "benchmark_summary.json"
    if not bench_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Benchmark results not yet generated. Run src/training/run_benchmarks.py first.",
        )
    return load_json(bench_path)


@app.get("/api/dataset/stats", tags=["Research"])
def dataset_stats() -> Dict[str, Any]:
    audit_path = PROJECT_ROOT / "data" / "metadata" / "ptbxl_metadata_audit.json"
    prep_path = PROJECT_ROOT / "data" / "processed" / "ptbxl_100hz_manifest.json"
    if not audit_path.exists():
        raise HTTPException(status_code=404, detail="PTB-XL metadata audit not found.")
    return {
        "full_ptbxl_audit": load_json(audit_path),
        "prepared_dataset": load_json(prep_path) if prep_path.exists() else None,
    }


# ---------------------------------------------------------------------------
# Held-out Real PTB-XL Test Samples (Fold 10) for interactive verification
# ---------------------------------------------------------------------------
@app.get("/api/samples", tags=["Samples"])
def list_test_samples(limit: int = Query(default=24, ge=1, le=100)) -> Dict[str, Any]:
    meta_path = PROJECT_ROOT / "data" / "processed" / "ptbxl_100hz_meta_test.csv"
    y_path = PROJECT_ROOT / "data" / "processed" / "ptbxl_100hz_y_test.npy"
    if not meta_path.exists() or not y_path.exists():
        return {"samples": [], "note": "Prepared PTB-XL test fold not available yet."}

    df = pd.read_csv(meta_path)
    y = np.load(y_path)
    # Pick diverse examples spanning all 5 superclasses
    chosen_idx: List[int] = []
    for c in range(y.shape[1]):
        pos = np.where(y[:, c] == 1)[0]
        for idx in pos[: max(1, limit // 5)]:
            if int(idx) not in chosen_idx:
                chosen_idx.append(int(idx))
    chosen_idx = chosen_idx[:limit]

    items = []
    for idx in chosen_idx:
        row = df.iloc[idx]
        labels = [SUPERCLASS_LABELS[c] for c in range(y.shape[1]) if y[idx, c] == 1]
        items.append({
            "index": idx,
            "ecg_id": int(row["ecg_id"]),
            "age": None if pd.isna(row["age"]) else int(row["age"]),
            "sex": "Male" if int(row["sex"]) == 0 else "Female",
            "strat_fold": int(row["strat_fold"]),
            "raw_sqi": round(float(row["raw_sqi"]), 3),
            "est_hr_bpm": None if pd.isna(row["est_hr_bpm"]) else float(row["est_hr_bpm"]),
            "ground_truth_labels": labels,
            "split": "test_fold_10",
        })
    return {"samples": items, "note": "Real PTB-XL v1.0.3 held-out Fold 10 ECG recordings."}


@app.get("/api/samples/{ecg_id}", tags=["Samples"])
def get_test_sample(ecg_id: int) -> Dict[str, Any]:
    meta_path = PROJECT_ROOT / "data" / "processed" / "ptbxl_100hz_meta_test.csv"
    y_path = PROJECT_ROOT / "data" / "processed" / "ptbxl_100hz_y_test.npy"
    raw_dir = PROJECT_ROOT / "data" / "raw" / "ptb-xl"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Test metadata not found.")

    df = pd.read_csv(meta_path)
    matches = df.index[df["ecg_id"] == ecg_id].tolist()
    if not matches:
        raise HTTPException(status_code=404, detail=f"Test sample ecg_id={ecg_id} not found.")
    idx = matches[0]
    row = df.iloc[idx]
    y = np.load(y_path)
    raw_sig, fs = load_wfdb_record(raw_dir, str(row["filename_lr"]))
    labels = [SUPERCLASS_LABELS[c] for c in range(y.shape[1]) if y[idx, c] == 1]

    return {
        "ecg_id": int(ecg_id),
        "sampling_rate_hz": float(fs),
        "leads": STANDARD_LEADS,
        "signal": np.round(raw_sig, 4).tolist(),
        "ground_truth_labels": labels,
        "metadata": {
            "age": None if pd.isna(row["age"]) else int(row["age"]),
            "sex": "Male" if int(row["sex"]) == 0 else "Female",
            "strat_fold": int(row["strat_fold"]),
            "raw_sqi": round(float(row["raw_sqi"]), 3),
        },
    }


# ---------------------------------------------------------------------------
# Authentication Endpoints
# ---------------------------------------------------------------------------
@app.post("/api/auth/register", tags=["Auth"])
def register(payload: AuthRegisterRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    email = payload.email.strip().lower()
    if db.query(UserRecord).filter(UserRecord.email == email).first():
        raise HTTPException(status_code=409, detail="Email is already registered.")
    user = UserRecord(
        email=email,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role="researcher",
    )
    db.add(user)
    db.commit()
    token = create_access_token(email, role=user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"email": user.email, "full_name": user.full_name, "role": user.role},
    }


@app.post("/api/auth/login", tags=["Auth"])
def login(payload: AuthLoginRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    email = payload.email.strip().lower()
    user = db.query(UserRecord).filter(UserRecord.email == email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_access_token(user.email, role=user.role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {"email": user.email, "full_name": user.full_name, "role": user.role},
    }


@app.get("/api/auth/me", tags=["Auth"])
def current_user(user: Optional[UserRecord] = Depends(get_optional_user)) -> Dict[str, Any]:
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated.")
    return {"email": user.email, "full_name": user.full_name, "role": user.role}


# ---------------------------------------------------------------------------
# ECG Upload, Preprocessing, Inference & Explainability
# ---------------------------------------------------------------------------
@app.post("/api/ecg/upload", tags=["ECG Analysis"])
async def upload_ecg(
    file: UploadFile = File(...),
    sampling_rate_hz: Optional[float] = Form(default=None),
) -> Dict[str, Any]:
    try:
        content = await file.read()
        sig, inferred_fs = parse_ecg_bytes(content, file.filename or "upload.csv")
        fs = float(sampling_rate_hz) if sampling_rate_hz else inferred_fs
        prep = ECGPreprocessor.from_profile("diagnostic_standard", 100, 1000)
        _, report = prep.transform(sig, sampling_rate=fs, return_report=True)
        return {
            "filename": file.filename,
            "shape": list(sig.shape),
            "sampling_rate_hz": fs,
            "duration_sec": round(sig.shape[1] / fs, 2),
            "leads": STANDARD_LEADS,
            "signal": np.round(np.nan_to_num(sig, nan=0.0), 4).tolist(),
            "signal_quality": report["raw_quality"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("ECG upload error")
        raise HTTPException(status_code=500, detail=f"Failed to process uploaded ECG: {exc}") from exc


@app.post("/api/ecg/preprocess", tags=["ECG Analysis"])
def preprocess_ecg(payload: SignalPayload) -> Dict[str, Any]:
    try:
        raw_sig = validate_ecg_array(np.asarray(payload.signal, dtype=np.float32))
        prep = ECGPreprocessor.from_profile(payload.profile, 100, 1000)
        proc_sig, report = prep.transform(raw_sig, sampling_rate=payload.sampling_rate_hz, return_report=True)
        return {
            "leads": STANDARD_LEADS,
            "raw_signal": np.round(np.nan_to_num(raw_sig, nan=0.0), 4).tolist(),
            "processed_signal": np.round(proc_sig, 4).tolist(),
            "raw_sampling_rate_hz": payload.sampling_rate_hz,
            "processed_sampling_rate_hz": 100,
            "report": report,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ecg/predict", tags=["ECG Analysis"])
def predict_ecg(
    payload: PredictRequest,
    db: Session = Depends(get_db),
    user: Optional[UserRecord] = Depends(get_optional_user),
) -> Dict[str, Any]:
    try:
        raw_sig = validate_ecg_array(np.asarray(payload.signal, dtype=np.float32))
        pred = _get_predictor()
        res = pred.predict(
            raw_signal=raw_sig,
            sampling_rate=payload.sampling_rate_hz,
            model_name=payload.model_name,
            profile=payload.profile,
            mc_dropout_samples=payload.mc_dropout_samples,
            include_raw_processed=payload.include_waveforms,
        )
        analysis_id = str(uuid.uuid4())[:12]
        res["analysis_id"] = analysis_id
        res["filename"] = payload.filename
        res["source"] = payload.source

        # Store compact summary (omit huge waveform arrays from list index)
        store_copy = {k: v for k, v in res.items() if k not in ("raw_signal", "processed_signal")}
        rec = ECGAnalysisRecord(
            id=analysis_id,
            filename=payload.filename,
            source=payload.source,
            user_email=user.email if user else None,
            model_used=res["model_used"],
            sampling_rate_hz=float(payload.sampling_rate_hz),
            duration_sec=float(res["signal_quality"]["duration_sec"]),
            signal_quality_score=float(res["signal_quality"]["overall_score"]),
            signal_quality_status=str(res["signal_quality"]["status"]),
            reliability_level=str(res["uncertainty"]["reliability_level"]),
            abstained=bool(res["uncertainty"]["abstain"]),
            predicted_labels_json=json.dumps(res["predicted_labels"]),
            result_json=json.dumps(store_copy),
        )
        db.add(rec)
        db.commit()
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@app.post("/api/ecg/explain", tags=["ECG Analysis"])
def explain_ecg(payload: ExplainRequest) -> Dict[str, Any]:
    try:
        raw_sig = validate_ecg_array(np.asarray(payload.signal, dtype=np.float32))
        pred = _get_predictor()
        return pred.explain(
            raw_signal=raw_sig,
            sampling_rate=payload.sampling_rate_hz,
            target_class=payload.target_class,
            model_name=payload.model_name,
            profile=payload.profile,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/ecg/results/{analysis_id}", tags=["ECG Analysis"])
def get_analysis_result(analysis_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    rec = db.query(ECGAnalysisRecord).filter(ECGAnalysisRecord.id == analysis_id).first()
    if not rec:
        raise HTTPException(status_code=404, detail=f"Analysis result '{analysis_id}' not found.")
    data = json.loads(rec.result_json)
    data["created_at"] = rec.created_at.isoformat()
    return data


@app.get("/api/ecg/history", tags=["ECG Analysis"])
def get_analysis_history(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    rows = (
        db.query(ECGAnalysisRecord)
        .order_by(ECGAnalysisRecord.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "total": db.query(ECGAnalysisRecord).count(),
        "items": [
            {
                "analysis_id": r.id,
                "filename": r.filename,
                "source": r.source,
                "model_used": r.model_used,
                "duration_sec": r.duration_sec,
                "signal_quality_score": r.signal_quality_score,
                "signal_quality_status": r.signal_quality_status,
                "reliability_level": r.reliability_level,
                "abstained": r.abstained,
                "predicted_labels": json.loads(r.predicted_labels_json),
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }
