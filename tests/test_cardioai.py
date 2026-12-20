"""Automated software verification tests for CardioAI.

Note: Synthetic sine/ECG-like waveforms are used strictly for unit-testing software
correctness, shapes, filters, gradients, and API validation — NEVER as clinical validation.
"""
from __future__ import annotations

import io
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.data.ptbxl import build_label_matrix, load_ptbxl_metadata
from src.explainability import (
    compute_gradcam_1d,
    compute_integrated_gradients,
    compute_lead_occlusion_importance,
    compute_saliency,
)
from src.models import MODEL_REGISTRY, build_model
from src.preprocessing import (
    ECGPreprocessor,
    apply_notch_filter,
    assess_signal_quality,
    handle_missing_values,
    resample_signal,
)
from src.training.losses import build_loss_fn
from src.uncertainty import (
    ABSTENTION_MESSAGE,
    MahalanobisOODDetector,
    TemperatureScaler,
    UncertaintyEngine,
    mc_dropout_predict,
)
from src.utils import PROJECT_ROOT


def _make_synthetic_ecg(fs: int = 100, seconds: int = 10, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, seconds, fs * seconds, endpoint=False)
    # Periodic Gaussian pulse train simulating R-peaks at ~72 bpm (software test only)
    beat_period = 60.0 / 72.0
    phase = np.mod(t, beat_period)
    qrs = 1.2 * np.exp(-((phase - 0.25) / 0.018) ** 2)
    t_wave = 0.35 * np.exp(-((phase - 0.52) / 0.06) ** 2)
    p_wave = 0.15 * np.exp(-((phase - 0.12) / 0.03) ** 2)
    base = p_wave + qrs + t_wave
    sig = np.stack([base * (0.6 + 0.1 * i) + rng.normal(0, 0.03, size=t.shape) for i in range(12)], axis=0)
    return sig.astype(np.float32)


def test_ptbxl_metadata_and_zero_patient_leakage():
    raw_dir = PROJECT_ROOT / "data" / "raw" / "ptb-xl"
    if not (raw_dir / "ptbxl_database.csv").exists():
        pytest.skip("PTB-XL metadata not downloaded")
    df, scp_df = load_ptbxl_metadata(raw_dir)
    assert len(df) == 21799
    assert df["patient_id"].nunique() == 18869
    # Verify official folds have zero patient leakage
    assert int((df.groupby("patient_id")["strat_fold"].nunique() > 1).sum()) == 0
    y, classes, has_label = build_label_matrix(df, scp_df, task="superclass")
    assert classes == ["NORM", "MI", "STTC", "CD", "HYP"]
    assert y.shape == (len(df), 5)
    assert int(has_label.sum()) == 21388


def test_preprocessing_missing_values_and_nyquist_notch():
    sig = _make_synthetic_ecg(fs=100)
    sig[0, 10:20] = np.nan
    sig[3, 50] = np.inf
    cleaned, frac = handle_missing_values(sig)
    assert np.isfinite(cleaned).all()
    assert frac > 0.0

    # At 100 Hz, 50 Hz notch is at Nyquist -> must be safely skipped
    _, applied_100 = apply_notch_filter(cleaned, fs=100.0, freq_hz=50.0)
    assert applied_100 is False

    # At 500 Hz, 50 Hz notch is strictly below Nyquist -> must be applied
    sig500 = _make_synthetic_ecg(fs=500)
    _, applied_500 = apply_notch_filter(sig500, fs=500.0, freq_hz=50.0)
    assert applied_500 is True

    # Resampling 500 Hz -> 100 Hz
    resamp = resample_signal(sig500, 500.0, 100.0)
    assert resamp.shape == (12, 1000)


def test_preprocessing_pipeline_profiles_and_shapes():
    raw_t_first = _make_synthetic_ecg(fs=500).T  # (5000, 12)
    for prof in ("diagnostic_standard", "st_preserving", "median_baseline", "raw_norm"):
        prep = ECGPreprocessor.from_profile(prof, target_sampling_rate=100, target_length=1000)
        out, report = prep.transform(raw_t_first, sampling_rate=500.0, return_report=True)
        assert out.shape == (12, 1000)
        assert np.isfinite(out).all()
        assert "raw_quality" in report


def test_signal_quality_detects_flatline_and_bad_leads():
    good = _make_synthetic_ecg(fs=100)
    q_good = assess_signal_quality(good, fs=100.0)
    assert q_good["overall_score"] > 0.7

    flat = np.zeros((12, 1000), dtype=np.float32)
    q_flat = assess_signal_quality(flat, fs=100.0)
    assert q_flat["status"] == "UNUSABLE"
    assert len(q_flat["flatline_leads"]) == 12


@pytest.mark.parametrize("model_name", list(MODEL_REGISTRY.keys()))
def test_all_models_forward_features_and_gradients(model_name: str):
    torch.manual_seed(0)
    model = build_model(model_name, num_classes=5)
    x = torch.randn(2, 12, 1000)
    y = torch.tensor([[1, 0, 1, 0, 0], [0, 1, 0, 0, 1]], dtype=torch.float32)

    feats = model.forward_features(x)
    assert feats.shape[0] == 2 and feats.ndim == 2

    logits = model(x)
    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()

    criterion = build_loss_fn("bce_with_logits")
    loss = criterion(logits, y)
    loss.backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad, f"No valid gradient flow in {model_name}"


@pytest.mark.parametrize("loss_name", ["bce_with_logits", "weighted_bce", "focal"])
def test_loss_functions(loss_name: str):
    y_train = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0, 0, 0, 1, 1]], dtype=np.float32)
    loss_fn = build_loss_fn(loss_name, y_train=y_train, label_smoothing=0.05)
    logits = torch.randn(4, 5, requires_grad=True)
    targets = torch.from_numpy(y_train)
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert logits.grad is not None


def test_explainability_and_uncertainty():
    model = build_model("resnet1d", num_classes=5)
    x = _make_synthetic_ecg(fs=100)

    gc = compute_gradcam_1d(model, x, target_class=0)
    assert gc.shape == (1000,) and np.isfinite(gc).all()

    ig = compute_integrated_gradients(model, x, target_class=0, steps=4)
    assert ig.shape == (12, 1000) and np.isfinite(ig).all()

    sal = compute_saliency(model, x, target_class=0)
    assert sal.shape == (12, 1000) and np.isfinite(sal).all()

    occ = compute_lead_occlusion_importance(model, x, target_class=0)
    assert len(occ) == 12

    # Temperature scaling
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 2.0, size=(200, 5))
    y_val = (rng.uniform(size=(200, 5)) < 1 / (1 + np.exp(-logits))).astype(np.float32)
    scaler = TemperatureScaler()
    t = scaler.fit(logits, y_val)
    assert 0.2 <= t <= 5.0

    # MC Dropout
    mean_p, std_p = mc_dropout_predict(model, x, n_samples=5)
    assert mean_p.shape == (5,) and std_p.shape == (5,)

    # OOD detector + Abstention on poor SQI
    ood = MahalanobisOODDetector()
    ood.fit(rng.normal(size=(80, 16)))
    eng = UncertaintyEngine(min_signal_quality=0.45, ood_detector=ood)
    res_bad = eng.assess(probs=np.array([0.8, 0.1, 0.1, 0.1, 0.1]), signal_quality_score=0.2)
    assert res_bad["abstain"] is True
    assert res_bad["message"] == ABSTENTION_MESSAGE


def test_api_endpoints_and_invalid_upload():
    from backend.main import app

    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "healthy"

        r_mod = client.get("/api/models")
        assert r_mod.status_code == 200
        assert "class_names" in r_mod.json()

        # Preprocess valid synthetic ECG
        sig = _make_synthetic_ecg(fs=100).tolist()
        r_prep = client.post("/api/ecg/preprocess", json={"signal": sig, "sampling_rate_hz": 100.0})
        assert r_prep.status_code == 200
        assert len(r_prep.json()["processed_signal"]) == 12

        # Upload invalid lead count (only 3 leads) -> must return 400
        bad_arr = np.zeros((3, 1000), dtype=np.float32)
        buf = io.BytesIO()
        np.save(buf, bad_arr)
        buf.seek(0)
        r_bad = client.post("/api/ecg/upload", files={"file": ("bad.npy", buf.read(), "application/octet-stream")})
        assert r_bad.status_code == 400

        # Upload valid 12-lead NPY
        good_arr = _make_synthetic_ecg(fs=100)
        buf2 = io.BytesIO()
        np.save(buf2, good_arr)
        buf2.seek(0)
        r_ok = client.post("/api/ecg/upload", files={"file": ("valid.npy", buf2.read(), "application/octet-stream")})
        assert r_ok.status_code == 200
        assert r_ok.json()["shape"] == [12, 1000]
