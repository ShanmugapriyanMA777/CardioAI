"""Unified CardioAI inference engine combining preprocessing, ensemble/single models, calibration, OOD & XAI."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.explainability import compute_explanation_bundle
from src.models import ECGEnsemble, build_model
from src.preprocessing import ECGPreprocessor
from src.uncertainty import MahalanobisOODDetector, UncertaintyEngine, mc_dropout_predict
from src.utils import (
    CLINICAL_DISCLAIMER,
    LABEL_DESCRIPTIONS,
    PROJECT_ROOT,
    STANDARD_LEADS,
    SUPERCLASS_LABELS,
    get_device,
    get_logger,
    load_config,
    load_json,
)

logger = get_logger("cardioai.inference")


class CardioAIPredictor:
    """Thread-safe inference manager backed by real trained PyTorch checkpoints."""

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        experiments_dir: str | Path | None = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = config or load_config()
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else PROJECT_ROOT / "checkpoints"
        self.experiments_dir = Path(experiments_dir) if experiments_dir else PROJECT_ROOT / "experiments"
        self.device = get_device(prefer_cuda=True)

        self.models: Dict[str, torch.nn.Module] = {}
        self.model_meta: Dict[str, Dict[str, Any]] = {}
        self.class_names: List[str] = list(SUPERCLASS_LABELS)
        self.ensemble: Optional[ECGEnsemble] = None
        self.thresholds: Dict[str, np.ndarray] = {}
        self.temperatures: Dict[str, float] = {}
        self.ood_detector: Optional[MahalanobisOODDetector] = None
        self.best_model_name: Optional[str] = None
        self.preprocessor = ECGPreprocessor.from_profile("diagnostic_standard", 100, 1000)

        self.reload()

    def reload(self) -> None:
        self.models.clear()
        self.model_meta.clear()
        self.thresholds.clear()
        self.temperatures.clear()

        # Load benchmark summary if available
        bench_path = self.experiments_dir / "benchmark_summary.json"
        bench = load_json(bench_path) if bench_path.exists() else {}

        if bench.get("classes"):
            self.class_names = list(bench["classes"])
        self.best_model_name = bench.get("best_single_model")

        # Load ensemble config
        ens_info = bench.get("ensemble")
        if ens_info and ens_info.get("model_names"):
            self.ensemble = ECGEnsemble(
                model_names=ens_info["model_names"],
                weights=np.asarray(ens_info["weights"], dtype=np.float64),
                mode=ens_info.get("mode", "weighted_prob"),
            )

        # Load OOD detector stats
        ood_path = self.checkpoint_dir / "ood_detector.json"
        if ood_path.exists():
            self.ood_detector = MahalanobisOODDetector.from_dict(load_json(ood_path))

        # Load all trained checkpoints present
        ckpt_files = sorted(self.checkpoint_dir.glob("*_best.pt"))
        for ckpt_path in ckpt_files:
            try:
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                name = ckpt.get("model_name", ckpt_path.stem.replace("_best", ""))
                if name not in ("resnet1d", "inceptiontime", "efficientnet1d", "cnn_bilstm", "ecg_transformer", "hybrid_cnn_transformer"):
                    continue
                model = build_model(name, num_classes=len(self.class_names), config=self.config)
                model.load_state_dict(ckpt["state_dict"])
                model.to(self.device).eval()
                self.models[name] = model
                self.model_meta[name] = {
                    "checkpoint": ckpt_path.name,
                    "epoch": ckpt.get("epoch"),
                    "val_macro_auroc": ckpt.get("val_macro_auroc"),
                }
                # Load per-model threshold & calibration temperature from benchmark summary
                m_res = bench.get("models", {}).get(name, {})
                thr_dict = m_res.get("thresholds", {})
                if thr_dict:
                    self.thresholds[name] = np.array([float(thr_dict.get(c, 0.5)) for c in self.class_names], dtype=np.float32)
                else:
                    self.thresholds[name] = np.full(len(self.class_names), 0.5, dtype=np.float32)
                self.temperatures[name] = float(m_res.get("calibration_temperature", 1.0))
            except Exception as exc:
                logger.warning("Failed to load checkpoint %s: %s", ckpt_path, exc)

        if self.best_model_name not in self.models and self.models:
            self.best_model_name = next(iter(self.models))

        logger.info("CardioAIPredictor loaded %d models: %s (best=%s)", len(self.models), list(self.models), self.best_model_name)

    def available_models(self) -> List[Dict[str, Any]]:
        out = []
        for name, meta in self.model_meta.items():
            out.append({
                "name": name,
                "type": "deep_learning",
                "checkpoint": meta["checkpoint"],
                "best_epoch": meta["epoch"],
                "val_macro_auroc": meta["val_macro_auroc"],
                "temperature": round(self.temperatures.get(name, 1.0), 3),
                "is_best_single": name == self.best_model_name,
            })
        if self.ensemble and all(m in self.models for m in self.ensemble.model_names):
            out.append({
                "name": "ensemble",
                "type": "ensemble",
                "members": self.ensemble.model_names,
                "weights": [round(float(w), 4) for w in self.ensemble.weights],
                "is_best_single": False,
            })
        return out

    def predict(
        self,
        raw_signal: np.ndarray,
        sampling_rate: float = 100.0,
        model_name: str = "ensemble",
        profile: str = "diagnostic_standard",
        mc_dropout_samples: int = 12,
        include_raw_processed: bool = True,
    ) -> Dict[str, Any]:
        if not self.models:
            raise RuntimeError("No trained model checkpoints found in checkpoints/. Train a model first.")

        prep = ECGPreprocessor.from_profile(profile=profile, target_sampling_rate=100, target_length=1000)
        proc_sig, prep_report = prep.transform(raw_signal, sampling_rate=sampling_rate, return_report=True)
        sqi = float(prep_report["raw_quality"]["overall_score"])

        xt = torch.from_numpy(proc_sig[None, :, :]).to(self.device)

        use_ens = model_name == "ensemble" and self.ensemble is not None and all(m in self.models for m in self.ensemble.model_names)
        if use_ens:
            assert self.ensemble is not None
            member_probs: Dict[str, np.ndarray] = {}
            for m_name in self.ensemble.model_names:
                m = self.models[m_name]
                temp = self.temperatures.get(m_name, 1.0)
                with torch.no_grad():
                    logits = m(xt).cpu().numpy()[0]
                scaled = np.clip(logits / max(temp, 1e-3), -40.0, 40.0)
                member_probs[m_name] = (1.0 / (1.0 + np.exp(-scaled)))[None, :]
            ens_probs, ens_dis = self.ensemble.predict_proba(member_probs)
            probs = ens_probs[0]
            ens_std = ens_dis[0]
            primary_name = self.best_model_name or self.ensemble.model_names[0]
            thrs = self.thresholds.get(primary_name, np.full(len(self.class_names), 0.5, dtype=np.float32))
            mc_mean, mc_std = mc_dropout_predict(
                self.models[primary_name], proc_sig, n_samples=mc_dropout_samples,
                temperature=self.temperatures.get(primary_name, 1.0), device=self.device,
            )
            with torch.no_grad():
                feats = self.models[primary_name].forward_features(xt).cpu().numpy()
            used_model = "ensemble"
            member_breakdown = {k: {c: round(float(v[0, i]), 4) for i, c in enumerate(self.class_names)} for k, v in member_probs.items()}
        else:
            sel = model_name if model_name in self.models else (self.best_model_name or next(iter(self.models)))
            m = self.models[sel]
            temp = self.temperatures.get(sel, 1.0)
            with torch.no_grad():
                logits = m(xt).cpu().numpy()[0]
                feats = m.forward_features(xt).cpu().numpy()
            scaled = np.clip(logits / max(temp, 1e-3), -40.0, 40.0)
            probs = (1.0 / (1.0 + np.exp(-scaled))).astype(np.float32)
            thrs = self.thresholds.get(sel, np.full(len(self.class_names), 0.5, dtype=np.float32))
            mc_mean, mc_std = mc_dropout_predict(
                m, proc_sig, n_samples=mc_dropout_samples, temperature=temp, device=self.device
            )
            ens_std = None
            used_model = sel
            member_breakdown = None

        unc_engine = UncertaintyEngine(
            min_signal_quality=float(self.config.get("uncertainty", {}).get("min_signal_quality", 0.45)),
            max_epistemic_std=float(self.config.get("uncertainty", {}).get("max_epistemic_std", 0.18)),
            ood_detector=self.ood_detector,
        )
        uncertainty = unc_engine.assess(
            probs=probs,
            signal_quality_score=sqi,
            mc_std=mc_std,
            ensemble_std=ens_std,
            features=feats,
            thresholds=thrs,
        )

        predictions = []
        for i, cls in enumerate(self.class_names):
            p = float(probs[i])
            t = float(thrs[i])
            predictions.append({
                "label": cls,
                "description": LABEL_DESCRIPTIONS.get(cls, cls),
                "probability": round(p, 4),
                "threshold": round(t, 3),
                "predicted_positive": bool(p >= t and not uncertainty["abstain"]),
                "mc_dropout_std": round(float(mc_std[i]), 4) if mc_std is not None else None,
                "ensemble_std": round(float(ens_std[i]), 4) if ens_std is not None else None,
            })
        predictions_sorted = sorted(predictions, key=lambda d: -d["probability"])

        result: Dict[str, Any] = {
            "model_used": used_model,
            "class_names": self.class_names,
            "predictions": predictions_sorted,
            "predicted_labels": [p["label"] for p in predictions_sorted if p["predicted_positive"]],
            "uncertainty": uncertainty,
            "signal_quality": prep_report["raw_quality"],
            "preprocessing": {k: v for k, v in prep_report.items() if k not in ("raw_quality", "processed_quality", "filtered_mv")},
            "member_probabilities": member_breakdown,
            "disclaimer": CLINICAL_DISCLAIMER,
        }
        if include_raw_processed:
            # Ensure JSON safe arrays for Plotly UI
            raw_std = prep._standardize_shape(raw_signal)
            result["processed_signal"] = np.round(proc_sig, 4).tolist()
            result["raw_signal"] = np.round(np.nan_to_num(raw_std, nan=0.0), 4).tolist()
            result["leads"] = STANDARD_LEADS
            result["sampling_rate_hz"] = 100
            result["raw_sampling_rate_hz"] = float(sampling_rate)
        return result

    def explain(
        self,
        raw_signal: np.ndarray,
        sampling_rate: float = 100.0,
        target_class: Optional[str] = None,
        model_name: Optional[str] = None,
        profile: str = "diagnostic_standard",
    ) -> Dict[str, Any]:
        if not self.models:
            raise RuntimeError("No trained model checkpoints found.")
        sel = model_name if (model_name and model_name in self.models) else (self.best_model_name or next(iter(self.models)))
        model = self.models[sel]

        prep = ECGPreprocessor.from_profile(profile=profile, target_sampling_rate=100, target_length=1000)
        proc_sig = prep.transform(raw_signal, sampling_rate=sampling_rate)

        if target_class and target_class in self.class_names:
            cls_idx = self.class_names.index(target_class)
        else:
            with torch.no_grad():
                xt = torch.from_numpy(proc_sig[None, :, :]).to(self.device)
                probs = torch.sigmoid(model(xt)).cpu().numpy()[0]
            cls_idx = int(np.argmax(probs))

        bundle = compute_explanation_bundle(
            model=model,
            x=proc_sig,
            target_class=cls_idx,
            class_name=self.class_names[cls_idx],
            fs=100.0,
            ig_steps=20,
            device=self.device,
        )
        bundle["model_used"] = sel
        bundle["processed_signal"] = np.round(proc_sig, 4).tolist()
        bundle["leads"] = STANDARD_LEADS
        return bundle
