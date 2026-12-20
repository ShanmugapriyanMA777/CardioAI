"""End-to-end live API smoke test with real trained PTB-XL checkpoints."""
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app


def main() -> None:
    with TestClient(app) as client:
        h = client.get("/api/health").json()
        print("HEALTH:", {k: h[k] for k in ["status", "models_loaded", "best_single_model", "ensemble_available", "device"]})
        assert h["models_loaded"] == 6, f"Expected 6 models, got {h['models_loaded']}"
        assert h["ensemble_available"] is True

        # Verify JWT auth
        tok = client.post("/api/auth/login", json={"email": "researcher@cardioai.local", "password": "CardioAI2026!"}).json()
        assert "access_token" in tok
        me = client.get("/api/auth/me", headers={"Authorization": "Bearer " + tok["access_token"]}).json()
        print("AUTH ME:", me)

        # Fetch real Fold 10 sample
        samples = client.get("/api/samples?limit=5").json()["samples"]
        ecg_id = samples[0]["ecg_id"]
        s0 = client.get(f"/api/samples/{ecg_id}").json()
        print("SAMPLE:", s0["ecg_id"], "GT:", s0["ground_truth_labels"])

        # Real ensemble prediction
        pred = client.post("/api/ecg/predict", json={
            "signal": s0["signal"],
            "sampling_rate_hz": s0["sampling_rate_hz"],
            "model_name": "ensemble",
            "filename": f"test_{ecg_id}",
            "include_waveforms": False,
        }).json()
        print(
            "PREDICT:", pred["model_used"],
            "| labels=", pred["predicted_labels"],
            "| top=", pred["predictions"][0]["label"], pred["predictions"][0]["probability"],
            "| reliability=", pred["uncertainty"]["reliability_level"],
            "| OOD=", pred["uncertainty"]["ood_mahalanobis_distance"],
        )

        # Verify persistence via GET /api/ecg/results/{id}
        aid = pred["analysis_id"]
        stored = client.get(f"/api/ecg/results/{aid}")
        assert stored.status_code == 200 and stored.json()["analysis_id"] == aid

        # Real explainability
        exp = client.post("/api/ecg/explain", json={
            "signal": s0["signal"],
            "sampling_rate_hz": s0["sampling_rate_hz"],
            "target_class": s0["ground_truth_labels"][0],
        }).json()
        print(
            "EXPLAIN:", exp["model_used"], exp["target_class"],
            "| gradcam_len=", len(exp["gradcam_1d"]),
            "| leads=", len(exp["lead_occlusion_delta_prob"]),
            "| top_window=", exp["top_temporal_windows"][0],
        )

        # Verify safe abstention on flatline ECG
        flat = np.zeros((12, 1000)).tolist()
        p_flat = client.post("/api/ecg/predict", json={
            "signal": flat, "sampling_rate_hz": 100.0, "include_waveforms": False
        }).json()
        print("ABSTENTION TEST:", p_flat["uncertainty"]["abstain"], "|", p_flat["uncertainty"]["message"])
        assert p_flat["uncertainty"]["abstain"] is True
        assert p_flat["uncertainty"]["message"] == "Unable to provide a reliable classification. ECG review required."
        print("ALL LIVE SMOKE CHECKS PASSED!")


if __name__ == "__main__":
    main()
