# CardioAI — Advanced 12-Lead ECG Classification & Intelligence Platform

Research-grade, modular, reproducible machine learning and full-stack intelligence platform for analyzing **10-second, 12-lead ECG recordings** using **official PhysioNet PTB-XL v1.0.3** data.

> **Clinical Disclaimer:** CardioAI is for research and decision-support exploration **only**. It predicts probabilistic ECG diagnostic label categories (`NORM`, `MI`, `STTC`, `CD`, `HYP`) — **not** confirmed clinical diseases. It does **not** diagnose acute heart attacks on its own and does **not** replace cardiologist review.

## Key Capabilities

- **Official Patient-Independent Data Pipeline (`src/data/`)**
  - Audits full PTB-XL v1.0.3 metadata (21,799 recordings / 18,869 unique patients / 0 cross-fold patient overlap).
  - Resumable parallel WFDB downloader supporting `--mode full` (all 21,799 records) and `--mode stratified` (strict patient-independent folds 1–8 train, 9 val, 10 test).
  - Multi-granularity label mapping (`superclass`, `subclass`, `diagnostic`, `rhythm`, `form`, `all`).
- **Biomedical Signal Preprocessing & SQI (`src/preprocessing/`)**
  - Configurable profiles: `diagnostic_standard` (0.5–40 Hz), `st_preserving` (0.05–40 Hz), `median_baseline` (200ms/600ms dual median), `wideband` (0.5–100 Hz @ 500 Hz), and `raw_norm`.
  - Nyquist-aware zero-phase 50 Hz notch filtering, polyphase resampling (`500 Hz ↔ 100 Hz`), linear missing-value interpolation, and per-lead Signal Quality Index (SQI) with QRS heart-rate plausibility estimation.
- **7 Multi-Label Deep Learning Models (`src/models/`)**
  - `ResNet1D`, `InceptionTime1D`, `EfficientNet1D` (MBConv + SE), `CNNBiLSTMAttention`, `ECGTransformer`, `HybridCNNTransformer`, and validation-weighted `ECGEnsemble`.
- **Training, Evaluation & Reliability (`src/training/`, `src/evaluation/`, `src/uncertainty/`)**
  - AdamW + cosine LR warmup + early stopping + gradient clipping + clinically safe ECG augmentations.
  - BCE with logits, class-weighted BCE, and multi-label Focal Loss ablations.
  - Macro/Micro AUROC, AUPRC, F1, precision, recall/sensitivity, specificity, balanced accuracy, confusion matrices, Brier score, ECE, reliability diagrams, 95% bootstrap CIs, subgroup fairness, and validation-only threshold tuning.
  - Temperature scaling, MC Dropout epistemic uncertainty, ensemble disagreement, feature-space Mahalanobis OOD detection, and safe abstention (`"Unable to provide a reliable classification. ECG review required."`).
- **Explainable AI (`src/explainability/`)**
  - 1D Grad-CAM, Integrated Gradients (per-lead & temporal), Input×Gradient saliency, 12-lead occlusion importance, and Spearman explanation stability testing under noise.
- **Full-Stack Web Platform (`backend/`, `frontend/`)**
  - FastAPI + SQLAlchemy (SQLite local, PostgreSQL/Supabase Docker-ready) + JWT/bcrypt researcher auth + OpenAPI docs.
  - React + Vite + Tailwind CSS + interactive **Plotly.js** 12-lead ECG viewer (zoom, lead filter, raw vs. processed compare, attribution overlay).

## Quickstart

### 1. Install Dependencies
```bash
python -m pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 2. Data Acquisition & Preprocessing
```bash
# Stratified real PTB-XL subset (used on CPU) — or use --mode full for all 21,799 records
python -m src.data.download --mode stratified --train-target 2400 --val-target 600 --test-target 600
python -m src.data.prepare --profile diagnostic_standard --task superclass
```

### 3. Train, Benchmark & Generate Report
```bash
python -m src.training.run_benchmarks --epochs 8 --batch-size 64
python -m src.evaluation.generate_report
```

### 4. Launch Backend & Frontend
```bash
# Terminal 1 — FastAPI backend (http://127.0.0.1:8000/docs)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React frontend (http://127.0.0.1:5173)
cd frontend && npm run dev
```

### 5. Docker Compose Deployment (PostgreSQL + Backend + Nginx Frontend)
```bash
docker compose up --build
```

### 6. Automated Tests
```bash
python -m pytest tests/test_cardioai.py -v
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, loaded models, DB analysis count |
| `GET` | `/api/models` | Available architectures, weights, preprocessing profiles |
| `GET` | `/api/model/performance` | Full benchmark metrics, CIs, ROC/PR curves, ablations |
| `GET` | `/api/dataset/stats` | Full PTB-XL audit + prepared split stats |
| `GET` | `/api/samples` & `/api/samples/{ecg_id}` | Real held-out Fold 10 test ECG records |
| `POST` | `/api/auth/register` / `/api/auth/login` | JWT researcher authentication |
| `POST` | `/api/ecg/upload` | Validate & parse CSV/TXT/NPY 12-lead ECG uploads (≤10 MB) |
| `POST` | `/api/ecg/preprocess` | Apply configurable filter profile & SQI assessment |
| `POST` | `/api/ecg/predict` | Multi-label inference + uncertainty/abstention gate |
| `POST` | `/api/ecg/explain` | 1D Grad-CAM, Integrated Gradients, saliency & lead occlusion |
| `GET` | `/api/ecg/results/{id}` & `/api/ecg/history` | Stored analysis retrieval |

## Reproducibility & Structure

```
CardioAI/
├── configs/default.yaml
├── data/{raw,processed,metadata,splits}/
├── notebooks/{01_dataset_analysis,02_signal_processing,03_baseline_resnet,04_model_comparison}.ipynb
├── src/{data,preprocessing,models,training,evaluation,explainability,uncertainty,inference}/
├── backend/{main.py,auth.py,database.py,schemas/,services/}
├── frontend/
├── experiments/   checkpoints/   reports/figures/   tests/
├── Dockerfile   docker-compose.yml   requirements.txt   README.md
```

See [reports/RESEARCH_REPORT.md](reports/RESEARCH_REPORT.md) for all verified experimental results, limitations, and literature comparisons.
