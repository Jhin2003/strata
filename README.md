# Strata — Local Machine Learning Workbench

Strata is a minimalist, 100% free, local-first machine learning workbench built with **FastAPI + scikit-learn** and **Vite + React + TypeScript + Tailwind CSS + Recharts**.

Upload any CSV dataset (or explore 3 built-in offline sample datasets), inspect column health and smart data warnings, configure leak-free preprocessing pipelines, train single or multiple compatible models locally on CPU with zero API keys, and inspect complete evaluation diagnostics, live predictions, reproducible Python code, and `.joblib` exports.

---

## Features

- **Automatic CSV Profiling & Smart Warnings:** Type inference (`numeric`, `categorical`, `boolean`, `datetime`, `id_like`), summary statistics, missingness, and automated warnings for ID-like columns, constants, high missingness, high cardinality, and class imbalance.
- **Task Inference & Compatible Algorithms:** Automatically infers Regression, Binary/Multiclass Classification, or Clustering (with manual override for low-cardinality integer targets) and unlocks only compatible scikit-learn algorithms.
- **Leak-Free Preprocessing Pipelines:** Every imputation, IQR outlier clipping, scaling, and encoding step runs inside a `scikit-learn` `ColumnTransformer` + `Pipeline` fit strictly on the training split and inside each CV fold.
- **Single-Model & Multi-Model Comparison:** Tune algorithm-specific hyperparameters or compare 2–5 models on the exact same split and preprocessing pipeline with a ranked leaderboard.
- **Complete Evaluation & Export:** KPI strip with overfitting check, Actual vs. Predicted, Residuals, Confusion Matrix, Classification Report, ROC Curve, 2D PCA Cluster Scatter, Feature Importances, Live Prediction Form, copyable Python script, and `.joblib` pipeline download.

---

## Local Setup

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** (with `npm`)

### 1. Backend (FastAPI + scikit-learn)

#### Windows (PowerShell)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

#### Windows (CMD)
```cmd
cd backend
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

#### macOS / Linux
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend (Vite + React)

Open a second terminal:

#### Windows (PowerShell / CMD)
```powershell
cd frontend
npm install
npm run dev
```

#### macOS / Linux
```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

---

## Self-Hosting & Environment Variables

See `.env.example`:

- `ALLOWED_ORIGINS` (backend): Comma-separated CORS origins (defaults to `http://localhost:5173,http://127.0.0.1:5173`).
- `VITE_API_BASE_URL` (frontend): Optional API base URL. Leave empty (`""`) for Vite dev proxy or same-origin Nginx/Docker reverse proxy deployments.

---

## Running Backend Smoke Tests

```powershell
# From project root (Windows)
backend\.venv\Scripts\python.exe backend\tests\test_smoke.py
```

```bash
# From project root (macOS / Linux)
PYTHONPATH=backend backend/.venv/bin/python backend/tests/test_smoke.py
```
