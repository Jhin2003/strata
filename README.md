<div align="center">

# Strata

**A 100% free, zero-API-key, local-first tabular machine learning workbench built for rapid CSV profiling, leak-free scikit-learn pipelines, and interactive model evaluation.**

[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=09090B&style=flat-square)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white&style=flat-square)](https://www.typescriptlang.org/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-3-06B6D4?logo=tailwindcss&logoColor=white&style=flat-square)](https://tailwindcss.com/)
[![Recharts](https://img.shields.io/badge/Recharts-2-22B5BF?style=flat-square)](https://recharts.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white&style=flat-square)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-F7931E?logo=scikitlearn&logoColor=white&style=flat-square)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.2+-150458?logo=pandas&logoColor=white&style=flat-square)](https://pandas.pydata.org/)

<br />

<img src="./docs/screenshots/hero-dashboard.png" alt="Strata Model Output dashboard showing a trained Random Forest Classifier with KPI strip, Confusion Matrix heatmap, Classification Report, ROC Curve, and Feature Importances" width="100%" />

</div>

---

## Overview & Key Highlights

**Strata** gives developers, data analysts, and students a clean, Linear/Raycast-inspired dark IDE for tabular machine learning—running entirely on your local CPU with pure `scikit-learn` (no cloud accounts, no API keys, and no C++ compiler headaches on Windows/macOS/Linux).

- **Automatic CSV Profiling & Smart Data Warnings:** Upload any CSV (up to 25 MB) or load one of 3 built-in offline sample datasets. Strata infers column types (`numeric`, `categorical`, `boolean`, `datetime`, `id_like`), computes summary statistics, and flags `id_like`, `constant`, `high_missing` (>40%), `high_cardinality` (>30 categories), and `class_imbalance` (<15% minority class) issues automatically.
- **Built-In CSV Explorer:** Inspect every row of your dataset in-app with a paginated, searchable, sortable table, a **Raw CSV** text viewer, and one-click `.csv` download.
- **Target-Aware Algorithm Filtering:** Pick a target column (`y`) or `None (Unsupervised)`. Strata infers the task (`Regression`, `Binary Classification`, `Multiclass Classification`, or `Clustering`) with optional manual override for low-cardinality integer targets, and unlocks only compatible algorithms.
- **Strict Anti-Leakage Pipelines:** Every imputation, IQR outlier clipping, scaling, and encoding step is assembled inside a `scikit-learn` `ColumnTransformer` + `Pipeline` fit strictly on the training split (and inside each cross-validation fold)—never on the full dataset.
- **Single-Model Tuning & Multi-Model Comparison:** Tune algorithm-specific hyperparameters or toggle **Compare Models** to train 2–5 compatible algorithms on the exact same split and preprocessing pipeline with a ranked leaderboard.
- **Interactive Diagnostics, Live Predictions & Code Export:** Inspect zoomable, pannable, fullscreen-expandable diagnostic plots, test single-row live predictions (with class probabilities), copy a standalone reproducible Python script, or download the fitted `.joblib` pipeline.

---

## Visual Walkthrough

### 1. Dataset Profiler & Smart Data Warnings
Inspect dataset KPIs, automatic column health checks, inferred types, and smart warnings (`id_like`, `constant`, `high_missing`, `high_cardinality`, `class_imbalance`) before training. Switch to **CSV Explorer** anytime to search, sort, or view raw CSV lines.

![Dataset Profile view showing KPI strip, Smart Data Warnings for class imbalance and ID-like columns, Column Health table, and Data Preview](./docs/screenshots/dataset-profiler.png)

### 2. Multi-Model Comparison Leaderboard
Toggle **Compare Models** in `3. Train` to benchmark up to 5 compatible algorithms on the exact same train/test split and preprocessing pipeline. Click any row in the ranked leaderboard to inspect its individual diagnostics, zoom/pan scatter plots, and feature drivers.

![Multi-Model Comparison leaderboard on housing_prices.csv comparing Ridge, Linear Regression, HistGradientBoosting, and Random Forest with Test R2 bar chart and Actual vs Predicted / Residuals plots](./docs/screenshots/model-comparison.png)

### 3. Unsupervised Clustering & 2D PCA Projection
Set the target column to `None (Unsupervised)` to unlock K-Means, DBSCAN, Agglomerative Clustering, and PCA. Strata reports Silhouette Score, Davies-Bouldin Index, cluster counts, and noise points alongside a zoomable/pannable **2D PCA Cluster Projection** and cluster distribution breakdown.

![Unsupervised K-Means clustering on customer_segments.csv showing Silhouette and Davies-Bouldin KPIs, 2D PCA Cluster Projection scatter plot, and cluster distribution bars](./docs/screenshots/clustering-pca.png)

### 4. Live Test Predictions, Python Export & `.joblib` Download
Every trained model includes a dynamically generated **Test Prediction** form pre-filled with realistic median/mode defaults (handling unseen categories and missing values gracefully), an **Export Python Code** tab with a standalone reproducible script, and one-click `.joblib` pipeline download.

![Test Prediction tab showing dynamically generated feature inputs, live predicted class output, and class probability bars](./docs/screenshots/predict-and-export.png)

---

## Supported Tasks, Algorithms & Pipeline Options

Strata ships with **19 pure `scikit-learn` algorithms** dynamically filtered by the inferred task:

| Task | Supported Algorithms | Primary Diagnostics & Metrics |
| :--- | :--- | :--- |
| **Regression** | Linear Regression, Ridge Regression, Lasso Regression, Decision Tree Regressor, Random Forest Regressor, Gradient Boosting (`HistGradientBoostingRegressor`), Support Vector Regressor (SVR), KNN Regressor | Test R², RMSE, MAE, MAPE, Train R², CV Mean ± Std, Actual vs. Predicted scatter, Residuals vs. Predicted scatter, Feature Importance / Coefficients |
| **Classification** *(Binary & Multiclass)* | Logistic Regression, Decision Tree Classifier, Random Forest Classifier, Gradient Boosting (`HistGradientBoostingClassifier`), Support Vector Classifier (`SVC` with `probability=True`), KNN Classifier, Gaussian Naive Bayes | Test Accuracy, F1 (binary/weighted), Precision, Recall, ROC-AUC, Train Accuracy, CV Mean ± Std, Confusion Matrix heatmap, per-class Classification Report, ROC Curve (binary or macro OvR) |
| **Clustering / Unsupervised** | K-Means Clustering, DBSCAN, Agglomerative Clustering, PCA Projection | Silhouette Score, Davies-Bouldin Index, Cluster Count, Noise Points (DBSCAN), Explained Variance Ratio (PCA), 2D PCA Scatter Projection, Cluster Distribution |

<details>
<summary><strong>Expand full list of Cleaning, Preprocessing, Validation & Hyperparameter Controls</strong></summary>

#### Data Cleaning & Feature Preparation (`2. Prep`)
- **Feature Selection:** Per-column checkboxes with `Recommended` (auto-unchecks `id_like` and `constant` columns) and `All` quick selectors.
- **Numeric Imputation:** `median` (default) · `mean` · `constant_zero` (`0`) · `drop_rows`
- **Categorical Imputation:** `most_frequent` (default) · `constant_missing` (`"missing"`) · `drop_rows`
- **Categorical Encoding:** `one_hot` (`handle_unknown="ignore"`, dense output) · `ordinal` (`unknown_value=-1`, auto-suggested for high-cardinality columns)
- **Numeric Scaling:** `standard` (`StandardScaler`) · `minmax` (`MinMaxScaler`) · `robust` (`RobustScaler`) · `none`
- **Outlier Handling:** Optional **IQR Outlier Clipping** (`1.5 × IQR` bounds via custom `IQRClipper(BaseEstimator, TransformerMixin)` fit strictly on training rows)
- **Deduplication:** Optional **Drop exact duplicate rows** prior to splitting

#### Validation & Split Settings (`3. Train`)
- **Train / Test Split:** Slider from `60%` to `90%` (default `80% / 20%`)
- **Stratify Target:** Toggle for classification tasks (with automatic graceful fallback if a class has `< 2` rows)
- **Cross-Validation Folds:** `None`, `3x`, `5x`, or `10x` (`KFold` for regression, `StratifiedKFold` for classification, run on `X_train` with the full leak-free `Pipeline`)
- **Random Seed:** Configurable integer seed (default `42`)

#### Contextual Per-Algorithm Hyperparameters (`3. Train`)
- **Ridge / Lasso:** `alpha`
- **Logistic Regression:** `C`, `max_iter`, `class_weight` (`none` | `balanced`)
- **Decision Tree (Reg / Clf):** `max_depth`, `min_samples_split`, `criterion`, `class_weight` (clf)
- **Random Forest (Reg / Clf):** `n_estimators`, `max_depth`, `min_samples_split`, `max_features` (`sqrt` | `log2` | `all`), `class_weight` (clf)
- **HistGradientBoosting (Reg / Clf):** `max_iter`, `learning_rate`, `max_depth`, `l2_regularization`
- **SVR / SVC:** `C`, `kernel` (`rbf` | `linear` | `poly`), `gamma` (`scale` | `auto`), `class_weight` (SVC)
- **KNN (Reg / Clf):** `n_neighbors`, `weights` (`uniform` | `distance`)
- **K-Means:** `n_clusters` · **DBSCAN:** `eps`, `min_samples` · **Agglomerative:** `n_clusters`, `linkage` (`ward` | `complete` | `average` | `single`) · **PCA:** `n_components`

</details>

---

## Architecture & Anti-Leakage Pipeline

Strata is organized as a clean two-package monorepo:
- **`frontend/` (Vite + React + TypeScript + Tailwind CSS + Recharts):** Manages workspace state, CSV drag-and-drop, column health tables, paginated CSV Explorer, interactive zoom/pan/fullscreen Recharts diagnostics, live prediction UI, and code/model export.
- **`backend/` (FastAPI + Pydantic v2 + pandas + scikit-learn + joblib):** Handles CSV parsing and profiling, offline sample generation, leak-free `ColumnTransformer` + `Pipeline` training in FastAPI's worker threadpool, permutation/tree/linear feature importance, standalone Python code synthesis, and `.joblib` serialization.

```mermaid
flowchart LR
    A["CSV Upload / 3 Built-in Samples"] --> B["Column Profiler & Smart Warnings"]
    B --> C["Target & Task Inference"]
    C --> D["Train / Test Split (Supervised)"]
    D --> E["Leak-Free ColumnTransformer + Pipeline"]
    E --> F["Evaluation KPIs & Overfitting Check"]
    E --> G["Interactive Recharts Diagnostics"]
    E --> H["Live Predict, Python Code & .joblib Export"]
```

> **Anti-Leakage Guarantee:** Imputers, `IQRClipper`, scalers, and encoders are never fit on the full dataset. All transformations are nested inside a `scikit-learn` `Pipeline` fit exclusively on `X_train` (and independently inside each cross-validation fold).

---

## Getting Started (Local Development)

### Prerequisites
- **Python 3.11+**
- **Node.js 18+** (with `npm`)

### 1. Start the Backend (`http://127.0.0.1:8000`)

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

### 2. Start the Frontend (`http://localhost:5173`)

Open a second terminal at the project root:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** in your browser. Vite automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

> **Quick Start Tip:** Strata loads `housing_prices.csv` automatically on first launch and includes 3 deterministic offline sample datasets in the **Samples** menu (`housing_prices.csv` for Regression, `customer_churn.csv` for imbalanced Binary Classification, and `customer_segments.csv` for Clustering)—so you can test every workflow immediately without searching for a CSV.

### Running Backend Smoke Tests
```powershell
# Windows (PowerShell, from project root)
$env:PYTHONPATH="backend"; backend\.venv\Scripts\python.exe backend\tests\test_smoke.py
```
```bash
# macOS / Linux (from project root)
PYTHONPATH=backend backend/.venv/bin/python backend/tests/test_smoke.py
```

---

## Self-Hosting & Configuration

Copy `.env.example` to `.env` if you need custom environment values:

| Variable | Scope | Default | Description |
| :--- | :--- | :--- | :--- |
| `ALLOWED_ORIGINS` | Backend | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated list of allowed CORS origins. |
| `VITE_API_BASE_URL` | Frontend | `""` (empty) | Optional API origin. Leave empty for Vite dev proxy or same-origin Nginx/Docker reverse proxy deployments. |
| `MAX_UPLOAD_BYTES` | Backend (`profiler.py`) | `25 MB` (`26,214,400` bytes) | Safe CSV upload size limit enforced before parsing. |

### Building for Production
1. Build the static frontend bundle:
   ```bash
   cd frontend
   npm run build
   ```
   This outputs optimized assets into `frontend/dist/`.
2. Serve `frontend/dist/` via Nginx (or Caddy/Docker) and reverse-proxy `/api/*` to Uvicorn running on `127.0.0.1:8000`.
3. **Important Worker Note:** Uploaded datasets (max 15) and trained pipelines (max 30) are stored in bounded in-memory LRU caches (`backend/app/store.py`). Run Uvicorn with a **single worker** (`--workers 1`) unless you replace `store.py` with shared storage (e.g., Redis + disk/S3).

---

## API Reference

All endpoints live under `/api` (interactive OpenAPI docs available at `http://127.0.0.1:8000/docs` when running locally):

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Health check returning `{"status": "ok", "service": "strata-backend"}`. |
| `GET` | `/api/samples` | List the 3 built-in offline sample datasets. |
| `POST` | `/api/samples/{sample_id}/load` | Generate/load a built-in sample dataset and return its full profile. |
| `POST` | `/api/datasets/upload` | Upload a `.csv` file (`multipart/form-data`, max 25 MB) and profile every column. |
| `GET` | `/api/datasets/{dataset_id}` | Fetch the profile for an existing in-memory dataset. |
| `GET` | `/api/datasets/{dataset_id}/rows` | Paginated, searchable, sortable rows + `raw_csv_chunk` for the CSV Explorer. |
| `GET` | `/api/datasets/{dataset_id}/csv` | Stream the full dataset as a downloadable `.csv` file. |
| `POST` | `/api/datasets/{dataset_id}/infer-task` | Infer task type, override options, and target warnings (`class_imbalance`) for a target column. |
| `GET` | `/api/algorithms` | List supported algorithms and hyperparameter specs (optionally filtered by `?task_type=`). |
| `POST` | `/api/train` | Train 1–5 compatible models inside leak-free pipelines and return KPIs, charts, feature drivers, and Python code. |
| `POST` | `/api/models/{model_id}/predict` | Run live single-row inference (plus class probabilities) on a trained pipeline. |
| `GET` | `/api/models/{model_id}/download` | Download the fitted `scikit-learn` `Pipeline` as a `.joblib` file. |

<details>
<summary><strong>Sample <code>POST /api/train</code> Request &amp; Response</strong></summary>

**Request:**
```json
{
  "dataset_id": "sample_housing_prices",
  "target_column": "sale_price",
  "task_type": "regression",
  "compare_mode": false,
  "algorithms": ["random_forest_reg"],
  "hyperparams": {
    "random_forest_reg": { "n_estimators": 120, "max_depth": 12, "max_features": "sqrt" }
  },
  "prep": {
    "selected_features": ["sqft", "bedrooms", "bathrooms", "lot_sqft", "year_built", "garage_cars", "neighborhood", "condition", "has_pool"],
    "numeric_imputation": "median",
    "categorical_imputation": "most_frequent",
    "categorical_encoding": "one_hot",
    "numeric_scaling": "standard",
    "clip_outliers": true,
    "drop_duplicates": false
  },
  "validation": {
    "train_size": 0.8,
    "stratify": false,
    "cv_folds": 5,
    "random_seed": 42
  }
}
```

**Response (abbreviated):**
```json
{
  "task_type": "regression",
  "compare_mode": false,
  "leaderboard": [
    {
      "rank": 1,
      "model_id": "mdl_9a2c4f1e0b",
      "algorithm_id": "random_forest_reg",
      "algorithm_name": "Random Forest Regressor",
      "primary_metric_name": "Test R²",
      "primary_metric_value": 0.8741,
      "train_time_ms": 482.4
    }
  ],
  "results": [
    {
      "model_id": "mdl_9a2c4f1e0b",
      "metrics": {
        "test_r2": 0.8741,
        "rmse": 48912.3,
        "mae": 37410.1,
        "mape": 6.21,
        "train_r2": 0.9784,
        "cv_mean": 0.8692,
        "cv_std": 0.0184
      },
      "regression_charts": { "actual_vs_predicted": ["..."], "residuals_vs_predicted": ["..."] },
      "feature_importance": [{ "feature": "sqft", "importance": 0.4812, "direction": "neutral" }],
      "python_code": "# Generated by Strata ML Workbench\n..."
    }
  ]
}
```

</details>

---

## Project Structure

```text
strata/
├── .env.example
├── .gitignore
├── README.md
├── docs/
│   └── screenshots/
│       ├── hero-dashboard.png
│       ├── dataset-profiler.png
│       ├── model-comparison.png
│       ├── clustering-pca.png
│       └── predict-and-export.png
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py          # FastAPI routes, CORS, CSV/joblib streaming
│   │   ├── profiler.py      # CSV parser, type inference, stats & smart warnings
│   │   ├── samples.py       # 3 deterministic offline sample generators
│   │   ├── schemas.py       # Pydantic v2 request/response models
│   │   ├── store.py         # Bounded in-memory LRU stores (datasets & models)
│   │   └── trainer.py       # Leak-free Pipeline builder, 19 algos, charts & codegen
│   └── tests/
│       └── test_smoke.py    # End-to-end API smoke test suite
└── frontend/
    ├── index.html
    ├── package.json
    ├── postcss.config.js
    ├── tailwind.config.js
    ├── tsconfig.json
    ├── vite.config.ts
    └── src/
        ├── App.tsx
        ├── api.ts
        ├── index.css
        ├── main.tsx
        ├── types.ts
        └── components/
            ├── ConfigRail.tsx         # 3-tab rail (1. Data, 2. Prep, 3. Train)
            ├── CsvExplorerView.tsx    # Paginated, searchable, sortable table & raw CSV
            ├── DatasetProfileView.tsx # KPIs, Smart Warnings, Column Health & preview
            ├── ModelOutputView.tsx    # Leaderboard, zoom/pan/fullscreen charts & export
            └── TopBar.tsx             # Brand, dataset pill, Samples & Upload CSV
```

---

## Troubleshooting & Limitations

- **CSV Size & Memory:** Uploads are capped at **25 MB** and kept in memory (`max 15` uploaded datasets, `max 30` trained models). Very wide datasets with many high-cardinality string columns can expand quickly under One-Hot encoding—switch **Categorical Encoding** to `ordinal` or uncheck ID-like columns in `2. Prep`.
- **Class Imbalance:** When Strata flags `class_imbalance` (<15% minority class), keep **Stratify target** enabled, evaluate with **F1** and **ROC-AUC** instead of raw Accuracy, and set `class_weight="balanced"` on supported classifiers.
- **Transductive Clustering & Live Predict:** `DBSCAN` and `Agglomerative Clustering` do not implement `.predict()` on unseen single rows; use **K-Means** or **PCA** when you need live inference in the Test Prediction tab.
- **Port Conflicts:** If ports `8000` or `5173` are in use, start Uvicorn on another port (e.g., `--port 8001`) and update the proxy target in `frontend/vite.config.ts` (or set `VITE_API_BASE_URL`).
- **Windows PowerShell Execution Policy:** If `npm` is blocked by PowerShell script policy, run `npm.cmd install` and `npm.cmd run dev` instead.

---

## Contributing & License

Contributions are welcome! Fork the repository, create a feature branch, run the backend smoke tests (`backend/tests/test_smoke.py`) and `npm run build` inside `frontend/` before opening a pull request.

This project is open source; add a `LICENSE` file (e.g., MIT) at the repository root before publishing.
