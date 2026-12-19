from __future__ import annotations

import io
import os
from typing import Any, Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .profiler import infer_task_for_target, parse_csv_bytes, profile_dataframe
from .samples import SAMPLE_CATALOG, build_sample_dataset
from .schemas import (
    AlgorithmSpec,
    DatasetProfileResponse,
    DatasetRowsResponse,
    PredictRequest,
    PredictResponse,
    SampleDatasetInfo,
    TaskInferenceRequest,
    TaskInferenceResponse,
    TaskType,
    TrainRequest,
    TrainResponse,
)
from .store import store
from .trainer import get_algorithms, run_prediction, run_training

app = FastAPI(
    title="Strata ML Workbench API",
    version="1.0.0",
    description="Local-first, zero-API-key machine learning workbench powered by scikit-learn.",
)

raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "strata-backend"}


@app.get("/api/samples", response_model=list[SampleDatasetInfo])
def list_samples() -> list[SampleDatasetInfo]:
    return SAMPLE_CATALOG


@app.post("/api/samples/{sample_id}/load", response_model=DatasetProfileResponse)
def load_sample(sample_id: str) -> DatasetProfileResponse:
    try:
        info, df = build_sample_dataset(sample_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Sample dataset '{sample_id}' not found.")

    ds_id = f"sample_{sample_id}"
    record = store.save_dataset(
        filename=info.filename,
        df=df,
        default_target=info.default_target,
        dataset_id=ds_id,
        is_sample=True,
    )
    return profile_dataframe(
        dataset_id=record.dataset_id,
        filename=record.filename,
        df=record.df,
        default_target=record.default_target,
    )


@app.post("/api/datasets/upload", response_model=DatasetProfileResponse)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetProfileResponse:
    filename = file.filename or "dataset.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=422, detail="Only .csv files are supported.")

    raw = await file.read()
    try:
        df = parse_csv_bytes(raw, filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    record = store.save_dataset(filename=filename, df=df, default_target=None, is_sample=False)
    return profile_dataframe(
        dataset_id=record.dataset_id,
        filename=record.filename,
        df=record.df,
        default_target=None,
    )


@app.get("/api/datasets/{dataset_id}", response_model=DatasetProfileResponse)
def get_dataset_profile(dataset_id: str) -> DatasetProfileResponse:
    record = store.get_dataset(dataset_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found or evicted from memory. Please re-upload or select a sample.",
        )
    return profile_dataframe(
        dataset_id=record.dataset_id,
        filename=record.filename,
        df=record.df,
        default_target=record.default_target,
    )


@app.get("/api/datasets/{dataset_id}/rows", response_model=DatasetRowsResponse)
def get_dataset_rows(
    dataset_id: str,
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
    search: Optional[str] = Query(default=None),
    sort_by: Optional[str] = Query(default=None),
    sort_dir: Literal["asc", "desc"] = Query(default="asc"),
) -> DatasetRowsResponse:
    record = store.get_dataset(dataset_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found or evicted from memory. Please re-upload or select a sample.",
        )

    df = record.df
    total_rows = int(len(df))
    view_df = df

    if search and search.strip():
        needle = search.strip().lower()
        mask = pd.Series(False, index=view_df.index)
        for col in view_df.columns:
            mask |= view_df[col].astype(str).str.lower().str.contains(needle, regex=False, na=False)
        view_df = view_df.loc[mask]

    if sort_by and sort_by in view_df.columns:
        view_df = view_df.sort_values(
            by=sort_by,
            ascending=(sort_dir == "asc"),
            na_position="last",
            kind="mergesort",
        )

    filtered_rows = int(len(view_df))
    page_df = view_df.iloc[offset : offset + limit]

    rows: list[dict[str, Any]] = []
    for _, row in page_df.iterrows():
        rec: dict[str, Any] = {}
        for col in page_df.columns:
            val = row[col]
            if pd.isna(val):
                rec[str(col)] = None
            elif isinstance(val, (np.integer,)):
                rec[str(col)] = int(val)
            elif isinstance(val, (np.floating,)):
                f = float(val)
                rec[str(col)] = None if (np.isnan(f) or np.isinf(f)) else round(f, 6)
            elif isinstance(val, (np.bool_,)):
                rec[str(col)] = bool(val)
            else:
                rec[str(col)] = str(val)
        rows.append(rec)

    raw_csv_chunk = page_df.to_csv(index=False)

    return DatasetRowsResponse(
        dataset_id=record.dataset_id,
        filename=record.filename,
        total_rows=total_rows,
        filtered_rows=filtered_rows,
        offset=offset,
        limit=limit,
        columns=[str(c) for c in df.columns],
        rows=rows,
        raw_csv_chunk=raw_csv_chunk,
    )


@app.get("/api/datasets/{dataset_id}/csv")
def download_dataset_csv(dataset_id: str) -> StreamingResponse:
    record = store.get_dataset(dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    csv_bytes = record.df.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{record.filename}"'},
    )


@app.post("/api/datasets/{dataset_id}/infer-task", response_model=TaskInferenceResponse)
def infer_dataset_task(
    dataset_id: str, payload: TaskInferenceRequest
) -> TaskInferenceResponse:
    record = store.get_dataset(dataset_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    try:
        return infer_task_for_target(record.df, payload.target_column)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/algorithms", response_model=list[AlgorithmSpec])
def list_algorithms(
    task_type: Optional[TaskType] = Query(default=None),
) -> list[AlgorithmSpec]:
    return get_algorithms(task_type)


@app.post("/api/train", response_model=TrainResponse)
def train_model(payload: TrainRequest) -> TrainResponse:
    """Synchronous FastAPI route so scikit-learn runs in the worker threadpool."""
    record = store.get_dataset(payload.dataset_id)
    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found or evicted from memory. Please re-upload or select a sample.",
        )
    try:
        return run_training(record, payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}")


@app.post("/api/models/{model_id}/predict", response_model=PredictResponse)
def predict_single(model_id: str, payload: PredictRequest) -> PredictResponse:
    model = store.get_model(model_id)
    if model is None:
        raise HTTPException(
            status_code=404,
            detail="Trained model not found or evicted from memory. Please retrain.",
        )
    try:
        prediction, probabilities = run_prediction(model, payload.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    return PredictResponse(
        model_id=model_id,
        task_type=model.task_type,  # type: ignore[arg-type]
        prediction=prediction,
        probabilities=probabilities,
    )


@app.get("/api/models/{model_id}/download")
def download_model(model_id: str) -> StreamingResponse:
    model = store.get_model(model_id)
    if model is None:
        raise HTTPException(status_code=404, detail="Trained model not found.")

    buffer = io.BytesIO()
    joblib.dump(model.pipeline, buffer)
    buffer.seek(0)
    safe_name = f"strata_{model.algorithm_id}_{model.model_id}.joblib"
    return StreamingResponse(
        buffer,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )
