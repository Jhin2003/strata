from __future__ import annotations

import io
import math
from typing import Any, Optional

import numpy as np
import pandas as pd

from .schemas import (
    ColumnProfile,
    ColumnWarning,
    DatasetProfileResponse,
    InferredType,
    TaskInferenceResponse,
    TaskType,
    TopCategory,
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
BOOLEAN_STRINGS = {"true", "false", "yes", "no", "y", "n", "0", "1"}


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, 6)
    except (TypeError, ValueError):
        return None


def parse_csv_bytes(raw: bytes, filename: str) -> pd.DataFrame:
    if not raw or len(raw.strip()) == 0:
        raise ValueError("Uploaded CSV file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB safety limit."
        )

    last_err: Optional[Exception] = None
    df: Optional[pd.DataFrame] = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            break
        except Exception as exc:
            last_err = exc

    if df is None:
        raise ValueError(f"Could not parse CSV file '{filename}': {last_err}")

    if df.empty or len(df.columns) == 0:
        raise ValueError("CSV contains no data rows or columns.")
    if len(df) < 5:
        raise ValueError("Dataset must contain at least 5 rows for analysis and modeling.")

    # Clean column names: strip whitespace and deduplicate blank/duplicate headers
    cleaned_cols: list[str] = []
    seen: dict[str, int] = {}
    for idx, col in enumerate(df.columns):
        base = str(col).strip() or f"column_{idx + 1}"
        if base in seen:
            seen[base] += 1
            cleaned_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            cleaned_cols.append(base)
    df.columns = cleaned_cols
    return df


def _is_datetime_series(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False

    non_null = series.dropna().astype(str).str.strip()
    if len(non_null) == 0:
        return False

    sample = non_null.head(50)
    # Require at least one date-like separator to avoid treating plain numbers as dates
    if not sample.str.contains(r"[-/:T]").mean() > 0.7:
        return False

    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.85


def _infer_column_type(series: pd.Series) -> InferredType:
    non_null = series.dropna()
    n_non_null = len(non_null)
    n_unique = int(non_null.nunique()) if n_non_null > 0 else 0

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_float_dtype(series):
        # Check if all non-null values are actually 0.0 / 1.0
        if n_unique == 2 and set(non_null.unique()).issubset({0.0, 1.0}):
            return "boolean"
        return "numeric"

    if pd.api.types.is_integer_dtype(series):
        if n_unique == 2 and set(non_null.unique()).issubset({0, 1}):
            return "boolean"
        if n_non_null >= 10 and (n_unique / n_non_null) > 0.95:
            return "id_like"
        return "numeric"

    if _is_datetime_series(series):
        return "datetime"

    # Object / string / category
    if n_non_null > 0:
        normalized = set(non_null.astype(str).str.strip().str.lower().unique())
        if len(normalized) == 2 and normalized.issubset(BOOLEAN_STRINGS):
            return "boolean"
        if n_non_null >= 10 and (n_unique / n_non_null) > 0.95:
            return "id_like"

    return "categorical"


def infer_task_for_target(
    df: pd.DataFrame, target_column: Optional[str]
) -> TaskInferenceResponse:
    if not target_column:
        return TaskInferenceResponse(
            target_column=None,
            inferred_task="clustering",
            can_override_task=False,
            allowed_override_tasks=["clustering"],
            target_warnings=[],
            class_distribution=None,
        )

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in dataset.")

    series = df[target_column].dropna()
    n_non_null = len(series)
    n_unique = int(series.nunique()) if n_non_null > 0 else 0

    inferred: TaskType
    can_override = False
    allowed: list[TaskType] = []

    is_bool = pd.api.types.is_bool_dtype(series)
    is_int = pd.api.types.is_integer_dtype(series)
    is_float = pd.api.types.is_float_dtype(series)

    if is_bool or not (is_int or is_float):
        inferred = "binary_classification" if n_unique <= 2 else "multiclass_classification"
        allowed = [inferred]
    elif is_int:
        if n_unique <= 2:
            inferred = "binary_classification"
            can_override = True
            allowed = ["binary_classification", "regression"]
        elif n_unique <= 15 and (n_non_null == 0 or n_unique / max(n_non_null, 1) < 0.08):
            inferred = "multiclass_classification"
            can_override = True
            allowed = ["multiclass_classification", "regression"]
        elif n_unique <= 20:
            inferred = "regression"
            can_override = True
            allowed = ["regression", "multiclass_classification"]
        else:
            inferred = "regression"
            allowed = ["regression"]
    else:
        # Float target
        if n_unique == 2 and set(series.unique()).issubset({0.0, 1.0}):
            inferred = "binary_classification"
            can_override = True
            allowed = ["binary_classification", "regression"]
        else:
            inferred = "regression"
            allowed = ["regression"]

    warnings: list[ColumnWarning] = []
    class_dist: Optional[list[TopCategory]] = None

    if inferred in ("binary_classification", "multiclass_classification") and n_non_null > 0:
        vc = series.astype(str).value_counts()
        class_dist = [
            TopCategory(
                value=str(k),
                count=int(v),
                pct=round(float(v) / n_non_null * 100, 2),
            )
            for k, v in vc.head(10).items()
        ]
        if len(vc) >= 2:
            smallest_pct = float(vc.min()) / n_non_null
            if smallest_pct < 0.15:
                smallest_label = str(vc.idxmin())
                warnings.append(
                    ColumnWarning(
                        code="class_imbalance",
                        severity="warning",
                        message=(
                            f"Class '{smallest_label}' makes up only "
                            f"{smallest_pct * 100:.1f}% of rows."
                        ),
                        recommendation=(
                            "Enable Stratified split, evaluate with F1/ROC-AUC, "
                            "and consider class_weight='balanced'."
                        ),
                    )
                )

    return TaskInferenceResponse(
        target_column=target_column,
        inferred_task=inferred,
        can_override_task=can_override,
        allowed_override_tasks=allowed,
        target_warnings=warnings,
        class_distribution=class_dist,
    )


def profile_dataframe(
    dataset_id: str,
    filename: str,
    df: pd.DataFrame,
    default_target: Optional[str] = None,
) -> DatasetProfileResponse:
    row_count = int(len(df))
    col_count = int(len(df.columns))
    duplicate_rows = int(df.duplicated().sum())
    memory_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 1)

    columns: list[ColumnProfile] = []

    for col_name in df.columns:
        series = df[col_name]
        inferred = _infer_column_type(series)
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / row_count * 100.0) if row_count > 0 else 0.0, 2)
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        sample_values = [str(v) for v in non_null.head(5).tolist()]

        warnings: list[ColumnWarning] = []
        recommended_drop = False

        if inferred == "id_like":
            recommended_drop = True
            warnings.append(
                ColumnWarning(
                    code="id_like",
                    severity="warning",
                    message=f"{unique_count} unique values (>95% unique non-float).",
                    recommendation="Likely an identifier. Auto-unchecked to prevent memorization.",
                )
            )

        if unique_count <= 1:
            recommended_drop = True
            warnings.append(
                ColumnWarning(
                    code="constant",
                    severity="warning",
                    message="Column has <=1 unique non-null value.",
                    recommendation="Provides zero predictive signal. Auto-unchecked by default.",
                )
            )

        if missing_pct > 40.0:
            warnings.append(
                ColumnWarning(
                    code="high_missing",
                    severity="warning",
                    message=f"{missing_pct:.1f}% of values are missing.",
                    recommendation="Consider dropping this column or using constant imputation.",
                )
            )

        if inferred == "categorical" and unique_count > 30:
            warnings.append(
                ColumnWarning(
                    code="high_cardinality",
                    severity="warning",
                    message=f"{unique_count} unique categories detected.",
                    recommendation="One-Hot encoding may explode dimensions. Prefer Ordinal encoding or drop.",
                )
            )

        num_min = num_max = num_mean = num_std = num_median = num_skew = None
        top_cats: Optional[list[TopCategory]] = None

        if inferred == "numeric" and len(non_null) > 0:
            numeric_vals = pd.to_numeric(non_null, errors="coerce").dropna()
            if len(numeric_vals) > 0:
                num_min = _safe_float(numeric_vals.min())
                num_max = _safe_float(numeric_vals.max())
                num_mean = _safe_float(numeric_vals.mean())
                num_std = _safe_float(numeric_vals.std()) if len(numeric_vals) > 1 else 0.0
                num_median = _safe_float(numeric_vals.median())
                num_skew = _safe_float(numeric_vals.skew()) if len(numeric_vals) > 2 else 0.0
        elif inferred in ("categorical", "boolean") and len(non_null) > 0:
            vc = non_null.astype(str).value_counts().head(5)
            n_nn = len(non_null)
            top_cats = [
                TopCategory(
                    value=str(k),
                    count=int(v),
                    pct=round(float(v) / n_nn * 100.0, 1),
                )
                for k, v in vc.items()
            ]

        columns.append(
            ColumnProfile(
                name=str(col_name),
                inferred_type=inferred,
                dtype=str(series.dtype),
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                sample_values=sample_values,
                min=num_min,
                max=num_max,
                mean=num_mean,
                std=num_std,
                median=num_median,
                skew=num_skew,
                top_categories=top_cats,
                warnings=warnings,
                recommended_drop=recommended_drop,
            )
        )

    # Preview rows (first 20 rows, JSON-safe)
    preview_df = df.head(20)
    preview_rows: list[dict[str, Any]] = []
    for _, row in preview_df.iterrows():
        record: dict[str, Any] = {}
        for col in df.columns:
            val = row[col]
            if pd.isna(val):
                record[str(col)] = None
            elif isinstance(val, (np.integer,)):
                record[str(col)] = int(val)
            elif isinstance(val, (np.floating,)):
                record[str(col)] = _safe_float(val)
            elif isinstance(val, (np.bool_,)):
                record[str(col)] = bool(val)
            else:
                record[str(col)] = str(val)
        preview_rows.append(record)

    # Pick default target if provided and valid
    resolved_target = default_target if (default_target and default_target in df.columns) else None
    task_info = infer_task_for_target(df, resolved_target)

    return DatasetProfileResponse(
        dataset_id=dataset_id,
        filename=filename,
        row_count=row_count,
        col_count=col_count,
        duplicate_rows=duplicate_rows,
        memory_kb=memory_kb,
        columns=columns,
        preview_rows=preview_rows,
        default_target=resolved_target,
        inferred_task=task_info.inferred_task,
        can_override_task=task_info.can_override_task,
        target_warnings=task_info.target_warnings,
    )
