from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


InferredType = Literal["numeric", "categorical", "boolean", "datetime", "id_like"]
TaskType = Literal[
    "regression",
    "binary_classification",
    "multiclass_classification",
    "clustering",
]
WarningSeverity = Literal["info", "warning", "error"]
WarningCode = Literal[
    "id_like",
    "constant",
    "high_missing",
    "high_cardinality",
    "class_imbalance",
]


class ColumnWarning(BaseModel):
    code: WarningCode
    severity: WarningSeverity
    message: str
    recommendation: str


class TopCategory(BaseModel):
    value: str
    count: int
    pct: float


class ColumnProfile(BaseModel):
    name: str
    inferred_type: InferredType
    dtype: str
    missing_count: int
    missing_pct: float
    unique_count: int
    sample_values: list[str]
    min: Optional[float] = None
    max: Optional[float] = None
    mean: Optional[float] = None
    std: Optional[float] = None
    median: Optional[float] = None
    skew: Optional[float] = None
    top_categories: Optional[list[TopCategory]] = None
    warnings: list[ColumnWarning] = Field(default_factory=list)
    recommended_drop: bool = False


class DatasetProfileResponse(BaseModel):
    dataset_id: str
    filename: str
    row_count: int
    col_count: int
    duplicate_rows: int
    memory_kb: float
    columns: list[ColumnProfile]
    preview_rows: list[dict[str, Any]]
    default_target: Optional[str] = None
    inferred_task: TaskType = "clustering"
    can_override_task: bool = False
    target_warnings: list[ColumnWarning] = Field(default_factory=list)


class SampleDatasetInfo(BaseModel):
    id: str
    name: str
    filename: str
    task_label: str
    description: str
    default_target: Optional[str] = None


class TaskInferenceRequest(BaseModel):
    target_column: Optional[str] = None


class TaskInferenceResponse(BaseModel):
    target_column: Optional[str] = None
    inferred_task: TaskType
    can_override_task: bool
    allowed_override_tasks: list[TaskType] = Field(default_factory=list)
    target_warnings: list[ColumnWarning] = Field(default_factory=list)
    class_distribution: Optional[list[TopCategory]] = None


class HyperparamSpec(BaseModel):
    name: str
    label: str
    type: Literal["int", "float", "select", "int_or_none"]
    default: Any
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    options: Optional[list[Any]] = None
    tooltip: str


class AlgorithmSpec(BaseModel):
    id: str
    name: str
    family: str
    tasks: list[TaskType]
    needs_scaling_hint: bool
    supports_probabilities: bool = False
    description: str
    hyperparams: list[HyperparamSpec] = Field(default_factory=list)


class PrepConfig(BaseModel):
    selected_features: list[str]
    numeric_imputation: Literal["median", "mean", "constant_zero", "drop_rows"] = "median"
    categorical_imputation: Literal["most_frequent", "constant_missing", "drop_rows"] = "most_frequent"
    categorical_encoding: Literal["one_hot", "ordinal"] = "one_hot"
    numeric_scaling: Literal["standard", "minmax", "robust", "none"] = "standard"
    clip_outliers: bool = False
    drop_duplicates: bool = False


class ValidationConfig(BaseModel):
    train_size: float = Field(default=0.8, ge=0.6, le=0.9)
    stratify: bool = True
    cv_folds: Optional[Literal[3, 5, 10]] = None
    random_seed: int = Field(default=42, ge=0, le=999999)


class TrainRequest(BaseModel):
    dataset_id: str
    target_column: Optional[str] = None
    task_type: TaskType
    compare_mode: bool = False
    algorithms: list[str] = Field(min_length=1, max_length=5)
    hyperparams: dict[str, dict[str, Any]] = Field(default_factory=dict)
    prep: PrepConfig
    validation: ValidationConfig = Field(default_factory=ValidationConfig)


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float
    direction: Optional[Literal["positive", "negative", "neutral"]] = "neutral"


class ActualVsPredictedPoint(BaseModel):
    actual: float
    predicted: float


class ResidualPoint(BaseModel):
    predicted: float
    residual: float


class RegressionCharts(BaseModel):
    actual_vs_predicted: list[ActualVsPredictedPoint]
    residuals_vs_predicted: list[ResidualPoint]
    min_val: float
    max_val: float


class ClassificationReportRow(BaseModel):
    label: str
    precision: float
    recall: float
    f1: float
    support: int


class RocCurveData(BaseModel):
    points: list[dict[str, float]]
    auc: float
    mode: Literal["binary", "macro_ovr"]


class ClassificationCharts(BaseModel):
    confusion_matrix: list[list[int]]
    labels: list[str]
    classification_report: list[ClassificationReportRow]
    roc_curve: Optional[RocCurveData] = None


class ClusterPoint2D(BaseModel):
    x: float
    y: float
    cluster: str


class ClusterDistributionRow(BaseModel):
    cluster: str
    count: int
    pct: float


class ClusteringCharts(BaseModel):
    scatter_2d: list[ClusterPoint2D]
    cluster_distribution: list[ClusterDistributionRow]
    x_label: str = "PC1"
    y_label: str = "PC2"


class FeatureInputSpec(BaseModel):
    name: str
    kind: Literal["numeric", "categorical"]
    default_value: Any
    options: Optional[list[str]] = None


class SingleModelResult(BaseModel):
    model_id: str
    algorithm_id: str
    algorithm_name: str
    task_type: TaskType
    train_time_ms: float
    rows_used: int
    train_rows: int
    test_rows: int
    metrics: dict[str, Optional[float]]
    primary_metric_name: str
    primary_metric_value: Optional[float]
    overfitting_warning: Optional[str] = None
    regression_charts: Optional[RegressionCharts] = None
    classification_charts: Optional[ClassificationCharts] = None
    clustering_charts: Optional[ClusteringCharts] = None
    feature_importance: list[FeatureImportanceItem] = Field(default_factory=list)
    importance_method: Optional[str] = None
    feature_inputs: list[FeatureInputSpec] = Field(default_factory=list)
    python_code: str
    notes: list[str] = Field(default_factory=list)


class LeaderboardEntry(BaseModel):
    rank: int
    model_id: str
    algorithm_id: str
    algorithm_name: str
    primary_metric_name: str
    primary_metric_value: Optional[float]
    metrics: dict[str, Optional[float]]
    train_time_ms: float


class TrainResponse(BaseModel):
    task_type: TaskType
    compare_mode: bool
    leaderboard: list[LeaderboardEntry]
    results: list[SingleModelResult]


class PredictRequest(BaseModel):
    features: dict[str, Any]


class PredictResponse(BaseModel):
    model_id: str
    task_type: TaskType
    prediction: Any
    probabilities: Optional[dict[str, float]] = None


class DatasetRowsResponse(BaseModel):
    dataset_id: str
    filename: str
    total_rows: int
    filtered_rows: int
    offset: int
    limit: int
    columns: list[str]
    rows: list[dict[str, Any]]
    raw_csv_chunk: str
