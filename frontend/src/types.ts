export type InferredType = "numeric" | "categorical" | "boolean" | "datetime" | "id_like";

export type TaskType =
  | "regression"
  | "binary_classification"
  | "multiclass_classification"
  | "clustering";

export interface ColumnWarning {
  code: "id_like" | "constant" | "high_missing" | "high_cardinality" | "class_imbalance";
  severity: "info" | "warning" | "error";
  message: string;
  recommendation: string;
}

export interface TopCategory {
  value: string;
  count: number;
  pct: number;
}

export interface ColumnProfile {
  name: string;
  inferred_type: InferredType;
  dtype: string;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  sample_values: string[];
  min: number | null;
  max: number | null;
  mean: number | null;
  std: number | null;
  median: number | null;
  skew: number | null;
  top_categories: TopCategory[] | null;
  warnings: ColumnWarning[];
  recommended_drop: boolean;
}

export interface DatasetProfile {
  dataset_id: string;
  filename: string;
  row_count: number;
  col_count: number;
  duplicate_rows: number;
  memory_kb: number;
  columns: ColumnProfile[];
  preview_rows: Record<string, string | number | boolean | null>[];
  default_target: string | null;
  inferred_task: TaskType;
  can_override_task: boolean;
  target_warnings: ColumnWarning[];
}

export interface SampleDatasetInfo {
  id: string;
  name: string;
  filename: string;
  task_label: string;
  description: string;
  default_target: string | null;
}

export interface TaskInferenceResponse {
  target_column: string | null;
  inferred_task: TaskType;
  can_override_task: boolean;
  allowed_override_tasks: TaskType[];
  target_warnings: ColumnWarning[];
  class_distribution: TopCategory[] | null;
}

export interface HyperparamSpec {
  name: string;
  label: string;
  type: "int" | "float" | "select" | "int_or_none";
  default: string | number | null;
  min: number | null;
  max: number | null;
  step: number | null;
  options: (string | number)[] | null;
  tooltip: string;
}

export interface AlgorithmSpec {
  id: string;
  name: string;
  family: string;
  tasks: TaskType[];
  needs_scaling_hint: boolean;
  supports_probabilities: boolean;
  description: string;
  hyperparams: HyperparamSpec[];
}

export interface PrepConfig {
  selected_features: string[];
  numeric_imputation: "median" | "mean" | "constant_zero" | "drop_rows";
  categorical_imputation: "most_frequent" | "constant_missing" | "drop_rows";
  categorical_encoding: "one_hot" | "ordinal";
  numeric_scaling: "standard" | "minmax" | "robust" | "none";
  clip_outliers: boolean;
  drop_duplicates: boolean;
}

export interface ValidationConfig {
  train_size: number;
  stratify: boolean;
  cv_folds: 3 | 5 | 10 | null;
  random_seed: number;
}

export interface TrainRequest {
  dataset_id: string;
  target_column: string | null;
  task_type: TaskType;
  compare_mode: boolean;
  algorithms: string[];
  hyperparams: Record<string, Record<string, string | number | null>>;
  prep: PrepConfig;
  validation: ValidationConfig;
}

export interface FeatureImportanceItem {
  feature: string;
  importance: number;
  direction: "positive" | "negative" | "neutral";
}

export interface RegressionCharts {
  actual_vs_predicted: { actual: number; predicted: number }[];
  residuals_vs_predicted: { predicted: number; residual: number }[];
  min_val: number;
  max_val: number;
}

export interface ClassificationReportRow {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface RocCurveData {
  points: { fpr: number; tpr: number }[];
  auc: number;
  mode: "binary" | "macro_ovr";
}

export interface ClassificationCharts {
  confusion_matrix: number[][];
  labels: string[];
  classification_report: ClassificationReportRow[];
  roc_curve: RocCurveData | null;
}

export interface ClusteringCharts {
  scatter_2d: { x: number; y: number; cluster: string }[];
  cluster_distribution: { cluster: string; count: number; pct: number }[];
  x_label: string;
  y_label: string;
}

export interface FeatureInputSpec {
  name: string;
  kind: "numeric" | "categorical";
  default_value: string | number;
  options: string[] | null;
}

export interface SingleModelResult {
  model_id: string;
  algorithm_id: string;
  algorithm_name: string;
  task_type: TaskType;
  train_time_ms: number;
  rows_used: number;
  train_rows: number;
  test_rows: number;
  metrics: Record<string, number | null>;
  primary_metric_name: string;
  primary_metric_value: number | null;
  overfitting_warning: string | null;
  regression_charts: RegressionCharts | null;
  classification_charts: ClassificationCharts | null;
  clustering_charts: ClusteringCharts | null;
  feature_importance: FeatureImportanceItem[];
  importance_method: string | null;
  feature_inputs: FeatureInputSpec[];
  python_code: string;
  notes: string[];
}

export interface LeaderboardEntry {
  rank: number;
  model_id: string;
  algorithm_id: string;
  algorithm_name: string;
  primary_metric_name: string;
  primary_metric_value: number | null;
  metrics: Record<string, number | null>;
  train_time_ms: number;
}

export interface TrainResponse {
  task_type: TaskType;
  compare_mode: boolean;
  leaderboard: LeaderboardEntry[];
  results: SingleModelResult[];
}

export interface PredictResponse {
  model_id: string;
  task_type: TaskType;
  prediction: string | number | Record<string, number>;
  probabilities: Record<string, number> | null;
}

export interface DatasetRowsResponse {
  dataset_id: string;
  filename: string;
  total_rows: number;
  filtered_rows: number;
  offset: number;
  limit: number;
  columns: string[];
  rows: Record<string, string | number | boolean | null>[];
  raw_csv_chunk: string;
}
