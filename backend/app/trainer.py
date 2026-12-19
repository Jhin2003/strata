from __future__ import annotations

import math
import time
import uuid
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
    label_binarize,
)
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .schemas import (
    ActualVsPredictedPoint,
    AlgorithmSpec,
    ClassificationCharts,
    ClassificationReportRow,
    ClusterDistributionRow,
    ClusteringCharts,
    ClusterPoint2D,
    FeatureImportanceItem,
    FeatureInputSpec,
    HyperparamSpec,
    LeaderboardEntry,
    PrepConfig,
    RegressionCharts,
    ResidualPoint,
    RocCurveData,
    SingleModelResult,
    TaskType,
    TrainRequest,
    TrainResponse,
)
from .store import StoredDataset, StoredModel, store


class IQRClipper(BaseEstimator, TransformerMixin):
    """Leak-free IQR outlier clipper fit strictly on training data."""

    def __init__(self, factor: float = 1.5) -> None:
        self.factor = factor

    def fit(self, X: Any, y: Any = None) -> "IQRClipper":
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is None:
            return np.array([f"x{i}" for i in range(len(self.lower_))], dtype=object)
        return np.asarray(input_features, dtype=object)


def _safe_num(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Algorithm Registry
# ---------------------------------------------------------------------------

ALGORITHM_SPECS: list[AlgorithmSpec] = [
    # --- Regression ---
    AlgorithmSpec(
        id="linear_regression",
        name="Linear Regression",
        family="Linear",
        tasks=["regression"],
        needs_scaling_hint=True,
        description="Ordinary least squares baseline. Fast and directly interpretable.",
        hyperparams=[],
    ),
    AlgorithmSpec(
        id="ridge",
        name="Ridge Regression",
        family="Linear",
        tasks=["regression"],
        needs_scaling_hint=True,
        description="Linear regression with L2 regularization to curb coefficient variance.",
        hyperparams=[
            HyperparamSpec(
                name="alpha",
                label="Alpha (L2)",
                type="float",
                default=1.0,
                min=0.001,
                max=1000.0,
                step=0.1,
                tooltip="Regularization strength; higher values shrink coefficients more.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="lasso",
        name="Lasso Regression",
        family="Linear",
        tasks=["regression"],
        needs_scaling_hint=True,
        description="Linear regression with L1 regularization for sparse feature selection.",
        hyperparams=[
            HyperparamSpec(
                name="alpha",
                label="Alpha (L1)",
                type="float",
                default=1.0,
                min=0.001,
                max=1000.0,
                step=0.1,
                tooltip="L1 penalty strength; higher values zero out weak features.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="decision_tree_reg",
        name="Decision Tree Regressor",
        family="Tree",
        tasks=["regression"],
        needs_scaling_hint=False,
        description="Non-linear rule-based tree model. Prone to overfitting if unconstrained.",
        hyperparams=[
            HyperparamSpec(
                name="max_depth",
                label="Max Depth",
                type="int_or_none",
                default=8,
                min=1,
                max=40,
                step=1,
                tooltip="Maximum depth of the tree. Leave empty for unlimited depth.",
            ),
            HyperparamSpec(
                name="min_samples_split",
                label="Min Samples Split",
                type="int",
                default=2,
                min=2,
                max=50,
                step=1,
                tooltip="Minimum rows required to split an internal node.",
            ),
            HyperparamSpec(
                name="criterion",
                label="Criterion",
                type="select",
                default="squared_error",
                options=["squared_error", "friedman_mse", "absolute_error"],
                tooltip="Loss function used to measure split quality.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="random_forest_reg",
        name="Random Forest Regressor",
        family="Ensemble",
        tasks=["regression"],
        needs_scaling_hint=False,
        description="Bagged ensemble of decision trees. Strong default for tabular regression.",
        hyperparams=[
            HyperparamSpec(
                name="n_estimators",
                label="Trees",
                type="int",
                default=120,
                min=10,
                max=500,
                step=10,
                tooltip="Number of trees in the forest.",
            ),
            HyperparamSpec(
                name="max_depth",
                label="Max Depth",
                type="int_or_none",
                default=None,
                min=2,
                max=40,
                step=1,
                tooltip="Maximum depth per tree. Empty lets trees grow fully.",
            ),
            HyperparamSpec(
                name="min_samples_split",
                label="Min Samples Split",
                type="int",
                default=2,
                min=2,
                max=50,
                step=1,
                tooltip="Minimum rows required to split an internal node.",
            ),
            HyperparamSpec(
                name="max_features",
                label="Max Features",
                type="select",
                default="sqrt",
                options=["sqrt", "log2", "all"],
                tooltip="Number of features considered at each split.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="hist_gb_reg",
        name="Gradient Boosting (Hist)",
        family="Boosting",
        tasks=["regression"],
        needs_scaling_hint=False,
        description="Histogram-based gradient boosting. High accuracy and fast on CPU.",
        hyperparams=[
            HyperparamSpec(
                name="max_iter",
                label="Max Iterations",
                type="int",
                default=150,
                min=20,
                max=600,
                step=10,
                tooltip="Maximum number of boosting iterations (trees).",
            ),
            HyperparamSpec(
                name="learning_rate",
                label="Learning Rate",
                type="float",
                default=0.08,
                min=0.01,
                max=0.5,
                step=0.01,
                tooltip="Step size shrinkage applied to each tree.",
            ),
            HyperparamSpec(
                name="max_depth",
                label="Max Depth",
                type="int_or_none",
                default=6,
                min=2,
                max=20,
                step=1,
                tooltip="Maximum depth of each boosting tree.",
            ),
            HyperparamSpec(
                name="l2_regularization",
                label="L2 Regularization",
                type="float",
                default=0.0,
                min=0.0,
                max=20.0,
                step=0.1,
                tooltip="L2 penalty on leaf weights to reduce overfitting.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="svr",
        name="Support Vector Regressor",
        family="Kernel",
        tasks=["regression"],
        needs_scaling_hint=True,
        description="Kernel-based regression effective on smooth, scaled numerical spaces.",
        hyperparams=[
            HyperparamSpec(
                name="C",
                label="C (Penalty)",
                type="float",
                default=1.0,
                min=0.01,
                max=1000.0,
                step=0.5,
                tooltip="Regularization parameter; higher values fit training errors tighter.",
            ),
            HyperparamSpec(
                name="kernel",
                label="Kernel",
                type="select",
                default="rbf",
                options=["rbf", "linear", "poly"],
                tooltip="Kernel function mapping inputs into higher dimensions.",
            ),
            HyperparamSpec(
                name="gamma",
                label="Gamma",
                type="select",
                default="scale",
                options=["scale", "auto"],
                tooltip="Kernel coefficient for rbf and poly kernels.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="knn_reg",
        name="KNN Regressor",
        family="Neighbors",
        tasks=["regression"],
        needs_scaling_hint=True,
        description="Predicts the average target of the K nearest training examples.",
        hyperparams=[
            HyperparamSpec(
                name="n_neighbors",
                label="Neighbors (K)",
                type="int",
                default=7,
                min=1,
                max=50,
                step=1,
                tooltip="Number of nearest neighbors used for prediction.",
            ),
            HyperparamSpec(
                name="weights",
                label="Weights",
                type="select",
                default="distance",
                options=["uniform", "distance"],
                tooltip="Weight neighbors equally or inversely by distance.",
            ),
        ],
    ),
    # --- Classification ---
    AlgorithmSpec(
        id="logistic_regression",
        name="Logistic Regression",
        family="Linear",
        tasks=["binary_classification", "multiclass_classification"],
        needs_scaling_hint=True,
        supports_probabilities=True,
        description="Fast linear classifier with calibrated probabilities and clear coefficients.",
        hyperparams=[
            HyperparamSpec(
                name="C",
                label="C (Inverse Reg)",
                type="float",
                default=1.0,
                min=0.01,
                max=100.0,
                step=0.1,
                tooltip="Inverse regularization strength; smaller values regularize more.",
            ),
            HyperparamSpec(
                name="max_iter",
                label="Max Iterations",
                type="int",
                default=500,
                min=100,
                max=3000,
                step=100,
                tooltip="Maximum solver iterations for convergence.",
            ),
            HyperparamSpec(
                name="class_weight",
                label="Class Weight",
                type="select",
                default="none",
                options=["none", "balanced"],
                tooltip="Use 'balanced' to up-weight minority classes.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="decision_tree_clf",
        name="Decision Tree Classifier",
        family="Tree",
        tasks=["binary_classification", "multiclass_classification"],
        needs_scaling_hint=False,
        supports_probabilities=True,
        description="Interpretable rule tree for non-linear classification boundaries.",
        hyperparams=[
            HyperparamSpec(
                name="max_depth",
                label="Max Depth",
                type="int_or_none",
                default=8,
                min=1,
                max=40,
                step=1,
                tooltip="Maximum depth of the tree. Limit to prevent overfitting.",
            ),
            HyperparamSpec(
                name="min_samples_split",
                label="Min Samples Split",
                type="int",
                default=2,
                min=2,
                max=50,
                step=1,
                tooltip="Minimum rows required to split an internal node.",
            ),
            HyperparamSpec(
                name="criterion",
                label="Criterion",
                type="select",
                default="gini",
                options=["gini", "entropy", "log_loss"],
                tooltip="Impurity metric used to choose splits.",
            ),
            HyperparamSpec(
                name="class_weight",
                label="Class Weight",
                type="select",
                default="none",
                options=["none", "balanced"],
                tooltip="Use 'balanced' for imbalanced targets.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="random_forest_clf",
        name="Random Forest Classifier",
        family="Ensemble",
        tasks=["binary_classification", "multiclass_classification"],
        needs_scaling_hint=False,
        supports_probabilities=True,
        description="Robust bagged tree ensemble well-suited to mixed tabular features.",
        hyperparams=[
            HyperparamSpec(
                name="n_estimators",
                label="Trees",
                type="int",
                default=120,
                min=10,
                max=500,
                step=10,
                tooltip="Number of trees in the forest.",
            ),
            HyperparamSpec(
                name="max_depth",
                label="Max Depth",
                type="int_or_none",
                default=None,
                min=2,
                max=40,
                step=1,
                tooltip="Maximum depth per tree. Empty lets trees grow fully.",
            ),
            HyperparamSpec(
                name="min_samples_split",
                label="Min Samples Split",
                type="int",
                default=2,
                min=2,
                max=50,
                step=1,
                tooltip="Minimum rows required to split an internal node.",
            ),
            HyperparamSpec(
                name="max_features",
                label="Max Features",
                type="select",
                default="sqrt",
                options=["sqrt", "log2", "all"],
                tooltip="Subset of features considered at each split.",
            ),
            HyperparamSpec(
                name="class_weight",
                label="Class Weight",
                type="select",
                default="none",
                options=["none", "balanced"],
                tooltip="Use 'balanced' to handle class imbalance.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="hist_gb_clf",
        name="Gradient Boosting (Hist)",
        family="Boosting",
        tasks=["binary_classification", "multiclass_classification"],
        needs_scaling_hint=False,
        supports_probabilities=True,
        description="Fast histogram gradient boosting classifier for strong tabular accuracy.",
        hyperparams=[
            HyperparamSpec(
                name="max_iter",
                label="Max Iterations",
                type="int",
                default=150,
                min=20,
                max=600,
                step=10,
                tooltip="Maximum number of boosting iterations.",
            ),
            HyperparamSpec(
                name="learning_rate",
                label="Learning Rate",
                type="float",
                default=0.08,
                min=0.01,
                max=0.5,
                step=0.01,
                tooltip="Shrinkage rate applied to each boosting step.",
            ),
            HyperparamSpec(
                name="max_depth",
                label="Max Depth",
                type="int_or_none",
                default=6,
                min=2,
                max=20,
                step=1,
                tooltip="Maximum depth of each decision tree.",
            ),
            HyperparamSpec(
                name="l2_regularization",
                label="L2 Regularization",
                type="float",
                default=0.0,
                min=0.0,
                max=20.0,
                step=0.1,
                tooltip="L2 penalty on leaf weights.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="svc",
        name="Support Vector Classifier",
        family="Kernel",
        tasks=["binary_classification", "multiclass_classification"],
        needs_scaling_hint=True,
        supports_probabilities=True,
        description="Margin-maximizing classifier with probability calibration enabled.",
        hyperparams=[
            HyperparamSpec(
                name="C",
                label="C (Penalty)",
                type="float",
                default=1.0,
                min=0.01,
                max=100.0,
                step=0.5,
                tooltip="Margin penalty; higher C fits training points more tightly.",
            ),
            HyperparamSpec(
                name="kernel",
                label="Kernel",
                type="select",
                default="rbf",
                options=["rbf", "linear", "poly"],
                tooltip="Kernel type for non-linear decision boundaries.",
            ),
            HyperparamSpec(
                name="gamma",
                label="Gamma",
                type="select",
                default="scale",
                options=["scale", "auto"],
                tooltip="Kernel width parameter for rbf/poly.",
            ),
            HyperparamSpec(
                name="class_weight",
                label="Class Weight",
                type="select",
                default="none",
                options=["none", "balanced"],
                tooltip="Use 'balanced' to adjust class penalties.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="knn_clf",
        name="KNN Classifier",
        family="Neighbors",
        tasks=["binary_classification", "multiclass_classification"],
        needs_scaling_hint=True,
        supports_probabilities=True,
        description="Classifies points by majority vote among the K nearest neighbors.",
        hyperparams=[
            HyperparamSpec(
                name="n_neighbors",
                label="Neighbors (K)",
                type="int",
                default=7,
                min=1,
                max=50,
                step=1,
                tooltip="Number of nearest neighbors to vote.",
            ),
            HyperparamSpec(
                name="weights",
                label="Weights",
                type="select",
                default="distance",
                options=["uniform", "distance"],
                tooltip="Weight neighbors equally or inversely by distance.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="gaussian_nb",
        name="Gaussian Naive Bayes",
        family="Probabilistic",
        tasks=["binary_classification", "multiclass_classification"],
        needs_scaling_hint=False,
        supports_probabilities=True,
        description="Ultra-fast probabilistic baseline assuming Gaussian feature distributions.",
        hyperparams=[],
    ),
    # --- Unsupervised ---
    AlgorithmSpec(
        id="kmeans",
        name="K-Means Clustering",
        family="Clustering",
        tasks=["clustering"],
        needs_scaling_hint=True,
        description="Partitions records into K compact spherical clusters.",
        hyperparams=[
            HyperparamSpec(
                name="n_clusters",
                label="Clusters (K)",
                type="int",
                default=4,
                min=2,
                max=15,
                step=1,
                tooltip="Target number of clusters to partition the dataset into.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="dbscan",
        name="DBSCAN",
        family="Clustering",
        tasks=["clustering"],
        needs_scaling_hint=True,
        description="Density-based clustering that discovers arbitrary shapes and flags noise.",
        hyperparams=[
            HyperparamSpec(
                name="eps",
                label="Epsilon (eps)",
                type="float",
                default=0.8,
                min=0.05,
                max=10.0,
                step=0.05,
                tooltip="Maximum distance between two samples to be considered neighbors.",
            ),
            HyperparamSpec(
                name="min_samples",
                label="Min Samples",
                type="int",
                default=5,
                min=2,
                max=50,
                step=1,
                tooltip="Minimum points required to form a dense core region.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="agglomerative",
        name="Agglomerative Clustering",
        family="Clustering",
        tasks=["clustering"],
        needs_scaling_hint=True,
        description="Hierarchical bottom-up clustering merging nearest pairs iteratively.",
        hyperparams=[
            HyperparamSpec(
                name="n_clusters",
                label="Clusters",
                type="int",
                default=4,
                min=2,
                max=15,
                step=1,
                tooltip="Number of clusters to form.",
            ),
            HyperparamSpec(
                name="linkage",
                label="Linkage",
                type="select",
                default="ward",
                options=["ward", "complete", "average", "single"],
                tooltip="Distance criterion used to merge clusters.",
            ),
        ],
    ),
    AlgorithmSpec(
        id="pca",
        name="PCA Projection",
        family="Dimensionality",
        tasks=["clustering"],
        needs_scaling_hint=True,
        description="Projects features onto orthogonal principal components capturing variance.",
        hyperparams=[
            HyperparamSpec(
                name="n_components",
                label="Components",
                type="int",
                default=2,
                min=2,
                max=10,
                step=1,
                tooltip="Number of principal components to retain.",
            ),
        ],
    ),
]

ALGORITHM_MAP: dict[str, AlgorithmSpec] = {spec.id: spec for spec in ALGORITHM_SPECS}


def get_algorithms(task_type: Optional[TaskType] = None) -> list[AlgorithmSpec]:
    if task_type is None:
        return ALGORITHM_SPECS
    return [spec for spec in ALGORITHM_SPECS if task_type in spec.tasks]


# ---------------------------------------------------------------------------
# Hyperparameter Sanitization & Estimator Construction
# ---------------------------------------------------------------------------


def _coerce_hyperparams(
    algo_id: str, raw_params: dict[str, Any], n_train: int
) -> dict[str, Any]:
    spec = ALGORITHM_MAP[algo_id]
    cleaned: dict[str, Any] = {}
    for hp in spec.hyperparams:
        val = raw_params.get(hp.name, hp.default)
        if hp.type == "int_or_none":
            if val is None or val == "" or val == "none":
                cleaned[hp.name] = None
            else:
                iv = int(round(float(val)))
                if hp.min is not None:
                    iv = max(int(hp.min), iv)
                if hp.max is not None:
                    iv = min(int(hp.max), iv)
                cleaned[hp.name] = iv
        elif hp.type == "int":
            iv = int(round(float(val if val is not None and val != "" else hp.default)))
            if hp.min is not None:
                iv = max(int(hp.min), iv)
            if hp.max is not None:
                iv = min(int(hp.max), iv)
            cleaned[hp.name] = iv
        elif hp.type == "float":
            fv = float(val if val is not None and val != "" else hp.default)
            if hp.min is not None:
                fv = max(float(hp.min), fv)
            if hp.max is not None:
                fv = min(float(hp.max), fv)
            cleaned[hp.name] = fv
        elif hp.type == "select":
            if hp.options and val in hp.options:
                cleaned[hp.name] = val
            else:
                cleaned[hp.name] = hp.default

    # Guard against K > n_train
    if "n_neighbors" in cleaned and n_train > 0:
        cleaned["n_neighbors"] = max(1, min(cleaned["n_neighbors"], n_train))
    if "n_clusters" in cleaned and n_train > 1:
        cleaned["n_clusters"] = max(2, min(cleaned["n_clusters"], n_train - 1))

    return cleaned


def _build_estimator(algo_id: str, params: dict[str, Any], seed: int) -> Any:
    def _cw(v: Any) -> Optional[str]:
        return None if v in (None, "none", "") else str(v)

    def _mf(v: Any) -> Any:
        return None if v in (None, "all", "") else v

    if algo_id == "linear_regression":
        return LinearRegression()
    if algo_id == "ridge":
        return Ridge(alpha=params["alpha"], random_state=seed)
    if algo_id == "lasso":
        return Lasso(alpha=params["alpha"], random_state=seed, max_iter=5000)
    if algo_id == "decision_tree_reg":
        return DecisionTreeRegressor(
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            criterion=params["criterion"],
            random_state=seed,
        )
    if algo_id == "random_forest_reg":
        return RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            max_features=_mf(params["max_features"]),
            random_state=seed,
            n_jobs=-1,
        )
    if algo_id == "hist_gb_reg":
        return HistGradientBoostingRegressor(
            max_iter=params["max_iter"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            l2_regularization=params["l2_regularization"],
            random_state=seed,
        )
    if algo_id == "svr":
        return SVR(C=params["C"], kernel=params["kernel"], gamma=params["gamma"])
    if algo_id == "knn_reg":
        return KNeighborsRegressor(
            n_neighbors=params["n_neighbors"], weights=params["weights"]
        )
    if algo_id == "logistic_regression":
        return LogisticRegression(
            C=params["C"],
            max_iter=params["max_iter"],
            class_weight=_cw(params["class_weight"]),
            random_state=seed,
        )
    if algo_id == "decision_tree_clf":
        return DecisionTreeClassifier(
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            criterion=params["criterion"],
            class_weight=_cw(params["class_weight"]),
            random_state=seed,
        )
    if algo_id == "random_forest_clf":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            max_features=_mf(params["max_features"]),
            class_weight=_cw(params["class_weight"]),
            random_state=seed,
            n_jobs=-1,
        )
    if algo_id == "hist_gb_clf":
        return HistGradientBoostingClassifier(
            max_iter=params["max_iter"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            l2_regularization=params["l2_regularization"],
            random_state=seed,
        )
    if algo_id == "svc":
        return SVC(
            C=params["C"],
            kernel=params["kernel"],
            gamma=params["gamma"],
            class_weight=_cw(params["class_weight"]),
            probability=True,
            random_state=seed,
        )
    if algo_id == "knn_clf":
        return KNeighborsClassifier(
            n_neighbors=params["n_neighbors"], weights=params["weights"]
        )
    if algo_id == "gaussian_nb":
        return GaussianNB()
    if algo_id == "kmeans":
        return KMeans(n_clusters=params["n_clusters"], n_init="auto", random_state=seed)
    if algo_id == "dbscan":
        return DBSCAN(eps=params["eps"], min_samples=params["min_samples"])
    if algo_id == "agglomerative":
        return AgglomerativeClustering(
            n_clusters=params["n_clusters"], linkage=params["linkage"]
        )
    if algo_id == "pca":
        return PCA(n_components=params["n_components"], random_state=seed)
    raise ValueError(f"Unsupported algorithm: {algo_id}")


# ---------------------------------------------------------------------------
# Leak-Free Preprocessing Pipeline Builder
# ---------------------------------------------------------------------------


def _split_feature_types(
    df: pd.DataFrame, feature_cols: list[str]
) -> tuple[list[str], list[str]]:
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def _build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str], prep: PrepConfig
) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        num_steps: list[tuple[str, Any]] = []
        if prep.numeric_imputation == "mean":
            num_steps.append(("imputer", SimpleImputer(strategy="mean")))
        elif prep.numeric_imputation == "constant_zero":
            num_steps.append(("imputer", SimpleImputer(strategy="constant", fill_value=0)))
        else:
            # median (also fallback if drop_rows was used, to safely handle NaNs at inference)
            num_steps.append(("imputer", SimpleImputer(strategy="median")))

        if prep.clip_outliers:
            num_steps.append(("clipper", IQRClipper(factor=1.5)))

        if prep.numeric_scaling == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif prep.numeric_scaling == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))
        elif prep.numeric_scaling == "robust":
            num_steps.append(("scaler", RobustScaler()))

        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        cat_steps: list[tuple[str, Any]] = []
        if prep.categorical_imputation == "constant_missing":
            cat_steps.append(
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing"))
            )
        else:
            cat_steps.append(("imputer", SimpleImputer(strategy="most_frequent")))

        if prep.categorical_encoding == "ordinal":
            cat_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                    ),
                )
            )
        else:
            cat_steps.append(
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                )
            )

        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _clean_feature_name(raw_name: str) -> str:
    for prefix in ("num__", "cat__"):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix) :]
    return raw_name


def _extract_feature_importance(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: Optional[pd.Series],
    task_type: TaskType,
    seed: int,
) -> tuple[list[FeatureImportanceItem], Optional[str]]:
    if task_type == "clustering":
        return [], None

    estimator = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    try:
        out_names = [_clean_feature_name(n) for n in preprocessor.get_feature_names_out()]
    except Exception:
        out_names = list(X_eval.columns)

    # 1. Tree feature importances
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        if len(importances) == len(out_names):
            pairs = sorted(
                zip(out_names, importances), key=lambda item: abs(item[1]), reverse=True
            )[:15]
            return (
                [
                    FeatureImportanceItem(
                        feature=name,
                        importance=round(float(val), 5),
                        direction="neutral",
                    )
                    for name, val in pairs
                ],
                "Feature Importance (Tree Split Gain)",
            )

    # 2. Linear / Logistic coefficients
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        if coef.ndim == 2:
            if coef.shape[0] == 1:
                signed = coef[0]
                mags = np.abs(signed)
                dirs = ["positive" if v >= 0 else "negative" for v in signed]
            else:
                mags = np.mean(np.abs(coef), axis=0)
                dirs = ["neutral"] * len(mags)
        else:
            mags = np.abs(coef)
            dirs = ["positive" if v >= 0 else "negative" for v in coef]

        if len(mags) == len(out_names):
            rows = sorted(
                zip(out_names, mags, dirs), key=lambda item: item[1], reverse=True
            )[:15]
            return (
                [
                    FeatureImportanceItem(
                        feature=name,
                        importance=round(float(val), 5),
                        direction=direction,  # type: ignore[arg-type]
                    )
                    for name, val, direction in rows
                ],
                "Absolute Linear Coefficients",
            )

    # 3. Permutation importance fallback (HistGradientBoosting, SVR, SVC, KNN, GaussianNB)
    if y_eval is not None and len(X_eval) >= 5:
        try:
            max_eval = min(len(X_eval), 400)
            X_sub = X_eval.iloc[:max_eval]
            y_sub = y_eval.iloc[:max_eval]
            scoring = "r2" if task_type == "regression" else "accuracy"
            perm = permutation_importance(
                pipeline,
                X_sub,
                y_sub,
                n_repeats=5,
                random_state=seed,
                scoring=scoring,
            )
            pairs = sorted(
                zip(list(X_eval.columns), perm.importances_mean),
                key=lambda item: abs(item[1]),
                reverse=True,
            )[:15]
            return (
                [
                    FeatureImportanceItem(
                        feature=str(name),
                        importance=round(float(max(val, 0.0)), 5),
                        direction="neutral",
                    )
                    for name, val in pairs
                ],
                "Permutation Importance (Holdout Test Set)",
            )
        except Exception:
            return [], None

    return [], None


def _build_feature_inputs(
    df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]
) -> list[FeatureInputSpec]:
    specs: list[FeatureInputSpec] = []
    for col in numeric_cols + categorical_cols:
        series = df[col].dropna()
        if col in numeric_cols:
            default_val = _safe_num(series.median(), 4) if len(series) > 0 else 0.0
            specs.append(
                FeatureInputSpec(
                    name=col,
                    kind="numeric",
                    default_value=default_val if default_val is not None else 0.0,
                )
            )
        else:
            vc = series.astype(str).value_counts()
            default_val = str(vc.index[0]) if len(vc) > 0 else ""
            options = [str(v) for v in vc.head(50).index.tolist()]
            specs.append(
                FeatureInputSpec(
                    name=col,
                    kind="categorical",
                    default_value=default_val,
                    options=options,
                )
            )
    return specs


# ---------------------------------------------------------------------------
# Standalone Python Code Generator
# ---------------------------------------------------------------------------


def _generate_python_code(
    filename: str,
    target_column: Optional[str],
    task_type: TaskType,
    algo_id: str,
    params: dict[str, Any],
    numeric_cols: list[str],
    categorical_cols: list[str],
    prep: PrepConfig,
    req: TrainRequest,
) -> str:
    val = req.validation
    imports = [
        "import numpy as np",
        "import pandas as pd",
        "from sklearn.compose import ColumnTransformer",
        "from sklearn.impute import SimpleImputer",
        "from sklearn.pipeline import Pipeline",
    ]
    if prep.clip_outliers:
        imports.append("from sklearn.base import BaseEstimator, TransformerMixin")
    if prep.numeric_scaling == "standard":
        imports.append("from sklearn.preprocessing import StandardScaler")
    elif prep.numeric_scaling == "minmax":
        imports.append("from sklearn.preprocessing import MinMaxScaler")
    elif prep.numeric_scaling == "robust":
        imports.append("from sklearn.preprocessing import RobustScaler")

    if categorical_cols:
        if prep.categorical_encoding == "ordinal":
            imports.append("from sklearn.preprocessing import OrdinalEncoder")
        else:
            imports.append("from sklearn.preprocessing import OneHotEncoder")

    if task_type != "clustering":
        imports.append("from sklearn.model_selection import train_test_split")
        if val.cv_folds:
            imports.append("from sklearn.model_selection import cross_val_score")

    # Model import & constructor line
    model_import_map = {
        "linear_regression": (
            "from sklearn.linear_model import LinearRegression",
            "LinearRegression()",
        ),
        "ridge": (
            "from sklearn.linear_model import Ridge",
            f"Ridge(alpha={params.get('alpha', 1.0)}, random_state={val.random_seed})",
        ),
        "lasso": (
            "from sklearn.linear_model import Lasso",
            f"Lasso(alpha={params.get('alpha', 1.0)}, random_state={val.random_seed}, max_iter=5000)",
        ),
        "decision_tree_reg": (
            "from sklearn.tree import DecisionTreeRegressor",
            f"DecisionTreeRegressor(max_depth={params.get('max_depth')!r}, min_samples_split={params.get('min_samples_split', 2)}, criterion={params.get('criterion', 'squared_error')!r}, random_state={val.random_seed})",
        ),
        "random_forest_reg": (
            "from sklearn.ensemble import RandomForestRegressor",
            f"RandomForestRegressor(n_estimators={params.get('n_estimators', 120)}, max_depth={params.get('max_depth')!r}, min_samples_split={params.get('min_samples_split', 2)}, max_features={(None if params.get('max_features') == 'all' else params.get('max_features', 'sqrt'))!r}, random_state={val.random_seed}, n_jobs=-1)",
        ),
        "hist_gb_reg": (
            "from sklearn.ensemble import HistGradientBoostingRegressor",
            f"HistGradientBoostingRegressor(max_iter={params.get('max_iter', 150)}, learning_rate={params.get('learning_rate', 0.08)}, max_depth={params.get('max_depth')!r}, l2_regularization={params.get('l2_regularization', 0.0)}, random_state={val.random_seed})",
        ),
        "svr": (
            "from sklearn.svm import SVR",
            f"SVR(C={params.get('C', 1.0)}, kernel={params.get('kernel', 'rbf')!r}, gamma={params.get('gamma', 'scale')!r})",
        ),
        "knn_reg": (
            "from sklearn.neighbors import KNeighborsRegressor",
            f"KNeighborsRegressor(n_neighbors={params.get('n_neighbors', 7)}, weights={params.get('weights', 'distance')!r})",
        ),
        "logistic_regression": (
            "from sklearn.linear_model import LogisticRegression",
            f"LogisticRegression(C={params.get('C', 1.0)}, max_iter={params.get('max_iter', 500)}, class_weight={(None if params.get('class_weight') == 'none' else params.get('class_weight'))!r}, random_state={val.random_seed})",
        ),
        "decision_tree_clf": (
            "from sklearn.tree import DecisionTreeClassifier",
            f"DecisionTreeClassifier(max_depth={params.get('max_depth')!r}, min_samples_split={params.get('min_samples_split', 2)}, criterion={params.get('criterion', 'gini')!r}, class_weight={(None if params.get('class_weight') == 'none' else params.get('class_weight'))!r}, random_state={val.random_seed})",
        ),
        "random_forest_clf": (
            "from sklearn.ensemble import RandomForestClassifier",
            f"RandomForestClassifier(n_estimators={params.get('n_estimators', 120)}, max_depth={params.get('max_depth')!r}, min_samples_split={params.get('min_samples_split', 2)}, max_features={(None if params.get('max_features') == 'all' else params.get('max_features', 'sqrt'))!r}, class_weight={(None if params.get('class_weight') == 'none' else params.get('class_weight'))!r}, random_state={val.random_seed}, n_jobs=-1)",
        ),
        "hist_gb_clf": (
            "from sklearn.ensemble import HistGradientBoostingClassifier",
            f"HistGradientBoostingClassifier(max_iter={params.get('max_iter', 150)}, learning_rate={params.get('learning_rate', 0.08)}, max_depth={params.get('max_depth')!r}, l2_regularization={params.get('l2_regularization', 0.0)}, random_state={val.random_seed})",
        ),
        "svc": (
            "from sklearn.svm import SVC",
            f"SVC(C={params.get('C', 1.0)}, kernel={params.get('kernel', 'rbf')!r}, gamma={params.get('gamma', 'scale')!r}, class_weight={(None if params.get('class_weight') == 'none' else params.get('class_weight'))!r}, probability=True, random_state={val.random_seed})",
        ),
        "knn_clf": (
            "from sklearn.neighbors import KNeighborsClassifier",
            f"KNeighborsClassifier(n_neighbors={params.get('n_neighbors', 7)}, weights={params.get('weights', 'distance')!r})",
        ),
        "gaussian_nb": (
            "from sklearn.naive_bayes import GaussianNB",
            "GaussianNB()",
        ),
        "kmeans": (
            "from sklearn.cluster import KMeans",
            f"KMeans(n_clusters={params.get('n_clusters', 4)}, n_init='auto', random_state={val.random_seed})",
        ),
        "dbscan": (
            "from sklearn.cluster import DBSCAN",
            f"DBSCAN(eps={params.get('eps', 0.8)}, min_samples={params.get('min_samples', 5)})",
        ),
        "agglomerative": (
            "from sklearn.cluster import AgglomerativeClustering",
            f"AgglomerativeClustering(n_clusters={params.get('n_clusters', 4)}, linkage={params.get('linkage', 'ward')!r})",
        ),
        "pca": (
            "from sklearn.decomposition import PCA",
            f"PCA(n_components={params.get('n_components', 2)}, random_state={val.random_seed})",
        ),
    }
    m_imp, m_ctor = model_import_map[algo_id]
    imports.append(m_imp)

    if task_type == "regression":
        imports.append(
            "from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score"
        )
    elif task_type in ("binary_classification", "multiclass_classification"):
        imports.append(
            "from sklearn.metrics import accuracy_score, classification_report, f1_score"
        )
    else:
        imports.append(
            "from sklearn.metrics import davies_bouldin_score, silhouette_score"
        )

    lines: list[str] = [
        "# Generated by Strata ML Workbench",
        *sorted(set(imports)),
        "",
    ]

    if prep.clip_outliers:
        lines.extend(
            [
                "class IQRClipper(BaseEstimator, TransformerMixin):",
                "    def __init__(self, factor: float = 1.5):",
                "        self.factor = factor",
                "",
                "    def fit(self, X, y=None):",
                "        arr = np.asarray(X, dtype=float)",
                "        q1 = np.nanpercentile(arr, 25, axis=0)",
                "        q3 = np.nanpercentile(arr, 75, axis=0)",
                "        iqr = q3 - q1",
                "        self.lower_ = q1 - self.factor * iqr",
                "        self.upper_ = q3 + self.factor * iqr",
                "        return self",
                "",
                "    def transform(self, X):",
                "        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)",
                "",
            ]
        )

    lines.extend(
        [
            f"df = pd.read_csv({filename!r})",
            f"numeric_features = {numeric_cols!r}",
            f"categorical_features = {categorical_cols!r}",
            "selected_features = numeric_features + categorical_features",
        ]
    )

    if prep.drop_duplicates:
        lines.append("df = df.drop_duplicates()")
    if target_column:
        lines.append(f"df = df.dropna(subset=[{target_column!r}])")
    if prep.numeric_imputation == "drop_rows" and numeric_cols:
        lines.append("df = df.dropna(subset=numeric_features)")
    if prep.categorical_imputation == "drop_rows" and categorical_cols:
        lines.append("df = df.dropna(subset=categorical_features)")

    lines.append("")
    lines.append("transformers = []")
    if numeric_cols:
        num_pipe = []
        if prep.numeric_imputation == "mean":
            num_pipe.append("('imputer', SimpleImputer(strategy='mean'))")
        elif prep.numeric_imputation == "constant_zero":
            num_pipe.append("('imputer', SimpleImputer(strategy='constant', fill_value=0))")
        else:
            num_pipe.append("('imputer', SimpleImputer(strategy='median'))")
        if prep.clip_outliers:
            num_pipe.append("('clipper', IQRClipper(factor=1.5))")
        if prep.numeric_scaling == "standard":
            num_pipe.append("('scaler', StandardScaler())")
        elif prep.numeric_scaling == "minmax":
            num_pipe.append("('scaler', MinMaxScaler())")
        elif prep.numeric_scaling == "robust":
            num_pipe.append("('scaler', RobustScaler())")
        lines.append(
            f"transformers.append(('num', Pipeline([{', '.join(num_pipe)}]), numeric_features))"
        )

    if categorical_cols:
        cat_pipe = []
        if prep.categorical_imputation == "constant_missing":
            cat_pipe.append("('imputer', SimpleImputer(strategy='constant', fill_value='missing'))")
        else:
            cat_pipe.append("('imputer', SimpleImputer(strategy='most_frequent'))")
        if prep.categorical_encoding == "ordinal":
            cat_pipe.append(
                "('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, encoded_missing_value=-1))"
            )
        else:
            cat_pipe.append(
                "('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))"
            )
        lines.append(
            f"transformers.append(('cat', Pipeline([{', '.join(cat_pipe)}]), categorical_features))"
        )

    lines.extend(
        [
            "preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')",
            f"pipeline = Pipeline([('preprocessor', preprocessor), ('model', {m_ctor})])",
            "",
        ]
    )

    if task_type == "clustering":
        lines.append("X = df[selected_features]")
        if algo_id == "pca":
            lines.extend(
                [
                    "X_proj = pipeline.fit_transform(X)",
                    "print('Explained variance ratio:', pipeline.named_steps['model'].explained_variance_ratio_)",
                ]
            )
        else:
            lines.extend(
                [
                    "X_proc = preprocessor.fit_transform(X)",
                    f"labels = {m_ctor}.fit_predict(X_proc)",
                    "unique_labels = set(labels) - {-1}",
                    "if len(unique_labels) >= 2:",
                    "    print('Silhouette:', silhouette_score(X_proc, labels))",
                    "    print('Davies-Bouldin:', davies_bouldin_score(X_proc, labels))",
                ]
            )
    else:
        lines.append("X = df[selected_features]")
        lines.append(f"y = df[{target_column!r}]")
        strat = "stratify=y, " if (task_type != "regression" and val.stratify) else ""
        lines.append(
            f"X_train, X_test, y_train, y_test = train_test_split(X, y, train_size={val.train_size}, {strat}random_state={val.random_seed})"
        )
        lines.append("pipeline.fit(X_train, y_train)")
        lines.append("y_pred = pipeline.predict(X_test)")
        if val.cv_folds:
            scoring = "r2" if task_type == "regression" else "f1_weighted"
            lines.append(
                f"cv_scores = cross_val_score(pipeline, X_train, y_train, cv={val.cv_folds}, scoring={scoring!r})"
            )
            lines.append("print(f'CV {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}')")
        if task_type == "regression":
            lines.extend(
                [
                    "print('Test R2:', round(r2_score(y_test, y_pred), 4))",
                    "print('RMSE:', round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4))",
                    "print('MAE:', round(float(mean_absolute_error(y_test, y_pred)), 4))",
                ]
            )
        else:
            lines.extend(
                [
                    "print('Test Accuracy:', round(accuracy_score(y_test, y_pred), 4))",
                    "print('Test F1 (weighted):', round(f1_score(y_test, y_pred, average='weighted'), 4))",
                    "print(classification_report(y_test, y_pred))",
                ]
            )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Main Training Runner
# ---------------------------------------------------------------------------


def run_training(dataset: StoredDataset, req: TrainRequest) -> TrainResponse:
    df = dataset.df.copy()
    prep = req.prep
    val = req.validation
    task_type = req.task_type

    # Validate selected features
    selected = [c for c in prep.selected_features if c in df.columns and c != req.target_column]
    if not selected:
        raise ValueError("Select at least one feature column before training.")

    for algo_id in req.algorithms:
        if algo_id not in ALGORITHM_MAP:
            raise ValueError(f"Unknown algorithm '{algo_id}'.")
        if task_type not in ALGORITHM_MAP[algo_id].tasks:
            raise ValueError(
                f"Algorithm '{ALGORITHM_MAP[algo_id].name}' is not compatible with task '{task_type}'."
            )

    if task_type != "clustering":
        if not req.target_column or req.target_column not in df.columns:
            raise ValueError("A valid target column is required for supervised learning.")

    # Row-level non-leaking filtering
    if prep.drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)

    if req.target_column:
        df = df.dropna(subset=[req.target_column]).reset_index(drop=True)

    numeric_cols, categorical_cols = _split_feature_types(df, selected)

    if prep.numeric_imputation == "drop_rows" and numeric_cols:
        df = df.dropna(subset=numeric_cols).reset_index(drop=True)
    if prep.categorical_imputation == "drop_rows" and categorical_cols:
        df = df.dropna(subset=categorical_cols).reset_index(drop=True)

    if len(df) < 5:
        raise ValueError(
            f"Only {len(df)} usable rows remain after dropping missing/duplicate rows. "
            "Adjust missing-value handling or upload a larger dataset."
        )

    # Convert categorical columns to object/str-safe while preserving NaN for SimpleImputer
    X = df[selected].copy()
    for col in categorical_cols:
        X[col] = X[col].where(X[col].isna(), X[col].astype(str))

    feature_inputs = _build_feature_inputs(df, numeric_cols, categorical_cols)

    # Prepare split for supervised tasks
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: Optional[pd.Series] = None
    y_test: Optional[pd.Series] = None
    shared_notes: list[str] = []

    if task_type == "clustering":
        X_train = X
        X_test = X
    else:
        assert req.target_column is not None
        y_raw = df[req.target_column]
        if task_type == "regression":
            y = pd.to_numeric(y_raw, errors="coerce")
            valid_mask = y.notna()
            X = X.loc[valid_mask].reset_index(drop=True)
            y = y.loc[valid_mask].reset_index(drop=True)
            if len(y) < 5:
                raise ValueError("Target column has fewer than 5 numeric values for regression.")
        else:
            y = y_raw.astype(str)
            if y.nunique() < 2:
                raise ValueError("Classification target must have at least 2 distinct classes.")

        stratify_arg = None
        if task_type != "regression" and val.stratify:
            min_class_count = int(y.value_counts().min())
            if min_class_count >= 2:
                stratify_arg = y
            else:
                shared_notes.append(
                    "Stratified split disabled automatically because at least one class has fewer than 2 rows."
                )

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                train_size=val.train_size,
                stratify=stratify_arg,
                random_state=val.random_seed,
            )
        except ValueError:
            # Fallback if stratification fails on very small splits
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                train_size=val.train_size,
                random_state=val.random_seed,
            )
            shared_notes.append(
                "Stratified split could not be applied to this split size; used random split instead."
            )

    results: list[SingleModelResult] = []

    for algo_id in req.algorithms:
        spec = ALGORITHM_MAP[algo_id]
        raw_hp = req.hyperparams.get(algo_id, {})
        params = _coerce_hyperparams(algo_id, raw_hp, len(X_train))
        preprocessor = _build_preprocessor(numeric_cols, categorical_cols, prep)
        estimator = _build_estimator(algo_id, params, val.random_seed)
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])

        model_notes = list(shared_notes)
        t0 = time.perf_counter()

        model_id = f"mdl_{uuid.uuid4().hex[:10]}"
        overfitting_warning: Optional[str] = None
        reg_charts: Optional[RegressionCharts] = None
        clf_charts: Optional[ClassificationCharts] = None
        clu_charts: Optional[ClusteringCharts] = None
        metrics: dict[str, Optional[float]] = {}
        primary_metric_name = ""
        primary_metric_value: Optional[float] = None
        class_labels: Optional[list[str]] = None
        supports_predict = True

        if task_type == "regression":
            assert y_train is not None and y_test is not None
            pipeline.fit(X_train, y_train)
            train_pred = pipeline.predict(X_train)
            test_pred = pipeline.predict(X_test)

            train_r2 = _safe_num(r2_score(y_train, train_pred))
            test_r2 = _safe_num(r2_score(y_test, test_pred))
            rmse = _safe_num(np.sqrt(mean_squared_error(y_test, test_pred)))
            mae = _safe_num(mean_absolute_error(y_test, test_pred))

            # Safe MAPE ignoring zero actuals
            y_test_arr = np.asarray(y_test, dtype=float)
            nonzero = np.abs(y_test_arr) > 1e-9
            if np.any(nonzero):
                mape_val = float(
                    np.mean(np.abs((y_test_arr[nonzero] - test_pred[nonzero]) / y_test_arr[nonzero]))
                    * 100.0
                )
                mape = _safe_num(mape_val, 2)
            else:
                mape = None

            cv_mean = cv_std = None
            if val.cv_folds:
                n_splits = min(val.cv_folds, len(X_train))
                if n_splits >= 2:
                    cv = KFold(n_splits=n_splits, shuffle=True, random_state=val.random_seed)
                    cv_params = dict(params)
                    if "n_neighbors" in cv_params:
                        fold_train_min = max(1, len(X_train) - math.ceil(len(X_train) / n_splits))
                        cv_params["n_neighbors"] = min(cv_params["n_neighbors"], fold_train_min)
                    cv_scores = cross_val_score(
                        Pipeline(
                            [
                                ("preprocessor", _build_preprocessor(numeric_cols, categorical_cols, prep)),
                                ("model", _build_estimator(algo_id, cv_params, val.random_seed)),
                            ]
                        ),
                        X_train,
                        y_train,
                        cv=cv,
                        scoring="r2",
                    )
                    cv_mean = _safe_num(cv_scores.mean())
                    cv_std = _safe_num(cv_scores.std())

            train_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            metrics = {
                "test_r2": test_r2,
                "rmse": rmse,
                "mae": mae,
                "mape": mape,
                "train_r2": train_r2,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
            }
            primary_metric_name = "Test R²"
            primary_metric_value = test_r2

            if train_r2 is not None and test_r2 is not None and (train_r2 - test_r2) > 0.15:
                overfitting_warning = (
                    f"Potential overfitting detected: Train R² ({train_r2:.3f}) exceeds "
                    f"Test R² ({test_r2:.3f}) by {train_r2 - test_r2:.3f}. "
                    "Consider stronger regularization (alpha / L2) or lowering max_depth."
                )

            # Build regression chart payloads (cap at 300 points)
            sample_n = min(len(y_test_arr), 300)
            idx = np.linspace(0, len(y_test_arr) - 1, sample_n, dtype=int)
            avp = [
                ActualVsPredictedPoint(
                    actual=round(float(y_test_arr[i]), 4),
                    predicted=round(float(test_pred[i]), 4),
                )
                for i in idx
            ]
            res = [
                ResidualPoint(
                    predicted=round(float(test_pred[i]), 4),
                    residual=round(float(y_test_arr[i] - test_pred[i]), 4),
                )
                for i in idx
            ]
            all_vals = np.concatenate([y_test_arr[idx], test_pred[idx]])
            reg_charts = RegressionCharts(
                actual_vs_predicted=avp,
                residuals_vs_predicted=res,
                min_val=round(float(np.min(all_vals)), 4),
                max_val=round(float(np.max(all_vals)), 4),
            )

        elif task_type in ("binary_classification", "multiclass_classification"):
            assert y_train is not None and y_test is not None
            pipeline.fit(X_train, y_train)
            train_pred = pipeline.predict(X_train)
            test_pred = pipeline.predict(X_test)

            labels = [str(c) for c in pipeline.named_steps["model"].classes_]
            class_labels = labels
            is_binary = len(labels) == 2

            train_acc = _safe_num(accuracy_score(y_train, train_pred))
            test_acc = _safe_num(accuracy_score(y_test, test_pred))
            avg = "binary" if is_binary else "weighted"
            pos_label = labels[1] if is_binary else None

            if is_binary:
                f1 = _safe_num(f1_score(y_test, test_pred, pos_label=pos_label, zero_division=0))
                prec = _safe_num(
                    precision_score(y_test, test_pred, pos_label=pos_label, zero_division=0)
                )
                rec = _safe_num(
                    recall_score(y_test, test_pred, pos_label=pos_label, zero_division=0)
                )
            else:
                f1 = _safe_num(f1_score(y_test, test_pred, average="weighted", zero_division=0))
                prec = _safe_num(
                    precision_score(y_test, test_pred, average="weighted", zero_division=0)
                )
                rec = _safe_num(
                    recall_score(y_test, test_pred, average="weighted", zero_division=0)
                )

            roc_auc_val: Optional[float] = None
            roc_data: Optional[RocCurveData] = None
            if hasattr(pipeline, "predict_proba"):
                try:
                    proba = pipeline.predict_proba(X_test)
                    if is_binary and proba.shape[1] == 2:
                        y_true_bin = (y_test.astype(str) == labels[1]).astype(int)
                        if len(np.unique(y_true_bin)) == 2:
                            fpr, tpr, _ = roc_curve(y_true_bin, proba[:, 1])
                            roc_auc_val = _safe_num(auc(fpr, tpr))
                            step_idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 80), dtype=int)
                            roc_data = RocCurveData(
                                points=[
                                    {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)}
                                    for i in step_idx
                                ],
                                auc=roc_auc_val or 0.0,
                                mode="binary",
                            )
                    elif len(labels) > 2:
                        y_bin = label_binarize(y_test.astype(str), classes=labels)
                        if y_bin.shape[1] == proba.shape[1]:
                            roc_auc_val = _safe_num(
                                roc_auc_score(y_bin, proba, average="macro", multi_class="ovr")
                            )
                            # Macro-averaged ROC curve
                            all_fpr = np.linspace(0, 1, 60)
                            mean_tpr = np.zeros_like(all_fpr)
                            valid_classes = 0
                            for ci in range(len(labels)):
                                if len(np.unique(y_bin[:, ci])) == 2:
                                    c_fpr, c_tpr, _ = roc_curve(y_bin[:, ci], proba[:, ci])
                                    mean_tpr += np.interp(all_fpr, c_fpr, c_tpr)
                                    valid_classes += 1
                            if valid_classes > 0:
                                mean_tpr /= valid_classes
                                roc_data = RocCurveData(
                                    points=[
                                        {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
                                        for f, t in zip(all_fpr, mean_tpr)
                                    ],
                                    auc=roc_auc_val or 0.0,
                                    mode="macro_ovr",
                                )
                except Exception:
                    roc_auc_val = None
                    roc_data = None

            cv_mean = cv_std = None
            if val.cv_folds:
                min_cls = int(y_train.value_counts().min())
                n_splits = min(val.cv_folds, min_cls)
                if n_splits >= 2:
                    cv = StratifiedKFold(
                        n_splits=n_splits, shuffle=True, random_state=val.random_seed
                    )
                    cv_params = dict(params)
                    if "n_neighbors" in cv_params:
                        fold_train_min = max(1, len(X_train) - math.ceil(len(X_train) / n_splits))
                        cv_params["n_neighbors"] = min(cv_params["n_neighbors"], fold_train_min)
                    cv_scores = cross_val_score(
                        Pipeline(
                            [
                                ("preprocessor", _build_preprocessor(numeric_cols, categorical_cols, prep)),
                                ("model", _build_estimator(algo_id, cv_params, val.random_seed)),
                            ]
                        ),
                        X_train,
                        y_train,
                        cv=cv,
                        scoring="f1_weighted",
                    )
                    cv_mean = _safe_num(cv_scores.mean())
                    cv_std = _safe_num(cv_scores.std())
                else:
                    model_notes.append(
                        "Cross-validation skipped because the smallest class has fewer than 2 training samples."
                    )

            train_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            metrics = {
                "test_accuracy": test_acc,
                "f1": f1,
                "precision": prec,
                "recall": rec,
                "roc_auc": roc_auc_val,
                "train_accuracy": train_acc,
                "cv_mean": cv_mean,
                "cv_std": cv_std,
            }
            primary_metric_name = "Test F1" if is_binary else "Test F1 (Weighted)"
            primary_metric_value = f1

            if train_acc is not None and test_acc is not None and (train_acc - test_acc) > 0.15:
                overfitting_warning = (
                    f"Potential overfitting detected: Train Accuracy ({train_acc:.3f}) exceeds "
                    f"Test Accuracy ({test_acc:.3f}) by {train_acc - test_acc:.3f}. "
                    "Consider regularization or limiting max_depth."
                )

            cm = confusion_matrix(y_test.astype(str), pd.Series(test_pred).astype(str), labels=labels)
            report_dict = classification_report(
                y_test.astype(str),
                pd.Series(test_pred).astype(str),
                labels=labels,
                output_dict=True,
                zero_division=0,
            )
            report_rows = [
                ClassificationReportRow(
                    label=lbl,
                    precision=round(float(report_dict[lbl]["precision"]), 4),
                    recall=round(float(report_dict[lbl]["recall"]), 4),
                    f1=round(float(report_dict[lbl]["f1-score"]), 4),
                    support=int(report_dict[lbl]["support"]),
                )
                for lbl in labels
                if lbl in report_dict
            ]
            clf_charts = ClassificationCharts(
                confusion_matrix=[[int(v) for v in row] for row in cm.tolist()],
                labels=labels,
                classification_report=report_rows,
                roc_curve=roc_data,
            )

        else:
            # Clustering / PCA
            X_proc = preprocessor.fit_transform(X_train)
            X_proc = np.asarray(X_proc, dtype=float)

            if algo_id == "pca":
                n_comp = min(params["n_components"], X_proc.shape[1], X_proc.shape[0])
                estimator = PCA(n_components=n_comp, random_state=val.random_seed)
                pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
                coords = estimator.fit_transform(X_proc)
                evr = estimator.explained_variance_ratio_
                total_var = _safe_num(float(np.sum(evr)), 4)
                pc1_var = _safe_num(float(evr[0]), 4) if len(evr) > 0 else 0.0
                pc2_var = _safe_num(float(evr[1]), 4) if len(evr) > 1 else 0.0
                train_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                metrics = {
                    "explained_variance": total_var,
                    "pc1_variance": pc1_var,
                    "pc2_variance": pc2_var,
                    "n_components": float(n_comp),
                }
                primary_metric_name = "Explained Variance"
                primary_metric_value = total_var

                sample_n = min(len(coords), 500)
                idx = np.linspace(0, len(coords) - 1, sample_n, dtype=int)
                scatter_pts = [
                    ClusterPoint2D(
                        x=round(float(coords[i, 0]), 4),
                        y=round(float(coords[i, 1] if coords.shape[1] > 1 else 0.0), 4),
                        cluster="Projection",
                    )
                    for i in idx
                ]
                clu_charts = ClusteringCharts(
                    scatter_2d=scatter_pts,
                    cluster_distribution=[
                        ClusterDistributionRow(
                            cluster=f"PC{i + 1}",
                            count=int(len(coords)),
                            pct=round(float(evr[i] * 100.0), 2),
                        )
                        for i in range(len(evr))
                    ],
                    x_label=f"PC1 ({(pc1_var or 0) * 100:.1f}%)",
                    y_label=f"PC2 ({(pc2_var or 0) * 100:.1f}%)",
                )
            else:
                if algo_id in ("dbscan", "agglomerative"):
                    supports_predict = False
                labels_arr = estimator.fit_predict(X_proc)
                pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
                train_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                unique_non_noise = sorted([int(c) for c in set(labels_arr) if c != -1])
                n_clusters = len(unique_non_noise)
                noise_points = int(np.sum(labels_arr == -1))

                sil: Optional[float] = None
                dbi: Optional[float] = None
                valid_mask = labels_arr != -1
                if n_clusters >= 2 and int(np.sum(valid_mask)) > n_clusters:
                    try:
                        sil = _safe_num(silhouette_score(X_proc[valid_mask], labels_arr[valid_mask]))
                        dbi = _safe_num(
                            davies_bouldin_score(X_proc[valid_mask], labels_arr[valid_mask])
                        )
                    except Exception:
                        sil = dbi = None
                else:
                    model_notes.append(
                        "Fewer than 2 clusters were formed; Silhouette and Davies-Bouldin scores require >= 2 clusters."
                    )

                metrics = {
                    "silhouette_score": sil,
                    "davies_bouldin": dbi,
                    "n_clusters": float(n_clusters),
                    "noise_points": float(noise_points),
                }
                primary_metric_name = "Silhouette Score"
                primary_metric_value = sil

                # 2D PCA projection for cluster scatter visualization
                if X_proc.shape[1] >= 2:
                    pca_vis = PCA(n_components=2, random_state=val.random_seed)
                    coords_2d = pca_vis.fit_transform(X_proc)
                    evr = pca_vis.explained_variance_ratio_
                    x_lbl = f"PC1 ({evr[0] * 100:.1f}%)"
                    y_lbl = f"PC2 ({evr[1] * 100:.1f}%)"
                else:
                    coords_2d = np.column_stack([X_proc[:, 0], np.zeros(len(X_proc))])
                    x_lbl = "Feature 1"
                    y_lbl = "Zero Axis"

                sample_n = min(len(coords_2d), 500)
                idx = np.linspace(0, len(coords_2d) - 1, sample_n, dtype=int)
                scatter_pts = [
                    ClusterPoint2D(
                        x=round(float(coords_2d[i, 0]), 4),
                        y=round(float(coords_2d[i, 1]), 4),
                        cluster="Noise" if int(labels_arr[i]) == -1 else f"Cluster {int(labels_arr[i])}",
                    )
                    for i in idx
                ]

                vc = pd.Series(labels_arr).value_counts().sort_index()
                dist_rows = [
                    ClusterDistributionRow(
                        cluster="Noise" if int(k) == -1 else f"Cluster {int(k)}",
                        count=int(v),
                        pct=round(float(v) / len(labels_arr) * 100.0, 2),
                    )
                    for k, v in vc.items()
                ]
                clu_charts = ClusteringCharts(
                    scatter_2d=scatter_pts,
                    cluster_distribution=dist_rows,
                    x_label=x_lbl,
                    y_label=y_lbl,
                )

        feat_imp, imp_method = _extract_feature_importance(
            pipeline, X_test, y_test, task_type, val.random_seed
        )
        code = _generate_python_code(
            filename=dataset.filename,
            target_column=req.target_column,
            task_type=task_type,
            algo_id=algo_id,
            params=params,
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            prep=prep,
            req=req,
        )

        # Persist fitted pipeline in LRU model store
        store.save_model(
            StoredModel(
                model_id=model_id,
                dataset_id=dataset.dataset_id,
                algorithm_id=algo_id,
                algorithm_name=spec.name,
                task_type=task_type,
                pipeline=pipeline,
                feature_columns=selected,
                numeric_columns=numeric_cols,
                categorical_columns=categorical_cols,
                target_column=req.target_column,
                class_labels=class_labels,
                supports_predict=supports_predict,
            )
        )

        results.append(
            SingleModelResult(
                model_id=model_id,
                algorithm_id=algo_id,
                algorithm_name=spec.name,
                task_type=task_type,
                train_time_ms=train_ms,
                rows_used=int(len(df)),
                train_rows=int(len(X_train)),
                test_rows=int(len(X_test)) if task_type != "clustering" else 0,
                metrics=metrics,
                primary_metric_name=primary_metric_name,
                primary_metric_value=primary_metric_value,
                overfitting_warning=overfitting_warning,
                regression_charts=reg_charts,
                classification_charts=clf_charts,
                clustering_charts=clu_charts,
                feature_importance=feat_imp,
                importance_method=imp_method,
                feature_inputs=feature_inputs,
                python_code=code,
                notes=model_notes,
            )
        )

    # Sort leaderboard descending by primary_metric_value (None last)
    sorted_results = sorted(
        results,
        key=lambda r: (
            r.primary_metric_value is not None,
            r.primary_metric_value if r.primary_metric_value is not None else -1e9,
        ),
        reverse=True,
    )
    leaderboard = [
        LeaderboardEntry(
            rank=idx + 1,
            model_id=res.model_id,
            algorithm_id=res.algorithm_id,
            algorithm_name=res.algorithm_name,
            primary_metric_name=res.primary_metric_name,
            primary_metric_value=res.primary_metric_value,
            metrics=res.metrics,
            train_time_ms=res.train_time_ms,
        )
        for idx, res in enumerate(sorted_results)
    ]

    return TrainResponse(
        task_type=task_type,
        compare_mode=req.compare_mode or len(sorted_results) > 1,
        leaderboard=leaderboard,
        results=sorted_results,
    )


def run_prediction(model: StoredModel, features: dict[str, Any]) -> tuple[Any, Optional[dict[str, float]]]:
    if not model.supports_predict:
        raise ValueError(
            f"{model.algorithm_name} is a transductive clustering algorithm and does not support "
            "predicting labels for unseen single records. Use K-Means or PCA for live inference."
        )

    row: dict[str, Any] = {}
    for col in model.feature_columns:
        raw_val = features.get(col)
        if col in model.numeric_columns:
            if raw_val is None or raw_val == "":
                row[col] = np.nan
            else:
                try:
                    row[col] = float(raw_val)
                except (TypeError, ValueError):
                    raise ValueError(f"Numeric feature '{col}' received invalid value '{raw_val}'.")
        else:
            if raw_val is None or raw_val == "":
                row[col] = np.nan
            else:
                row[col] = str(raw_val)

    X_row = pd.DataFrame([row], columns=model.feature_columns)

    if model.algorithm_id == "pca":
        coords = model.pipeline.transform(X_row)[0]
        return {f"PC{i + 1}": round(float(v), 4) for i, v in enumerate(coords)}, None

    pred = model.pipeline.predict(X_row)[0]
    probabilities: Optional[dict[str, float]] = None

    if model.task_type == "regression":
        pred_out: Any = round(float(pred), 4)
    elif model.task_type == "clustering":
        pred_out = f"Cluster {int(pred)}"
    else:
        pred_out = str(pred)
        if hasattr(model.pipeline, "predict_proba"):
            try:
                probs = model.pipeline.predict_proba(X_row)[0]
                labels = model.class_labels or [str(i) for i in range(len(probs))]
                probabilities = {
                    str(lbl): round(float(p), 4) for lbl, p in zip(labels, probs)
                }
            except Exception:
                probabilities = None

    return pred_out, probabilities
