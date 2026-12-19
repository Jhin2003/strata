from __future__ import annotations

import ast
import io
import joblib
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_samples():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    samples_res = client.get("/api/samples")
    assert samples_res.status_code == 200
    samples = samples_res.json()
    assert len(samples) == 3

    # 1. Housing Prices (Regression)
    h = client.post("/api/samples/housing_prices/load")
    assert h.status_code == 200
    h_data = h.json()
    assert h_data["inferred_task"] == "regression"
    assert h_data["row_count"] == 600
    cols = {c["name"]: c for c in h_data["columns"]}
    assert any(w["code"] == "id_like" for w in cols["listing_id"]["warnings"])
    assert cols["listing_id"]["recommended_drop"] is True
    assert any(w["code"] == "constant" for w in cols["country"]["warnings"])
    assert cols["country"]["recommended_drop"] is True

    # 2. Customer Churn (Classification + class_imbalance)
    c = client.post("/api/samples/customer_churn/load")
    assert c.status_code == 200
    c_data = c.json()
    assert c_data["inferred_task"] == "binary_classification"
    assert any(w["code"] == "class_imbalance" for w in c_data["target_warnings"])

    # 3. Customer Segments (Clustering)
    s = client.post("/api/samples/customer_segments/load")
    assert s.status_code == 200
    s_data = s.json()
    assert s_data["inferred_task"] == "clustering"

    # 4. CSV Explorer rows (pagination, search, sorting) & raw CSV download
    rows_res = client.get(
        f"/api/datasets/{h_data['dataset_id']}/rows?offset=10&limit=25&search=Oakridge&sort_by=sale_price&sort_dir=desc"
    )
    assert rows_res.status_code == 200
    rows_data = rows_res.json()
    assert rows_data["total_rows"] == 600
    assert rows_data["filtered_rows"] > 0
    assert len(rows_data["rows"]) <= 25
    assert "sale_price" in rows_data["raw_csv_chunk"]

    csv_dl = client.get(f"/api/datasets/{h_data['dataset_id']}/csv")
    assert csv_dl.status_code == 200
    assert "listing_id,country,sqft" in csv_dl.text


def test_regression_train_predict_download_and_code():
    h = client.post("/api/samples/housing_prices/load").json()
    features = [
        c["name"]
        for c in h["columns"]
        if not c["recommended_drop"] and c["name"] != "sale_price"
    ]
    payload = {
        "dataset_id": h["dataset_id"],
        "target_column": "sale_price",
        "task_type": "regression",
        "compare_mode": False,
        "algorithms": ["random_forest_reg"],
        "hyperparams": {"random_forest_reg": {"n_estimators": 40, "max_depth": 10}},
        "prep": {
            "selected_features": features,
            "numeric_imputation": "median",
            "categorical_imputation": "most_frequent",
            "categorical_encoding": "one_hot",
            "numeric_scaling": "standard",
            "clip_outliers": True,
            "drop_duplicates": True,
        },
        "validation": {"train_size": 0.8, "stratify": False, "cv_folds": 3, "random_seed": 42},
    }
    res = client.post("/api/train", json=payload)
    assert res.status_code == 200, res.text
    data = res.json()
    assert len(data["results"]) == 1
    r0 = data["results"][0]
    assert r0["metrics"]["test_r2"] is not None and r0["metrics"]["test_r2"] > 0.7
    assert r0["metrics"]["cv_mean"] is not None
    assert len(r0["regression_charts"]["actual_vs_predicted"]) > 0
    assert len(r0["feature_importance"]) > 0

    # Verify generated Python code parses cleanly
    ast.parse(r0["python_code"])

    # Predict with unseen category & missing value
    sample_inputs = {fi["name"]: fi["default_value"] for fi in r0["feature_inputs"]}
    sample_inputs["neighborhood"] = "BrandNewUnseenDistrict"
    sample_inputs["lot_sqft"] = ""
    pred_res = client.post(
        f"/api/models/{r0['model_id']}/predict", json={"features": sample_inputs}
    )
    assert pred_res.status_code == 200, pred_res.text
    assert isinstance(pred_res.json()["prediction"], (int, float))

    # Download joblib pipeline and verify it loads cleanly
    dl_res = client.get(f"/api/models/{r0['model_id']}/download")
    assert dl_res.status_code == 200
    pipe = joblib.load(io.BytesIO(dl_res.content))
    assert hasattr(pipe, "predict")


def test_classification_compare_mode():
    c = client.post("/api/samples/customer_churn/load").json()
    features = [
        col["name"]
        for col in c["columns"]
        if not col["recommended_drop"] and col["name"] != "churned"
    ]
    payload = {
        "dataset_id": c["dataset_id"],
        "target_column": "churned",
        "task_type": "binary_classification",
        "compare_mode": True,
        "algorithms": ["logistic_regression", "hist_gb_clf", "svc", "gaussian_nb"],
        "hyperparams": {
            "logistic_regression": {"C": 1.0, "class_weight": "balanced"},
            "hist_gb_clf": {"max_iter": 50},
        },
        "prep": {
            "selected_features": features,
            "numeric_imputation": "median",
            "categorical_imputation": "constant_missing",
            "categorical_encoding": "one_hot",
            "numeric_scaling": "standard",
            "clip_outliers": False,
            "drop_duplicates": False,
        },
        "validation": {"train_size": 0.8, "stratify": True, "cv_folds": 3, "random_seed": 42},
    }
    res = client.post("/api/train", json=payload)
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["compare_mode"] is True
    assert len(data["leaderboard"]) == 4
    assert len(data["results"]) == 4
    for r in data["results"]:
        assert r["classification_charts"] is not None
        assert r["classification_charts"]["roc_curve"] is not None
        ast.parse(r["python_code"])

    # Predict probabilities on top model
    top = data["results"][0]
    inputs = {fi["name"]: fi["default_value"] for fi in top["feature_inputs"]}
    pred = client.post(f"/api/models/{top['model_id']}/predict", json={"features": inputs})
    assert pred.status_code == 200
    p_data = pred.json()
    assert p_data["probabilities"] is not None
    assert abs(sum(p_data["probabilities"].values()) - 1.0) < 0.02


def test_clustering_and_pca():
    s = client.post("/api/samples/customer_segments/load").json()
    features = [col["name"] for col in s["columns"] if not col["recommended_drop"]]
    payload = {
        "dataset_id": s["dataset_id"],
        "target_column": None,
        "task_type": "clustering",
        "compare_mode": True,
        "algorithms": ["kmeans", "dbscan", "agglomerative", "pca"],
        "hyperparams": {"kmeans": {"n_clusters": 4}, "dbscan": {"eps": 0.9, "min_samples": 5}},
        "prep": {
            "selected_features": features,
            "numeric_imputation": "median",
            "categorical_imputation": "most_frequent",
            "categorical_encoding": "ordinal",
            "numeric_scaling": "standard",
            "clip_outliers": False,
            "drop_duplicates": False,
        },
        "validation": {"train_size": 0.8, "stratify": False, "cv_folds": None, "random_seed": 42},
    }
    res = client.post("/api/train", json=payload)
    assert res.status_code == 200, res.text
    data = res.json()
    assert len(data["results"]) == 4
    for r in data["results"]:
        assert r["clustering_charts"] is not None
        assert len(r["clustering_charts"]["scatter_2d"]) > 0
        ast.parse(r["python_code"])


def test_edge_cases_and_invalid_csvs():
    # Empty CSV
    res = client.post(
        "/api/datasets/upload", files={"file": ("empty.csv", b"", "text/csv")}
    )
    assert res.status_code == 422

    # Non-CSV extension
    res = client.post(
        "/api/datasets/upload", files={"file": ("notes.txt", b"a,b\n1,2\n", "text/plain")}
    )
    assert res.status_code == 422

    # Too small CSV (< 5 rows)
    res = client.post(
        "/api/datasets/upload",
        files={"file": ("tiny.csv", b"a,b\n1,2\n3,4\n", "text/csv")},
    )
    assert res.status_code == 422

    # Small valid CSV with missing values
    csv_bytes = (
        b"x1,x2,cat,y\n"
        b"1.0,10,A,0\n"
        b"2.0,,B,1\n"
        b"3.0,30,A,0\n"
        b"4.0,40,,1\n"
        b"5.0,50,C,0\n"
        b"6.0,60,B,1\n"
        b"7.0,70,A,0\n"
        b"8.0,80,C,1\n"
        b"9.0,90,B,0\n"
        b"10.0,100,A,1\n"
    )
    up = client.post(
        "/api/datasets/upload", files={"file": ("small.csv", csv_bytes, "text/csv")}
    )
    assert up.status_code == 200
    ds_id = up.json()["dataset_id"]

    train_res = client.post(
        "/api/train",
        json={
            "dataset_id": ds_id,
            "target_column": "y",
            "task_type": "binary_classification",
            "compare_mode": False,
            "algorithms": ["knn_clf"],
            "hyperparams": {"knn_clf": {"n_neighbors": 25}},  # Should clamp safely
            "prep": {
                "selected_features": ["x1", "x2", "cat"],
                "numeric_imputation": "mean",
                "categorical_imputation": "most_frequent",
                "categorical_encoding": "one_hot",
                "numeric_scaling": "minmax",
                "clip_outliers": False,
                "drop_duplicates": False,
            },
            "validation": {"train_size": 0.8, "stratify": True, "cv_folds": 5, "random_seed": 42},
        },
    )
    assert train_res.status_code == 200, train_res.text


if __name__ == "__main__":
    test_health_and_samples()
    test_regression_train_predict_download_and_code()
    test_classification_compare_mode()
    test_clustering_and_pca()
    test_edge_cases_and_invalid_csvs()
    print("ALL BACKEND SMOKE TESTS PASSED!")
