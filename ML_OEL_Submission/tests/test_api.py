"""Focused API validation and exception-handling tests."""

from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as api_module
from api.main import app


client = TestClient(app)


@pytest.fixture
def isolated_api_workspace(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    for path in (data_dir, models_dir, reports_dir / "metrics", reports_dir / "figures"):
        path.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame({
        "feature_a": np.arange(80, dtype=float),
        "feature_b": np.tile([0.0, 1.0], 40),
        "target": np.tile([0, 1], 40),
    })
    frame.to_csv(data_dir / "api_flow_data.csv", index=False)
    (data_dir / "api_flow_data.meta.json").write_text(json.dumps({
        "name": "api_flow_data",
        "target_column": "target",
        "suggested_task": "classification",
    }))

    monkeypatch.setattr(api_module, "DATA_DIR", data_dir)
    monkeypatch.setattr(api_module, "models_dir", models_dir)
    monkeypatch.setattr(api_module, "MODELS_DIR", models_dir)
    monkeypatch.setattr(api_module, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(
        api_module,
        "Visualizer",
        lambda: __import__("src.visualizer", fromlist=["Visualizer"]).Visualizer(
            str(reports_dir / "figures")
        ),
    )
    return data_dir, models_dir, reports_dir


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_dashboard_summary_uses_persisted_pipeline_and_custom_training(isolated_api_workspace, monkeypatch):
    _, _, reports_dir = isolated_api_workspace
    monkeypatch.setattr(api_module, "pipeline", None)
    assert client.get("/summary").status_code == 503

    comparison_path = reports_dir / "metrics" / "api_flow_data_comparison.csv"
    pd.DataFrame({"accuracy": [0.9]}, index=["logistic_regression"]).to_csv(comparison_path)
    monkeypatch.setattr(api_module, "pipeline", SimpleNamespace(results={
        "wine_quality": SimpleNamespace(
            task_type="regression",
            all_metrics={
                "linear_regression": {"mae": 0.4, "r2": 0.8},
                "random_forest": {"mae": 0.3, "r2": 0.9},
            },
        ),
    }))

    response = client.get("/summary")
    assert response.status_code == 200
    assert response.json() == {
        "models_available": 12,
        "models_trained": 3,
        "task_types_evaluated": 2,
    }
    evaluation = client.post("/evaluate", json={
        "dataset_name": "wine_quality",
        "task_type": "regression",
        "model_name": "linear_regression",
    })
    assert evaluation.status_code == 200
    assert evaluation.json()["metrics"] == {"mae": 0.4, "r2": 0.8}


def test_list_datasets_includes_predefined():
    response = client.get("/datasets")
    assert response.status_code == 200
    names = {item["name"] for item in response.json()["predefined"]}
    assert {"wine_quality", "breast_cancer", "iris"} <= names


def test_upload_rejects_non_csv():
    response = client.post(
        "/datasets/upload",
        files={"file": ("sample.txt", BytesIO(b"x,y\n1,2\n"), "text/plain")},
    )
    assert response.status_code == 400
    assert "CSV" in response.json()["detail"]


def test_preprocess_rejects_missing_target():
    response = client.post(
        "/preprocess",
        json={
            "dataset_name": "missing_dataset",
            "target_column": "target",
            "task_type": "classification",
        },
    )
    assert response.status_code == 404
    assert "Dataset not found" in response.json()["detail"]


def test_predict_rejects_untrained_dataset():
    response = client.post(
        "/predict",
        json={"dataset_name": "unknown_dataset", "features": [{"x": 1}]},
    )
    assert response.status_code == 404


def test_custom_dataset_end_to_end_and_exports(isolated_api_workspace):
    _, models_dir, reports_dir = isolated_api_workspace

    preview = client.get("/datasets/api_flow_data/preview")
    assert preview.status_code == 200
    assert preview.json()["shape"] == [80, 3]

    preprocess = client.post("/preprocess", json={
        "dataset_name": "api_flow_data",
        "target_column": "target",
        "task_type": "classification",
        "test_size": 0.25,
    })
    assert preprocess.status_code == 200, preprocess.text
    assert preprocess.json()["train_shape"][0] == 60

    train = client.post("/train", json={
        "dataset_name": "api_flow_data",
        "task_type": "classification",
        "model_names": ["logistic_regression"],
    })
    assert train.status_code == 200, train.text
    assert train.json()["results"]["logistic_regression"]["accuracy"] > 0.9
    assert (models_dir / "logistic_regression_api_flow_data.joblib").exists()

    comparison = client.post("/compare", json={
        "dataset_name": "api_flow_data",
        "task_type": "classification",
    })
    assert comparison.status_code == 200, comparison.text
    assert comparison.json()["task_type"] == "classification"

    evaluation = client.post("/evaluate", json={
        "dataset_name": "api_flow_data",
        "task_type": "classification",
        "model_name": "logistic_regression",
    })
    assert evaluation.status_code == 200, evaluation.text
    assert evaluation.json()["confusion_matrix"]

    prediction = client.post("/predict", json={
        "dataset_name": "api_flow_data",
        "features": [{"feature_a": 42.0, "feature_b": 0.0}],
        "model_name": "logistic_regression",
    })
    assert prediction.status_code == 200, prediction.text
    assert prediction.json()["predictions"] == [0.0]

    assert client.get("/download/model/api_flow_data/logistic_regression").status_code == 200
    assert client.get("/download/feature-engineer/api_flow_data").status_code == 200
    assert client.get("/download/comparison/api_flow_data").status_code == 200
    report = client.get("/download/report/api_flow_data")
    assert report.status_code == 200
    assert b"Best Model" in report.content
    assert (reports_dir / "metrics" / "api_flow_data_evaluation_report.md").exists()


def test_eda_generates_and_serves_real_visualization(isolated_api_workspace):
    response = client.post("/eda", json={
        "dataset_name": "api_flow_data",
        "viz_types": ["correlation"],
    })
    assert response.status_code == 200, response.text
    path = response.json()["visualizations"][0]
    filename = path.replace("\\", "/").split("/")[-1]
    listing = client.get("/visualizations/api_flow_data")
    assert filename in {item["name"] for item in listing.json()["visualizations"]}
    image = client.get(f"/visualizations/api_flow_data/{filename}")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"


def test_mlp_api_returns_training_loss_and_validation_history(isolated_api_workspace):
    preprocess = client.post("/preprocess", json={
        "dataset_name": "api_flow_data",
        "target_column": "target",
        "task_type": "classification",
    })
    assert preprocess.status_code == 200

    response = client.post("/train", json={
        "dataset_name": "api_flow_data",
        "task_type": "classification",
        "model_names": ["mlp"],
    })
    assert response.status_code == 200, response.text
    history = response.json()["training_history"]["mlp"]
    assert history["loss"]
    assert history["validation_score"]


def test_preprocess_rejects_invalid_target_model_and_short_data(isolated_api_workspace):
    invalid_target = client.post("/preprocess", json={
        "dataset_name": "api_flow_data",
        "target_column": "missing",
        "task_type": "classification",
    })
    assert invalid_target.status_code == 400

    valid_preprocess = client.post("/preprocess", json={
        "dataset_name": "api_flow_data",
        "target_column": "target",
        "task_type": "classification",
    })
    assert valid_preprocess.status_code == 200

    invalid_model = client.post("/train", json={
        "dataset_name": "api_flow_data",
        "task_type": "classification",
        "model_names": ["xgboost"],
    })
    assert invalid_model.status_code == 400

    short_data = pd.DataFrame({"x": [1, 2, 3, 4], "target": [0, 1, 0, 1]})
    short_data.to_csv(isolated_api_workspace[0] / "short.csv", index=False)
    short_preprocess = client.post("/preprocess", json={
        "dataset_name": "short",
        "target_column": "target",
        "task_type": "classification",
    })
    assert short_preprocess.status_code == 400


def test_api_routes_validate_dataset_identifiers(isolated_api_workspace):
    response = client.post("/preprocess", json={
        "dataset_name": "../outside",
        "target_column": "target",
        "task_type": "classification",
    })
    assert response.status_code == 400


@pytest.mark.parametrize(
    ("task_type", "model_name"),
    [("regression", "linear_regression"), ("clustering", "kmeans")],
)
def test_regression_and_clustering_api_workflows(isolated_api_workspace, task_type, model_name):
    preprocess = client.post("/preprocess", json={
        "dataset_name": "api_flow_data",
        "target_column": "target" if task_type == "regression" else None,
        "task_type": task_type,
    })
    assert preprocess.status_code == 200, preprocess.text

    train = client.post("/train", json={
        "dataset_name": "api_flow_data",
        "task_type": task_type,
        "model_names": [model_name],
    })
    assert train.status_code == 200, train.text
    expected_metric = "r2" if task_type == "regression" else "silhouette"
    assert expected_metric in train.json()["results"][model_name]

    evaluation = client.post("/evaluate", json={
        "dataset_name": "api_flow_data",
        "task_type": task_type,
        "model_name": model_name,
    })
    assert evaluation.status_code == 200, evaluation.text
    assert expected_metric in evaluation.json()["metrics"]
