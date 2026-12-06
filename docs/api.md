# API Reference

The FastAPI application is served from the project root. Interactive OpenAPI documentation
is available at `/docs`; `/openapi.json` contains the machine-readable contract.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service and loaded-pipeline status |
| `GET` | `/summary` | Available models and persisted training/task counts for the dashboard |
| `GET` | `/datasets` | Predefined and uploaded datasets |
| `GET` | `/datasets/{name}` | Dataset metadata |
| `GET` | `/datasets/{name}/preview?rows=5` | Schema, summary, and sample rows |
| `POST` | `/datasets/upload` | Validate and persist a CSV (`multipart/form-data`, field `file`) |
| `POST` | `/eda` | Generate selected dataset visualizations |
| `POST` | `/preprocess` | Fit preprocessing on the training partition and save state |
| `POST` | `/train` | Train task-compatible models and persist results |
| `POST` | `/compare` | Return the saved model comparison |
| `POST` | `/evaluate` | Return persisted predefined metrics or evaluate a custom estimator on its saved test split |
| `POST` | `/predict` | Predict from feature-row JSON objects |
| `GET` | `/download/model/{dataset_name}/{model_name}` | Download a trained estimator |
| `GET` | `/download/feature-engineer/{dataset_name}` | Download its fitted preprocessing transformer |
| `GET` | `/download/comparison/{dataset_name}` | Download comparison CSV |
| `GET` | `/download/report/{dataset_name}` | Download the generated Markdown report |
| `GET` | `/visualizations/{dataset_name}` | List generated PNG visualizations |
| `GET` | `/visualizations/{dataset_name}/{viz_name}` | Retrieve a generated PNG |

## Typical supervised workflow

1. `GET /datasets/{name}/preview` to inspect the available columns.
2. `POST /preprocess` with `dataset_name`, `target_column`, `task_type`, and optional
   feature/exclusion and preprocessing settings.
3. `POST /train` with a non-empty task-compatible `model_names` array.
4. `POST /compare`, then `POST /evaluate` with the selected model.
5. `POST /predict` with `features: [{"feature_column": value}]`.
6. Download the estimator, transformer, comparison, or report as needed.

Example preprocessing request:

```json
{
  "dataset_name": "breast_cancer",
  "target_column": "target",
  "task_type": "classification",
  "test_size": 0.2,
  "random_state": 42,
  "stratify": true
}
```

Example training request:

```json
{
  "dataset_name": "breast_cancer",
  "task_type": "classification",
  "model_names": ["logistic_regression", "svm", "mlp"],
  "random_state": 42
}
```

## Validation and errors

- Unknown dataset identifiers and invalid columns are rejected instead of being used as file paths.
- CSV uploads must be valid tabular data, have at least two columns, and fit the 50 MB limit.
- Supervised preprocessing requires a present target with no missing values; stratified
  classification requires at least two samples from each class.
- Training rejects unsupported algorithms and mismatched task types. Neural-network training
  needs at least 20 training rows; K-Means is the API's supported clustering estimator.
- Expected client errors use 4xx responses; unexpected processing failures are logged and
  returned as server errors.

## Model persistence

Preprocessing state and estimators are stored under `models/`; comparisons and reports are
stored under `reports/metrics/`. The API pairs saved estimators with the corresponding fitted
`FeatureEngineer` before prediction. Mount persistent storage at these paths when deploying
outside a local development environment.

Predefined pipeline comparisons are persisted with their trained metrics and the API serves
those metrics for detailed evaluation. Newly generated model artifacts use dataset-qualified
filenames so identically named estimators from different tasks cannot overwrite one another.
