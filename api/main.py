"""FastAPI application for ML pipeline serving."""

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import os
import tempfile
import shutil
from pathlib import Path
import re
import json
import logging
import joblib

from src.ml_pipeline import MLPipeline, PipelineConfig, PipelineResults
from src.data_handler import DataHandler, DatasetInfo
from src.feature_engineer import FeatureEngineer, FeatureEngineerConfig
from src.model_trainer import ModelTrainer
from src.evaluator import Evaluator
from src.visualizer import Visualizer
from src.exceptions import *

@asynccontextmanager
async def lifespan(_app: FastAPI):
    global pipeline
    saved_pipeline = MODELS_DIR / "ml_pipeline.joblib"
    if saved_pipeline.exists():
        pipeline = MLPipeline.load_pipeline(str(saved_pipeline))
    else:
        config = PipelineConfig(generate_visualizations=False, save_models=True, save_reports=True)
        pipeline = MLPipeline(config)
        pipeline.run_all_pipelines(tune=False, generate_viz=False)
        pipeline.save_pipeline(str(saved_pipeline))
    yield


app = FastAPI(
    title="ML Predictive Analytics API",
    description="End-to-end ML pipeline API for regression, classification, and clustering",
    version="1.0.0",
    lifespan=lifespan,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline: Optional[MLPipeline] = None
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

data_handler = DataHandler(str(DATA_DIR))
models_dir = MODELS_DIR
models_dir.mkdir(parents=True, exist_ok=True)

# Mount static files for frontend (use absolute path to work with uvicorn)
frontend_dir = FRONTEND_DIR
frontend_dir.mkdir(parents=True, exist_ok=True)
app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

# Request/Response Models
class DatasetInfoResponse(BaseModel):
    name: str
    source: str
    task_type: str
    target_column: Optional[str]
    feature_columns: List[str]
    n_samples: int
    n_features: int
    description: str

class DatasetPreviewResponse(BaseModel):
    columns: List[str]
    dtypes: Dict[str, str]
    head: List[Dict[str, Any]]
    tail: List[Dict[str, Any]]
    shape: List[int]
    missing_values: Dict[str, int]
    missing_percentages: Dict[str, float]
    duplicates: int
    numeric_columns: List[str]
    categorical_columns: List[str]
    describe: Dict[str, Any]

class CSVUploadResponse(BaseModel):
    success: bool
    message: str
    dataset_name: Optional[str] = None
    preview: Optional[DatasetPreviewResponse] = None
    suggested_task: Optional[str] = None

class EDARRequest(BaseModel):
    dataset_name: str
    viz_types: Optional[List[str]] = None  # distributions, correlation, boxplots, pairplot, target_dist

class EDARResponse(BaseModel):
    visualizations: List[str]
    message: str

class PreprocessRequest(BaseModel):
    dataset_name: str
    target_column: Optional[str] = None
    task_type: str  # regression, classification, clustering
    feature_columns: Optional[List[str]] = None
    exclude_columns: Optional[List[str]] = None
    scaling_method: str = "standard"  # standard, minmax, robust
    encoding_method: str = "onehot"   # onehot, ordinal
    feature_selection: bool = False
    n_features_to_select: Optional[int] = None
    selection_method: str = "f_regression"  # f_regression, f_classif, mutual_info
    handle_outliers: bool = True
    outlier_method: str = "iqr"
    outlier_threshold: float = 1.5
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True

class PreprocessResponse(BaseModel):
    success: bool
    message: str
    train_shape: List[int]
    test_shape: List[int]
    feature_names_out: List[str]
    target_distribution: Optional[Dict[str, int]] = None

class TrainRequest(BaseModel):
    dataset_name: str
    task_type: str
    model_names: List[str] = Field(min_length=1)
    tune_hyperparameters: bool = False
    cv_folds: int = Field(default=5, ge=2, le=10)
    search_method: str = "grid"  # grid, random
    n_iter: int = 20
    random_state: int = 42

class TrainResponse(BaseModel):
    success: bool
    message: str
    results: Dict[str, Dict[str, float]]
    best_model: Optional[str] = None
    best_metrics: Optional[Dict[str, float]] = None
    training_history: Dict[str, Dict[str, List[float]]] = Field(default_factory=dict)

class EvaluateRequest(BaseModel):
    dataset_name: str
    task_type: str
    model_name: str

class EvaluateResponse(BaseModel):
    success: bool
    message: str
    metrics: Dict[str, float]
    confusion_matrix: Optional[List[List[int]]] = None
    classification_report: Optional[Dict[str, Any]] = None
    roc_curve: Optional[Dict[str, List[float]]] = None

class CompareRequest(BaseModel):
    dataset_name: str
    task_type: str

class CompareResponse(BaseModel):
    success: bool
    message: str
    task_type: str
    comparison: Dict[str, Dict[str, float]]
    best_model: str
    best_metrics: Dict[str, float]

class PredictRequest(BaseModel):
    dataset_name: str
    features: List[Dict[str, Any]]
    model_name: Optional[str] = None

class PredictResponse(BaseModel):
    dataset_name: str
    model_name: str
    predictions: List[float]
    probabilities: Optional[List[List[float]]] = None

class DownloadResponse(BaseModel):
    success: bool
    file_path: str
    file_type: str

# Health check
@app.get("/health")
async def health():
    return {"status": "ok", "pipeline_loaded": pipeline is not None}


@app.get("/summary")
async def dashboard_summary():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not loaded")

    task_types = {result.task_type for result in pipeline.results.values()}
    trained_models = sum(len(result.all_metrics) for result in pipeline.results.values())
    pipeline_datasets = set(pipeline.results)

    for comparison_path in (REPORTS_DIR / "metrics").glob("*_comparison.csv"):
        dataset_name = comparison_path.stem.removesuffix("_comparison")
        if dataset_name in pipeline_datasets:
            continue
        try:
            comparison = pd.read_csv(comparison_path, index_col=0)
            trained_models += len(comparison)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            logger.warning("Skipping invalid comparison file %s: %s", comparison_path, exc)
            continue

        metadata_path = DATA_DIR / f"{dataset_name}.meta.json"
        if metadata_path.exists():
            try:
                task_type = json.loads(metadata_path.read_text()).get("suggested_task")
                if task_type in {"regression", "classification", "clustering"}:
                    task_types.add(task_type)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping invalid dataset metadata %s: %s", metadata_path, exc)

    models_available = (
        len(ModelTrainer.REGRESSION_MODELS)
        + len(ModelTrainer.CLASSIFICATION_MODELS)
        + 1
    )
    return {
        "models_available": models_available,
        "models_trained": trained_models,
        "task_types_evaluated": len(task_types),
    }


# Dataset endpoints
@app.get("/datasets")
async def list_datasets():
    """List all available predefined datasets."""
    predefined = [
            {
                "name": "wine_quality",
                "task_type": "regression",
                "target": "quality",
                "description": "Predict wine quality from physicochemical properties"
            },
            {
                "name": "breast_cancer",
                "task_type": "classification",
                "target": "target",
                "description": "Predict malignant vs benign breast cancer diagnosis"
            },
            {
                "name": "iris",
                "task_type": "clustering",
                "target": None,
                "description": "Cluster iris species from sepal/petal measurements"
            }
        ]
    custom = []
    for meta_path in DATA_DIR.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
            df = pd.read_csv(DATA_DIR / f"{meta['name']}.csv")
            custom.append({
                "name": meta["name"],
                "task_type": meta["suggested_task"],
                "target": meta["target_column"],
                "description": f"Custom dataset with {len(df)} rows",
                "n_samples": len(df),
                "n_features": len(df.columns) - (1 if meta.get("target_column") in df.columns else 0)
            })
        except Exception as exc:
            logger.warning("Skipping invalid custom dataset metadata %s: %s", meta_path, exc)
    return {"predefined": predefined, "custom": custom}


@app.get("/datasets/{name}", response_model=DatasetInfoResponse)
async def get_dataset_info(name: str):
    """Get metadata for a predefined dataset."""
    try:
        _validate_dataset_name(name)
        if name == "wine_quality":
            df = data_handler.load_wine_quality()
            info = data_handler.get_dataset_info(name)
        elif name == "breast_cancer":
            df = data_handler.load_breast_cancer()
            info = data_handler.get_dataset_info(name)
        elif name == "iris":
            df = data_handler.load_iris()
            info = data_handler.get_dataset_info(name)
        else:
            custom_path = DATA_DIR / f"{name}.csv"
            if not custom_path.exists():
                raise HTTPException(status_code=404, detail="Dataset not found")
            df = pd.read_csv(custom_path)
            meta_path = DATA_DIR / f"{name}.meta.json"
            target_column = None
            task_type = "clustering"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                target_column = meta.get("target_column")
                task_type = meta.get("suggested_task", "clustering")
            feature_columns = [c for c in df.columns if c != target_column]
            info = DatasetInfo(
                name=name,
                source="custom-upload",
                task_type=task_type,
                target_column=target_column,
                feature_columns=feature_columns,
                n_samples=len(df),
                n_features=len(feature_columns),
                description=f"Custom dataset uploaded from CSV ({len(df)} rows)"
            )
        return DatasetInfoResponse(**info.__dict__)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to retrieve dataset info")
        raise HTTPException(status_code=500, detail="Could not load dataset metadata")


@app.get("/datasets/{name}/preview", response_model=DatasetPreviewResponse)
async def preview_dataset(name: str, rows: int = 5):
    """Preview dataset with statistics."""
    try:
        _validate_dataset_name(name)
        if name == "wine_quality":
            df = data_handler.load_wine_quality()
        elif name == "breast_cancer":
            df = data_handler.load_breast_cancer()
        elif name == "iris":
            df = data_handler.load_iris()
        else:
            # Check for custom dataset
            custom_path = DATA_DIR / f"{name}.csv"
            if custom_path.exists():
                df = pd.read_csv(custom_path)
            else:
                raise HTTPException(status_code=404, detail="Dataset not found")

        preview = _generate_preview(df)
        return preview
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/datasets/upload", response_model=CSVUploadResponse)
async def upload_dataset(file: UploadFile = File(...)):
    """Upload and validate a custom CSV dataset."""
    try:
        # Validate file type
        if not file.filename or Path(file.filename).suffix.lower() != '.csv':
            raise HTTPException(status_code=400, detail="Only CSV files are supported")

        # Check file size (max 50MB)
        content = await file.read(50 * 1024 * 1024 + 1)
        if len(content) > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File too large (max 50MB)")

        # Save to temp file and validate
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.csv', delete=False) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            # Try reading with different separators
            df = None
            for sep in [',', ';', '\t', '|']:
                try:
                    df = pd.read_csv(tmp_path, sep=sep)
                    if len(df.columns) > 1:
                        break
                except Exception:
                    continue

            if df is None or len(df.columns) < 2:
                raise HTTPException(status_code=400, detail="Could not parse CSV file")

            # Validate dataset
            validation_result = _validate_custom_dataset(df)
            if not validation_result["valid"]:
                raise HTTPException(status_code=400, detail=validation_result["error"])

            # Generate preview
            preview = _generate_preview(df)

            # Suggest task type based on target column
            suggested_task = _suggest_task_type(df)

            # Save to data/raw with sanitized name
            dataset_name = Path(file.filename).stem
            dataset_name = "".join(c for c in dataset_name if c.isalnum() or c in '_-').lower()
            if not dataset_name:
                dataset_name = "uploaded_dataset"
            if dataset_name in {"wine_quality", "breast_cancer", "iris"}:
                dataset_name = f"custom_{dataset_name}"
            save_path = DATA_DIR / f"{dataset_name}.csv"
            save_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(save_path, index=False)

            suggested_target = "target" if "target" in df.columns else df.columns[-1]
            meta_path = DATA_DIR / f"{dataset_name}.meta.json"
            meta_path.write_text(json.dumps({
                "name": dataset_name,
                "target_column": suggested_target,
                "suggested_task": suggested_task
            }, indent=2))

            return CSVUploadResponse(
                success=True,
                message=f"Dataset uploaded successfully as '{dataset_name}'",
                dataset_name=dataset_name,
                preview=preview,
                suggested_task=suggested_task
            )
        finally:
            os.unlink(tmp_path)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/eda", response_model=EDARResponse)
async def generate_eda(request: EDARRequest):
    """Generate EDA visualizations for a dataset."""
    try:
        _validate_dataset_name(request.dataset_name)
        # Load dataset
        if request.dataset_name in ["wine_quality", "breast_cancer", "iris"]:
            if request.dataset_name == "wine_quality":
                df = data_handler.load_wine_quality()
            elif request.dataset_name == "breast_cancer":
                df = data_handler.load_breast_cancer()
            else:
                df = data_handler.load_iris()
        else:
            custom_path = DATA_DIR / f"{request.dataset_name}.csv"
            if not custom_path.exists():
                raise HTTPException(status_code=404, detail="Dataset not found")
            df = pd.read_csv(custom_path)
        target_column = {
            "wine_quality": "quality",
            "breast_cancer": "target",
            "iris": "target",
        }.get(request.dataset_name)
        if target_column is None:
            metadata_path = DATA_DIR / f"{request.dataset_name}.meta.json"
            if metadata_path.exists():
                target_column = json.loads(metadata_path.read_text()).get("target_column")

        if df.empty:
            raise HTTPException(status_code=400, detail="Dataset is empty")

        visualizer = Visualizer()
        viz_paths = []
        viz_types = request.viz_types or ["distributions", "correlation", "boxplots"]
        supported_viz_types = {"distributions", "correlation", "boxplots", "pairplot", "target_dist"}
        invalid_viz_types = set(viz_types) - supported_viz_types
        if invalid_viz_types:
            raise HTTPException(status_code=400, detail=f"Unsupported visualization types: {sorted(invalid_viz_types)}")

        if "distributions" in viz_types:
            path = visualizer.plot_distributions(df, filename=f"{request.dataset_name}_distributions.png")
            viz_paths.append(path)

        if "correlation" in viz_types:
            path = visualizer.plot_correlation_heatmap(df, filename=f"{request.dataset_name}_correlation.png")
            viz_paths.append(path)

        if "boxplots" in viz_types:
            path = visualizer.plot_boxplots(df, filename=f"{request.dataset_name}_boxplots.png")
            viz_paths.append(path)

        if "pairplot" in viz_types:
            path = visualizer.plot_pairplot(df, filename=f"{request.dataset_name}_pairplot.png")
            viz_paths.append(path)

        if "target_dist" in viz_types and target_column in df.columns:
            path = visualizer.plot_target_distribution(
                df[target_column],
                filename=f"{request.dataset_name}_target_dist.png",
            )
            viz_paths.append(path)

        return EDARResponse(visualizations=viz_paths, message=f"Generated {len(viz_paths)} visualizations")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/preprocess", response_model=PreprocessResponse)
async def preprocess_dataset(request: PreprocessRequest):
    """Preprocess dataset and split into train/test."""
    try:
        _validate_dataset_name(request.dataset_name)
        if request.task_type not in {"regression", "classification", "clustering"}:
            raise HTTPException(status_code=400, detail="Unsupported task type")
        if not 0.05 <= request.test_size < 1:
            raise HTTPException(status_code=400, detail="test_size must be between 0.05 and 1")
        # Load dataset
        if request.dataset_name in ["wine_quality", "breast_cancer", "iris"]:
            if request.dataset_name == "wine_quality":
                df = data_handler.load_wine_quality()
            elif request.dataset_name == "breast_cancer":
                df = data_handler.load_breast_cancer()
            else:
                df = data_handler.load_iris()
        else:
            custom_path = DATA_DIR / f"{request.dataset_name}.csv"
            if not custom_path.exists():
                raise HTTPException(status_code=404, detail="Dataset not found")
            df = pd.read_csv(custom_path)

        if len(df) < 5:
            raise HTTPException(status_code=400, detail="At least 5 rows are required for preprocessing")
        if request.task_type != "clustering" and not request.target_column:
            raise HTTPException(status_code=400, detail="Target column is required for supervised tasks")
        if request.target_column and request.target_column not in df.columns:
            raise HTTPException(status_code=400, detail=f"Target column '{request.target_column}' not found")
        if request.target_column and df[request.target_column].isna().any():
            raise HTTPException(status_code=400, detail="Target column contains missing values")
        if request.task_type == "classification" and df[request.target_column].nunique() < 2:
            raise HTTPException(status_code=400, detail="Classification requires at least two target classes")
        if request.task_type != "clustering":
            n_test = int(np.ceil(len(df) * request.test_size))
            n_train = len(df) - n_test
            if n_test < 1 or n_train < 2:
                raise HTTPException(status_code=400, detail="Split leaves too few training or test samples")
            if request.task_type == "classification" and request.stratify:
                class_count = int(df[request.target_column].nunique())
                if df[request.target_column].value_counts().min() < 2:
                    raise HTTPException(status_code=400, detail="Each class needs at least two samples for a stratified split")
                if n_test < class_count or n_train < class_count:
                    raise HTTPException(status_code=400, detail="Train/test split is too small to preserve all classes")

        excluded = request.exclude_columns or []
        missing_excluded = [column for column in excluded if column not in df.columns]
        if missing_excluded:
            raise HTTPException(status_code=400, detail=f"Unknown excluded columns: {missing_excluded}")

        # Select features
        if request.feature_columns:
            missing_features = [column for column in request.feature_columns if column not in df.columns]
            if missing_features:
                raise HTTPException(status_code=400, detail=f"Unknown feature columns: {missing_features}")
            selected_features = [column for column in request.feature_columns if column not in excluded]
            if request.target_column in selected_features:
                raise HTTPException(status_code=400, detail="Target column cannot be used as a feature")
            X = df[selected_features]
        elif excluded:
            columns_to_drop = list(excluded)
            if request.target_column in df.columns and request.target_column not in columns_to_drop:
                columns_to_drop.append(request.target_column)
            X = df.drop(columns=columns_to_drop)
        else:
            X = df.drop(columns=[request.target_column]) if request.target_column and request.target_column in df.columns else df

        if X.empty or X.shape[1] == 0:
            raise HTTPException(status_code=400, detail="No feature columns remain after selection")

        y = df[request.target_column] if request.target_column and request.target_column in df.columns else None

        # Split data
        from sklearn.model_selection import train_test_split
        if request.stratify and request.task_type == "classification" and y is not None:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=request.test_size, random_state=request.random_state, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=request.test_size, random_state=request.random_state
            ) if y is not None else (X, pd.DataFrame(), None, None)

        # Feature engineering
        fe_config = FeatureEngineerConfig(
            scaling_method=request.scaling_method,
            encoding_method=request.encoding_method,
            feature_selection=request.feature_selection,
            n_features_to_select=request.n_features_to_select,
            selection_method=request.selection_method,
            handle_outliers=request.handle_outliers,
            outlier_method=request.outlier_method,
            outlier_threshold=request.outlier_threshold
        )
        fe = FeatureEngineer(fe_config)

        if request.task_type == "clustering" or y is None:
            X_train_transformed = fe.fit_transform(X_train, task_type=request.task_type)
            X_test_transformed = fe.transform(X_test) if len(X_test) > 0 else np.array([])
            target_dist = None
        else:
            X_train_transformed = fe.fit_transform(X_train, y_train, task_type=request.task_type)
            X_test_transformed = fe.transform(X_test)
            target_dist = ({str(k): int(v) for k, v in y_train.value_counts().to_dict().items()}
                           if y_train is not None else None)

        # Save feature engineer for this dataset
        fe_path = models_dir / f"feature_engineer_{request.dataset_name}.joblib"
        fe.save(str(fe_path))
        preprocess_state_path = models_dir / f"{request.dataset_name}_preprocess.joblib"
        joblib.dump({
            "target_column": request.target_column,
            "task_type": request.task_type,
            "feature_columns": request.feature_columns,
            "exclude_columns": request.exclude_columns,
            "test_size": request.test_size,
            "random_state": request.random_state,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "X_train_transformed": X_train_transformed,
            "X_test_transformed": X_test_transformed
        }, preprocess_state_path)

        return PreprocessResponse(
            success=True,
            message="Preprocessing completed",
            train_shape=list(X_train_transformed.shape),
            test_shape=list(X_test_transformed.shape) if len(X_test_transformed) > 0 else [0, 0],
            feature_names_out=fe.feature_names_out_,
            target_distribution=target_dist
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Preprocessing failed")
        raise HTTPException(status_code=500, detail="Preprocessing failed")


@app.post("/train", response_model=TrainResponse)
async def train_models(request: TrainRequest):
    """Train multiple models for a dataset."""
    try:
        _validate_dataset_name(request.dataset_name)
        if request.task_type not in {"regression", "classification", "clustering"}:
            raise HTTPException(status_code=400, detail="Unsupported task type")
        if not request.model_names:
            raise HTTPException(status_code=400, detail="Select at least one model")
        state_path = models_dir / f"{request.dataset_name}_preprocess.joblib"
        if not state_path.exists():
            raise HTTPException(status_code=400, detail="Preprocessing state not found")
        state = joblib.load(state_path)
        if state.get("task_type") != request.task_type:
            raise HTTPException(status_code=400, detail="Task type does not match preprocessing configuration")
        if "mlp" in request.model_names and len(state["X_train_transformed"]) < 20:
            raise HTTPException(status_code=400, detail="Neural network training requires at least 20 training samples")
        available_models = ModelTrainer(
            models_dir=str(models_dir)
        )
        supported_models = {
            "regression": set(available_models.REGRESSION_MODELS),
            "classification": set(available_models.CLASSIFICATION_MODELS),
            "clustering": {"kmeans"},
        }[request.task_type]
        invalid_models = set(request.model_names) - supported_models
        if invalid_models:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported {request.task_type} models: {sorted(invalid_models)}",
            )
        # Load preprocessed data
        fe_path = models_dir / f"feature_engineer_{request.dataset_name}.joblib"
        if not fe_path.exists():
            raise HTTPException(status_code=400, detail="Dataset not preprocessed. Call /preprocess first.")
        X_train_transformed = state["X_train_transformed"]
        X_test_transformed = state["X_test_transformed"]
        y_train = state["y_train"]
        y_test = state["y_test"]

        # Train models
        trainer = ModelTrainer(models_dir=str(models_dir))
        results = {}

        if request.task_type == "regression":
            for model_name in request.model_names:
                if request.tune_hyperparameters:
                    trainer.tune_hyperparameters(model_name, X_train_transformed, y_train.values, 'regression',
                                                cv_folds=request.cv_folds, search_method=request.search_method,
                                                n_iter=request.n_iter, random_state=request.random_state)
                else:
                    trainer.train(model_name, X_train_transformed, y_train.values, 'regression',
                                random_state=request.random_state)

                if y_test is not None and len(y_test) > 0:
                    results[model_name] = trainer.evaluate_regression(model_name, X_test_transformed, y_test.values)
                else:
                    results[model_name] = {"mae": 0, "mse": 0, "rmse": 0, "r2": 0}

        elif request.task_type == "classification":
            for model_name in request.model_names:
                if request.tune_hyperparameters:
                    trainer.tune_hyperparameters(model_name, X_train_transformed, y_train.values, 'classification',
                                                cv_folds=request.cv_folds, search_method=request.search_method,
                                                n_iter=request.n_iter, random_state=request.random_state)
                else:
                    trainer.train(model_name, X_train_transformed, y_train.values, 'classification',
                                random_state=request.random_state)

                if y_test is not None and len(y_test) > 0:
                    results[model_name] = trainer.evaluate_classification(model_name, X_test_transformed, y_test.values)
                else:
                    results[model_name] = {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}

        elif request.task_type == "clustering":
            for model_name in request.model_names:
                trainer.train(
                    model_name,
                    X_train_transformed,
                    None,
                    'clustering',
                    hyperparameters={"n_clusters": min(3, len(X_train_transformed))},
                    random_state=request.random_state,
                )
                evaluation_data = X_test_transformed if len(X_test_transformed) > 1 else X_train_transformed
                results[model_name] = trainer.evaluate_clustering(model_name, evaluation_data)

        # Compare and find best
        evaluator = Evaluator(str(REPORTS_DIR / "metrics"))
        if request.task_type == "regression":
            comparison_df = evaluator.compare_regression_models(results)
            best_model, best_metrics = evaluator.get_best_model(comparison_df, 'regression')
        elif request.task_type == "classification":
            comparison_df = evaluator.compare_classification_models(results)
            best_model, best_metrics = evaluator.get_best_model(comparison_df, 'classification')
        else:
            comparison_df = evaluator.compare_clustering_models(results)
            best_model, best_metrics = evaluator.get_best_model(comparison_df, 'clustering')

        evaluator.save_comparison(comparison_df, f"{request.dataset_name}_comparison.csv")
        evaluator.generate_report(
            request.dataset_name,
            request.task_type,
            comparison_df,
            best_model,
            best_metrics,
        )

        # Save models
        for model_name in request.model_names:
            if model_name in trainer.trained_models:
                trainer.save_model(model_name, str(models_dir / f"{model_name}_{request.dataset_name}.joblib"))

        training_history = {}
        for model_name, model in trainer.trained_models.items():
            if hasattr(model, "loss_curve_"):
                history = {"loss": [float(value) for value in model.loss_curve_]}
                validation_scores = getattr(model, "validation_scores_", None)
                if validation_scores is not None:
                    history["validation_score"] = [
                        float(value) for value in validation_scores if np.isfinite(value)
                    ]
                training_history[model_name] = history

        return TrainResponse(
            success=True,
            message=f"Trained {len(request.model_names)} models",
            results=results,
            best_model=best_model,
            best_metrics=best_metrics,
            training_history=training_history
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Model training failed")
        raise HTTPException(status_code=500, detail="Model training failed")


@app.post("/evaluate", response_model=EvaluateResponse)
async def evaluate_model(request: EvaluateRequest):
    """Evaluate a specific model in detail."""
    try:
        _validate_dataset_name(request.dataset_name)
        if request.task_type not in {"regression", "classification", "clustering"}:
            raise HTTPException(status_code=400, detail="Unsupported task type")
        _validate_model_name(request.model_name)
        supported_models = {
            "regression": set(ModelTrainer.REGRESSION_MODELS),
            "classification": set(ModelTrainer.CLASSIFICATION_MODELS),
            "clustering": {"kmeans"},
        }[request.task_type]
        if request.model_name not in supported_models:
            raise HTTPException(status_code=400, detail="Model is incompatible with the requested task")

        if pipeline is not None and request.dataset_name in pipeline.results:
            result = pipeline.results[request.dataset_name]
            if request.task_type != result.task_type:
                raise HTTPException(status_code=400, detail="Task type does not match the saved pipeline")
            saved_metrics = result.all_metrics.get(request.model_name)
            if saved_metrics is None:
                raise HTTPException(status_code=404, detail="Model results not found for this dataset")
            metrics = {
                key: float(value)
                for key, value in saved_metrics.items()
                if np.isscalar(value) and np.isfinite(value)
            }
            return EvaluateResponse(
                success=True,
                message="Loaded evaluation from persisted pipeline results",
                metrics=metrics,
            )

        model_path = models_dir / f"{request.model_name}_{request.dataset_name}.joblib"
        if not model_path.exists():
            raise HTTPException(status_code=404, detail="Model not found")

        # Load model and the exact preprocessing split used during training
        trainer = ModelTrainer(models_dir=str(models_dir))
        trainer.load_model(request.model_name, str(model_path))
        state_path = models_dir / f"{request.dataset_name}_preprocess.joblib"
        if not state_path.exists():
            raise HTTPException(status_code=400, detail="Dataset not preprocessed")
        state = joblib.load(state_path)
        X_test_transformed = state["X_test_transformed"]
        y_test = state["y_test"]

        evaluator = Evaluator()
        metrics = {}
        confusion_matrix = None
        classification_report = None
        roc_curve = None

        if request.task_type == "regression":
            y_pred = trainer.predict(request.model_name, X_test_transformed)
            metrics = trainer.evaluate_regression(request.model_name, X_test_transformed, y_test.values)

        elif request.task_type == "classification":
            y_pred = trainer.predict(request.model_name, X_test_transformed)
            metrics = trainer.evaluate_classification(request.model_name, X_test_transformed, y_test.values)

            # Confusion matrix
            cm = evaluator.get_confusion_matrix(y_test.values, y_pred)
            confusion_matrix = cm.values.tolist()

            # Classification report
            classification_report = evaluator.get_classification_report(y_test.values, y_pred)

            # ROC curve for binary
            if len(np.unique(y_test)) == 2 and hasattr(trainer.trained_models[request.model_name], 'predict_proba'):
                y_proba = trainer.predict_proba(request.model_name, X_test_transformed)
                fpr, tpr, _ = evaluator.get_roc_curve(y_test.values, y_proba)
                roc_curve = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}

        elif request.task_type == "clustering":
            X_train_transformed = state["X_train_transformed"]
            X_test_transformed = state["X_test_transformed"]
            evaluation_data = X_test_transformed if len(X_test_transformed) > 1 else X_train_transformed
            metrics = trainer.evaluate_clustering(request.model_name, evaluation_data)

        return EvaluateResponse(
            success=True,
            message="Evaluation completed",
            metrics=metrics,
            confusion_matrix=confusion_matrix,
            classification_report=classification_report,
            roc_curve=roc_curve
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Model evaluation failed")
        raise HTTPException(status_code=500, detail="Model evaluation failed")


@app.post("/compare", response_model=CompareResponse)
async def compare_models(request: CompareRequest):
    """Compare all trained models for a dataset."""
    try:
        _validate_dataset_name(request.dataset_name)
        if request.task_type not in {"regression", "classification", "clustering"}:
            raise HTTPException(status_code=400, detail="Unsupported task type")
        # Load all model results from saved files
        results = {}
        model_files = list(models_dir.glob(f"*_{request.dataset_name}.joblib"))

        # For simplicity, we'll load from the last training run's comparison
        comparison_path = REPORTS_DIR / "metrics" / f"{request.dataset_name}_comparison.csv"
        if not comparison_path.exists():
            raise HTTPException(status_code=404, detail="No comparison found. Train models first.")

        comparison_df = pd.read_csv(comparison_path, index_col=0)

        evaluator = Evaluator()
        if request.task_type == "regression":
            best_model, best_metrics = evaluator.get_best_model(comparison_df, 'regression')
        elif request.task_type == "classification":
            best_model, best_metrics = evaluator.get_best_model(comparison_df, 'classification')
        else:
            best_model, best_metrics = evaluator.get_best_model(comparison_df, 'clustering')

        return CompareResponse(
            success=True,
            message="Comparison retrieved",
            task_type=request.task_type,
            comparison=comparison_df.to_dict('index'),
            best_model=best_model,
            best_metrics=best_metrics
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Make predictions on new data."""
    try:
        _validate_dataset_name(request.dataset_name)
        if not request.features:
            raise HTTPException(status_code=400, detail="At least one feature row is required")
        df = pd.DataFrame(request.features)
        probabilities = None
        if request.model_name:
            _validate_model_name(request.model_name)

        if request.dataset_name in ["wine_quality", "breast_cancer", "iris"]:
            if pipeline is None:
                raise HTTPException(status_code=503, detail="Pipeline not loaded")
            if request.dataset_name not in pipeline.results:
                raise HTTPException(status_code=404, detail="Dataset not in trained pipeline")
            model_name = request.model_name or pipeline.results[request.dataset_name].best_model
            predictions = pipeline.predict(request.dataset_name, df, model_name)
            if hasattr(pipeline.model_trainer.trained_models.get(model_name), 'predict_proba'):
                fe = FeatureEngineer.load(str(models_dir / f"feature_engineer_{request.dataset_name}.joblib"))
                probabilities = pipeline.model_trainer.predict_proba(model_name, fe.transform(df)).tolist()
        else:
            fe_path = models_dir / f"feature_engineer_{request.dataset_name}.joblib"
            if not fe_path.exists():
                raise HTTPException(status_code=404, detail="Dataset is not preprocessed")
            comparison_path = REPORTS_DIR / "metrics" / f"{request.dataset_name}_comparison.csv"
            if not comparison_path.exists():
                raise HTTPException(status_code=404, detail="No trained models found")
            comparison = pd.read_csv(comparison_path, index_col=0)
            model_name = request.model_name
            if model_name is None:
                model_name = comparison.index[0]
            model_path = models_dir / f"{model_name}_{request.dataset_name}.joblib"
            if not model_path.exists():
                raise HTTPException(status_code=404, detail="Model not found")
            fe = FeatureEngineer.load(str(fe_path))
            trainer = ModelTrainer(models_dir=str(models_dir))
            trainer.load_model(model_name, str(model_path))
            X_transformed = fe.transform(df)
            predictions = trainer.predict(model_name, X_transformed)
            if hasattr(trainer.trained_models[model_name], 'predict_proba'):
                probabilities = trainer.predict_proba(model_name, X_transformed).tolist()

        return PredictResponse(
            dataset_name=request.dataset_name,
            model_name=model_name,
            predictions=predictions.tolist(),
            probabilities=probabilities
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")


@app.get("/download/model/{dataset_name}/{model_name}")
async def download_model(dataset_name: str, model_name: str):
    """Download a trained model."""
    _validate_dataset_name(dataset_name)
    _validate_model_name(model_name)
    model_path = models_dir / f"{model_name}_{dataset_name}.joblib"
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Model not found")
    return FileResponse(model_path, filename=f"{model_name}_{dataset_name}.joblib")


@app.get("/download/feature-engineer/{dataset_name}")
async def download_feature_engineer(dataset_name: str):
    """Download feature engineer for a dataset."""
    _validate_dataset_name(dataset_name)
    fe_path = models_dir / f"feature_engineer_{dataset_name}.joblib"
    if not fe_path.exists():
        raise HTTPException(status_code=404, detail="Feature engineer not found")
    return FileResponse(fe_path, filename=f"feature_engineer_{dataset_name}.joblib")


@app.get("/download/report/{dataset_name}")
async def download_report(dataset_name: str):
    """Download evaluation report."""
    _validate_dataset_name(dataset_name)
    report_path = REPORTS_DIR / "metrics" / f"{dataset_name}_evaluation_report.md"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(report_path, filename=f"{dataset_name}_evaluation_report.md")


@app.get("/download/comparison/{dataset_name}")
async def download_comparison(dataset_name: str):
    """Download model comparison CSV."""
    _validate_dataset_name(dataset_name)
    comp_path = REPORTS_DIR / "metrics" / f"{dataset_name}_comparison.csv"
    if not comp_path.exists():
        raise HTTPException(status_code=404, detail="Comparison not found")
    return FileResponse(comp_path, filename=f"{dataset_name}_comparison.csv")


@app.get("/visualizations/{dataset_name}/{viz_name}")
async def get_visualization(dataset_name: str, viz_name: str):
    """Get a generated visualization."""
    _validate_dataset_name(dataset_name)
    if Path(viz_name).name != viz_name:
        raise HTTPException(status_code=400, detail="Invalid visualization name")
    viz_path = REPORTS_DIR / "figures" / viz_name
    if not viz_path.exists():
        # Try with dataset prefix
        viz_path = REPORTS_DIR / "figures" / f"{dataset_name}_{viz_name}"
    if not viz_path.exists():
        raise HTTPException(status_code=404, detail="Visualization not found")
    return FileResponse(viz_path)


@app.get("/visualizations/{dataset_name}")
async def list_visualizations(dataset_name: str):
    """List generated visualizations for a dataset."""
    _validate_dataset_name(dataset_name)
    files = sorted((REPORTS_DIR / "figures").glob(f"{dataset_name}_*.png"))
    return {
        "visualizations": [
            {"name": file.name, "url": f"/visualizations/{dataset_name}/{file.name}"}
            for file in files
        ]
    }


# Helper functions
def _validate_dataset_name(name: str) -> None:
    """Reject dataset identifiers that could escape their configured directories."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", name or ""):
        raise HTTPException(status_code=400, detail="Invalid dataset name")


def _validate_model_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", name or ""):
        raise HTTPException(status_code=400, detail="Invalid model name")


def _generate_preview(df: pd.DataFrame) -> DatasetPreviewResponse:
    """Generate dataset preview with statistics."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    duplicates = df.duplicated().sum()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    return DatasetPreviewResponse(
        columns=df.columns.tolist(),
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
        head=df.head().to_dict('records'),
        tail=df.tail().to_dict('records'),
        shape=list(df.shape),
        missing_values=missing.to_dict(),
        missing_percentages=missing_pct.to_dict(),
        duplicates=int(duplicates),
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        describe=df.describe(include='all').to_dict()
    )


def _validate_custom_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate custom dataset."""
    if df.empty:
        return {"valid": False, "error": "Dataset is empty"}

    if len(df.columns) < 2:
        return {"valid": False, "error": "Dataset must have at least 2 columns"}

    # Check for duplicate column names
    if df.columns.duplicated().any():
        return {"valid": False, "error": "Duplicate column names found"}

    # Check for at least some numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) == 0:
        return {"valid": False, "error": "Dataset must have at least one numeric column"}

    # Check for reasonable size
    if len(df) > 100000:
        return {"valid": False, "error": "Dataset too large (max 100,000 rows)"}

    return {"valid": True}


def _suggest_task_type(df: pd.DataFrame) -> str:
    """Suggest ML task type based on data characteristics."""
    # Heuristic: if last column or 'target' column is categorical with few unique values -> classification
    # If numeric with many unique values -> regression
    # If no clear target -> clustering

    potential_targets = ['target', 'label', 'class', 'y', 'outcome']
    target_col = None

    for col in potential_targets:
        if col in df.columns:
            target_col = col
            break

    if target_col is None:
        target_col = df.columns[-1]

    target_series = df[target_col]
    unique_count = target_series.nunique()

    if target_series.dtype == 'object' or (target_series.dtype in ['int64', 'float64'] and unique_count <= 20):
        if unique_count == 2:
            return "classification"
        elif unique_count <= 10:
            return "classification"
        else:
            return "regression"
    else:
        return "regression"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)