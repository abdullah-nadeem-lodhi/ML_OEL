# Architecture Documentation

## Overview

The ML Predictive Analytics system follows a modular, object-oriented architecture designed for maintainability, reusability, and academic rigor. The system consists of six core classes that work together through a central pipeline coordinator.

## Class Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         MLPipeline                              │
│  (Coordinates all components, manages workflows)               │
└──────────────┬──────────────┬──────────────┬────────────────────┘
               │              │              │
        ┌──────▼──────┐ ┌─────▼─────┐ ┌─────▼─────┐
        │ DataHandler │ │FeatureEng.│ │ModelTrainer│
        └──────┬──────┘ └─────┬─────┘ └─────┬─────┘
               │              │              │
        ┌──────▼──────────────▼──────────────▼─────┐
        │              Evaluator                    │
        └──────────────────┬────────────────────────┘
                           │
                  ┌────────▼────────┐
                  │    Visualizer   │
                  └─────────────────┘
```

## Core Components

### 1. DataHandler (`src/data_handler.py`)

**Responsibilities:**
- Dataset acquisition from UCI repository and scikit-learn
- Data validation (schema, types, missing values, duplicates)
- Train/test splitting with stratification support
- Missing value imputation (mean, median, drop)
- Outlier detection (IQR, Z-score)
- Duplicate removal

**Key Methods:**
- `load_wine_quality()` - Load Wine Quality dataset
- `load_breast_cancer()` - Load Breast Cancer dataset
- `load_iris()` - Load Iris dataset
- `split_dataset()` - Stratified or random split
- `handle_missing_values()` - Imputation strategies
- `detect_outliers()` - Statistical outlier detection

**Design Decisions:**
- Uses `ucimlrepo` for UCI datasets with local fallback
- Validates all datasets on load with custom exceptions
- Stores dataset metadata in `DatasetInfo` dataclass
- Supports both classification and regression splitting strategies

### 2. FeatureEngineer (`src/feature_engineer.py`)

**Responsibilities:**
- Feature transformation pipelines
- Numerical scaling (Standard, MinMax, Robust)
- Categorical encoding (OneHot, Ordinal)
- Feature selection (SelectKBest with f-regression, f-classif, mutual_info)
- PCA for dimensionality reduction
- Outlier clipping

**Key Classes:**
- `FeatureEngineerConfig` - Configuration dataclass
- `OutlierClipper` - Custom transformer for outlier clipping
- `FeatureEngineer` - Main class with fit/transform interface

**Design Decisions:**
- Uses scikit-learn `ColumnTransformer` for leakage-safe preprocessing
- Separate pipelines for numeric and categorical features
- Feature selection only when target provided (supervised)
- PCA fitted on transformed features, not raw data

### 3. ModelTrainer (`src/model_trainer.py`)

**Responsibilities:**
- Model registry for all algorithms
- Model initialization with hyperparameters
- Training and hyperparameter tuning (GridSearchCV, RandomizedSearchCV)
- Cross-validation
- Prediction and probability estimation
- Model persistence (joblib)
- Evaluation metrics computation

**Model Registry:**
- **Regression**: LinearRegression, DecisionTreeRegressor, RandomForestRegressor, MLPRegressor
- **Classification**: LogisticRegression, SVC, KNeighborsClassifier, GaussianNB, DecisionTreeClassifier, RandomForestClassifier, MLPClassifier
- **Clustering**: KMeans, PCA

**Design Decisions:**
- Default hyperparameter grids for all models
- Supports both grid and random search
- Automatic random_state propagation
- Separate evaluation methods per task type

### 4. Evaluator (`src/evaluator.py`)

**Responsibilities:**
- Metric calculation for all task types
- Model comparison and ranking
- Best model selection
- Report generation (CSV, JSON, Markdown)
- Confusion matrix, ROC curves, PR curves

**Metrics by Task:**
- **Regression**: MAE, MSE, RMSE, R²
- **Classification**: Accuracy, Precision, Recall, F1, ROC-AUC
- **Clustering**: Silhouette, Inertia, Explained Variance

**Design Decisions:**
- Dataclass containers for type-safe metrics
- Comparison DataFrames with CV scores
- Automatic sorting by primary metric (R², F1, Silhouette)
- Markdown report generation

### 5. Visualizer (`src/visualizer.py`)

**Responsibilities:**
- EDA visualizations (distributions, correlations, boxplots, pairplots)
- Evaluation plots (confusion matrix, ROC, PR curves, regression predictions)
- Clustering visualizations (K-Means clusters, PCA components, silhouette analysis)
- Feature importance plots
- Learning curves

**Design Decisions:**
- Uses matplotlib + seaborn for publication-quality figures
- Consistent styling across all plots
- Automatic figure saving with configurable DPI
- PCA projection for high-dimensional cluster visualization

### 6. MLPipeline (`src/ml_pipeline.py`)

**Responsibilities:**
- End-to-end workflow coordination
- Dataset-specific pipeline execution
- Result aggregation and summary
- Prediction on new data
- Pipeline persistence

**Pipeline Config:**
- `PipelineConfig` - Centralized configuration
- `PipelineResults` - Structured result container

**Design Decisions:**
- Separate pipeline methods per dataset
- Generates visualizations per dataset
- Saves models and feature engineers per dataset
- Provides `predict()` interface for deployment

## Exception Hierarchy

```
MLProjectError (base)
├── DatasetError
│   ├── DatasetNotFoundError
│   ├── InvalidFileFormatError
│   ├── MissingColumnError
│   ├── InvalidDataTypeError
│   ├── InvalidTargetError
│   └── EmptyDatasetError
├── PreprocessingError
│   ├── ScalingError
│   ├── EncodingError
│   ├── FeatureSelectionError
│   └── DataLeakageError
├── ModelError
│   ├── ModelTrainingError
│   ├── ModelPredictionError
│   ├── ModelNotFoundError
│   └── HyperparameterError
├── EvaluationError
│   └── MetricCalculationError
├── VisualizationError
├── SerializationError
│   ├── ModelSaveError
│   └── ModelLoadError
├── PipelineError
├── ConfigurationError
└── APIError
    └── ValidationError
```

## Data Flow

```
Raw Data (UCI/sklearn)
       │
       ▼
┌──────────────────┐
│   DataHandler    │  ← Validation, splitting
│  load_*()        │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  FeatureEngineer │  ← Fit on train, transform both
│  fit_transform() │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   ModelTrainer   │  ← Train, tune, evaluate
│  train_all_*()   │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│    Evaluator     │  ← Compare, select best
│  compare_*()     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│    Visualizer    │  ← Generate all plots
│  plot_*()        │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   MLPipeline     │  ← Coordinate, persist, report
│  run_*_pipeline()│
└──────────────────┘
```

## Leakage Prevention

1. **Train-Only Fitting**: All preprocessors fitted only on training data
2. **Pipeline Encapsulation**: ColumnTransformer ensures proper separation
3. **Stratified Splitting**: Preserves class distribution for classification
4. **No Target in Unsupervised**: Iris clustering uses only features
5. **Cross-Validation**: Proper CV within training set only

## Configuration Management

- `PipelineConfig` centralizes all pipeline parameters
- `FeatureEngineerConfig` controls preprocessing choices
- `ModelConfig` for individual model settings (future extensibility)
- Command-line arguments override defaults in `run.py`

## Extensibility Points

1. **New Datasets**: Add method to DataHandler, register in MLPipeline
2. **New Models**: Add to ModelTrainer registry, add default param grid
3. **New Metrics**: Extend Evaluator with new metric functions
4. **New Visualizations**: Add methods to Visualizer class
5. **New Preprocessing**: Extend FeatureEngineerConfig and build_preprocessor()