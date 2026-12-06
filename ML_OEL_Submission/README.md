# ML Predictive Analytics

A comprehensive end-to-end Machine Learning Predictive Analytics system demonstrating professional ML engineering practices.

## Project Overview

This project implements a complete ML pipeline for three classic datasets:

1. **Wine Quality** (Regression) - Predict wine quality from physicochemical properties
2. **Breast Cancer Wisconsin** (Classification) - Predict malignant vs benign diagnosis
3. **Iris** (Clustering/Dimensionality Reduction) - Explore species patterns without labels

## Features

- **Object-Oriented Architecture**: Six core classes (DataHandler, FeatureEngineer, ModelTrainer, Evaluator, Visualizer, MLPipeline)
- **Data Validation**: Schema validation, missing value handling, outlier detection, duplicate removal
- **Feature Engineering**: Scaling (Standard/MinMax/Robust), Encoding (OneHot/Ordinal), Feature Selection, PCA
- **Multiple Algorithms**:
  - Regression: Linear Regression, Decision Tree, Random Forest, MLP
  - Classification: Logistic Regression, SVM, KNN, Naive Bayes, Decision Tree, Random Forest, MLP
  - Clustering: K-Means, PCA
- **Comprehensive Evaluation**: MAE, MSE, RMSE, R², Accuracy, Precision, Recall, F1, ROC-AUC, Silhouette Score
- **Visualizations**: Distributions, correlations, confusion matrices, ROC curves, regression plots, cluster visualizations, PCA analysis
- **Exception Handling**: Custom exception hierarchy for all failure modes
- **Unit and API Testing**: pytest coverage for core components, end-to-end API routes, and error handling
- **Dynamic Datasets**: CSV upload, inspection, custom preprocessing, training, and prediction
- **API Server**: FastAPI with prediction endpoints
- **Docker Support**: Containerized deployment
- **Reproducibility**: Fixed random seeds, explicit dependencies, model persistence
- **Offline dataset**: The combined UCI Wine Quality CSV is included for repeatable loading

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Run all pipelines
python run.py run --dataset all --no-viz --save models/ml_pipeline.joblib

# Start API server and frontend
python run.py api
```

Open the application at <http://localhost:8000/app/> and the interactive API docs at
<http://localhost:8000/docs>. If `models/ml_pipeline.joblib` exists, the API loads it;
otherwise it trains and saves the predefined pipelines on startup.

## Project Structure

```
ML-Predictive-Analytics/
├── data/
│   ├── raw/
│   │   └── winequality.csv
│   └── processed/
├── src/
│   ├── __init__.py
│   ├── data_handler.py
│   ├── feature_engineer.py
│   ├── model_trainer.py
│   ├── evaluator.py
│   ├── visualizer.py
│   ├── ml_pipeline.py
│   └── exceptions.py
├── models/
├── reports/
│   ├── figures/
│   ├── metrics/
│   └── generated_reports/
├── tests/
│   ├── conftest.py
│   ├── test_data_handler.py
│   ├── test_feature_engineer.py
│   ├── test_model_trainer.py
│   ├── test_evaluator.py
│   ├── test_pipeline.py
│   └── test_api.py
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── api/
│   └── main.py
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   ├── testing.md
│   ├── api.md
│   ├── deployment.md
│   ├── experiment-results.md
│   ├── diagrams/
│   └── report/
├── requirements.txt
├── README.md
├── .gitignore
├── Dockerfile
└── run.py
```

## Architecture

### Core Classes

| Class | Responsibility |
|-------|---------------|
| `DataHandler` | Dataset acquisition, validation, splitting |
| `FeatureEngineer` | Preprocessing pipelines, scaling, encoding, feature selection, PCA |
| `ModelTrainer` | Model initialization, training, hyperparameter tuning, persistence |
| `Evaluator` | Metrics calculation, model comparison, best model selection |
| `Visualizer` | EDA plots, evaluation visualizations, clustering/PCA plots |
| `MLPipeline` | Coordinates all components, manages complete workflows |

### Data Leakage Prevention

- All preprocessing fitted only on training data
- Scikit-learn Pipelines and ColumnTransformers used
- Stratified splitting for classification
- Imputers, encoders, scalers, outlier bounds, and feature selection are fitted only on training rows
- Test rows are transformed using the training-fitted preprocessor and held out for evaluation

## Algorithms

### Regression (Wine Quality)
| Algorithm | Use Case |
|-----------|----------|
| Linear Regression | Baseline linear model |
| Decision Tree | Non-linear relationships |
| Random Forest | Ensemble, handles interactions |
| MLP Regressor | Neural network approximation |

### Classification (Breast Cancer)
| Algorithm | Use Case |
|-----------|----------|
| Logistic Regression | Linear decision boundary |
| SVM | Complex boundaries with kernel trick |
| KNN | Instance-based learning |
| Naive Bayes | Probabilistic, fast |
| Decision Tree | Interpretable rules |
| Random Forest | Robust ensemble |
| MLP Classifier | Deep learning approach |

### Unsupervised (Iris)
| Algorithm | Use Case |
|-----------|----------|
| K-Means | Centroid-based clustering |
| PCA | Dimensionality reduction and visualization (not ranked as a clustering algorithm) |

## Evaluation Metrics

### Regression
- **MAE**: Mean Absolute Error
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **R²**: Coefficient of Determination

### Classification
- **Accuracy**: Overall correctness
- **Precision**: Positive predictive value
- **Recall**: Sensitivity
- **F1-Score**: Harmonic mean of precision/recall
- **ROC-AUC**: Area under ROC curve (binary)

### Clustering
- **Inertia**: Within-cluster sum of squares
- **Silhouette Score**: Cluster separation quality

## API Usage

```bash
# Start server
python run.py api

# Health check
curl http://localhost:8000/health

# List datasets
curl http://localhost:8000/datasets

# Open interactive API documentation
start http://localhost:8000/docs
```

See [API reference](docs/api.md) for all endpoints and request shapes.

## Testing

```bash
# Run all tests
python -m pytest -q

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Docker

```bash
# Build image
docker build -t ml-predictive-analytics .

# Run container
docker run -p 8000:8000 ml-predictive-analytics
```

## Verified Experiment Results

Results use a fixed 80/20 split (random state 42), with stratification for classification.
Preprocessing is fitted on training rows only. Full model metrics and MLP training histories
are recorded in [experiment-results.md](docs/experiment-results.md).

| Dataset / task | Best tested result |
|---|---|
| Wine Quality regression (6,497 rows) | Random Forest: MAE 0.438185, RMSE 0.610046, R² 0.496097 |
| Breast Cancer classification (569 rows) | Logistic Regression and SVM: accuracy/F1 0.982456 |
| Iris clustering (150 rows) | K-Means held-out silhouette 0.462088 |

Neural models are scikit-learn MLP estimators trained with Adam, an internal 10% validation
split, early stopping, and recorded loss curves. They are genuine neural networks, not aliases
for conventional estimators. Results describe one reproducible split, not a generalization
guarantee.

## Known Limitations

1. **Generalization**: Results are a single fixed split; research use should include cross-validation and external validation.
2. **Neural networks**: MLP configuration can be tuned for a particular dataset.
3. **Persistence**: Custom datasets and trained models use server-local storage; production needs a persistent volume.
4. **Deployment**: No live cloud deployment is configured; see [deployment guide](docs/deployment.md).

## Future Improvements

1. Add cross-validation for all models by default
2. Implement model explainability (SHAP, LIME)
3. Add A/B testing framework for model deployment
4. Implement data drift detection
5. Add automated hyperparameter optimization (Optuna)
6. Support for time-series and NLP datasets

## License

MIT License

## Citation

If you use this project, please cite:
```
ML Predictive Analytics - End-to-End ML Pipeline
University-level Machine Learning Project
```