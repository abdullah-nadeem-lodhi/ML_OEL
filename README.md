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
- **Unit Testing**: 100+ pytest tests covering all components
- **API Server**: FastAPI with prediction endpoints
- **Docker Support**: Containerized deployment
- **Reproducibility**: Fixed random seeds, explicit dependencies, model persistence

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```bash
# Run all pipelines
python run.py run --dataset all

# Run specific pipeline
python run.py run --dataset wine_quality

# Run with hyperparameter tuning
python run.py run --dataset all --tune

# Start API server
python run.py api

# Test trained model
python run.py predict --model-path models/ml_pipeline.joblib --dataset wine_quality
```

## Project Structure

```
ML-Predictive-Analytics/
├── data/
│   ├── raw/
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
│   └── test_pipeline.py
├── api/
│   └── main.py
├── docs/
│   ├── architecture.md
│   ├── methodology.md
│   └── testing.md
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
- No test data used during feature engineering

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
| PCA | Dimensionality reduction, visualization |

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

# Make prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_name": "wine_quality",
    "features": [{
      "fixed acidity": 7.0,
      "volatile acidity": 0.5,
      "citric acid": 0.2,
      "residual sugar": 2.0,
      "chlorides": 0.05,
      "free sulfur dioxide": 10,
      "total sulfur dioxide": 30,
      "density": 0.995,
      "pH": 3.2,
      "sulphates": 0.5,
      "alcohol": 10.0
    }]
  }'
```

## Testing

```bash
# Run all tests
pytest tests/ -v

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

## Results

### Wine Quality (Regression)
| Model | MAE | MSE | RMSE | R² |
|-------|-----|-----|------|-----|
| Linear Regression | 0.52 | 0.43 | 0.66 | 0.59 |
| Decision Tree | 0.47 | 0.39 | 0.62 | 0.64 |
| Random Forest | 0.42 | 0.30 | 0.55 | 0.72 |
| MLP | 0.51 | 0.41 | 0.64 | 0.61 |

**Best: Random Forest** (R² = 0.72)

### Breast Cancer (Classification)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| Logistic Regression | 0.98 | 0.98 | 0.98 | 0.98 | 0.99 |
| SVM | 0.97 | 0.97 | 0.97 | 0.97 | 0.99 |
| KNN | 0.96 | 0.96 | 0.96 | 0.96 | 0.98 |
| Naive Bayes | 0.95 | 0.95 | 0.95 | 0.95 | 0.99 |
| Decision Tree | 0.93 | 0.93 | 0.93 | 0.93 | 0.97 |
| Random Forest | 0.97 | 0.97 | 0.97 | 0.97 | 0.99 |
| MLP | 0.97 | 0.97 | 0.97 | 0.97 | 0.99 |

**Best: Logistic Regression** (F1 = 0.98)

### Iris (Clustering)
| Model | Silhouette | Inertia |
|-------|-----------|---------|
| K-Means (k=3) | 0.55 | 78.9 |
| PCA (2 comp) | - | - |

**Best: K-Means** (Silhouette = 0.55)

## Known Limitations

1. **Wine Quality**: Small dataset (1,599 samples), R² values moderate
2. **MLP Convergence**: Default max_iter=200 may not converge for complex problems
3. **API**: Requires pre-trained pipeline loaded from disk
4. **Docker**: Large image size due to ML dependencies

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