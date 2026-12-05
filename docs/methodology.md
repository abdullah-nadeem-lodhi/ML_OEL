# Methodology Documentation

## Data Acquisition

### Wine Quality Dataset
- **Source**: UCI Machine Learning Repository (ID: 186)
- **Task**: Regression - predict quality score (3-9) from 11 physicochemical features
- **Size**: 1,599 samples (red wine)
- **Features**: Fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol
- **Target**: Quality (integer 3-9)

### Breast Cancer Wisconsin Diagnostic Dataset
- **Source**: scikit-learn (load_breast_cancer)
- **Task**: Binary classification - malignant (0) vs benign (1)
- **Size**: 569 samples
- **Features**: 30 numeric features (mean, SE, worst of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension)
- **Target**: Diagnosis (0=malignant, 1=benign)

### Iris Dataset
- **Source**: scikit-learn (load_iris)
- **Task**: Unsupervised clustering and dimensionality reduction
- **Size**: 150 samples
- **Features**: 4 numeric features (sepal length/width, petal length/width)
- **Target**: Species (0=setosa, 1=versicolor, 2=virginica) - used ONLY for external evaluation

## Preprocessing Methodology

### 1. Data Validation
Each dataset undergoes validation on load:
- Check for empty dataset
- Verify target column exists
- Detect missing values (logged as warning)
- Detect duplicates (logged as warning)
- Verify numeric columns exist

### 2. Train/Test Splitting
- **Regression (Wine)**: Random split (80/20), fixed random_state=42
- **Classification (Cancer)**: Stratified split (80/20) preserving class distribution
- **Clustering (Iris)**: No split - use all data for unsupervised learning

### 3. Feature Engineering Pipeline

#### Numerical Features
```
OutlierClipper (IQR, threshold=1.5) → Scaler (Standard/MinMax/Robust)
```

#### Categorical Features
```
OneHotEncoder (handle_unknown='ignore') OR OrdinalEncoder
```

#### Combined Pipeline
```
ColumnTransformer([
    ('numeric', numeric_pipeline, numeric_columns),
    ('categorical', categorical_pipeline, categorical_columns)
])
```

### 4. Feature Selection (Optional)
- **Regression**: SelectKBest with f_regression or mutual_info_regression
- **Classification**: SelectKBest with f_classif or mutual_info_classif
- **k**: Configurable (default: all features)

### 5. PCA (Optional)
- Fitted on transformed features (after scaling/selection)
- n_components: Fixed integer or variance threshold (default 0.95)

## Data Leakage Prevention

Critical principle: **Fit only on training data, transform both train and test**

Implementation:
1. `FeatureEngineer.fit()` called only on training data
2. `FeatureEngineer.transform()` called on both train and test
3. All sklearn transformers used within ColumnTransformer
4. No target information used during unsupervised preprocessing (Iris)
5. Cross-validation performed within training set only

## Model Training

### Regression Models (Wine Quality)

| Model | Key Hyperparameters | Rationale |
|-------|---------------------|-----------|
| LinearRegression | None | Baseline linear relationship |
| DecisionTreeRegressor | max_depth, min_samples_split, min_samples_leaf | Non-linear, interpretable |
| RandomForestRegressor | n_estimators, max_depth, min_samples_split | Ensemble, robust |
| MLPRegressor | hidden_layer_sizes, activation, alpha, learning_rate | Universal approximator |

### Classification Models (Breast Cancer)

| Model | Key Hyperparameters | Rationale |
|-------|---------------------|-----------|
| LogisticRegression | C, penalty, solver | Linear baseline, probabilistic |
| SVC | C, kernel, gamma | Complex boundaries via kernel |
| KNeighborsClassifier | n_neighbors, weights, metric | Instance-based, non-parametric |
| GaussianNB | var_smoothing | Fast probabilistic baseline |
| DecisionTreeClassifier | max_depth, min_samples_split | Interpretable rules |
| RandomForestClassifier | n_estimators, max_depth | Ensemble, handles noise |
| MLPClassifier | hidden_layer_sizes, activation, alpha | Deep learning approach |

### Clustering Models (Iris)

| Model | Key Hyperparameters | Rationale |
|-------|---------------------|-----------|
| KMeans | n_clusters, init, n_init | Centroid-based, fast |
| PCA | n_components | Variance preservation, visualization |

## Hyperparameter Tuning

### Methods
- **GridSearchCV**: Exhaustive search over parameter grid
- **RandomizedSearchCV**: Random sampling (n_iter configurable)

### Scoring
- **Regression**: neg_mean_squared_error
- **Classification**: accuracy
- **Clustering**: silhouette (KMeans only)

### CV Strategy
- 5-fold cross-validation (configurable)
- Stratified for classification
- Fixed random_state=42 for reproducibility

## Evaluation Methodology

### Regression Metrics
- **MAE**: Mean(|y_true - y_pred|) - Robust to outliers
- **MSE**: Mean((y_true - y_pred)²) - Penalizes large errors
- **RMSE**: sqrt(MSE) - Same units as target
- **R²**: 1 - SS_res/SS_tot - Variance explained

### Classification Metrics
- **Accuracy**: (TP+TN)/(TP+TN+FP+FN) - Overall correctness
- **Precision**: TP/(TP+FP) - Positive predictive value
- **Recall**: TP/(TP+FN) - Sensitivity
- **F1**: 2×Precision×Recall/(Precision+Recall) - Harmonic mean
- **ROC-AUC**: Area under ROC curve (binary only)

### Clustering Metrics
- **Inertia**: Sum of squared distances to cluster centers
- **Silhouette**: (b-a)/max(a,b) where a=intra-cluster, b=nearest-cluster distance

### Model Comparison
- Primary sort metric: R² (regression), F1 (classification), Silhouette (clustering)
- CV scores reported when hyperparameter tuning enabled
- Best model selected on validation metric, not test set

## Visualization Strategy

### EDA (All Datasets)
- Feature distributions (histograms + KDE)
- Correlation heatmaps (numeric features)
- Boxplots for outlier detection
- Target distribution (classification)

### Model Evaluation
- **Regression**: Actual vs Predicted scatter, Residual plots, Q-Q plots
- **Classification**: Confusion matrix, ROC curve, Precision-Recall curve
- **Clustering**: K-Means clusters (PCA projection), PCA variance, Silhouette analysis

### Model Comparison
- Bar charts of primary metrics across all models
- Box plots of CV scores (when available)

## Reproducibility

### Fixed Seeds
- `random_state=42` for all stochastic operations
- Data splits, model initialization, cross-validation, PCA, K-Means

### Dependency Management
- `requirements.txt` with version constraints
- All packages available via pip

### Artifact Persistence
- Models saved via joblib
- Feature engineers saved per dataset
- Full pipeline state savable/loadable
- Evaluation reports in CSV, JSON, Markdown

### Execution Commands
```bash
# Complete reproducible run
python run.py run --dataset all --random-state 42

# With tuning
python run.py run --dataset all --tune --random-state 42
```

## Quality Assurance

### Unit Testing
- 100+ tests covering all components
- Synthetic fixtures for fast execution
- Exception handling verification
- Integration tests for full pipelines

### Code Quality
- Type hints throughout
- Custom exception hierarchy
- Comprehensive docstrings
- Modular, single-responsibility classes

### Error Handling
- Graceful degradation with warnings
- Informative error messages
- No silent failures