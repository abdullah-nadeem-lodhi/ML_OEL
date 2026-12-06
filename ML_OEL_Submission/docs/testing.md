# Testing Documentation

## Test Organization

```
tests/
├── conftest.py              # Shared fixtures and configuration
├── test_data_handler.py     # DataHandler unit tests
├── test_feature_engineer.py # FeatureEngineer unit tests
├── test_model_trainer.py    # ModelTrainer unit tests
├── test_evaluator.py        # Evaluator unit tests
├── test_pipeline.py         # MLPipeline integration tests
└── test_api.py              # FastAPI workflow and validation tests
```

## Test Coverage

| Module | Tests | Test scope |
|--------|-------|----------|
| DataHandler | 22 | Validation, preprocessing, bundled data loading, and splitting |
| FeatureEngineer | 24 | Transformations, feature selection, and persistence |
| ModelTrainer | 27 | Training, metrics, tuning, and persistence |
| Evaluator | 23 | Metrics, comparison, and report generation |
| MLPipeline | 9 | End-to-end pipeline integration |
| API | 13 | Dashboard summary, endpoint integration, training history, and error handling |
| **Total** | **118** | Full suite |

## Running Tests

### All Tests
```bash
pytest tests/ -v
```

### With Coverage
```bash
pytest tests/ --cov=src --cov-report=html --cov-report=term
```

### Specific Module
```bash
pytest tests/test_data_handler.py -v
pytest tests/test_model_trainer.py::TestModelTrainer::test_train_regression -v
```

### Fast Tests Only
```bash
pytest tests/ -v -m "not slow"
```

## Fixtures (conftest.py)

### Data Fixtures
- `sample_regression_data`: 100 samples, 3 features, continuous target
- `sample_classification_data`: 200 samples, 3 features, binary target
- `sample_clustering_data`: 150 samples, 2 features, 3 clusters
- `sample_dataframe_with_nans`: DataFrame with NaN values
- `sample_dataframe_with_duplicates`: DataFrame with duplicate rows

### Directory Fixtures
- `temp_dir`: Temporary directory (auto-cleanup)
- `trained_models_dir`: Temporary models directory

## Test Categories

### 1. DataHandler Tests

**Validation Tests:**
- `test_validate_dataset_success`: Valid dataset passes validation
- `test_validate_dataset_empty`: Empty dataset raises EmptyDatasetError
- `test_validate_dataset_missing_target`: Missing target raises MissingColumnError
- `test_validate_dataset_no_numeric`: Non-numeric data raises InvalidDataTypeError

**Splitting Tests:**
- `test_split_dataset_stratified`: Classification split preserves classes
- `test_split_dataset_non_stratified`: Regression split is random
- `test_split_dataset_not_loaded`: Unloaded dataset raises DatasetError

**Preprocessing Tests:**
- `test_handle_missing_values_mean`: Mean imputation works
- `test_handle_missing_values_median`: Median imputation works
- `test_handle_missing_values_drop`: Drop strategy works
- `test_handle_missing_values_invalid_strategy`: Invalid strategy raises PreprocessingError
- `test_remove_duplicates`: Duplicate removal works
- `test_detect_outliers_iqr`: IQR outlier detection works
- `test_detect_outliers_zscore`: Z-score outlier detection works
- `test_detect_outliers_invalid_method`: Invalid method raises PreprocessingError

**Integration Tests:**
- `test_load_wine_quality_from_uci`: Mocked UCI loading
- `test_load_breast_cancer`: sklearn dataset loads
- `test_load_iris`: sklearn dataset loads
- `test_load_all_datasets`: All three load successfully

### 2. FeatureEngineer Tests

**Configuration Tests:**
- `test_init_default_config`: Default config values
- `test_init_custom_config`: Custom config values

**Scaler/Encoder Tests:**
- `test_get_scaler_valid`: Valid scalers returned
- `test_get_scaler_invalid`: Invalid scaler raises ScalingError
- `test_get_encoder_valid`: Valid encoders returned
- `test_get_encoder_invalid`: Invalid encoder raises EncodingError

**Transformation Tests:**
- `test_fit_transform_numeric_only`: Numeric-only dataframe
- `test_fit_transform_with_target`: Feature selection with target
- `test_fit_transform_mixed_features`: Mixed numeric/categorical
- `test_transform_before_fit`: Raises PreprocessingError
- `test_fit_transform_separate`: Separate fit/transform calls

**PCA Tests:**
- `test_fit_pca`: PCA fitting works
- `test_transform_pca`: PCA transformation works
- `test_transform_pca_before_fit`: Raises PreprocessingError

**Feature Selection Tests:**
- `test_get_feature_importance`: Returns importance DataFrame
- `test_get_feature_importance_none`: None when selector not used
- `test_classification_feature_selection`: f_classif selection
- `test_mutual_info_selection`: mutual_info selection

**Persistence Tests:**
- `test_save_load`: Save/load roundtrip works
- `test_get_pca_explained_variance`: Returns variance DataFrame

**Custom Transformer Tests:**
- `test_outlier_clipper`: OutlierClipper works correctly
- `test_build_preprocessor_no_features`: Handles edge case

### 3. ModelTrainer Tests

**Model Registry Tests:**
- `test_get_model_class_regression`: All regression models available
- `test_get_model_class_classification`: All classification models available
- `test_get_model_class_clustering`: All clustering models available
- `test_get_model_class_invalid`: Invalid model raises ModelError

**Initialization Tests:**
- `test_initialize_model`: Basic initialization
- `test_initialize_model_with_random_state`: Random state propagation

**Training Tests:**
- `test_train_regression`: Regression training works
- `test_train_classification`: Classification training works
- `test_train_clustering`: Clustering training works
- `test_train_invalid_model`: Invalid model raises ModelError

**Hyperparameter Tuning Tests:**
- `test_tune_hyperparameters_grid`: GridSearchCV works
- `test_tune_hyperparameters_random`: RandomizedSearchCV works
- `test_tune_hyperparameters_no_grid`: No grid returns default model

**Prediction Tests:**
- `test_predict`: Basic prediction works
- `test_predict_not_trained`: Raises ModelNotFoundError
- `test_predict_proba_classification`: Probability prediction works
- `test_predict_proba_not_supported`: Raises ModelPredictionError

**Evaluation Tests:**
- `test_evaluate_regression`: Returns MAE, MSE, RMSE, R²
- `test_evaluate_classification`: Returns accuracy, precision, recall, F1, ROC-AUC
- `test_evaluate_clustering_kmeans`: Returns inertia, silhouette
- `test_evaluate_clustering_pca`: Returns explained variance

**Persistence Tests:**
- `test_save_load_model`: Save/load roundtrip works
- `test_save_model_not_trained`: Raises ModelNotFoundError
- `test_load_model_not_found`: Raises ModelLoadError

**Bulk Training Tests:**
- `test_train_all_regression`: Trains all 4 regression models
- `test_train_all_classification`: Trains all 7 classification models
- `test_train_clustering`: Trains K-Means and PCA

**Edge Case Tests:**
- `test_train_with_nan_raises`: NaN handling (ModelTrainingError or ValueError)
- `test_cross_validate`: Cross-validation returns array of scores

### 4. Evaluator Tests

**Metric Calculation Tests:**
- `test_evaluate_regression`: Returns RegressionMetrics
- `test_evaluate_classification_binary`: Returns ClassificationMetrics with ROC-AUC
- `test_evaluate_classification_multiclass`: Returns metrics without ROC-AUC
- `test_evaluate_classification_no_proba`: Works without probabilities
- `test_evaluate_clustering`: Returns ClusteringMetrics with silhouette

**Utility Tests:**
- `test_get_confusion_matrix`: Returns DataFrame with correct shape
- `test_get_confusion_matrix_with_labels`: Custom labels work
- `test_get_classification_report`: Returns sklearn report dict
- `test_get_roc_curve`: Returns fpr, tpr, thresholds
- `test_get_roc_curve_multiclass_raises`: Raises MetricCalculationError
- `test_get_precision_recall_curve`: Returns precision, recall, thresholds

**Comparison Tests:**
- `test_compare_regression_models`: Sorts by R² descending
- `test_compare_regression_models_with_cv`: Includes CV scores
- `test_compare_classification_models`: Sorts by F1 descending
- `test_compare_clustering_models`: Handles clustering metrics

**Best Model Tests:**
- `test_get_best_model_regression`: Selects highest R²
- `test_get_best_model_classification`: Selects highest F1
- `test_get_best_model_clustering`: Selects highest silhouette
- `test_get_best_model_empty_raises`: Raises EvaluationError

**Persistence Tests:**
- `test_save_comparison`: Saves CSV correctly
- `test_save_metrics_json`: Saves JSON correctly
- `test_generate_report`: Creates markdown report
- `test_metrics_to_dict`: Dataclass to_dict methods work

### 5. MLPipeline Integration Tests

**Pipeline Execution:**
- `test_wine_quality_pipeline`: Full regression pipeline
- `test_breast_cancer_pipeline`: Full classification pipeline
- `test_iris_pipeline`: Full clustering pipeline
- `test_run_all_pipelines`: All three pipelines run

**Results Tests:**
- `test_get_summary`: Returns summary DataFrame

**Prediction Tests:**
- `test_predict_after_training`: Predict on new data works
- `test_predict_not_fitted_raises`: Raises PipelineError

**Persistence Tests:**
- `test_save_load_pipeline`: Full pipeline save/load works

**Configuration Tests:**
- `test_default_config`: Default PipelineConfig values
- `test_custom_config`: Custom PipelineConfig values

## Test Results

### Final Run (2026-12-06)
```
118 passed
```

The MLP-specific test asserts loss and validation-score history. The API tests use isolated
temporary directories to exercise upload/preview, EDA image generation, regression,
classification and clustering train/evaluation workflows, comparison, prediction, artifact
downloads, dashboard summary data, and invalid input handling.

The browser-driven custom CSV workflow was also exercised against the running application:
upload, inspect, preprocess, train, compare, evaluate, predict, and custom artifact export
endpoints all used actual backend responses.

## Continuous Integration

### GitHub Actions Example
```yaml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: pip install -r requirements.txt
      - run: pytest tests/ --cov=src --cov-fail-under=90
```

## Test Design Principles

1. **Fast Execution**: Synthetic data fixtures, no external dependencies
2. **Isolation**: Each test independent, uses fixtures for setup
3. **Deterministic**: Fixed random seeds (42) throughout
4. **Comprehensive**: Test success paths, edge cases, and error conditions
5. **Realistic**: Integration tests use actual sklearn datasets
6. **Maintainable**: Clear naming, docstrings, organized by class

## Adding New Tests

### For New Features
1. Add fixture to `conftest.py` if needed
2. Create test class following naming convention
3. Test: success path, edge cases, error conditions
4. Run full suite to verify no regressions

### Test Template
```python
def test_new_feature(self, fixture1, fixture2):
    """Test description of what is being tested."""
    # Arrange
    # Act
    result = some_function(fixture1)
    # Assert
    assert result.expected_property == expected_value
```