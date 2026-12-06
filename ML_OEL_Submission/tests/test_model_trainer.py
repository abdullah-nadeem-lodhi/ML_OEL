"""Unit tests for ModelTrainer class."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.model_trainer import ModelTrainer, ModelConfig
from src.exceptions import (
    ModelError, ModelTrainingError, ModelPredictionError,
    ModelNotFoundError, HyperparameterError, ModelSaveError, ModelLoadError
)


class TestModelTrainer:
    """Tests for ModelTrainer class."""

    @pytest.fixture
    def model_trainer(self, tmp_path):
        return ModelTrainer(models_dir=str(tmp_path))

    @pytest.fixture
    def regression_data(self):
        """Generate regression data."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = 2 * X[:, 0] + 3 * X[:, 1] - 1.5 * X[:, 2] + np.random.randn(100) * 0.5
        return X, y

    @pytest.fixture
    def classification_data(self):
        """Generate classification data."""
        np.random.seed(42)
        X = np.random.randn(200, 5)
        y = (X[:, 0] + X[:, 1] * 0.5 - X[:, 2] * 0.1 + np.random.randn(200) * 0.5 > 0).astype(int)
        return X, y

    @pytest.fixture
    def clustering_data(self):
        """Generate clustering data."""
        np.random.seed(42)
        X = np.vstack([
            np.random.randn(50, 2) + [2, 2],
            np.random.randn(50, 2) + [-2, -2],
            np.random.randn(50, 2) + [2, -2]
        ])
        return X

    def test_get_model_class_regression(self, model_trainer):
        """Test getting regression model classes."""
        for name in ['linear_regression', 'decision_tree', 'random_forest', 'mlp']:
            model_class = model_trainer.get_model_class(name, 'regression')
            assert model_class is not None

    def test_get_model_class_classification(self, model_trainer):
        """Test getting classification model classes."""
        for name in ['logistic_regression', 'svm', 'knn', 'naive_bayes',
                     'decision_tree', 'random_forest', 'mlp']:
            model_class = model_trainer.get_model_class(name, 'classification')
            assert model_class is not None

    def test_get_model_class_clustering(self, model_trainer):
        """Test getting clustering model classes."""
        for name in ['kmeans', 'pca']:
            model_class = model_trainer.get_model_class(name, 'clustering')
            assert model_class is not None

    def test_get_model_class_invalid(self, model_trainer):
        """Test getting invalid model class raises error."""
        with pytest.raises(ModelError):
            model_trainer.get_model_class('invalid_model', 'regression')

        with pytest.raises(ModelError):
            model_trainer.get_model_class('linear_regression', 'invalid_task')

    def test_initialize_model(self, model_trainer):
        """Test model initialization."""
        model = model_trainer.initialize_model('linear_regression', 'regression')
        assert model is not None

        model = model_trainer.initialize_model('random_forest', 'classification', {'n_estimators': 10})
        assert model.n_estimators == 10

    def test_initialize_model_with_random_state(self, model_trainer):
        """Test model initialization with random_state."""
        model = model_trainer.initialize_model('random_forest', 'regression', random_state=42)
        assert hasattr(model, 'random_state')
        assert model.random_state == 42

    def test_train_regression(self, model_trainer, regression_data):
        """Test training regression model."""
        X, y = regression_data
        model = model_trainer.train('linear_regression', X, y, 'regression')

        assert 'linear_regression' in model_trainer.trained_models
        assert model is not None

    def test_train_classification(self, model_trainer, classification_data):
        """Test training classification model."""
        X, y = classification_data
        model = model_trainer.train('logistic_regression', X, y, 'classification')

        assert 'logistic_regression' in model_trainer.trained_models
        assert model is not None

    def test_mlp_tracks_training_loss_and_validation(self, model_trainer, classification_data):
        X, y = classification_data
        model = model_trainer.train(
            'mlp',
            X,
            y,
            'classification',
            hyperparameters={'max_iter': 80},
            random_state=42,
        )

        assert model.n_iter_ <= 80
        assert len(model.loss_curve_) == model.n_iter_
        assert model.validation_scores_

    def test_train_clustering(self, model_trainer, clustering_data):
        """Test training clustering model."""
        X = clustering_data
        model = model_trainer.train('kmeans', X, None, 'clustering', {'n_clusters': 3})

        assert 'kmeans' in model_trainer.trained_models
        assert model is not None
        assert hasattr(model, 'labels_')

    def test_train_invalid_model(self, model_trainer, regression_data):
        """Test training invalid model raises error."""
        X, y = regression_data
        with pytest.raises(ModelError):
            model_trainer.train('invalid_model', X, y, 'regression')

    def test_tune_hyperparameters_grid(self, model_trainer, regression_data):
        """Test hyperparameter tuning with grid search."""
        X, y = regression_data
        model, params = model_trainer.tune_hyperparameters(
            'decision_tree', X, y, 'regression',
            param_grid={'max_depth': [3, 5], 'min_samples_split': [2, 5]},
            search_method='grid', cv_folds=3
        )

        assert model is not None
        assert 'max_depth' in params
        assert 'decision_tree' in model_trainer.best_params_

    def test_tune_hyperparameters_random(self, model_trainer, regression_data):
        """Test hyperparameter tuning with random search."""
        X, y = regression_data
        model, params = model_trainer.tune_hyperparameters(
            'random_forest', X, y, 'regression',
            param_grid={'n_estimators': [10, 20], 'max_depth': [3, 5]},
            search_method='random', n_iter=5, cv_folds=3
        )

        assert model is not None
        assert 'random_forest' in model_trainer.best_params_

    def test_tune_hyperparameters_no_grid(self, model_trainer, regression_data):
        """Test tuning with no param grid returns default model."""
        X, y = regression_data
        model, params = model_trainer.tune_hyperparameters(
            'linear_regression', X, y, 'regression'
        )

        assert model is not None
        assert params == {}

    def test_predict(self, model_trainer, regression_data):
        """Test prediction."""
        X, y = regression_data
        model_trainer.train('linear_regression', X, y, 'regression')

        X_test = np.random.randn(10, 5)
        preds = model_trainer.predict('linear_regression', X_test)

        assert preds.shape == (10,)

    def test_predict_not_trained(self, model_trainer):
        """Test prediction with untrained model raises error."""
        X = np.random.randn(10, 5)
        with pytest.raises(ModelNotFoundError):
            model_trainer.predict('linear_regression', X)

    def test_predict_proba_classification(self, model_trainer, classification_data):
        """Test predict_proba for classification."""
        X, y = classification_data
        model_trainer.train('logistic_regression', X, y, 'classification')

        X_test = np.random.randn(10, 5)
        proba = model_trainer.predict_proba('logistic_regression', X_test)

        assert proba.shape == (10, 2)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_predict_proba_not_supported(self, model_trainer, regression_data):
        """Test predict_proba for model without support."""
        X, y = regression_data
        model_trainer.train('linear_regression', X, y, 'regression')

        X_test = np.random.randn(10, 5)
        with pytest.raises(ModelPredictionError):
            model_trainer.predict_proba('linear_regression', X_test)

    def test_evaluate_regression(self, model_trainer, regression_data):
        """Test regression evaluation."""
        X, y = regression_data
        X_train, X_test = X[:80], X[80:]
        y_train, y_test = y[:80], y[80:]

        model_trainer.train('linear_regression', X_train, y_train, 'regression')
        metrics = model_trainer.evaluate_regression('linear_regression', X_test, y_test)

        assert 'mae' in metrics
        assert 'mse' in metrics
        assert 'rmse' in metrics
        assert 'r2' in metrics
        assert all(isinstance(v, float) for v in metrics.values())

    def test_evaluate_classification(self, model_trainer, classification_data):
        """Test classification evaluation."""
        X, y = classification_data
        X_train, X_test = X[:150], X[150:]
        y_train, y_test = y[:150], y[150:]

        model_trainer.train('logistic_regression', X_train, y_train, 'classification')
        metrics = model_trainer.evaluate_classification('logistic_regression', X_test, y_test)

        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1' in metrics
        assert all(0 <= v <= 1 for v in metrics.values())

    def test_evaluate_clustering_kmeans(self, model_trainer, clustering_data):
        """Test clustering evaluation for K-Means."""
        X = clustering_data
        model_trainer.train('kmeans', X, None, 'clustering', {'n_clusters': 3})
        metrics = model_trainer.evaluate_clustering('kmeans', X)

        assert 'inertia' in metrics
        assert 'silhouette' in metrics
        assert metrics['silhouette'] > 0

    def test_evaluate_clustering_pca(self, model_trainer, clustering_data):
        """Test clustering evaluation for PCA."""
        X = clustering_data
        model_trainer.train('pca', X, None, 'clustering', {'n_components': 2})
        metrics = model_trainer.evaluate_clustering('pca', X)

        assert 'explained_variance_ratio' in metrics
        assert 'cumulative_variance' in metrics

    def test_save_load_model(self, model_trainer, regression_data, tmp_path):
        """Test saving and loading model."""
        X, y = regression_data
        model_trainer.train('linear_regression', X, y, 'regression')

        path = tmp_path / "test_model.joblib"
        saved_path = model_trainer.save_model('linear_regression', str(path))

        assert Path(saved_path).exists()

        # Load into new trainer
        new_trainer = ModelTrainer(models_dir=str(tmp_path))
        loaded_model = new_trainer.load_model('linear_regression', str(path))

        assert loaded_model is not None

    def test_save_model_not_trained(self, model_trainer):
        """Test saving untrained model raises error."""
        with pytest.raises(ModelNotFoundError):
            model_trainer.save_model('linear_regression')

    def test_load_model_not_found(self, model_trainer, tmp_path):
        """Test loading non-existent model raises error."""
        path = tmp_path / "nonexistent.joblib"
        with pytest.raises(ModelLoadError):
            model_trainer.load_model('linear_regression', str(path))

    def test_train_all_regression(self, model_trainer, regression_data):
        """Test training all regression models."""
        X, y = regression_data
        X_train, X_test = X[:80], X[80:]
        y_train, y_test = y[:80], y[80:]

        results = model_trainer.train_all_regression(X_train, y_train, X_test, y_test, tune=False)

        assert len(results) == 4  # 4 regression models
        for model_name, metrics in results.items():
            assert 'r2' in metrics
            assert 'rmse' in metrics

    def test_train_all_classification(self, model_trainer, classification_data):
        """Test training all classification models."""
        X, y = classification_data
        X_train, X_test = X[:150], X[150:]
        y_train, y_test = y[:150], y[150:]

        results = model_trainer.train_all_classification(X_train, y_train, X_test, y_test, tune=False)

        assert len(results) == 7  # 7 classification models
        for model_name, metrics in results.items():
            assert 'accuracy' in metrics
            assert 'f1' in metrics

    def test_train_clustering(self, model_trainer, clustering_data):
        """Test training clustering models."""
        X = clustering_data
        results = model_trainer.train_clustering(X, tune_kmeans=False)

        assert 'kmeans' in results
        assert 'pca' in results
        assert 'silhouette' in results['kmeans']
        assert 'explained_variance_ratio' in results['pca']


class TestModelTrainerEdgeCases:
    """Edge case tests for ModelTrainer."""

    @pytest.fixture
    def model_trainer(self, tmp_path):
        return ModelTrainer(models_dir=str(tmp_path))

    @pytest.fixture
    def regression_data(self):
        """Generate regression data."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = 2 * X[:, 0] + 3 * X[:, 1] - 1.5 * X[:, 2] + np.random.randn(100) * 0.5
        return X, y

    def test_train_with_nan_raises(self, model_trainer):
        """Test training with NaN data."""
        X = np.array([[1, 2], [np.nan, 3], [4, 5]])
        y = np.array([1, 2, 3])
        with pytest.raises((ModelTrainingError, ValueError)):
            model_trainer.train('linear_regression', X, y, 'regression')

    def test_cross_validate(self, model_trainer, regression_data):
        """Test cross validation."""
        X, y = regression_data
        model = model_trainer.initialize_model('linear_regression', 'regression')
        scores = model_trainer.cross_validate(model, X, y, cv_folds=5)

        assert len(scores) == 5