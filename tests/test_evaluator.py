"""Unit tests for Evaluator class."""

import pytest
import json
import numpy as np
import pandas as pd
from pathlib import Path

from src.evaluator import Evaluator, RegressionMetrics, ClassificationMetrics, ClusteringMetrics
from src.exceptions import EvaluationError, MetricCalculationError


class TestEvaluator:
    """Tests for Evaluator class."""

    @pytest.fixture
    def evaluator(self, tmp_path):
        return Evaluator(reports_dir=str(tmp_path))

    @pytest.fixture
    def regression_data(self):
        """Generate regression predictions."""
        np.random.seed(42)
        y_true = np.random.randn(100) * 10 + 50
        y_pred = y_true + np.random.randn(100) * 2
        return y_true, y_pred

    @pytest.fixture
    def classification_data(self):
        """Generate classification predictions."""
        np.random.seed(42)
        y_true = np.random.choice([0, 1], 100)
        y_pred = np.random.choice([0, 1], 100)
        y_proba = np.random.rand(100, 2)
        y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        return y_true, y_pred, y_proba

    @pytest.fixture
    def multiclass_data(self):
        """Generate multiclass predictions."""
        np.random.seed(42)
        y_true = np.random.choice([0, 1, 2], 100)
        y_pred = np.random.choice([0, 1, 2], 100)
        y_proba = np.random.rand(100, 3)
        y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
        return y_true, y_pred, y_proba

    @pytest.fixture
    def clustering_data(self):
        """Generate clustering data."""
        np.random.seed(42)
        X = np.vstack([
            np.random.randn(50, 2) + [2, 2],
            np.random.randn(50, 2) + [-2, -2],
            np.random.randn(50, 2) + [2, -2]
        ])
        labels = np.array([0]*50 + [1]*50 + [2]*50)
        return X, labels

    def test_evaluate_regression(self, evaluator, regression_data):
        """Test regression metric calculation."""
        y_true, y_pred = regression_data
        metrics = evaluator.evaluate_regression(y_true, y_pred)

        assert isinstance(metrics, RegressionMetrics)
        assert metrics.mae >= 0
        assert metrics.mse >= 0
        assert metrics.rmse >= 0
        assert metrics.r2 <= 1.0

    def test_evaluate_classification_binary(self, evaluator, classification_data):
        """Test binary classification metrics."""
        y_true, y_pred, y_proba = classification_data
        metrics = evaluator.evaluate_classification(y_true, y_pred, y_proba)

        assert isinstance(metrics, ClassificationMetrics)
        assert 0 <= metrics.accuracy <= 1
        assert 0 <= metrics.precision <= 1
        assert 0 <= metrics.recall <= 1
        assert 0 <= metrics.f1 <= 1
        if metrics.roc_auc is not None:
            assert 0 <= metrics.roc_auc <= 1

    def test_evaluate_classification_multiclass(self, evaluator, multiclass_data):
        """Test multiclass classification metrics (no ROC-AUC)."""
        y_true, y_pred, y_proba = multiclass_data
        metrics = evaluator.evaluate_classification(y_true, y_pred, y_proba)

        assert isinstance(metrics, ClassificationMetrics)
        assert metrics.roc_auc is None  # No ROC-AUC for multiclass

    def test_evaluate_classification_no_proba(self, evaluator, classification_data):
        """Test classification without probabilities."""
        y_true, y_pred, _ = classification_data
        metrics = evaluator.evaluate_classification(y_true, y_pred)

        assert isinstance(metrics, ClassificationMetrics)
        assert metrics.roc_auc is None

    def test_get_confusion_matrix(self, evaluator, classification_data):
        """Test confusion matrix generation."""
        y_true, y_pred, _ = classification_data
        cm = evaluator.get_confusion_matrix(y_true, y_pred)

        assert isinstance(cm, pd.DataFrame)
        assert cm.shape == (2, 2)
        assert cm.values.sum() == len(y_true)

    def test_get_confusion_matrix_with_labels(self, evaluator, classification_data):
        """Test confusion matrix with custom labels."""
        y_true, y_pred, _ = classification_data
        cm = evaluator.get_confusion_matrix(y_true, y_pred, labels=['Negative', 'Positive'])

        assert list(cm.index) == ['Actual_Negative', 'Actual_Positive']
        assert list(cm.columns) == ['Pred_Negative', 'Pred_Positive']

    def test_get_classification_report(self, evaluator, classification_data):
        """Test classification report."""
        y_true, y_pred, _ = classification_data
        report = evaluator.get_classification_report(y_true, y_pred)

        assert 'accuracy' in report
        assert '0' in report
        assert '1' in report

    def test_get_roc_curve(self, evaluator, classification_data):
        """Test ROC curve calculation."""
        y_true, _, y_proba = classification_data
        fpr, tpr, thresholds = evaluator.get_roc_curve(y_true, y_proba)

        assert len(fpr) == len(tpr) == len(thresholds)
        assert fpr[0] == 0 and fpr[-1] == 1
        assert tpr[0] == 0 and tpr[-1] == 1

    def test_get_roc_curve_multiclass_raises(self, evaluator, multiclass_data):
        """Test ROC curve raises for multiclass."""
        y_true, _, y_proba = multiclass_data
        with pytest.raises(MetricCalculationError):
            evaluator.get_roc_curve(y_true, y_proba)

    def test_get_precision_recall_curve(self, evaluator, classification_data):
        """Test precision-recall curve."""
        y_true, _, y_proba = classification_data
        precision, recall, thresholds = evaluator.get_precision_recall_curve(y_true, y_proba)

        assert len(precision) == len(recall) == len(thresholds) + 1

    def test_evaluate_clustering(self, evaluator, clustering_data):
        """Test clustering evaluation."""
        X, labels = clustering_data
        metrics = evaluator.evaluate_clustering(X, labels)

        assert isinstance(metrics, ClusteringMetrics)
        assert metrics.silhouette is not None
        assert -1 <= metrics.silhouette <= 1

    def test_compare_regression_models(self, evaluator):
        """Test regression model comparison."""
        results = {
            'model1': {'mae': 1.0, 'mse': 2.0, 'rmse': 1.4, 'r2': 0.8},
            'model2': {'mae': 0.5, 'mse': 1.0, 'rmse': 1.0, 'r2': 0.9},
            'model3': {'mae': 1.5, 'mse': 3.0, 'rmse': 1.7, 'r2': 0.7},
        }
        df = evaluator.compare_regression_models(results)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        # Should be sorted by r2 descending
        assert df.index[0] == 'model2'  # Best r2
        assert df.index[-1] == 'model3'  # Worst r2

    def test_compare_regression_models_with_cv(self, evaluator):
        """Test regression comparison with CV scores."""
        results = {
            'model1': {'mae': 1.0, 'mse': 2.0, 'rmse': 1.4, 'r2': 0.8},
            'model2': {'mae': 0.5, 'mse': 1.0, 'rmse': 1.0, 'r2': 0.9},
        }
        cv_scores = {
            'model1': np.array([0.7, 0.8, 0.75, 0.85, 0.78]),
            'model2': np.array([0.85, 0.9, 0.88, 0.92, 0.87]),
        }
        df = evaluator.compare_regression_models(results, cv_scores)

        assert 'CV_Mean' in df.columns
        assert 'CV_Std' in df.columns
        assert df.loc['model2', 'CV_Mean'] > df.loc['model1', 'CV_Mean']

    def test_compare_classification_models(self, evaluator):
        """Test classification model comparison."""
        results = {
            'model1': {'accuracy': 0.8, 'precision': 0.75, 'recall': 0.8, 'f1': 0.77},
            'model2': {'accuracy': 0.9, 'precision': 0.88, 'recall': 0.9, 'f1': 0.89},
            'model3': {'accuracy': 0.7, 'precision': 0.65, 'recall': 0.7, 'f1': 0.67},
        }
        df = evaluator.compare_classification_models(results)

        assert isinstance(df, pd.DataFrame)
        # Should be sorted by f1 descending
        assert df.index[0] == 'model2'
        assert df.index[-1] == 'model3'

    def test_compare_clustering_models(self, evaluator):
        """Test clustering model comparison."""
        results = {
            'kmeans': {'inertia': 100, 'silhouette': 0.6},
            'pca': {'explained_variance': [0.5, 0.3], 'cumulative_variance': [0.5, 0.8]},
        }
        df = evaluator.compare_clustering_models(results)

        assert isinstance(df, pd.DataFrame)
        assert 'silhouette' in df.columns

    def test_get_best_model_regression(self, evaluator):
        """Test getting best regression model."""
        results = {
            'model1': {'r2': 0.8},
            'model2': {'r2': 0.9},
            'model3': {'r2': 0.7},
        }
        df = pd.DataFrame(results).T
        best_name, best_metrics = evaluator.get_best_model(df, 'regression')

        assert best_name == 'model2'
        assert best_metrics['r2'] == 0.9

    def test_get_best_model_classification(self, evaluator):
        """Test getting best classification model."""
        results = {
            'model1': {'f1': 0.7},
            'model2': {'f1': 0.9},
            'model3': {'f1': 0.8},
        }
        df = pd.DataFrame(results).T
        best_name, best_metrics = evaluator.get_best_model(df, 'classification')

        assert best_name == 'model2'
        assert best_metrics['f1'] == 0.9

    def test_get_best_model_clustering(self, evaluator):
        """Test getting best clustering model."""
        results = {
            'model1': {'silhouette': 0.5},
            'model2': {'silhouette': 0.7},
            'model3': {'silhouette': 0.6},
        }
        df = pd.DataFrame(results).T
        best_name, best_metrics = evaluator.get_best_model(df, 'clustering')

        assert best_name == 'model2'
        assert best_metrics['silhouette'] == 0.7

    def test_get_best_model_empty_raises(self, evaluator):
        """Test getting best model from empty comparison raises error."""
        df = pd.DataFrame()
        with pytest.raises(EvaluationError):
            evaluator.get_best_model(df, 'regression')

    def test_save_comparison(self, evaluator, tmp_path):
        """Test saving comparison to CSV."""
        results = {
            'model1': {'r2': 0.8},
            'model2': {'r2': 0.9},
        }
        df = pd.DataFrame(results).T
        path = evaluator.save_comparison(df, "test_comparison.csv")

        assert Path(path).exists()
        loaded = pd.read_csv(path, index_col=0)
        assert len(loaded) == 2

    def test_save_metrics_json(self, evaluator, tmp_path):
        """Test saving metrics to JSON."""
        metrics = {'mae': 1.0, 'mse': 2.0, 'r2': 0.8}
        path = evaluator.save_metrics_json(metrics, "test_metrics.json")

        assert Path(path).exists()
        import json
        with open(path) as f:
            loaded = json.load(f)
        assert loaded['r2'] == 0.8

    def test_generate_report(self, evaluator, tmp_path):
        """Test generating markdown report."""
        results = {
            'model1': {'r2': 0.8, 'rmse': 1.4},
            'model2': {'r2': 0.9, 'rmse': 1.0},
        }
        df = pd.DataFrame(results).T
        path = evaluator.generate_report(
            "test_dataset", "regression", df, "model2", {"r2": 0.9, "rmse": 1.0}
        )

        assert Path(path).exists()
        content = Path(path).read_text()
        assert "model2" in content
        assert "0.9" in content
        assert all(line == line.rstrip() for line in content.splitlines())

    def test_metrics_to_dict(self):
        """Test metrics containers to_dict method."""
        reg_metrics = RegressionMetrics(1.0, 2.0, 1.4, 0.8)
        reg_dict = reg_metrics.to_dict()
        assert reg_dict['MAE'] == 1.0
        assert reg_dict['R²'] == 0.8

        clf_metrics = ClassificationMetrics(0.9, 0.85, 0.9, 0.87, 0.95)
        clf_dict = clf_metrics.to_dict()
        assert clf_dict['Accuracy'] == 0.9
        assert clf_dict['ROC-AUC'] == 0.95

        clf_metrics_no_auc = ClassificationMetrics(0.9, 0.85, 0.9, 0.87)
        clf_dict_no_auc = clf_metrics_no_auc.to_dict()
        assert 'ROC-AUC' not in clf_dict_no_auc

        clust_metrics = ClusteringMetrics(silhouette=0.6)
        clust_dict = clust_metrics.to_dict()
        assert clust_dict['Silhouette'] == 0.6