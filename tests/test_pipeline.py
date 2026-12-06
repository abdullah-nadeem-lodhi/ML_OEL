"""Integration tests for MLPipeline."""

import pytest
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from unittest.mock import patch, MagicMock

from src.feature_engineer import FeatureEngineer
from src.ml_pipeline import MLPipeline, PipelineConfig
from src.data_handler import DataHandler
from src.exceptions import PipelineError


class TestMLPipeline:
    """Integration tests for MLPipeline."""

    @pytest.fixture
    def pipeline_config(self):
        """Create pipeline config for testing."""
        return PipelineConfig(
            random_state=42,
            test_size=0.2,
            tune_hyperparameters=False,
            feature_selection=False,
            generate_visualizations=False,
            save_models=False,
            save_reports=False
        )

    @pytest.fixture
    def pipeline(self, pipeline_config, tmp_path):
        """Create MLPipeline instance."""
        pipeline = MLPipeline(pipeline_config)
        # Override directories to use temp path
        pipeline.data_handler.data_dir = tmp_path / "data"
        pipeline.data_handler.data_dir.mkdir(parents=True)
        pipeline.model_trainer.models_dir = tmp_path / "models"
        pipeline.model_trainer.models_dir.mkdir(parents=True)
        pipeline.evaluator.reports_dir = tmp_path / "reports" / "metrics"
        pipeline.evaluator.reports_dir.mkdir(parents=True)
        pipeline.visualizer.figures_dir = tmp_path / "reports" / "figures"
        pipeline.visualizer.figures_dir.mkdir(parents=True)
        return pipeline

    @patch('src.data_handler.fetch_ucirepo')
    def test_wine_quality_pipeline(self, mock_fetch, pipeline):
        """Test Wine Quality pipeline execution."""
        # Mock UCI data
        mock_data = MagicMock()
        mock_data.data.features = pd.DataFrame({
            'fixed acidity': np.random.rand(100) * 10 + 5,
            'volatile acidity': np.random.rand(100) * 0.5,
            'citric acid': np.random.rand(100) * 0.5,
            'residual sugar': np.random.rand(100) * 10,
            'chlorides': np.random.rand(100) * 0.1,
            'free sulfur dioxide': np.random.rand(100) * 50,
            'total sulfur dioxide': np.random.rand(100) * 100,
            'density': np.random.rand(100) * 0.01 + 0.99,
            'pH': np.random.rand(100) * 1 + 3,
            'sulphates': np.random.rand(100) * 0.5 + 0.3,
            'alcohol': np.random.rand(100) * 5 + 8,
        })
        mock_data.data.targets = pd.DataFrame({'quality': np.random.randint(3, 9, 100)})
        mock_fetch.return_value = mock_data

        results = pipeline.run_wine_quality_pipeline(tune=False, generate_viz=False)

        assert results.dataset_name == 'wine_quality'
        assert results.task_type == 'regression'
        assert results.best_model in pipeline.model_trainer.REGRESSION_MODELS
        assert 'r2' in results.best_metrics
        assert isinstance(results.comparison_df, pd.DataFrame)
        assert len(results.comparison_df) == 4

    def test_breast_cancer_pipeline(self, pipeline):
        """Test Breast Cancer pipeline execution."""
        results = pipeline.run_breast_cancer_pipeline(tune=False, generate_viz=False)

        assert results.dataset_name == 'breast_cancer'
        assert results.task_type == 'classification'
        assert results.best_model in pipeline.model_trainer.CLASSIFICATION_MODELS
        assert 'f1' in results.best_metrics
        assert isinstance(results.comparison_df, pd.DataFrame)
        assert len(results.comparison_df) == 7

    def test_iris_pipeline(self, pipeline):
        """Test Iris pipeline execution."""
        results = pipeline.run_iris_pipeline(tune_kmeans=False, generate_viz=False)

        assert results.dataset_name == 'iris'
        assert results.task_type == 'clustering'
        assert results.best_model in ['kmeans', 'pca']
        assert isinstance(results.comparison_df, pd.DataFrame)
        assert len(results.comparison_df) == 2

    def test_run_all_pipelines(self, pipeline):
        """Test running all pipelines."""
        pipeline.config.save_models = True
        pipeline.config.save_reports = True
        with patch('src.data_handler.fetch_ucirepo') as mock_fetch:
            mock_data = MagicMock()
            mock_data.data.features = pd.DataFrame({
                'fixed acidity': np.random.rand(100) * 10 + 5,
                'volatile acidity': np.random.rand(100) * 0.5,
                'citric acid': np.random.rand(100) * 0.5,
                'residual sugar': np.random.rand(100) * 10,
                'chlorides': np.random.rand(100) * 0.1,
                'free sulfur dioxide': np.random.rand(100) * 50,
                'total sulfur dioxide': np.random.rand(100) * 100,
                'density': np.random.rand(100) * 0.01 + 0.99,
                'pH': np.random.rand(100) * 1 + 3,
                'sulphates': np.random.rand(100) * 0.5 + 0.3,
                'alcohol': np.random.rand(100) * 5 + 8,
            })
            mock_data.data.targets = pd.DataFrame({'quality': np.random.randint(3, 9, 100)})
            mock_fetch.return_value = mock_data

            results = pipeline.run_all_pipelines(tune=False, generate_viz=False)

        assert 'wine_quality' in results
        assert 'breast_cancer' in results
        assert 'iris' in results
        assert pipeline._is_fitted
        for dataset_name, result in results.items():
            assert all(Path(path).exists() for path in result.model_paths.values())
            assert Path(result.feature_engineer_path).exists()
            assert all(
                Path(path).name == f"{model_name}_{dataset_name}.joblib"
                for model_name, path in result.model_paths.items()
            )
        assert (pipeline.evaluator.reports_dir / 'iris_evaluation_report.md').exists()

        wine_result = results['wine_quality']
        forest_path = wine_result.model_paths['random_forest']
        forest = joblib.load(forest_path)
        assert isinstance(forest, RandomForestRegressor)
        feature_engineer = FeatureEngineer.load(wine_result.feature_engineer_path)
        X_new = pipeline.data_handler._datasets['wine_quality'].drop(columns=['quality']).head(3)
        expected = forest.predict(feature_engineer.transform(X_new))
        actual = pipeline.predict('wine_quality', X_new, 'random_forest')
        np.testing.assert_allclose(actual, expected)

    def test_get_summary(self, pipeline):
        """Test getting pipeline summary."""
        with patch('src.data_handler.fetch_ucirepo') as mock_fetch:
            mock_data = MagicMock()
            mock_data.data.features = pd.DataFrame({
                'fixed acidity': np.random.rand(50) * 10 + 5,
                'volatile acidity': np.random.rand(50) * 0.5,
                'citric acid': np.random.rand(50) * 0.5,
                'residual sugar': np.random.rand(50) * 10,
                'chlorides': np.random.rand(50) * 0.1,
                'free sulfur dioxide': np.random.rand(50) * 50,
                'total sulfur dioxide': np.random.rand(50) * 100,
                'density': np.random.rand(50) * 0.01 + 0.99,
                'pH': np.random.rand(50) * 1 + 3,
                'sulphates': np.random.rand(50) * 0.5 + 0.3,
                'alcohol': np.random.rand(50) * 5 + 8,
            })
            mock_data.data.targets = pd.DataFrame({'quality': np.random.randint(3, 9, 50)})
            mock_fetch.return_value = mock_data

            pipeline.run_all_pipelines(tune=False, generate_viz=False)

        summary = pipeline.get_summary()
        assert isinstance(summary, pd.DataFrame)
        assert len(summary) == 3
        assert 'Dataset' in summary.columns
        assert 'Task Type' in summary.columns
        assert 'Best Model' in summary.columns

    def test_predict_after_training(self, pipeline):
        """Test prediction after pipeline training."""
        with patch('src.data_handler.fetch_ucirepo') as mock_fetch:
            mock_data = MagicMock()
            mock_data.data.features = pd.DataFrame({
                'fixed acidity': np.random.rand(50) * 10 + 5,
                'volatile acidity': np.random.rand(50) * 0.5,
                'citric acid': np.random.rand(50) * 0.5,
                'residual sugar': np.random.rand(50) * 10,
                'chlorides': np.random.rand(50) * 0.1,
                'free sulfur dioxide': np.random.rand(50) * 50,
                'total sulfur dioxide': np.random.rand(50) * 100,
                'density': np.random.rand(50) * 0.01 + 0.99,
                'pH': np.random.rand(50) * 1 + 3,
                'sulphates': np.random.rand(50) * 0.5 + 0.3,
                'alcohol': np.random.rand(50) * 5 + 8,
            })
            mock_data.data.targets = pd.DataFrame({'quality': np.random.randint(3, 9, 50)})
            mock_fetch.return_value = mock_data

            pipeline.run_wine_quality_pipeline(tune=False, generate_viz=False)

        # Create new data for prediction
        X_new = pd.DataFrame({
            'fixed acidity': [7.0, 8.0],
            'volatile acidity': [0.5, 0.6],
            'citric acid': [0.2, 0.3],
            'residual sugar': [2.0, 3.0],
            'chlorides': [0.05, 0.06],
            'free sulfur dioxide': [10, 15],
            'total sulfur dioxide': [30, 40],
            'density': [0.995, 0.996],
            'pH': [3.2, 3.3],
            'sulphates': [0.5, 0.6],
            'alcohol': [10.0, 11.0],
        })

        preds = pipeline.predict('wine_quality', X_new)
        assert preds.shape == (2,)

    def test_predict_not_fitted_raises(self, pipeline):
        """Test prediction without fitting raises error."""
        X = pd.DataFrame({'feature1': [1, 2], 'feature2': [3, 4]})
        with pytest.raises(PipelineError):
            pipeline.predict('wine_quality', X)


class TestPipelineConfig:
    """Tests for PipelineConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = PipelineConfig()
        assert config.random_state == 42
        assert config.test_size == 0.2
        assert config.tune_hyperparameters is False
        assert config.feature_selection is False
        assert config.generate_visualizations is True
        assert config.save_models is True
        assert config.save_reports is True

    def test_custom_config(self):
        """Test custom configuration."""
        config = PipelineConfig(
            random_state=123,
            test_size=0.3,
            tune_hyperparameters=True,
            feature_selection=True,
            n_features_to_select=5
        )
        assert config.random_state == 123
        assert config.test_size == 0.3
        assert config.tune_hyperparameters is True
        assert config.feature_selection is True
        assert config.n_features_to_select == 5


class TestPipelineSaveLoad:
    """Tests for pipeline save/load."""

    @pytest.fixture
    def pipeline_config(self):
        return PipelineConfig(
            random_state=42,
            test_size=0.2,
            tune_hyperparameters=False,
            feature_selection=False,
            generate_visualizations=False,
            save_models=False,
            save_reports=False
        )

    @pytest.fixture
    def pipeline(self, pipeline_config, tmp_path):
        pipeline = MLPipeline(pipeline_config)
        pipeline.data_handler.data_dir = tmp_path / "data"
        pipeline.data_handler.data_dir.mkdir(parents=True)
        pipeline.model_trainer.models_dir = tmp_path / "models"
        pipeline.model_trainer.models_dir.mkdir(parents=True)
        pipeline.evaluator.reports_dir = tmp_path / "reports" / "metrics"
        pipeline.evaluator.reports_dir.mkdir(parents=True)
        pipeline.visualizer.figures_dir = tmp_path / "reports" / "figures"
        pipeline.visualizer.figures_dir.mkdir(parents=True)
        return pipeline

    def test_save_load_pipeline(self, pipeline, tmp_path):
        """Test saving and loading pipeline."""
        with patch('src.data_handler.fetch_ucirepo') as mock_fetch:
            mock_data = MagicMock()
            mock_data.data.features = pd.DataFrame({
                'fixed acidity': np.random.rand(30) * 10 + 5,
                'volatile acidity': np.random.rand(30) * 0.5,
            })
            mock_data.data.targets = pd.DataFrame({'quality': np.random.randint(3, 9, 30)})
            mock_fetch.return_value = mock_data

            pipeline.run_wine_quality_pipeline(tune=False, generate_viz=False)

        path = tmp_path / "pipeline.joblib"
        pipeline.save_pipeline(str(path))

        assert Path(path).exists()

        loaded = MLPipeline.load_pipeline(str(path))
        assert loaded._is_fitted
        assert 'wine_quality' in loaded.results