"""Main ML Pipeline coordinating all components."""

import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from .data_handler import DataHandler, DatasetInfo
from .feature_engineer import FeatureEngineer, FeatureEngineerConfig
from .model_trainer import ModelTrainer, ModelConfig
from .evaluator import Evaluator
from .visualizer import Visualizer
from .exceptions import PipelineError, DatasetError, ModelError

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the ML pipeline."""
    random_state: int = 42
    test_size: float = 0.2
    tune_hyperparameters: bool = False
    feature_selection: bool = False
    n_features_to_select: Optional[int] = None
    scaling_method: str = 'standard'
    generate_visualizations: bool = True
    save_models: bool = True
    save_reports: bool = True


@dataclass
class PipelineResults:
    """Container for pipeline execution results."""
    dataset_name: str
    task_type: str
    best_model: str
    best_metrics: Dict[str, float]
    all_metrics: Dict[str, Dict[str, float]]
    comparison_df: pd.DataFrame
    visualizations: List[str] = field(default_factory=list)
    model_paths: Dict[str, str] = field(default_factory=dict)
    feature_engineer_path: Optional[str] = None


class MLPipeline:
    """Main pipeline coordinating data handling, feature engineering, training, and evaluation."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.data_handler = DataHandler()
        self.feature_engineer = FeatureEngineer(FeatureEngineerConfig(
            scaling_method=self.config.scaling_method,
            feature_selection=self.config.feature_selection,
            n_features_to_select=self.config.n_features_to_select
        ))
        self.model_trainer = ModelTrainer()
        self.evaluator = Evaluator()
        self.visualizer = Visualizer()

        self.results: Dict[str, PipelineResults] = {}
        self._is_fitted = False

    def run_wine_quality_pipeline(
        self,
        tune: bool = False,
        generate_viz: bool = True
    ) -> PipelineResults:
        """Run complete pipeline for Wine Quality regression task."""
        logger.info("=" * 60)
        logger.info("Starting Wine Quality Regression Pipeline")
        logger.info("=" * 60)

        # Load data
        df = self.data_handler.load_wine_quality()
        info = self.data_handler.get_dataset_info('wine_quality')

        # EDA visualizations
        viz_paths = []
        if generate_viz and self.config.generate_visualizations:
            viz_paths.extend(self._generate_eda_visualizations(df, 'wine_quality'))

        # Split data
        X_train, X_test, y_train, y_test = self.data_handler.split_dataset(
            'wine_quality', 'quality', test_size=self.config.test_size,
            stratify=False, random_state=self.config.random_state
        )

        # Feature engineering
        logger.info("Fitting feature engineer...")
        X_train_transformed = self.feature_engineer.fit_transform(
            X_train, y_train, task_type='regression'
        )
        X_test_transformed = self.feature_engineer.transform(X_test)

        # Train models
        logger.info("Training regression models...")
        results = self.model_trainer.train_all_regression(
            X_train_transformed, y_train.values,
            X_test_transformed, y_test.values,
            tune=tune
        )

        # Evaluate and compare
        comparison_df = self.evaluator.compare_regression_models(
            results,
            cv_scores=self.model_trainer.cv_scores_ if tune else None
        )
        best_model, best_metrics = self.evaluator.get_best_model(comparison_df, 'regression')

        # Generate evaluation visualizations
        if generate_viz and self.config.generate_visualizations:
            viz_paths.extend(self._generate_regression_visualizations(
                best_model, X_test_transformed, y_test.values,
                comparison_df, self.model_trainer.cv_scores_ if tune else None
            ))

        # Save models
        model_paths = {}
        if self.config.save_models:
            for model_name in self.model_trainer.REGRESSION_MODELS.keys():
                if model_name in self.model_trainer.trained_models:
                    model_path = self.model_trainer.models_dir / f"{model_name}_wine_quality.joblib"
                    path = self.model_trainer.save_model(model_name, str(model_path))
                    model_paths[model_name] = path

        # Save feature engineer
        fe_path = None
        if self.config.save_models:
            fe_path = str(self.model_trainer.models_dir / "feature_engineer_wine_quality.joblib")
            self.feature_engineer.save(fe_path)

        # Save comparison
        if self.config.save_reports:
            self.evaluator.save_comparison(comparison_df, "wine_quality_comparison.csv")
            self.evaluator.generate_report(
                "wine_quality", "regression", comparison_df, best_model, best_metrics
            )

        pipeline_results = PipelineResults(
            dataset_name='wine_quality',
            task_type='regression',
            best_model=best_model,
            best_metrics=best_metrics,
            all_metrics=results,
            comparison_df=comparison_df,
            visualizations=viz_paths,
            model_paths=model_paths,
            feature_engineer_path=fe_path
        )

        self.results['wine_quality'] = pipeline_results
        self._is_fitted = True
        logger.info(f"Wine Quality Pipeline Complete. Best model: {best_model}")
        return pipeline_results

    def run_breast_cancer_pipeline(
        self,
        tune: bool = False,
        generate_viz: bool = True
    ) -> PipelineResults:
        """Run complete pipeline for Breast Cancer classification task."""
        logger.info("=" * 60)
        logger.info("Starting Breast Cancer Classification Pipeline")
        logger.info("=" * 60)

        # Load data
        df = self.data_handler.load_breast_cancer()
        info = self.data_handler.get_dataset_info('breast_cancer')

        # EDA visualizations
        viz_paths = []
        if generate_viz and self.config.generate_visualizations:
            viz_paths.extend(self._generate_eda_visualizations(df, 'breast_cancer'))

        # Split data
        X_train, X_test, y_train, y_test = self.data_handler.split_dataset(
            'breast_cancer', 'target', test_size=self.config.test_size,
            stratify=True, random_state=self.config.random_state
        )

        # Feature engineering
        logger.info("Fitting feature engineer...")
        X_train_transformed = self.feature_engineer.fit_transform(
            X_train, y_train, task_type='classification'
        )
        X_test_transformed = self.feature_engineer.transform(X_test)

        # Train models
        logger.info("Training classification models...")
        results = self.model_trainer.train_all_classification(
            X_train_transformed, y_train.values,
            X_test_transformed, y_test.values,
            tune=tune
        )

        # Evaluate and compare
        comparison_df = self.evaluator.compare_classification_models(
            results,
            cv_scores=self.model_trainer.cv_scores_ if tune else None
        )
        best_model, best_metrics = self.evaluator.get_best_model(comparison_df, 'classification')

        # Generate evaluation visualizations
        if generate_viz and self.config.generate_visualizations:
            viz_paths.extend(self._generate_classification_visualizations(
                best_model, X_test_transformed, y_test.values,
                comparison_df, self.model_trainer.cv_scores_ if tune else None
            ))

        # Save models
        model_paths = {}
        if self.config.save_models:
            for model_name in self.model_trainer.CLASSIFICATION_MODELS.keys():
                if model_name in self.model_trainer.trained_models:
                    model_path = self.model_trainer.models_dir / f"{model_name}_breast_cancer.joblib"
                    path = self.model_trainer.save_model(model_name, str(model_path))
                    model_paths[model_name] = path

        # Save feature engineer
        fe_path = None
        if self.config.save_models:
            fe_path = str(self.model_trainer.models_dir / "feature_engineer_breast_cancer.joblib")
            self.feature_engineer.save(fe_path)

        # Save comparison
        if self.config.save_reports:
            self.evaluator.save_comparison(comparison_df, "breast_cancer_comparison.csv")
            self.evaluator.generate_report(
                "breast_cancer", "classification", comparison_df, best_model, best_metrics
            )

        pipeline_results = PipelineResults(
            dataset_name='breast_cancer',
            task_type='classification',
            best_model=best_model,
            best_metrics=best_metrics,
            all_metrics=results,
            comparison_df=comparison_df,
            visualizations=viz_paths,
            model_paths=model_paths,
            feature_engineer_path=fe_path
        )

        self.results['breast_cancer'] = pipeline_results
        logger.info(f"Breast Cancer Pipeline Complete. Best model: {best_model}")
        return pipeline_results

    def run_iris_pipeline(
        self,
        tune_kmeans: bool = True,
        generate_viz: bool = True
    ) -> PipelineResults:
        """Run complete pipeline for Iris clustering task."""
        logger.info("=" * 60)
        logger.info("Starting Iris Clustering Pipeline")
        logger.info("=" * 60)

        # Load data
        df = self.data_handler.load_iris()
        info = self.data_handler.get_dataset_info('iris')

        # EDA visualizations
        viz_paths = []
        if generate_viz and self.config.generate_visualizations:
            viz_paths.extend(self._generate_eda_visualizations(df, 'iris'))

        # Get features (no target for clustering)
        X = df.drop(columns=['target'])
        y_true = df['target']  # For external evaluation only

        # Feature engineering (fit only, no target)
        logger.info("Fitting feature engineer for clustering...")
        X_transformed = self.feature_engineer.fit_transform(X, task_type='clustering')

        # Train clustering models
        logger.info("Training clustering models...")
        results = self.model_trainer.train_clustering(
            X_transformed, y_true.values, tune_kmeans=tune_kmeans
        )

        # Compare clustering models
        comparison_df = self.evaluator.compare_clustering_models(results)

        # Best model (kmeans typically)
        best_model = 'kmeans' if 'kmeans' in comparison_df.index else comparison_df.index[0]
        best_metrics = comparison_df.loc[best_model].to_dict()

        # Generate clustering visualizations
        if generate_viz and self.config.generate_visualizations:
            viz_paths.extend(self._generate_clustering_visualizations(
                X_transformed, y_true.values
            ))

        # Save models
        model_paths = {}
        if self.config.save_models:
            for model_name in ['kmeans', 'pca']:
                if model_name in self.model_trainer.trained_models:
                    model_path = self.model_trainer.models_dir / f"{model_name}_iris.joblib"
                    path = self.model_trainer.save_model(model_name, str(model_path))
                    model_paths[model_name] = path

        # Save feature engineer
        fe_path = None
        if self.config.save_models:
            fe_path = str(self.model_trainer.models_dir / "feature_engineer_iris.joblib")
            self.feature_engineer.save(fe_path)

        # Save comparison
        if self.config.save_reports:
            self.evaluator.save_comparison(comparison_df, "iris_comparison.csv")
            self.evaluator.generate_report(
                "iris", "clustering", comparison_df, best_model, best_metrics
            )

        pipeline_results = PipelineResults(
            dataset_name='iris',
            task_type='clustering',
            best_model=best_model,
            best_metrics=best_metrics,
            all_metrics=results,
            comparison_df=comparison_df,
            visualizations=viz_paths,
            model_paths=model_paths,
            feature_engineer_path=fe_path
        )

        self.results['iris'] = pipeline_results
        logger.info(f"Iris Pipeline Complete. Best model: {best_model}")
        return pipeline_results

    def run_all_pipelines(
        self,
        tune: bool = False,
        generate_viz: bool = True
    ) -> Dict[str, PipelineResults]:
        """Run all three pipelines."""
        self.run_wine_quality_pipeline(tune=tune, generate_viz=generate_viz)
        self.run_breast_cancer_pipeline(tune=tune, generate_viz=generate_viz)
        self.run_iris_pipeline(tune_kmeans=tune, generate_viz=generate_viz)
        self._is_fitted = True
        return self.results

    def _generate_eda_visualizations(self, df: pd.DataFrame, dataset_name: str) -> List[str]:
        """Generate EDA visualizations."""
        viz_paths = []

        # Distributions
        try:
            path = self.visualizer.plot_distributions(
                df, filename=f"{dataset_name}_distributions.png"
            )
            viz_paths.append(path)
        except Exception as e:
            logger.warning(f"Distribution plot failed: {e}")

        # Correlation heatmap
        try:
            path = self.visualizer.plot_correlation_heatmap(
                df, filename=f"{dataset_name}_correlation.png"
            )
            viz_paths.append(path)
        except Exception as e:
            logger.warning(f"Correlation heatmap failed: {e}")

        # Boxplots
        try:
            path = self.visualizer.plot_boxplots(
                df, filename=f"{dataset_name}_boxplots.png"
            )
            viz_paths.append(path)
        except Exception as e:
            logger.warning(f"Boxplots failed: {e}")

        # Target distribution for classification
        if dataset_name == 'breast_cancer':
            try:
                path = self.visualizer.plot_target_distribution(
                    df['target'], filename=f"{dataset_name}_target_dist.png"
                )
                viz_paths.append(path)
            except Exception as e:
                logger.warning(f"Target distribution failed: {e}")

        return viz_paths

    def _generate_regression_visualizations(
        self,
        best_model: str,
        X_test: np.ndarray,
        y_test: np.ndarray,
        comparison_df: pd.DataFrame,
        cv_scores: Optional[Dict] = None
    ) -> List[str]:
        """Generate regression evaluation visualizations."""
        viz_paths = []

        # Model comparison
        try:
            path = self.visualizer.plot_model_comparison(
                comparison_df, 'r2', filename="wine_quality_model_comparison.png"
            )
            viz_paths.append(path)
        except Exception as e:
            logger.warning(f"Model comparison plot failed: {e}")

        # CV scores
        if cv_scores:
            try:
                path = self.visualizer.plot_cv_scores(
                    cv_scores, filename="wine_quality_cv_scores.png"
                )
                viz_paths.append(path)
            except Exception as e:
                logger.warning(f"CV scores plot failed: {e}")

        # Predictions
        try:
            y_pred = self.model_trainer.predict(best_model, X_test)
            path = self.visualizer.plot_regression_predictions(
                y_test, y_pred, filename="wine_quality_predictions.png"
            )
            viz_paths.append(path)

            path = self.visualizer.plot_residuals_distribution(
                y_test, y_pred, filename="wine_quality_residuals.png"
            )
            viz_paths.append(path)
        except Exception as e:
            logger.warning(f"Prediction plots failed: {e}")

        return viz_paths

    def _generate_classification_visualizations(
        self,
        best_model: str,
        X_test: np.ndarray,
        y_test: np.ndarray,
        comparison_df: pd.DataFrame,
        cv_scores: Optional[Dict] = None
    ) -> List[str]:
        """Generate classification evaluation visualizations."""
        viz_paths = []

        # Model comparison
        try:
            path = self.visualizer.plot_model_comparison(
                comparison_df, 'f1', filename="breast_cancer_model_comparison.png"
            )
            viz_paths.append(path)
        except Exception as e:
            logger.warning(f"Model comparison plot failed: {e}")

        # CV scores
        if cv_scores:
            try:
                path = self.visualizer.plot_cv_scores(
                    cv_scores, filename="breast_cancer_cv_scores.png"
                )
                viz_paths.append(path)
            except Exception as e:
                logger.warning(f"CV scores plot failed: {e}")

        # Confusion matrix
        try:
            y_pred = self.model_trainer.predict(best_model, X_test)
            path = self.visualizer.plot_confusion_matrix(
                y_test, y_pred, filename="breast_cancer_confusion_matrix.png"
            )
            viz_paths.append(path)
        except Exception as e:
            logger.warning(f"Confusion matrix failed: {e}")

        # ROC curve
        try:
            if hasattr(self.model_trainer.trained_models[best_model], 'predict_proba'):
                y_proba = self.model_trainer.predict_proba(best_model, X_test)
                path = self.visualizer.plot_roc_curve(
                    y_test, y_proba, filename="breast_cancer_roc_curve.png"
                )
                viz_paths.append(path)

                path = self.visualizer.plot_precision_recall_curve(
                    y_test, y_proba, filename="breast_cancer_pr_curve.png"
                )
                viz_paths.append(path)
        except Exception as e:
            logger.warning(f"ROC/PR curves failed: {e}")

        return viz_paths

    def _generate_clustering_visualizations(
        self,
        X: np.ndarray,
        y_true: np.ndarray
    ) -> List[str]:
        """Generate clustering visualizations."""
        viz_paths = []

        # K-Means clusters
        try:
            if 'kmeans' in self.model_trainer.trained_models:
                model = self.model_trainer.trained_models['kmeans']
                path = self.visualizer.plot_kmeans_clusters(
                    X, model.labels_, model.cluster_centers_,
                    filename="iris_kmeans_clusters.png"
                )
                viz_paths.append(path)
        except Exception as e:
            logger.warning(f"K-Means clusters plot failed: {e}")

        # PCA explained variance
        try:
            if 'pca' in self.model_trainer.trained_models:
                pca = self.model_trainer.trained_models['pca']
                path = self.visualizer.plot_pca_explained_variance(
                    pca, filename="iris_pca_variance.png"
                )
                viz_paths.append(path)

                # PCA components
                feature_names = self.feature_engineer.feature_names_out_ or \
                               [f'feature_{i}' for i in range(X.shape[1])]
                path = self.visualizer.plot_pca_components(
                    pca, feature_names, filename="iris_pca_components.png"
                )
                viz_paths.append(path)
        except Exception as e:
            logger.warning(f"PCA plots failed: {e}")

        # Silhouette scores for K selection
        try:
            k_range = list(range(2, 9))
            silhouette_scores = []
            for k in k_range:
                km = KMeans(n_clusters=k, random_state=42, n_init=20)
                km.fit(X)
                silhouette_scores.append(silhouette_score(X, km.labels_))

            path = self.visualizer.plot_silhouette_scores(
                k_range, silhouette_scores, filename="iris_silhouette_scores.png"
            )
            viz_paths.append(path)
        except Exception as e:
            logger.warning(f"Silhouette plot failed: {e}")

        return viz_paths

    def predict(
        self,
        dataset_name: str,
        X: pd.DataFrame,
        model_name: Optional[str] = None
    ) -> np.ndarray:
        """Make predictions on new data."""
        if not self._is_fitted and dataset_name not in self.results:
            raise PipelineError(f"Pipeline not fitted for {dataset_name}")

        # Load feature engineer if needed
        if dataset_name in self.results and self.results[dataset_name].feature_engineer_path:
            fe = FeatureEngineer.load(self.results[dataset_name].feature_engineer_path)
        else:
            fe = self.feature_engineer

        # Transform features
        X_transformed = fe.transform(X)

        # Use best model if not specified
        if model_name is None:
            model_name = self.results[dataset_name].best_model

        # A model name can exist in several task registries, so load the dataset's artifact.
        model_path = self.results[dataset_name].model_paths.get(model_name)
        if model_path:
            if not Path(model_path).exists():
                raise PipelineError(f"Model artifact not found: {model_path}")
            self.model_trainer.load_model(model_name, model_path)
        elif model_name not in self.model_trainer.trained_models:
            raise PipelineError(f"Model '{model_name}' is not available for {dataset_name}")

        return self.model_trainer.predict(model_name, X_transformed)

    def get_summary(self) -> pd.DataFrame:
        """Get summary of all pipeline results."""
        summaries = []
        for name, result in self.results.items():
            summaries.append({
                'Dataset': name,
                'Task Type': result.task_type,
                'Best Model': result.best_model,
                **result.best_metrics
            })
        return pd.DataFrame(summaries)

    def save_pipeline(self, path: str) -> None:
        """Save entire pipeline state."""
        joblib.dump(self, path)
        logger.info(f"Pipeline saved to {path}")

    @classmethod
    def load_pipeline(cls, path: str) -> 'MLPipeline':
        """Load pipeline state."""
        pipeline = joblib.load(path)
        logger.info(f"Pipeline loaded from {path}")
        return pipeline


# Import needed for silhouette scores
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score