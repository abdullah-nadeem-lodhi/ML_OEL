"""Model training, hyperparameter tuning, and persistence."""

import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, silhouette_score
)
import joblib

from .exceptions import ModelError, ModelTrainingError, ModelPredictionError, HyperparameterError, ModelNotFoundError, ModelSaveError, ModelLoadError

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for model training."""
    model_type: str
    task_type: str  # 'regression', 'classification', 'clustering'
    hyperparameters: Optional[Dict[str, Any]] = None
    cv_folds: int = 5
    random_state: int = 42
    n_jobs: int = -1


class ModelTrainer:
    """Handles model initialization, training, hyperparameter tuning, and persistence."""

    # Model registry
    REGRESSION_MODELS = {
        'linear_regression': LinearRegression,
        'decision_tree': DecisionTreeRegressor,
        'random_forest': RandomForestRegressor,
        'mlp': MLPRegressor,
    }

    CLASSIFICATION_MODELS = {
        'logistic_regression': LogisticRegression,
        'svm': SVC,
        'knn': KNeighborsClassifier,
        'naive_bayes': GaussianNB,
        'decision_tree': DecisionTreeClassifier,
        'random_forest': RandomForestClassifier,
        'mlp': MLPClassifier,
    }

    CLUSTERING_MODELS = {
        'kmeans': KMeans,
        'pca': PCA,
    }

    # Default hyperparameter grids
    DEFAULT_PARAM_GRIDS = {
        'linear_regression': {},
        'decision_tree': {
            'max_depth': [3, 5, 7, 10, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        },
        'random_forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        },
        'mlp': {
            'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate': ['constant', 'adaptive'],
        },
        'logistic_regression': {
            'C': [0.01, 0.1, 1, 10, 100],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'liblinear'],
        },
        'svm': {
            'C': [0.1, 1, 10, 100],
            'kernel': ['rbf', 'linear'],
            'gamma': ['scale', 'auto'],
        },
        'knn': {
            'n_neighbors': [3, 5, 7, 9, 11],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan'],
        },
        'naive_bayes': {
            'var_smoothing': [1e-9, 1e-8, 1e-7, 1e-6],
        },
        'kmeans': {
            'n_clusters': [2, 3, 4, 5, 6, 7, 8],
            'init': ['k-means++', 'random'],
            'n_init': [10, 20],
        },
        'pca': {
            'n_components': [2, 3, 4, 5, 0.95, 0.99],
        },
    }

    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.trained_models: Dict[str, BaseEstimator] = {}
        self.best_params_: Dict[str, Dict[str, Any]] = {}
        self.cv_scores_: Dict[str, np.ndarray] = {}

    def get_model_class(self, model_name: str, task_type: str) -> type:
        """Get model class by name and task type."""
        if task_type == 'regression':
            models = self.REGRESSION_MODELS
        elif task_type == 'classification':
            models = self.CLASSIFICATION_MODELS
        elif task_type == 'clustering':
            models = self.CLUSTERING_MODELS
        else:
            raise ModelError(f"Unknown task type: {task_type}")

        if model_name not in models:
            raise ModelError(f"Model '{model_name}' not available for {task_type}")

        return models[model_name]

    def initialize_model(
        self,
        model_name: str,
        task_type: str,
        hyperparameters: Optional[Dict[str, Any]] = None,
        random_state: int = 42
    ) -> BaseEstimator:
        """Initialize a model with given hyperparameters."""
        model_class = self.get_model_class(model_name, task_type)
        params = hyperparameters or {}

        # Add random_state if supported
        if random_state is not None:
            try:
                model_class(random_state=random_state)
                params.setdefault('random_state', random_state)
            except TypeError:
                pass  # Model doesn't support random_state

        if model_name == 'svm':
            params.setdefault('probability', True)
        if model_name == 'mlp':
            params.setdefault('max_iter', 500)
            params.setdefault('early_stopping', True)
            params.setdefault('validation_fraction', 0.1)
            params.setdefault('n_iter_no_change', 20)

        try:
            return model_class(**params)
        except Exception as e:
            raise ModelError(f"Failed to initialize {model_name}: {e}")

    def train(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        task_type: str,
        hyperparameters: Optional[Dict[str, Any]] = None,
        random_state: int = 42
    ) -> BaseEstimator:
        """Train a single model."""
        model = self.initialize_model(model_name, task_type, hyperparameters, random_state)

        try:
            if task_type == 'clustering' and model_name in ['kmeans']:
                model.fit(X_train)
            else:
                model.fit(X_train, y_train)
        except Exception as e:
            raise ModelTrainingError(f"Failed to train {model_name}: {e}")

        self.trained_models[model_name] = model
        logger.info(f"Trained {model_name} ({task_type})")
        return model

    def tune_hyperparameters(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        task_type: str,
        param_grid: Optional[Dict[str, List]] = None,
        cv_folds: int = 5,
        search_method: str = 'grid',
        n_iter: int = 20,
        random_state: int = 42,
        scoring: Optional[str] = None
    ) -> Tuple[BaseEstimator, Dict[str, Any]]:
        """Perform hyperparameter tuning using GridSearchCV or RandomizedSearchCV."""
        model = self.initialize_model(model_name, task_type, random_state=random_state)
        param_grid = param_grid or self.DEFAULT_PARAM_GRIDS.get(model_name, {})

        if not param_grid:
            logger.warning(f"No param grid for {model_name}, returning default model")
            model.fit(X_train, y_train if task_type != 'clustering' else None)
            return model, {}

        # Default scoring
        if scoring is None:
            if task_type == 'regression':
                scoring = 'neg_mean_squared_error'
            elif task_type == 'classification':
                scoring = 'accuracy'
            else:
                scoring = 'silhouette'

        try:
            if search_method == 'grid':
                search = GridSearchCV(
                    model, param_grid, cv=cv_folds, scoring=scoring,
                    n_jobs=-1, verbose=0
                )
            else:
                search = RandomizedSearchCV(
                    model, param_grid, n_iter=n_iter, cv=cv_folds,
                    scoring=scoring, n_jobs=-1, verbose=0,
                    random_state=random_state
                )

            if task_type == 'clustering' and model_name == 'kmeans':
                # For clustering, we need special handling
                search.fit(X_train)
            else:
                search.fit(X_train, y_train)

            best_model = search.best_estimator_
            best_params = search.best_params_

            self.trained_models[model_name] = best_model
            self.best_params_[model_name] = best_params
            self.cv_scores_[model_name] = search.cv_results_['mean_test_score']

            logger.info(f"Tuned {model_name}: best params = {best_params}")
            return best_model, best_params

        except Exception as e:
            raise HyperparameterError(f"Hyperparameter tuning failed for {model_name}: {e}")

    def cross_validate(
        self,
        model: BaseEstimator,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5,
        scoring: Optional[str] = None
    ) -> np.ndarray:
        """Perform cross-validation."""
        if scoring is None:
            # Determine scoring based on model type
            pass  # Will use default

        try:
            scores = cross_val_score(model, X, y, cv=cv_folds, scoring=scoring, n_jobs=-1)
            return scores
        except Exception as e:
            raise ModelError(f"Cross-validation failed: {e}")

    def predict(
        self,
        model_name: str,
        X: np.ndarray
    ) -> np.ndarray:
        """Make predictions using a trained model."""
        if model_name not in self.trained_models:
            raise ModelNotFoundError(f"Model '{model_name}' not trained or loaded")

        model = self.trained_models[model_name]

        try:
            if hasattr(model, 'predict_proba'):
                return model.predict(X)  # For clustering, just use predict
            return model.predict(X)
        except Exception as e:
            raise ModelPredictionError(f"Prediction failed for {model_name}: {e}")

    def predict_proba(self, model_name: str, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities for classification models."""
        if model_name not in self.trained_models:
            raise ModelNotFoundError(f"Model '{model_name}' not trained or loaded")

        model = self.trained_models[model_name]

        if not hasattr(model, 'predict_proba'):
            raise ModelPredictionError(f"Model '{model_name}' does not support predict_proba")

        try:
            return model.predict_proba(X)
        except Exception as e:
            raise ModelPredictionError(f"predict_proba failed for {model_name}: {e}")

    def evaluate_regression(
        self,
        model_name: str,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate regression model."""
        y_pred = self.predict(model_name, X_test)

        return {
            'mae': mean_absolute_error(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
        }

    def evaluate_classification(
        self,
        model_name: str,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate classification model."""
        y_pred = self.predict(model_name, X_test)

        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        }

        # Add ROC-AUC if binary classification and model supports predict_proba
        if len(np.unique(y_test)) == 2 and hasattr(self.trained_models[model_name], 'predict_proba'):
            try:
                y_proba = self.predict_proba(model_name, X_test)[:, 1]
                metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
            except Exception:
                pass

        return metrics

    def evaluate_clustering(
        self,
        model_name: str,
        X: np.ndarray,
        y_true: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Evaluate clustering model."""
        model = self.trained_models[model_name]

        if model_name == 'kmeans':
            labels = model.predict(X)
            n_clusters = len(np.unique(labels))
            metrics = {'inertia': model.inertia_}
            if 1 < n_clusters < len(labels):
                metrics['silhouette'] = silhouette_score(X, labels)
        elif model_name == 'pca':
            metrics = {
                'explained_variance_ratio': model.explained_variance_ratio_.tolist(),
                'cumulative_variance': np.cumsum(model.explained_variance_ratio_).tolist(),
            }
        else:
            metrics = {}

        return metrics

    def save_model(self, model_name: str, path: Optional[str] = None) -> str:
        """Save trained model to disk."""
        if model_name not in self.trained_models:
            raise ModelNotFoundError(f"Model '{model_name}' not trained")

        if path is None:
            path = self.models_dir / f"{model_name}.joblib"

        try:
            joblib.dump(self.trained_models[model_name], path)
            logger.info(f"Model {model_name} saved to {path}")
            return str(path)
        except Exception as e:
            raise ModelSaveError(f"Failed to save model {model_name}: {e}")

    def load_model(self, model_name: str, path: Optional[str] = None) -> BaseEstimator:
        """Load trained model from disk."""
        if path is None:
            path = self.models_dir / f"{model_name}.joblib"

        if not Path(path).exists():
            raise ModelLoadError(f"Model file not found: {path}")

        try:
            model = joblib.load(path)
            self.trained_models[model_name] = model
            logger.info(f"Model {model_name} loaded from {path}")
            return model
        except Exception as e:
            raise ModelLoadError(f"Failed to load model {model_name}: {e}")

    def train_all_regression(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        tune: bool = False
    ) -> Dict[str, Dict[str, float]]:
        """Train all regression models and return evaluation results."""
        results = {}
        for model_name in self.REGRESSION_MODELS.keys():
            logger.info(f"Training {model_name}...")
            if tune:
                self.tune_hyperparameters(model_name, X_train, y_train, 'regression')
            else:
                self.train(model_name, X_train, y_train, 'regression')

            results[model_name] = self.evaluate_regression(model_name, X_test, y_test)

        return results

    def train_all_classification(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        tune: bool = False
    ) -> Dict[str, Dict[str, float]]:
        """Train all classification models and return evaluation results."""
        results = {}
        for model_name in self.CLASSIFICATION_MODELS.keys():
            logger.info(f"Training {model_name}...")
            if tune:
                self.tune_hyperparameters(model_name, X_train, y_train, 'classification')
            else:
                self.train(model_name, X_train, y_train, 'classification')

            results[model_name] = self.evaluate_classification(model_name, X_test, y_test)

        return results

    def train_clustering(
        self,
        X: np.ndarray,
        y_true: Optional[np.ndarray] = None,
        tune_kmeans: bool = True
    ) -> Dict[str, Dict[str, float]]:
        """Train clustering models."""
        results = {}

        # K-Means with tuning for optimal clusters
        if tune_kmeans:
            best_score = -1
            best_k = 3
            for k in range(2, 9):
                model = KMeans(n_clusters=k, random_state=42, n_init=20)
                model.fit(X)
                score = silhouette_score(X, model.labels_)
                if score > best_score:
                    best_score = score
                    best_k = k

            logger.info(f"Best K-Means clusters: {best_k} (silhouette={best_score:.4f})")
            self.train('kmeans', X, None, 'clustering', {'n_clusters': best_k})
        else:
            self.train('kmeans', X, None, 'clustering')

        results['kmeans'] = self.evaluate_clustering('kmeans', X, y_true)

        # PCA
        self.train('pca', X, None, 'clustering')
        results['pca'] = self.evaluate_clustering('pca', X)

        return results