"""Model evaluation and comparison utilities."""

import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    silhouette_score, roc_curve, precision_recall_curve
)

from .exceptions import EvaluationError, MetricCalculationError

logger = logging.getLogger(__name__)


@dataclass
class RegressionMetrics:
    """Container for regression metrics."""
    mae: float
    mse: float
    rmse: float
    r2: float

    def to_dict(self) -> Dict[str, float]:
        return {
            'MAE': self.mae,
            'MSE': self.mse,
            'RMSE': self.rmse,
            'R²': self.r2,
        }


@dataclass
class ClassificationMetrics:
    """Container for classification metrics."""
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: Optional[float] = None

    def to_dict(self) -> Dict[str, float]:
        d = {
            'Accuracy': self.accuracy,
            'Precision': self.precision,
            'Recall': self.recall,
            'F1-Score': self.f1,
        }
        if self.roc_auc is not None:
            d['ROC-AUC'] = self.roc_auc
        return d


@dataclass
class ClusteringMetrics:
    """Container for clustering metrics."""
    inertia: Optional[float] = None
    silhouette: Optional[float] = None
    explained_variance: Optional[List[float]] = None
    cumulative_variance: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {}
        if self.inertia is not None:
            d['Inertia'] = self.inertia
        if self.silhouette is not None:
            d['Silhouette'] = self.silhouette
        if self.explained_variance is not None:
            d['Explained Variance'] = self.explained_variance
        if self.cumulative_variance is not None:
            d['Cumulative Variance'] = self.cumulative_variance
        return d


@dataclass
class ModelComparison:
    """Container for model comparison results."""
    model_name: str
    task_type: str
    metrics: Dict[str, float]
    cv_scores: Optional[np.ndarray] = None
    best_params: Optional[Dict[str, Any]] = None


class Evaluator:
    """Comprehensive model evaluation and comparison."""

    def __init__(self, reports_dir: str = "reports/metrics"):
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.comparisons: List[ModelComparison] = []

    def evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> RegressionMetrics:
        """Calculate regression metrics."""
        try:
            return RegressionMetrics(
                mae=mean_absolute_error(y_true, y_pred),
                mse=mean_squared_error(y_true, y_pred),
                rmse=np.sqrt(mean_squared_error(y_true, y_pred)),
                r2=r2_score(y_true, y_pred)
            )
        except Exception as e:
            raise MetricCalculationError(f"Regression metric calculation failed: {e}")

    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> ClassificationMetrics:
        """Calculate classification metrics."""
        try:
            metrics = ClassificationMetrics(
                accuracy=accuracy_score(y_true, y_pred),
                precision=precision_score(y_true, y_pred, average='weighted', zero_division=0),
                recall=recall_score(y_true, y_pred, average='weighted', zero_division=0),
                f1=f1_score(y_true, y_pred, average='weighted', zero_division=0),
            )

            if y_proba is not None and len(np.unique(y_true)) == 2:
                try:
                    metrics.roc_auc = roc_auc_score(y_true, y_proba[:, 1])
                except Exception:
                    pass

            return metrics
        except Exception as e:
            raise MetricCalculationError(f"Classification metric calculation failed: {e}")

    def evaluate_clustering(
        self,
        X: np.ndarray,
        labels: np.ndarray
    ) -> ClusteringMetrics:
        """Calculate clustering metrics."""
        try:
            return ClusteringMetrics(
                silhouette=silhouette_score(X, labels)
            )
        except Exception as e:
            raise MetricCalculationError(f"Clustering metric calculation failed: {e}")

    def get_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Get confusion matrix as DataFrame."""
        cm = confusion_matrix(y_true, y_pred)
        if labels is None:
            labels = [str(i) for i in sorted(np.unique(y_true))]
        return pd.DataFrame(cm, index=[f'Actual_{l}' for l in labels],
                          columns=[f'Pred_{l}' for l in labels])

    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Get detailed classification report."""
        return classification_report(y_true, y_pred, target_names=target_names, output_dict=True)

    def get_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get ROC curve data."""
        if len(np.unique(y_true)) != 2:
            raise MetricCalculationError("ROC curve only for binary classification")
        return roc_curve(y_true, y_proba[:, 1])

    def get_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get precision-recall curve data."""
        if len(np.unique(y_true)) != 2:
            raise MetricCalculationError("PR curve only for binary classification")
        return precision_recall_curve(y_true, y_proba[:, 1])

    def compare_regression_models(
        self,
        results: Dict[str, Dict[str, float]],
        cv_scores: Optional[Dict[str, np.ndarray]] = None
    ) -> pd.DataFrame:
        """Compare regression models and return sorted DataFrame."""
        df = pd.DataFrame(results).T
        df.index.name = 'Model'

        # Add CV scores if available
        if cv_scores:
            cv_means = {k: np.mean(v) for k, v in cv_scores.items()}
            cv_stds = {k: np.std(v) for k, v in cv_scores.items()}
            df['CV_Mean'] = df.index.map(cv_means)
            df['CV_Std'] = df.index.map(cv_stds)

        # Sort by R² descending (best first)
        df = df.sort_values('r2', ascending=False)

        # Store comparison
        for model_name, row in df.iterrows():
            self.comparisons.append(ModelComparison(
                model_name=model_name,
                task_type='regression',
                metrics=row.to_dict(),
                cv_scores=cv_scores.get(model_name) if cv_scores else None
            ))

        return df

    def compare_classification_models(
        self,
        results: Dict[str, Dict[str, float]],
        cv_scores: Optional[Dict[str, np.ndarray]] = None
    ) -> pd.DataFrame:
        """Compare classification models and return sorted DataFrame."""
        df = pd.DataFrame(results).T
        df.index.name = 'Model'

        if cv_scores:
            cv_means = {k: np.mean(v) for k, v in cv_scores.items()}
            cv_stds = {k: np.std(v) for k, v in cv_scores.items()}
            df['CV_Mean'] = df.index.map(cv_means)
            df['CV_Std'] = df.index.map(cv_stds)

        # Sort by F1 descending (best first)
        df = df.sort_values('f1', ascending=False)

        for model_name, row in df.iterrows():
            self.comparisons.append(ModelComparison(
                model_name=model_name,
                task_type='classification',
                metrics=row.to_dict(),
                cv_scores=cv_scores.get(model_name) if cv_scores else None
            ))

        return df

    def compare_clustering_models(
        self,
        results: Dict[str, Dict[str, float]]
    ) -> pd.DataFrame:
        """Compare clustering models."""
        df = pd.DataFrame(results).T
        df.index.name = 'Model'

        # Sort by Silhouette descending
        if 'silhouette' in df.columns:
            df = df.sort_values('silhouette', ascending=False)

        for model_name, row in df.iterrows():
            self.comparisons.append(ModelComparison(
                model_name=model_name,
                task_type='clustering',
                metrics=row.to_dict()
            ))

        return df

    def get_best_model(
        self,
        comparison_df: pd.DataFrame,
        task_type: str
    ) -> Tuple[str, Dict[str, float]]:
        """Get best model name and metrics from comparison."""
        if comparison_df.empty:
            raise EvaluationError("No models to compare")

        if task_type == 'regression':
            best_idx = comparison_df['r2'].idxmax()
        elif task_type == 'classification':
            best_idx = comparison_df['f1'].idxmax()
        elif task_type == 'clustering':
            if 'silhouette' in comparison_df.columns:
                best_idx = comparison_df['silhouette'].idxmax()
            else:
                best_idx = comparison_df.index[0]
        else:
            best_idx = comparison_df.index[0]

        return best_idx, comparison_df.loc[best_idx].to_dict()

    def save_comparison(
        self,
        df: pd.DataFrame,
        filename: str
    ) -> str:
        """Save comparison results to CSV."""
        path = self.reports_dir / filename
        df.to_csv(path)
        logger.info(f"Comparison saved to {path}")
        return str(path)

    def save_metrics_json(
        self,
        metrics: Dict[str, Any],
        filename: str
    ) -> str:
        """Save metrics to JSON."""
        import json
        path = self.reports_dir / filename
        with open(path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        logger.info(f"Metrics saved to {path}")
        return str(path)

    def generate_report(
        self,
        dataset_name: str,
        task_type: str,
        comparison_df: pd.DataFrame,
        best_model: str,
        best_metrics: Dict[str, float]
    ) -> str:
        """Generate evaluation report as markdown."""
        report = [
            f"# Model Evaluation Report: {dataset_name}",
            f"\n## Task Type: {task_type.capitalize()}",
            f"\n## Best Model: {best_model}",
            "\n## Best Model Metrics:",
        ]

        for metric, value in best_metrics.items():
            report.append(f"- **{metric}**: {value:.4f}")

        report.append("\n## All Models Comparison:")
        comparison_text = "\n".join(
            line.rstrip() for line in comparison_df.to_string().splitlines()
        )
        report.append(f"```text\n{comparison_text}\n```")

        report_text = "\n".join(report)
        path = self.reports_dir / f"{dataset_name}_evaluation_report.md"
        with open(path, 'w') as f:
            f.write(report_text)

        logger.info(f"Evaluation report saved to {path}")
        return str(path)