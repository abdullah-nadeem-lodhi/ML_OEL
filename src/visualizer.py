"""Visualization utilities for EDA, model evaluation, and results."""

import logging
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc
from sklearn.decomposition import PCA

from .exceptions import VisualizationError

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')


class Visualizer:
    """Comprehensive visualization for ML pipeline."""

    def __init__(self, figures_dir: str = "reports/figures"):
        self.figures_dir = Path(figures_dir)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

    def save_figure(self, fig: plt.Figure, filename: str, dpi: int = 300) -> str:
        """Save figure to disk."""
        path = self.figures_dir / filename
        fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        logger.info(f"Figure saved to {path}")
        return str(path)

    # ==================== EDA Visualizations ====================

    def plot_distributions(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        filename: str = "distributions.png"
    ) -> str:
        """Plot feature distributions."""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        n_cols = min(4, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

        for i, col in enumerate(columns):
            ax = axes[i]
            sns.histplot(data=df, x=col, kde=True, ax=ax, bins=30)
            ax.set_title(f'Distribution of {col}')
            ax.set_xlabel(col)

        # Hide unused axes
        for i in range(len(columns), len(axes)):
            axes[i].set_visible(False)

        fig.suptitle('Feature Distributions', fontsize=16)
        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_correlation_heatmap(
        self,
        df: pd.DataFrame,
        filename: str = "correlation_heatmap.png",
        annot: bool = True,
        fmt: str = ".2f"
    ) -> str:
        """Plot correlation heatmap."""
        numeric_df = df.select_dtypes(include=[np.number])

        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(numeric_df.corr(), dtype=bool))
        sns.heatmap(
            numeric_df.corr(),
            mask=mask,
            annot=annot,
            fmt=fmt,
            cmap='RdBu_r',
            center=0,
            square=True,
            ax=ax,
            cbar_kws={'shrink': 0.8}
        )
        ax.set_title('Feature Correlation Heatmap', fontsize=16)
        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_pairplot(
        self,
        df: pd.DataFrame,
        hue: Optional[str] = None,
        filename: str = "pairplot.png",
        max_features: int = 6
    ) -> str:
        """Plot pairplot for selected features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) > max_features:
            # Select most correlated with target if hue provided
            if hue and hue in df.columns:
                corrs = df[numeric_cols].corrwith(df[hue]).abs().sort_values(ascending=False)
                selected = corrs.head(max_features).index.tolist()
            else:
                selected = numeric_cols[:max_features]
        else:
            selected = numeric_cols

        plot_df = df[selected + ([hue] if hue and hue in df.columns else [])]

        fig = sns.pairplot(plot_df, hue=hue, diag_kind='kde', plot_kws={'alpha': 0.6, 's': 20})
        fig.fig.suptitle('Pairplot of Selected Features', y=1.02, fontsize=16)
        return self.save_figure(fig.fig, filename)

    def plot_boxplots(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        by: Optional[str] = None,
        filename: str = "boxplots.png"
    ) -> str:
        """Plot boxplots for outlier detection."""
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()

        n_cols = min(4, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes

        for i, col in enumerate(columns):
            ax = axes[i]
            if by and by in df.columns:
                sns.boxplot(data=df, x=by, y=col, ax=ax)
            else:
                sns.boxplot(data=df, y=col, ax=ax)
            ax.set_title(f'Boxplot of {col}')

        for i in range(len(columns), len(axes)):
            axes[i].set_visible(False)

        fig.suptitle('Feature Boxplots', fontsize=16)
        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_target_distribution(
        self,
        y: pd.Series,
        filename: str = "target_distribution.png"
    ) -> str:
        """Plot target variable distribution."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Count plot
        sns.countplot(x=y, ax=axes[0])
        axes[0].set_title('Target Class Distribution')
        axes[0].set_xlabel('Class')
        axes[0].set_ylabel('Count')

        # Percentage
        value_counts = y.value_counts(normalize=True).sort_index()
        value_counts.plot(kind='bar', ax=axes[1])
        axes[1].set_title('Target Class Distribution (%)')
        axes[1].set_ylabel('Proportion')
        axes[1].set_ylim(0, 1)

        fig.tight_layout()
        return self.save_figure(fig, filename)

    # ==================== Model Evaluation Visualizations ====================

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List[str]] = None,
        filename: str = "confusion_matrix.png",
        normalize: bool = False
    ) -> str:
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
        else:
            fmt = 'd'

        if labels is None:
            labels = [str(i) for i in sorted(np.unique(y_true))]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Confusion Matrix' + (' (Normalized)' if normalize else ''))
        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        filename: str = "roc_curve.png"
    ) -> str:
        """Plot ROC curve for binary classification."""
        if len(np.unique(y_true)) != 2:
            raise VisualizationError("ROC curve only for binary classification")

        fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
        roc_auc = auc(fpr, tpr)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('Receiver Operating Characteristic (ROC) Curve')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        filename: str = "pr_curve.png"
    ) -> str:
        """Plot Precision-Recall curve."""
        if len(np.unique(y_true)) != 2:
            raise VisualizationError("PR curve only for binary classification")

        precision, recall, _ = precision_recall_curve(y_true, y_proba[:, 1])
        pr_auc = auc(recall, precision)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.3f})', linewidth=2)
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title('Precision-Recall Curve')
        ax.legend(loc='lower left')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_regression_predictions(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        filename: str = "regression_predictions.png"
    ) -> str:
        """Plot actual vs predicted for regression."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Actual vs Predicted scatter
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
        axes[0].set_xlabel('Actual')
        axes[0].set_ylabel('Predicted')
        axes[0].set_title('Actual vs Predicted')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Residuals
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5, s=20)
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title('Residual Plot')
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_residuals_distribution(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        filename: str = "residuals_distribution.png"
    ) -> str:
        """Plot residuals distribution."""
        residuals = y_true - y_pred

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Histogram
        sns.histplot(residuals, kde=True, ax=axes[0], bins=30)
        axes[0].axvline(x=0, color='r', linestyle='--')
        axes[0].set_title('Residuals Distribution')
        axes[0].set_xlabel('Residual')

        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q Plot of Residuals')

        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        metric: str = 'r2',
        filename: str = "model_comparison.png"
    ) -> str:
        """Plot model comparison bar chart."""
        fig, ax = plt.subplots(figsize=(10, 6))

        models = comparison_df.index.tolist()
        values = comparison_df[metric].values

        bars = ax.barh(models, values, color=sns.color_palette('husl', len(models)))
        ax.set_xlabel(metric.upper())
        ax.set_title(f'Model Comparison: {metric.upper()}')
        ax.grid(True, alpha=0.3, axis='x')

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(val + 0.01 * max(values), bar.get_y() + bar.get_height()/2,
                   f'{val:.4f}', va='center')

        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_cv_scores(
        self,
        cv_scores: Dict[str, np.ndarray],
        filename: str = "cv_scores.png"
    ) -> str:
        """Plot cross-validation scores."""
        fig, ax = plt.subplots(figsize=(10, 6))

        models = list(cv_scores.keys())
        data = [cv_scores[m] for m in models]

        bp = ax.boxplot(data, labels=models, patch_artist=True)
        colors = sns.color_palette('husl', len(models))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_ylabel('CV Score')
        ax.set_title('Cross-Validation Scores Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        fig.tight_layout()
        return self.save_figure(fig, filename)

    # ==================== Clustering Visualizations ====================

    def plot_kmeans_clusters(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        centers: Optional[np.ndarray] = None,
        filename: str = "kmeans_clusters.png"
    ) -> str:
        """Plot K-Means clusters (using first 2 PCA components)."""
        # Reduce to 2D for visualization
        pca = PCA(n_components=2, random_state=42)
        X_2d = pca.fit_transform(X)

        fig, ax = plt.subplots(figsize=(10, 8))

        scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='viridis',
                           alpha=0.6, s=30, edgecolors='k', linewidth=0.5)

        if centers is not None:
            centers_2d = pca.transform(centers)
            ax.scatter(centers_2d[:, 0], centers_2d[:, 1], c='red', s=200,
                      marker='X', edgecolors='k', linewidth=2, label='Centroids')
            ax.legend()

        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
        ax.set_title('K-Means Clustering (PCA Projection)')
        fig.colorbar(scatter, ax=ax, label='Cluster')
        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_pca_explained_variance(
        self,
        pca: PCA,
        filename: str = "pca_explained_variance.png"
    ) -> str:
        """Plot PCA explained variance."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Individual variance
        axes[0].bar(range(1, len(pca.explained_variance_ratio_) + 1),
                   pca.explained_variance_ratio_, color='skyblue', edgecolor='k')
        axes[0].set_xlabel('Principal Component')
        axes[0].set_ylabel('Explained Variance Ratio')
        axes[0].set_title('Explained Variance by Component')
        axes[0].grid(True, alpha=0.3, axis='y')

        # Cumulative variance
        cumsum = np.cumsum(pca.explained_variance_ratio_)
        axes[1].plot(range(1, len(cumsum) + 1), cumsum, 'o-', color='orange', linewidth=2)
        axes[1].axhline(y=0.95, color='r', linestyle='--', label='95% Threshold')
        axes[1].axhline(y=0.99, color='g', linestyle='--', label='99% Threshold')
        axes[1].set_xlabel('Number of Components')
        axes[1].set_ylabel('Cumulative Explained Variance')
        axes[1].set_title('Cumulative Explained Variance')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_pca_components(
        self,
        pca: PCA,
        feature_names: List[str],
        n_components: int = 2,
        filename: str = "pca_components.png"
    ) -> str:
        """Plot PCA component weights."""
        n_components = min(n_components, pca.n_components_)
        components = pca.components_[:n_components]

        fig, axes = plt.subplots(1, n_components, figsize=(6 * n_components, 8))
        if n_components == 1:
            axes = [axes]

        for i, ax in enumerate(axes):
            component = components[i]
            sorted_idx = np.argsort(np.abs(component))[::-1]
            top_features = [feature_names[j] for j in sorted_idx[:15]]
            top_weights = component[sorted_idx[:15]]

            colors = ['red' if w < 0 else 'blue' for w in top_weights]
            ax.barh(range(len(top_weights)), top_weights, color=colors, alpha=0.7)
            ax.set_yticks(range(len(top_weights)))
            ax.set_yticklabels(top_features)
            ax.set_xlabel('Weight')
            ax.set_title(f'PC{i+1} (Variance: {pca.explained_variance_ratio_[i]:.1%})')
            ax.axvline(x=0, color='k', linewidth=0.5)
            ax.invert_yaxis()

        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_silhouette_scores(
        self,
        k_range: List[int],
        silhouette_scores: List[float],
        filename: str = "silhouette_scores.png"
    ) -> str:
        """Plot silhouette scores for different k values."""
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(k_range, silhouette_scores, 'o-', linewidth=2, markersize=8)
        best_k = k_range[np.argmax(silhouette_scores)]
        best_score = max(silhouette_scores)
        ax.axvline(x=best_k, color='r', linestyle='--',
                  label=f'Best k={best_k} (score={best_score:.3f})')
        ax.set_xlabel('Number of Clusters (k)')
        ax.set_ylabel('Silhouette Score')
        ax.set_title('Silhouette Score vs Number of Clusters')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return self.save_figure(fig, filename)

    # ==================== Feature Engineering Visualizations ====================

    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        filename: str = "feature_importance.png"
    ) -> str:
        """Plot feature importance from selector."""
        if importance_df is None or importance_df.empty:
            logger.warning("No feature importance data to plot")
            return ""

        df = importance_df.head(top_n).sort_values('score', ascending=True)

        fig, ax = plt.subplots(figsize=(10, max(6, len(df) * 0.3)))
        bars = ax.barh(df['feature'], df['score'], color='teal', alpha=0.7)
        ax.set_xlabel('Importance Score')
        ax.set_title(f'Top {top_n} Feature Importance')
        ax.grid(True, alpha=0.3, axis='x')

        for bar, val in zip(bars, df['score']):
            ax.text(val + 0.01 * max(df['score']), bar.get_y() + bar.get_height()/2,
                   f'{val:.4f}', va='center', fontsize=8)

        fig.tight_layout()
        return self.save_figure(fig, filename)

    def plot_learning_curves(
        self,
        train_sizes: np.ndarray,
        train_scores: np.ndarray,
        val_scores: np.ndarray,
        filename: str = "learning_curves.png"
    ) -> str:
        """Plot learning curves."""
        fig, ax = plt.subplots(figsize=(10, 6))

        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)

        ax.plot(train_sizes, train_mean, 'o-', label='Training Score', color='blue')
        ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                       alpha=0.2, color='blue')

        ax.plot(train_sizes, val_mean, 'o-', label='Validation Score', color='orange')
        ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                       alpha=0.2, color='orange')

        ax.set_xlabel('Training Set Size')
        ax.set_ylabel('Score')
        ax.set_title('Learning Curves')
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return self.save_figure(fig, filename)