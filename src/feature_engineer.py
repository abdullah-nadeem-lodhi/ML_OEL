"""Feature engineering and preprocessing pipelines."""

import logging
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder,
    OneHotEncoder, OrdinalEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_regression, f_classif, mutual_info_regression, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

from .exceptions import PreprocessingError, ScalingError, EncodingError, FeatureSelectionError, DataLeakageError

logger = logging.getLogger(__name__)


@dataclass
class FeatureEngineerConfig:
    """Configuration for feature engineering."""
    scaling_method: str = 'standard'  # 'standard', 'minmax', 'robust'
    encoding_method: str = 'onehot'   # 'onehot', 'label', 'ordinal'
    feature_selection: bool = False
    n_features_to_select: Optional[int] = None
    selection_method: str = 'f_regression'  # 'f_regression', 'f_classif', 'mutual_info'
    handle_outliers: bool = True
    outlier_method: str = 'iqr'
    outlier_threshold: float = 1.5


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip outliers using IQR method."""

    def __init__(self, method: str = 'iqr', threshold: float = 1.5):
        self.method = method
        self.threshold = threshold
        self.bounds_: Dict[str, Tuple[float, float]] = {}
        self.column_indices_: Dict[str, int] = {}

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        if isinstance(X, pd.DataFrame):
            numeric_columns = list(X.select_dtypes(include=[np.number]).columns)
            for index, col in enumerate(numeric_columns):
                self.column_indices_[col] = index
                values = X[col]
                if self.method == 'iqr':
                    Q1 = values.quantile(0.25)
                    Q3 = values.quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - self.threshold * IQR
                    upper = Q3 + self.threshold * IQR
                    self.bounds_[col] = (lower, upper)
            return self

        if self.method == 'iqr':
            array = np.asarray(X)
            for index in range(array.shape[1]):
                col = str(index)
                self.column_indices_[col] = index
                values = array[:, index]
                Q1 = np.nanquantile(values, 0.25)
                Q3 = np.nanquantile(values, 0.75)
                IQR = Q3 - Q1
                self.bounds_[col] = (Q1 - self.threshold * IQR, Q3 + self.threshold * IQR)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            result = X.copy()
            for col, (lower, upper) in self.bounds_.items():
                if col in result.columns:
                    result[col] = result[col].clip(lower, upper)
            return result

        result = np.asarray(X).copy()
        for col, (lower, upper) in self.bounds_.items():
            index = self.column_indices_.get(col)
            if index is not None and index < result.shape[1]:
                result[:, index] = np.clip(result[:, index], lower, upper)
        return result


class FeatureEngineer:
    """Handles feature transformation, scaling, encoding, and selection."""

    def __init__(self, config: Optional[FeatureEngineerConfig] = None):
        self.config = config or FeatureEngineerConfig()
        self.preprocessor_: Optional[ColumnTransformer] = None
        self.feature_selector_: Optional[SelectKBest] = None
        self.pca_: Optional[PCA] = None
        self.is_fitted_ = False
        self.feature_names_in_: Optional[List[str]] = None
        self.feature_names_out_: Optional[List[str]] = None

    def _get_scaler(self):
        """Get scaler based on config."""
        scalers = {
            'standard': StandardScaler(),
            'minmax': MinMaxScaler(),
            'robust': RobustScaler(),
        }
        if self.config.scaling_method not in scalers:
            raise ScalingError(f"Unknown scaling method: {self.config.scaling_method}")
        return scalers[self.config.scaling_method]

    def _get_encoder(self):
        """Get encoder based on config."""
        encoders = {
            'onehot': OneHotEncoder(sparse_output=False, handle_unknown='ignore'),
            'ordinal': OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
        }
        if self.config.encoding_method not in encoders:
            raise EncodingError(f"Unknown encoding method: {self.config.encoding_method}")
        return encoders[self.config.encoding_method]

    def _get_selector(self, task_type: str):
        """Get feature selector based on config and task type."""
        if task_type == 'regression':
            score_funcs = {
                'f_regression': f_regression,
                'mutual_info': mutual_info_regression,
            }
        else:
            score_funcs = {
                'f_classif': f_classif,
                'mutual_info': mutual_info_classif,
            }

        score_func = score_funcs.get(self.config.selection_method, f_regression)
        return SelectKBest(score_func=score_func, k=self.config.n_features_to_select)

    def build_preprocessor(
        self,
        X: pd.DataFrame,
        task_type: str = 'regression'
    ) -> ColumnTransformer:
        """Build preprocessing pipeline for numerical and categorical features."""
        numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

        transformers = []

        if numeric_features:
            numeric_steps = []
            numeric_steps.append(('imputer', SimpleImputer(strategy='median')))
            if self.config.handle_outliers:
                numeric_steps.append(('outlier_clipper', OutlierClipper(
                    method=self.config.outlier_method,
                    threshold=self.config.outlier_threshold
                )))
            numeric_steps.append(('scaler', self._get_scaler()))
            numeric_pipeline = Pipeline(numeric_steps)
            transformers.append(('numeric', numeric_pipeline, numeric_features))

        if categorical_features:
            categorical_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', self._get_encoder())
            ])
            transformers.append(('categorical', categorical_pipeline, categorical_features))

        if not transformers:
            raise PreprocessingError("No features to preprocess")

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='passthrough',
            verbose_feature_names_out=False
        )

        return preprocessor

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        task_type: str = 'regression'
    ) -> 'FeatureEngineer':
        """Fit the feature engineering pipeline."""
        self.feature_names_in_ = X.columns.tolist()

        # Build and fit preprocessor
        self.preprocessor_ = self.build_preprocessor(X, task_type)
        X_transformed = self.preprocessor_.fit_transform(X)

        # Get output feature names
        try:
            self.feature_names_out_ = self.preprocessor_.get_feature_names_out().tolist()
        except AttributeError:
            self.feature_names_out_ = [f'feature_{i}' for i in range(X_transformed.shape[1])]

        # Fit feature selector if enabled
        if self.config.feature_selection and y is not None:
            n_features = min(self.config.n_features_to_select or X_transformed.shape[1], X_transformed.shape[1])
            self.feature_selector_ = self._get_selector(task_type)
            self.feature_selector_.set_params(k=n_features)
            X_selected = self.feature_selector_.fit_transform(X_transformed, y)
            # Update feature names
            selected_indices = self.feature_selector_.get_support(indices=True)
            self.feature_names_out_ = [self.feature_names_out_[i] for i in selected_indices]

        self.is_fitted_ = True
        logger.info(f"FeatureEngineer fitted: {len(self.feature_names_in_)} -> {len(self.feature_names_out_)} features")
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform features using fitted pipeline."""
        if not self.is_fitted_:
            raise PreprocessingError("FeatureEngineer not fitted. Call fit() first.")

        if self.preprocessor_ is None:
            raise PreprocessingError("Preprocessor not initialized")

        X_transformed = self.preprocessor_.transform(X)

        if self.feature_selector_ is not None:
            X_transformed = self.feature_selector_.transform(X_transformed)

        return X_transformed

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        task_type: str = 'regression'
    ) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(X, y, task_type).transform(X)

    def fit_pca(
        self,
        X: pd.DataFrame,
        n_components: Optional[float] = None,
        variance_threshold: float = 0.95
    ) -> 'FeatureEngineer':
        """Fit PCA for dimensionality reduction."""
        if not self.is_fitted_:
            raise PreprocessingError("FeatureEngineer not fitted. Call fit() first.")

        X_transformed = self.transform(X)

        if n_components is None:
            # Use variance threshold to determine n_components
            pca_temp = PCA()
            pca_temp.fit(X_transformed)
            cumsum = np.cumsum(pca_temp.explained_variance_ratio_)
            n_components = np.argmax(cumsum >= variance_threshold) + 1
            logger.info(f"PCA: {n_components} components explain {variance_threshold*100:.1f}% variance")

        self.pca_ = PCA(n_components=n_components, random_state=42)
        self.pca_.fit(X_transformed)
        return self

    def transform_pca(self, X: pd.DataFrame) -> np.ndarray:
        """Transform using fitted PCA."""
        if self.pca_ is None:
            raise PreprocessingError("PCA not fitted. Call fit_pca() first.")
        X_transformed = self.transform(X)
        return self.pca_.transform(X_transformed)

    def get_feature_importance(self) -> Optional[pd.DataFrame]:
        """Get feature importance from selector if available."""
        if self.feature_selector_ is None:
            return None

        scores = self.feature_selector_.scores_
        if scores is None:
            return None

        # Get indices of selected features
        if hasattr(self.feature_selector_, 'get_support'):
            selected_indices = self.feature_selector_.get_support(indices=True)
            selected_scores = scores[selected_indices]
            features = [self.feature_names_out_[i] for i in selected_indices] if self.feature_names_out_ else \
                       [f'feature_{i}' for i in selected_indices]
        else:
            selected_scores = scores
            features = self.feature_names_out_ if self.feature_names_out_ else \
                       [f'feature_{i}' for i in range(len(scores))]

        return pd.DataFrame({
            'feature': features,
            'score': selected_scores
        }).sort_values('score', ascending=False)

    def get_pca_explained_variance(self) -> Optional[pd.DataFrame]:
        """Get PCA explained variance ratios."""
        if self.pca_ is None:
            return None

        return pd.DataFrame({
            'component': [f'PC{i+1}' for i in range(self.pca_.n_components_)],
            'explained_variance_ratio': self.pca_.explained_variance_ratio_,
            'cumulative_variance_ratio': np.cumsum(self.pca_.explained_variance_ratio_)
        })

    def save(self, path: str) -> None:
        """Save fitted feature engineer."""
        import joblib
        joblib.dump(self, path)
        logger.info(f"FeatureEngineer saved to {path}")

    @classmethod
    def load(cls, path: str) -> 'FeatureEngineer':
        """Load fitted feature engineer."""
        import joblib
        engineer = joblib.load(path)
        logger.info(f"FeatureEngineer loaded from {path}")
        return engineer