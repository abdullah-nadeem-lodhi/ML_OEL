"""Data acquisition, validation, and preprocessing utilities."""

import os
import logging
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo

from .exceptions import (
    DatasetError, DatasetNotFoundError, InvalidFileFormatError,
    MissingColumnError, InvalidDataTypeError, InvalidTargetError,
    EmptyDatasetError, PreprocessingError
)

logger = logging.getLogger(__name__)


@dataclass
class DatasetInfo:
    """Container for dataset metadata."""
    name: str
    source: str
    task_type: str  # 'regression', 'classification', 'clustering'
    target_column: Optional[str]
    feature_columns: List[str]
    n_samples: int
    n_features: int
    description: str


class DataHandler:
    """Handles dataset acquisition, validation, and splitting."""

    RANDOM_STATE = 42
    TEST_SIZE = 0.2

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._datasets: Dict[str, pd.DataFrame] = {}
        self._dataset_info: Dict[str, DatasetInfo] = {}

    def load_wine_quality(self) -> pd.DataFrame:
        """Load Wine Quality dataset from UCI repository."""
        try:
            # Try to fetch from UCI first
            wine_quality = fetch_ucirepo(id=186)
            df = pd.DataFrame(wine_quality.data.features)
            df['quality'] = wine_quality.data.targets
        except Exception as e:
            logger.warning(f"UCI fetch failed, using local/sklearn fallback: {e}")
            # Fallback: try sklearn wine dataset (different dataset)
            # We'll create a local copy from known source
            df = self._load_wine_quality_local()

        self._validate_dataset(df, 'wine_quality', 'quality', 'regression')
        self._datasets['wine_quality'] = df
        return df

    def _load_wine_quality_local(self) -> pd.DataFrame:
        """Load wine quality from local CSV or create from known source."""
        local_path = self.data_dir / "winequality-red.csv"
        if local_path.exists():
            return pd.read_csv(local_path, sep=';')

        # Download from UCI archive
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
        try:
            df = pd.read_csv(url, sep=';')
            df.to_csv(local_path, sep=';', index=False)
            return df
        except Exception as e:
            raise DatasetError(f"Failed to load Wine Quality dataset: {e}")

    def load_breast_cancer(self) -> pd.DataFrame:
        """Load Breast Cancer Wisconsin dataset."""
        try:
            data = load_breast_cancer(as_frame=True)
            df = data.frame
            df.columns = [col.replace(' ', '_').replace('(', '').replace(')', '').lower()
                         for col in df.columns]
        except Exception as e:
            raise DatasetError(f"Failed to load Breast Cancer dataset: {e}")

        self._validate_dataset(df, 'breast_cancer', 'target', 'classification')
        self._datasets['breast_cancer'] = df
        return df

    def load_iris(self) -> pd.DataFrame:
        """Load Iris dataset."""
        try:
            data = load_iris(as_frame=True)
            df = data.frame
            df.columns = [col.replace(' (cm)', '').replace(' ', '_').lower()
                         for col in df.columns]
        except Exception as e:
            raise DatasetError(f"Failed to load Iris dataset: {e}")

        self._validate_dataset(df, 'iris', 'target', 'clustering')
        self._datasets['iris'] = df
        return df

    def load_all_datasets(self) -> Dict[str, pd.DataFrame]:
        """Load all three required datasets."""
        self.load_wine_quality()
        self.load_breast_cancer()
        self.load_iris()
        return self._datasets

    def _validate_dataset(
        self,
        df: pd.DataFrame,
        name: str,
        target_col: str,
        task_type: str
    ) -> None:
        """Validate dataset structure and content."""
        if df.empty:
            raise EmptyDatasetError(f"Dataset '{name}' is empty")

        if target_col not in df.columns:
            raise MissingColumnError(f"Target column '{target_col}' not found in '{name}'")

        # Check for missing values
        missing = df.isnull().sum().sum()
        if missing > 0:
            logger.warning(f"Dataset '{name}' has {missing} missing values")

        # Check for duplicates
        duplicates = df.duplicated().sum()
        if duplicates > 0:
            logger.warning(f"Dataset '{name}' has {duplicates} duplicate rows")

        # Validate data types
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            raise InvalidDataTypeError(f"Dataset '{name}' has no numeric columns")

        # Store dataset info
        feature_cols = [c for c in df.columns if c != target_col]
        self._dataset_info[name] = DatasetInfo(
            name=name,
            source="UCI/sklearn",
            task_type=task_type,
            target_column=target_col,
            feature_columns=feature_cols,
            n_samples=len(df),
            n_features=len(feature_cols),
            description=f"{name} dataset with {len(df)} samples and {len(feature_cols)} features"
        )

    def get_dataset_info(self, name: str) -> DatasetInfo:
        """Get dataset metadata."""
        if name not in self._dataset_info:
            raise DatasetError(f"Dataset '{name}' not loaded")
        return self._dataset_info[name]

    def split_dataset(
        self,
        name: str,
        target_col: str,
        test_size: float = None,
        stratify: bool = True,
        random_state: int = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Split dataset into train/test sets."""
        if name not in self._datasets:
            raise DatasetError(f"Dataset '{name}' not loaded")

        df = self._datasets[name]
        test_size = test_size or self.TEST_SIZE
        random_state = random_state or self.RANDOM_STATE

        X = df.drop(columns=[target_col])
        y = df[target_col]

        if stratify and self._dataset_info[name].task_type == 'classification':
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )

        logger.info(f"Split {name}: train={len(X_train)}, test={len(X_test)}")
        return X_train, X_test, y_train, y_test

    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'mean') -> pd.DataFrame:
        """Handle missing values in dataset."""
        if df.isnull().sum().sum() == 0:
            return df

        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if strategy == 'mean':
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
        elif strategy == 'median':
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        elif strategy == 'drop':
            df = df.dropna()
        else:
            raise PreprocessingError(f"Unknown missing value strategy: {strategy}")

        return df

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate rows."""
        initial_len = len(df)
        df = df.drop_duplicates()
        removed = initial_len - len(df)
        if removed > 0:
            logger.info(f"Removed {removed} duplicate rows")
        return df

    def detect_outliers(
        self,
        df: pd.DataFrame,
        method: str = 'iqr',
        threshold: float = 1.5
    ) -> pd.DataFrame:
        """Detect outliers using IQR or Z-score method."""
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_mask = pd.Series(False, index=df.index)

        for col in numeric_cols:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                col_mask = (df[col] < Q1 - threshold * IQR) | (df[col] > Q3 + threshold * IQR)
            elif method == 'zscore':
                from scipy import stats
                z_scores = np.abs(stats.zscore(df[col].dropna()))
                col_mask = z_scores > threshold
            else:
                raise PreprocessingError(f"Unknown outlier detection method: {method}")
            outlier_mask |= col_mask

        return df[~outlier_mask]

    def get_features_target(self, name: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Get features and target for a loaded dataset."""
        if name not in self._datasets:
            raise DatasetError(f"Dataset '{name}' not loaded")

        info = self._dataset_info[name]
        df = self._datasets[name]
        X = df[info.feature_columns]
        y = df[info.target_column]
        return X, y