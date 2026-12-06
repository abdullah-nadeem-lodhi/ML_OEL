"""Unit tests for DataHandler class."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from src.data_handler import DataHandler, DatasetInfo
from src.exceptions import (
    DatasetError, EmptyDatasetError, MissingColumnError,
    InvalidDataTypeError, PreprocessingError
)


class TestDataHandler:
    """Tests for DataHandler class."""

    @pytest.fixture
    def data_handler(self, tmp_path):
        """Create DataHandler instance with temp directory."""
        return DataHandler(data_dir=str(tmp_path))

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame for testing."""
        return pd.DataFrame({
            'feature1': [1, 2, 3, 4, 5],
            'feature2': [2, 4, 6, 8, 10],
            'target': [0, 1, 0, 1, 0]
        })

    def test_validate_dataset_success(self, data_handler, sample_df):
        """Test successful dataset validation."""
        data_handler._validate_dataset(sample_df, 'test', 'target', 'classification')
        assert 'test' in data_handler._dataset_info
        info = data_handler._dataset_info['test']
        assert info.name == 'test'
        assert info.target_column == 'target'
        assert info.task_type == 'classification'
        assert info.n_samples == 5
        assert info.n_features == 2

    def test_validate_dataset_empty(self, data_handler):
        """Test validation fails on empty dataset."""
        empty_df = pd.DataFrame()
        with pytest.raises(EmptyDatasetError):
            data_handler._validate_dataset(empty_df, 'test', 'target', 'regression')

    def test_validate_dataset_missing_target(self, data_handler, sample_df):
        """Test validation fails when target column missing."""
        df_no_target = sample_df.drop(columns=['target'])
        with pytest.raises(MissingColumnError):
            data_handler._validate_dataset(df_no_target, 'test', 'target', 'regression')

    def test_validate_dataset_no_numeric(self, data_handler):
        """Test validation fails when no numeric columns."""
        df = pd.DataFrame({'A': ['a', 'b'], 'B': ['c', 'd']})
        with pytest.raises(InvalidDataTypeError):
            data_handler._validate_dataset(df, 'test', 'A', 'regression')

    def test_split_dataset_stratified(self, data_handler, sample_df):
        """Test stratified split for classification."""
        data_handler._datasets['test'] = sample_df
        data_handler._dataset_info['test'] = DatasetInfo(
            name='test', source='test', task_type='classification',
            target_column='target', feature_columns=['feature1', 'feature2'],
            n_samples=5, n_features=2, description='test'
        )

        X_train, X_test, y_train, y_test = data_handler.split_dataset(
            'test', 'target', test_size=0.4, stratify=True, random_state=42
        )

        assert len(X_train) + len(X_test) == 5
        assert len(y_train) + len(y_test) == 5
        # Check stratification roughly preserved
        assert set(y_train.unique()) == set(y_test.unique()) == {0, 1}

    def test_split_dataset_non_stratified(self, data_handler, sample_df):
        """Test non-stratified split for regression."""
        reg_df = sample_df.copy()
        reg_df['target'] = [1.0, 2.0, 3.0, 4.0, 5.0]
        data_handler._datasets['test'] = reg_df
        data_handler._dataset_info['test'] = DatasetInfo(
            name='test', source='test', task_type='regression',
            target_column='target', feature_columns=['feature1', 'feature2'],
            n_samples=5, n_features=2, description='test'
        )

        X_train, X_test, y_train, y_test = data_handler.split_dataset(
            'test', 'target', test_size=0.4, stratify=False, random_state=42
        )

        assert len(X_train) + len(X_test) == 5

    def test_split_dataset_not_loaded(self, data_handler):
        """Test split fails when dataset not loaded."""
        with pytest.raises(DatasetError):
            data_handler.split_dataset('nonexistent', 'target')

    def test_handle_missing_values_mean(self, data_handler, sample_dataframe_with_nans):
        """Test missing value handling with mean strategy."""
        df = sample_dataframe_with_nans.copy()
        result = data_handler.handle_missing_values(df, strategy='mean')

        assert result.isnull().sum().sum() == 0
        # Check mean imputation
        assert result['A'].iloc[2] == 3.0  # (1+2+4+5)/4 = 3
        assert result['B'].iloc[0] == 3.5  # (2+3+4+5)/4 = 3.5

    def test_handle_missing_values_median(self, data_handler, sample_dataframe_with_nans):
        """Test missing value handling with median strategy."""
        df = sample_dataframe_with_nans.copy()
        result = data_handler.handle_missing_values(df, strategy='median')

        assert result.isnull().sum().sum() == 0

    def test_handle_missing_values_drop(self, data_handler, sample_dataframe_with_nans):
        """Test missing value handling with drop strategy."""
        df = sample_dataframe_with_nans.copy()
        result = data_handler.handle_missing_values(df, strategy='drop')

        assert len(result) == 3  # Only rows without NaN in A or B
        assert result.isnull().sum().sum() == 0

    def test_handle_missing_values_invalid_strategy(self, data_handler, sample_dataframe_with_nans):
        """Test missing value handling with invalid strategy."""
        with pytest.raises(PreprocessingError):
            data_handler.handle_missing_values(sample_dataframe_with_nans, strategy='invalid')

    def test_remove_duplicates(self, data_handler, sample_dataframe_with_duplicates):
        """Test duplicate removal."""
        df = sample_dataframe_with_duplicates.copy()
        result = data_handler.remove_duplicates(df)

        assert len(result) == 4  # One duplicate removed

    def test_detect_outliers_iqr(self, data_handler):
        """Test outlier detection with IQR method."""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5, 100],  # 100 is outlier
            'B': [10, 20, 30, 40, 50, 60]
        })
        result = data_handler.detect_outliers(df, method='iqr', threshold=1.5)

        assert len(result) == 5  # One outlier removed

    def test_detect_outliers_zscore(self, data_handler):
        """Test outlier detection with Z-score method."""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5, 100],
            'B': [10, 20, 30, 40, 50, 60]
        })
        result = data_handler.detect_outliers(df, method='zscore', threshold=2.0)

        assert len(result) <= 5

    def test_detect_outliers_invalid_method(self, data_handler, sample_df):
        """Test outlier detection with invalid method."""
        with pytest.raises(PreprocessingError):
            data_handler.detect_outliers(sample_df, method='invalid')

    def test_get_features_target(self, data_handler, sample_df):
        """Test getting features and target."""
        data_handler._datasets['test'] = sample_df
        data_handler._dataset_info['test'] = DatasetInfo(
            name='test', source='test', task_type='classification',
            target_column='target', feature_columns=['feature1', 'feature2'],
            n_samples=5, n_features=2, description='test'
        )

        X, y = data_handler.get_features_target('test')

        assert list(X.columns) == ['feature1', 'feature2']
        assert y.name == 'target'
        assert len(X) == 5


class TestLoadDatasets:
    """Tests for dataset loading (integration-style)."""

    @pytest.fixture
    def data_handler(self, tmp_path):
        return DataHandler(data_dir=str(tmp_path))

    @patch('src.data_handler.fetch_ucirepo')
    def test_load_wine_quality_from_uci(self, mock_fetch, data_handler):
        """Test loading wine quality from UCI."""
        # Mock UCI response
        mock_data = MagicMock()
        mock_data.data.features = pd.DataFrame({
            'fixed acidity': [7.4, 7.8],
            'volatile acidity': [0.7, 0.88],
            'citric acid': [0.0, 0.0],
        })
        mock_data.data.targets = pd.DataFrame({'quality': [5, 5]})
        mock_fetch.return_value = mock_data

        df = data_handler.load_wine_quality()

        assert 'quality' in df.columns
        assert len(df) == 2
        assert 'wine_quality' in data_handler._datasets

    @patch('src.data_handler.fetch_ucirepo')
    def test_load_bundled_wine_quality_without_network(self, mock_fetch, data_handler):
        packaged = pd.DataFrame({
            'feature': [1.0, 2.0],
            'quality': [5, 6],
        })
        packaged.to_csv(data_handler.data_dir / 'winequality.csv', index=False)

        loaded = data_handler.load_wine_quality()

        pd.testing.assert_frame_equal(loaded, packaged)
        mock_fetch.assert_not_called()

    def test_load_breast_cancer(self, data_handler):
        """Test loading breast cancer dataset."""
        df = data_handler.load_breast_cancer()

        assert 'target' in df.columns
        assert len(df) > 0
        assert 'breast_cancer' in data_handler._datasets

    def test_load_iris(self, data_handler):
        """Test loading iris dataset."""
        df = data_handler.load_iris()

        assert 'target' in df.columns
        assert len(df) > 0
        assert 'iris' in data_handler._datasets

    def test_load_all_datasets(self, data_handler):
        """Test loading all datasets."""
        datasets = data_handler.load_all_datasets()

        assert 'wine_quality' in datasets
        assert 'breast_cancer' in datasets
        assert 'iris' in datasets