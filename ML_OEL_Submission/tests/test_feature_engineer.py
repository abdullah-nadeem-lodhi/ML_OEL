"""Unit tests for FeatureEngineer class."""

import pytest
import numpy as np
import pandas as pd

from src.feature_engineer import FeatureEngineer, FeatureEngineerConfig, OutlierClipper
from src.exceptions import PreprocessingError, ScalingError, EncodingError


class TestFeatureEngineer:
    """Tests for FeatureEngineer class."""

    @pytest.fixture
    def sample_numeric_df(self):
        """Create sample numeric DataFrame."""
        np.random.seed(42)
        return pd.DataFrame({
            'feature1': np.random.randn(100),
            'feature2': np.random.randn(100) * 2,
            'feature3': np.random.rand(100) * 10,
        })

    @pytest.fixture
    def sample_mixed_df(self):
        """Create sample DataFrame with numeric and categorical features."""
        np.random.seed(42)
        return pd.DataFrame({
            'num1': np.random.randn(100),
            'num2': np.random.rand(100) * 10,
            'cat1': np.random.choice(['A', 'B', 'C'], 100),
            'cat2': np.random.choice(['X', 'Y'], 100),
        })

    @pytest.fixture
    def regression_target(self):
        """Create regression target."""
        np.random.seed(42)
        return pd.Series(np.random.randn(100))

    @pytest.fixture
    def classification_target(self):
        """Create classification target."""
        np.random.seed(42)
        return pd.Series(np.random.choice([0, 1], 100))

    def test_init_default_config(self):
        """Test initialization with default config."""
        fe = FeatureEngineer()
        assert fe.config.scaling_method == 'standard'
        assert fe.config.encoding_method == 'onehot'
        assert fe.config.feature_selection is False
        assert not fe.is_fitted_

    def test_init_custom_config(self):
        """Test initialization with custom config."""
        config = FeatureEngineerConfig(
            scaling_method='minmax',
            encoding_method='ordinal',
            feature_selection=True,
            n_features_to_select=5
        )
        fe = FeatureEngineer(config)
        assert fe.config.scaling_method == 'minmax'
        assert fe.config.encoding_method == 'ordinal'
        assert fe.config.feature_selection is True
        assert fe.config.n_features_to_select == 5

    def test_get_scaler_valid(self):
        """Test getting valid scalers."""
        fe = FeatureEngineer(FeatureEngineerConfig(scaling_method='standard'))
        scaler = fe._get_scaler()
        assert scaler is not None

        fe.config.scaling_method = 'minmax'
        scaler = fe._get_scaler()
        assert scaler is not None

        fe.config.scaling_method = 'robust'
        scaler = fe._get_scaler()
        assert scaler is not None

    def test_get_scaler_invalid(self):
        """Test getting invalid scaler raises error."""
        fe = FeatureEngineer(FeatureEngineerConfig(scaling_method='invalid'))
        with pytest.raises(ScalingError):
            fe._get_scaler()

    def test_get_encoder_valid(self):
        """Test getting valid encoders."""
        fe = FeatureEngineer(FeatureEngineerConfig(encoding_method='onehot'))
        encoder = fe._get_encoder()
        assert encoder is not None

        fe.config.encoding_method = 'ordinal'
        encoder = fe._get_encoder()
        assert encoder is not None

    def test_get_encoder_invalid(self):
        """Test getting invalid encoder raises error."""
        fe = FeatureEngineer(FeatureEngineerConfig(encoding_method='invalid'))
        with pytest.raises(EncodingError):
            fe._get_encoder()

    def test_fit_transform_numeric_only(self, sample_numeric_df, regression_target):
        """Test fit_transform with numeric features only."""
        fe = FeatureEngineer(FeatureEngineerConfig(scaling_method='standard'))
        X_transformed = fe.fit_transform(sample_numeric_df, regression_target, 'regression')

        assert fe.is_fitted_
        assert X_transformed.shape[0] == sample_numeric_df.shape[0]
        assert X_transformed.shape[1] == sample_numeric_df.shape[1]
        # Check scaling (mean ~0, std ~1)
        assert np.abs(X_transformed.mean()) < 0.1
        assert np.abs(X_transformed.std() - 1.0) < 0.1

    def test_fit_transform_with_target(self, sample_numeric_df, regression_target):
        """Test fit_transform with target for feature selection."""
        config = FeatureEngineerConfig(
            scaling_method='standard',
            feature_selection=True,
            n_features_to_select=2
        )
        fe = FeatureEngineer(config)
        X_transformed = fe.fit_transform(sample_numeric_df, regression_target, 'regression')

        assert X_transformed.shape[1] == 2
        assert fe.feature_selector_ is not None

    def test_fit_transform_mixed_features(self, sample_mixed_df, regression_target):
        """Test fit_transform with mixed numeric and categorical features."""
        fe = FeatureEngineer(FeatureEngineerConfig(scaling_method='standard', encoding_method='onehot'))
        X_transformed = fe.fit_transform(sample_mixed_df, regression_target, 'regression')

        assert fe.is_fitted_
        assert X_transformed.shape[0] == sample_mixed_df.shape[0]
        # Should have 2 numeric + 3 (cat1) + 1 (cat2) = 6 features after onehot
        assert X_transformed.shape[1] >= sample_mixed_df.shape[1]

    def test_transform_before_fit(self, sample_numeric_df):
        """Test transform before fit raises error."""
        fe = FeatureEngineer()
        with pytest.raises(PreprocessingError):
            fe.transform(sample_numeric_df)

    def test_fit_transform_separate(self, sample_numeric_df, regression_target):
        """Test separate fit and transform calls."""
        fe = FeatureEngineer()
        fe.fit(sample_numeric_df, regression_target, 'regression')
        X_transformed = fe.transform(sample_numeric_df)

        assert fe.is_fitted_
        assert X_transformed.shape == sample_numeric_df.shape

    def test_fit_pca(self, sample_numeric_df, regression_target):
        """Test PCA fitting."""
        fe = FeatureEngineer()
        fe.fit(sample_numeric_df, regression_target, 'regression')
        fe.fit_pca(sample_numeric_df, variance_threshold=0.95)

        assert fe.pca_ is not None
        assert fe.pca_.n_components_ > 0

    def test_transform_pca(self, sample_numeric_df, regression_target):
        """Test PCA transformation."""
        fe = FeatureEngineer()
        fe.fit(sample_numeric_df, regression_target, 'regression')
        fe.fit_pca(sample_numeric_df, n_components=2)

        X_pca = fe.transform_pca(sample_numeric_df)
        assert X_pca.shape[1] == 2

    def test_transform_pca_before_fit(self, sample_numeric_df):
        """Test PCA transform before fit raises error."""
        fe = FeatureEngineer()
        with pytest.raises(PreprocessingError):
            fe.transform_pca(sample_numeric_df)

    def test_get_feature_importance(self, sample_numeric_df, regression_target):
        """Test getting feature importance."""
        config = FeatureEngineerConfig(feature_selection=True, n_features_to_select=2)
        fe = FeatureEngineer(config)
        fe.fit_transform(sample_numeric_df, regression_target, 'regression')

        importance = fe.get_feature_importance()
        assert importance is not None
        assert len(importance) == 2
        assert 'feature' in importance.columns
        assert 'score' in importance.columns

    def test_get_feature_importance_none(self, sample_numeric_df, regression_target):
        """Test feature importance when selector not used."""
        fe = FeatureEngineer()
        fe.fit_transform(sample_numeric_df, regression_target, 'regression')

        importance = fe.get_feature_importance()
        assert importance is None

    def test_get_pca_explained_variance(self, sample_numeric_df, regression_target):
        """Test getting PCA explained variance."""
        fe = FeatureEngineer()
        fe.fit(sample_numeric_df, regression_target, 'regression')
        fe.fit_pca(sample_numeric_df, n_components=2)

        var_df = fe.get_pca_explained_variance()
        assert var_df is not None
        assert len(var_df) == 2
        assert 'component' in var_df.columns
        assert 'explained_variance_ratio' in var_df.columns
        assert 'cumulative_variance_ratio' in var_df.columns

    def test_save_load(self, sample_numeric_df, regression_target, tmp_path):
        """Test saving and loading feature engineer."""
        fe = FeatureEngineer()
        fe.fit(sample_numeric_df, regression_target, 'regression')

        path = tmp_path / "feature_engineer.joblib"
        fe.save(str(path))

        loaded_fe = FeatureEngineer.load(str(path))
        assert loaded_fe.is_fitted_
        assert loaded_fe.feature_names_in_ == fe.feature_names_in_
        assert loaded_fe.feature_names_out_ == fe.feature_names_out_

    def test_outlier_clipper(self):
        """Test OutlierClipper transformer."""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5, 100],
            'B': [10, 20, 30, 40, 50, 60]
        })

        clipper = OutlierClipper(method='iqr', threshold=1.5)
        clipper.fit(df)
        result = clipper.transform(df)

        # 100 should be clipped
        assert result['A'].max() < 100
        assert result['A'].max() <= 4 + 1.5 * (4 - 1)  # Q3 + 1.5*IQR

    def test_build_preprocessor_no_features(self):
        """Test building preprocessor with no valid features."""
        fe = FeatureEngineer()
        df = pd.DataFrame({'A': ['a', 'b'], 'B': ['c', 'd']})  # All categorical but no encoder for this test

        # This should still work with onehot encoding
        preprocessor = fe.build_preprocessor(df, 'regression')
        assert preprocessor is not None


class TestFeatureEngineerClassification:
    """Tests for FeatureEngineer with classification tasks."""

    @pytest.fixture
    def sample_df(self):
        np.random.seed(42)
        return pd.DataFrame({
            'num1': np.random.randn(100),
            'num2': np.random.rand(100) * 10,
            'cat': np.random.choice(['A', 'B', 'C'], 100),
        })

    @pytest.fixture
    def target(self):
        np.random.seed(42)
        return pd.Series(np.random.choice([0, 1], 100))

    def test_classification_feature_selection(self, sample_df, target):
        """Test feature selection for classification."""
        config = FeatureEngineerConfig(
            feature_selection=True,
            n_features_to_select=2,
            selection_method='f_classif'
        )
        fe = FeatureEngineer(config)
        X_transformed = fe.fit_transform(sample_df, target, 'classification')

        assert X_transformed.shape[1] == 2
        assert fe.feature_selector_ is not None

    def test_mutual_info_selection(self, sample_df, target):
        """Test mutual info feature selection."""
        config = FeatureEngineerConfig(
            feature_selection=True,
            n_features_to_select=2,
            selection_method='mutual_info'
        )
        fe = FeatureEngineer(config)
        X_transformed = fe.fit_transform(sample_df, target, 'classification')

        assert X_transformed.shape[1] == 2