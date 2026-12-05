"""Pytest configuration and fixtures."""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil


@pytest.fixture
def sample_regression_data():
    """Generate synthetic regression data."""
    np.random.seed(42)
    n_samples = 100
    X = pd.DataFrame({
        'feature1': np.random.randn(n_samples),
        'feature2': np.random.randn(n_samples) * 2,
        'feature3': np.random.rand(n_samples) * 10,
    })
    y = 2 * X['feature1'] + 3 * X['feature2'] - 1.5 * X['feature3'] + np.random.randn(n_samples) * 0.5
    return X, y


@pytest.fixture
def sample_classification_data():
    """Generate synthetic classification data."""
    np.random.seed(42)
    n_samples = 200
    X = pd.DataFrame({
        'feature1': np.random.randn(n_samples),
        'feature2': np.random.randn(n_samples) * 2,
        'feature3': np.random.rand(n_samples) * 10,
    })
    # Create binary target
    y = (X['feature1'] + X['feature2'] * 0.5 - X['feature3'] * 0.1 + np.random.randn(n_samples) * 0.5 > 0).astype(int)
    return X, y


@pytest.fixture
def sample_clustering_data():
    """Generate synthetic clustering data."""
    np.random.seed(42)
    n_samples = 150
    # Three clusters
    cluster1 = np.random.randn(n_samples // 3, 2) + [2, 2]
    cluster2 = np.random.randn(n_samples // 3, 2) + [-2, -2]
    cluster3 = np.random.randn(n_samples // 3, 2) + [2, -2]
    X = np.vstack([cluster1, cluster2, cluster3])
    X = pd.DataFrame(X, columns=['feature1', 'feature2'])
    return X


@pytest.fixture
def sample_dataframe_with_nans():
    """DataFrame with missing values."""
    np.random.seed(42)
    df = pd.DataFrame({
        'A': [1, 2, np.nan, 4, 5],
        'B': [np.nan, 2, 3, 4, 5],
        'C': ['a', 'b', 'c', 'd', 'e']
    })
    return df


@pytest.fixture
def sample_dataframe_with_duplicates():
    """DataFrame with duplicate rows."""
    df = pd.DataFrame({
        'A': [1, 2, 2, 3, 4],
        'B': [5, 6, 6, 7, 8],
    })
    return df


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir)


@pytest.fixture
def trained_models_dir(temp_dir):
    """Directory for saving/loading models in tests."""
    models_dir = temp_dir / "models"
    models_dir.mkdir()
    return models_dir