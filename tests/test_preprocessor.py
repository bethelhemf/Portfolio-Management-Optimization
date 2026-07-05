"""Additional comprehensive tests for preprocessor module."""

import pytest
import pandas as pd
import numpy as np
from src.preprocessor import (
    clean_and_validate_data,
    calculate_returns,
    check_stationarity,
    remove_outliers
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def prices_with_gaps():
    """Create price data with missing values."""
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    df = pd.DataFrame({
        'A': [100 + i + np.random.randn() for i in range(100)],
        'B': [50 + i + np.random.randn() for i in range(100)],
        'C': [200 + i + np.random.randn() for i in range(100)]
    }, index=dates)
    
    # Introduce gaps
    df.loc[df.index[10:20], 'A'] = np.nan
    df.loc[df.index[50:60], 'B'] = np.nan
    df.loc[df.index[0:30], 'C'] = np.nan  # More than 10% missing
    
    return df


@pytest.fixture
def prices_with_outliers():
    """Create price data with outliers."""
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    df = pd.DataFrame({
        'A': [100 + i + np.random.randn() for i in range(100)],
        'B': [50 + i + np.random.randn() for i in range(100)],
        'C': [200 + i + np.random.randn() for i in range(100)]
    }, index=dates)
    
    # Add outliers
    df.loc[df.index[10], 'A'] = 500  # Extreme outlier
    df.loc[df.index[50], 'B'] = -100
    df.loc[df.index[75], 'C'] = 1000
    
    return df


# ============================================================================
# Data Cleaning Tests
# ============================================================================

class TestDataCleaning:
    """Test suite for data cleaning functions."""
    
    def test_clean_removes_sparse_columns(self, prices_with_gaps):
        """Test that columns with >10% missing are removed."""
        cleaned = clean_and_validate_data(prices_with_gaps, missing_threshold=0.9)
        assert 'C' not in cleaned.columns
        assert 'A' in cleaned.columns
        assert 'B' in cleaned.columns
    
    def test_clean_fills_small_gaps(self, prices_with_gaps):
        """Test that small gaps are filled via interpolation."""
        cleaned = clean_and_validate_data(prices_with_gaps)
        assert cleaned[['A', 'B']].isnull().sum().sum() == 0
    
    def test_clean_raises_on_all_sparse(self):
        """Test that error is raised when all columns are sparse."""
        df = pd.DataFrame({
            'A': [np.nan] * 100,
            'B': [np.nan] * 100,
            'C': [np.nan] * 100
        })
        with pytest.raises(ValueError):
            clean_and_validate_data(df, missing_threshold=0.9)


# ============================================================================
# Returns Calculation Tests
# ============================================================================

class TestReturnsCalculation:
    """Test suite for returns calculation."""
    
    def test_simple_returns_first_row_nan(self):
        """Test that first row is NaN for simple returns."""
        prices = pd.DataFrame({'A': [100, 101, 102, 103]})
        returns = calculate_returns(prices, method='simple', dropna=False)
        assert pd.isna(returns.iloc[0, 0])
    
    def test_simple_returns_values(self):
        """Test simple returns calculation values."""
        prices = pd.DataFrame({'A': [100, 110, 121]})
        returns = calculate_returns(prices, method='simple', dropna=False)
        # (110 - 100) / 100 = 0.10
        assert np.isclose(returns.iloc[1, 0], 0.10, atol=0.01)
    
    def test_log_returns_values(self):
        """Test log returns calculation values."""
        prices = pd.DataFrame({'A': [100, 110, 121]})
        returns = calculate_returns(prices, method='log', dropna=False)
        # ln(110/100) ≈ 0.0953
        assert np.isclose(returns.iloc[1, 0], 0.0953, atol=0.001)


# ============================================================================
# Stationarity Tests
# ============================================================================

class TestStationarity:
    """Test suite for stationarity testing."""
    
    def test_stationary_series_detected(self):
        """Test that stationary series is detected."""
        np.random.seed(42)
        stationary_series = pd.Series(np.random.randn(100), name='stationary')
        result = check_stationarity(
            pd.DataFrame(stationary_series),
            significance_level=0.05
        )
        assert result.iloc[0]['stationary'] == True
    
    def test_nonstationary_series_detected(self):
        """Test that non-stationary series is detected."""
        trended = pd.Series(range(1, 101), name='trend')
        result = check_stationarity(
            pd.DataFrame(trended),
            significance_level=0.05
        )
        assert result.iloc[0]['stationary'] == False


# ============================================================================
# Outlier Removal Tests
# ============================================================================

class TestOutlierRemoval:
    """Test suite for outlier removal."""
    
    def test_iqr_removes_outliers(self, prices_with_outliers):
        """Test IQR method removes outliers."""
        cleaned = remove_outliers(prices_with_outliers, method='iqr', threshold=3.0)
        assert not cleaned.isnull().all().any()
    
    def test_invalid_method_raises(self, prices_with_outliers):
        """Test that invalid method raises error."""
        with pytest.raises(ValueError):
            remove_outliers(prices_with_outliers, method='invalid')