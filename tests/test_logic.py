"""Comprehensive test suite for portfolio optimization modules."""

import pytest
import pandas as pd
import numpy as np
from src.data_loader import fetch_portfolio_data, validate_tickers, validate_date_range
from src.preprocessor import clean_and_validate_data, calculate_returns, check_stationarity
from src.forecaster import get_arima_forecast, validate_arima_order
from src.risk_metrics import (
    calculate_sharpe_ratio,
    calculate_value_at_risk,
    calculate_maximum_drawdown,
    calculate_volatility,
    calculate_conditional_var
)


# ============================================================================
# Test Fixtures
# ============================================================================

@pytest.fixture
def sample_prices():
    """Create sample price data for testing."""
    dates = pd.date_range('2020-01-01', periods=252, freq='D')
    prices = pd.DataFrame({
        'AAPL': np.random.randn(252).cumsum() + 100,
        'MSFT': np.random.randn(252).cumsum() + 200,
        'GOOGL': np.random.randn(252).cumsum() + 1500
    }, index=dates)
    return prices


@pytest.fixture
def sample_returns():
    """Create sample returns data for testing."""
    dates = pd.date_range('2020-01-01', periods=252, freq='D')
    returns = pd.DataFrame(
        np.random.randn(252, 3) * 0.02,
        columns=['AAPL', 'MSFT', 'GOOGL'],
        index=dates
    )
    return returns


@pytest.fixture
def sample_series():
    """Create sample time series for forecasting tests."""
    dates = pd.date_range('2020-01-01', periods=100, freq='D')
    series = pd.Series(
        np.random.randn(100).cumsum() + 100,
        index=dates,
        name='AAPL'
    )
    return series


# ============================================================================
# Data Loader Tests
# ============================================================================

class TestDataLoader:
    """Test suite for data_loader module."""
    
    def test_validate_tickers_string_input(self):
        """Test ticker validation with string input."""
        result = validate_tickers('aapl')
        assert result == ['AAPL']
    
    def test_validate_tickers_list_input(self):
        """Test ticker validation with list input."""
        result = validate_tickers(['aapl', 'msft'])
        assert result == ['AAPL', 'MSFT']
    
    def test_validate_tickers_empty(self):
        """Test ticker validation with empty input."""
        with pytest.raises(ValueError):
            validate_tickers([])
    
    def test_validate_tickers_invalid_type(self):
        """Test ticker validation with invalid type."""
        with pytest.raises(ValueError):
            validate_tickers([123, 456])
    
    def test_validate_date_range_valid(self):
        """Test date range validation with valid dates."""
        start, end = validate_date_range('2020-01-01', '2021-01-01')
        assert start == '2020-01-01'
        assert pd.Timestamp(end) >= pd.Timestamp('2021-01-01')
    
    def test_validate_date_range_invalid_order(self):
        """Test date range validation with invalid order."""
        with pytest.raises(ValueError):
            validate_date_range('2021-01-01', '2020-01-01')
    
    def test_validate_date_range_invalid_format(self):
        """Test date range validation with invalid format."""
        with pytest.raises(Exception):
            validate_date_range('invalid', 'dates')


# ============================================================================
# Preprocessor Tests
# ============================================================================

class TestPreprocessor:
    """Test suite for preprocessor module."""
    
    def test_clean_and_validate_data_valid(self, sample_prices):
        """Test data cleaning with valid input."""
        cleaned = clean_and_validate_data(sample_prices)
        assert not cleaned.isnull().any().any()
        assert len(cleaned) > 0
    
    def test_clean_and_validate_data_empty(self):
        """Test data cleaning with empty DataFrame."""
        with pytest.raises(ValueError):
            clean_and_validate_data(pd.DataFrame())
    
    def test_clean_and_validate_data_non_dataframe(self):
        """Test data cleaning with non-DataFrame input."""
        with pytest.raises(TypeError):
            clean_and_validate_data([1, 2, 3])
    
    def test_clean_and_validate_data_with_nan(self):
        """Test data cleaning with missing values."""
        df = pd.DataFrame({
            'A': [1, 2, np.nan, 4, 5] * 50,
            'B': [np.nan] * 250,
            'C': [1, 2, 3, 4, 5] * 50
        })
        # Column B should be dropped (>10% missing)
        cleaned = clean_and_validate_data(df, missing_threshold=0.9)
        assert 'B' not in cleaned.columns
    
    def test_calculate_returns_simple(self, sample_prices):
        """Test simple return calculation."""
        returns = calculate_returns(sample_prices, method='simple')
        assert isinstance(returns, pd.DataFrame)
        assert len(returns) == len(sample_prices) - 1
    
    def test_calculate_returns_log(self, sample_prices):
        """Test log return calculation."""
        returns = calculate_returns(sample_prices, method='log')
        assert isinstance(returns, pd.DataFrame)
        assert len(returns) == len(sample_prices) - 1
    
    def test_calculate_returns_invalid_method(self, sample_prices):
        """Test returns with invalid method."""
        with pytest.raises(ValueError):
            calculate_returns(sample_prices, method='invalid')
    
    def test_calculate_returns_empty_dataframe(self):
        """Test returns calculation with empty DataFrame."""
        with pytest.raises(ValueError):
            calculate_returns(pd.DataFrame())
    
    def test_check_stationarity_valid(self, sample_prices):
        """Test stationarity check with valid input."""
        stationarity = check_stationarity(sample_prices)
        assert isinstance(stationarity, pd.DataFrame)
        assert 'stationary' in stationarity.columns
    
    def test_check_stationarity_empty(self):
        """Test stationarity check with empty DataFrame."""
        with pytest.raises(ValueError):
            check_stationarity(pd.DataFrame())
    
    def test_check_stationarity_insufficient_data(self):
        """Test stationarity check with insufficient data."""
        small_df = pd.DataFrame({'A': [1, 2, 3]})
        with pytest.raises(ValueError):
            check_stationarity(small_df)


# ============================================================================
# Forecaster Tests
# ============================================================================

class TestForecaster:
    """Test suite for forecaster module."""
    
    def test_validate_arima_order_valid(self):
        """Test ARIMA order validation with valid input."""
        result = validate_arima_order((5, 1, 0))
        assert result == (5, 1, 0)
    
    def test_validate_arima_order_invalid_type(self):
        """Test ARIMA order validation with invalid type."""
        with pytest.raises(ValueError):
            validate_arima_order([5, 1, 0])
    
    def test_validate_arima_order_invalid_length(self):
        """Test ARIMA order validation with wrong length."""
        with pytest.raises(ValueError):
            validate_arima_order((5, 1))
    
    def test_validate_arima_order_negative(self):
        """Test ARIMA order validation with negative values."""
        with pytest.raises(ValueError):
            validate_arima_order((5, -1, 0))
    
    def test_get_arima_forecast_valid(self, sample_series):
        """Test ARIMA forecasting with valid input."""
        forecast, aic = get_arima_forecast(sample_series, order=(2, 1, 0), steps=10)
        assert len(forecast) == 10
        assert not np.isnan(forecast).all()
    
    def test_get_arima_forecast_empty_series(self):
        """Test ARIMA forecasting with empty series."""
        with pytest.raises(ValueError):
            get_arima_forecast(pd.Series([]))
    
    def test_get_arima_forecast_non_series(self):
        """Test ARIMA forecasting with non-Series input."""
        with pytest.raises(TypeError):
            get_arima_forecast([1, 2, 3, 4, 5])
    
    def test_get_arima_forecast_fallback(self, sample_series):
        """Test ARIMA forecasting fallback with invalid order."""
        # This should trigger fallback to mean
        forecast, aic = get_arima_forecast(
            sample_series,
            order=(10, 2, 10),  # High order for fallback
            steps=5
        )
        assert len(forecast) == 5


# ============================================================================
# Risk Metrics Tests
# ============================================================================

class TestRiskMetrics:
    """Test suite for risk_metrics module."""
    
    def test_calculate_sharpe_ratio_valid(self, sample_returns):
        """Test Sharpe ratio calculation with valid input."""
        sharpe = calculate_sharpe_ratio(sample_returns)
        assert isinstance(sharpe, pd.Series)
        assert len(sharpe) == 3
    
    def test_calculate_sharpe_ratio_empty(self):
        """Test Sharpe ratio with empty DataFrame."""
        with pytest.raises(ValueError):
            calculate_sharpe_ratio(pd.DataFrame())
    
    def test_calculate_sharpe_ratio_with_risk_free_rate(self, sample_returns):
        """Test Sharpe ratio with custom risk-free rate."""
        sharpe_0 = calculate_sharpe_ratio(sample_returns, risk_free_rate=0.0)
        sharpe_2 = calculate_sharpe_ratio(sample_returns, risk_free_rate=0.02)
        assert (sharpe_0 > sharpe_2).all()  # Higher risk-free rate reduces Sharpe
    
    def test_calculate_value_at_risk_valid(self, sample_returns):
        """Test VaR calculation with valid input."""
        var = calculate_value_at_risk(sample_returns)
        assert isinstance(var, pd.Series)
        assert (var < 0).all()  # VaR should be negative
    
    def test_calculate_value_at_risk_empty(self):
        """Test VaR with empty DataFrame."""
        with pytest.raises(ValueError):
            calculate_value_at_risk(pd.DataFrame())
    
    def test_calculate_value_at_risk_invalid_confidence(self, sample_returns):
        """Test VaR with invalid confidence level."""
        with pytest.raises(ValueError):
            calculate_value_at_risk(sample_returns, confidence_level=1.5)
    
    def test_calculate_conditional_var_valid(self, sample_returns):
        """Test CVaR calculation with valid input."""
        cvar = calculate_conditional_var(sample_returns)
        assert isinstance(cvar, pd.Series)
        assert (cvar < 0).all()  # CVaR should be negative
    
    def test_calculate_maximum_drawdown_valid(self, sample_prices):
        """Test maximum drawdown calculation with valid input."""
        mdd = calculate_maximum_drawdown(sample_prices)
        assert isinstance(mdd, pd.Series)
        assert (mdd <= 0).all()  # Drawdown should be non-positive
    
    def test_calculate_maximum_drawdown_empty(self):
        """Test maximum drawdown with empty DataFrame."""
        with pytest.raises(ValueError):
            calculate_maximum_drawdown(pd.DataFrame())
    
    def test_calculate_volatility_valid(self, sample_returns):
        """Test volatility calculation with valid input."""
        vol = calculate_volatility(sample_returns)
        assert isinstance(vol, pd.Series)
        assert (vol >= 0).all()  # Volatility should be non-negative
    
    def test_calculate_volatility_empty(self):
        """Test volatility with empty DataFrame."""
        with pytest.raises(ValueError):
            calculate_volatility(pd.DataFrame())


# ============================================================================
# Integration Tests
# ============================================================================

class TestIntegration:
    """Integration tests combining multiple modules."""
    
    def test_full_pipeline(self, sample_prices):
        """Test complete preprocessing pipeline."""
        # Clean data
        cleaned = clean_and_validate_data(sample_prices)
        assert not cleaned.isnull().any().any()
        
        # Calculate returns
        returns = calculate_returns(cleaned)
        assert len(returns) == len(cleaned) - 1
        
        # Check stationarity
        stationarity = check_stationarity(returns)
        assert len(stationarity) > 0
    
    def test_forecast_pipeline(self, sample_prices):
        """Test forecasting pipeline."""
        # Prepare data
        returns = calculate_returns(sample_prices, method='log')
        
        # Forecast each asset
        for col in returns.columns:
            forecast, aic = get_arima_forecast(
                returns[col],
                order=(2, 1, 0),
                steps=30
            )
            assert len(forecast) == 30
    
    def test_risk_analysis_pipeline(self, sample_prices):
        """Test risk analysis pipeline."""
        # Prepare data
        returns = calculate_returns(sample_prices)
        
        # Calculate risk metrics
        sharpe = calculate_sharpe_ratio(returns)
        var = calculate_value_at_risk(returns)
        mdd = calculate_maximum_drawdown(sample_prices)
        
        assert len(sharpe) == len(sample_prices.columns)
        assert len(var) == len(sample_prices.columns)
        assert len(mdd) == len(sample_prices.columns)