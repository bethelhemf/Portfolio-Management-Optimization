# src/risk_metrics.py
"""Risk metrics calculation module with comprehensive error handling."""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_sharpe_ratio(
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252
) -> pd.Series:
    """
    Calculate Sharpe Ratio for each asset.
    
    Args:
        returns: DataFrame of daily returns
        risk_free_rate: Annual risk-free rate (default 0%)
        periods_per_year: Trading periods per year (default 252 for daily)
    
    Returns:
        Series with Sharpe Ratio for each asset
        
    Raises:
        ValueError: If returns DataFrame is empty or contains NaN values
        TypeError: If inputs are not numeric
    """
    try:
        if returns.empty:
            raise ValueError("Returns DataFrame is empty")
        
        if returns.isnull().any().any():
            logger.warning("Returns contain NaN values. Dropping NaN values.")
            returns = returns.dropna()
        
        mean_returns = returns.mean()
        std_returns = returns.std()
        
        if (std_returns == 0).any():
            logger.warning("Zero standard deviation detected for some assets")
        
        sharpe_ratio = (mean_returns - risk_free_rate) / std_returns * np.sqrt(periods_per_year)
        
        return sharpe_ratio
    
    except (TypeError, ValueError) as e:
        logger.error(f"Error calculating Sharpe Ratio: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in Sharpe Ratio calculation: {e}")
        raise


def calculate_value_at_risk(
    returns: pd.DataFrame,
    confidence_level: float = 0.95
) -> pd.Series:
    """
    Calculate Value at Risk (VaR) for each asset.
    
    Args:
        returns: DataFrame of daily returns
        confidence_level: Confidence level for VaR (default 95%)
    
    Returns:
        Series with VaR for each asset (negative value representing max loss)
        
    Raises:
        ValueError: If returns DataFrame is empty or invalid confidence level
    """
    try:
        if returns.empty:
            raise ValueError("Returns DataFrame is empty")
        
        if not (0 < confidence_level < 1):
            raise ValueError(f"Confidence level must be between 0 and 1, got {confidence_level}")
        
        if returns.isnull().any().any():
            logger.warning("Returns contain NaN values. Dropping NaN values.")
            returns = returns.dropna()
        
        quantile = 1 - confidence_level
        var = returns.quantile(quantile)
        
        return var
    
    except (TypeError, ValueError) as e:
        logger.error(f"Error calculating Value at Risk: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in VaR calculation: {e}")
        raise


def calculate_conditional_var(
    returns: pd.DataFrame,
    confidence_level: float = 0.95
) -> pd.Series:
    """
    Calculate Conditional Value at Risk (CVaR / Expected Shortfall).
    Average loss when VaR threshold is exceeded.
    
    Args:
        returns: DataFrame of daily returns
        confidence_level: Confidence level for CVaR (default 95%)
    
    Returns:
        Series with CVaR for each asset
        
    Raises:
        ValueError: If returns DataFrame is empty or invalid confidence level
    """
    try:
        if returns.empty:
            raise ValueError("Returns DataFrame is empty")
        
        if not (0 < confidence_level < 1):
            raise ValueError(f"Confidence level must be between 0 and 1, got {confidence_level}")
        
        if returns.isnull().any().any():
            logger.warning("Returns contain NaN values. Dropping NaN values.")
            returns = returns.dropna()
        
        quantile = 1 - confidence_level
        var_threshold = returns.quantile(quantile)
        cvar = returns[returns <= var_threshold].mean()
        
        return cvar
    
    except (TypeError, ValueError) as e:
        logger.error(f"Error calculating Conditional Value at Risk: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in CVaR calculation: {e}")
        raise


def calculate_maximum_drawdown(prices: pd.DataFrame) -> pd.Series:
    """
    Calculate Maximum Drawdown for each asset.
    
    Args:
        prices: DataFrame of asset prices (not returns)
    
    Returns:
        Series with Maximum Drawdown for each asset (negative value)
        
    Raises:
        ValueError: If prices DataFrame is empty
    """
    try:
        if prices.empty:
            raise ValueError("Prices DataFrame is empty")
        
        if prices.isnull().any().any():
            logger.warning("Prices contain NaN values. Interpolating...")
            prices = prices.interpolate(method='linear')
        
        running_max = prices.cummax()
        drawdown = (prices - running_max) / running_max
        max_drawdown = drawdown.min()
        
        return max_drawdown
    
    except (TypeError, ValueError) as e:
        logger.error(f"Error calculating Maximum Drawdown: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in Maximum Drawdown calculation: {e}")
        raise


def calculate_volatility(
    returns: pd.DataFrame,
    periods_per_year: int = 252
) -> pd.Series:
    """
    Calculate annualized volatility for each asset.
    
    Args:
        returns: DataFrame of daily returns
        periods_per_year: Trading periods per year (default 252)
    
    Returns:
        Series with annualized volatility for each asset
        
    Raises:
        ValueError: If returns DataFrame is empty
    """
    try:
        if returns.empty:
            raise ValueError("Returns DataFrame is empty")
        
        if returns.isnull().any().any():
            logger.warning("Returns contain NaN values. Dropping NaN values.")
            returns = returns.dropna()
        
        daily_volatility = returns.std()
        annualized_volatility = daily_volatility * np.sqrt(periods_per_year)
        
        return annualized_volatility
    
    except (TypeError, ValueError) as e:
        logger.error(f"Error calculating Volatility: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in Volatility calculation: {e}")
        raise


def calculate_risk_metrics_summary(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    risk_free_rate: float = 0.0
) -> Dict:
    """
    Calculate a comprehensive risk metrics summary for all assets.
    
    Args:
        prices: DataFrame of asset prices
        returns: DataFrame of asset returns
        risk_free_rate: Annual risk-free rate
    
    Returns:
        Dictionary containing all risk metrics
    """
    try:
        if prices.empty or returns.empty:
            raise ValueError("Prices or returns DataFrame is empty")
        
        summary = {
            'sharpe_ratio': calculate_sharpe_ratio(returns, risk_free_rate),
            'value_at_risk_95': calculate_value_at_risk(returns, 0.95),
            'conditional_var_95': calculate_conditional_var(returns, 0.95),
            'maximum_drawdown': calculate_maximum_drawdown(prices),
            'annualized_volatility': calculate_volatility(returns),
        }
        
        summary_df = pd.DataFrame(summary)
        logger.info("Risk metrics summary calculated successfully")
        
        return summary_df
    
    except Exception as e:
        logger.error(f"Error calculating risk metrics summary: {e}")
        raise
