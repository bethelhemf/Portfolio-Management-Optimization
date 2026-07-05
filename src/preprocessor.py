# src/preprocessor.py
"""Data preprocessing module with comprehensive error handling."""

import pandas as pd
import numpy as np
import logging
from statsmodels.tsa.stattools import adfuller
from typing import Tuple, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def clean_and_validate_data(
    df: pd.DataFrame,
    missing_threshold: float = 0.9,
    interpolation_method: str = 'linear'
) -> pd.DataFrame:
    """
    Production-grade data cleaning with validation.
    
    Args:
        df: Input DataFrame with price data
        missing_threshold: Minimum data completeness (default 90%)
        interpolation_method: Method for interpolation (default 'linear')
    
    Returns:
        Cleaned DataFrame
        
    Raises:
        ValueError: If DataFrame is empty or all assets fall below threshold
        TypeError: If input is not a DataFrame
    """
    try:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
        
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        
        logger.info(f"Starting data cleaning for {len(df.columns)} assets")
        
        # Validate threshold
        if not (0 < missing_threshold < 1):
            logger.warning(f"Invalid threshold {missing_threshold}. Using default 0.9")
            missing_threshold = 0.9
        
        # Remove assets with insufficient data
        threshold_count = len(df) * missing_threshold
        df_cleaned = df.dropna(thresh=threshold_count, axis=1)
        
        dropped_assets = set(df.columns) - set(df_cleaned.columns)
        if dropped_assets:
            logger.warning(
                f"Dropped {len(dropped_assets)} asset(s) with insufficient data: {dropped_assets}"
            )
        
        if df_cleaned.empty:
            raise ValueError(
                f"No assets meet the {missing_threshold*100}% completeness threshold"
            )
        
        # Fill remaining gaps
        df_cleaned = df_cleaned.interpolate(method=interpolation_method)
        df_cleaned = df_cleaned.fillna(method='ffill').fillna(method='bfill')
        
        # Verify no remaining NaN values
        remaining_nan = df_cleaned.isnull().sum().sum()
        if remaining_nan > 0:
            logger.warning(f"{remaining_nan} NaN values remain after cleaning")
        
        logger.info(f"Data cleaning complete. Retained {len(df_cleaned.columns)} assets")
        return df_cleaned
    
    except (TypeError, ValueError) as e:
        logger.error(f"Data validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in data cleaning: {e}")
        raise


def calculate_returns(
    prices: pd.DataFrame,
    method: str = 'simple',
    dropna: bool = True
) -> pd.DataFrame:
    """
    Calculate returns from price data.
    
    Args:
        prices: DataFrame of asset prices
        method: 'simple' or 'log' returns (default 'simple')
        dropna: Whether to drop NaN values (default True)
    
    Returns:
        DataFrame with returns
        
    Raises:
        ValueError: If prices DataFrame is empty or invalid method
        TypeError: If input is not a DataFrame
    """
    try:
        if not isinstance(prices, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
        
        if prices.empty:
            raise ValueError("Prices DataFrame is empty")
        
        if method not in ['simple', 'log']:
            raise ValueError(f"Unknown method: {method}. Use 'simple' or 'log'")
        
        if method == 'simple':
            returns = prices.pct_change()
        else:  # log returns
            returns = np.log(prices / prices.shift(1))
        
        if dropna:
            returns = returns.dropna()
        
        logger.info(f"Calculated {method} returns for {len(returns)} periods")
        return returns
    
    except (TypeError, ValueError) as e:
        logger.error(f"Returns calculation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error calculating returns: {e}")
        raise


def check_stationarity(
    df: pd.DataFrame,
    significance_level: float = 0.05
) -> pd.DataFrame:
    """
    Automated ADF (Augmented Dickey-Fuller) test for all columns.
    
    Args:
        df: DataFrame to test for stationarity
        significance_level: Alpha level for hypothesis test (default 0.05)
    
    Returns:
        DataFrame with ADF test results for each asset
        
    Raises:
        ValueError: If DataFrame is empty or has fewer than 4 observations
        TypeError: If input is not a DataFrame
    """
    try:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")
        
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        
        if len(df) < 4:
            raise ValueError("Need at least 4 observations to perform ADF test")
        
        if not (0 < significance_level < 1):
            logger.warning(f"Invalid significance level {significance_level}. Using 0.05")
            significance_level = 0.05
        
        results = {}
        logger.info("Running ADF stationarity tests...")
        
        for col in df.columns:
            try:
                series = df[col].dropna()
                
                if len(series) < 4:
                    logger.warning(f"Insufficient data for {col} ({len(series)} observations)")
                    continue
                
                adf_result = adfuller(series, autolag='AIC')
                
                results[col] = {
                    'statistic': adf_result[0],
                    'p_value': adf_result[1],
                    'n_lags': adf_result[2],
                    'n_obs': adf_result[3],
                    'stationary': adf_result[1] <= significance_level,
                    'critical_values': adf_result[4]
                }
            
            except Exception as e:
                logger.warning(f"ADF test failed for {col}: {e}")
                results[col] = {'error': str(e)}
        
        if not results:
            raise ValueError("ADF test failed for all assets")
        
        results_df = pd.DataFrame(results).T
        logger.info("ADF tests completed")
        return results_df
    
    except (TypeError, ValueError) as e:
        logger.error(f"Stationarity check error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in stationarity check: {e}")
        raise


def remove_outliers(
    df: pd.DataFrame,
    method: str = 'iqr',
    threshold: float = 3.0
) -> pd.DataFrame:
    """
    Remove or cap outliers in the data.
    
    Args:
        df: Input DataFrame
        method: 'iqr' (Interquartile Range) or 'zscore' (default 'iqr')
        threshold: Threshold multiplier for outlier detection
    
    Returns:
        DataFrame with outliers handled
        
    Raises:
        ValueError: If DataFrame is empty or invalid method
    """
    try:
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        
        if method not in ['iqr', 'zscore']:
            raise ValueError(f"Unknown method: {method}. Use 'iqr' or 'zscore'")
        
        df_clean = df.copy()
        
        if method == 'iqr':
            Q1 = df.quantile(0.25)
            Q3 = df.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            # Cap outliers instead of removing
            df_clean = df.clip(lower=lower_bound, upper=upper_bound)
            outlier_count = ((df < lower_bound) | (df > upper_bound)).sum().sum()
        
        else:  # zscore
            z_scores = np.abs((df - df.mean()) / df.std())
            df_clean = df[z_scores < threshold]
            outlier_count = (z_scores >= threshold).sum().sum()
        
        logger.info(f"Handled {outlier_count} outliers using {method} method")
        return df_clean
    
    except (ValueError, TypeError) as e:
        logger.error(f"Outlier removal error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in outlier removal: {e}")
        raise