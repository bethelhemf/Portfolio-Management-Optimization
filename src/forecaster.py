# src/forecaster.py
"""Time series forecasting module with comprehensive error handling."""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, List, Optional
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def validate_arima_order(order: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """
    Validate ARIMA order parameters.
    
    Args:
        order: Tuple of (p, d, q) parameters
    
    Returns:
        Validated order tuple
        
    Raises:
        ValueError: If order parameters are invalid
    """
    try:
        if not isinstance(order, tuple) or len(order) != 3:
            raise ValueError("Order must be a tuple of (p, d, q)")
        
        p, d, q = order
        
        if not all(isinstance(x, int) and x >= 0 for x in [p, d, q]):
            raise ValueError("All order parameters must be non-negative integers")
        
        if d > 2:
            logger.warning(f"High differencing order (d={d}). Typically d <= 2")
        
        return order
    
    except Exception as e:
        logger.error(f"Invalid ARIMA order: {e}")
        raise


def get_arima_forecast(
    series: pd.Series,
    order: Tuple[int, int, int] = (5, 1, 0),
    steps: int = 30,
    seasonal_order: Optional[Tuple[int, int, int, int]] = None,
    suppress_warnings: bool = True
) -> Tuple[np.ndarray, float]:
    """
    Forecast time series using ARIMA model with robust error handling.
    
    Args:
        series: Time series data to forecast
        order: ARIMA order (p, d, q) - default (5, 1, 0)
        steps: Number of steps to forecast (default 30)
        seasonal_order: Optional SARIMA order (P, D, Q, s)
        suppress_warnings: Whether to suppress convergence warnings
    
    Returns:
        Tuple of (forecast array, model AIC)
        
    Raises:
        ValueError: If series is invalid or model fails to converge
        TypeError: If series is not a pandas Series
    """
    try:
        # Validate input
        if not isinstance(series, pd.Series):
            raise TypeError("Input must be a pandas Series")
        
        if series.empty:
            raise ValueError("Series is empty")
        
        if series.isnull().all():
            raise ValueError("Series contains only NaN values")
        
        # Remove NaN values
        series_clean = series.dropna()
        
        if len(series_clean) < 10:
            logger.warning(f"Series has only {len(series_clean)} observations. Results may be unreliable")
        
        # Validate parameters
        order = validate_arima_order(order)
        
        if not isinstance(steps, int) or steps <= 0:
            raise ValueError(f"Steps must be a positive integer, got {steps}")
        
        logger.info(f"Fitting ARIMA{order} model on {len(series_clean)} observations")
        
        # Fit model
        try:
            if seasonal_order:
                model = ARIMA(series_clean, order=order, seasonal_order=seasonal_order)
            else:
                model = ARIMA(series_clean, order=order)
            
            model_fit = model.fit()
            
            logger.info(f"Model fitted successfully. AIC: {model_fit.aic:.2f}")
            
            # Generate forecast
            forecast = model_fit.forecast(steps=steps)
            
            return forecast.values, model_fit.aic
        
        except Exception as model_error:
            logger.warning(
                f"ARIMA model fitting failed with order {order}: {model_error}. "
                "Using fallback mean forecast."
            )
            
            # Fallback: return historical mean
            mean_value = series_clean.mean()
            fallback_forecast = np.array([mean_value] * steps)
            
            return fallback_forecast, np.nan
    
    except (TypeError, ValueError) as e:
        logger.error(f"Forecast error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in forecast: {e}")
        raise


def fit_multiple_arima_models(
    series: pd.Series,
    p_range: range = range(0, 6),
    d_range: range = range(0, 3),
    q_range: range = range(0, 6),
    criteria: str = 'aic'
) -> Tuple[Tuple[int, int, int], dict]:
    """
    Find best ARIMA parameters using grid search.
    
    Args:
        series: Time series to analyze
        p_range: Range for AR parameter p
        d_range: Range for differencing parameter d
        q_range: Range for MA parameter q
        criteria: Optimization criteria ('aic' or 'bic')
    
    Returns:
        Tuple of (best_order, results_dict)
        
    Raises:
        ValueError: If series is invalid or all models fail
    """
    try:
        if not isinstance(series, pd.Series):
            raise TypeError("Input must be a pandas Series")
        
        if series.empty:
            raise ValueError("Series is empty")
        
        if criteria not in ['aic', 'bic']:
            raise ValueError(f"Unknown criteria: {criteria}. Use 'aic' or 'bic'")
        
        series_clean = series.dropna()
        best_score = np.inf
        best_order = None
        results = {}
        
        logger.info(f"Grid searching for best ARIMA parameters using {criteria}...")
        
        for p in p_range:
            for d in d_range:
                for q in q_range:
                    try:
                        model = ARIMA(series_clean, order=(p, d, q))
                        model_fit = model.fit()
                        
                        score = model_fit.aic if criteria == 'aic' else model_fit.bic
                        
                        results[(p, d, q)] = {
                            'aic': model_fit.aic,
                            'bic': model_fit.bic,
                            'score': score
                        }
                        
                        if score < best_score:
                            best_score = score
                            best_order = (p, d, q)
                    
                    except:
                        results[(p, d, q)] = {'error': 'convergence failed'}
                        continue
        
        if best_order is None:
            raise ValueError("All ARIMA models failed to converge")
        
        logger.info(f"Best ARIMA order: {best_order} with {criteria}={best_score:.2f}")
        
        return best_order, results
    
    except Exception as e:
        logger.error(f"Grid search error: {e}")
        raise


def calculate_forecast_accuracy(
    actual: np.ndarray,
    predicted: np.ndarray,
    metrics: List[str] = ['mape', 'rmse', 'mae']
) -> dict:
    """
    Calculate forecast accuracy metrics.
    
    Args:
        actual: Actual values
        predicted: Predicted values
        metrics: List of metrics to calculate
    
    Returns:
        Dictionary with accuracy metrics
        
    Raises:
        ValueError: If arrays have different lengths or are empty
    """
    try:
        actual = np.asarray(actual)
        predicted = np.asarray(predicted)
        
        if len(actual) != len(predicted):
            raise ValueError(
                f"Length mismatch: actual={len(actual)}, predicted={len(predicted)}"
            )
        
        if len(actual) == 0:
            raise ValueError("Input arrays are empty")
        
        results = {}
        errors = actual - predicted
        
        if 'mae' in metrics:
            results['mae'] = np.mean(np.abs(errors))
        
        if 'rmse' in metrics:
            results['rmse'] = np.sqrt(np.mean(errors ** 2))
        
        if 'mape' in metrics:
            # Avoid division by zero
            mask = actual != 0
            if mask.sum() > 0:
                results['mape'] = np.mean(np.abs(errors[mask] / actual[mask])) * 100
            else:
                logger.warning("Cannot calculate MAPE: all actual values are zero")
                results['mape'] = np.nan
        
        if 'mse' in metrics:
            results['mse'] = np.mean(errors ** 2)
        
        logger.info(f"Accuracy metrics: {results}")
        return results
    
    except Exception as e:
        logger.error(f"Error calculating accuracy: {e}")
        raise