# src/data_loader.py
"""Data loading module with comprehensive error handling and validation."""

import yfinance as yf
import pandas as pd
import logging
from typing import List, Optional, Union
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def validate_tickers(tickers: Union[List[str], str]) -> List[str]:
    """
    Validate and normalize ticker symbols.
    
    Args:
        tickers: Ticker symbol(s) as string or list
    
    Returns:
        List of validated ticker symbols
        
    Raises:
        ValueError: If tickers are invalid or empty
    """
    try:
        if isinstance(tickers, str):
            tickers = [tickers]
        
        if not tickers or not all(isinstance(t, str) for t in tickers):
            raise ValueError("Tickers must be non-empty list of strings")
        
        tickers = [t.upper().strip() for t in tickers]
        logger.info(f"Validated tickers: {tickers}")
        
        return tickers
    
    except Exception as e:
        logger.error(f"Error validating tickers: {e}")
        raise


def validate_date_range(start: str, end: str) -> tuple:
    """
    Validate date range for data fetching.
    
    Args:
        start: Start date as string (YYYY-MM-DD)
        end: End date as string (YYYY-MM-DD)
    
    Returns:
        Tuple of (start_date, end_date)
        
    Raises:
        ValueError: If date format is invalid or start >= end
    """
    try:
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
        
        if start_date >= end_date:
            raise ValueError(f"Start date ({start}) must be before end date ({end})")
        
        if end_date > datetime.now():
            logger.warning(f"End date ({end}) is in the future. Using today's date instead.")
            end_date = pd.Timestamp(datetime.now())
        
        logger.info(f"Validated date range: {start_date.date()} to {end_date.date()}")
        return start, str(end_date.date())
    
    except Exception as e:
        logger.error(f"Error validating date range: {e}")
        raise


def extract_price_column(raw_data: pd.DataFrame) -> pd.DataFrame:
    """
    Extract appropriate price column from raw yfinance data.
    Handles both MultiIndex and single-level columns.
    
    Args:
        raw_data: Raw DataFrame from yfinance
    
    Returns:
        DataFrame with price data for requested assets
        
    Raises:
        ValueError: If no valid price column is found
    """
    try:
        if raw_data.empty:
            raise ValueError("Input DataFrame is empty")
        
        # Handle MultiIndex columns from yfinance
        if isinstance(raw_data.columns, pd.MultiIndex):
            top_level = raw_data.columns.get_level_values(0)
            
            for col in ['Adj Close', 'Close', 'Adj.Close']:
                if col in top_level:
                    logger.info(f"Using '{col}' column from MultiIndex")
                    return raw_data[col].copy()
            
            logger.warning("No standard price column found. Using first available column.")
            return raw_data.iloc[:, :raw_data.shape[1]//len(set(top_level))].copy()
        
        # Handle single-level columns
        for col in ['Adj Close', 'Close', 'Adj.Close']:
            if col in raw_data.columns:
                logger.info(f"Using '{col}' column")
                return raw_data[[col]].copy()
        
        logger.warning("No standard price column found. Using all columns.")
        return raw_data.copy()
    
    except Exception as e:
        logger.error(f"Error extracting price column: {e}")
        raise


def fetch_portfolio_data(
    tickers: Union[List[str], str],
    start: str,
    end: str,
    auto_adjust: bool = True
) -> pd.DataFrame:
    """
    Fetch portfolio data from yfinance with comprehensive error handling.
    
    Args:
        tickers: Ticker symbol(s) as string or list
        start: Start date (YYYY-MM-DD format)
        end: End date (YYYY-MM-DD format)
        auto_adjust: Whether to adjust prices automatically
    
    Returns:
        DataFrame with adjusted closing prices
        
    Raises:
        ValueError: If data cannot be fetched or is invalid
        RuntimeError: If yfinance service fails
    """
    try:
        # Validate inputs
        tickers = validate_tickers(tickers)
        start, end = validate_date_range(start, end)
        
        logger.info(f"Fetching data for {tickers} from {start} to {end}")
        
        # Fetch data
        raw_data = yf.download(
            tickers,
            start=start,
            end=end,
            progress=False,
            auto_adjust=auto_adjust
        )
        
        if raw_data.empty:
            raise ValueError(
                f"No data fetched for {tickers}. "
                "Check ticker symbols and date range."
            )
        
        # Validate data
        if raw_data.isnull().all().all():
            raise ValueError("Downloaded data contains only NaN values")
        
        # Extract prices
        prices = extract_price_column(raw_data)
        
        logger.info(f"Successfully fetched {len(prices)} rows of data")
        return prices
    
    except yf.TickerError as e:
        logger.error(f"Invalid ticker symbol: {e}")
        raise ValueError(f"Invalid ticker: {e}")
    except Exception as e:
        logger.error(f"Failed to fetch data: {e}")
        raise RuntimeError(f"Data fetch failed: {e}")