"""
Stock Data Downloader using Yahoo Finance API

STUDENT TASK (20 points):
Implement functions to download historical stock data from Yahoo Finance

WHAT YOU'LL LEARN:
- API integration with yfinance
- Error handling and data validation
- File I/O operations
- Data quality checks

EXPECTED OUTPUT:
- CSV files in data/stock_data/
- Format: {TICKER}_stock_data.csv
- Columns: Ticker, Date, Open, High, Low, Close, Volume
- ~1254 rows per ticker (5 years daily data)
"""

import yfinance as yf
import pandas as pd
import os
from datetime import datetime
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import STOCK_DATA_DIR, DEFAULT_TICKERS, DEFAULT_START_DATE


class StockDownloader:
    """Downloads historical stock data from Yahoo Finance"""

    def __init__(self, tickers=None, start_date=None, end_date=None):
        """
        Initialize downloader

        TODO: Set tickers, dates, create output directory
        """
        self.tickers = tickers or DEFAULT_TICKERS
        self.start_date = start_date or DEFAULT_START_DATE
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        os.makedirs(STOCK_DATA_DIR, exist_ok=True)

    def download_stock_data(self, ticker):
        """
        Download data for ONE ticker

        Args:
            ticker: Stock symbol (e.g., 'AAPL')

        Returns:
            DataFrame with columns: Ticker, Date, Open, High, Low, Close, Volume

        TODO (10 points):
        1. Use yf.download(ticker, start=..., end=...)
        2. Check if data is empty
        3. Reset index to make Date a column
        4. Add 'Ticker' column
        5. Return DataFrame

        HINT: yf.download returns DataFrame with Date as index
        """
        print(f"Downloading {ticker}...")

        try:
            # 1. Download from Yahoo Finance
            df = yf.download(
                ticker,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                auto_adjust=False
            )

            # 2. Check if data is empty
            if df is None or df.empty:
                print(f"  No data returned for {ticker}")
                return None

            # Newer yfinance versions return MultiIndex columns like ('Close', 'AAPL')
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # 3. Reset index to make Date a column
            df = df.reset_index()

            # 4. Add 'Ticker' column
            df["Ticker"] = ticker

            # Keep only the required columns, in the required order
            df = df[["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]]

            # Clean Date format (YYYY-MM-DD)
            df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

            print(f"  Downloaded {len(df)} rows for {ticker}")

            # 5. Return DataFrame
            return df

        except Exception as e:
            print(f"  Error downloading {ticker}: {e}")
            return None

    def download_all(self):
        """
        Download data for ALL tickers

        Returns:
            dict: {ticker: DataFrame}

        TODO (5 points):
        1. Loop through self.tickers
        2. Call download_stock_data() for each
        3. Store in dictionary
        4. Handle failures gracefully
        """
        stock_data = {}

        for ticker in self.tickers:
            df = self.download_stock_data(ticker)
            if df is not None:
                stock_data[ticker] = df
            else:
                print(f"  Skipping {ticker} (download failed)")

        return stock_data

    def save_to_csv(self, stock_data):
        """
        Save all data to CSV files

        Args:
            stock_data: dict of {ticker: DataFrame}

        TODO (3 points):
        1. Loop through stock_data
        2. Create filename: f"{ticker}_stock_data.csv"
        3. Save: df.to_csv(filepath, index=False)
        """
        for ticker, df in stock_data.items():
            filename = f"{ticker}_stock_data.csv"
            filepath = os.path.join(STOCK_DATA_DIR, filename)
            df.to_csv(filepath, index=False)
            print(f"  Saved {len(df)} rows to {filepath}")

    def validate_data(self, stock_data):
        """
        Validate data quality

        Args:
            stock_data: dict of DataFrames

        Returns:
            bool: True if all valid

        TODO (2 points):
        Check for:
        - Minimum 200 rows
        - No missing values in critical columns
        - No duplicate dates
        - Positive prices
        - No extreme outliers (>50% daily change)
        """
        if not stock_data:
            print("  Validation failed: no data to validate")
            return False

        all_valid = True
        critical_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
        price_cols = ["Open", "High", "Low", "Close"]

        for ticker, df in stock_data.items():
            issues = []

            # Minimum 200 rows
            if len(df) < 200:
                issues.append(f"only {len(df)} rows (minimum 200)")

            # No missing values in critical columns
            missing = int(df[critical_cols].isna().sum().sum())
            if missing > 0:
                issues.append(f"{missing} missing values")

            # No duplicate dates
            dup = int(df["Date"].duplicated().sum())
            if dup > 0:
                issues.append(f"{dup} duplicate dates")

            # Positive prices
            if (df[price_cols] <= 0).any().any():
                issues.append("non-positive prices found")

            # No extreme outliers (>50% daily change)
            change = df["Close"].pct_change().abs()
            extreme = df[change > 0.5]
            if len(extreme) > 0:
                dates = extreme["Date"].tolist()
                issues.append(f"daily change above 50% on {dates}")

            if issues:
                all_valid = False
                print(f"  {ticker}: FAILED -> " + "; ".join(issues))
            else:
                print(f"  {ticker}: OK ({len(df)} rows)")

        return all_valid


def run_data_collection():
    """
    Main function - orchestrates download process

    TODO:
    1. Create StockDownloader()
    2. Call download_all()
    3. Call validate_data()
    4. Call save_to_csv()
    5. Print summary
    """
    print("="*60)
    print("STOCK DATA COLLECTION")
    print("="*60)

    # 1. Create downloader
    downloader = StockDownloader()
    print(f"Tickers   : {downloader.tickers}")
    print(f"Date range: {downloader.start_date} to {downloader.end_date}\n")

    # 2. Download all tickers
    stock_data = downloader.download_all()

    # 3. Validate
    print("\nValidating data...")
    is_valid = downloader.validate_data(stock_data)

    # 4. Save (only if validation passed)
    if is_valid:
        print("\nSaving CSV files...")
        downloader.save_to_csv(stock_data)
    else:
        print("\nValidation failed, CSV files were NOT saved. Check the messages above.")

    # 5. Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Tickers downloaded: {len(stock_data)} of {len(downloader.tickers)}")
    for ticker, df in stock_data.items():
        print(f"  {ticker}: {len(df)} rows ({df['Date'].iloc[0]} to {df['Date'].iloc[-1]})")
    print(f"Validation: {'PASSED' if is_valid else 'FAILED'}")

    return stock_data


if __name__ == "__main__":
    run_data_collection()