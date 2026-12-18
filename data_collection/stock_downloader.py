"""
Stock Data Downloader using Yahoo Finance API.

Task 1 (20 points):
Downloads historical stock data from Yahoo Finance, validates data quality,
and saves per-ticker CSV files into data/stock_data/.
"""

import os
import sys
from datetime import datetime
import pandas as pd
import yfinance as yf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import STOCK_DATA_DIR, DEFAULT_TICKERS, DEFAULT_START_DATE

REQUIRED_COLUMNS = ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]


class StockDownloader:
    """Downloads, validates, and persists historical stock data from Yahoo Finance."""

    def __init__(self, tickers=None, start_date=None, end_date=None, output_dir=None):
        """
        Initialize the stock downloader.

        Args:
            tickers: List of stock ticker symbols. Defaults to DEFAULT_TICKERS.
            start_date: Start date string 'YYYY-MM-DD'. Defaults to DEFAULT_START_DATE.
            end_date: End date string 'YYYY-MM-DD'. Defaults to today.
            output_dir: Directory to save CSV files. Defaults to STOCK_DATA_DIR.
        """
        self.tickers = tickers or list(DEFAULT_TICKERS)
        self.start_date = start_date or DEFAULT_START_DATE
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.output_dir = output_dir or STOCK_DATA_DIR
        os.makedirs(self.output_dir, exist_ok=True)

    def download_stock_data(self, ticker):
        """
        Download historical OHLCV data for a single ticker.

        Args:
            ticker: Stock symbol (e.g., 'AAPL').

        Returns:
            pd.DataFrame with columns: Ticker, Date, Open, High, Low, Close, Volume
        """
        print(f"Downloading {ticker} ({self.start_date} to {self.end_date})...")
        try:
            df = yf.download(
                ticker,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                auto_adjust=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to download data for {ticker}: {exc}") from exc

        if df is None or df.empty:
            raise ValueError(f"No data returned from Yahoo Finance for ticker '{ticker}'.")

        # Handle MultiIndex columns returned by newer versions of yfinance
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]

        df = df.reset_index()

        # Normalize Date column
        date_col = "Date" if "Date" in df.columns else df.columns[0]
        df["Date"] = pd.to_datetime(df[date_col]).dt.strftime("%Y-%m-%d")
        df["Ticker"] = ticker.upper()

        # Select and order required columns cleanly
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing expected columns for {ticker}: {missing}")

        df = df[REQUIRED_COLUMNS].copy()
        df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
        df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)

        # Ensure numeric types
        for col in ["Open", "High", "Low", "Close"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype("int64")

        print(f"  ✅ Downloaded {len(df)} rows for {ticker}")
        return df

    def download_all(self):
        """
        Download historical data for all configured tickers.

        Returns:
            dict: Mapping of {ticker: pd.DataFrame}
        """
        stock_data = {}
        for ticker in self.tickers:
            try:
                df = self.download_stock_data(ticker)
                stock_data[ticker.upper()] = df
            except Exception as exc:
                print(f"  ⚠️  Skipping {ticker} due to error: {exc}")
        return stock_data

    def save_to_csv(self, stock_data):
        """
        Save each ticker's DataFrame to a CSV file in self.output_dir.

        Args:
            stock_data: dict of {ticker: pd.DataFrame}

        Returns:
            list[str]: Paths of saved CSV files
        """
        os.makedirs(self.output_dir, exist_ok=True)
        saved_paths = []
        for ticker, df in stock_data.items():
            filename = f"{ticker.upper()}_stock_data.csv"
            filepath = os.path.join(self.output_dir, filename)
            df.to_csv(filepath, index=False)
            saved_paths.append(filepath)
            print(f"  💾 Saved {filepath} ({len(df)} rows)")
        return saved_paths

    def validate_data(self, stock_data):
        """
        Validate data quality across downloaded stock DataFrames.

        Checks:
        - At least one ticker present
        - Minimum 200 rows per ticker
        - No missing values in critical columns
        - No duplicate dates
        - Strictly positive OHLC prices
        - Logs warning for extreme single-day moves (>50% daily change)

        Args:
            stock_data: dict of {ticker: pd.DataFrame}

        Returns:
            bool: True if all critical validation checks pass
        """
        if not stock_data:
            print("❌ Validation failed: stock_data is empty.")
            return False

        all_valid = True
        critical_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]

        for ticker, df in stock_data.items():
            issues = []

            if len(df) < 200:
                issues.append(f"Only {len(df)} rows (minimum 200 required)")

            null_counts = df[critical_cols].isnull().sum()
            if null_counts.any():
                issues.append(f"Missing values detected: {null_counts[null_counts > 0].to_dict()}")

            if df["Date"].duplicated().any():
                issues.append("Duplicate dates detected")

            for price_col in ["Open", "High", "Low", "Close"]:
                if (df[price_col] <= 0).any():
                    issues.append(f"Non-positive values in {price_col}")

            pct_change = df["Close"].pct_change().abs().dropna()
            extreme_moves = pct_change[pct_change > 0.50]
            if not extreme_moves.empty:
                print(
                    f"  ⚠️  {ticker}: {len(extreme_moves)} day(s) with >50% daily price move "
                    f"(max: {extreme_moves.max():.1%})"
                )

            if issues:
                all_valid = False
                print(f"  ❌ Validation failed for {ticker}: {'; '.join(issues)}")
            else:
                print(f"  ✅ Validation passed for {ticker} ({len(df)} rows)")

        return all_valid


def run_data_collection(tickers=None, start_date=None, end_date=None):
    """
    Main function orchestrating stock data download, validation, and CSV export.

    Returns:
        dict: Mapping of {ticker: pd.DataFrame}
    """
    print("=" * 60)
    print("STOCK DATA COLLECTION")
    print("=" * 60)

    downloader = StockDownloader(
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
    )
    stock_data = downloader.download_all()

    print("\nValidating downloaded data...")
    is_valid = downloader.validate_data(stock_data)
    if not is_valid:
        print("⚠️  One or more tickers had validation warnings/errors.")

    print("\nSaving CSV files...")
    saved_paths = downloader.save_to_csv(stock_data)

    print("\nSummary:")
    total_rows = sum(len(df) for df in stock_data.values())
    print(f"  Tickers downloaded: {len(stock_data)} ({', '.join(stock_data.keys())})")
    print(f"  Total rows: {total_rows:,}")
    print(f"  Files saved: {len(saved_paths)}")
    print("=" * 60)
    return stock_data


if __name__ == "__main__":
    run_data_collection()
