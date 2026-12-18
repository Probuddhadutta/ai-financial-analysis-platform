"""
PySpark Data Preprocessing and Feature Engineering.

Task 2 (30 points):
Loads stock CSV files into PySpark DataFrames, computes technical indicators
(MA_7, MA_30, MA_90, RSI, Volatility, Daily_Return, Sharpe_Ratio), handles
missing values, and writes processed Parquet output.
"""

import glob
import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    STOCK_DATA_DIR,
    PROCESSED_DATA_DIR,
    MA_WINDOWS,
    RSI_WINDOW,
    VOLATILITY_WINDOW,
    SHARPE_WINDOW,
    SPARK_APP_NAME,
    SPARK_DRIVER_MEMORY,
)

OUTPUT_COLUMNS = [
    "Ticker",
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "MA_7",
    "MA_30",
    "MA_90",
    "RSI",
    "Volatility",
    "Daily_Return",
    "Sharpe_Ratio",
]


class SparkPreprocessor:
    """PySpark-based data preprocessing and technical indicator engineering."""

    def __init__(self, spark=None):
        """
        Initialize preprocessor with a SparkSession.

        Args:
            spark: Existing SparkSession, or None to create a local session.
        """
        self._owns_spark = spark is None
        if spark is None:
            self.spark = (
                SparkSession.builder.appName(f"{SPARK_APP_NAME}_Preprocessing")
                .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
                .config("spark.sql.shuffle.partitions", "8")
                .getOrCreate()
            )
            self.spark.sparkContext.setLogLevel("WARN")
        else:
            self.spark = spark

    def load_csv_files(self, input_dir=None):
        """
        Load all stock CSV files from input_dir into a single Spark DataFrame.

        Args:
            input_dir: Directory containing *_stock_data.csv files.

        Returns:
            pyspark.sql.DataFrame
        """
        directory = input_dir or STOCK_DATA_DIR
        csv_files = sorted(glob.glob(os.path.join(directory, "*_stock_data.csv")))
        if not csv_files:
            raise FileNotFoundError(
                f"No '*_stock_data.csv' files found in {directory}. "
                "Run data collection first."
            )

        print(f"Loading {len(csv_files)} CSV file(s) from {directory}...")
        df = self.spark.read.csv(csv_files, header=True, inferSchema=True)

        # Standardize column types and sort order
        df = (
            df.withColumn("Ticker", F.col("Ticker").cast("string"))
            .withColumn("Date", F.to_date(F.col("Date")))
            .withColumn("Open", F.col("Open").cast("double"))
            .withColumn("High", F.col("High").cast("double"))
            .withColumn("Low", F.col("Low").cast("double"))
            .withColumn("Close", F.col("Close").cast("double"))
            .withColumn("Volume", F.col("Volume").cast("long"))
        )

        row_count = df.count()
        print(f"  ✅ Loaded {row_count:,} raw rows across {len(csv_files)} ticker(s)")
        return df

    def calculate_moving_averages(self, df, windows=None):
        """
        Calculate rolling simple moving averages (MA_7, MA_30, MA_90).

        Args:
            df: Spark DataFrame
            windows: List of rolling window sizes in trading days.

        Returns:
            Spark DataFrame with MA_{window} columns added.
        """
        windows = windows or list(MA_WINDOWS)
        print(f"\nCalculating moving averages: {windows}")

        for w in windows:
            window_spec = (
                Window.partitionBy("Ticker")
                .orderBy("Date")
                .rowsBetween(-(w - 1), 0)
            )
            df = df.withColumn(f"MA_{w}", F.avg("Close").over(window_spec))

        print(f"  ✅ Created {', '.join(f'MA_{w}' for w in windows)}")
        return df

    def calculate_rsi(self, df, window=None):
        """
        Calculate Relative Strength Index (RSI) over a rolling window.

        RSI = 100 - (100 / (1 + AvgGain / AvgLoss))

        Args:
            df: Spark DataFrame
            window: Lookback window size (default: 14).

        Returns:
            Spark DataFrame with RSI column added (bounded [0, 100]).
        """
        window = window or RSI_WINDOW
        print(f"\nCalculating RSI (window={window})...")

        order_win = Window.partitionBy("Ticker").orderBy("Date")
        rolling_win = order_win.rowsBetween(-(window - 1), 0)

        df = df.withColumn("_prev_close", F.lag("Close", 1).over(order_win))
        df = df.withColumn("_change", F.col("Close") - F.col("_prev_close"))
        df = df.withColumn(
            "_gain", F.when(F.col("_change") > 0, F.col("_change")).otherwise(0.0)
        )
        df = df.withColumn(
            "_loss", F.when(F.col("_change") < 0, -F.col("_change")).otherwise(0.0)
        )

        df = df.withColumn("_avg_gain", F.avg("_gain").over(rolling_win))
        df = df.withColumn("_avg_loss", F.avg("_loss").over(rolling_win))

        df = df.withColumn(
            "RSI",
            F.when(F.col("_avg_loss") == 0.0, F.when(F.col("_avg_gain") == 0.0, 50.0).otherwise(100.0))
            .otherwise(100.0 - (100.0 / (1.0 + (F.col("_avg_gain") / F.col("_avg_loss"))))),
        )

        df = df.drop("_prev_close", "_change", "_gain", "_loss", "_avg_gain", "_avg_loss")
        print("  ✅ Created RSI column")
        return df

    def calculate_volatility(self, df, window=None):
        """
        Calculate rolling volatility (standard deviation of Close price).

        Args:
            df: Spark DataFrame
            window: Rolling window size (default: 30).

        Returns:
            Spark DataFrame with Volatility column added.
        """
        window = window or VOLATILITY_WINDOW
        print(f"\nCalculating volatility (window={window})...")

        rolling_win = (
            Window.partitionBy("Ticker")
            .orderBy("Date")
            .rowsBetween(-(window - 1), 0)
        )
        df = df.withColumn("Volatility", F.stddev("Close").over(rolling_win))
        print("  ✅ Created Volatility column")
        return df

    def calculate_returns(self, df, sharpe_window=None):
        """
        Calculate daily returns and rolling Sharpe ratio.

        Daily_Return = (Close - Previous Close) / Previous Close
        Sharpe_Ratio = Mean(Daily_Return) / StdDev(Daily_Return)

        Args:
            df: Spark DataFrame
            sharpe_window: Rolling window size for Sharpe ratio (default: 30).

        Returns:
            Spark DataFrame with Daily_Return and Sharpe_Ratio columns.
        """
        sharpe_window = sharpe_window or SHARPE_WINDOW
        print(f"\nCalculating returns and Sharpe ratio (window={sharpe_window})...")

        order_win = Window.partitionBy("Ticker").orderBy("Date")
        rolling_win = order_win.rowsBetween(-(sharpe_window - 1), 0)

        df = df.withColumn("_prev_close_ret", F.lag("Close", 1).over(order_win))
        df = df.withColumn(
            "Daily_Return",
            F.when(
                (F.col("_prev_close_ret").isNotNull()) & (F.col("_prev_close_ret") != 0.0),
                (F.col("Close") - F.col("_prev_close_ret")) / F.col("_prev_close_ret"),
            ).otherwise(0.0),
        )

        df = df.withColumn("_mean_ret", F.avg("Daily_Return").over(rolling_win))
        df = df.withColumn("_std_ret", F.stddev("Daily_Return").over(rolling_win))
        df = df.withColumn(
            "Sharpe_Ratio",
            F.when(
                (F.col("_std_ret").isNotNull()) & (F.col("_std_ret") > 0.0),
                F.col("_mean_ret") / F.col("_std_ret"),
            ).otherwise(0.0),
        )

        df = df.drop("_prev_close_ret", "_mean_ret", "_std_ret")
        print("  ✅ Created Daily_Return and Sharpe_Ratio columns")
        return df

    def handle_missing_values(self, df):
        """
        Clean missing values: drop rows with null OHLCV values and fill
        initial-window nulls in derived indicator columns.

        Args:
            df: Spark DataFrame

        Returns:
            Spark DataFrame with no nulls in required columns.
        """
        print("\nHandling missing values...")
        before_count = df.count()

        df = df.dropna(subset=["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"])
        df = df.na.fill(
            {
                "RSI": 50.0,
                "Volatility": 0.0,
                "Daily_Return": 0.0,
                "Sharpe_Ratio": 0.0,
            }
        )
        # Ensure moving averages have no nulls (fall back to Close on edge cases)
        for col_name in [f"MA_{w}" for w in MA_WINDOWS]:
            if col_name in df.columns:
                df = df.withColumn(
                    col_name,
                    F.when(F.col(col_name).isNull(), F.col("Close")).otherwise(F.col(col_name)),
                )

        after_count = df.count()
        print(f"  ✅ Rows before: {before_count:,} | Rows after: {after_count:,}")
        return df

    def preprocess(self, df):
        """Run the full feature engineering and cleaning sequence."""
        df = self.calculate_moving_averages(df, windows=MA_WINDOWS)
        df = self.calculate_rsi(df, window=RSI_WINDOW)
        df = self.calculate_volatility(df, window=VOLATILITY_WINDOW)
        df = self.calculate_returns(df, sharpe_window=SHARPE_WINDOW)
        df = self.handle_missing_values(df)
        df = df.select(*OUTPUT_COLUMNS).orderBy("Ticker", "Date")
        return df

    def save_to_parquet(self, df, output_path=None):
        """
        Save processed Spark DataFrame to Parquet format.

        Args:
            df: Processed Spark DataFrame
            output_path: Destination directory path
        """
        path = output_path or PROCESSED_DATA_DIR
        print(f"\nSaving to Parquet: {path}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.write.mode("overwrite").parquet(path)
        print(f"  ✅ Saved processed data to {path}")

    def stop(self):
        """Stop the Spark session if created internally."""
        if self._owns_spark and self.spark is not None:
            self.spark.stop()


def run_preprocessing(spark=None, input_dir=None, output_path=None):
    """
    Orchestrate the full PySpark preprocessing pipeline.

    Returns:
        pyspark.sql.DataFrame: Processed DataFrame
    """
    print("=" * 60)
    print("PYSPARK DATA PREPROCESSING")
    print("=" * 60)

    preprocessor = SparkPreprocessor(spark=spark)
    raw_df = preprocessor.load_csv_files(input_dir=input_dir)
    processed_df = preprocessor.preprocess(raw_df)
    preprocessor.save_to_parquet(processed_df, output_path=output_path)

    print("\nSample Processed Data (top 5 rows):")
    processed_df.show(5, truncate=False)
    print("=" * 60)
    return processed_df


if __name__ == "__main__":
    spark_session = (
        SparkSession.builder.appName("StockPreprocessing")
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .getOrCreate()
    )
    spark_session.sparkContext.setLogLevel("WARN")
    try:
        run_preprocessing(spark_session)
    finally:
        spark_session.stop()
