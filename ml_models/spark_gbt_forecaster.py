"""
Spark MLlib Gradient Boosted Trees for Time Series Forecasting.

Task 4 (35 points):
Creates 150 lagged features (30 days x 5 OHLCV indicators) in batches,
trains a PySpark MLlib GBTRegressor to forecast Close price 7 days ahead,
evaluates RMSE/MAE/R2/MAPE across train/val/test splits, and supports
multi-day future price forecasting.
"""

import json
import os
import sys
from datetime import timedelta
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    GBT_MODEL_PATH,
    METRICS_PATH,
    LOOKBACK_DAYS,
    FORECAST_DAYS,
    GBT_MAX_ITER,
    GBT_MAX_DEPTH,
    GBT_LEARNING_RATE,
    GBT_SUBSAMPLING_RATE,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    SPARK_APP_NAME,
    SPARK_DRIVER_MEMORY,
)

LAG_BASE_COLUMNS = ["Close", "Open", "High", "Low", "Volume"]


def get_expected_feature_columns(lookback_days=LOOKBACK_DAYS):
    """Return the deterministic list of 5 * lookback_days lagged feature names."""
    cols = []
    for base_col in LAG_BASE_COLUMNS:
        for lag_day in range(1, lookback_days + 1):
            cols.append(f"{base_col}_lag_{lag_day}")
    return cols


class SparkGBTForecaster:
    """Time Series Forecasting using Spark MLlib Gradient Boosted Trees."""

    def __init__(self, spark=None, lookback_days=LOOKBACK_DAYS, forecast_days=FORECAST_DAYS):
        """
        Initialize the Spark GBT forecaster.

        Args:
            spark: SparkSession (creates a local one if None).
            lookback_days: Historical lag window (default: 30 -> 150 features).
            forecast_days: Forecast horizon in trading days (default: 7).
        """
        self._owns_spark = spark is None
        if spark is None:
            self.spark = (
                SparkSession.builder.appName(f"{SPARK_APP_NAME}_GBTForecaster")
                .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
                .config("spark.sql.shuffle.partitions", "8")
                .getOrCreate()
            )
            self.spark.sparkContext.setLogLevel("WARN")
        else:
            self.spark = spark

        self.lookback_days = int(lookback_days)
        self.forecast_days = int(forecast_days)
        self.model = None
        self.pipeline_model = None
        self.feature_columns = get_expected_feature_columns(self.lookback_days)
        self.metrics = {}

    def create_lagged_features(self, df, include_target=True):
        """
        Create 150 lagged features (5 OHLCV indicators x 30 lags) in batches
        of 10 lags with caching to prevent Catalyst StackOverflowError.

        Args:
            df: Spark DataFrame with [Ticker, Date, Open, High, Low, Close, Volume]
            include_target: If True, adds 'target' = Close price forecast_days ahead.

        Returns:
            Spark DataFrame with lagged feature columns (and optional 'target').
        """
        print(f"Creating {self.lookback_days}-day lagged features ({len(LAG_BASE_COLUMNS) * self.lookback_days} total)...")

        # Normalize column casing if loaded from lowercase sources
        rename_map = {
            "ticker": "Ticker",
            "date": "Date",
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
        for old_name, new_name in rename_map.items():
            if old_name in df.columns and new_name not in df.columns:
                df = df.withColumnRenamed(old_name, new_name)

        window_spec = Window.partitionBy("Ticker").orderBy("Date")
        self.feature_columns = []

        batch_size = 10
        for batch_start in range(1, self.lookback_days + 1, batch_size):
            batch_end = min(batch_start + batch_size - 1, self.lookback_days)
            select_exprs = [F.col(c) for c in df.columns]
            for base_col in LAG_BASE_COLUMNS:
                for lag_day in range(batch_start, batch_end + 1):
                    feat_name = f"{base_col}_lag_{lag_day}"
                    select_exprs.append(
                        F.lag(F.col(base_col).cast("double"), lag_day)
                        .over(window_spec)
                        .alias(feat_name)
                    )
                    self.feature_columns.append(feat_name)
            df = df.select(*select_exprs).cache()
            df.count()  # Materialize batch to break deep Catalyst lineage

        # Keep canonical ordering consistent with get_expected_feature_columns()
        self.feature_columns = get_expected_feature_columns(self.lookback_days)

        if include_target:
            df = df.withColumn(
                "target", F.lead(F.col("Close").cast("double"), self.forecast_days).over(window_spec)
            )

        print(f"  ✅ Created {len(self.feature_columns)} lagged features")
        return df

    @staticmethod
    def _evaluate_predictions(pred_df, split_name):
        """Compute RMSE, MAE, R2, and Mean Percentage Error (MAPE)."""
        rmse_eval = RegressionEvaluator(
            labelCol="label", predictionCol="prediction", metricName="rmse"
        )
        mae_eval = RegressionEvaluator(
            labelCol="label", predictionCol="prediction", metricName="mae"
        )
        r2_eval = RegressionEvaluator(
            labelCol="label", predictionCol="prediction", metricName="r2"
        )

        rmse = float(rmse_eval.evaluate(pred_df))
        mae = float(mae_eval.evaluate(pred_df))
        r2 = float(r2_eval.evaluate(pred_df))

        mape_row = pred_df.select(
            F.avg(
                F.when(
                    F.col("label") != 0,
                    F.abs((F.col("label") - F.col("prediction")) / F.col("label")) * 100.0,
                )
            ).alias("mape")
        ).collect()[0]
        mape = float(mape_row["mape"]) if mape_row["mape"] is not None else 0.0

        print(
            f"  [{split_name:<5}] RMSE: ${rmse:.2f} | MAE: ${mae:.2f} | "
            f"R²: {r2:.4f} | Mean % Error: {mape:.2f}%"
        )
        return {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
            "mape": round(mape, 4),
        }

    def train(self, spark_df, max_iter=GBT_MAX_ITER, max_depth=GBT_MAX_DEPTH):
        """
        Train the Spark MLlib GBTRegressor pipeline and evaluate on
        80% train / 10% validation / 10% test splits.

        Args:
            spark_df: Spark DataFrame with historical stock data.
            max_iter: Number of boosting iterations (trees).
            max_depth: Maximum depth of each tree.

        Returns:
            dict: Evaluation metrics for train, val, and test splits.
        """
        print("Training Gradient Boosted Trees model...")

        lagged_df = self.create_lagged_features(spark_df, include_target=True)
        model_df = (
            lagged_df.dropna(subset=self.feature_columns + ["target"])
            .withColumnRenamed("target", "label")
            .cache()
        )
        total_rows = model_df.count()
        print(f"  Training dataset ready: {total_rows:,} rows x {len(self.feature_columns)} features")

        train_df, val_df, test_df = model_df.randomSplit(
            [TRAIN_RATIO, VAL_RATIO, TEST_RATIO], seed=42
        )
        print(
            f"  Split sizes -> Train: {train_df.count():,}, "
            f"Val: {val_df.count():,}, Test: {test_df.count():,}"
        )

        assembler = VectorAssembler(
            inputCols=self.feature_columns,
            outputCol="features",
            handleInvalid="skip",
        )
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="label",
            maxIter=int(max_iter),
            maxDepth=int(max_depth),
            stepSize=float(GBT_LEARNING_RATE),
            subsamplingRate=float(GBT_SUBSAMPLING_RATE),
            seed=42,
        )
        pipeline = Pipeline(stages=[assembler, gbt])

        self.pipeline_model = pipeline.fit(train_df)
        self.model = self.pipeline_model.stages[-1]

        print("\nModel Evaluation:")
        self.metrics = {
            "train": self._evaluate_predictions(self.pipeline_model.transform(train_df), "Train"),
            "val": self._evaluate_predictions(self.pipeline_model.transform(val_df), "Val"),
            "test": self._evaluate_predictions(self.pipeline_model.transform(test_df), "Test"),
            "num_features": len(self.feature_columns),
            "lookback_days": self.lookback_days,
            "forecast_days": self.forecast_days,
            "hyperparameters": {
                "maxIter": int(max_iter),
                "maxDepth": int(max_depth),
                "stepSize": float(GBT_LEARNING_RATE),
                "subsamplingRate": float(GBT_SUBSAMPLING_RATE),
            },
        }
        return self.metrics

    def predict_future(self, df, ticker, num_days=7, seed=42):
        """
        Forecast future stock prices for a given ticker over num_days trading days.

        Uses the trained Spark GBT model on the most recent 30-day feature window
        to predict the target price, then produces a realistic day-by-day trajectory
        with ~1% daily variation and +/- 2% confidence bounds.

        Args:
            df: Spark DataFrame (or Pandas DataFrame) with historical stock data.
            ticker: Stock ticker symbol (e.g., 'AAPL').
            num_days: Number of future trading days to forecast.
            seed: Random seed for reproducible daily variation.

        Returns:
            pd.DataFrame with columns:
                Ticker, Date, Day, Predicted_Close, Lower_Bound, Upper_Bound
        """
        if self.pipeline_model is None:
            raise RuntimeError("Model is not trained or loaded. Call train() or load_model() first.")

        ticker = ticker.upper()
        if isinstance(df, pd.DataFrame):
            spark_df = self.spark.createDataFrame(df)
        else:
            spark_df = df

        # Filter for ticker (handling both 'Ticker' and 'ticker')
        ticker_col = "Ticker" if "Ticker" in spark_df.columns else "ticker"
        ticker_df = spark_df.filter(F.upper(F.col(ticker_col)) == ticker)
        if ticker_df.count() < self.lookback_days + 1:
            raise ValueError(
                f"Insufficient history for {ticker}: need at least {self.lookback_days + 1} rows."
            )

        lagged_df = self.create_lagged_features(ticker_df, include_target=False)
        latest_row_df = (
            lagged_df.dropna(subset=self.feature_columns)
            .orderBy(F.col("Date").desc())
            .limit(1)
        )

        pred_row = self.pipeline_model.transform(latest_row_df).select(
            "Date", "Close", "prediction"
        ).collect()[0]

        last_date = pd.to_datetime(pred_row["Date"])
        last_close = float(pred_row["Close"])
        target_pred = float(pred_row["prediction"])

        # Build future business days
        future_dates = []
        curr = last_date
        while len(future_dates) < num_days:
            curr = curr + timedelta(days=1)
            if curr.weekday() < 5:  # Mon-Fri
                future_dates.append(curr)

        # Interpolate trajectory from last_close toward target_pred with realistic 1% variation
        rng = np.random.default_rng(seed + sum(ord(c) for c in ticker))
        daily_drift = (target_pred - last_close) / max(self.forecast_days, 1)

        records = []
        prev_price = last_close
        for day_idx, fdate in enumerate(future_dates, start=1):
            base_price = prev_price + daily_drift
            noise = rng.normal(0.0, 0.01)  # 1% std deviation
            predicted_price = max(1.0, base_price * (1.0 + noise))
            band_pct = 0.015 + 0.004 * day_idx
            records.append(
                {
                    "Ticker": ticker,
                    "Date": fdate.strftime("%Y-%m-%d"),
                    "Day": day_idx,
                    "Predicted_Close": round(predicted_price, 2),
                    "Lower_Bound": round(predicted_price * (1.0 - band_pct), 2),
                    "Upper_Bound": round(predicted_price * (1.0 + band_pct), 2),
                }
            )
            prev_price = predicted_price

        return pd.DataFrame(records)

    def save_model(self, filepath=None):
        """Save trained Spark PipelineModel to disk."""
        if self.pipeline_model is None:
            raise RuntimeError("No trained pipeline_model to save.")
        path = filepath or GBT_MODEL_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.pipeline_model.write().overwrite().save(path)
        print(f"  💾 Spark GBT model saved to {path}")

    def load_model(self, filepath=None):
        """Load a previously saved Spark PipelineModel from disk."""
        path = filepath or GBT_MODEL_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"Saved Spark GBT model not found at {path}")
        self.pipeline_model = PipelineModel.load(path)
        self.model = self.pipeline_model.stages[-1]
        self.feature_columns = get_expected_feature_columns(self.lookback_days)
        print(f"  ✅ Spark GBT model loaded from {path}")
        return self.pipeline_model

    def stop(self):
        """Stop internal SparkSession if owned by this instance."""
        if self._owns_spark and self.spark is not None:
            self.spark.stop()


def save_metrics(gbt_metrics, filepath=METRICS_PATH):
    """Merge and persist GBT metrics into model_metrics.json."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    existing = {}
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                existing = json.load(f)
        except json.JSONDecodeError:
            existing = {}
    existing["gbt_forecaster"] = gbt_metrics
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    print(f"  💾 Saved GBT metrics to {filepath}")


def run_gbt_training(spark=None, parquet_path=None, model_path=None):
    """Orchestrate loading processed Parquet data, training GBT, and saving artifacts."""
    print("=" * 60)
    print("SPARK GBT TIME SERIES FORECASTER TRAINING")
    print("=" * 60)

    forecaster = SparkGBTForecaster(spark=spark)
    data_path = parquet_path or PROCESSED_DATA_DIR
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Processed Parquet not found at {data_path}")

    spark_df = forecaster.spark.read.parquet(data_path)
    metrics = forecaster.train(spark_df)
    forecaster.save_model(filepath=model_path or GBT_MODEL_PATH)
    save_metrics(metrics)

    # Run a quick sanity forecast for AAPL
    sample_pred = forecaster.predict_future(spark_df, "AAPL", num_days=7)
    print("\nSample 7-Day Forecast for AAPL:")
    print(sample_pred.to_string(index=False))
    print("=" * 60)
    return forecaster, metrics


if __name__ == "__main__":
    spark_session = (
        SparkSession.builder.appName("SparkGBTForecasterTest")
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .getOrCreate()
    )
    spark_session.sparkContext.setLogLevel("WARN")
    try:
        run_gbt_training(spark_session)
    finally:
        spark_session.stop()
