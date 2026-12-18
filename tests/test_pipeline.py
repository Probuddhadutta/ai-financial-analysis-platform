"""
Unit and Integration Tests for the AI-Powered Financial Analysis Platform.

Task 8 (10 points):
Tests:
1. Data collection & validation (StockDownloader)
2. PySpark preprocessing & feature engineering (SparkPreprocessor)
3. SQLite database schema, loading & queries (DatabaseManager)
4. Spark GBT lagged features, training & forecasting (SparkGBTForecaster)
5. Random Forest investment classification (InvestmentClassifier)
6. Chatbot NLP intent detection & Matplotlib graph generation
7. End-to-end mini pipeline integration test

Run with:
    pytest tests/test_pipeline.py -v
"""

import base64
import os
import sys
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chatbot.ai_prediction_chatbot import AIPredictionChatbot
from data_collection.stock_downloader import StockDownloader
from ml_models.investment_classifier import FEATURE_COLUMNS, InvestmentClassifier
from ml_models.spark_gbt_forecaster import SparkGBTForecaster
from preprocessing.spark_preprocessor import OUTPUT_COLUMNS, SparkPreprocessor
from sql_interface.database_manager import DatabaseManager


@pytest.fixture(scope="module")
def spark():
    """Shared SparkSession for all PySpark unit tests."""
    session = (
        SparkSession.builder.appName("TestFinancialPipeline")
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


def make_synthetic_stock_df(ticker="AAPL", n_days=260, start_price=150.0, seed=42):
    """Create a realistic synthetic OHLCV DataFrame for deterministic unit tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    returns = rng.normal(0.0008, 0.015, size=n_days)
    closes = start_price * np.cumprod(1.0 + returns)
    opens = closes * (1.0 + rng.normal(0.0, 0.004, size=n_days))
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.002, 0.015, size=n_days))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.002, 0.015, size=n_days))
    volumes = rng.integers(20_000_000, 90_000_000, size=n_days)

    return pd.DataFrame(
        {
            "Ticker": ticker,
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": np.round(opens, 2),
            "High": np.round(highs, 2),
            "Low": np.round(lows, 2),
            "Close": np.round(closes, 2),
            "Volume": volumes,
        }
    )


# ============================================================================
# 1. DATA COLLECTION TESTS
# ============================================================================
class TestDataCollection:
    def test_validate_data_passes_valid_df(self, tmp_path):
        downloader = StockDownloader(tickers=["AAPL"], output_dir=str(tmp_path))
        sample = {"AAPL": make_synthetic_stock_df("AAPL", n_days=250)}
        assert downloader.validate_data(sample) is True

    def test_validate_data_fails_short_or_negative(self, tmp_path):
        downloader = StockDownloader(tickers=["AAPL"], output_dir=str(tmp_path))
        short_df = make_synthetic_stock_df("AAPL", n_days=50)
        assert downloader.validate_data({"AAPL": short_df}) is False

        bad_df = make_synthetic_stock_df("AAPL", n_days=220)
        bad_df.loc[5, "Close"] = -10.0
        assert downloader.validate_data({"AAPL": bad_df}) is False

    def test_save_to_csv_creates_files(self, tmp_path):
        downloader = StockDownloader(tickers=["AAPL", "MSFT"], output_dir=str(tmp_path))
        data = {
            "AAPL": make_synthetic_stock_df("AAPL", n_days=220, seed=1),
            "MSFT": make_synthetic_stock_df("MSFT", n_days=220, seed=2),
        }
        paths = downloader.save_to_csv(data)
        assert len(paths) == 2
        for p in paths:
            assert os.path.exists(p)
            loaded = pd.read_csv(p)
            assert len(loaded) == 220


# ============================================================================
# 2. PREPROCESSING TESTS
# ============================================================================
class TestSparkPreprocessing:
    def test_feature_engineering_and_parquet(self, spark, tmp_path):
        csv_dir = tmp_path / "stock_data"
        parquet_dir = tmp_path / "processed.parquet"
        csv_dir.mkdir()

        make_synthetic_stock_df("AAPL", n_days=220, seed=10).to_csv(
            csv_dir / "AAPL_stock_data.csv", index=False
        )
        make_synthetic_stock_df("MSFT", n_days=220, seed=20).to_csv(
            csv_dir / "MSFT_stock_data.csv", index=False
        )

        prep = SparkPreprocessor(spark=spark)
        raw_df = prep.load_csv_files(input_dir=str(csv_dir))
        processed_df = prep.preprocess(raw_df)

        assert processed_df.columns == OUTPUT_COLUMNS
        assert processed_df.count() == 440

        pdf = processed_df.toPandas()
        assert pdf["RSI"].between(0.0, 100.0).all()
        assert not pdf.isnull().any().any()

        prep.save_to_parquet(processed_df, output_path=str(parquet_dir))
        assert os.path.exists(parquet_dir)


# ============================================================================
# 3. DATABASE TESTS
# ============================================================================
class TestDatabaseManager:
    def test_sqlite_load_and_queries(self, spark, tmp_path):
        csv_dir = tmp_path / "csv"
        parquet_dir = tmp_path / "parquet"
        db_file = tmp_path / "test_financial.db"
        csv_dir.mkdir()

        make_synthetic_stock_df("AAPL", n_days=220, seed=3).to_csv(
            csv_dir / "AAPL_stock_data.csv", index=False
        )
        make_synthetic_stock_df("TSLA", n_days=220, seed=4).to_csv(
            csv_dir / "TSLA_stock_data.csv", index=False
        )

        prep = SparkPreprocessor(spark=spark)
        proc_df = prep.preprocess(prep.load_csv_files(str(csv_dir)))
        prep.save_to_parquet(proc_df, str(parquet_dir))

        db = DatabaseManager(db_path=str(db_file))
        inserted = db.load_from_parquet(str(parquet_dir))
        assert inserted == 440

        aapl_last10 = db.get_stock_data("AAPL", days=10)
        assert len(aapl_last10) == 10
        assert aapl_last10["date"].is_monotonic_increasing

        latest = db.get_latest_prices()
        assert set(latest["ticker"]) == {"AAPL", "TSLA"}


# ============================================================================
# 4. ML MODELS TESTS
# ============================================================================
class TestMLModels:
    def test_spark_gbt_forecaster_pipeline(self, spark, tmp_path):
        csv_dir = tmp_path / "csv"
        csv_dir.mkdir()
        make_synthetic_stock_df("AAPL", n_days=250, seed=7).to_csv(
            csv_dir / "AAPL_stock_data.csv", index=False
        )
        make_synthetic_stock_df("MSFT", n_days=250, seed=8).to_csv(
            csv_dir / "MSFT_stock_data.csv", index=False
        )

        prep = SparkPreprocessor(spark=spark)
        proc_df = prep.preprocess(prep.load_csv_files(str(csv_dir)))

        forecaster = SparkGBTForecaster(spark=spark, lookback_days=30, forecast_days=7)
        metrics = forecaster.train(proc_df, max_iter=10, max_depth=4)

        assert len(forecaster.feature_columns) == 150
        assert "test" in metrics and "r2" in metrics["test"]

        pred_df = forecaster.predict_future(proc_df, "AAPL", num_days=7)
        assert len(pred_df) == 7
        assert {"Ticker", "Date", "Predicted_Close", "Lower_Bound", "Upper_Bound"}.issubset(
            pred_df.columns
        )
        assert (pred_df["Predicted_Close"] > 0).all()

    def test_investment_classifier_17_features(self, spark, tmp_path):
        csv_dir = tmp_path / "csv"
        csv_dir.mkdir()
        for idx, sym in enumerate(["AAPL", "MSFT", "GOOGL"], start=1):
            make_synthetic_stock_df(sym, n_days=250, seed=100 + idx).to_csv(
                csv_dir / f"{sym}_stock_data.csv", index=False
            )

        prep = SparkPreprocessor(spark=spark)
        pdf = prep.preprocess(prep.load_csv_files(str(csv_dir))).toPandas()

        clf = InvestmentClassifier(n_estimators=30, max_depth=6)
        assert len(FEATURE_COLUMNS) == 17

        metrics = clf.train(pdf)
        assert metrics["num_features"] == 17
        assert 0.0 <= metrics["accuracy"] <= 1.0

        results = clf.predict(pdf)
        assert len(results) == 3
        assert results["composite_score"].between(0.0, 10.0).all()
        assert set(results["predicted_class"]).issubset({"High", "Medium", "Low"})


# ============================================================================
# 5. CHATBOT & INTEGRATION TESTS
# ============================================================================
class TestChatbotAndIntegration:
    def test_intent_detection(self):
        r1 = AIPredictionChatbot.detect_intent("Predict AAPL next 10 days")
        assert r1["intent"] == "prediction"
        assert r1["ticker"] == "AAPL"
        assert r1["num_days"] == 10

        r2 = AIPredictionChatbot.detect_intent("Show TSLA data")
        assert r2["intent"] == "data"
        assert r2["ticker"] == "TSLA"

        r3 = AIPredictionChatbot.detect_intent("What is RSI?")
        assert r3["intent"] == "chat"

    def test_end_to_end_chatbot_prediction_graph(self, spark, tmp_path):
        csv_dir = tmp_path / "csv"
        parquet_dir = tmp_path / "parquet"
        db_file = tmp_path / "e2e.db"
        csv_dir.mkdir()

        make_synthetic_stock_df("AAPL", n_days=220, seed=99).to_csv(
            csv_dir / "AAPL_stock_data.csv", index=False
        )

        prep = SparkPreprocessor(spark=spark)
        proc_df = prep.preprocess(prep.load_csv_files(str(csv_dir)))
        prep.save_to_parquet(proc_df, str(parquet_dir))

        db = DatabaseManager(db_path=str(db_file))
        db.load_from_parquet(str(parquet_dir))

        bot = AIPredictionChatbot(db_path=str(db_file), model_path=str(tmp_path / "no_model"))
        resp = bot.get_response("Predict AAPL next 7 days")

        assert resp["intent"] == "prediction"
        assert resp["ticker"] == "AAPL"
        assert resp["dataframe"] is not None and len(resp["dataframe"]) == 7
        assert resp["image_base64"] is not None
        decoded = base64.b64decode(resp["image_base64"])
        assert decoded[:8] == b"\x89PNG\r\n\x1a\n"
