"""
Configuration settings for the AI-Powered Financial Analysis Platform.

Centralizes project paths, data collection defaults, feature engineering
windows, Spark settings, ML hyperparameters, and Ollama LLM settings.
Sensitive values should be provided via environment variables.
"""

import os
import requests

# ============================================================================
# PROJECT PATHS
# ============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
STOCK_DATA_DIR = os.path.join(DATA_DIR, "stock_data")
SEC_DATA_DIR = os.path.join(DATA_DIR, "sec_filings")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed_stocks.parquet")
DB_PATH = os.path.join(DATA_DIR, "financial_data.db")
MODEL_DIR = os.path.join(DATA_DIR, "models")
GBT_MODEL_PATH = os.path.join(MODEL_DIR, "spark_gbt_forecaster")
CLASSIFIER_MODEL_PATH = os.path.join(MODEL_DIR, "investment_classifier.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "model_metrics.json")
CLASSIFICATION_RESULTS_PATH = os.path.join(MODEL_DIR, "classification_results.json")

# ============================================================================
# DATA COLLECTION SETTINGS
# ============================================================================
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
DEFAULT_START_DATE = "2020-01-01"
DEFAULT_END_DATE = None  # None defaults to today's date at runtime

# ============================================================================
# FEATURE ENGINEERING SETTINGS
# ============================================================================
MA_WINDOWS = [7, 30, 90]
RSI_WINDOW = 14
VOLATILITY_WINDOW = 30
SHARPE_WINDOW = 30

# ============================================================================
# ML TIME SERIES FORECASTING (SPARK GBT) SETTINGS
# ============================================================================
LOOKBACK_DAYS = 30
FORECAST_DAYS = 7
GBT_MAX_ITER = 100
GBT_MAX_DEPTH = 6
GBT_LEARNING_RATE = 0.1
GBT_SUBSAMPLING_RATE = 0.8
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# ============================================================================
# ML INVESTMENT CLASSIFIER (RANDOM FOREST) SETTINGS
# ============================================================================
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 10
RF_RANDOM_STATE = 42

# ============================================================================
# PYSPARK SETTINGS
# ============================================================================
SPARK_APP_NAME = "AIFinancialAnalysisPlatform"
SPARK_DRIVER_MEMORY = os.getenv("SPARK_DRIVER_MEMORY", "4g")
SPARK_EXECUTOR_MEMORY = os.getenv("SPARK_EXECUTOR_MEMORY", "4g")

# ============================================================================
# OLLAMA / LLM SETTINGS
# ============================================================================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

# ============================================================================
# STREAMLIT PORTS
# ============================================================================
DASHBOARD_PORT = int(os.getenv("DASHBOARD_PORT", "8501"))
CHATBOT_PORT = int(os.getenv("CHATBOT_PORT", "8502"))


def ensure_directories():
    """Create all required data and model directories if they do not exist."""
    for directory in [DATA_DIR, STOCK_DATA_DIR, SEC_DATA_DIR, MODEL_DIR]:
        os.makedirs(directory, exist_ok=True)


def check_ollama_connection(timeout=3):
    """Check whether the local Ollama server is reachable."""
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/version", timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


def validate_config():
    """Validate directories and runtime services."""
    ensure_directories()
    if check_ollama_connection():
        print(f"✅ Ollama is running at {OLLAMA_HOST} (model: {OLLAMA_MODEL})")
    else:
        print(
            f"⚠️  Ollama is not reachable at {OLLAMA_HOST}. "
            "Chatbot will use built-in financial fallback until Ollama is started."
        )
    print(f"📁 Base directory: {BASE_DIR}")
    print(f"📊 Default tickers: {', '.join(DEFAULT_TICKERS)}")
    print("✅ Configuration validated!")
    return True


if __name__ == "__main__":
    validate_config()
