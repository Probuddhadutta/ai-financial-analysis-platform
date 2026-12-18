"""
Main Pipeline Orchestrator - AI-Powered Financial Analysis Platform.

Interactive menu and CLI entry point for running every stage of the platform:
    1. Data Collection (Yahoo Finance -> CSV)
    2. Preprocessing (PySpark -> Parquet)
    3. Database Setup (Parquet -> SQLite)
    4. Train ML Models (Spark GBT Forecaster + Random Forest Classifier)
    5. Run AI Chatbot (Streamlit on port 8502)
    6. Run Dashboard (Streamlit on port 8501)
    7. Run Complete Pipeline (Steps 1-4 end-to-end)
    8. Run Test Suite (pytest)

Usage:
    python main.py              # Interactive menu
    python main.py --all        # Run full pipeline non-interactively
    python main.py --test       # Run pytest suite
"""

import argparse
import os
import subprocess
import sys
from pyspark.sql import SparkSession

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import (
    BASE_DIR,
    CHATBOT_PORT,
    DASHBOARD_PORT,
    SPARK_APP_NAME,
    SPARK_DRIVER_MEMORY,
    SPARK_EXECUTOR_MEMORY,
    ensure_directories,
    validate_config,
)
from data_collection.stock_downloader import run_data_collection
from ml_models.investment_classifier import run_investment_classification
from ml_models.spark_gbt_forecaster import run_gbt_training
from preprocessing.spark_preprocessor import run_preprocessing
from sql_interface.database_manager import run_database_setup


def initialize_spark():
    """Create and configure a local PySpark SparkSession."""
    print("\nInitializing Spark session...")
    spark = (
        SparkSession.builder.appName(SPARK_APP_NAME)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.executor.memory", SPARK_EXECUTOR_MEMORY)
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    print(f"  ✅ Spark {spark.version} session ready")
    return spark


def run_complete_pipeline():
    """Execute Tasks 1 through 5 sequentially."""
    print("\n🚀 Running Complete End-to-End Pipeline (Steps 1–4)...")
    ensure_directories()

    # Step 1: Data Collection
    run_data_collection()

    # Step 2: PySpark Preprocessing & Step 4a: Spark GBT Training (shared SparkSession)
    spark = initialize_spark()
    try:
        run_preprocessing(spark=spark)
        run_database_setup()
        run_gbt_training(spark=spark)
    finally:
        spark.stop()
        print("  🛑 Spark session stopped.")

    # Step 4b: Random Forest Investment Classifier
    run_investment_classification()
    print("\n🎉 Complete pipeline finished successfully!")


def launch_streamlit(script_rel_path, port):
    """Launch a Streamlit app on the requested port."""
    script_path = os.path.join(BASE_DIR, script_rel_path)
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        script_path,
        "--server.port",
        str(port),
    ]
    print(f"\n🌐 Starting Streamlit: {' '.join(cmd)}")
    subprocess.run(cmd, check=False)


def run_tests():
    """Execute the pytest unit and integration test suite."""
    test_path = os.path.join(BASE_DIR, "tests", "test_pipeline.py")
    cmd = [sys.executable, "-m", "pytest", test_path, "-v"]
    print(f"\n🧪 Running tests: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    return result.returncode


def print_menu():
    """Print the interactive pipeline menu."""
    print("\n" + "=" * 60)
    print("  AI-POWERED FINANCIAL ANALYSIS PLATFORM")
    print("=" * 60)
    print("  1. Data Collection (Yahoo Finance -> CSV)")
    print("  2. Preprocessing & Feature Engineering (PySpark -> Parquet)")
    print("  3. Database Setup (Parquet -> SQLite)")
    print("  4. Train ML Models (Spark GBT Forecaster + RF Classifier)")
    print(f"  5. Run AI Prediction Chatbot (http://localhost:{CHATBOT_PORT})")
    print(f"  6. Run Interactive Dashboard (http://localhost:{DASHBOARD_PORT})")
    print("  7. Run Complete Pipeline (Steps 1–4)")
    print("  8. Run Unit & Integration Tests (pytest)")
    print("  0. Exit")
    print("=" * 60)


def main():
    """Main entry point supporting CLI flags and interactive menu."""
    parser = argparse.ArgumentParser(
        description="AI-Powered Financial Analysis Platform Pipeline Orchestrator"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run the full pipeline (data collection, preprocessing, SQLite, ML training)",
    )
    parser.add_argument("--collect", action="store_true", help="Run Task 1: Data Collection")
    parser.add_argument("--preprocess", action="store_true", help="Run Task 2: Preprocessing")
    parser.add_argument("--db", action="store_true", help="Run Task 3: SQLite Setup")
    parser.add_argument("--train", action="store_true", help="Run Tasks 4-5: ML Training")
    parser.add_argument("--test", action="store_true", help="Run Task 8: Pytest Suite")
    args = parser.parse_args()

    validate_config()

    if args.all:
        run_complete_pipeline()
        return
    if args.collect:
        run_data_collection()
        return
    if args.preprocess:
        spark = initialize_spark()
        try:
            run_preprocessing(spark=spark)
        finally:
            spark.stop()
        return
    if args.db:
        run_database_setup()
        return
    if args.train:
        spark = initialize_spark()
        try:
            run_gbt_training(spark=spark)
        finally:
            spark.stop()
        run_investment_classification()
        return
    if args.test:
        sys.exit(run_tests())

    # Interactive menu loop
    while True:
        print_menu()
        choice = input("Select an option (0-8): ").strip()

        if choice == "1":
            run_data_collection()
        elif choice == "2":
            spark = initialize_spark()
            try:
                run_preprocessing(spark=spark)
            finally:
                spark.stop()
        elif choice == "3":
            run_database_setup()
        elif choice == "4":
            spark = initialize_spark()
            try:
                run_gbt_training(spark=spark)
            finally:
                spark.stop()
            run_investment_classification()
        elif choice == "5":
            launch_streamlit(os.path.join("chatbot", "ai_prediction_chatbot.py"), CHATBOT_PORT)
        elif choice == "6":
            launch_streamlit(os.path.join("dashboard", "dashboard_app.py"), DASHBOARD_PORT)
        elif choice == "7":
            run_complete_pipeline()
        elif choice == "8":
            run_tests()
        elif choice == "0":
            print("\nGoodbye!")
            break
        else:
            print("❌ Invalid selection. Please choose a number between 0 and 8.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
