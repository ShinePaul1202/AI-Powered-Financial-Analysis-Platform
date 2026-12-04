
"""
Main Pipeline Orchestrator
AI-Powered Financial Analysis Platform

Run from the project root:
    python main.py
"""

import os
import sys
import subprocess

from pyspark.sql import SparkSession

from config.config import (
    BASE_DIR,
    SPARK_APP_NAME,
    PROCESSED_PARQUET_PATH,
    GBT_MODEL_PATH,
    CLASSIFIER_MODEL_PATH,
    DASHBOARD_PORT,
    CHATBOT_PORT,
)

from data_collection.stock_downloader import run_data_collection
from preprocessing.spark_preprocessor import run_preprocessing
from sql_interface.database_manager import run_database_setup
from ml_models.spark_gbt_forecaster import run_forecasting
from ml_models.investment_classifier import run_classification


def initialize_spark():
    """Create a resource-conscious Spark session."""

    print("\nInitializing Spark session...")

    spark = (
        SparkSession.builder
        .appName(SPARK_APP_NAME)
        .master("local[1]")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.default.parallelism", "1")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")
    print("Spark session initialized.")

    return spark


def stop_spark(spark):
    """Stop Spark safely."""
    if spark is not None:
        try:
            spark.stop()
            print("\nSpark session stopped.")
        except Exception as exc:
            print(f"Warning while stopping Spark: {exc}")


def confirm_model_training():
    """Ask before replacing existing trained models."""

    existing_models = (
        os.path.exists(GBT_MODEL_PATH)
        or os.path.exists(CLASSIFIER_MODEL_PATH)
    )

    if existing_models:
        print("\nExisting trained model files were found.")
        answer = input(
            "Training will overwrite existing models. Continue? (y/n): "
        ).strip().lower()

        return answer == "y"

    return True


def launch_streamlit_app(script_path, port, app_name):
    """Launch a Streamlit application in a separate process."""

    full_path = os.path.join(BASE_DIR, script_path)

    if not os.path.exists(full_path):
        print(f"Error: {app_name} file not found: {full_path}")
        return

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        full_path,
        "--server.port",
        str(port),
    ]

    print(f"\nLaunching {app_name}...")
    print(f"Address: http://localhost:{port}")

    try:
        subprocess.Popen(command, cwd=BASE_DIR)
        print(f"{app_name} launch command submitted.")
    except Exception as exc:
        print(f"Could not launch {app_name}: {exc}")


def run_preprocessing_stage(spark):
    """Run the PySpark preprocessing stage."""

    print("\nStarting preprocessing...")
    run_preprocessing(spark)
    print("\nPreprocessing completed.")


def run_training_stage(spark):
    """Train both forecasting and classification models."""

    if not confirm_model_training():
        print("\nModel training cancelled.")
        return

    print("\nTraining GBT forecasting model...")
    run_forecasting(spark)

    print("\nTraining investment classification model...")
    run_classification()

    print("\nBoth model training stages completed.")


def run_complete_pipeline():
    """Run data collection through model training."""

    spark = None

    try:
        print("\n" + "=" * 60)
        print("RUNNING COMPLETE FINANCIAL ANALYSIS PIPELINE")
        print("=" * 60)

        # Step 1: Data collection
        print("\nSTEP 1: DATA COLLECTION")
        run_data_collection()

        # Step 2: Preprocessing
        print("\nSTEP 2: DATA PREPROCESSING")
        spark = initialize_spark()
        run_preprocessing_stage(spark)

        # Step 3: Database setup
        print("\nSTEP 3: DATABASE SETUP")
        run_database_setup()

        # Step 4: Model training
        print("\nSTEP 4: MODEL TRAINING")

        if confirm_model_training():
            run_forecasting(spark)
            run_classification()
        else:
            print("Model training skipped.")

        print("\nComplete pipeline stages finished.")

    finally:
        stop_spark(spark)


def show_menu():
    """Display the main menu."""

    print("\n" + "=" * 60)
    print("AI-POWERED FINANCIAL ANALYSIS PLATFORM")
    print("=" * 60)

    print("1. Data Collection")
    print("2. Data Preprocessing")
    print("3. Database Setup")
    print("4. Train ML Models")
    print("5. Run Advanced Chatbot")
    print("6. Run Dashboard")
    print("7. Run Complete Pipeline")
    print("0. Exit")

    print("=" * 60)


def main():
    """Main menu and application controller."""

    while True:
        show_menu()

        choice = input("\nEnter your choice (0-7): ").strip()

        try:

            if choice == "1":
                run_data_collection()

            elif choice == "2":
                spark = None
                try:
                    spark = initialize_spark()
                    run_preprocessing_stage(spark)
                finally:
                    stop_spark(spark)

            elif choice == "3":
                run_database_setup()

            elif choice == "4":
                if confirm_model_training():
                    spark = None
                    try:
                        spark = initialize_spark()
                        print("\nTraining GBT forecasting model...")
                        run_forecasting(spark)

                        print("\nTraining investment classification model...")
                        run_classification()

                        print("\nBoth model training stages completed.")
                    finally:
                        stop_spark(spark)
                else:
                    print("\nModel training cancelled.")

            elif choice == "5":
                launch_streamlit_app(
                    "chatbot/ai_prediction_chatbot.py",
                    CHATBOT_PORT,
                    "Advanced AI Chatbot",
                )

            elif choice == "6":
                launch_streamlit_app(
                    "dashboard/dashboard_app.py",
                    DASHBOARD_PORT,
                    "Financial Analysis Dashboard",
                )

            elif choice == "7":
                run_complete_pipeline()

            elif choice == "0":
                print("\nExiting Financial Analysis Platform.")
                break

            else:
                print("\nInvalid choice. Please enter a number from 0 to 7.")

        except KeyboardInterrupt:
            print("\nOperation interrupted by user.")

        except Exception as exc:
            print(f"\nAn error occurred: {exc}")
            print("Please check the error and try again.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nApplication interrupted by user.")
