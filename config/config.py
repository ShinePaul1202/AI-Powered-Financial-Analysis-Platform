"""
Configuration settings for the AI-Powered Financial Analysis Platform

STUDENT TASK:
- Review all configuration settings
- Modify paths if needed for your system
- Add any additional configuration you need
- DO NOT hardcode sensitive information (API keys, passwords)
"""

"""
Configuration settings for the AI-Powered Financial Analysis Platform
"""

import os
from datetime import datetime, timedelta

# ============================================================================
# PROJECT PATHS
# ============================================================================

# Main project directory (the folder that contains main.py)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data directories
DATA_DIR = os.path.join(BASE_DIR, "data")
STOCK_DATA_DIR = os.path.join(DATA_DIR, "stock_data")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# Other directories
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Key output files required by the assignment
PROCESSED_PARQUET_PATH = os.path.join(DATA_DIR, "processed_stocks.parquet")
DATABASE_PATH = os.path.join(DATA_DIR, "financial_data.db")
DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

# Saved model locations
GBT_MODEL_PATH = os.path.join(MODEL_DIR, "spark_gbt_model")
CLASSIFIER_MODEL_PATH = os.path.join(MODEL_DIR, "investment_classifier.pkl")

# Create required directories if they do not exist
for directory in [DATA_DIR, STOCK_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, LOG_DIR]:
    os.makedirs(directory, exist_ok=True)


# ============================================================================
# STOCK DATA SETTINGS
# ============================================================================

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]

# Approximately five years of history, ending today
DEFAULT_START_DATE = (datetime.now() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")
DEFAULT_END_DATE = datetime.now().strftime("%Y-%m-%d")

# Data validation rules (used by stock_downloader.py)
MIN_ROWS = 200
MAX_DAILY_CHANGE = 0.50  # flag daily moves above 50%


# ============================================================================
# FEATURE ENGINEERING SETTINGS
# ============================================================================

MA_WINDOWS = [7, 30, 90]
RSI_PERIOD = 14
RSI_WINDOW = 14
VOLATILITY_WINDOW = 30


# ============================================================================
# MACHINE LEARNING SETTINGS
# ============================================================================

RANDOM_STATE = 42

# Time series forecasting (Spark GBT)
LOOKBACK_DAYS = 30        # 30 lags x 5 columns = 150 features
LAG_COLUMNS = ["Close", "Open", "High", "Low", "Volume"]
FORECAST_HORIZON = 7      # target = Close price 7 days ahead
FORECAST_DAYS = 7         # default number of days for predict_future()
PREDICTION_NOISE_STD = 0.01  # ~1% variation between predicted days

GBT_MAX_ITER = 100
GBT_MAX_DEPTH = 6
GBT_STEP_SIZE = 0.1
GBT_SUBSAMPLING_RATE = 0.8

# Chronological split: 80% train / 10% validation / 10% test
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Classification (Random Forest)
RF_N_ESTIMATORS = 100
HIGH_SCORE_THRESHOLD = 7
MEDIUM_SCORE_THRESHOLD = 4


# ============================================================================
# SPARK SETTINGS
# ============================================================================

SPARK_APP_NAME = "FinancialAnalysisPlatform"
SPARK_MASTER = "local[*]"
SPARK_DRIVER_MEMORY = "4g"   # use "2g" if your PC has 8 GB RAM


# ============================================================================
# OLLAMA / LLM SETTINGS
# ============================================================================

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"


# ============================================================================
# APPLICATION SETTINGS
# ============================================================================

APP_TITLE = "AI-Powered Financial Analysis Platform"
DASHBOARD_PORT = 8501
CHATBOT_PORT = 8502


# ============================================================================
# SELF-CHECK (python -m config.config)
# ============================================================================

def check_ollama():
    """Return True if the Ollama server answers. Never raises."""
    try:
        import requests
        r = requests.get(f"{OLLAMA_HOST}/api/version", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


if __name__ == "__main__":
    print("Base directory   :", BASE_DIR)
    print("Stock data dir   :", STOCK_DATA_DIR)
    print("Parquet path     :", PROCESSED_PARQUET_PATH)
    print("Database path    :", DATABASE_PATH)
    print("Tickers          :", DEFAULT_TICKERS)
    print("Date range       :", DEFAULT_START_DATE, "to", DEFAULT_END_DATE)
    print("Ollama running   :", "yes" if check_ollama() else "no (not set up yet, that is OK for now)")
    print("Configuration loaded successfully")
