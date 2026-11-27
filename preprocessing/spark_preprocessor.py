"""
PySpark Data Preprocessing and Feature Engineering

STUDENT TASK (30 points):
Implement PySpark-based data preprocessing and feature engineering for stock data

LEARNING OBJECTIVES:
- Load data into Spark DataFrames
- Use Window functions for time series features
- Calculate technical indicators (MA, RSI, Volatility)
- Handle missing values
- Save processed data as Parquet

EXPECTED OUTPUT:
- Parquet file: data/processed_stocks.parquet
- Columns: Ticker, Date, Open, High, Low, Close, Volume,
           MA_7, MA_30, MA_90, RSI, Volatility, Daily_Return, Sharpe_Ratio
- ~6270 rows (1254 per ticker × 5 tickers)
"""

import os
import sys
import glob
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    STOCK_DATA_DIR, PROCESSED_DATA_DIR, PROCESSED_PARQUET_PATH,
    MA_WINDOWS, RSI_WINDOW, VOLATILITY_WINDOW
)


class SparkPreprocessor:
    """PySpark-based data preprocessing and feature engineering"""

    def __init__(self, spark=None):
        """
        Initialize preprocessor with Spark session

        Args:
            spark: SparkSession (creates new one if None)
        """
        if spark is None:
            spark = SparkSession.builder \
                .appName("StockPreprocessing") \
                .master("local[*]") \
                .config("spark.driver.memory", "4g") \
                .getOrCreate()
        self.spark = spark
        self.spark.sparkContext.setLogLevel("ERROR")

    def load_csv_files(self):
        """
        Load all stock CSV files into ONE Spark DataFrame

        Returns:
            Spark DataFrame with columns: Ticker, Date, Open, High, Low, Close, Volume
        """
        print("\nLoading CSV files...")

        files = sorted(glob.glob(os.path.join(STOCK_DATA_DIR, "*_stock_data.csv")))
        if not files:
            raise FileNotFoundError(
                f"No *_stock_data.csv files found in {STOCK_DATA_DIR}. Run Task 1 first."
            )
        # Spark prefers forward slashes, even on Windows
        files = [f.replace("\\", "/") for f in files]

        df = self.spark.read.csv(files, header=True, inferSchema=True)

        # Make sure every column has the right type
        df = df.select(
            F.col("Ticker").cast("string").alias("Ticker"),
            F.to_date(F.col("Date")).alias("Date"),
            F.col("Open").cast("double").alias("Open"),
            F.col("High").cast("double").alias("High"),
            F.col("Low").cast("double").alias("Low"),
            F.col("Close").cast("double").alias("Close"),
            F.col("Volume").cast("long").alias("Volume"),
        )

        print(f"  Loaded {len(files)} files, {df.count()} rows")
        return df

    def calculate_moving_averages(self, df, windows=[7, 30, 90]):
        """
        Calculate moving averages using PySpark Window functions

        Args:
            df: Spark DataFrame
            windows: List of window sizes (e.g., [7, 30, 90])

        Returns:
            DataFrame with MA columns added

        FORMULA:
            MA_N = Average of last N closing prices
        """
        print(f"\nCalculating moving averages: {windows}")

        for n in windows:
            w = Window.partitionBy("Ticker").orderBy("Date").rowsBetween(-(n - 1), 0)
            df = df.withColumn(f"MA_{n}", F.avg("Close").over(w))

        print(f"  Created columns: {[f'MA_{n}' for n in windows]}")
        return df

    def calculate_rsi(self, df, window=14):
        """
        Calculate RSI (Relative Strength Index)

        Args:
            df: Spark DataFrame
            window: RSI window size (default: 14)

        Returns:
            DataFrame with RSI column added

        RSI FORMULA:
            Change = Close - Previous Close
            Gain / Loss = positive / negative part of Change
            RS  = Average Gain / Average Loss  (over `window` days)
            RSI = 100 - (100 / (1 + RS))
        """
        print(f"\nCalculating RSI (window={window})...")

        w_order = Window.partitionBy("Ticker").orderBy("Date")
        w_roll = w_order.rowsBetween(-(window - 1), 0)

        # 1. Price change vs previous day
        df = df.withColumn("Change", F.col("Close") - F.lag("Close", 1).over(w_order))

        # 2. Separate gains and losses
        df = df.withColumn("Gain", F.when(F.col("Change") > 0, F.col("Change")).otherwise(0.0))
        df = df.withColumn("Loss", F.when(F.col("Change") < 0, -F.col("Change")).otherwise(0.0))
        # First row of each ticker has no previous close, so it has no change
        df = df.withColumn("Gain", F.when(F.col("Change").isNull(), F.lit(None)).otherwise(F.col("Gain")))
        df = df.withColumn("Loss", F.when(F.col("Change").isNull(), F.lit(None)).otherwise(F.col("Loss")))

        # 3. Average gain and loss over the rolling window
        df = df.withColumn("Avg_Gain", F.avg("Gain").over(w_roll))
        df = df.withColumn("Avg_Loss", F.avg("Loss").over(w_roll))

        # 4 + 5. RS and RSI (handle Avg_Loss = 0 so we never divide by zero)
        df = df.withColumn(
            "RSI",
            F.when(F.col("Avg_Gain").isNull() | F.col("Avg_Loss").isNull(), F.lit(None))
             .when(F.col("Avg_Loss") == 0,
                   F.when(F.col("Avg_Gain") > 0, F.lit(100.0)).otherwise(F.lit(50.0)))
             .otherwise(100.0 - (100.0 / (1.0 + F.col("Avg_Gain") / F.col("Avg_Loss"))))
        )

        # Drop intermediate columns
        df = df.drop("Change", "Gain", "Loss", "Avg_Gain", "Avg_Loss")

        print("  Created column: RSI")
        return df

    def calculate_volatility(self, df, window=30):
        """
        Calculate rolling volatility (standard deviation of close prices)

        Args:
            df: Spark DataFrame
            window: Volatility window size (default: 30)

        Returns:
            DataFrame with Volatility column added

        FORMULA:
            Volatility = Standard Deviation of Close price over rolling window
        """
        print(f"\nCalculating volatility (window={window})...")

        w = Window.partitionBy("Ticker").orderBy("Date").rowsBetween(-(window - 1), 0)
        df = df.withColumn("Volatility", F.stddev("Close").over(w))

        print("  Created column: Volatility")
        return df

    def calculate_returns(self, df):
        """
        Calculate daily returns and Sharpe ratio

        Args:
            df: Spark DataFrame

        Returns:
            DataFrame with Daily_Return and Sharpe_Ratio columns

        DAILY RETURN FORMULA:
            Daily_Return = (Close - Previous Close) / Previous Close

        SHARPE RATIO FORMULA:
            Sharpe_Ratio = Mean(Daily_Return) / Std_Dev(Daily_Return)
            (calculated over a rolling window of VOLATILITY_WINDOW days)
        """
        print(f"\nCalculating returns and Sharpe ratio...")

        w_order = Window.partitionBy("Ticker").orderBy("Date")
        prev_close = F.lag("Close", 1).over(w_order)

        df = df.withColumn("Daily_Return", (F.col("Close") - prev_close) / prev_close)

        w_roll = w_order.rowsBetween(-(VOLATILITY_WINDOW - 1), 0)
        df = df.withColumn(
            "Sharpe_Ratio",
            F.avg("Daily_Return").over(w_roll) / F.stddev("Daily_Return").over(w_roll)
        )

        print(f"  ✅ Created Daily_Return and Sharpe_Ratio columns")
        return df

    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset

        Args:
            df: Spark DataFrame

        Returns:
            DataFrame with missing values handled

        STRATEGY USED:
        1. Drop rows with missing critical values (Open, High, Low, Close, Volume)
        2. The first rows of each ticker have no indicator values (no previous
           day / not enough history). Fill them with neutral values so no rows
           are lost: Daily_Return=0, Volatility=0, Sharpe_Ratio=0, RSI=50.
        """
        print(f"\nHandling missing values...")

        before = df.count()
        df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
        after = df.count()
        print(f"  Dropped {before - after} rows with missing critical values")

        df = df.fillna({
            "RSI": 50.0,
            "Volatility": 0.0,
            "Daily_Return": 0.0,
            "Sharpe_Ratio": 0.0,
        })

        print("  Filled indicator nulls with neutral values")
        return df

    def save_to_parquet(self, df, output_path):
        """
        Save processed data to Parquet format

        Args:
            df: Processed Spark DataFrame
            output_path: Path to save Parquet file
        """
        print(f"\nSaving to Parquet: {output_path}")

        df.write.mode("overwrite").parquet(output_path)

        print(f"✅ Saved processed data to {output_path}")


def run_preprocessing(spark=None):
    """
    Main function to run preprocessing pipeline

    STEPS:
    1. Create SparkPreprocessor instance
    2. Load CSV files
    3. Run preprocessing
    4. Save to Parquet
    5. Show sample data
    """
    print("="*60)
    print("PYSPARK DATA PREPROCESSING")
    print("="*60)

    # 1. Create preprocessor
    preprocessor = SparkPreprocessor(spark)

    # 2. Load CSV files
    df = preprocessor.load_csv_files()

    # 3. Feature engineering
    df = preprocessor.calculate_moving_averages(df, MA_WINDOWS)
    df = preprocessor.calculate_rsi(df, RSI_WINDOW)
    df = preprocessor.calculate_volatility(df, VOLATILITY_WINDOW)
    df = preprocessor.calculate_returns(df)
    df = preprocessor.handle_missing_values(df)

    final_columns = [
        "Ticker", "Date", "Open", "High", "Low", "Close", "Volume",
        "MA_7", "MA_30", "MA_90", "RSI", "Volatility", "Daily_Return", "Sharpe_Ratio"
    ]
    processed_df = df.select(*final_columns).orderBy("Ticker", "Date")
    processed_df = processed_df.cache()

    # 4. Save to Parquet
    preprocessor.save_to_parquet(processed_df, PROCESSED_PARQUET_PATH)

    # 5. Show sample data
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total rows: {processed_df.count()}")
    processed_df.groupBy("Ticker").count().orderBy("Ticker").show()
    processed_df.printSchema()
    processed_df.filter(F.col("Ticker") == "AAPL").orderBy("Date").show(5, truncate=False)

    return processed_df


if __name__ == "__main__":
    """
    Run this file to test your preprocessing

    Usage: python preprocessing/spark_preprocessor.py
    """
    spark = SparkSession.builder \
        .appName("StockPreprocessing") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()

    run_preprocessing(spark)

    spark.stop()