"""
Spark MLlib Gradient Boosted Trees for Time Series Forecasting

STUDENT TASK (35 points):
Implement time series forecasting using Spark MLlib GBT Regressor

LEARNING OBJECTIVES:
- Create lagged features for time series
- Train Gradient Boosted Trees model
- Make multi-step predictions
- Evaluate model performance

EXPECTED OUTPUT:
- Trained model saved to data/models/spark_gbt_forecaster/
- Test R² Score: 0.90+ (90%+ accuracy)
- Test RMSE: $25-40
- Mean % Error: < 10%
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml import Pipeline
from pyspark.sql.functions import col, lag, lead
from pyspark.sql.window import Window
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    MODEL_DIR, LOOKBACK_DAYS, FORECAST_DAYS,
    GBT_MAX_ITER, GBT_MAX_DEPTH, GBT_LEARNING_RATE, GBT_SUBSAMPLING_RATE,
    GBT_MODEL_PATH, LAG_COLUMNS, PREDICTION_NOISE_STD, RANDOM_STATE,
    TRAIN_RATIO, VAL_RATIO, PROCESSED_PARQUET_PATH, SPARK_DRIVER_MEMORY,
)

# The training metrics are saved here so the dashboard can show them later
METRICS_PATH = os.path.join(os.path.dirname(GBT_MODEL_PATH), "gbt_metrics.json")


def select_gbt_blend_weight(labels, gbt_predictions, baseline_predictions):
    """Choose the GBT contribution by validation RMSE, from 0% to 100%."""
    labels = np.asarray(labels, dtype=float)
    gbt_predictions = np.asarray(gbt_predictions, dtype=float)
    baseline_predictions = np.asarray(baseline_predictions, dtype=float)

    if (
        labels.ndim != 1
        or gbt_predictions.ndim != 1
        or baseline_predictions.ndim != 1
        or not labels.size
        or len(labels) != len(gbt_predictions)
        or len(labels) != len(baseline_predictions)
    ):
        raise ValueError("Labels and predictions must be non-empty 1D arrays of equal length")
    if not (
        np.isfinite(labels).all()
        and np.isfinite(gbt_predictions).all()
        and np.isfinite(baseline_predictions).all()
    ):
        raise ValueError("Labels and predictions must contain only finite values")

    weights = np.linspace(0.0, 1.0, 101)
    blended = baseline_predictions[:, None] + weights * (
        gbt_predictions - baseline_predictions
    )[:, None]
    rmse = np.sqrt(np.mean(np.square(labels[:, None] - blended), axis=0))
    return float(weights[int(np.argmin(rmse))])


class SparkGBTForecaster:
    """
    Time Series Forecasting using Spark MLlib Gradient Boosted Trees
    """

    def __init__(self, spark=None, lookback_days=30, forecast_days=7):
        """
        Initialize forecaster

        Args:
            spark: SparkSession (creates one if None)
            lookback_days: Number of historical days to use as features
            forecast_days: Number of days to forecast
        """
        if spark is None:
            spark = (
                SparkSession.builder
                .appName("GBTForecaster")
                .master("local[*]")
                .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
                .config("spark.sql.shuffle.partitions", "8")
                .config("spark.pyspark.python", sys.executable)
                .config("spark.pyspark.driver.python", sys.executable)
                .getOrCreate()
            )
        self.spark = spark
        self.lookback_days = lookback_days
        self.forecast_days = forecast_days
        self.model = None
        self.pipeline_model = None
        self.gbt_weight = 1.0
        # 5 columns x 30 lags = 150 feature names (also valid after load_model)
        self.feature_columns = self._feature_names()

    def _feature_names(self):
        """Close_lag_1 ... Close_lag_30, Open_lag_1 ... Volume_lag_30"""
        return [f"{c}_lag_{n}" for c in LAG_COLUMNS for n in range(1, self.lookback_days + 1)]

    def create_lagged_features(self, df):
        """
        Create lagged features for time series forecasting

        Args:
            df: Spark DataFrame with columns [Ticker, Date, Open, High, Low, Close, Volume]

        Returns:
            DataFrame with 150 lagged features and a 'target' column

        How each row is built (for the row of day t):
            Close_lag_1  = Close of day t-1   (the newest day in the window)
            Close_lag_30 = Close of day t-30  (the oldest day in the window)
            target       = Close of day t+6   = 7 trading days after the newest
                           day in the window ("days 1-30 -> day 37")

        Lags are created in BATCHES (1-10, 11-20, 21-30) with cache() + count()
        after each batch, to avoid StackOverflowError.
        """
        print(f"Creating {self.lookback_days}-day lagged features...")

        window = Window.partitionBy("Ticker").orderBy("Date")

        batches = [
            (start, min(start + 9, self.lookback_days))
            for start in range(1, self.lookback_days + 1, 10)
        ]

        for start, end in batches:
            new_cols = [
                lag(col(c), n).over(window).alias(f"{c}_lag_{n}")
                for c in LAG_COLUMNS
                for n in range(start, end + 1)
            ]
            df = df.select("*", *new_cols)
            df = df.cache()
            df.count()  # force computation
            print(f"  Batch lags {start}-{end}: {len(new_cols)} columns created")

        # Target: Close price 7 trading days after the newest day in the window
        df = df.withColumn("target", lead(col("Close"), self.forecast_days - 1).over(window))

        self.feature_columns = self._feature_names()
        print(f"Created {len(self.feature_columns)} lagged features")
        return df

    def _score(self, preds):
        """RMSE, MAE, R2 and mean % error for a DataFrame with label + prediction"""
        scores = {}
        for key in ("rmse", "mae", "r2"):
            evaluator = RegressionEvaluator(
                labelCol="label", predictionCol="prediction", metricName=key
            )
            scores[key] = float(evaluator.evaluate(preds))
        scores["mean_pct_error"] = float(
            preds.select(
                F.avg(F.abs((col("label") - col("prediction")) / col("label")) * 100)
            ).first()[0]
        )
        return scores

    def train(self, spark_df):
        """
        Train the GBT model

        Args:
            spark_df: Spark DataFrame [Ticker, Date, Open, High, Low, Close, Volume, ...]

        Returns:
            dict: metrics for train / val / test (plus a naive baseline)

        STEPS:
        1. Create lagged features
        2. Rename 'target' to 'label'
        3. Split data chronologically: 80% train, 10% val, 10% test (per ticker)
        4. VectorAssembler -> 5. GBTRegressor -> 6. Pipeline -> 7. Train
        8. Evaluate on train/val/test sets
        """
        print("Training Gradient Boosted Trees model...")

        # 1-2. Features and label
        df = self.create_lagged_features(spark_df)
        df = df.withColumnRenamed("target", "label")
        # Drop rows without a full 30-day history or without a known future price
        df = df.dropna(subset=self.feature_columns + ["label"])

        # 3. Chronological split per ticker: oldest 80% / next 10% / newest 10%
        w = Window.partitionBy("Ticker").orderBy("Date")
        w_all = Window.partitionBy("Ticker")
        df = (
            df.withColumn("_idx", F.row_number().over(w))
              .withColumn("_n", F.count(F.lit(1)).over(w_all))
        )
        train_cut = F.floor(col("_n") * TRAIN_RATIO)
        val_cut = F.floor(col("_n") * (TRAIN_RATIO + VAL_RATIO))

        # Gap: a training row's label is the price (forecast_days - 1) rows later.
        # Dropping the last (forecast_days - 1) training rows keeps every training
        # label out of the validation period.
        gap = self.forecast_days - 1

        train_df = df.filter(col("_idx") <= train_cut - gap).cache()
        val_df = df.filter((col("_idx") > train_cut) & (col("_idx") <= val_cut)).cache()
        test_df = df.filter(col("_idx") > val_cut).cache()

        rows = {"train": train_df.count(), "val": val_df.count(), "test": test_df.count()}
        print("\nChronological split (oldest -> newest):")
        for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
            lo, hi = part.agg(F.min("Date"), F.max("Date")).first()
            print(f"  {name:<5}: {rows[name]:>5} rows   {lo} to {hi}")

        # 4-6. Assembler + GBT + Pipeline
        assembler = VectorAssembler(inputCols=self.feature_columns, outputCol="features")
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="label",
            predictionCol="prediction",
            maxIter=GBT_MAX_ITER,
            maxDepth=GBT_MAX_DEPTH,
            stepSize=GBT_LEARNING_RATE,
            subsamplingRate=GBT_SUBSAMPLING_RATE,
            seed=RANDOM_STATE,
        )
        pipeline = Pipeline(stages=[assembler, gbt])

        # 7. Train (only on the training part)
        print(f"\nFitting {GBT_MAX_ITER} trees (this can take several minutes)...")
        self.pipeline_model = pipeline.fit(train_df)
        self.model = self.pipeline_model.stages[-1]
        print("Training finished")

        # 8. Evaluate
        metrics = {}
        predictions = {}
        for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
            preds = self.pipeline_model.transform(part).cache()
            metrics[name] = self._score(preds)
            predictions[name] = preds

        # Select the GBT contribution from validation only; keep test data untouched.
        validation = predictions["val"].select(
            "label", "prediction", "Close_lag_1"
        ).toPandas()
        self.gbt_weight = select_gbt_blend_weight(
            validation["label"].to_numpy(),
            validation["prediction"].to_numpy(),
            validation["Close_lag_1"].to_numpy(),
        )

        baseline_val = val_df.withColumn("prediction", col("Close_lag_1"))
        metrics["baseline_val"] = self._score(baseline_val)
        metrics["selected_val"] = self._score(
            predictions["val"].withColumn(
                "prediction",
                col("Close_lag_1")
                + F.lit(self.gbt_weight) * (col("prediction") - col("Close_lag_1")),
            )
        )

        # Naive baseline: "the price in 7 days will equal the latest close".
        baseline = test_df.withColumn("prediction", col("Close_lag_1"))
        metrics["baseline_test"] = self._score(baseline)
        metrics["selected_test"] = self._score(
            predictions["test"].withColumn(
                "prediction",
                col("Close_lag_1")
                + F.lit(self.gbt_weight) * (col("prediction") - col("Close_lag_1")),
            )
        )

        print("\n" + "=" * 62)
        print("MODEL PERFORMANCE")
        print("=" * 62)
        print(f"{'Set':<16}{'RMSE ($)':>10}{'MAE ($)':>10}{'R2':>9}{'Mean % Err':>12}")
        labels = [
            ("train", "GBT train"),
            ("val", "GBT validation"),
            ("test", "GBT test"),
            ("baseline_val", "Baseline (val)"),
            ("baseline_test", "Baseline (test)"),
            ("selected_val", "Selected (val)"),
            ("selected_test", "Selected (test)"),
        ]
        for key, label in labels:
            m = metrics[key]
            print(f"{label:<16}{m['rmse']:>10.2f}{m['mae']:>10.2f}{m['r2']:>9.3f}{m['mean_pct_error']:>11.2f}%")
        print("Baseline = just use the latest known close as the 7-day-ahead price.")
        print(
            f"Validation-selected blend: {self.gbt_weight:.2f} GBT + "
            f"{1.0 - self.gbt_weight:.2f} baseline."
        )

        # Per-ticker test results (the pooled numbers hide differences between stocks)
        per_ticker = (
            predictions["test"]
            .withColumn("_mean_label", F.avg("label").over(Window.partitionBy("Ticker")))
            .groupBy("Ticker")
            .agg(
                F.sqrt(F.avg(F.pow(col("label") - col("prediction"), 2))).alias("RMSE"),
                (F.avg(F.abs(col("label") - col("prediction")) / col("label")) * 100).alias("MeanPctErr"),
                (1 - F.sum(F.pow(col("label") - col("prediction"), 2))
                     / F.sum(F.pow(col("label") - col("_mean_label"), 2))).alias("R2"),
            )
            .orderBy("Ticker")
            .toPandas()
        )
        print("\nTest results per ticker:")
        print(per_ticker.round(3).to_string(index=False))

        # Most important features
        importances = self.model.featureImportances.toArray()
        order = np.argsort(importances)[::-1][:10]
        top_features = [
            {"feature": self.feature_columns[i], "importance": float(importances[i])}
            for i in order
        ]
        print("\nTop 10 features:")
        for item in top_features:
            print(f"  {item['feature']:<16} {item['importance']:.4f}")

        # Save the report for the dashboard
        report = {
            "metrics": metrics,
            "rows": rows,
            "per_ticker_test": per_ticker.to_dict(orient="records"),
            "top_features": top_features,
            "forecast_selection": {
                "method": "Validation RMSE grid search in 0.01 increments",
                "gbt_weight": self.gbt_weight,
                "baseline_weight": 1.0 - self.gbt_weight,
            },
            "hyperparameters": {
                "maxIter": GBT_MAX_ITER,
                "maxDepth": GBT_MAX_DEPTH,
                "stepSize": GBT_LEARNING_RATE,
                "subsamplingRate": GBT_SUBSAMPLING_RATE,
                "lookback_days": self.lookback_days,
                "forecast_days": self.forecast_days,
                "num_features": len(self.feature_columns),
            },
        }
        os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
        with open(METRICS_PATH, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nMetrics report saved: {METRICS_PATH}")

        return metrics

    def predict_future(self, df, ticker, num_days=7):
        """
        Predict future stock prices

        Args:
            df: Spark DataFrame with historical data
            ticker: Stock ticker
            num_days: Number of days to predict

        Returns:
            Pandas DataFrame: Ticker, Date, Model_Output, Predicted_Close

        HOW THE FORECAST STAYS CONSISTENT WITH THE 7-DAY-AHEAD MODEL
        The model answers one question: "given the 30 days ending on day X,
        what will the Close be 7 trading days after X?"
        So the forecast for future day T+k (T = last known day) is made from
        the 30-day window that ends on day T+k-7:
          - Days T+1 ... T+7 use windows ending on REAL days T-6 ... T.
            No iteration is needed and no forecast is fed back in.
          - Days after T+7 are iterative: their windows contain earlier
            forecasts, which are rolled forward into the window.
        About 1% random variation is added to every forecast, and the varied
        value is what gets rolled forward.

        Model_Output is the raw model value. Predicted_Close includes the random
        variation (which is NOT model skill). Dates are weekdays only.
        """
        if self.pipeline_model is None:
            raise RuntimeError("No model available. Call train() or load_model() first.")

        ticker = ticker.upper().strip()
        n_lags = self.lookback_days
        horizon = self.forecast_days
        needed = n_lags + horizon - 1  # real days needed for the earliest window

        # 1. Filter data for the ticker (oldest -> newest)
        hist = (
            df.filter(col("Ticker") == ticker)
              .select("Date", "Open", "High", "Low", "Close", "Volume")
              .orderBy("Date")
              .toPandas()
        )
        if len(hist) < needed:
            raise ValueError(f"Need at least {needed} days of data for {ticker}, found {len(hist)}")

        last_date = pd.to_datetime(hist["Date"].iloc[-1])

        # series[c][-1] is day T; forecasts are appended after it
        series = {c: hist[c].astype(float).tail(needed).tolist() for c in LAG_COLUMNS}
        pos_T = needed - 1  # position of the last real day

        rng = np.random.default_rng(RANDOM_STATE)  # fixed seed: same result every run
        future_dates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=num_days)

        results = []
        for k, future_date in enumerate(future_dates, start=1):
            # 2. Window for day T+k ends on day T+k-horizon
            end = pos_T + k - horizon
            values = tuple(
                series[c][end - (n - 1)] for c in LAG_COLUMNS for n in range(1, n_lags + 1)
            )
            feature_row = self.spark.createDataFrame([values], self.feature_columns)

            # 3. Predict
            raw = float(
                self.pipeline_model.transform(feature_row).select("prediction").first()[0]
            )
            latest_close = series["Close"][end]
            selected = latest_close + self.gbt_weight * (raw - latest_close)

            # 4. Realistic variation (~1% standard deviation)
            price = selected * (1.0 + rng.normal(0.0, PREDICTION_NOISE_STD))

            results.append({
                "Ticker": ticker,
                "Date": future_date,
                "Model_Output": raw,
                "Selected_Output": selected,
                "Predicted_Close": price,
            })

            # Day T+k becomes part of the series (used by windows beyond day T+7)
            for c in ("Open", "High", "Low", "Close"):
                series[c].append(price)
            series["Volume"].append(series["Volume"][pos_T])  # last real volume

        return pd.DataFrame(results)

    def save_model(self, filepath):
        """Save trained model"""
        self.pipeline_model.write().overwrite().save(filepath)
        selection_path = f"{filepath}.selection.json"
        with open(selection_path, "w") as f:
            json.dump({"gbt_weight": self.gbt_weight}, f, indent=2)
        print(f"Model saved: {filepath}")

    def load_model(self, filepath):
        """Load trained model"""
        from pyspark.ml import PipelineModel
        self.pipeline_model = PipelineModel.load(filepath)
        self.model = self.pipeline_model.stages[-1]
        selection_path = f"{filepath}.selection.json"
        if os.path.exists(selection_path):
            with open(selection_path) as f:
                selection = json.load(f)
            weight = selection["gbt_weight"]
            if not isinstance(weight, (int, float)) or not np.isfinite(weight) or not 0 <= weight <= 1:
                raise ValueError(f"Invalid GBT blend weight in {selection_path}: {weight!r}")
            self.gbt_weight = float(weight)
        else:
            self.gbt_weight = 1.0
            print("No blend settings found; using the pure GBT model.")
        print(f"Model loaded: {filepath}")


def run_forecasting(spark=None):
    """Load the processed data, train, save the model and show a sample forecast"""
    print("=" * 62)
    print("SPARK GBT FORECASTING")
    print("=" * 62)

    own_session = spark is None
    if own_session:
        spark = (
            SparkSession.builder
            .appName("GBTForecaster")
            .master("local[*]")
            .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.pyspark.python", sys.executable)
            .config("spark.pyspark.driver.python", sys.executable)
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet(PROCESSED_PARQUET_PATH)
    print(f"Loaded {df.count()} rows from {PROCESSED_PARQUET_PATH}\n")

    forecaster = SparkGBTForecaster(spark, LOOKBACK_DAYS, FORECAST_DAYS)
    metrics = forecaster.train(df)
    forecaster.save_model(GBT_MODEL_PATH)

    print("\nSample forecast for AAPL:")
    last_close = (
        df.filter(col("Ticker") == "AAPL").orderBy(col("Date").desc())
          .select("Date", "Close").first()
    )
    print(f"Last known close: {last_close['Date']}  ${last_close['Close']:.2f}")
    print(forecaster.predict_future(df, "AAPL", 7).round(2).to_string(index=False))

    if own_session:
        spark.stop()
    return metrics


if __name__ == "__main__":
    """
    Train and test the forecaster

    Usage: python -m ml_models.spark_gbt_forecaster
    """
    run_forecasting()