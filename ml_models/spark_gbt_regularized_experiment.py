"""
Regularized Spark GBT experiment for 7-trading-session stock forecasting.

This experiment is intentionally separate from the original forecaster.
It predicts percentage returns and evaluates the resulting prices against
a zero-return (latest-close) baseline.

Important:
- The input data must be sorted by ticker/date before window operations.
- The model target is the return from the newest input close to the close
  seven trading observations later.
- pandas.bdate_range skips weekends, but not NYSE market holidays.
"""

from pathlib import Path
import json
import os
import sys

import pandas_market_calendars as mcal
import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col, lag, lead
from pyspark.sql.window import Window
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor

# Make the project root importable when this module is run with python -m.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.config import (
    MODEL_DIR,
    LOOKBACK_DAYS,
    FORECAST_DAYS,
    LAG_COLUMNS,
    RANDOM_STATE,
    TRAIN_RATIO,
    VAL_RATIO,
    PROCESSED_PARQUET_PATH,
    SPARK_DRIVER_MEMORY,
)

# Keep experiment outputs separate from the original model and its metrics.
EXPERIMENT_MODEL_PATH = os.path.join(
    MODEL_DIR, "spark_gbt_regularized_experiment"
)
METRICS_PATH = os.path.join(
    MODEL_DIR, "gbt_regularized_experiment_metrics.json"
)

# Experiment hyperparameters. These are deliberately explicit so the
# saved report always describes the model that was actually trained.
EXPERIMENT_MAX_ITER = 100
EXPERIMENT_MAX_DEPTH = 3
EXPERIMENT_STEP_SIZE = 0.05
EXPERIMENT_SUBSAMPLING_RATE = 0.8
EXPERIMENT_MIN_INSTANCES_PER_NODE = 40


class SparkGBTForecaster:
    """Regularized GBT model that predicts a 7-session percentage return."""

    def __init__(self, spark=None, lookback_days=30, forecast_days=7):
        if lookback_days < 1:
            raise ValueError("lookback_days must be at least 1.")
        if forecast_days < 1:
            raise ValueError("forecast_days must be at least 1.")
        if "Close" not in LAG_COLUMNS:
            raise ValueError("LAG_COLUMNS must contain 'Close'.")

        self.spark = spark
        if self.spark is None:
            self.spark = (
                SparkSession.builder
                .appName("RegularizedGBTExperiment")
                .master("local[1]")
                .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
                .config("spark.sql.shuffle.partitions", "4")
                .config("spark.pyspark.python", sys.executable)
                .config("spark.pyspark.driver.python", sys.executable)
                .getOrCreate()
            )
            self.spark.sparkContext.setLogLevel("ERROR")

        self.lookback_days = int(lookback_days)
        self.forecast_days = int(forecast_days)
        self.pipeline_model = None
        self.model = None
        self.gbt_weight = 1.0
        self.feature_columns = self._feature_names()

    def _feature_names(self):
        """Return lagged feature names in the same order used to build rows."""
        return [
            f"{feature}_lag_{lag_number}"
            for feature in LAG_COLUMNS
            for lag_number in range(1, self.lookback_days + 1)
        ]

    def create_lagged_features(self, source_df):
        """
        Build lagged features and the percentage-return target.

        For a row at date t:
          - Close_lag_1 is the close at t-1 (latest input observation).
          - target_close is the close at t + forecast_days - 1.
          - target is the return from Close_lag_1 to target_close.
          - target_date is the date corresponding to target_close.

        Thus, with forecast_days=7, the target is seven trading observations
        after the newest observation in the input window.
        """
        print(f"Creating {self.lookback_days}-observation lagged features...")

        required_columns = {"Ticker", "Date", "Close", *LAG_COLUMNS}
        missing = required_columns.difference(source_df.columns)
        if missing:
            raise ValueError(
                "Processed data is missing required columns: "
                + ", ".join(sorted(missing))
            )

        window = Window.partitionBy("Ticker").orderBy("Date")
        df = source_df

        # Create lags in batches to keep Spark's query plan manageable.
        for start in range(1, self.lookback_days + 1, 10):
            end = min(start + 9, self.lookback_days)
            new_columns = [
                lag(col(feature), lag_number).over(window).alias(
                    f"{feature}_lag_{lag_number}"
                )
                for feature in LAG_COLUMNS
                for lag_number in range(start, end + 1)
            ]
            df = df.select("*", *new_columns)

        latest_input_close = lag(col("Close"), 1).over(window)
        future_close = lead(
            col("Close"), self.forecast_days - 1
        ).over(window)
        future_date = lead(
            col("Date"), self.forecast_days - 1
        ).over(window)

        df = (
            df.withColumn("_latest_input_close", latest_input_close)
            .withColumn("target_close", future_close)
            .withColumn("target_date", future_date)
            .withColumn(
                "target",
                F.when(
                    col("_latest_input_close").isNotNull()
                    & (col("_latest_input_close") != 0)
                    & col("target_close").isNotNull(),
                    (col("target_close") - col("_latest_input_close"))
                    / col("_latest_input_close"),
                ),
            )
            .drop("_latest_input_close")
        )

        self.feature_columns = self._feature_names()
        print(f"Created {len(self.feature_columns)} lagged features.")
        return df

    @staticmethod
    def _score(predictions):
        """Evaluate predicted dollar prices, not percentage-return labels."""
        evaluated = predictions.withColumn(
            "predicted_close",
            col("Close_lag_1") * (F.lit(1.0) + col("prediction")),
        )

        scores = {}
        for metric in ("rmse", "mae", "r2"):
            evaluator = RegressionEvaluator(
                labelCol="target_close",
                predictionCol="predicted_close",
                metricName=metric,
            )
            scores[metric] = float(evaluator.evaluate(evaluated))

        scores["mean_pct_error"] = float(
            evaluated.select(
                F.avg(
                    F.abs(
                        (col("target_close") - col("predicted_close"))
                        / col("target_close")
                    ) * 100.0
                ).alias("mean_pct_error")
            ).first()["mean_pct_error"]
        )
        return scores

    def _make_split(self, df):
        """Create chronological train/validation/test sets without target leakage."""
        dates = [
            row["Date"]
            for row in (
                df.select("Date")
                .distinct()
                .orderBy("Date")
                .collect()
            )
        ]

        if len(dates) < 10:
            raise ValueError(
                f"Not enough distinct dates for chronological splitting: {len(dates)}."
            )
        if not (0 < TRAIN_RATIO < 1):
            raise ValueError("TRAIN_RATIO must be between 0 and 1.")
        if not (0 < VAL_RATIO < 1) or TRAIN_RATIO + VAL_RATIO >= 1:
            raise ValueError(
                "VAL_RATIO must be positive and TRAIN_RATIO + VAL_RATIO < 1."
            )

        train_index = int(len(dates) * TRAIN_RATIO)
        val_index = int(len(dates) * (TRAIN_RATIO + VAL_RATIO))
        train_index = min(max(train_index, 1), len(dates) - 2)
        val_index = min(max(val_index, train_index + 1), len(dates) - 1)

        train_cutoff = dates[train_index]
        val_cutoff = dates[val_index]

        # A row belongs to a split only when its future target date remains
        # inside that split's time period. This creates a forecast-horizon gap.
        train_df = df.filter(
            col("target_date") < F.lit(train_cutoff)
        ).cache()

        val_df = df.filter(
            (col("Date") >= F.lit(train_cutoff))
            & (col("target_date") < F.lit(val_cutoff))
        ).cache()

        test_df = df.filter(
            col("Date") >= F.lit(val_cutoff)
        ).cache()

        return train_df, val_df, test_df, train_cutoff, val_cutoff

    def train(self, spark_df):
        """Train the experiment model and save dollar-based evaluation metrics."""
        print("\nPreparing percentage-return training data...")
        df = self.create_lagged_features(spark_df)

        df = df.dropna(
            subset=self.feature_columns + ["target", "target_close", "target_date"]
        )

        train_df, val_df, test_df, train_cutoff, val_cutoff = self._make_split(df)

        rows = {
            "train": train_df.count(),
            "val": val_df.count(),
            "test": test_df.count(),
        }

        if min(rows.values()) == 0:
            raise ValueError(
                "At least one data split is empty. Check the dataset date range "
                "and TRAIN_RATIO / VAL_RATIO."
            )

        print("\nChronological split using target dates:")
        print(f"  Training cutoff:   {train_cutoff}")
        print(f"  Validation cutoff: {val_cutoff}")
        for name, part in (
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ):
            first_date, last_date = part.agg(
                F.min("Date"), F.max("Date")
            ).first()
            print(
                f"  {name:<5}: {rows[name]:>5} rows "
                f" {first_date} to {last_date}"
            )

        assembler = VectorAssembler(
            inputCols=self.feature_columns,
            outputCol="features",
            handleInvalid="error",
        )
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="target",
            predictionCol="prediction",
            maxIter=EXPERIMENT_MAX_ITER,
            maxDepth=EXPERIMENT_MAX_DEPTH,
            stepSize=EXPERIMENT_STEP_SIZE,
            subsamplingRate=EXPERIMENT_SUBSAMPLING_RATE,
            minInstancesPerNode=EXPERIMENT_MIN_INSTANCES_PER_NODE,
            seed=RANDOM_STATE,
        )
        pipeline = Pipeline(stages=[assembler, gbt])

        print(
            f"\nFitting {EXPERIMENT_MAX_ITER} trees "
            "(this can take several minutes)..."
        )
        self.pipeline_model = pipeline.fit(train_df)
        self.model = self.pipeline_model.stages[-1]
        print("Training finished.")

        metrics = {}
        predictions = {}

        for name, split_df in (
            ("train", train_df),
            ("val", val_df),
            ("test", test_df),
        ):
            prediction_df = self.pipeline_model.transform(split_df).cache()
            predictions[name] = prediction_df
            metrics[name] = self._score(prediction_df)

        # Zero predicted return means the future close equals the latest close.
        baseline_val = val_df.withColumn("prediction", F.lit(0.0))
        baseline_test = test_df.withColumn("prediction", F.lit(0.0))
        metrics["baseline_val"] = self._score(baseline_val)
        metrics["baseline_test"] = self._score(baseline_test)

        # Keep the experiment's result as the standalone GBT result.
        # Do not silently replace a weak model with the baseline.
        self.gbt_weight = 1.0

        print("\n" + "=" * 68)
        print("REGULARIZED GBT EXPERIMENT — DOLLAR-PRICE PERFORMANCE")
        print("=" * 68)
        print(
            f"{'Set':<18}{'RMSE ($)':>11}{'MAE ($)':>11}"
            f"{'R²':>9}{'Mean % Err':>13}"
        )
        report_labels = [
            ("train", "GBT train"),
            ("val", "GBT validation"),
            ("test", "GBT test"),
            ("baseline_val", "Baseline (val)"),
            ("baseline_test", "Baseline (test)"),
        ]
        for key, label in report_labels:
            result = metrics[key]
            print(
                f"{label:<18}{result['rmse']:>11.2f}"
                f"{result['mae']:>11.2f}{result['r2']:>9.3f}"
                f"{result['mean_pct_error']:>12.2f}%"
            )

        print(
            "\nBaseline = assumes the future closing price equals "
            "the latest known closing price."
        )
        print("GBT metrics above are standalone model predictions.")

        # Per-ticker metrics in dollar-price space.
        test_evaluated = predictions["test"].withColumn(
            "predicted_close",
            col("Close_lag_1") * (F.lit(1.0) + col("prediction")),
        )
        ticker_means = test_evaluated.groupBy("Ticker").agg(
            F.avg("target_close").alias("_mean_actual")
        )
        per_ticker = (
            test_evaluated.join(ticker_means, on="Ticker", how="inner")
            .groupBy("Ticker")
            .agg(
                F.sqrt(
                    F.avg(
                        F.pow(
                            col("target_close") - col("predicted_close"), 2
                        )
                    )
                ).alias("RMSE"),
                F.avg(
                    F.abs(
                        (col("target_close") - col("predicted_close"))
                        / col("target_close")
                    ) * 100.0
                ).alias("MeanPctErr"),
                (
                    F.lit(1.0)
                    - F.sum(
                        F.pow(
                            col("target_close") - col("predicted_close"), 2
                        )
                    )
                    / F.sum(
                        F.pow(
                            col("target_close") - col("_mean_actual"), 2
                        )
                    )
                ).alias("R2"),
            )
            .orderBy("Ticker")
            .toPandas()
        )

        print("\nTest results per ticker:")
        print(per_ticker.round(3).to_string(index=False))

        importances = self.model.featureImportances.toArray()
        top_indices = np.argsort(importances)[::-1][:10]
        top_features = [
            {
                "feature": self.feature_columns[index],
                "importance": float(importances[index]),
            }
            for index in top_indices
        ]

        print("\nTop 10 features:")
        for item in top_features:
            print(
                f"  {item['feature']:<18} {item['importance']:.4f}"
            )

        report = {
            "experiment": "regularized_percentage_return_gbt",
            "target": (
                f"percentage return over {self.forecast_days} trading observations"
            ),
            "evaluation_units": "USD for RMSE and MAE; percent for Mean % Error",
            "split_method": "chronological target-date embargo",
            "cutoffs": {
                "train_cutoff": str(train_cutoff),
                "validation_cutoff": str(val_cutoff),
            },
            "metrics": metrics,
            "rows": rows,
            "per_ticker_test": per_ticker.to_dict(orient="records"),
            "top_features": top_features,
            "forecast_selection": {
                "method": "standalone GBT; no baseline blending",
                "gbt_weight": 1.0,
                "baseline_weight": 0.0,
            },
            "hyperparameters": {
                "maxIter": EXPERIMENT_MAX_ITER,
                "maxDepth": EXPERIMENT_MAX_DEPTH,
                "stepSize": EXPERIMENT_STEP_SIZE,
                "subsamplingRate": EXPERIMENT_SUBSAMPLING_RATE,
                "minInstancesPerNode": EXPERIMENT_MIN_INSTANCES_PER_NODE,
                "lookback_days": self.lookback_days,
                "forecast_days": self.forecast_days,
                "num_features": len(self.feature_columns),
                "random_state": RANDOM_STATE,
            },
        }

        os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
        with open(METRICS_PATH, "w", encoding="utf-8") as report_file:
            json.dump(report, report_file, indent=2)

        print(f"\nMetrics report saved: {METRICS_PATH}")

        # Release cached split/prediction data after evaluation.
        for cached_df in (
            predictions["train"],
            predictions["val"],
            predictions["test"],
            train_df,
            val_df,
            test_df,
        ):
            cached_df.unpersist()

        return metrics

    def predict_future(self, df, ticker, num_days=7):
        """
        Predict consecutive future closes using the fixed multi-session horizon.

        For the first forecast horizon, each output uses a different historical
        30-observation window, so no future prediction is fed back prematurely.
        For dates beyond the first horizon, earlier predictions are rolled
        forward because real future observations are unavailable.

        Dates use business weekdays; exchange holidays are not excluded.
        """
        if self.pipeline_model is None:
            raise RuntimeError(
                "No trained model is available. Call train() or load_model() first."
            )
        if not isinstance(num_days, int) or num_days < 1:
            raise ValueError("num_days must be a positive integer.")

        ticker = ticker.upper().strip()
        if not ticker:
            raise ValueError("ticker must not be empty.")

        n_lags = self.lookback_days
        horizon = self.forecast_days
        required_history = n_lags + horizon - 1

        history = (
            df.filter(col("Ticker") == ticker)
            .select("Date", *LAG_COLUMNS)
            .orderBy("Date")
            .toPandas()
        )

        if len(history) < required_history:
            raise ValueError(
                f"Need at least {required_history} observations for {ticker}; "
                f"found {len(history)}."
            )

        last_date = pd.to_datetime(history["Date"].iloc[-1])
        series = {
            feature: history[feature].astype(float).tail(required_history).tolist()
            for feature in LAG_COLUMNS
        }

        last_real_position = required_history - 1
        nyse = mcal.get_calendar("NYSE")

        schedule = nyse.schedule(
            start_date=(last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            end_date=(last_date + pd.Timedelta(days=max(num_days * 3, 30))).strftime("%Y-%m-%d"),
        )

        future_dates = pd.DatetimeIndex(schedule.index)
        future_dates = future_dates.tz_localize(None).normalize()

        if len(future_dates) < num_days:
            raise RuntimeError(
                f"Could not find {num_days} NYSE trading sessions after "
                f"{last_date.date()}."
            )

        future_dates = future_dates[:num_days]

        if len(future_dates) < num_days:
            raise RuntimeError(
                f"Could not find {num_days} NYSE trading sessions after "
                f"{last_date.date()}."
            )

        future_dates = future_dates[:num_days]

        results = []
        for step, future_date in enumerate(future_dates, start=1):
            # For steps 1..horizon, the window ends on real historical dates.
            # Later windows include earlier predicted values.
            window_end = last_real_position + step - horizon

            if window_end < n_lags - 1:
                raise RuntimeError(
                    "Insufficient historical observations to construct "
                    "the requested forecast window."
                )

            feature_values = tuple(
                series[feature][window_end - (lag_number - 1)]
                for feature in LAG_COLUMNS
                for lag_number in range(1, n_lags + 1)
            )

            feature_row = self.spark.createDataFrame(
                [feature_values],
                schema=self.feature_columns,
            )

            predicted_return = float(
                self.pipeline_model.transform(feature_row)
                .select("prediction")
                .first()["prediction"]
            )

            if not np.isfinite(predicted_return):
                raise ValueError(
                    f"Model returned a non-finite prediction for {ticker}."
                )

            latest_input_close = series["Close"][window_end]
            predicted_close = latest_input_close * (1.0 + predicted_return)

            if not np.isfinite(predicted_close) or predicted_close <= 0:
                raise ValueError(
                    f"Model produced an invalid predicted price for {ticker}: "
                    f"{predicted_close}."
                )

            results.append(
                {
                    "Ticker": ticker,
                    "Date": future_date,
                    "Predicted_Return": predicted_return,
                    "Model_Output": predicted_return,
                    "Predicted_Close": predicted_close,
                }
            )

            # Append this forecast for use in windows beyond the first horizon.
            for feature in ("Open", "High", "Low", "Close"):
                if feature in series:
                    series[feature].append(predicted_close)
            if "Volume" in series:
                series["Volume"].append(series["Volume"][-1])

        return pd.DataFrame(results)

    def save_model(self, filepath=EXPERIMENT_MODEL_PATH):
        """Save the trained Spark pipeline and experiment metadata."""
        if self.pipeline_model is None:
            raise RuntimeError("No trained model is available to save.")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.pipeline_model.write().overwrite().save(filepath)

        metadata_path = f"{filepath}.selection.json"
        with open(metadata_path, "w", encoding="utf-8") as metadata_file:
            json.dump(
                {
                    "gbt_weight": 1.0,
                    "target_type": "percentage_return",
                    "forecast_days": self.forecast_days,
                    "lookback_days": self.lookback_days,
                },
                metadata_file,
                indent=2,
            )
        print(f"Experiment model saved: {filepath}")

    def load_model(self, filepath=EXPERIMENT_MODEL_PATH):
        """Load a previously saved experiment pipeline."""
        from pyspark.ml import PipelineModel

        self.pipeline_model = PipelineModel.load(filepath)
        self.model = self.pipeline_model.stages[-1]
        self.gbt_weight = 1.0
        print(f"Experiment model loaded: {filepath}")


def run_forecasting(spark=None):
    """Train, evaluate, save, and print a sample forecast."""
    print("=" * 68)
    print("REGULARIZED SPARK GBT FORECASTING EXPERIMENT")
    print("=" * 68)

    owns_spark = spark is None
    if owns_spark:
        spark = (
            SparkSession.builder
            .appName("RegularizedGBTExperiment")
            .master("local[1]")
            .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.pyspark.python", sys.executable)
            .config("spark.pyspark.driver.python", sys.executable)
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")

    try:
        if not os.path.exists(PROCESSED_PARQUET_PATH):
            raise FileNotFoundError(
                f"Processed Parquet data was not found: {PROCESSED_PARQUET_PATH}"
            )

        df = spark.read.parquet(PROCESSED_PARQUET_PATH)
        total_rows = df.count()
        print(f"Loaded {total_rows} rows from {PROCESSED_PARQUET_PATH}\n")

        forecaster = SparkGBTForecaster(
            spark=spark,
            lookback_days=LOOKBACK_DAYS,
            forecast_days=FORECAST_DAYS,
        )
        metrics = forecaster.train(df)
        forecaster.save_model(EXPERIMENT_MODEL_PATH)

        print("\nSample forecast for AAPL:")
        latest = (
            df.filter(col("Ticker") == "AAPL")
            .orderBy(col("Date").desc())
            .select("Date", "Close")
            .first()
        )
        if latest is None:
            print("AAPL is not present in the processed dataset.")
        else:
            print(
                f"Last known close: {latest['Date']}  "
                f"${latest['Close']:.2f}"
            )
            print(
                forecaster.predict_future(df, "AAPL", 7)
                .round(4)
                .to_string(index=False)
            )

        return metrics
    finally:
        if owns_spark:
            spark.stop()


if __name__ == "__main__":
    run_forecasting()
