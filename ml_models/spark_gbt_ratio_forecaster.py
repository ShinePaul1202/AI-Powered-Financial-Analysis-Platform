"""
Ratio-based Spark GBT forecaster (extra variant for Task 4)

The original dollar-price model (ml_models/spark_gbt_forecaster.py) is NOT changed.
This variant uses the same 150 lag features and the same GBT settings, but the
model predicts the 7-day price RATIO:

    ratio = Close 7 trading days ahead / latest known Close (Close_lag_1)

The predicted ratio is converted back to dollars (ratio * Close_lag_1), so all
metrics are in dollars and comparable with the original model.

Usage: python -m ml_models.spark_gbt_ratio_forecaster
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import functions as F
from pyspark.sql.functions import col
from pyspark.sql.window import Window

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    LOOKBACK_DAYS, FORECAST_DAYS,
    GBT_MAX_ITER, GBT_MAX_DEPTH, GBT_LEARNING_RATE, GBT_SUBSAMPLING_RATE,
    GBT_MODEL_PATH, RANDOM_STATE, TRAIN_RATIO, VAL_RATIO, PROCESSED_PARQUET_PATH,
    LAG_COLUMNS, PREDICTION_NOISE_STD,
)
from ml_models.spark_gbt_forecaster import SparkGBTForecaster

MODELS_DIR = os.path.dirname(GBT_MODEL_PATH)
DOLLAR_METRICS_PATH = os.path.join(MODELS_DIR, "gbt_metrics.json")          # read only
RATIO_MODEL_PATH = os.path.join(MODELS_DIR, "spark_gbt_ratio_forecaster")   # new
RATIO_METRICS_PATH = os.path.join(MODELS_DIR, "gbt_ratio_metrics.json")     # new

assert RATIO_MODEL_PATH != GBT_MODEL_PATH, "Ratio model must not use the dollar model folder"
assert RATIO_METRICS_PATH != DOLLAR_METRICS_PATH, "Ratio metrics must not use the dollar metrics file"


class SparkGBTRatioForecaster(SparkGBTForecaster):
    """Same features and GBT settings as SparkGBTForecaster, but predicts the 7-day price ratio."""

    def _to_dollars(self, part):
        """Run the model and convert the predicted ratio back to a dollar price."""
        out = self.pipeline_model.transform(part)
        return out.withColumn("prediction", col("ratio_prediction") * col("Close_lag_1"))

    def train(self, spark_df):
        print("Training ratio-based Gradient Boosted Trees model...")

        # 1-2. Same 150 features and the same dollar label as the original model
        df = self.create_lagged_features(spark_df)
        df = df.withColumnRenamed("target", "label")
        df = df.dropna(subset=self.feature_columns + ["label"])
        # New label: future close divided by the latest known close
        df = df.withColumn("ratio_label", col("label") / col("Close_lag_1"))

        # 3. Same chronological split per ticker as the original model
        w = Window.partitionBy("Ticker").orderBy("Date")
        w_all = Window.partitionBy("Ticker")
        df = (
            df.withColumn("_idx", F.row_number().over(w))
              .withColumn("_n", F.count(F.lit(1)).over(w_all))
        )
        train_cut = F.floor(col("_n") * TRAIN_RATIO)
        val_cut = F.floor(col("_n") * (TRAIN_RATIO + VAL_RATIO))
        gap = self.forecast_days - 1

        train_df = df.filter(col("_idx") <= train_cut - gap).cache()
        val_df = df.filter((col("_idx") > train_cut) & (col("_idx") <= val_cut)).cache()
        test_df = df.filter(col("_idx") > val_cut).cache()

        rows = {"train": train_df.count(), "val": val_df.count(), "test": test_df.count()}
        print("\nChronological split (oldest -> newest):")
        for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
            lo, hi = part.agg(F.min("Date"), F.max("Date")).first()
            print(f"  {name:<5}: {rows[name]:>5} rows   {lo} to {hi}")

        stats = train_df.agg(
            F.mean("ratio_label"), F.stddev("ratio_label"),
            F.min("ratio_label"), F.max("ratio_label"),
        ).first()
        print(f"\nTraining ratio label: mean {stats[0]:.4f}, std {stats[1]:.4f}, "
              f"min {stats[2]:.4f}, max {stats[3]:.4f}")

        # 4-6. Same assembler and the same GBT settings; only the label column differs
        assembler = VectorAssembler(inputCols=self.feature_columns, outputCol="features")
        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="ratio_label",
            predictionCol="ratio_prediction",
            maxIter=GBT_MAX_ITER,
            maxDepth=GBT_MAX_DEPTH,
            stepSize=GBT_LEARNING_RATE,
            subsamplingRate=GBT_SUBSAMPLING_RATE,
            seed=RANDOM_STATE,
        )
        pipeline = Pipeline(stages=[assembler, gbt])

        # 7. Train (training part only)
        print(f"\nFitting {GBT_MAX_ITER} trees (this can take several minutes)...")
        self.pipeline_model = pipeline.fit(train_df)
        self.model = self.pipeline_model.stages[-1]
        print("Training finished")

        # 8. Evaluate in DOLLARS (label = dollar price, prediction = ratio * Close_lag_1)
        metrics = {}
        test_preds = None
        for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
            preds = self._to_dollars(part).cache()
            metrics[name] = self._score(preds)
            if name == "test":
                test_preds = preds

        baseline = test_df.withColumn("prediction", col("Close_lag_1"))
        metrics["baseline_test"] = self._score(baseline)

        print("\n" + "=" * 62)
        print("RATIO MODEL PERFORMANCE (all metrics in dollars)")
        print("=" * 62)
        print(f"{'Set':<16}{'RMSE ($)':>10}{'MAE ($)':>10}{'R2':>9}{'Mean % Err':>12}")
        for key, label in [("train", "Train"), ("val", "Validation"),
                           ("test", "Test"), ("baseline_test", "Baseline (test)")]:
            m = metrics[key]
            print(f"{label:<16}{m['rmse']:>10.2f}{m['mae']:>10.2f}{m['r2']:>9.3f}{m['mean_pct_error']:>11.2f}%")

        per_ticker = (
            test_preds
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
        print("\nTest results per ticker (ratio model):")
        print(per_ticker.round(3).to_string(index=False))

        importances = self.model.featureImportances.toArray()
        order = np.argsort(importances)[::-1][:10]
        top_features = [
            {"feature": self.feature_columns[i], "importance": float(importances[i])}
            for i in order
        ]
        print("\nTop 10 features (ratio model):")
        for item in top_features:
            print(f"  {item['feature']:<16} {item['importance']:.4f}")

        report = {
            "model": "ratio GBT (predicts 7-day price ratio, converted back to dollars)",
            "metrics": metrics,
            "rows": rows,
            "per_ticker_test": per_ticker.to_dict(orient="records"),
            "top_features": top_features,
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
        with open(RATIO_METRICS_PATH, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nRatio metrics saved: {RATIO_METRICS_PATH}")
        return report

    def predict_future(self, df, ticker, num_days=7):
        """
        Forecast with the ratio model.

        Same schedule as the dollar model: the forecast for day T+k comes from the
        30-day window ending on day T+k-7. The model outputs a RATIO, so:
            Model_Output    = ratio * Close of the newest day in that window (dollars)
            Predicted_Close = Model_Output with ~1% random variation (not model skill)
        Returns: Ticker, Date, Model_Ratio, Model_Output, Predicted_Close
        """
        if self.pipeline_model is None:
            raise RuntimeError("No model available. Call train() or load_model() first.")

        ticker = ticker.upper().strip()
        n_lags = self.lookback_days
        horizon = self.forecast_days
        needed = n_lags + horizon - 1

        hist = (
            df.filter(col("Ticker") == ticker)
              .select("Date", "Open", "High", "Low", "Close", "Volume")
              .orderBy("Date")
              .toPandas()
        )
        if len(hist) < needed:
            raise ValueError(f"Need at least {needed} days of data for {ticker}, found {len(hist)}")

        last_date = pd.to_datetime(hist["Date"].iloc[-1])
        series = {c: hist[c].astype(float).tail(needed).tolist() for c in LAG_COLUMNS}
        pos_T = needed - 1

        rng = np.random.default_rng(RANDOM_STATE)
        future_dates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=num_days)

        results = []
        for k, future_date in enumerate(future_dates, start=1):
            end = pos_T + k - horizon                      # newest day of the window
            values = tuple(
                series[c][end - (n - 1)] for c in LAG_COLUMNS for n in range(1, n_lags + 1)
            )
            latest_close = series["Close"][end]            # this is Close_lag_1
            feature_row = self.spark.createDataFrame([values], self.feature_columns)

            ratio = float(
                self.pipeline_model.transform(feature_row).select("ratio_prediction").first()[0]
            )
            raw = ratio * latest_close
            price = raw * (1.0 + rng.normal(0.0, PREDICTION_NOISE_STD))

            results.append({
                "Ticker": ticker,
                "Date": future_date,
                "Model_Ratio": ratio,
                "Model_Output": raw,
                "Predicted_Close": price,
            })

            for c in ("Open", "High", "Low", "Close"):
                series[c].append(price)
            series["Volume"].append(series["Volume"][pos_T])

        return pd.DataFrame(results)


def print_comparison(ratio_report):
    """Compare the saved dollar-model results with the ratio-model results."""
    with open(DOLLAR_METRICS_PATH) as f:
        dollar = json.load(f)

    print("\n" + "=" * 62)
    print("SAME-TEST-DATA CHECK")
    print("=" * 62)
    same_rows = dollar["rows"] == ratio_report["rows"]
    same_base = all(
        abs(dollar["metrics"]["baseline_test"][k] - ratio_report["metrics"]["baseline_test"][k]) < 1e-6
        for k in ("rmse", "mae", "r2", "mean_pct_error")
    )
    print(f"Same row counts (train/val/test): {same_rows}")
    print(f"Same naive baseline on test:      {same_base}")

    print("\n" + "=" * 62)
    print("TEST SET COMPARISON (dollars)")
    print("=" * 62)
    print(f"{'Model':<24}{'RMSE ($)':>10}{'MAE ($)':>10}{'R2':>9}{'Mean % Err':>12}")
    for label, m in [
        ("Dollar GBT (original)", dollar["metrics"]["test"]),
        ("Ratio GBT (new)", ratio_report["metrics"]["test"]),
        ("Naive baseline", ratio_report["metrics"]["baseline_test"]),
    ]:
        print(f"{label:<24}{m['rmse']:>10.2f}{m['mae']:>10.2f}{m['r2']:>9.3f}{m['mean_pct_error']:>11.2f}%")

    d = pd.DataFrame(dollar["per_ticker_test"]).set_index("Ticker")
    r = pd.DataFrame(ratio_report["per_ticker_test"]).set_index("Ticker")
    table = pd.DataFrame({
        "RMSE_dollar": d["RMSE"], "RMSE_ratio": r["RMSE"],
        "R2_dollar": d["R2"], "R2_ratio": r["R2"],
    })
    print("\nPer-ticker test comparison:")
    print(table.round(3).to_string())


def run_ratio_forecasting():
    print("=" * 62)
    print("SPARK GBT RATIO FORECASTING (extra variant)")
    print("=" * 62)
    forecaster = SparkGBTRatioForecaster(None, LOOKBACK_DAYS, FORECAST_DAYS)
    spark = forecaster.spark
    spark.sparkContext.setLogLevel("ERROR")

    df = spark.read.parquet(PROCESSED_PARQUET_PATH)
    print(f"Loaded {df.count()} rows from {PROCESSED_PARQUET_PATH}\n")

    report = forecaster.train(df)
    forecaster.save_model(RATIO_MODEL_PATH)
    print_comparison(report)
    spark.stop()
    return report


if __name__ == "__main__":
    run_ratio_forecasting()