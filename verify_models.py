"""
verify_models.py - read-only checks for the dollar and ratio GBT models.
Run from the project root:  python verify_models.py
It writes nothing.
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from config.config import (
    PROCESSED_PARQUET_PATH, GBT_MODEL_PATH, LAG_COLUMNS, LOOKBACK_DAYS, FORECAST_DAYS,
    GBT_MAX_ITER, GBT_MAX_DEPTH, GBT_LEARNING_RATE, GBT_SUBSAMPLING_RATE,
    TRAIN_RATIO, VAL_RATIO, DEFAULT_TICKERS,
)
from ml_models.spark_gbt_forecaster import SparkGBTForecaster
from ml_models.spark_gbt_ratio_forecaster import (
    RATIO_MODEL_PATH, RATIO_METRICS_PATH, DOLLAR_METRICS_PATH,
)

MENTOR = {"maxIter": 100, "maxDepth": 6, "stepSize": 0.1, "subsamplingRate": 0.8}
EXPECTED_SPANS = {   # printed by the training runs
    "train": ("2022-01-11", "2025-11-18"),
    "val": ("2025-11-28", "2026-05-26"),
    "test": ("2026-05-27", "2026-11-17"),
}
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))


def same(a, b):
    """Same missing positions and same values (ignoring missing)."""
    return a.isna().equals(b.isna()) and np.allclose(a[a.notna()], b[b.notna()])


def tree_hash(path):
    out = {}
    for root, _, files in os.walk(path):
        for f in files:
            full = os.path.join(root, f)
            with open(full, "rb") as fh:
                out[os.path.relpath(full, path)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def file_hash(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


forecaster = SparkGBTForecaster(None, LOOKBACK_DAYS, FORECAST_DAYS)
spark = forecaster.spark
spark.sparkContext.setLogLevel("ERROR")
df = spark.read.parquet(PROCESSED_PARQUET_PATH)
names = forecaster.feature_columns

# ---------------------------------------------------------------- 1. Features
print("\n1. FEATURES")
expected = [f"{c}_lag_{n}" for c in ["Close", "Open", "High", "Low", "Volume"] for n in range(1, 31)]
check("LAG_COLUMNS in config are Close, Open, High, Low, Volume", set(LAG_COLUMNS) == {"Close", "Open", "High", "Low", "Volume"})
check("150 unique feature names", len(names) == 150 and len(set(names)) == 150)
check("names are {Close,Open,High,Low,Volume}_lag_1..30", sorted(names) == sorted(expected))
check("every feature is a lag (no same-day price, volume or indicator)", all("_lag_" in n for n in names))

# ------------------------------------------------------------ 2. Label alignment
print("\n2. LABEL ALIGNMENT (AAPL, using the real create_lagged_features)")
lagged = forecaster.create_lagged_features(df.filter(F.col("Ticker") == "AAPL"))
p = (lagged.select("Date", "Open", "High", "Low", "Close", "Volume",
                   "Close_lag_1", "Close_lag_30", "Open_lag_11", "High_lag_20",
                   "Low_lag_21", "Volume_lag_5", "target")
     .toPandas().sort_values("Date").reset_index(drop=True))
pairs = [
    ("Close_lag_1 = Close of the previous row", p["Close_lag_1"], p["Close"].shift(1)),
    ("Close_lag_30 = Close 30 rows back", p["Close_lag_30"], p["Close"].shift(30)),
    ("Open_lag_11 = Open 11 rows back", p["Open_lag_11"], p["Open"].shift(11)),
    ("High_lag_20 = High 20 rows back", p["High_lag_20"], p["High"].shift(20)),
    ("Low_lag_21 = Low 21 rows back", p["Low_lag_21"], p["Low"].shift(21)),
    ("Volume_lag_5 = Volume 5 rows back", p["Volume_lag_5"], p["Volume"].shift(5)),
    ("target = Close 6 rows ahead (7 days after the newest window day)", p["target"], p["Close"].shift(-6)),
]
for label, a, b in pairs:
    check(label, same(a.astype(float), b.astype(float)))

# ------------------------------------------------------------------ 3. Split
print("\n3. SPLIT AND LEAKAGE (recomputed with the same formulas as train())")
full = df.select("Ticker", "Date").toPandas()
full["Date"] = pd.to_datetime(full["Date"])
gap = FORECAST_DAYS - 1
counts = {"train": 0, "val": 0, "test": 0}
spans = {"train": [], "val": [], "test": []}
no_leak = True
for t, g in full.groupby("Ticker"):
    dates = g["Date"].sort_values().reset_index(drop=True)
    positions = list(range(LOOKBACK_DAYS, len(dates) - gap))  # full 30 lags and a known target
    m = len(positions)
    train_cut = int(np.floor(m * TRAIN_RATIO))
    val_cut = int(np.floor(m * (TRAIN_RATIO + VAL_RATIO)))
    parts = {
        "train": range(1, train_cut - gap + 1),
        "val": range(train_cut + 1, val_cut + 1),
        "test": range(val_cut + 1, m + 1),
    }
    for name, idx in parts.items():
        counts[name] += len(idx)
        spans[name] += [dates[positions[idx[0] - 1]], dates[positions[idx[-1] - 1]]]
    last_train_label_date = dates[positions[parts["train"][-1] - 1] + gap]
    first_val_date = dates[positions[parts["val"][0] - 1]]
    if not last_train_label_date < first_val_date:
        no_leak = False

for name in ("train", "val", "test"):
    lo, hi = min(spans[name]).strftime("%Y-%m-%d"), max(spans[name]).strftime("%Y-%m-%d")
    check(f"{name} dates {lo} to {hi} match the training run", (lo, hi) == EXPECTED_SPANS[name])
check("no training label falls inside the validation period", no_leak)
print(f"     recomputed row counts: {counts}")

# ------------------------------------------------------- 4. Saved models
print("\n4. SAVED MODELS")
check("config GBT settings equal the mentor's (100, 6, 0.1, 0.8)",
      (GBT_MAX_ITER, GBT_MAX_DEPTH, GBT_LEARNING_RATE, GBT_SUBSAMPLING_RATE) == (100, 6, 0.1, 0.8))
for label, path, lab_col, pred_col in [
    ("Dollar", GBT_MODEL_PATH, "label", "prediction"),
    ("Ratio", RATIO_MODEL_PATH, "ratio_label", "ratio_prediction"),
]:
    pm = PipelineModel.load(path)
    assembler, gbt = pm.stages[0], pm.stages[-1]
    params = {q.name: v for q, v in gbt.extractParamMap().items()}
    check(f"{label}: assembler has the same 150 features in the same order", list(assembler.getInputCols()) == names)
    check(f"{label}: model expects 150 features", gbt.numFeatures == 150)
    check(f"{label}: {len(gbt.trees)} trees", len(gbt.trees) == MENTOR["maxIter"])
    check(f"{label}: maxIter/maxDepth/stepSize/subsamplingRate are the mentor's",
          params.get("maxIter") == 100 and params.get("maxDepth") == 6
          and abs(params.get("stepSize", 0) - 0.1) < 1e-9
          and abs(params.get("subsamplingRate", 0) - 0.8) < 1e-9,
          str({k: params.get(k) for k in MENTOR}))
    check(f"{label}: label column is '{lab_col}', prediction column is '{pred_col}'",
          params.get("labelCol") == lab_col and params.get("predictionCol") == pred_col)

# ------------------------------------------------------- 5. Metrics files
print("\n5. METRICS FILES")
with open(DOLLAR_METRICS_PATH) as f:
    dol = json.load(f)
with open(RATIO_METRICS_PATH) as f:
    rat = json.load(f)
for label, rep in (("Dollar", dol), ("Ratio", rat)):
    mt = rep["metrics"]
    keys_ok = all(s in mt and all(k in mt[s] for k in ("rmse", "mae", "r2", "mean_pct_error"))
                  for s in ("train", "val", "test", "baseline_test"))
    check(f"{label} JSON: train/val/test/baseline_test with rmse, mae, r2, mean_pct_error", keys_ok)
    if keys_ok:
        check(f"{label} JSON: all metric values are finite",
              all(np.isfinite(v) for s in mt.values() for v in s.values()))
    check(f"{label} JSON: row counts equal the recomputed split {counts}", rep["rows"] == counts)
    check(f"{label} JSON: 5 tickers in the per-ticker table",
          {r["Ticker"] for r in rep["per_ticker_test"]} == set(DEFAULT_TICKERS))
    check(f"{label} JSON: 10 top features and 150 features recorded",
          len(rep["top_features"]) == 10 and rep["hyperparameters"]["num_features"] == 150)
    check(f"{label} JSON: hyperparameters are the mentor's",
          all(rep["hyperparameters"][k] == v for k, v in MENTOR.items()))
check("Both reports have the same naive baseline on test",
      all(abs(dol["metrics"]["baseline_test"][k] - rat["metrics"]["baseline_test"][k]) < 1e-6
          for k in ("rmse", "mae", "r2", "mean_pct_error")))

# ------------------------------------ 6. Original files are identical to backups
print("\n6. ORIGINALS vs BACKUPS (byte for byte)")
check("dollar model folder == spark_gbt_forecaster_dollar_backup",
      tree_hash(GBT_MODEL_PATH) == tree_hash(GBT_MODEL_PATH + "_dollar_backup"))
check("gbt_metrics.json == gbt_metrics_dollar_backup.json",
      file_hash(DOLLAR_METRICS_PATH) == file_hash(DOLLAR_METRICS_PATH.replace(".json", "_dollar_backup.json")))
check("spark_gbt_forecaster.py == spark_gbt_forecaster_dollar_backup.py",
      file_hash(os.path.join("ml_models", "spark_gbt_forecaster.py"))
      == file_hash(os.path.join("ml_models", "spark_gbt_forecaster_dollar_backup.py")))

print(f"\nSUMMARY: {sum(results)} of {len(results)} checks passed")
spark.stop()
sys.exit(0 if all(results) else 1)