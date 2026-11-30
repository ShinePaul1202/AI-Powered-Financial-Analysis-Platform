"""
Investment Classifier (Task 5) - Random Forest, High / Medium / Low

HOW IT WORKS
1. Samples: each sample is one 90-trading-day window of one stock. Windows move
   back from the newest date in steps of 5 days. The first 90 rows of every
   stock are skipped, because the indicators are still warming up there.
2. Features: 17 aggregate numbers per window (see FEATURE_DEFINITIONS).
3. Label: a composite score (0-10) is calculated for every window and turned
   into High / Medium / Low with the mentor's thresholds (config values).
4. Model: scikit-learn RandomForestClassifier (RF_N_ESTIMATORS trees, seed
   RANDOM_STATE, other settings are scikit-learn defaults, nothing is tuned).
5. Split: chronological, per stock. oldest windows = train, then a gap, then the
   newest windows = test. The gap removes windows that would share trading days
   with the test windows. There is no validation split because nothing is tuned.

PROPOSED ASSUMPTIONS (the README does NOT define these)
The README gives the score formula and the weights, but not how to turn each part
into a 0-10 number. The rules in SCORE_RULES and the constants below are proposed
assumptions. They can be changed here, and the report file records them.

HONEST LIMITS
- The label is calculated from the same kind of numbers the model sees, so high
  accuracy shows that the model learned the scoring rule. It does not show that
  it predicts which stock earns more.
- Neighbouring windows overlap, so the real number of independent test cases is
  much smaller than the number of test rows.

Usage: python -m ml_models.investment_classifier
"""

import json
import math
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    CLASSIFIER_MODEL_PATH, RANDOM_STATE, RF_N_ESTIMATORS,
    HIGH_SCORE_THRESHOLD, MEDIUM_SCORE_THRESHOLD,
    PROCESSED_PARQUET_PATH, GBT_MODEL_PATH,
)

# The report goes next to the GBT outputs, in its own new file
REPORT_PATH = os.path.join(os.path.dirname(GBT_MODEL_PATH), "classifier_report.json")

# ----------------------------------------------------------------------------
# Window and split settings (proposed design)
# ----------------------------------------------------------------------------
WINDOW_DAYS = 90        # trading days in one window
STEP_DAYS = 5           # windows move back in steps of 5 days
WARMUP_ROWS = 90        # first rows of each stock are skipped (indicator warm-up)
TEST_FRACTION = 0.2     # newest 20% of the windows of each stock = test

# ----------------------------------------------------------------------------
# Score settings (weights are the mentor's; the scaling constants are PROPOSED)
# ----------------------------------------------------------------------------
WEIGHTS = {
    "Return_Score": 0.30,
    "Trend_Score": 0.20,
    "RSI_Score": 0.15,
    "Volatility_Score": 0.15,
    "Sharpe_Score": 0.20,
}
RETURN_FULL_SCALE = 0.25        # PROPOSED: total return of +25% -> 10, -25% -> 0
VOLATILITY_ZERO_SCORE = 0.04    # PROPOSED: daily volatility of 4% or more -> 0
SHARPE_FULL_SCALE = 0.15        # PROPOSED: window Sharpe of +0.15 -> 10, -0.15 -> 0

CLASSES = ["High", "Medium", "Low"]

SCORE_RULES = {
    "Return_Score": "clip(5 + 5 * Total_Return / 0.25, 0, 10): 0% return = 5, +25% = 10, -25% = 0 (PROPOSED)",
    "Trend_Score": "5 points if MA7_vs_MA30 > 0, plus 5 points if MA30_vs_MA90 > 0 (PROPOSED)",
    "RSI_Score": "clip(10 - abs(Current_RSI - 50) / 5, 0, 10): 10 at RSI 50, 0 at RSI 0 or 100 (PROPOSED)",
    "Volatility_Score": "clip(10 - 10 * Volatility / 0.04, 0, 10): 10 at 0%, 0 at 4% daily or more (PROPOSED)",
    "Sharpe_Score": "clip(5 + 5 * Sharpe_Ratio / 0.15, 0, 10): 0 = 5, +0.15 = 10, -0.15 = 0 (PROPOSED)",
    "Composite_Score": "0.30*Return + 0.20*Trend + 0.15*RSI + 0.15*Volatility + 0.20*Sharpe (weights from the mentor)",
    "Labels": f"High if score >= {HIGH_SCORE_THRESHOLD}, Medium if score >= {MEDIUM_SCORE_THRESHOLD}, otherwise Low (config values)",
}

# "window" = the 90 trading days of one sample; "last" = the last day of the window
FEATURE_DEFINITIONS = {
    "Total_Return": "last Close / first Close in the window - 1",
    "Return_7d": "last Close / Close 7 rows before the last day - 1",
    "Return_30d": "last Close / Close 30 rows before the last day - 1",
    "Avg_RSI": "mean of the RSI column over the window",
    "Current_RSI": "RSI on the last day",
    "Volatility": "sample standard deviation (ddof=1) of Daily_Return over the window",
    "Sharpe_Ratio": "mean(Daily_Return) / std(Daily_Return) over the window; not annualised, no risk-free rate; 0 if std is 0",
    "MA7_vs_MA30": "MA_7 / MA_30 - 1 on the last day",
    "MA30_vs_MA90": "MA_30 / MA_90 - 1 on the last day",
    "Close_vs_MA30": "last Close / MA_30 on the last day - 1",
    "Close_vs_MA90": "last Close / MA_90 on the last day - 1",
    "Avg_Daily_Return": "mean of Daily_Return over the window",
    "Up_Day_Ratio": "share of days in the window with Daily_Return > 0",
    "Max_Drawdown": "minimum of (Close / running maximum of Close - 1) over the window; zero or negative",
    "Range_Position": "(last Close - lowest Close) / (highest Close - lowest Close); 0.5 if the range is 0",
    "Volume_Ratio": "mean Volume of the last 7 days / mean Volume of the whole window",
    "Volatility_Pct": "Volatility column from Task 2 (30-day std of the Close price) on the last day / last Close",
}
FEATURE_NAMES = list(FEATURE_DEFINITIONS.keys())  # exactly 17

NEEDED_COLUMNS = ["Ticker", "Date", "Close", "Volume", "MA_7", "MA_30", "MA_90",
                  "RSI", "Volatility", "Daily_Return"]


def _clip(value, low=0.0, high=10.0):
    return max(low, min(high, value))


def _plain(obj):
    """Convert numpy / pandas values so that json can save them."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    return obj


def _day(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


class InvestmentClassifier:
    """Rolling-window investment classification (High / Medium / Low)."""

    def __init__(self):
        self.model = None
        self.feature_names = FEATURE_NAMES

    # ------------------------------------------------------------------ data
    def load_data(self, path=PROCESSED_PARQUET_PATH):
        """Read the processed Parquet file with pandas (no Spark needed)."""
        df = pd.read_parquet(path)
        missing = [c for c in NEEDED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns in {path}: {missing}")
        df = df[NEEDED_COLUMNS].copy()
        df["Date"] = pd.to_datetime(df["Date"])
        return df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    @staticmethod
    def check_alignment(frames):
        """True if every stock has exactly the same trading dates."""
        tickers = list(frames)
        reference = frames[tickers[0]]["Date"].tolist()
        return all(frames[t]["Date"].tolist() == reference for t in tickers)

    @staticmethod
    def window_positions(n_rows):
        """
        (start, end) row positions of every window of one stock, oldest first.
        The newest window ends on the last row. Windows move back in steps of
        STEP_DAYS and must start after the first WARMUP_ROWS rows.
        """
        ends = []
        end = n_rows - 1
        while end - (WINDOW_DAYS - 1) >= WARMUP_ROWS:
            ends.append(end)
            end -= STEP_DAYS
        ends.reverse()
        return [(e - WINDOW_DAYS + 1, e) for e in ends]

    # -------------------------------------------------------------- features
    @staticmethod
    def engineer_features(window):
        """The 17 aggregate features of one 90-day window (see FEATURE_DEFINITIONS)."""
        if len(window) != WINDOW_DAYS:
            raise ValueError(f"A window needs {WINDOW_DAYS} rows, got {len(window)}")

        close = window["Close"].to_numpy(dtype=float)
        volume = window["Volume"].to_numpy(dtype=float)
        rets = window["Daily_Return"].to_numpy(dtype=float)
        rsi = window["RSI"].to_numpy(dtype=float)
        last = window.iloc[-1]

        std = float(np.std(rets, ddof=1))
        mean_ret = float(np.mean(rets))
        price_range = float(close.max() - close.min())

        return {
            "Total_Return": float(close[-1] / close[0] - 1),
            "Return_7d": float(close[-1] / close[-8] - 1),
            "Return_30d": float(close[-1] / close[-31] - 1),
            "Avg_RSI": float(np.mean(rsi)),
            "Current_RSI": float(rsi[-1]),
            "Volatility": std,
            "Sharpe_Ratio": mean_ret / std if std > 0 else 0.0,
            "MA7_vs_MA30": float(last["MA_7"] / last["MA_30"] - 1),
            "MA30_vs_MA90": float(last["MA_30"] / last["MA_90"] - 1),
            "Close_vs_MA30": float(close[-1] / last["MA_30"] - 1),
            "Close_vs_MA90": float(close[-1] / last["MA_90"] - 1),
            "Avg_Daily_Return": mean_ret,
            "Up_Day_Ratio": float(np.mean(rets > 0)),
            "Max_Drawdown": float(np.min(close / np.maximum.accumulate(close) - 1)),
            "Range_Position": float((close[-1] - close.min()) / price_range) if price_range > 0 else 0.5,
            "Volume_Ratio": float(np.mean(volume[-7:]) / np.mean(volume)),
            "Volatility_Pct": float(last["Volatility"] / close[-1]),
        }

    @staticmethod
    def calculate_composite_score(features):
        """
        Composite score (0-10) from 6 of the 17 features.
        Returns (score, dict of the five 0-10 parts). Scaling rules: SCORE_RULES.
        """
        parts = {
            "Return_Score": _clip(5.0 + 5.0 * features["Total_Return"] / RETURN_FULL_SCALE),
            "Trend_Score": 5.0 * (features["MA7_vs_MA30"] > 0) + 5.0 * (features["MA30_vs_MA90"] > 0),
            "RSI_Score": _clip(10.0 - abs(features["Current_RSI"] - 50.0) / 5.0),
            "Volatility_Score": _clip(10.0 - 10.0 * features["Volatility"] / VOLATILITY_ZERO_SCORE),
            "Sharpe_Score": _clip(5.0 + 5.0 * features["Sharpe_Ratio"] / SHARPE_FULL_SCALE),
        }
        score = sum(WEIGHTS[name] * value for name, value in parts.items())
        return float(score), parts

    @staticmethod
    def label_from_score(score):
        if score >= HIGH_SCORE_THRESHOLD:
            return "High"
        if score >= MEDIUM_SCORE_THRESHOLD:
            return "Medium"
        return "Low"

    # --------------------------------------------------------------- samples
    def build_samples(self, frames):
        """One row per window: 17 features, score, label, start / end dates."""
        rows = []
        for ticker, frame in frames.items():
            for k, (start, end) in enumerate(self.window_positions(len(frame))):
                window = frame.iloc[start:end + 1]
                features = self.engineer_features(window)
                score, _ = self.calculate_composite_score(features)
                row = {
                    "Ticker": ticker,
                    "Window_Index": k,
                    "Start_Pos": start,
                    "End_Pos": end,
                    "Start_Date": frame["Date"].iloc[start],
                    "End_Date": frame["Date"].iloc[end],
                }
                row.update(features)
                row["Score"] = score
                row["Label"] = self.label_from_score(score)
                rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def split_samples(samples):
        """
        Chronological split, calculated separately for every stock from its own
        windows (so it stays correct even if the stocks had different dates).
          train = oldest windows, gap = dropped, test = newest TEST_FRACTION.
        Windows that are (WINDOW_DAYS / STEP_DAYS) steps apart share no days, so
        the gap is that many steps minus 1 windows.
        """
        gap_windows = math.ceil(WINDOW_DAYS / STEP_DAYS) - 1
        samples["Split"] = "gap"
        info = {}
        for ticker, group in samples.groupby("Ticker"):
            idx = group.index.to_list()  # oldest -> newest
            n = len(idx)
            n_test = int(round(n * TEST_FRACTION))
            test_start = n - n_test
            train_end = test_start - 1 - gap_windows  # position of the last train window
            if n_test < 1 or train_end < 0:
                raise ValueError(f"{ticker}: not enough windows ({n}) for train / gap / test")
            samples.loc[idx[:train_end + 1], "Split"] = "train"
            samples.loc[idx[test_start:], "Split"] = "test"
            info[ticker] = {
                "n_windows": n,
                "n_train": train_end + 1,
                "n_gap": test_start - (train_end + 1),
                "n_test": n_test,
                "last_train_window": train_end,
                "first_test_window": test_start,
            }
        return info

    @staticmethod
    def verify_gap(frames, samples):
        """
        Check the train / test gap with the ACTUAL dates of every window:
        collect all trading days used by train windows and by test windows and
        confirm that no day is in both.
        """
        results = []
        for ticker, group in samples.groupby("Ticker"):
            dates = frames[ticker]["Date"]
            train = group[group["Split"] == "train"]
            test = group[group["Split"] == "test"]
            train_days, test_days = set(), set()
            for s, e in zip(train["Start_Pos"], train["End_Pos"]):
                train_days.update(dates.iloc[s:e + 1])
            for s, e in zip(test["Start_Pos"], test["End_Pos"]):
                test_days.update(dates.iloc[s:e + 1])
            shared = train_days & test_days
            last_train, first_test = train.iloc[-1], test.iloc[0]
            ok = len(shared) == 0 and last_train["End_Date"] < first_test["Start_Date"]
            results.append({
                "ticker": ticker,
                "last_train_window": f"{_day(last_train['Start_Date'])} to {_day(last_train['End_Date'])}",
                "first_test_window": f"{_day(first_test['Start_Date'])} to {_day(first_test['End_Date'])}",
                "shared_trading_days": len(shared),
                "passed": bool(ok),
            })
        return results

    @staticmethod
    def hand_check(window, features, score):
        """Recalculate some features and the score in plain Python and compare."""
        close = [float(x) for x in window["Close"]]
        rets = [float(x) for x in window["Daily_Return"]]
        n = len(rets)
        mean = sum(rets) / n
        std = (sum((r - mean) ** 2 for r in rets) / (n - 1)) ** 0.5
        total = close[-1] / close[0] - 1
        sharpe = mean / std if std > 0 else 0.0
        peak, drawdown = close[0], 0.0
        for c in close:
            peak = max(peak, c)
            drawdown = min(drawdown, c / peak - 1)
        ups = sum(1 for r in rets if r > 0) / n

        def limit(x):
            return 0.0 if x < 0 else 10.0 if x > 10 else x

        last = window.iloc[-1]
        trend = (5.0 if last["MA_7"] > last["MA_30"] else 0.0) + (5.0 if last["MA_30"] > last["MA_90"] else 0.0)
        by_hand = (
            0.30 * limit(5 + 5 * total / RETURN_FULL_SCALE)
            + 0.20 * trend
            + 0.15 * limit(10 - abs(float(last["RSI"]) - 50) / 5)
            + 0.15 * limit(10 - 10 * std / VOLATILITY_ZERO_SCORE)
            + 0.20 * limit(5 + 5 * sharpe / SHARPE_FULL_SCALE)
        )
        pairs = [
            (features["Total_Return"], total), (features["Volatility"], std),
            (features["Sharpe_Ratio"], sharpe), (features["Max_Drawdown"], drawdown),
            (features["Up_Day_Ratio"], ups), (score, by_hand),
        ]
        return all(abs(a - b) < 1e-9 for a, b in pairs)

    # ----------------------------------------------------------------- train
    def train(self, df=None):
        """Build samples, run the checks, train the Random Forest and save everything."""
        print("=" * 62)
        print("INVESTMENT CLASSIFIER (Random Forest)")
        print("=" * 62)

        if df is None:
            df = self.load_data()
        frames = {t: g.reset_index(drop=True) for t, g in df.groupby("Ticker")}
        print("Rows per ticker: " + ", ".join(f"{t} {len(f)}" for t, f in frames.items()))

        # Check 1: are the trading dates of all stocks the same?
        aligned = self.check_alignment(frames)
        if aligned:
            print("Dates aligned: all stocks have identical trading dates.")
        else:
            print("NOTE: the stocks do NOT have identical dates. Windows and the split "
                  "are calculated separately for each stock (they always are).")

        samples = self.build_samples(frames)
        info = self.split_samples(samples)

        checks = []

        def check(name, ok, detail=""):
            checks.append({"check": name, "passed": bool(ok), "detail": detail})
            print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail else ""))

        print("\nCHECKS BEFORE TRAINING")
        check("17 feature names", len(FEATURE_NAMES) == 17 and len(set(FEATURE_NAMES)) == 17)
        check("score weights add up to 1", abs(sum(WEIGHTS.values()) - 1.0) < 1e-12)
        check("all feature and score values are finite",
              bool(np.isfinite(samples[FEATURE_NAMES + ["Score"]].to_numpy(dtype=float)).all()))

        # Check 2: train / test gap with actual window dates
        gap_results = self.verify_gap(frames, samples)
        for r in gap_results:
            check(f"{r['ticker']}: no trading day is in both train and test",
                  r["passed"],
                  f"last train window {r['last_train_window']}; first test window "
                  f"{r['first_test_window']}; shared days {r['shared_trading_days']}")

        newest = samples[samples["Ticker"] == list(frames)[0]].iloc[-1]
        first_frame = frames[list(frames)[0]]
        newest_window = first_frame.iloc[int(newest["Start_Pos"]):int(newest["End_Pos"]) + 1]
        check("plain-Python recalculation matches the newest window of "
              f"{list(frames)[0]}",
              self.hand_check(newest_window, self.engineer_features(newest_window), float(newest["Score"])))

        if not all(c["passed"] for c in checks):
            raise RuntimeError("A check failed. Stopping before training. Send me the output above.")
        print(f"All {len(checks)} checks passed.")

        # Split summary
        print("\nWINDOWS AND SPLIT (oldest -> newest)")
        cut_dates = set()
        for t, i in info.items():
            g = samples[samples["Ticker"] == t]
            tr, te = g[g["Split"] == "train"], g[g["Split"] == "test"]
            cut_dates.add((tr["End_Date"].iloc[-1], te["Start_Date"].iloc[0]))
            print(f"  {t:<6} windows {i['n_windows']}: train {i['n_train']} "
                  f"({_day(tr['Start_Date'].iloc[0])} to {_day(tr['End_Date'].iloc[-1])}), "
                  f"gap {i['n_gap']}, test {i['n_test']} "
                  f"({_day(te['Start_Date'].iloc[0])} to {_day(te['End_Date'].iloc[-1])})")
        print("  Same cut dates for every stock: " + ("yes" if len(cut_dates) == 1 else "no (per-stock dates used)"))

        train = samples[samples["Split"] == "train"]
        test = samples[samples["Split"] == "test"]
        print(f"  Total: train {len(train)}, gap {int((samples['Split'] == 'gap').sum())}, test {len(test)}")

        counts = {
            name: part["Label"].value_counts().reindex(CLASSES, fill_value=0).to_dict()
            for name, part in (("train", train), ("test", test))
        }
        print("\nCLASS COUNTS (High / Medium / Low, from the score rule)")
        for name in ("train", "test"):
            print(f"  {name:<5}: " + ", ".join(f"{c} {counts[name][c]}" for c in CLASSES))
        if train["Label"].nunique() < 2:
            print("WARNING: the training set has only one class. The result will not mean much.")

        # Train
        x_train, y_train = train[FEATURE_NAMES], train["Label"]
        x_test, y_test = test[FEATURE_NAMES], test["Label"]
        print(f"\nTraining Random Forest ({RF_N_ESTIMATORS} trees, seed {RANDOM_STATE})...")
        self.model = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE)
        self.model.fit(x_train, y_train)
        y_pred = self.model.predict(x_test)

        # Metrics on the test windows
        present = [c for c in CLASSES if (y_test == c).any()]
        macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
            y_test, y_pred, labels=present, average="macro", zero_division=0)
        per_p, per_r, per_f, per_s = precision_recall_fscore_support(
            y_test, y_pred, labels=CLASSES, zero_division=0)
        accuracy = float(accuracy_score(y_test, y_pred))
        majority = y_train.value_counts().idxmax()
        baseline_accuracy = float((y_test == majority).mean())

        print("\n" + "=" * 62)
        print("TEST RESULTS (newest windows, never used for training)")
        print("=" * 62)
        print(f"Accuracy:            {accuracy:.3f}")
        print(f"Precision (macro):   {macro_p:.3f}")
        print(f"Recall (macro):      {macro_r:.3f}")
        print(f"F1 (macro):          {macro_f:.3f}")
        print(f"Macro averages use only the classes present in the test set: {present}")
        print(f"Baseline accuracy if you always guess '{majority}' (most common in train): {baseline_accuracy:.3f}")
        per_class = pd.DataFrame({"Precision": per_p, "Recall": per_r, "F1": per_f, "Test rows": per_s}, index=CLASSES)
        print("\nPer class:")
        print(per_class.round(3).to_string())
        matrix = pd.DataFrame(confusion_matrix(y_test, y_pred, labels=CLASSES),
                              index=[f"true {c}" for c in CLASSES],
                              columns=[f"pred {c}" for c in CLASSES])
        print("\nConfusion matrix:")
        print(matrix.to_string())
        print("\nReminder: the label comes from a formula of the features, and test windows "
              "overlap each other. Read these numbers with care.")

        importances = pd.Series(self.model.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
        print("\nTop 10 features:")
        for name, value in importances.head(10).items():
            print(f"  {name:<18} {value:.4f}")

        # Current classification: the newest window of every stock
        latest_rows = []
        for ticker, group in samples.groupby("Ticker"):
            row = group.iloc[-1]
            features = {name: float(row[name]) for name in FEATURE_NAMES}
            score, parts = self.calculate_composite_score(features)
            latest_rows.append({
                "Ticker": ticker,
                "Window_End": _day(row["End_Date"]),
                "Score": score,
                "Rule_Label": self.label_from_score(score),
                "RF_Label": str(self.model.predict(pd.DataFrame([features])[FEATURE_NAMES])[0]),
                **parts,
            })
        latest = pd.DataFrame(latest_rows)
        print("\nCURRENT CLASSIFICATION (window ending on each stock's latest date)")
        print(latest[["Ticker", "Window_End", "Score", "Rule_Label", "RF_Label"]].round(2).to_string(index=False))
        print("These are real calculated values, not the README examples.")

        # Save the model
        os.makedirs(os.path.dirname(CLASSIFIER_MODEL_PATH) or ".", exist_ok=True)
        joblib.dump({"model": self.model, "feature_names": FEATURE_NAMES,
                     "classes": [str(c) for c in self.model.classes_]}, CLASSIFIER_MODEL_PATH)
        print(f"\nModel saved: {CLASSIFIER_MODEL_PATH}")

        # Save the report (for the dashboard and the documentation)
        report = {
            "settings": {
                "window_days": WINDOW_DAYS, "step_days": STEP_DAYS, "warmup_rows": WARMUP_ROWS,
                "test_fraction": TEST_FRACTION, "gap_windows": math.ceil(WINDOW_DAYS / STEP_DAYS) - 1,
                "n_estimators": RF_N_ESTIMATORS, "random_state": RANDOM_STATE,
                "high_threshold": HIGH_SCORE_THRESHOLD, "medium_threshold": MEDIUM_SCORE_THRESHOLD,
                "weights": WEIGHTS,
            },
            "proposed_assumptions_note": "The 0-10 scaling rules in score_rules are proposed assumptions; the README does not define them.",
            "score_rules": SCORE_RULES,
            "feature_definitions": FEATURE_DEFINITIONS,
            "dates_aligned": aligned,
            "split": info,
            "split_totals": {"train": len(train), "gap": int((samples["Split"] == "gap").sum()), "test": len(test)},
            "class_counts": counts,
            "checks": checks,
            "gap_verification": gap_results,
            "test_metrics": {
                "accuracy": accuracy, "precision_macro": float(macro_p),
                "recall_macro": float(macro_r), "f1_macro": float(macro_f),
                "classes_in_test": present,
                "majority_class_baseline_accuracy": baseline_accuracy,
                "per_class": per_class.round(6).to_dict(orient="index"),
                "confusion_matrix": matrix.to_dict(orient="index"),
            },
            "top_features": [{"feature": n, "importance": float(v)} for n, v in importances.head(10).items()],
            "all_feature_importances": {n: float(v) for n, v in importances.items()},
            "latest_classification": latest.to_dict(orient="records"),
            "limits": [
                "The label is calculated from the features, so accuracy shows the model learned the scoring rule, not that it predicts returns.",
                "Neighbouring windows overlap, so the real number of independent test cases is much smaller than the number of test rows.",
                "Only five stocks are used.",
            ],
        }
        with open(REPORT_PATH, "w") as f:
            json.dump(_plain(report), f, indent=2)
        print(f"Report saved: {REPORT_PATH}")
        return report


def run_classification():
    return InvestmentClassifier().train()


if __name__ == "__main__":
    run_classification()