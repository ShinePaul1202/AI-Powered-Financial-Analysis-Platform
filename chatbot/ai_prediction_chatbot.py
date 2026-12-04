"""
AI Prediction Chatbot (Task 6)

A Streamlit chat that can
  1. show data from the SQLite database          ("Show TSLA data")
  2. forecast prices with a saved Spark GBT model ("Predict AAPL next 7 days")
  3. answer general questions with Llama 3.2      ("What is RSI?")

HOW IT WORKS
- detect_intent() decides what the user wants with plain keywords and patterns
  (no LLM). Prediction is checked first, then data, otherwise general chat.
- get_response() returns a plain dictionary {intent, text, table, image}. It does
  NOT need Streamlit, so it can be tested and reused. The Streamlit screen is
  only in main() at the bottom of this file.
- Spark is started LAZILY, only when the first forecast is requested, with a
  small memory setting (SPARK_PREDICT_MEMORY). Your laptop has little RAM, so
  check that this setting works and change it here if needed.
- The forecasting model is chosen by FORECAST_MODEL below: "dollar" (the
  original model, default) or "ratio" (the experimental ratio model).

HONEST LIMITS (also shown in every forecast answer)
- About 1% random variation is added to each forecast value. It is not skill.
- The performance numbers shown are read from the saved metrics files, not typed
  in here. On the newest test data neither GBT model beat the naive baseline.
- This is an educational project, not financial advice.

Usage: streamlit run chatbot/ai_prediction_chatbot.py --server.port 8502
"""

import base64
import inspect
import io
import json
import os
import re
import sys
import time

import matplotlib
matplotlib.use("Agg")  # draw charts in memory, no window
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    OLLAMA_HOST, OLLAMA_MODEL, CHATBOT_PORT,
    GBT_MODEL_PATH, PROCESSED_PARQUET_PATH,
    LOOKBACK_DAYS, FORECAST_DAYS, DEFAULT_TICKERS,
)
from sql_interface.database_manager import DatabaseManager

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
FORECAST_MODEL = "dollar"        # "dollar" (default, original model) or "ratio"
SPARK_PREDICT_MEMORY = "1g"      # Spark driver memory for forecasts (check on your laptop)
DEFAULT_DAYS = 7                 # forecast length when the user gives none
MAX_DAYS = 14                    # longest forecast (each day is one model call)
DATA_DAYS = 10                   # rows shown for a data question
GRAPH_HISTORY_DAYS = 30          # past days drawn in the chart
LLM_MAX_TOKENS = 250             # limit on the length of a Llama answer
LLM_TEMPERATURE = 0.3

SUPPORTED_TICKERS = [t.upper() for t in DEFAULT_TICKERS]
COMPANY_NAMES = {
    "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL",
    "alphabet": "GOOGL", "amazon": "AMZN", "tesla": "TSLA",
}

PREDICTION_PATTERN = re.compile(
    r"\b(predict\w*|forecast\w*|projection\w*|future price|"
    r"next\s+\d+\s+(?:trading\s+|business\s+)?days?)\b", re.IGNORECASE)
WILL_PATTERN = re.compile(r"\b(will|going to|gonna)\b", re.IGNORECASE)
DATA_PATTERN = re.compile(
    r"\b(show|data|tell me about|latest|history|historical|indicators?|how is|how has|overview)\b",
    re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are the assistant of a student project that analyses five US stocks "
    "(AAPL, MSFT, GOOGL, AMZN, TSLA). Explain finance, statistics and machine "
    "learning concepts in plain, simple language, in at most four short sentences. "
    "You have no live market data. Use only the figures given in the context below, "
    "if there are any, and never invent prices, returns or forecasts. "
    "Never tell the user to buy, sell or hold a stock, and never say whether a stock "
    "is a good or bad investment. If asked, say in one sentence that this project is "
    "educational and cannot give investment advice. After that sentence you may state "
    "the latest figures from the context as plain numbers, or explain in general what "
    "an indicator measures. Do not say what a figure means for the future of this "
    "particular stock, and do not call any figure good, bad, bullish or bearish. "
    "If you do not know, say so."
    "Avoid predictions about future stock movements, even when explaining "
    "indicators. Explain indicators only in general terms. "
    "When refusing investment advice, use only one short refusal sentence, "
    "then provide relevant neutral figures if available. "
)

TABLE_NAMES = {
    "date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close",
    "volume": "Volume", "ma_7": "MA_7", "ma_30": "MA_30", "ma_90": "MA_90",
    "rsi": "RSI", "volatility": "Volatility", "daily_return": "Daily_Return",
    "sharpe_ratio": "Sharpe_Ratio",
}


class AIPredictionChatbot:
    """Database + forecast + LLM chatbot. get_response() does not need Streamlit."""

    def __init__(self, db=None):
        self.db = db or DatabaseManager()
        self._spark = None
        self._forecaster = None
        self._spark_df = None
        self._model_info = None  # (label, metrics_path) of the loaded model

    def close(self):
        """Stop Spark (frees memory)."""
        if self._spark is not None:
            self._spark.stop()
        self._spark = None
        self._forecaster = None
        self._spark_df = None

    # ------------------------------------------------------------- database
    def get_stock_data(self, ticker, days=None):
        """Data of one stock from SQLite, oldest to newest (last N days if given)."""
        return self.db.get_stock_data(ticker, days)

    def query_database(self, ticker, days=DATA_DAYS):
        """The last N days of one stock (lowercase column names, text dates)."""
        return self.get_stock_data(ticker, days)

    # --------------------------------------------------------------- intent
    @staticmethod
    def _find_tickers(message):
        """Tickers found by symbol or company name, in the order they appear."""
        text = message.lower()
        hits = []
        for ticker in SUPPORTED_TICKERS:
            match = re.search(rf"\b{ticker.lower()}\b", text)
            if match:
                hits.append((match.start(), ticker))
        for name, ticker in COMPANY_NAMES.items():
            if ticker in SUPPORTED_TICKERS:
                match = re.search(rf"\b{name}\b", text)
                if match:
                    hits.append((match.start(), ticker))
        ordered = []
        for _, ticker in sorted(hits):
            if ticker not in ordered:
                ordered.append(ticker)
        return ordered

    @staticmethod
    def _find_days(message):
        """(days to use, days requested or None, was it cut to MAX_DAYS)"""
        match = re.search(
            r"(\d+)\s*[- ]?\s*(?:trading\s+|business\s+)?(?:days?|d)\b", message.lower())
        if not match:
            return DEFAULT_DAYS, None, False
        requested = int(match.group(1))
        if requested < 1:
            return DEFAULT_DAYS, requested, False
        if requested > MAX_DAYS:
            return MAX_DAYS, requested, True
        return requested, requested, False

    def detect_intent(self, message):
        """
        Decide what the user wants. Returns a dictionary:
          intent: 'prediction', 'data' or 'chat'
          ticker: first ticker found (or None), other_tickers: the rest
          days: forecast length to use, days_requested, days_capped
        """
        tickers = self._find_tickers(message)
        days, requested, capped = self._find_days(message)
        if PREDICTION_PATTERN.search(message):
            intent = "prediction"
        elif tickers and WILL_PATTERN.search(message):
            intent = "prediction"
        elif tickers and DATA_PATTERN.search(message):
            intent = "data"
        else:
            intent = "chat"
        return {
            "intent": intent,
            "ticker": tickers[0] if tickers else None,
            "other_tickers": tickers[1:],
            "days": days,
            "days_requested": requested,
            "days_capped": capped,
        }

    # ---------------------------------------------------- Spark and forecast
    @staticmethod
    def _model_settings():
        """(forecaster class, saved model path, metrics file, label) for FORECAST_MODEL"""
        if FORECAST_MODEL == "dollar":
            from ml_models.spark_gbt_forecaster import SparkGBTForecaster, METRICS_PATH
            return SparkGBTForecaster, GBT_MODEL_PATH, METRICS_PATH, "dollar GBT"
        if FORECAST_MODEL == "ratio":
            from ml_models.spark_gbt_ratio_forecaster import (
                SparkGBTRatioForecaster, RATIO_MODEL_PATH, RATIO_METRICS_PATH,
            )
            return SparkGBTRatioForecaster, RATIO_MODEL_PATH, RATIO_METRICS_PATH, "ratio GBT"
        raise ValueError(f'FORECAST_MODEL must be "dollar" or "ratio", not "{FORECAST_MODEL}"')

    def _get_spark(self):
        """Start Spark only when it is needed (first forecast)."""
        if self._spark is None:
            from pyspark.sql import SparkSession
            print(f"[chatbot] Starting Spark (driver memory {SPARK_PREDICT_MEMORY})...")
            self._spark = (
                SparkSession.builder
                .appName("FinancialChatbot")
                .master("local[2]")
                .config("spark.driver.memory", SPARK_PREDICT_MEMORY)
                .config("spark.sql.shuffle.partitions", "4")
                .config("spark.ui.enabled", "false")
                .config("spark.pyspark.python", sys.executable)
                .config("spark.pyspark.driver.python", sys.executable)
                .getOrCreate()
            )
            self._spark.sparkContext.setLogLevel("ERROR")
        return self._spark

    def _ensure_forecaster(self):
        """Load the saved model and the historical data once."""
        if self._forecaster is not None:
            return
        forecaster_class, model_path, metrics_path, label = self._model_settings()
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Saved model not found: {model_path}")
        if not os.path.exists(PROCESSED_PARQUET_PATH):
            raise FileNotFoundError(f"Processed data not found: {PROCESSED_PARQUET_PATH}")
        spark = self._get_spark()
        forecaster = forecaster_class(spark, LOOKBACK_DAYS, FORECAST_DAYS)
        forecaster.load_model(model_path)
        self._spark_df = spark.read.parquet(PROCESSED_PARQUET_PATH)
        self._forecaster = forecaster
        self._model_info = (label, metrics_path)
        print(f"[chatbot] Forecast model ready: {label}")

    def get_prediction(self, ticker, num_days=DEFAULT_DAYS):
        """
        Forecast the next num_days weekdays with the saved Spark GBT model.
        Returns a pandas DataFrame (Ticker, Date, Model_Output, Predicted_Close,
        plus Model_Ratio for the ratio model).
        """
        num_days = max(1, min(int(num_days), MAX_DAYS))
        self._ensure_forecaster()
        return self._forecaster.predict_future(self._spark_df, ticker, num_days)

    # ---------------------------------------------------------------- graph
    def generate_prediction_graph(self, ticker, history, forecast):
        """
        Chart of the last days (actual close) and the forecast, as a base64 PNG string.

        Args:
            history: DataFrame from query_database (lowercase columns)
            forecast: DataFrame from get_prediction
        """
        hist_dates = pd.to_datetime(history["date"])
        hist_close = history["close"].astype(float)
        fc_dates = pd.to_datetime(forecast["Date"])
        fc_close = forecast["Predicted_Close"].astype(float)
        last_close = float(hist_close.iloc[-1])

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(hist_dates, hist_close, color="tab:blue",
                label=f"Actual close (last {len(history)} days)")
        ax.plot([hist_dates.iloc[-1], *fc_dates], [last_close, *fc_close],
                color="tab:orange", linestyle="--", marker="o",
                label="Forecast (with ~1% random variation)")
        ax.axhline(last_close, color="gray", linestyle=":", linewidth=1,
                   label="Last close")
        ax.set_title(f"{ticker}: recent prices and forecast")
        ax.set_ylabel("Price (USD)")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()

        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=100)
        plt.close(fig)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    # -------------------------------------------------------------- answers
    @staticmethod
    def _reply(intent, text, table=None, image=None):
        return {"intent": intent, "text": text, "table": table, "image": image}

    @staticmethod
    def _performance_lines(ticker, label, metrics_path):
        """Performance warnings built from the SAVED metrics file (nothing typed in)."""
        lines = []
        try:
            with open(metrics_path) as f:
                report = json.load(f)
            test = report["metrics"]["test"]
            base = report["metrics"]["baseline_test"]
            wins = int(test["rmse"] < base["rmse"]) + int(test["r2"] > base["r2"])
            verdict = {
                2: "the model beat the baseline on both RMSE and R²",
                1: "the model beat the baseline on only one of RMSE and R²",
                0: "the model did NOT beat the baseline on either RMSE or R²",
            }[wins]
            lines.append(
                f"On the newest test data this {label} model scored R² {test['r2']:.3f} "
                f"(RMSE ${test['rmse']:.2f}). The simple baseline 'the price stays at the "
                f"latest close' scored R² {base['r2']:.3f} (RMSE ${base['rmse']:.2f}), so {verdict}."
            )
            for row in report.get("per_ticker_test", []):
                if row.get("Ticker") == ticker:
                    lines.append(
                        f"For {ticker} alone, test R² was {row['R2']:.2f}. This R² compares the "
                        f"model with always predicting the average actual {ticker} price in its "
                        f"test period. A value below 0 means the model performed worse than that "
                        f"average. It is a different comparison from the baseline above."
                    )
        except Exception:
            lines.append(
                "The saved test results could not be read, so no performance numbers are "
                "shown. Treat this forecast as unverified."
            )
        return lines

    def _prediction_response(self, info):
        ticker, days = info["ticker"], info["days"]
        first_run = self._forecaster is None
        started = time.time()

        history = self.query_database(ticker, GRAPH_HISTORY_DAYS)
        if history.empty:
            return self._reply(
                "prediction", f"I found no data for {ticker} in the database. "
                              "Run the database setup first.")
        forecast = self.get_prediction(ticker, days)
        elapsed = time.time() - started
        label, metrics_path = self._model_info

        last_close = float(history["close"].iloc[-1])
        last_date = history["date"].iloc[-1]
        final_price = float(forecast["Predicted_Close"].iloc[-1])
        final_date = pd.Timestamp(forecast["Date"].iloc[-1]).strftime("%Y-%m-%d")
        change = (final_price / last_close - 1.0) * 100.0

        table = pd.DataFrame({
            "Date": pd.to_datetime(forecast["Date"]).dt.strftime("%Y-%m-%d"),
            "Model output ($)": forecast["Model_Output"].astype(float).round(2),
            "With ~1% variation ($)": forecast["Predicted_Close"].astype(float).round(2),
        })
        image = self.generate_prediction_graph(ticker, history, forecast)

        notes = []
        if info["days_capped"]:
            notes.append(f"You asked for {info['days_requested']} days. The maximum is "
                         f"{MAX_DAYS}, so I used {MAX_DAYS}.")
        if info["other_tickers"]:
            notes.append(f"You mentioned more than one stock. I used {ticker}.")

        warnings = [
            "About 1% random variation is added to each forecast value so it looks like real "
            "daily movement. This variation is NOT model skill. The 'Model output' column is the "
            "value before the variation.",
        ]
        warnings += self._performance_lines(ticker, label, metrics_path)
        if FORECAST_MODEL == "dollar":
            warnings.append(
                "Tree-based models cannot predict outside the price range they saw in training, "
                "so this model can forecast too low when a price is at a record high."
            )
        else:
            warnings.append(
                "This model predicts a price ratio, so its forecasts stay close to the latest price."
            )
        warnings.append(
            "Forecast days 1-6 are built from price windows that end before the latest 6 real "
            "days. Only day 7 uses the newest window. Dates are weekdays only; market holidays "
            "are not removed."
        )
        warnings.append("Educational project, not financial advice.")

        timing = f"Forecast time: {elapsed:.1f} s"
        if first_run:
            timing += " (includes starting Spark and loading the model)"

        text = "\n".join(
            [*(f"_{n}_" for n in notes), *([""] if notes else []),
             f"**{ticker} forecast: next {len(forecast)} weekdays** ({label} model)", "",
             f"- Last close ({last_date}): ${last_close:,.2f}",
             f"- Final forecast day ({final_date}): ${final_price:,.2f} "
             f"({change:+.1f}% vs last close)", "",
             "**Please read before using this forecast**",
             *(f"- {line}" for line in warnings), "", timing]
        )
        return self._reply("prediction", text, table=table, image=image)

    @staticmethod
    def _rsi_zone(rsi):
        if rsi > 70:
            return "above 70, the overbought zone"
        if rsi < 30:
            return "below 30, the oversold zone"
        return "between 30 and 70, the neutral zone"

    @staticmethod
    def _format_table(df):
        """Readable table: renamed columns, rounded values, newest day first."""
        table = df[list(TABLE_NAMES)].rename(columns=TABLE_NAMES).copy()
        for name in ("Open", "High", "Low", "Close", "MA_7", "MA_30", "MA_90", "Volatility"):
            table[name] = table[name].round(2)
        table["RSI"] = table["RSI"].round(1)
        table["Daily_Return"] = table["Daily_Return"].round(4)
        table["Sharpe_Ratio"] = table["Sharpe_Ratio"].round(3)
        return table.iloc[::-1].reset_index(drop=True)

    def _data_response(self, info):
        ticker = info["ticker"]
        df = self.query_database(ticker, DATA_DAYS)
        if df.empty:
            return self._reply(
                "data", f"I found no data for {ticker} in the database. "
                        "Run the database setup first.")
        latest = df.iloc[-1]
        note = ""
        if info["other_tickers"]:
            note = f"_You mentioned more than one stock. I used {ticker}._\n\n"
        text = (
            f"{note}**{ticker}: latest {len(df)} trading days** (newest first)\n\n"
            f"- Latest close ({latest['date']}): ${latest['close']:,.2f}\n"
            f"- RSI is {latest['rsi']:.1f}, {self._rsi_zone(float(latest['rsi']))}.\n"
            f"- Moving averages: MA_7 ${latest['ma_7']:,.2f}, MA_30 ${latest['ma_30']:,.2f}, "
            f"MA_90 ${latest['ma_90']:,.2f}.\n\n"
            "These values come from the processed project dataset. Educational only."
        )
        return self._reply("data", text, table=self._format_table(df))

    @staticmethod
    def _make_ollama_client(ollama):
        """
        Create the Ollama client for OLLAMA_HOST.
        The installed client (0.1.0) takes 'base_url'; newer versions take 'host'.
        The argument name is chosen by looking at what the installed client accepts.
        """
        parameters = inspect.signature(ollama.Client.__init__).parameters
        argument = "host" if "host" in parameters else "base_url"
        return ollama.Client(**{argument: OLLAMA_HOST})

    def _ask_llm(self, messages):
        """
        Ask Llama 3.2 through Ollama. Returns the answer, or an error text that says
        which kind of problem it was (library, model, connection or unexpected).
        """
        try:
            import ollama
        except ImportError:
            return "The 'ollama' Python package is not installed in this environment."

        try:
            client = self._make_ollama_client(ollama)
        except Exception as exc:
            return ("I could not set up the Ollama Python client. This is a problem with the "
                    f"library or the code, not with Docker. ({type(exc).__name__}: {str(exc)[:200]})")

        try:
            response = client.chat(
                model=OLLAMA_MODEL, messages=messages,
                options={"num_predict": LLM_MAX_TOKENS, "temperature": LLM_TEMPERATURE},
            )
            return response["message"]["content"].strip()
        except Exception as exc:
            name = type(exc).__name__
            if hasattr(ollama, "ResponseError") and isinstance(exc, ollama.ResponseError):
                return (f"Ollama returned an error: {str(exc)[:200]}. If the model is missing, "
                        f"run: docker exec ollama ollama pull {OLLAMA_MODEL}")
            lowered = name.lower()
            if (isinstance(exc, (ConnectionError, TimeoutError))
                    or "connect" in lowered or "timeout" in lowered):
                return ("The language model cannot be reached at "
                        f"{OLLAMA_HOST}. Start it with `docker start ollama` and try again. "
                        f"(Technical detail: {name}: {str(exc)[:150]})")
            return ("Something unexpected went wrong while asking the language model. "
                    f"({name}: {str(exc)[:200]})")

    def _chat_response(self, message, ticker=None):
        context = ""
        if ticker:
            df = self.query_database(ticker, 1)
            if not df.empty:
                r = df.iloc[-1]
                context = (
                    f"\n\nContext from the project database for {ticker} (latest day {r['date']}): "
                    f"close {r['close']:.2f} USD, RSI {r['rsi']:.1f}, MA_7 {r['ma_7']:.2f}, "
                    f"MA_30 {r['ma_30']:.2f}, MA_90 {r['ma_90']:.2f}, 30-day price volatility "
                    f"(std of close) {r['volatility']:.2f}, daily return {r['daily_return']:.2%}, "
                    f"30-day Sharpe ratio (not annualised) {r['sharpe_ratio']:.3f}."
                )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT + context},
            {"role": "user", "content": message},
        ]
        return self._reply("chat", self._ask_llm(messages))

    # ------------------------------------------------------------- response
    def get_response(self, message):
        """
        Main entry point (no Streamlit needed).

        Returns a dictionary:
          intent: 'prediction', 'data', 'chat', 'empty' or 'error'
          text:   answer text (markdown)
          table:  pandas DataFrame or None
          image:  base64 PNG string or None
        """
        message = (message or "").strip()
        if not message:
            return self._reply("empty", "Please type a question, for example: "
                                        "'Predict AAPL next 7 days'.")
        info = self.detect_intent(message)
        try:
            if info["intent"] == "prediction":
                if not info["ticker"]:
                    return self._reply(
                        "prediction",
                        "Which stock should I forecast? I have data for: "
                        + ", ".join(SUPPORTED_TICKERS) + ". Example: 'Predict AAPL next 7 days'.")
                return self._prediction_response(info)
            if info["intent"] == "data":
                return self._data_response(info)
            return self._chat_response(message, info["ticker"])
        except FileNotFoundError as exc:
            return self._reply("error", f"A required file is missing: {exc}")
        except Exception as exc:
            detail = f"{type(exc).__name__}: {str(exc)[:300]}"
            hint = ""
            if "memory" in str(exc).lower() or "heap" in str(exc).lower():
                hint = (" This looks like a memory problem: close other programs, or stop the "
                        "Ollama container with `docker stop ollama`, and try again.")
            return self._reply("error", f"Sorry, I could not complete that request. ({detail}){hint}")


# ----------------------------------------------------------------------------
# Streamlit screen (only used when you run the file with streamlit)
# ----------------------------------------------------------------------------
def _escape_dollars(text):
    """Streamlit treats $...$ as maths, so dollar signs must be escaped."""
    return text.replace("$", "\\$")


def _render_message(st, msg):
    with st.chat_message(msg["role"]):
        st.markdown(_escape_dollars(msg["text"]))
        if msg.get("table") is not None:
            st.dataframe(msg["table"], use_container_width=True, hide_index=True)
        if msg.get("image"):
            st.image(base64.b64decode(msg["image"]), use_column_width=True)


def main():
    import streamlit as st

    st.set_page_config(page_title="AI Financial Chatbot", layout="wide")

    @st.cache_resource(show_spinner=False)
    def get_bot():
        return AIPredictionChatbot()

    bot = get_bot()

    def clear_chat():
        """Runs when the Clear chat button is clicked, before the page is redrawn."""
        st.session_state.messages = []

    st.title("AI Financial Analysis Chatbot")
    st.caption("Educational project. Not financial advice. Forecasts are limited and "
               "include random variation.")

    with st.sidebar:
        st.header("What you can ask")
        st.markdown(
            "- `Predict AAPL next 7 days`\n"
            "- `Show TSLA data`\n"
            "- `Tell me about MSFT`\n"
            "- `What is RSI?`"
        )
        st.write("Supported stocks: " + ", ".join(SUPPORTED_TICKERS))
        st.caption(f"Forecast model: {FORECAST_MODEL} GBT (change FORECAST_MODEL in the file "
                   f"to switch). Forecasts are limited to {MAX_DAYS} days.")
        st.caption(f"General questions use {OLLAMA_MODEL} at {OLLAMA_HOST}. If it is not "
                   "running: docker start ollama")
        st.caption(f"Run this page with: streamlit run chatbot/ai_prediction_chatbot.py "
                   f"--server.port {CHATBOT_PORT}")
        st.button("Clear chat", on_click=clear_chat)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        _render_message(st, msg)

    prompt = st.chat_input("Ask about AAPL, MSFT, GOOGL, AMZN or TSLA...")
    if prompt:
        user_msg = {"role": "user", "text": prompt}
        st.session_state.messages.append(user_msg)
        _render_message(st, user_msg)

        intent = bot.detect_intent(prompt)["intent"]
        waiting = {
            "prediction": "Running the forecast. The first one starts Spark and can take a minute...",
            "data": "Reading the database...",
            "chat": f"Asking {OLLAMA_MODEL}. The first answer can take about 40 seconds...",
        }[intent]
        with st.spinner(waiting):
            result = bot.get_response(prompt)

        assistant_msg = {"role": "assistant", **result}
        st.session_state.messages.append(assistant_msg)
        _render_message(st, assistant_msg)


if __name__ == "__main__":
    main()