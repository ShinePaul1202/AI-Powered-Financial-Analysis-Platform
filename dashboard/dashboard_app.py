import json
import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add project root to Python path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config.config import (
    APP_TITLE,
    DEFAULT_TICKERS,
    DATABASE_PATH,
    GBT_MODEL_PATH,
    CLASSIFIER_MODEL_PATH,
    PROCESSED_PARQUET_PATH,
)

from sql_interface.database_manager import DatabaseManager


# ---------------------------------------------------------
# PAGE SETTINGS
# ---------------------------------------------------------

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📈",
    layout="wide",
)

st.title("AI-Powered Financial Analysis Platform")
st.caption("Stock analysis, technical indicators, ML forecasting and investment classification")


# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

GBT_METRICS_PATH = BASE_DIR / "data" / "models" / "gbt_metrics.json"
CLASSIFIER_REPORT_PATH = BASE_DIR / "data" / "models" / "classifier_report.json"


# ---------------------------------------------------------
# LOAD DATABASE
# ---------------------------------------------------------

@st.cache_resource
def get_database():
    return DatabaseManager(str(DATABASE_PATH))


@st.cache_data(ttl=300)
def load_stock_data(ticker, days=None):
    db = get_database()
    return db.get_stock_data(ticker, days)


@st.cache_data(ttl=300)
def load_latest_prices():
    return get_database().get_latest_prices()


# ---------------------------------------------------------
# LOAD REPORTS
# ---------------------------------------------------------

@st.cache_data
def load_json_report(path):
    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ---------------------------------------------------------
# SPARK AND GBT MODEL
# Loaded only when a forecast is requested
# ---------------------------------------------------------

@st.cache_resource
def get_gbt_forecaster():
    from pyspark.sql import SparkSession
    from ml_models.spark_gbt_forecaster import SparkGBTForecaster

    spark = (
        SparkSession.builder
        .appName("FinancialDashboard")
        .master("local[2]")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    forecaster = SparkGBTForecaster(
        spark=spark,
        lookback_days=30,
        forecast_days=7,
    )

    forecaster.load_model(str(GBT_MODEL_PATH))
    stock_spark_df = spark.read.parquet(str(PROCESSED_PARQUET_PATH))

    return forecaster, stock_spark_df


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Choose a section",
    [
        "Stock Data Viewer",
        "Technical Indicators",
        "ML Predictions",
        "Investment Classification",
        "Model Explanations",
        "AI Financial Chatbot",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Data source: Local SQLite database")
st.sidebar.caption("Forecasting: Spark MLlib GBT")
st.sidebar.caption("Classification: Random Forest")


# ---------------------------------------------------------
# CHECK DATABASE
# ---------------------------------------------------------

try:
    latest_prices = load_latest_prices()
except Exception as error:
    st.error(f"Could not load the stock database: {error}")
    st.stop()

if latest_prices.empty:
    st.warning("The database contains no stock records. Run the database setup first.")
    st.stop()


# ---------------------------------------------------------
# SECTION 1: STOCK DATA VIEWER
# ---------------------------------------------------------

if section == "Stock Data Viewer":

    st.header("Stock Data Viewer")

    col1, col2 = st.columns(2)

    with col1:
        ticker = st.selectbox("Select stock", DEFAULT_TICKERS)

    with col2:
        period = st.selectbox(
            "Historical period",
            ["All available data", "Last 30 records", "Last 90 records", "Last 180 records"],
        )

    days = {
        "All available data": None,
        "Last 30 records": 30,
        "Last 90 records": 90,
        "Last 180 records": 180,
    }[period]

    df = load_stock_data(ticker, days)

    if df.empty:
        st.warning(f"No data found for {ticker}.")
    else:
        latest = df.iloc[-1]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Latest Close", f"${latest['close']:,.2f}")
        c2.metric("Trading Volume", f"{latest['volume']:,.0f}")
        c3.metric("RSI", f"{latest['rsi']:.2f}" if pd.notna(latest["rsi"]) else "N/A")
        c4.metric("Records", f"{len(df):,}")

        st.subheader(f"{ticker} Closing Price")

        fig = px.line(
            df,
            x="date",
            y="close",
            title=f"{ticker} Historical Closing Price",
            labels={"date": "Date", "close": "Closing Price ($)"},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Historical Stock Data")
        st.dataframe(df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------
# SECTION 2: TECHNICAL INDICATORS
# ---------------------------------------------------------

elif section == "Technical Indicators":

    st.header("Technical Indicators")

    ticker = st.selectbox("Select stock", DEFAULT_TICKERS)
    df = load_stock_data(ticker)

    if df.empty:
        st.warning("No stock data available.")
    else:
        st.subheader("Moving Averages")

        fig_ma = go.Figure()

        fig_ma.add_trace(go.Scatter(
            x=df["date"], y=df["close"],
            name="Closing Price",
        ))
        fig_ma.add_trace(go.Scatter(
            x=df["date"], y=df["ma_7"],
            name="MA 7",
        ))
        fig_ma.add_trace(go.Scatter(
            x=df["date"], y=df["ma_30"],
            name="MA 30",
        ))
        fig_ma.add_trace(go.Scatter(
            x=df["date"], y=df["ma_90"],
            name="MA 90",
        ))

        fig_ma.update_layout(
            title=f"{ticker} Price and Moving Averages",
            xaxis_title="Date",
            yaxis_title="Price ($)",
        )
        st.plotly_chart(fig_ma, use_container_width=True)

        st.subheader("Relative Strength Index (RSI)")

        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(
            x=df["date"], y=df["rsi"],
            name="RSI",
        ))
        fig_rsi.add_hline(y=70, line_dash="dash", annotation_text="Overbought (70)")
        fig_rsi.add_hline(y=30, line_dash="dash", annotation_text="Oversold (30)")
        fig_rsi.update_layout(
            title=f"{ticker} RSI",
            xaxis_title="Date",
            yaxis_title="RSI",
            yaxis_range=[0, 100],
        )
        st.plotly_chart(fig_rsi, use_container_width=True)

        st.subheader("Volatility")

        fig_vol = px.line(
            df,
            x="date",
            y="volatility",
            title=f"{ticker} Historical Volatility",
            labels={"date": "Date", "volatility": "Volatility"},
        )
        st.plotly_chart(fig_vol, use_container_width=True)

        st.info(
            "RSI above 70 is commonly considered overbought, "
            "while RSI below 30 is commonly considered oversold."
        )


# ---------------------------------------------------------
# SECTION 3: ML PREDICTIONS
# ---------------------------------------------------------

elif section == "ML Predictions":

    st.header("Stock Price Forecasting")
    st.write("Forecast future stock prices using the saved Spark GBT model.")

    ticker = st.selectbox("Select stock to forecast", DEFAULT_TICKERS)
    forecast_days = st.selectbox("Forecast horizon", [7, 14])

    st.warning(
        "These are experimental model estimates, not guaranteed prices or "
        "investment advice. The model's test performance is below the naive "
        "baseline, and its forecasts may be inaccurate."
    )

    if st.button("Generate Forecast", type="primary"):

        if not os.path.exists(GBT_MODEL_PATH):
            st.error("The saved GBT model was not found.")
        elif not os.path.exists(PROCESSED_PARQUET_PATH):
            st.error("The processed Parquet data was not found.")
        else:
            try:
                with st.spinner("Loading the saved model and generating forecast..."):
                    forecaster, spark_df = get_gbt_forecaster()
                    forecast = forecaster.predict_future(
                        spark_df,
                        ticker,
                        num_days=forecast_days,
                    )

                st.session_state["forecast_result"] = forecast
                st.session_state["forecast_ticker"] = ticker

            except Exception as error:
                st.error(f"Forecast generation failed: {error}")

    if (
        "forecast_result" in st.session_state
        and st.session_state.get("forecast_ticker") == ticker
    ):
        forecast = st.session_state["forecast_result"].copy()

        st.subheader(f"{ticker} Forecast Results")

        historical = load_stock_data(ticker, 90)
        last_close = float(historical["close"].iloc[-1])

        st.metric("Latest Historical Close", f"${last_close:,.2f}")

        display_forecast = forecast.copy()
        display_forecast["Date"] = pd.to_datetime(display_forecast["Date"]).dt.strftime("%Y-%m-%d")
        display_forecast["Model_Output"] = display_forecast["Model_Output"].round(2)
        display_forecast["Predicted_Close"] = display_forecast["Predicted_Close"].round(2)

        st.dataframe(display_forecast, use_container_width=True, hide_index=True)

        fig_forecast = go.Figure()

        fig_forecast.add_trace(go.Scatter(
            x=historical["date"],
            y=historical["close"],
            name="Historical Close",
        ))

        fig_forecast.add_trace(go.Scatter(
            x=forecast["Date"],
            y=forecast["Model_Output"],
            name="Raw Model Output",
            mode="lines+markers",
        ))

        fig_forecast.add_trace(go.Scatter(
            x=forecast["Date"],
            y=forecast["Predicted_Close"],
            name="Forecast with Variation",
            mode="lines+markers",
        ))

        fig_forecast.update_layout(
            title=f"{ticker} Historical Price and Forecast",
            xaxis_title="Date",
            yaxis_title="Price ($)",
        )

        st.plotly_chart(fig_forecast, use_container_width=True)

        st.caption(
            "Raw Model Output is the GBT prediction. Forecast with Variation "
            "includes approximately 1% random variation. This variation is "
            "not additional model accuracy."
        )


# ---------------------------------------------------------
# SECTION 4: INVESTMENT CLASSIFICATION
# ---------------------------------------------------------

elif section == "Investment Classification":

    st.header("Investment Classification")
    st.write("Latest High / Medium / Low classifications from the saved report.")

    report = load_json_report(str(CLASSIFIER_REPORT_PATH))

    if report is None:
        st.error("Classifier report not found. Expected: data/models/classifier_report.json")
    else:
        latest = pd.DataFrame(report.get("latest_classification", []))

        if latest.empty:
            st.warning("No latest classification results are available.")
        else:
            display_columns = [
                "Ticker", "Window_End", "Score", "Rule_Label", "RF_Label"
            ]
            available_columns = [c for c in display_columns if c in latest.columns]

            st.dataframe(
                latest[available_columns].round(2),
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Classification Scores")

            fig = px.bar(
                latest,
                x="Ticker",
                y="Score",
                color="RF_Label",
                text="RF_Label",
                title="Latest Composite Scores",
                range_y=[0, 10],
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Score Components")

            score_columns = [
                "Return_Score",
                "Trend_Score",
                "RSI_Score",
                "Volatility_Score",
                "Sharpe_Score",
            ]

            available_scores = [c for c in score_columns if c in latest.columns]

            if available_scores:
                st.dataframe(
                    latest[["Ticker"] + available_scores].round(2),
                    use_container_width=True,
                    hide_index=True,
                )

            st.warning(
                "These labels are based on a composite scoring formula. "
                "They do not guarantee future returns or indicate whether "
                "a stock should be bought or sold."
            )


# ---------------------------------------------------------
# SECTION 5: MODEL EXPLANATIONS
# ---------------------------------------------------------

elif section == "Model Explanations":

    st.header("Model Explanations")

    st.subheader("Spark Gradient Boosted Trees (GBT)")

    gbt_report = load_json_report(str(GBT_METRICS_PATH))

    if gbt_report is None:
        st.warning("GBT metrics report not found.")
    else:
        metrics = gbt_report.get("metrics", {})
        test = metrics.get("test", {})
        baseline = metrics.get("baseline_test", {})

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Test RMSE", f"${test.get('rmse', 0):.2f}")
        c2.metric("Test MAE", f"${test.get('mae', 0):.2f}")
        c3.metric("Test RÂ²", f"{test.get('r2', 0):.3f}")
        c4.metric("Mean % Error", f"{test.get('mean_pct_error', 0):.2f}%")

        st.subheader("GBT Compared with Naive Baseline")

        comparison = pd.DataFrame({
            "Model": ["GBT", "Naive Baseline"],
            "RMSE": [
                test.get("rmse", 0),
                baseline.get("rmse", 0),
            ],
            "MAE": [
                test.get("mae", 0),
                baseline.get("mae", 0),
            ],
            "RÂ²": [
                test.get("r2", 0),
                baseline.get("r2", 0),
            ],
        })

        st.dataframe(comparison.round(3), use_container_width=True, hide_index=True)

        if baseline and test:
            if baseline.get("rmse", float("inf")) < test.get("rmse", float("inf")):
                st.warning(
                    "The naive baseline has a lower RMSE than the GBT model "
                    "on the test data. The GBT model does not outperform this baseline."
                )

        st.subheader("Top GBT Features")

        top_features = pd.DataFrame(gbt_report.get("top_features", []))

        if not top_features.empty:
            fig = px.bar(
                top_features,
                x="importance",
                y="feature",
                orientation="h",
                title="Top 10 GBT Feature Importances",
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

        st.write("The forecasting model uses 150 lagged features:")
        st.write("5 price/volume columns x 30 historical trading days = 150 features.")

        with st.expander("View all 150 GBT features"):
            feature_names = [
                f"{column}_lag_{day}"
                for column in ["Close", "Open", "High", "Low", "Volume"]
                for day in range(1, 31)
            ]
            st.dataframe(
                pd.DataFrame({"Feature": feature_names}),
                use_container_width=True,
                hide_index=True,
            )

    st.divider()
    st.subheader("Random Forest Investment Classifier")

    classifier_report = load_json_report(str(CLASSIFIER_REPORT_PATH))

    if classifier_report is None:
        st.warning("Classifier report not found.")
    else:
        metrics = classifier_report.get("test_metrics", {})

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
        c2.metric("Precision", f"{metrics.get('precision_macro', 0):.3f}")
        c3.metric("Recall", f"{metrics.get('recall_macro', 0):.3f}")
        c4.metric("F1 Score", f"{metrics.get('f1_macro', 0):.3f}")

        st.write(
            "The classifier uses 17 features calculated from rolling "
            "90-trading-day stock windows."
        )

        st.subheader("Feature Importance")

        importances = classifier_report.get("all_feature_importances", {})

        if importances:
            importance_df = pd.DataFrame(
                list(importances.items()),
                columns=["Feature", "Importance"],
            ).sort_values("Importance", ascending=False)

            fig = px.bar(
                importance_df.head(10),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 10 Classifier Features",
            )
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View all 17 classifier feature definitions"):
            definitions = classifier_report.get("feature_definitions", {})
            definition_df = pd.DataFrame(
                list(definitions.items()),
                columns=["Feature", "Definition"],
            )
            st.dataframe(definition_df, use_container_width=True, hide_index=True)

        with st.expander("View classifier scoring rules"):
            rules = classifier_report.get("score_rules", {})
            for name, description in rules.items():
                st.markdown(f"**{name}:** {description}")

        with st.expander("View model limitations"):
            for limitation in classifier_report.get("limits", []):
                st.write(f"- {limitation}")

# ---------------------------------------------------------
# SECTION 6: AI FINANCIAL CHATBOT
# ---------------------------------------------------------

elif section == "AI Financial Chatbot":

    st.header("AI Financial Chatbot")

    st.write(
        "Ask questions about stock data, technical indicators "
        "and financial analysis using the advanced AI chatbot."
    )

    st.info(
        "The advanced chatbot runs separately on port 8502. "
        "Make sure its Streamlit application is running."
    )

    st.link_button(
        "Open Advanced Financial Chatbot",
        "http://localhost:8502",
        use_container_width=True,
    )
# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.divider()
st.caption(
    "Educational project - AI-Powered Financial Analysis Platform. "
    "All model outputs are experimental and should not be treated as financial advice."
)

