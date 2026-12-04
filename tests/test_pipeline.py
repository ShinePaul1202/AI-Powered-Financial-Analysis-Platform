import numpy as np
import sqlite3
from unittest.mock import patch


import pandas as pd
import pytest

from pyspark.sql import SparkSession
from data_collection.stock_downloader import StockDownloader
from preprocessing.spark_preprocessor import SparkPreprocessor
from sql_interface.database_manager import DatabaseManager


# ==================================================
# 1. TEST DATA HELPERS
# ==================================================

def make_stock_data(rows=250):
    dates = pd.date_range("2025-01-01", periods=rows, freq="D")

    return pd.DataFrame({
        "Ticker": ["AAPL"] * rows,
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": [100.0] * rows,
        "High": [105.0] * rows,
        "Low": [95.0] * rows,
        "Close": [102.0] * rows,
        "Volume": [100000] * rows,
    })


def make_database_data():
    return pd.DataFrame({
        "Ticker": ["AAPL", "AAPL", "MSFT"],
        "Date": ["2025-01-01", "2025-01-02", "2025-01-01"],
        "Open": [100.0, 101.0, 200.0],
        "High": [105.0, 106.0, 205.0],
        "Low": [95.0, 96.0, 195.0],
        "Close": [102.0, 104.0, 202.0],
        "Volume": [100000, 110000, 200000],
        "MA_7": [101.0, 102.0, 201.0],
        "MA_30": [100.0, 101.0, 200.0],
        "MA_90": [99.0, 100.0, 199.0],
        "RSI": [55.0, 60.0, 50.0],
        "Volatility": [1.2, 1.3, 1.1],
        "Daily_Return": [0.01, 0.02, 0.01],
        "Sharpe_Ratio": [0.5, 0.6, 0.4],
    })


def setup_test_database(tmp_path):
    db = DatabaseManager(str(tmp_path / "test.db"))
    db.create_tables()

    # Create a placeholder file because load_from_parquet()
    # checks whether the file exists before reading it.
    fake_parquet = tmp_path / "fake.parquet"
    fake_parquet.touch()

    return db, fake_parquet

# ==================================================
# SPARK TEST FIXTURE
# ==================================================

@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder
        .appName("PipelineTests")
        .master("local[1]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        .getOrCreate()
    )

    yield session

    session.stop()


# ==================================================
# 2. DATA COLLECTION TESTS
# ==================================================

def test_downloader_returns_none_for_empty_download():
    downloader = StockDownloader(tickers=["AAPL"])

    with patch(
        "data_collection.stock_downloader.yf.download",
        return_value=pd.DataFrame()
    ):
        result = downloader.download_stock_data("AAPL")

    assert result is None


def test_downloader_adds_ticker_and_required_columns():
    downloader = StockDownloader(tickers=["AAPL"])

    source = pd.DataFrame({
        "Open": [100.0, 101.0],
        "High": [105.0, 106.0],
        "Low": [95.0, 96.0],
        "Close": [102.0, 104.0],
        "Volume": [100000, 110000],
    }, index=pd.to_datetime(["2025-01-01", "2025-01-02"]))
    source.index.name = "Date"

    with patch(
        "data_collection.stock_downloader.yf.download",
        return_value=source
    ):
        result = downloader.download_stock_data("AAPL")

    assert result is not None
    assert list(result.columns) == [
        "Ticker", "Date", "Open", "High",
        "Low", "Close", "Volume"
    ]
    assert (result["Ticker"] == "AAPL").all()


def test_validate_data_accepts_valid_data():
    downloader = StockDownloader(tickers=["AAPL"])

    result = downloader.validate_data({
        "AAPL": make_stock_data()
    })

    assert result is True


def test_validate_data_rejects_empty_data():
    downloader = StockDownloader(tickers=["AAPL"])

    assert downloader.validate_data({}) is False


def test_validate_data_rejects_duplicate_dates():
    downloader = StockDownloader(tickers=["AAPL"])
    df = make_stock_data()

    df.loc[1, "Date"] = df.loc[0, "Date"]

    assert downloader.validate_data({"AAPL": df}) is False


def test_validate_data_rejects_non_positive_prices():
    downloader = StockDownloader(tickers=["AAPL"])
    df = make_stock_data()

    df.loc[0, "Close"] = 0

    assert downloader.validate_data({"AAPL": df}) is False


def test_save_to_csv_creates_file(tmp_path):
    downloader = StockDownloader(tickers=["AAPL"])

    with patch(
        "data_collection.stock_downloader.STOCK_DATA_DIR",
        str(tmp_path)
    ):
        downloader.save_to_csv({
            "AAPL": make_stock_data()
        })

    assert (tmp_path / "AAPL_stock_data.csv").exists()


# ==================================================
# 3. PREPROCESSING TESTS
# ==================================================

def test_preprocessor_raises_error_when_no_csv_files():
    preprocessor = SparkPreprocessor.__new__(SparkPreprocessor)

    with patch(
        "preprocessing.spark_preprocessor.glob.glob",
        return_value=[]
    ):
        with pytest.raises(FileNotFoundError):
            preprocessor.load_csv_files()


def test_preprocessing_methods_are_available():
    assert callable(SparkPreprocessor.calculate_moving_averages)
    assert callable(SparkPreprocessor.calculate_rsi)
    assert callable(SparkPreprocessor.calculate_volatility)
    assert callable(SparkPreprocessor.calculate_returns)
    assert callable(SparkPreprocessor.handle_missing_values)


# ==================================================
# 4. DATABASE TESTS
# ==================================================

def test_database_creates_table_and_indexes(tmp_path):
    db, _ = setup_test_database(tmp_path)

    with sqlite3.connect(db.db_path) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()

        indexes = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()

    assert ("stock_data",) in tables

    index_names = [item[0] for item in indexes]

    assert "idx_stock_ticker" in index_names
    assert "idx_stock_date" in index_names


def test_database_loads_parquet_data(tmp_path):
    db, fake_parquet = setup_test_database(tmp_path)
    source_data = make_database_data()

    with patch(
        "sql_interface.database_manager.pd.read_parquet",
        return_value=source_data
    ):
        rows_loaded = db.load_from_parquet(str(fake_parquet))

    assert rows_loaded == 3
    assert db.get_row_count() == 3


def test_database_rejects_missing_parquet_file(tmp_path):
    db, _ = setup_test_database(tmp_path)

    missing_file = tmp_path / "missing.parquet"

    with pytest.raises(FileNotFoundError):
        db.load_from_parquet(str(missing_file))


def test_database_get_stock_data(tmp_path):
    db, fake_parquet = setup_test_database(tmp_path)

    with patch(
        "sql_interface.database_manager.pd.read_parquet",
        return_value=make_database_data()
    ):
        db.load_from_parquet(str(fake_parquet))

    result = db.get_stock_data("aapl")

    assert len(result) == 2
    assert (result["ticker"] == "AAPL").all()
    assert result["date"].is_monotonic_increasing


def test_database_get_stock_data_with_day_limit(tmp_path):
    db, fake_parquet = setup_test_database(tmp_path)

    with patch(
        "sql_interface.database_manager.pd.read_parquet",
        return_value=make_database_data()
    ):
        db.load_from_parquet(str(fake_parquet))

    result = db.get_stock_data("AAPL", days=1)

    assert len(result) == 1
    assert result.iloc[0]["date"] == "2025-01-02"


def test_database_get_latest_prices(tmp_path):
    db, fake_parquet = setup_test_database(tmp_path)

    with patch(
        "sql_interface.database_manager.pd.read_parquet",
        return_value=make_database_data()
    ):
        db.load_from_parquet(str(fake_parquet))

    result = db.get_latest_prices()

    assert len(result) == 2
    assert set(result["ticker"]) == {"AAPL", "MSFT"}


def test_database_row_count(tmp_path):
    db, fake_parquet = setup_test_database(tmp_path)

    with patch(
        "sql_interface.database_manager.pd.read_parquet",
        return_value=make_database_data()
    ):
        db.load_from_parquet(str(fake_parquet))

    assert db.get_row_count() == 3


# ==================================================
# 5. GBT FORECASTER TESTS
# ==================================================

from ml_models.spark_gbt_forecaster import (
    SparkGBTForecaster,
    select_gbt_blend_weight,
)


def test_gbt_feature_names():
    forecaster = SparkGBTForecaster(
        spark=object(),
        lookback_days=3,
        forecast_days=2
    )

    assert len(forecaster.feature_columns) == 15
    assert "Close_lag_1" in forecaster.feature_columns
    assert "Close_lag_3" in forecaster.feature_columns
    assert "Volume_lag_1" in forecaster.feature_columns


def test_gbt_blend_selects_baseline_when_baseline_is_better():
    labels = [100, 110, 120]
    gbt_predictions = [150, 160, 170]
    baseline_predictions = [100, 110, 120]

    weight = select_gbt_blend_weight(
        labels,
        gbt_predictions,
        baseline_predictions
    )

    assert weight == 0.0


def test_gbt_blend_selects_model_when_gbt_is_better():
    labels = [100, 110, 120]
    gbt_predictions = [100, 110, 120]
    baseline_predictions = [150, 160, 170]

    weight = select_gbt_blend_weight(
        labels,
        gbt_predictions,
        baseline_predictions
    )

    assert weight == 1.0


def test_gbt_blend_rejects_different_array_lengths():
    with pytest.raises(ValueError):
        select_gbt_blend_weight(
            [100, 110],
            [105],
            [100, 110]
        )


def test_gbt_blend_rejects_empty_arrays():
    with pytest.raises(ValueError):
        select_gbt_blend_weight([], [], [])


def test_gbt_blend_rejects_non_finite_values():
    with pytest.raises(ValueError):
        select_gbt_blend_weight(
            [100, float("nan")],
            [105, 115],
            [100, 110]
        )


def test_gbt_forecast_requires_trained_model():
    forecaster = SparkGBTForecaster(
        spark=object(),
        lookback_days=30,
        forecast_days=7
    )

    with pytest.raises(RuntimeError):
        forecaster.predict_future(
            df=None,
            ticker="AAPL",
            num_days=7
        )



# ==================================================
# 6. INVESTMENT CLASSIFIER TESTS
# ==================================================

from ml_models.investment_classifier import (
    InvestmentClassifier,
    FEATURE_NAMES,
)


def make_classifier_data(rows=500):
    dates = pd.date_range("2025-01-01", periods=rows, freq="B")

    return pd.DataFrame({
        "Ticker": ["AAPL"] * rows,
        "Date": dates,
        "Close": [100.0 + i for i in range(rows)],
        "Volume": [100000 + i * 100 for i in range(rows)],
        "MA_7": [105.0 + i for i in range(rows)],
        "MA_30": [103.0 + i for i in range(rows)],
        "MA_90": [100.0 + i for i in range(rows)],
        "RSI": [50.0] * rows,
        "Volatility": [2.0] * rows,
        "Daily_Return": [
            0.01 + (i % 5) * 0.001 for i in range(rows)
        ],
    })


def test_classifier_initialization():
    classifier = InvestmentClassifier()

    assert classifier.model is None
    assert len(classifier.feature_names) == 17
    assert classifier.feature_names == FEATURE_NAMES


def test_classifier_load_data(tmp_path):
    classifier = InvestmentClassifier()
    source = make_classifier_data(100)

    fake_path = tmp_path / "fake.parquet"
    fake_path.touch()

    with patch(
        "ml_models.investment_classifier.pd.read_parquet",
        return_value=source
    ):
        result = classifier.load_data(str(fake_path))

    assert len(result) == 100
    assert list(result.columns) == [
        "Ticker", "Date", "Close", "Volume",
        "MA_7", "MA_30", "MA_90", "RSI",
        "Volatility", "Daily_Return"
    ]
    assert pd.api.types.is_datetime64_any_dtype(result["Date"])


def test_classifier_load_data_rejects_missing_columns(tmp_path):
    classifier = InvestmentClassifier()

    source = pd.DataFrame({
        "Ticker": ["AAPL"],
        "Date": ["2025-01-01"],
        "Close": [100.0],
    })

    with patch(
        "ml_models.investment_classifier.pd.read_parquet",
        return_value=source
    ):
        with pytest.raises(ValueError):
            classifier.load_data("fake.parquet")


def test_classifier_check_alignment():
    dates = pd.date_range("2025-01-01", periods=3)

    frames = {
        "AAPL": pd.DataFrame({"Date": dates}),
        "MSFT": pd.DataFrame({"Date": dates}),
    }

    assert InvestmentClassifier.check_alignment(frames) is True


def test_classifier_detects_misaligned_dates():
    dates_a = pd.date_range("2025-01-01", periods=3)
    dates_b = pd.date_range("2025-01-02", periods=3)

    frames = {
        "AAPL": pd.DataFrame({"Date": dates_a}),
        "MSFT": pd.DataFrame({"Date": dates_b}),
    }

    assert InvestmentClassifier.check_alignment(frames) is False


def test_classifier_window_positions():
    positions = InvestmentClassifier.window_positions(200)

    assert len(positions) == 5
    assert positions[0] == (90, 179)
    assert positions[-1] == (110, 199)

    for start, end in positions:
        assert end - start + 1 == 90
        assert start >= 90


def test_classifier_engineers_17_features():
    window = make_classifier_data(90)

    features = InvestmentClassifier.engineer_features(window)

    assert len(features) == 17
    assert set(features.keys()) == set(FEATURE_NAMES)

    assert features["Total_Return"] == pytest.approx(
        189.0 / 100.0 - 1
    )

    assert features["Current_RSI"] == 50.0

    assert all(
        np.isfinite(value) for value in features.values()
    )


def test_classifier_rejects_incorrect_window_size():
    window = make_classifier_data(50)

    with pytest.raises(ValueError):
        InvestmentClassifier.engineer_features(window)


def test_classifier_calculates_composite_score():
    features = {
        "Total_Return": 0.25,
        "MA7_vs_MA30": 0.01,
        "MA30_vs_MA90": 0.01,
        "Current_RSI": 50.0,
        "Volatility": 0.0,
        "Sharpe_Ratio": 0.15,
    }

    score, parts = InvestmentClassifier.calculate_composite_score(
        features
    )

    assert score == pytest.approx(10.0)
    assert len(parts) == 5
    assert all(0 <= value <= 10 for value in parts.values())


def test_classifier_label_from_score():
    assert InvestmentClassifier.label_from_score(8.0) == "High"
    assert InvestmentClassifier.label_from_score(5.0) == "Medium"
    assert InvestmentClassifier.label_from_score(2.0) == "Low"


def test_classifier_build_samples():
    classifier = InvestmentClassifier()

    frames = {
        "AAPL": make_classifier_data(200)
    }

    samples = classifier.build_samples(frames)

    assert len(samples) == 5
    assert all(name in samples.columns for name in FEATURE_NAMES)
    assert "Score" in samples.columns
    assert "Label" in samples.columns
    assert set(samples["Ticker"]) == {"AAPL"}


def test_classifier_split_samples():
    positions = InvestmentClassifier.window_positions(500)

    samples = pd.DataFrame({
        "Ticker": ["AAPL"] * len(positions),
        "Start_Pos": [start for start, end in positions],
        "End_Pos": [end for start, end in positions],
    })

    info = InvestmentClassifier.split_samples(samples)

    assert info["AAPL"]["n_train"] > 0
    assert info["AAPL"]["n_test"] > 0
    assert info["AAPL"]["n_gap"] > 0

    assert set(samples["Split"]) == {"train", "gap", "test"}


def test_classifier_verifies_no_window_overlap():
    classifier = InvestmentClassifier()

    frame = make_classifier_data(500)
    frames = {"AAPL": frame}

    positions = classifier.window_positions(len(frame))

    samples = pd.DataFrame({
        "Ticker": ["AAPL"] * len(positions),
        "Start_Pos": [start for start, end in positions],
        "End_Pos": [end for start, end in positions],
        "Start_Date": [
            frame["Date"].iloc[start] for start, end in positions
        ],
        "End_Date": [
            frame["Date"].iloc[end] for start, end in positions
        ],
    })

    classifier.split_samples(samples)

    results = classifier.verify_gap(frames, samples)

    assert len(results) == 1
    assert results[0]["passed"] is True
    assert results[0]["shared_trading_days"] == 0


def test_classifier_plain_python_hand_check():
    classifier = InvestmentClassifier()

    window = make_classifier_data(90)
    features = classifier.engineer_features(window)

    score, _ = classifier.calculate_composite_score(features)

    assert classifier.hand_check(window, features, score) is True


# ==================================================
#  FEATURE ENGINEERING TESTS
# ==================================================

def make_spark_stock_data(spark):
    rows = [
        ("AAPL", "2025-01-01", 10.0),
        ("AAPL", "2025-01-02", 12.0),
        ("AAPL", "2025-01-03", 11.0),
        ("AAPL", "2025-01-04", 13.0),
        ("MSFT", "2025-01-01", 100.0),
        ("MSFT", "2025-01-02", 110.0),
    ]

    return spark.createDataFrame(
        rows,
        ["Ticker", "Date", "Close"]
    )


def test_moving_average_calculation(spark):
    preprocessor = SparkPreprocessor(spark)
    df = make_spark_stock_data(spark)

    result = preprocessor.calculate_moving_averages(
        df, windows=[2]
    )

    aapl = (
        result.filter("Ticker = 'AAPL'")
        .orderBy("Date")
        .collect()
    )

    assert aapl[0]["MA_2"] == pytest.approx(10.0)
    assert aapl[1]["MA_2"] == pytest.approx(11.0)
    assert aapl[2]["MA_2"] == pytest.approx(11.5)


def test_moving_averages_are_separate_for_each_ticker(spark):
    preprocessor = SparkPreprocessor(spark)
    df = make_spark_stock_data(spark)

    result = preprocessor.calculate_moving_averages(
        df, windows=[2]
    )

    msft = (
        result.filter("Ticker = 'MSFT'")
        .orderBy("Date")
        .collect()
    )

    assert msft[1]["MA_2"] == pytest.approx(105.0)


def test_rsi_calculation(spark):
    preprocessor = SparkPreprocessor(spark)
    df = make_spark_stock_data(spark)

    result = preprocessor.calculate_rsi(df, window=2)

    aapl = (
        result.filter("Ticker = 'AAPL'")
        .orderBy("Date")
        .collect()
    )

    assert aapl[0]["RSI"] is None
    assert aapl[1]["RSI"] == pytest.approx(100.0)
    assert aapl[2]["RSI"] == pytest.approx(66.6667, abs=0.01)


def test_volatility_calculation(spark):
    preprocessor = SparkPreprocessor(spark)
    df = make_spark_stock_data(spark)

    result = preprocessor.calculate_volatility(df, window=2)

    aapl = (
        result.filter("Ticker = 'AAPL'")
        .orderBy("Date")
        .collect()
    )

    assert aapl[0]["Volatility"] is None
    assert aapl[1]["Volatility"] == pytest.approx(1.4142, abs=0.001)


def test_daily_return_calculation(spark):
    preprocessor = SparkPreprocessor(spark)
    df = make_spark_stock_data(spark)

    result = preprocessor.calculate_returns(df)

    aapl = (
        result.filter("Ticker = 'AAPL'")
        .orderBy("Date")
        .collect()
    )

    assert aapl[0]["Daily_Return"] is None
    assert aapl[1]["Daily_Return"] == pytest.approx(0.20)
    assert aapl[2]["Daily_Return"] == pytest.approx(-1 / 12)



def test_missing_values_are_handled(spark):
    preprocessor = SparkPreprocessor(spark)

    
    rows = [
        ("AAPL", "2025-01-01", 10.0, 11.0, 9.0, 10.0, 1000, None, None, None, None),
        ("AAPL", "2025-01-02", 10.0, 12.0, 9.0, None, 1000, 12.0, 50.0, 0.01, 0.5),
    ]

    df = spark.createDataFrame(
        rows,
        [
            "Ticker", "Date", "Open", "High", "Low",
            "Close", "Volume", "RSI", "Volatility",
            "Daily_Return", "Sharpe_Ratio"
        ]
    )


    result = preprocessor.handle_missing_values(df)
    records = result.collect()

    # The row with missing Close is removed.
    assert len(records) == 1

    # Missing indicator values receive neutral values.
    assert records[0]["RSI"] == pytest.approx(50.0)
    assert records[0]["Volatility"] == pytest.approx(0.0)
    assert records[0]["Daily_Return"] == pytest.approx(0.0)
    assert records[0]["Sharpe_Ratio"] == pytest.approx(0.0)



# ==================================================
# 7. SUCCESSFUL ML PREDICTION TESTS
# ==================================================

def test_gbt_predict_future_with_fitted_model(spark):
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import GBTRegressor

    # Use a small model for testing, not the production model.
    forecaster = SparkGBTForecaster(
        spark=spark,
        lookback_days=2,
        forecast_days=2
    )

    # Create small synthetic training data.
    training_rows = [
        tuple([float(i + j) for j in range(10)] + [float(100 + i)])
        for i in range(12)
    ]

    training_columns = forecaster.feature_columns + ["label"]
    training_df = spark.createDataFrame(
        training_rows,
        training_columns
    )

    assembler = VectorAssembler(
        inputCols=forecaster.feature_columns,
        outputCol="features"
    )

    gbt = GBTRegressor(
        featuresCol="features",
        labelCol="label",
        maxIter=2,
        maxDepth=2,
        seed=42
    )

    pipeline = Pipeline(stages=[assembler, gbt])

    # Fit the temporary model.
    forecaster.pipeline_model = pipeline.fit(training_df)

    # Provide synthetic historical stock data.
    history = [
        ("AAPL", f"2025-01-0{i}", 100.0 + i, 102.0 + i,
         99.0 + i, 101.0 + i, 100000)
        for i in range(1, 9)
    ]

    historical_df = spark.createDataFrame(
        history,
        ["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"]
    )

    # Call the actual forecasting method.
    result = forecaster.predict_future(
        historical_df,
        ticker="AAPL",
        num_days=3
    )

    assert len(result) == 3
    assert list(result["Ticker"]) == ["AAPL"] * 3
    assert result["Predicted_Close"].notna().all()
    assert result["Model_Output"].notna().all()
    assert result["Date"].is_monotonic_increasing


# ==================================================
# 8. SUCCESSFUL CLASSIFIER PREDICTION TEST
# ==================================================

def test_classifier_trains_and_predicts_with_synthetic_data(tmp_path, monkeypatch):
    import ml_models.investment_classifier as classifier_module

    from ml_models.investment_classifier import InvestmentClassifier

    # Keep test outputs separate from the saved project model and report
    model_path = tmp_path / "test_classifier.pkl"
    report_path = tmp_path / "test_classifier_report.json"

    monkeypatch.setattr(
        classifier_module, "CLASSIFIER_MODEL_PATH", str(model_path)
    )
    monkeypatch.setattr(
        classifier_module, "REPORT_PATH", str(report_path)
    )

    classifier = InvestmentClassifier()

    # Use the synthetic data helper already defined in this test file
    synthetic_data = make_classifier_data(rows=500)

    report = classifier.train(df=synthetic_data)

    # Confirm that training produced a usable model and report
    assert classifier.model is not None
    assert model_path.exists()
    assert report_path.exists()

    # Confirm that the trained classifier produces a valid prediction
    latest_features = report["latest_classification"]

    assert len(latest_features) > 0
    assert latest_features[0]["RF_Label"] in ["High", "Medium", "Low"]


# ==================================================
# 9. FULL PIPELINE INTEGRATION TEST
# ==================================================

def test_full_pipeline_integration(spark, tmp_path):
    # 1. Create synthetic stock data
    downloader = StockDownloader(tickers=["AAPL"])
    stock_data = {"AAPL": make_stock_data(rows=250)}

    # 2. Validate collected data
    assert downloader.validate_data(stock_data) is True

    # 3. Convert data into a Spark DataFrame
    source_df = spark.createDataFrame(stock_data["AAPL"])

    # 4. Run preprocessing and feature engineering
    preprocessor = SparkPreprocessor(spark)

    processed_df = preprocessor.calculate_moving_averages(
        source_df, [7, 30, 90]
    )
    processed_df = preprocessor.calculate_rsi(processed_df, 14)
    processed_df = preprocessor.calculate_volatility(processed_df, 30)
    processed_df = preprocessor.calculate_returns(processed_df)
    processed_df = preprocessor.handle_missing_values(processed_df)

    # 5. Check that important engineered features exist
    required_columns = [
        "MA_7", "MA_30", "MA_90", "RSI",
        "Volatility", "Daily_Return", "Sharpe_Ratio"
    ]

    for column in required_columns:
        assert column in processed_df.columns

    # 6. Save processed data to a temporary Parquet directory
    parquet_path = str(tmp_path / "integration_data.parquet")
    preprocessor.save_to_parquet(processed_df, parquet_path)

    # 7. Load the Parquet data into a temporary SQLite database
    db = DatabaseManager(str(tmp_path / "integration.db"))
    db.create_tables()

    rows_loaded = db.load_from_parquet(parquet_path)

    # 8. Verify the database results
    assert rows_loaded > 0
    assert db.get_row_count() == rows_loaded

    result = db.get_stock_data("AAPL")

    assert not result.empty
    assert (result["ticker"] == "AAPL").all()
    assert "close" in result.columns