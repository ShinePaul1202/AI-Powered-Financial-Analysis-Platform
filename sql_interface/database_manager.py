"""
SQLite Database Manager

STUDENT TASK (15 points):
Store the processed stock data in SQLite and provide query functions

EXPECTED OUTPUT:
- Database file: data/financial_data.db
- Table: stock_data (schema from the README)
- ~6,270 rows (1254 per ticker x 5 tickers)
- Indexes for fast queries
"""

import os
import sys
import sqlite3
from contextlib import closing

import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import DATABASE_PATH, PROCESSED_PARQUET_PATH

# Column order of the stock_data table
COLUMNS = [
    "ticker", "date", "open", "high", "low", "close", "volume",
    "ma_7", "ma_30", "ma_90", "rsi", "volatility", "daily_return", "sharpe_ratio",
]


class DatabaseManager:
    """Creates, loads and queries the SQLite database"""

    def __init__(self, db_path=None):
        """
        Args:
            db_path: Path of the database file (default: data/financial_data.db)
        """
        self.db_path = db_path or DATABASE_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

    def _connect(self):
        """Open a connection that is closed automatically after a 'with' block"""
        return closing(sqlite3.connect(self.db_path))

    def create_tables(self):
        """
        Create the stock_data table (schema from the README) and the indexes.
        Safe to run more than once.
        """
        print(f"Creating database: {self.db_path}")

        with self._connect() as conn:
            with conn:  # commits if everything succeeds
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS stock_data (
                        ticker TEXT NOT NULL,
                        date DATETIME NOT NULL,
                        open REAL,
                        high REAL,
                        low REAL,
                        close REAL,
                        volume INTEGER,
                        ma_7 REAL,
                        ma_30 REAL,
                        ma_90 REAL,
                        rsi REAL,
                        volatility REAL,
                        daily_return REAL,
                        sharpe_ratio REAL,
                        PRIMARY KEY (ticker, date)
                    )
                """)
                # Indexes for faster queries
                conn.execute("CREATE INDEX IF NOT EXISTS idx_stock_ticker ON stock_data (ticker)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_stock_date ON stock_data (date)")

        print("  Table 'stock_data' and indexes are ready")

    def load_from_parquet(self, parquet_path=None):
        """
        Load the processed Parquet data into the stock_data table.
        Existing rows are replaced, so running this twice gives the same result.
        Call create_tables() first.

        Returns:
            int: number of rows loaded
        """
        parquet_path = parquet_path or PROCESSED_PARQUET_PATH
        if not os.path.exists(parquet_path):
            raise FileNotFoundError(
                f"Parquet data not found: {parquet_path}. Run the preprocessing step first."
            )

        print(f"Loading data from {parquet_path}")
        df = pd.read_parquet(parquet_path)

        # Parquet columns (Ticker, MA_7, ...) -> table columns (ticker, ma_7, ...)
        df.columns = [c.lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df["volume"] = df["volume"].astype("int64")
        df = df[COLUMNS]

        # Plain Python values; any missing value becomes NULL
        rows = df.astype(object).where(df.notna(), None).values.tolist()

        placeholders = ",".join("?" * len(COLUMNS))
        insert_sql = f"INSERT INTO stock_data ({', '.join(COLUMNS)}) VALUES ({placeholders})"

        with self._connect() as conn:
            with conn:  # one transaction: if anything fails, nothing is saved
                conn.execute("DELETE FROM stock_data")
                conn.executemany(insert_sql, rows)

        print(f"  Loaded {len(rows)} rows into stock_data")
        return len(rows)

    def get_stock_data(self, ticker, days=None):
        """
        Get the data of one stock, oldest to newest.

        Args:
            ticker: Stock symbol, e.g. 'AAPL'
            days: Optional. If given, return only the last N days.

        Returns:
            pandas DataFrame
        """
        ticker = ticker.upper().strip()

        with self._connect() as conn:
            if days:
                df = pd.read_sql_query(
                    "SELECT * FROM stock_data WHERE ticker = ? ORDER BY date DESC LIMIT ?",
                    conn, params=(ticker, int(days)),
                )
                df = df.sort_values("date").reset_index(drop=True)
            else:
                df = pd.read_sql_query(
                    "SELECT * FROM stock_data WHERE ticker = ? ORDER BY date",
                    conn, params=(ticker,),
                )
        return df

    def get_latest_prices(self):
        """
        Get the most recent row of every stock (one row per ticker).

        Returns:
            pandas DataFrame
        """
        query = """
            SELECT s.*
            FROM stock_data s
            JOIN (
                SELECT ticker, MAX(date) AS max_date
                FROM stock_data
                GROUP BY ticker
            ) m ON s.ticker = m.ticker AND s.date = m.max_date
            ORDER BY s.ticker
        """
        with self._connect() as conn:
            return pd.read_sql_query(query, conn)

    def get_row_count(self):
        """Total number of rows in stock_data"""
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM stock_data").fetchone()[0]


def run_database_setup():
    """Create the database, load the Parquet data and show a summary"""
    print("=" * 60)
    print("SQLITE DATABASE SETUP")
    print("=" * 60)

    db = DatabaseManager()
    db.create_tables()
    db.load_from_parquet()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total rows: {db.get_row_count()}")
    print("\nLatest prices:")
    print(db.get_latest_prices()[["ticker", "date", "close", "rsi"]].to_string(index=False))

    return db


if __name__ == "__main__":
    run_database_setup()