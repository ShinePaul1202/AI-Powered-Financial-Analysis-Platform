import sqlite3
import pandas as pd

conn = sqlite3.connect("data/financial_data.db")
df = pd.read_sql_query("SELECT ticker, date, close FROM stock_data", conn)
conn.close()

train_max = df[df.date <= "2025-11-18"].groupby("ticker").close.max().rename("train_max")
test = df[df.date >= "2026-05-27"].groupby("ticker").close.agg(["min", "max"]).add_prefix("test_")
latest = df.sort_values("date").groupby("ticker").close.last().rename("latest")

out = pd.concat([train_max, test, latest], axis=1).round(2)
out["latest_above_train_max"] = out["latest"] > out["train_max"]
print(out)