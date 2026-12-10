"""SQLite persistence and query layer for processed stock data."""
import sqlite3
from pathlib import Path
import pandas as pd
from config.config import DATABASE_PATH, PROCESSED_DATA_PATH

COLUMNS = ["ticker","date","open","high","low","close","volume","ma_7","ma_30","ma_90","rsi","volatility","daily_return","sharpe_ratio"]
SCHEMA = """CREATE TABLE IF NOT EXISTS stock_data (
 ticker TEXT NOT NULL, date TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL,
 volume INTEGER, ma_7 REAL, ma_30 REAL, ma_90 REAL, rsi REAL, volatility REAL,
 daily_return REAL, sharpe_ratio REAL, PRIMARY KEY (ticker, date))"""

class DatabaseManager:
    def __init__(self, db_path=DATABASE_PATH):
        self.db_path = Path(db_path); self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.create_tables()

    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def create_tables(self):
        with self.connect() as conn:
            conn.execute(SCHEMA)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_stock_ticker_date ON stock_data(ticker, date)")

    def load_from_parquet(self, parquet_path=PROCESSED_DATA_PATH):
        # Spark writes Parquet directories. Pandas/PyArrow is used here for a simple SQLite bridge.
        try:
            frame = pd.read_parquet(parquet_path)
        except ImportError as exc:
            raise RuntimeError("Reading Parquet requires pyarrow or fastparquet. Install pyarrow.") from exc
        frame.columns = [c.lower() for c in frame.columns]
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        frame = frame[COLUMNS].where(pd.notna(frame), None)
        with self.connect() as conn:
            conn.executemany(f"INSERT OR REPLACE INTO stock_data ({','.join(COLUMNS)}) VALUES ({','.join(['?']*len(COLUMNS))})",
                             frame.itertuples(index=False, name=None))
        return len(frame)

    def get_stock_data(self, ticker, days=None):
        query = "SELECT * FROM stock_data WHERE ticker=? ORDER BY date DESC"
        params = [ticker.upper()]
        if days is not None:
            query += " LIMIT ?"; params.append(int(days))
        with self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return pd.DataFrame([dict(r) for r in rows]).sort_values("date") if rows else pd.DataFrame(columns=COLUMNS)

    def get_latest_prices(self):
        query = "SELECT s.* FROM stock_data s JOIN (SELECT ticker, MAX(date) date FROM stock_data GROUP BY ticker) x ON s.ticker=x.ticker AND s.date=x.date ORDER BY s.ticker"
        with self.connect() as conn:
            rows = conn.execute(query).fetchall()
        return pd.DataFrame([dict(r) for r in rows])

    def count_rows(self):
        with self.connect() as conn: return conn.execute("SELECT COUNT(*) FROM stock_data").fetchone()[0]

if __name__ == "__main__":
    db=DatabaseManager(); print("Rows:", db.load_from_parquet()); print(db.get_latest_prices())
