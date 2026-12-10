"""Download and validate daily OHLCV stock data from Yahoo Finance."""
from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd
from config.config import DEFAULT_TICKERS, START_DATE, RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]

class StockDownloader:
    def __init__(self, tickers=None, start=START_DATE, end=None, output_dir=RAW_DATA_DIR):
        self.tickers = tickers or DEFAULT_TICKERS
        self.start, self.end = start, end
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download_stock_data(self, ticker: str) -> pd.DataFrame:
        try:
            try:
                import yfinance as yf
            except ImportError as exc:
                raise RuntimeError("Install project dependencies with: pip install -r requirements.txt") from exc
            frame = yf.download(ticker, start=self.start, end=self.end, auto_adjust=False,
                                progress=False, group_by="column", threads=False)
            if frame.empty:
                raise ValueError(f"Yahoo Finance returned no rows for {ticker}")
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            frame = frame.reset_index()
            frame.columns = [str(c).title().replace(" ", "_") for c in frame.columns]
            if "Datetime" in frame.columns and "Date" not in frame.columns:
                frame = frame.rename(columns={"Datetime": "Date"})
            frame["Ticker"] = ticker
            frame = frame[["Date", "Open", "High", "Low", "Close", "Volume", "Ticker"]]
            frame["Date"] = pd.to_datetime(frame["Date"]).dt.tz_localize(None)
            for col in ["Open", "High", "Low", "Close", "Volume"]:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame = frame.dropna(subset=["Date", "Open", "High", "Low", "Close"]).sort_values("Date")
            if not self.validate_data(frame):
                raise ValueError(f"Data validation failed for {ticker}")
            return frame.reset_index(drop=True)
        except Exception as exc:
            logging.exception("Failed to download %s: %s", ticker, exc)
            raise

    @staticmethod
    def validate_data(frame: pd.DataFrame) -> bool:
        return (not frame.empty and set(REQUIRED_COLUMNS).issubset(frame.columns)
                and frame["Date"].is_monotonic_increasing
                and (frame[["Open", "High", "Low", "Close"]] > 0).all().all())

    def save_to_csv(self, frame: pd.DataFrame, ticker: str) -> Path:
        path = self.output_dir / f"{ticker}_stock_data.csv"
        frame.to_csv(path, index=False)
        return path

    def download_all(self) -> dict[str, pd.DataFrame]:
        results = {}
        for ticker in self.tickers:
            frame = self.download_stock_data(ticker)
            path = self.save_to_csv(frame, ticker)
            logging.info("Saved %s rows to %s", len(frame), path)
            results[ticker] = frame
        return results

if __name__ == "__main__":
    StockDownloader().download_all()
