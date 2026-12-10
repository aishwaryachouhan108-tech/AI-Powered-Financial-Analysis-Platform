from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "stock_data"
PROCESSED_DATA_PATH = DATA_DIR / "processed_stocks.parquet"
DATABASE_PATH = DATA_DIR / "financial_data.db"
MODEL_DIR = ROOT_DIR / "models"
FORECAST_MODEL_PATH = MODEL_DIR / "local_gbt_forecaster.joblib"
CLASSIFIER_PATH = MODEL_DIR / "investment_classifier.joblib"
DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]
START_DATE = "2020-01-01"
MA_WINDOWS = [7, 30, 90]
RSI_PERIOD = 14
VOLATILITY_WINDOW = 30
LOOKBACK_DAYS = 30
FORECAST_HORIZON = 7
GBT_MAX_ITER = 100
GBT_MAX_DEPTH = 6
GBT_STEP_SIZE = 0.1
RANDOM_STATE = 42
for directory in (DATA_DIR, RAW_DATA_DIR, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)
