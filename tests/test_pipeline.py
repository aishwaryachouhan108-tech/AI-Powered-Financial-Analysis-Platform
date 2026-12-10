import pandas as pd
import pytest
from pathlib import Path
from data_collection.stock_downloader import StockDownloader
from ml_models.investment_classifier import engineer_features, calculate_composite_score, FEATURES
from chatbot.ai_prediction_chatbot import detect_intent
from sql_interface.database_manager import DatabaseManager

def sample_frame():
    dates=pd.date_range("2024-01-01",periods=40,freq="B")
    close=[100+i for i in range(40)]
    return pd.DataFrame({"Ticker":"AAPL","Date":dates,"Open":close,"High":[x+1 for x in close],"Low":[x-1 for x in close],"Close":close,"Volume":[1000]*40,
        "MA_7":close,"MA_30":close,"MA_90":close,"RSI":[55.0]*40,"Volatility":[0.01]*40,"Daily_Return":[0.01]*40,"Sharpe_Ratio":[1.0]*40})

def test_data_validation():
    assert StockDownloader.validate_data(sample_frame())
    assert not StockDownloader.validate_data(pd.DataFrame())

def test_feature_engineering_has_17_features():
    result=engineer_features(sample_frame())
    assert len(FEATURES)==17
    assert set(FEATURES).issubset(result.columns)

def test_composite_score_range():
    row=engineer_features(sample_frame()).iloc[0]
    score=calculate_composite_score(row)
    assert 0 <= score <= 10

def test_intent_detection():
    assert detect_intent("Predict AAPL next 7 days")=={"intent":"prediction","ticker":"AAPL","days":7}
    assert detect_intent("Show TSLA data")["intent"]=="data"
    assert detect_intent("What is RSI?")["intent"]=="chat"

def test_sqlite_roundtrip(tmp_path):
    db=DatabaseManager(tmp_path/"test.db")
    with db.connect() as conn:
        conn.execute("INSERT INTO stock_data (ticker,date,close) VALUES (?,?,?)",("AAPL","2024-01-01",100.0))
    assert db.get_stock_data("AAPL").iloc[0]["close"]==100.0
    assert db.get_latest_prices().iloc[0]["ticker"]=="AAPL"
