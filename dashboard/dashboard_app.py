
"""Five-tab Streamlit dashboard for stock data, indicators and ML outputs."""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from config.config import (
    DEFAULT_TICKERS,
    PROCESSED_DATA_PATH,
    FORECAST_MODEL_PATH,
    MODEL_DIR,
)
from sql_interface.database_manager import DatabaseManager


st.set_page_config(
    page_title="AI Financial Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI-Powered Financial Analysis Platform")
st.caption(
    "Stock market data engineering, technical indicators and machine learning"
)


def load_data():
    if Path(PROCESSED_DATA_PATH).exists():
        try:
            return pd.read_parquet(PROCESSED_DATA_PATH)
        except Exception as exc:
            st.error(f"Could not read processed Parquet: {exc}")

    try:
        db = DatabaseManager()
        return (
            db.get_stock_data(DEFAULT_TICKERS[0], None)
            if db.count_rows()
            else pd.DataFrame()
        )
    except Exception:
        return pd.DataFrame()


df = load_data()

if not df.empty:
    df["Date"] = pd.to_datetime(
        df["Date"] if "Date" in df else df["date"]
    )

    if "Ticker" not in df and "ticker" in df:
        df = df.rename(columns={"ticker": "Ticker"})

    if "Close" not in df and "close" in df:
        df = df.rename(columns={"close": "Close"})


tabs = st.tabs([
    "Stock Data Viewer",
    "Technical Indicators",
    "ML Predictions",
    "Investment Classification",
    "Model Explanations"
])


# TAB 1: STOCK DATA VIEWER
with tabs[0]:
    st.subheader("Historical stock prices")

    if df.empty:
        st.info(
            "No processed data yet. Run the data collection "
            "and preprocessing pipeline from main.py."
        )
    else:
        ticker = st.selectbox(
            "Select ticker",
            sorted(df.Ticker.unique()),
            key="data_ticker"
        )

        sub = df[df.Ticker == ticker].sort_values("Date")

        st.plotly_chart(
            px.line(
                sub,
                x="Date",
                y="Close",
                title=f"{ticker} closing price"
            ),
            use_container_width=True
        )

        st.dataframe(sub.tail(100), use_container_width=True)


# TAB 2: TECHNICAL INDICATORS
with tabs[1]:
    st.subheader("Technical indicators")

    if df.empty:
        st.info("Processed stock data is not available yet.")
    else:
        ticker = st.selectbox(
            "Ticker",
            sorted(df.Ticker.unique()),
            key="ind_ticker"
        )

        sub = df[df.Ticker == ticker].sort_values("Date")

        fig = go.Figure()

        for col in ("Close", "MA_7", "MA_30", "MA_90"):
            if col in sub:
                fig.add_trace(
                    go.Scatter(
                        x=sub.Date,
                        y=sub[col],
                        name=col
                    )
                )

        st.plotly_chart(fig, use_container_width=True)

        if "RSI" in sub:
            rsi = px.line(
                sub,
                x="Date",
                y="RSI",
                title="RSI (reference zones: 30 / 70)"
            )
            rsi.add_hline(y=70, line_dash="dash")
            rsi.add_hline(y=30, line_dash="dash")

            st.plotly_chart(rsi, use_container_width=True)

        if "Volatility" in sub:
            st.plotly_chart(
                px.line(
                    sub,
                    x="Date",
                    y="Volatility",
                    title="30-day rolling volatility"
                ),
                use_container_width=True
            )


# TAB 3: ML PREDICTIONS
with tabs[2]:
    st.subheader("GBT price forecasts")

    ticker = st.selectbox(
        "Forecast ticker",
        DEFAULT_TICKERS,
        key="forecast_ticker"
    )

    days = st.slider(
        "Forecast trading days",
        1,
        30,
        7
    )

    if st.button("Generate forecast"):
        try:
            from ml_models.local_gbt_forecaster import LocalGBTForecaster

            model = LocalGBTForecaster().load(FORECAST_MODEL_PATH)

            forecast = model.predict_future(
                ticker,
                days,
                PROCESSED_DATA_PATH
            )

            st.success("Forecast generated successfully!")

            st.dataframe(
                forecast,
                use_container_width=True
            )

            st.plotly_chart(
                px.line(
                    forecast,
                    x="Date",
                    y="Predicted_Close",
                    markers=True,
                    title=f"{ticker} predicted closing prices"
                ),
                use_container_width=True
            )

        except Exception as exc:
            st.error(f"Forecast unavailable. Details: {exc}")

    metrics = MODEL_DIR / "forecast_metrics.json"

    if metrics.exists():
        st.subheader("Forecast model evaluation metrics")
        st.json(json.loads(metrics.read_text(encoding="utf-8")))


# TAB 4: INVESTMENT CLASSIFICATION
with tabs[3]:
    st.subheader("Investment potential classification")

    result = MODEL_DIR / "investment_classifier_results.csv"

    if result.exists():
        c = pd.read_csv(result)

        st.dataframe(
            c[["Ticker", "score", "label", "predicted_class"]],
            use_container_width=True
        )

        st.caption(
            "Labels are rubric-based educational categories, "
            "not personalized investment recommendations."
        )
    else:
        st.info(
            "Train the investment classifier after preprocessing. "
            "Results will appear here."
        )


# TAB 5: MODEL EXPLANATIONS
with tabs[4]:
    st.subheader("Model architecture and feature explanations")

    st.markdown(
        "**Forecasting:** Scikit-learn Gradient Boosting Regressor. "
        "Five OHLCV variables × 30 historical lags = 150 input features. "
        "Target: closing price seven trading sessions ahead."
    )

    with st.expander("150 forecasting features"):
        for base in ("Close", "Open", "High", "Low", "Volume"):
            st.write(
                ", ".join(
                    f"{base}_lag_{i}"
                    for i in range(1, 31)
                )
            )

    st.markdown(
        "**Classification:** Random Forest with 17 stock-level "
        "aggregate features: total return, 7-day return, 30-day return, "
        "average RSI, current RSI, volatility, Sharpe ratio, MA7/MA30 ratio, "
        "MA30/MA90 ratio, average daily return, return standard deviation, "
        "positive-day ratio, price momentum, mean volume, volume standard "
        "deviation, high-low spread and close-versus-mean."
    )

    st.markdown(
        "**Evaluation:** Regression uses RMSE, MAE, R² and mean "
        "percentage error. Classification should be evaluated with "
        "accuracy, precision, recall and F1 when a sufficiently large, "
        "independently labelled dataset is available."
    )

    st.warning(
        "A stock-price forecast is uncertain. Historical price patterns "
        "do not guarantee future performance."
    )
