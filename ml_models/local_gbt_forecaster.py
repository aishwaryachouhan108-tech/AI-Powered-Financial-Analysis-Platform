
"""Local Gradient Boosting forecaster for stock prices."""

from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from config.config import (
    PROCESSED_DATA_PATH,
    FORECAST_MODEL_PATH,
    LOOKBACK_DAYS,
    FORECAST_HORIZON,
    GBT_MAX_ITER,
    GBT_MAX_DEPTH,
    GBT_STEP_SIZE
)

BASE_FEATURES = ["Close", "Open", "High", "Low", "Volume"]

LAG_FEATURES = [
    f"{name}_lag_{lag}"
    for name in BASE_FEATURES
    for lag in range(1, LOOKBACK_DAYS + 1)
]


class LocalGBTForecaster:

    def __init__(self):
        self.model = None
        self.metrics = {}

    def prepare_data(self, df):
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(["Ticker", "Date"])

        grouped = df.groupby("Ticker", group_keys=False)

        for feature in BASE_FEATURES:
            for lag in range(1, LOOKBACK_DAYS + 1):
                df[f"{feature}_lag_{lag}"] = (
                    grouped[feature].shift(lag)
                )

        df["label"] = (
            df.groupby("Ticker")["Close"].shift(-FORECAST_HORIZON)
        )

        return df.dropna(
            subset=LAG_FEATURES + ["label"]
        ).copy()

    def train(
        self,
        parquet_path=PROCESSED_DATA_PATH,
        model_path=FORECAST_MODEL_PATH
    ):

        df = pd.read_parquet(parquet_path)
        features = self.prepare_data(df)

        features["_ratio"] = (
            features.groupby("Ticker").cumcount() + 1
        ) / features.groupby("Ticker")["Ticker"].transform("size")

        train = features[features["_ratio"] <= 0.8]
        valid = features[
            (features["_ratio"] > 0.8) &
            (features["_ratio"] <= 0.9)
        ]
        test = features[features["_ratio"] > 0.9]

        self.model = GradientBoostingRegressor(
            n_estimators=30,
            max_depth=GBT_MAX_DEPTH,
            learning_rate=GBT_STEP_SIZE,
            subsample=0.8,
            random_state=42
        )

        self.model.fit(train[LAG_FEATURES], train["label"])

        self.metrics = {}

        for name, split in [
            ("validation", valid),
            ("test", test)
        ]:
            predictions = self.model.predict(split[LAG_FEATURES])
            actual = split["label"]

            percentage_error = (
                (abs(predictions - actual) / actual.abs().replace(0, float("nan")))
                .mean() * 100
            )

            self.metrics[name] = {
                "RMSE": float(mean_squared_error(actual, predictions) ** 0.5),
                "MAE": float(mean_absolute_error(actual, predictions)),
                "R2": float(r2_score(actual, predictions)),
                "MEAN_PERCENT_ERROR": float(percentage_error)
            }

        model_file = Path(model_path).parent / "local_gbt_forecaster.joblib"
        model_file.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, model_file)

        metrics_path = model_file.parent / "forecast_metrics.json"
        metrics_path.write_text(
            json.dumps(self.metrics, indent=2),
            encoding="utf-8"
        )

        print("Model saved:", model_file)
        print("Forecast metrics saved:", metrics_path)

        return self.metrics

    def load(self, model_path=FORECAST_MODEL_PATH):
        model_file = Path(model_path).parent / "local_gbt_forecaster.joblib"
        self.model = joblib.load(model_file)
        return self

    def predict_future(
        self,
        ticker,
        num_days=7,
        parquet_path=PROCESSED_DATA_PATH
    ):

        if self.model is None:
            self.load()

        df = pd.read_parquet(parquet_path)
        history = df[
            df["Ticker"] == ticker.upper()
        ].copy()

        history["Date"] = pd.to_datetime(history["Date"])
        history = history.sort_values("Date").tail(LOOKBACK_DAYS)

        if len(history) < LOOKBACK_DAYS:
            raise ValueError("Not enough historical data.")

        rows = []

        for step in range(1, int(num_days) + 1):
            record = {}

            for feature in BASE_FEATURES:
                values = history[feature].astype(float).tolist()

                for lag in range(1, LOOKBACK_DAYS + 1):
                    record[f"{feature}_lag_{lag}"] = values[-lag]

            prediction = float(
                self.model.predict(
                    pd.DataFrame([record])[LAG_FEATURES]
                )[0]
            )

            next_date = pd.bdate_range(
                start=history["Date"].iloc[-1] + pd.Timedelta(days=1),
                periods=1
            )[-1]

            rows.append({
                "Ticker": ticker.upper(),
                "Date": next_date.date().isoformat(),
                "Predicted_Close": prediction,
                "Forecast_Day": step
            })

            last = history.iloc[-1].copy()
            last["Date"] = next_date
            last["Close"] = prediction
            last["Open"] = prediction
            last["High"] = prediction
            last["Low"] = prediction

            history = pd.concat(
                [history, pd.DataFrame([last])],
                ignore_index=True
            )

        return pd.DataFrame(rows)
