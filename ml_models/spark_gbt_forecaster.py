
"""Spark MLlib GBT regression with chronological evaluation."""

from pathlib import Path
import json

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator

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


class SparkGBTForecaster:

    def __init__(self, spark=None):
        self.spark = spark or (
            SparkSession.builder
            .appName("StockGBTForecaster")
            .getOrCreate()
        )
        self.model = None
        self.metrics = {}

    def create_lagged_features(self, df, horizon=FORECAST_HORIZON):

        window = Window.partitionBy("Ticker").orderBy("Date")
        out = df

        for start in range(1, LOOKBACK_DAYS + 1, 10):
            for lag in range(start, min(start + 10, LOOKBACK_DAYS + 1)):
                for feature in BASE_FEATURES:
                    out = out.withColumn(
                        f"{feature}_lag_{lag}",
                        F.lag(feature, lag).over(window)
                    )

            out = out.cache()
            out.count()

        out = out.withColumn(
            "label",
            F.lead("Close", horizon).over(window)
        )

        return out.dropna(subset=LAG_FEATURES + ["label"])

    def train(
        self,
        parquet_path=PROCESSED_DATA_PATH,
        model_path=FORECAST_MODEL_PATH
    ):

        df = self.spark.read.parquet(str(parquet_path))

        features = self.create_lagged_features(df).select(
            "Ticker", "Date", *LAG_FEATURES, "label"
        )

        from pyspark.sql.functions import row_number, count

        window = Window.partitionBy("Ticker").orderBy("Date")

        features = (
            features
            .withColumn("_rn", row_number().over(window))
            .withColumn(
                "_n",
                count("*").over(Window.partitionBy("Ticker"))
            )
        )

        features = features.withColumn(
            "_ratio",
            F.col("_rn") / F.col("_n")
        )

        train = features.filter(F.col("_ratio") <= 0.8)

        valid = features.filter(
            (F.col("_ratio") > 0.8) &
            (F.col("_ratio") <= 0.9)
        )

        test = features.filter(F.col("_ratio") > 0.9)

        assembler = VectorAssembler(
            inputCols=LAG_FEATURES,
            outputCol="features",
            handleInvalid="skip"
        )

        gbt = GBTRegressor(
            featuresCol="features",
            labelCol="label",
            maxIter=GBT_MAX_ITER,
            maxDepth=GBT_MAX_DEPTH,
            stepSize=GBT_STEP_SIZE,
            subsamplingRate=0.8,
            seed=42
        )

        self.model = Pipeline(
            stages=[assembler, gbt]
        ).fit(train)

        evaluator_results = {}

        for split_name, split in (
            ("validation", valid),
            ("test", test)
        ):

            pred = self.model.transform(split)

            evaluator_results[split_name] = {}

            for metric in ("rmse", "mae", "r2"):

                evaluator = RegressionEvaluator(
                    labelCol="label",
                    predictionCol="prediction",
                    metricName=metric
                )

                evaluator_results[split_name][metric.upper()] = float(
                    evaluator.evaluate(pred)
                )

            percent_error = pred.select(
                (
                    F.abs(F.col("prediction") - F.col("label")) /
                    F.when(
                        F.col("label") != 0,
                        F.abs(F.col("label"))
                    )
                ).alias("e")
            ).agg(F.avg("e")).first()[0]

            evaluator_results[split_name][
                "MEAN_PERCENT_ERROR"
            ] = float(percent_error * 100) if percent_error is not None else None

        self.metrics = evaluator_results

        Path(model_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Save model; Windows Hadoop NativeIO may prevent this operation.
        try:
            self.model.write().overwrite().save(str(model_path))
            print("Model saved successfully.")

        except Exception as e:
            print("Model save skipped due to filesystem issue:", str(e)[:500])

        metrics_path = (
            Path(model_path).parent / "forecast_metrics.json"
        )

        metrics_path.write_text(
            json.dumps(self.metrics, indent=2),
            encoding="utf-8"
        )

        print("Forecast metrics saved:", metrics_path)

        return self.metrics

    def load(self, model_path=FORECAST_MODEL_PATH):

        from pyspark.ml import PipelineModel

        self.model = PipelineModel.load(str(model_path))

        return self

    def predict_future(
        self,
        ticker,
        num_days=7,
        parquet_path=PROCESSED_DATA_PATH
    ):

        if self.model is None:
            self.load()

        import pandas as pd

        history = (
            self.spark.read.parquet(str(parquet_path))
            .filter(F.col("Ticker") == ticker.upper())
            .orderBy(F.col("Date").desc())
            .limit(LOOKBACK_DAYS)
            .orderBy("Date")
            .toPandas()
        )

        if len(history) < LOOKBACK_DAYS:
            raise ValueError(
                f"Need at least {LOOKBACK_DAYS} rows for {ticker}"
            )

        rows = []

        for step in range(1, int(num_days) + 1):

            record = {}

            for feature in BASE_FEATURES:

                values = history[feature].astype(float).tolist()

                for lag in range(1, LOOKBACK_DAYS + 1):
                    record[f"{feature}_lag_{lag}"] = values[-lag]

            sdf = self.spark.createDataFrame([record])

            price = float(
                self.model.transform(sdf)
                .select("prediction")
                .first()[0]
            )

            next_date = pd.bdate_range(
                start=(
                    pd.to_datetime(history["Date"].iloc[-1])
                    + pd.Timedelta(days=1)
                ),
                periods=step
            )[-1]

            rows.append({
                "Ticker": ticker.upper(),
                "Date": next_date.date().isoformat(),
                "Predicted_Close": price,
                "Forecast_Day": step
            })

            last = history.iloc[-1].copy()
            last["Date"] = next_date
            last["Close"] = price

            for column in ("Open", "High", "Low"):
                last[column] = price

            history = pd.concat(
                [history, pd.DataFrame([last])],
                ignore_index=True
            )

        return pd.DataFrame(rows)


if __name__ == "__main__":

    model = SparkGBTForecaster()

    try:
        print(model.train())
    finally:
        model.spark.stop()
