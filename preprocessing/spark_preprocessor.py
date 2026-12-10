"""PySpark OHLCV preprocessing and technical-indicator feature engineering."""
from pathlib import Path
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from config.config import RAW_DATA_DIR, PROCESSED_DATA_PATH

class SparkPreprocessor:
    def __init__(self, spark=None):
        self.spark = spark or SparkSession.builder.appName("FinancialAnalysisPreprocessing").getOrCreate()

    def load_csv_files(self, input_dir=RAW_DATA_DIR):
        paths = sorted(str(p) for p in Path(input_dir).glob("*_stock_data.csv"))
        if not paths:
            raise FileNotFoundError(f"No *_stock_data.csv files found in {input_dir}. Run data collection first.")
        return (self.spark.read.option("header", True).option("inferSchema", True)
                .csv(paths).withColumn("Date", F.to_date("Date")))

    def calculate_moving_averages(self, df):
        w = Window.partitionBy("Ticker").orderBy("Date")
        for n in (7, 30, 90):
            df = df.withColumn(f"MA_{n}", F.avg("Close").over(w.rowsBetween(-(n-1), 0)))
        return df

    def calculate_returns(self, df):
        w = Window.partitionBy("Ticker").orderBy("Date")
        df = df.withColumn("Previous_Close", F.lag("Close").over(w))
        df = df.withColumn("Daily_Return", (F.col("Close")-F.col("Previous_Close"))/F.col("Previous_Close"))
        roll = w.rowsBetween(-29, 0)
        df = df.withColumn("Return_Mean_30", F.avg("Daily_Return").over(roll))
        df = df.withColumn("Return_Std_30", F.stddev_pop("Daily_Return").over(roll))
        df = df.withColumn("Sharpe_Ratio", F.when(F.col("Return_Std_30") > 0,
                            F.col("Return_Mean_30")/F.col("Return_Std_30")*F.sqrt(F.lit(252.0))))
        return df.drop("Previous_Close", "Return_Mean_30", "Return_Std_30")

    def calculate_rsi(self, df, period=14):
        w = Window.partitionBy("Ticker").orderBy("Date")
        df = df.withColumn("_delta", F.col("Close")-F.lag("Close").over(w))
        df = df.withColumn("_gain", F.greatest(F.col("_delta"), F.lit(0.0)))
        df = df.withColumn("_loss", F.greatest(-F.col("_delta"), F.lit(0.0)))
        roll = w.rowsBetween(-(period-1), 0)
        df = df.withColumn("_avg_gain", F.avg("_gain").over(roll)).withColumn("_avg_loss", F.avg("_loss").over(roll))
        rs = F.col("_avg_gain")/F.when(F.col("_avg_loss") == 0, F.lit(None)).otherwise(F.col("_avg_loss"))
        df = df.withColumn("RSI", F.when((F.col("_avg_loss") == 0) & (F.col("_avg_gain") > 0), 100.0)
                           .when((F.col("_avg_loss") == 0) & (F.col("_avg_gain") == 0), 50.0)
                           .otherwise(100-(100/(1+rs))))
        return df.drop("_delta", "_gain", "_loss", "_avg_gain", "_avg_loss")

    def calculate_volatility(self, df, window=30):
        w = Window.partitionBy("Ticker").orderBy("Date").rowsBetween(-(window-1), 0)
        return df.withColumn("Volatility", F.stddev_pop("Daily_Return").over(w))

    def handle_missing_values(self, df):
        # Initial rolling windows naturally contain nulls; retain rows and let downstream ML drop incomplete lag rows.
        return df.dropna(subset=["Ticker", "Date", "Open", "High", "Low", "Close", "Volume"])

    def transform(self, df):
        df = self.calculate_moving_averages(df)
        df = self.calculate_returns(df)
        df = self.calculate_rsi(df)
        df = self.calculate_volatility(df)
        return self.handle_missing_values(df).select("Ticker", "Date", "Open", "High", "Low", "Close", "Volume",
            "MA_7", "MA_30", "MA_90", "RSI", "Volatility", "Daily_Return", "Sharpe_Ratio")

    def run(self, input_dir=RAW_DATA_DIR, output_path=PROCESSED_DATA_PATH):
        result = self.transform(self.load_csv_files(input_dir))
        result.toPandas().to_parquet(
            str(output_path),
            engine="pyarrow",
            index=False
        )
        return result


if __name__ == "__main__":
    sp = SparkPreprocessor()
    out = sp.run()
    print(f"Processed rows: {out.count()}")
    sp.spark.stop()
