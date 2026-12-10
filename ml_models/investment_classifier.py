"""Stock-level investment-potential scoring and Random Forest classification."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split
from config.config import PROCESSED_DATA_PATH, CLASSIFIER_PATH

FEATURES=["total_return","return_7d","return_30d","avg_rsi","current_rsi","volatility","sharpe_ratio",
          "ma7_ma30_ratio","ma30_ma90_ratio","avg_daily_return","return_std","positive_day_ratio",
          "price_momentum","volume_mean","volume_std","high_low_spread","close_vs_mean"]

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    results=[]
    for ticker,g in frame.sort_values("Date").groupby("Ticker"):
        g=g.copy(); close=g.Close.astype(float); ret=close.pct_change().dropna()
        last=g.iloc[-1]
        def safe(v,default=0.0): return float(v) if pd.notna(v) and np.isfinite(v) else default
        row={"Ticker":ticker,"total_return":safe(close.iloc[-1]/close.iloc[0]-1),
             "return_7d":safe(close.iloc[-1]/close.iloc[max(0,len(close)-8)]-1),
             "return_30d":safe(close.iloc[-1]/close.iloc[max(0,len(close)-31)]-1),
             "avg_rsi":safe(g.RSI.mean()),"current_rsi":safe(last.RSI),"volatility":safe(last.Volatility),
             "sharpe_ratio":safe(last.Sharpe_Ratio),"ma7_ma30_ratio":safe(last.MA_7/last.MA_30-1 if last.MA_30 else 0),
             "ma30_ma90_ratio":safe(last.MA_30/last.MA_90-1 if last.MA_90 else 0),
             "avg_daily_return":safe(ret.mean()),"return_std":safe(ret.std()),
             "positive_day_ratio":safe((ret>0).mean()),"price_momentum":safe(close.pct_change(20).iloc[-1]),
             "volume_mean":safe(g.Volume.mean()),"volume_std":safe(g.Volume.std()),
             "high_low_spread":safe(((g.High-g.Low)/g.Close).mean()),"close_vs_mean":safe(close.iloc[-1]/close.mean()-1)}
        results.append(row)
    return pd.DataFrame(results)

def calculate_composite_score(row):
    # Each component is normalized to 0-10 before applying the rubric's weights.
    total=np.clip((row["total_return"]+0.20)/0.50*10,0,10)
    trend=np.clip((row["ma7_ma30_ratio"]+row["ma30_ma90_ratio"]+0.10)/0.30*10,0,10)
    rsi=10 if 45<=row["current_rsi"]<=65 else (6 if 35<=row["current_rsi"]<=75 else 2)
    vol=np.clip(10-(row["volatility"]*100),0,10)
    sharpe=np.clip((row["sharpe_ratio"]+1)/3*10,0,10)
    return float(0.30*total+0.20*trend+0.15*rsi+0.15*vol+0.20*sharpe)

class InvestmentClassifier:
    def __init__(self): self.model=None; self.metrics={}
    def train(self, parquet_path=PROCESSED_DATA_PATH, model_path=CLASSIFIER_PATH):
        try: import pyspark.sql.functions as F
        except ImportError as e: raise RuntimeError("PySpark is required to read the processed Parquet dataset") from e
        from pyspark.sql import SparkSession
        spark=SparkSession.builder.appName("InvestmentClassifierData").getOrCreate()
        frame=spark.read.parquet(str(parquet_path)).toPandas(); spark.stop()
        data=engineer_features(frame); data["score"]=data.apply(calculate_composite_score,axis=1)
        data["label"]=pd.cut(data.score,bins=[-0.001,4,7,10.001],labels=["Low","Medium","High"],right=False).astype(str)
        X=data[FEATURES]; y=data.label
        # With only five ticker-level examples, a meaningful holdout cannot be estimated.
        # Train on the available cross-sectional samples and report this limitation honestly.
        self.model=RandomForestClassifier(n_estimators=100,random_state=42,class_weight="balanced")
        self.model.fit(X,y)
        joblib.dump({"model":self.model,"features":FEATURES},model_path)
        data["predicted_class"]=self.model.predict(X)
        data.to_csv(str(model_path).replace(".joblib","_results.csv"),index=False)
        self.metrics={"training_samples":len(data),"evaluation_note":"Only five ticker-level samples are available; training-set metrics are descriptive, not independent generalization estimates."}
        return data
    def load(self,path=CLASSIFIER_PATH):
        payload=joblib.load(path); self.model=payload["model"]; return self
    def predict(self,features):
        if self.model is None:self.load()
        return self.model.predict(features[FEATURES])

if __name__=="__main__":
    print(InvestmentClassifier().train().to_string(index=False))
