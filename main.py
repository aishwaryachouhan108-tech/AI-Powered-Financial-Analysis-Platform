"""Interactive end-to-end pipeline orchestrator."""
from data_collection.stock_downloader import StockDownloader
from preprocessing.spark_preprocessor import SparkPreprocessor
from sql_interface.database_manager import DatabaseManager

def collect(): return StockDownloader().download_all()
def preprocess():
    processor=SparkPreprocessor()
    try:
        result=processor.run(); print(f"Processed {result.count()} rows")
    finally: processor.spark.stop()
def database(): print(f"Loaded {DatabaseManager().load_from_parquet()} rows into SQLite")
def train_models():
    from ml_models.spark_gbt_forecaster import SparkGBTForecaster
    model=SparkGBTForecaster()
    try: print("GBT metrics:",model.train())
    finally: model.spark.stop()
    from ml_models.investment_classifier import InvestmentClassifier
    print(InvestmentClassifier().train().to_string(index=False))
def menu():
    while True:
        print("\nAI-POWERED FINANCIAL ANALYSIS PLATFORM\n1. Data collection\n2. PySpark preprocessing\n3. SQLite setup/load\n4. Train ML models\n5. Launch chatbot (8502)\n6. Launch dashboard (8501)\n7. Run full data pipeline (1-3)\n0. Exit")
        choice=input("Select: ").strip()
        try:
            if choice=="1": collect()
            elif choice=="2": preprocess()
            elif choice=="3": database()
            elif choice=="4": train_models()
            elif choice=="5":
                import subprocess,sys; subprocess.run([sys.executable,"-m","streamlit","run","chatbot/ai_prediction_chatbot.py","--server.port","8502"])
            elif choice=="6":
                import subprocess,sys; subprocess.run([sys.executable,"-m","streamlit","run","dashboard/dashboard_app.py","--server.port","8501"])
            elif choice=="7": collect(); preprocess(); database()
            elif choice=="0": break
            else: print("Invalid selection")
        except Exception as exc: print(f"\nPipeline step failed: {exc}")
if __name__=="__main__": menu()
