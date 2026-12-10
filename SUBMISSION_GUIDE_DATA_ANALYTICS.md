# Data Analytics Capstone — Submission Guide

## What this package contains

- Complete Python source code arranged in the assignment's requested module structure.
- `README.md` and `SETUP.md` with installation and run instructions.
- `REPORT.pdf` describing the architecture, feature engineering, modeling approach, evaluation plan, limitations and reproducibility.
- `ASSIGNMENT_README_ORIGINAL.md`, retained as a reference to the supplied assignment brief.
- `tests/test_pipeline.py` with focused unit tests.

## Before uploading to Educollab

This package is prepared, but the full system has not been run on a machine with all external dependencies and services. Complete these steps on your laptop and retain genuine outputs:

1. Use Python 3.10 or 3.11 and install the packages in `requirements.txt`.
2. Install a supported Java JDK and configure `JAVA_HOME` for PySpark.
3. Run the pipeline in the order documented in `README.md`.
4. Verify that all five ticker CSV files and the processed Parquet dataset are created.
5. Verify the SQLite database contains data for all five tickers.
6. Train the GBT model and retain `models/forecast_metrics.json`. Report the actual RMSE, MAE, R² and mean percentage error; do not substitute the assignment's expected values.
7. Run `pytest tests/test_pipeline.py -v` and retain the terminal output.
8. Launch the dashboard and chatbot; capture genuine screenshots and place them in `screenshots/`.
9. Update the report with your actual run date, metrics, screenshots and any environment-specific issues.
10. Upload the complete project ZIP and report to the Educollab submission location/instructions provided by your mentor.

## Commands (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python -m data_collection.stock_downloader
python -m preprocessing.spark_preprocessor
python -m sql_interface.database_manager
python -m ml_models.spark_gbt_forecaster
python -m ml_models.investment_classifier
pytest tests/test_pipeline.py -v

streamlit run dashboard/dashboard_app.py --server.port 8501
streamlit run chatbot/ai_prediction_chatbot.py --server.port 8502
```

For the chatbot's LLM feature, install/run Ollama and pull `llama3.2`. The dashboard and data/model workflows should be verified separately from the optional LLM service.

## Honest limitations to disclose

- The specified universe contains only five tickers. The classifier therefore has only five stock-level training examples; an independent classification test score is not statistically meaningful. Do not report training-set fit as generalization accuracy.
- Forecasts are estimates. Recursive forecasts use simplified OHLC proxy values and uncertainty increases with forecast horizon.
- No market data, trained model, screenshots or performance metrics have been fabricated or bundled.
- The current tests are focused unit tests, not a full integration test of the live Yahoo Finance → Spark → SQLite → model → UI workflow.

## What the supplied SOP says for Data Analytics

The SOP requires complete submission of the Capstone Project as per the prescribed template shared by the Sabudh team, and detailed documentation if requested. Follow the mentor's/portal's exact template and file-upload instructions if they differ from this generic package layout.
