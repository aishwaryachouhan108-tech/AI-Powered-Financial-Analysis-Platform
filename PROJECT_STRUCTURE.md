# Project Structure

```text
financial_analysis_platform/
├── README.md
├── SETUP.md
├── PROJECT_STRUCTURE.md
├── requirements.txt
├── main.py
├── config/                 # Central paths and model settings
├── data_collection/        # Yahoo Finance downloader; optional SEC helper
├── preprocessing/          # PySpark feature engineering
├── sql_interface/          # SQLite schema and queries
├── ml_models/              # Spark GBT forecasting and RF classifier
├── chatbot/                # Basic Ollama helper and advanced Streamlit chatbot
├── dashboard/              # Five-tab Streamlit dashboard
├── tests/                  # pytest tests
├── data/                   # Generated CSV, Parquet and SQLite data
└── models/                 # Trained models and evaluation metrics
```
