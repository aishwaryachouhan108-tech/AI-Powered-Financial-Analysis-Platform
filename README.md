# AI-Powered Financial Analysis Platform



## Project Overview

This capstone project implements a financial data analytics platform for stock data processing, technical analysis, forecasting, investment classification and interactive visualization.



## Technologies Used

\- Python, Pandas, NumPy

\- PySpark for data preprocessing

\- SQLite for data storage

\- Scikit-learn Gradient Boosting Regressor for stock forecasting

\- Random Forest for investment classification

\- Streamlit and Plotly for dashboard visualization

\- Joblib for model persistence



## Project Modules

1\. Data Collection: Collects stock market data for AAPL, AMZN, GOOGL, MSFT and TSLA.

2\. Data Preprocessing: Processes stock data using PySpark and generates a processed Parquet dataset.

3\. Database: Stores financial data in SQLite.

4\. Forecasting: Uses a Scikit-learn Gradient Boosting Regressor trained on 150 lagged OHLCV features to predict closing prices seven trading sessions ahead.

5\. Investment Classification: Uses a Random Forest classifier and a composite investment score.

6\. Dashboard: Provides stock data, technical indicators, ML predictions, investment classification and model explanations through Streamlit.



## Installation

Use Python 3.11 and create a virtual environment:



```powershell

py -3.11 -m venv .venv

.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

```



Java JDK 17 is recommended for PySpark 3.5. Configure JAVA_HOME before running preprocessing.



## Run the Project



Run individual modules from the project root:



```powershell

python -m preprocessing.spark_preprocessor

python -m sql_interface.database_manager

python -m ml_models.investment_classifier

pytest tests/test_pipeline.py -v

```



Train the local forecasting model:



```powershell

python -c "from ml_models.local_gbt_forecaster import LocalGBTForecaster; m=LocalGBTForecaster(); print(m.train())"

```



Launch the dashboard:



```powershell

$env:PYTHONPATH="."

streamlit run dashboard/dashboard_app.py

```



Open http://localhost:8501 in your browser.



## Forecast Model Evaluation



The working forecasting implementation uses Scikit-learn Gradient Boosting Regressor. The model predicts closing prices seven trading sessions ahead.



Test metrics:

\- RMSE: 28.69

\- MAE: 21.59

\- RÂ²: 0.8572

\- Mean Percentage Error: 6.03%



Validation metrics:

\- RMSE: 24.16

\- MAE: 16.63

\- RÂ²: 0.9448

\- Mean Percentage Error: 4.83%



Metrics are stored in `models/forecast_metrics.json`.



## Generated Outputs

\- `data/processed_stocks.parquet`

\- `data/financial_data.db`

\- `models/local_gbt_forecaster.joblib`

\- `models/investment_classifier.joblib`

\- `models/investment_classifier_results.csv`

\- `models/forecast_metrics.json`



## Testing and Validation

\- PySpark preprocessing executed successfully.

\- Processed dataset generated successfully.

\- Investment classification executed successfully.

\- Forecast model trained and saved successfully.

\- Streamlit dashboard launched and all five tabs were checked.

\- Forecast generation was tested for multiple forecast horizons.

\- All five focused unit tests passed.



## Limitations

\- The forecasting model produces estimates, not guaranteed future prices.

\- Only five stock tickers are included.

\- Classification results are educational and should not be interpreted as personalized investment recommendations.

\- Spark model persistence encountered a Windows Hadoop native-library issue; the working forecasting implementation therefore uses Scikit-learn.

\- The optional Ollama chatbot has not been verified as part of the final runtime validation.



## Disclaimer

This project is developed for educational purposes only. Stock market predictions involve uncertainty and should not be treated as financial advice.
