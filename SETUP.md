# Setup Guide (Windows / Linux)

## 1. Python environment

Use Python 3.10 or 3.11 for compatibility with the pinned package versions.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux/macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Java for Spark

Install a supported JDK (JDK 11 or 17 is recommended for Spark 3.5). Set `JAVA_HOME` to the JDK installation directory and ensure its `bin` directory is on PATH. Verify with `java -version`.

## 3. Ollama (optional LLM feature)

Install Ollama locally from its official website, start the Ollama service, then run:

```bash
ollama pull llama3.2
ollama run llama3.2
```

The Python chatbot uses the local Ollama endpoint. Docker is optional; if using Docker, expose port 11434 and persist `/root/.ollama`.

## 4. Execute stages

Run from the project root with the virtual environment activated:

```bash
python -m data_collection.stock_downloader
python -m preprocessing.spark_preprocessor
python -m sql_interface.database_manager
python -m ml_models.spark_gbt_forecaster
python -m ml_models.investment_classifier
pytest tests/test_pipeline.py -v
```

## 5. Start user interfaces

```bash
streamlit run dashboard/dashboard_app.py --server.port 8501
streamlit run chatbot/ai_prediction_chatbot.py --server.port 8502
```

## Notes

- Data collection requires internet access. Do not substitute made-up prices if Yahoo Finance is unavailable.
- Spark needs sufficient RAM; close memory-intensive applications if the local JVM fails.
- First-time GBT training can take several minutes. The specified 100 boosting iterations and 150 features are computationally demanding.
