"""Streamlit conversational interface for stock data, forecasts and finance concepts."""
import base64, io, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sql_interface.database_manager import DatabaseManager
from config.config import FORECAST_MODEL_PATH, PROCESSED_DATA_PATH

TICKERS={"AAPL","MSFT","GOOGL","AMZN","TSLA"}

def detect_intent(query):
    q=query.lower(); ticker=next((t for t in TICKERS if re.search(rf"\b{t}\b",query,re.IGNORECASE)),None)
    match=re.search(r"(\d+)\s*(?:days?|d)",q); days=int(match.group(1)) if match else 7
    if any(x in q for x in ("predict","forecast","future","next")) and ticker: return {"intent":"prediction","ticker":ticker,"days":min(max(days,1),30)}
    if ticker and any(x in q for x in ("data","show","history","price","tell me about")): return {"intent":"data","ticker":ticker,"days":min(max(days,1),365)}
    return {"intent":"chat","ticker":ticker,"days":days}

def generate_prediction_graph(history,predictions):
    fig,ax=plt.subplots(figsize=(9,4)); ax.plot(history.date,history.close,label="Historical close")
    ax.plot(predictions.Date,predictions.Predicted_Close,marker="o",linestyle="--",label="Model forecast")
    ax.set_title("Historical prices and forecast"); ax.set_xlabel("Date"); ax.set_ylabel("Price (USD)"); ax.legend(); fig.autofmt_xdate(); fig.tight_layout()
    buf=io.BytesIO(); fig.savefig(buf,format="png",dpi=140); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")

def query_database(ticker,days=10): return DatabaseManager().get_stock_data(ticker,days)

def get_prediction(ticker,num_days=7):
    from ml_models.spark_gbt_forecaster import SparkGBTForecaster
    forecaster=SparkGBTForecaster().load(FORECAST_MODEL_PATH)
    try:return forecaster.predict_future(ticker,num_days,PROCESSED_DATA_PATH)
    finally:forecaster.spark.stop()

def get_response(query):
    intent=detect_intent(query)
    if intent["intent"]=="data":
        frame=query_database(intent["ticker"],intent["days"])
        return (f"Latest {len(frame)} available trading-day records for {intent['ticker']}.",frame,None)
    if intent["intent"]=="prediction":
        history=query_database(intent["ticker"],30)
        forecast=get_prediction(intent["ticker"],intent["days"])
        graph=generate_prediction_graph(history,forecast)
        return (f"Illustrative model forecast for {intent['ticker']}. This is an educational estimate, not investment advice.",forecast,graph)
    try:
        import ollama
        answer=ollama.chat(model="llama3.2",messages=[{"role":"system","content":"You are an educational financial data assistant. Explain concepts clearly. Do not give personalized investment advice."},{"role":"user","content":query}])
        return answer["message"]["content"],None,None
    except Exception as exc:
        return f"The local Llama service is unavailable ({exc}). I can still answer stock data and prediction queries when the database and model are ready.",None,None

def main():
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError("Install project dependencies with: pip install -r requirements.txt") from exc
    st.set_page_config(page_title="AI Financial Assistant",page_icon="📈",layout="wide")
    st.title("💬 AI-Powered Financial Assistant")
    st.caption("Historical market data, ML forecasts and educational finance explanations")
    if "messages" not in st.session_state: st.session_state.messages=[]
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("table") is not None: st.dataframe(msg["table"],use_container_width=True)
            if msg.get("graph"): st.image(base64.b64decode(msg["graph"]))
    prompt=st.chat_input("Try: Predict AAPL next 7 days | Show TSLA data | What is RSI?")
    if prompt:
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"): st.write(prompt)
        with st.chat_message("assistant"):
            try:
                answer,table,graph=get_response(prompt); st.write(answer)
                if table is not None: st.dataframe(table,use_container_width=True)
                if graph: st.image(base64.b64decode(graph))
                st.session_state.messages.append({"role":"assistant","content":answer,"table":table,"graph":graph})
            except Exception as exc: st.error(f"Unable to process request: {exc}")

if __name__=="__main__": main()
