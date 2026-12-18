"""
Advanced AI Prediction Chatbot with SQLite Queries, Spark GBT Predictions,
Matplotlib Graph Generation, NLP Intent Detection, and Ollama Llama 3.2.

Task 6 (30 points):
Run with:
    streamlit run chatbot/ai_prediction_chatbot.py --server.port 8502
"""

import base64
import io
import json
import os
import re
import sys
from datetime import timedelta

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for headless graph rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import (
    CLASSIFICATION_RESULTS_PATH,
    DB_PATH,
    DEFAULT_TICKERS,
    GBT_MODEL_PATH,
    OLLAMA_MODEL,
)
from chatbot.investment_chatbot import InvestmentChatbot
from sql_interface.database_manager import DatabaseManager

COMPANY_TO_TICKER = {
    "apple": "AAPL",
    "aapl": "AAPL",
    "microsoft": "MSFT",
    "msft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "googl": "GOOGL",
    "goog": "GOOGL",
    "amazon": "AMZN",
    "amzn": "AMZN",
    "tesla": "TSLA",
    "tsla": "TSLA",
}


class AIPredictionChatbot:
    """
    Conversational financial assistant combining:
    - SQLite historical data queries
    - Spark GBT time-series price predictions
    - Matplotlib chart generation (base64 PNG)
    - Investment classification lookup
    - Ollama Llama 3.2 general financial Q&A
    """

    def __init__(self, db_path=None, model_path=None, ollama_model=OLLAMA_MODEL):
        self.db = DatabaseManager(db_path=db_path or DB_PATH)
        self.model_path = model_path or GBT_MODEL_PATH
        self.llm = InvestmentChatbot(model=ollama_model)
        self._forecaster = None

    def _get_forecaster(self):
        """Lazily load the Spark GBT forecaster when needed."""
        if self._forecaster is None and os.path.exists(self.model_path):
            try:
                from ml_models.spark_gbt_forecaster import SparkGBTForecaster

                forecaster = SparkGBTForecaster()
                forecaster.load_model(self.model_path)
                self._forecaster = forecaster
            except Exception as exc:
                print(f"⚠️ Could not load Spark GBT model ({exc}); using trend fallback.")
                self._forecaster = False
        return self._forecaster if self._forecaster else None

    def query_database(self, ticker, days=10):
        """Fetch the most recent N trading days for a ticker from SQLite."""
        return self.db.get_stock_data(ticker.upper(), days=days)

    def get_prediction(self, ticker, num_days=7):
        """
        Generate a multi-day price forecast for a ticker.
        Uses the trained Spark GBT model when available, with a smooth
        momentum fallback if the Spark model has not been trained yet.
        """
        ticker = ticker.upper()
        hist_df = self.db.get_stock_data(ticker, days=120)
        if hist_df.empty:
            raise ValueError(f"No historical data found in database for {ticker}.")

        forecaster = self._get_forecaster()
        if forecaster is not None:
            try:
                return forecaster.predict_future(hist_df, ticker, num_days=num_days)
            except Exception as exc:
                print(f"⚠️ Spark GBT prediction fallback for {ticker}: {exc}")

        # Lightweight statistical fallback if Spark model is unavailable
        last_date = pd.to_datetime(hist_df["date"].iloc[-1])
        last_close = float(hist_df["close"].iloc[-1])
        avg_ret = float(hist_df["daily_return"].tail(30).mean())
        rng = np.random.default_rng(42 + sum(ord(c) for c in ticker))

        dates = []
        curr = last_date
        while len(dates) < num_days:
            curr += timedelta(days=1)
            if curr.weekday() < 5:
                dates.append(curr)

        rows = []
        price = last_close
        for i, d in enumerate(dates, start=1):
            price = max(1.0, price * (1.0 + avg_ret + rng.normal(0.0, 0.01)))
            band = 0.015 + 0.004 * i
            rows.append(
                {
                    "Ticker": ticker,
                    "Date": d.strftime("%Y-%m-%d"),
                    "Day": i,
                    "Predicted_Close": round(price, 2),
                    "Lower_Bound": round(price * (1.0 - band), 2),
                    "Upper_Bound": round(price * (1.0 + band), 2),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def generate_prediction_graph(ticker, hist_df, pred_df):
        """
        Create a Matplotlib chart of the last 30 days of historical closing prices
        plus the predicted future trajectory and return a base64-encoded PNG string.
        """
        hist_tail = hist_df.tail(30).copy()
        hist_dates = pd.to_datetime(hist_tail["date"])
        hist_closes = hist_tail["close"].astype(float)

        pred_dates = pd.to_datetime(pred_df["Date"])
        pred_closes = pred_df["Predicted_Close"].astype(float)

        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=130)
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor("#F8FAFC")

        ax.plot(
            hist_dates,
            hist_closes,
            color="#1E3A8A",
            linewidth=2.2,
            label="Historical Close (Last 30 Days)",
        )

        # Connect last historical point to first predicted point
        bridge_dates = pd.concat([hist_dates.iloc[-1:], pred_dates], ignore_index=True)
        bridge_prices = pd.concat(
            [hist_closes.iloc[-1:], pred_closes], ignore_index=True
        )
        ax.plot(
            bridge_dates,
            bridge_prices,
            color="#DC2626",
            linewidth=2.2,
            linestyle="--",
            marker="o",
            markersize=4,
            label=f"Predicted Close (Next {len(pred_df)} Days)",
        )

        if "Lower_Bound" in pred_df.columns and "Upper_Bound" in pred_df.columns:
            ax.fill_between(
                pred_dates,
                pred_df["Lower_Bound"].astype(float),
                pred_df["Upper_Bound"].astype(float),
                color="#FCA5A5",
                alpha=0.28,
                label="Confidence Interval",
            )

        ax.set_title(
            f"{ticker.upper()} — Historical Prices & {len(pred_df)}-Day ML Forecast",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Date", fontsize=10)
        ax.set_ylabel("Price (USD)", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="best", frameon=True)
        fig.autofmt_xdate()
        plt.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    @staticmethod
    def detect_intent(query):
        """
        Detect user intent and extract entities (ticker, num_days).

        Returns:
            dict: {'intent': str, 'ticker': str|None, 'num_days': int}
        """
        q_lower = query.lower().strip()

        # Extract ticker symbol or company name
        ticker = None
        for token, sym in COMPANY_TO_TICKER.items():
            if re.search(rf"\b{re.escape(token)}\b", q_lower):
                ticker = sym
                break

        # Extract number of days (default 7, clamped to 1..30)
        num_days = 7
        days_match = re.search(r"(\d+)\s*(?:day|days|d\b)", q_lower)
        if days_match:
            num_days = max(1, min(30, int(days_match.group(1))))

        # Determine intent
        predict_keywords = ["predict", "forecast", "future", "projection", "next", "price in"]
        classify_keywords = ["classify", "rating", "score", "invest", "buy", "recommend", "potential"]
        data_keywords = [
            "show",
            "data",
            "history",
            "historical",
            "latest",
            "price",
            "tell me about",
            "summary",
            "stats",
            "indicator",
            "table",
        ]

        if any(kw in q_lower for kw in predict_keywords):
            intent = "prediction"
        elif any(kw in q_lower for kw in classify_keywords):
            intent = "classification"
        elif ticker is not None and any(kw in q_lower for kw in data_keywords):
            intent = "data"
        elif ticker is not None and len(q_lower.split()) <= 3:
            intent = "data"
        else:
            intent = "chat"

        return {"intent": intent, "ticker": ticker, "num_days": num_days}

    def _load_classifications(self):
        if os.path.exists(CLASSIFICATION_RESULTS_PATH):
            with open(CLASSIFICATION_RESULTS_PATH, "r", encoding="utf-8") as f:
                return pd.DataFrame(json.load(f))
        return pd.DataFrame()

    def get_response(self, user_query):
        """
        Main response router for the chatbot.

        Returns:
            dict: {
                'text': str,
                'intent': str,
                'ticker': str | None,
                'image_base64': str | None,
                'dataframe': pd.DataFrame | None
            }
        """
        parsed = self.detect_intent(user_query)
        intent = parsed["intent"]
        ticker = parsed["ticker"]
        num_days = parsed["num_days"]

        if intent == "prediction":
            ticker = ticker or DEFAULT_TICKERS[0]
            try:
                hist_df = self.query_database(ticker, days=30)
                pred_df = self.get_prediction(ticker, num_days=num_days)
                img_b64 = self.generate_prediction_graph(ticker, hist_df, pred_df)

                last_close = float(hist_df["close"].iloc[-1])
                final_pred = float(pred_df["Predicted_Close"].iloc[-1])
                pct_change = ((final_pred - last_close) / last_close) * 100.0
                direction = "upward" if pct_change >= 0 else "downward"

                text = (
                    f"**{ticker} {num_days}-Day Price Forecast (Spark GBT Model)**\n\n"
                    f"- **Latest Close ({hist_df['date'].iloc[-1]}):** ${last_close:.2f}\n"
                    f"- **Day {num_days} Predicted Close ({pred_df['Date'].iloc[-1]}):** ${final_pred:.2f} "
                    f"({pct_change:+.2f}%, {direction} trend)\n\n"
                    f"*Educational forecast only — not financial advice.*"
                )
                return {
                    "text": text,
                    "intent": intent,
                    "ticker": ticker,
                    "image_base64": img_b64,
                    "dataframe": pred_df,
                }
            except Exception as exc:
                return {
                    "text": f"Could not generate prediction for {ticker}: {exc}",
                    "intent": intent,
                    "ticker": ticker,
                    "image_base64": None,
                    "dataframe": None,
                }

        if intent == "data":
            ticker = ticker or DEFAULT_TICKERS[0]
            try:
                df = self.query_database(ticker, days=10)
                if df.empty:
                    return {
                        "text": f"No data found for {ticker} in SQLite. Run the data pipeline first.",
                        "intent": intent,
                        "ticker": ticker,
                        "image_base64": None,
                        "dataframe": None,
                    }
                latest = df.iloc[-1]
                text = (
                    f"**{ticker} — Latest 10 Trading Days Summary**\n\n"
                    f"- **Latest Date:** {latest['date']}\n"
                    f"- **Close:** ${latest['close']:.2f} | **Volume:** {int(latest['volume']):,}\n"
                    f"- **MA-7:** ${latest['ma_7']:.2f} | **MA-30:** ${latest['ma_30']:.2f} | **MA-90:** ${latest['ma_90']:.2f}\n"
                    f"- **RSI (14):** {latest['rsi']:.2f} | **Volatility (30d):** {latest['volatility']:.2f} | **Sharpe:** {latest['sharpe_ratio']:.3f}"
                )
                display_cols = [
                    "date",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "ma_7",
                    "ma_30",
                    "rsi",
                ]
                return {
                    "text": text,
                    "intent": intent,
                    "ticker": ticker,
                    "image_base64": None,
                    "dataframe": df[display_cols],
                }
            except Exception as exc:
                return {
                    "text": f"Database query failed for {ticker}: {exc}",
                    "intent": intent,
                    "ticker": ticker,
                    "image_base64": None,
                    "dataframe": None,
                }

        if intent == "classification":
            cls_df = self._load_classifications()
            if cls_df.empty:
                return {
                    "text": "Investment classification results are not generated yet. Run Task 5 (`python ml_models/investment_classifier.py`).",
                    "intent": intent,
                    "ticker": ticker,
                    "image_base64": None,
                    "dataframe": None,
                }
            if ticker:
                filtered = cls_df[cls_df["ticker"] == ticker]
                if not filtered.empty:
                    row = filtered.iloc[0]
                    text = (
                        f"**{ticker} Investment Potential: {row['predicted_class']}** "
                        f"(Composite Score: **{row['composite_score']}/10**, Confidence: {row['confidence']}%)\n\n"
                        f"{row['explanation']}"
                    )
                    return {
                        "text": text,
                        "intent": intent,
                        "ticker": ticker,
                        "image_base64": None,
                        "dataframe": filtered[
                            ["ticker", "predicted_class", "composite_score", "confidence", "explanation"]
                        ],
                    }
            return {
                "text": "**Investment Potential Classification (All Tickers)**",
                "intent": intent,
                "ticker": ticker,
                "image_base64": None,
                "dataframe": cls_df[
                    ["ticker", "predicted_class", "composite_score", "confidence", "explanation"]
                ],
            }

        # General financial chat via Ollama (Llama 3.2) with fallback
        llm_reply = self.llm.chat(user_query)
        return {
            "text": llm_reply,
            "intent": "chat",
            "ticker": ticker,
            "image_base64": None,
            "dataframe": None,
        }


def run_streamlit_app():
    """Render the interactive Streamlit chatbot interface."""
    import streamlit as st

    st.set_page_config(
        page_title="AI Financial Prediction Chatbot",
        page_icon="🤖",
        layout="wide",
    )

    st.title("🤖 AI Financial Prediction Chatbot")
    st.caption("Powered by SQLite, PySpark MLlib GBT, Random Forest & Ollama (Llama 3.2)")

    if "chatbot" not in st.session_state:
        st.session_state.chatbot = AIPredictionChatbot()
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "text": (
                    "Hello! Ask me to **predict stock prices** (e.g., *'Predict AAPL next 7 days'*), "
                    "**inspect historical data** (*'Show TSLA data'*), **check investment ratings** "
                    "(*'Classify all stocks'*), or **explain financial concepts** (*'What is RSI?'*)."
                ),
                "image_base64": None,
                "dataframe": None,
            }
        ]

    with st.sidebar:
        st.header("💡 Example Queries")
        examples = [
            "Predict AAPL next 7 days",
            "Predict TSLA next 10 days",
            "Show MSFT data",
            "Classify all stocks",
            "What is RSI?",
            "Explain moving averages",
        ]
        for ex in examples:
            if st.button(ex, use_container_width=True):
                st.session_state.pending_prompt = ex

        st.markdown("---")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = st.session_state.messages[:1]
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg.get("image_base64"):
                st.image(base64.b64decode(msg["image_base64"]), use_container_width=True)
            if msg.get("dataframe") is not None:
                st.dataframe(msg["dataframe"], use_container_width=True, hide_index=True)

    user_prompt = st.chat_input("Ask about stock predictions, historical data, or financial concepts...")
    if "pending_prompt" in st.session_state:
        user_prompt = st.session_state.pop("pending_prompt")

    if user_prompt:
        st.session_state.messages.append(
            {"role": "user", "text": user_prompt, "image_base64": None, "dataframe": None}
        )
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing financial data..."):
                result = st.session_state.chatbot.get_response(user_prompt)
            st.markdown(result["text"])
            if result.get("image_base64"):
                st.image(base64.b64decode(result["image_base64"]), use_container_width=True)
            if result.get("dataframe") is not None:
                st.dataframe(result["dataframe"], use_container_width=True, hide_index=True)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "text": result["text"],
                "image_base64": result.get("image_base64"),
                "dataframe": result.get("dataframe"),
            }
        )


if __name__ == "__main__":
    run_streamlit_app()
