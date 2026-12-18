"""
Interactive Streamlit Dashboard for the AI-Powered Financial Analysis Platform.

Task 7 (20 points):
Provides 5 interactive tabs:
1. Stock Data Viewer
2. Technical Indicators (MA7/MA30/MA90, RSI with Overbought/Oversold zones, Volatility)
3. ML Predictions (Spark GBT multi-day price forecast + chart)
4. Investment Classification (Random Forest High/Medium/Low scores & explanations)
5. Model Explanations (150 GBT features, 17 classifier features, architecture & metrics)

Run with:
    streamlit run dashboard/dashboard_app.py --server.port 8501
"""

import json
import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chatbot.ai_prediction_chatbot import AIPredictionChatbot
from config.config import (
    CLASSIFICATION_RESULTS_PATH,
    DB_PATH,
    DEFAULT_TICKERS,
    GBT_LEARNING_RATE,
    GBT_MAX_DEPTH,
    GBT_MAX_ITER,
    GBT_SUBSAMPLING_RATE,
    LOOKBACK_DAYS,
    METRICS_PATH,
    RF_MAX_DEPTH,
    RF_N_ESTIMATORS,
)
from ml_models.investment_classifier import FEATURE_COLUMNS as CLASSIFIER_FEATURES
from sql_interface.database_manager import DatabaseManager

st.set_page_config(
    page_title="AI Financial Analysis Platform",
    page_icon="📈",
    layout="wide",
)


@st.cache_resource
def get_db():
    return DatabaseManager(db_path=DB_PATH)


@st.cache_resource
def get_chatbot_engine():
    return AIPredictionChatbot()


@st.cache_data(ttl=120)
def load_stock_data(ticker):
    db = get_db()
    df = db.get_stock_data(ticker)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=120)
def load_latest_prices():
    db = get_db()
    return db.get_latest_prices()


def load_json_file(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    st.title("📈 AI-Powered Financial Analysis Platform")
    st.caption(
        "PySpark ETL • SQLite Data Warehouse • Spark MLlib GBT Forecasting • "
        "Random Forest Classification • Ollama LLM"
    )

    if not os.path.exists(DB_PATH):
        st.error(
            "SQLite database not found. Run `python main.py --all` first to collect, "
            "preprocess, and store stock data."
        )
        st.stop()

    db = get_db()
    tickers = db.get_all_tickers() or DEFAULT_TICKERS

    with st.sidebar:
        st.header("⚙️ Controls")
        selected_ticker = st.selectbox("Select Stock Ticker", tickers, index=0)
        st.markdown("---")
        st.subheader("Market Snapshot")
        latest_df = load_latest_prices()
        if not latest_df.empty:
            for _, row in latest_df.iterrows():
                delta_pct = float(row["daily_return"]) * 100.0
                st.metric(
                    label=row["ticker"],
                    value=f"${row['close']:.2f}",
                    delta=f"{delta_pct:+.2f}%",
                )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📊 Stock Data Viewer",
            "📉 Technical Indicators",
            "🔮 ML Predictions",
            "🎯 Investment Classification",
            "🧠 Model Explanations",
        ]
    )

    df = load_stock_data(selected_ticker)

    # ========================================================================
    # TAB 1: STOCK DATA VIEWER
    # ========================================================================
    with tab1:
        st.subheader(f"{selected_ticker} — Historical Stock Data")
        if df.empty:
            st.warning(f"No data available for {selected_ticker}.")
        else:
            min_d, max_d = df["date"].min().date(), df["date"].max().date()
            c1, c2 = st.columns(2)
            start_d = c1.date_input("Start Date", value=min_d, min_value=min_d, max_value=max_d)
            end_d = c2.date_input("End Date", value=max_d, min_value=min_d, max_value=max_d)

            filtered = df[(df["date"].dt.date >= start_d) & (df["date"].dt.date <= end_d)]

            if not filtered.empty:
                latest = filtered.iloc[-1]
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Latest Close", f"${latest['close']:.2f}")
                k2.metric("Daily Return", f"{latest['daily_return']*100:+.2f}%")
                k3.metric("RSI (14)", f"{latest['rsi']:.2f}")
                k4.metric("Volume", f"{int(latest['volume']):,}")

                fig_close = px.line(
                    filtered,
                    x="date",
                    y="close",
                    title=f"{selected_ticker} Closing Price ({start_d} to {end_d})",
                    labels={"date": "Date", "close": "Close Price (USD)"},
                )
                fig_close.update_traces(line=dict(color="#1E3A8A", width=2.2))
                fig_close.update_layout(hovermode="x unified", height=420)
                st.plotly_chart(fig_close, use_container_width=True)

                st.dataframe(
                    filtered.sort_values("date", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )
                csv_bytes = filtered.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label=f"⬇️ Download {selected_ticker} CSV",
                    data=csv_bytes,
                    file_name=f"{selected_ticker}_filtered_data.csv",
                    mime="text/csv",
                )

    # ========================================================================
    # TAB 2: TECHNICAL INDICATORS
    # ========================================================================
    with tab2:
        st.subheader(f"{selected_ticker} — Technical Indicators")
        if df.empty:
            st.warning(f"No indicator data for {selected_ticker}.")
        else:
            lookback = st.slider(
                "Display Window (Trading Days)",
                min_value=60,
                max_value=min(1500, len(df)),
                value=min(365, len(df)),
                step=30,
            )
            sub = df.tail(lookback)

            # Moving Averages Chart
            fig_ma = go.Figure()
            fig_ma.add_trace(
                go.Scatter(x=sub["date"], y=sub["close"], name="Close", line=dict(color="#111827", width=2))
            )
            fig_ma.add_trace(
                go.Scatter(x=sub["date"], y=sub["ma_7"], name="MA 7", line=dict(color="#2563EB", width=1.6))
            )
            fig_ma.add_trace(
                go.Scatter(x=sub["date"], y=sub["ma_30"], name="MA 30", line=dict(color="#D97706", width=1.8))
            )
            fig_ma.add_trace(
                go.Scatter(x=sub["date"], y=sub["ma_90"], name="MA 90", line=dict(color="#DC2626", width=1.8))
            )
            fig_ma.update_layout(
                title=f"{selected_ticker} Moving Averages (MA7, MA30, MA90)",
                xaxis_title="Date",
                yaxis_title="Price (USD)",
                hovermode="x unified",
                height=400,
            )
            st.plotly_chart(fig_ma, use_container_width=True)

            col_rsi, col_vol = st.columns(2)
            with col_rsi:
                fig_rsi = go.Figure()
                fig_rsi.add_trace(
                    go.Scatter(x=sub["date"], y=sub["rsi"], name="RSI (14)", line=dict(color="#7C3AED", width=2))
                )
                fig_rsi.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.1, line_width=0)
                fig_rsi.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.1, line_width=0)
                fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought (70)")
                fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold (30)")
                fig_rsi.update_layout(
                    title="Relative Strength Index (RSI-14)",
                    yaxis=dict(range=[0, 100]),
                    height=350,
                )
                st.plotly_chart(fig_rsi, use_container_width=True)

            with col_vol:
                fig_vol = px.area(
                    sub,
                    x="date",
                    y="volatility",
                    title="30-Day Rolling Volatility (Price Std Dev)",
                    labels={"date": "Date", "volatility": "Volatility ($)"},
                )
                fig_vol.update_traces(line_color="#0D9488")
                fig_vol.update_layout(height=350)
                st.plotly_chart(fig_vol, use_container_width=True)

    # ========================================================================
    # TAB 3: ML PREDICTIONS
    # ========================================================================
    with tab3:
        st.subheader("🔮 Spark GBT Time Series Price Forecast")
        c1, c2 = st.columns([2, 2])
        pred_ticker = c1.selectbox("Ticker to Forecast", tickers, index=tickers.index(selected_ticker), key="pred_ticker")
        pred_days = c2.slider("Forecast Horizon (Trading Days)", min_value=1, max_value=30, value=7)

        if st.button("🚀 Generate ML Forecast", type="primary"):
            with st.spinner(f"Generating {pred_days}-day forecast for {pred_ticker}..."):
                engine = get_chatbot_engine()
                hist = load_stock_data(pred_ticker).tail(60)
                pred_df = engine.get_prediction(pred_ticker, num_days=pred_days)

            last_close = float(hist["close"].iloc[-1])
            end_pred = float(pred_df["Predicted_Close"].iloc[-1])
            pct_diff = ((end_pred - last_close) / last_close) * 100.0

            m1, m2, m3 = st.columns(3)
            m1.metric("Latest Actual Close", f"${last_close:.2f}")
            m2.metric(f"Day {pred_days} Forecast", f"${end_pred:.2f}", delta=f"{pct_diff:+.2f}%")
            m3.metric("Forecast Range", f"${pred_df['Lower_Bound'].min():.2f} – ${pred_df['Upper_Bound'].max():.2f}")

            fig_pred = go.Figure()
            fig_pred.add_trace(
                go.Scatter(
                    x=hist["date"],
                    y=hist["close"],
                    name="Historical Close (Last 60 Days)",
                    line=dict(color="#1E3A8A", width=2.2),
                )
            )
            pred_dates = pd.to_datetime(pred_df["Date"])
            fig_pred.add_trace(
                go.Scatter(
                    x=pred_dates,
                    y=pred_df["Predicted_Close"],
                    name="Predicted Close",
                    line=dict(color="#DC2626", width=2.4, dash="dash"),
                    mode="lines+markers",
                )
            )
            fig_pred.add_trace(
                go.Scatter(
                    x=pd.concat([pred_dates, pred_dates[::-1]]),
                    y=pd.concat([pred_df["Upper_Bound"], pred_df["Lower_Bound"][::-1]]),
                    fill="toself",
                    fillcolor="rgba(220,38,38,0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="Confidence Band",
                )
            )
            fig_pred.update_layout(
                title=f"{pred_ticker} — Historical vs. {pred_days}-Day Forecast",
                xaxis_title="Date",
                yaxis_title="Price (USD)",
                hovermode="x unified",
                height=440,
            )
            st.plotly_chart(fig_pred, use_container_width=True)
            st.dataframe(pred_df, use_container_width=True, hide_index=True)
        else:
            st.info("Select a ticker and forecast horizon, then click **Generate ML Forecast**.")

    # ========================================================================
    # TAB 4: INVESTMENT CLASSIFICATION
    # ========================================================================
    with tab4:
        st.subheader("🎯 Investment Potential Classification (Random Forest)")
        cls_data = load_json_file(CLASSIFICATION_RESULTS_PATH)
        if not cls_data:
            st.warning(
                "Classification results not found. Run `python ml_models/investment_classifier.py` first."
            )
        else:
            cls_df = pd.DataFrame(cls_data)
            color_map = {"High": "#16A34A", "Medium": "#D97706", "Low": "#DC2626"}

            fig_scores = px.bar(
                cls_df,
                x="ticker",
                y="composite_score",
                color="predicted_class",
                color_discrete_map=color_map,
                text="composite_score",
                title="Composite Investment Score by Ticker (0–10 Scale)",
                labels={"ticker": "Ticker", "composite_score": "Composite Score", "predicted_class": "Class"},
            )
            fig_scores.update_traces(texttemplate="%{text:.2f}", textposition="outside")
            fig_scores.update_layout(yaxis=dict(range=[0, 10.8]), height=380)
            st.plotly_chart(fig_scores, use_container_width=True)

            display_cols = [
                "ticker",
                "predicted_class",
                "composite_score",
                "confidence",
                "latest_close",
                "return_score",
                "trend_score",
                "rsi_score",
                "volatility_score",
                "sharpe_score",
                "explanation",
            ]
            available_cols = [c for c in display_cols if c in cls_df.columns]
            st.dataframe(cls_df[available_cols], use_container_width=True, hide_index=True)

    # ========================================================================
    # TAB 5: MODEL EXPLANATIONS
    # ========================================================================
    with tab5:
        st.subheader("🧠 Model Architecture, Features & Performance Metrics")
        metrics = load_json_file(METRICS_PATH) or {}

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("### 1. Spark MLlib GBT Forecaster")
            st.markdown(
                f"""
                - **Algorithm:** Gradient Boosted Trees Regressor (`GBTRegressor`)
                - **Input Features:** **150 lagged features** ({LOOKBACK_DAYS} days × 5 OHLCV indicators:
                  `Close_lag_1..30`, `Open_lag_1..30`, `High_lag_1..30`, `Low_lag_1..30`, `Volume_lag_1..30`)
                - **Target:** Closing price 7 trading days into the future
                - **Hyperparameters:** `maxIter={GBT_MAX_ITER}`, `maxDepth={GBT_MAX_DEPTH}`,
                  `stepSize={GBT_LEARNING_RATE}`, `subsamplingRate={GBT_SUBSAMPLING_RATE}`
                - **Data Split:** 80% Train / 10% Validation / 10% Test
                """
            )
            gbt_m = metrics.get("gbt_forecaster")
            if gbt_m:
                split_rows = []
                for split in ["train", "val", "test"]:
                    if split in gbt_m:
                        split_rows.append(
                            {
                                "Split": split.upper(),
                                "RMSE ($)": gbt_m[split]["rmse"],
                                "MAE ($)": gbt_m[split]["mae"],
                                "R²": gbt_m[split]["r2"],
                                "Mean % Error": f"{gbt_m[split]['mape']:.2f}%",
                            }
                        )
                st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Train the GBT forecaster to populate live evaluation metrics.")

        with col_right:
            st.markdown("### 2. Random Forest Investment Classifier")
            st.markdown(
                f"""
                - **Algorithm:** `RandomForestClassifier` (`n_estimators={RF_N_ESTIMATORS}`, `max_depth={RF_MAX_DEPTH}`)
                - **Input Features:** **17 aggregate technical & return features**
                - **Composite Score Formula (0–10):**
                  `0.30×Return + 0.20×Trend + 0.15×RSI + 0.15×Volatility + 0.20×Sharpe`
                - **Decision Thresholds:** High (≥ 7.0), Medium (4.0–6.99), Low (< 4.0)
                """
            )
            cls_m = metrics.get("investment_classifier")
            if cls_m:
                c_m1, c_m2, c_m3, c_m4 = st.columns(4)
                c_m1.metric("Accuracy", f"{cls_m['accuracy']*100:.1f}%")
                c_m2.metric("Precision", f"{cls_m['precision']*100:.1f}%")
                c_m3.metric("Recall", f"{cls_m['recall']*100:.1f}%")
                c_m4.metric("F1-Score", f"{cls_m['f1_score']*100:.1f}%")

                feat_imp = cls_m.get("feature_importances", {})
                if feat_imp:
                    imp_df = pd.DataFrame(
                        {"Feature": list(feat_imp.keys()), "Importance": list(feat_imp.values())}
                    ).head(10)
                    fig_imp = px.bar(
                        imp_df.sort_values("Importance"),
                        x="Importance",
                        y="Feature",
                        orientation="h",
                        title="Top 10 Random Forest Feature Importances",
                    )
                    fig_imp.update_layout(height=340)
                    st.plotly_chart(fig_imp, use_container_width=True)
            else:
                st.info("Train the investment classifier to populate live metrics.")

        with st.expander("📋 View Complete List of 17 Classification Features"):
            st.write(", ".join(f"`{f}`" for f in CLASSIFIER_FEATURES))


if __name__ == "__main__":
    main()
