
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import networkx as nx
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import grangercausalitytests
from datetime import datetime
import plotly.graph_objs as go
import ollama
import ollama

def generate_backtest_insights_llm(metrics: dict):
    """
    Uses LLaMA3 via Ollama to generate
    interpretation, diagnosis, recommendations,
    failure analysis, and regime suitability.
    """

    prompt = f"""
You are a professional quantitative trading analyst.

Analyze the following backtest performance and provide:

1. Performance Interpretation
2. Strategy Strengths
3. Failure / Weakness Diagnosis
4. Actionable Improvement Suggestions
5. Market Regime Suitability

Backtest Metrics:
- Number of trades: {metrics['trades']}
- Win rate (%): {metrics['win_rate']}
- Average return per trade (%): {metrics['avg_return']}
- Cumulative return (%): {metrics['cumulative_return']}
- Max drawdown (%): {metrics['max_drawdown']}
- Longest losing streak: {metrics['losing_streak']}

Respond in clear bullet points under each section.
Avoid financial disclaimers.
Be concise but insightful.
"""

    response = ollama.generate(
        model="llama3",
        prompt=prompt,
        options={
            "temperature": 0.4,
            "num_ctx": 1024
        }
    )

    return response["response"].strip()


st.set_page_config(page_title="Stock Analysis App", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("final_df.csv")

@st.cache_data
def prepare_graph(df):
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['ticker', 'Date'])
    price_matrix = df.pivot(index='Date', columns='ticker', values='Close').dropna()
    returns = np.log(price_matrix / price_matrix.shift(1)).dropna()

    def granger_matrix(data, maxlag=5):
        stock_ids = data.columns
        result = pd.DataFrame(np.zeros((len(stock_ids), len(stock_ids))), columns=stock_ids, index=stock_ids)
        for y in stock_ids:
            for x in stock_ids:
                if x == y: continue
                try:
                    test_result = grangercausalitytests(data[[y, x]], maxlag=maxlag, verbose=False)
                    p_values = [test_result[i+1][0]['ssr_ftest'][1] for i in range(maxlag)]
                    result.loc[x, y] = min(p_values)
                except:
                    result.loc[x, y] = 1
        return result

    granger_pvals = granger_matrix(returns)
    threshold = 0.01
    G = nx.DiGraph()
    influence_data = []
    for from_node in granger_pvals.index:
        for to_node in granger_pvals.columns:
            p = granger_pvals.loc[from_node, to_node]
            if p < threshold:
                G.add_edge(from_node, to_node, weight=1 - p)
                influence_data.append({
                    "From": from_node,
                    "To": to_node,
                    "p-value": round(p, 6),
                    "Confidence": round((1 - p) * 100, 2)
                })
    influence_df = pd.DataFrame(influence_data).sort_values(by="Confidence", ascending=False)
    return G, influence_df

with open("AdaBoost_best_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

page = st.sidebar.radio("📚 Navigate", ["📈 Predict", "🕸️ Influence Graph", "📜 History", "🧪 Backtest"])

if page == "📈 Predict":
    st.title("📊 Predict Tomorrow's Stock Direction")
    uploaded_file = st.file_uploader("📤 Upload Feature CSV", type="csv")

    if uploaded_file:
        input_df = pd.read_csv(uploaded_file)
        st.write("📋 Uploaded Data:")
        st.dataframe(input_df)

        if st.button("📈 Predict"):
            try:
                input_scaled = scaler.transform(input_df)
                preds = model.predict(input_scaled)
                probas = model.predict_proba(input_scaled)

                results = input_df.copy()
                results['Prediction'] = ['📈 Up' if p == 1 else '📉 Down' for p in preds]
                results['Confidence'] = [f"{proba[p]*100:.2f}%" for p, proba in zip(preds, probas)]
                results['Timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                st.success("✅ Predictions Complete!")
                st.dataframe(results[['Prediction', 'Confidence', 'Timestamp']])
                st.download_button("📥 Download Predictions CSV", results.to_csv(index=False), "predictions.csv", "text/csv")

                try:
                    hist = pd.read_csv("prediction_history.csv")
                    pd.concat([hist, results]).to_csv("prediction_history.csv", index=False)
                except FileNotFoundError:
                    results.to_csv("prediction_history.csv", index=False)

                st.subheader("🧠 Natural Language Insights")
                input_df_sample = input_df.iloc[:3]
                key_features = ['RSI_14', 'MACD', 'MACD_signal', 'Volume', 'Open', 'Close']
                for i, row in input_df_sample.iterrows():
                    st.markdown(f"### Row {i+1} - Prediction: **{results['Prediction'][i]}** | Confidence: **{results['Confidence'][i]}**")
                    features_str = ", ".join([f"{k}: {row[k]}" for k in key_features if k in row])
                    prompt = f"Stock features: {features_str}. Prediction: {results['Prediction'][i]} ({results['Confidence'][i]}). Explain briefly."
                    try:
                        response = ollama.generate(model='llama3', prompt=prompt, options={'num_ctx': 512, 'temperature': 0.7})
                        insight = response['response'].strip()
                        st.markdown(f"📌 {insight}")
                    except Exception as e:
                        st.error(f"Failed to generate insight: {e}")

            except Exception as e:
                st.error(f"❌ Prediction failed: {e}")

elif page == "🧪 Backtest":
    st.title("🧪 Rule-Based Strategy Backtester")

    df = load_data()
    tickers = df['ticker'].unique()
    selected = st.selectbox("Choose Ticker", tickers)

    available_cols = df.columns.tolist()
    st.markdown(f"📌 Available Columns: `{', '.join(available_cols)}`")

    rule = st.text_input(
        "Enter your rule (e.g. RSI_14 < 30 and MACD > 0)",
        "RSI_14 < 30 and MACD > 0"
    )

    if st.button("Run Backtest"):
        try:
            sub = df[df['ticker'] == selected].copy()

            undefined = [
                word for word in rule.replace(">", " ").replace("<", " ").replace("=", " ").split()
                if word.isidentifier() and word not in available_cols
                and word not in ["and", "or", "not", "True", "False"]
            ]

            if undefined:
                st.error(f"❌ These columns are not found: {', '.join(undefined)}")
            else:
                sub['Signal'] = sub.eval(rule)
                sub['Return'] = sub['Close_next_day'] / sub['Close'] - 1
                sub['StrategyReturn'] = sub['Signal'] * sub['Return']

                # ---------------- METRICS ----------------
                trades = int(sub['Signal'].sum())
                win_rate = (sub['StrategyReturn'] > 0).mean() * 100
                avg_return = sub['StrategyReturn'].mean() * 100
                cumulative_return = sub['StrategyReturn'].sum() * 100

                equity = sub['StrategyReturn'].cumsum()
                max_drawdown = (equity.cummax() - equity).max() * 100

                losing_streak = (
                    (sub['StrategyReturn'] <= 0)
                    .astype(int)
                    .groupby((sub['StrategyReturn'] > 0).cumsum())
                    .sum()
                    .max()
                )

                # ---------------- UI METRICS ----------------
                col1, col2, col3 = st.columns(3)
                col1.metric("📊 Trades", trades)
                col2.metric("✅ Win Rate", f"{win_rate:.2f}%")
                col3.metric("📈 Avg Return", f"{avg_return:.2f}%")

                st.metric("📉 Max Drawdown", f"{max_drawdown:.2f}%")
                st.metric("📈 Cumulative Return", f"{cumulative_return:.2f}%")

                st.line_chart(sub[['Return', 'StrategyReturn']].cumsum())

                # ---------------- LLM ANALYSIS ----------------
                st.subheader("🧠 AI Performance Interpretation")

                metrics_payload = {
                    "trades": trades,
                    "win_rate": round(win_rate, 2),
                    "avg_return": round(avg_return, 4),
                    "cumulative_return": round(cumulative_return, 2),
                    "max_drawdown": round(max_drawdown, 2),
                    "losing_streak": int(losing_streak)
                }

                with st.spinner("Analyzing strategy using LLaMA 3..."):
                    ai_analysis = generate_backtest_insights_llm(metrics_payload)

                st.markdown(ai_analysis)

        except Exception as e:
            st.error(f"❌ Backtest failed: {e}")

elif page == "📜 History":
    st.title("📜 Prediction History")
    try:
        hist_df = pd.read_csv("prediction_history.csv")
        st.dataframe(hist_df, use_container_width=True)
        st.download_button("📥 Download Full History", hist_df.to_csv(index=False), "prediction_history.csv")
    except FileNotFoundError:
        st.warning("No predictions made yet.")

elif page == "🧪 Backtest":
    st.title("🧪 Rule-Based Strategy Backtester")
    df = load_data()
    tickers = df['ticker'].unique()
    selected = st.selectbox("Choose Ticker", tickers)

    available_cols = df.columns.tolist()
    st.markdown(f"📌 Available Columns: `{', '.join(available_cols)}`")

    rule = st.text_input("Enter your rule (e.g. RSI_14 < 30 and MACD > 0)", "RSI_14 < 30 and MACD > 0")

    if st.button("Run Backtest"):
        try:
            sub = df[df['ticker'] == selected].copy()

            used_cols = [word for word in rule.replace(">", " ").replace("<", " ").replace("=", " ").split() if word in available_cols]
            undefined = [word for word in rule.replace(">", " ").replace("<", " ").replace("=", " ").split()
                         if word.isidentifier() and word not in available_cols and word not in ["and", "or", "not", "True", "False"]]

            if undefined:
                st.error(f"❌ These columns are not found in the data: {', '.join(undefined)}")
            else:
                sub['Signal'] = sub.eval(rule)
                sub['Return'] = sub['Close_next_day'] / sub['Close'] - 1
                sub['StrategyReturn'] = sub['Signal'] * sub['Return']

                st.metric("📊 Trades", int(sub['Signal'].sum()))
                st.metric("✅ Win %", f"{(sub['StrategyReturn'] > 0).mean() * 100:.2f}%")
                st.metric("📈 Avg Return", f"{sub['StrategyReturn'].mean() * 100:.2f}%")

                st.line_chart(sub[['Return', 'StrategyReturn']].cumsum())

        except Exception as e:
            st.error(f"❌ Rule evaluation failed: {e}")
