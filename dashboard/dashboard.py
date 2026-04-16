import os
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Fraud Detection v2",
    page_icon="🛡️",
    layout="wide",
)

# ── Session state ──────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "preset" not in st.session_state:
    st.session_state.preset = None

# ── Helpers ────────────────────────────────────────────────────────────────
def call_predict(payload: dict) -> dict | None:
    try:
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API error: {e}")
        return None

def api_health() -> dict:
    try:
        return requests.get(f"{API_URL}/health", timeout=2).json()
    except Exception:
        return {}

def get_recent() -> list:
    try:
        return requests.get(f"{API_URL}/predictions/recent?limit=200", timeout=3).json()
    except Exception:
        return []

PRESETS = {
    "fraud": {
        "tx_type": "TRANSFER", "amount": 181.0,     "step": 1,
        "old_orig": 181.0,     "new_orig": 0.0,
        "old_dest": 0.0,       "new_dest": 0.0,
    },
    "normal": {
        "tx_type": "PAYMENT",  "amount": 9839.64,   "step": 1,
        "old_orig": 170136.0,  "new_orig": 160296.36,
        "old_dest": 0.0,       "new_dest": 0.0,
    },
    "cash_out_fraud": {
        "tx_type": "CASH_OUT", "amount": 500_000.0,  "step": 2,
        "old_orig": 500_000.0, "new_orig": 0.0,
        "old_dest": 0.0,       "new_dest": 0.0,
    },
}

# ── Header ─────────────────────────────────────────────────────────────────
st.title("Fraud Detection v2 — Real-time Dashboard")
st.caption("XGBoost + Isolation Forest · Redis cache · MongoDB audit · Kafka stream")

health = api_health()
if not health:
    st.error("API not reachable.")
    st.stop()

# ── Service status bar ─────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.success("API online")
c2.success(f"Redis: {health.get('redis', 'unknown')}")
c3.success(f"MongoDB: {health.get('mongodb', 'unknown')}")
c4.info(f"Threshold: {health.get('threshold', 0.5):.3f}")

st.divider()

# ── Tabs ───────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["Predict", "History (MongoDB)"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Predict
# ════════════════════════════════════════════════════════════════════════════
with tab1:

    with st.sidebar:
        st.header("New Transaction")

        st.caption("Quick presets")
        c1, c2, c3 = st.columns(3)
        if c1.button("Fraud"):    st.session_state.preset = "fraud"
        if c2.button("Normal"):   st.session_state.preset = "normal"
        if c3.button("Cash-Out"): st.session_state.preset = "cash_out_fraud"

        p = PRESETS.get(st.session_state.preset, {})

        tx_type  = st.selectbox("Type",
            ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
            index=["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"].index(p.get("tx_type", "TRANSFER")))
        amount   = st.number_input("Amount",      min_value=0.01, value=p.get("amount",   181.0),  step=100.0)
        step     = st.number_input("Step (hour)", min_value=1,    value=p.get("step",     1),       step=1)

        st.subheader("Sender")
        old_orig = st.number_input("Balance before", min_value=0.0, value=p.get("old_orig", 181.0),  step=1000.0, key="old_orig")
        new_orig = st.number_input("Balance after",  min_value=0.0, value=p.get("new_orig", 0.0),    step=1000.0, key="new_orig")

        st.subheader("Receiver")
        old_dest = st.number_input("Balance before", min_value=0.0, value=p.get("old_dest", 0.0),   step=1000.0, key="old_dest")
        new_dest = st.number_input("Balance after",  min_value=0.0, value=p.get("new_dest", 0.0),   step=1000.0, key="new_dest")

        predict_btn = st.button("Predict", type="primary", use_container_width=True)
        if st.button("Clear history", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    if predict_btn:
        payload = {
            "step": int(step), "type": tx_type, "amount": float(amount),
            "oldbalanceOrig": float(old_orig), "newbalanceOrig": float(new_orig),
            "oldbalanceDest": float(old_dest), "newbalanceDest": float(new_dest),
        }
        with st.spinner("Scoring..."):
            result = call_predict(payload)
        if result:
            result["timestamp"] = datetime.now().strftime("%H:%M:%S")
            result["type"]      = tx_type
            result["amount"]    = amount
            st.session_state.history.append(result)

    if st.session_state.history:
        last  = st.session_state.history[-1]
        color = "#e74c3c" if last["is_fraud"] else "#27ae60"
        label = "FRAUD DETECTED" if last["is_fraud"] else "LEGITIMATE"
        cached_badge = " · ⚡ cached" if last.get("cached") else ""
        st.markdown(
            f"""<div style="background:{color};padding:18px 24px;border-radius:10px;
                        text-align:center;margin-bottom:16px">
              <h2 style="color:white;margin:0">{label}{cached_badge}</h2>
              <p style="color:white;margin:6px 0 0 0">
                Risk: <b>{last['risk_level']}</b> &nbsp;|&nbsp;
                Probability: <b>{last['fraud_probability']:.2%}</b> &nbsp;|&nbsp;
                Latency: <b>{last['latency_ms']:.1f} ms</b>
              </p></div>""",
            unsafe_allow_html=True,
        )

    history = st.session_state.history
    total   = len(history)
    frauds  = sum(1 for r in history if r["is_fraud"])
    cached  = sum(1 for r in history if r.get("cached"))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Predictions", total)
    k2.metric("Frauds Detected",   frauds)
    k3.metric("Cache Hits",        cached)
    k4.metric("Avg Latency",       f"{sum(r['latency_ms'] for r in history)/total:.1f} ms" if total else "—")

    if history:
        df = pd.DataFrame(history)
        left, right = st.columns(2)

        with left:
            st.subheader("Fraud Probability — History")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(1, len(df)+1)), y=df["fraud_probability"],
                mode="lines+markers",
                marker=dict(color=["#e74c3c" if v else "#27ae60" for v in df["is_fraud"]], size=8),
                line=dict(color="#aaa", width=1),
            ))
            fig.add_hline(y=health.get("threshold", 0.5), line_dash="dash",
                          line_color="orange", annotation_text="threshold")
            fig.update_layout(xaxis_title="Prediction #", yaxis_title="Probability",
                              yaxis_range=[0,1], height=300, margin=dict(l=0,r=0,t=10,b=0))
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.subheader("Risk Level Distribution")
            risk_counts = df["risk_level"].value_counts().reindex(
                ["LOW","MEDIUM","HIGH","CRITICAL"], fill_value=0).reset_index()
            risk_counts.columns = ["Risk Level", "Count"]
            fig2 = px.bar(risk_counts, x="Risk Level", y="Count",
                          color="Risk Level",
                          color_discrete_map={"LOW":"#27ae60","MEDIUM":"#f39c12",
                                              "HIGH":"#e67e22","CRITICAL":"#e74c3c"},
                          height=300)
            fig2.update_layout(margin=dict(l=0,r=0,t=10,b=0), showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Score Breakdown — Last Prediction")
        last = history[-1]
        scores = pd.DataFrame({
            "Model": ["XGBoost","Isolation Forest","Ensemble"],
            "Score": [last["xgb_score"], last["if_score"], last["ensemble_score"]],
        })
        fig3 = px.bar(scores, x="Model", y="Score",
                      color="Score", color_continuous_scale=["#27ae60","#e74c3c"],
                      range_y=[0,1], height=250, text="Score")
        fig3.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig3.update_layout(margin=dict(l=0,r=0,t=10,b=0), coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Use the sidebar to submit a transaction.")

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — History from MongoDB
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("All Predictions — MongoDB Audit Trail")
    if st.button("Refresh"):
        st.rerun()

    records = get_recent()
    if not records:
        st.info("No predictions logged yet. Make some predictions first.")
    else:
        rows = []
        for r in records:
            p = r.get("prediction", {})
            t = r.get("transaction", {})
            rows.append({
                "timestamp":   str(r.get("timestamp", ""))[:19],
                "type":        t.get("type", ""),
                "amount":      t.get("amount", 0),
                "is_fraud":    p.get("is_fraud", False),
                "risk_level":  p.get("risk_level", ""),
                "probability": f"{p.get('fraud_probability', 0):.2%}",
                "latency_ms":  f"{p.get('latency_ms', 0):.1f} ms",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
        st.caption(f"Showing {len(rows)} most recent predictions from MongoDB")
