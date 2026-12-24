import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="FraudShield Pro — AI Fraud Detector",
    page_icon="🛡️",
    layout="wide",
)

# --- Sleek Glassmorphism Dark CSS ---
st.markdown("""
<style>
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 45%, #4c1d95 100%);
    border: 1px solid rgba(167, 139, 250, 0.25);
    padding: 26px 32px;
    border-radius: 16px;
    margin-bottom: 22px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-badge {
    display: inline-block;
    background: rgba(139, 92, 246, 0.2);
    color: #c4b5fd;
    border: 1px solid rgba(196, 181, 253, 0.35);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.4px;
    margin-bottom: 10px;
}
.hero-banner h1 {
    color: #f8fafc;
    margin: 0;
    font-size: 2.1rem;
    font-weight: 700;
}
.hero-banner p {
    color: #cbd5e1;
    margin: 6px 0 0 0;
    font-size: 0.98rem;
}
.glass-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 20px 22px;
    margin-top: 12px;
    margin-bottom: 14px;
}
.risk-pill-high {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(239, 68, 68, 0.5);
    color: #fca5a5;
    padding: 14px 18px;
    border-radius: 12px;
    font-size: 1.05rem;
    font-weight: 600;
}
.risk-pill-low {
    background: rgba(16, 185, 129, 0.15);
    border: 1px solid rgba(16, 185, 129, 0.5);
    color: #6ee7b7;
    padding: 14px 18px;
    border-radius: 12px;
    font-size: 1.05rem;
    font-weight: 600;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #e11d48 0%, #be123c 100%);
    border: none;
    color: white;
    font-weight: 600;
    border-radius: 10px;
    padding: 0.65rem 1rem;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div.stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 20px rgba(225, 29, 72, 0.35);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load("fraud_model.joblib")

@st.cache_data
def load_data():
    df = pd.read_csv("credit_card_fraud.csv")
    if "transaction_id" in df.columns:
        df = df.drop(columns=["transaction_id"])
    return df

model = load_model()
df = load_data()

FEATURE_COLS = [
    "amount", "transaction_hour", "merchant_category",
    "foreign_transaction", "location_mismatch",
    "device_trust_score", "velocity_last_24h", "cardholder_age"
]

# --- Sidebar ---
st.sidebar.markdown("## 🛡️ FraudShield Pro")
st.sidebar.caption("Real-time Decision Tree Fraud Analytics")
page = st.sidebar.radio(
    "Navigate",
    ["⚡ Live Detector", "📊 Data Insights", "🧠 Model Performance", "📁 Batch Scoring"],
)
st.sidebar.divider()
threshold = st.sidebar.slider(
    "🎯 Alert threshold",
    min_value=0.05, max_value=0.95, value=0.40, step=0.01,
    help="Transactions with fraud probability >= threshold are flagged as Fraud."
)
st.sidebar.divider()
with st.sidebar.expander("📂 Dataset Summary"):
    st.markdown(f"""
    - **Source:** `credit_card_fraud.csv`
    - **Transactions:** {len(df):,}
    - **Fraud Cases:** {int(df['is_fraud'].sum()):,} ({df['is_fraud'].mean()*100:.2f}%)
    - **Model:** Tuned Decision Tree (`entropy`, `max_depth=9`)
    """)

# --- Session State Defaults ---
defaults = {
    "amount": 45.00, "hour": 13, "category": "Clothing", "age": 34,
    "foreign": "No", "mismatch": "No", "trust": 85, "velocity": 1,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

def set_inputs(row_dict):
    for k, v in row_dict.items():
        st.session_state[k] = v

def make_risk_gauge(prob, thresh):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 36, "color": "#f8fafc"}},
        title={"text": "Fraud Risk Score", "font": {"size": 15, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#64748b"},
            "bar": {"color": "#e11d48" if prob >= thresh else "#10b981"},
            "bgcolor": "#0f172a",
            "borderwidth": 1,
            "bordercolor": "#334155",
            "steps": [
                {"range": [0, thresh * 100], "color": "rgba(16, 185, 129, 0.18)"},
                {"range": [thresh * 100, 100], "color": "rgba(239, 68, 68, 0.22)"},
            ],
            "threshold": {
                "line": {"color": "#facc15", "width": 3},
                "thickness": 0.8,
                "value": thresh * 100,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
        height=240,
        margin=dict(l=20, r=20, t=40, b=10),
    )
    return fig

def explain_risk_factors(row):
    notes = []
    if row["foreign_transaction"] == 1:
        notes.append("🌐 **Foreign transaction** (fraud rate jumps from 0.76% → 8.38%)")
    if row["location_mismatch"] == 1:
        notes.append("📍 **Location mismatch** detected (fraud rate 0.86% → 8.40%)")
    if row["device_trust_score"] < 50:
        notes.append(f"🛡️ **Low device trust score** ({row['device_trust_score']}/100)")
    if row["velocity_last_24h"] >= 4:
        notes.append(f"⚡ **High 24h velocity** ({row['velocity_last_24h']} txns in 24h)")
    if row["transaction_hour"] <= 5 or row["transaction_hour"] >= 23:
        notes.append(f"🌙 **Unusual hour** ({row['transaction_hour']:02d}:00)")
    if row["amount"] >= 400:
        notes.append(f"💰 **Elevated amount** (${row['amount']:,.2f})")
    if not notes:
        notes.append("✅ All key transaction indicators look within normal baseline ranges.")
    return notes

# --- PAGE 1: Live Detector ---
if page == "⚡ Live Detector":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-badge">● LIVE SCORING ENGINE • DECISION TREE</div>
        <h1>🛡️ FraudShield — Fraud Detector</h1>
        <p>Score any card transaction in real time, inspect the risk gauge, and review exact risk signals.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### ⚡ Quick Fill Scenarios")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        if st.button("🛒 Normal", use_container_width=True):
            set_inputs({"amount": 45.0, "hour": 13, "category": "Clothing", "age": 34,
                        "foreign": "No", "mismatch": "No", "trust": 85, "velocity": 1})
            st.rerun()
    with q2:
        if st.button("🧐 Unusual", use_container_width=True):
            set_inputs({"amount": 380.0, "hour": 2, "category": "Electronics", "age": 29,
                        "foreign": "Yes", "mismatch": "No", "trust": 52, "velocity": 4})
            st.rerun()
    with q3:
        if st.button("🚨 Real Fraud Row", use_container_width=True):
            s = df[df["is_fraud"] == 1].sample(1).iloc[0]
            set_inputs({"amount": float(s["amount"]), "hour": int(s["transaction_hour"]),
                        "category": str(s["merchant_category"]), "age": int(s["cardholder_age"]),
                        "foreign": "Yes" if s["foreign_transaction"] == 1 else "No",
                        "mismatch": "Yes" if s["location_mismatch"] == 1 else "No",
                        "trust": int(s["device_trust_score"]), "velocity": int(s["velocity_last_24h"])})
            st.rerun()
    with q4:
        if st.button("🎲 Random Row", use_container_width=True):
            s = df.sample(1).iloc[0]
            set_inputs({"amount": float(s["amount"]), "hour": int(s["transaction_hour"]),
                        "category": str(s["merchant_category"]), "age": int(s["cardholder_age"]),
                        "foreign": "Yes" if s["foreign_transaction"] == 1 else "No",
                        "mismatch": "Yes" if s["location_mismatch"] == 1 else "No",
                        "trust": int(s["device_trust_score"]), "velocity": int(s["velocity_last_24h"])})
            st.rerun()

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 📝 Transaction Parameters")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        amount = st.number_input("💰 Amount ($)", min_value=0.0, max_value=10000.0, step=1.0, key="amount")
        foreign = st.selectbox("🌐 Foreign transaction", ["No", "Yes"], key="foreign")
    with c2:
        hour = st.number_input("🕐 Hour of day (0–23)", min_value=0, max_value=23, step=1, key="hour")
        mismatch = st.selectbox("📍 Location mismatch", ["No", "Yes"], key="mismatch")
    with c3:
        category = st.selectbox("🏪 Merchant category", sorted(df["merchant_category"].unique()), key="category")
        trust = st.number_input("🛡️ Device trust score (0–100)", min_value=0, max_value=100, step=1, key="trust")
    with c4:
        age = st.number_input("👤 Cardholder age", min_value=18, max_value=100, step=1, key="age")
        velocity = st.number_input("⚡ Transactions in last 24h", min_value=0, max_value=50, step=1, key="velocity")

    predict_clicked = st.button("🔍 Analyze & Predict Transaction", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if predict_clicked:
        row = {
            "amount": amount,
            "transaction_hour": hour,
            "merchant_category": category,
            "foreign_transaction": 1 if foreign == "Yes" else 0,
            "location_mismatch": 1 if mismatch == "Yes" else 0,
            "device_trust_score": trust,
            "velocity_last_24h": velocity,
            "cardholder_age": age,
        }
        proba = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
        is_fraud = proba >= threshold

        res_left, res_right = st.columns([1.1, 1.3])
        with res_left:
            st.plotly_chart(make_risk_gauge(proba, threshold), use_container_width=True)
        with res_right:
            st.markdown("<br>", unsafe_allow_html=True)
            if is_fraud:
                st.markdown(
                    f'<div class="risk-pill-high">🚨 FRAUD ALERT — Flagged for Review<br>'
                    f'<span style="font-size:0.9rem;font-weight:400;">Probability: {proba*100:.2f}% | Active Threshold: {threshold*100:.0f}%</span></div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="risk-pill-low">✅ LEGITIMATE — Approved<br>'
                    f'<span style="font-size:0.9rem;font-weight:400;">Probability: {proba*100:.2f}% | Active Threshold: {threshold*100:.0f}%</span></div>',
                    unsafe_allow_html=True
                )
            st.markdown("##### Key Risk Signals")
            for note in explain_risk_factors(row):
                st.markdown(f"- {note}")
    else:
        st.info("👆 Enter transaction details or pick a Quick Fill scenario, then click **Analyze & Predict Transaction**.")

# --- PAGE 2: Data Insights ---
elif page == "📊 Data Insights":
    st.title("📊 Data Insights")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Transactions", f"{len(df):,}")
    m2.metric("Fraud Cases", f"{int(df['is_fraud'].sum()):,}")
    m3.metric("Fraud Rate", f"{df['is_fraud'].mean()*100:.2f}%")
    m4.metric("Avg Amount", f"${df['amount'].mean():.2f}")

    c1, c2 = st.columns(2)
    with c1:
        cat_df = df.groupby("merchant_category")["is_fraud"].mean().reset_index()
        cat_df["fraud_rate_%"] = cat_df["is_fraud"] * 100
        fig_cat = px.bar(cat_df.sort_values("fraud_rate_%", ascending=False),
                         x="merchant_category", y="fraud_rate_%",
                         title="Fraud Rate (%) by Merchant Category",
                         color="fraud_rate_%", color_continuous_scale="Magma")
        fig_cat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cat, use_container_width=True)
    with c2:
        hr_df = df.groupby("transaction_hour")["is_fraud"].mean().reset_index()
        hr_df["fraud_rate_%"] = hr_df["is_fraud"] * 100
        fig_hr = px.line(hr_df, x="transaction_hour", y="fraud_rate_%", markers=True,
                         title="Fraud Rate (%) by Hour of Day")
        fig_hr.update_traces(line_color="#a78bfa")
        fig_hr.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hr, use_container_width=True)

    b1, b2 = st.columns(2)
    with b1:
        f_df = df.groupby("foreign_transaction")["is_fraud"].mean().reset_index()
        f_df["label"] = f_df["foreign_transaction"].map({0: "Domestic", 1: "Foreign"})
        f_df["fraud_rate_%"] = f_df["is_fraud"] * 100
        fig_f = px.bar(f_df, x="label", y="fraud_rate_%", title="Domestic vs Foreign Fraud Rate (%)",
                       color="label", color_discrete_sequence=["#10b981", "#e11d48"])
        fig_f.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig_f, use_container_width=True)
    with b2:
        l_df = df.groupby("location_mismatch")["is_fraud"].mean().reset_index()
        l_df["label"] = l_df["location_mismatch"].map({0: "Matched", 1: "Mismatch"})
        l_df["fraud_rate_%"] = l_df["is_fraud"] * 100
        fig_l = px.bar(l_df, x="label", y="fraud_rate_%", title="Location Match vs Mismatch Fraud Rate (%)",
                       color="label", color_discrete_sequence=["#38bdf8", "#f97316"])
        fig_l.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig_l, use_container_width=True)

# --- PAGE 3: Model Performance ---
elif page == "🧠 Model Performance":
    st.title("🧠 Model Performance — Decision Tree")
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= threshold).astype(int)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{accuracy_score(y_test, preds):.4f}")
    k2.metric("Precision", f"{precision_score(y_test, preds, zero_division=0):.4f}")
    k3.metric("Recall", f"{recall_score(y_test, preds, zero_division=0):.4f}")
    k4.metric("F1 Score", f"{f1_score(y_test, preds, zero_division=0):.4f}")
    k5.metric("ROC-AUC", f"{roc_auc_score(y_test, proba):.4f}")

    p1, p2 = st.columns(2)
    with p1:
        cm = confusion_matrix(y_test, preds)
        fig_cm = px.imshow(cm, text_auto=True, x=["Pred Legit", "Pred Fraud"],
                           y=["Actual Legit", "Actual Fraud"], color_continuous_scale="Blues",
                           title=f"Confusion Matrix (Threshold = {threshold:.2f})")
        fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cm, use_container_width=True)
    with p2:
        fpr, tpr, _ = roc_curve(y_test, proba)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC={roc_auc_score(y_test, proba):.3f})", line=dict(color="#a78bfa", width=3)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="#64748b")))
        fig_roc.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_roc, use_container_width=True)

    st.subheader("Top Feature Importances")
    feat_names = model.named_steps["preprocessor"].get_feature_names_out()
    imp_df = pd.DataFrame({
        "Feature": [f.replace("num__", "").replace("cat__", "") for f in feat_names],
        "Importance": model.named_steps["model"].feature_importances_,
    }).sort_values("Importance", ascending=True).tail(10)
    fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale="Purp")
    fig_imp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    st.plotly_chart(fig_imp, use_container_width=True)

# --- PAGE 4: Batch Scoring ---
else:
    st.title("📁 Batch Transaction Scoring")
    sample_csv = df[FEATURE_COLS].head(20).to_csv(index=False)
    st.download_button("⬇️ Download sample CSV template", sample_csv, "sample_transactions.csv", "text/csv")

    uploaded = st.file_uploader("Upload CSV for bulk fraud scoring", type=["csv"])
    if uploaded:
        batch_df = pd.read_csv(uploaded)
        missing = [c for c in FEATURE_COLS if c not in batch_df.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            probs = model.predict_proba(batch_df[FEATURE_COLS])[:, 1]
            batch_df["fraud_probability"] = np.round(probs, 4)
            batch_df["predicted_fraud"] = (probs >= threshold).astype(int)

            m1, m2, m3 = st.columns(3)
            m1.metric("Rows Scored", f"{len(batch_df):,}")
            m2.metric("Flagged Fraud", f"{int(batch_df['predicted_fraud'].sum()):,}")
            m3.metric("Alert Rate", f"{batch_df['predicted_fraud'].mean()*100:.2f}%")

            only_fraud = st.checkbox("Show flagged fraud rows only")
            view_df = batch_df[batch_df["predicted_fraud"] == 1] if only_fraud else batch_df
            st.dataframe(view_df.head(100), use_container_width=True)
            st.download_button("⬇️ Download Scored CSV", batch_df.to_csv(index=False), "scored_transactions.csv", "text/csv")