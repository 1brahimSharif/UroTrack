import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
from datetime import datetime

# --- 1. PAGE CONFIG & CUSTOM NEON CSS ---
st.set_page_config(page_title="UroTrack Dashboard", page_icon="🩺", layout="wide")

st.markdown("""
    <style>
    /* Dark Theme Background */
    .stApp {
        background-color: #0E1117;
        color: #E0E0E0;
    }
    
    /* Neon Sidebar */
    [data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 2px solid #BB86FC;
    }

    /* Custom Cards with Animation */
    .metric-card {
        background: #1F2937;
        padding: 20px;
        border-radius: 15px;
        border-left: 5px solid #BB86FC;
        box-shadow: 0 4px 15px rgba(187, 134, 252, 0.2);
        transition: transform 0.3s ease;
        animation: fadeIn 0.8s ease-in;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 6px 20px rgba(187, 134, 252, 0.4);
    }

    /* Keyframe Animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    /* Titles */
    h1, h2, h3 {
        color: #BB86FC !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Button Styling */
    .stButton>button {
        background: linear-gradient(45deg, #BB86FC, #6200EE);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 24px;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        box-shadow: 0 0 15px #BB86FC;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. LOGIC & DATA LOADING ---
# CHANGED: Now uses patient_log2.csv so it won't mess with your old data!
LOG_FILE = "patient_log2.csv"

@st.cache_resource
def load_models():
    s_model = joblib.load("symptom_model.pkl")
    l_model = joblib.load("lab_model.pkl")
    return s_model, l_model

try:
    symp_model, lab_model = load_models()
except Exception as e:
    st.error("⚠️ Model files not found! Make sure you ran the final Jupyter Notebook cell to save `symptom_model.pkl` and `lab_model.pkl`.")
    st.stop()

# Auto-create the log file if it doesn't exist
if not os.path.exists(LOG_FILE):
    pd.DataFrame(columns=["timestamp", "risk_prob", "source"]).to_csv(LOG_FILE, index=False)

# --- 3. SIDEBAR: PROGRESSION TRACKER ---
with st.sidebar:
    st.title("🛡️ UroTrack Pro")
    st.markdown("---")
    st.subheader("📈 Risk Progression")
    
    log_df = pd.read_csv(LOG_FILE)
    if not log_df.empty:
        log_df['timestamp'] = pd.to_datetime(log_df['timestamp'])
        
        # Plotly Line Chart for Tracking
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=log_df['timestamp'], y=log_df['risk_prob'],
            mode='lines+markers',
            line=dict(color='#BB86FC', width=3),
            marker=dict(size=8, color='#03DAC6')
        ))
        fig_trend.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color="white"), height=250, margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(range=[0, 1])
        )
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.info("No data logged yet. Run an analysis to start tracking!")
    
    if st.button("🗑️ Reset History"):
        pd.DataFrame(columns=["timestamp", "risk_prob", "source"]).to_csv(LOG_FILE, index=False)
        st.rerun()

# --- 4. MAIN DASHBOARD ---
st.title("Clinical Risk Dashboard")

# Top row metrics
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown('<div class="metric-card"><h3>Systolic State</h3><p>Monitoring Active</p></div>', unsafe_allow_html=True)
with m2:
    st.markdown('<div class="metric-card"><h3>AI Engine</h3><p>Random Forest Hybrid</p></div>', unsafe_allow_html=True)
with m3:
    st.markdown('<div class="metric-card"><h3>Last Sync</h3><p>'+datetime.now().strftime("%H:%M:%S")+'</p></div>', unsafe_allow_html=True)

st.markdown("---")

# Input Layout
left_col, right_col = st.columns([1, 1.2])

with left_col:
    st.subheader("📋 Patient Inputs")
    with st.expander("🌡️ Basic Symptoms (Primary)", expanded=True):
        temp = st.slider("Body Temperature (°C)", 35.0, 41.0, 37.0, step=0.1)
        nausea = 1 if st.checkbox("Nausea") else 0
        lumbar = 1 if st.checkbox("Lumbar Pain") else 0
        urgency = 1 if st.checkbox("Urinary Urgency") else 0
        pain = 1 if st.checkbox("Micturition Pain") else 0
        burning = 1 if st.checkbox("Burning Sensation") else 0
    
    st.markdown("### 🧬 Advanced Diagnostic")
    use_lab = st.toggle("Enable Lab Result Hybrid Analysis")
    
    if use_lab:
        st.info("Laboratory Mode Active: Objective data will be weighted heavily.")
        l1, l2 = st.columns(2)
        with l1:
            age = st.number_input("Age", 1, 100, 25)
            ph = st.slider("Urine pH", 4.0, 9.0, 6.0, step=0.5)
            sg = st.number_input("Specific Gravity", 1.000, 1.040, 1.015, format="%.3f")
        with l2:
            glucose = st.selectbox("Glucose", [0,1,2,3,4], format_func=lambda x: ['Negative', 'Trace', '1+', '2+', '3+'][x])
            protein = st.selectbox("Protein", [0,1,2,3,4], format_func=lambda x: ['Negative', 'Trace', '1+', '2+', '3+'][x])
            bacteria = st.selectbox("Bacteria Level", [0,1,2,3,4,5], format_func=lambda x: ['None', 'Rare', 'Occasional', 'Few', 'Moderate', 'Loaded'][x])

# --- 5. PREDICTION & VISUALIZATION ---
if st.button("⚡ EXECUTE AI ANALYSIS", use_container_width=True):
    
    # Predict based on Symptoms
    s_in = pd.DataFrame([[temp, nausea, lumbar, urgency, pain, burning]], 
                        columns=['temperature', 'nausea', 'lumbar_pain', 'urgency', 'pain', 'burning'])
    s_prob = symp_model.predict_proba(s_in)[0][1]
    
    final_prob = s_prob
    source = "Symptoms Only"

    # Blend with Lab Data if toggled
    if use_lab:
        l_in = pd.DataFrame([[age, ph, sg, glucose, protein, bacteria]], 
                            columns=['Age', 'pH', 'Specific Gravity', 'Glucose', 'Protein', 'Bacteria'])
        l_prob = lab_model.predict_proba(l_in)[0][1]
        
        # 40% Symptoms, 60% Lab Data
        final_prob = (s_prob * 0.4) + (l_prob * 0.6)
        source = "Hybrid (Symptoms + Labs)"

    # Save to Log File
    new_log = pd.DataFrame({"timestamp": [datetime.now()], "risk_prob": [final_prob], "source": [source]})
    new_log.to_csv(LOG_FILE, mode='a', header=False, index=False)

    # Display Results in the Right Column
    with right_col:
        st.subheader("🎯 Result Analysis")
        st.caption(f"Analysis Source: **{source}**")
        
        # Neon Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = final_prob * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "UTI RISK PERCENTAGE", 'font': {'color': "#BB86FC"}},
            gauge = {
                'axis': {'range': [None, 100], 'tickcolor': "white"},
                'bar': {'color': "#BB86FC"},
                'bgcolor': "#161B22",
                'steps': [
                    {'range': [0, 40], 'color': "rgba(0, 255, 0, 0.1)"},
                    {'range': [40, 80], 'color': "rgba(255, 165, 0, 0.1)"},
                    {'range': [80, 100], 'color': "rgba(255, 0, 0, 0.2)"}
                ],
                'threshold': {
                    'line': {'color': "cyan", 'width': 4},
                    'thickness': 0.75,
                    'value': final_prob * 100
                }
            }
        ))
        fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "white"}, height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Explainable AI (XAI) Bar Chart
        st.markdown("#### 🧠 Explainable AI (Symptom Impact)")
        importances = symp_model.feature_importances_
        active_vals = s_in.iloc[0].values
        impact = importances * active_vals
        
        feat_names = ['Temp', 'Nausea', 'Back Pain', 'Urgency', 'Pain', 'Burning']
        impact_df = pd.DataFrame({'Feature': feat_names, 'Impact': impact}).sort_values('Impact')
        
        # Only show features that actually have an impact
        impact_df = impact_df[impact_df['Impact'] > 0]
        
        if not impact_df.empty:
            fig_xai = go.Figure(go.Bar(
                x=impact_df['Impact'], y=impact_df['Feature'],
                orientation='h', marker_color='#03DAC6'
            ))
            fig_xai.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                font={'color': "white"}, height=250, margin=dict(l=10, r=10, t=10, b=10),
                xaxis_title="Relative Impact on Risk Score"
            )
            st.plotly_chart(fig_xai, use_container_width=True)
        else:
            st.info("No significant symptoms selected to explain.")

st.divider()
st.caption("UroTrack v2.0 | Precision Medical AI | Created for Clinical Decision Support")