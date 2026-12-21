import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import datetime
import json

# --- 1. PAGE CONFIG & GLASSMORPHISM CSS ---
st.set_page_config(page_title="UroTrack v3.0 | Clinical Suite", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
    <style>
    /* Dark Theme & Glassmorphism */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1e2f 100%);
        color: #e2e8f0;
    }
    
    /* Glowing Bento Box Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 32px 0 rgba(187, 134, 252, 0.3);
        border: 1px solid rgba(187, 134, 252, 0.5);
    }
    
    h1, h2, h3 { color: #BB86FC !important; font-family: 'Inter', sans-serif; }
    
    /* Gradient Buttons */
    .stButton>button {
        background: linear-gradient(90deg, #BB86FC 0%, #6200EE 100%);
        color: white; border: none; border-radius: 8px; font-weight: bold; width: 100%;
    }
    .stButton>button:hover { box-shadow: 0 0 15px #BB86FC; border-color: #BB86FC;}
    </style>
""", unsafe_allow_html=True)

# --- 2. DATABASE & MODEL LOADING ---
DB_NAME = "urotrack_v3.db"

@st.cache_resource
def load_ai_brains():
    try:
        s_model = joblib.load("symptom_model_v3.pkl")
        l_model = joblib.load("lab_model_v3.pkl")
        scaler = joblib.load("scaler_v3.pkl")
        return s_model, l_model, scaler
    except:
        return None, None, None

symp_model, lab_model, scaler = load_ai_brains()

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

# --- 3. SESSION STATE FOR LOGIN ---
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_id = None
    st.session_state.username = ""
    st.session_state.role = ""

# --- 4. LOGIN PAGE ---
def login_page():
    st.markdown("<div align='center'><h1>🩺 UroTrack Clinical Suite</h1><p>Secure Medical Portal</p></div>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("System Login")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        
        if st.button("Authenticate"):
            conn = get_db_connection()
            user = conn.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password)).fetchone()
            conn.close()
            
            if user:
                st.session_state.logged_in = True
                st.session_state.user_id = user['id']
                st.session_state.username = user['username']
                st.session_state.role = user['role']
                st.rerun()
            else:
                st.error("Invalid credentials. Use 'dr_ibrahim' / 'admin123' OR 'patient_john' / 'pass123'")
        st.markdown('</div>', unsafe_allow_html=True)

# --- 5. PATIENT DASHBOARD ---
def patient_dashboard():
    st.sidebar.markdown(f"## 👤 Patient Profile\n**{st.session_state.username.upper()}**")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False; st.rerun()

    st.title("My Health Tracker")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown('<div class="glass-card"><h3>📝 Daily Symptom Log</h3>', unsafe_allow_html=True)
        temp = st.slider("Temperature (°C)", 35.0, 41.0, 37.0)
        nausea = 1 if st.checkbox("Nausea") else 0
        lumbar = 1 if st.checkbox("Lumbar Pain") else 0
        urgency = 1 if st.checkbox("Urinary Urgency") else 0
        pain = 1 if st.checkbox("Pain during Urination") else 0
        burning = 1 if st.checkbox("Burning Sensation") else 0
        
        if st.button("Submit Daily Log"):
            if symp_model:
                features = pd.DataFrame([[temp, nausea, lumbar, urgency, pain, burning]], 
                                        columns=['temperature', 'nausea', 'lumbar_pain', 'urgency', 'pain', 'burning'])
                risk_prob = symp_model.predict_proba(features)[0][1]
                
                # Save to DB
                conn = get_db_connection()
                conn.execute("INSERT INTO logs (patient_id, source, risk_score, data_json) VALUES (?, ?, ?, ?)",
                             (st.session_state.user_id, "Symptom Log", risk_prob, features.to_json()))
                conn.commit()
                conn.close()
                st.success(f"Log saved! Estimated Risk: {risk_prob*100:.1f}%")
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        
    with col2:
        st.markdown('<div class="glass-card"><h3>📈 My Trend</h3>', unsafe_allow_html=True)
        conn = get_db_connection()
        logs = pd.read_sql_query("SELECT timestamp, risk_score FROM logs WHERE patient_id = ? ORDER BY timestamp", conn, params=(st.session_state.user_id,))
        conn.close()
        
        if not logs.empty:
            fig = go.Figure(go.Scatter(x=logs['timestamp'], y=logs['risk_score'], mode='lines+markers', line=dict(color='#03DAC6', width=3)))
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "white"}, height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No logs found. Start logging today!")
        st.markdown('</div>', unsafe_allow_html=True)

# --- 6. DOCTOR DASHBOARD (CLINICAL ANALYTICS) ---
def doctor_dashboard():
    st.sidebar.markdown(f"## 👨‍⚕️ Dr. Desk\n**{st.session_state.username.upper()}**")
    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False; st.rerun()

    st.title("Clinical Patient Hub")
    
    conn = get_db_connection()
    patients = pd.read_sql_query("SELECT id, username FROM users WHERE role='patient' AND doctor_id=?", conn, params=(st.session_state.user_id,))
    
    if patients.empty:
        st.warning("No patients assigned to you yet.")
        return

    selected_patient = st.selectbox("Select Patient to Review", patients['username'].tolist())
    p_id = patients[patients['username'] == selected_patient]['id'].values[0]
    
    logs = pd.read_sql_query("SELECT * FROM logs WHERE patient_id = ? ORDER BY timestamp", conn, params=(p_id,))
    conn.close()

    if logs.empty:
        st.info("Patient has not logged any data yet.")
        return

    # -- SLIDING WINDOW & VELOCITY LOGIC --
    logs['risk_score'] = logs['risk_score'].astype(float)
    logs['moving_avg'] = logs['risk_score'].rolling(window=3, min_periods=1).mean()
    
    current_risk = logs['risk_score'].iloc[-1]
    
    # Calculate Velocity (Slope over last 2 entries)
    velocity = 0
    if len(logs) >= 2:
        velocity = logs['moving_avg'].iloc[-1] - logs['moving_avg'].iloc[-2]

    # Metrics Row
    m1, m2, m3 = st.columns(3)
    m1.markdown(f'<div class="glass-card"><h3>Current AI Risk</h3><h2>{current_risk*100:.1f}%</h2></div>', unsafe_allow_html=True)
    m2.markdown(f'<div class="glass-card"><h3>Stabilized Trend (Avg)</h3><h2>{logs["moving_avg"].iloc[-1]*100:.1f}%</h2></div>', unsafe_allow_html=True)
    
    velocity_color = "#ff4b4b" if velocity > 0.05 else "#00e676"
    m3.markdown(f'<div class="glass-card"><h3>Infection Velocity</h3><h2 style="color:{velocity_color}">{"+" if velocity>0 else ""}{velocity*100:.1f}%</h2></div>', unsafe_allow_html=True)

    if velocity > 0.15:
        st.error("🚨 CLINICAL ALERT: Rapid progression detected in patient's risk profile over the last 48 hours.")

    # Visualization
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=logs['timestamp'], y=logs['risk_score'], mode='markers', name='Raw Score', marker=dict(size=8, color='rgba(187, 134, 252, 0.4)')))
    fig_trend.add_trace(go.Scatter(x=logs['timestamp'], y=logs['moving_avg'], mode='lines', name='3-Pt Moving Avg', line=dict(color='#03DAC6', width=4)))
    fig_trend.update_layout(title="Progression Curve", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font={'color': "white"}, height=350)
    
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.plotly_chart(fig_trend, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- 7. MAIN ROUTING ---
if not st.session_state.logged_in:
    login_page()
else:
    if symp_model is None or lab_model is None:
        st.error("⚠️ AI Models not found! Ensure 'symptom_model_v3.pkl', 'lab_model_v3.pkl', and 'scaler_v3.pkl' are in the folder.")
    elif st.session_state.role == 'doctor':
        doctor_dashboard()
    else:
        patient_dashboard()