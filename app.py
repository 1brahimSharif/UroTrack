import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime
import matplotlib.pyplot as plt

# ------------------ PAGE CONFIG (MUST BE FIRST) ------------------
st.set_page_config(page_title="UroTrack", layout="wide")

# ------------------ LOAD MODEL ------------------
model = joblib.load("model.pkl")

# ------------------ SIDEBAR ------------------
st.sidebar.title("About")

st.sidebar.info("""
UroTrack helps in early detection of UTI using symptoms and AI.

- Symptom-based prediction  
- Risk tracking  
- Health advisory system  
""")

st.sidebar.write("Developed by I.S.")

# ------------------ FILE SETUP ------------------
file_name = "patient_log.csv"

if not os.path.exists(file_name):
    pd.DataFrame(columns=["timestamp", "risk"]).to_csv(file_name, index=False)

# ------------------ ADVISORY FUNCTION ------------------
def give_advice(prob, temp, burning, urgency, pain, lumbar_pain):
    advice = ""
    alert = ""

    if prob < 0.3:
        advice += "🟢 Low risk: Stay hydrated and monitor symptoms.\n"
    elif prob < 0.7:
        advice += "🟡 Moderate risk: Monitor closely and drink fluids.\n"
    else:
        advice += "🔴 High risk: Consult a doctor.\n"

    if burning:
        advice += "- Avoid spicy food\n"
    if urgency:
        advice += "- Do not hold urine\n"
    if pain:
        advice += "- Pain detected\n"
    if lumbar_pain:
        advice += "- Back pain warning\n"
    if temp > 38:
        advice += "- Fever detected\n"

    if prob > 0.8:
        alert = "⚠️ HIGH RISK ALERT!"

    return advice, alert

# ------------------ MAIN UI ------------------
st.title("🧠 UroTrack")

st.markdown("""
### Early UTI Risk Detection System  
Monitor symptoms, track progression, and get intelligent health advice.
""")

# ------------------ INPUT FORM ------------------
with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        temp = st.slider("🌡 Temperature", 35.0, 42.0, 37.0)
        nausea = st.checkbox("Nausea")
        lumbar_pain = st.checkbox("Lower Back Pain")

    with col2:
        urgency = st.checkbox("Frequent Urination")
        pain = st.checkbox("Pain during Urination")
        burning = st.checkbox("Burning Sensation")

    submit = st.form_submit_button("🔍 Predict")

# ------------------ PREDICTION ------------------
if submit:

    input_data = pd.DataFrame([{
        "temperature": temp,
        "nausea": int(nausea),
        "lumbar_pain": int(lumbar_pain),
        "urgency": int(urgency),
        "pain": int(pain),
        "burning": int(burning)
    }])

    probability = model.predict_proba(input_data)[0][1]
    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    st.write("Prediction:", "UTI Likely" if prediction == 1 else "No UTI")

    if probability < 0.3:
        st.success(f"🟢 Low Risk: {round(probability,2)}")
    elif probability < 0.7:
        st.warning(f"🟡 Moderate Risk: {round(probability,2)}")
    else:
        st.error(f"🔴 High Risk: {round(probability,2)}")

    # ------------------ SAVE LOG ------------------
    new_entry = pd.DataFrame({
        "timestamp": [datetime.now()],
        "risk": [probability]
    })

    df_log = pd.read_csv(file_name)

    if df_log.empty:
        df_log = new_entry
    else:
        df_log = pd.concat([df_log, new_entry], ignore_index=True)

    df_log.to_csv(file_name, index=False)

    # ------------------ ADVICE ------------------
    advice, alert = give_advice(probability, temp, burning, urgency, pain, lumbar_pain)

    st.subheader("Advice")
    st.info(advice)

    if alert:
        st.error(alert)

    # ------------------ EXPLAINABLE AI ------------------
    st.subheader("Why this prediction? (Explainable AI)")

    importances = model.feature_importances_
    features = input_data.columns

    feat_imp = pd.Series(importances, index=features).sort_values(ascending=False)

    st.write(feat_imp)

    st.write("Top factor influencing prediction:", feat_imp.index[0])

    fig2, ax2 = plt.subplots()
    feat_imp.plot(kind='bar', ax=ax2)
    plt.title("Feature Importance")
    st.pyplot(fig2)

    # ------------------ GRAPH ------------------
    df_log["timestamp"] = pd.to_datetime(df_log["timestamp"])
    recent_data = df_log.tail(10)

    st.subheader("Recent Risk Trend")

    fig, ax = plt.subplots()

    ax.plot(recent_data["timestamp"], recent_data["risk"], marker='o')

    ax.set_title("UTI Risk Over Time")
    ax.set_xlabel("Time")
    ax.set_ylabel("Risk")
    ax.set_ylim(0,1)

    plt.xticks(rotation=45)
    plt.grid()

    st.pyplot(fig)

# ------------------ DISCLAIMER ------------------
st.write("⚠️ This is not a medical diagnosis.")