import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Load model and scaler
model_path = "models/churn_model.pkl"
scaler_path = "models/scaler.pkl"

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# Streamlit Title
st.title("Customer Churn Predictor")

# Input Fields
gender = st.selectbox("Gender", [0, 1])  # 0=Female, 1=Male
senior = st.selectbox("Senior Citizen", [0,1])
partner = st.selectbox("Partner", [0,1])
dependents = st.selectbox("Dependents", [0,1])
tenure = st.number_input("Tenure", min_value=0)
phone = st.selectbox("Phone Service", [0,1])
multilines = st.selectbox("Multiple Lines", [0,1])
internet = st.selectbox("Internet Service (0=DSL,1=Fiber,2=None)", [0,1,2])
onlinesec = st.selectbox("Online Security", [0,1])
onlinebackup = st.selectbox("Online Backup", [0,1])
device = st.selectbox("Device Protection", [0,1])
techsupport = st.selectbox("Tech Support", [0,1])
streamtv = st.selectbox("Streaming TV", [0,1])
streammovie = st.selectbox("Streaming Movies", [0,1])
contract = st.selectbox("Contract (0=Month-to-month,1=One year,2=Two year)", [0,1,2])
paperless = st.selectbox("Paperless Billing", [0,1])
payment = st.selectbox("Payment Method (0=Bank,1=Credit,2=Electronic,3=Mail)", [0,1,2,3])
monthly = st.number_input("Monthly Charges", min_value=0.0)
total = st.number_input("Total Charges", min_value=0.0)

# Predict Button
if st.button("Predict"):
    input_data = np.array([gender, senior, partner, dependents, tenure,
                           phone, multilines, internet, onlinesec, onlinebackup,
                           device, techsupport, streamtv, streammovie,
                           contract, paperless, payment, monthly, total]).reshape(1,-1)
    input_scaled = scaler.transform(input_data)
    pred = model.predict(input_scaled)[0]
    result = "Likely to Churn" if pred==1 else "Not Likely to Churn"
    st.success(f"Prediction Result: {result}")
