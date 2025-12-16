# import streamlit as st
# import pandas as pd
# import numpy as np
# import joblib
# import os

# # Load model and scaler
# model_path = "models/churn_model.pkl"
# scaler_path = "models/scaler.pkl"

# model = joblib.load(model_path)
# scaler = joblib.load(scaler_path)

# # Streamlit Title
# st.title("Customer Churn Predictor")

# # Input Fields
# gender = st.selectbox("Gender", [0, 1])  # 0=Female, 1=Male
# senior = st.selectbox("Senior Citizen", [0,1])
# partner = st.selectbox("Partner", [0,1])
# dependents = st.selectbox("Dependents", [0,1])
# tenure = st.number_input("Tenure", min_value=0)
# phone = st.selectbox("Phone Service", [0,1])
# multilines = st.selectbox("Multiple Lines", [0,1])
# internet = st.selectbox("Internet Service (0=DSL,1=Fiber,2=None)", [0,1,2])
# onlinesec = st.selectbox("Online Security", [0,1])
# onlinebackup = st.selectbox("Online Backup", [0,1])
# device = st.selectbox("Device Protection", [0,1])
# techsupport = st.selectbox("Tech Support", [0,1])
# streamtv = st.selectbox("Streaming TV", [0,1])
# streammovie = st.selectbox("Streaming Movies", [0,1])
# contract = st.selectbox("Contract (0=Month-to-month,1=One year,2=Two year)", [0,1,2])
# paperless = st.selectbox("Paperless Billing", [0,1])
# payment = st.selectbox("Payment Method (0=Bank,1=Credit,2=Electronic,3=Mail)", [0,1,2,3])
# monthly = st.number_input("Monthly Charges", min_value=0.0)
# total = st.number_input("Total Charges", min_value=0.0)

# # Predict Button
# if st.button("Predict"):
#     input_data = np.array([gender, senior, partner, dependents, tenure,
#                            phone, multilines, internet, onlinesec, onlinebackup,
#                            device, techsupport, streamtv, streammovie,
#                            contract, paperless, payment, monthly, total]).reshape(1,-1)
#     input_scaled = scaler.transform(input_data)
#     pred = model.predict(input_scaled)[0]
#     result = "Likely to Churn" if pred==1 else "Not Likely to Churn"
#     st.success(f"Prediction Result: {result}")



import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# =======================
# Load model and scaler
# =======================
model = joblib.load("models/churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# =======================
# Title
# =======================
st.title("Customer Churn Predictor")
st.caption("Predict whether a telecom customer is likely to leave the service")

# =======================
# Mapping (for model)
# =======================
gender_map = {"Female": 0, "Male": 1}
binary_map = {"No": 0, "Yes": 1}
internet_map = {"DSL": 0, "Fiber": 1, "None": 2}
contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
payment_map = {
    "Bank Transfer": 0,
    "Credit Card": 1,
    "Electronic Check": 2,
    "Mail Check": 3
}

# =======================
# Input Fields (Human-friendly)
# =======================
# =======================
# Customer Details
# =======================
st.subheader("Customer Details")
st.caption("Basic personal information of the customer")

gender = st.selectbox(
    "Gender",
    ["Female", "Male"],
    help="Gender of the customer"
)

senior = st.selectbox(
    "Senior Citizen",
    ["No", "Yes"],
    help="Select 'Yes' if the customer's age is 60 years or above"
)

partner = st.selectbox(
    "Partner Status",
    ["No", "Yes"],
    help="Whether the customer has a spouse or life partner"
)

dependents = st.selectbox(
    "Dependents",
    ["No", "Yes"],
    help="Whether the customer financially supports dependents such as children or parents"
)

tenure = st.number_input(
    "Tenure (months)",
    min_value=0,
    step=1,
    help="Total number of months the customer has been using the company's services"
)

# =======================
# Services Used
# =======================
st.subheader("Services Used")
st.caption("Telecom services currently subscribed by the customer")

phone = st.selectbox(
    "Phone Service",
    ["No", "Yes"],
    help="Whether the customer has an active phone service"
)

multilines = st.selectbox(
    "Multiple Phone Lines",
    ["No", "Yes"],
    help="Whether the customer uses more than one phone line"
)

internet = st.selectbox(
    "Internet Service Type",
    ["DSL", "Fiber", "None"],
    help="Type of internet service used by the customer"
)

onlinesec = st.selectbox(
    "Online Security Service",
    ["No", "Yes"],
    help="Whether online security is enabled for the internet service"
)

onlinebackup = st.selectbox(
    "Online Backup Service",
    ["No", "Yes"],
    help="Whether the customer uses online backup services"
)

device = st.selectbox(
    "Device Protection Service",
    ["No", "Yes"],
    help="Whether the customer's device is covered under protection services"
)

techsupport = st.selectbox(
    "Technical Support",
    ["No", "Yes"],
    help="Whether the customer receives technical support services"
)

streamtv = st.selectbox(
    "Streaming TV Service",
    ["No", "Yes"],
    help="Whether the customer subscribes to TV streaming services"
)

streammovie = st.selectbox(
    "Streaming Movie Service",
    ["No", "Yes"],
    help="Whether the customer subscribes to movie streaming services"
)

# =======================
# Billing Information
# =======================
st.subheader("Billing Information")
st.caption("Contract and payment-related details of the customer")

contract = st.selectbox(
    "Contract Type",
    ["Month-to-month", "One year", "Two year"],
    help="Duration of the service contract"
)

paperless = st.selectbox(
    "Paperless Billing",
    ["No", "Yes"],
    help="Whether bills are delivered electronically instead of paper format"
)

payment = st.selectbox(
    "Payment Method",
    ["Bank Transfer", "Credit Card", "Electronic Check", "Mail Check"],
    help="Preferred method used by the customer to pay the bills"
)

monthly = st.number_input(
    "Monthly Charges (USD)",
    min_value=0.0,
    format="%.2f",
    help="Amount charged to the customer every month for all subscribed services"
)

total = st.number_input(
    "Total Charges (USD)",
    min_value=0.0,
    format="%.2f",
    help="Total amount paid by the customer since the beginning of the subscription"
)


# =======================
# Prediction
# =======================
if st.button("Predict Churn"):

    input_data = np.array([
        gender_map[gender],
        binary_map[senior],
        binary_map[partner],
        binary_map[dependents],
        tenure,
        binary_map[phone],
        binary_map[multilines],
        internet_map[internet],
        binary_map[onlinesec],
        binary_map[onlinebackup],
        binary_map[device],
        binary_map[techsupport],
        binary_map[streamtv],
        binary_map[streammovie],
        contract_map[contract],
        binary_map[paperless],
        payment_map[payment],
        monthly,
        total
    ]).reshape(1, -1)

    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("⚠️ Prediction: Customer is likely to churn")
    else:
        st.success("✅ Prediction: Customer is not likely to churn")


