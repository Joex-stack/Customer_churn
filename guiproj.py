import streamlit as st
import joblib
import pandas as pd

# Load pipeline
para = joblib.load("svm_best_threshold.joblib")
pipeline = joblib.load("svm_churn_pipeline.joblib")

# App title
st.title("📊 Customer Churn Prediction")

st.write("Fill out the customer details below to predict churn.")

# Categorical inputs
gender = st.selectbox("Gender", ["Male", "Female"])
seniorcitizen = st.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
phoneservice = st.selectbox("Phone Service", ["Yes", "No"])
multiplelines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internetservice = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
onlinesecurity = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
onlinebackup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
deviceprotection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
techsupport = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
streamingtv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
streamingmovies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperlessbilling = st.selectbox("Paperless Billing", ["Yes", "No"])
paymentmethod = st.selectbox("Payment Method", [
    "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
])

# Numerical inputs
tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
monthlycharges = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=70.0)
totalcharges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=840.0)

# Predict button
if st.button("Predict Churn"):
    input_df = pd.DataFrame([{
        'gender': gender,
        'seniorcitizen': seniorcitizen,
        'partner': partner,
        'dependents': dependents,
        'phoneservice': phoneservice,
        'multiplelines': multiplelines,
        'internetservice': internetservice,
        'onlinesecurity': onlinesecurity,
        'onlinebackup': onlinebackup,
        'deviceprotection': deviceprotection,
        'techsupport': techsupport,
        'streamingtv': streamingtv,
        'streamingmovies': streamingmovies,
        'contract': contract,
        'paperlessbilling': paperlessbilling,
        'paymentmethod': paymentmethod,
        'tenure': tenure,
        'monthlycharges': monthlycharges,
        'totalcharges': totalcharges
    }])

    prediction = pipeline.predict_proba(input_df)[:, 1]
    prediction = (1 if prediction >= 0.3 else 0)

    if prediction == 1:
        st.error("⚠ This customer is **likely to churn**.")
    else:
        st.success("✅ This customer is **likely to stay**.")

