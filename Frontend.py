import streamlit as st
import pandas as pd
import joblib

# Load trained model and scaler

model = joblib.load("kmeans_model.pkl")   # Your KMeans model
scaler = joblib.load("scaler.pkl")        # Scaler used during training

# -----------------------------
# Streamlit App Title
# -----------------------------
st.title("Customer Segmentation")
st.write("Enter customer details to predict their segment.")

# -----------------------------
# User Inputs (Features same as training)
# -----------------------------
age = st.number_input("Age", min_value=1, max_value=100, value=35)
income = st.number_input("Income", min_value=0, value=50000)
total_spending = st.number_input("Total_Spending", min_value=0, value=1000)
num_web_purchases = st.number_input("NumWebPurchases", min_value=0, value=5)
num_web_visits = st.number_input("NumWebVisitsMonth", min_value=0, value=10)
recency = st.number_input("Recency (days since last purchase)", min_value=0, value=33)

# -----------------------------
# Predict Button
# -----------------------------
if st.button("Predict Segment"):
    # Create DataFrame for model
    input_data = pd.DataFrame({
        "Age": [age],
        "Income": [income],
        "Total_Spending": [total_spending],
        "NumWebPurchases": [num_web_purchases],
        "NumWebVisitsMonth": [num_web_visits],
        "Recency": [recency]
    })

    # Scale input (features same as training)
    input_scaled = scaler.transform(input_data)

    # Predict segment
    segment = model.predict(input_scaled)

    # Display result
    st.success(f"The predicted customer segment is: {segment[0]}")

