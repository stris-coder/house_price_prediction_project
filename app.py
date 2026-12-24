import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Load trained model
model = joblib.load("house_price_model.pkl")

# Website configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Website heading
st.title("🏠 House Price Prediction")
st.subheader("Random Forest Regression Model")

st.write(
    "Enter the house details below to estimate "
    "the predicted house price."
)

st.divider()

# Get feature names from the trained model
if hasattr(model, "feature_names_in_"):
    features = list(model.feature_names_in_)
else:
    st.error("Feature names not found in model.")
    st.stop()

# Collect user inputs
st.subheader("Enter House Details")

user_inputs = {}

for feature in features:
    user_inputs[feature] = st.number_input(
        f"Enter {feature}",
        value=0.0,
        format="%.2f"
    )

# Prediction button
if st.button("Predict House Price"):

    input_data = pd.DataFrame(
        [user_inputs],
        columns=features
    )

    prediction = model.predict(input_data)

    st.success("Prediction Successful!")

    st.metric(
        label="Predicted House Price",
        value=f"{prediction[0]:,.2f}"
    )

    st.info(
        "This price is an estimated value generated "
        "by the Random Forest Regression model."
    )

st.divider()

st.caption("House Price Prediction | Machine Learning Project")
