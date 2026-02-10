import streamlit as st
import pandas as pd
import joblib

# Load trained model and feature columns
model = joblib.load("model.pkl")

st.title("HDB Resale Price Estimator")
st.write("Estimate the resale price of an HDB flat based on its attributes.")

st.subheader("Enter Flat Details")

# Create columns for a clean layout
col1, col2 = st.columns(2)

with col1:
    town = st.selectbox(
        "Which town is the flat located in?",
        ["TAMPINES", "YISHUN", "PUNGGOL"]
    )

    flat_type = st.selectbox(
        "What is the flat type?",
        ["2 ROOM", "3 ROOM", "4 ROOM", "5 ROOM"]
    )

    storey_range = st.selectbox(
        "Which storey range is the flat on?",
        [
            "01 TO 03", "04 TO 06", "07 TO 09",
            "10 TO 12", "13 TO 15", "16 TO 18",
            "19 TO 21", "22 TO 24", "25 TO 27",
            "28 TO 30", "31 TO 33", "34 TO 36",
            "37 TO 39", "40 TO 42", "43 TO 45"
        ]
    )

with col2:
    flat_model = st.selectbox(
        "Which flat model best describes the unit?",
        [
            "Improved",
            "Model A",
            "Standard",
            "Apartment",
            "Maisonette",
            "Improved-Maisonette",
            "Premium Apartment"
        ]
    )

    floor_area_sqm = st.slider(
        "What is the floor area (sqm)?",
        min_value=30,
        max_value=200,
        value=90
    )

    lease_commence_date = st.number_input(
        "What is the lease commencement year?",
        min_value=1960,
        max_value=2025,
        value=1995
    )


# Create input dataframe from user inputs
input_data = pd.DataFrame({
    "town": [town],
    "flat_type": [flat_type],
    "flat_model": [flat_model],
    "storey_range": [storey_range],
    "floor_area_sqm": [floor_area_sqm],
    "lease_commence_date": [lease_commence_date]
})

# One-hot encode input
input_data_encoded = pd.get_dummies(input_data)

# Align input features with model's expected features
input_data_encoded = input_data_encoded.reindex(
    columns=model.feature_names_in_,
    fill_value=0
)

st.markdown("---")

if st.button("Estimate Resale Price"):
    prediction = model.predict(input_data_encoded)[0]

    st.subheader("Estimated Resale Price")
    st.success(f"SGD {prediction:,.0f}")


