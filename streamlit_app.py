import streamlit as st
import joblib
import numpy as np

# Load the trained model
model = joblib.load("model/boxoffice_model.pkl")

st.title("🎬 Box Office Revenue Prediction")

st.write("Enter movie details to predict revenue")

budget = st.number_input("Budget", min_value=0.0)
popularity = st.number_input("Popularity", min_value=0.0)
runtime = st.number_input("Runtime", min_value=0.0)
vote_average = st.number_input("Vote Average", min_value=0.0)
vote_count = st.number_input("Vote Count", min_value=0.0)

if st.button("Predict Revenue"):
    features = np.array([[budget, popularity, runtime, vote_average, vote_count]])
    prediction = model.predict(features)

    st.success(f"Predicted Revenue: ${prediction[0]:,.2f}")