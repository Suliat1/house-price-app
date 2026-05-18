import streamlit as st
import numpy as np
import pickle

model = pickle.load(open("model.pkl", "rb"))

st.title("🏠 House Price Prediction App")

area = st.number_input("Area", 500, 10000, 1500)
bedrooms = st.number_input("Bedrooms", 1, 10, 3)
bathrooms = st.number_input("Bathrooms", 1, 10, 2)
parking = st.number_input("Parking", 0, 5, 1)
floors = st.number_input("Floors", 1, 5, 1)

if st.button("Predict Price"):
    features = np.array([[area, bedrooms, bathrooms, parking, floors]])
    prediction = model.predict(features)
    st.success(f"💰 Predicted Price: ${prediction[0]:,.2f}")