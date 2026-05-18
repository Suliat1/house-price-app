import streamlit as st
import numpy as np
from sklearn.linear_model import LinearRegression

st.title("🏠 House Price Prediction App")

# Simple model (no model.pkl needed)
X = [[1000,2,1,1,1],[1500,3,2,1,1],[2000,3,2,2,2]]
y = [50000, 75000, 100000]

model = LinearRegression()
model.fit(X, y)

area = st.number_input("Area", 500, 10000, 1500)
bedrooms = st.number_input("Bedrooms", 1, 10, 3)
bathrooms = st.number_input("Bathrooms", 1, 10, 2)
parking = st.number_input("Parking", 0, 5, 1)
floors = st.number_input("Floors", 1, 5, 1)

if st.button("Predict Price"):
    prediction = model.predict([[area, bedrooms, bathrooms, parking, floors]])
    st.success(f"💰 Predicted Price: {prediction[0]:,.2f}")