import streamlit as st
import numpy as np
import pandas as pd
import joblib

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Diamond Price Prediction", page_icon="💎", layout="wide")
st.title("💎 Diamond Price Prediction")
st.markdown("Predict diamond price using an **XGBoost Machine Learning** model.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("📊 Diamond Characteristics")
    carat = st.number_input("Carat", min_value=0.0, value=0.00, step=0.01)
    depth = st.number_input("Depth", min_value=0.0, value=0.00, step=0.1)
    table = st.number_input("Table", min_value=0.0, value=0.00, step=0.1)
    cut = st.selectbox("Cut", ["Fair", "Good", "Ideal", "Premium", "Very Good"])

with col2:
    st.subheader("📏 Diamond Dimensions")
    x = st.number_input("X (Length)", min_value=0.0, value=0.00, step=0.01)
    y = st.number_input("Y (Width)", min_value=0.0, value=0.00, step=0.01)
    z = st.number_input("Z (Height)", min_value=0.0, value=0.00, step=0.01)
    color = st.selectbox("Color", ["D", "E", "F", "G", "H", "I", "J"])
    clarity = st.selectbox("Clarity", ["I1", "IF", "SI1", "SI2", "VS1", "VS2", "VVS1", "VVS2"])

cut_map = {"Fair": 0, "Good": 1, "Ideal": 2, "Premium": 3, "Very Good": 4}
color_map = {"D": 0, "E": 1, "F": 2, "G": 3, "H": 4, "I": 5, "J": 6}
clarity_map = {"I1": 0, "IF": 1, "SI1": 2, "SI2": 3, "VS1": 4, "VS2": 5, "VVS1": 6, "VVS2": 7}

if st.button("🔮 Predict"):
    features = np.array([[
        carat, 
        cut_map[cut], 
        color_map[color], 
        clarity_map[clarity], 
        depth, 
        table, 
        x, 
        y, 
        z
    ]])

    scaled_features = scaler.transform(features)
    
    prediction = model.predict(scaled_features)
    
    result = max(0, prediction[0])
    
    st.success(f"💰 Estimated Price: **${result:,.2f}**")