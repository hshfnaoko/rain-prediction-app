import streamlit as st
import joblib
import numpy as np

model = model = joblib.load('xgboost_tuned_model.pkl')

st.title("Rain Prediction App")
st.write("Masukkan data cuaca hari ini")

humidity = st.slider("Humidity", 0, 100)
pressure = st.slider("Pressure", 900, 1100)
cloud = st.slider("Cloud Cover", 0, 9)
temp_min = st.number_input("Min Temperature")
temp_max = st.number_input("Max Temperature")
rain_today = st.selectbox("Rain Today", ["No", "Yes"])

rain_today = 1 if rain_today == "Yes" else 0

features = np.array([[humidity, pressure, cloud, temp_min, temp_max, rain_today]])

if st.button("Predict"):
    prediction = model.predict(features)
    if prediction[0] == 1:
        st.error("Besok kemungkinan HUJAN")
    else:
        st.success("Besok kemungkinan TIDAK HUJAN")
