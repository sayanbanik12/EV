# hvac_streamlit.py
import streamlit as st
import numpy as np
from hvac_model import predict_hvac

st.title("AI-assisted Zonal HVAC Control (EV)")

st.header("Enter Cabin and External Conditions")

# -----------------------------
# Input widgets
# -----------------------------
external_temp = st.number_input("External Temperature (°C)", min_value=-20.0, max_value=50.0, value=30.0)
solar_load = st.number_input("Solar Load (W/m²)", min_value=0.0, max_value=1000.0, value=500.0)
occupancy_driver = st.selectbox("Driver Present?", [0,1], index=1)
occupancy_passenger = st.selectbox("Passenger Present?", [0,1], index=1)
occupancy_rear = st.selectbox("Rear Seat Occupied?", [0,1], index=0)
zone_temp_driver = st.number_input("Driver Zone Temperature (°C)", min_value=15.0, max_value=35.0, value=28.0)
zone_temp_passenger = st.number_input("Passenger Zone Temperature (°C)", min_value=15.0, max_value=35.0, value=27.0)
zone_temp_rear = st.number_input("Rear Zone Temperature (°C)", min_value=15.0, max_value=35.0, value=25.0)
battery_soc = st.number_input("Battery SOC (%)", min_value=0.0, max_value=100.0, value=80.0)

# -----------------------------
# Prepare input array
# -----------------------------
input_array = np.array([[external_temp, solar_load, occupancy_driver, occupancy_passenger,
                         occupancy_rear, zone_temp_driver, zone_temp_passenger,
                         zone_temp_rear, battery_soc]])

# -----------------------------
# Predict button
# -----------------------------
if st.button("Predict HVAC Actions"):
    fan_speeds, setpoints = predict_hvac(input_array)
    
    st.subheader("Predicted Fan Speeds")
    st.write(f"Driver: {int(fan_speeds[0])}, Passenger: {int(fan_speeds[1])}, Rear: {int(fan_speeds[2])}")
    
    st.subheader("Predicted Temperature Setpoints (°C)")
    st.write(f"Driver: {setpoints[0]:.2f}, Passenger: {setpoints[1]:.2f}, Rear: {setpoints[2]:.2f}")
