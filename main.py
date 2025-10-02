# AI-assisted Zonal HVAC Control in EVs (Supervised Learning)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# -----------------------------
# 1. Simulate dataset
# -----------------------------
np.random.seed(42)
num_samples = 5000

# Features
external_temp = np.random.uniform(-10, 45, num_samples)  # Celsius
solar_load = np.random.uniform(0, 800, num_samples)      # W/m^2
occupancy_driver = np.random.randint(0, 2, num_samples)  # 0 or 1
occupancy_passenger = np.random.randint(0, 2, num_samples)
occupancy_rear = np.random.randint(0, 2, num_samples)
zone_temp_driver = np.random.uniform(15, 35, num_samples)
zone_temp_passenger = np.random.uniform(15, 35, num_samples)
zone_temp_rear = np.random.uniform(15, 35, num_samples)
battery_soc = np.random.uniform(20, 100, num_samples)   # % battery

X = np.column_stack([
    external_temp, solar_load,
    occupancy_driver, occupancy_passenger, occupancy_rear,
    zone_temp_driver, zone_temp_passenger, zone_temp_rear,
    battery_soc
])

# Labels: target HVAC settings (fan speed 0-3, setpoint 18-26°C)
def generate_hvac_actions(X):
    actions = []
    for row in X:
        ext, solar, occ_d, occ_p, occ_r, temp_d, temp_p, temp_r, soc = row
        fan_d = min(max(int((temp_d - 20) / 2), 0), 3) if occ_d else 0
        fan_p = min(max(int((temp_p - 20) / 2), 0), 3) if occ_p else 0
        fan_r = min(max(int((temp_r - 20) / 2), 0), 3) if occ_r else 0
        set_d = np.clip(22 + (ext - 25) * 0.1, 18, 26)
        set_p = np.clip(22 + (ext - 25) * 0.1, 18, 26)
        set_r = np.clip(22 + (ext - 25) * 0.1, 18, 26)
        actions.append([fan_d, fan_p, fan_r, set_d, set_p, set_r])
    return np.array(actions)

y = generate_hvac_actions(X)

# -----------------------------
# 2. Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# 3. Scaling
# -----------------------------
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

y_train_scaled = scaler_y.fit_transform(y_train)
y_test_scaled = scaler_y.transform(y_test)

# -----------------------------
# 4. Build MLP model
# -----------------------------
model = Sequential([
    Dense(64, input_dim=X_train.shape[1], activation='relu'),
    Dense(64, activation='relu'),
    Dense(y_train.shape[1], activation='linear')
])

model.compile(optimizer='adam', loss='mse')
model.summary()

# -----------------------------
# 5. Train model
# -----------------------------
history = model.fit(X_train_scaled, y_train_scaled, epochs=50, batch_size=32, validation_split=0.2, verbose=1)

# -----------------------------
# 6. Evaluate model
# -----------------------------
# Predictions
y_train_pred_scaled = model.predict(X_train_scaled)
y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled)

y_test_pred_scaled = model.predict(X_test_scaled)
y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled)

# Metrics
train_mse = mean_squared_error(y_train, y_train_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"\n--- Model Performance ---")
print(f"Training MSE: {train_mse:.3f} | Training R²: {train_r2:.3f}")
print(f"Test MSE: {test_mse:.3f} | Test R²: {test_r2:.3f}")

# -----------------------------
# 7. Demo predictions
# -----------------------------
sample_input = np.array([[30, 500, 1, 1, 0, 28, 27, 25, 80]])  # Example: hot day, driver & passenger present
sample_scaled = scaler_X.transform(sample_input)
pred_scaled = model.predict(sample_scaled)
pred = scaler_y.inverse_transform(pred_scaled)

print("\nPredicted HVAC actions (fan speeds + setpoints):")
print(pred)
