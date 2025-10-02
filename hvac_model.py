# hvac_model.py
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# Load or create model (simulate training for demo)
# -----------------------------

# For PoC, we simulate the same scalers and model architecture
# In real scenario, you would save & load trained model
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

# Dummy scalers fit for demonstration
scaler_X.fit(np.random.rand(10,9))  # 9 input features
scaler_y.fit(np.random.rand(10,6))  # 6 outputs

# Build the same architecture
def build_model():
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense
    model = Sequential([
        Dense(64, input_dim=9, activation='relu'),
        Dense(64, activation='relu'),
        Dense(6, activation='linear')
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

model = build_model()

# For PoC we simulate a "trained" model by random weights
# In practice, you would train & save the model, then load it:
# model.load_weights('hvac_model_weights.h5')

# -----------------------------
# Prediction function
# -----------------------------
def predict_hvac(input_array):
    """
    input_array: np.array of shape (1, 9)
    Returns: fan speeds (rounded) and setpoints
    """
    input_scaled = scaler_X.transform(input_array)
    pred_scaled = model.predict(input_scaled)
    pred = scaler_y.inverse_transform(pred_scaled)

    # Round fan speeds (first 3 values)
    fan_speeds = np.round(pred[0, :3])
    setpoints = pred[0, 3:]
    return fan_speeds, setpoints
