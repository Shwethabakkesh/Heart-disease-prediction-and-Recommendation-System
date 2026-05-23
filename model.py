import joblib
import pandas as pd
import numpy as np

model = joblib.load("heart_model.pkl")
scaler = joblib.load("scaler.pkl")

def predict_heart(data):
    if isinstance(data, pd.DataFrame):
        scaled = scaler.transform(data)
    else:
        data = np.array(data).reshape(1, -1)
        scaled = scaler.transform(data)

    result = model.predict(scaled)
    return result[0]