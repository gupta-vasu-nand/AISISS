# api_main.py
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import xgboost as xgb
import os

app = FastAPI(title="AISISS API")

# -----------------------------
# Utility: timestamp fix (mm:ss.s → seconds)
# -----------------------------
def convert_to_seconds(t):
    if isinstance(t, str) and ":" in t:
        try:
            m, s = t.split(":")
            return float(m) * 60 + float(s)
        except:
            return np.nan
    return np.nan

# -----------------------------
# Load dataset
# -----------------------------
data_df = pd.read_csv("./data/simulated_data.csv")
data_df["timestamp"] = data_df["timestamp"].apply(convert_to_seconds)
data_df = data_df.sort_values("timestamp")

# -----------------------------
# Load Models (Render Safe)
# -----------------------------
moisture_model = tf.keras.models.load_model(
    "models/moisture_lstm_model.keras",
    compile=False
)
moisture_scaler = joblib.load("models/moisture_scaler.pkl")

yield_model = joblib.load("models/yield_xgb_model.pkl")
crop_label_encoder = joblib.load("models/crop_label_encoder.pkl")


# -----------------------------
# Request Models
# -----------------------------
class MoistureRequest(BaseModel):
    zone_id: int
    horizon_hours: int = 6

class YieldRequest(BaseModel):
    zone_id: int


# -----------------------------
# Helper: Extract last 24 readings
# -----------------------------
def get_recent_sequence(zone_id, sequence_length=24):
    df_zone = data_df[data_df["zone_id"] == zone_id].sort_values("timestamp")

    if len(df_zone) < sequence_length:
        raise ValueError(f"Not enough data for zone {zone_id}. Need {sequence_length} rows.")

    latest = df_zone.tail(sequence_length)

    feats = latest[["soil_moisture", "temperature", "humidity", "irrigation_event"]].values
    
    # Scale using fitted scaler
    scaled = moisture_scaler.transform(feats)

    return scaled.reshape(1, sequence_length, scaled.shape[1])


# =================================================================
#                         API ROUTES
# =================================================================

# -----------------------------
# Moisture Forecast (LSTM)
# -----------------------------
@app.post("/predict_moisture")
def predict_moisture(req: MoistureRequest):
    try:
        seq = get_recent_sequence(req.zone_id, 24)
    except Exception as e:
        return {"error": str(e)}

    preds_scaled = []
    curr_seq = seq.copy()

    for _ in range(req.horizon_hours):
        pred = moisture_model.predict(curr_seq, verbose=0)[0][0]
        preds_scaled.append(pred)

        # Prepare next sequence
        last_row = curr_seq[0, -1, :].copy()
        last_row[0] = pred  # replace soil moisture with prediction

        curr_seq = np.concatenate(
            [curr_seq[0, 1:, :], last_row.reshape(1, -1)],
            axis=0
        ).reshape(1, 24, -1)

    # Inverse scaling
    preds_real = []
    for p in preds_scaled:
        temp_vec = np.zeros((1, moisture_scaler.n_features_in_))
        temp_vec[0, 0] = p
        real = moisture_scaler.inverse_transform(temp_vec)[0][0]
        preds_real.append(round(float(real), 4))

    return {
        "zone_id": req.zone_id,
        "horizon_hours": req.horizon_hours,
        "predicted_moisture": preds_real
    }


# -----------------------------
# Crop Yield Prediction (XGBoost)
# -----------------------------
@app.post("/predict_yield")
def predict_yield(req: YieldRequest):
    df_zone = data_df[data_df["zone_id"] == req.zone_id]

    if df_zone.empty:
        return {"error": f"No data found for zone_id {req.zone_id}"}

    agg = df_zone.agg({
        "soil_moisture": ["mean", "std"],
        "temperature": "mean",
        "humidity": "mean",
        "irrigation_event": "sum"
    })

    moisture_mean = agg["soil_moisture"]["mean"]
    moisture_std = agg["soil_moisture"]["std"]
    temp_mean = agg["temperature"]["mean"]
    humidity_mean = agg["humidity"]["mean"]
    irrigation_count = agg["irrigation_event"]["sum"]

    crop_type = df_zone["crop_type"].iloc[0]

    crop_encoded = crop_label_encoder.transform([crop_type])[0]

    X = np.array([[
        moisture_mean,
        moisture_std,
        temp_mean,
        humidity_mean,
        irrigation_count,
        crop_encoded
    ]])

    pred_yield = float(yield_model.predict(X)[0])

    return {
        "zone_id": req.zone_id,
        "crop_type": crop_type,
        "predicted_yield": round(pred_yield, 2)
    }


# -----------------------------
# Latest Data
# -----------------------------
@app.get("/latest_data")
def latest_data():
    return data_df.sort_values("timestamp").tail(100).to_dict(orient="records")


# -----------------------------
# Irrigation Recommendation
# -----------------------------
@app.post("/recommend_irrigation")
def recommend_irrigation(req: MoistureRequest):
    moisture_resp = predict_moisture(req)

    if "error" in moisture_resp:
        return moisture_resp

    preds = moisture_resp["predicted_moisture"]

    threshold = 0.18  # configurable threshold

    if any(p < threshold for p in preds):
        return {
            "zone_id": req.zone_id,
            "recommendation": "Irrigation Needed",
            "reason": f"Soil moisture expected to drop below {threshold} VWC.",
            "predicted_moisture": preds
        }

    return {
        "zone_id": req.zone_id,
        "recommendation": "No Irrigation Needed",
        "reason": f"Moisture stays above {threshold} VWC for next {req.horizon_hours} hours.",
        "predicted_moisture": preds
    }
