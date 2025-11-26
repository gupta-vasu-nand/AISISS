import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import xgboost as xgb
import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# -----------------------------
# Paths (Render Compatible)
# -----------------------------
DATA_PATH = "C:\\Users\\Vasu\\VS Code\\Python\\project\\data\\simulated_data.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# -----------------------------
# Load Data
# -----------------------------
def load_data():
    df = pd.read_csv(DATA_PATH)

    # Convert "45:25.3" → seconds
    def convert_to_seconds(t):
        if isinstance(t, str) and ":" in t:
            m, s = t.split(":")
            try:
                return float(m) * 60 + float(s)
            except:
                return np.nan
        return np.nan

    df["timestamp"] = df["timestamp"].apply(convert_to_seconds)

    # Sort by elapsed time
    df = df.sort_values("timestamp")

    return df



# -----------------------------
# LSTM Pipeline
# -----------------------------
def prepare_lstm_sequences(df, zone_id=1, sequence_length=24):
    df_zone = df[df["zone_id"] == zone_id].sort_values("timestamp")

    features = df_zone[
        ["soil_moisture", "temperature", "humidity", "irrigation_event"]
    ].values

    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    X, y = [], []
    for i in range(len(features_scaled) - sequence_length):
        X.append(features_scaled[i:i + sequence_length])
        y.append(features_scaled[i + sequence_length][0])

    return np.array(X), np.array(y), scaler


def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def train_lstm(df):
    X, y, scaler = prepare_lstm_sequences(df, zone_id=1, sequence_length=24)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = build_lstm_model(X_train.shape[1:])
    model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=32,
        validation_data=(X_test, y_test)
    )

    # Save models
    model.save(f"{MODEL_DIR}/moisture_lstm_model.keras")  # Keras 3 file format
    joblib.dump(scaler, f"{MODEL_DIR}/moisture_scaler.pkl")

    print("Saved LSTM model + scaler")


# -----------------------------
# XGBoost Pipeline
# -----------------------------
def prepare_yield_data(df):
    agg = df.groupby(["zone_id", "crop_type"]).agg({
        "soil_moisture": ["mean", "std"],
        "temperature": "mean",
        "humidity": "mean",
        "irrigation_event": "sum"
    }).reset_index()

    agg.columns = [
        "zone_id", "crop_type",
        "moisture_mean", "moisture_std",
        "temp_mean", "humidity_mean",
        "irrigation_count"
    ]

    # Synthetic yield index
    agg["yield_index"] = (
        50 * agg["moisture_mean"]
        - 5 * agg["moisture_std"].fillna(0)
        + 0.1 * agg["irrigation_count"]
        + np.random.normal(0, 2, size=len(agg))
    )

    le = LabelEncoder()
    agg["crop_encoded"] = le.fit_transform(agg["crop_type"])

    X = agg[
        ["moisture_mean", "moisture_std", "temp_mean",
         "humidity_mean", "irrigation_count", "crop_encoded"]
    ]
    y = agg["yield_index"]

    return X, y, le


def train_xgboost(df):
    X, y, le = prepare_yield_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist"  # Faster on CPU
    )

    model.fit(X_train, y_train)

    # Save models
    joblib.dump(model, f"{MODEL_DIR}/yield_xgb_model.pkl")
    joblib.dump(le, f"{MODEL_DIR}/crop_label_encoder.pkl")

    print("Saved XGBoost model + label encoder")


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    print("Training Started...")

    df = load_data()

    train_lstm(df)
    train_xgboost(df)

    print("Training Complete.")
