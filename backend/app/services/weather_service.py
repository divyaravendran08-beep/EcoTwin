
"""
EcoTwin - Day 6
Weather Forecasting Service

Uses the trained Random Forest model to predict
next-hour temperature and combines the forecast
with the Q-Learning route recommendation service.
"""

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from backend.app.services.rl_service import recommend_route


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "weather_prediction_model.pkl"

METADATA_PATH = BASE_DIR / "results" / "weather_model_metrics.json"


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("Loading EcoTwin Weather Prediction Model...")

weather_model = joblib.load(MODEL_PATH)

with open(METADATA_PATH, "r") as file:
    model_metadata = json.load(file)

FEATURES = model_metadata["features"]

print("Weather model loaded successfully!")
print("Prediction target:", model_metadata["prediction_target"])


# ==========================================
# WEATHER FORECAST SERVICE
# ==========================================

def predict_next_hour_temperature(
    temperature_c,
    humidity_percent,
    precipitation_mm,
    wind_speed_kmh,
    latitude,
    longitude,
    timestamp
):
    """
    Predict next-hour temperature using the trained
    Random Forest model.

    timestamp should represent the current observation
    time, not the future forecast time.
    """

    timestamp = pd.Timestamp(timestamp)

    # Calculate time-based features
    hour = timestamp.hour
    month = timestamp.month
    day_of_year = timestamp.dayofyear

    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    day_sin = np.sin(2 * np.pi * day_of_year / 365)
    day_cos = np.cos(2 * np.pi * day_of_year / 365)

    # Build model input
    input_data = {
        "temperature_c": temperature_c,
        "humidity_percent": humidity_percent,
        "precipitation_mm": precipitation_mm,
        "wind_speed_kmh": wind_speed_kmh,
        "hour": hour,
        "month": month,
        "day_of_year": day_of_year,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "day_sin": day_sin,
        "day_cos": day_cos,
        "latitude": latitude,
        "longitude": longitude
    }

    # Preserve the exact feature order used during training
    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    predicted_temperature = float(
        weather_model.predict(input_df)[0]
    )

    # Combine forecast with RL recommendation
    route_recommendation = recommend_route(
        precipitation_mm=precipitation_mm,
        wind_speed_kmh=wind_speed_kmh
    )

    return {
        "project": "EcoTwin",
        "weather_model": "RandomForestRegressor",
        "prediction_target": "next_hour_temperature_c",
        "current_weather": {
            "temperature_c": temperature_c,
            "humidity_percent": humidity_percent,
            "precipitation_mm": precipitation_mm,
            "wind_speed_kmh": wind_speed_kmh,
            "timestamp": timestamp.isoformat()
        },
        "weather_forecast": {
            "predicted_temperature_c": round(
                predicted_temperature, 2
            ),
            "forecast_period": "Next hour"
        },
        "route_recommendation": route_recommendation,
        "forecast_note": (
            "Temperature forecast is based on the trained "
            "Random Forest model. Route advice uses the "
            "existing Q-Learning model and illustrative "
            "route simulation assumptions."
        )
    }
