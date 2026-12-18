
"""
EcoTwin - Day 5
Weather Prediction Model Training

Objective:
Predict the next-hour temperature using historical
weather observations from six global cities.

Model:
Random Forest Regressor

Validation:
Chronological 80/20 split within each city.

Metrics:
MAE, RMSE, R2
"""

import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned_weather_2025.csv"
)

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATASET
# ==========================================

print("\n========== ECOTWIN WEATHER MODEL ==========")

df = pd.read_csv(DATA_FILE)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values(
    ["city", "timestamp"]
).reset_index(drop=True)

print("Dataset loaded successfully.")
print("Total observations:", len(df))
print("Cities:", df["city"].nunique())


# ==========================================
# FEATURE SELECTION
# ==========================================

FEATURES = [
    "temperature_c",
    "humidity_percent",
    "precipitation_mm",
    "wind_speed_kmh",
    "hour",
    "month",
    "day_of_year",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "latitude",
    "longitude"
]

TARGET = "target_temperature_c"


# ==========================================
# CREATE NEXT-HOUR TARGET
# ==========================================

df[TARGET] = (
    df.groupby("city")["temperature_c"].shift(-1)
)

# Remove final observation for each city,
# because its next-hour target is unavailable.

df = df.dropna(subset=[TARGET]).copy()

print("\nTarget variable created:", TARGET)
print("Usable observations:", len(df))


# ==========================================
# VALIDATE DATA
# ==========================================

required_columns = FEATURES + [TARGET, "city", "timestamp"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values detected in training data."
    )

if not np.isfinite(
    df[FEATURES + [TARGET]].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Non-finite values detected in training data."
    )


# ==========================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ==========================================

train_parts = []
test_parts = []

for city, city_df in df.groupby("city", sort=True):

    city_df = city_df.sort_values("timestamp")

    split_index = int(len(city_df) * 0.80)

    train_parts.append(
        city_df.iloc[:split_index]
    )

    test_parts.append(
        city_df.iloc[split_index:]
    )

train_df = pd.concat(train_parts).sort_values("timestamp")
test_df = pd.concat(test_parts).sort_values("timestamp")

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("\nTraining observations:", len(X_train))
print("Testing observations:", len(X_test))


# ==========================================
# TRAIN RANDOM FOREST
# ==========================================

print("\nTraining Random Forest model...")

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=18,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# PREDICTIONS
# ==========================================

predictions = model.predict(X_test)


# ==========================================
# EVALUATION METRICS
# ==========================================

mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)

print("\n========== MODEL PERFORMANCE ==========")

print("MAE:", round(mae, 4), "°C")
print("RMSE:", round(rmse, 4), "°C")
print("R2 Score:", round(r2, 4))


# ==========================================
# BASELINE COMPARISON
# ==========================================

# Persistence baseline:
# Predict next-hour temperature as current temperature.

baseline_predictions = X_test["temperature_c"].to_numpy()

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)

print("\n========== BASELINE COMPARISON ==========")

print("Baseline MAE:", round(baseline_mae, 4))
print("Model MAE:", round(mae, 4))

if mae < baseline_mae:
    print("Random Forest outperformed the baseline.")
else:
    print("Random Forest did not outperform the baseline.")


# ==========================================
# SAVE TRAINED MODEL
# ==========================================

model_path = MODEL_DIR / "weather_prediction_model.pkl"

joblib.dump(model, model_path)

print("\nModel saved:", model_path)


# ==========================================
# SAVE MODEL METADATA
# ==========================================

metadata = {
    "project": "EcoTwin",
    "model": "RandomForestRegressor",
    "prediction_target": "next_hour_temperature_c",
    "training_observations": int(len(X_train)),
    "testing_observations": int(len(X_test)),
    "cities": sorted(df["city"].unique().tolist()),
    "features": FEATURES,
    "metrics": {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "baseline_mae": float(baseline_mae),
        "baseline_rmse": float(baseline_rmse)
    },
    "validation": "Chronological 80/20 split per city",
    "random_state": 42
}

metadata_path = RESULT_DIR / "weather_model_metrics.json"

with open(metadata_path, "w") as file:
    json.dump(metadata, file, indent=4)


# ==========================================
# SAVE PREDICTION RESULTS
# ==========================================

prediction_results = test_df[
    ["timestamp", "city", TARGET]
].copy()

prediction_results["predicted_temperature_c"] = predictions

prediction_results.to_csv(
    RESULT_DIR / "weather_predictions.csv",
    index=False
)


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    RESULT_DIR / "weather_feature_importance.csv",
    index=False
)

print("\n========== TOP FEATURES ==========")
print(importance.head(10).to_string(index=False))

print("\n========================================")
print("ECOTWIN WEATHER MODEL TRAINING COMPLETE")
print("========================================")
