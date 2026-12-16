
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "cleaned_weather_2025.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load cleaned weather data
df = pd.read_csv(INPUT_FILE)

# Select environmental observation features
weather_features = [
    "temperature_c",
    "humidity_percent",
    "precipitation_mm",
    "wind_speed_kmh",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos"
]

# Create city identifiers using one-hot encoding
city_features = pd.get_dummies(
    df["city"],
    prefix="city",
    dtype=int
)

# Create observation dataset
observations = pd.concat(
    [
        df[["timestamp", "city"]],
        df[weather_features],
        city_features
    ],
    axis=1
)

# Save RL observation features
OUTPUT_FILE = OUTPUT_DIR / "rl_observations_2025.csv"

observations.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n========== ECOTWIN RL OBSERVATIONS ==========")
print("Total observations:", len(observations))
print("Number of features:", len(observations.columns) - 2)
print("\nObservation columns:")
print(observations.columns.tolist())

print("\nMissing values:", observations.isnull().sum().sum())

print("\nFirst five observations:")
print(observations.head())

print("\nSaved successfully:", OUTPUT_FILE)
