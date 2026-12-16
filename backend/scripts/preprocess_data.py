
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]

RAW_FILE = BASE_DIR / "data" / "raw" / "global_city_weather_2025.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load raw dataset
df = pd.read_csv(RAW_FILE)

print("Starting EcoTwin preprocessing...")
print("Original records:", len(df))

# Convert timestamp
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

# Convert numerical columns
numeric_columns = [
    "latitude",
    "longitude",
    "temperature_c",
    "humidity_percent",
    "precipitation_mm",
    "wind_speed_kmh"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove rows with missing required values
df = df.dropna(
    subset=["timestamp", "city", "country"] + numeric_columns
)

# Remove duplicate records
df = df.drop_duplicates(
    subset=["timestamp", "city"]
)

# Validate physical and geographical ranges
df = df[
    df["latitude"].between(-90, 90)
    & df["longitude"].between(-180, 180)
    & df["humidity_percent"].between(0, 100)
    & (df["precipitation_mm"] >= 0)
    & (df["wind_speed_kmh"] >= 0)
]

# Sort records
df = df.sort_values(
    by=["city", "timestamp"]
).reset_index(drop=True)

# Time-based features
df["hour"] = df["timestamp"].dt.hour
df["month"] = df["timestamp"].dt.month
df["day_of_year"] = df["timestamp"].dt.day_of_year

# Cyclical time features
df["hour_sin"] = np.sin(
    2 * np.pi * df["hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour"] / 24
)

df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_year"] / 365
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_year"] / 365
)

# Save processed dataset
OUTPUT_FILE = OUTPUT_DIR / "cleaned_weather_2025.csv"

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nPreprocessing completed!")
print("Final records:", len(df))
print("Final columns:", len(df.columns))
print("Missing values:", df.isnull().sum().sum())
print("Duplicate records:", df.duplicated().sum())
print("Cities:", df["city"].nunique())
print("Saved file:", OUTPUT_FILE)
