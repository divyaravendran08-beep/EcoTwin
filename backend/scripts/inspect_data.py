
import pandas as pd
from pathlib import Path

# Dataset path
DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data" / "raw" / "global_city_weather_2025.csv"
)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\n========== ECOTWIN DATASET REPORT ==========")

print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. Column Names:")
print(df.columns.tolist())

print("\n3. First 5 Records:")
print(df.head())

print("\n4. Missing Values:")
print(df.isnull().sum())

print("\n5. Duplicate Records:")
print(df.duplicated().sum())

print("\n6. City Distribution:")
print(df["city"].value_counts())

print("\n7. Statistical Summary:")
print(df.describe())

print("\n========== INSPECTION COMPLETED ==========")
