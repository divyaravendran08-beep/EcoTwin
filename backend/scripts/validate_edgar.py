import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILE = (
    PROJECT_ROOT
    / "backend"
    / "data"
    / "processed"
    / "edgar_city_ghg_2024.csv"
)

df = pd.read_csv(FILE)

sector_columns = [
    "agriculture_ghg_tco2e",
    "energy_ghg_tco2e",
    "industry_ghg_tco2e",
    "international_ghg_tco2e",
    "residential_ghg_tco2e",
    "transport_ghg_tco2e",
    "waste_ghg_tco2e"
]

print("========== EDGAR DATA VALIDATION ==========")

print("\nDataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate cities:", df["city"].duplicated().sum())
print("Negative emissions:", (df[sector_columns] < 0).sum().sum())

print("\nCity count:", df["city"].nunique())
print("Years:", df["year"].unique())

df["total_ghg_tco2e"] = df[sector_columns].sum(axis=1)

print("\n========== TOTAL CITY EMISSIONS ==========")

for _, row in df.iterrows():
    print(
        f"{row['city']}: "
        f"{row['total_ghg_tco2e']:,.2f} tonnes CO2e"
    )

print("\nEDGAR validation completed!")