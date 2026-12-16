
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "backend"
    / "data"
    / "processed"
    / "edgar_city_ghg_2024.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "backend"
    / "data"
    / "processed"
)

sector_columns = [
    "agriculture_ghg_tco2e",
    "energy_ghg_tco2e",
    "industry_ghg_tco2e",
    "international_ghg_tco2e",
    "residential_ghg_tco2e",
    "transport_ghg_tco2e",
    "waste_ghg_tco2e"
]

# Load verified emissions data
df = pd.read_csv(INPUT_FILE)

# Calculate total emissions for each city
df["total_ghg_tco2e"] = df[sector_columns].sum(axis=1)

# Calculate emissions per person
df["ghg_per_person_tco2e"] = (
    df["total_ghg_tco2e"] / df["population"]
)

# Calculate emissions per square kilometre
df["ghg_per_km2_tco2e"] = (
    df["total_ghg_tco2e"] / df["area_km2"]
)

# Identify the largest contributing sector
df["highest_emission_sector"] = (
    df[sector_columns]
    .idxmax(axis=1)
    .str.replace("_ghg_tco2e", "", regex=False)
)

# Calculate each sector's percentage contribution
sector_summary = []

for sector in sector_columns:
    sector_total = df[sector].sum()
    overall_total = df["total_ghg_tco2e"].sum()

    sector_summary.append({
        "sector": sector.replace("_ghg_tco2e", ""),
        "total_ghg_tco2e": sector_total,
        "percentage_of_all_city_totals": (
            sector_total / overall_total * 100
        )
    })

sector_df = pd.DataFrame(sector_summary)

# Rank cities by total emissions
df = df.sort_values(
    "total_ghg_tco2e",
    ascending=False
)

# Save analysis results
city_output = OUTPUT_DIR / "city_environment_analysis.csv"
sector_output = OUTPUT_DIR / "sector_environment_analysis.csv"

df.to_csv(city_output, index=False)
sector_df.to_csv(sector_output, index=False)

print("========== ECOTWIN ENVIRONMENTAL ANALYSIS ==========")

print("\nCity emissions ranking:")

for _, row in df.iterrows():
    print(
        f"{row['city']}: "
        f"{row['total_ghg_tco2e']:,.2f} tonnes CO2e"
    )

print("\nHighest emission sector by city:")

for _, row in df.iterrows():
    print(
        f"{row['city']}: "
        f"{row['highest_emission_sector']}"
    )

print("\nSector contribution analysis:")
print(
    sector_df.to_string(
        index=False,
        formatters={
            "total_ghg_tco2e": "{:,.2f}".format,
            "percentage_of_all_city_totals": "{:.2f}%".format
        }
    )
)

print("\nAnalysis files created:")
print(city_output)
print(sector_output)

print("\nEnvironmental analysis completed!")
