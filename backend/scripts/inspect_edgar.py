
from openpyxl import load_workbook
from pathlib import Path
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "backend" / "data" / "external"
    / "emissions" / "EDGAR_GHG_AP_by_UCDB_2026.xlsx"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "backend" / "data" / "processed"
    / "edgar_city_ghg_2024.csv"
)

target_cities = {
    ("Chennai", "India"),
    ("London", "United Kingdom"),
    ("New Delhi", "India"),
    ("New York City", "United States"),
    ("Tokyo", "Japan"),
    ("Singapore", "Singapore")
}

sectors = [
    "Agriculture",
    "Energy",
    "Industry",
    "International",
    "Residential",
    "Transport",
    "Waste"
]

workbook = load_workbook(
    INPUT_FILE,
    read_only=True,
    data_only=True
)

sheet = workbook["EDGAR_GHG_AP_by_city_2025"]

headers = [
    cell.value
    for cell in next(sheet.iter_rows(min_row=1, max_row=1))
]

sector_columns = {
    sector: headers.index(
        f"EMI_GWP_100_AR5_GHG_{sector}_2024"
    )
    for sector in sectors
}

output_rows = []

for row in sheet.iter_rows(min_row=2, values_only=True):
    city = row[1]
    country = row[2]

    if (city, country) not in target_cities:
        continue

    record = {
        "city_id": row[0],
        "city": city,
        "country": country,
        "area_km2": row[3],
        "population": row[4],
        "development_classification": row[5],
        "ipcc_region": row[6],
        "year": 2024
    }

    for sector, index in sector_columns.items():
        record[f"{sector.lower()}_ghg_tco2e"] = row[index]

    output_rows.append(record)

workbook.close()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=output_rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(output_rows)

print("EDGAR extraction completed!")
print("Cities extracted:", len(output_rows))
print("Output file:", OUTPUT_FILE)
print("Total columns:", len(output_rows[0]))
