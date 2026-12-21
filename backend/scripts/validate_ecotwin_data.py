
"""
EcoTwin - Day 8
Semantic Data Validation

Checks:
1. Weather measurement ranges
2. Expected hourly observations per city
3. Timestamp consistency
4. Cyclical feature ranges
5. RL city indicator validity
6. Emissions data consistency
7. Derived emission metrics
8. Sector percentage consistency

Original datasets remain unchanged.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ==========================================
# PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "backend" / "data" / "processed"

RESULTS = ROOT / "backend" / "results"

RESULTS.mkdir(parents=True, exist_ok=True)


# ==========================================
# VALIDATION REPORT
# ==========================================

checks = []


def add_check(name, passed, details):

    checks.append({
        "check": name,
        "status": "PASS" if passed else "REVIEW",
        "details": str(details)
    })

    symbol = "PASS" if passed else "REVIEW"

    print(f"[{symbol}] {name}: {details}")


# ==========================================
# WEATHER VALIDATION
# ==========================================

def validate_weather():

    print("\nWEATHER DATA VALIDATION")

    file = DATA / "cleaned_weather_2025.csv"

    df = pd.read_csv(file)

    # Temperature range

    valid = df["temperature_c"].between(
        -90, 60
    ).all()

    add_check(
        "Temperature range",
        valid,
        "Expected physical range: -90 to 60 Celsius"
    )

    # Humidity

    valid = df["humidity_percent"].between(
        0, 100
    ).all()

    add_check(
        "Humidity range",
        valid,
        "Humidity must be between 0 and 100 percent"
    )

    # Precipitation

    valid = (
        df["precipitation_mm"] >= 0
    ).all()

    add_check(
        "Precipitation range",
        valid,
        "Precipitation cannot be negative"
    )

    # Wind speed

    valid = (
        df["wind_speed_kmh"] >= 0
    ).all()

    add_check(
        "Wind speed range",
        valid,
        "Wind speed cannot be negative"
    )

    # Coordinates

    valid = (
        df["latitude"].between(-90, 90).all()
        and df["longitude"].between(-180, 180).all()
    )

    add_check(
        "Geographic coordinates",
        valid,
        "Latitude and longitude must be geographically valid"
    )

    # Hour

    valid = df["hour"].between(
        0, 23
    ).all()

    add_check(
        "Hour values",
        valid,
        "Hour must be between 0 and 23"
    )

    # Month

    valid = df["month"].between(
        1, 12
    ).all()

    add_check(
        "Month values",
        valid,
        "Month must be between 1 and 12"
    )

    # Day of year

    valid = df["day_of_year"].between(
        1, 365
    ).all()

    add_check(
        "Day of year",
        valid,
        "2025 is a non-leap year: day 1 to 365"
    )

    # City observation counts

    city_counts = df.groupby("city").size()

    valid = (
        len(city_counts) == 6
        and (city_counts == 8760).all()
    )

    add_check(
        "Hourly city coverage",
        valid,
        f"Cities: {len(city_counts)}, "
        f"Observations per city: {city_counts.to_dict()}"
    )

    # Timestamp coverage

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    valid = (
        df["timestamp"].notna().all()
        and df["timestamp"].dt.year.eq(2025).all()
    )

    add_check(
        "Timestamp validity",
        valid,
        "All timestamps must belong to 2025"
    )

    # Unique city timestamp pairs

    duplicate_pairs = df.duplicated(
        subset=["city", "timestamp"]
    ).sum()

    add_check(
        "City timestamp uniqueness",
        duplicate_pairs == 0,
        f"Duplicate city timestamp pairs: {duplicate_pairs}"
    )

    # Cyclical features

    for column in [
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos"
    ]:

        valid = df[column].between(
            -1.000001, 1.000001
        ).all()

        add_check(
            f"{column} range",
            valid,
            "Cyclical encoding must lie between -1 and 1"
        )

    # Check cyclical feature formulas

    expected_hour_sin = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    expected_hour_cos = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    expected_day_sin = np.sin(
        2 * np.pi * df["day_of_year"] / 365
    )

    expected_day_cos = np.cos(
        2 * np.pi * df["day_of_year"] / 365
    )

    formula_checks = {

        "hour_sin": expected_hour_sin,

        "hour_cos": expected_hour_cos,

        "day_sin": expected_day_sin,

        "day_cos": expected_day_cos

    }

    for column, expected in formula_checks.items():

        error = np.abs(
            df[column].to_numpy() - expected.to_numpy()
        ).max()

        add_check(
            f"{column} formula",
            error < 1e-5,
            f"Maximum absolute error: {error:.8f}"
        )


# ==========================================
# RL DATA VALIDATION
# ==========================================

def validate_rl():

    print("\nRL DATA VALIDATION")

    file = DATA / "rl_observations_2025.csv"

    df = pd.read_csv(file)

    city_columns = [
        column for column in df.columns
        if column.startswith("city_")
    ]

    city_matrix = df[city_columns]

    valid_binary = city_matrix.isin(
        [0, 1]
    ).all().all()

    add_check(
        "RL city indicators are binary",
        valid_binary,
        "City indicator values must be 0 or 1"
    )

    row_sums = city_matrix.sum(axis=1)

    valid_one_hot = (
        row_sums == 1
    ).all()

    add_check(
        "RL city one-hot encoding",
        valid_one_hot,
        "Exactly one city indicator should be active per row"
    )

    weather_columns = [
        "temperature_c",
        "humidity_percent",
        "precipitation_mm",
        "wind_speed_kmh",
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos"
    ]

    weather = pd.read_csv(
        DATA / "cleaned_weather_2025.csv"
    )

    rl = pd.read_csv(
        DATA / "rl_observations_2025.csv"
    )

    # Compare weather values by city and timestamp

    merged = weather.merge(
        rl,
        on=["timestamp", "city"],
        suffixes=("_weather", "_rl"),
        how="outer",
        indicator=True
    )

    valid_rows = (
        merged["_merge"] == "both"
    ).all()

    add_check(
        "Weather and RL row alignment",
        valid_rows,
        f"Matched rows: {(merged['_merge'] == 'both').sum()}, "
        f"Total rows: {len(merged)}"
    )

    for column in weather_columns:

        left = merged[f"{column}_weather"]

        right = merged[f"{column}_rl"]

        error = np.abs(
            left.to_numpy() - right.to_numpy()
        ).max()

        add_check(
            f"RL {column} consistency",
            error < 1e-5,
            f"Maximum difference: {error:.8f}"
        )


# ==========================================
# EMISSIONS VALIDATION
# ==========================================

def validate_emissions():

    print("\nEMISSIONS DATA VALIDATION")

    city_file = DATA / "city_environment_analysis.csv"

    edgar_file = DATA / "edgar_city_ghg_2024.csv"

    sector_file = DATA / "sector_environment_analysis.csv"

    city = pd.read_csv(city_file)

    edgar = pd.read_csv(edgar_file)

    sector = pd.read_csv(sector_file)

    emission_columns = [

        "agriculture_ghg_tco2e",

        "energy_ghg_tco2e",

        "industry_ghg_tco2e",

        "international_ghg_tco2e",

        "residential_ghg_tco2e",

        "transport_ghg_tco2e",

        "waste_ghg_tco2e"

    ]

    # Negative emission values

    valid = (
        city[emission_columns] >= 0
    ).all().all()

    add_check(
        "Non-negative city emissions",
        valid,
        "Emission values must not be negative"
    )

    # Total emissions from sectors

    calculated_total = city[
        emission_columns
    ].sum(axis=1)

    difference = np.abs(
        calculated_total
        - city["total_ghg_tco2e"]
    )

    valid = (
        difference < 1.0
    ).all()

    add_check(
        "City emissions total consistency",
        valid,
        f"Maximum absolute difference: "
        f"{difference.max():.4f} tCO2e"
    )

    # Population and area

    valid = (
        (city["population"] > 0).all()
        and (city["area_km2"] > 0).all()
    )

    add_check(
        "City population and area",
        valid,
        "Population and area must be positive"
    )

    # Per-person emissions

    calculated_per_person = (
        city["total_ghg_tco2e"]
        / city["population"]
    )

    difference = np.abs(
        calculated_per_person
        - city["ghg_per_person_tco2e"]
    )

    valid = (
        difference < 1e-5
    ).all()

    add_check(
        "Per-person emissions consistency",
        valid,
        f"Maximum difference: {difference.max():.8f}"
    )

    # Per-area emissions

    calculated_per_area = (
        city["total_ghg_tco2e"]
        / city["area_km2"]
    )

    difference = np.abs(
        calculated_per_area
        - city["ghg_per_km2_tco2e"]
    )

    valid = (
        difference < 1e-5
    ).all()

    add_check(
        "Per-area emissions consistency",
        valid,
        f"Maximum difference: {difference.max():.8f}"
    )

    # EDGAR and city sector data consistency

    merged = city.merge(
        edgar,
        on="city",
        suffixes=("_city", "_edgar"),
        how="outer",
        indicator=True
    )

    valid_rows = (
        merged["_merge"] == "both"
    ).all()

    add_check(
        "City and EDGAR records alignment",
        valid_rows,
        f"Matched records: "
        f"{(merged['_merge'] == 'both').sum()}"
    )

    for column in emission_columns:

        left = merged[f"{column}_city"]

        right = merged[f"{column}_edgar"]

        difference = np.abs(
            left.to_numpy() - right.to_numpy()
        )

        valid = (
            difference < 1.0
        ).all()

        add_check(
            f"EDGAR {column} consistency",
            valid,
            f"Maximum difference: "
            f"{difference.max():.4f}"
        )

    # Sector percentages

    percentage_sum = sector[
        "percentage_of_all_city_totals"
    ].sum()

    add_check(
        "Sector percentage total",
        abs(percentage_sum - 100) < 0.1,
        f"Percentage sum: {percentage_sum:.4f}%"
    )


# ==========================================
# MAIN
# ==========================================

def main():

    validate_weather()

    validate_rl()

    validate_emissions()

    passed = sum(
        item["status"] == "PASS"
        for item in checks
    )

    reviewed = sum(
        item["status"] == "REVIEW"
        for item in checks
    )

    report = {

        "project": "EcoTwin",

        "day": 8,

        "validation_type": "Semantic Data Validation",

        "total_checks": len(checks),

        "passed": passed,

        "review_required": reviewed,

        "checks": checks

    }

    report_path = (
        RESULTS / "semantic_validation_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    summary = pd.DataFrame(checks)

    summary_path = (
        RESULTS / "semantic_validation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 60)

    print("ECOTWIN SEMANTIC VALIDATION SUMMARY")

    print("=" * 60)

    print(f"Total checks: {len(checks)}")

    print(f"Passed: {passed}")

    print(f"Review required: {reviewed}")

    print(f"\nJSON report: {report_path}")

    print(f"CSV report: {summary_path}")

    print("\nDay 8 semantic validation completed.")


if __name__ == "__main__":

    main()
