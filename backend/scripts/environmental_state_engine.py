
"""
EcoTwin - Day 10
Environmental State Intelligence Engine

Reads the Day 9 engineered weather dataset and generates:
1. Environmental condition classifications
2. Combined environmental states
3. State transitions per city
4. City-level and overall state statistics
5. JSON report and CSV validation summary

This script does not modify Day 9 datasets or existing ML/RL models.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "backend"
    / "data"
    / "processed"
    / "weather_features_2025.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "backend"
    / "data"
    / "processed"
    / "environmental_states_2025.csv"
)

RESULTS_DIR = PROJECT_ROOT / "backend" / "results"

REPORT_FILE = RESULTS_DIR / "environmental_state_report.json"

SUMMARY_FILE = RESULTS_DIR / "environmental_state_summary.csv"


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_ROWS = 52560
EXPECTED_CITIES = 6

REQUIRED_COLUMNS = [
    "timestamp",
    "city",
    "country",
    "temperature_c",
    "humidity_percent",
    "precipitation_mm",
    "wind_speed_kmh",
]

NUMERIC_COLUMNS = [
    "temperature_c",
    "humidity_percent",
    "precipitation_mm",
    "wind_speed_kmh",
]

# Transparent rule-based classification thresholds.
# These are project rules, not thresholds learned from a model.

TEMPERATURE_THRESHOLDS = {
    "cool_below_c": 18.0,
    "comfortable_below_c": 27.0,
    "warm_below_c": 32.0,
}

HUMIDITY_THRESHOLDS = {
    "normal_below_percent": 60.0,
    "humid_below_percent": 80.0,
}

RAIN_THRESHOLDS = {
    "dry_below_mm": 0.1,
    "light_below_mm": 2.0,
    "heavy_at_or_above_mm": 10.0,
}

WIND_THRESHOLDS = {
    "calm_below_kmh": 15.0,
    "breezy_below_kmh": 30.0,
    "windy_at_or_above_kmh": 40.0,
}


# ============================================================
# HELPERS
# ============================================================

def safe_json_value(value):
    """Convert NumPy and pandas values into JSON-compatible values."""

    if isinstance(value, dict):
        return {
            str(key): safe_json_value(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [safe_json_value(item) for item in value]

    if isinstance(value, tuple):
        return [safe_json_value(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if pd.isna(value):
        return None

    return value


def add_check(checks, name, passed, details):
    """Record a validation result."""

    checks.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": str(details),
    })


def require_columns(df):
    """Verify that required input fields exist."""

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required input columns are missing: {missing}"
        )


# ============================================================
# ENVIRONMENTAL CONDITION CLASSIFIERS
# ============================================================

def classify_temperature(value):
    if value < TEMPERATURE_THRESHOLDS["cool_below_c"]:
        return "cool"

    if value < TEMPERATURE_THRESHOLDS["comfortable_below_c"]:
        return "comfortable"

    if value < TEMPERATURE_THRESHOLDS["warm_below_c"]:
        return "warm"

    return "hot"


def classify_humidity(value):
    if value < HUMIDITY_THRESHOLDS["normal_below_percent"]:
        return "normal"

    if value < HUMIDITY_THRESHOLDS["humid_below_percent"]:
        return "humid"

    return "very_humid"


def classify_rain(value):
    if value < RAIN_THRESHOLDS["dry_below_mm"]:
        return "dry"

    if value < RAIN_THRESHOLDS["light_below_mm"]:
        return "light_rain"

    if value < RAIN_THRESHOLDS["heavy_at_or_above_mm"]:
        return "moderate_rain"

    return "heavy_rain"


def classify_wind(value):
    if value < WIND_THRESHOLDS["calm_below_kmh"]:
        return "calm"

    if value < WIND_THRESHOLDS["breezy_below_kmh"]:
        return "breezy"

    if value < WIND_THRESHOLDS["windy_at_or_above_kmh"]:
        return "strong_wind"

    return "very_windy"


# ============================================================
# COMBINED ENVIRONMENTAL STATE
# ============================================================

def classify_environment(row):
    """
    Returns an interpretable state and severity score.

    State definitions:
    favorable = no significant rule-based stress indicators
    moderate  = one or more elevated environmental indicators
    severe    = one or more high-impact rule-based indicators

    The rules are intentionally transparent and configurable.
    """

    temperature = row["temperature_c"]
    humidity = row["humidity_percent"]
    rain = row["precipitation_mm"]
    wind = row["wind_speed_kmh"]

    severe_reasons = []
    moderate_reasons = []

    # High temperature stress.
    if temperature >= 38:
        severe_reasons.append("extreme_heat")
    elif temperature >= 35:
        severe_reasons.append("high_heat")
    elif temperature >= 32:
        moderate_reasons.append("hot_temperature")
    elif temperature >= 30:
        moderate_reasons.append("warm_temperature")

    # Humidity stress.
    if humidity >= 90 and temperature >= 30:
        severe_reasons.append("high_heat_humidity")
    elif humidity >= 85:
        moderate_reasons.append("very_high_humidity")
    elif humidity >= 75:
        moderate_reasons.append("high_humidity")

    # Rain conditions.
    if rain >= 25:
        severe_reasons.append("extreme_rainfall")
    elif rain >= 10:
        severe_reasons.append("heavy_rainfall")
    elif rain >= 2:
        moderate_reasons.append("rainfall")

    # Wind conditions.
    if wind >= 60:
        severe_reasons.append("extreme_wind")
    elif wind >= 40:
        severe_reasons.append("strong_wind")
    elif wind >= 25:
        moderate_reasons.append("high_wind")

    # Combined state.
    if severe_reasons:
        state = "severe"
        severity_score = 2
    elif moderate_reasons:
        state = "moderate"
        severity_score = 1
    else:
        state = "favorable"
        severity_score = 0

    reasons = severe_reasons + moderate_reasons

    if not reasons:
        reasons = ["no_threshold_triggered"]

    return pd.Series({
        "environmental_state": state,
        "severity_score": severity_score,
        "state_reason": "|".join(reasons),
    })


# ============================================================
# PROCESSING PIPELINE
# ============================================================

def main():
    print("=" * 65)
    print("ECOTWIN DAY 10 - ENVIRONMENTAL STATE INTELLIGENCE ENGINE")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Day 9 input dataset not found:\n{INPUT_FILE}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/8] Loading Day 9 engineered dataset...")

    df = pd.read_csv(INPUT_FILE)

    original_rows = len(df)
    original_columns = list(df.columns)

    print(f"Loaded rows: {original_rows:,}")
    print(f"Loaded columns: {len(original_columns)}")

    print("\n[2/8] Checking required columns...")

    require_columns(df)

    # Parse timestamps.
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    # Convert required environmental values to numeric.
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Input dataset contains invalid timestamps."
        )

    if df[NUMERIC_COLUMNS].isna().any().any():
        raise ValueError(
            "Required environmental values contain missing or "
            "invalid values. Resolve these in the source dataset."
        )

    print("\n[3/8] Classifying individual environmental indicators...")

    df["temperature_condition"] = df["temperature_c"].apply(
        classify_temperature
    )

    df["humidity_condition"] = df["humidity_percent"].apply(
        classify_humidity
    )

    df["rain_condition"] = df["precipitation_mm"].apply(
        classify_rain
    )

    df["wind_condition"] = df["wind_speed_kmh"].apply(
        classify_wind
    )

    print("\n[4/8] Generating combined environmental states...")

    state_results = df.apply(
        classify_environment,
        axis=1,
    )

    df = pd.concat(
        [df, state_results],
        axis=1,
    )

    # Build an interpretable state label.
    df["environmental_state_label"] = (
        df["environmental_state"]
        .str.upper()
    )

    print("\n[5/8] Tracking state transitions per city...")

    df = df.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    df["previous_environmental_state"] = (
        df.groupby("city")["environmental_state"]
        .shift(1)
    )

    df["state_changed"] = (
        df["environmental_state"]
        != df["previous_environmental_state"]
    )

    # The first record of each city has no previous state.
    df["state_changed"] = df["state_changed"].where(
        df["previous_environmental_state"].notna(),
        False,
    )

    df["state_transition"] = (
        df["previous_environmental_state"].fillna("START")
        + "->"
        + df["environmental_state"]
    )

    print("\n[6/8] Running validation checks...")

    checks = []

    add_check(
        checks,
        "Input dataset loaded",
        INPUT_FILE.exists(),
        f"Input: {INPUT_FILE.name}",
    )

    add_check(
        checks,
        "Required columns present",
        all(column in df.columns for column in REQUIRED_COLUMNS),
        f"Required columns: {len(REQUIRED_COLUMNS)}",
    )

    add_check(
        checks,
        "Original row count preserved",
        len(df) == original_rows,
        f"Original={original_rows}, processed={len(df)}",
    )

    add_check(
        checks,
        "Expected Day 9 row count",
        len(df) == EXPECTED_ROWS,
        f"Expected={EXPECTED_ROWS}, actual={len(df)}",
    )

    city_count = df["city"].nunique()

    add_check(
        checks,
        "Expected city count",
        city_count == EXPECTED_CITIES,
        f"Expected={EXPECTED_CITIES}, actual={city_count}",
    )

    add_check(
        checks,
        "Timestamp validity",
        df["timestamp"].notna().all(),
        f"Invalid timestamps: {df['timestamp'].isna().sum()}",
    )

    add_check(
        checks,
        "Environmental input completeness",
        not df[NUMERIC_COLUMNS].isna().any().any(),
        f"Missing numeric values: {int(df[NUMERIC_COLUMNS].isna().sum().sum())}",
    )

    add_check(
        checks,
        "Environmental input infinity check",
        not np.isinf(df[NUMERIC_COLUMNS].to_numpy()).any(),
        "Infinite environmental values must not exist.",
    )

    valid_states = {"favorable", "moderate", "severe"}

    add_check(
        checks,
        "Environmental state validity",
        set(df["environmental_state"].unique()).issubset(valid_states),
        f"Observed states: {sorted(df['environmental_state'].unique())}",
    )

    add_check(
        checks,
        "Severity score validity",
        set(df["severity_score"].unique()).issubset({0, 1, 2}),
        f"Observed scores: {sorted(df['severity_score'].unique())}",
    )

    add_check(
        checks,
        "Temperature condition completeness",
        df["temperature_condition"].notna().all(),
        "Temperature classifications present.",
    )

    add_check(
        checks,
        "Humidity condition completeness",
        df["humidity_condition"].notna().all(),
        "Humidity classifications present.",
    )

    add_check(
        checks,
        "Rain condition completeness",
        df["rain_condition"].notna().all(),
        "Rain classifications present.",
    )

    add_check(
        checks,
        "Wind condition completeness",
        df["wind_condition"].notna().all(),
        "Wind classifications present.",
    )

    city_hour_duplicates = df.duplicated(
        subset=["city", "timestamp"]
    ).sum()

    add_check(
        checks,
        "City timestamp uniqueness",
        city_hour_duplicates == 0,
        f"Duplicate city/timestamp pairs: {city_hour_duplicates}",
    )

    # State transitions are allowed to start with START.
    add_check(
        checks,
        "State transition completeness",
        df["state_transition"].notna().all(),
        "Every row has a transition label.",
    )

    # Check chronological ordering independently for each city.
    ordered = True

    for city, city_df in df.groupby("city"):
        if not city_df["timestamp"].is_monotonic_increasing:
            ordered = False
            break

    add_check(
        checks,
        "City chronological ordering",
        ordered,
        "Records are chronological within each city.",
    )

    print("\n[7/8] Creating state statistics and reports...")

    overall_distribution = (
        df["environmental_state"]
        .value_counts()
        .to_dict()
    )

    overall_percentages = (
        df["environmental_state"]
        .value_counts(normalize=True)
        .mul(100)
        .round(3)
        .to_dict()
    )

    city_distribution = {}

    for city, city_df in df.groupby("city"):
        city_distribution[city] = {
            "records": int(len(city_df)),
            "state_counts": safe_json_value(
                city_df["environmental_state"]
                .value_counts()
                .to_dict()
            ),
            "state_percentages": safe_json_value(
                city_df["environmental_state"]
                .value_counts(normalize=True)
                .mul(100)
                .round(3)
                .to_dict()
            ),
            "state_transitions": int(
                city_df["state_changed"].sum()
            ),
            "mean_temperature_c": round(
                float(city_df["temperature_c"].mean()),
                3,
            ),
            "mean_humidity_percent": round(
                float(city_df["humidity_percent"].mean()),
                3,
            ),
            "total_precipitation_mm": round(
                float(city_df["precipitation_mm"].sum()),
                3,
            ),
            "mean_wind_speed_kmh": round(
                float(city_df["wind_speed_kmh"].mean()),
                3,
            ),
        }

    transition_counts = (
        df.loc[df["state_changed"]]
        ["state_transition"]
        .value_counts()
        .to_dict()
    )

    report = {
        "project": "EcoTwin",
        "day": 10,
        "pipeline": "Environmental State Intelligence Engine",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "original_rows": int(original_rows),
        "processed_rows": int(len(df)),
        "rows_preserved": bool(len(df) == original_rows),
        "original_column_count": int(len(original_columns)),
        "output_column_count": int(len(df.columns)),
        "city_count": int(city_count),
        "cities": sorted(df["city"].unique().tolist()),
        "timestamp_start": str(df["timestamp"].min()),
        "timestamp_end": str(df["timestamp"].max()),
        "classification_method": "Transparent rule-based classification",
        "thresholds": {
            "temperature": TEMPERATURE_THRESHOLDS,
            "humidity": HUMIDITY_THRESHOLDS,
            "rain": RAIN_THRESHOLDS,
            "wind": WIND_THRESHOLDS,
        },
        "environmental_state_definitions": {
            "favorable": "No configured moderate or severe rule triggered.",
            "moderate": "One or more moderate environmental rules triggered.",
            "severe": "One or more severe environmental rules triggered.",
        },
        "overall_state_counts": safe_json_value(
            overall_distribution
        ),
        "overall_state_percentages": safe_json_value(
            overall_percentages
        ),
        "city_state_distribution": safe_json_value(
            city_distribution
        ),
        "state_transition_counts": safe_json_value(
            transition_counts
        ),
        "total_state_transitions": int(
            df["state_changed"].sum()
        ),
        "total_checks": int(len(checks)),
        "passed": int(
            sum(check["status"] == "PASS" for check in checks)
        ),
        "failed": int(
            sum(check["status"] == "FAIL" for check in checks)
        ),
        "review_required": int(
            sum(check["status"] == "FAIL" for check in checks)
        ),
        "checks": checks,
    }

    print("\n[8/8] Saving generated datasets and reports...")

    # Preserve original Day 9 data and write only new Day 10 outputs.
    df["timestamp"] = df["timestamp"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            safe_json_value(report),
            file,
            indent=4,
            ensure_ascii=False,
        )

    pd.DataFrame(checks).to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 65)
    print("DAY 10 PROCESSING COMPLETED")
    print("=" * 65)

    print(f"Input rows:       {original_rows:,}")
    print(f"Output rows:      {len(df):,}")
    print(f"Cities:           {city_count}")
    print(f"Output columns:   {len(df.columns)}")
    print(f"Validation:       {report['passed']}/{report['total_checks']} passed")
    print(f"Failed checks:    {report['failed']}")

    print("\nEnvironmental state distribution:")

    for state in ["favorable", "moderate", "severe"]:
        count = overall_distribution.get(state, 0)
        percentage = overall_percentages.get(state, 0.0)

        print(
            f"  {state:<12} {count:>8,} "
            f"({percentage:>6.3f}%)"
        )

    print("\nGenerated files:")
    print(f"  Dataset: {OUTPUT_FILE}")
    print(f"  Report:  {REPORT_FILE}")
    print(f"  Summary: {SUMMARY_FILE}")

    if report["failed"] > 0:
        print("\nWARNING: Some validation checks failed.")
        print("Inspect the JSON report before using these outputs.")

        sys.exit(1)

    print("\nAll validation checks passed.")


if __name__ == "__main__":
    try:
        main()

    except Exception as error:
        print("\nDAY 10 PIPELINE FAILED")
        print(f"Error: {error}")

        traceback.print_exc()

        sys.exit(1)
