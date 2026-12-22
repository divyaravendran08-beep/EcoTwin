
"""
EcoTwin - Day 9
Advanced Environmental Feature Engineering Pipeline

Features:
1. Strict input schema validation
2. Timestamp and numeric integrity checks
3. Chronological city-wise processing
4. Weather lag features
5. Past-only rolling statistics
6. Temperature trend and delta features
7. Feature engineering audit report
8. Reproducible feature schema export

Original datasets are never modified.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "cleaned_weather_2025.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
)

RESULTS_DIR = (
    BASE_DIR
    / "results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "weather_features_2025.csv"
)

SCHEMA_FILE = (
    RESULTS_DIR
    / "weather_feature_schema.json"
)

REPORT_FILE = (
    RESULTS_DIR
    / "feature_engineering_report.json"
)

SUMMARY_FILE = (
    RESULTS_DIR
    / "feature_engineering_summary.csv"
)


# ============================================================
# REQUIRED INPUT SCHEMA
# ============================================================

REQUIRED_COLUMNS = [
    "timestamp",
    "city",
    "country",
    "latitude",
    "longitude",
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
]

NUMERIC_COLUMNS = [
    "latitude",
    "longitude",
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
]


# ============================================================
# AUDIT SYSTEM
# ============================================================

audit_checks = []


def add_check(name, passed, details):

    audit_checks.append({
        "check": name,
        "status": "PASS" if passed else "REVIEW",
        "details": str(details),
    })

    status = "PASS" if passed else "REVIEW"

    print(f"[{status}] {name}: {details}")


# ============================================================
# LOAD AND VALIDATE INPUT
# ============================================================

def load_dataset():

    print("\n" + "=" * 65)
    print("ECOTWIN DAY 9 - FEATURE ENGINEERING")
    print("=" * 65)

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    original_rows = len(df)

    print("\nInput dataset:")
    print(INPUT_FILE)

    print("Original rows:", original_rows)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    add_check(
        "Required input columns",
        len(missing_columns) == 0,
        f"Missing columns: {missing_columns}",
    )

    if missing_columns:

        raise ValueError(
            "Dataset is missing required columns: "
            + str(missing_columns)
        )

    # Timestamp conversion

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    invalid_timestamps = int(
        df["timestamp"].isna().sum()
    )

    add_check(
        "Timestamp integrity",
        invalid_timestamps == 0,
        f"Invalid timestamps: {invalid_timestamps}",
    )

    if invalid_timestamps:

        raise ValueError(
            "Input contains invalid timestamps. "
            "Resolve these before feature generation."
        )

    # City validation

    df["city"] = df["city"].astype("string").str.strip()

    invalid_cities = int(
        df["city"].isna().sum()
        + df["city"].eq("").sum()
    )

    add_check(
        "City name integrity",
        invalid_cities == 0,
        f"Invalid city labels: {invalid_cities}",
    )

    if invalid_cities:

        raise ValueError(
            "Dataset contains missing or empty city labels."
        )

    # Numeric conversion

    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    invalid_numeric = int(
        df[NUMERIC_COLUMNS].isna().sum().sum()
    )

    add_check(
        "Numeric feature integrity",
        invalid_numeric == 0,
        f"Missing or invalid numeric cells: {invalid_numeric}",
    )

    if invalid_numeric:

        raise ValueError(
            "Input has invalid numeric values. "
            "Clean the source dataset before proceeding."
        )

    # Infinite values

    numeric_array = df[NUMERIC_COLUMNS].to_numpy(
        dtype=float
    )

    infinite_values = int(
        np.isinf(numeric_array).sum()
    )

    add_check(
        "Infinite numeric values",
        infinite_values == 0,
        f"Infinite values found: {infinite_values}",
    )

    if infinite_values:

        raise ValueError(
            "Infinite numeric values found in source dataset."
        )

    # Duplicate city/timestamp pairs

    duplicate_count = int(
        df.duplicated(
            subset=["city", "timestamp"]
        ).sum()
    )

    add_check(
        "City timestamp uniqueness",
        duplicate_count == 0,
        f"Duplicate pairs: {duplicate_count}",
    )

    if duplicate_count:

        raise ValueError(
            "Duplicate city/timestamp records found. "
            "Resolve duplicates before feature generation."
        )

    # Sort chronologically

    df = df.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    add_check(
        "Chronological ordering",
        df.equals(
            df.sort_values(
                ["city", "timestamp"]
            ).reset_index(drop=True)
        ),
        "Rows sorted by city and timestamp",
    )

    return df, original_rows


# ============================================================
# TIME CONTINUITY AUDIT
# ============================================================

def audit_time_continuity(df):

    print("\nTIME CONTINUITY AUDIT")

    time_difference = (
        df.groupby("city")["timestamp"]
        .diff()
    )

    gaps = time_difference[
        time_difference > pd.Timedelta(hours=1)
    ]

    irregular_intervals = time_difference[
        time_difference.notna()
        & (
            time_difference
            != pd.Timedelta(hours=1)
        )
    ]

    add_check(
        "Hourly timestamp continuity",
        len(irregular_intervals) == 0,
        f"Irregular intervals: {len(irregular_intervals)}",
    )

    add_check(
        "Missing hourly intervals",
        len(gaps) == 0,
        f"Detected gaps: {len(gaps)}",
    )

    city_counts = (
        df.groupby("city")
        .size()
        .to_dict()
    )

    print("\nRecords per city:")

    for city, count in city_counts.items():

        print(f"{city}: {count}")

    return {
        "records_per_city": city_counts,
        "irregular_intervals": int(
            len(irregular_intervals)
        ),
        "missing_hour_gaps": int(len(gaps)),
    }


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def engineer_features(df):

    print("\nGENERATING ENVIRONMENTAL FEATURES")

    result = df.copy()

    grouped = result.groupby(
        "city",
        sort=False,
    )

    # --------------------------------------------------------
    # WEATHER LAG FEATURES
    # --------------------------------------------------------

    for column in [
        "temperature_c",
        "humidity_percent",
        "precipitation_mm",
        "wind_speed_kmh",
    ]:

        for lag in [1, 3, 6, 24]:

            feature_name = (
                f"{column}_lag_{lag}h"
            )

            result[feature_name] = (
                grouped[column]
                .shift(lag)
            )

    print("Lag features created.")

    # --------------------------------------------------------
    # PAST-ONLY ROLLING STATISTICS
    # --------------------------------------------------------

    # Shift by one observation before rolling.
    # This prevents current-hour measurements
    # from leaking into historical rolling features.

    for city, indices in result.groupby(
        "city",
        sort=False,
    ).groups.items():

        city_data = result.loc[indices]

        previous_temperature = (
            city_data["temperature_c"]
            .shift(1)
        )

        previous_humidity = (
            city_data["humidity_percent"]
            .shift(1)
        )

        previous_precipitation = (
            city_data["precipitation_mm"]
            .shift(1)
        )

        # Temperature historical means

        result.loc[
            indices,
            "temperature_rolling_mean_3h",
        ] = (
            previous_temperature
            .rolling(
                window=3,
                min_periods=3,
            )
            .mean()
            .to_numpy()
        )

        result.loc[
            indices,
            "temperature_rolling_mean_24h",
        ] = (
            previous_temperature
            .rolling(
                window=24,
                min_periods=24,
            )
            .mean()
            .to_numpy()
        )

        # Temperature historical standard deviation

        result.loc[
            indices,
            "temperature_rolling_std_24h",
        ] = (
            previous_temperature
            .rolling(
                window=24,
                min_periods=24,
            )
            .std()
            .to_numpy()
        )

        # Humidity historical mean

        result.loc[
            indices,
            "humidity_rolling_mean_24h",
        ] = (
            previous_humidity
            .rolling(
                window=24,
                min_periods=24,
            )
            .mean()
            .to_numpy()
        )

        # Previous 24-hour precipitation total

        result.loc[
            indices,
            "precipitation_rolling_sum_24h",
        ] = (
            previous_precipitation
            .rolling(
                window=24,
                min_periods=24,
            )
            .sum()
            .to_numpy()
        )

    print("Past-only rolling features created.")

    # --------------------------------------------------------
    # TEMPERATURE TREND FEATURES
    # --------------------------------------------------------

    result["temperature_change_1h"] = (
        result["temperature_c"]
        - result["temperature_c_lag_1h"]
    )

    result["temperature_change_24h"] = (
        result["temperature_c"]
        - result["temperature_c_lag_24h"]
    )

    print("Temperature trend features created.")

    # --------------------------------------------------------
    # ADDITIONAL CALENDAR FEATURES
    # --------------------------------------------------------

    result["day_of_week"] = (
        result["timestamp"].dt.day_of_week
    )

    result["is_weekend"] = (
        result["day_of_week"] >= 5
    ).astype(int)

    result["quarter"] = (
        result["timestamp"].dt.quarter
    )

    result["hour_sin"] = np.sin(
        2 * np.pi
        * result["timestamp"].dt.hour
        / 24
    )

    result["hour_cos"] = np.cos(
        2 * np.pi
        * result["timestamp"].dt.hour
        / 24
    )

    print("Calendar features created.")

    return result


# ============================================================
# FEATURE VALIDATION
# ============================================================

def validate_features(df):

    print("\nFEATURE VALIDATION")

    feature_columns = [
        column
        for column in df.columns
        if "_lag_" in column
        or "rolling_" in column
        or "temperature_change_" in column
        or column in [
            "day_of_week",
            "is_weekend",
            "quarter",
        ]
    ]

    # Missing values are expected for early lag windows.

    missing_counts = (
        df[feature_columns]
        .isna()
        .sum()
        .to_dict()
    )

    unexpected_missing = []

    for column in feature_columns:

        missing = int(
            df[column].isna().sum()
        )

        if missing == len(df):

            unexpected_missing.append(column)

    add_check(
        "Feature generation completeness",
        len(unexpected_missing) == 0,
        f"Entirely missing features: {unexpected_missing}",
    )

    # Numeric integrity

    numeric_features = df[
        feature_columns
    ].select_dtypes(
        include=[np.number]
    )

    infinite_count = int(
        np.isinf(
            numeric_features.to_numpy(
                dtype=float
            )
        ).sum()
    )

    add_check(
        "Engineered feature infinity check",
        infinite_count == 0,
        f"Infinite values: {infinite_count}",
    )

    # Weekend values

    valid_weekend = df[
        "is_weekend"
    ].isin([0, 1]).all()

    add_check(
        "Weekend indicator validity",
        valid_weekend,
        "is_weekend must contain only 0 or 1",
    )

    # Quarter values

    valid_quarter = df[
        "quarter"
    ].between(1, 4).all()

    add_check(
        "Quarter feature validity",
        valid_quarter,
        "Quarter values must be between 1 and 4",
    )

    # Cyclical features

    for column in [
        "hour_sin",
        "hour_cos",
    ]:

        valid = df[column].between(
            -1.000001,
            1.000001,
        ).all()

        add_check(
            f"{column} range",
            valid,
            "Expected range: -1 to 1",
        )

    return feature_columns, missing_counts


# ============================================================
# EXPORT FEATURE DATASET
# ============================================================

def export_dataset(df, feature_columns):

    print("\nEXPORTING FEATURE DATASET")

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    schema = {
        "project": "EcoTwin",
        "day": 9,
        "dataset": OUTPUT_FILE.name,
        "source_dataset": INPUT_FILE.name,
        "record_count": int(len(df)),
        "city_count": int(df["city"].nunique()),
        "feature_count": int(len(feature_columns)),
        "engineered_features": feature_columns,
        "all_columns": df.columns.tolist(),
        "feature_generation": {
            "lag_hours": [1, 3, 6, 24],
            "rolling_windows_hours": [3, 24],
            "rolling_statistics": [
                "mean",
                "std",
                "sum",
            ],
            "historical_features_use_shift": True,
        },
    }

    with open(
        SCHEMA_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            schema,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("Feature dataset saved:", OUTPUT_FILE)
    print("Feature schema saved:", SCHEMA_FILE)


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_report(
    df,
    original_rows,
    continuity_report,
    feature_columns,
    missing_counts,
):

    passed = sum(
        check["status"] == "PASS"
        for check in audit_checks
    )

    review = sum(
        check["status"] == "REVIEW"
        for check in audit_checks
    )

    report = {
        "project": "EcoTwin",
        "day": 9,
        "pipeline": "Environmental Feature Engineering",
        "source_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "original_rows": int(original_rows),
        "processed_rows": int(len(df)),
        "rows_preserved": bool(
            original_rows == len(df)
        ),
        "city_count": int(
            df["city"].nunique()
        ),
        "cities": sorted(
            df["city"].unique().tolist()
        ),
        "timestamp_start": str(
            df["timestamp"].min()
        ),
        "timestamp_end": str(
            df["timestamp"].max()
        ),
        "feature_count": int(
            len(feature_columns)
        ),
        "engineered_features": feature_columns,
        "feature_missing_values": missing_counts,
        "continuity_audit": continuity_report,
        "total_checks": int(
            len(audit_checks)
        ),
        "passed": int(passed),
        "review_required": int(review),
        "checks": audit_checks,
    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    pd.DataFrame(
        audit_checks
    ).to_csv(
        SUMMARY_FILE,
        index=False,
    )

    print("\n" + "=" * 65)
    print("ECOTWIN DAY 9 FEATURE ENGINEERING REPORT")
    print("=" * 65)

    print("Original records:", original_rows)
    print("Final records:", len(df))
    print("Rows preserved:", original_rows == len(df))
    print("Cities:", df["city"].nunique())
    print("Engineered features:", len(feature_columns))
    print("Passed checks:", passed)
    print("Review required:", review)

    print("\nJSON report:")
    print(REPORT_FILE)

    print("\nCSV summary:")
    print(SUMMARY_FILE)

    print("\nFeature engineering completed.")


# ============================================================
# MAIN
# ============================================================

def main():

    df, original_rows = load_dataset()

    continuity_report = audit_time_continuity(
        df
    )

    df = engineer_features(
        df
    )

    feature_columns, missing_counts = (
        validate_features(df)
    )

    export_dataset(
        df,
        feature_columns,
    )

    generate_report(
        df,
        original_rows,
        continuity_report,
        feature_columns,
        missing_counts,
    )


if __name__ == "__main__":

    main()
