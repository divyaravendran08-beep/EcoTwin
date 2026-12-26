
"""
EcoTwin Day 11
Environmental Intelligence Analytics Engine

Analyzes the Day 10 environmental state dataset and produces:
1. Environmental intelligence JSON report
2. City intelligence summary
3. Monthly environmental state trends
4. State transition matrix
5. Severe event analysis
6. Hourly state profile
7. Analytics validation report

This script does not retrain or modify existing ML/RL models.
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "backend"
    / "data"
    / "processed"
    / "environmental_states_2025.csv"
)

RESULTS_DIR = PROJECT_ROOT / "backend" / "results"

REPORT_FILE = RESULTS_DIR / "environmental_intelligence_report.json"

CITY_SUMMARY_FILE = (
    RESULTS_DIR / "city_intelligence_summary.csv"
)

MONTHLY_TRENDS_FILE = (
    RESULTS_DIR / "monthly_state_trends.csv"
)

TRANSITION_MATRIX_FILE = (
    RESULTS_DIR / "state_transition_matrix.csv"
)

SEVERE_EVENTS_FILE = (
    RESULTS_DIR / "severe_event_analysis.csv"
)

HOURLY_PROFILE_FILE = (
    RESULTS_DIR / "hourly_state_profile.csv"
)

VALIDATION_FILE = (
    RESULTS_DIR / "environmental_analytics_validation.json"
)

STATE_ORDER = [
    "favorable",
    "moderate",
    "severe",
]

REQUIRED_COLUMNS = [
    "timestamp",
    "city",
    "country",
    "temperature_c",
    "humidity_percent",
    "precipitation_mm",
    "wind_speed_kmh",
    "environmental_state",
    "severity_score",
    "state_reason",
    "state_transition",
]


# ============================================================
# UTILITIES
# ============================================================

def safe_float(value):
    """Convert a value to float safely."""

    if pd.isna(value):
        return None

    value = float(value)

    if not np.isfinite(value):
        return None

    return round(value, 4)


def safe_int(value):
    """Convert a value to integer safely."""

    if pd.isna(value):
        return None

    return int(value)


def percentage(part, total):
    """Calculate a percentage safely."""

    if total == 0:
        return 0.0

    return round((part / total) * 100, 4)


def json_safe(value):
    """Convert NumPy and Pandas values into JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, tuple):
        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return safe_float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if pd.isna(value):
        return None

    return value


def save_json(path, data):
    """Save formatted JSON."""

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            json_safe(data),
            file,
            indent=4,
            ensure_ascii=False,
        )


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset():
    """Load and validate the environmental state dataset."""

    print("\n[1/7] Loading environmental state dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Dataset contains invalid timestamps."
        )

    df["environmental_state"] = (
        df["environmental_state"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["city"] = (
        df["city"]
        .astype(str)
        .str.strip()
    )

    df = df.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    print(f"Records loaded: {len(df):,}")
    print(f"Features loaded: {len(df.columns)}")
    print(f"Cities found: {df['city'].nunique()}")

    return df


# ============================================================
# STATE DISTRIBUTION ANALYTICS
# ============================================================

def analyze_state_distribution(df):
    """Calculate overall environmental state distribution."""

    print("\n[2/7] Analyzing environmental state distribution...")

    counts = (
        df["environmental_state"]
        .value_counts()
        .reindex(STATE_ORDER, fill_value=0)
    )

    total = len(df)

    distribution = {}

    for state in STATE_ORDER:
        count = int(counts[state])

        distribution[state] = {
            "records": count,
            "percentage": percentage(count, total),
        }

    return distribution


# ============================================================
# CITY INTELLIGENCE
# ============================================================

def analyze_cities(df):
    """Generate city-level environmental intelligence."""

    print("\n[3/7] Generating city intelligence...")

    city_records = []

    for city, group in df.groupby("city", sort=True):

        group = group.sort_values("timestamp")

        total = len(group)

        counts = (
            group["environmental_state"]
            .value_counts()
            .reindex(STATE_ORDER, fill_value=0)
        )

        favorable_count = int(counts["favorable"])
        moderate_count = int(counts["moderate"])
        severe_count = int(counts["severe"])

        transitions = (
            group["environmental_state"]
            .ne(group["environmental_state"].shift())
        )

        transitions.iloc[0] = False

        transition_count = int(transitions.sum())

        state_change_rate = percentage(
            transition_count,
            max(total - 1, 0),
        )

        city_record = {
            "city": city,
            "country": group["country"].mode().iloc[0],
            "records": total,

            "favorable_records": favorable_count,
            "moderate_records": moderate_count,
            "severe_records": severe_count,

            "favorable_percentage": percentage(
                favorable_count,
                total,
            ),

            "moderate_percentage": percentage(
                moderate_count,
                total,
            ),

            "severe_percentage": percentage(
                severe_count,
                total,
            ),

            "state_transitions": transition_count,

            "state_change_rate_percentage": state_change_rate,

            "mean_temperature_c": safe_float(
                group["temperature_c"].mean()
            ),

            "mean_humidity_percent": safe_float(
                group["humidity_percent"].mean()
            ),

            "total_precipitation_mm": safe_float(
                group["precipitation_mm"].sum()
            ),

            "mean_wind_speed_kmh": safe_float(
                group["wind_speed_kmh"].mean()
            ),

            "max_temperature_c": safe_float(
                group["temperature_c"].max()
            ),

            "min_temperature_c": safe_float(
                group["temperature_c"].min()
            ),

            "max_humidity_percent": safe_float(
                group["humidity_percent"].max()
            ),

            "max_wind_speed_kmh": safe_float(
                group["wind_speed_kmh"].max()
            ),

            "mean_severity_score": safe_float(
                group["severity_score"].mean()
            ),
        }

        city_records.append(city_record)

    city_summary = pd.DataFrame(city_records)

    city_summary = city_summary.sort_values(
        "severe_percentage",
        ascending=False,
    ).reset_index(drop=True)

    city_summary.to_csv(
        CITY_SUMMARY_FILE,
        index=False,
    )

    return city_summary


# ============================================================
# MONTHLY ENVIRONMENTAL TRENDS
# ============================================================

def analyze_monthly_trends(df):
    """Calculate environmental state patterns by month and city."""

    print("\n[4/7] Analyzing monthly environmental trends...")

    df = df.copy()

    df["month"] = df["timestamp"].dt.month

    monthly_records = []

    for (city, month), group in df.groupby(
        ["city", "month"],
        sort=True,
    ):

        total = len(group)

        counts = (
            group["environmental_state"]
            .value_counts()
            .reindex(STATE_ORDER, fill_value=0)
        )

        monthly_records.append({
            "city": city,
            "month": month,
            "records": total,

            "favorable_records": int(counts["favorable"]),
            "moderate_records": int(counts["moderate"]),
            "severe_records": int(counts["severe"]),

            "favorable_percentage": percentage(
                counts["favorable"],
                total,
            ),

            "moderate_percentage": percentage(
                counts["moderate"],
                total,
            ),

            "severe_percentage": percentage(
                counts["severe"],
                total,
            ),

            "mean_temperature_c": safe_float(
                group["temperature_c"].mean()
            ),

            "mean_humidity_percent": safe_float(
                group["humidity_percent"].mean()
            ),

            "total_precipitation_mm": safe_float(
                group["precipitation_mm"].sum()
            ),

            "mean_wind_speed_kmh": safe_float(
                group["wind_speed_kmh"].mean()
            ),
        })

    monthly_summary = pd.DataFrame(monthly_records)

    monthly_summary.to_csv(
        MONTHLY_TRENDS_FILE,
        index=False,
    )

    return monthly_summary


# ============================================================
# STATE TRANSITION ANALYTICS
# ============================================================

def analyze_transitions(df):
    """Analyze environmental state changes over time."""

    print("\n[5/7] Analyzing environmental state transitions...")

    matrix = pd.DataFrame(
        0,
        index=STATE_ORDER,
        columns=STATE_ORDER,
        dtype=int,
    )

    transition_records = []

    for city, group in df.groupby("city", sort=True):

        group = group.sort_values("timestamp")

        previous_states = (
            group["environmental_state"]
            .shift()
        )

        current_states = (
            group["environmental_state"]
        )

        pairs = pd.DataFrame({
            "previous": previous_states,
            "current": current_states,
        })

        pairs = pairs.dropna()

        for _, row in pairs.iterrows():

            previous = row["previous"]
            current = row["current"]

            matrix.loc[previous, current] += 1

            transition_records.append({
                "city": city,
                "previous_state": previous,
                "current_state": current,
            })

    matrix.to_csv(TRANSITION_MATRIX_FILE)

    transition_df = pd.DataFrame(
        transition_records
    )

    total_transitions = len(transition_df)

    transition_counts = {}

    if total_transitions > 0:

        counts = (
            transition_df.groupby(
                ["previous_state", "current_state"]
            )
            .size()
        )

        for (previous, current), count in counts.items():

            key = f"{previous}->{current}"

            transition_counts[key] = {
                "count": int(count),
                "percentage": percentage(
                    count,
                    total_transitions,
                ),
            }

    return {
        "matrix": matrix,
        "transition_counts": transition_counts,
        "total_transitions": total_transitions,
    }


# ============================================================
# SEVERE EVENT ANALYTICS
# ============================================================

def analyze_severe_events(df):
    """Identify consecutive severe environmental event periods."""

    print("\n[6/7] Analyzing severe environmental events...")

    event_records = []

    for city, group in df.groupby("city", sort=True):

        group = group.sort_values("timestamp").copy()

        severe_mask = (
            group["environmental_state"] == "severe"
        )

        # Every non-severe record separates event groups.
        event_id = (
            (~severe_mask)
            .cumsum()
        )

        severe_records = group[severe_mask].copy()

        if severe_records.empty:
            continue

        severe_records["event_id"] = (
            event_id.loc[severe_records.index]
        )

        for _, event in severe_records.groupby(
            "event_id",
            sort=True,
        ):

            start_time = event["timestamp"].min()
            end_time = event["timestamp"].max()

            duration_hours = len(event)

            reasons = (
                event["state_reason"]
                .fillna("unknown")
                .astype(str)
                .value_counts()
                .to_dict()
            )

            event_records.append({
                "city": city,

                "start_timestamp": (
                    start_time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                ),

                "end_timestamp": (
                    end_time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                ),

                "duration_hours": duration_hours,

                "mean_temperature_c": safe_float(
                    event["temperature_c"].mean()
                ),

                "mean_humidity_percent": safe_float(
                    event["humidity_percent"].mean()
                ),

                "total_precipitation_mm": safe_float(
                    event["precipitation_mm"].sum()
                ),

                "mean_wind_speed_kmh": safe_float(
                    event["wind_speed_kmh"].mean()
                ),

                "mean_severity_score": safe_float(
                    event["severity_score"].mean()
                ),

                "dominant_state_reason": (
                    max(reasons, key=reasons.get)
                    if reasons
                    else "unknown"
                ),

                "records": duration_hours,
            })

    event_df = pd.DataFrame(event_records)

    if event_df.empty:

        event_df = pd.DataFrame(columns=[
            "city",
            "start_timestamp",
            "end_timestamp",
            "duration_hours",
            "mean_temperature_c",
            "mean_humidity_percent",
            "total_precipitation_mm",
            "mean_wind_speed_kmh",
            "mean_severity_score",
            "dominant_state_reason",
            "records",
        ])

    else:

        event_df = event_df.sort_values(
            ["city", "start_timestamp"]
        ).reset_index(drop=True)

    event_df.to_csv(
        SEVERE_EVENTS_FILE,
        index=False,
    )

    city_event_summary = {}

    for city in df["city"].unique():

        city_events = event_df[
            event_df["city"] == city
        ]

        city_event_summary[city] = {
            "event_count": len(city_events),

            "total_severe_event_hours": int(
                city_events["duration_hours"].sum()
            ) if not city_events.empty else 0,

            "longest_severe_event_hours": int(
                city_events["duration_hours"].max()
            ) if not city_events.empty else 0,
        }

    return event_df, city_event_summary


# ============================================================
# HOURLY ENVIRONMENTAL PROFILE
# ============================================================

def analyze_hourly_profile(df):
    """Analyze recurring environmental state patterns by hour."""

    print("\n[7/7] Generating hourly environmental profiles...")

    df = df.copy()

    df["hour"] = df["timestamp"].dt.hour

    records = []

    for (city, hour), group in df.groupby(
        ["city", "hour"],
        sort=True,
    ):

        total = len(group)

        counts = (
            group["environmental_state"]
            .value_counts()
            .reindex(STATE_ORDER, fill_value=0)
        )

        records.append({
            "city": city,
            "hour": hour,
            "records": total,

            "favorable_percentage": percentage(
                counts["favorable"],
                total,
            ),

            "moderate_percentage": percentage(
                counts["moderate"],
                total,
            ),

            "severe_percentage": percentage(
                counts["severe"],
                total,
            ),

            "mean_temperature_c": safe_float(
                group["temperature_c"].mean()
            ),

            "mean_humidity_percent": safe_float(
                group["humidity_percent"].mean()
            ),

            "mean_wind_speed_kmh": safe_float(
                group["wind_speed_kmh"].mean()
            ),
        })

    hourly_summary = pd.DataFrame(records)

    hourly_summary.to_csv(
        HOURLY_PROFILE_FILE,
        index=False,
    )

    return hourly_summary


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_analytics(df, city_summary, monthly_summary,
                       transition_results, event_df,
                       hourly_summary):

    print("\nValidating analytics outputs...")

    checks = []

    def add_check(name, condition, details):

        checks.append({
            "check": name,
            "status": "PASS" if condition else "FAIL",
            "details": details,
        })

    add_check(
        "Dataset contains records",
        len(df) > 0,
        f"Records: {len(df)}",
    )

    add_check(
        "All required columns present",
        all(
            column in df.columns
            for column in REQUIRED_COLUMNS
        ),
        f"Required columns: {len(REQUIRED_COLUMNS)}",
    )

    add_check(
        "Environmental states valid",
        df["environmental_state"].isin(
            STATE_ORDER
        ).all(),
        "Allowed states: favorable, moderate, severe",
    )

    add_check(
        "Timestamp values valid",
        df["timestamp"].notna().all(),
        "All timestamps parsed successfully",
    )

    add_check(
        "City summary generated",
        len(city_summary) == df["city"].nunique(),
        f"Cities: {len(city_summary)}",
    )

    add_check(
        "Monthly analytics generated",
        len(monthly_summary) > 0,
        f"Monthly records: {len(monthly_summary)}",
    )

    add_check(
        "Transition counts consistent",
        transition_results["total_transitions"]
        == len(df) - df["city"].nunique(),
        (
            "Transitions are counted between "
            "consecutive records within each city"
        ),
    )

    add_check(
        "Severe event records valid",
        (
            event_df.empty
            or event_df["duration_hours"].gt(0).all()
        ),
        f"Severe events: {len(event_df)}",
    )

    add_check(
        "Hourly analytics generated",
        len(hourly_summary) > 0,
        f"Hourly profiles: {len(hourly_summary)}",
    )

    add_check(
        "No duplicate city timestamps",
        not df.duplicated(
            ["city", "timestamp"]
        ).any(),
        "Each city timestamp is unique",
    )

    add_check(
        "Numeric environmental measurements valid",
        all(
            np.isfinite(
                pd.to_numeric(
                    df[column],
                    errors="coerce",
                ).dropna()
            ).all()
            for column in [
                "temperature_c",
                "humidity_percent",
                "precipitation_mm",
                "wind_speed_kmh",
            ]
        ),
        "Available numeric measurements are finite",
    )

    passed = sum(
        check["status"] == "PASS"
        for check in checks
    )

    failed = sum(
        check["status"] == "FAIL"
        for check in checks
    )

    return {
        "total_checks": len(checks),
        "passed": passed,
        "failed": failed,
        "checks": checks,
    }


# ============================================================
# MAIN ANALYTICS PIPELINE
# ============================================================

def main():

    print("=" * 65)
    print("ECOTWIN DAY 11")
    print("ENVIRONMENTAL INTELLIGENCE ANALYTICS ENGINE")
    print("=" * 65)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_dataset()

    state_distribution = (
        analyze_state_distribution(df)
    )

    city_summary = analyze_cities(df)

    monthly_summary = (
        analyze_monthly_trends(df)
    )

    transition_results = (
        analyze_transitions(df)
    )

    event_df, city_event_summary = (
        analyze_severe_events(df)
    )

    hourly_summary = (
        analyze_hourly_profile(df)
    )

    validation = validate_analytics(
        df,
        city_summary,
        monthly_summary,
        transition_results,
        event_df,
        hourly_summary,
    )

    total_records = len(df)

    # --------------------------------------------------------
    # CITY RANKINGS
    # --------------------------------------------------------

    highest_severe_city = (
        city_summary.sort_values(
            "severe_percentage",
            ascending=False,
        ).iloc[0]
    )

    highest_favorable_city = (
        city_summary.sort_values(
            "favorable_percentage",
            ascending=False,
        ).iloc[0]
    )

    # --------------------------------------------------------
    # GLOBAL REPORT
    # --------------------------------------------------------

    report = {

        "project": "EcoTwin",

        "day": 11,

        "pipeline": (
            "Environmental Intelligence Analytics Engine"
        ),

        "generated_at_utc": (
            datetime.now(timezone.utc)
            .isoformat()
        ),

        "source_file": str(INPUT_FILE),

        "total_records": total_records,

        "total_features": len(df.columns),

        "city_count": int(
            df["city"].nunique()
        ),

        "cities": sorted(
            df["city"].unique().tolist()
        ),

        "timestamp_start": (
            df["timestamp"].min()
            .strftime("%Y-%m-%d %H:%M:%S")
        ),

        "timestamp_end": (
            df["timestamp"].max()
            .strftime("%Y-%m-%d %H:%M:%S")
        ),

        "state_distribution": (
            state_distribution
        ),

        "city_intelligence": (
            city_summary.to_dict(
                orient="records"
            )
        ),

        "monthly_trends": {
            "records": len(monthly_summary),
            "months_analyzed": sorted(
                monthly_summary["month"]
                .unique()
                .tolist()
            ),
        },

        "state_transition_analysis": {

            "total_transitions": (
                transition_results[
                    "total_transitions"
                ]
            ),

            "transition_counts": (
                transition_results[
                    "transition_counts"
                ]
            ),

            "transition_matrix": (
                transition_results[
                    "matrix"
                ].to_dict()
            ),
        },

        "severe_event_analysis": {

            "total_events": len(event_df),

            "total_severe_hours": int(
                event_df["duration_hours"].sum()
            ) if not event_df.empty else 0,

            "city_event_summary": (
                city_event_summary
            ),
        },

        "hourly_profile_analysis": {
            "records": len(hourly_summary),
            "hours_analyzed": sorted(
                hourly_summary["hour"]
                .unique()
                .tolist()
            ),
        },

        "intelligence_findings": {

            "highest_severe_percentage_city": {
                "city": highest_severe_city["city"],
                "percentage": safe_float(
                    highest_severe_city[
                        "severe_percentage"
                    ]
                ),
            },

            "highest_favorable_percentage_city": {
                "city": highest_favorable_city["city"],
                "percentage": safe_float(
                    highest_favorable_city[
                        "favorable_percentage"
                    ]
                ),
            },

            "overall_severe_percentage": (
                state_distribution["severe"][
                    "percentage"
                ]
            ),

            "overall_favorable_percentage": (
                state_distribution["favorable"][
                    "percentage"
                ]
            ),
        },

        "validation": validation,

        "outputs": {

            "city_summary": str(
                CITY_SUMMARY_FILE
            ),

            "monthly_trends": str(
                MONTHLY_TRENDS_FILE
            ),

            "transition_matrix": str(
                TRANSITION_MATRIX_FILE
            ),

            "severe_events": str(
                SEVERE_EVENTS_FILE
            ),

            "hourly_profile": str(
                HOURLY_PROFILE_FILE
            ),

            "validation_report": str(
                VALIDATION_FILE
            ),
        },
    }

    # --------------------------------------------------------
    # SAVE REPORTS
    # --------------------------------------------------------

    save_json(
        REPORT_FILE,
        report,
    )

    save_json(
        VALIDATION_FILE,
        validation,
    )

    print("\n" + "=" * 65)
    print("ENVIRONMENTAL INTELLIGENCE ANALYTICS COMPLETE")
    print("=" * 65)

    print(f"\nDataset records: {total_records:,}")

    print(
        f"Cities analyzed: {df['city'].nunique()}"
    )

    print(
        f"State transitions: "
        f"{transition_results['total_transitions']:,}"
    )

    print(
        f"Severe event periods: {len(event_df):,}"
    )

    print(
        f"Validation: "
        f"{validation['passed']}/"
        f"{validation['total_checks']} passed"
    )

    print(
        f"Validation failures: "
        f"{validation['failed']}"
    )

    print("\nCity with highest severe percentage:")
    print(
        f"{highest_severe_city['city']} "
        f"({highest_severe_city['severe_percentage']}%)"
    )

    print("\nCity with highest favorable percentage:")
    print(
        f"{highest_favorable_city['city']} "
        f"({highest_favorable_city['favorable_percentage']}%)"
    )

    print("\nGenerated reports:")

    for path in [
        REPORT_FILE,
        CITY_SUMMARY_FILE,
        MONTHLY_TRENDS_FILE,
        TRANSITION_MATRIX_FILE,
        SEVERE_EVENTS_FILE,
        HOURLY_PROFILE_FILE,
        VALIDATION_FILE,
    ]:

        print(f"  {path.relative_to(PROJECT_ROOT)}")

    print("\nEcoTwin Day 11 completed successfully.")

    if validation["failed"] > 0:

        print(
            "\nWARNING: Some validation checks failed."
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
