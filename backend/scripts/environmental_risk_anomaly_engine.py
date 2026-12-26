
"""
EcoTwin Day 12
Environmental Risk Intelligence & Anomaly Detection Engine

ML algorithm:
Isolation Forest (unsupervised anomaly detection)

Features:
- City-specific environmental baseline learning
- Unusual weather condition detection
- Anomaly scoring
- Environmental risk categorization
- City risk ranking
- Monthly anomaly trends
- Feature deviation analysis
- Validation and reporting

This engine does not modify existing EcoTwin models.
"""

import json
import sys
import warnings

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


warnings.filterwarnings("ignore", category=UserWarning)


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

ANOMALY_REPORT_FILE = (
    RESULTS_DIR / "environmental_anomaly_report.json"
)

ANOMALY_RECORDS_FILE = (
    RESULTS_DIR / "environmental_anomaly_records.csv"
)

CITY_RISK_FILE = (
    RESULTS_DIR / "city_environmental_risk_summary.csv"
)

MONTHLY_RISK_FILE = (
    RESULTS_DIR / "monthly_environmental_risk_trends.csv"
)

VALIDATION_FILE = (
    RESULTS_DIR / "environmental_anomaly_validation.json"
)

MODEL_DIR = PROJECT_ROOT / "backend" / "models"

MODEL_METADATA_FILE = (
    RESULTS_DIR / "environmental_anomaly_model_metadata.json"
)

# Isolation Forest configuration
CONTAMINATION = 0.02
N_ESTIMATORS = 200
RANDOM_STATE = 42

MIN_CITY_TRAINING_RECORDS = 100

FEATURE_COLUMNS = [
    "temperature_c",
    "humidity_percent",
    "precipitation_mm",
    "wind_speed_kmh",
    "temperature_c_lag_1h",
    "temperature_c_lag_24h",
    "temperature_rolling_mean_24h",
    "temperature_rolling_std_24h",
    "humidity_rolling_mean_24h",
    "precipitation_rolling_sum_24h",
    "temperature_change_1h",
    "temperature_change_24h",
    "severity_score",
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
]


# ============================================================
# UTILITIES
# ============================================================

def safe_float(value):

    if pd.isna(value):
        return None

    value = float(value)

    if not np.isfinite(value):
        return None

    return round(value, 6)


def safe_int(value):

    if pd.isna(value):
        return None

    return int(value)


def percentage(part, total):

    if total == 0:
        return 0.0

    return round(part / total * 100, 4)


def json_safe(value):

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

    print("\n[1/8] Loading environmental dataset...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    if df["timestamp"].isna().any():

        raise ValueError(
            "Invalid timestamps found in dataset."
        )

    df["city"] = (
        df["city"]
        .astype(str)
        .str.strip()
    )

    df = df.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    for column in FEATURE_COLUMNS:

        if column not in df.columns:

            df[column] = np.nan

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    print(f"Records loaded: {len(df):,}")

    print(
        f"Cities detected: {df['city'].nunique()}"
    )

    print(
        f"Features selected: {len(FEATURE_COLUMNS)}"
    )

    return df


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(group):

    features = group[
        FEATURE_COLUMNS
    ].copy()

    # Remove infinite values.
    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Initial lag and rolling observations may be missing.
    # Median imputation is learned separately for each city.
    return features


# ============================================================
# CITY-SPECIFIC ANOMALY DETECTION
# ============================================================

def detect_city_anomalies(group, city):

    print(
        f"  Training anomaly model: {city}"
    )

    group = group.copy()

    features = prepare_features(group)

    usable_mask = (
        features.notna().any(axis=1)
    )

    usable_features = features.loc[
        usable_mask
    ]

    if len(usable_features) < MIN_CITY_TRAINING_RECORDS:

        raise ValueError(
            f"Insufficient usable data for {city}: "
            f"{len(usable_features)}"
        )

    # --------------------------------------------------------
    # CITY-SPECIFIC ML PIPELINE
    # --------------------------------------------------------

    model = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            ),
        ),
        (
            "isolation_forest",
            IsolationForest(
                n_estimators=N_ESTIMATORS,
                contamination=CONTAMINATION,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ])

    # Train and score the complete city dataset.
    # This is unsupervised retrospective analysis.
    model.fit(usable_features)

    predictions = model.predict(
        usable_features
    )

    decision_scores = model.decision_function(
        usable_features
    )

    # Isolation Forest decision scores:
    # Lower values indicate more anomalous records.
    anomaly_strength = -decision_scores

    # --------------------------------------------------------
    # FEATURE DEVIATION ANALYSIS
    # --------------------------------------------------------

    imputer = model.named_steps["imputer"]

    imputed_values = imputer.transform(
        usable_features
    )

    imputed_df = pd.DataFrame(
        imputed_values,
        columns=FEATURE_COLUMNS,
        index=usable_features.index,
    )

    city_medians = imputed_df.median()

    city_stds = imputed_df.std(
        ddof=0
    ).replace(0, 1)

    z_scores = (
        imputed_df - city_medians
    ) / city_stds

    abs_z_scores = z_scores.abs()

    dominant_feature = (
        abs_z_scores.idxmax(axis=1)
    )

    dominant_deviation = (
        abs_z_scores.max(axis=1)
    )

    # --------------------------------------------------------
    # ASSIGN OUTPUT FIELDS
    # --------------------------------------------------------

    group["anomaly_prediction"] = (
        "not_evaluated"
    )

    group["anomaly_score"] = np.nan

    group["anomaly_strength"] = np.nan

    group["dominant_anomaly_feature"] = (
        "unavailable"
    )

    group["dominant_feature_z_score"] = np.nan

    group["anomaly_risk_category"] = (
        "not_evaluated"
    )

    group.loc[
        usable_features.index,
        "anomaly_prediction",
    ] = np.where(
        predictions == -1,
        "anomaly",
        "normal",
    )

    group.loc[
        usable_features.index,
        "anomaly_score",
    ] = decision_scores

    group.loc[
        usable_features.index,
        "anomaly_strength",
    ] = anomaly_strength

    group.loc[
        usable_features.index,
        "dominant_anomaly_feature",
    ] = dominant_feature

    group.loc[
        usable_features.index,
        "dominant_feature_z_score",
    ] = dominant_deviation

    # --------------------------------------------------------
    # RISK CATEGORIES
    # --------------------------------------------------------

    anomaly_mask = (
        group["anomaly_prediction"]
        == "anomaly"
    )

    normal_mask = (
        group["anomaly_prediction"]
        == "normal"
    )

    group.loc[
        normal_mask,
        "anomaly_risk_category",
    ] = "baseline"

    # Rank anomaly strength within each city.
    anomaly_strength_values = (
        group.loc[
            anomaly_mask,
            "anomaly_strength",
        ]
    )

    if len(anomaly_strength_values) > 0:

        thresholds = (
            anomaly_strength_values.quantile(
                [0.50, 0.90]
            )
        )

        moderate_threshold = thresholds.loc[
            0.50
        ]

        high_threshold = thresholds.loc[
            0.90
        ]

        group.loc[
            anomaly_mask,
            "anomaly_risk_category",
        ] = "low"

        group.loc[
            anomaly_mask
            & (
                group["anomaly_strength"]
                >= moderate_threshold
            ),
            "anomaly_risk_category",
        ] = "moderate"

        group.loc[
            anomaly_mask
            & (
                group["anomaly_strength"]
                >= high_threshold
            ),
            "anomaly_risk_category",
        ] = "high"

    group["anomaly_model_city"] = city

    return group, model


# ============================================================
# RUN ALL CITY MODELS
# ============================================================

def run_anomaly_detection(df):

    print(
        "\n[2/8] Training city-specific anomaly models..."
    )

    results = []

    models = {}

    for city, group in df.groupby(
        "city",
        sort=True,
    ):

        scored_group, model = (
            detect_city_anomalies(
                group,
                city,
            )
        )

        results.append(
            scored_group
        )

        models[city] = model

    result_df = pd.concat(
        results,
        ignore_index=True,
    )

    result_df = result_df.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    return result_df, models


# ============================================================
# CITY RISK SUMMARY
# ============================================================

def analyze_city_risk(df):

    print(
        "\n[3/8] Generating city risk intelligence..."
    )

    records = []

    for city, group in df.groupby(
        "city",
        sort=True,
    ):

        total = len(group)

        anomalies = group[
            group["anomaly_prediction"]
            == "anomaly"
        ]

        anomaly_count = len(anomalies)

        risk_counts = (
            group["anomaly_risk_category"]
            .value_counts()
        )

        records.append({

            "city": city,

            "country": group[
                "country"
            ].mode().iloc[0],

            "total_records": total,

            "anomaly_records": anomaly_count,

            "normal_records": int(
                total - anomaly_count
            ),

            "anomaly_percentage": percentage(
                anomaly_count,
                total,
            ),

            "high_risk_anomaly_records": int(
                risk_counts.get(
                    "high",
                    0,
                )
            ),

            "moderate_risk_anomaly_records": int(
                risk_counts.get(
                    "moderate",
                    0,
                )
            ),

            "low_risk_anomaly_records": int(
                risk_counts.get(
                    "low",
                    0,
                )
            ),

            "mean_anomaly_strength": safe_float(
                anomalies[
                    "anomaly_strength"
                ].mean()
            ),

            "max_anomaly_strength": safe_float(
                anomalies[
                    "anomaly_strength"
                ].max()
            ),

            "mean_temperature_c": safe_float(
                group[
                    "temperature_c"
                ].mean()
            ),

            "mean_humidity_percent": safe_float(
                group[
                    "humidity_percent"
                ].mean()
            ),

            "total_precipitation_mm": safe_float(
                group[
                    "precipitation_mm"
                ].sum()
            ),

            "mean_wind_speed_kmh": safe_float(
                group[
                    "wind_speed_kmh"
                ].mean()
            ),

            "highest_anomaly_feature": (
                anomalies[
                    "dominant_anomaly_feature"
                ].mode().iloc[0]
                if not anomalies.empty
                else "none"
            ),
        })

    city_summary = pd.DataFrame(
        records
    )

    city_summary = city_summary.sort_values(
        "anomaly_percentage",
        ascending=False,
    ).reset_index(drop=True)

    city_summary.to_csv(
        CITY_RISK_FILE,
        index=False,
    )

    return city_summary


# ============================================================
# MONTHLY ANOMALY TRENDS
# ============================================================

def analyze_monthly_risk(df):

    print(
        "\n[4/8] Analyzing monthly anomaly trends..."
    )

    df = df.copy()

    df["month"] = (
        df["timestamp"].dt.month
    )

    records = []

    for (city, month), group in df.groupby(
        ["city", "month"],
        sort=True,
    ):

        total = len(group)

        anomalies = group[
            group["anomaly_prediction"]
            == "anomaly"
        ]

        records.append({

            "city": city,

            "month": int(month),

            "records": total,

            "anomaly_records": len(
                anomalies
            ),

            "anomaly_percentage": percentage(
                len(anomalies),
                total,
            ),

            "mean_anomaly_strength": safe_float(
                anomalies[
                    "anomaly_strength"
                ].mean()
            ),

            "mean_temperature_c": safe_float(
                group[
                    "temperature_c"
                ].mean()
            ),

            "mean_humidity_percent": safe_float(
                group[
                    "humidity_percent"
                ].mean()
            ),

            "total_precipitation_mm": safe_float(
                group[
                    "precipitation_mm"
                ].sum()
            ),

            "mean_wind_speed_kmh": safe_float(
                group[
                    "wind_speed_kmh"
                ].mean()
            ),
        })

    monthly_summary = pd.DataFrame(
        records
    )

    monthly_summary.to_csv(
        MONTHLY_RISK_FILE,
        index=False,
    )

    return monthly_summary


# ============================================================
# FEATURE ANOMALY ANALYSIS
# ============================================================

def analyze_anomaly_features(df):

    print(
        "\n[5/8] Analyzing dominant anomaly features..."
    )

    anomalies = df[
        df["anomaly_prediction"]
        == "anomaly"
    ]

    if anomalies.empty:

        return {
            "total_anomalies": 0,
            "feature_counts": {},
            "feature_percentages": {},
        }

    counts = (
        anomalies[
            "dominant_anomaly_feature"
        ]
        .value_counts()
    )

    total = len(anomalies)

    feature_counts = {
        str(feature): int(count)
        for feature, count in counts.items()
    }

    feature_percentages = {
        str(feature): percentage(
            count,
            total,
        )
        for feature, count in counts.items()
    }

    return {

        "total_anomalies": total,

        "feature_counts": feature_counts,

        "feature_percentages": (
            feature_percentages
        ),
    }


# ============================================================
# MODEL METADATA
# ============================================================

def save_model_metadata(models):

    print(
        "\n[6/8] Recording model metadata..."
    )

    metadata = {

        "project": "EcoTwin",

        "day": 12,

        "algorithm": (
            "IsolationForest"
        ),

        "learning_type": (
            "Unsupervised machine learning"
        ),

        "model_strategy": (
            "City-specific environmental baseline"
        ),

        "estimators": N_ESTIMATORS,

        "contamination": CONTAMINATION,

        "random_state": RANDOM_STATE,

        "features": FEATURE_COLUMNS,

        "cities_trained": sorted(
            models.keys()
        ),

        "model_count": len(models),

        "training_method": (
            "Retrospective fitting and scoring "
            "on the 2025 city datasets"
        ),

        "generated_at_utc": (
            datetime.now(timezone.utc)
            .isoformat()
        ),

        "model_persistence": (
            "Models are trained in memory. "
            "This pipeline does not save model objects."
        ),
    }

    save_json(
        MODEL_METADATA_FILE,
        metadata,
    )

    return metadata


# ============================================================
# VALIDATION
# ============================================================

def validate_results(df, city_summary, monthly_summary):

    print(
        "\n[7/8] Validating anomaly analytics..."
    )

    checks = []

    def add_check(name, condition, details):

        checks.append({

            "check": name,

            "status": (
                "PASS"
                if condition
                else "FAIL"
            ),

            "details": details,
        })

    add_check(
        "Input record count preserved",
        len(df) == 52560,
        f"Records: {len(df)}",
    )

    add_check(
        "Six city datasets analyzed",
        df["city"].nunique() == 6,
        f"Cities: {df['city'].nunique()}",
    )

    add_check(
        "All predictions valid",
        df["anomaly_prediction"].isin([
            "normal",
            "anomaly",
            "not_evaluated",
        ]).all(),
        "Predictions use supported labels",
    )

    add_check(
        "All anomaly scores finite",
        np.isfinite(
            df["anomaly_score"].dropna()
        ).all(),
        "Non-finite scores excluded",
    )

    add_check(
        "Anomaly scores populated",
        df["anomaly_score"].notna().any(),
        "Model produced anomaly scores",
    )

    add_check(
        "Risk categories valid",
        df["anomaly_risk_category"].isin([
            "baseline",
            "low",
            "moderate",
            "high",
            "not_evaluated",
        ]).all(),
        "Risk categories valid",
    )

    add_check(
        "City summary complete",
        len(city_summary)
        == df["city"].nunique(),
        f"City summary rows: {len(city_summary)}",
    )

    add_check(
        "Monthly analytics complete",
        len(monthly_summary)
        == df["city"].nunique() * 12,
        f"Monthly rows: {len(monthly_summary)}",
    )

    add_check(
        "Anomaly counts consistent",
        int(
            (
                df["anomaly_prediction"]
                == "anomaly"
            ).sum()
        )
        == int(
            city_summary[
                "anomaly_records"
            ].sum()
        ),
        "City anomaly totals match dataset",
    )

    add_check(
        "No duplicate city timestamps",
        not df.duplicated(
            ["city", "timestamp"]
        ).any(),
        "City timestamps unique",
    )

    add_check(
        "Model score direction consistent",
        (
            df.loc[
                df["anomaly_prediction"]
                == "anomaly",
                "anomaly_strength",
            ].mean()
            >=
            df.loc[
                df["anomaly_prediction"]
                == "normal",
                "anomaly_strength",
            ].mean()
        ),
        "Anomalies generally have higher anomaly strength",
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
# MAIN PIPELINE
# ============================================================

def main():

    print("=" * 65)

    print(
        "ECOTWIN DAY 12"
    )

    print(
        "ENVIRONMENTAL RISK INTELLIGENCE"
    )

    print(
        "ISOLATION FOREST ANOMALY DETECTION"
    )

    print("=" * 65)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_dataset()

    df, models = (
        run_anomaly_detection(
            df
        )
    )

    city_summary = (
        analyze_city_risk(
            df
        )
    )

    monthly_summary = (
        analyze_monthly_risk(
            df
        )
    )

    feature_analysis = (
        analyze_anomaly_features(
            df
        )
    )

    metadata = (
        save_model_metadata(
            models
        )
    )

    validation = (
        validate_results(
            df,
            city_summary,
            monthly_summary,
        )
    )

    # --------------------------------------------------------
    # SAVE DETAILED ANOMALY RECORDS
    # --------------------------------------------------------

    print(
        "\n[8/8] Saving intelligence reports..."
    )

    df.to_csv(
        ANOMALY_RECORDS_FILE,
        index=False,
    )

    total_records = len(df)

    total_anomalies = int(
        (
            df["anomaly_prediction"]
            == "anomaly"
        ).sum()
    )

    total_normal = int(
        (
            df["anomaly_prediction"]
            == "normal"
        ).sum()
    )

    total_not_evaluated = int(
        (
            df["anomaly_prediction"]
            == "not_evaluated"
        ).sum()
    )

    highest_risk_city = (
        city_summary.iloc[0]
    )

    # --------------------------------------------------------
    # GLOBAL REPORT
    # --------------------------------------------------------

    report = {

        "project": "EcoTwin",

        "day": 12,

        "pipeline": (
            "Environmental Risk Intelligence "
            "and Anomaly Detection Engine"
        ),

        "generated_at_utc": (
            datetime.now(timezone.utc)
            .isoformat()
        ),

        "algorithm": (
            "IsolationForest"
        ),

        "learning_type": (
            "Unsupervised Machine Learning"
        ),

        "model_strategy": (
            "Independent anomaly models "
            "for each city"
        ),

        "dataset": {

            "source_file": str(
                INPUT_FILE
            ),

            "records": total_records,

            "cities": sorted(
                df["city"].unique().tolist()
            ),

            "city_count": int(
                df["city"].nunique()
            ),

            "features_used": (
                FEATURE_COLUMNS
            ),

            "feature_count": len(
                FEATURE_COLUMNS
            ),

            "timestamp_start": (
                df["timestamp"].min()
                .strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            ),

            "timestamp_end": (
                df["timestamp"].max()
                .strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            ),
        },

        "model_configuration": {

            "estimators": N_ESTIMATORS,

            "contamination": (
                CONTAMINATION
            ),

            "random_state": (
                RANDOM_STATE
            ),

            "model_count": len(
                models
            ),
        },

        "anomaly_results": {

            "total_records": (
                total_records
            ),

            "anomaly_records": (
                total_anomalies
            ),

            "normal_records": (
                total_normal
            ),

            "not_evaluated_records": (
                total_not_evaluated
            ),

            "anomaly_percentage": (
                percentage(
                    total_anomalies,
                    total_records,
                )
            ),

            "normal_percentage": (
                percentage(
                    total_normal,
                    total_records,
                )
            ),
        },

        "city_risk_analysis": (
            city_summary.to_dict(
                orient="records"
            )
        ),

        "monthly_risk_analysis": {

            "records": len(
                monthly_summary
            ),

            "months_analyzed": sorted(
                monthly_summary[
                    "month"
                ].unique().tolist()
            ),
        },

        "dominant_anomaly_features": (
            feature_analysis
        ),

        "highest_anomaly_city": {

            "city": (
                highest_risk_city[
                    "city"
                ]
            ),

            "anomaly_percentage": (
                safe_float(
                    highest_risk_city[
                        "anomaly_percentage"
                    ]
                )
            ),

            "anomaly_records": (
                safe_int(
                    highest_risk_city[
                        "anomaly_records"
                    ]
                )
            ),
        },

        "validation": (
            validation
        ),

        "model_metadata": (
            metadata
        ),

        "outputs": {

            "anomaly_records": str(
                ANOMALY_RECORDS_FILE
            ),

            "city_risk_summary": str(
                CITY_RISK_FILE
            ),

            "monthly_risk_trends": str(
                MONTHLY_RISK_FILE
            ),

            "validation_report": str(
                VALIDATION_FILE
            ),

            "model_metadata": str(
                MODEL_METADATA_FILE
            ),
        },
    }

    save_json(
        ANOMALY_REPORT_FILE,
        report,
    )

    save_json(
        VALIDATION_FILE,
        validation,
    )

    # --------------------------------------------------------
    # CONSOLE SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print(
        "ENVIRONMENTAL ANOMALY DETECTION COMPLETE"
    )

    print("=" * 65)

    print(
        f"\nDataset records: {total_records:,}"
    )

    print(
        f"Cities analyzed: {len(models)}"
    )

    print(
        f"ML models trained: {len(models)}"
    )

    print(
        f"Anomaly records: {total_anomalies:,}"
    )

    print(
        f"Normal records: {total_normal:,}"
    )

    print(
        f"Not evaluated: {total_not_evaluated:,}"
    )

    print(
        f"Anomaly percentage: "
        f"{percentage(total_anomalies, total_records)}%"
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

    print(
        "\nHighest anomaly percentage city:"
    )

    print(
        f"{highest_risk_city['city']} "
        f"({highest_risk_city['anomaly_percentage']}%)"
    )

    print(
        "\nGenerated outputs:"
    )

    for path in [

        ANOMALY_REPORT_FILE,

        ANOMALY_RECORDS_FILE,

        CITY_RISK_FILE,

        MONTHLY_RISK_FILE,

        VALIDATION_FILE,

        MODEL_METADATA_FILE,
    ]:

        print(
            f"  {path.relative_to(PROJECT_ROOT)}"
        )

    print(
        "\nEcoTwin Day 12 completed."
    )

    if validation["failed"] > 0:

        print(
            "\nWARNING: Validation failures detected."
        )

        sys.exit(1)


if __name__ == "__main__":

    main()
