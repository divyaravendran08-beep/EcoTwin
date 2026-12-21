
"""
EcoTwin - Day 8
Dataset Quality Inspection and Validation

Checks:
- Dataset dimensions
- Missing values
- Duplicate rows
- Column data types
- Numeric anomalies
- Infinite values
- CSV readability

Outputs:
- JSON quality report
- CSV quality summary
"""

import json
from pathlib import Path

import pandas as pd
import numpy as np


# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "backend" / "data" / "processed"

RESULTS_DIR = PROJECT_ROOT / "backend" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# DATASETS TO INSPECT
# ==========================================

DATASETS = [
    "cleaned_weather_2025.csv",
    "rl_observations_2025.csv",
    "city_environment_analysis.csv",
    "edgar_city_ghg_2024.csv",
    "sector_environment_analysis.csv",
]


# ==========================================
# DATA QUALITY INSPECTION
# ==========================================

def inspect_dataset(file_path):

    print("\n" + "=" * 60)
    print(f"Inspecting: {file_path.name}")
    print("=" * 60)

    try:

        df = pd.read_csv(file_path)

        rows, columns = df.shape

        missing_values = df.isnull().sum()

        total_missing = int(missing_values.sum())

        duplicate_rows = int(df.duplicated().sum())

        numeric_columns = df.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        infinite_values = {}

        numeric_anomalies = {}

        for column in numeric_columns:

            series = df[column]

            infinite_count = int(
                np.isinf(series.dropna()).sum()
            )

            if infinite_count > 0:

                infinite_values[column] = infinite_count

            negative_count = int(
                (series.dropna() < 0).sum()
            )

            if negative_count > 0:

                numeric_anomalies[column] = {
                    "negative_values": negative_count
                }

        missing_columns = {
            column: int(count)
            for column, count in missing_values.items()
            if count > 0
        }

        report = {

            "dataset": file_path.name,

            "status": "success",

            "rows": int(rows),

            "columns": int(columns),

            "column_names": df.columns.tolist(),

            "data_types": {
                column: str(dtype)
                for column, dtype in df.dtypes.items()
            },

            "missing_values": missing_columns,

            "total_missing_values": total_missing,

            "duplicate_rows": duplicate_rows,

            "numeric_columns": numeric_columns,

            "infinite_values": infinite_values,

            "numeric_anomalies": numeric_anomalies,

            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum()
                / (1024 * 1024),
                2
            ),

        }

        print(f"Rows: {rows}")
        print(f"Columns: {columns}")
        print(f"Missing values: {total_missing}")
        print(f"Duplicate rows: {duplicate_rows}")
        print(f"Numeric columns: {len(numeric_columns)}")

        if missing_columns:

            print("\nColumns containing missing values:")

            for column, count in missing_columns.items():

                print(f"  {column}: {count}")

        else:

            print("No missing values detected.")

        if infinite_values:

            print("\nInfinite values detected:")

            print(infinite_values)

        if numeric_anomalies:

            print("\nNegative numeric values detected:")

            print(numeric_anomalies)

        print("\nDataset inspection completed.")

        return report

    except Exception as error:

        print(f"ERROR inspecting {file_path.name}: {error}")

        return {

            "dataset": file_path.name,

            "status": "failed",

            "error": str(error)

        }


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    print("\n" + "#" * 60)

    print("ECOTWIN DAY 8 - DATA QUALITY INSPECTION")

    print("#" * 60)

    reports = []

    for dataset in DATASETS:

        file_path = DATA_DIR / dataset

        if not file_path.exists():

            print(f"\nDataset not found: {dataset}")

            reports.append({

                "dataset": dataset,

                "status": "not_found"

            })

            continue

        report = inspect_dataset(file_path)

        reports.append(report)

    # Save JSON report

    json_path = RESULTS_DIR / "data_quality_report.json"

    with open(json_path, "w", encoding="utf-8") as file:

        json.dump(
            reports,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save CSV summary

    summary_rows = []

    for report in reports:

        summary_rows.append({

            "dataset": report.get("dataset"),

            "status": report.get("status"),

            "rows": report.get("rows", 0),

            "columns": report.get("columns", 0),

            "missing_values": report.get(
                "total_missing_values", 0
            ),

            "duplicate_rows": report.get(
                "duplicate_rows", 0
            ),

            "memory_usage_mb": report.get(
                "memory_usage_mb", 0
            ),

        })

    summary_df = pd.DataFrame(summary_rows)

    csv_path = RESULTS_DIR / "data_quality_summary.csv"

    summary_df.to_csv(csv_path, index=False)

    # Final summary

    print("\n" + "=" * 60)

    print("ECOTWIN DATA QUALITY SUMMARY")

    print("=" * 60)

    print(summary_df.to_string(index=False))

    print("\nReports saved successfully:")

    print(json_path)

    print(csv_path)

    print("\nDay 8 inspection completed!")


if __name__ == "__main__":

    main()
