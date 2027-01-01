
import pandas as pd
import numpy as np

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)


INPUT_FILE = (
    PROCESSED_DATA_DIR /
    "up_food_cpi_cleaned.csv"
)

OUTPUT_EVENTS = (
    REPORTS_DIR /
    "food_inflation_shock_events.csv"
)

OUTPUT_SUMMARY = (
    REPORTS_DIR /
    "food_inflation_shock_summary.csv"
)

OUTPUT_COMPARISON = (
    REPORTS_DIR /
    "rural_urban_shock_comparison.csv"
)

THRESHOLD = 2.0


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    df = df[
        df["subgroup"] != "Food and Beverages-Overall"
    ].copy()

    df = df.dropna(
        subset=["inflation"]
    )

    df = df.sort_values(
        ["subgroup", "sector", "date"]
    )

    # Standardise within each subgroup and sector
    grouped = df.groupby(
        ["subgroup", "sector"]
    )["inflation"]

    df["historical_mean"] = grouped.transform("mean")
    df["historical_sd"] = grouped.transform("std")

    df["z_score"] = (
        df["inflation"] - df["historical_mean"]
    ) / df["historical_sd"]

    # Classify unusual inflation observations
    df["shock_type"] = np.select(
        [
            df["z_score"] >= THRESHOLD,
            df["z_score"] <= -THRESHOLD
        ],
        [
            "Positive inflation shock",
            "Negative inflation shock"
        ],
        default="Normal"
    )

    df["is_shock"] = (
        df["z_score"].abs() >= THRESHOLD
    )

    events = df[
        df["is_shock"]
    ].copy()

    events = events.sort_values(
        ["date", "subgroup", "sector"]
    )

    events.to_csv(
        OUTPUT_EVENTS,
        index=False
    )

    # Summary by subgroup and sector
    summary = (
        df.groupby(["subgroup", "sector"])
        .agg(
            observations=("inflation", "count"),
            average_inflation=("inflation", "mean"),
            inflation_sd=("inflation", "std"),
            positive_shocks=(
                "shock_type",
                lambda x: (x == "Positive inflation shock").sum()
            ),
            negative_shocks=(
                "shock_type",
                lambda x: (x == "Negative inflation shock").sum()
            ),
            total_shocks=("is_shock", "sum")
        )
        .reset_index()
    )

    summary["shock_frequency_pct"] = (
        summary["total_shocks"]
        / summary["observations"] * 100
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False
    )

    # Compare rural and urban shocks in the same months
    shock_wide = df.pivot(
        index=["date", "subgroup"],
        columns="sector",
        values="is_shock"
    ).reset_index()

    shock_wide = shock_wide.dropna(
        subset=["Rural", "Urban"]
    )

    shock_wide["rural_shock"] = (
        shock_wide["Rural"].astype(bool)
    )

    shock_wide["urban_shock"] = (
        shock_wide["Urban"].astype(bool)
    )

    shock_wide["shock_pattern"] = np.select(
        [
            shock_wide["rural_shock"]
            & shock_wide["urban_shock"],

            shock_wide["rural_shock"],

            shock_wide["urban_shock"]
        ],
        [
            "Both sectors",
            "Rural only",
            "Urban only"
        ],
        default="Neither"
    )

    shock_wide.to_csv(
        OUTPUT_COMPARISON,
        index=False
    )

    # Print results
    print("\nFOOD INFLATION SHOCK DETECTION")
    print("=" * 75)

    print("Shock threshold: |Z-score| >=", THRESHOLD)
    print("Total observations:", len(df))
    print("Total detected shocks:", len(events))

    print("\nSHOCK SUMMARY BY SUBGROUP AND SECTOR")
    print("-" * 75)

    print(
        summary.sort_values(
            "total_shocks",
            ascending=False
        ).round(3).to_string(index=False)
    )

    print("\nRURAL-URBAN SHOCK COMPARISON")
    print("-" * 75)

    print(
        shock_wide["shock_pattern"]
        .value_counts()
        .to_string()
    )

    print("\nMOST FREQUENT SHOCK CATEGORIES")
    print("-" * 75)

    subgroup_summary = (
        summary.groupby("subgroup")
        .agg(
            total_shocks=("total_shocks", "sum"),
            average_shock_frequency=(
                "shock_frequency_pct", "mean"
            )
        )
        .sort_values(
            "total_shocks",
            ascending=False
        )
    )

    print(
        subgroup_summary.head(10).round(3).to_string()
    )

    print("\nSAVED FILES")
    print(OUTPUT_EVENTS)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_COMPARISON)


if __name__ == "__main__":
    main()
