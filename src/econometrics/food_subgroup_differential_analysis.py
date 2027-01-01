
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

OUTPUT_FILE = (
    REPORTS_DIR /
    "food_subgroup_differential_analysis.csv"
)

OUTPUT_MONTHLY = (
    PROCESSED_DATA_DIR /
    "food_subgroup_monthly_differentials.csv"
)


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(df["date"])

    # Exclude overall aggregate to avoid duplication
    df = df[
        df["subgroup"] != "Food and Beverages-Overall"
    ].copy()

    df = df.dropna(
        subset=["inflation"]
    )

    # Align rural and urban inflation by subgroup and date
    wide = df.pivot_table(
        index=["date", "subgroup"],
        columns="sector",
        values="inflation",
        aggfunc="first"
    )

    wide = wide.rename(
        columns={
            "Rural": "rural_inflation",
            "Urban": "urban_inflation"
        }
    )

    wide = wide.dropna(
        subset=[
            "rural_inflation",
            "urban_inflation"
        ]
    ).reset_index()

    # Calculate rural minus urban differential
    wide["differential_pp"] = (
        wide["rural_inflation"]
        - wide["urban_inflation"]
    )

    wide["absolute_differential_pp"] = (
        wide["differential_pp"].abs()
    )

    wide["rural_higher"] = (
        wide["differential_pp"] > 0
    )

    wide["urban_higher"] = (
        wide["differential_pp"] < 0
    )

    wide["equal_inflation"] = (
        wide["differential_pp"] == 0
    )

    wide.to_csv(
        OUTPUT_MONTHLY,
        index=False
    )

    # Subgroup-level descriptive analysis
    summary = (
        wide.groupby("subgroup")
        .agg(
            matched_months=("differential_pp", "count"),
            rural_mean=("rural_inflation", "mean"),
            urban_mean=("urban_inflation", "mean"),
            mean_differential=("differential_pp", "mean"),
            median_differential=("differential_pp", "median"),
            differential_sd=("differential_pp", "std"),
            mean_absolute_differential=(
                "absolute_differential_pp", "mean"
            ),
            maximum_absolute_differential=(
                "absolute_differential_pp", "max"
            ),
            rural_higher_months=("rural_higher", "sum"),
            urban_higher_months=("urban_higher", "sum"),
            equal_months=("equal_inflation", "sum")
        )
        .reset_index()
    )

    summary = summary.sort_values(
        "mean_absolute_differential",
        ascending=False
    )

    summary.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nFOOD SUBGROUP DIFFERENTIAL ANALYSIS")
    print("=" * 65)

    print(
        summary.round(4).to_string(index=False)
    )

    print("\nTOP 5 SUBGROUPS BY MEAN ABSOLUTE DIFFERENTIAL")
    print("-" * 65)

    print(
        summary[
            [
                "subgroup",
                "matched_months",
                "mean_differential",
                "mean_absolute_differential"
            ]
        ].head(5).round(4).to_string(index=False)
    )

    print("\nTOP 5 SUBGROUPS BY DIFFERENTIAL VOLATILITY")
    print("-" * 65)

    volatility = summary.sort_values(
        "differential_sd",
        ascending=False
    )

    print(
        volatility[
            [
                "subgroup",
                "differential_sd",
                "matched_months"
            ]
        ].head(5).round(4).to_string(index=False)
    )

    print("\nSAVED FILES")
    print(OUTPUT_FILE)
    print(OUTPUT_MONTHLY)


if __name__ == "__main__":
    main()
