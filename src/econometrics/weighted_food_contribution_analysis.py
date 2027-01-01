
import pandas as pd
import numpy as np

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    EXTERNAL_DATA_DIR,
    REPORTS_DIR
)

CPI_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"

WEIGHT_FILE = (
    EXTERNAL_DATA_DIR
    / "all_india_cpi_2012_food_weights_benchmark.csv"
)

OUTPUT_MONTHLY = (
    REPORTS_DIR / "weighted_food_subgroup_contributions.csv"
)

OUTPUT_SUMMARY = (
    REPORTS_DIR / "weighted_food_contribution_summary.csv"
)


def main():

    df = pd.read_csv(CPI_FILE, parse_dates=["date"])
    weights = pd.read_csv(WEIGHT_FILE)

    # Exclude aggregate Food and Beverages series
    df = df[
        df["subgroup"] != "Food and Beverages-Overall"
    ].copy()

    df = df.dropna(
        subset=["inflation"]
    )

    df = df.merge(
        weights[
            [
                "subgroup",
                "rural_weight_pct",
                "urban_weight_pct"
            ]
        ],
        on="subgroup",
        how="inner",
        validate="many_to_one"
    )

    if df.empty:
        raise ValueError(
            "No matching subgroup observations and weights."
        )

    # Select sector-specific expenditure weights
    df["weight_pct"] = np.where(
        df["sector"] == "Rural",
        df["rural_weight_pct"],
        df["urban_weight_pct"]
    )

    # Normalize within the 12 included food subgroups
    df["sector_weight_total"] = (
        df.groupby(["date", "sector"])["weight_pct"]
        .transform("sum")
    )

    df["normalized_weight"] = (
        df["weight_pct"] / df["sector_weight_total"]
    )

    # Contribution to benchmark-weighted food inflation
    df["weighted_contribution_pp"] = (
        df["normalized_weight"] * df["inflation"]
    )

    df["absolute_contribution_pp"] = (
        df["weighted_contribution_pp"].abs()
    )

    df.to_csv(
        OUTPUT_MONTHLY,
        index=False
    )

    summary = (
        df.groupby(["subgroup", "sector"])
        .agg(
            observations=("inflation", "count"),
            mean_inflation=("inflation", "mean"),
            mean_weighted_contribution=(
                "weighted_contribution_pp", "mean"
            ),
            mean_absolute_contribution=(
                "absolute_contribution_pp", "mean"
            ),
            maximum_absolute_contribution=(
                "absolute_contribution_pp", "max"
            ),
            benchmark_weight_pct=("weight_pct", "first")
        )
        .reset_index()
    )

    summary = summary.sort_values(
        ["sector", "mean_absolute_contribution"],
        ascending=[True, False]
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False
    )

    print("\nWEIGHTED FOOD SUBGROUP CONTRIBUTION ANALYSIS")
    print("=" * 90)

    for sector in ["Rural", "Urban"]:

        sector_data = summary[
            summary["sector"] == sector
        ]

        print(f"\n{sector.upper()} CONTRIBUTION RANKING")
        print("-" * 90)

        print(
            sector_data[
                [
                    "subgroup",
                    "benchmark_weight_pct",
                    "mean_inflation",
                    "mean_weighted_contribution",
                    "mean_absolute_contribution"
                ]
            ].round(4).to_string(index=False)
        )

    print("\nSAVED FILES")
    print(OUTPUT_MONTHLY)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
