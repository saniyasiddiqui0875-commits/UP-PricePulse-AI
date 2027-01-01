
import pandas as pd
import numpy as np

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    EXTERNAL_DATA_DIR,
    REPORTS_DIR
)

DATA_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"

WEIGHTS_FILE = (
    EXTERNAL_DATA_DIR
    / "all_india_cpi_2012_food_weights_benchmark.csv"
)

MONTHLY_OUTPUT = (
    REPORTS_DIR / "benchmark_weighted_up_food_inflation.csv"
)

SUMMARY_OUTPUT = (
    REPORTS_DIR / "benchmark_weighted_food_summary.csv"
)

EXPECTED_SUBGROUPS = 12


def main():

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["date"]
    )

    weights = pd.read_csv(WEIGHTS_FILE)

    # Exclude aggregate Food and Beverages series
    df = df[
        df["subgroup"] != "Food and Beverages-Overall"
    ].copy()

    df = df[
        ["date", "subgroup", "sector", "inflation"]
    ].copy()

    df["inflation"] = pd.to_numeric(
        df["inflation"],
        errors="coerce"
    )

    # Attach official All-India benchmark weights
    df = df.merge(
        weights[
            [
                "subgroup",
                "rural_weight_pct",
                "urban_weight_pct"
            ]
        ],
        on="subgroup",
        how="left",
        validate="many_to_one"
    )

    if df[
        ["rural_weight_pct", "urban_weight_pct"]
    ].isna().any().any():

        unmatched = df.loc[
            df["rural_weight_pct"].isna(),
            "subgroup"
        ].unique()

        raise ValueError(
            f"Missing weights for subgroups: {unmatched}"
        )

    df["weight_pct"] = np.where(
        df["sector"] == "Rural",
        df["rural_weight_pct"],
        df["urban_weight_pct"]
    )

    # Contribution to all-items inflation, in percentage points
    df["benchmark_all_items_contribution_pp"] = (
        df["inflation"] * df["weight_pct"] / 100
    )

    # Calculate only when all 12 subgroup inflation rates exist
    results = []

    for (date, sector), group in df.groupby(
        ["date", "sector"]
    ):

        valid = group.dropna(
            subset=["inflation"]
        )

        complete = (
            valid["subgroup"].nunique()
            == EXPECTED_SUBGROUPS
        )

        total_weight = valid["weight_pct"].sum()

        if complete:

            weighted_food_inflation = (
                valid["benchmark_all_items_contribution_pp"].sum()
                / total_weight
                * 100
            )

            all_items_contribution = (
                valid["benchmark_all_items_contribution_pp"].sum()
            )

        else:

            weighted_food_inflation = np.nan
            all_items_contribution = np.nan

        results.append({
            "date": date,
            "sector": sector,
            "available_subgroups": valid["subgroup"].nunique(),
            "weight_coverage_pct": total_weight,
            "complete_coverage": complete,
            "benchmark_weighted_food_inflation_pct": (
                weighted_food_inflation
            ),
            "benchmark_food_contribution_to_all_items_pp": (
                all_items_contribution
            )
        })

    monthly = pd.DataFrame(results)

    # Compare with the observed UP aggregate food inflation
    aggregate = pd.read_csv(
        DATA_FILE,
        parse_dates=["date"]
    )

    aggregate = aggregate[
        aggregate["subgroup"] == "Food and Beverages-Overall"
    ][
        ["date", "sector", "inflation"]
    ].rename(
        columns={
            "inflation": "observed_up_food_inflation_pct"
        }
    )

    monthly = monthly.merge(
        aggregate,
        on=["date", "sector"],
        how="left"
    )

    monthly["benchmark_minus_observed_pp"] = (
        monthly["benchmark_weighted_food_inflation_pct"]
        - monthly["observed_up_food_inflation_pct"]
    )

    monthly.to_csv(
        MONTHLY_OUTPUT,
        index=False
    )

    # Summary using complete-coverage months only
    summary_rows = []

    for sector, group in monthly.groupby("sector"):

        valid = group.dropna(
            subset=[
                "benchmark_weighted_food_inflation_pct",
                "observed_up_food_inflation_pct"
            ]
        )

        difference = valid["benchmark_minus_observed_pp"]

        summary_rows.append({
            "sector": sector,
            "complete_months": len(valid),
            "mean_benchmark_weighted_food_inflation": (
                valid["benchmark_weighted_food_inflation_pct"].mean()
            ),
            "mean_observed_up_food_inflation": (
                valid["observed_up_food_inflation_pct"].mean()
            ),
            "mean_difference_pp": difference.mean(),
            "mean_absolute_difference_pp": difference.abs().mean(),
            "rmse_pp": np.sqrt((difference ** 2).mean())
        })

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    print("\nBENCHMARK-WEIGHTED UP FOOD INFLATION")
    print("=" * 85)

    print(
        "Total monthly sector observations:",
        len(monthly)
    )

    print(
        "Complete-coverage observations:",
        int(monthly["complete_coverage"].sum())
    )

    print("\nSECTOR SUMMARY")
    print("-" * 85)

    print(summary.round(4).to_string(index=False))

    print("\nSAVED FILES")
    print(MONTHLY_OUTPUT)
    print(SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
