
import pandas as pd

from src.utils.paths import REPORTS_DIR

INPUT_FILE = (
    REPORTS_DIR
    / "weighted_food_subgroup_contributions.csv"
)

OUTPUT_FILE = (
    REPORTS_DIR
    / "food_contribution_dashboard_data.csv"
)


def main():

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    # Monthly total benchmark-weighted food inflation
    monthly = (
        df.groupby(["date", "sector"])
        .agg(
            benchmark_food_inflation=(
                "weighted_contribution_pp", "sum"
            ),
            subgroup_count=("subgroup", "nunique")
        )
        .reset_index()
    )

    # Highest positive contributor
    positive = df[
        df["weighted_contribution_pp"] > 0
    ].sort_values(
        ["date", "sector", "weighted_contribution_pp"],
        ascending=[True, True, False]
    )

    top_positive = (
        positive.groupby(["date", "sector"])
        .first()
        .reset_index()[
            [
                "date",
                "sector",
                "subgroup",
                "weighted_contribution_pp"
            ]
        ]
        .rename(columns={
            "subgroup": "top_positive_subgroup",
            "weighted_contribution_pp": "top_positive_contribution"
        })
    )

    # Largest negative contributor
    negative = df[
        df["weighted_contribution_pp"] < 0
    ].sort_values(
        ["date", "sector", "weighted_contribution_pp"],
        ascending=[True, True, True]
    )

    top_negative = (
        negative.groupby(["date", "sector"])
        .first()
        .reset_index()[
            [
                "date",
                "sector",
                "subgroup",
                "weighted_contribution_pp"
            ]
        ]
        .rename(columns={
            "subgroup": "top_negative_subgroup",
            "weighted_contribution_pp": "top_negative_contribution"
        })
    )

    result = monthly.merge(
        top_positive,
        on=["date", "sector"],
        how="left"
    )

    result = result.merge(
        top_negative,
        on=["date", "sector"],
        how="left"
    )

    # Rural–urban comparison
    wide = result.pivot(
        index="date",
        columns="sector",
        values="benchmark_food_inflation"
    ).reset_index()

    wide["rural_minus_urban_pp"] = (
        wide["Rural"] - wide["Urban"]
    )

    wide = wide.rename(columns={
        "Rural": "rural_benchmark_food_inflation",
        "Urban": "urban_benchmark_food_inflation"
    })

    result = result.merge(
        wide,
        on="date",
        how="left"
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nFOOD CONTRIBUTION DASHBOARD DATA")
    print("=" * 80)

    print("Monthly sector observations:", len(result))

    print(
        "Date range:",
        result["date"].min().date(),
        "to",
        result["date"].max().date()
    )

    print("\nSECTOR SUMMARY")

    print(
        result.groupby("sector")[
            "benchmark_food_inflation"
        ].agg(["mean", "std", "min", "max"]).round(4)
    )

    print("\nRURAL-URBAN DIFFERENTIAL")

    print(
        wide["rural_minus_urban_pp"]
        .describe()
        .round(4)
    )

    print("\nSAVED:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
