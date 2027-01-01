
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.paths import REPORTS_DIR

INPUT_FILE = (
    REPORTS_DIR
    / "food_contribution_dashboard_data.csv"
)


def main():

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    rural = df[df["sector"] == "Rural"].copy()
    urban = df[df["sector"] == "Urban"].copy()

    # 1. Rural vs Urban benchmark-weighted inflation
    plt.figure(figsize=(13, 6))

    plt.plot(
        rural["date"],
        rural["benchmark_food_inflation"],
        label="Rural"
    )

    plt.plot(
        urban["date"],
        urban["benchmark_food_inflation"],
        label="Urban"
    )

    plt.axhline(0, linewidth=0.8)

    plt.title(
        "UP Food Inflation: Benchmark-Weighted Rural vs Urban"
    )
    plt.xlabel("Year")
    plt.ylabel("Inflation (%)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "benchmark_food_inflation_trend.png",
        dpi=300
    )

    plt.close()

    # 2. Rural-Urban differential
    wide = df[
        [
            "date",
            "rural_minus_urban_pp"
        ]
    ].drop_duplicates("date")

    plt.figure(figsize=(13, 5))

    plt.plot(
        wide["date"],
        wide["rural_minus_urban_pp"]
    )

    plt.axhline(0, linewidth=0.9)
    plt.axhline(
        wide["rural_minus_urban_pp"].mean(),
        linestyle="--",
        label="Mean differential"
    )

    plt.title(
        "Rural–Urban Benchmark-Weighted Food Inflation Differential"
    )
    plt.xlabel("Year")
    plt.ylabel("Rural minus Urban (percentage points)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "benchmark_food_inflation_differential.png",
        dpi=300
    )

    plt.close()

    # 3. Distribution by sector
    plt.figure(figsize=(8, 6))

    plt.boxplot(
        [
            rural["benchmark_food_inflation"].dropna(),
            urban["benchmark_food_inflation"].dropna()
        ],
        tick_labels=["Rural", "Urban"]
    )

    plt.title(
        "Distribution of Benchmark-Weighted Food Inflation"
    )
    plt.ylabel("Inflation (%)")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "benchmark_food_inflation_distribution.png",
        dpi=300
    )

    plt.close()

    # 4. Average subgroup contributions
    contribution_file = (
        REPORTS_DIR
        / "weighted_food_subgroup_contributions.csv"
    )

    contributions = pd.read_csv(
        contribution_file
    )

    summary = (
        contributions.groupby(
            ["subgroup", "sector"]
        )["weighted_contribution_pp"]
        .mean()
        .unstack()
    )

    summary = summary.sort_values(
        "Rural",
        ascending=True
    )

    summary.plot(
        kind="barh",
        figsize=(11, 8)
    )

    plt.title(
        "Average Food Subgroup Contribution to Benchmark-Weighted Inflation"
    )
    plt.xlabel("Contribution (percentage points)")
    plt.ylabel("Food subgroup")
    plt.grid(axis="x", alpha=0.25)
    plt.legend(title="Sector")
    plt.tight_layout()

    plt.savefig(
        REPORTS_DIR / "benchmark_food_subgroup_contributions.png",
        dpi=300
    )

    plt.close()

    print("\nFOOD CONTRIBUTION DASHBOARD CHARTS GENERATED")
    print("=" * 75)

    for filename in [
        "benchmark_food_inflation_trend.png",
        "benchmark_food_inflation_differential.png",
        "benchmark_food_inflation_distribution.png",
        "benchmark_food_subgroup_contributions.png"
    ]:

        print(REPORTS_DIR / filename)


if __name__ == "__main__":
    main()
