
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.stats.diagnostic import breaks_cusumolsresid
from statsmodels.tsa.stattools import adfuller

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR


SUBGROUP = "Food and Beverages-Overall"

# Define analytical regimes
REGIMES = {
    "Pre-COVID": ("2015-01-01", "2020-02-01"),
    "COVID and Recovery": ("2020-08-01", "2021-02-01"),
    "Post-COVID": ("2021-06-01", "2025-12-01")
}


def analyse_sector(df, sector):

    sector_df = df[
        (df["sector"] == sector) &
        (df["subgroup"] == SUBGROUP)
    ].copy()

    sector_df["date"] = pd.to_datetime(sector_df["date"])

    sector_df = sector_df.sort_values("date")

    print(f"\n{sector.upper()} STRUCTURAL BREAK ANALYSIS")
    print("-" * 60)

    results = []

    for regime, (start, end) in REGIMES.items():

        period = sector_df[
            (sector_df["date"] >= start) &
            (sector_df["date"] <= end)
        ]["inflation"].dropna()

        results.append({
            "Sector": sector,
            "Regime": regime,
            "Observations": len(period),
            "Mean_Inflation": period.mean(),
            "Median_Inflation": period.median(),
            "Std_Inflation": period.std(),
            "Minimum": period.min(),
            "Maximum": period.max()
        })

        print(
            f"{regime}: n={len(period)}, "
            f"Mean={period.mean():.3f}, "
            f"SD={period.std():.3f}"
        )

    return results


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
    )

    all_results = []

    for sector in ["Rural", "Urban"]:

        results = analyse_sector(df, sector)
        all_results.extend(results)

    summary = pd.DataFrame(all_results)

    output = REPORTS_DIR / "structural_regime_summary.csv"

    summary.to_csv(output, index=False)

    print("\nSTRUCTURAL REGIME SUMMARY")
    print("=" * 65)
    print(summary.to_string(index=False))

    print("\nSaved:", output)

    # Rural-urban regime comparison chart
    for metric, ylabel in [
        ("Mean_Inflation", "Mean Inflation (%)"),
        ("Std_Inflation", "Inflation Standard Deviation")
    ]:

        pivot = summary.pivot(
            index="Regime",
            columns="Sector",
            values=metric
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(10, 5)
        )

        ax.set_title(f"Rural vs Urban: {ylabel} by Regime")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Regime")
        ax.tick_params(axis="x", rotation=0)

        plt.tight_layout()

        chart_path = REPORTS_DIR / (
            f"structural_regime_{metric.lower()}.png"
        )

        plt.savefig(chart_path, dpi=300)
        plt.close()

        print("Chart saved:", chart_path)


if __name__ == "__main__":
    main()
