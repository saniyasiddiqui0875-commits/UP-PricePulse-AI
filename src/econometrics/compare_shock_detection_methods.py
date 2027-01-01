
import pandas as pd
import numpy as np

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"

OUTPUT_FILE = REPORTS_DIR / "shock_method_comparison_corrected.csv"
SUBGROUP_OUTPUT = REPORTS_DIR / "shock_method_subgroup_comparison_corrected.csv"

WINDOW = 36
MIN_OBSERVATIONS = 24
THRESHOLD = 2.0


def main():

    df = pd.read_csv(INPUT_FILE, parse_dates=["date"])

    df = df[
        (df["subgroup"] != "Food and Beverages-Overall")
        & df["inflation"].notna()
    ].copy()

    results = []

    for (subgroup, sector), group in df.groupby(
        ["subgroup", "sector"]
    ):

        group = group.sort_values("date").copy()

        group = group.set_index("date")

        calendar = pd.date_range(
            group.index.min(),
            group.index.max(),
            freq="MS"
        )

        series = group["inflation"].reindex(calendar)

        # Full-sample Z-score
        static_mean = series.mean()
        static_sd = series.std()

        static_z = (
            (series - static_mean) / static_sd
        )

        # Rolling Z-score using previous 36 months
        rolling_mean = (
            series.rolling(
                WINDOW,
                min_periods=MIN_OBSERVATIONS
            )
            .mean()
            .shift(1)
        )

        rolling_sd = (
            series.rolling(
                WINDOW,
                min_periods=MIN_OBSERVATIONS
            )
            .std()
            .shift(1)
        )

        rolling_z = (
            (series - rolling_mean) / rolling_sd
        )

        temp = pd.DataFrame({
            "date": calendar,
            "inflation": series.values,
            "static_z": static_z.values,
            "rolling_z": rolling_z.values
        })

        temp["subgroup"] = subgroup
        temp["sector"] = sector

        results.append(temp)

    comparison = pd.concat(
        results,
        ignore_index=True
    )

    # Keep only observations evaluated by BOTH methods
    comparison = comparison.dropna(
        subset=["inflation", "static_z", "rolling_z"]
    ).copy()

    comparison["static_shock"] = (
        comparison["static_z"].abs() >= THRESHOLD
    )

    comparison["rolling_shock"] = (
        comparison["rolling_z"].abs() >= THRESHOLD
    )

    comparison["classification"] = np.select(
        [
            comparison["static_shock"]
            & comparison["rolling_shock"],

            comparison["static_shock"]
            & ~comparison["rolling_shock"],

            ~comparison["static_shock"]
            & comparison["rolling_shock"]
        ],
        [
            "Both methods",
            "Static only",
            "Rolling only"
        ],
        default="Neither"
    )

    comparison.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nCORRECTED SHOCK METHOD COMPARISON")
    print("=" * 75)

    print("Common observations:", len(comparison))
    print("Full-sample shocks:", int(comparison["static_shock"].sum()))
    print("Rolling shocks:", int(comparison["rolling_shock"].sum()))

    print("\nCLASSIFICATION")
    print("-" * 75)

    print(
        comparison["classification"]
        .value_counts()
        .to_string()
    )

    print("\nCOMPARISON BY SECTOR")
    print("-" * 75)

    sector_summary = (
        comparison.groupby("sector")
        .agg(
            observations=("inflation", "count"),
            static_shocks=("static_shock", "sum"),
            rolling_shocks=("rolling_shock", "sum")
        )
    )

    print(sector_summary.to_string())

    subgroup_summary = (
        comparison.groupby("subgroup")
        .agg(
            observations=("inflation", "count"),
            static_shocks=("static_shock", "sum"),
            rolling_shocks=("rolling_shock", "sum"),
            both_methods=("classification",
                          lambda x: (x == "Both methods").sum()),
            static_only=("classification",
                         lambda x: (x == "Static only").sum()),
            rolling_only=("classification",
                          lambda x: (x == "Rolling only").sum()),
            neither=("classification",
                     lambda x: (x == "Neither").sum())
        )
        .reset_index()
    )

    subgroup_summary.to_csv(
        SUBGROUP_OUTPUT,
        index=False
    )

    print("\nCOMPARISON BY FOOD SUBGROUP")
    print("-" * 75)

    print(
        subgroup_summary.sort_values(
            "rolling_shocks",
            ascending=False
        ).to_string(index=False)
    )

    print("\nSAVED FILES")
    print(OUTPUT_FILE)
    print(SUBGROUP_OUTPUT)


if __name__ == "__main__":
    main()
