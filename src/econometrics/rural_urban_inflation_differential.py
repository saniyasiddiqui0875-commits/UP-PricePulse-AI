
import pandas as pd
import numpy as np

from scipy.stats import (
    pearsonr,
    spearmanr,
    ttest_ind,
    mannwhitneyu
)

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)


INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"

OUTPUT_MONTHLY = (
    PROCESSED_DATA_DIR /
    "rural_urban_inflation_differential.csv"
)

OUTPUT_SUMMARY = (
    REPORTS_DIR /
    "rural_urban_differential_summary.csv"
)

SUBGROUP = "Food and Beverages-Overall"


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(df["date"])

    df = df[
        df["subgroup"] == SUBGROUP
    ].copy()

    # Retain inflation values only
    df = df.dropna(
        subset=["inflation"]
    )

    # Reshape rural and urban observations
    wide = df.pivot(
        index="date",
        columns="sector",
        values="inflation"
    )

    wide = wide.rename(
        columns={
            "Rural": "rural_inflation",
            "Urban": "urban_inflation"
        }
    )

    # Keep matched monthly observations
    wide = wide.dropna(
        subset=[
            "rural_inflation",
            "urban_inflation"
        ]
    ).copy()

    # Rural minus Urban
    wide["inflation_differential"] = (
        wide["rural_inflation"]
        - wide["urban_inflation"]
    )

    wide["absolute_differential"] = (
        wide["inflation_differential"].abs()
    )

    wide["year"] = wide.index.year

    wide["period"] = np.select(
        [
            wide.index < pd.Timestamp("2020-03-01"),
            wide.index >= pd.Timestamp("2021-06-01")
        ],
        [
            "Pre-COVID",
            "Post-COVID"
        ],
        default="COVID/Recovery"
    )

    wide.to_csv(OUTPUT_MONTHLY)

    print("\nMONTHLY DATA")
    print("----------------------------------")
    print(wide.head(10))

    print("\nOVERALL DIFFERENTIAL")
    print("----------------------------------")

    print(
        "Matched observations:",
        len(wide)
    )

    print(
        "Mean differential:",
        round(
            wide["inflation_differential"].mean(),
            4
        )
    )

    print(
        "Median differential:",
        round(
            wide["inflation_differential"].median(),
            4
        )
    )

    print(
        "Differential standard deviation:",
        round(
            wide["inflation_differential"].std(),
            4
        )
    )

    print(
        "Mean absolute differential:",
        round(
            wide["absolute_differential"].mean(),
            4
        )
    )

    # Correlation
    pearson = pearsonr(
        wide["rural_inflation"],
        wide["urban_inflation"]
    )

    spearman = spearmanr(
        wide["rural_inflation"],
        wide["urban_inflation"]
    )

    print("\nRURAL-URBAN CORRELATION")
    print("----------------------------------")
    print("Pearson:", round(pearson.statistic, 4))
    print("Pearson p-value:", round(pearson.pvalue, 6))
    print("Spearman:", round(spearman.statistic, 4))
    print("Spearman p-value:", round(spearman.pvalue, 6))

    # Period-wise descriptive statistics
    summary = (
        wide.groupby("period")[
            [
                "rural_inflation",
                "urban_inflation",
                "inflation_differential",
                "absolute_differential"
            ]
        ]
        .agg(["count", "mean", "std", "median"])
    )

    print("\nPERIOD-WISE SUMMARY")
    print("----------------------------------")
    print(summary)

    # Paired comparisons by period
    print("\nPAIRED RURAL-URBAN TESTS")
    print("----------------------------------")

    for period in [
        "Pre-COVID",
        "COVID/Recovery",
        "Post-COVID"
    ]:

        subset = wide[
            wide["period"] == period
        ]

        if len(subset) < 2:
            continue

        paired = subset["inflation_differential"]

        t_stat, t_p = paired.mean() / (
            paired.std(ddof=1) / np.sqrt(len(paired))
        ), None

        from scipy.stats import t

        t_p = 2 * t.sf(
            abs(t_stat),
            df=len(paired) - 1
        )

        w_stat, w_p = wilcoxon_result = (
            None, None
        )

        from scipy.stats import wilcoxon

        w_stat, w_p = wilcoxon(
            subset["rural_inflation"],
            subset["urban_inflation"]
        )

        print(
            f"{period}: n={len(subset)}, "
            f"Mean difference={paired.mean():.4f}, "
            f"Paired t-test p={t_p:.6f}, "
            f"Wilcoxon p={w_p:.6f}"
        )

    summary.to_csv(OUTPUT_SUMMARY)

    print("\nSaved monthly data:", OUTPUT_MONTHLY)
    print("Saved summary:", OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
