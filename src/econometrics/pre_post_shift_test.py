
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR


SUBGROUP = "Food and Beverages-Overall"

PERIODS = {
    "Pre-COVID": ("2015-01-01", "2020-02-01"),
    "Post-COVID": ("2021-06-01", "2025-12-01")
}


def main():

    df = pd.read_csv(
        PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
    )

    df["date"] = pd.to_datetime(df["date"])

    results = []

    for sector in ["Rural", "Urban"]:

        sector_df = df[
            (df["sector"] == sector) &
            (df["subgroup"] == SUBGROUP)
        ]

        samples = {}

        for period, (start, end) in PERIODS.items():

            values = sector_df.loc[
                sector_df["date"].between(start, end),
                "inflation"
            ].dropna()

            samples[period] = values

        pre = samples["Pre-COVID"]
        post = samples["Post-COVID"]

        t_stat, t_p = ttest_ind(
            pre, post, equal_var=False
        )

        u_stat, u_p = mannwhitneyu(
            pre, post, alternative="two-sided"
        )

        results.append({
            "Sector": sector,
            "Pre_Observations": len(pre),
            "Post_Observations": len(post),
            "Pre_Mean": pre.mean(),
            "Post_Mean": post.mean(),
            "Mean_Difference": post.mean() - pre.mean(),
            "Welch_t_statistic": t_stat,
            "Welch_p_value": t_p,
            "Mann_Whitney_U": u_stat,
            "Mann_Whitney_p_value": u_p
        })

    result_df = pd.DataFrame(results)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    output = REPORTS_DIR / "pre_post_shift_test.csv"
    result_df.to_csv(output, index=False)

    print("\nPRE-COVID vs POST-COVID INFLATION TEST")
    print("=" * 65)
    print(result_df.to_string(index=False))
    print("\nSaved:", output)


if __name__ == "__main__":
    main()
