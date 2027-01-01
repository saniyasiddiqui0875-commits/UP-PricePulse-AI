
import numpy as np
import pandas as pd

from scipy.stats import norm

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)


INPUT_FILE = (
    PROCESSED_DATA_DIR /
    "food_subgroup_monthly_differentials.csv"
)

OUTPUT_FILE = (
    REPORTS_DIR /
    "subgroup_pre_post_differential.csv"
)

BANDWIDTH = 12


def calendar_aware_hac(dates, X, y):

    dates = pd.to_datetime(dates)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    n, k = X.shape

    if n <= k:
        raise ValueError("Insufficient observations.")

    if np.linalg.matrix_rank(X) < k:
        raise ValueError("Regression design is rank deficient.")

    # OLS estimates
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y

    residuals = y - X @ beta

    # Regression scores
    scores = X * residuals[:, None]

    # Actual calendar-month identifiers
    month_id = (
        dates.dt.year.to_numpy() * 12
        + dates.dt.month.to_numpy()
    )

    meat = scores.T @ scores

    for i in range(n):
        for j in range(i + 1, n):

            distance = month_id[j] - month_id[i]

            if distance <= 0:
                raise ValueError(
                    "Dates must be unique and sorted."
                )

            if distance <= BANDWIDTH:

                weight = 1 - (
                    distance / (BANDWIDTH + 1)
                )

                cross = np.outer(
                    scores[i],
                    scores[j]
                )

                meat += weight * (
                    cross + cross.T
                )

    # Finite-sample correction
    meat *= n / (n - k)

    covariance = xtx_inv @ meat @ xtx_inv

    standard_errors = np.sqrt(
        np.maximum(np.diag(covariance), 0)
    )

    return beta, standard_errors


def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    m = len(p_values)
    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted = (
        sorted_p * m / np.arange(1, m + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty(m)
    result[order] = adjusted

    return result


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    # Exclude COVID/recovery period
    df = df[
        (
            (df["date"] >= "2015-01-01")
            & (df["date"] <= "2020-02-01")
        )
        |
        (
            (df["date"] >= "2021-06-01")
            & (df["date"] <= "2025-12-01")
        )
    ].copy()

    df = df.sort_values(
        ["subgroup", "date"]
    )

    results = []

    for subgroup, group in df.groupby("subgroup"):

        group = group.dropna(
            subset=["differential_pp"]
        ).sort_values("date")

        if group["date"].duplicated().any():
            raise ValueError(
                f"Duplicate dates in {subgroup}"
            )

        group["post"] = (
            group["date"] >= "2021-06-01"
        ).astype(int)

        pre = group[
            group["post"] == 0
        ]["differential_pp"]

        post = group[
            group["post"] == 1
        ]["differential_pp"]

        if len(pre) < 2 or len(post) < 2:
            continue

        # Intercept = pre-COVID mean
        # Post coefficient = change in mean differential
        X = np.column_stack([
            np.ones(len(group)),
            group["post"].to_numpy()
        ])

        y = group["differential_pp"].to_numpy()

        beta, se = calendar_aware_hac(
            group["date"],
            X,
            y
        )

        change = beta[1]
        change_se = se[1]

        z_stat = change / change_se

        p_value = 2 * norm.sf(abs(z_stat))

        critical = norm.ppf(0.975)

        results.append({

            "Subgroup": subgroup,

            "Pre_Observations": len(pre),

            "Post_Observations": len(post),

            "Pre_Mean_Differential_pp": pre.mean(),

            "Post_Mean_Differential_pp": post.mean(),

            "Change_in_Differential_pp": change,

            "HAC_Standard_Error": change_se,

            "Z_Statistic": z_stat,

            "P_Value": p_value,

            "CI_95_Lower": change - critical * change_se,

            "CI_95_Upper": change + critical * change_se

        })

    output = pd.DataFrame(results)

    if output.empty:
        raise ValueError("No valid subgroup results generated.")

    output["BH_Adjusted_P_Value"] = (
        benjamini_hochberg(output["P_Value"])
    )

    output["Significant_5pct"] = (
        output["BH_Adjusted_P_Value"] < 0.05
    )

    output = output.sort_values(
        "BH_Adjusted_P_Value"
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSUBGROUP PRE-POST DIFFERENTIAL ANALYSIS")
    print("=" * 110)

    print(output.round(5).to_string(index=False))

    print("\nMULTIPLE TESTING")
    print("-" * 110)

    print("Method: Calendar-aware Bartlett HAC")
    print("Bandwidth:", BANDWIDTH, "calendar months")
    print("Adjustment: Benjamini-Hochberg FDR")
    print("Subgroups tested:", len(output))

    print(
        "Significant after adjustment:",
        int(output["Significant_5pct"].sum())
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
