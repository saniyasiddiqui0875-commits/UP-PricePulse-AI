
import numpy as np
import pandas as pd
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import f as f_distribution

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)


INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
OUTPUT_FILE = REPORTS_DIR / "calendar_aware_break_test.csv"

SUBGROUP = "Food and Beverages-Overall"
MAX_LAG = 12


def calendar_aware_hac(X, residuals, dates, max_lag=12):

    """
    Newey-West HAC covariance using actual calendar-month distances.

    Observations separated by missing calendar months are not
    incorrectly treated as adjacent observations.
    """

    X = np.asarray(X, dtype=float)
    residuals = np.asarray(residuals, dtype=float)

    n, k = X.shape

    scores = X * residuals[:, None]

    meat = scores.T @ scores

    date_periods = pd.PeriodIndex(
        pd.to_datetime(dates),
        freq="M"
    )

    month_numbers = np.array(
        [period.ordinal for period in date_periods]
    )

    for lag in range(1, max_lag + 1):

        weight = 1 - lag / (max_lag + 1)

        for i in range(n):

            matching = np.where(
                month_numbers == month_numbers[i] + lag
            )[0]

            for j in matching:

                cross_product = np.outer(
                    scores[j],
                    scores[i]
                )

                meat += weight * (
                    cross_product + cross_product.T
                )

    bread = np.linalg.inv(X.T @ X)

    covariance = bread @ meat @ bread

    # Small-sample degrees-of-freedom correction
    covariance *= n / (n - k)

    return covariance


def joint_break_test(params, covariance, n, k):

    """
    Joint test:
    H0: post = 0 and time_after_break = 0
    """

    R = np.zeros((2, k))

    R[0, 2] = 1
    R[1, 3] = 1

    restriction = R @ params

    restricted_covariance = (
        R @ covariance @ R.T
    )

    statistic = float(
        restriction.T
        @ np.linalg.inv(restricted_covariance)
        @ restriction
        / 2
    )

    p_value = float(
        f_distribution.sf(statistic, 2, n - k)
    )

    return statistic, p_value


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(df["date"])

    df = df[
        df["subgroup"] == SUBGROUP
    ].copy()

    results = []

    for sector in ["Rural", "Urban"]:

        data = df[
            df["sector"] == sector
        ].copy()

        data = data.sort_values("date")

        # Exclude the short intermediate segment and
        # retain the two longer historical periods.
        pre = data[
            (data["date"] >= "2015-01-01") &
            (data["date"] <= "2020-02-01")
        ]

        post = data[
            (data["date"] >= "2021-06-01") &
            (data["date"] <= "2025-12-01")
        ]

        data = pd.concat(
            [pre, post]
        ).sort_values("date").reset_index(drop=True)

        data = data.dropna(
            subset=["inflation"]
        ).copy()

        # Calendar-based time trend
        data["time"] = (
            (data["date"].dt.year - 2015) * 12
            + data["date"].dt.month - 1
        )

        data["post"] = (
            data["date"] >= "2021-06-01"
        ).astype(int)

        data["time_after_break"] = np.where(
            data["post"] == 1,
            (
                (data["date"].dt.year - 2021) * 12
                + data["date"].dt.month - 6
            ),
            0
        )

        X = data[
            ["time", "post", "time_after_break"]
        ]

        X = sm.add_constant(X)

        y = data["inflation"].astype(float)

        model = sm.OLS(y, X).fit()

        # HC3 covariance
        hc3_cov = model.get_robustcov_results(
            cov_type="HC3"
        ).cov_params()

        # Calendar-aware HAC covariance
        hac_cov = calendar_aware_hac(
            X,
            model.resid,
            data["date"],
            MAX_LAG
        )

        k = X.shape[1]
        n = len(data)

        hac_params = np.asarray(model.params)

        hc3_joint_f, hc3_joint_p = joint_break_test(
            hac_params,
            hc3_cov,
            n,
            k
        )

        hac_joint_f, hac_joint_p = joint_break_test(
            hac_params,
            hac_cov,
            n,
            k
        )

        print("\n" + "=" * 55)
        print(sector.upper())
        print("=" * 55)

        print("Observations:", n)
        print("R-squared:", round(model.rsquared, 4))
        print("Durbin-Watson:", round(
            sm.stats.stattools.durbin_watson(model.resid), 4
        ))

        print("\nCALENDAR-AWARE HAC COEFFICIENTS")

        standard_errors = np.sqrt(
            np.diag(hac_cov)
        )

        for i, name in enumerate(X.columns):

            t_stat = (
                hac_params[i] / standard_errors[i]
            )

            from scipy.stats import t

            p_value = 2 * t.sf(
                abs(t_stat),
                df=n-k
            )

            print(
                f"{name:20s} "
                f"Coefficient={hac_params[i]:.4f} "
                f"SE={standard_errors[i]:.4f} "
                f"p={p_value:.4f}"
            )

            results.append({
                "Sector": sector,
                "Term": name,
                "Coefficient": hac_params[i],
                "HAC_Std_Error": standard_errors[i],
                "HAC_p_value": p_value,
                "Observations": n
            })

        print("\nJOINT BREAK TEST")
        print(
            f"HC3: F={hc3_joint_f:.4f}, "
            f"p={hc3_joint_p:.6f}"
        )
        print(
            f"Calendar-aware HAC: F={hac_joint_f:.4f}, "
            f"p={hac_joint_p:.6f}"
        )

        results.append({
            "Sector": sector,
            "Term": "Joint_break_test_HC3",
            "Coefficient": np.nan,
            "HAC_Std_Error": hc3_joint_f,
            "HAC_p_value": hc3_joint_p,
            "Observations": n
        })

        results.append({
            "Sector": sector,
            "Term": "Joint_break_test_Calendar_HAC",
            "Coefficient": np.nan,
            "HAC_Std_Error": hac_joint_f,
            "HAC_p_value": hac_joint_p,
            "Observations": n
        })

    output = pd.DataFrame(results)

    output.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
