
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f as f_distribution

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
OUTPUT_FILE = REPORTS_DIR / "segmented_regression_final.csv"

SUBGROUP = "Food and Beverages-Overall"
BREAK_DATE = pd.Timestamp("2021-06-01")
MAX_LAG = 12


def calendar_hac(X, residuals, dates, max_lag=12):

    X = np.asarray(X, dtype=float)
    residuals = np.asarray(residuals, dtype=float)

    n, k = X.shape
    scores = X * residuals[:, None]

    meat = scores.T @ scores

    periods = pd.PeriodIndex(
        pd.to_datetime(dates),
        freq="M"
    )

    month_numbers = np.array(
        [p.ordinal for p in periods]
    )

    for lag in range(1, max_lag + 1):

        weight = 1 - lag / (max_lag + 1)

        for i in range(n):

            matches = np.where(
                month_numbers == month_numbers[i] + lag
            )[0]

            for j in matches:

                cross = np.outer(scores[j], scores[i])

                meat += weight * (cross + cross.T)

    bread = np.linalg.inv(X.T @ X)

    covariance = bread @ meat @ bread

    covariance *= n / (n - k)

    return covariance


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])

    all_results = []

    for sector in ["Rural", "Urban"]:

        data = df[
            (df["subgroup"] == SUBGROUP) &
            (df["sector"] == sector)
        ].copy()

        data = data[
            (
                (data["date"] >= "2015-01-01") &
                (data["date"] <= "2020-02-01")
            ) |
            (
                (data["date"] >= "2021-06-01") &
                (data["date"] <= "2025-12-01")
            )
        ].copy()

        data = data.dropna(
            subset=["inflation"]
        ).sort_values("date").reset_index(drop=True)

        data["time"] = (
            (data["date"].dt.year - 2015) * 12
            + data["date"].dt.month - 1
        )

        data["post"] = (
            data["date"] >= BREAK_DATE
        ).astype(int)

        break_position = (
            (2021 - 2015) * 12 + 5
        )

        data["time_after_break"] = np.where(
            data["post"] == 1,
            data["time"] - break_position,
            0
        )

        X = sm.add_constant(
            data[
                ["time", "post", "time_after_break"]
            ]
        )

        y = data["inflation"].astype(float)

        model = sm.OLS(y, X).fit()

        covariance = calendar_hac(
            X,
            model.resid,
            data["date"],
            MAX_LAG
        )

        standard_errors = np.sqrt(
            np.diag(covariance)
        )

        print("\n" + "=" * 55)
        print(sector.upper())
        print("=" * 55)

        print("Observations:", len(data))
        print("R-squared:", round(model.rsquared, 4))

        for i, term in enumerate(X.columns):

            coefficient = model.params.iloc[i]
            se = standard_errors[i]

            from scipy.stats import t

            p_value = 2 * t.sf(
                abs(coefficient / se),
                df=len(data) - X.shape[1]
            )

            print(
                f"{term:20s} "
                f"Coefficient={coefficient:.4f} "
                f"SE={se:.4f} "
                f"p={p_value:.4f}"
            )

            all_results.append({
                "Sector": sector,
                "Term": term,
                "Coefficient": coefficient,
                "HAC_Std_Error": se,
                "HAC_p_value": p_value,
                "Observations": len(data),
                "R_squared": model.rsquared
            })

        # Joint test of level and slope changes
        R = np.zeros((2, X.shape[1]))
        R[0, 2] = 1
        R[1, 3] = 1

        restriction = R @ np.asarray(model.params)

        restricted_cov = R @ covariance @ R.T

        joint_f = float(
            restriction.T
            @ np.linalg.inv(restricted_cov)
            @ restriction / 2
        )

        joint_p = float(
            f_distribution.sf(
                joint_f,
                2,
                len(data) - X.shape[1]
            )
        )

        print(
            f"\nJoint breakpoint test: "
            f"F={joint_f:.4f}, p={joint_p:.6f}"
        )

        all_results.append({
            "Sector": sector,
            "Term": "Joint_break_test",
            "Coefficient": np.nan,
            "HAC_Std_Error": joint_f,
            "HAC_p_value": joint_p,
            "Observations": len(data),
            "R_squared": model.rsquared
        })

    pd.DataFrame(all_results).to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
