
import numpy as np
import pandas as pd

from scipy.stats import norm

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)


INPUT_FILE = (
    PROCESSED_DATA_DIR /
    "rural_urban_inflation_differential.csv"
)

OUTPUT_FILE = (
    REPORTS_DIR /
    "rural_urban_differential_hac.csv"
)

BANDWIDTH = 12


def calendar_aware_hac(dates, values, bandwidth=12):

    dates = pd.to_datetime(dates)
    values = np.asarray(values, dtype=float)

    n = len(values)

    if n < 3:
        raise ValueError("Insufficient observations.")

    # Intercept-only regression: estimated mean differential
    mean_difference = np.mean(values)

    residuals = values - mean_difference

    # Convert dates into calendar-month numbers
    month_id = (
        dates.dt.year.to_numpy() * 12
        + dates.dt.month.to_numpy()
    )

    # Newey-West Bartlett covariance using actual
    # calendar-month distances
    long_run_variance = np.sum(residuals ** 2)

    for i in range(n):
        for j in range(i + 1, n):

            distance = month_id[j] - month_id[i]

            if distance <= 0:
                raise ValueError(
                    "Dates must be unique and sorted."
                )

            if distance <= bandwidth:

                weight = 1 - (
                    distance / (bandwidth + 1)
                )

                long_run_variance += (
                    2 * weight
                    * residuals[i]
                    * residuals[j]
                )

    # Finite-sample correction
    long_run_variance *= n / (n - 1)

    variance_of_mean = long_run_variance / (n ** 2)

    if variance_of_mean <= 0:
        raise ValueError(
            "Non-positive HAC variance. "
            "Check the data and bandwidth."
        )

    standard_error = np.sqrt(variance_of_mean)

    z_statistic = mean_difference / standard_error

    p_value = 2 * norm.sf(abs(z_statistic))

    critical_value = norm.ppf(0.975)

    lower_ci = (
        mean_difference - critical_value * standard_error
    )

    upper_ci = (
        mean_difference + critical_value * standard_error
    )

    return {
        "Observations": n,
        "Bandwidth_Months": bandwidth,
        "Mean_Differential_pp": mean_difference,
        "HAC_Standard_Error": standard_error,
        "Z_Statistic": z_statistic,
        "P_Value": p_value,
        "CI_95_Lower": lower_ci,
        "CI_95_Upper": upper_ci
    }


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    df = df.sort_values("date").reset_index(drop=True)

    if df["date"].duplicated().any():
        raise ValueError("Duplicate monthly dates found.")

    required_columns = [
        "rural_inflation",
        "urban_inflation",
        "inflation_differential"
    ]

    if df[required_columns].isna().any().any():
        raise ValueError("Missing values found in matched data.")

    # Verify the differential definition
    calculated = (
        df["rural_inflation"]
        - df["urban_inflation"]
    )

    if not np.allclose(
        calculated,
        df["inflation_differential"],
        atol=1e-8
    ):
        raise ValueError(
            "Differential does not match Rural minus Urban."
        )

    result = calendar_aware_hac(
        df["date"],
        df["inflation_differential"],
        bandwidth=BANDWIDTH
    )

    output = pd.DataFrame([result])

    output.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nCALENDAR-AWARE NEWEY-WEST HAC TEST")
    print("=" * 50)

    for key, value in result.items():

        if isinstance(value, (int, np.integer)):
            print(f"{key}: {value}")
        else:
            print(f"{key}: {value:.6f}")

    print("\nHYPOTHESIS")
    print("H0: Mean rural-urban differential = 0")
    print("H1: Mean rural-urban differential is not 0")

    print("\nINTERPRETATION")
    if result["P_Value"] < 0.05:
        print(
            "Reject H0 at the 5% significance level."
        )
    else:
        print(
            "Fail to reject H0 at the 5% significance level."
        )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
