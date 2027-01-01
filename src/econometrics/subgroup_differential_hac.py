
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
    "subgroup_differential_hac.csv"
)

BANDWIDTH = 12


def calendar_aware_hac(dates, values):

    dates = pd.to_datetime(dates)
    values = np.asarray(values, dtype=float)

    n = len(values)

    if n < 3:
        raise ValueError("Insufficient observations.")

    mean_difference = values.mean()
    residuals = values - mean_difference

    month_id = (
        dates.dt.year.to_numpy() * 12
        + dates.dt.month.to_numpy()
    )

    long_run_variance = np.sum(residuals ** 2)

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

                long_run_variance += (
                    2 * weight
                    * residuals[i]
                    * residuals[j]
                )

    long_run_variance *= n / (n - 1)

    variance_of_mean = long_run_variance / (n ** 2)

    if variance_of_mean <= 0:
        raise ValueError("Non-positive HAC variance.")

    hac_se = np.sqrt(variance_of_mean)

    z_stat = mean_difference / hac_se

    p_value = 2 * norm.sf(abs(z_stat))

    critical_value = norm.ppf(0.975)

    return {
        "Observations": n,
        "Mean_Differential_pp": mean_difference,
        "HAC_Standard_Error": hac_se,
        "Z_Statistic": z_stat,
        "P_Value": p_value,
        "CI_95_Lower": mean_difference - critical_value * hac_se,
        "CI_95_Upper": mean_difference + critical_value * hac_se
    }


def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    m = len(p_values)
    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted = sorted_p * m / np.arange(1, m + 1)

    # Enforce monotonicity
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]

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

        result = calendar_aware_hac(
            group["date"],
            group["differential_pp"]
        )

        result["Subgroup"] = subgroup
        result["Bandwidth_Months"] = BANDWIDTH

        results.append(result)

    output = pd.DataFrame(results)

    # Multiple-testing adjustment
    output["BH_Adjusted_P_Value"] = (
        benjamini_hochberg(output["P_Value"])
    )

    output["Significant_5pct"] = (
        output["BH_Adjusted_P_Value"] < 0.05
    )

    output = output.sort_values(
        "BH_Adjusted_P_Value"
    )

    columns = [
        "Subgroup",
        "Observations",
        "Mean_Differential_pp",
        "HAC_Standard_Error",
        "Z_Statistic",
        "P_Value",
        "BH_Adjusted_P_Value",
        "CI_95_Lower",
        "CI_95_Upper",
        "Significant_5pct",
        "Bandwidth_Months"
    ]

    output = output[columns]

    output.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSUBGROUP-LEVEL CALENDAR-AWARE HAC RESULTS")
    print("=" * 90)

    print(
        output.round(5).to_string(index=False)
    )

    print("\nMULTIPLE TESTING")
    print("-" * 90)
    print("Method: Benjamini-Hochberg FDR")
    print("Number of subgroup tests:", len(output))
    print(
        "Significant after adjustment:",
        int(output["Significant_5pct"].sum())
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
