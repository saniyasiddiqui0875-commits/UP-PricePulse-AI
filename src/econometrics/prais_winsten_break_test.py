
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import chi2
from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
OUTPUT_FILE = REPORTS_DIR / "prais_winsten_break_test.csv"

SUBGROUP = "Food and Beverages-Overall"


def prepare_data(df, sector):

    data = df[
        (df["subgroup"] == SUBGROUP) &
        (df["sector"] == sector)
    ].copy()

    data["date"] = pd.to_datetime(data["date"])

    pre = data[
        (data["date"] >= "2015-01-01") &
        (data["date"] <= "2020-02-01")
    ]

    post = data[
        (data["date"] >= "2021-06-01") &
        (data["date"] <= "2025-12-01")
    ]

    data = pd.concat([pre, post]).sort_values("date")

    # Keep the actual calendar sequence.
    # Missing months remain missing.
    full_index = pd.date_range(
        "2015-01-01",
        "2025-12-01",
        freq="MS"
    )

    data = (
        data.set_index("date")
        .reindex(full_index)
    )

    data.index.name = "date"

    data["time"] = np.arange(len(data))

    data["post"] = (
        data.index >= pd.Timestamp("2021-06-01")
    ).astype(int)

    data["time_after_break"] = np.where(
        data["post"] == 1,
        (
            (data.index.year - 2021) * 12
            + data.index.month - 6
        ),
        0
    )

    return data


def fit_gls_ar1(data):

    model_data = data.dropna(
        subset=["inflation"]
    ).copy()

    # Separate continuous periods to avoid treating
    # the missing calendar gap as adjacent observations.
    model_data["segment"] = (
        model_data.index.to_series()
        .diff()
        .dt.days.gt(45)
        .cumsum()
    )

    X = model_data[
        ["time", "post", "time_after_break"]
    ]

    X = sm.add_constant(X)

    y = model_data["inflation"].astype(float)

    # GLSAR is iterative feasible GLS with AR errors.
    # This is an exploratory AR(1) specification.
    results = []

    for segment, group in model_data.groupby("segment"):

        if len(group) < 20:
            continue

        X_segment = X.loc[group.index]
        y_segment = y.loc[group.index]

        glsar = sm.GLSAR(
            y_segment,
            X_segment,
            rho=1
        )

        fitted = glsar.iterative_fit(
            maxiter=20
        )

        results.append({
            "segment": segment,
            "n": len(group),
            "params": fitted.params,
            "bse": fitted.bse,
            "pvalues": fitted.pvalues,
            "rho": fitted.model.rho
        })

    return results


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    output = []

    for sector in ["Rural", "Urban"]:

        print("\n" + "=" * 55)
        print(sector.upper())
        print("=" * 55)

        data = prepare_data(df, sector)

        results = fit_gls_ar1(data)

        for result in results:

            print(
                f"\nSegment {result['segment']} "
                f"| Observations: {result['n']}"
            )

            print("Estimated AR(1) rho:", result["rho"])

            for term in result["params"].index:

                coefficient = result["params"][term]
                std_error = result["bse"][term]
                p_value = result["pvalues"][term]

                print(
                    f"{term:20s} "
                    f"Coefficient={coefficient:.4f} "
                    f"SE={std_error:.4f} "
                    f"p={p_value:.4f}"
                )

                output.append({
                    "Sector": sector,
                    "Segment": result["segment"],
                    "Term": term,
                    "Coefficient": coefficient,
                    "Std_Error": std_error,
                    "p_value": p_value,
                    "AR1_rho": result["rho"],
                    "Observations": result["n"]
                })

    pd.DataFrame(output).to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
