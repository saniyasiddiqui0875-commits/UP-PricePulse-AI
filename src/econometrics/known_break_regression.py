
import pandas as pd
import numpy as np
import statsmodels.api as sm

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR


SUBGROUP = "Food and Beverages-Overall"
BREAK_DATE = pd.Timestamp("2021-06-01")
HAC_LAGS = 12


def analyse_sector(df, sector):

    data = df[
        (df["sector"] == sector) &
        (df["subgroup"] == SUBGROUP)
    ].copy()

    data["date"] = pd.to_datetime(data["date"])

    data = data.sort_values("date").dropna(
        subset=["inflation"]
    )

    # Retain the two longer historical segments.
    # Exclude the short COVID/recovery segment.
    data = data[
        (data["date"] <= "2020-02-01") |
        (data["date"] >= BREAK_DATE)
    ].copy()

    # Calendar-based time trend
    data["time"] = (
        (data["date"].dt.year - 2015) * 12
        + data["date"].dt.month - 1
    )

    # Post-break indicator
    data["post"] = (
        data["date"] >= BREAK_DATE
    ).astype(int)

    # Months elapsed after the breakpoint
    first_post_time = data.loc[
        data["post"] == 1, "time"
    ].min()

    data["time_after_break"] = np.where(
        data["post"] == 1,
        data["time"] - first_post_time,
        0
    )

    X = data[
        ["time", "post", "time_after_break"]
    ]

    X = sm.add_constant(X)

    y = data["inflation"]

    # HC3 regression
    hc3_model = sm.OLS(y, X).fit(
        cov_type="HC3"
    )

    # Newey-West HAC regression
    hac_model = sm.OLS(y, X).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": HAC_LAGS,
            "use_correction": True
        }
    )

    # Joint test: no level shift and no trend shift
    hc3_test = hc3_model.f_test(
        "post = 0, time_after_break = 0"
    )

    hac_test = hac_model.f_test(
        "post = 0, time_after_break = 0"
    )

    print(f"\n{sector.upper()} BREAKPOINT REGRESSION")
    print("=" * 65)

    print("\nHC3 RESULTS")
    print("-" * 40)
    print(hc3_model.summary())

    print("\nHAC RESULTS — 12 LAGS")
    print("-" * 40)
    print(hac_model.summary())

    print("\nJOINT BREAK TEST COMPARISON")
    print("-" * 40)

    print(
        f"HC3: F={float(hc3_test.fvalue):.4f}, "
        f"p={float(hc3_test.pvalue):.6f}"
    )

    print(
        f"HAC: F={float(hac_test.fvalue):.4f}, "
        f"p={float(hac_test.pvalue):.6f}"
    )

    return {
        "Sector": sector,
        "Observations": int(hac_model.nobs),

        "Pre_Break_Trend": hac_model.params["time"],
        "Level_Shift": hac_model.params["post"],
        "Trend_Change": hac_model.params["time_after_break"],

        "Post_Break_Trend": (
            hac_model.params["time"]
            + hac_model.params["time_after_break"]
        ),

        "HC3_Joint_F": float(hc3_test.fvalue),
        "HC3_Joint_P": float(hc3_test.pvalue),

        "HAC_Joint_F": float(hac_test.fvalue),
        "HAC_Joint_P": float(hac_test.pvalue),

        "HAC_R_Squared": hac_model.rsquared,
        "Durbin_Watson": sm.stats.stattools.durbin_watson(
            hac_model.resid
        )
    }


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
    )

    results = []

    for sector in ["Rural", "Urban"]:
        results.append(
            analyse_sector(df, sector)
        )

    summary = pd.DataFrame(results)

    output = REPORTS_DIR / "known_break_regression_hac.csv"

    summary.to_csv(output, index=False)

    print("\nFINAL HAC BREAKPOINT SUMMARY")
    print("=" * 75)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
