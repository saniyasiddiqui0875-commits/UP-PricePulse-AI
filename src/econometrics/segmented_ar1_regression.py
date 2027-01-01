
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import chi2
from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
OUTPUT_FILE = REPORTS_DIR / "segmented_ar1_regression.csv"

SUBGROUP = "Food and Beverages-Overall"
BREAK_DATE = pd.Timestamp("2021-06-01")


def prepare_sector_data(df, sector):

    data = df[
        (df["subgroup"] == SUBGROUP) &
        (df["sector"] == sector)
    ].copy()

    data["date"] = pd.to_datetime(data["date"])

    data = data[
        (data["date"] >= "2015-01-01") &
        (data["date"] <= "2025-12-01")
    ]

    data = data.sort_values("date")

    # Construct complete calendar timeline
    calendar = pd.date_range(
        start="2015-01-01",
        end="2025-12-01",
        freq="MS"
    )

    data = (
        data.set_index("date")
        .reindex(calendar)
    )

    data.index.name = "date"

    # Calendar time trend
    data["time"] = np.arange(len(data))

    # Breakpoint indicator
    data["post"] = (
        data.index >= BREAK_DATE
    ).astype(int)

    # Change in trend after breakpoint
    break_position = (
        (BREAK_DATE.year - 2015) * 12
        + BREAK_DATE.month - 1
    )

    data["time_after_break"] = np.maximum(
        data["time"] - break_position,
        0
    )

    # Exclude short COVID/recovery interval
    data.loc[
        (data.index >= "2020-03-01") &
        (data.index <= "2021-05-01"),
        "inflation"
    ] = np.nan

    return data


def estimate_model(data, sector):

    model_data = data.dropna(
        subset=["inflation"]
    ).copy()

    X = model_data[
        ["time", "post", "time_after_break"]
    ]

    X = sm.add_constant(X)

    y = model_data["inflation"].astype(float)

    # Preserve calendar spacing by estimating AR(1)
    # separately within continuous observed segments.
    model_data["segment"] = (
        model_data.index.to_series()
        .diff()
        .dt.days.gt(45)
        .cumsum()
    )

    all_results = []

    for segment, group in model_data.groupby("segment"):

        if len(group) < 20:
            continue

        X_segment = X.loc[group.index]
        y_segment = y.loc[group.index]

        # Remove variables that are constant in this segment.
        # The full model is estimated below only when
        # the segment contains both pre- and post-break data.
        glsar = sm.GLSAR(
            y_segment,
            X_segment,
            rho=1
        )

        fitted = glsar.iterative_fit(
            maxiter=20
        )

        print(
            f"\n{sector} | Segment {segment} "
            f"| n={len(group)}"
        )
        print("AR(1) rho:", fitted.model.rho)

        print(fitted.summary())

        all_results.append({
            "Sector": sector,
            "Segment": segment,
            "Observations": len(group),
            "AR1_rho": float(fitted.model.rho[0])
        })

    return all_results


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    results = []

    for sector in ["Rural", "Urban"]:

        print("\n" + "=" * 60)
        print(sector.upper())
        print("=" * 60)

        data = prepare_sector_data(df, sector)

        sector_results = estimate_model(
            data,
            sector
        )

        results.extend(sector_results)

    pd.DataFrame(results).to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
