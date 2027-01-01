
import pandas as pd
import numpy as np

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR


INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"

EVENTS_OUTPUT = REPORTS_DIR / "rolling_food_shock_events.csv"
SUMMARY_OUTPUT = REPORTS_DIR / "rolling_food_shock_summary.csv"

WINDOW = 36
MIN_OBSERVATIONS = 24
THRESHOLD = 2.0


def analyse_series(group):

    group = group.sort_values("date").copy()

    group = group.set_index("date")

    calendar = pd.date_range(
        start=group.index.min(),
        end=group.index.max(),
        freq="MS"
    )

    series = group["inflation"].reindex(calendar)

    # Historical baseline uses only previous months
    historical_mean = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .mean()
        .shift(1)
    )

    historical_sd = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .std()
        .shift(1)
    )

    result = pd.DataFrame({
        "date": calendar,
        "inflation": series.values,
        "historical_mean": historical_mean.values,
        "historical_sd": historical_sd.values
    })

    result["z_score"] = (
        result["inflation"] - result["historical_mean"]
    ) / result["historical_sd"]

    result["z_score"] = result["z_score"].replace(
        [np.inf, -np.inf], np.nan
    )

    result["shock_type"] = np.select(
        [
            result["z_score"] >= THRESHOLD,
            result["z_score"] <= -THRESHOLD
        ],
        [
            "Positive inflation shock",
            "Negative inflation shock"
        ],
        default="Normal"
    )

    result["is_shock"] = (
        result["z_score"].abs() >= THRESHOLD
    )

    return result.reset_index(drop=True)


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    df = df[
        df["subgroup"] != "Food and Beverages-Overall"
    ].copy()

    results = []

    for (subgroup, sector), group in df.groupby(
        ["subgroup", "sector"]
    ):

        result = analyse_series(group)

        result["subgroup"] = subgroup
        result["sector"] = sector

        results.append(result)

    output = pd.concat(
        results,
        ignore_index=True
    )

    output = output.dropna(
        subset=["inflation", "z_score"]
    )

    output["is_shock"] = output["is_shock"].fillna(False)

    events = output[
        output["is_shock"]
    ].copy()

    events.to_csv(
        EVENTS_OUTPUT,
        index=False
    )

    summary = (
        output.groupby(["subgroup", "sector"])
        .agg(
            observations=("inflation", "count"),
            evaluated_months=("z_score", "count"),
            positive_shocks=(
                "shock_type",
                lambda x: (x == "Positive inflation shock").sum()
            ),
            negative_shocks=(
                "shock_type",
                lambda x: (x == "Negative inflation shock").sum()
            ),
            total_shocks=("is_shock", "sum")
        )
        .reset_index()
    )

    summary["shock_frequency_pct"] = (
        summary["total_shocks"]
        / summary["evaluated_months"] * 100
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    print("\nROLLING FOOD INFLATION SHOCK DETECTION")
    print("=" * 85)

    print("Historical window:", WINDOW, "months")
    print("Minimum historical observations:", MIN_OBSERVATIONS)
    print("Shock threshold: |Z-score| >=", THRESHOLD)
    print("Evaluated observations:", len(output))
    print("Detected shocks:", len(events))

    print("\nSUMMARY BY SUBGROUP AND SECTOR")
    print("-" * 85)

    print(
        summary.sort_values(
            "total_shocks",
            ascending=False
        ).round(3).to_string(index=False)
    )

    print("\nSHOCK DIRECTION")
    print("-" * 85)

    print(
        events["shock_type"]
        .value_counts()
        .to_string()
    )

    print("\nSAVED FILES")
    print(EVENTS_OUTPUT)
    print(SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
