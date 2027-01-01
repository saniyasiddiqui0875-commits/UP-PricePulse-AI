
import pandas as pd
import numpy as np

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"

EVENTS_OUTPUT = REPORTS_DIR / "robust_food_shock_events.csv"
SUMMARY_OUTPUT = REPORTS_DIR / "robust_food_shock_summary.csv"

WINDOW = 36
MIN_OBSERVATIONS = 24
THRESHOLD = 3.5


def calculate_mad(values):
    median = np.median(values)
    return np.median(np.abs(values - median))


def analyse_series(group):

    group = group.sort_values("date").set_index("date")

    calendar = pd.date_range(
        group.index.min(),
        group.index.max(),
        freq="MS"
    )

    series = group["inflation"].reindex(calendar)

    # Historical rolling median
    rolling_median = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .median()
        .shift(1)
    )

    # Historical rolling MAD
    rolling_mad = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .apply(calculate_mad, raw=True)
        .shift(1)
    )

    # Historical rolling IQR
    rolling_iqr = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .quantile(0.75)
        -
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .quantile(0.25)
    ).shift(1)

    # Robust scale: MAD first, IQR fallback
    mad_scale = 1.4826 * rolling_mad
    iqr_scale = rolling_iqr / 1.349

    scale = mad_scale.where(
        mad_scale > 0,
        iqr_scale
    )

    # Both zero or unavailable means no valid scale
    scale = scale.where(scale > 0)

    modified_z = (
        (series - rolling_median) / scale
    )

    # Remove infinite values
    modified_z = modified_z.replace(
        [np.inf, -np.inf],
        np.nan
    )

    result = pd.DataFrame({
        "date": calendar,
        "inflation": series.values,
        "historical_median": rolling_median.values,
        "historical_mad": rolling_mad.values,
        "historical_iqr": rolling_iqr.values,
        "robust_scale": scale.values,
        "modified_z_score": modified_z.values
    })

    result["scale_method"] = np.select(
    [
        result["historical_mad"].notna()
        & (result["historical_mad"] > 0),

        (
            (result["historical_mad"].isna()
             | (result["historical_mad"] == 0))
            & result["historical_iqr"].notna()
            & (result["historical_iqr"] > 0)
        )
    ],
    [
        "MAD",
        "IQR fallback"
    ],
    default="Unavailable"
)

    result["shock_type"] = np.select(
        [
            result["modified_z_score"] >= THRESHOLD,
            result["modified_z_score"] <= -THRESHOLD
        ],
        [
            "Positive inflation shock",
            "Negative inflation shock"
        ],
        default="Normal"
    )

    result["is_shock"] = (
        result["modified_z_score"].abs() >= THRESHOLD
    )

    result["is_shock"] = result["is_shock"].fillna(False)

    return result.reset_index(drop=True)


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    df = df[
        (df["subgroup"] != "Food and Beverages-Overall")
        & df["inflation"].notna()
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

    # Only observations with a finite, valid robust score
    evaluated = output[
        output["inflation"].notna()
        & np.isfinite(output["modified_z_score"])
    ].copy()

    events = evaluated[
        evaluated["is_shock"]
    ].copy()

    events.to_csv(
        EVENTS_OUTPUT,
        index=False
    )

    summary = (
        evaluated.groupby(["subgroup", "sector"])
        .agg(
            evaluated_months=("modified_z_score", "count"),

            mad_based_months=(
                "scale_method",
                lambda x: (x == "MAD").sum()
            ),

            iqr_fallback_months=(
                "scale_method",
                lambda x: (x == "IQR fallback").sum()
            ),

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

    summary["shock_frequency_pct"] = np.where(
        summary["evaluated_months"] > 0,
        summary["total_shocks"]
        / summary["evaluated_months"] * 100,
        np.nan
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    print("\nROBUST ROLLING SHOCK DETECTION")
    print("=" * 85)

    print("Window:", WINDOW, "months")
    print("Minimum historical observations:", MIN_OBSERVATIONS)
    print("Modified Z-score threshold:", THRESHOLD)

    print(
        "Available inflation observations:",
        len(df)
    )

    print(
        "Calendar rows:",
        len(output)
    )

    print(
        "Evaluated observations:",
        len(evaluated)
    )

    print(
        "Unevaluated calendar rows:",
        len(output) - len(evaluated)
    )

    print(
        "Detected shocks:",
        len(events)
    )

    print("\nSCALE METHOD USAGE")
    print("-" * 85)

    print(
        evaluated["scale_method"]
        .value_counts()
        .to_string()
    )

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

    if len(events) > 0:
        print(
            events["shock_type"]
            .value_counts()
            .to_string()
        )
    else:
        print("No shocks detected.")

    print("\nSAVED FILES")
    print(EVENTS_OUTPUT)
    print(SUMMARY_OUTPUT)


if __name__ == "__main__":
    main()
